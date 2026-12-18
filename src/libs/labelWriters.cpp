#include "libs/labelWriters.h"

#include "common/common.h"
#include "libs/hangReport.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <fmt/format.h>
#include <thread>
#include <unordered_map>

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <windows.h> // IWYU pragma: keep

#include <tlhelp32.h>

namespace Libs::HangReport {

namespace {

constexpr size_t WATCHPOINTS   = 4;
constexpr size_t EVENTS        = 512;
constexpr size_t FRAMES        = 10;
constexpr size_t CALLS         = 12;
constexpr size_t CODE_BEFORE   = 32;
constexpr size_t CODE_BYTES    = 48;
constexpr auto   ARM_INTERVAL  = std::chrono::milliseconds(200);

struct Event {
	std::atomic_bool                  ready {false};
	int64_t                           time_us   = 0;
	uint64_t                          address   = 0;
	uint32_t                          value     = 0;
	uint32_t                          os_thread = 0;
	int                               thread_id = 0;
	char                              name[32]  = {};
	uint64_t                          rip       = 0;
	std::array<uint64_t, 16>          registers {};
	std::array<uint64_t, FRAMES>      frames {};
	std::array<uint8_t, CODE_BYTES>   code {};
	std::array<CallSlot::Call, CALLS> calls {};
};

std::array<std::atomic<uint64_t>, WATCHPOINTS> g_addresses {};
std::atomic<uint64_t>                          g_generation {0};
std::atomic<uint32_t>                          g_excluded {0};
std::array<Event, EVENTS>                      g_events;
std::atomic<uint64_t>                          g_event_count {0};

bool ReadOwnMemory(uint64_t address, void* data, size_t size) {
	SIZE_T read = 0;
	return ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(address), data,
	                         size, &read) != 0 &&
	       read == size;
}

void RecordWrite(const CONTEXT& context, uint64_t address) {
	auto& event = g_events[g_event_count.fetch_add(1, std::memory_order_relaxed) % EVENTS];
	event.ready.store(false, std::memory_order_relaxed);
	event.time_us   = CallTimeUs();
	event.address   = address;
	event.value     = *reinterpret_cast<const volatile uint32_t*>(address);
	event.os_thread = GetCurrentThreadId();
	event.rip       = context.Rip;
	event.registers = {context.Rax, context.Rbx, context.Rcx, context.Rdx, context.Rsi, context.Rdi,
	                   context.Rbp, context.Rsp, context.R8,  context.R9,  context.R10, context.R11,
	                   context.R12, context.R13, context.R14, context.R15};
	event.code.fill(0);
	ReadOwnMemory(context.Rip - CODE_BEFORE, event.code.data(), CODE_BYTES);
	event.frames.fill(0);
	auto frame = context.Rbp;
	for (auto& saved: event.frames) {
		std::array<uint64_t, 2> link {};
		if (frame < context.Rsp || !ReadOwnMemory(frame, link.data(), sizeof(link))) {
			break;
		}
		saved = link[1];
		if (link[0] <= frame) {
			break;
		}
		frame = link[0];
	}
	event.calls.fill({});
	event.thread_id = 0;
	event.name[0]   = '\0';
	if (const auto* slot = g_slot; slot != nullptr) {
		event.thread_id = slot->thread_id;
		std::copy(std::begin(slot->name), std::end(slot->name), std::begin(event.name));
		const auto count = slot->calls.load(std::memory_order_relaxed);
		for (size_t back = 0; back < std::min<uint64_t>(CALLS, count); back++) {
			event.calls[back] = slot->last[(count - 1 - back) % CallSlot::LAST_CALLS];
		}
	}
	event.ready.store(true, std::memory_order_release);
}

LONG CALLBACK OnException(PEXCEPTION_POINTERS info) {
	if (info->ExceptionRecord->ExceptionCode != EXCEPTION_SINGLE_STEP) {
		return EXCEPTION_CONTINUE_SEARCH;
	}
	auto&      context = *info->ContextRecord;
	const auto hits    = context.Dr6 & 0xfu;
	if (hits == 0) {
		return EXCEPTION_CONTINUE_SEARCH;
	}
	const std::array<uint64_t, WATCHPOINTS> addresses {context.Dr0, context.Dr1, context.Dr2,
	                                                   context.Dr3};
	for (size_t i = 0; i < WATCHPOINTS; i++) {
		if ((hits & (1u << i)) != 0) {
			RecordWrite(context, addresses[i]);
		}
	}
	context.Dr6 = 0;
	context.ContextFlags |= CONTEXT_DEBUG_REGISTERS;
	return EXCEPTION_CONTINUE_EXECUTION;
}

void ArmThread(uint32_t os_thread) {
	HANDLE thread = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_SET_CONTEXT,
	                           FALSE, os_thread);
	if (thread == nullptr) {
		return;
	}
	alignas(16) CONTEXT context {};
	context.ContextFlags = CONTEXT_DEBUG_REGISTERS;
	if (SuspendThread(thread) != static_cast<DWORD>(-1)) {
		if (GetThreadContext(thread, &context) != 0) {
			context.Dr0 = g_addresses[0].load(std::memory_order_relaxed);
			context.Dr1 = g_addresses[1].load(std::memory_order_relaxed);
			context.Dr2 = g_addresses[2].load(std::memory_order_relaxed);
			context.Dr3 = g_addresses[3].load(std::memory_order_relaxed);
			context.Dr6 = 0;
			context.Dr7 = 0;
			for (uint32_t i = 0; i < WATCHPOINTS; i++) {
				if (g_addresses[i].load(std::memory_order_relaxed) != 0) {
					constexpr uint64_t on_write = 1;
					constexpr uint64_t dword    = 3;
					context.Dr7 |= (1ull << (2u * i)) | (on_write << (16u + 4u * i)) |
					               (dword << (18u + 4u * i));
				}
			}
			SetThreadContext(thread, &context);
		}
		ResumeThread(thread);
	}
	CloseHandle(thread);
}

void ArmThreads() {
	const auto                             process = GetCurrentProcessId();
	const auto                             self    = GetCurrentThreadId();
	std::unordered_map<uint32_t, uint64_t> armed;
	while (true) {
		std::this_thread::sleep_for(ARM_INTERVAL);
		const auto generation = g_generation.load(std::memory_order_acquire);
		if (generation == 0) {
			continue;
		}
		HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
		if (snapshot == INVALID_HANDLE_VALUE) {
			continue;
		}
		THREADENTRY32 entry {};
		entry.dwSize = sizeof(entry);
		for (auto more = Thread32First(snapshot, &entry); more != 0;
		     more      = Thread32Next(snapshot, &entry)) {
			const auto id = entry.th32ThreadID;
			if (entry.th32OwnerProcessID != process || id == self ||
			    id == g_excluded.load(std::memory_order_relaxed)) {
				continue;
			}
			if (auto& known = armed[id]; known != generation) {
				ArmThread(id);
				known = generation;
			}
		}
		CloseHandle(snapshot);
	}
}

} // namespace

void StartLabelWriters() {
	AddVectoredExceptionHandler(1, OnException);
	std::thread(ArmThreads).detach();
}

void ExcludeCurrentThreadFromLabelWriters() {
	if (g_excluded.load(std::memory_order_relaxed) == 0) {
		g_excluded.store(GetCurrentThreadId(), std::memory_order_relaxed);
	}
}

void WatchLabelWriters(uint64_t address) {
	if ((address & 3u) != 0 || std::ranges::any_of(g_addresses, [&](const auto& known) {
		    return known.load(std::memory_order_relaxed) == address;
	    })) {
		return;
	}
	static size_t next = 0;
	if (next < WATCHPOINTS) {
		g_addresses[next++].store(address, std::memory_order_relaxed);
		g_generation.fetch_add(1, std::memory_order_release);
	}
}

std::vector<std::string> DescribeLabelWriters(size_t limit) {
	std::vector<std::string> lines;
	const auto               count = g_event_count.load(std::memory_order_acquire);
	const auto               now   = CallTimeUs();
	std::string              watched;
	for (const auto& address: g_addresses) {
		watched += fmt::format(" 0x{:x}", address.load(std::memory_order_relaxed));
	}
	lines.push_back(fmt::format("{} writes by other threads to the watched labels{}", count, watched));
	const auto kept = std::min<uint64_t>({count, limit, EVENTS});
	for (uint64_t back = kept; back > 0; back--) {
		const auto& event = g_events[(count - back) % EVENTS];
		if (!event.ready.load(std::memory_order_acquire)) {
			continue;
		}
		lines.push_back(fmt::format("t=-{}us label=0x{:x} now={} thread={} os={} name={} rip=0x{:x}",
		                            now - event.time_us, event.address, event.value, event.thread_id,
		                            event.os_thread, event.name[0] != '\0' ? event.name : "-",
		                            event.rip));
		std::string text = "  frames";
		for (const auto frame: event.frames) {
			if (frame != 0) {
				text += fmt::format(" 0x{:x}", frame);
			}
		}
		lines.push_back(text);
		text = "  regs";
		for (const auto value: event.registers) {
			text += fmt::format(" {:x}", value);
		}
		lines.push_back(text);
		text = "  code";
		for (size_t i = 0; i < CODE_BYTES; i++) {
			text += fmt::format("{}{:02x}", i == CODE_BEFORE ? " | " : " ", event.code[i]);
		}
		lines.push_back(text);
		for (const auto& call: event.calls) {
			if (call.function != nullptr) {
				lines.push_back(fmt::format("  call -{}us {}::{} from 0x{:x}",
				                            event.time_us - call.time_us, call.library,
				                            call.function, call.caller));
			}
		}
	}
	return lines;
}

} // namespace Libs::HangReport

#else

namespace Libs::HangReport {

void StartLabelWriters() {}
void ExcludeCurrentThreadFromLabelWriters() {}
void WatchLabelWriters(uint64_t) {}

std::vector<std::string> DescribeLabelWriters(size_t) {
	return {};
}

} // namespace Libs::HangReport

#endif
