#include "libs/slowReport.h"

#include "common/common.h"
#include "common/logging/log.h"
#include "libs/hangReport.h"

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS

#include <windows.h> // IWYU pragma: keep
#include <algorithm>
#include <array>
#include <chrono>
#include <filesystem>
#include <fmt/format.h>
#include <string>
#include <thread>
#include <tlhelp32.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Libs::SlowReport {

namespace {

constexpr double   SLOW_FPS          = 20.0;
constexpr int      SLOW_SECONDS      = 6;
constexpr int      PAUSE_SECONDS     = 25;
constexpr int      REPORTS           = 4;
constexpr size_t   SAMPLES           = 150;
constexpr auto     SAMPLE_INTERVAL   = std::chrono::milliseconds(10);
constexpr size_t   THREADS_SHOWN     = 12;
constexpr size_t   POSITIONS_SHOWN   = 8;
constexpr size_t   STACK_WORDS       = 512;
constexpr uint64_t GUEST_CODE_BEGIN  = 0x0000000900000000ull;
constexpr uint64_t GUEST_CODE_END    = 0x0000000a00000000ull;
constexpr double   BUSY_PERCENT      = 1.0;
constexpr size_t   CODE_BYTES        = 112;
constexpr uint64_t CODE_BEFORE       = 48;
constexpr size_t   CODE_SHOWN        = 3;
constexpr int64_t  MICROS_PER_SECOND = 1000000;

struct Position {
	uint64_t rip    = 0;
	uint64_t caller = 0;

	bool operator==(const Position&) const = default;
};

using Registers = std::array<uint64_t, 16>;

struct Sampled {
	int       hits = 0;
	Registers registers {};
};

struct PositionHash {
	size_t operator()(const Position& position) const {
		return std::hash<uint64_t> {}(position.rip * 31u + position.caller);
	}
};

struct Observed {
	uint64_t                                            cpu_before = 0;
	uint64_t                                            cpu_after  = 0;
	const HangReport::CallSlot*                         slot       = nullptr;
	uint64_t                                            calls      = 0;
	std::unordered_map<Position, Sampled, PositionHash> positions;
	std::unordered_map<std::string, int>                functions;
};

uint64_t FileTime100Ns(const FILETIME& time) {
	return (static_cast<uint64_t>(time.dwHighDateTime) << 32u) | time.dwLowDateTime;
}

uint64_t ThreadCpu100Ns(uint32_t id) {
	HANDLE thread = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, FALSE, id);
	if (thread == nullptr) {
		return 0;
	}
	FILETIME   created {};
	FILETIME   exited {};
	FILETIME   kernel {};
	FILETIME   user {};
	const bool ok = GetThreadTimes(thread, &created, &exited, &kernel, &user) != 0;
	CloseHandle(thread);
	return ok ? FileTime100Ns(kernel) + FileTime100Ns(user) : 0;
}

std::vector<uint32_t> OwnThreads() {
	std::vector<uint32_t> threads;
	HANDLE                snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
	if (snapshot == INVALID_HANDLE_VALUE) {
		return threads;
	}
	THREADENTRY32 entry {};
	entry.dwSize = sizeof(entry);
	for (auto more = Thread32First(snapshot, &entry); more != 0;
	     more      = Thread32Next(snapshot, &entry)) {
		if (entry.th32OwnerProcessID == GetCurrentProcessId() &&
		    entry.th32ThreadID != GetCurrentThreadId()) {
			threads.push_back(entry.th32ThreadID);
		}
	}
	CloseHandle(snapshot);
	return threads;
}

bool IsGuestCode(uint64_t address) {
	return address >= GUEST_CODE_BEGIN && address < GUEST_CODE_END;
}

Position SamplePosition(uint32_t id, Registers& registers) {
	HANDLE thread = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT, FALSE, id);
	if (thread == nullptr) {
		return {};
	}
	alignas(16) CONTEXT context {};
	context.ContextFlags = CONTEXT_CONTROL | CONTEXT_INTEGER;
	Position                          position {};
	std::array<uint64_t, STACK_WORDS> stack {};
	SIZE_T                            read = 0;
	if (SuspendThread(thread) != static_cast<DWORD>(-1)) {
		if (GetThreadContext(thread, &context) != 0) {
			position.rip = context.Rip;
			registers    = {context.Rax, context.Rcx, context.Rdx, context.Rbx,
			                context.Rsp, context.Rbp, context.Rsi, context.Rdi,
			                context.R8,  context.R9,  context.R10, context.R11,
			                context.R12, context.R13, context.R14, context.R15};
			if (!IsGuestCode(context.Rip)) {
				for (auto words = stack.size(); words >= 64 && read == 0; words /= 2) {
					ReadProcessMemory(GetCurrentProcess(),
					                  reinterpret_cast<const void*>(context.Rsp), stack.data(),
					                  words * sizeof(uint64_t), &read);
				}
			}
		}
		ResumeThread(thread);
	}
	CloseHandle(thread);
	for (size_t i = 0; i < read / sizeof(uint64_t); i++) {
		if (IsGuestCode(stack[i])) {
			position.caller = stack[i];
			break;
		}
	}
	return position;
}

std::string Place(uint64_t address) {
	if (IsGuestCode(address) || address == 0) {
		return fmt::format("guest 0x{:x}", address);
	}
	HMODULE module = nullptr;
	if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
	                           GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
	                       reinterpret_cast<LPCWSTR>(address), &module) == 0) {
		return fmt::format("0x{:x}", address);
	}
	std::array<wchar_t, MAX_PATH> path {};
	GetModuleFileNameW(module, path.data(), static_cast<DWORD>(path.size()));
	const auto name = std::filesystem::path(path.data()).filename().string();
	return fmt::format("{}+0x{:x}", name, address - reinterpret_cast<uint64_t>(module));
}

bool ReadOwn(uint64_t address, void* data, size_t size) {
	SIZE_T read = 0;
	return ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(address), data,
	                         size, &read) != 0 &&
	       read == size;
}

void ReportCode(uint64_t address, const Registers& registers) {
	static constexpr std::array<const char*, 16> NAMES = {"rax", "rcx", "rdx", "rbx", "rsp", "rbp",
	                                                      "rsi", "rdi", "r8",  "r9",  "r10", "r11",
	                                                      "r12", "r13", "r14", "r15"};
	std::array<uint8_t, CODE_BYTES>              code {};
	const auto                                   begin = address - CODE_BEFORE;
	if (ReadOwn(begin, code.data(), code.size())) {
		std::string bytes;
		for (const auto byte: code) {
			bytes += fmt::format("{:02x}", byte);
		}
		Log::WriteToConsoleAndLog(fmt::format("[SLOW]     code from 0x{:x}: {}\n", begin, bytes));
	}
	std::string line;
	for (size_t i = 0; i < registers.size(); i++) {
		uint64_t value = 0;
		line += fmt::format(" {}=0x{:x}", NAMES[i], registers[i]);
		if (ReadOwn(registers[i], &value, sizeof(value))) {
			line += fmt::format("[0x{:x}]", value);
		}
	}
	Log::WriteToConsoleAndLog(fmt::format("[SLOW]     registers{}\n", line));
}

void ReportSubmits(uint64_t first, int64_t window_us) {
	const auto last    = g_submit_count.load(std::memory_order_acquire);
	first              = std::max(first, last > SUBMITS ? last - SUBMITS : 0);
	uint64_t count     = 0;
	uint64_t gpu_sum   = 0;
	uint64_t gpu_max   = 0;
	int64_t  delay_sum = 0;
	int64_t  delay_max = 0;
	for (auto index = first; index < last; index++) {
		const auto& submit = g_submits[index % SUBMITS];
		const auto  done   = submit.done_us.load(std::memory_order_acquire);
		if (done == 0) {
			continue;
		}
		count++;
		const auto gpu   = submit.gpu_ns.load(std::memory_order_relaxed);
		const auto delay = done - submit.submitted_us.load(std::memory_order_relaxed);
		gpu_sum += gpu;
		gpu_max = std::max(gpu_max, gpu);
		delay_sum += delay;
		delay_max = std::max(delay_max, delay);
	}
	if (count == 0) {
		Log::WriteToConsoleAndLog("[SLOW] gpu: no submission finished in this window\n");
		return;
	}
	Log::WriteToConsoleAndLog(fmt::format(
	    "[SLOW] gpu: {} submissions in {} ms, GPU run time {:.2f} ms each (max {:.2f}, all "
	    "{:.1f}), "
	    "submit to done {:.2f} ms each (max {:.2f})\n",
	    count, window_us / 1000, static_cast<double>(gpu_sum) / 1e6 / static_cast<double>(count),
	    static_cast<double>(gpu_max) / 1e6, static_cast<double>(gpu_sum) / 1e6,
	    static_cast<double>(delay_sum) / 1e3 / static_cast<double>(count),
	    static_cast<double>(delay_max) / 1e3));
}

void ReportCalls(const HangReport::CallSlot& slot) {
	const auto count = slot.calls.load(std::memory_order_relaxed);
	const auto shown = std::min<uint64_t>(count, HangReport::CallSlot::LAST_CALLS - 8);
	HangReport::CallSlot::Call previous {};
	uint64_t                   repeats = 0;
	int64_t                    first   = 0;
	int64_t                    origin  = 0;
	const auto                 flush   = [&] {
		if (repeats != 0) {
			Log::WriteToConsoleAndLog(fmt::format(
			    "[SLOW-CALLS] thread={} +{}us {}::{} from 0x{:x} x{}\n", slot.thread_id,
			    first - origin, previous.library, previous.function, previous.caller, repeats));
		}
	};
	for (uint64_t back = shown; back > 0; back--) {
		const auto call = slot.last[(count - back) % HangReport::CallSlot::LAST_CALLS];
		if (call.function == nullptr) {
			continue;
		}
		if (origin == 0) {
			origin = call.time_us;
		}
		if (repeats != 0 && call.function == previous.function && call.caller == previous.caller) {
			repeats++;
			continue;
		}
		flush();
		previous = call;
		first    = call.time_us;
		repeats  = 1;
	}
	flush();
}

void ReportThread(uint32_t id, const Observed& thread, double window_100ns) {
	const double percent =
	    static_cast<double>(thread.cpu_after - thread.cpu_before) / window_100ns * 100.0;
	const auto* slot  = thread.slot;
	const auto  calls = slot == nullptr ? 0 : slot->calls.load(std::memory_order_relaxed);
	Log::WriteToConsoleAndLog(fmt::format(
	    "[SLOW] thread os={} guest={} \"{}\" cpu={:.1f}% library calls={} in the window\n", id,
	    slot == nullptr ? 0 : slot->thread_id, slot == nullptr ? "" : slot->name, percent,
	    calls - thread.calls));
	std::vector<std::pair<Position, Sampled>> positions(thread.positions.begin(),
	                                                    thread.positions.end());
	std::ranges::sort(positions,
	                  [](const auto& a, const auto& b) { return a.second.hits > b.second.hits; });
	positions.resize(std::min(positions.size(), POSITIONS_SHOWN));
	size_t code_shown = 0;
	for (const auto& [position, sampled]: positions) {
		Log::WriteToConsoleAndLog(fmt::format("[SLOW]   {:3} of {} at {} called from {}\n",
		                                      sampled.hits, SAMPLES, Place(position.rip),
		                                      Place(position.caller)));
		const auto guest = IsGuestCode(position.rip) ? position.rip : position.caller;
		if (guest != 0 && code_shown < CODE_SHOWN) {
			ReportCode(guest, sampled.registers);
			code_shown++;
		}
	}
	std::vector<std::pair<std::string, int>> functions(thread.functions.begin(),
	                                                   thread.functions.end());
	std::ranges::sort(functions, [](const auto& a, const auto& b) { return a.second > b.second; });
	functions.resize(std::min(functions.size(), POSITIONS_SHOWN));
	for (const auto& [function, hits]: functions) {
		Log::WriteToConsoleAndLog(
		    fmt::format("[SLOW]   {:3} of {} with last call {}\n", hits, SAMPLES, function));
	}
}

void Report(double fps) {
	std::unordered_map<uint32_t, Observed> threads;
	for (const auto id: OwnThreads()) {
		threads[id].cpu_before = ThreadCpu100Ns(id);
	}
	{
		std::lock_guard lock(HangReport::g_mutex);
		for (const auto* slot: HangReport::g_slots) {
			if (const auto found = threads.find(slot->os_thread); found != threads.end()) {
				found->second.slot  = slot;
				found->second.calls = slot->calls.load(std::memory_order_relaxed);
			}
		}
	}
	const auto first_submit = g_submit_count.load(std::memory_order_acquire);
	const auto flips        = HangReport::g_flips.load(std::memory_order_relaxed);
	const auto start        = HangReport::CallTimeUs();
	for (size_t sample = 0; sample < SAMPLES; sample++) {
		std::this_thread::sleep_for(SAMPLE_INTERVAL);
		for (auto& [id, thread]: threads) {
			Registers registers {};
			auto      position = SamplePosition(id, registers);
			position.rip       = IsGuestCode(position.rip) ? position.rip & ~0xfull : position.rip;
			auto& sampled      = thread.positions[position];
			sampled.registers  = registers;
			sampled.hits++;
			if (thread.slot != nullptr) {
				const auto* function = thread.slot->function.load(std::memory_order_relaxed);
				thread.functions[function == nullptr ? "(none)" : function]++;
			}
		}
	}
	const auto window_us = HangReport::CallTimeUs() - start;
	for (auto& [id, thread]: threads) {
		thread.cpu_after = std::max(ThreadCpu100Ns(id), thread.cpu_before);
	}
	const auto frames = HangReport::g_flips.load(std::memory_order_relaxed) - flips;
	Log::WriteToConsoleAndLog(
	    fmt::format("[SLOW] {:.1f} fps before, {} frames in a window of {} ms, {} threads\n", fps,
	                frames, window_us / 1000, threads.size()));
	ReportSubmits(first_submit, window_us);

	std::vector<std::pair<uint32_t, const Observed*>> order;
	for (const auto& [id, thread]: threads) {
		order.emplace_back(id, &thread);
	}
	std::ranges::sort(order, [](const auto& a, const auto& b) {
		return a.second->cpu_after - a.second->cpu_before >
		       b.second->cpu_after - b.second->cpu_before;
	});
	const auto window_100ns = static_cast<double>(window_us) * 10.0;
	size_t     shown        = 0;
	for (const auto& [id, thread]: order) {
		const auto busy = static_cast<double>(thread->cpu_after - thread->cpu_before) >=
		                  window_100ns * BUSY_PERCENT / 100.0;
		const auto main = thread->slot != nullptr && thread->slot->thread_id == 1;
		if ((busy && shown < THREADS_SHOWN) || main) {
			ReportThread(id, *thread, window_100ns);
			if (thread->slot != nullptr && (shown < 2 || main)) {
				ReportCalls(*thread->slot);
			}
			shown++;
		}
	}
	Log::WriteToConsoleAndLog("[SLOW] end of report\n");
}

void Watch() {
	uint64_t last_flips = 0;
	int64_t  last_time  = HangReport::CallTimeUs();
	int      slow       = 0;
	for (int reports = 0; reports < REPORTS;) {
		std::this_thread::sleep_for(std::chrono::seconds(1));
		const auto flips = HangReport::g_flips.load(std::memory_order_relaxed);
		const auto now   = HangReport::CallTimeUs();
		const auto fps   = static_cast<double>(flips - last_flips) *
		                   static_cast<double>(MICROS_PER_SECOND) /
		                   static_cast<double>(now - last_time);
		last_flips       = flips;
		last_time        = now;
		slow             = fps > 0.0 && fps < SLOW_FPS ? slow + 1 : 0;
		if (slow < SLOW_SECONDS) {
			continue;
		}
		Report(fps);
		reports++;
		slow = 0;
		std::this_thread::sleep_for(std::chrono::seconds(PAUSE_SECONDS));
		last_flips = HangReport::g_flips.load(std::memory_order_relaxed);
		last_time  = HangReport::CallTimeUs();
	}
}

} // namespace

void Start() {
	std::thread(Watch).detach();
}

} // namespace Libs::SlowReport

#else

namespace Libs::SlowReport {

void Start() {}

} // namespace Libs::SlowReport

#endif
