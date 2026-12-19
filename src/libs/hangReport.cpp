#include "libs/hangReport.h"

#include "common/logging/log.h"
#include "common/threads.h"
#include "kernel/pthread.h"

#include <algorithm>
#include <chrono>
#include <fmt/format.h>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <windows.h> // IWYU pragma: keep
#endif

namespace Libs::HangReport {

namespace {

constexpr int64_t STALL_SECONDS  = 5;
constexpr int64_t RECENT_SECONDS = 30;

std::atomic_bool g_started {false};

struct Seen {
	uint64_t calls       = 0;
	int64_t  last_active = 0;
};

void Report(const std::vector<CallSlot*>& slots, const std::vector<Seen>& seen, int64_t tick,
            int64_t stall_start, uint64_t flips) {
	Log::WriteToConsoleAndLog(fmt::format(
	    "[HANG] no flip for {} s after {} flips; threads that called the HLE in the {} s "
	    "before:\n",
	    tick - stall_start, flips, RECENT_SECONDS));
	for (size_t index = 0; index < slots.size(); index++) {
		if (seen[index].last_active < stall_start - RECENT_SECONDS) {
			continue;
		}
		const auto* slot     = slots[index];
		const auto* library  = slot->library.load(std::memory_order_relaxed);
		const auto* function = slot->function.load(std::memory_order_relaxed);
		const auto state = seen[index].last_active <= stall_start
		                       ? fmt::format("no HLE call for {} s", tick - seen[index].last_active)
		                       : std::string("still calling");
		Log::WriteToConsoleAndLog(fmt::format(
		    "[HANG] thread={} name={} last={}::{} {}\n", slot->thread_id,
		    slot->name[0] != '\0' ? slot->name : "-", library != nullptr ? library : "-",
		    function != nullptr ? function : "-", state));
	}
}

const char* GpuWaitName(GpuWaitKind kind) {
	switch (kind) {
		case GpuWaitKind::RegMem: return "wait_reg_mem";
		case GpuWaitKind::Semaphore: return "mem_semaphore";
		case GpuWaitKind::Predicate: return "occlusion_predicate";
		case GpuWaitKind::Rewind: return "rewind";
		default: return "none";
	}
}

const char* GpuWriteName(GpuWriteKind kind) {
	switch (kind) {
		case GpuWriteKind::WriteData: return "write_data";
		case GpuWriteKind::ReleaseMem: return "release_mem";
		case GpuWriteKind::ReleaseMemDropped: return "release_mem DROPPED";
		default: return "none";
	}
}

void ReportReadbacks(uint64_t address, uint64_t last_write) {
	const auto total    = g_readback_count.load(std::memory_order_acquire);
	const auto scanned  = total < READBACK_RING ? total : READBACK_RING;
	uint64_t   covering = 0;
	uint64_t   stale    = 0;
	uint64_t   pending  = 0;
	for (uint64_t back = 1; back <= scanned; back++) {
		const auto  id       = total - back;
		const auto& readback = g_readbacks[id % READBACK_RING];
		if (readback.id.load(std::memory_order_acquire) != id) {
			continue;
		}
		const auto from = readback.address.load(std::memory_order_relaxed);
		const auto size = readback.size.load(std::memory_order_relaxed);
		if (from >= address + 8 || from + size <= address) {
			continue;
		}
		const auto recorded  = readback.recorded_at.load(std::memory_order_relaxed);
		const auto published = readback.published_at.load(std::memory_order_relaxed);
		if (covering++ == 0) {
			Log::WriteToConsoleAndLog(fmt::format(
			    "[HANG] gpu label 0x{:016x}: latest covering readback {} of the last {}: "
			    "addr=0x{:016x} size=0x{:x} recorded after label write {} published {}\n",
			    address, back, scanned, from, size, recorded,
			    published == READBACK_PENDING ? std::string("not yet")
			                                  : fmt::format("after label write {}", published)));
		}
		pending += published == READBACK_PENDING ? 1 : 0;
		stale += last_write != READBACK_PENDING && recorded <= last_write && last_write < published
		             ? 1
		             : 0;
	}
	Log::WriteToConsoleAndLog(fmt::format(
	    "[HANG] gpu label 0x{:016x}: {} of the last {} readbacks ({} in all) cover it, {} "
	    "recorded before and published after its last label write {}, {} not yet published\n",
	    address, covering, scanned, total, stale,
	    last_write != READBACK_PENDING ? std::to_string(last_write) : std::string("(none)"),
	    pending));
}

std::string LabelCheckName(uint32_t where) {
	if (where == LABEL_CHECK_RUN_START) {
		return "at the start of a CP run (outside the CP)";
	}
	if (where == LABEL_CHECK_DEFERRED) {
		return "after deferred GPU work on the CP thread";
	}
	return fmt::format("after PM4 packet op=0x{:02x}", where);
}

void ReportLabelChanges(uint64_t address, uint64_t last_write) {
	const auto total   = g_label_change_count.load(std::memory_order_acquire);
	const auto scanned = total < LABEL_CHANGE_RING ? total : LABEL_CHANGE_RING;
	uint64_t   matches = 0;
	uint64_t   after   = 0;
	for (uint64_t back = 1; back <= scanned; back++) {
		const auto& change = g_label_changes[(total - back) % LABEL_CHANGE_RING];
		if (change.address.load(std::memory_order_relaxed) != address) {
			continue;
		}
		const auto write = change.write.load(std::memory_order_relaxed);
		after += write == last_write ? 1 : 0;
		if (matches++ < 3) {
			Log::WriteToConsoleAndLog(fmt::format(
			    "[HANG] gpu label 0x{:016x}: change {} of the last {}: label write {} put 0x{:x}, "
			    "0x{:x} seen on queue=0x{:02x} {}, {} CP checks and flip {} later\n",
			    address, back, scanned, write, change.written.load(std::memory_order_relaxed),
			    change.seen.load(std::memory_order_relaxed),
			    change.queue.load(std::memory_order_relaxed),
			    LabelCheckName(change.where.load(std::memory_order_relaxed)),
			    change.packets.load(std::memory_order_relaxed),
			    change.flips.load(std::memory_order_relaxed)));
		}
	}
	const auto& watch = LabelWatchSlot(address);
	Log::WriteToConsoleAndLog(fmt::format(
	    "[HANG] gpu label 0x{:016x}: {} of the last {} watched label changes ({} in all) are this "
	    "label, {} after its last label write {}; watch now addr=0x{:016x} value=0x{:x} "
	    "waited={}, {} CP checks in all\n",
	    address, matches, scanned, total, after,
	    last_write != READBACK_PENDING ? std::to_string(last_write) : std::string("(none)"),
	    watch.address.load(std::memory_order_relaxed), watch.value.load(std::memory_order_relaxed),
	    watch.waited.load(std::memory_order_relaxed),
	    g_cp_packets.load(std::memory_order_relaxed)));
}

void ReportWrites(uint64_t address) {
	const auto total      = g_gpu_write_count.load(std::memory_order_acquire);
	const auto scanned    = total < GPU_WRITE_RING ? total : GPU_WRITE_RING;
	uint64_t   matches    = 0;
	uint64_t   dropped    = 0;
	uint64_t   modified   = 0;
	uint64_t   last_write = READBACK_PENDING;
	for (uint64_t back = 1; back <= scanned; back++) {
		const auto& write = g_gpu_writes[(total - back) % GPU_WRITE_RING];
		const auto  to    = write.address.load(std::memory_order_relaxed);
		if (to + 8 <= address || to >= address + 8) {
			continue;
		}
		const auto kind = write.kind.load(std::memory_order_relaxed);
		dropped += kind == GpuWriteKind::ReleaseMemDropped ? 1 : 0;
		modified += write.gpu_modified.load(std::memory_order_relaxed);
		if (matches++ == 0) {
			last_write = total - back;
			Log::WriteToConsoleAndLog(
			    fmt::format("[HANG] gpu label 0x{:016x}: latest write {} of the last {} label "
			                "writes: {} queue=0x{:02x} "
			                "addr=0x{:016x} data=0x{:x} int_sel={} gpu_modified={}\n",
			                address, back, scanned, GpuWriteName(kind),
			                write.queue.load(std::memory_order_relaxed), to,
			                write.value.load(std::memory_order_relaxed),
			                write.interrupt_selector.load(std::memory_order_relaxed),
			                write.gpu_modified.load(std::memory_order_relaxed)));
		}
	}
	Log::WriteToConsoleAndLog(
	    fmt::format("[HANG] gpu label 0x{:016x}: {} of the last {} label "
	                "writes ({} in all) touch it, {} dropped, {} into GPU-modified "
	                "bytes\n",
	                address, matches, scanned, total, dropped, modified));
	ReportReadbacks(address, last_write);
	ReportLabelChanges(address, last_write);
}

const char* LabelEventName(LabelEventKind kind, uint32_t where) {
	switch (kind) {
		case LabelEventKind::Write: return "cp-write";
		case LabelEventKind::Change:
			return where < LABEL_CHECK_RUN_START ? "changed-during-packet"
			                                     : "changed-between-packets";
		case LabelEventKind::WaitBlocked: return "wait-blocked";
		case LabelEventKind::WaitPassed: return "wait-passed";
		case LabelEventKind::Submit: return "submit";
		case LabelEventKind::SuspendCall: return "suspend-point-call";
		case LabelEventKind::SuspendReturn: return "suspend-point-return";
		case LabelEventKind::SuspendRun: return "suspend-point-run";
	}
	return "?";
}

void ReportTimeline(uint64_t address) {
	constexpr size_t EVENTS   = 160;
	constexpr size_t CONTEXTS = 6;
	const auto       events   = g_label_timeline.Last(address, EVENTS);
	if (events.empty()) {
		return;
	}
	const auto last = events.back().time_us;
	Log::WriteToConsoleAndLog(fmt::format("[LABEL] timeline of 0x{:016x}: {} events, {} now\n",
	                                      address, events.size(),
	                                      *reinterpret_cast<const volatile uint32_t*>(address)));
	for (const auto& event: events) {
		Log::WriteToConsoleAndLog(
		    fmt::format("[LABEL] {:+10d} us {} queue=0x{:02x} 0x{:x} -> 0x{:x} where=0x{:x} "
		                "flip={} packet={}\n",
		                event.time_us - last, LabelEventName(event.kind, event.where), event.queue,
		                event.old_value, event.value, event.where, event.flips, event.packets));
	}
	size_t shown = 0;
	for (auto event = events.rbegin(); event != events.rend() && shown < CONTEXTS; ++event) {
		if (event->context_dw == 0) {
			continue;
		}
		shown++;
		std::string words;
		for (uint32_t i = 0; i < event->context_dw; i++) {
			words +=
			    fmt::format("{}{:08x}", i == event->context_at ? " >" : " ", event->context[i]);
		}
		Log::WriteToConsoleAndLog(fmt::format("[LABEL] packets around {} at {:+d} us:{}\n",
		                                      LabelEventName(event->kind, event->where),
		                                      event->time_us - last, words));
	}
}

void ReportGpu(const uint64_t* checks_at_flip) {
	bool any = false;
	for (size_t queue = 0; queue < GPU_WAIT_QUEUES; queue++) {
		const auto& wait   = g_gpu_waits[queue];
		const auto  checks = wait.checks.load(std::memory_order_relaxed);
		if (checks == checks_at_flip[queue]) {
			continue;
		}
		any = true;
		Log::WriteToConsoleAndLog(fmt::format(
		    "[HANG] gpu queue=0x{:02x} waits on {} addr=0x{:016x} value=0x{:x} ref=0x{:x} "
		    "mask=0x{:x} func={} gpu_modified={} ({} checks since the last flip)\n",
		    queue, GpuWaitName(wait.kind.load(std::memory_order_relaxed)),
		    wait.address.load(std::memory_order_relaxed),
		    wait.value.load(std::memory_order_relaxed),
		    wait.reference.load(std::memory_order_relaxed),
		    wait.mask.load(std::memory_order_relaxed),
		    wait.function.load(std::memory_order_relaxed),
		    wait.gpu_modified.load(std::memory_order_relaxed), checks - checks_at_flip[queue]));
		ReportWrites(wait.address.load(std::memory_order_relaxed));
		ReportTimeline(wait.address.load(std::memory_order_relaxed));
	}
	if (!any) {
		Log::WriteToConsoleAndLog("[HANG] gpu: no queue retried a wait since the last flip\n");
	}
}

void ReportLastCalls(const std::vector<CallSlot*>& slots, const std::vector<Seen>& seen,
                     int64_t stall_start) {
	constexpr uint64_t SHOWN = 24;
	const auto         now   = CallTimeUs();
	for (size_t index = 0; index < slots.size(); index++) {
		if (seen[index].last_active < stall_start - RECENT_SECONDS) {
			continue;
		}
		const auto* slot  = slots[index];
		const auto  count = slot->calls.load(std::memory_order_relaxed);
		for (uint64_t back = std::min(SHOWN, count); back > 0; back--) {
			const auto call = slot->last[(count - back) % CallSlot::LAST_CALLS];
			if (call.function != nullptr) {
				Log::WriteToConsoleAndLog(
				    fmt::format("[CALLS] thread={} -{}us {}::{} from 0x{:x}\n", slot->thread_id,
				                now - call.time_us, call.library, call.function, call.caller));
			}
		}
	}
}

void ReportLabelWriters() {
	constexpr size_t SHOWN = 40;
	for (const auto& line: DescribeLabelWriters(SHOWN)) {
		Log::WriteToConsoleAndLog(fmt::format("[WRITER] {}\n", line));
	}
}

void Watch() {
	std::vector<Seen> seen;
	uint64_t          checks_at_flip[GPU_WAIT_QUEUES] = {};
	uint64_t          last_flips                      = 0;
	int64_t           stall_start                     = 0;
	bool              reported                        = false;
	for (int64_t tick = 1;; tick++) {
		std::this_thread::sleep_for(std::chrono::seconds(1));
		std::vector<CallSlot*> slots;
		{
			std::lock_guard lock(g_mutex);
			slots = g_slots;
		}
		seen.resize(slots.size());
		for (size_t index = 0; index < slots.size(); index++) {
			const auto calls = slots[index]->calls.load(std::memory_order_relaxed);
			if (calls != seen[index].calls) {
				seen[index].calls       = calls;
				seen[index].last_active = tick;
			}
		}
		const auto flips = g_flips.load(std::memory_order_relaxed);
		if (flips != last_flips) {
			if (reported) {
				Log::WriteToConsoleAndLog(
				    fmt::format("[HANG] flips resumed after {} s\n", tick - stall_start));
			}
			last_flips  = flips;
			stall_start = tick;
			reported    = false;
			for (size_t queue = 0; queue < GPU_WAIT_QUEUES; queue++) {
				checks_at_flip[queue] = g_gpu_waits[queue].checks.load(std::memory_order_relaxed);
			}
			continue;
		}
		if (!reported && flips != 0 && tick - stall_start >= STALL_SECONDS) {
			Report(slots, seen, tick, stall_start, flips);
			ReportGpu(checks_at_flip);
			ReportLabelWriters();
			ReportLastCalls(slots, seen, stall_start);
			reported = true;
		}
	}
}

void IdentifyThread(CallSlot* slot) {
	slot->thread_id = Common::Thread::GetThreadIdUnique();
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	slot->os_thread = GetCurrentThreadId();
#endif
	if (auto self = LibKernel::PthreadSelfOrNull(); self != nullptr) {
		LibKernel::PthreadGetname(self, slot->name);
	}
}

} // namespace

void Start() {
	if (!g_started.exchange(true)) {
		g_identify.store(IdentifyThread, std::memory_order_release);
		StartLabelWriters();
		std::thread(Watch).detach();
	}
}

void NoteSavedWait(int queue, uint64_t address, uint64_t value, uint64_t written) {
	static std::atomic_uint64_t saved {0};
	constexpr uint64_t          LINES = 200;
	const auto                  count = saved.fetch_add(1) + 1;
	WatchLabelWriters(address);
	if (count > LINES) {
		return;
	}
	Log::WriteToConsoleAndLog(fmt::format(
	    "[SAVED] {} queue=0x{:02x} label=0x{:x} holds 0x{:x}, the queue wrote 0x{:x} just "
	    "before: the wait goes on\n",
	    count, queue, address, value, written));
	constexpr uint64_t WRITER_REPORTS = 8;
	if (count <= WRITER_REPORTS) {
		ReportLabelWriters();
	}
}

} // namespace Libs::HangReport
