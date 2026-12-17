#include "libs/hangReport.h"

#include "common/logging/log.h"
#include "common/threads.h"
#include "kernel/pthread.h"

#include <chrono>
#include <fmt/format.h>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace Libs::HangReport {

namespace {

constexpr int64_t STALL_SECONDS  = 5;
constexpr int64_t RECENT_SECONDS = 30;

std::mutex             g_mutex;
std::vector<CallSlot*> g_slots;
std::atomic<uint64_t>  g_flips {0};
std::atomic_bool       g_started {false};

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

void Watch() {
	std::vector<Seen> seen;
	uint64_t          last_flips  = 0;
	int64_t           stall_start = 0;
	bool              reported    = false;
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
			continue;
		}
		if (!reported && flips != 0 && tick - stall_start >= STALL_SECONDS) {
			Report(slots, seen, tick, stall_start, flips);
			reported = true;
		}
	}
}

} // namespace

void RegisterThread() {
	auto* slot      = new CallSlot;
	slot->thread_id = Common::Thread::GetThreadIdUnique();
	g_slot          = slot;
	if (auto self = LibKernel::PthreadSelfOrNull(); self != nullptr) {
		LibKernel::PthreadGetname(self, slot->name);
	}
	std::lock_guard lock(g_mutex);
	g_slots.push_back(slot);
}

void NoteFlip() {
	g_flips.fetch_add(1, std::memory_order_relaxed);
}

void Start() {
	if (!g_started.exchange(true)) {
		std::thread(Watch).detach();
	}
}

} // namespace Libs::HangReport
