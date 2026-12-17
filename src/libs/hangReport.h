#ifndef KYTY_LIBS_HANG_REPORT_H_
#define KYTY_LIBS_HANG_REPORT_H_

#include <atomic>
#include <cstdint>
#include <mutex>
#include <vector>

namespace Libs::HangReport {

struct CallSlot {
	std::atomic<const char*> library {nullptr};
	std::atomic<const char*> function {nullptr};
	std::atomic<uint64_t>    calls {0};
	int                      thread_id = 0;
	char                     name[32]  = {};
};

using Identify = void (*)(CallSlot* slot);

inline thread_local CallSlot* g_slot = nullptr;
inline std::mutex             g_mutex;
inline std::vector<CallSlot*> g_slots;
inline std::atomic<uint64_t>  g_flips {0};
inline std::atomic<Identify>  g_identify {nullptr};

inline void RegisterThread() {
	auto* slot = new CallSlot;
	g_slot     = slot;
	if (auto identify = g_identify.load(std::memory_order_acquire); identify != nullptr) {
		identify(slot);
	}
	std::lock_guard lock(g_mutex);
	g_slots.push_back(slot);
}

inline void NoteCall(const char* library, const char* function) {
	if (g_slot == nullptr) {
		RegisterThread();
	}
	g_slot->library.store(library, std::memory_order_relaxed);
	g_slot->function.store(function, std::memory_order_relaxed);
	g_slot->calls.store(g_slot->calls.load(std::memory_order_relaxed) + 1,
	                    std::memory_order_relaxed);
}

inline void NoteFlip() {
	g_flips.fetch_add(1, std::memory_order_relaxed);
}

void Start();

} // namespace Libs::HangReport

#endif
