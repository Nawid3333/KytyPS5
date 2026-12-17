#ifndef KYTY_LIBS_HANG_REPORT_H_
#define KYTY_LIBS_HANG_REPORT_H_

#include <atomic>
#include <cstdint>

namespace Libs::HangReport {

struct CallSlot {
	std::atomic<const char*> library {nullptr};
	std::atomic<const char*> function {nullptr};
	std::atomic<uint64_t>    calls {0};
	int                      thread_id = 0;
	char                     name[32]  = {};
};

inline thread_local CallSlot* g_slot = nullptr;

void RegisterThread();

inline void NoteCall(const char* library, const char* function) {
	if (g_slot == nullptr) {
		RegisterThread();
	}
	g_slot->library.store(library, std::memory_order_relaxed);
	g_slot->function.store(function, std::memory_order_relaxed);
	g_slot->calls.store(g_slot->calls.load(std::memory_order_relaxed) + 1,
	                    std::memory_order_relaxed);
}

void NoteFlip();

void Start();

} // namespace Libs::HangReport

#endif
