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

enum class GpuWaitKind : uint32_t { None, RegMem, Semaphore, Predicate, Rewind };

struct GpuWait {
	std::atomic<GpuWaitKind> kind {GpuWaitKind::None};
	std::atomic<uint64_t>    address {0};
	std::atomic<uint64_t>    value {0};
	std::atomic<uint64_t>    reference {0};
	std::atomic<uint64_t>    mask {0};
	std::atomic<uint32_t>    function {0};
	std::atomic<uint64_t>    checks {0};
	std::atomic<uint32_t>    gpu_modified {0};
};

inline constexpr size_t GPU_WAIT_QUEUES = 128;
inline GpuWait          g_gpu_waits[GPU_WAIT_QUEUES];

inline void NoteGpuWait(int queue, GpuWaitKind kind, uint64_t address, uint64_t value,
                        uint64_t reference, uint64_t mask, uint32_t function) {
	auto& wait = g_gpu_waits[static_cast<size_t>(queue) % GPU_WAIT_QUEUES];
	wait.kind.store(kind, std::memory_order_relaxed);
	wait.address.store(address, std::memory_order_relaxed);
	wait.value.store(value, std::memory_order_relaxed);
	wait.reference.store(reference, std::memory_order_relaxed);
	wait.mask.store(mask, std::memory_order_relaxed);
	wait.function.store(function, std::memory_order_relaxed);
	wait.checks.store(wait.checks.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
}

inline void NoteGpuWaitModified(int queue, bool gpu_modified) {
	g_gpu_waits[static_cast<size_t>(queue) % GPU_WAIT_QUEUES].gpu_modified.store(
	    gpu_modified ? 1u : 0u, std::memory_order_relaxed);
}

enum class GpuWriteKind : uint32_t { None, WriteData, ReleaseMem, ReleaseMemDropped };

struct GpuWrite {
	std::atomic<GpuWriteKind> kind {GpuWriteKind::None};
	std::atomic<int>          queue {0};
	std::atomic<uint64_t>     address {0};
	std::atomic<uint64_t>     value {0};
	std::atomic<uint32_t>     interrupt_selector {0};
	std::atomic<uint32_t>     gpu_modified {0};
};

inline constexpr size_t      GPU_WRITE_RING = 512;
inline GpuWrite              g_gpu_writes[GPU_WRITE_RING];
inline std::atomic<uint64_t> g_gpu_write_count {0};

inline void NoteGpuWrite(int queue, GpuWriteKind kind, uint64_t address, uint64_t value,
                         uint32_t interrupt_selector, bool gpu_modified = false) {
	const auto count = g_gpu_write_count.load(std::memory_order_relaxed);
	auto&      write = g_gpu_writes[count % GPU_WRITE_RING];
	write.kind.store(kind, std::memory_order_relaxed);
	write.queue.store(queue, std::memory_order_relaxed);
	write.address.store(address, std::memory_order_relaxed);
	write.value.store(value, std::memory_order_relaxed);
	write.interrupt_selector.store(interrupt_selector, std::memory_order_relaxed);
	write.gpu_modified.store(gpu_modified ? 1u : 0u, std::memory_order_relaxed);
	g_gpu_write_count.store(count + 1, std::memory_order_release);
}

inline constexpr uint64_t READBACK_PENDING = ~0ull;

struct Readback {
	std::atomic<uint64_t> id {READBACK_PENDING};
	std::atomic<uint64_t> address {0};
	std::atomic<uint64_t> size {0};
	std::atomic<uint64_t> recorded_at {0};
	std::atomic<uint64_t> published_at {READBACK_PENDING};
};

inline constexpr size_t      READBACK_RING = 4096;
inline Readback              g_readbacks[READBACK_RING];
inline std::atomic<uint64_t> g_readback_count {0};

inline uint64_t NoteReadbackRecorded(uint64_t address, uint64_t size) {
	const auto id       = g_readback_count.fetch_add(1, std::memory_order_relaxed);
	auto&      readback = g_readbacks[id % READBACK_RING];
	readback.id.store(READBACK_PENDING, std::memory_order_relaxed);
	readback.address.store(address, std::memory_order_relaxed);
	readback.size.store(size, std::memory_order_relaxed);
	readback.recorded_at.store(g_gpu_write_count.load(std::memory_order_acquire),
	                           std::memory_order_relaxed);
	readback.published_at.store(READBACK_PENDING, std::memory_order_relaxed);
	readback.id.store(id, std::memory_order_release);
	return id;
}

inline void NoteReadbackPublished(uint64_t id) {
	auto& readback = g_readbacks[id % READBACK_RING];
	if (readback.id.load(std::memory_order_acquire) == id) {
		readback.published_at.store(g_gpu_write_count.load(std::memory_order_acquire),
		                            std::memory_order_relaxed);
	}
}

void Start();

} // namespace Libs::HangReport

#endif
