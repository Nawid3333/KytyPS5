#ifndef KYTY_LIBS_HANG_REPORT_H_
#define KYTY_LIBS_HANG_REPORT_H_

#include "libs/labelTimeline.h"
#include "libs/labelWriters.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <vector>

namespace Libs::HangReport {

inline int64_t CallTimeUs() {
	return std::chrono::duration_cast<std::chrono::microseconds>(
	           std::chrono::steady_clock::now().time_since_epoch())
	    .count();
}

struct CallSlot {
	struct Call {
		const char* library  = nullptr;
		const char* function = nullptr;
		uint64_t    caller   = 0;
		int64_t     time_us  = 0;
	};

	static constexpr size_t LAST_CALLS = 256;

	std::atomic<const char*> library {nullptr};
	std::atomic<const char*> function {nullptr};
	std::atomic<uint64_t>    calls {0};
	int                      thread_id = 0;
	uint32_t                 os_thread = 0;
	char                     name[32]  = {};
	Call                     last[LAST_CALLS] {};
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

inline void NoteCall(const char* library, const char* function, const void* caller) {
	if (g_slot == nullptr) {
		RegisterThread();
	}
	g_slot->library.store(library, std::memory_order_relaxed);
	g_slot->function.store(function, std::memory_order_relaxed);
	const auto count                           = g_slot->calls.load(std::memory_order_relaxed);
	g_slot->last[count % CallSlot::LAST_CALLS] = {library, function,
	                                              reinterpret_cast<uint64_t>(caller), CallTimeUs()};
	g_slot->calls.store(count + 1, std::memory_order_relaxed);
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

struct LabelWatch {
	std::atomic<uint64_t> address {0};
	std::atomic<uint32_t> value {0};
	std::atomic<uint64_t> write {0};
	std::atomic<uint32_t> waited {0};
};

inline constexpr size_t LABEL_WATCH = 16;
inline LabelWatch       g_label_watch[LABEL_WATCH];

inline constexpr uint32_t LABEL_CHECK_RUN_START = 0x100;
inline constexpr uint32_t LABEL_CHECK_DEFERRED  = 0x101;

struct LabelChange {
	std::atomic<uint64_t> address {0};
	std::atomic<uint32_t> written {0};
	std::atomic<uint32_t> seen {0};
	std::atomic<uint64_t> write {0};
	std::atomic<uint64_t> packets {0};
	std::atomic<uint64_t> flips {0};
	std::atomic<int>      queue {0};
	std::atomic<uint32_t> where {0};
};

inline constexpr size_t      LABEL_CHANGE_RING = 256;
inline LabelChange           g_label_changes[LABEL_CHANGE_RING];
inline std::atomic<uint64_t> g_label_change_count {0};
inline std::atomic<uint64_t> g_cp_packets {0};

inline LabelWatch& LabelWatchSlot(uint64_t address) {
	return g_label_watch[(address >> 2u) % LABEL_WATCH];
}

inline void WatchLabelWrite(uint64_t address, uint32_t value, uint64_t write) {
	auto& watch = LabelWatchSlot(address);
	if (watch.address.load(std::memory_order_relaxed) != address) {
		watch.waited.store(0, std::memory_order_relaxed);
		watch.address.store(address, std::memory_order_relaxed);
	}
	watch.value.store(value, std::memory_order_relaxed);
	watch.write.store(write, std::memory_order_relaxed);
}

inline void WatchLabelWait(uint64_t address) {
	auto& watch = LabelWatchSlot(address);
	if (watch.address.load(std::memory_order_relaxed) == address) {
		watch.waited.store(1, std::memory_order_relaxed);
	}
}

inline void PushLabelEvent(LabelEventKind kind, uint64_t address, int queue, uint32_t where,
                           uint32_t old_value, uint32_t value,
                           std::span<const uint32_t> commands = {}, size_t offset = 0) {
	LabelEvent event;
	event.kind      = kind;
	event.queue     = queue;
	event.where     = where;
	event.old_value = old_value;
	event.value     = value;
	event.address   = address;
	event.flips     = g_flips.load(std::memory_order_relaxed);
	event.packets   = g_cp_packets.load(std::memory_order_relaxed);
	g_label_timeline.Push(event, commands, offset);
}

inline void NoteLabelWait(int queue, uint64_t address, uint32_t value, uint32_t reference,
                          bool passed, std::span<const uint32_t> commands, size_t offset) {
	auto* label = g_label_timeline.Add(address, value);
	if (label == nullptr) {
		return;
	}
	label->used = g_flips.load(std::memory_order_relaxed);
	if (!passed && label->blocked) {
		return;
	}
	label->blocked = !passed;
	PushLabelEvent(passed ? LabelEventKind::WaitPassed : LabelEventKind::WaitBlocked, address,
	               queue, 0, reference, value, commands, offset);
}

inline void NoteLabelWrite(int queue, uint64_t address, uint32_t value,
                           std::span<const uint32_t> commands, size_t offset) {
	if (auto* label = g_label_timeline.Find(address); label != nullptr) {
		const auto before = *reinterpret_cast<const volatile uint32_t*>(address);
		PushLabelEvent(LabelEventKind::Write, address, queue, 0, before, value, commands, offset);
		label->value = value;
	}
}

void NoteSavedWait(int queue, uint64_t address, uint64_t value, uint64_t written);

inline void CheckLabels(int queue, uint32_t where) {
	ExcludeCurrentThreadFromLabelWriters();
	const auto packets = g_cp_packets.fetch_add(1, std::memory_order_relaxed);
	g_label_timeline.DropStale(g_flips.load(std::memory_order_relaxed));
	for (auto& label: g_label_timeline.Labels()) {
		const auto seen = *reinterpret_cast<const volatile uint32_t*>(label.address);
		if (seen != label.value) {
			PushLabelEvent(LabelEventKind::Change, label.address, queue, where, label.value, seen);
			if (seen == 0) {
				WatchLabelWriters(label.address);
			}
			label.value = seen;
		}
	}
	for (auto& watch: g_label_watch) {
		if (watch.waited.load(std::memory_order_relaxed) == 0) {
			continue;
		}
		const auto address = watch.address.load(std::memory_order_relaxed);
		const auto value   = watch.value.load(std::memory_order_relaxed);
		const auto seen    = *reinterpret_cast<const volatile uint32_t*>(address);
		if (seen == value) {
			continue;
		}
		const auto id     = g_label_change_count.load(std::memory_order_relaxed);
		auto&      change = g_label_changes[id % LABEL_CHANGE_RING];
		change.address.store(address, std::memory_order_relaxed);
		change.written.store(value, std::memory_order_relaxed);
		change.seen.store(seen, std::memory_order_relaxed);
		change.write.store(watch.write.load(std::memory_order_relaxed), std::memory_order_relaxed);
		change.packets.store(packets, std::memory_order_relaxed);
		change.flips.store(g_flips.load(std::memory_order_relaxed), std::memory_order_relaxed);
		change.queue.store(queue, std::memory_order_relaxed);
		change.where.store(where, std::memory_order_relaxed);
		g_label_change_count.store(id + 1, std::memory_order_release);
		watch.waited.store(0, std::memory_order_relaxed);
	}
}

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
	if (kind == GpuWriteKind::WriteData) {
		WatchLabelWrite(address, static_cast<uint32_t>(value), count);
	}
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
