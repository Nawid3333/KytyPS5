#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_OWNERSHIPCENSUS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_OWNERSHIPCENSUS_H_

// Tester builds only: counts who overwrites or misses whose bytes
// (KytyLab/experiments/2026-12-19-memory-ownership). Relaxed atomics, fixed arrays, no allocation.
#include "common/logging/log.h"
#include "graphics/host_gpu/renderer/image/imageInfo.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <fmt/format.h>
#include <mutex>
#include <string>
#include <utility>

namespace Libs::Graphics::OwnershipCensus {

// BcWrite: the guest writes a compressed texture in a way the host has no raw view for; BcCopy: raw and BC image swap bytes.
// ERead, EStorage, ETarget: how an image is used next after a CPU write into it dropped its GPU contents.
// ECp, EGame: that write came from the GPU thread (shader = packet << 48 | offset in the image) or from game code.
// BcInside: a GPU buffer write inside a compressed image, refreshed since r8; BcInsideGpu: the same over a raw GPU write,
// not refreshed; BcAround: the written range only overlaps it, not refreshed; BcCpu: CPU write. shader = writing shader.
enum class Case : uint8_t { A, B2, B3, D, E, EUpload, H, BcWrite, BcCopy, ERead, EStorage, ETarget, ECp, EGame, BcInside, BcInsideGpu, BcAround, BcCpu, Count };

inline thread_local Case g_use = Case::ERead;

class UseScope {
public:
	explicit UseScope(Case use): m_previous(std::exchange(g_use, use)) {}
	~UseScope() { g_use = m_previous; }
	UseScope(const UseScope&)            = delete;
	UseScope& operator=(const UseScope&) = delete;

private:
	Case m_previous;
};

inline constexpr size_t kCases       = static_cast<size_t>(Case::Count);
inline constexpr size_t kMaxExamples = 8;

struct Example {
	std::atomic<uint64_t> address {0};
	std::atomic<uint64_t> size {0};
	std::atomic<uint32_t> width {0};
	std::atomic<uint32_t> height {0};
	std::atomic<uint32_t> depth {0};
	std::atomic<uint32_t> format {0};
	std::atomic<uint32_t> levels {0};
	std::atomic<uint32_t> layers {0};
	std::atomic<uint64_t> shader {0};
	std::atomic<uint32_t> state {0};
};

namespace Detail {
inline std::array<std::atomic<uint64_t>, kCases>             g_counts {};
inline std::array<std::array<Example, kMaxExamples>, kCases> g_examples {};
inline std::atomic<uint64_t>                                 g_kept_writes {0};
inline std::mutex                                            g_kept_mutex;
inline std::string                                           g_kept_first;
} // namespace Detail

[[nodiscard]] inline uint64_t Count(Case c) noexcept {
	return Detail::g_counts[static_cast<size_t>(c)].load(std::memory_order_relaxed);
}

inline void Record(Case c, const ImageInfo& info, uint64_t shader_hash = 0) noexcept {
	const auto index = static_cast<size_t>(c);
	Detail::g_counts[index].fetch_add(1, std::memory_order_relaxed);
	auto& examples = Detail::g_examples[index];
	size_t slot    = 0;
	for (; slot < kMaxExamples; slot++) {
		uint64_t used = 0;
		if (examples[slot].address.compare_exchange_strong(used, info.data.address,
		                                                   std::memory_order_relaxed)) {
			break;
		}
		if (used == info.data.address) {
			return;
		}
	}
	if (slot == kMaxExamples) {
		return;
	}
	auto& example = examples[slot];
	example.size.store(info.data.size, std::memory_order_relaxed);
	example.width.store(info.extent.width, std::memory_order_relaxed);
	example.height.store(info.extent.height, std::memory_order_relaxed);
	example.depth.store(info.extent.depth, std::memory_order_relaxed);
	example.format.store(static_cast<uint32_t>(info.pixel_format), std::memory_order_relaxed);
	example.levels.store(info.resources.levels, std::memory_order_relaxed);
	example.layers.store(info.resources.layers, std::memory_order_relaxed);
	example.shader.store(shader_hash, std::memory_order_relaxed);
	example.state.store(1, std::memory_order_release);
}

inline void ReportKeptWrites() {
	const std::scoped_lock lock {Detail::g_kept_mutex};
	if (!Detail::g_kept_first.empty()) {
		Log::WriteToConsoleAndLog(
		    fmt::format("{} count={}\n", Detail::g_kept_first,
		                Detail::g_kept_writes.load(std::memory_order_relaxed)));
	}
}

// Dispatches that write a buffer at the start of an HTile but not whole layers of it: dropped as clears until r14.
// The first one is named at once and again with every report, because long logs lose their beginning.
inline void RecordKeptWrite(uint64_t shader_hash, GuestRange buffer, GuestRange htile) {
	if (Detail::g_kept_writes.fetch_add(1, std::memory_order_relaxed) != 0) {
		return;
	}
	{
		const std::scoped_lock lock {Detail::g_kept_mutex};
		Detail::g_kept_first = fmt::format(
		    "[HTILE] kept write shader=CS_{:016x} buffer=0x{:x} bytes=0x{:x} htile=0x{:x} bytes=0x{:x}",
		    shader_hash, buffer.address, buffer.size, htile.address, htile.size);
	}
	ReportKeptWrites();
}

inline void Report() {
	ReportKeptWrites();
	Log::WriteToConsoleAndLog(fmt::format(
	    "[OWNER] A={} B2={} B3={} D={} E={} EUpload={} H={} BcWrite={} "
	    "BcCopy={} ERead={} EStorage={} ETarget={} ECp={} EGame={} BcInside={} BcInsideGpu={} BcAround={} "
	    "BcCpu={}\n",
	    Count(Case::A), Count(Case::B2),
	    Count(Case::B3), Count(Case::D), Count(Case::E), Count(Case::EUpload),
	    Count(Case::H), Count(Case::BcWrite), Count(Case::BcCopy),
	    Count(Case::ERead), Count(Case::EStorage), Count(Case::ETarget),
	    Count(Case::ECp), Count(Case::EGame), Count(Case::BcInside), Count(Case::BcInsideGpu),
	    Count(Case::BcAround), Count(Case::BcCpu)));
	constexpr std::array<const char*, kCases> names {"A", "B2", "B3", "D", "E", "EUpload", "H",
	                                                  "BcWrite", "BcCopy", "ERead", "EStorage", "ETarget", "ECp", "EGame",
	                                                  "BcInside", "BcInsideGpu", "BcAround", "BcCpu"};
	for (size_t c = 0; c < kCases; c++) {
		for (size_t i = 0; i < kMaxExamples; i++) {
			auto&    example = Detail::g_examples[c][i];
			uint32_t filled  = 1;
			if (!example.state.compare_exchange_strong(filled, 2, std::memory_order_acquire)) {
				continue;
			}
			const auto address = example.address.load(std::memory_order_relaxed);
			Log::WriteToConsoleAndLog(fmt::format(
			    "[OWNER] {}[{}] addr=0x{:016x} size=0x{:x} extent={}x{}x{} fmt={} levels={} "
			    "layers={} shader=0x{:016x}\n",
			    names[c], i, address, example.size.load(std::memory_order_relaxed),
			    example.width.load(std::memory_order_relaxed),
			    example.height.load(std::memory_order_relaxed),
			    example.depth.load(std::memory_order_relaxed),
			    example.format.load(std::memory_order_relaxed),
			    example.levels.load(std::memory_order_relaxed),
			    example.layers.load(std::memory_order_relaxed),
			    example.shader.load(std::memory_order_relaxed)));
		}
	}
}

} // namespace Libs::Graphics::OwnershipCensus

#endif /* EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_OWNERSHIPCENSUS_H_ */
