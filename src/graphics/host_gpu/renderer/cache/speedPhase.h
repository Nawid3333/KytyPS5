#ifndef GRAPHICS_HOST_GPU_RENDERER_CACHE_SPEEDPHASE_H_
#define GRAPHICS_HOST_GPU_RENDERER_CACHE_SPEEDPHASE_H_

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>

namespace Libs::Graphics::SpeedLog {

enum class Phase : uint32_t {
	Packets,
	ShaderResources,
	Pipelines,
	Textures,
	TextureUploads,
	Buffers,
	RenderTargets,
	Descriptors,
	Recording,
	PageProtection,
	Submit,
	GpuWait,
	Count,
	None = Count,
};

inline thread_local Phase g_phase = Phase::None;

inline std::array<std::atomic<uint64_t>, static_cast<size_t>(Phase::Count)> g_phase_ns;

inline thread_local std::chrono::steady_clock::time_point g_phase_start;

inline void SwitchPhase(Phase phase) {
	const auto now = std::chrono::steady_clock::now();
	if (g_phase != Phase::None) {
		g_phase_ns[static_cast<size_t>(g_phase)].fetch_add(
		    static_cast<uint64_t>(
		        std::chrono::duration_cast<std::chrono::nanoseconds>(now - g_phase_start).count()),
		    std::memory_order_relaxed);
	}
	g_phase       = phase;
	g_phase_start = now;
}

// This thread's time in a phase so far; a report in between makes it smaller.
inline uint64_t PhaseTime(Phase phase) {
	auto time = g_phase_ns[static_cast<size_t>(phase)].load(std::memory_order_relaxed);
	if (g_phase == phase) {
		time += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
		                                  std::chrono::steady_clock::now() - g_phase_start)
		                                  .count());
	}
	return time;
}

class PhaseScope {
public:
	explicit PhaseScope(Phase phase): m_previous(g_phase) {
		if (m_previous != Phase::None || phase == Phase::Packets) {
			SwitchPhase(phase);
		}
	}
	~PhaseScope() {
		if (g_phase != m_previous) {
			SwitchPhase(m_previous);
		}
	}
	PhaseScope(const PhaseScope&)            = delete;
	PhaseScope& operator=(const PhaseScope&) = delete;

private:
	Phase m_previous;
};

} // namespace Libs::Graphics::SpeedLog

#endif
