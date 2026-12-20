#ifndef GRAPHICS_HOST_GPU_RENDERER_CACHE_SPEEDLOG_H_
#define GRAPHICS_HOST_GPU_RENDERER_CACHE_SPEEDLOG_H_

#include "graphics/host_gpu/renderer/image/imageInfo.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <utility>

namespace Libs::Graphics::SpeedLog {

struct Upload {
	uint64_t image         = 0;
	bool     cpu_written   = false;
	bool     gpu_written   = false;
	uint64_t writer        = 0;
	uint64_t written_bytes = 0;
};

constexpr uint32_t WAIT_DRAW_COUNT = 256;
constexpr uint32_t WAIT_NO_PACKET  = 257;
constexpr uint32_t WAIT_GUEST_READ = 258;
constexpr uint32_t WAIT_BACKGROUND = 259;
constexpr uint32_t WAIT_CAUSES     = 260;

inline thread_local uint32_t g_wait_cause = WAIT_NO_PACKET;

inline thread_local uint64_t g_writer = 0;

class WriterScope {
public:
	explicit WriterScope(uint64_t shader): m_previous(std::exchange(g_writer, shader)) {}
	~WriterScope() { g_writer = m_previous; }
	WriterScope(const WriterScope&)            = delete;
	WriterScope& operator=(const WriterScope&) = delete;

private:
	uint64_t m_previous;
};

class WaitScope {
public:
	explicit WaitScope(uint32_t cause): m_previous(std::exchange(g_wait_cause, cause)) {}
	~WaitScope() { g_wait_cause = m_previous; }
	WaitScope(const WaitScope&)            = delete;
	WaitScope& operator=(const WaitScope&) = delete;

private:
	uint32_t m_previous;
};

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

void GpuWait(uint64_t nanoseconds);
void MemoryFault(uint64_t address, bool write, uint64_t nanoseconds);
void TextureUpload(const ImageInfo& info, const Upload& upload);
void Flip();

} // namespace Libs::Graphics::SpeedLog

#endif
