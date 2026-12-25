#ifndef GRAPHICS_HOST_GPU_RENDERER_CACHE_SPEEDLOG_H_
#define GRAPHICS_HOST_GPU_RENDERER_CACHE_SPEEDLOG_H_

#include "graphics/host_gpu/renderer/cache/speedPhase.h"
#include "graphics/host_gpu/renderer/image/imageInfo.h"
#include "graphics/shader/recompiler/ir/passes/LookupSteps.h"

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

void GpuWait(uint64_t nanoseconds);
void MemoryFault(uint64_t address, bool write, uint64_t nanoseconds);
void TextureUpload(const ImageInfo& info, const Upload& upload);
struct LookupWork {
	uint64_t reads    = 0;
	uint64_t bytes    = 0;
	uint64_t entries  = 0;
	uint64_t variants = 0;
	ShaderRecompiler::IR::LookupSteps::Work steps;
};

void ShaderLookup(uint64_t shader, uint64_t nanoseconds, const LookupWork& work);
void Flip();

} // namespace Libs::Graphics::SpeedLog

#endif
