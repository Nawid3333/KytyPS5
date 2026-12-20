#ifndef GRAPHICS_HOST_GPU_RENDERER_CACHE_SPEEDLOG_H_
#define GRAPHICS_HOST_GPU_RENDERER_CACHE_SPEEDLOG_H_

#include "graphics/host_gpu/renderer/image/imageInfo.h"

#include <cstdint>
#include <utility>

namespace Libs::Graphics::SpeedLog {

struct Upload {
	uint64_t image         = 0;
	bool     cpu_written   = false;
	bool     gpu_written   = false;
};

constexpr uint32_t WAIT_DRAW_COUNT = 256;
constexpr uint32_t WAIT_NO_PACKET  = 257;
constexpr uint32_t WAIT_GUEST_READ = 258;
constexpr uint32_t WAIT_CAUSES     = 259;

inline thread_local uint32_t g_wait_cause = WAIT_NO_PACKET;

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
void TextureUpload(const ImageInfo& info, const Upload& upload);
void Flip();

} // namespace Libs::Graphics::SpeedLog

#endif
