#ifndef GRAPHICS_HOST_GPU_RENDERER_CACHE_SPEEDLOG_H_
#define GRAPHICS_HOST_GPU_RENDERER_CACHE_SPEEDLOG_H_

#include "graphics/host_gpu/renderer/image/imageInfo.h"

#include <cstdint>

namespace Libs::Graphics::SpeedLog {

struct Upload {
	uint64_t image         = 0;
	bool     cpu_written   = false;
	bool     gpu_written   = false;
};

void TextureUpload(const ImageInfo& info, const Upload& upload);
void Flip();

} // namespace Libs::Graphics::SpeedLog

#endif
