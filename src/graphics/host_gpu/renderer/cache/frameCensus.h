#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_FRAMECENSUS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_FRAMECENSUS_H_

// [LAB] Tester builds only: every few seconds, the colour and storage images a frame wrote are read
// back and logged with NaN/Inf counts, dark 8x8 tiles and the shader that last bound them for writing,
// and a small picture of each is saved under _Shaders/census. A tester only plays; nothing is left out.
// The statistics follow Crispy81's F9 image statistics (fork commit af5720faf6).

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <vector>
#include "graphics/host_gpu/vulkanCommon.h"

namespace Libs::Graphics::FrameCensus {

struct Stats {
	uint64_t              texels   = 0;
	uint64_t              nan      = 0;
	uint64_t              inf      = 0;
	uint32_t              channels = 0;
	std::array<double, 4> low {};
	std::array<double, 4> mean {};
	std::array<double, 4> high {};
	uint32_t              tiles      = 0;
	uint32_t              dark_tiles = 0;
	uint32_t              zero_tiles = 0;
	bool                  decoded    = false;
};

struct Picture {
	uint32_t             width  = 0;
	uint32_t             height = 0;
	std::vector<uint8_t> rgb;
};

inline constexpr uint32_t TileSize         = 8;
inline constexpr uint32_t PictureMaxWidth  = 320;
inline constexpr uint64_t FirstFrame       = 600;
inline constexpr uint64_t FrameInterval    = 1800;
inline constexpr uint32_t MaxCaptures      = 12;
inline constexpr uint32_t MinImageSide     = 64;
inline constexpr uint64_t MaxCaptureBytes  = 256ull << 20u;
inline constexpr uint64_t SampleAllLimit   = 1ull << 21u;
inline constexpr double   DarkFraction     = 0.05;
inline constexpr double   BrightImageFloor = 0.02;

[[nodiscard]] bool  DecodeTexel(vk::Format format, const uint8_t* texel, std::array<double, 4>& out,
                                uint32_t& channels);
[[nodiscard]] Stats Analyze(vk::Format format, uint32_t width, uint32_t height,
                            std::span<const uint8_t> data);
[[nodiscard]] Picture MakePicture(vk::Format format, uint32_t width, uint32_t height,
                                  std::span<const uint8_t> data);
[[nodiscard]] bool    Due(uint64_t frame);

class WriterScope {
public:
	WriterScope(const char* stage, uint64_t hash);
	~WriterScope();
	WriterScope(const WriterScope&)            = delete;
	WriterScope& operator=(const WriterScope&) = delete;

private:
	const char* m_stage;
	uint64_t    m_hash;
};

void                                NoteWritten(uint32_t image_index);
[[nodiscard]] std::string           WriterOf(uint32_t image_index);
[[nodiscard]] std::vector<uint32_t> TakeWritten();
void LogImage(uint64_t frame, uint32_t capture, uint64_t address, vk::Format format, uint32_t width,
              uint32_t height, const std::string& writer, std::span<const uint8_t> data);

} // namespace Libs::Graphics::FrameCensus

#endif
