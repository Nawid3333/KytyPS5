#include "graphics/host_gpu/renderer/cache/frameCensus.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

using namespace Libs::Graphics;

static int g_failures = 0;

static void Check(bool ok, const char* what) {
	if (!ok) {
		std::printf("FAIL: %s\n", what);
		g_failures++;
	}
}

static std::vector<uint8_t> Rgba8(uint32_t width, uint32_t height, uint8_t value) {
	return std::vector<uint8_t>(size_t {width} * height * 4u, value);
}

static void SetTile(std::vector<uint8_t>& data, uint32_t width, uint32_t tx, uint32_t ty, uint8_t value) {
	for (uint32_t y = ty * FrameCensus::TileSize; y < (ty + 1) * FrameCensus::TileSize; y++) {
		for (uint32_t x = tx * FrameCensus::TileSize; x < (tx + 1) * FrameCensus::TileSize; x++) {
			std::memset(data.data() + (size_t {y} * width + x) * 4u, value, 3);
		}
	}
}

int main() {
	constexpr uint32_t Width  = 64;
	constexpr uint32_t Height = 32;
	auto               bright = Rgba8(Width, Height, 200);
	auto               stats  = FrameCensus::Analyze(vk::Format::eR8G8B8A8Unorm, Width, Height, bright);
	Check(stats.decoded && stats.tiles == 32 && stats.dark_tiles == 0 && stats.zero_tiles == 0, "bright image has no dark tiles");

	SetTile(bright, Width, 1, 1, 0);
	SetTile(bright, Width, 5, 2, 0);
	stats = FrameCensus::Analyze(vk::Format::eR8G8B8A8Unorm, Width, Height, bright);
	Check(stats.dark_tiles == 2, "two black tiles on a bright image are counted");

	const auto black = Rgba8(Width, Height, 0);
	stats            = FrameCensus::Analyze(vk::Format::eR8G8B8A8Unorm, Width, Height, black);
	Check(stats.dark_tiles == 0 && stats.zero_tiles == 32, "an all-black image counts zero tiles, not dark tiles");

	std::vector<float> floats(size_t {Width} * Height * 4u, 1.0f);
	floats[0] = std::numeric_limits<float>::quiet_NaN();
	floats[5] = std::numeric_limits<float>::infinity();
	const std::span<const uint8_t> bytes(reinterpret_cast<const uint8_t*>(floats.data()), floats.size() * sizeof(float));
	stats = FrameCensus::Analyze(vk::Format::eR32G32B32A32Sfloat, Width, Height, bytes);
	Check(stats.nan == 1 && stats.inf == 1, "NaN and Inf channels are counted");

	const auto picture = FrameCensus::MakePicture(vk::Format::eR32G32B32A32Sfloat, Width, Height, bytes);
	Check(picture.width == Width && picture.height == Height && picture.rgb.size() == size_t {Width} * Height * 3u,
	      "a small image keeps its size in the picture");
	Check(picture.rgb[0] == 255 && picture.rgb[1] == 0 && picture.rgb[2] == 255, "a NaN texel is magenta");
	Check(picture.rgb[3] == 0 && picture.rgb[4] == 255 && picture.rgb[5] == 255, "an Inf texel is cyan");

	const auto wide = FrameCensus::MakePicture(vk::Format::eR8G8B8A8Unorm, 1280, 8, Rgba8(1280, 8, 100));
	Check(wide.width <= FrameCensus::PictureMaxWidth && wide.width > 0, "a wide image is shrunk");

	Check(!FrameCensus::Due(0) && FrameCensus::Due(FrameCensus::FirstFrame) &&
	          !FrameCensus::Due(FrameCensus::FirstFrame + 1) &&
	          FrameCensus::Due(FrameCensus::FirstFrame + FrameCensus::FrameInterval),
	      "captures follow the schedule");

	{
		const FrameCensus::WriterScope scope("CS", 0xabcull);
		FrameCensus::NoteWritten(7);
	}
	FrameCensus::NoteWritten(8);
	Check(FrameCensus::WriterOf(7) == "CS_0000000000000abc" && FrameCensus::WriterOf(8) == "none",
	      "the writer is the shader in scope at the bind");
	const auto written = FrameCensus::TakeWritten();
	Check(written.size() == 2 && FrameCensus::TakeWritten().empty(), "written images are taken once");

	std::printf(g_failures == 0 ? "frame_census_tests: all passed\n" : "frame_census_tests: %d failed\n", g_failures);
	return g_failures == 0 ? 0 : 1;
}
