#include "graphics/host_gpu/renderer/cache/frameCensus.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <set>
#include <string>
#include <string_view>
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

static bool Has(const std::string& text, std::string_view part) {
	return text.find(part) != std::string::npos;
}

static void TestSchedule() {
	constexpr auto First = FrameCensus::FirstFrame;
	constexpr auto Step  = FrameCensus::FrameInterval;
	Check(!FrameCensus::IsCaptureFrame(0) && FrameCensus::IsCaptureFrame(First) && !FrameCensus::IsCaptureFrame(First + 1) &&
	          FrameCensus::IsCaptureFrame(First + Step),
	      "captures follow the schedule");
	Check(FrameCensus::IsCaptureFrame(First + Step * (FrameCensus::MaxCaptures - 1)) &&
	          !FrameCensus::IsCaptureFrame(First + Step * FrameCensus::MaxCaptures),
	      "captures end after the last one");
}

static void TestWriters() {
	FrameCensus::Recorder recorder;
	recorder.NoteWritten(1, 101);
	Check(recorder.EndFrame(FrameCensus::FirstFrame - 2).empty(), "a frame without a capture records nothing");
	recorder.NoteWritten(1, 101);
	Check(recorder.EndFrame(FrameCensus::FirstFrame - 1).empty(), "the frame before a capture records nothing");

	recorder.NoteWritten(7, 107, "clear");
	{
		const FrameCensus::WriterScope outer("PS", 0xaull);
		recorder.NoteWritten(7, 107);
		recorder.NoteWritten(9, 109);
		{
			const FrameCensus::WriterScope inner("CS", 0xbull);
			recorder.NoteWritten(7, 107);
			recorder.NoteWritten(7, 107, "clear");
		}
		recorder.NoteWritten(7, 107);
	}
	recorder.NoteWritten(8, 108);
	const auto written = recorder.EndFrame(FrameCensus::FirstFrame);
	Check(written.size() == 3 && written[0].index == 7 && written[1].index == 9 && written[2].index == 8,
	      "images come in the order of their first write");
	Check(FrameCensus::WriterList(written[0].writers) == "0:clear,1:PS_000000000000000a,3:CS_000000000000000b",
	      "each writer is listed once, by its first write");
	Check(FrameCensus::WriterName(written[0].last) == "PS_000000000000000a" && written[0].last.step == 5,
	      "the last writer is the last write, not the last new writer");
	Check(FrameCensus::WriterName(written[2].last) == "none", "a write outside every scope has no writer");
	recorder.NoteWritten(7, 107);
	Check(recorder.EndFrame(FrameCensus::FirstFrame + 1).empty(), "recording ends with the capture frame");

	(void)recorder.EndFrame(FrameCensus::FirstFrame - 1);
	{
		const FrameCensus::WriterScope scope("PS", 0xaull);
		recorder.NoteWritten(4, 204);
	}
	recorder.NoteWritten(5, 205, "clear");
	recorder.NoteCopied(5, 205, 204);
	recorder.NoteWritten(4, 206, "resolve");
	recorder.NoteCopied(6, 207, 999);
	const auto moved = recorder.EndFrame(FrameCensus::FirstFrame);
	Check(moved.size() == 4 && FrameCensus::WriterList(moved[1].writers) == "0:PS_000000000000000a,1:clear,2:copy",
	      "an image that takes over a content takes over its writers");
	Check(moved[2].index == 4 && moved[2].serial == 206 && FrameCensus::WriterList(moved[2].writers) == "3:resolve",
	      "a new image in a used slot starts without writers");
	Check(FrameCensus::WriterList(moved[3].writers) == "4:copy", "a copy of an image not written in the frame is only a copy");

	std::vector<FrameCensus::Writer> many;
	for (uint32_t i = 0; i < 100; i++) {
		many.push_back({.name = "PS", .hash = i + 1u, .step = i});
	}
	const auto list = FrameCensus::WriterList(many);
	Check(list.starts_with("0:PS_0000000000000001,1:") && list.ends_with(",99:PS_0000000000000064") && Has(list, ",+76,88:PS_"),
	      "a long list keeps its first and last writers and says how many it leaves out");
}

static FrameCensus::Shot MakeShot(uint32_t order, uint64_t size, vk::Format format = vk::Format::eR8G8B8A8Unorm) {
	FrameCensus::Shot shot;
	shot.address = 0x1000ull * (order + 1u);
	shot.format  = format;
	shot.order   = order;
	shot.size    = size;
	return shot;
}

static void TestPlan() {
	FrameCensus::Recorder          recorder;
	std::vector<FrameCensus::Shot> images;
	for (uint32_t i = 0; i < 7; i++) {
		images.push_back(MakeShot(i, 400));
	}
	images.push_back(MakeShot(7, 5000));
	std::set<uint32_t> seen;
	for (uint32_t capture = 0; capture < 3; capture++) {
		const auto plan = recorder.Plan(capture, images, 1300);
		Check(plan.shots.size() == 3 && plan.left.size() == 5 && plan.bytes <= 1300, "a capture stays within the byte limit");
		Check(plan.shots[0].order < plan.shots[1].order && plan.shots[1].order < plan.shots[2].order,
		      "read back images stay in frame order");
		for (const auto& shot: plan.shots) {
			seen.insert(shot.order);
		}
	}
	Check(seen.size() == 7 && !seen.contains(7), "images left by one capture come first in the next");

	const auto aligned = recorder.Plan(9, {MakeShot(20, 100), MakeShot(21, 120, vk::Format::eR32G32B32Sfloat), MakeShot(22, 64)}, 4096);
	Check(aligned.shots[0].offset == 0 && aligned.shots[1].offset == 144 && aligned.shots[2].offset == 272 && aligned.bytes == 336,
	      "offsets suit the copy alignment of each format");
}

static std::string ReadAll(const std::filesystem::path& path) {
	std::ifstream file(path, std::ios::binary);
	return {std::istreambuf_iterator<char>(file), {}};
}

static void TestAnalyst() {
	const auto root = std::filesystem::temp_directory_path() / "kyty_frame_census_test";
	std::filesystem::remove_all(root);
	const auto pixels = Rgba8(64, 64, 200);
	{
		FrameCensus::Analyst analyst(root);
		for (const uint64_t frame: {600ull, 1500ull}) {
			auto shot            = MakeShot(3, pixels.size());
			shot.width           = 64;
			shot.height          = 64;
			shot.written.last    = {.name = "CS", .hash = 0xb, .step = 5};
			shot.written.writers = {{.name = "clear", .step = 1}, shot.written.last};
			FrameCensus::Capture capture;
			capture.frame = frame;
			capture.shots = {shot};
			capture.left  = {MakeShot(4, 1)};
			capture.data  = pixels;
			Check(analyst.Claim() && !analyst.Claim(), "one capture is analysed at a time");
			analyst.Submit(std::move(capture));
			analyst.Finish();
		}
		const auto lines = ReadAll(analyst.Folder() / "census.txt");
		Check(lines.starts_with("[FRAME] ") && Has(lines, " build ") && Has(lines, " UTC\n"), "the file names its build and time");
		Check(Has(lines, "[FRAME] capture frame=600 images=1 left=1 other=0") && Has(lines, "[FRAME] capture frame=1500 images=1"),
		      "every capture is in the file of the run");
		Check(Has(lines, "[FRAME] left frame=600 image=0x0000005000"), "an image that was left is named");
		Check(Has(lines, "writer=CS_000000000000000b nan=0 inf=0 dark_tiles=0/64 zero_tiles=0") &&
		          Has(lines, " picture=f600_03_CS_000000000000000b_0000004000.png order=3 last_step=5 "
		                     "writers=1:clear,5:CS_000000000000000b\n"),
		      "an image line holds numbers, picture and writers");
		Check(std::filesystem::file_size(analyst.Folder() / "f600_03_CS_000000000000000b_0000004000.png") > 0,
		      "the picture is next to the lines");
	}
	std::filesystem::remove_all(root);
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

	TestSchedule();
	TestWriters();
	TestPlan();
	TestAnalyst();

	std::printf(g_failures == 0 ? "frame_census_tests: all passed\n" : "frame_census_tests: %d failed\n", g_failures);
	return g_failures == 0 ? 0 : 1;
}
