#include "graphics/host_gpu/renderer/cache/frameCensus.h"

#include <algorithm>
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

static std::span<const uint8_t> Bytes(const std::vector<float>& values) {
	return {reinterpret_cast<const uint8_t*>(values.data()), values.size() * sizeof(float)};
}

static bool Has(const std::string& text, std::string_view part) {
	return text.find(part) != std::string::npos;
}

static void TestFormats() {
	const auto decodes = [](vk::Format format, std::vector<uint8_t> texel, std::vector<double> expected) {
		std::array<double, 4> value {};
		uint32_t              channels = 0;
		Check(FrameCensus::DecodeTexel(format, texel.data(), value, channels) && channels == expected.size() &&
		          std::equal(expected.begin(), expected.end(), value.begin(), [](double a, double b) { return std::abs(a - b) < 1e-6; }),
		      vk::to_string(format).c_str());
	};
	decodes(vk::Format::eR8G8Unorm, {0, 255}, {0, 1});
	decodes(vk::Format::eR8G8B8A8Uint, {1, 2, 3, 255}, {1, 2, 3, 255});
	decodes(vk::Format::eR8G8B8A8Snorm, {0, 127, 129, 0}, {0, 1, -1, 0});
	decodes(vk::Format::eR16G16Unorm, {0xff, 0xff, 0, 0}, {1, 0});
	decodes(vk::Format::eR16G16B16A16Snorm, {0xff, 0x7f, 1, 0x80, 0, 0, 0, 0}, {1, -1, 0, 0});
	decodes(vk::Format::eR16G16Uint, {1, 1, 2, 0}, {257, 2});
	decodes(vk::Format::eR16G16B16A16Sfloat, {0, 0x3c, 0, 0xc0, 1, 0, 0xff, 0x7b}, {1, -2, 1.0 / (1 << 24), 65504});
	decodes(vk::Format::eR32G32Sint, {0xff, 0xff, 0xff, 0xff, 5, 0, 0, 0}, {-1, 5});
	decodes(vk::Format::eR32G32B32Sfloat, {0, 0, 0x80, 0x3f, 0, 0, 0, 0, 0, 0, 0, 0xc0}, {1, 0, -2});
	decodes(vk::Format::eA2B10G10R10UnormPack32, {0xff, 0x03, 0, 0xc0}, {1, 0, 0, 1});
	decodes(vk::Format::eB10G11R11UfloatPack32, {0xc0, 0x03, 0, 0x80}, {1, 0, 2});
	decodes(vk::Format::eB8G8R8A8Unorm, {255, 0, 0, 255}, {0, 0, 1, 1});
	decodes(vk::Format::eA2R10G10B10UnormPack32, {0xff, 0x03, 0, 0xc0}, {0, 0, 1, 1});
	const std::vector<uint8_t> mask {1, 0, 0xab, 2, 3, 0, 4, 0, 0, 0, 0xff, 0xff};
	Check(FrameCensus::RawTexels(vk::Format::eR16Uint, {3, 2, 1}, mask) == "0001 02ab 0003\n0004 0000 ffff\n", "raw texels are numbers in rows");
	Check(FrameCensus::RawTexels(vk::Format::eR16G16Uint, {1, 2, 1}, mask) == "02ab0001\n00040003\n", "a raw texel is one number, its first channel last");
}

static void TestStatistics() {
	constexpr uint32_t Width  = 64;
	constexpr uint32_t Height = 32;
	auto               bright = Rgba8(Width, Height, 200);
	auto               stats  = FrameCensus::Analyze(vk::Format::eR8G8B8A8Unorm, Width, Height, bright);
	Check(stats.decoded && stats.texels == 2048 && stats.tiles == 32 && stats.dark_tiles == 0 && stats.zero_tiles == 0, "bright image has no dark tiles");

	SetTile(bright, Width, 1, 1, 0);
	SetTile(bright, Width, 5, 2, 0);
	stats = FrameCensus::Analyze(vk::Format::eR8G8B8A8Unorm, Width, Height, bright);
	Check(stats.dark_tiles == 2 && stats.zero == 0, "two black tiles on a bright image are counted");

	stats = FrameCensus::Analyze(vk::Format::eR8G8B8A8Unorm, Width, Height, Rgba8(Width, Height, 0));
	Check(stats.dark_tiles == 0 && stats.zero_tiles == 32 && stats.zero == 2048, "an all-black image counts zero tiles, not dark tiles");

	std::vector<float> floats(size_t {Width} * Height * 4u, 1.0f);
	floats[0] = floats[1] = std::numeric_limits<float>::quiet_NaN();
	floats[5]             = std::numeric_limits<float>::infinity();
	stats                 = FrameCensus::Analyze(vk::Format::eR32G32B32A32Sfloat, Width, Height, Bytes(floats));
	Check(stats.nan == 1 && stats.inf == 1 && stats.zero == 0 && stats.mean[0] == 1.0, "texels with NaN and Inf are counted and left out of the mean");
	Check(!FrameCensus::Analyze(vk::Format::eBc7UnormBlock, 4, 4, Rgba8(4, 4, 0)).decoded, "a format without a decoder has no numbers");

	std::vector<float> rows(size_t {16} * 20, 1.0f);
	for (uint32_t y = 3; y < 20; y += 8) {
		std::fill_n(rows.begin() + y * 16, 4, 0.0f);
	}
	stats = FrameCensus::Analyze(vk::Format::eR32Sfloat, 16, 20, Bytes(rows), 1);
	Check(stats.zero == 12 && stats.zero_rows[3] == 0.25 && stats.zero_rows[2] == 0.0 && stats.zero_rows[7] == 0.0, "zero texels are shared out by y mod 8");
}

static std::vector<double> Grid(uint32_t width, uint32_t height, double value) {
	return std::vector<double>(size_t {width} * height, value);
}

static void TestBands() {
	constexpr uint32_t Width  = 160;
	constexpr uint32_t Height = 96;
	const auto         darken = [](std::vector<double>& values, uint32_t y, uint32_t x0, uint32_t x1) {
        std::fill(values.begin() + y * Width + x0, values.begin() + y * Width + x1, 0.01);
	};
	auto banded = Grid(Width, Height, 1.0);
	for (uint32_t y = 0; y < Height; y++) {
		if (y % 16 >= 5 && y % 16 <= 7) {
			darken(banded, y, (y * 37) % 100, (y * 37) % 100 + 50);
		}
	}
	const auto found = FrameCensus::FindBands(banded, Width, Height);
	Check(found.spread > 0.25 && found.spread < 0.4 && found.row >= 5 && found.row <= 7 && found.period == 16, "dark runs on rows of one phase are bands");

	auto narrow = Grid(Width, 40, 1.0);
	for (uint32_t y = 2; y < 40; y += 8) {
		darken(narrow, y, (y * 37) % 100, (y * 37) % 100 + 50);
	}
	const auto half = FrameCensus::FindBands(narrow, Width, 40);
	Check(half.spread > 0.25 && half.row == 2 && half.period == 8, "a small volume shows them every 8 rows");

	auto object = Grid(Width, Height, 1.0);
	for (uint32_t y = 20; y < 40; y++) {
		darken(object, y, 30, 110);
	}
	Check(FrameCensus::FindBands(object, Width, Height).spread < 0.02, "one dark object is no band");

	auto scattered = Grid(Width, Height, 1.0);
	for (uint32_t i = 0; i < 2000; i++) {
		scattered[(size_t {i} * 7919) % scattered.size()] = 0.0;
	}
	Check(FrameCensus::FindBands(scattered, Width, Height).spread < FrameCensus::BandSpread, "scattered dark texels are no bands");

	auto sparse = Grid(Width, Height, 0.0);
	for (uint32_t y = 0; y < Height; y++) {
		if (y % 16 < 3) {
			std::fill_n(sparse.begin() + y * Width, Width, 1.0);
		}
	}
	Check(FrameCensus::FindBands(sparse, Width, Height).spread == 0.0, "bright rows on black are no dark bands");

	auto empty = Grid(Width, Height, 0.0);
	for (uint32_t y = 40; y < 60; y++) {
		std::fill_n(empty.begin() + y * Width + 60, 10, y % 2 == 0 ? 1.0 : 0.1);
	}
	Check(FrameCensus::FindBands(empty, Width, Height).spread == 0.0, "a small object in an empty image is not judged");
	Check(FrameCensus::FindBands(banded, Width, 31).spread == 0.0, "fewer than four periods are not judged");

	std::vector<float> texels(banded.begin(), banded.end());
	std::vector<float> alpha;
	for (const auto texel: texels) {
		alpha.insert(alpha.end(), {1.0f, 1.0f, 1.0f, texel});
	}
	Check(FrameCensus::Analyze(vk::Format::eR32G32B32A32Sfloat, Width, Height, Bytes(alpha), 1).bands.spread == found.spread, "bands in one channel are found");
}

static void TestOutside() {
	constexpr auto     Format = vk::Format::eR32Sfloat;
	std::vector<float> above;
	for (uint32_t i = 0; i < 7 * 4; i++) {
		above.push_back(static_cast<float>(i));
	}
	const vk::Extent3D large {7, 4, 1};
	const vk::Extent3D small {3, 2, 1};
	std::vector<float> lowest {0, 2, 4, 14, 16, 18};
	Check(FrameCensus::CountOutside(Format, large, Bytes(above), small, Bytes(lowest)) == 0, "a level of the lowest values follows from the one above");
	std::vector<float> highest {8, 10, 13, 22, 24, 27};
	Check(FrameCensus::CountOutside(Format, large, Bytes(above), small, Bytes(highest)) == 0, "the last texel of an odd size covers three");
	highest[4] = 0.0f;
	lowest[2]  = std::numeric_limits<float>::quiet_NaN();
	Check(FrameCensus::CountOutside(Format, large, Bytes(above), small, Bytes(highest)) == 1, "a wrong zero is outside");
	Check(FrameCensus::CountOutside(Format, large, Bytes(above), small, Bytes(lowest)) == 1, "a NaN out of finite values is outside");
	above[4] = std::numeric_limits<float>::quiet_NaN();
	Check(FrameCensus::CountOutside(Format, large, Bytes(above), small, Bytes(lowest)) == 0, "a NaN out of a NaN is not");

	std::vector<float> volume {1, 1, 1, 1, 5, 5, 5, 5};
	Check(FrameCensus::CountOutside(Format, {2, 2, 2}, Bytes(volume), {1, 1, 1}, Bytes({5})) == 0 &&
	          FrameCensus::CountOutside(Format, {2, 2, 2}, Bytes(volume), {1, 1, 1}, Bytes({6})) == 1,
	      "a texel of a volume covers two slices");
}

static std::array<uint8_t, 3> Pixel(const FrameCensus::Picture& picture, uint32_t x, uint32_t y) {
	const auto* rgb = picture.rgb.data() + (size_t {y} * picture.width + x) * 3u;
	return {rgb[0], rgb[1], rgb[2]};
}

static void TestPictures() {
	using Rgb                  = std::array<uint8_t, 3>;
	constexpr auto     Format  = vk::Format::eR32G32Sfloat;
	const vk::Extent3D extent {640, 4, 1};
	std::vector<float> values(size_t {640} * 4 * 2, 0.0f);
	values[1]     = 1.0f;                                    // (0, 1) at 0,0
	values[4]     = std::numeric_limits<float>::infinity();  // at 2,0
	values[8 + 2] = std::numeric_limits<float>::quiet_NaN(); // at 5,0, beside the one the picture shows
	const auto picture = FrameCensus::MakePicture(Format, extent, Bytes(values));
	const auto marks   = FrameCensus::MakeMarks(Format, extent, Bytes(values));
	Check(picture.width == 320 && picture.height == 2 && marks.width == 320 && marks.height == 2, "a wide image is shrunk");
	Check(Pixel(picture, 0, 0) == Rgb {0, 255, 255} && Pixel(marks, 0, 0) == Rgb {0, 0, 0}, "a two-channel image that holds 0 and 1 has no mark");
	Check(Pixel(picture, 1, 0) == Rgb {255, 0, 0} && Pixel(marks, 1, 0) == Rgb {0, 0, 255}, "an Inf is blue in the marks");
	Check(Pixel(marks, 2, 0) == Rgb {255, 0, 0}, "a NaN between the texels of the picture is red in the marks");

	std::vector<uint8_t> volume;
	for (uint8_t z = 0; z < 10; z++) {
		volume.insert(volume.end(), 4, static_cast<uint8_t>(z * 10));
	}
	const auto slices = FrameCensus::MakePicture(vk::Format::eR8Unorm, {2, 2, 10}, volume);
	const auto first  = FrameCensus::MakePicture(vk::Format::eR8Unorm, {2, 2, 1}, volume);
	Check(slices.width == 8 && slices.height == 2 && first.width == 2, "a volume shows four slices side by side");
	Check(Pixel(slices, 1, 1)[0] == 0 && Pixel(slices, 2, 0)[0] < Pixel(slices, 4, 0)[0] && Pixel(slices, 4, 0)[0] < Pixel(slices, 7, 1)[0], "the slices go from the first to the last");
	const auto last = FrameCensus::MakePicture(vk::Format::eR8Unorm, {2, 2, 1}, std::span {volume}.subspan(36));
	Check(Pixel(slices, 7, 1) == Pixel(last, 0, 0), "the last slice is the last one of the volume");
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

static FrameCensus::UsedImage MakeImage(uint32_t index, uint64_t serial, uint32_t width = 64, uint32_t height = 64) {
	FrameCensus::UsedImage image;
	image.index   = index;
	image.serial  = serial;
	image.address = 0x1000ull * serial;
	image.format  = vk::Format::eR8G8B8A8Unorm;
	image.extent  = vk::Extent3D {width, height, 1};
	return image;
}

static const FrameCensus::UsedImage& Find(const FrameCensus::FrameUse& use, uint64_t serial) {
	return *std::find_if(use.images.begin(), use.images.end(), [serial](const auto& image) { return image.serial == serial; });
}

static std::string WritersOf(const FrameCensus::FrameUse& use, uint64_t serial) {
	return FrameCensus::WriterList(FrameCensus::Writers(use, Find(use, serial)));
}

static void TestWriters() {
	const auto            a = MakeImage(1, 0xa);
	const auto            b = MakeImage(2, 0xb);
	const auto            c = MakeImage(3, 0xc);
	const auto            d = MakeImage(4, 0xd);
	FrameCensus::Recorder recorder;
	recorder.NoteWritten(a);
	Check(!recorder.Recording() && recorder.EndFrame(FrameCensus::FirstFrame - 2).images.empty(), "a frame without a capture records nothing");
	recorder.NoteWritten(a);
	Check(recorder.EndFrame(FrameCensus::FirstFrame - 1).images.empty() && recorder.Recording(), "the frame before a capture records nothing");

	recorder.NoteWritten(a, "clear");
	{
		const FrameCensus::WriterScope draw("PS", 0x1);
		recorder.NoteRead(d);
		recorder.NoteWritten(b, "clear");
		recorder.NoteWritten(b);
		recorder.NoteWritten(c);
	}
	{
		const FrameCensus::WriterScope dispatch("CS", 0x2);
		recorder.NoteWritten(a);
		recorder.NoteRead(b);
		recorder.NoteRead(a);
		recorder.NoteWritten(a);
	}
	{
		const FrameCensus::WriterScope draw("PS", 0x1);
		recorder.NoteRead(c);
		recorder.NoteHeapRead();
		recorder.NoteWritten(b);
	}
	recorder.NoteRead(d);
	recorder.NoteWritten(d);
	const auto use = recorder.EndFrame(FrameCensus::FirstFrame);
	Check(use.passes.size() == 6 && use.images.size() == 4, "a draw or dispatch is one pass, whatever it binds");
	Check(Find(use, 0xa).order == 0 && Find(use, 0xc).order == 1 && Find(use, 0xb).order == 2 && Find(use, 0xd).order == 3, "written images are numbered by their first write");
	Check(WritersOf(use, 0xa) == "0:clear,3:CS_0000000000000002" && WritersOf(use, 0xc) == "1:PS_0000000000000001", "each writer is listed once, with its first pass");
	Check(Find(use, 0xb).writes == std::vector<uint32_t> {2, 1, 4} && WritersOf(use, 0xb) == "2:clear,1:PS_0000000000000001", "a clear comes before the draw that needs it");
	Check(WritersOf(use, 0xd) == "5:none", "a write outside every scope has no shader");

	const auto dispatch = FrameCensus::Writers(use, Find(use, 0xa)).back();
	Check(FrameCensus::ReadList(use, dispatch) == "0x000000b000#2,0x000000a000#0" && dispatch.passes == 1, "a dispatch lists what it read, also the image it wrote");
	const auto draws = FrameCensus::Writers(use, Find(use, 0xb)).back();
	Check(draws.passes == 2 && FrameCensus::ReadList(use, draws) == "0x000000d000#3,0x000000c000#1,heap", "a writer has the reads of all its passes");
	recorder.NoteWritten(a);
	Check(recorder.EndFrame(FrameCensus::FirstFrame + 1).images.empty(), "recording ends with the capture frame");

	(void)recorder.EndFrame(FrameCensus::FirstFrame - 1);
	auto volume   = MakeImage(9, 0x9, 32, 16);
	volume.volume = true;
	volume.extent = vk::Extent3D {32, 16, 8};
	{
		const FrameCensus::WriterScope scope("CS", 0x3);
		recorder.NoteRead(volume);
		recorder.NoteWritten(a);
	}
	recorder.NoteCopied(MakeImage(1, 0xe), a);
	const auto moved = recorder.EndFrame(FrameCensus::FirstFrame);
	Check(Find(moved, 0xa).index == Find(moved, 0xe).index && WritersOf(moved, 0xa) == "0:CS_0000000000000003" && WritersOf(moved, 0xe) == "1:copy", "a new image in a used slot starts without writers");
	Check(FrameCensus::ReadList(moved, FrameCensus::Writers(moved, Find(moved, 0xe)).front()) == "0x000000a000#0", "a copy leads to its source");
	Check(FrameCensus::ReadList(moved, FrameCensus::Writers(moved, Find(moved, 0xa)).front()) == "0x0000009000:32x16x8:R8G8B8A8Unorm", "an image the frame only read is described");

	std::vector<FrameCensus::Writer> many;
	for (uint32_t i = 0; i < 100; i++) {
		many.push_back({.name = "PS", .hash = i + 1u, .step = i});
	}
	const auto list = FrameCensus::WriterList(many);
	Check(list.starts_with("0:PS_0000000000000001,1:") && list.ends_with(",99:PS_0000000000000064") && Has(list, ",11:PS_000000000000000c,+76,88:PS_"),
	      "a long list keeps its first and last writers and says how many it leaves out");
}

static FrameCensus::FrameUse Written(std::vector<FrameCensus::UsedImage> images) {
	FrameCensus::FrameUse use;
	use.passes.resize(images.size());
	for (uint32_t i = 0; i < images.size(); i++) {
		images[i].writes = {i};
		images[i].order  = i;
	}
	use.images = std::move(images);
	return use;
}

static void TestPlan() {
	FrameCensus::Recorder               recorder;
	std::vector<FrameCensus::UsedImage> images;
	for (uint32_t i = 0; i < 7; i++) {
		images.push_back(MakeImage(i, i + 1, 10, 10));
	}
	images.push_back(MakeImage(7, 8, 100, 100));
	std::set<uint32_t> seen;
	for (uint32_t capture = 0; capture < 3; capture++) {
		const auto plan = recorder.Plan(capture, Written(images), 1300);
		Check(plan.shots.size() == 3 && plan.left.size() == 5 && plan.bytes <= 1300, "a capture stays within the byte limit");
		Check(plan.shots[0].image < plan.shots[1].image && plan.shots[1].image < plan.shots[2].image, "read back images stay in frame order");
		for (const auto& shot: plan.shots) {
			seen.insert(shot.image);
		}
	}
	Check(seen.size() == 7 && !seen.contains(7), "images left by one capture come first in the next");

	auto unread   = MakeImage(0, 20);
	unread.unread = "depth";
	auto only_read = Written({MakeImage(1, 21), unread});
	only_read.images[0].writes.clear();
	Check(recorder.Plan(0, only_read, 1 << 20).shots.empty(), "images that were only read or cannot be read back take no bytes");

	auto wide   = MakeImage(1, 31, 10, 3);
	wide.format = vk::Format::eR32G32B32Sfloat;
	const auto aligned = recorder.Plan(9, Written({MakeImage(0, 30, 5, 5), wide, MakeImage(2, 32, 4, 4)}), 4096);
	Check(aligned.shots[0].offset == 0 && aligned.shots[1].offset == 144 && aligned.shots[2].offset == 512 && aligned.bytes == 576, "offsets suit the copy alignment of each format");
}

static void TestDetails() {
	constexpr uint64_t                  Limit = 100000;
	FrameCensus::Recorder               recorder;
	std::vector<FrameCensus::UsedImage> images;
	for (uint32_t i = 0; i < 10; i++) {
		images.push_back(MakeImage(i, i + 1, 100, 60));
	}
	auto mips     = MakeImage(10, 11, 40, 10);
	mips.levels   = 6;
	auto volume   = MakeImage(11, 12);
	volume.volume = true;
	volume.extent = vk::Extent3D {16, 16, 5};
	volume.levels = 2;
	auto huge     = volume;
	huge.serial   = 13;
	huge.address  = 0xd000;
	huge.extent   = vk::Extent3D {64, 32, 6};
	huge.levels   = 1;
	images.insert(images.end(), {mips, volume, huge});
	for (uint32_t capture = 0; capture < 4; capture++) {
		const auto plan   = recorder.Plan(capture, Written(images), Limit);
		uint32_t   levels = 0;
		uint32_t   slices = 0;
		uint32_t   full   = 0;
		for (const auto& shot: plan.shots) {
			levels += shot.image == 10 ? 1u : 0u;
			slices += shot.image == 11 ? shot.extent.depth : 0u;
			full += shot.image < 10 ? 1u : 0u;
		}
		Check(levels == 6 && slices == 5 + 2, "every capture has all mips and slices of the small images");
		Check(full >= 1 && plan.bytes <= Limit, "full-size images still get bytes");
	}
	const auto plan  = recorder.Plan(9, Written({mips}), Limit);
	const auto third = plan.shots[3];
	Check(third.level == 3 && third.extent == vk::Extent3D {5, 1, 1} && third.size == 20, "a mip has its own extent and size");
}

static std::string ReadAll(const std::filesystem::path& path) {
	std::ifstream file(path, std::ios::binary);
	return {std::istreambuf_iterator<char>(file), {}};
}

static void TestAnalyst() {
	const auto root = std::filesystem::temp_directory_path() / "kyty_frame_census_test";
	std::filesystem::remove_all(root);
	{
		std::vector<float> values(size_t {64} * 64 + 32 * 32, 2.0f);
		values[64 * 64 + 5] = 0.0f; // a texel of the second level that does not follow from the first
		std::vector<float> volume(size_t {20} * 16 * 3, 0.5f);
		std::fill_n(volume.begin(), 20 * 16, std::numeric_limits<float>::quiet_NaN());
		std::fill_n(volume.begin() + 20 * 16, 20, 0.0f);

		auto pyramid   = MakeImage(0, 4);
		pyramid.format = vk::Format::eR32Sfloat;
		pyramid.levels = 2;
		auto fog       = MakeImage(1, 5);
		fog.format     = vk::Format::eR32Sfloat;
		fog.volume     = true;
		fog.extent     = vk::Extent3D {20, 16, 3};
		auto depth     = MakeImage(2, 6);
		depth.unread   = "depth";

		FrameCensus::Analyst analyst(root);
		for (const uint64_t frame: {600ull, 1500ull}) {
			FrameCensus::Recorder recorder;
			(void)recorder.EndFrame(FrameCensus::FirstFrame - 1);
			{
				const FrameCensus::WriterScope scope("CS", 0xb);
				recorder.NoteWritten(pyramid);
			}
			{
				const FrameCensus::WriterScope scope("CS", 0xc);
				recorder.NoteRead(pyramid);
				recorder.NoteWritten(fog);
			}
			recorder.NoteWritten(depth, "clear");
			auto                 capture = recorder.Plan(frame, recorder.EndFrame(FrameCensus::FirstFrame), 1 << 20);
			std::vector<uint8_t> data(capture.bytes);
			for (const auto& shot: capture.shots) {
				const auto* source = shot.image == 0 ? values.data() + (shot.level == 0 ? 0 : 64 * 64) : volume.data();
				std::memcpy(data.data() + shot.offset, source, shot.size);
			}
			capture.data = data;
			capture.left = {{.image = 0, .level = 1, .extent = vk::Extent3D {32, 32, 1}, .size = 4096}};
			Check(analyst.Claim() && !analyst.Claim(), "one capture is analysed at a time");
			analyst.Submit(std::move(capture));
			analyst.Finish();
		}
		const auto lines = ReadAll(analyst.Folder() / "census.txt");
		Check(lines.starts_with("[FRAME] ") && Has(lines, " build ") && Has(lines, " UTC\n"), "the file names its build and time");
		Check(Has(lines, "[FRAME] capture frame=600 images=3 shots=3 left=1 passes=3 bytes=") && Has(lines, "[FRAME] capture frame=1500 images=3"),
		      "every capture is in the file of the run");
		Check(Has(lines, "[FRAME] unread frame=600 image=0x0000006000 64x64 R8G8B8A8Unorm level=0/1 layers=1 writer=clear reason=depth order=2 last_step=2 pending=none writers=2:clear\n") &&
		          Has(lines, "[FRAME] unread frame=600 image=0x0000004000 32x32 R32Sfloat level=1/2 layers=1 writer=CS_000000000000000b reason=bytes "),
		      "what was not read back is named with the reason");
		Check(Has(lines, "[FRAME] frame=600 image=0x0000004000 64x64 R32Sfloat level=0/2 layers=1 writer=CS_000000000000000b texels=4096 nan=0 inf=0 zero=0 "
		                 "dark_tiles=0/64 zero_tiles=0 bands=0.00@0/16 banded=0/1 outside=none c0=2/2/2 "
		                 "picture=f600_00_CS_000000000000000b_0000004000.png marks=none order=0 last_step=0 pending=none writers=0:CS_000000000000000b\n"),
		      "an image line holds numbers, picture and writers");
		Check(Has(lines, "image=0x0000004000 32x32 R32Sfloat level=1/2 layers=1 writer=CS_000000000000000b texels=1024 nan=0 inf=0 zero=1 ") &&
		          Has(lines, " outside=1 c0=0/1.998/2 picture=f600_00_CS_000000000000000b_0000004000_m1.png "),
		      "a mip has a line and a picture of its own");
		Check(Has(lines, "image=0x0000005000 20x16x3 R32Sfloat level=0/1 layers=1 writer=CS_000000000000000c texels=960 nan=320 inf=0 zero=20 dark_tiles=20/960 zero_tiles=20 ") &&
		          Has(lines, " banded=0/3 outside=none c0=0/0.4844/0.5 picture=f600_01_CS_000000000000000c_0000005000_slices.png "
		                     "marks=f600_01_CS_000000000000000c_0000005000_slices_marks.png order=1 "),
		      "a volume has one line for all slices");
		Check(Has(lines, "[FRAME] slice frame=600 image=0x0000005000 order=1 level=0 z=1 nan=0 inf=0 zero=20 zero_rows=0.50/0.00/0.00/0.00/0.00/0.00/0.00/0.00 bands=0.00@0/16 c0=0/0.4688/0.5\n") &&
		          Has(lines, " z=0 nan=320 inf=0 zero=0 ") && Has(lines, " z=2 nan=0 inf=0 zero=0 ") && !Has(lines, " z=3 "),
		      "each slice has a line");
		const auto texels = ReadAll(analyst.Folder() / "texels.txt");
		Check(Has(texels, "[TEXELS] frame=600 image=0x0000004000 32x32 R32Sfloat level=1/2 layers=1 writer=CS_000000000000000b order=0\n"
		                  "40000000 40000000 40000000 40000000 40000000 00000000 40000000 ") &&
		          Has(texels, "image=0x0000004000 64x64 ") && !Has(texels, "0x0000005000"),
		      "small levels are written out, volumes are not");
		Check(Has(lines, "[FRAME] writer frame=600 image=0x0000005000 order=1 step=1 CS_000000000000000c passes=1 reads=0x0000004000#0\n"), "a writer line leads to what it read");
		for (const auto* name: {"f600_00_CS_000000000000000b_0000004000.png", "f600_00_CS_000000000000000b_0000004000_m1.png", "f600_01_CS_000000000000000c_0000005000_slices.png",
		                        "f600_01_CS_000000000000000c_0000005000_slices_marks.png"}) {
			Check(std::filesystem::exists(analyst.Folder() / name), "the pictures are next to the lines");
		}
	}
	std::filesystem::remove_all(root);
}

void TestMeshLines() {
	using namespace FrameCensus;
	// Fast launch: one group per primitive of three vertices.
	const MeshDraw list {.ms = 0xa, .ps = 0xb, .records = 4, .packet_records = 4, .read_back = 4, .index_limit = 0, .primitive_size = 3, .group_step = 3, .max_groups = 65535,
	                     .max_instances = 65535, .max_total = 4194304};
	const auto     launch = [](const MeshDraw& draw, uint32_t count, uint32_t instances, uint32_t first = 0) {
		return LaunchMeshRecord(draw, std::array {count, instances, first});
	};
	const auto is = [](const MeshLaunch& got, uint32_t count, uint32_t groups, bool split, bool dropped) {
		return got.count == count && got.groups == groups && got.split == split && got.dropped == dropped;
	};
	Check(is(launch(list, 65535 * 3, 1), 65535 * 3, 65535, false, false) && is(launch(list, 65536 * 3, 1), 65536 * 3, 65536, true, false), "one group over the axis limit splits");
	Check(is(launch(list, 3, 65536), 3, 1, true, false) && is(launch(list, 3, 65535), 3, 1, false, false), "one instance over the axis limit splits");
	Check(is(launch(list, 6, 2097152), 6, 2, true, false) && is(launch(list, 6, 2097153), 6, 2, true, true), "a record is dropped only past the total limit");
	Check(is(launch(list, 65535 * 3, 65), 65535 * 3, 65535, false, true), "the total limit counts without a split too");
	Check(is(launch(list, 2, 70000), 2, 0, false, false) && is(launch(list, 65536 * 3, 0), 65536 * 3, 65536, false, false), "an empty record is neither split nor dropped");
	Check(is(launch(list, UINT32_MAX, UINT32_MAX), UINT32_MAX, UINT32_MAX / 3, true, true), "the product does not wrap in 32 bits");
	auto indexed        = list;
	indexed.indexed     = true;
	indexed.index_limit = 9;
	Check(is(launch(indexed, 9, 1, 3), 6, 2, false, false) && is(launch(indexed, 9, 1, 12), 0, 0, false, false), "indices past the index buffer are not read");

	auto single           = list;
	single.cpu            = true;
	single.first_record   = 7;
	single.records        = 1;
	single.packet_records = 9;
	single.place          = 4;
	single.read_back      = 1;
	auto unread           = list;
	unread.place          = 5;
	unread.read_back      = 0;
	const std::array                draws {list, single, unread};
	const std::array<uint32_t, 15> records {3, 1, 0, 3, 0, 0, 3, 65536, 0, 6, 2097153, 0, 6, 5, 0};
	const auto                      lines = MeshLines(600, draws, records);
	Check(lines.size() == 6 && lines[0] == "[MESHTASK] frame=600 draws=3 records=9 cpu=1 unread=4 empty=1 split=2 dropped=1 max_groups=2 max_instances=2097153 lines=5 cut=0\n",
	      "the summary counts every record");
	Check(lines[1] == "[MESHTASK] frame=600 ms=000000000000000a ps=000000000000000b path=task record=3/4 count=6 instances=2097153 groups=2 limit=65535,65535,4194304 split=1 dropped=1\n" &&
	          Has(lines[2], " record=2/4 count=3 instances=65536 groups=1 ") && Has(lines[2], " split=1 dropped=0\n") && Has(lines[3], " path=cpu record=7/9 count=6 instances=5 ") &&
	          Has(lines[4], " record=0/4 ") && Has(lines[5], " record=1/4 count=3 instances=0 "),
	      "dropped and split records come first, then the largest");
	auto many             = list;
	many.records          = 100;
	many.packet_records   = 100;
	many.read_back        = 100;
	const auto cut        = MeshLines(600, std::span {&many, 1}, std::vector<uint32_t>(300, 3));
	Check(cut.size() == MaxMeshLines + 1 && Has(cut[0], " records=100 ") && Has(cut[0], " lines=64 cut=36\n"), "the lines are cut and the summary says so");
	Check(MeshLines(1500, {}, {}).size() == 1, "a frame without such draws has its summary");
}

int main() {
	TestFormats();
	TestStatistics();
	TestBands();
	TestOutside();
	TestPictures();
	TestSchedule();
	TestWriters();
	TestPlan();
	TestDetails();
	TestAnalyst();
	TestMeshLines();

	std::printf(g_failures == 0 ? "frame_census_tests: all passed\n" : "frame_census_tests: %d failed\n", g_failures);
	return g_failures == 0 ? 0 : 1;
}
