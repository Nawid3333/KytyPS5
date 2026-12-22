#include "graphics/host_gpu/renderer/cache/frameCensus.h"

#include "common/alignment.h"
#include "common/assert.h"
#include "common/logging/log.h"
#include "kytyGitVersion.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <ctime>
#include <fmt/chrono.h>
#include <fmt/format.h>
#include <limits>
#include <numeric>
#include <vulkan/vulkan_format_traits.hpp>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#define STB_IMAGE_WRITE_STATIC
#define STBIWDEF static inline
#define STBI_WRITE_NO_STDIO
#include "stb_image_write.h"

namespace Libs::Graphics::FrameCensus {

namespace {

thread_local const char* g_stage = nullptr;
thread_local uint64_t    g_hash  = 0;

[[nodiscard]] float HalfToFloat(uint16_t h) {
	const uint32_t sign = (h >> 15u) & 1u;
	const uint32_t exp  = (h >> 10u) & 0x1fu;
	const uint32_t mant = h & 0x3ffu;
	float          v    = 0.0f;
	if (exp == 0) {
		v = std::ldexp(static_cast<float>(mant), -24);
	} else if (exp == 31) {
		v = mant != 0 ? std::numeric_limits<float>::quiet_NaN()
		              : std::numeric_limits<float>::infinity();
	} else {
		v = std::ldexp(static_cast<float>(mant | 0x400u), static_cast<int>(exp) - 25);
	}
	return sign != 0 ? -v : v;
}

[[nodiscard]] float SmallFloat(uint32_t bits, uint32_t mantissa_bits) {
	const uint32_t exp  = bits >> mantissa_bits;
	const uint32_t mant = bits & ((1u << mantissa_bits) - 1u);
	if (exp == 0) {
		return std::ldexp(static_cast<float>(mant), -14 - static_cast<int>(mantissa_bits));
	}
	if (exp == 31) {
		return mant != 0 ? std::numeric_limits<float>::quiet_NaN()
		                 : std::numeric_limits<float>::infinity();
	}
	return std::ldexp(static_cast<float>(mant | (1u << mantissa_bits)),
	                  static_cast<int>(exp) - 15 - static_cast<int>(mantissa_bits));
}

[[nodiscard]] double Brightness(const std::array<double, 4>& value, uint32_t channels) {
	const uint32_t used = std::min(channels, 3u);
	double         sum  = 0.0;
	for (uint32_t c = 0; c < used; c++) {
		sum += std::abs(value[c]);
	}
	return used == 0 ? 0.0 : sum / used;
}

[[nodiscard]] uint8_t ToByte(double value) {
	const double mapped = value <= 0.0 ? 0.0 : value / (1.0 + value) * 2.0;
	return static_cast<uint8_t>(std::clamp(mapped, 0.0, 1.0) * 255.0 + 0.5);
}

void WritePng(const std::filesystem::path& path, const Picture& picture) {
	std::vector<uint8_t> bytes;
	stbi_write_png_to_func(
	    [](void* context, void* data, int size) {
		    auto*       out   = static_cast<std::vector<uint8_t>*>(context);
		    const auto* begin = static_cast<const uint8_t*>(data);
		    out->insert(out->end(), begin, begin + size);
	    },
	    &bytes, static_cast<int>(picture.width), static_cast<int>(picture.height), 3,
	    picture.rgb.data(), static_cast<int>(picture.width * 3u));
	std::ofstream(path, std::ios::binary)
	    .write(reinterpret_cast<const char*>(bytes.data()),
	           static_cast<std::streamsize>(bytes.size()));
}

} // namespace

bool DecodeTexel(vk::Format format, const uint8_t* texel, std::array<double, 4>& out,
                 uint32_t& channels) {
	const auto u8  = [&](int i) { return texel[i] / 255.0; };
	const auto u16 = [&](int i) {
		uint16_t v;
		std::memcpy(&v, texel + 2 * i, 2);
		return v;
	};
	const auto u32 = [&](int i) {
		uint32_t v;
		std::memcpy(&v, texel + 4 * i, 4);
		return v;
	};
	switch (format) {
		case vk::Format::eR8Unorm:
			channels = 1;
			out[0]   = u8(0);
			return true;
		case vk::Format::eR8Uint:
			channels = 1;
			out[0]   = texel[0];
			return true;
		case vk::Format::eR8G8Unorm:
			channels = 2;
			out      = {u8(0), u8(1)};
			return true;
		case vk::Format::eR8G8B8A8Unorm:
		case vk::Format::eR8G8B8A8Srgb:
		case vk::Format::eB8G8R8A8Unorm:
		case vk::Format::eB8G8R8A8Srgb:
			channels = 4;
			out      = {u8(0), u8(1), u8(2), u8(3)};
			return true;
		case vk::Format::eR8G8B8A8Snorm:
			channels = 4;
			for (int i = 0; i < 4; i++)
				out[i] = static_cast<int8_t>(texel[i]) / 127.0;
			return true;
		case vk::Format::eA2B10G10R10UnormPack32:
		case vk::Format::eA2R10G10B10UnormPack32: {
			const auto v = u32(0);
			channels     = 4;
			out          = {(v & 0x3ffu) / 1023.0, ((v >> 10u) & 0x3ffu) / 1023.0,
			                ((v >> 20u) & 0x3ffu) / 1023.0, (v >> 30u) / 3.0};
			return true;
		}
		case vk::Format::eB10G11R11UfloatPack32: {
			const auto v = u32(0);
			channels     = 3;
			out          = {SmallFloat(v & 0x7ffu, 6), SmallFloat((v >> 11u) & 0x7ffu, 6),
			                SmallFloat(v >> 22u, 5)};
			return true;
		}
		case vk::Format::eR16Sfloat:
			channels = 1;
			out[0]   = HalfToFloat(u16(0));
			return true;
		case vk::Format::eR16G16Sfloat:
			channels = 2;
			out      = {HalfToFloat(u16(0)), HalfToFloat(u16(1))};
			return true;
		case vk::Format::eR16G16B16A16Sfloat:
			channels = 4;
			for (int i = 0; i < 4; i++)
				out[i] = HalfToFloat(u16(i));
			return true;
		case vk::Format::eR16Unorm:
			channels = 1;
			out[0]   = u16(0) / 65535.0;
			return true;
		case vk::Format::eR16Snorm:
			channels = 1;
			out[0]   = static_cast<int16_t>(u16(0)) / 32767.0;
			return true;
		case vk::Format::eR16G16B16A16Unorm:
			channels = 4;
			for (int i = 0; i < 4; i++)
				out[i] = u16(i) / 65535.0;
			return true;
		case vk::Format::eR16G16B16A16Snorm:
			channels = 4;
			for (int i = 0; i < 4; i++)
				out[i] = static_cast<int16_t>(u16(i)) / 32767.0;
			return true;
		case vk::Format::eR32Sfloat:
		case vk::Format::eR32G32Sfloat:
		case vk::Format::eR32G32B32A32Sfloat:
			channels = static_cast<uint32_t>(vk::blockSize(format) / 4);
			for (uint32_t i = 0; i < channels; i++) {
				float f;
				std::memcpy(&f, texel + 4 * i, 4);
				out[i] = f;
			}
			return true;
		case vk::Format::eR32Uint:
		case vk::Format::eR32G32Uint:
		case vk::Format::eR32G32B32A32Uint:
			channels = static_cast<uint32_t>(vk::blockSize(format) / 4);
			for (uint32_t i = 0; i < channels; i++)
				out[i] = u32(static_cast<int>(i));
			return true;
		case vk::Format::eR32Sint:
			channels = 1;
			out[0]   = static_cast<int32_t>(u32(0));
			return true;
		default: return false;
	}
}

Stats Analyze(vk::Format format, uint32_t width, uint32_t height, std::span<const uint8_t> data) {
	Stats      stats {};
	const auto texel_size = vk::blockSize(format);
	if (texel_size == 0 || width == 0 || height == 0 ||
	    data.size() < uint64_t {width} * height * texel_size) {
		return stats;
	}
	std::array<double, 4> sum {};
	stats.low.fill(std::numeric_limits<double>::max());
	stats.high.fill(std::numeric_limits<double>::lowest());
	const uint32_t        tiles_x = (width + TileSize - 1) / TileSize;
	const uint32_t        tiles_y = (height + TileSize - 1) / TileSize;
	std::vector<double>   tile_sum(size_t {tiles_x} * tiles_y, 0.0);
	std::vector<uint8_t>  tile_nonzero(tile_sum.size(), 0);
	std::vector<uint32_t> tile_samples(tile_sum.size(), 0);
	double                bright_sum = 0.0;
	const uint64_t        pixels     = uint64_t {width} * height;
	const uint32_t stride = pixels > SampleAllLimit * 4u ? 4u : pixels > SampleAllLimit ? 2u : 1u;
	for (uint32_t y = 0; y < height; y += stride) {
		for (uint32_t x = 0; x < width; x += stride) {
			std::array<double, 4> value {};
			const auto*           texel = data.data() + (uint64_t {y} * width + x) * texel_size;
			if (!DecodeTexel(format, texel, value, stats.channels)) {
				return Stats {};
			}
			stats.texels++;
			bool finite  = true;
			bool nonzero = false;
			for (uint32_t c = 0; c < stats.channels; c++) {
				if (std::isnan(value[c])) {
					stats.nan++;
					finite = false;
					continue;
				}
				if (std::isinf(value[c])) {
					stats.inf++;
					finite = false;
					continue;
				}
				nonzero |= value[c] != 0.0;
				sum[c] += value[c];
				stats.low[c]  = std::min(stats.low[c], value[c]);
				stats.high[c] = std::max(stats.high[c], value[c]);
			}
			const size_t tile = size_t {y / TileSize} * tiles_x + x / TileSize;
			const double b    = finite ? Brightness(value, stats.channels) : 0.0;
			tile_sum[tile] += b;
			tile_samples[tile]++;
			bright_sum += b;
			tile_nonzero[tile] |= static_cast<uint8_t>(nonzero || !finite);
		}
	}
	stats.decoded = true;
	for (uint32_t c = 0; c < stats.channels; c++) {
		stats.mean[c] = sum[c] / static_cast<double>(stats.texels);
	}
	const double image_mean = bright_sum / static_cast<double>(stats.texels);
	stats.tiles             = tiles_x * tiles_y;
	for (uint32_t ty = 0; ty < tiles_y; ty++) {
		for (uint32_t tx = 0; tx < tiles_x; tx++) {
			const size_t tile = size_t {ty} * tiles_x + tx;
			if (tile_samples[tile] == 0) {
				continue;
			}
			const double mean = tile_sum[tile] / static_cast<double>(tile_samples[tile]);
			stats.zero_tiles += tile_nonzero[tile] == 0 ? 1u : 0u;
			if (image_mean > BrightImageFloor && mean < image_mean * DarkFraction) {
				stats.dark_tiles++;
			}
		}
	}
	return stats;
}

Picture MakePicture(vk::Format format, uint32_t width, uint32_t height,
                    std::span<const uint8_t> data) {
	Picture    picture {};
	const auto texel_size = vk::blockSize(format);
	if (texel_size == 0 || width == 0 || height == 0 ||
	    data.size() < uint64_t {width} * height * texel_size) {
		return picture;
	}
	const uint32_t step = std::max(1u, (width + PictureMaxWidth - 1) / PictureMaxWidth);
	picture.width       = (width + step - 1) / step;
	picture.height      = (height + step - 1) / step;
	picture.rgb.resize(size_t {picture.width} * picture.height * 3u);
	for (uint32_t py = 0; py < picture.height; py++) {
		for (uint32_t px = 0; px < picture.width; px++) {
			const uint32_t        x = px * step;
			const uint32_t        y = py * step;
			std::array<double, 4> value {};
			uint32_t              channels = 0;
			const auto*           texel    = data.data() + (uint64_t {y} * width + x) * texel_size;
			if (!DecodeTexel(format, texel, value, channels)) {
				return Picture {};
			}
			auto* out = picture.rgb.data() + (size_t {py} * picture.width + px) * 3u;
			bool  nan = false;
			bool  inf = false;
			for (uint32_t c = 0; c < channels; c++) {
				nan |= std::isnan(value[c]);
				inf |= std::isinf(value[c]);
			}
			if (nan || inf) {
				out[0] = nan ? 255 : 0;
				out[1] = nan ? 0 : 255;
				out[2] = 255;
				continue;
			}
			for (uint32_t c = 0; c < 3; c++) {
				out[c] = ToByte(value[std::min(c, channels - 1)]);
			}
		}
	}
	return picture;
}

std::string WriterName(const Writer& writer) {
	return writer.hash == 0 ? std::string(writer.name)
	                        : fmt::format("{}_{:016x}", writer.name, writer.hash);
}

std::string WriterList(std::span<const Writer> writers) {
	const size_t left_out =
	    writers.size() > MaxListedWriters ? writers.size() - MaxListedWriters : 0;
	std::string list;
	for (size_t i = 0; i < writers.size(); i++) {
		if (left_out != 0 && i == MaxListedWriters / 2) {
			list += fmt::format(",+{}", left_out);
			i += left_out;
		}
		list += fmt::format("{}{}:{}", list.empty() ? "" : ",", writers[i].step,
		                    WriterName(writers[i]));
	}
	return list;
}

WriterScope::WriterScope(const char* stage, uint64_t hash): m_stage(g_stage), m_hash(g_hash) {
	g_stage = stage;
	g_hash  = hash;
}

WriterScope::~WriterScope() {
	g_stage = m_stage;
	g_hash  = m_hash;
}

void Recorder::NoteWritten(uint32_t index, uint64_t serial, const char* operation) {
	if (!m_recording) {
		return;
	}
	Writer writer {.step = m_steps++};
	if (operation != nullptr) {
		writer.name = operation;
	} else if (g_stage != nullptr) {
		writer.name = g_stage;
		writer.hash = g_hash;
	}
	const auto [position, added] = m_positions.try_emplace(serial, m_written.size());
	if (added) {
		m_written.push_back({.index = index, .serial = serial});
	}
	auto& image = m_written[position->second];
	if (!std::any_of(image.writers.rbegin(), image.writers.rend(),
	                 [&writer](const Writer& known) { return known.Same(writer); })) {
		image.writers.push_back(writer);
	}
	image.last = writer;
}

void Recorder::NoteCopied(uint32_t index, uint64_t serial, uint64_t source_serial) {
	NoteWritten(index, serial, "copy");
	const auto source = m_positions.find(source_serial);
	if (!m_recording || source == m_positions.end()) {
		return;
	}
	auto& writers = m_written[m_positions.at(serial)].writers;
	for (const auto& earlier: m_written[source->second].writers) {
		if (std::none_of(writers.begin(), writers.end(),
		                 [&earlier](const Writer& known) { return known.Same(earlier); })) {
			writers.push_back(earlier);
		}
	}
	std::sort(writers.begin(), writers.end(),
	          [](const Writer& a, const Writer& b) { return a.step < b.step; });
}

std::vector<WrittenImage> Recorder::EndFrame(uint64_t frame) {
	m_recording = IsCaptureFrame(frame + 1);
	m_steps     = 0;
	m_positions.clear();
	return std::exchange(m_written, {});
}

Capture Recorder::Plan(uint64_t frame, std::vector<Shot> images, uint64_t max_bytes) {
	Capture    capture {.frame = frame};
	const auto times_read = [this](const Shot& shot) -> uint32_t& {
		return m_read_back[{shot.address, shot.format, shot.width, shot.height}];
	};
	std::stable_sort(images.begin(), images.end(), [&times_read](const Shot& a, const Shot& b) {
		return times_read(a) < times_read(b);
	});
	for (auto& shot: images) {
		const auto alignment = std::lcm(uint64_t {16}, uint64_t {vk::blockSize(shot.format)});
		const auto offset    = Common::AlignUp(capture.bytes, alignment);
		if (offset + shot.size > max_bytes) {
			capture.left.push_back(std::move(shot));
			continue;
		}
		times_read(shot)++;
		shot.offset   = offset;
		capture.bytes = offset + shot.size;
		capture.shots.push_back(std::move(shot));
	}
	for (auto* shots: {&capture.shots, &capture.left}) {
		std::sort(shots->begin(), shots->end(),
		          [](const Shot& a, const Shot& b) { return a.order < b.order; });
	}
	return capture;
}

void Analyst::Submit(Capture&& capture) {
	m_thread = std::jthread([this, capture = std::move(capture)] {
		Run(capture);
		m_busy = false;
	});
}

void Analyst::Finish() {
	if (m_thread.joinable()) {
		m_thread.join();
	}
}

void Analyst::OpenFolder() {
	const auto      now = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
	const auto      utc = fmt::gmtime(now);
	std::error_code error;
	m_folder = m_root / fmt::format("run_{:%Y%m%d_%H%M%S}", utc);
	std::filesystem::create_directories(m_folder, error);
	m_lines.open(m_folder / "census.txt", std::ios::binary | std::ios::app);
	Line(fmt::format("[FRAME] {} | {} | {:%Y-%m-%d %H:%M:%S} UTC\n", KYTY_BUILD_LABEL,
	                 Common::DbgReportGame(), utc));
}

void Analyst::Line(const std::string& line) {
	Log::WriteToConsoleAndLog(line);
	m_lines << line << std::flush;
}

void Analyst::Run(const Capture& capture) {
	const auto begin = std::chrono::steady_clock::now();
	if (m_folder.empty()) {
		OpenFolder();
	}
	const auto describe = [&capture](const Shot& shot) {
		return fmt::format("frame={} image=0x{:010x} {}x{} {} writer={}", capture.frame,
		                   shot.address, shot.width, shot.height, vk::to_string(shot.format),
		                   WriterName(shot.written.last));
	};
	const auto trail = [](const Shot& shot) {
		return fmt::format("order={} last_step={} writers={}", shot.order, shot.written.last.step,
		                   WriterList(shot.written.writers));
	};
	Line(fmt::format("[FRAME] capture frame={} images={} left={} other={} bytes={} record_us={}\n",
	                 capture.frame, capture.shots.size(), capture.left.size(), capture.other,
	                 capture.bytes, capture.record_us));
	for (const auto& shot: capture.left) {
		Line(fmt::format("[FRAME] left {} {}\n", describe(shot), trail(shot)));
	}
	for (const auto& shot: capture.shots) {
		const auto  data  = capture.data.subspan(shot.offset, shot.size);
		const auto  stats = Analyze(shot.format, shot.width, shot.height, data);
		std::string values;
		std::string name = "none";
		if (stats.decoded) {
			name = fmt::format("f{}_{:02}_{}_{:010x}.png", capture.frame, shot.order,
			                   WriterName(shot.written.last), shot.address);
			for (uint32_t c = 0; c < stats.channels; c++) {
				values += fmt::format(" c{}={:.4g}/{:.4g}/{:.4g}", c, stats.low[c], stats.mean[c],
				                      stats.high[c]);
			}
			WritePng(m_folder / name, MakePicture(shot.format, shot.width, shot.height, data));
		} else {
			values = " (format not decoded)";
		}
		Line(
		    fmt::format("[FRAME] {} nan={} inf={} dark_tiles={}/{} zero_tiles={}{} picture={} {}\n",
		                describe(shot), stats.nan, stats.inf, stats.dark_tiles, stats.tiles,
		                stats.zero_tiles, values, name, trail(shot)));
	}
	Line(fmt::format("[FRAME] analysed frame={} in {} ms\n", capture.frame,
	                 std::chrono::duration_cast<std::chrono::milliseconds>(
	                     std::chrono::steady_clock::now() - begin)
	                     .count()));
}

} // namespace Libs::Graphics::FrameCensus
