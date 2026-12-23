#include "graphics/host_gpu/renderer/cache/frameCensus.h"

#include "common/alignment.h"
#include "common/assert.h"
#include "common/logging/log.h"
#include "kytyGitVersion.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <ctime>
#include <fmt/chrono.h>
#include <fmt/format.h>
#include <fmt/ranges.h>
#include <functional>
#include <limits>
#include <numeric>
#include <string_view>
#include <vulkan/vulkan_format_traits.hpp>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#define STB_IMAGE_WRITE_STATIC
#define STBIWDEF static inline
#define STBI_WRITE_NO_STDIO
#include "stb_image_write.h"

namespace Libs::Graphics::FrameCensus {

namespace {

thread_local const char* g_stage  = nullptr;
thread_local uint64_t    g_hash   = 0;
thread_local uint64_t    g_scope  = 0; // 0 outside every draw and dispatch
thread_local uint64_t    g_scopes = 0;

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

[[nodiscard]] uint8_t ToByte(double value) {
	if (!(value > 0.0)) {
		return 0;
	}
	const double mapped = std::isinf(value) ? 1.0 : value / (1.0 + value) * 2.0;
	return static_cast<uint8_t>(std::min(mapped, 1.0) * 255.0 + 0.5);
}

// The texels of one level, slice after slice.
struct Level {
	vk::Format               format;
	vk::Extent3D             extent;
	std::span<const uint8_t> data;
	uint64_t                 texel_size = vk::blockSize(format);

	[[nodiscard]] bool Complete() const {
		const uint64_t size = uint64_t {extent.width} * extent.height * extent.depth * texel_size;
		return size != 0 && data.size() >= size;
	}
	// The number of channels; 0 when the format is not decoded.
	[[nodiscard]] uint32_t Read(uint32_t x, uint32_t y, uint32_t z,
	                            std::array<double, 4>& value) const {
		const uint64_t place    = (uint64_t {z} * extent.height + y) * extent.width + x;
		uint32_t       channels = 0;
		return DecodeTexel(format, data.data() + place * texel_size, value, channels) ? channels
		                                                                              : 0;
	}
};

// Means over the window around a tile: one period of bands high, as wide less one.
class WindowSums {
public:
	WindowSums(std::span<const double> values, uint32_t width, uint32_t height, uint32_t period)
	    : m_width(width), m_height(height), m_half(period / 2),
	      m_sums((size_t {width} + 1) * (size_t {height} + 1), 0.0) {
		for (uint32_t y = 0; y < height; y++) {
			double row = 0.0;
			for (uint32_t x = 0; x < width; x++) {
				row += values[size_t {y} * width + x];
				Sum(x + 1, y + 1) = Sum(x + 1, y) + row;
			}
		}
	}
	[[nodiscard]] double Mean(uint32_t x, uint32_t y) const {
		const uint32_t left   = x - std::min(x, m_half - 1);
		const uint32_t top    = y - std::min(y, m_half);
		const uint32_t right  = std::min(x + m_half, m_width);
		const uint32_t bottom = std::min(y + m_half, m_height);
		return (Sum(right, bottom) - Sum(left, bottom) - Sum(right, top) + Sum(left, top)) /
		       (static_cast<double>(right - left) * (bottom - top));
	}

private:
	[[nodiscard]] double& Sum(uint32_t x, uint32_t y) {
		return m_sums[size_t {y} * (size_t {m_width} + 1) + x];
	}
	[[nodiscard]] const double& Sum(uint32_t x, uint32_t y) const {
		return m_sums[size_t {y} * (size_t {m_width} + 1) + x];
	}

	uint32_t            m_width;
	uint32_t            m_height;
	uint32_t            m_half;
	std::vector<double> m_sums; // of all tiles above and left
};

[[nodiscard]] Bands FindBands(std::span<const double> values, uint32_t width, uint32_t height,
                              uint32_t period) {
	constexpr uint32_t MinPeriods  = 4;
	constexpr double   MinArea     = 0.25; // of a period, in windows that can be judged
	constexpr double   MinOccupied = 0.5;  // of a window's tiles; fewer show an object, not a field
	constexpr double   EmptyFraction = 0.02; // of the mean
	constexpr double   DipFraction   = 0.7;  // of the window's mean
	const uint32_t     periods       = height / period;
	const size_t       size          = size_t {width} * height;
	if (periods < MinPeriods || values.size() < size) {
		return {};
	}
	const auto   end = values.begin() + static_cast<std::ptrdiff_t>(size);
	const double empty =
	    std::accumulate(values.begin(), end, 0.0) / static_cast<double>(size) * EmptyFraction;
	const WindowSums    sums(values, width, height, period);
	std::vector<double> occupied(size);
	std::transform(values.begin(), end, occupied.begin(),
	               [empty](double value) { return value > empty ? 1.0 : 0.0; });
	const WindowSums occupied_sums(occupied, width, height, period);
	// The share of dark tiles in each row of each period that can be judged.
	std::vector<std::vector<double>> shares;
	std::vector<double>              total(period, 0.0);
	for (uint32_t first = 0; first < periods * period; first += period) {
		std::vector<double> share(period, 0.0);
		uint64_t            judged = 0;
		for (uint32_t row = 0; row < period; row++) {
			const uint32_t y    = first + row;
			uint32_t       lit  = 0;
			uint32_t       dark = 0;
			for (uint32_t x = 0; x < width; x++) {
				if (occupied_sums.Mean(x, y) < MinOccupied) {
					continue;
				}
				lit++;
				dark += values[size_t {y} * width + x] < sums.Mean(x, y) * DipFraction ? 1u : 0u;
			}
			judged += lit;
			share[row] = lit == 0 ? 0.0 : static_cast<double>(dark) / lit;
		}
		if (static_cast<double>(judged) >= MinArea * period * width) {
			std::transform(total.begin(), total.end(), share.begin(), total.begin(),
			               std::plus<> {});
			shares.push_back(std::move(share));
		}
	}
	if (shares.size() < MinPeriods) {
		return {};
	}
	// A dark object darkens one or two periods, a band all of them: the median tells them apart.
	const auto          darkest  = std::max_element(total.begin(), total.end()) - total.begin();
	const auto          clearest = std::min_element(total.begin(), total.end()) - total.begin();
	std::vector<double> spreads;
	for (const auto& share: shares) {
		spreads.push_back(share[darkest] - share[clearest]);
	}
	std::sort(spreads.begin(), spreads.end());
	return {.spread = std::max(0.0, spreads[(spreads.size() - 1) / 2]),
	        .row    = static_cast<uint32_t>(darkest),
	        .period = period};
}

[[nodiscard]] std::vector<uint32_t> ShownSlices(uint32_t depth) {
	const uint32_t        last = depth - 1;
	std::vector<uint32_t> slices {0, last / 3, last * 2 / 3, last};
	slices.erase(std::unique(slices.begin(), slices.end()), slices.end());
	return slices;
}

// Paints one pixel per cell of texels: paint(x, y, z, cell size, pixel).
template <typename Paint>
[[nodiscard]] Picture Draw(const Level& level, const Paint& paint) {
	Picture picture {};
	if (!level.Complete()) {
		return picture;
	}
	const auto     slices = ShownSlices(level.extent.depth);
	const uint32_t step   = (level.extent.width + PictureMaxWidth - 1) / PictureMaxWidth;
	const uint32_t width  = (level.extent.width + step - 1) / step;
	picture.width         = width * static_cast<uint32_t>(slices.size());
	picture.height        = (level.extent.height + step - 1) / step;
	picture.rgb.resize(size_t {picture.width} * picture.height * 3u);
	for (uint32_t py = 0; py < picture.height; py++) {
		for (uint32_t px = 0; px < picture.width; px++) {
			paint(px % width * step, py * step, slices[px / width], step,
			      picture.rgb.data() + (size_t {py} * picture.width + px) * 3u);
		}
	}
	return picture;
}

[[nodiscard]] std::string ShaderName(const char* name, uint64_t hash) {
	return hash == 0 ? std::string(name) : fmt::format("{}_{:016x}", name, hash);
}

[[nodiscard]] std::string ExtentName(const UsedImage& image, vk::Extent3D extent) {
	return image.volume ? fmt::format("{}x{}x{}", extent.width, extent.height, extent.depth)
	                    : fmt::format("{}x{}", extent.width, extent.height);
}

// The places that are named of a long list: its first and last ones.
[[nodiscard]] std::vector<size_t> Listed(size_t count) {
	std::vector<size_t> places;
	for (size_t i = 0; i < count; i++) {
		if (count <= MaxListed || i < MaxListed / 2 || i >= count - MaxListed / 2) {
			places.push_back(i);
		}
	}
	return places;
}

template <typename Name>
[[nodiscard]] std::string ShortList(size_t count, const Name& name) {
	std::string list;
	size_t      next = 0;
	for (const auto i: Listed(count)) {
		if (i != next) {
			list += fmt::format(",+{}", i - next);
		}
		list += (list.empty() ? "" : ",") + name(i);
		next = i + 1;
	}
	return list;
}

[[nodiscard]] Stats Merge(std::span<const Stats> slices) {
	Stats all = slices.front();
	for (uint32_t c = 0; c < 4; c++) {
		all.mean[c] *= static_cast<double>(all.finite[c]);
	}
	for (const auto& slice: slices.subspan(1)) {
		all.decoded &= slice.decoded;
		all.texels += slice.texels;
		all.nan += slice.nan;
		all.inf += slice.inf;
		all.zero += slice.zero;
		all.tiles += slice.tiles;
		all.dark_tiles += slice.dark_tiles;
		all.zero_tiles += slice.zero_tiles;
		for (uint32_t c = 0; c < all.channels; c++) {
			if (slice.finite[c] != 0) {
				all.low[c] = all.finite[c] == 0 ? slice.low[c] : std::min(all.low[c], slice.low[c]);
				all.high[c] =
				    all.finite[c] == 0 ? slice.high[c] : std::max(all.high[c], slice.high[c]);
			}
			all.mean[c] += slice.mean[c] * static_cast<double>(slice.finite[c]);
			all.finite[c] += slice.finite[c];
		}
		if (slice.bands.spread > all.bands.spread) {
			all.bands = slice.bands;
		}
	}
	for (uint32_t c = 0; c < 4; c++) {
		all.mean[c] /= static_cast<double>(std::max(all.finite[c], uint64_t {1}));
	}
	return all;
}

[[nodiscard]] std::string Values(const Stats& stats) {
	std::string values;
	for (uint32_t c = 0; c < stats.channels; c++) {
		values +=
		    fmt::format(" c{}={:.4g}/{:.4g}/{:.4g}", c, stats.low[c], stats.mean[c], stats.high[c]);
	}
	return values;
}

[[nodiscard]] std::string Describe(const Capture& capture, const UsedImage& image,
                                   const Shot& shot) {
	const auto& last = capture.use.passes[image.writes.back()];
	return fmt::format("frame={} image=0x{:010x} {} {} level={}/{} layers={} writer={}",
	                   capture.frame, image.address, ExtentName(image, shot.extent),
	                   vk::to_string(image.format), shot.level, image.levels, image.layers,
	                   ShaderName(last.name, last.hash));
}

[[nodiscard]] std::string Trail(const UsedImage& image, std::span<const Writer> writers) {
	return fmt::format("order={} last_step={} pending={} writers={}", image.order,
	                   image.writes.back(), image.pending, WriterList(writers));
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
	// The channels of a format that has one value of type Raw for each.
	const auto each = [&]<typename Raw>(Raw, const auto& value) {
		channels = static_cast<uint32_t>(vk::blockSize(format) / sizeof(Raw));
		for (uint32_t i = 0; i < channels; i++) {
			Raw raw;
			std::memcpy(&raw, texel + i * sizeof(Raw), sizeof(Raw));
			out[i] = value(raw);
		}
		return true;
	};
	const auto same = [](auto raw) { return static_cast<double>(raw); };
	const auto word = [texel] {
		uint32_t value;
		std::memcpy(&value, texel, sizeof(value));
		return value;
	};
	switch (format) {
		case vk::Format::eR8Unorm:
		case vk::Format::eR8Srgb:
		case vk::Format::eR8G8Unorm:
		case vk::Format::eR8G8Srgb:
		case vk::Format::eR8G8B8A8Unorm:
		case vk::Format::eR8G8B8A8Srgb:
			return each(uint8_t {}, [](uint8_t raw) { return raw / 255.0; });
		case vk::Format::eB8G8R8A8Unorm:
		case vk::Format::eB8G8R8A8Srgb:
			each(uint8_t {}, [](uint8_t raw) { return raw / 255.0; });
			std::swap(out[0], out[2]);
			return true;
		case vk::Format::eR8Snorm:
		case vk::Format::eR8G8Snorm:
		case vk::Format::eR8G8B8A8Snorm:
			return each(int8_t {}, [](int8_t raw) { return raw / 127.0; });
		case vk::Format::eR8Uint:
		case vk::Format::eR8G8Uint:
		case vk::Format::eR8G8B8A8Uint: return each(uint8_t {}, same);
		case vk::Format::eR16Unorm:
		case vk::Format::eR16G16Unorm:
		case vk::Format::eR16G16B16A16Unorm:
			return each(uint16_t {}, [](uint16_t raw) { return raw / 65535.0; });
		case vk::Format::eR16Snorm:
		case vk::Format::eR16G16Snorm:
		case vk::Format::eR16G16B16A16Snorm:
			return each(int16_t {}, [](int16_t raw) { return raw / 32767.0; });
		case vk::Format::eR16Uint:
		case vk::Format::eR16G16Uint:
		case vk::Format::eR16G16B16A16Uint: return each(uint16_t {}, same);
		case vk::Format::eR16Sfloat:
		case vk::Format::eR16G16Sfloat:
		case vk::Format::eR16G16B16A16Sfloat: return each(uint16_t {}, HalfToFloat);
		case vk::Format::eR32Uint:
		case vk::Format::eR32G32Uint:
		case vk::Format::eR32G32B32A32Uint: return each(uint32_t {}, same);
		case vk::Format::eR32Sint:
		case vk::Format::eR32G32Sint:
		case vk::Format::eR32G32B32A32Sint: return each(int32_t {}, same);
		case vk::Format::eR32Sfloat:
		case vk::Format::eR32G32Sfloat:
		case vk::Format::eR32G32B32Sfloat:
		case vk::Format::eR32G32B32A32Sfloat: return each(float {}, same);
		case vk::Format::eA2B10G10R10UnormPack32:
		case vk::Format::eA2R10G10B10UnormPack32: {
			const auto v = word();
			channels     = 4;
			out          = {(v & 0x3ffu) / 1023.0, ((v >> 10u) & 0x3ffu) / 1023.0,
			                ((v >> 20u) & 0x3ffu) / 1023.0, (v >> 30u) / 3.0};
			if (format == vk::Format::eA2R10G10B10UnormPack32) {
				std::swap(out[0], out[2]);
			}
			return true;
		}
		case vk::Format::eB10G11R11UfloatPack32: {
			const auto v = word();
			channels     = 3;
			out          = {SmallFloat(v & 0x7ffu, 6), SmallFloat((v >> 11u) & 0x7ffu, 6),
			                SmallFloat(v >> 22u, 5)};
			return true;
		}
		default: return false;
	}
}

Stats Analyze(vk::Format format, uint32_t width, uint32_t height, std::span<const uint8_t> data,
              uint32_t tile_size) {
	const Level level {format, {width, height, 1}, data};
	Stats       stats {};
	if (!level.Complete()) {
		return stats;
	}
	const uint32_t                     tiles_x = (width + tile_size - 1) / tile_size;
	const uint32_t                     tiles_y = (height + tile_size - 1) / tile_size;
	const size_t                       tiles   = size_t {tiles_x} * tiles_y;
	std::array<std::vector<double>, 4> tile_values;
	std::vector<uint8_t>               tile_used(tiles, 0);
	std::array<uint64_t, ZeroRows>     zero_rows {};
	tile_values.fill(std::vector<double>(tiles, 0.0));
	stats.low.fill(std::numeric_limits<double>::max());
	stats.high.fill(std::numeric_limits<double>::lowest());
	for (uint32_t y = 0; y < height; y++) {
		for (uint32_t x = 0; x < width; x++) {
			std::array<double, 4> value {};
			stats.channels = level.Read(x, y, 0, value);
			if (stats.channels == 0) {
				return Stats {};
			}
			const size_t tile = size_t {y / tile_size} * tiles_x + x / tile_size;
			bool         nan  = false;
			bool         inf  = false;
			bool         zero = true;
			for (uint32_t c = 0; c < stats.channels; c++) {
				nan |= std::isnan(value[c]);
				inf |= std::isinf(value[c]);
				zero &= value[c] == 0.0;
				if (!std::isfinite(value[c])) {
					continue;
				}
				stats.finite[c]++;
				stats.mean[c] += value[c];
				stats.low[c]  = std::min(stats.low[c], value[c]);
				stats.high[c] = std::max(stats.high[c], value[c]);
				tile_values[c][tile] += std::abs(value[c]);
			}
			stats.nan += nan ? 1u : 0u;
			stats.inf += inf ? 1u : 0u;
			stats.zero += zero ? 1u : 0u;
			zero_rows[y % ZeroRows] += zero ? 1u : 0u;
			tile_used[tile] |= static_cast<uint8_t>(!zero);
		}
	}
	stats.decoded = true;
	stats.texels  = uint64_t {width} * height;
	stats.tiles   = static_cast<uint32_t>(tiles);
	for (uint32_t c = 0; c < 4; c++) {
		if (stats.finite[c] == 0) {
			stats.low[c] = stats.high[c] = 0.0;
		} else {
			stats.mean[c] /= static_cast<double>(stats.finite[c]);
		}
	}
	for (uint32_t row = 0; row < std::min(height, ZeroRows); row++) {
		const uint64_t rows = (height - row + ZeroRows - 1) / ZeroRows;
		stats.zero_rows[row] =
		    static_cast<double>(zero_rows[row]) / static_cast<double>(rows * width);
	}
	const uint32_t      colours = std::min(stats.channels, 3u);
	std::vector<double> brightness(tiles, 0.0);
	double              image_mean = 0.0;
	for (uint32_t ty = 0; ty < tiles_y; ty++) {
		for (uint32_t tx = 0; tx < tiles_x; tx++) {
			const size_t tile   = size_t {ty} * tiles_x + tx;
			const double texels = static_cast<double>(std::min(tile_size, width - tx * tile_size)) *
			                      std::min(tile_size, height - ty * tile_size);
			for (uint32_t c = 0; c < stats.channels; c++) {
				image_mean += c < colours ? tile_values[c][tile] : 0.0;
				tile_values[c][tile] /= texels;
				brightness[tile] += c < colours ? tile_values[c][tile] / colours : 0.0;
			}
		}
	}
	image_mean /= static_cast<double>(stats.texels) * colours;
	for (size_t tile = 0; tile < tiles; tile++) {
		stats.zero_tiles += tile_used[tile] == 0 ? 1u : 0u;
		if (image_mean > BrightImageFloor && brightness[tile] < image_mean * DarkFraction) {
			stats.dark_tiles++;
		}
	}
	for (uint32_t c = 0; c < stats.channels; c++) {
		const auto bands = FindBands(tile_values[c], tiles_x, tiles_y);
		if (bands.spread > stats.bands.spread) {
			stats.bands = bands;
		}
	}
	return stats;
}

Bands FindBands(std::span<const double> values, uint32_t width, uint32_t height) {
	Bands strongest;
	for (const auto period: BandPeriods) {
		const auto bands = FindBands(values, width, height, period);
		if (bands.spread > strongest.spread) {
			strongest = bands;
		}
	}
	return strongest;
}

uint64_t CountOutside(vk::Format format, vk::Extent3D above, std::span<const uint8_t> above_data,
                      vk::Extent3D extent, std::span<const uint8_t> data) {
	const Level parent {format, above, above_data};
	const Level child {format, extent, data};
	if (!parent.Complete() || !child.Complete()) {
		return 0;
	}
	// An odd size leaves its last texel to the last one below.
	const auto covered = [](uint32_t at, uint32_t size, uint32_t size_above) {
		const uint32_t last = at + 1 == size ? size_above - 1 : at * 2 + 1;
		return std::pair {std::min(at * 2, size_above - 1), std::min(last, size_above - 1)};
	};
	uint64_t outside = 0;
	for (uint32_t z = 0; z < extent.depth; z++) {
		for (uint32_t y = 0; y < extent.height; y++) {
			for (uint32_t x = 0; x < extent.width; x++) {
				const auto [x0, x1] = covered(x, extent.width, above.width);
				const auto [y0, y1] = covered(y, extent.height, above.height);
				const auto [z0, z1] = covered(z, extent.depth, above.depth);
				std::array<double, 4> low;
				std::array<double, 4> high;
				std::array<double, 4> value {};
				bool                  finite = true;
				low.fill(std::numeric_limits<double>::max());
				high.fill(std::numeric_limits<double>::lowest());
				for (uint32_t pz = z0; pz <= z1; pz++) {
					for (uint32_t py = y0; py <= y1; py++) {
						for (uint32_t px = x0; px <= x1; px++) {
							const uint32_t channels = parent.Read(px, py, pz, value);
							for (uint32_t c = 0; c < channels; c++) {
								finite &= std::isfinite(value[c]);
								low[c]  = std::min(low[c], value[c]);
								high[c] = std::max(high[c], value[c]);
							}
						}
					}
				}
				const uint32_t channels = child.Read(x, y, z, value);
				bool           inside   = true;
				for (uint32_t c = 0; c < channels; c++) {
					inside &= value[c] >= low[c] && value[c] <= high[c];
				}
				outside += finite && !inside ? 1u : 0u;
			}
		}
	}
	return outside;
}

Picture MakePicture(vk::Format format, vk::Extent3D extent, std::span<const uint8_t> data) {
	const Level level {format, extent, data};
	return Draw(level, [&level](uint32_t x, uint32_t y, uint32_t z, uint32_t, uint8_t* out) {
		std::array<double, 4> value {};
		const uint32_t        channels = level.Read(x, y, z, value);
		for (uint32_t c = 0; c < 3 && channels != 0; c++) {
			out[c] = ToByte(value[std::min(c, channels - 1)]);
		}
	});
}

Picture MakeMarks(vk::Format format, vk::Extent3D extent, std::span<const uint8_t> data) {
	const Level level {format, extent, data};
	return Draw(
	    level, [&level](uint32_t left, uint32_t top, uint32_t z, uint32_t step, uint8_t* out) {
		    for (uint32_t y = top; y < std::min(top + step, level.extent.height); y++) {
			    for (uint32_t x = left; x < std::min(left + step, level.extent.width); x++) {
				    std::array<double, 4> value {};
				    const uint32_t        channels = level.Read(x, y, z, value);
				    for (uint32_t c = 0; c < channels; c++) {
					    out[0] = std::isnan(value[c]) ? 255 : out[0];
					    out[2] = std::isinf(value[c]) ? 255 : out[2];
				    }
			    }
		    }
	    });
}

std::string RawTexels(vk::Format format, vk::Extent3D extent, std::span<const uint8_t> data) {
	const size_t texel_size = vk::blockSize(format);
	std::string  rows;
	for (size_t texel = 0; texel < size_t {extent.width} * extent.height; texel++) {
		for (size_t byte = texel_size; byte-- > 0;) {
			fmt::format_to(std::back_inserter(rows), "{:02x}", data[texel * texel_size + byte]);
		}
		rows += (texel + 1) % extent.width == 0 ? '\n' : ' ';
	}
	return rows;
}

std::vector<Writer> Writers(const FrameUse& use, const UsedImage& image) {
	std::vector<Writer> writers;
	for (const auto step: image.writes) {
		const auto& pass = use.passes[step];
		auto known = std::find_if(writers.begin(), writers.end(), [&pass](const Writer& writer) {
			return writer.hash == pass.hash && std::string_view(writer.name) == pass.name;
		});
		if (known == writers.end()) {
			writers.push_back({.name = pass.name, .hash = pass.hash, .step = step});
			known = std::prev(writers.end());
		}
		known->passes++;
		known->heap |= pass.heap;
		for (const auto read: pass.reads) {
			if (std::find(known->reads.begin(), known->reads.end(), read) == known->reads.end()) {
				known->reads.push_back(read);
			}
		}
	}
	return writers;
}

std::string WriterList(std::span<const Writer> writers) {
	return ShortList(writers.size(), [&writers](size_t i) {
		return fmt::format("{}:{}", writers[i].step, ShaderName(writers[i].name, writers[i].hash));
	});
}

std::string ReadList(const FrameUse& use, const Writer& writer) {
	auto list = ShortList(writer.reads.size(), [&use, &writer](size_t i) {
		const auto& image = use.images[writer.reads[i]];
		return image.writes.empty()
		           ? fmt::format("0x{:010x}:{}:{}", image.address, ExtentName(image, image.extent),
		                         vk::to_string(image.format))
		           : fmt::format("0x{:010x}#{}", image.address, image.order);
	});
	if (writer.heap) {
		list += list.empty() ? "heap" : ",heap";
	}
	return list.empty() ? "none" : list;
}

WriterScope::WriterScope(const char* stage, uint64_t hash)
    : m_stage(g_stage), m_hash(g_hash), m_scope(g_scope) {
	g_stage = stage;
	g_hash  = hash;
	g_scope = ++g_scopes;
}

WriterScope::~WriterScope() {
	g_stage = m_stage;
	g_hash  = m_hash;
	g_scope = m_scope;
}

uint32_t Recorder::Place(const UsedImage& image) {
	const auto [place, added] =
	    m_places.try_emplace(image.serial, static_cast<uint32_t>(m_use.images.size()));
	if (added) {
		m_use.images.push_back(image);
	}
	return place->second;
}

uint32_t Recorder::PassInScope() {
	if (g_scope == 0 || m_scope != g_scope) {
		m_pass  = static_cast<uint32_t>(m_use.passes.size());
		m_scope = g_scope;
		m_use.passes.push_back({.name = g_scope == 0 ? "none" : g_stage, .hash = g_hash});
	}
	return m_pass;
}

void Recorder::NoteRead(const UsedImage& image) {
	if (m_recording && g_scope != 0) {
		const auto place = Place(image);
		m_use.passes[PassInScope()].reads.push_back(place);
	}
}

void Recorder::NoteHeapRead() {
	if (m_recording && g_scope != 0) {
		m_use.passes[PassInScope()].heap = true;
	}
}

void Recorder::NoteWritten(const UsedImage& image, const char* operation) {
	if (!m_recording) {
		return;
	}
	auto pass = static_cast<uint32_t>(m_use.passes.size());
	if (operation != nullptr) {
		m_use.passes.push_back({.name = operation});
	} else {
		pass = PassInScope();
	}
	auto& writes = m_use.images[Place(image)].writes;
	if (writes.empty() || writes.back() != pass) {
		writes.push_back(pass);
	}
}

void Recorder::NoteCopied(const UsedImage& image, const UsedImage& source) {
	NoteWritten(image, "copy");
	if (m_recording) {
		const auto place = Place(source);
		m_use.passes.back().reads.push_back(place);
	}
}

MeshLaunch LaunchMeshRecord(const MeshDraw&                             draw,
                            std::span<const uint32_t, MeshRecordDwords> record) {
	MeshLaunch launch {.count = record[0]};
	if (draw.indexed) {
		launch.count =
		    std::min(launch.count, draw.index_limit - std::min(record[2], draw.index_limit));
	}
	if (launch.count >= draw.primitive_size) {
		launch.groups = (launch.count - draw.primitive_size) / draw.group_step + 1u;
	}
	const uint64_t cells = uint64_t {launch.groups} * record[1];
	uint64_t       width = launch.groups;
	uint64_t       rows  = record[1];
	launch.split         = cells != 0 && (width > draw.max_groups || rows > draw.max_instances);
	if (launch.split) {
		width = cells <= draw.max_groups ? cells : std::bit_floor(draw.max_groups);
		rows  = (cells + width - 1u) / width;
	}
	launch.dropped = cells != 0 && (rows > draw.max_instances || rows * width > draw.max_total);
	return launch;
}

std::vector<std::string> MeshLines(uint64_t frame, std::span<const MeshDraw> draws,
                                   std::span<const uint32_t> records) {
	struct Item {
		const MeshDraw* draw;
		uint32_t        index;
		uint32_t        instances;
		MeshLaunch      launch;
	};
	std::vector<Item> items;
	uint64_t          total         = 0;
	uint64_t          cpu           = 0;
	uint64_t          empty         = 0;
	uint64_t          split         = 0;
	uint64_t          dropped       = 0;
	uint32_t          max_groups    = 0;
	uint32_t          max_instances = 0;
	for (const auto& draw: draws) {
		total += draw.records;
		cpu += draw.cpu ? draw.records : 0u;
		for (uint32_t i = 0; i < draw.read_back; i++) {
			const auto record = records.subspan(size_t {draw.place + i} * MeshRecordDwords)
			                        .first<MeshRecordDwords>();
			const auto launch = LaunchMeshRecord(draw, record);
			items.push_back({&draw, draw.first_record + i, record[1], launch});
			empty += launch.groups == 0 || record[1] == 0 ? 1u : 0u;
			split += launch.split ? 1u : 0u;
			dropped += launch.dropped ? 1u : 0u;
			max_groups    = std::max(max_groups, launch.groups);
			max_instances = std::max(max_instances, record[1]);
		}
	}
	const auto rank = [](const Item& item) {
		return std::tuple {item.launch.dropped, item.launch.split,
		                   uint64_t {item.launch.groups} * item.instances};
	};
	std::ranges::stable_sort(items, std::greater {}, rank);
	const auto               shown = std::min(items.size(), MaxMeshLines);
	std::vector<std::string> lines;
	lines.push_back(fmt::format(
	    "[MESHTASK] frame={} draws={} records={} cpu={} unread={} empty={} split={} dropped={} "
	    "max_groups={} max_instances={} lines={} cut={}\n",
	    frame, draws.size(), total, cpu, total - items.size(), empty, split, dropped, max_groups,
	    max_instances, shown, items.size() - shown));
	for (const auto& item: std::span {items}.first(shown)) {
		const auto& draw = *item.draw;
		lines.push_back(fmt::format(
		    "[MESHTASK] frame={} ms={:016x} ps={:016x} path={} record={}/{} count={} instances={} "
		    "groups={} limit={},{},{} split={:d} dropped={:d}\n",
		    frame, draw.ms, draw.ps, draw.cpu ? "cpu" : "task", item.index, draw.packet_records,
		    item.launch.count, item.instances, item.launch.groups, draw.max_groups,
		    draw.max_instances, draw.max_total, item.launch.split, item.launch.dropped));
	}
	return lines;
}

FrameUse Recorder::EndFrame(uint64_t frame) {
	auto use = std::exchange(m_use, {});
	m_places.clear();
	m_scope     = 0;
	m_recording = IsCaptureFrame(frame + 1);
	std::vector<UsedImage*> written;
	for (auto& image: use.images) {
		if (!image.writes.empty()) {
			written.push_back(&image);
		}
	}
	std::stable_sort(written.begin(), written.end(), [](const UsedImage* a, const UsedImage* b) {
		return a->writes.front() < b->writes.front();
	});
	for (uint32_t order = 0; order < written.size(); order++) {
		written[order]->order = order;
	}
	return use;
}

Capture Recorder::Plan(uint64_t frame, FrameUse use, uint64_t max_bytes) {
	Capture           capture {.frame = frame, .use = std::move(use)};
	const auto&       images = capture.use.images;
	std::vector<Shot> details;
	std::vector<Shot> others;
	for (uint32_t place = 0; place < images.size(); place++) {
		const auto& image = images[place];
		if (image.writes.empty() || image.unread != nullptr) {
			continue;
		}
		for (uint32_t level = 0; level < image.levels; level++) {
			Shot shot {.image  = place,
			           .level  = level,
			           .extent = {std::max(image.extent.width >> level, 1u),
			                      std::max(image.extent.height >> level, 1u),
			                      std::max(image.extent.depth >> level, 1u)}};
			shot.size = uint64_t {shot.extent.width} * shot.extent.height * shot.extent.depth *
			            vk::blockSize(image.format);
			(image.volume || image.levels > 1 ? details : others).push_back(shot);
		}
	}
	const auto times_read = [this, &images](const Shot& shot) -> uint32_t& {
		const auto& image = images[shot.image];
		return m_read_back[{image.address, image.format, shot.extent.width, shot.extent.height,
		                    shot.extent.depth, shot.level}];
	};
	const auto take = [&](const std::vector<Shot>& wanted, uint64_t limit) {
		std::vector<Shot> left;
		for (auto shot: wanted) {
			const auto alignment =
			    std::lcm(uint64_t {16}, uint64_t {vk::blockSize(images[shot.image].format)});
			shot.offset = Common::AlignUp(capture.bytes, alignment);
			if (shot.offset + shot.size > limit) {
				left.push_back(shot);
				continue;
			}
			times_read(shot)++;
			capture.bytes = shot.offset + shot.size;
			capture.shots.push_back(shot);
		}
		return left;
	};
	std::stable_sort(details.begin(), details.end(), [&times_read](const Shot& a, const Shot& b) {
		return std::pair(a.size, times_read(a)) < std::pair(b.size, times_read(b));
	});
	auto rest = take(details, max_bytes / 2);
	rest.insert(rest.end(), others.begin(), others.end());
	std::stable_sort(rest.begin(), rest.end(), [&times_read](const Shot& a, const Shot& b) {
		return times_read(a) < times_read(b);
	});
	capture.left = take(rest, max_bytes);
	for (auto* shots: {&capture.shots, &capture.left}) {
		std::sort(shots->begin(), shots->end(), [&images](const Shot& a, const Shot& b) {
			return std::pair(images[a.image].order, a.level) <
			       std::pair(images[b.image].order, b.level);
		});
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
	m_texels.open(m_folder / "texels.txt", std::ios::binary | std::ios::app);
	Line(fmt::format("[FRAME] {} | {} | {:%Y-%m-%d %H:%M:%S} UTC\n", KYTY_BUILD_LABEL,
	                 Common::DbgReportGame(), utc));
}

void Analyst::Line(const std::string& line, bool log) {
	if (log) {
		Log::WriteToConsoleAndLog(line);
	}
	m_lines << line << std::flush;
}

void Analyst::Run(const Capture& capture) {
	const auto begin = std::chrono::steady_clock::now();
	if (m_folder.empty()) {
		OpenFolder();
	}
	std::vector<const UsedImage*> written;
	for (const auto& image: capture.use.images) {
		if (!image.writes.empty()) {
			written.push_back(&image);
		}
	}
	std::sort(written.begin(), written.end(),
	          [](const UsedImage* a, const UsedImage* b) { return a->order < b->order; });
	Line(fmt::format("[FRAME] capture frame={} images={} shots={} left={} passes={} bytes={} "
	                 "record_us={}\n",
	                 capture.frame, written.size(), capture.shots.size(), capture.left.size(),
	                 capture.use.passes.size(), capture.bytes, capture.record_us));
	for (const auto* image: written) {
		const auto writers = Writers(capture.use, *image);
		const auto unread  = [&](const Shot& shot, const char* reason) {
			Line(fmt::format("[FRAME] unread {} reason={} {}\n", Describe(capture, *image, shot),
			                 reason, Trail(*image, writers)));
		};
		if (image->unread != nullptr) {
			unread({.extent = image->extent}, image->unread);
		}
		for (const auto& shot: capture.left) {
			if (&capture.use.images[shot.image] == image) {
				unread(shot, "bytes");
			}
		}
		for (const auto& shot: capture.shots) {
			if (&capture.use.images[shot.image] == image) {
				ReportShot(capture, shot, writers);
			}
		}
		for (const auto i: Listed(writers.size())) {
			Line(
			    fmt::format("[FRAME] writer frame={} image=0x{:010x} order={} step={} {} passes={} "
			                "reads={}\n",
			                capture.frame, image->address, image->order, writers[i].step,
			                ShaderName(writers[i].name, writers[i].hash), writers[i].passes,
			                ReadList(capture.use, writers[i])),
			    false);
		}
	}
	Line(fmt::format("[FRAME] analysed frame={} in {} ms\n", capture.frame,
	                 std::chrono::duration_cast<std::chrono::milliseconds>(
	                     std::chrono::steady_clock::now() - begin)
	                     .count()));
}

void Analyst::ReportShot(const Capture& capture, const Shot& shot,
                         std::span<const Writer> writers) {
	const auto& image      = capture.use.images[shot.image];
	const auto  data       = capture.data.subspan(shot.offset, shot.size);
	const auto  slice_size = shot.size / shot.extent.depth;
	const auto  place      = Describe(capture, image, shot);
	if (!image.volume && std::max(shot.extent.width, shot.extent.height) <= RawMaxSide) {
		m_texels << fmt::format("[TEXELS] {} order={}\n", place, image.order)
		         << RawTexels(image.format, shot.extent, data) << std::flush;
	}
	std::vector<Stats> slices;
	for (uint32_t z = 0; z < shot.extent.depth; z++) {
		slices.push_back(Analyze(image.format, shot.extent.width, shot.extent.height,
		                         data.subspan(z * slice_size, slice_size),
		                         image.volume ? 1u : TileSize));
	}
	const auto stats = Merge(slices);
	if (!stats.decoded) {
		Line(fmt::format("[FRAME] unread {} reason=format {}\n", place, Trail(image, writers)));
		return;
	}
	const auto save = [&](const char* kind, const Picture& picture) {
		const auto& last = capture.use.passes[image.writes.back()];
		const auto  name = fmt::format("f{}_{:02}_{}_{:010x}{}{}{}.png", capture.frame, image.order,
		                               ShaderName(last.name, last.hash), image.address,
		                               shot.level == 0 ? "" : fmt::format("_m{}", shot.level),
		                               image.volume ? "_slices" : "", kind);
		WritePng(m_folder / name, picture);
		return name;
	};
	std::string picture = "none";
	std::string marks   = "none";
	if (std::min(shot.extent.width, shot.extent.height) >= PictureMinSide) {
		picture = save("", MakePicture(image.format, shot.extent, data));
		if (stats.nan + stats.inf != 0) {
			marks = save("_marks", MakeMarks(image.format, shot.extent, data));
		}
	}
	std::string outside = "none";
	for (const auto& above: capture.shots) {
		if (above.image == shot.image && above.level + 1 == shot.level) {
			outside = std::to_string(CountOutside(image.format, above.extent,
			                                      capture.data.subspan(above.offset, above.size),
			                                      shot.extent, data));
		}
	}
	const auto banded = std::count_if(slices.begin(), slices.end(), [](const Stats& slice) {
		return slice.bands.spread >= BandSpread;
	});
	Line(fmt::format("[FRAME] {} texels={} nan={} inf={} zero={} dark_tiles={}/{} zero_tiles={} "
	                 "bands={:.2f}@{}/{} banded={}/{} outside={}{} picture={} marks={} {}\n",
	                 place, stats.texels, stats.nan, stats.inf, stats.zero, stats.dark_tiles,
	                 stats.tiles, stats.zero_tiles, stats.bands.spread, stats.bands.row,
	                 stats.bands.period, banded, slices.size(), outside, Values(stats), picture,
	                 marks, Trail(image, writers)));
	for (size_t z = 0; z < slices.size() && image.volume; z++) {
		const auto& slice = slices[z];
		Line(fmt::format(
		         "[FRAME] slice frame={} image=0x{:010x} order={} level={} z={} nan={} inf={} "
		         "zero={} zero_rows={:.2f} bands={:.2f}@{}/{}{}\n",
		         capture.frame, image.address, image.order, shot.level, z, slice.nan, slice.inf,
		         slice.zero, fmt::join(slice.zero_rows, "/"), slice.bands.spread, slice.bands.row,
		         slice.bands.period, Values(slice)),
		     false);
	}
}

} // namespace Libs::Graphics::FrameCensus
