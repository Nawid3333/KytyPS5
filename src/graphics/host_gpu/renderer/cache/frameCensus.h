#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_FRAMECENSUS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_FRAMECENSUS_H_

// [LAB] Tester builds only: every few seconds, the colour images a frame wrote are read back with
// all their mips, volumes with all their slices. A folder of the run's own under _Shaders/census
// gets small pictures and census.txt: the numbers of every image (NaN, Inf, zero texels, dark
// tiles, bands of dark rows, mip texels that do not follow from the mip above) and, for every
// shader that wrote it, the images that shader read, so that a defect can be followed back to its
// source. texels.txt has the raw texels of small levels, such as tile masks. The image lines go to
// the log as well. A tester only plays; nothing is left out.
// The statistics follow Crispy81's F9 image statistics (fork commit af5720faf6).

#include "graphics/host_gpu/vulkanCommon.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <span>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Libs::Graphics::FrameCensus {

inline constexpr uint32_t TileSize         = 8;
inline constexpr uint32_t ZeroRows         = 8; // zero texels are counted by y mod this
inline constexpr uint32_t PictureMaxWidth  = 320;
inline constexpr uint32_t PictureMinSide   = 16;
inline constexpr uint32_t RawMaxSide       = 64; // of a level whose texels are written out
inline constexpr uint64_t FirstFrame       = 600;
inline constexpr uint64_t FrameInterval    = 1800;
inline constexpr uint32_t MaxCaptures      = 6;   // without the key
inline constexpr uint32_t SampledHeight    = 180; // of a level that is not read back in full
inline constexpr uint64_t MaxCaptureBytes  = 128ull << 20u;
inline constexpr double   DarkFraction     = 0.05;
inline constexpr double   BrightImageFloor = 0.02;
inline constexpr double   BandSpread       = 0.15; // measured on the Saros pictures of issue 2812
inline constexpr size_t   MaxListed        = 24;
// The periods of rows of tiles, or of a volume's texels, that bands are looked for with.
inline constexpr std::array<uint32_t, 2> BandPeriods {16, 8};

// Dark tiles in rows that come back every period rows; dark against the tiles around them.
struct Bands {
	double   spread = 0.0; // the share of dark tiles in row minus that in the clearest row
	uint32_t row    = 0;   // the darkest row of the period
	uint32_t period = BandPeriods.front();
};

// One slice of an image. The counts are texels; NaN and Inf in any channel, zero in all of them.
struct Stats {
	uint64_t                     texels   = 0;
	uint64_t                     nan      = 0;
	uint64_t                     inf      = 0;
	uint64_t                     zero     = 0;
	uint32_t                     channels = 0;
	std::array<double, 4>        low {};
	std::array<double, 4>        mean {};
	std::array<double, 4>        high {};
	std::array<uint64_t, 4>      finite {};    // the values that low, mean and high are made of
	std::array<double, ZeroRows> zero_rows {}; // the share of zero texels
	uint32_t                     tiles      = 0;
	uint32_t                     dark_tiles = 0;
	uint32_t                     zero_tiles = 0;
	Bands                        bands;
	bool                         decoded = false;
};

struct Picture {
	uint32_t             width  = 0;
	uint32_t             height = 0;
	std::vector<uint8_t> rgb;
};

// An image that a frame read or wrote.
struct UsedImage {
	uint32_t              index   = 0;
	uint64_t              serial  = 0; // the slot of a freed image is used again in the same frame
	uint64_t              address = 0;
	vk::Format            format  = vk::Format::eUndefined;
	vk::Extent3D          extent  = {1, 1, 1};
	uint32_t              levels  = 1;
	uint32_t              layers  = 1;
	bool                  volume  = false;
	std::vector<uint32_t> writes;            // the passes that wrote it, one after the other
	uint32_t              order   = 0;       // among the written images, by first write
	const char*           unread  = nullptr; // why it cannot be read back
	const char*           pending = "none";  // where newer content waits for the next use
	bool                  kept    = false;   // only read, with what the GPU wrote before this frame
};

// A draw or dispatch (its stage and shader), or a write of the emulator itself (its name).
struct Pass {
	const char*           name = "none";
	uint64_t              hash = 0;
	std::vector<uint32_t> reads;        // places in FrameUse::images
	bool                  heap = false; // it can read images of the image heap too, not listed here
};

struct FrameUse {
	std::vector<Pass>      passes;
	std::vector<UsedImage> images;
};

// All passes in which one shader, or one kind of write of the emulator, wrote an image.
struct Writer {
	const char*           name   = "none";
	uint64_t              hash   = 0;
	uint32_t              step   = 0; // the first of them
	uint32_t              passes = 0;
	std::vector<uint32_t> reads;
	bool                  heap = false;
};

// One level of an image: all slices of a volume, the first layer of an array.
struct Shot {
	uint32_t     image  = 0; // its place in FrameUse::images
	uint32_t     level  = 0;
	vk::Extent3D extent = {1, 1, 1};
	uint32_t     step   = 1; // every step-th row is read back, every step-th texel of it is used
	uint64_t     offset = 0;
	uint64_t     size   = 0;

	[[nodiscard]] uint32_t Rows() const { return (extent.height + step - 1) / step; }
};

struct Capture {
	uint64_t                 frame = 0;
	FrameUse                 use;
	std::vector<Shot>        shots;
	std::vector<Shot>        left; // over the byte limit; the next captures take them first
	                               // if they fit into what volumes and mips leave
	uint64_t                 bytes     = 0;
	uint64_t                 record_us = 0;
	std::span<const uint8_t> data;
};

[[nodiscard]] bool  DecodeTexel(vk::Format format, const uint8_t* texel, std::array<double, 4>& out,
                                uint32_t& channels);
[[nodiscard]] Stats Analyze(vk::Format format, uint32_t width, uint32_t height,
                            std::span<const uint8_t> data, uint32_t tile_size = TileSize);
// The bands in a grid of values, one per tile.
[[nodiscard]] Bands FindBands(std::span<const double> values, uint32_t width, uint32_t height);
// The texels of a level that lie outside the range of the texels they cover in the level above:
// none in a level made by minimum, maximum or average.
[[nodiscard]] uint64_t CountOutside(vk::Format format, vk::Extent3D above,
                                    std::span<const uint8_t> above_data, vk::Extent3D extent,
                                    std::span<const uint8_t> data);
// The first and last slice and those at one and two thirds, side by side. NaN and Inf are drawn as
// the lowest and highest value here; MakeMarks draws them alone, NaN red and Inf blue on black.
[[nodiscard]] Picture MakePicture(vk::Format format, vk::Extent3D extent,
                                  std::span<const uint8_t> data);
[[nodiscard]] Picture MakeMarks(vk::Format format, vk::Extent3D extent,
                                std::span<const uint8_t> data);
// One line per row, each texel as one hexadecimal number: its first byte is the last one written.
[[nodiscard]] std::string         RawTexels(vk::Format format, vk::Extent3D extent,
                                            std::span<const uint8_t> data);
[[nodiscard]] std::vector<Writer> Writers(const FrameUse& use, const UsedImage& image);
[[nodiscard]] std::string         WriterList(std::span<const Writer> writers);
[[nodiscard]] std::string         ReadList(const FrameUse& use, const Writer& writer);
// The shaders that wrote the images a capture reads back.
[[nodiscard]] std::vector<uint64_t> WriterHashes(const Capture& capture);
// The texels of a sampled level, without the columns that are left out.
[[nodiscard]] std::vector<uint8_t> SampleColumns(const Shot& shot, uint32_t texel_size,
                                                 std::span<const uint8_t> data);

// Captures the next frame that begins. Any thread.
void RequestCapture();

[[nodiscard]] constexpr bool IsCaptureFrame(uint64_t frame) {
	return frame >= FirstFrame && (frame - FirstFrame) % FrameInterval == 0 &&
	       (frame - FirstFrame) / FrameInterval < MaxCaptures;
}

// The draw or dispatch that this thread's image uses belong to.
class WriterScope {
public:
	WriterScope(const char* stage, uint64_t hash);
	~WriterScope();
	WriterScope(const WriterScope&)            = delete;
	WriterScope& operator=(const WriterScope&) = delete;

private:
	const char* m_stage;
	uint64_t    m_hash;
	uint64_t    m_scope;
};

// The stage and shader of that draw or dispatch; a null stage outside of one.
[[nodiscard]] std::pair<const char*, uint64_t> WriterInScope();

// Which images a frame reads and writes, and which of them a capture reads back.
class Recorder {
public:
	[[nodiscard]] bool Recording() const { return m_recording; }
	void               NoteRead(const UsedImage& image);
	void               NoteHeapRead();
	// The writer is `operation` for a write of the emulator itself, else the shader in scope.
	void NoteWritten(const UsedImage& image, const char* operation = nullptr);
	void NoteCopied(const UsedImage& image, const UsedImage& source);
	// The frame that ends here; empty unless it is a capture frame.
	[[nodiscard]] FrameUse EndFrame(uint64_t frame);
	// Shares out the byte limit. One half goes to volumes and images with mips, smallest first; the
	// rest to those read back least often so far.
	[[nodiscard]] Capture Plan(uint64_t frame, FrameUse use, uint64_t max_bytes);

private:
	using ShotKey = std::tuple<uint64_t, vk::Format, uint32_t, uint32_t, uint32_t, uint32_t>;

	uint32_t Place(const UsedImage& image);
	uint32_t PassInScope();

	bool                                   m_recording = false;
	uint64_t                               m_scope     = 0; // of the pass m_pass
	uint32_t                               m_pass      = 0;
	FrameUse                               m_use;
	std::unordered_map<uint64_t, uint32_t> m_places; // by serial
	std::map<ShotKey, uint32_t>            m_read_back;
};

// Turns the bytes of a capture into lines and pictures, on a thread of its own.
class Analyst {
public:
	explicit Analyst(std::filesystem::path root = std::filesystem::path("_Shaders") / "census")
	    : m_root(std::move(root)) {}

	// Claims the analyst for one capture; false while it works on the one before.
	[[nodiscard]] bool Claim() { return !m_busy.exchange(true); }
	void               Submit(Capture&& capture);
	void               Finish();

	[[nodiscard]] const std::filesystem::path& Folder() const { return m_folder; }

private:
	void OpenFolder();
	void Line(const std::string& line, bool log = true);
	void Run(const Capture& capture);
	void ReportShot(const Capture& capture, const Shot& shot, std::span<const Writer> writers);

	std::filesystem::path m_root;
	std::filesystem::path m_folder;
	std::ofstream         m_lines;
	std::ofstream         m_texels;
	std::atomic<bool>     m_busy = false;
	std::jthread          m_thread;
};

} // namespace Libs::Graphics::FrameCensus

#endif
