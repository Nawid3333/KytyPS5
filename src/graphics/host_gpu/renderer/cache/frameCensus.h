#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_FRAMECENSUS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_FRAMECENSUS_H_

// [LAB] Tester builds only: every few seconds, the colour and storage images a frame wrote are read
// back; each gets a line with NaN/Inf counts, dark 8x8 tiles and the shaders that bound it for
// writing, and a small picture. The lines and pictures of a run go to a folder of its own under
// _Shaders/census, the lines to the log as well. A tester only plays; nothing is left out.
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
#include <string_view>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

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

// A shader (its stage and hash), or a write of the emulator itself (its name and hash 0).
struct Writer {
	const char* name = "none";
	uint64_t    hash = 0;
	uint32_t    step = 0; // place among all image writes of the frame

	[[nodiscard]] bool Same(const Writer& other) const {
		return hash == other.hash && std::string_view(name) == other.name;
	}
};

struct WrittenImage {
	uint32_t            index  = 0;
	uint64_t            serial = 0; // the slot of a freed image is used again in the same frame
	Writer              last;
	std::vector<Writer> writers; // the distinct ones, by first write
};

struct Shot {
	uint64_t     address = 0;
	vk::Format   format  = vk::Format::eUndefined;
	uint32_t     width   = 0;
	uint32_t     height  = 0;
	uint32_t     order   = 0; // among the images of the frame, by first write
	uint64_t     offset  = 0;
	uint64_t     size    = 0;
	WrittenImage written;
};

struct Capture {
	uint64_t                 frame = 0;
	std::vector<Shot>        shots;
	std::vector<Shot>        left; // over the byte limit; the next captures take them first
	uint32_t                 other     = 0; // of a kind that is not read back, such as depth
	uint64_t                 bytes     = 0;
	uint64_t                 record_us = 0;
	std::span<const uint8_t> data;
};

inline constexpr uint32_t TileSize         = 8;
inline constexpr uint32_t PictureMaxWidth  = 320;
inline constexpr uint64_t FirstFrame       = 600;
inline constexpr uint64_t FrameInterval    = 900;
inline constexpr uint32_t MaxCaptures      = 24;
inline constexpr uint32_t MinImageSide     = 64;
inline constexpr uint64_t MaxCaptureBytes  = 128ull << 20u;
inline constexpr uint64_t SampleAllLimit   = 1ull << 21u;
inline constexpr double   DarkFraction     = 0.05;
inline constexpr double   BrightImageFloor = 0.02;
inline constexpr size_t   MaxListedWriters = 24;

[[nodiscard]] bool  DecodeTexel(vk::Format format, const uint8_t* texel, std::array<double, 4>& out,
                                uint32_t& channels);
[[nodiscard]] Stats Analyze(vk::Format format, uint32_t width, uint32_t height,
                            std::span<const uint8_t> data);
[[nodiscard]] Picture     MakePicture(vk::Format format, uint32_t width, uint32_t height,
                                      std::span<const uint8_t> data);
[[nodiscard]] std::string WriterName(const Writer& writer);
[[nodiscard]] std::string WriterList(std::span<const Writer> writers);

[[nodiscard]] constexpr bool IsCaptureFrame(uint64_t frame) {
	return frame >= FirstFrame && (frame - FirstFrame) % FrameInterval == 0 &&
	       (frame - FirstFrame) / FrameInterval < MaxCaptures;
}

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

// Which images a frame writes, and which of them a capture reads back.
class Recorder {
public:
	// The writer is `operation` for a write of the emulator itself, else the shader in scope.
	void NoteWritten(uint32_t index, uint64_t serial, const char* operation = nullptr);
	// An image that takes over the content of another one takes over its writers too.
	void NoteCopied(uint32_t index, uint64_t serial, uint64_t source_serial);
	// The images of the frame that ends here, by first write; empty unless it is a capture frame.
	[[nodiscard]] std::vector<WrittenImage> EndFrame(uint64_t frame);
	// Shares out the byte limit: the images read back least often so far come first.
	[[nodiscard]] Capture Plan(uint64_t frame, std::vector<Shot> images, uint64_t max_bytes);

private:
	using ImageKey = std::tuple<uint64_t, vk::Format, uint32_t, uint32_t>;

	bool                                 m_recording = false;
	uint32_t                             m_steps     = 0;
	std::vector<WrittenImage>            m_written;
	std::unordered_map<uint64_t, size_t> m_positions; // by serial
	std::map<ImageKey, uint32_t>         m_read_back;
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
	void Line(const std::string& line);
	void Run(const Capture& capture);

	std::filesystem::path m_root;
	std::filesystem::path m_folder;
	std::ofstream         m_lines;
	std::atomic<bool>     m_busy = false;
	std::jthread          m_thread;
};

} // namespace Libs::Graphics::FrameCensus

#endif
