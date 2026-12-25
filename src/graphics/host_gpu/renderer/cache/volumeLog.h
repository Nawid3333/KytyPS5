#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_VOLUMELOG_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_VOLUMELOG_H_

// [LAB] Tester builds only (issue 2679, wrong colours that come and go): the life of every 3D
// image as [VOL] lines. Created, written by which shader from which memory, loaded again from guest
// memory although the GPU had written it, freed and why, and what its texels hold afterwards (a
// hash and the mean of each channel). The texels are read back every CheckInterval frames and only
// for images that a shader sampled and that changed. A line is written when something happens, not
// per draw.

#include "graphics/host_gpu/vulkanCommon.h"

#include <atomic>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Libs::Graphics {

class Image;

class VolumeLog {
public:
	static constexpr uint64_t CheckInterval  = 120;  // frames
	static constexpr uint64_t RecheckFrames  = 1200; // an image nobody was seen to change
	static constexpr uint64_t QuietFrames    = 60;   // a write after these starts a new burst
	static constexpr uint32_t BurstPasses    = 4;    // of a burst that are listed one by one
	static constexpr uint64_t MaxImageBytes  = 4ull << 20u;
	static constexpr uint64_t MaxCheckBytes  = 16ull << 20u;
	static constexpr uint32_t MaxLines       = 20000;
	static constexpr uint32_t MaxExtentLines = 200;

	struct Shot {
		uint64_t     serial  = 0;
		uint64_t     address = 0;
		vk::Format   format  = vk::Format::eUndefined;
		vk::Extent3D extent  = {1, 1, 1};
		uint64_t     offset  = 0;
		uint64_t     size    = 0;
		uint32_t     writes  = 0;
		uint32_t     loads   = 0;
		uint64_t     writer  = 0;
	};

	// Every call holds the texture cache's lock.
	void Created(const Image& image, std::string_view overlaps);
	void Loaded(const Image& image, std::string_view source);
	void Written(const Image& image, std::string_view operation);
	void Sampled(const Image& image);
	void Freed(const Image& image, std::string_view reason);
	void OtherExtent(const Image& image, uint32_t binding, vk::Extent3D requested,
	                 std::string_view result);
	void Line(const std::string& text);

	// Whether the pass being bound starts or continues a burst that is listed one by one.
	[[nodiscard]] bool TakePass() { return std::exchange(m_pass, false); }

	void               SetFrame(uint64_t frame) { m_frame = frame; }
	[[nodiscard]] bool CheckDue() const { return m_frame % CheckInterval == 0 && !m_busy; }
	// The images to read back now; the caller fills the buffer in this order.
	[[nodiscard]] bool Wanted(const Image& image, Shot& shot);
	void               Submit(uint64_t frame, std::vector<Shot>&& shots, std::span<const uint8_t> data);
	void               Claim() { m_busy = true; }

private:
	struct State {
		uint64_t last_write   = 0;
		uint32_t burst        = 0;
		uint32_t writes       = 0; // since the last check
		uint32_t loads        = 0;
		uint64_t writer       = 0;
		uint64_t checked      = 0;
		uint64_t checks       = 0;
		bool     sampled      = false;
		bool     ever_written = false;
	};

	std::unordered_map<uint64_t, State>    m_states; // by Image::serial
	std::unordered_map<uint64_t, uint64_t> m_hashes; // of the analysis thread
	std::atomic<uint64_t>                  m_frame        = 0;
	std::atomic<uint32_t>                  m_lines        = 0;
	uint32_t                               m_extent_lines = 0;
	bool                                   m_pass         = false;
	std::atomic<bool>                      m_busy         = false;
	std::jthread                           m_thread;
};

} // namespace Libs::Graphics

#endif
