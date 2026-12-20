#include "graphics/host_gpu/renderer/cache/speedLog.h"

#include "common/debugCounters.h"
#include "common/emulatorConfig.h"
#include "common/logging/log.h"
#include "graphics/guest_gpu/pm4.h"
#include "kernel/memory.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <fmt/format.h>
#include <mutex>
#include <unordered_map>
#include <vector>
#include <xxhash.h>

namespace Libs::Graphics::SpeedLog {

namespace {

using Clock   = std::chrono::steady_clock;
using Counter = Common::DebugCounters::Counter;

constexpr auto     WINDOW          = std::chrono::seconds(10);
constexpr auto     SAMPLE_INTERVAL = std::chrono::milliseconds(250);
constexpr auto     SAMPLE_TIMEOUT  = std::chrono::seconds(2);
constexpr uint64_t SAMPLE_BLOCK    = 64 * 1024;
constexpr uint64_t SAMPLE_LIMIT    = 32 * 1024 * 1024;
constexpr size_t   MAX_TEXTURES    = 4096;
constexpr size_t   SHOWN_TEXTURES  = 6;
constexpr size_t   SHOWN_WAITS     = 6;

struct Texture {
	uint64_t     address = 0;
	uint64_t     size    = 0;
	uint64_t     image   = 0;
	vk::Extent3D extent;
	uint32_t              layers         = 0;
	uint32_t              levels         = 0;
	uint32_t              format         = 0;
	uint32_t              uploads        = 0;
	uint32_t              new_images     = 0;
	uint32_t              cpu_written    = 0;
	uint32_t              gpu_written    = 0;
	uint64_t              writer         = 0;
	uint64_t              written_bytes  = 0;
	uint64_t              sampled_blocks = 0;
	uint64_t              changed_blocks = 0;
};

struct State {
	std::mutex                                                   mutex;
	std::unordered_map<uint64_t, Texture>                        textures;
	std::array<uint64_t, static_cast<size_t>(Counter::Count)>    counters {};
	Clock::time_point                                            window {};
	Clock::time_point                                            sample {};
	uint64_t                                                     sampled = 0;
	std::vector<uint64_t>                                        hashes;
	std::vector<uint8_t>                                         block;
};

struct Wait {
	std::atomic<uint64_t> count {0};
	std::atomic<uint64_t> nanoseconds {0};
};

std::array<Wait, WAIT_CAUSES> g_waits;

std::string WaitName(uint32_t cause) {
	switch (cause) {
		case WAIT_DRAW_COUNT: return "indirect draw count";
		case WAIT_NO_PACKET: return "outside packets";
		case WAIT_GUEST_READ: return "read by the game's CPU code";
		case Pm4::IT_NOP: return "NOP";
		case Pm4::IT_DISPATCH_DIRECT: return "DISPATCH_DIRECT";
		case Pm4::IT_DISPATCH_INDIRECT: return "DISPATCH_INDIRECT";
		case Pm4::IT_DRAW_INDIRECT: return "DRAW_INDIRECT";
		case Pm4::IT_DRAW_INDEX_INDIRECT: return "DRAW_INDEX_INDIRECT";
		case Pm4::IT_DRAW_INDIRECT_MULTI: return "DRAW_INDIRECT_MULTI";
		case Pm4::IT_DRAW_INDEX_INDIRECT_MULTI: return "DRAW_INDEX_INDIRECT_MULTI";
		case Pm4::IT_DRAW_INDEX_2: return "DRAW_INDEX_2";
		case Pm4::IT_DRAW_INDEX_AUTO: return "DRAW_INDEX_AUTO";
		case Pm4::IT_DRAW_INDEX_OFFSET_2: return "DRAW_INDEX_OFFSET_2";
		case Pm4::IT_WAIT_REG_MEM: return "WAIT_REG_MEM";
		case Pm4::IT_COPY_DATA: return "COPY_DATA";
		case Pm4::IT_DMA_DATA: return "DMA_DATA";
		case Pm4::IT_RELEASE_MEM: return "RELEASE_MEM";
		case Pm4::IT_INDIRECT_BUFFER: return "INDIRECT_BUFFER";
		default: return fmt::format("packet 0x{:02x}", cause);
	}
}

std::string TakeWaits(double seconds) {
	struct Shown {
		uint32_t cause       = 0;
		uint64_t count       = 0;
		uint64_t nanoseconds = 0;
	};
	std::vector<Shown> shown;
	for (uint32_t cause = 0; cause < WAIT_CAUSES; cause++) {
		auto&       wait = g_waits[cause];
		const Shown taken {cause, wait.count.exchange(0), wait.nanoseconds.exchange(0)};
		if (taken.count != 0) {
			shown.push_back(taken);
		}
	}
	std::ranges::sort(shown, std::greater {}, &Shown::nanoseconds);
	shown.resize(std::min(shown.size(), SHOWN_WAITS));
	std::string text;
	for (const auto& wait: shown) {
		text += fmt::format("{}{} {:.1f} in {:.1f} ms", text.empty() ? "[SPEED]   waits for the GPU by cause, per second: " : ", ",
		                    WaitName(wait.cause), static_cast<double>(wait.count) / seconds,
		                    static_cast<double>(wait.nanoseconds) * 1e-6 / seconds);
	}
	return text.empty() ? text : text + "\n";
}

std::string Writer(const Texture& texture) {
	if (texture.gpu_written == 0) {
		return {};
	}
	const auto size = static_cast<double>(texture.written_bytes) * 1e-6;
	return texture.writer == 0
	           ? fmt::format(" (last: fill or copy packet, {:.2f} MB)", size)
	           : fmt::format(" (last: shader {:016x}, {:.2f} MB)", texture.writer, size);
}

State& GetState() {
	static auto* state = new State;
	return *state;
}

std::vector<uint64_t> HashBlocks(State& state, const Texture& texture) {
	state.block.resize(SAMPLE_BLOCK);
	std::vector<uint64_t> hashes;
	for (uint64_t offset = 0; offset < texture.size; offset += SAMPLE_BLOCK) {
		const auto bytes = std::min(SAMPLE_BLOCK, texture.size - offset);
		if (!LibKernel::Memory::TryReadBacking(texture.address + offset, state.block.data(), bytes)) {
			return {};
		}
		hashes.push_back(XXH3_64bits(state.block.data(), bytes));
	}
	return hashes;
}

// Follows one texture at a time from one upload to its next, so the hashing stays cheap.
void SampleBlocks(State& state, uint64_t key, Texture& texture) {
	const auto now = Clock::now();
	if (state.sampled == key) {
		const auto hashes = HashBlocks(state, texture);
		if (hashes.size() == state.hashes.size()) {
			texture.sampled_blocks += hashes.size();
			for (size_t i = 0; i < hashes.size(); i++) {
				texture.changed_blocks += hashes[i] != state.hashes[i] ? 1 : 0;
			}
		}
		state.sampled = 0;
		state.sample  = now;
		return;
	}
	const bool due = state.sampled == 0 ? now - state.sample >= SAMPLE_INTERVAL
	                                    : now - state.sample >= SAMPLE_TIMEOUT;
	if (!due || texture.uploads < 2 || texture.size > SAMPLE_LIMIT) {
		return;
	}
	state.hashes  = HashBlocks(state, texture);
	state.sampled = state.hashes.empty() ? 0 : key;
	state.sample  = now;
}

void PrintSlowOptions() {
	std::string options;
	const auto  add = [&](bool enabled, const char* name) {
        if (enabled) {
            options += options.empty() ? "" : ", ";
            options += name;
        }
	};
	add(Config::GetShaderLogDirection() != Config::LogDirection::Silent, "shader log");
	add(Config::GraphicsDebugDumpEnabled(), "graphics debug dump");
	add(Config::CommandBufferDumpEnabled(), "command buffer dump");
	add(Config::VulkanValidationEnabled(), "Vulkan validation");
	add(Config::ShaderValidationEnabled(), "shader validation");
	add(Config::GpuAssistedValidationEnabled(), "GPU-assisted validation");
	add(!Config::ShaderCacheEnabled(), "shader cache off");
	Log::WriteToConsoleAndLog(
	    fmt::format("[SPEED] options that slow the game down: {}\n", options.empty() ? "none" : options));
}

} // namespace

void GpuWait(uint64_t nanoseconds) {
	auto& wait = g_waits[g_wait_cause];
	wait.count.fetch_add(1, std::memory_order_relaxed);
	wait.nanoseconds.fetch_add(nanoseconds, std::memory_order_relaxed);
}

void TextureUpload(const ImageInfo& info, const Upload& upload) {
	auto&            state = GetState();
	std::scoped_lock lock(state.mutex);
	if (state.textures.size() > MAX_TEXTURES) {
		state.textures.clear();
		state.sampled = 0;
	}
	const auto key     = info.data.address ^ (info.data.size << 20u);
	auto&      texture = state.textures[key];
	texture.new_images += texture.image != upload.image ? 1 : 0;
	texture.address = info.data.address;
	texture.size    = info.data.size;
	texture.image   = upload.image;
	texture.extent  = info.extent;
	texture.layers  = info.resources.layers;
	texture.levels  = info.resources.levels;
	texture.format  = static_cast<uint32_t>(info.guest_format);
	texture.uploads++;
	texture.cpu_written += upload.cpu_written ? 1 : 0;
	texture.gpu_written += upload.gpu_written ? 1 : 0;
	if (upload.gpu_written) {
		texture.writer        = upload.writer;
		texture.written_bytes = upload.written_bytes;
	}
	if (upload.cpu_written && !upload.gpu_written) {
		SampleBlocks(state, key, texture);
	}
}

void Flip() {
	auto&            state = GetState();
	std::scoped_lock lock(state.mutex);
	const auto       now   = Clock::now();
	const auto       reset = [&] {
        for (size_t i = 0; i < state.counters.size(); i++) {
            state.counters[i] = Common::DebugCounters::Get(static_cast<Counter>(i));
        }
        state.window = now;
	};
	if (state.window == Clock::time_point {}) {
		PrintSlowOptions();
		reset();
		return;
	}
	if (now - state.window < WINDOW) {
		return;
	}
	const auto seconds = std::chrono::duration<double>(now - state.window).count();
	const auto rate    = [&](Counter counter) {
        const auto i = static_cast<size_t>(counter);
        return static_cast<double>(Common::DebugCounters::Get(counter) - state.counters[i]) / seconds;
	};
	constexpr double MS = 1e-6;
	constexpr double MB = 1e-6;
	auto             text = fmt::format(
        "[SPEED] {:.1f} fps, per second: draws {:.0f}, dispatches {:.0f}, submits {:.0f}, guest GPU thread {:.0f} ms, "
	                "waits for the GPU {:.0f} in {:.0f} ms, shaders {:.1f} in {:.0f} ms, pipelines {:.1f} in {:.0f} ms, "
	                "textures up {:.0f} MB down {:.0f} MB, buffers up {:.0f} MB down {:.0f} MB, guest write faults {:.0f}\n",
        rate(Counter::FlipsRequested), rate(Counter::Draws), rate(Counter::Dispatches),
        rate(Counter::QueueSubmits), rate(Counter::GpuThreadBusyNs) * MS, rate(Counter::GpuWaits),
        rate(Counter::GpuWaitNs) * MS, rate(Counter::ShadersCompiled),
        rate(Counter::ShaderCompileNs) * MS, rate(Counter::PipelinesCreated),
        rate(Counter::PipelineCreateNs) * MS, rate(Counter::TextureUploadBytes) * MB,
        rate(Counter::TextureDownloadBytes) * MB, rate(Counter::BufferUploadBytes) * MB,
        rate(Counter::BufferDownloadBytes) * MB, rate(Counter::GpuFaults));

	text += TakeWaits(seconds);

	std::vector<Texture*> shown;
	for (auto& [key, texture]: state.textures) {
		if (texture.uploads > 1) {
			shown.push_back(&texture);
		}
	}
	const auto count = std::min(shown.size(), SHOWN_TEXTURES);
	std::ranges::partial_sort(shown, shown.begin() + static_cast<ptrdiff_t>(count), std::greater {},
	                          [](const Texture* t) { return t->size * t->uploads; });
	shown.resize(count);
	for (const auto* t: shown) {
		text += fmt::format("[SPEED]   texture 0x{:x} {}x{}x{} layers {} mips {} format {}: {} uploads of {:.2f} MB, "
		                    "CPU wrote {}, GPU wrote {}{}, new image {}, changed blocks {} of {}\n",
		                    t->address, t->extent.width, t->extent.height, t->extent.depth, t->layers,
		                    t->levels, t->format, t->uploads, static_cast<double>(t->size) * MB,
		                    t->cpu_written, t->gpu_written, Writer(*t), t->new_images, t->changed_blocks,
		                    t->sampled_blocks);
	}
	for (auto& [key, texture]: state.textures) {
		texture.uploads        = 0;
		texture.new_images     = 0;
		texture.cpu_written    = 0;
		texture.gpu_written    = 0;
		texture.sampled_blocks = 0;
		texture.changed_blocks = 0;
	}
	Log::WriteToConsoleAndLog(text);
	reset();
}

} // namespace Libs::Graphics::SpeedLog
