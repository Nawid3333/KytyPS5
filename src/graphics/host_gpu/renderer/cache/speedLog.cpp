#include "graphics/host_gpu/renderer/cache/speedLog.h"

#include "common/debugCounters.h"
#include "common/emulatorConfig.h"
#include "common/logging/log.h"
#include "graphics/guest_gpu/pm4.h"
#include "kernel/memory.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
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
constexpr size_t   SHOWN_FAULTS    = 8;
constexpr uint32_t FAULT_REGION_SHIFT = 20;
constexpr uint32_t FAULT_PAGE_SHIFT   = 12;
constexpr size_t   FAULT_REGIONS      = 4096;
constexpr size_t   FAULT_PROBES       = 16;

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

struct FaultRegion {
	std::atomic<uint64_t>                region {0};
	std::atomic<uint32_t>                writes {0};
	std::atomic<uint32_t>                reads {0};
	std::array<std::atomic<uint64_t>, 4> pages {};
};

std::array<FaultRegion, FAULT_REGIONS> g_fault_regions;
std::atomic<uint64_t>                  g_faults_elsewhere {0};
std::atomic<uint64_t>                  g_write_faults {0};
std::atomic<uint64_t>                  g_write_fault_ns {0};
std::atomic<uint64_t>                  g_write_faults_next_page {0};
std::atomic<uint64_t>                  g_read_fault_ns {0};
thread_local uint64_t                  g_last_fault_page = 0;

std::string TakeFaults(double seconds) {
	struct Shown {
		uint64_t region = 0;
		uint32_t writes = 0;
		uint32_t reads  = 0;
		int      pages  = 0;
	};
	std::vector<Shown> shown;
	uint64_t           regions = 0;
	for (auto& slot: g_fault_regions) {
		Shown taken {slot.region.load(), slot.writes.exchange(0), slot.reads.exchange(0)};
		for (auto& pages: slot.pages) {
			taken.pages += std::popcount(pages.exchange(0));
		}
		slot.region.store(0);
		if (taken.writes + taken.reads != 0) {
			shown.push_back(taken);
			regions++;
		}
	}
	const auto elsewhere = g_faults_elsewhere.exchange(0);
	const auto writes    = g_write_faults.exchange(0);
	const auto next_page = g_write_faults_next_page.exchange(0);
	const auto write_ms  = static_cast<double>(g_write_fault_ns.exchange(0)) * 1e-6 / seconds;
	const auto read_ms   = static_cast<double>(g_read_fault_ns.exchange(0)) * 1e-6 / seconds;
	if (shown.empty()) {
		return {};
	}
	std::ranges::sort(shown, std::greater {}, [](const Shown& s) { return s.writes + s.reads; });
	shown.resize(std::min(shown.size(), SHOWN_FAULTS));
	std::string text = fmt::format(
	    "[SPEED]   memory faults, per second: writes take {:.1f} ms, reads {:.1f} ms, {:.0f}% of the writes "
	    "follow the thread's previous page; in {} regions of 1 MB: ",
	    write_ms, read_ms,
	    writes == 0 ? 0.0 : 100.0 * static_cast<double>(next_page) / static_cast<double>(writes), regions);
	for (size_t i = 0; i < shown.size(); i++) {
		const auto& s = shown[i];
		text += fmt::format("{}0x{:x} {:.0f} writes {:.0f} reads ({} pages)", i == 0 ? "" : ", ",
		                    s.region << FAULT_REGION_SHIFT, s.writes / seconds, s.reads / seconds, s.pages);
	}
	if (elsewhere != 0) {
		text += fmt::format(", not listed {:.0f}", static_cast<double>(elsewhere) / seconds);
	}
	return text + "\n";
}

std::string WaitName(uint32_t cause) {
	switch (cause) {
		case WAIT_DRAW_COUNT: return "indirect draw count";
		case WAIT_NO_PACKET: return "outside packets";
		case WAIT_GUEST_READ: return "read by the game's CPU code";
		case WAIT_BACKGROUND: return "background thread (stalls nothing)";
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

constexpr std::array<const char*, static_cast<size_t>(Phase::Count)> PHASE_NAMES {
    "packets and registers", "shader resources", "pipelines", "textures", "texture uploads", "buffers",
    "render targets", "descriptors", "draw recording", "page protection", "submits", "waiting for the GPU"};

std::string TakePhases(double seconds) {
	std::array<std::pair<uint64_t, const char*>, PHASE_NAMES.size()> phases;
	for (size_t i = 0; i < phases.size(); i++) {
		phases[i] = {g_phase_ns[i].exchange(0, std::memory_order_relaxed), PHASE_NAMES[i]};
	}
	std::ranges::sort(phases, std::greater {});
	std::string text = "[SPEED]   guest GPU thread by work, ms per second: ";
	for (size_t i = 0; i < phases.size(); i++) {
		text += fmt::format("{}{} {:.0f}", i == 0 ? "" : ", ", phases[i].second,
		                    static_cast<double>(phases[i].first) * 1e-6 / seconds);
	}
	return text + "\n";
}

constexpr size_t STEPS = static_cast<size_t>(ShaderRecompiler::IR::LookupSteps::Step::Count);
constexpr std::array<const char*, STEPS> STEP_NAMES {"variants", "walk", "resources", "tables", "heap", "specialization"};

// CPU cycles per nanosecond, from the first call on.
double CyclesPerNanosecond() {
	static const auto     begin  = Clock::now();
	static const uint64_t cycles = __rdtsc();
	const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - begin).count();
	return elapsed <= 0 ? 0.0 : static_cast<double>(__rdtsc() - cycles) / static_cast<double>(elapsed);
}

// The steps by time; waits for the GPU inside a step count here.
std::string StepText(const std::array<uint64_t, STEPS>& cycles, double divisor) {
	std::array<std::pair<uint64_t, const char*>, STEPS> steps;
	for (size_t i = 0; i < STEPS; i++) steps[i] = {cycles[i], STEP_NAMES[i]};
	std::ranges::sort(steps, std::greater {});
	std::string text;
	for (const auto& [value, name]: steps) {
		text += fmt::format("{}{} {:.1f}", text.empty() ? "" : ", ", name, static_cast<double>(value) / divisor);
	}
	return text;
}

struct Lookup {
	std::atomic<uint64_t> shader      = 0;
	std::atomic<uint64_t> count       = 0;
	std::atomic<uint64_t> nanoseconds = 0;
	std::atomic<uint64_t> reads       = 0;
	std::atomic<uint64_t> bytes       = 0;
	std::atomic<uint64_t> entries     = 0;
	std::atomic<uint64_t> variants    = 0;
	std::array<std::atomic<uint64_t>, STEPS> cycles {};
	std::atomic<uint64_t> heap_bytes  = 0;
	std::atomic<uint64_t> heap_probes = 0;
	std::atomic<uint64_t> mapping     = 0;
};

constexpr size_t LOOKUP_SLOTS  = 8192;
constexpr size_t LOOKUP_PROBES = 16;
constexpr size_t SHOWN_LOOKUPS = 8;

std::array<Lookup, LOOKUP_SLOTS> g_lookups;

std::string TakeLookups(double seconds) {
	struct Shown {
		uint64_t   shader      = 0;
		uint64_t   count       = 0;
		uint64_t   nanoseconds = 0;
		LookupWork work;
	};
	std::vector<Shown> shown;
	uint64_t           total = 0;
	uint64_t           count = 0;
	std::array<uint64_t, STEPS> all_steps {};
	for (auto& lookup: g_lookups) {
		Shown taken {lookup.shader.load(), lookup.count.exchange(0),
		                   lookup.nanoseconds.exchange(0),
		                   {lookup.reads.exchange(0), lookup.bytes.exchange(0),
		                    lookup.entries.exchange(0), lookup.variants.load()}};
		auto& steps = taken.work.steps;
		for (size_t i = 0; i < STEPS; i++) steps.cycles[i] = lookup.cycles[i].exchange(0);
		steps.heap_bytes    = lookup.heap_bytes.exchange(0);
		steps.heap_probes   = lookup.heap_probes.exchange(0);
		steps.mapping_words = lookup.mapping.exchange(0);
		if (taken.count != 0) {
			shown.push_back(taken);
			total += taken.nanoseconds;
			for (size_t i = 0; i < STEPS; i++) all_steps[i] += steps.cycles[i];
			count += taken.count;
		}
	}
	std::ranges::sort(shown, std::greater {}, &Shown::nanoseconds);
	const double cycles_per_ns = std::max(CyclesPerNanosecond(), 0.001);
	std::string text = fmt::format("[SPEED]   shader resources by shader, per second: reading tables {:.0f} ms "
	                               "for {:.0f} lookups of {} shaders",
	                               static_cast<double>(total) * 1e-6 / seconds,
	                               static_cast<double>(count) / seconds, shown.size());
	text += fmt::format(" (ms by step: {})", StepText(all_steps, cycles_per_ns * 1e6 * seconds));
	shown.resize(std::min(shown.size(), SHOWN_LOOKUPS));
	for (const auto& lookup: shown) {
		const auto each = [&](uint64_t value) {
			return static_cast<double>(value) / static_cast<double>(lookup.count);
		};
		text += fmt::format(", {:016x} {:.1f} ms in {:.0f} (each {:.1f} reads, {:.2f} KB, "
		                    "{:.1f} table entries, {:.0f} mapping words, heap {:.2f} KB {:.0f} probes; us: {}; {} variants)",
		                    lookup.shader, static_cast<double>(lookup.nanoseconds) * 1e-6 / seconds,
		                    static_cast<double>(lookup.count) / seconds, each(lookup.work.reads),
		                    each(lookup.work.bytes) / 1024.0, each(lookup.work.entries),
		                    each(lookup.work.steps.mapping_words), each(lookup.work.steps.heap_bytes) / 1024.0,
		                    each(lookup.work.steps.heap_probes),
		                    StepText(lookup.work.steps.cycles, cycles_per_ns * 1e3 * static_cast<double>(lookup.count)),
		                    lookup.work.variants);
	}
	return text + "\n";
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

void ShaderLookup(uint64_t shader, uint64_t nanoseconds, const LookupWork& work) {
	for (size_t i = 0; i < LOOKUP_PROBES; i++) {
		auto&    lookup = g_lookups[(shader + i) % LOOKUP_SLOTS];
		uint64_t owner  = lookup.shader.load(std::memory_order_relaxed);
		if (owner == 0 && lookup.shader.compare_exchange_strong(owner, shader)) {
			owner = shader;
		}
		if (owner == shader) {
			lookup.count.fetch_add(1, std::memory_order_relaxed);
			lookup.nanoseconds.fetch_add(nanoseconds, std::memory_order_relaxed);
			lookup.reads.fetch_add(work.reads, std::memory_order_relaxed);
			lookup.bytes.fetch_add(work.bytes, std::memory_order_relaxed);
			lookup.entries.fetch_add(work.entries, std::memory_order_relaxed);
			lookup.variants.store(work.variants, std::memory_order_relaxed);
			for (size_t i = 0; i < STEPS; i++) {
				lookup.cycles[i].fetch_add(work.steps.cycles[i], std::memory_order_relaxed);
			}
			lookup.heap_bytes.fetch_add(work.steps.heap_bytes, std::memory_order_relaxed);
			lookup.heap_probes.fetch_add(work.steps.heap_probes, std::memory_order_relaxed);
			lookup.mapping.fetch_add(work.steps.mapping_words, std::memory_order_relaxed);
			return;
		}
	}
}

void MemoryFault(uint64_t address, bool write, uint64_t nanoseconds) {
	if (write) {
		const auto fault_page = address >> FAULT_PAGE_SHIFT;
		const auto previous   = std::exchange(g_last_fault_page, fault_page);
		g_write_faults.fetch_add(1, std::memory_order_relaxed);
		g_write_fault_ns.fetch_add(nanoseconds, std::memory_order_relaxed);
		if (fault_page == previous + 1) {
			g_write_faults_next_page.fetch_add(1, std::memory_order_relaxed);
		}
	} else {
		g_read_fault_ns.fetch_add(nanoseconds, std::memory_order_relaxed);
	}
	const auto region = address >> FAULT_REGION_SHIFT;
	for (size_t probe = 0; probe < FAULT_PROBES; probe++) {
		auto&    slot  = g_fault_regions[(region + probe) % FAULT_REGIONS];
		uint64_t owner = 0;
		if (!slot.region.compare_exchange_strong(owner, region, std::memory_order_relaxed) &&
		    owner != region) {
			continue;
		}
		const auto page = (address >> FAULT_PAGE_SHIFT) & 0xffu;
		(write ? slot.writes : slot.reads).fetch_add(1, std::memory_order_relaxed);
		slot.pages[page / 64].fetch_or(uint64_t {1} << (page % 64), std::memory_order_relaxed);
		return;
	}
	g_faults_elsewhere.fetch_add(1, std::memory_order_relaxed);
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

	text += TakePhases(seconds);
	text += TakeLookups(seconds);
	text += TakeWaits(seconds);
	text += TakeFaults(seconds);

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
