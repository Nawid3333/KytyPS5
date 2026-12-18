#include "graphics/host_gpu/renderer/treeTrace.h"

#include "common/logging/log.h"
#include "graphics/host_gpu/graphicContext.h"
#include "kernel/memory.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <deque>
#include <fmt/format.h>
#include <mutex>
#include <unordered_map>

namespace Libs::Graphics::TreeTrace {

namespace {

constexpr uint64_t RING_SIZE     = 32ull * 1024 * 1024;
constexpr uint64_t COPY_LIMIT    = 8192;
constexpr uint64_t COPY_ALIGN    = 16;
constexpr uint64_t CODE_LIMIT    = 32768;
constexpr uint64_t CODE_PAGE     = 256;
constexpr uint32_t S_ENDPGM      = 0xbf810000u;
constexpr uint32_t UNWRITTEN     = 0xdeadbeefu;
constexpr size_t   WALK_LINKS    = 15;
constexpr size_t   WORDS_PER_ROW = 1024;
constexpr size_t   IDLE_INPUTS   = 64;

constexpr std::array WATCHED {
    0x18dba45f6c7ee0fdull, 0x9a6c5b2461b4a526ull, 0xaa37437da210b425ull, 0x89e843540f437e7eull,
    0x96649243f2fe0c0aull, 0x9879c381245facbeull, 0xbc9e69f5f5c7ec89ull, 0x94b67b8cb0133568ull,
    0x93f9de3cde8f0554ull, 0x88f08baaf878f82cull, 0x9fd107ef882f4912ull};

constexpr std::array LINK_SHADERS {0x9879c381245facbeull, 0x88f08baaf878f82cull,
                                   0x9fd107ef882f4912ull};

struct Copy {
	uint64_t position = 0;
	uint64_t hash     = 0;
	uint64_t tick     = 0;
	uint32_t dispatch = 0;
	uint32_t binding  = 0;
	bool     after    = false;
	Source   source;
	uint64_t copied = 0;
};

struct Inputs {
	uint32_t              dispatch = 0;
	uint64_t              hash     = 0;
	std::vector<uint32_t> user_data;
	std::vector<uint32_t> tables;
};

std::mutex                                          g_mutex;
GraphicContext*                                     g_graphics = nullptr;
vk::Buffer                                          g_buffer   = nullptr;
vk::DeviceMemory                                    g_memory   = nullptr;
uint8_t*                                            g_mapped   = nullptr;
uint64_t                                            g_position = 0;
uint32_t                                            g_next_id  = 0;
std::deque<Copy>                                    g_copies;
std::deque<Inputs>                                  g_inputs;
std::unordered_map<uint64_t, std::vector<uint32_t>> g_code;
bool                                                g_reported = false;

void Write(const std::string& text) {
	Log::WriteToConsoleAndLog(text);
}

bool CreateBuffer() {
	if (g_mapped != nullptr || g_graphics == nullptr) {
		return g_mapped != nullptr;
	}
	vk::BufferCreateInfo info {};
	info.size        = RING_SIZE;
	info.usage       = vk::BufferUsageFlagBits::eTransferDst;
	info.sharingMode = vk::SharingMode::eExclusive;
	if (g_graphics->device.createBuffer(&info, nullptr, &g_buffer) != vk::Result::eSuccess) {
		g_graphics = nullptr;
		return false;
	}
	vk::MemoryRequirements requirements {};
	g_graphics->device.getBufferMemoryRequirements(g_buffer, &requirements);
	vk::PhysicalDeviceMemoryProperties memory {};
	g_graphics->physical_device.getMemoryProperties(&memory);
	const auto wanted =
	    vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent;
	uint32_t type = UINT32_MAX;
	for (uint32_t i = 0; i < memory.memoryTypeCount && type == UINT32_MAX; i++) {
		const auto flags = memory.memoryTypes[i].propertyFlags;
		if ((requirements.memoryTypeBits & (1u << i)) != 0 && (flags & wanted) == wanted) {
			type = i;
		}
	}
	vk::MemoryAllocateInfo allocate {};
	allocate.allocationSize  = requirements.size;
	allocate.memoryTypeIndex = type;
	void* mapped             = nullptr;
	if (type == UINT32_MAX ||
	    g_graphics->device.allocateMemory(&allocate, nullptr, &g_memory) != vk::Result::eSuccess ||
	    g_graphics->device.bindBufferMemory(g_buffer, g_memory, 0) != vk::Result::eSuccess ||
	    g_graphics->device.mapMemory(g_memory, 0, VK_WHOLE_SIZE, {}, &mapped) !=
	        vk::Result::eSuccess) {
		Write("[TREE] no host memory for the trace\n");
		g_graphics = nullptr;
		return false;
	}
	g_mapped = static_cast<uint8_t*>(mapped);
	Write("[TREE] tree build trace active\n");
	return true;
}

void ReadCode(uint64_t hash, uint64_t address) {
	if (g_code.contains(hash)) {
		return;
	}
	auto& code = g_code[hash];
	for (uint64_t offset = 0; offset < CODE_LIMIT; offset += CODE_PAGE) {
		std::array<uint32_t, CODE_PAGE / sizeof(uint32_t)> page {};
		if (!LibKernel::Memory::TryReadBacking(address + offset, page.data(), CODE_PAGE)) {
			return;
		}
		const auto end = std::find(page.begin(), page.end(), S_ENDPGM);
		code.insert(code.end(), page.begin(), end == page.end() ? end : end + 1);
		if (end != page.end()) {
			return;
		}
	}
}

void Record(vk::CommandBuffer buffer, const Dispatch& dispatch, std::span<const Binding> bindings,
            bool after) {
	const vk::MemoryBarrier before_copy {
	    .srcAccessMask = vk::AccessFlagBits::eMemoryWrite,
	    .dstAccessMask = vk::AccessFlagBits::eTransferRead | vk::AccessFlagBits::eTransferWrite};
	buffer.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                       vk::PipelineStageFlagBits::eTransfer, vk::DependencyFlags {}, 1,
	                       &before_copy, 0, nullptr, 0, nullptr);
	for (size_t i = 0; i < bindings.size() && i < dispatch.sources.size(); i++) {
		const auto& source = dispatch.sources[i];
		const auto  size =
		    std::min<uint64_t>(source.size, COPY_LIMIT) & ~uint64_t {sizeof(uint32_t) - 1};
		if (!bindings[i].buffer || size == 0 || (after && !source.written)) {
			continue;
		}
		if (g_position % RING_SIZE + size > RING_SIZE) {
			g_position += RING_SIZE - g_position % RING_SIZE;
		}
		const auto at = g_position % RING_SIZE;
		for (uint64_t word = 0; word < size; word += sizeof(uint32_t)) {
			std::memcpy(g_mapped + at + word, &UNWRITTEN, sizeof(UNWRITTEN));
		}
		const vk::BufferCopy region {bindings[i].offset, at, size};
		buffer.copyBuffer(bindings[i].buffer, g_buffer, 1, &region);
		Copy copy;
		copy.position = g_position;
		copy.hash     = dispatch.hash;
		copy.tick     = dispatch.tick;
		copy.dispatch = dispatch.id;
		copy.binding  = static_cast<uint32_t>(i);
		copy.after    = after;
		copy.source   = source;
		copy.copied   = size;
		if (after) {
			copy.source.cpu.clear();
		}
		g_copies.push_back(std::move(copy));
		g_position += (size + COPY_ALIGN - 1) & ~(COPY_ALIGN - 1);
	}
	while (!g_copies.empty() && g_copies.front().position + RING_SIZE < g_position + COPY_LIMIT) {
		g_copies.pop_front();
	}
	const vk::MemoryBarrier after_copy {
	    .srcAccessMask = vk::AccessFlagBits::eTransferWrite,
	    .dstAccessMask = vk::AccessFlagBits::eHostRead | vk::AccessFlagBits::eMemoryRead |
	                     vk::AccessFlagBits::eMemoryWrite};
	buffer.pipelineBarrier(
	    vk::PipelineStageFlagBits::eTransfer,
	    vk::PipelineStageFlagBits::eAllCommands | vk::PipelineStageFlagBits::eHost,
	    vk::DependencyFlags {}, 1, &after_copy, 0, nullptr, 0, nullptr);
}

void WriteRows(const std::string& label, std::span<const uint32_t> words) {
	for (size_t row = 0; row < words.size(); row += WORDS_PER_ROW) {
		const auto part = words.subspan(row, std::min(WORDS_PER_ROW, words.size() - row));
		Write(fmt::format("[TREE] {} from={}: {}\n", label, row, Words(part)));
	}
}

const char* CompareWithCpu(const Copy& copy, const std::vector<uint32_t>& words) {
	if (copy.source.cpu.size() < copy.copied) {
		return "unknown";
	}
	return std::memcmp(copy.source.cpu.data(), words.data(), copy.copied) == 0 ? "same"
	                                                                           : "different";
}

std::string DescribeWalk(const Copy& copy, const std::vector<uint32_t>& words, bool finished) {
	if (!finished) {
		return "unfinished";
	}
	const bool links =
	    std::find(LINK_SHADERS.begin(), LINK_SHADERS.end(), copy.hash) != LINK_SHADERS.end() &&
	    (words.size() == WALK_LINKS || words.size() == WALK_LINKS * 2 + 1);
	if (!links) {
		return "none";
	}
	const auto start = FindEndlessWalk(words, WALK_LINKS);
	return start >= 0 ? fmt::format("endless-from-{}", start) : "ends";
}

void WriteCopy(const Copy& copy) {
	std::vector<uint32_t> words(copy.copied / sizeof(uint32_t));
	std::memcpy(words.data(), g_mapped + copy.position % RING_SIZE, copy.copied);
	const bool finished =
	    std::any_of(words.begin(), words.end(), [](uint32_t word) { return word != UNWRITTEN; });
	const std::string cpu   = CompareWithCpu(copy, words);
	const auto        label = fmt::format(
        "#{} tick={} shader={:016x} {} {} buffer={} addr=0x{:x} size={} gpu_dirty={} cpu={} walk={}",
        copy.dispatch, copy.tick, copy.hash, copy.after ? "after" : "before",
        copy.source.written ? "read-write" : "read-only", copy.binding, copy.source.address,
        copy.source.size, copy.source.gpu_dirty ? 1 : 0, cpu, DescribeWalk(copy, words, finished));
	if (!finished) {
		Write(fmt::format("[TREE] {}\n", label));
		return;
	}
	WriteRows(label, words);
	if (cpu == "different") {
		std::vector<uint32_t> guest(words.size());
		std::memcpy(guest.data(), copy.source.cpu.data(), copy.copied);
		WriteRows(fmt::format("#{} buffer={} cpu words", copy.dispatch, copy.binding), guest);
	}
}

} // namespace

void Init(GraphicContext& graphics) {
	std::lock_guard lock(g_mutex);
	g_graphics = &graphics;
}

bool Watches(uint64_t hash) {
	return std::find(WATCHED.begin(), WATCHED.end(), hash) != WATCHED.end();
}

void Begin(Dispatch& dispatch, uint64_t code_address, std::span<const uint32_t> user_data,
           std::span<const uint32_t> tables) {
	std::lock_guard lock(g_mutex);
	dispatch.id = ++g_next_id;
	ReadCode(dispatch.hash, code_address);
	for (auto& source: dispatch.sources) {
		if (source.address == 0 || source.size == 0 || source.gpu_dirty) {
			continue;
		}
		source.cpu.resize(std::min(source.size, COPY_LIMIT));
		if (!LibKernel::Memory::TryReadBacking(source.address, source.cpu.data(),
		                                       source.cpu.size())) {
			source.cpu.clear();
		}
	}
	g_inputs.push_back({dispatch.id,
	                    dispatch.hash,
	                    {user_data.begin(), user_data.end()},
	                    {tables.begin(), tables.end()}});
	while (g_copies.empty() ? g_inputs.size() > IDLE_INPUTS
	                        : g_inputs.front().dispatch < g_copies.front().dispatch) {
		g_inputs.pop_front();
	}
}

void CopyBefore(vk::CommandBuffer buffer, const Dispatch& dispatch,
                std::span<const Binding> bindings) {
	std::lock_guard lock(g_mutex);
	if (CreateBuffer()) {
		Record(buffer, dispatch, bindings, false);
	}
}

void CopyAfter(vk::CommandBuffer buffer, const Dispatch& dispatch,
               std::span<const Binding> bindings) {
	std::lock_guard lock(g_mutex);
	if (g_mapped != nullptr) {
		Record(buffer, dispatch, bindings, true);
	}
}

void Report() {
	std::lock_guard lock(g_mutex);
	if (g_reported || g_mapped == nullptr) {
		return;
	}
	g_reported = true;
	Write(fmt::format("[TREE] ===== {} buffer copies of {} tree build dispatches =====\n",
	                  g_copies.size(), g_next_id));
	for (const auto& [hash, code]: g_code) {
		WriteRows(fmt::format("code shader={:016x} words={}", hash, code.size()), code);
	}
	for (const auto& input: g_inputs) {
		WriteRows(fmt::format("user #{} shader={:016x}", input.dispatch, input.hash),
		          input.user_data);
		WriteRows(fmt::format("tables #{} shader={:016x}", input.dispatch, input.hash),
		          input.tables);
	}
	for (const auto& copy: g_copies) {
		WriteCopy(copy);
	}
	Write("[TREE] ===== end =====\n");
}

} // namespace Libs::Graphics::TreeTrace
