#include "graphics/host_gpu/renderer/treeTrace.h"

#include "common/emulatorConfig.h"
#include "common/file.h"
#include "common/logging/log.h"
#include "common/stringUtils.h"
#include "graphics/host_gpu/graphicContext.h"
#include "kernel/memory.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <deque>
#include <fmt/format.h>
#include <mutex>
#include <string>
#include <unordered_map>

namespace Libs::Graphics::TreeTrace {

namespace {

constexpr uint64_t RING_SIZE   = 160ull * 1024 * 1024;
constexpr uint64_t DONE_OFFSET = 0;
constexpr uint64_t RING_START  = 256;
constexpr uint64_t COPY_LIMIT  = 8ull * 1024 * 1024;
constexpr uint64_t COPY_ALIGN  = 256;
constexpr uint64_t CODE_LIMIT  = 32768;
constexpr uint64_t CODE_PAGE   = 256;
constexpr uint32_t S_ENDPGM    = 0xbf810000u;
constexpr size_t   KEPT_INPUTS = 64;
constexpr uint32_t HASH_SHIFT  = 32;
constexpr size_t   FIRST_WORDS = 8;

constexpr std::array WATCHED {0xd3ec8af8u, 0x8ff86713u, 0x3d5e4912u, 0x616f8aefu, 0x2c600b9fu,
                              0x217e10b0u, 0x87ac6c95u, 0x38566b80u, 0x58e0aa6au, 0x96649243u,
                              0x99245489u, 0x8f7ea6eeu, 0xf9299288u, 0x19ecf938u};

constexpr std::array COPIED_BEFORE {0x99245489u, 0x8f7ea6eeu};

constexpr uint64_t RING_BYTES = RING_SIZE - RING_START;

struct Copy {
	uint64_t position = 0;
	uint64_t hash     = 0;
	uint64_t tick     = 0;
	uint32_t dispatch = 0;
	uint32_t loss_id  = 0;
	uint32_t serial   = 0;
	uint32_t binding  = 0;
	bool     after    = false;
	Source   source;
	uint64_t copied = 0;
};

struct Inputs {
	uint32_t              dispatch = 0;
	uint64_t              hash     = 0;
	std::vector<uint32_t> user_data;
};

std::mutex                                          g_mutex;
GraphicContext*                                     g_graphics = nullptr;
vk::Buffer                                          g_buffer   = nullptr;
vk::DeviceMemory                                    g_memory   = nullptr;
uint8_t*                                            g_mapped   = nullptr;
uint64_t                                            g_position = 0;
uint32_t                                            g_next_id  = 0;
uint32_t                                            g_serial   = 0;
std::deque<Copy>                                    g_copies;
std::deque<Inputs>                                  g_inputs;
std::unordered_map<uint64_t, std::vector<uint32_t>> g_code;
bool                                                g_reported = false;

void Write(const std::string& text) {
	Log::WriteToConsoleAndLog(text);
}

uint32_t ShortHash(uint64_t hash) {
	return static_cast<uint32_t>(hash >> HASH_SHIFT);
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
		if ((requirements.memoryTypeBits & (1u << i)) != 0 && (flags & wanted) == wanted &&
		    !(flags & vk::MemoryPropertyFlagBits::eDeviceLocal)) {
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
	std::memset(g_mapped, 0, RING_START);
	Write(fmt::format("[TREE] tree build trace active, {} MB of host memory\n",
	                  RING_SIZE / (1024 * 1024)));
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
	const uint32_t serial = ++g_serial;
	for (size_t i = 0; i < bindings.size() && i < dispatch.sources.size(); i++) {
		const auto& source = dispatch.sources[i];
		const auto  size =
		    std::min<uint64_t>(source.size, COPY_LIMIT) & ~uint64_t {sizeof(uint32_t) - 1};
		if (!bindings[i].buffer || size == 0 || (after && !source.written)) {
			continue;
		}
		if (g_position % RING_BYTES + size > RING_BYTES) {
			g_position += RING_BYTES - g_position % RING_BYTES;
		}
		const auto           at = RING_START + g_position % RING_BYTES;
		const vk::BufferCopy region {bindings[i].offset, at, size};
		buffer.copyBuffer(bindings[i].buffer, g_buffer, 1, &region);
		Copy copy;
		copy.position = g_position;
		copy.hash     = dispatch.hash;
		copy.tick     = dispatch.tick;
		copy.dispatch = dispatch.id;
		copy.loss_id  = dispatch.loss_id;
		copy.serial   = serial;
		copy.binding  = static_cast<uint32_t>(i);
		copy.after    = after;
		copy.source   = source;
		copy.copied   = size;
		g_copies.push_back(copy);
		g_position += (size + COPY_ALIGN - 1) & ~(COPY_ALIGN - 1);
	}
	while (!g_copies.empty() && g_copies.front().position + RING_BYTES < g_position + COPY_LIMIT) {
		g_copies.pop_front();
	}
	const vk::MemoryBarrier copied {.srcAccessMask = vk::AccessFlagBits::eTransferWrite,
	                                .dstAccessMask = vk::AccessFlagBits::eTransferWrite};
	buffer.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                       vk::PipelineStageFlagBits::eTransfer, vk::DependencyFlags {}, 1,
	                       &copied, 0, nullptr, 0, nullptr);
	buffer.fillBuffer(g_buffer, DONE_OFFSET, sizeof(uint32_t), serial);
	const vk::MemoryBarrier after_copy {
	    .srcAccessMask = vk::AccessFlagBits::eTransferWrite,
	    .dstAccessMask = vk::AccessFlagBits::eHostRead | vk::AccessFlagBits::eMemoryRead |
	                     vk::AccessFlagBits::eMemoryWrite};
	buffer.pipelineBarrier(
	    vk::PipelineStageFlagBits::eTransfer,
	    vk::PipelineStageFlagBits::eAllCommands | vk::PipelineStageFlagBits::eHost,
	    vk::DependencyFlags {}, 1, &after_copy, 0, nullptr, 0, nullptr);
}

std::string FirstWords(const void* data, uint64_t size) {
	std::array<uint32_t, FIRST_WORDS> words {};
	std::memcpy(words.data(), data, std::min<uint64_t>(size, sizeof(words)));
	std::string text;
	for (const auto word: words) {
		text += fmt::format(" {:08x}", word);
	}
	return text;
}

std::string SaveFile(const std::string& name, const void* data, uint64_t size) {
	const auto path = Config::GetShaderLogFolder() / "device_lost" / name;
	Common::File::CreateDirectories(path.parent_path());
	Common::File file(path);
	if (file.IsInvalid()) {
		return fmt::format("can't create {}", Common::PathToString(path));
	}
	file.Write(data, static_cast<uint32_t>(size));
	return fmt::format("saved to {}", name);
}

void WriteCopy(const Copy& copy, uint32_t done) {
	const auto label = fmt::format(
	    "#{} loss=#{} tick={} shader={:016x} {} {} buffer={} addr=0x{:x} size={} gpu_dirty={}",
	    copy.dispatch, copy.loss_id, copy.tick, copy.hash, copy.after ? "after" : "before",
	    copy.source.written ? "read-write" : "read-only", copy.binding, copy.source.address,
	    copy.source.size, copy.source.gpu_dirty ? 1 : 0);
	if (copy.serial > done) {
		Write(fmt::format("[TREE] {} copy unfinished\n", label));
		return;
	}
	const auto* data = g_mapped + RING_START + copy.position % RING_BYTES;
	const auto  name = fmt::format("tree_{}_{:08x}_{}_b{}.bin", copy.loss_id, ShortHash(copy.hash),
	                               copy.after ? "after" : "before", copy.binding);
	Write(fmt::format("[TREE] {} {} bytes {}, first words{}\n", label, copy.copied,
	                  SaveFile(name, data, copy.copied), FirstWords(data, copy.copied)));
}

} // namespace

void Init(GraphicContext& graphics) {
	std::lock_guard lock(g_mutex);
	g_graphics = &graphics;
}

bool Watches(uint64_t hash) {
	return std::find(WATCHED.begin(), WATCHED.end(), ShortHash(hash)) != WATCHED.end();
}

void Begin(Dispatch& dispatch, uint64_t code_address, std::span<const uint32_t> user_data) {
	std::lock_guard lock(g_mutex);
	dispatch.id          = ++g_next_id;
	dispatch.copy_before = std::find(COPIED_BEFORE.begin(), COPIED_BEFORE.end(),
	                                 ShortHash(dispatch.hash)) != COPIED_BEFORE.end();
	ReadCode(dispatch.hash, code_address);
	g_inputs.push_back({dispatch.id, dispatch.hash, {user_data.begin(), user_data.end()}});
	while (g_inputs.size() > KEPT_INPUTS) {
		g_inputs.pop_front();
	}
}

void CopyBefore(vk::CommandBuffer buffer, const Dispatch& dispatch,
                std::span<const Binding> bindings) {
	std::lock_guard lock(g_mutex);
	if (CreateBuffer() && dispatch.copy_before) {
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
	uint32_t done = 0;
	std::memcpy(&done, g_mapped + DONE_OFFSET, sizeof(done));
	Write(fmt::format("[TREE] ===== {} buffer copies of {} tree build dispatches, {} of {} copy "
	                  "groups finished =====\n",
	                  g_copies.size(), g_next_id, done, g_serial));
	for (const auto& [hash, code]: g_code) {
		const auto name = fmt::format("tree_code_{:016x}.bin", hash);
		Write(fmt::format("[TREE] code shader={:016x} words={} {}\n", hash, code.size(),
		                  SaveFile(name, code.data(), code.size() * sizeof(uint32_t))));
	}
	for (const auto& input: g_inputs) {
		std::string text;
		for (const auto word: input.user_data) {
			text += fmt::format(" {:08x}", word);
		}
		Write(fmt::format("[TREE] user #{} shader={:016x}:{}\n", input.dispatch, input.hash, text));
	}
	for (const auto& copy: g_copies) {
		WriteCopy(copy, done);
	}
	Write("[TREE] ===== end =====\n");
}

} // namespace Libs::Graphics::TreeTrace
