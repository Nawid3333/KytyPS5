#include "graphics/host_gpu/renderer/cache/guestMemoryImport.h"

#include "common/assert.h"
#include "common/logging/log.h"
#include "graphics/host_gpu/graphicContext.h"
#include "kernel/memory.h"

#include <algorithm>
#include <cinttypes>
#include <fmt/format.h>

namespace Libs::Graphics {

namespace {

constexpr uint64_t MaxBudgetShare = 2;

} // namespace

GuestMemoryImport::GuestMemoryImport(GraphicContext& graphics): m_graphics(graphics) {
	if (!graphics.external_memory_host_enabled) {
		return;
	}
	const auto properties =
	    graphics.physical_device
	        .getProperties2<vk::PhysicalDeviceProperties2,
	                        vk::PhysicalDeviceExternalMemoryHostPropertiesEXT>();
	const auto alignment = properties.get<vk::PhysicalDeviceExternalMemoryHostPropertiesEXT>()
	                           .minImportedHostPointerAlignment;
	const auto store = LibKernel::Memory::BackingStore();
	if (reinterpret_cast<uintptr_t>(store.data()) % alignment != 0 ||
	    store.size() % alignment != 0) {
		return;
	}
	m_store = store;
	m_chunks.resize((store.size() + ChunkSize - 1) / ChunkSize);
}

GuestMemoryImport::~GuestMemoryImport() {
	for (const auto& chunk: m_chunks) {
		if (chunk) {
			m_graphics.device.destroyBuffer(chunk->buffer, nullptr);
			m_graphics.device.freeMemory(chunk->memory, nullptr);
		}
	}
}

vk::DeviceAddress GuestMemoryImport::Address(uint64_t backing_offset) {
	const auto index = backing_offset / ChunkSize;
	if (index >= m_chunks.size()) {
		return 0;
	}
	auto& chunk = m_chunks[index];
	if (!chunk) {
		const auto begin = index * ChunkSize;
		chunk = Import(m_store.subspan(begin, std::min(ChunkSize, m_store.size() - begin)));
		if (chunk->address == 0) {
			Log::WriteToConsoleAndLog(fmt::format(
			    "[INPLACE] guest memory chunk {} cannot be read in place, {} MB can\n", index,
			    m_graphics.imported_guest_memory >> 20u));
		} else {
			LOGF("GPU: guest memory chunk %" PRIu64 " is read in place\n", index);
		}
	}
	return chunk->address == 0 ? 0 : chunk->address + backing_offset % ChunkSize;
}

const char* GuestMemoryImport::Describe(uint64_t backing_offset) const {
	const auto index = backing_offset / ChunkSize;
	if (m_chunks.empty()) {
		return "zeros, this driver cannot read guest memory in place";
	}
	if (index >= m_chunks.size() || !m_chunks[index]) {
		return "zeros, the page was never entered";
	}
	return m_chunks[index]->address == 0 ? "zeros, its chunk was refused" : "read in place";
}

std::string GuestMemoryImport::Summary() const {
	const auto count = [&](bool refused) {
		return std::ranges::count_if(m_chunks, [&](const auto& chunk) {
			return chunk && (chunk->address == 0) == refused;
		});
	};
	return fmt::format("{} of {} chunks of 64 MB read in place, {} refused", count(false),
	                   m_chunks.size(), count(true));
}

std::optional<uint32_t> GuestMemoryImport::CoherentMemoryType(uint32_t types, uint64_t size) const {
	vk::PhysicalDeviceMemoryBudgetPropertiesEXT budget {};
	vk::PhysicalDeviceMemoryProperties2         properties {};
	properties.pNext = m_graphics.memory_budget_ext_enabled ? &budget : nullptr;
	m_graphics.physical_device.getMemoryProperties2(&properties);
	const auto& memory = properties.memoryProperties;
	for (uint32_t type = 0; type < memory.memoryTypeCount; ++type) {
		const auto heap      = memory.memoryTypes[type].heapIndex;
		const auto available = m_graphics.memory_budget_ext_enabled ? budget.heapBudget[heap]
		                                                            : memory.memoryHeaps[heap].size;
		if ((types & (1u << type)) != 0 &&
		    (memory.memoryTypes[type].propertyFlags & vk::MemoryPropertyFlagBits::eHostCoherent) &&
		    m_graphics.imported_guest_memory + size <= available / MaxBudgetShare) {
			return type;
		}
	}
	return std::nullopt;
}

GuestMemoryImport::Chunk GuestMemoryImport::Import(std::span<uint8_t> bytes) {
	for (const auto handle: {vk::ExternalMemoryHandleTypeFlagBits::eHostAllocationEXT,
	                         vk::ExternalMemoryHandleTypeFlagBits::eHostMappedForeignMemoryEXT}) {
		vk::MemoryHostPointerPropertiesEXT pointer {};
		if (m_graphics.device.getMemoryHostPointerPropertiesEXT(handle, bytes.data(), &pointer) !=
		    vk::Result::eSuccess) {
			continue;
		}
		Chunk                              chunk;
		vk::ExternalMemoryBufferCreateInfo external {};
		external.handleTypes = handle;
		vk::BufferCreateInfo buffer_info {};
		buffer_info.pNext = &external;
		buffer_info.size  = bytes.size();
		buffer_info.usage =
		    vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eShaderDeviceAddress;
		if (m_graphics.device.createBuffer(&buffer_info, nullptr, &chunk.buffer) !=
		    vk::Result::eSuccess) {
			continue;
		}
		const auto requirements = m_graphics.device.getBufferMemoryRequirements(chunk.buffer);
		const auto type =
		    CoherentMemoryType(requirements.memoryTypeBits & pointer.memoryTypeBits, bytes.size());
		vk::ImportMemoryHostPointerInfoEXT import {};
		import.handleType   = handle;
		import.pHostPointer = bytes.data();
		vk::MemoryAllocateFlagsInfo flags {};
		flags.pNext = &import;
		flags.flags = vk::MemoryAllocateFlagBits::eDeviceAddress;
		vk::MemoryAllocateInfo allocation {};
		allocation.pNext           = &flags;
		allocation.allocationSize  = bytes.size();
		allocation.memoryTypeIndex = type.value_or(0);
		if (type && requirements.size <= bytes.size() &&
		    m_graphics.device.allocateMemory(&allocation, nullptr, &chunk.memory) ==
		        vk::Result::eSuccess &&
		    m_graphics.device.bindBufferMemory(chunk.buffer, chunk.memory, 0) ==
		        vk::Result::eSuccess) {
			chunk.address = m_graphics.device.getBufferAddress(
			    vk::BufferDeviceAddressInfo {.buffer = chunk.buffer});
			m_graphics.imported_guest_memory += bytes.size();
			return chunk;
		}
		m_graphics.device.destroyBuffer(chunk.buffer, nullptr);
		m_graphics.device.freeMemory(chunk.memory, nullptr);
	}
	return {};
}

} // namespace Libs::Graphics
