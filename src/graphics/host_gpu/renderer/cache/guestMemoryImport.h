#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_GUESTMEMORYIMPORT_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_GUESTMEMORYIMPORT_H_

#include "common/abi.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace Libs::Graphics {

struct GraphicContext;

class GuestMemoryImport {
public:
	explicit GuestMemoryImport(GraphicContext& graphics);
	~GuestMemoryImport();
	KYTY_CLASS_NO_COPY(GuestMemoryImport);

	[[nodiscard]] bool              Available() const noexcept { return !m_chunks.empty(); }
	[[nodiscard]] vk::DeviceAddress Address(uint64_t backing_offset);
	// [LAB] What a shader reads at an offset without a buffer.
	[[nodiscard]] const char* Describe(uint64_t backing_offset) const;
	[[nodiscard]] std::string Summary() const;

private:
	static constexpr uint64_t ChunkSize = 64ull * 1024 * 1024;

	struct Chunk {
		vk::Buffer        buffer  = nullptr;
		vk::DeviceMemory  memory  = nullptr;
		vk::DeviceAddress address = 0;
	};

	[[nodiscard]] Chunk                   Import(std::span<uint8_t> bytes);
	[[nodiscard]] std::optional<uint32_t> CoherentMemoryType(uint32_t types, uint64_t size) const;

	GraphicContext&                   m_graphics;
	std::span<uint8_t>                m_store;
	std::vector<std::optional<Chunk>> m_chunks;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_GUESTMEMORYIMPORT_H_
