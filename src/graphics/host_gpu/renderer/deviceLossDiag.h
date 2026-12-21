#pragma once

#include "graphics/host_gpu/vulkanCommon.h"

#include <array>
#include <cstdint>
#include <functional>

namespace Libs::Graphics {

struct GraphicContext;

namespace DeviceLossDiag {

enum class Kind : uint8_t { Draw, DrawIndirect, Mesh, Dispatch, DispatchIndirect, Internal };

struct Inputs {
	static constexpr uint32_t MaxBuffers  = 12;
	static constexpr uint32_t MaxUserData = 32;

	struct Buffer {
		uint64_t address  = 0;
		uint64_t size     = 0;
		uint32_t stride   = 0;
		uint32_t records  = 0;
		bool     written  = false;
		bool     gpu_data = false;
	};

	std::array<uint32_t, 3>           groups {};
	uint64_t                          arguments  = 0;
	uint32_t                          buffers    = 0;
	uint32_t                          user_words = 0;
	std::array<Buffer, MaxBuffers>    buffer {};
	std::array<uint32_t, MaxUserData> user_data {};
};

bool     Enabled();
// [LAB] Called at the end of the report.
void     OnReport(std::function<void()> extra);
void     Init(GraphicContext& graphics);
void     NoteInputs(uint32_t id, const Inputs& inputs);
uint32_t Begin(vk::CommandBuffer buffer, Kind kind, uint64_t hash0, uint64_t hash1, uint64_t tick);
uint32_t BeginInternal(vk::CommandBuffer buffer, const char* site);
void     End(vk::CommandBuffer buffer, uint32_t id);
void     Report(const char* where, vk::Result result, uint64_t known_gpu_tick);

} // namespace DeviceLossDiag

} // namespace Libs::Graphics
