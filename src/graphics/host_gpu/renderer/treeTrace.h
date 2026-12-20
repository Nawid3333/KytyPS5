#pragma once

#include "graphics/host_gpu/vulkanCommon.h"

#include <cstdint>
#include <span>
#include <vector>

namespace Libs::Graphics {

struct GraphicContext;

namespace TreeTrace {

struct Source {
	uint64_t address   = 0;
	uint64_t size      = 0;
	bool     written   = false;
	bool     gpu_dirty = false;
};

struct Dispatch {
	uint64_t            hash  = 0;
	uint64_t            tick  = 0;
	uint32_t            id    = 0;
	uint32_t            loss_id = 0;
	bool                copy_before = false;
	std::vector<Source> sources;
};

struct Binding {
	vk::Buffer buffer;
	uint64_t   offset = 0;
};

void Init(GraphicContext& graphics);
bool Watches(uint64_t hash);
void Begin(Dispatch& dispatch, uint64_t code_address, std::span<const uint32_t> user_data);
void CopyBefore(vk::CommandBuffer buffer, const Dispatch& dispatch,
                std::span<const Binding> bindings);
void CopyAfter(vk::CommandBuffer buffer, const Dispatch& dispatch,
               std::span<const Binding> bindings);
void Report();

} // namespace TreeTrace

} // namespace Libs::Graphics
