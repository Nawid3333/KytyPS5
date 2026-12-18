#pragma once

#include "graphics/host_gpu/vulkanCommon.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace Libs::Graphics {

struct GraphicContext;

namespace TreeTrace {

struct Source {
	uint64_t             address   = 0;
	uint64_t             size      = 0;
	bool                 written   = false;
	bool                 gpu_dirty = false;
	std::vector<uint8_t> cpu;
};

struct Dispatch {
	uint64_t            hash = 0;
	uint64_t            tick = 0;
	uint32_t            id   = 0;
	std::vector<Source> sources;
};

struct Binding {
	vk::Buffer buffer;
	uint64_t   offset = 0;
};

void Init(GraphicContext& graphics);
bool Watches(uint64_t hash);
void Begin(Dispatch& dispatch, uint64_t code_address, std::span<const uint32_t> user_data,
           std::span<const uint32_t> tables);
void CopyBefore(vk::CommandBuffer buffer, const Dispatch& dispatch,
                std::span<const Binding> bindings);
void CopyAfter(vk::CommandBuffer buffer, const Dispatch& dispatch,
               std::span<const Binding> bindings);
void Report();

inline std::string Words(std::span<const uint32_t> words) {
	static constexpr char digits[] = "0123456789abcdef";
	std::string           text;
	for (size_t i = 0; i < words.size();) {
		size_t run = 1;
		while (i + run < words.size() && words[i + run] == words[i]) {
			run++;
		}
		if (!text.empty()) {
			text += ' ';
		}
		for (int shift = 28; shift >= 0; shift -= 4) {
			text += digits[(words[i] >> static_cast<uint32_t>(shift)) & 0xfu];
		}
		if (run > 1) {
			text += '*' + std::to_string(run);
		}
		i += run;
	}
	return text;
}

// Returns the first index whose walk along the parent links never reaches 0, or -1.
inline int64_t FindEndlessWalk(std::span<const uint32_t> links, size_t threads) {
	constexpr uint32_t index_shift = 3;
	constexpr uint32_t index_mask  = (1u << 27u) - 1u;
	for (size_t start = 0; start < links.size() && start < threads; start++) {
		size_t node  = start;
		size_t steps = 0;
		while (node != 0 && steps <= links.size()) {
			node = node < links.size() ? (links[node] >> index_shift) & index_mask : 0;
			steps++;
		}
		if (node != 0) {
			return static_cast<int64_t>(start);
		}
	}
	return -1;
}

} // namespace TreeTrace

} // namespace Libs::Graphics
