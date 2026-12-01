#pragma once

#include "graphics/host_gpu/vulkanCommon.h"

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace Libs::Graphics::Lab {

constexpr uint32_t LoopGuardCap = 4096;
// Each guarded shader counts in its own mask/hits pair; slot i starts at byte LoopGuardSlotBytes * (i + 1).
constexpr uint32_t LoopGuardSlotBytes = 8;

std::span<const uint64_t> GuardedShaderList();

std::vector<uint32_t> GuardLoops(std::span<const uint32_t> words, uint32_t cap, uint64_t address,
                                 std::vector<std::string>* report, std::string* error);

bool IsGuardedShader(uint64_t hash);

bool IsBindLoggedModule(vk::ShaderModule module);

vk::ShaderModule CompileGuardedSPV(std::span<const uint32_t> spirv, vk::Device device, uint64_t hash);

} // namespace Libs::Graphics::Lab
