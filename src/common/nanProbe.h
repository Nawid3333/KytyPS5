#ifndef KYTY_COMMON_NAN_PROBE_H_
#define KYTY_COMMON_NAN_PROBE_H_

#include <array>
#include <atomic>
#include <cstdint>
#include <string>
#include <string_view>

// [LAB] Pixel exports and compute image writes replace NaN by 0. A shader that does so (or writes
// an infinity) sets a bit of the BDA fault bitmap past every page a game uses; the fault scan then
// names it in the log as "[NAN] ...". Textures hold no NaN any more, so a named shader made its
// own. Off in the test programs; the emulator turns it on.
namespace Common::NanProbe {

inline constexpr uint32_t SHADERS    = 1u << 20u;
inline constexpr uint32_t PAGES      = 100663296; // BufferCache::CACHING_NUMPAGES
inline constexpr uint32_t FIRST_PAGE = PAGES - 2u * SHADERS;

// A traced shader also reports each float operation that makes a NaN from operands that are none,
// with the kind of every operand: ORIGIN_PAGES pages of ORIGIN_KINDS for each operation.
inline uint64_t           g_traced_shader   = 0x4643536f96dc1c6bu;
inline constexpr uint32_t OPERAND_KINDS     = 8;
inline constexpr uint32_t ORIGIN_OPERANDS   = 3;
inline constexpr uint32_t ORIGIN_KINDS      = OPERAND_KINDS * OPERAND_KINDS * OPERAND_KINDS;
inline constexpr uint32_t ORIGIN_OPERATIONS = 4096;
inline constexpr uint32_t FIRST_ORIGIN_PAGE = FIRST_PAGE - ORIGIN_OPERATIONS * ORIGIN_KINDS;

// Naming every operation changes what the driver compiles, so it is off while the inputs are watched.
inline bool g_trace_operations = false;

// These shaders report each image that gives them a NaN or an infinity. The page itself says shader,
// image and dimension, so the log names them for shaders of the disk cache too.
inline std::array<uint64_t, 2> g_input_shaders  = {0x0b61034eb48151b3u, 0x4643536f96dc1c6bu};
inline constexpr uint32_t                INPUT_IMAGES     = 256;
inline constexpr uint32_t                INPUT_DIMENSIONS = 16;
inline constexpr uint32_t INPUT_PAGES = 2u * g_input_shaders.size() * INPUT_IMAGES * INPUT_DIMENSIONS;
inline constexpr uint32_t FIRST_INPUT_PAGE = FIRST_ORIGIN_PAGE - INPUT_PAGES;

[[nodiscard]] constexpr uint32_t InputPage(uint32_t shader, uint32_t image, uint32_t dimension,
                                           bool infinity) {
	return FIRST_INPUT_PAGE + (infinity ? 1u : 0u) +
	       2u * ((shader * INPUT_IMAGES + image) * INPUT_DIMENSIONS + dimension);
}

inline std::atomic_bool g_enabled {false};

[[nodiscard]] inline bool Enabled() { return g_enabled.load(std::memory_order_relaxed); }

[[nodiscard]] constexpr uint32_t ShaderPage(uint64_t hash, bool infinity) {
	const auto id = static_cast<uint32_t>(hash ^ (hash >> 20u) ^ (hash >> 40u)) & (SHADERS - 1u);
	return FIRST_PAGE + (infinity ? SHADERS : 0u) + id;
}

void Know(std::string_view stage, uint64_t hash);

// Names a traced operation; its number, or ORIGIN_OPERATIONS when all are taken.
uint32_t KnowOperation(std::string text);

// True when the page is a shader's report and no guest page.
bool Report(uint64_t page);

} // namespace Common::NanProbe

#endif
