#ifndef KYTY_COMMON_NAN_PROBE_H_
#define KYTY_COMMON_NAN_PROBE_H_

#include <atomic>
#include <cstdint>
#include <string_view>

// [LAB] Pixel exports and compute image writes replace NaN by 0. A shader that does so (or writes
// an infinity) sets a bit of the BDA fault bitmap past every page a game uses; the fault scan then
// names it in the log as "[NAN] ...". Textures hold no NaN any more, so a named shader made its
// own. Off in the test programs; the emulator turns it on.
namespace Common::NanProbe {

inline constexpr uint32_t SHADERS    = 1u << 20u;
inline constexpr uint32_t PAGES      = 100663296; // BufferCache::CACHING_NUMPAGES
inline constexpr uint32_t FIRST_PAGE = PAGES - 2u * SHADERS;

inline std::atomic_bool g_enabled {false};

[[nodiscard]] inline bool Enabled() { return g_enabled.load(std::memory_order_relaxed); }

[[nodiscard]] constexpr uint32_t ShaderPage(uint64_t hash, bool infinity) {
	const auto id = static_cast<uint32_t>(hash ^ (hash >> 20u) ^ (hash >> 40u)) & (SHADERS - 1u);
	return FIRST_PAGE + (infinity ? SHADERS : 0u) + id;
}

void Know(std::string_view stage, uint64_t hash);

// True when the page is a shader's report and no guest page.
bool Report(uint64_t page);

} // namespace Common::NanProbe

#endif
