#include "common/fidelityCensus.h"

#include "common/logging/log.h"

#include <array>
#include <atomic>
#include <fmt/format.h>
#include <mutex>
#include <set>
#include <string>
#include <utility>

namespace Common::FidelityCensus {

namespace {

constexpr std::array<std::string_view, static_cast<size_t>(Path::Count)> NAMES {
    "srgb-after-filter", "packed-unorm-sample",   "cube-reconstructed", "gather-single-mip",
    "gather-row",        "compr-export",          "subword-store-cas",  "bvh-host-trace",
    "native-min-max",    "border-table-black",    "lod-bias-clamped",   "minmax-dropped",
    "rt-4444-as-5551",   "depth-bias-approx",     "blend-disabled",     "draw-dropped",
    "rectlist-skipped",  "attachment-dropped",    "eqaa-as-msaa",       "indx-offset-dropped",
    "pssr-linear",       "lod-stats-placeholder", "late-z-storage",
    "mesh-restart-ignored", "struct-offset-past-stride", "lds-order-fence",
    "htile-fill-not-clear", "htile-part-fill", "htile-tile-writes", "htile-read", "htile-copied-over",
    "htile-set-before-depth", "htile-expanded", "wave32-lane-half",
};

thread_local std::string_view g_stage = "none";
thread_local uint64_t         g_hash  = 0;

std::mutex                                                     g_mutex;
std::set<std::pair<uint8_t, std::string>>                      g_seen;
std::array<std::atomic_bool, static_cast<size_t>(Path::Count)> g_seen_unscoped {};
std::atomic_bool                                               g_summary_written {false};

} // namespace

std::string_view Name(Path path) {
	return NAMES[static_cast<size_t>(path)];
}

Scope::Scope(std::string_view stage, uint64_t hash)
    : m_previous_stage(g_stage), m_previous_hash(g_hash) {
	g_stage = stage;
	g_hash  = hash;
}

Scope::~Scope() {
	g_stage = m_previous_stage;
	g_hash  = m_previous_hash;
}

void Note(Path path) {
	if (g_hash == 0 &&
	    g_seen_unscoped[static_cast<size_t>(path)].exchange(true, std::memory_order_relaxed)) {
		return;
	}
	auto shader = g_hash == 0 ? std::string("none") : fmt::format("{}_{:016x}", g_stage, g_hash);
	{
		std::lock_guard lock(g_mutex);
		if (!g_seen.emplace(static_cast<uint8_t>(path), shader).second) {
			return;
		}
	}
	Log::WriteToConsoleAndLog(fmt::format("[FIDELITY] path={} shader={}\n", Name(path), shader));
}

void Summary() {
	if (g_summary_written.exchange(true)) {
		return;
	}
	size_t            pairs = 0;
	std::set<uint8_t> paths;
	{
		std::lock_guard lock(g_mutex);
		pairs = g_seen.size();
		for (const auto& seen: g_seen) {
			paths.insert(seen.first);
		}
	}
	Log::WriteToConsoleAndLog(
	    fmt::format("[FIDELITY] summary paths={} pairs={}\n", paths.size(), pairs));
}

} // namespace Common::FidelityCensus
