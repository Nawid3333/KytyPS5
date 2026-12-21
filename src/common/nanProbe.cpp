#include "common/nanProbe.h"

#include "common/logging/log.h"

#include <bit>
#include <fmt/format.h>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>

namespace Common::NanProbe {

namespace {

std::mutex                                          g_mutex;
std::unordered_map<uint32_t, std::set<std::string>> g_names;
std::unordered_map<uint32_t, uint64_t>              g_counts;

} // namespace

void Know(std::string_view stage, uint64_t hash) {
	if (!Enabled()) {
		return;
	}
	std::lock_guard lock(g_mutex);
	const auto      name = fmt::format("{}_{:016x}", stage, hash);
	g_names[ShaderPage(hash, false)].insert(name);
	g_names[ShaderPage(hash, true)].insert(name);
}

bool Report(uint64_t page) {
	if (!Enabled() || page < FIRST_PAGE || page >= PAGES) {
		return false;
	}
	const auto      key = static_cast<uint32_t>(page);
	std::lock_guard lock(g_mutex);
	const auto      count = ++g_counts[key];
	if (!std::has_single_bit(count)) {
		return true;
	}
	std::string names;
	for (const auto& name: g_names[key]) {
		names += names.empty() ? name : " or " + name;
	}
	Log::WriteToConsoleAndLog(
	    fmt::format("[NAN] {} wrote {}, scan {}\n", names.empty() ? "unknown shader" : names,
	                key < FIRST_PAGE + SHADERS ? "NaN (replaced by 0)" : "infinity (kept)", count));
	return true;
}

} // namespace Common::NanProbe
