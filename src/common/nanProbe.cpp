#include "common/nanProbe.h"

#include "common/logging/log.h"

#include <array>
#include <bit>
#include <fmt/format.h>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Common::NanProbe {

namespace {

std::mutex                                          g_mutex;
std::unordered_map<uint32_t, std::set<std::string>> g_names;
std::unordered_map<uint32_t, uint64_t>              g_counts;
std::vector<std::string>                            g_operations;

constexpr std::array<const char*, OPERAND_KINDS> KIND_NAMES = {
    "+0", "-0", "positive", "negative", "+inf", "-inf", "NaN", "none"};

void ReportOrigin(uint32_t origin, uint64_t count) {
	const auto operation = origin / ORIGIN_KINDS;
	auto       kinds     = origin % ORIGIN_KINDS;
	auto       text      = fmt::format("[NAN] made by #{} {} from", operation,
	                                   operation < g_operations.size() ? g_operations[operation]
	                                                                   : "an unknown operation");
	for (uint32_t operand = 0; operand < ORIGIN_OPERANDS; ++operand) {
		const auto kind = kinds % OPERAND_KINDS;
		kinds /= OPERAND_KINDS;
		if (kind != OPERAND_KINDS - 1u) {
			text += fmt::format(" {}", KIND_NAMES[kind]);
		}
	}
	Log::WriteToConsoleAndLog(fmt::format("{}, scan {}\n", text, count));
}

void ReportInput(uint32_t input, uint64_t count) {
	const auto dimension = input / 2u % INPUT_DIMENSIONS;
	const auto image     = input / 2u / INPUT_DIMENSIONS;
	Log::WriteToConsoleAndLog(fmt::format(
	    "[NAN] {:016x} read {} from image[{}] dimension {}, scan {}\n",
	    g_input_shaders[image / INPUT_IMAGES], input % 2u != 0u ? "infinity" : "NaN",
	    image % INPUT_IMAGES, dimension, count));
}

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

uint32_t KnowOperation(std::string text) {
	std::lock_guard lock(g_mutex);
	if (g_operations.size() >= ORIGIN_OPERATIONS) {
		return ORIGIN_OPERATIONS;
	}
	g_operations.push_back(std::move(text));
	return static_cast<uint32_t>(g_operations.size() - 1u);
}

bool Report(uint64_t page) {
	if (!Enabled() || page < FIRST_INPUT_PAGE || page >= PAGES) {
		return false;
	}
	const auto      key = static_cast<uint32_t>(page);
	std::lock_guard lock(g_mutex);
	const auto      count = ++g_counts[key];
	if (!std::has_single_bit(count)) {
		return true;
	}
	if (key < FIRST_ORIGIN_PAGE) {
		ReportInput(key - FIRST_INPUT_PAGE, count);
		return true;
	}
	if (key < FIRST_PAGE) {
		ReportOrigin(key - FIRST_ORIGIN_PAGE, count);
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
