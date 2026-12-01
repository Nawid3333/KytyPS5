#ifndef EMULATOR_SRC_COMMON_LABWAITSITES_H_
#define EMULATOR_SRC_COMMON_LABWAITSITES_H_

#include "common/logging/log.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <map>
#include <mutex>
#include <source_location>
#include <string>
#include <utility>
#include <vector>

namespace Lab::WaitSites {

constexpr uint32_t MAX_FRAMES    = 4;
constexpr auto     REPORT_PERIOD = std::chrono::seconds(10);
constexpr size_t   REPORT_LINES  = 14;

struct Frame {
	const char* file = nullptr;
	uint32_t    line = 0;
};

struct Stack {
	std::array<Frame, MAX_FRAMES> frames {};
	uint32_t                      depth = 0;
};

inline thread_local Stack t_stack;
inline thread_local int   t_thread = -1;

inline Stack Capture(const std::source_location& loc) {
	auto stack = t_stack;
	if (stack.depth < MAX_FRAMES) {
		stack.frames[stack.depth] = {loc.file_name(), static_cast<uint32_t>(loc.line())};
	}
	stack.depth++;
	return stack;
}

class Scope {
public:
	explicit Scope(const Stack& stack): m_saved(t_stack) { t_stack = stack; }
	explicit Scope(const std::source_location& loc): m_saved(t_stack) { t_stack = Capture(loc); }
	~Scope() { t_stack = m_saved; }
	Scope(const Scope&)            = delete;
	Scope& operator=(const Scope&) = delete;

private:
	Stack m_saved;
};

inline const char* BaseName(const char* path) {
	const char* base = path;
	for (const char* p = path; *p != '\0'; p++) {
		if (*p == '/' || *p == '\\') {
			base = p + 1;
		}
	}
	return base;
}

struct Stat {
	uint64_t count  = 0;
	uint64_t ns     = 0;
	uint64_t max_ns = 0;
};

struct State {
	std::mutex                            mutex;
	std::map<std::string, Stat>           stats;
	std::chrono::steady_clock::time_point start       = std::chrono::steady_clock::now();
	int                                   next_thread = 0;
};

inline State& GetState() {
	static State state;
	return state;
}

inline void Record(const std::source_location& site, uint64_t ns) {
	auto&           state = GetState();
	std::lock_guard lock(state.mutex);
	if (t_thread < 0) {
		t_thread = state.next_thread++;
	}
	auto key = fmt::format("T{} {}:{}", t_thread, BaseName(site.file_name()), site.line());
	for (uint32_t i = std::min(t_stack.depth, MAX_FRAMES); i-- > 0;) {
		key += fmt::format(" < {}:{}", BaseName(t_stack.frames[i].file), t_stack.frames[i].line);
	}
	auto& stat = state.stats[key];
	stat.count++;
	stat.ns += ns;
	stat.max_ns = std::max(stat.max_ns, ns);

	const auto now     = std::chrono::steady_clock::now();
	const auto elapsed = now - state.start;
	if (elapsed < REPORT_PERIOD) {
		return;
	}
	std::vector<std::pair<std::string, Stat>> sorted(state.stats.begin(), state.stats.end());
	std::sort(sorted.begin(), sorted.end(),
	          [](const auto& a, const auto& b) { return a.second.ns > b.second.ns; });
	uint64_t total_count = 0;
	uint64_t total_ns    = 0;
	for (const auto& [name, value]: sorted) {
		total_count += value.count;
		total_ns += value.ns;
	}
	const double seconds = std::chrono::duration<double>(elapsed).count();
	auto         text    = fmt::format(
	    "[lab-2603] GPU waits in {:.1f} s: {} waits, {:.0f} ms ({:.0f} waits/s, {:.0f} ms/s)\n",
	    seconds, total_count, static_cast<double>(total_ns) / 1e6,
	    static_cast<double>(total_count) / seconds, static_cast<double>(total_ns) / 1e6 / seconds);
	for (size_t i = 0; i < std::min(sorted.size(), REPORT_LINES); i++) {
		const auto& [name, value] = sorted[i];
		text += fmt::format("[lab-2603]   {:6} waits {:9.1f} ms max {:7.1f} ms  {}\n", value.count,
		                    static_cast<double>(value.ns) / 1e6,
		                    static_cast<double>(value.max_ns) / 1e6, name);
	}
	state.stats.clear();
	state.start = now;
	Log::WriteToConsoleAndLog(text);
}

} // namespace Lab::WaitSites

#endif // EMULATOR_SRC_COMMON_LABWAITSITES_H_
