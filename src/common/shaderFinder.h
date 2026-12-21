#ifndef KYTY_COMMON_SHADER_FINDER_H_
#define KYTY_COMMON_SHADER_FINDER_H_

#include "common/logging/log.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fmt/format.h>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

// [LAB] Leaves out one shader after another, so a tester sees which one draws an artifact.
// F5 starts, pauses and continues; F3 and F4 step back and forward; Shift+F5 ends. The window
// title names the shader left out. Compute shaders come first, then pixel shaders.
namespace Common {

class ShaderFinder {
public:
	static ShaderFinder& Get() {
		static ShaderFinder finder;
		return finder;
	}

	// Notes the use of a shader; true while its dispatch or draw is to be left out.
	bool LeavesOut(bool pixel, uint64_t hash) {
		if (hash == 0) {
			return false;
		}
		std::lock_guard lock(m_mutex);
		auto [entry, added] = m_seen.try_emplace(Key {pixel, hash});
		if (added) {
			entry->second.order = m_seen.size();
		}
		entry->second.used = Clock::now();
		return m_active && !m_list.empty() && m_list[m_index].pixel == pixel &&
		       m_list[m_index].hash == hash;
	}

	void StartOrPause() {
		std::lock_guard lock(m_mutex);
		if (!m_active) {
			Collect();
			m_active = !m_list.empty();
			m_index  = 0;
			m_runs   = m_active;
			Announce();
			return;
		}
		m_runs = !m_runs;
		m_next = Clock::now() + StepTime;
		Log::WriteToConsoleAndLog(fmt::format("[FIND] {}\n", m_runs ? "continues" : "paused at " + Name()));
	}

	void Step(bool forward) {
		std::lock_guard lock(m_mutex);
		if (m_active) {
			m_runs = false;
			Move(forward);
		}
	}

	void End() {
		std::lock_guard lock(m_mutex);
		m_active = false;
		Log::WriteToConsoleAndLog("[FIND] ended\n");
	}

	// Called once per frame; the text for the window title.
	std::string Update() {
		std::lock_guard lock(m_mutex);
		if (!m_active) {
			return {};
		}
		if (m_runs && Clock::now() >= m_next) {
			Move(true);
		}
		return fmt::format("LEFT OUT {} of {}: {}{} | ", m_index + 1u, m_list.size(), Name(),
		                   m_runs ? "" : " (paused)");
	}

private:
	using Clock = std::chrono::steady_clock;

	static constexpr auto StepTime   = std::chrono::milliseconds(900);
	static constexpr auto RecentTime = std::chrono::seconds(2);

	struct Key {
		bool     pixel = false;
		uint64_t hash  = 0;

		bool operator==(const Key&) const = default;
	};
	struct KeyHash {
		size_t operator()(const Key& key) const noexcept {
			return static_cast<size_t>(key.hash ^ (key.pixel ? 1u : 0u));
		}
	};
	struct Seen {
		uint64_t          order = 0;
		Clock::time_point used {};
	};

	void Collect() {
		const auto                              now = Clock::now();
		std::vector<std::pair<uint64_t, Key>> recent;
		for (const auto& [key, seen]: m_seen) {
			if (now - seen.used < RecentTime) {
				recent.emplace_back(seen.order, key);
			}
		}
		std::ranges::sort(recent, [](const auto& lhs, const auto& rhs) {
			return std::pair {lhs.second.pixel, lhs.first} < std::pair {rhs.second.pixel, rhs.first};
		});
		m_list.clear();
		for (const auto& [order, key]: recent) {
			m_list.push_back(key);
		}
	}

	void Move(bool forward) {
		const auto count = m_list.size();
		m_index          = (m_index + (forward ? 1u : count - 1u)) % count;
		Announce();
	}

	void Announce() {
		m_next = Clock::now() + StepTime;
		Log::WriteToConsoleAndLog(
		    m_active ? fmt::format("[FIND] {} of {}: {} left out\n", m_index + 1u, m_list.size(), Name())
		             : std::string("[FIND] no shader was used in the last two seconds\n"));
	}

	[[nodiscard]] std::string Name() const {
		return fmt::format("{}_{:016x}", m_list[m_index].pixel ? "PS" : "CS", m_list[m_index].hash);
	}

	std::mutex                                 m_mutex;
	std::unordered_map<Key, Seen, KeyHash>     m_seen;
	std::vector<Key>                           m_list;
	size_t                                     m_index  = 0;
	bool                                       m_active = false;
	bool                                       m_runs   = false;
	Clock::time_point                          m_next {};
};

} // namespace Common

#endif
