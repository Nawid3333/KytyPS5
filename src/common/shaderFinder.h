#ifndef KYTY_COMMON_SHADER_FINDER_H_
#define KYTY_COMMON_SHADER_FINDER_H_

#include "common/logging/log.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fmt/format.h>
#include <fstream>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// [LAB] Leaves out one shader after another, so a tester sees which one draws an artifact.
// F5 starts, pauses and continues; F3 and F4 step back and forward; Shift+F5 ends. The window
// title names the shader left out. Pixel shaders come first: leaving one out only takes its
// colour away, while a compute shader left out can leave data that a later shader loops on until
// the device is lost. Every shader left out is listed in _Shaders/found/tried.txt; the next F5
// skips them, so after a crash the search goes on past the shader that caused it. Shift+F5 ends
// the search and clears the list.
namespace Common {

class ShaderFinder {
public:
	static ShaderFinder& Get() {
		static ShaderFinder finder;
		return finder;
	}

	// Keeps the header a game hands over with its code, as it is before the emulator relocates it.
	void NoteBinary(uint64_t code, const void* header, uint32_t header_size, uint32_t code_size) {
		if (header_size > MaxHeaderSize) {
			return;
		}
		Binary binary;
		binary.header.resize(header_size);
		std::memcpy(binary.header.data(), header, header_size);
		binary.code_size = code_size;
		std::lock_guard lock(m_mutex);
		m_binaries[code] = std::move(binary);
	}

	// Notes the use of a shader; true while its dispatch or draw is to be left out.
	bool LeavesOut(bool pixel, uint64_t hash, uint64_t code) {
		if (hash == 0) {
			return false;
		}
		std::lock_guard lock(m_mutex);
		if (hash == m_save || (!m_wanted.empty() && m_wanted.erase(hash) != 0)) {
			Save(pixel, hash, code);
		}
		auto [entry, added] = m_seen.try_emplace(Key {pixel, hash});
		if (added) {
			entry->second.order = m_seen.size();
		}
		entry->second.used = Clock::now();
		return m_active && !m_list.empty() && m_list[m_index].pixel == pixel &&
		       m_list[m_index].hash == hash;
	}

	// Saves each of these shaders once, the next time it is used.
	void SaveWhenUsed(const std::vector<uint64_t>& hashes) {
		std::lock_guard lock(m_mutex);
		for (const auto hash: hashes) {
			if (m_asked.insert(hash).second) {
				m_wanted.insert(hash);
			}
		}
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
		if (!m_runs) {
			m_save = m_list[m_index].hash;
		}
		Log::WriteToConsoleAndLog(fmt::format("[FIND] {}\n", m_runs ? "continues" : "paused at " + Name()));
	}

	void Step(bool forward) {
		std::lock_guard lock(m_mutex);
		if (m_active) {
			m_runs = false;
			Move(forward);
			m_save = m_list[m_index].hash;
		}
	}

	void End() {
		std::lock_guard lock(m_mutex);
		m_active = false;
		std::error_code error;
		std::filesystem::remove(TriedPath(), error);
		Log::WriteToConsoleAndLog("[FIND] ended, tried list cleared\n");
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

	static constexpr uint32_t MaxHeaderSize = 1u << 20u;

	struct Binary {
		std::vector<char> header;
		uint32_t          code_size = 0;
	};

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

	// Writes the one shader the tester stopped at, so it can be run through other tools.
	void Save(bool pixel, uint64_t hash, uint64_t code) {
		m_save           = 0;
		const auto found = m_binaries.find(code);
		if (found == m_binaries.end()) {
			Log::WriteToConsoleAndLog(fmt::format("[FIND] {:016x} has no header\n", hash));
			return;
		}
		const auto folder = std::filesystem::path("_Shaders") / "found" /
		                    fmt::format("{}_{:016x}", pixel ? "PS" : "CS", hash);
		std::error_code error;
		std::filesystem::create_directories(folder, error);
		const auto write = [&](const char* name, const char* data, size_t size) {
			std::ofstream(folder / name, std::ios::binary)
			    .write(data, static_cast<std::streamsize>(size));
		};
		write("header.bin", found->second.header.data(), found->second.header.size());
		write("code.bin", reinterpret_cast<const char*>(code), found->second.code_size);
		Log::WriteToConsoleAndLog(fmt::format("[FIND] saved {}\n", folder.string()));
	}

	void Collect() {
		const auto                              now = Clock::now();
		std::vector<std::pair<uint64_t, Key>> recent;
		for (const auto& [key, seen]: m_seen) {
			if (now - seen.used < RecentTime) {
				recent.emplace_back(seen.order, key);
			}
		}
		std::ranges::sort(recent, [](const auto& lhs, const auto& rhs) {
			return std::pair {!lhs.second.pixel, lhs.first} <
			       std::pair {!rhs.second.pixel, rhs.first};
		});
		std::vector<std::string> tried;
		std::ifstream            file(TriedPath());
		for (std::string line; std::getline(file, line);) {
			tried.push_back(line);
		}
		m_list.clear();
		for (const auto& [order, key]: recent) {
			if (std::ranges::find(tried, NameOf(key)) == tried.end()) {
				m_list.push_back(key);
			}
		}
		if (!tried.empty()) {
			Log::WriteToConsoleAndLog(
			    fmt::format("[FIND] {} shaders tried before are skipped\n", tried.size()));
		}
	}

	static std::filesystem::path TriedPath() {
		return std::filesystem::path("_Shaders") / "found" / "tried.txt";
	}

	static std::string NameOf(const Key& key) {
		return fmt::format("{}_{:016x}", key.pixel ? "PS" : "CS", key.hash);
	}

	void NoteTried() {
		std::error_code error;
		std::filesystem::create_directories(TriedPath().parent_path(), error);
		std::ofstream(TriedPath(), std::ios::app) << Name() << '\n';
	}

	void Move(bool forward) {
		const auto count = m_list.size();
		m_index          = (m_index + (forward ? 1u : count - 1u)) % count;
		Announce();
	}

	void Announce() {
		m_next = Clock::now() + StepTime;
		if (m_active) {
			NoteTried();
		}
		Log::WriteToConsoleAndLog(
		    m_active ? fmt::format("[FIND] {} of {}: {} left out\n", m_index + 1u, m_list.size(), Name())
		             : std::string("[FIND] no shader was used in the last two seconds\n"));
	}

	[[nodiscard]] std::string Name() const { return NameOf(m_list[m_index]); }

	std::mutex                                 m_mutex;
	std::unordered_map<Key, Seen, KeyHash>     m_seen;
	std::vector<Key>                           m_list;
	std::unordered_map<uint64_t, Binary>       m_binaries;
	uint64_t                                   m_save   = 0;
	std::unordered_set<uint64_t>               m_asked;
	std::unordered_set<uint64_t>               m_wanted;
	size_t                                     m_index  = 0;
	bool                                       m_active = false;
	bool                                       m_runs   = false;
	Clock::time_point                          m_next {};
};

} // namespace Common

#endif
