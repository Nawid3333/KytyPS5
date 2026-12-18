#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <span>
#include <vector>

namespace Libs::HangReport {

enum class LabelEventKind : uint8_t {
	Write,
	Change,
	WaitBlocked,
	WaitPassed,
	Submit,
	SuspendCall,
	SuspendReturn,
	SuspendRun
};

inline constexpr size_t LABEL_CONTEXT_BEFORE = 24;
inline constexpr size_t LABEL_CONTEXT_WORDS  = 64;

struct LabelEvent {
	LabelEventKind                            kind       = LabelEventKind::Write;
	int                                       queue      = 0;
	uint32_t                                  where      = 0;
	uint32_t                                  old_value  = 0;
	uint32_t                                  value      = 0;
	uint64_t                                  address    = 0;
	uint64_t                                  flips      = 0;
	uint64_t                                  packets    = 0;
	int64_t                                   time_us    = 0;
	uint32_t                                  context_at = 0;
	uint32_t                                  context_dw = 0;
	std::array<uint32_t, LABEL_CONTEXT_WORDS> context {};
};

// Labels that a command processor wait has named, with the value each one held at the last look.
class LabelTimeline {
public:
	struct Label {
		uint64_t address = 0;
		uint32_t value   = 0;
		bool     blocked = false;
		uint64_t used    = 0;
	};

	static constexpr size_t   MAX_LABELS  = 64;
	static constexpr uint64_t STALE_FLIPS = 120;
	static constexpr size_t MAX_EVENTS = 4096;

	void Push(LabelEvent event, std::span<const uint32_t> commands = {}, size_t offset = 0) {
		if (!commands.empty() && offset < commands.size()) {
			const auto begin = offset > LABEL_CONTEXT_BEFORE ? offset - LABEL_CONTEXT_BEFORE : 0;
			const auto count = std::min(LABEL_CONTEXT_WORDS, commands.size() - begin);
			std::copy_n(commands.begin() + static_cast<ptrdiff_t>(begin), count,
			            event.context.begin());
			event.context_at = static_cast<uint32_t>(offset - begin);
			event.context_dw = static_cast<uint32_t>(count);
		}
		event.time_us = std::chrono::duration_cast<std::chrono::microseconds>(
		                    std::chrono::steady_clock::now().time_since_epoch())
		                    .count();
		std::lock_guard lock(m_mutex);
		m_events[m_count % MAX_EVENTS] = event;
		m_count++;
	}

	Label* Find(uint64_t address) {
		for (size_t i = 0; i < m_label_count; i++) {
			if (m_labels[i].address == address) {
				return &m_labels[i];
			}
		}
		return nullptr;
	}

	Label* Add(uint64_t address, uint32_t value) {
		if (auto* known = Find(address); known != nullptr) {
			return known;
		}
		if (m_label_count == MAX_LABELS) {
			return nullptr;
		}
		m_labels[m_label_count] = {address, value, false, 0};
		return &m_labels[m_label_count++];
	}

	void DropStale(uint64_t flips) {
		for (size_t i = 0; i < m_label_count;) {
			if (m_labels[i].blocked || flips - m_labels[i].used <= STALE_FLIPS) {
				i++;
			} else {
				m_labels[i] = m_labels[--m_label_count];
			}
		}
	}

	std::span<Label> Labels() { return {m_labels.data(), m_label_count}; }

	// Events of one label and the events that belong to no label, oldest first.
	std::vector<LabelEvent> Last(uint64_t address, size_t limit) {
		std::lock_guard         lock(m_mutex);
		std::vector<LabelEvent> result;
		const auto              kept = std::min<uint64_t>(m_count, MAX_EVENTS);
		for (uint64_t back = 1; back <= kept && result.size() < limit; back++) {
			const auto& event = m_events[(m_count - back) % MAX_EVENTS];
			if (event.address == address || event.address == 0) {
				result.push_back(event);
			}
		}
		std::reverse(result.begin(), result.end());
		return result;
	}

private:
	std::mutex                         m_mutex;
	std::array<LabelEvent, MAX_EVENTS> m_events {};
	uint64_t                           m_count = 0;
	std::array<Label, MAX_LABELS>      m_labels {};
	size_t                             m_label_count = 0;
};

inline LabelTimeline g_label_timeline;

} // namespace Libs::HangReport
