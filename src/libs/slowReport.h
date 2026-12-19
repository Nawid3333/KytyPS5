#ifndef KYTY_LIBS_SLOW_REPORT_H_
#define KYTY_LIBS_SLOW_REPORT_H_

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace Libs::SlowReport {

struct Submit {
	std::atomic<uint64_t> tick {0};
	std::atomic<int64_t>  submitted_us {0};
	std::atomic<int64_t>  done_us {0};
	std::atomic<uint64_t> gpu_ns {0};
};

inline constexpr size_t      SUBMITS = 4096;
inline Submit                g_submits[SUBMITS];
inline std::atomic<uint64_t> g_submit_count {0};

void Start();

} // namespace Libs::SlowReport

#endif // KYTY_LIBS_SLOW_REPORT_H_
