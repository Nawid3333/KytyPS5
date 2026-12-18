#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace Libs::HangReport {

struct CallSlot;

// Lab: names the guest code that writes a watched label, with the debug registers of every thread
// except the command processor.
void StartLabelWriters();
void ExcludeCurrentThreadFromLabelWriters();
void WatchLabelWriters(uint64_t address);

std::vector<std::string> DescribeLabelWriters(size_t limit);

} // namespace Libs::HangReport
