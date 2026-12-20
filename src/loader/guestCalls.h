#ifndef EMULATOR_INCLUDE_EMULATOR_LOADER_GUESTCALLS_H_
#define EMULATOR_INCLUDE_EMULATOR_LOADER_GUESTCALLS_H_

#include <cstdint>
#include <optional>

namespace Loader {

struct GuestCall {
	uint64_t return_address = 0;
	uint64_t import_slot    = 0;
	uint64_t target         = 0;
};

using IsReadableFunc = bool (*)(uint64_t addr, uint64_t size);

std::optional<GuestCall> DecodeGuestCall(uint64_t return_address, IsReadableFunc is_readable);

} // namespace Loader

#endif /* EMULATOR_INCLUDE_EMULATOR_LOADER_GUESTCALLS_H_ */
