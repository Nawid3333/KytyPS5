#include "loader/guestCalls.h"

#include <cstring>

namespace Loader {

std::optional<GuestCall> DecodeGuestCall(uint64_t return_address, IsReadableFunc is_readable) {
	constexpr uint64_t LONGEST_CALL = 7;
	constexpr uint64_t JUMP_SIZE    = 6;

	if (return_address < LONGEST_CALL ||
	    !is_readable(return_address - LONGEST_CALL, LONGEST_CALL)) {
		return {};
	}
	const auto load = [is_readable](uint64_t addr, auto& value) {
		if (!is_readable(addr, sizeof(value))) {
			return false;
		}
		std::memcpy(&value, reinterpret_cast<const void*>(addr), sizeof(value));
		return true;
	};
	const auto is_call = [end = reinterpret_cast<const uint8_t*>(return_address)](
	                         int size, uint8_t mask, uint8_t modrm) {
		return end[-size] == 0xff && (end[1 - size] & mask) == modrm;
	};
	GuestCall call {.return_address = return_address};
	int32_t   displacement = 0;
	std::memcpy(&displacement, reinterpret_cast<const void*>(return_address - 4), 4);
	if (is_call(6, 0xff, 0x15)) {
		call.import_slot = return_address + displacement;
		return load(call.import_slot, call.target) ? std::optional(call) : std::nullopt;
	}
	if (*reinterpret_cast<const uint8_t*>(return_address - 5) == 0xe8) {
		uint8_t jump[JUMP_SIZE] {};
		call.target = return_address + displacement;
		if (!load(call.target, jump)) {
			return {};
		}
		if (jump[0] == 0xff && jump[1] == 0x25) {
			std::memcpy(&displacement, jump + 2, 4);
			call.import_slot = call.target + JUMP_SIZE + displacement;
			if (!load(call.import_slot, call.target)) {
				return {};
			}
		}
		return call;
	}
	if (is_call(2, 0xf8, 0xd0) || is_call(2, 0xf8, 0x10) || is_call(3, 0xf8, 0x50) ||
	    is_call(3, 0xff, 0x14) || is_call(4, 0xff, 0x54) || is_call(6, 0xf8, 0x90) ||
	    is_call(7, 0xff, 0x94)) {
		return call;
	}
	return {};
}

} // namespace Loader
