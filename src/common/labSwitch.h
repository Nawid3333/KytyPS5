#ifndef KYTY_COMMON_LAB_SWITCH_H_
#define KYTY_COMMON_LAB_SWITCH_H_

#include "common/logging/log.h"

#include <cstdlib>
#include <fstream>
#include <string>

namespace Lab {

inline std::string Trim(std::string text) {
	const auto first = text.find_first_not_of(" \t\r\n,");
	const auto last  = text.find_last_not_of(" \t\r\n,");
	return first == std::string::npos ? std::string() : text.substr(first, last - first + 1);
}

inline const std::string& OffList() {
	static const std::string list = [] {
		std::string names;
		if (const char* env = std::getenv("KYTY_LAB_OFF"); env != nullptr) {
			names = Trim(env);
		}
		std::ifstream file("kyty_lab_off.txt");
		for (std::string line; std::getline(file, line);) {
			if (const auto name = Trim(line); !name.empty()) {
				names += (names.empty() ? "" : ",") + name;
			}
		}
		Log::WriteToConsoleAndLog("[LAB-SWITCH] off: " + (names.empty() ? std::string("none") : names) + "\n");
		return "," + names + ",";
	}();
	return list;
}

inline bool On(const char* name) {
	return OffList().find("," + std::string(name) + ",") == std::string::npos;
}

} // namespace Lab

#endif /* KYTY_COMMON_LAB_SWITCH_H_ */
