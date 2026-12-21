#ifndef EMULATOR_SRC_GRAPHICS_SHADER_RECOMPILER_IR_PASSES_LOOKUPSTEPS_H_
#define EMULATOR_SRC_GRAPHICS_SHADER_RECOMPILER_IR_PASSES_LOOKUPSTEPS_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>

#ifdef _MSC_VER
#include <intrin.h>
#else
#include <x86intrin.h>
#endif

// Where one shader resource lookup spends its time, in CPU cycles (test builds only).
namespace Libs::Graphics::ShaderRecompiler::IR::LookupSteps {

enum class Step : uint8_t { Variants, Walk, Resources, Tables, Heap, Specialization, Count };

struct Work {
	std::array<uint64_t, static_cast<size_t>(Step::Count)> cycles {};
	uint64_t heap_bytes    = 0; // Table bytes the image heap read again.
	uint64_t heap_probes   = 0; // Table entries it decoded again.
	uint64_t mapping_words = 0; // Dwords the lookup hands to the shader.
};

inline thread_local Work     t_work;
inline thread_local Step     t_step  = Step::Variants;
inline thread_local uint64_t t_since = 0;

inline Step Enter(Step step) {
	const uint64_t now = __rdtsc();
	t_work.cycles[static_cast<size_t>(t_step)] += now - t_since;
	t_since = now;
	return std::exchange(t_step, step);
}

inline void Begin() {
	t_work  = {};
	t_step  = Step::Variants;
	t_since = __rdtsc();
}

inline const Work& End() {
	Enter(Step::Variants);
	return t_work;
}

class Scope {
public:
	explicit Scope(Step step): m_previous(Enter(step)) {}
	~Scope() { Enter(m_previous); }
	Scope(const Scope&)            = delete;
	Scope& operator=(const Scope&) = delete;

private:
	Step m_previous;
};

} // namespace Libs::Graphics::ShaderRecompiler::IR::LookupSteps

#endif // EMULATOR_SRC_GRAPHICS_SHADER_RECOMPILER_IR_PASSES_LOOKUPSTEPS_H_
