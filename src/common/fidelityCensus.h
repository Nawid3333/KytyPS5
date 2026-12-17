#ifndef KYTY_COMMON_FIDELITY_CENSUS_H_
#define KYTY_COMMON_FIDELITY_CENSUS_H_

#include <cstdint>
#include <string_view>

namespace Common::FidelityCensus {

enum class Path : uint8_t {
	SrgbAfterFilter,
	PackedUnormSample,
	CubeReconstructed,
	GatherSingleMip,
	GatherRow,
	ComprExport,
	SubwordStoreCas,
	BvhHostTrace,
	NativeMinMax,
	BorderTableBlack,
	LodBiasClamped,
	MinMaxDropped,
	Rt4444As5551,
	DepthBiasApprox,
	BlendDisabled,
	DrawDropped,
	RectListSkipped,
	AttachmentDropped,
	EqaaAsMsaa,
	IndexOffsetDropped,
	PssrLinear,
	LodStatsPlaceholder,
	LateZStorage,
	MeshRestartIgnored,
	StructOffsetPastStride,
	LdsOrderFence, // shared memory accesses of one wave fenced to keep their order
	HtileFillNotClear,
	HtilePartFill,
	HtileTileWrites,
	HtileRead,
	HtileCopiedOver,
	HtileSetBeforeDepth,
	HtileExpanded,  // the HTile of a natively drawn depth target was written as expanded tiles
	Wave32LaneHalf, // a wave32 graphics program that asks which lane it is on; 64-lane hosts need #2734
	Count
};

std::string_view Name(Path path);

class Scope {
public:
	Scope(std::string_view stage, uint64_t hash);
	~Scope();
	Scope(const Scope&)            = delete;
	Scope& operator=(const Scope&) = delete;

private:
	std::string_view m_previous_stage;
	uint64_t         m_previous_hash;
};

void Note(Path path);

void Summary();

} // namespace Common::FidelityCensus

#endif
