#include "graphics/host_gpu/renderer/cache/volumeLog.h"

#include "common/logging/log.h"
#include "graphics/host_gpu/renderer/cache/frameCensus.h"
#include "graphics/host_gpu/renderer/image/image.h"

#include <fmt/format.h>
#include <iterator>
#include <utility>
#include <vulkan/vulkan_format_traits.hpp>
#include <xxhash.h>

namespace Libs::Graphics {

namespace {

[[nodiscard]] std::string Name(const Image& image) {
	const auto& info = image.info;
	return fmt::format("0x{:010x}#{} {}x{}x{} {} tile={} mips={} size=0x{:x}", info.data.address,
	                   image.serial, info.extent.width, info.extent.height, info.extent.depth,
	                   vk::to_string(info.pixel_format), static_cast<uint32_t>(info.tile_mode),
	                   info.resources.levels, info.data.size);
}

[[nodiscard]] std::string ShaderInScope(std::string_view operation) {
	if (!operation.empty()) {
		return std::string(operation);
	}
	const auto [stage, hash] = FrameCensus::WriterInScope();
	return fmt::format("{}_{:016x}", stage != nullptr ? stage : "none", hash);
}

} // namespace

void VolumeLog::Line(const std::string& text) {
	const auto line = m_lines.fetch_add(1);
	if (line < MaxLines) {
		Log::WriteToConsoleAndLog(fmt::format("[VOL] f={} {}\n", m_frame.load(), text));
	} else if (line == MaxLines) {
		Log::WriteToConsoleAndLog("[VOL] no more lines\n");
	}
}

void VolumeLog::Created(const Image& image, std::string_view overlaps) {
	if (image.info.IsVolume()) {
		m_states[image.serial] = {};
		Line(fmt::format("new {} by {}{}", Name(image), ShaderInScope({}), overlaps));
	}
}

void VolumeLog::Loaded(const Image& image, std::string_view source) {
	if (!image.info.IsVolume()) {
		return;
	}
	auto& state = m_states[image.serial];
	state.loads++;
	if (state.ever_written && image.IsGpuModified()) {
		Line(fmt::format("RELOAD over GPU texels {} from {} last_write=f{} CS_{:016x} by {}",
		                 Name(image), source, state.last_write, state.writer, ShaderInScope({})));
	} else if (state.loads <= BurstPasses) {
		Line(fmt::format("load {} from {}", Name(image), source));
	}
}

void VolumeLog::Written(const Image& image, std::string_view operation) {
	if (!image.info.IsVolume()) {
		return;
	}
	auto& state = m_states[image.serial];
	if (!state.ever_written || m_frame - state.last_write >= QuietFrames) {
		state.burst = 0;
	}
	state.ever_written = true;
	state.last_write   = m_frame;
	state.writer       = operation.empty() ? FrameCensus::WriterInScope().second : 0;
	state.writes++;
	if (++state.burst <= BurstPasses) {
		m_pass = operation.empty();
		Line(fmt::format("write {} by {}", Name(image), ShaderInScope(operation)));
	}
}

void VolumeLog::Sampled(const Image& image) {
	if (image.info.IsVolume()) {
		m_states[image.serial].sampled = true;
	}
}

void VolumeLog::Freed(const Image& image, std::string_view reason) {
	// Of the other images only those whose GPU texels leave the cache: they are few.
	const bool leaves = reason.starts_with("evicted") || reason.starts_with("unmapped");
	if (!image.info.IsVolume() && !(leaves && image.IsGpuModified())) {
		return;
	}
	const auto state = m_states.find(image.serial);
	Line(fmt::format("free {} because {} gpu={} buffer={} cpu={} maybe={} last_write=f{}",
	                 Name(image), reason, image.IsGpuModified(), image.IsBufferModified(),
	                 image.IsDefinitelyCpuDirty(), image.IsMaybeCpuDirty(),
	                 state != m_states.end() ? state->second.last_write : 0));
	if (state != m_states.end()) {
		m_states.erase(state);
	}
}

void VolumeLog::OtherExtent(const Image& image, uint32_t binding, vk::Extent3D requested,
                            std::string_view result) {
	if (m_extent_lines >= MaxExtentLines) {
		return;
	}
	m_extent_lines++;
	Line(fmt::format("extent {}x{}x{} wanted by {} as binding {}, {} {}", requested.width,
	                 requested.height, requested.depth, ShaderInScope({}), binding, result,
	                 Name(image)));
}

bool VolumeLog::Wanted(const Image& image, Shot& shot) {
	const auto& info = image.info;
	if (!info.IsVolume() || info.IsBlock() || info.IsDepth() || image.backing.image == nullptr ||
	    image.backing.samples != 1) {
		return false;
	}
	const auto found = m_states.find(image.serial);
	if (found == m_states.end() || !found->second.sampled) {
		return false;
	}
	auto&      state   = found->second;
	const bool changed = state.writes != 0 || state.loads != 0;
	// Volumes written in every frame, such as fog, are looked at now and then only.
	const bool busy = state.writes >= CheckInterval / 2;
	if (state.checks != 0 && (!changed || busy) && m_frame - state.checked < RecheckFrames) {
		if (busy) {
			state.writes = 0;
		}
		return false;
	}
	const auto extent = image.backing.extent;
	const auto size   = uint64_t {extent.width} * extent.height * extent.depth *
	                  vk::blockSize(image.backing.format);
	if (size > MaxImageBytes) {
		return false;
	}
	shot = {.serial  = image.serial,
	        .address = info.data.address,
	        .format  = image.backing.format,
	        .extent  = extent,
	        .size    = size,
	        .writes  = state.writes,
	        .loads   = state.loads,
	        .writer  = state.writer};
	state.checks++;
	state.checked = m_frame;
	state.writes  = 0;
	state.loads   = 0;
	state.sampled = false;
	return true;
}

void VolumeLog::Submit(uint64_t frame, std::vector<Shot>&& shots, std::span<const uint8_t> data) {
	std::vector<uint8_t> copy(data.begin(), data.end());
	m_thread = std::jthread([this, frame, shots = std::move(shots), copy = std::move(copy)] {
		for (const auto& shot: shots) {
			const auto bytes = std::span(copy).subspan(shot.offset, shot.size);
			const auto hash  = XXH3_64bits(bytes.data(), bytes.size());
			auto&      last  = m_hashes[shot.serial];
			if (last == hash) {
				continue;
			}
			const bool first     = last == 0;
			const bool unnoticed = !first && shot.writes == 0 && shot.loads == 0;
			last                 = hash;
			const auto stats     = FrameCensus::Analyze(
			    shot.format, shot.extent.width, shot.extent.height * shot.extent.depth, bytes);
			std::string channels;
			for (uint32_t c = 0; c < stats.channels; c++) {
				fmt::format_to(std::back_inserter(channels), " {:.4g}<{:.4g}<{:.4g}", stats.low[c],
				               stats.mean[c], stats.high[c]);
			}
			Line(fmt::format("texels{} 0x{:010x}#{} {}x{}x{} {} hash={:016x} read=f{} writes={} "
			                 "loads={} writer=CS_{:016x} zero={}/{} nan={} inf={}{}",
			                 unnoticed ? " CHANGED WITHOUT A WRITE" : "", shot.address, shot.serial,
			                 shot.extent.width, shot.extent.height, shot.extent.depth,
			                 vk::to_string(shot.format), hash, frame, shot.writes, shot.loads,
			                 shot.writer, stats.zero, stats.texels, stats.nan, stats.inf, channels));
		}
		m_busy = false;
	});
}

} // namespace Libs::Graphics
