#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_LABCAPTUREFIELDS_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_LABCAPTUREFIELDS_H_

#include "graphics/shader/recompiler/backend/spirv/SpirvEmitter.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/shader.h"

#include <bit>
#include <charconv>
#include <cstdint>
#include <map>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace Libs::Graphics::LabCapture {

template <typename T>
concept Scalar = std::is_arithmetic_v<T> || std::is_enum_v<T>;

using Spec    = ShaderRecompiler::IR::ResourceSpecialization;
using Profile = ShaderRecompiler::Spirv::Profile;

template <typename F, Scalar T> void Visit(F& f, const std::string& n, T& v);
template <typename F, typename T, size_t N> void Visit(F& f, const std::string& n, T (&v)[N]);
template <typename F, typename T, size_t N> void Visit(F& f, const std::string& n, std::array<T, N>& v);
template <typename F, typename T> void Visit(F& f, const std::string& n, std::vector<T>& v);
template <typename F> void Visit(F& f, const std::string& n, Prospero::ColorComponentMapping& v);
template <typename F> void Visit(F& f, const std::string& n, ShaderBufferResource& v);
template <typename F> void Visit(F& f, const std::string& n, ShaderVertexDestination& v);
template <typename F> void Visit(F& f, const std::string& n, ShaderVertexInputBuffer& v);
template <typename F> void Visit(F& f, const std::string& n, ShaderClipSpaceTransform& v);
template <typename F> void Visit(F& f, const std::string& n, ShaderWorkgroupInputInfo& v);
template <typename F> void Visit(F& f, const std::string& n, ShaderMeshInputInfo& v);
template <typename F> void Visit(F& f, const std::string& n, ShaderTessellationInputInfo& v);
template <typename F> void Visit(F& f, const std::string& n, ShaderIndirectOffsets& v);
template <typename F> void Visit(F& f, const std::string& n, ShaderVertexInputInfo& v);
template <typename F> void Visit(F& f, const std::string& n, ShaderPixelInputInfo& v);
template <typename F> void Visit(F& f, const std::string& n, ShaderComputeInputInfo& v);
template <typename F> void Visit(F& f, const std::string& n, Spec::Buffer& v);
template <typename F> void Visit(F& f, const std::string& n, Spec::Image& v);
template <typename F> void Visit(F& f, const std::string& n, Spec::Sampler& v);
template <typename F> void Visit(F& f, const std::string& n, Spec& v);
template <typename F> void Visit(F& f, const std::string& n, Profile& v);

#define LAB_FIELD(name) Visit(f, n + "." #name, v.name)
// Host-only members (runtime pointers): named so a removal breaks the build, never captured.
#define LAB_SKIP(name)  static_cast<void>(v.name)

template <typename F, Scalar T> void Visit(F& f, const std::string& n, T& v) {
	f(n, std::span<T>(&v, 1));
}

template <typename F, typename T, size_t N> void Visit(F& f, const std::string& n, T (&v)[N]) {
	if constexpr (Scalar<T>) {
		f(n, std::span<T>(v));
	} else {
		for (size_t i = 0; i < N; i++) Visit(f, n + "[" + std::to_string(i) + "]", v[i]);
	}
}

template <typename F, typename T, size_t N> void Visit(F& f, const std::string& n, std::array<T, N>& v) {
	if constexpr (Scalar<T>) {
		f(n, std::span<T>(v));
	} else {
		for (size_t i = 0; i < N; i++) Visit(f, n + "[" + std::to_string(i) + "]", v[i]);
	}
}

template <typename F, typename T> void Visit(F& f, const std::string& n, std::vector<T>& v) {
	uint64_t size = v.size();
	Visit(f, n + ".size", size);
	v.resize(size);
	if constexpr (Scalar<T>) {
		if (size != 0) f(n, std::span<T>(v));
	} else {
		for (size_t i = 0; i < v.size(); i++) Visit(f, n + "[" + std::to_string(i) + "]", v[i]);
	}
}

template <typename F> void Visit(F& f, const std::string& n, Prospero::ColorComponentMapping& v) {
	Visit(f, n, v.packed);
}

template <typename F> void Visit(F& f, const std::string& n, ShaderBufferResource& v) {
	Visit(f, n, v.fields);
}

template <typename F> void Visit(F& f, const std::string& n, ShaderVertexDestination& v) {
	LAB_FIELD(register_start);
	LAB_FIELD(registers_num);
	LAB_FIELD(attr_id);
	LAB_FIELD(fetch_index);
	LAB_FIELD(buffer_index);
}

template <typename F> void Visit(F& f, const std::string& n, ShaderVertexInputBuffer& v) {
	LAB_FIELD(addr);
	LAB_FIELD(stride);
	LAB_FIELD(num_records);
	LAB_FIELD(fetch_index);
}

template <typename F> void Visit(F& f, const std::string& n, ShaderClipSpaceTransform& v) {
	LAB_FIELD(scale);
	LAB_FIELD(offset);
	LAB_FIELD(half_extent);
	LAB_FIELD(enabled);
}

template <typename F> void Visit(F& f, const std::string& n, ShaderWorkgroupInputInfo& v) {
	LAB_FIELD(threads_num);
	LAB_FIELD(lds_size_dwords);
	LAB_FIELD(scratch_size_dwords);
	LAB_FIELD(host_subgroup_size);
	LAB_FIELD(wave_size);
}

template <typename F> void Visit(F& f, const std::string& n, ShaderMeshInputInfo& v) {
	Visit(f, n, static_cast<ShaderWorkgroupInputInfo&>(v));
	LAB_FIELD(input_primitive);
	LAB_FIELD(output_primitive_size);
	LAB_FIELD(primitives_per_group);
	LAB_FIELD(vertices_per_group);
	LAB_FIELD(max_vertices);
	LAB_FIELD(max_primitives);
	LAB_FIELD(provoking_vertex);
	LAB_FIELD(fast_launch);
}

template <typename F> void Visit(F& f, const std::string& n, ShaderTessellationInputInfo& v) {
	LAB_FIELD(input_control_points);
	LAB_FIELD(output_control_points);
	LAB_FIELD(ls_stride);
	LAB_FIELD(hs_stride);
	LAB_FIELD(patch_base);
	LAB_FIELD(patch_size);
	LAB_FIELD(domain);
	LAB_FIELD(partitioning);
	LAB_FIELD(output_topology);
}

template <typename F> void Visit(F& f, const std::string& n, ShaderIndirectOffsets& v) {
	LAB_FIELD(vertex);
	LAB_FIELD(instance);
}

template <typename F> void Visit(F& f, const std::string& n, ShaderVertexInputInfo& v) {
	LAB_SKIP(stage);
	LAB_FIELD(resources);
	LAB_FIELD(resources_dst);
	LAB_FIELD(buffers);
	LAB_FIELD(logical_stage);
	LAB_FIELD(resources_num);
	LAB_FIELD(fetch_attrib_reg);
	LAB_FIELD(fetch_buffer_reg);
	LAB_FIELD(buffers_num);
	LAB_FIELD(wave_size);
	LAB_FIELD(scratch_size_dwords);
	LAB_FIELD(lds_size_dwords);
	LAB_FIELD(pa_cl_vs_out_cntl);
	LAB_FIELD(user_clip_planes);
	LAB_FIELD(clip_space);
	LAB_FIELD(mesh);
	LAB_FIELD(tess);
	LAB_FIELD(indirect_offsets);
	LAB_FIELD(indirect_draw);
	LAB_FIELD(has_dynamic_vertex_fetch);
}

template <typename F> void Visit(F& f, const std::string& n, ShaderPixelInputInfo& v) {
	LAB_SKIP(stage);
	LAB_FIELD(interpolator_settings);
	LAB_FIELD(input_num);
	LAB_FIELD(wave_size);
	LAB_FIELD(ps_system_input_base);
	LAB_FIELD(custom_interpolation_mask);
	LAB_FIELD(ps_perspective_center_vgpr);
	LAB_FIELD(ps_perspective_sample_vgpr);
	LAB_FIELD(ps_perspective_centroid_vgpr);
	LAB_FIELD(target_output_mode);
	LAB_FIELD(target_shader_mask);
	LAB_FIELD(target_export_mapping);
	LAB_FIELD(target_packed_unorm_mask);
	LAB_FIELD(target_uint_mask);
	LAB_FIELD(target_sint_mask);
	LAB_FIELD(target_round_mode);
	LAB_FIELD(scratch_size_dwords);
	LAB_FIELD(lds_size_dwords);
	LAB_FIELD(ps_pos_x);
	LAB_FIELD(ps_pos_y);
	LAB_FIELD(ps_pos_z);
	LAB_FIELD(ps_pos_w);
	LAB_FIELD(ps_front_face);
	LAB_FIELD(ps_front_face_all_bits);
	LAB_FIELD(ps_ancillary);
	LAB_FIELD(ps_no_perspective);
	LAB_FIELD(parameter_mode);
	LAB_FIELD(ps_pixel_kill_enable);
	LAB_FIELD(ps_depth_export_enable);
	LAB_FIELD(ps_sample_mask_export_enable);
	LAB_FIELD(ps_sample_shading);
	LAB_FIELD(dual_source_blending);
	LAB_FIELD(object_primitive_id);
	LAB_FIELD(alpha_blend_source);
	LAB_FIELD(ps_early_z);
}

template <typename F> void Visit(F& f, const std::string& n, ShaderComputeInputInfo& v) {
	Visit(f, n, static_cast<ShaderWorkgroupInputInfo&>(v));
	LAB_SKIP(stage);
	LAB_FIELD(async_compute);
	LAB_FIELD(float_mode);
	LAB_FIELD(dispatch_threads_num);
	LAB_FIELD(workgroup_counts);
	LAB_FIELD(indirect_args_address);
	LAB_FIELD(group_id);
	LAB_FIELD(dispatch_thread_dimensions);
	LAB_FIELD(lds_storage);
	LAB_FIELD(thread_ids_num);
	LAB_FIELD(workgroup_register);
	LAB_FIELD(tg_size_en);
}

template <typename F> void Visit(F& f, const std::string& n, Spec::Buffer& v) {
	LAB_FIELD(packed_stride);
	LAB_FIELD(descriptor_format);
	LAB_FIELD(descriptor_swizzle);
	LAB_FIELD(zero_stride_oob);
	LAB_FIELD(scalar_empty);
	LAB_FIELD(indirect_root);
	LAB_FIELD(indirect_mapping_offset);
	LAB_FIELD(indirect_search_iterations);
}

template <typename F> void Visit(F& f, const std::string& n, Spec::Image& v) {
	LAB_FIELD(numeric_class);
	LAB_FIELD(dimension);
	LAB_FIELD(mip_count);
	LAB_FIELD(conversion_format);
	LAB_FIELD(shader_swizzle);
	LAB_FIELD(srgb_decode);
	LAB_FIELD(indirect_root);
	LAB_FIELD(indirect_mapping_offset);
	LAB_FIELD(indirect_search_iterations);
	LAB_FIELD(cube);
	LAB_FIELD(skip_degamma);
	LAB_FIELD(fmask);
	LAB_FIELD(heap);
}

template <typename F> void Visit(F& f, const std::string& n, Spec::Sampler& v) {
	LAB_FIELD(indirect_root);
	LAB_FIELD(indirect_mapping_offset);
	LAB_FIELD(indirect_search_iterations);
}

template <typename F> void Visit(F& f, const std::string& n, Spec& v) {
	LAB_FIELD(buffers);
	LAB_FIELD(images);
	LAB_FIELD(samplers);
}

template <typename F> void Visit(F& f, const std::string& n, Profile& v) {
	LAB_FIELD(maintenance8);
	LAB_FIELD(native_float_min_max);
	LAB_FIELD(fence_joins_workgroup);
	LAB_FIELD(shared_order);
	LAB_FIELD(device_clock_period_ps);
	LAB_FIELD(robust_buffer_access);
	LAB_FIELD(r8_srgb_views);
	LAB_FIELD(r8g8_srgb_views);
	LAB_FIELD(relaxed_float);
	LAB_FIELD(ray_query);
	LAB_FIELD(fragment_quad_operations);
}

#undef LAB_FIELD
#undef LAB_SKIP

template <Scalar T> uint64_t ToBits(T v) {
	if constexpr (std::is_same_v<T, float>) {
		return std::bit_cast<uint32_t>(v);
	} else if constexpr (std::is_same_v<T, double>) {
		return std::bit_cast<uint64_t>(v);
	} else if constexpr (std::is_enum_v<T>) {
		return static_cast<uint64_t>(static_cast<std::underlying_type_t<T>>(v));
	} else {
		return static_cast<uint64_t>(v);
	}
}

template <Scalar T> T FromBits(uint64_t bits) {
	if constexpr (std::is_same_v<T, float>) {
		return std::bit_cast<float>(static_cast<uint32_t>(bits));
	} else if constexpr (std::is_same_v<T, double>) {
		return std::bit_cast<double>(bits);
	} else if constexpr (std::is_same_v<T, bool>) {
		return bits != 0;
	} else if constexpr (std::is_enum_v<T>) {
		return static_cast<T>(static_cast<std::underlying_type_t<T>>(bits));
	} else {
		return static_cast<T>(bits);
	}
}

struct FieldWriter {
	const std::map<std::string, std::string>* defaults = nullptr;
	std::map<std::string, std::string>        collected;
	std::string                               out;

	template <typename T> void operator()(const std::string& name, std::span<T> values) {
		std::string text;
		for (const auto& value: values) {
			if (!text.empty()) text += ',';
			text += std::to_string(ToBits(value));
		}
		if (defaults == nullptr) {
			collected[name] = text;
		} else if (auto it = defaults->find(name); it == defaults->end() || it->second != text) {
			out += name + "=" + text + "\n";
		}
	}
};

struct FieldReader {
	std::map<std::string, std::string> lines;
	std::set<std::string>              used;
	std::string                        errors;

	explicit FieldReader(std::string_view text) {
		while (!text.empty()) {
			const auto end  = text.find('\n');
			const auto line = text.substr(0, end);
			text            = end == std::string_view::npos ? std::string_view {} : text.substr(end + 1);
			const auto eq   = line.find('=');
			if (eq != std::string_view::npos) lines.emplace(line.substr(0, eq), line.substr(eq + 1));
		}
	}

	template <typename T> void operator()(const std::string& name, std::span<T> values) {
		const auto it = lines.find(name);
		if (it == lines.end()) return;
		used.insert(name);
		std::string_view text = it->second;
		size_t           count = 0;
		while (!text.empty() && count < values.size()) {
			const auto end   = text.find(',');
			const auto token = text.substr(0, end);
			uint64_t   bits  = 0;
			std::from_chars(token.data(), token.data() + token.size(), bits);
			values[count++] = FromBits<T>(bits);
			text = end == std::string_view::npos ? std::string_view {} : text.substr(end + 1);
		}
		if (count != values.size() || !text.empty()) errors += name + ": value count differs\n";
	}

	[[nodiscard]] std::string Unused() const {
		std::string names;
		for (const auto& [name, value]: lines) {
			if (!used.contains(name)) names += name + " ";
		}
		return names;
	}
};

template <typename T> std::string WriteFields(const std::string& prefix, const T& value) {
	T           base {};
	FieldWriter defaults;
	Visit(defaults, prefix, base);
	T           copy = value;
	FieldWriter writer {.defaults = &defaults.collected};
	Visit(writer, prefix, copy);
	return writer.out;
}

} // namespace Libs::Graphics::LabCapture

#endif /* EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_LABCAPTUREFIELDS_H_ */
