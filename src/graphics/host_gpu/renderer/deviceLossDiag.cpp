#include "graphics/host_gpu/renderer/deviceLossDiag.h"
#include "graphics/host_gpu/renderer/labLoopGuard.h"

#include "common/logging/log.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/shader/recompiler/frontend/decode/ShaderDecoder.h"
#include "graphics/shader/shader.h"
#include "kernel/memory.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cinttypes>
#include <cstring>
#include <fmt/format.h>
#include <string>
#include <vector>

namespace Libs::Graphics::DeviceLossDiag {

namespace {

constexpr uint32_t RingSize          = 1u << 16u;
constexpr uint32_t ContextEntries    = 24;
constexpr uint32_t ArgsSlots         = 4096;
constexpr uint32_t ArgsSlotWords     = 8;
constexpr uint32_t ArgsReportedEarly = 8;
constexpr uint32_t WriteRingSize     = 1u << 18u;
constexpr uint32_t WritersReported   = 24;
constexpr uint32_t ListingsReported  = 4;
constexpr uint32_t BindRingSize      = 1u << 16u;
constexpr uint32_t BindsReported     = 48;
constexpr uint32_t BindWindow        = 16;
constexpr uint32_t WritersPerBind    = 4;
constexpr uint32_t GuestWordsShown   = 4;
constexpr vk::DeviceSize LoopGuardBytes = 256;

struct Entry {
	std::atomic<uint32_t> id {0};
	Kind                  kind  = Kind::Draw;
	uint64_t              hash0 = 0;
	uint64_t              hash1 = 0;
	uint64_t              tick  = 0;
	const char*           site  = nullptr;
	IndirectArgs          args;
	std::array<uint32_t, 3> groups {};
};

struct BindEntry {
	std::atomic<uint64_t> serial {0};
	uint32_t              next_command = 0;
	uint64_t              vaddr        = 0;
	uint64_t              size         = 0;
	bool                  written      = false;
};

struct WriteEntry {
	std::atomic<uint64_t> serial {0};
	uint32_t              next_command = 0;
	WriteSource           source       = WriteSource::Bound;
	uint64_t              vaddr        = 0;
	uint64_t              size         = 0;
	uint64_t              value        = 0;
};

GraphicContext*             g_graphics = nullptr;
std::vector<WriteEntry>     g_writes(WriteRingSize);
std::atomic<uint64_t>       g_next_write {0};
std::array<Entry, RingSize> g_ring;
std::atomic<uint32_t>       g_next_id {0};
std::atomic<bool>           g_reported {false};
vk::Buffer                  g_marker_buffer = nullptr;
vk::DeviceMemory            g_marker_memory = nullptr;
volatile uint32_t*          g_markers       = nullptr;
vk::Buffer                  g_args_buffer   = nullptr;
vk::DeviceMemory            g_args_memory   = nullptr;
volatile uint32_t*          g_args          = nullptr;
std::vector<BindEntry>      g_binds(BindRingSize);
std::atomic<uint64_t>       g_next_bind {0};
vk::Buffer                  g_guard_buffer  = nullptr;
vk::DeviceMemory            g_guard_memory  = nullptr;
volatile uint32_t*          g_guard         = nullptr;
uint64_t                    g_guard_address = 0;
constexpr size_t            GuardSlots = LoopGuardBytes / Lab::LoopGuardSlotBytes - 1u;
std::array<std::atomic<uint32_t>, GuardSlots> g_guard_mask_seen {};
std::array<std::atomic<uint32_t>, GuardSlots> g_guard_hits_logged {};

constexpr vk::DeviceSize StartedOffset  = 0;
constexpr vk::DeviceSize FinishedOffset = 4;

const char* KindName(Kind kind) {
	switch (kind) {
		case Kind::Draw: return "draw";
		case Kind::DrawIndirect: return "draw-indirect";
		case Kind::Mesh: return "mesh";
		case Kind::Dispatch: return "dispatch";
		case Kind::DispatchIndirect: return "dispatch-indirect";
		case Kind::Internal: return "kyty-internal";
	}
	return "?";
}

const char* SourceName(WriteSource source) {
	switch (source) {
		case WriteSource::Bound: return "bound-written";
		case WriteSource::Fill: return "fill-gpu";
		case WriteSource::CpuFill: return "fill-cpu";
		case WriteSource::Copy: return "copy-gpu";
		case WriteSource::CpuCopy: return "copy-cpu";
		case WriteSource::WriteData: return "write-data";
		case WriteSource::Label: return "eop-label";
	}
	return "?";
}

void Write(const std::string& text) {
	Log::WriteToConsoleAndLog(text);
}

std::string Describe(uint32_t id) {
	if (id == 0) {
		return "none";
	}
	const auto& e = g_ring[id % RingSize];
	if (e.id.load(std::memory_order_acquire) != id) {
		return fmt::format("#{} (overwritten)", id);
	}
	if (e.kind == Kind::Internal) {
		const auto site = e.site != nullptr ? e.site : "?";
		if (e.hash0 == 0 && e.hash1 == 0 && e.tick == 0) {
			return fmt::format("#{} {} site={}", id, KindName(e.kind), site);
		}
		constexpr uint64_t OffsetMask = (uint64_t {1} << 62u) - 1u;
		return fmt::format("#{} {} site={} source=0x{:x}+0x{:x} target=0x{:x}+0x{:x} "
		                   "same_buffer={} overlap={}",
		                   id, KindName(e.kind), site, e.hash0, e.tick >> 32u, e.hash1 & OffsetMask,
		                   e.tick & 0xffffffffu, (e.hash1 >> 63u) & 1u, (e.hash1 >> 62u) & 1u);
	}
	const char* label = e.kind == Kind::Dispatch || e.kind == Kind::Mesh ? "groups" : "counts";
	const auto  groups = e.groups[0] == 0 && e.groups[1] == 0
	                         ? std::string {}
	                         : fmt::format(" {}={}x{}x{}", label, e.groups[0], e.groups[1], e.groups[2]);
	return fmt::format("#{} {} tick={} hash0=0x{:016x} hash1=0x{:016x}{}", id, KindName(e.kind),
	                   e.tick, e.hash0, e.hash1, groups);
}

volatile uint32_t* CreateHostBuffer(GraphicContext& graphics, vk::DeviceSize size,
                                    vk::Buffer& buffer, vk::DeviceMemory& memory_out,
                                    vk::BufferUsageFlags usage = vk::BufferUsageFlagBits::eTransferDst,
                                    bool device_address = false) {
	vk::BufferCreateInfo info {};
	info.size        = size;
	info.usage       = usage;
	info.sharingMode = vk::SharingMode::eExclusive;
	if (graphics.device.createBuffer(&info, nullptr, &buffer) != vk::Result::eSuccess) {
		buffer = nullptr;
		return nullptr;
	}
	vk::MemoryRequirements requirements {};
	graphics.device.getBufferMemoryRequirements(buffer, &requirements);
	vk::PhysicalDeviceMemoryProperties memory {};
	graphics.physical_device.getMemoryProperties(&memory);
	const auto wanted =
	    vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent;
	uint32_t type = UINT32_MAX;
	for (uint32_t i = 0; i < memory.memoryTypeCount; i++) {
		if ((requirements.memoryTypeBits & (1u << i)) != 0 &&
		    (memory.memoryTypes[i].propertyFlags & wanted) == wanted) {
			type = i;
			break;
		}
	}
	vk::MemoryAllocateFlagsInfo address_flags {};
	address_flags.flags = vk::MemoryAllocateFlagBits::eDeviceAddress;
	vk::MemoryAllocateInfo allocate {};
	allocate.pNext           = device_address ? &address_flags : nullptr;
	allocate.allocationSize  = requirements.size;
	allocate.memoryTypeIndex = type;
	void* mapped             = nullptr;
	if (type == UINT32_MAX ||
	    graphics.device.allocateMemory(&allocate, nullptr, &memory_out) != vk::Result::eSuccess ||
	    graphics.device.bindBufferMemory(buffer, memory_out, 0) != vk::Result::eSuccess ||
	    graphics.device.mapMemory(memory_out, 0, VK_WHOLE_SIZE, {}, &mapped) !=
	        vk::Result::eSuccess) {
		graphics.device.destroyBuffer(buffer, nullptr);
		buffer = nullptr;
		return nullptr;
	}
	std::memset(mapped, 0, static_cast<size_t>(size));
	return static_cast<volatile uint32_t*>(mapped);
}

void CaptureArgs(vk::CommandBuffer buffer, uint32_t id, const IndirectArgs& args) {
	const vk::DeviceSize slot = vk::DeviceSize {id % ArgsSlots} * ArgsSlotWords * sizeof(uint32_t);
	const vk::MemoryBarrier before {.srcAccessMask = vk::AccessFlagBits::eShaderWrite |
	                                                 vk::AccessFlagBits::eTransferWrite,
	                                .dstAccessMask = vk::AccessFlagBits::eTransferRead};
	buffer.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader |
	                           vk::PipelineStageFlagBits::eTransfer,
	                       vk::PipelineStageFlagBits::eTransfer, vk::DependencyFlags {}, 1, &before,
	                       0, nullptr, 0, nullptr);
	buffer.fillBuffer(g_args_buffer, slot, sizeof(uint32_t), id);
	const vk::BufferCopy copy {
	    args.offset, slot + sizeof(uint32_t),
	    std::min<vk::DeviceSize>(args.size, (ArgsSlotWords - 1) * sizeof(uint32_t))};
	buffer.copyBuffer(args.buffer, g_args_buffer, 1, &copy);
	buffer.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                       vk::PipelineStageFlagBits::eDrawIndirect, vk::DependencyFlags {}, 0,
	                       nullptr, 0, nullptr, 0, nullptr);
}

bool HasArgs(uint32_t id) {
	const auto& e = g_ring[id % RingSize];
	return e.id.load(std::memory_order_acquire) == id && e.args.buffer;
}

std::string DescribeArgs(uint32_t id) {
	const auto& e = g_ring[id % RingSize];
	const auto& a = e.args;
	const auto  handle =
	    static_cast<uint64_t>(reinterpret_cast<uintptr_t>(static_cast<VkBuffer>(a.buffer)));
	auto text =
	    fmt::format("#{} {} hash0=0x{:016x} guest=0x{:016x} buffer=0x{:016x}+0x{:x} words=", id,
	                KindName(e.kind), e.hash0, a.guest_address, handle, a.offset);
	if (g_args == nullptr) {
		text += "not captured";
	} else if (!a.gpu_copy) {
		text += fmt::format("not copied on the GPU (draw inside rendering) count={} stride={}",
		                    a.draw_count, a.stride);
	} else {
		const auto*    slot   = g_args + vk::DeviceSize {id % ArgsSlots} * ArgsSlotWords;
		const uint32_t holder = slot[0];
		if (holder != id) {
			text += fmt::format("not copied (slot holds #{})", holder);
		} else {
			const uint32_t words = std::min<uint32_t>(a.size / sizeof(uint32_t), ArgsSlotWords - 1);
			for (uint32_t i = 0; i < words; i++) {
				const uint32_t word = slot[1 + i];
				text += fmt::format("{}0x{:08x}", i == 0 ? "" : " ", word);
			}
		}
	}
	if (a.cpu_read) {
		text += " | guest memory at record";
		for (uint32_t i = 0; i < std::min<uint32_t>(a.cpu_count, a.cpu_words.size()); i++) {
			text += fmt::format(" 0x{:08x}", a.cpu_words[i]);
		}
	} else {
		text += " | guest memory at record unreadable";
	}
	text += fmt::format(" gpu_modified={} cpu_modified={} image={}", a.gpu_modified,
	                    a.cpu_modified, a.image);
	return text;
}

void ReportIndirectArgs(uint32_t focus) {
	Write(fmt::format("[DEVLOST] indirect arguments (dispatches: copied on the GPU, {} slots; draws: "
	                  "guest memory at record):\n",
	                  ArgsSlots));
	if (HasArgs(focus)) {
		Write(fmt::format("[DEVLOST]   {}   <== first unfinished\n", DescribeArgs(focus)));
	} else {
		Write(fmt::format("[DEVLOST]   #{} has no indirect arguments   <== first unfinished\n",
		                  focus));
	}
	uint32_t shown = 0;
	for (uint32_t id = focus - 1; id != 0 && shown < ArgsReportedEarly && focus - id < RingSize;
	     id--) {
		if (g_ring[id % RingSize].id.load(std::memory_order_acquire) != id) {
			break;
		}
		if (HasArgs(id)) {
			Write(fmt::format("[DEVLOST]   {}\n", DescribeArgs(id)));
			shown++;
		}
	}
}

void ReportListing(uint64_t hash, const char* role) {
	const auto code = ShaderFindCodeByHash(hash);
	if (code.empty()) {
		Write(fmt::format("[DEVLOST] {} shader hash=0x{:016x}: code not in the shader map\n", role,
		                  hash));
		return;
	}
	ShaderRecompiler::Decoder::Program decoded;
	ShaderRecompiler::Decoder::DecodeProgram(code, decoded);
	Write(fmt::format("[DEVLOST] {} shader hash=0x{:016x} address=0x{:016x} listing:\n{}\n", role,
	                  hash, reinterpret_cast<uint64_t>(code.data()),
	                  ShaderRecompiler::Decoder::ProgramToString(decoded)));
}

void ReportWriters(uint32_t focus) {
	if (!HasArgs(focus)) {
		return;
	}
	const auto& entry = g_ring[focus % RingSize];
	const auto  begin = entry.args.guest_address;
	const auto  end   = begin + entry.args.size;
	Write(fmt::format("[DEVLOST] writes recorded over 0x{:016x}..0x{:016x} (newest first, ring of "
	                  "{}):\n",
	                  begin, end, WriteRingSize));
	const uint64_t        last  = g_next_write.load(std::memory_order_acquire);
	const uint64_t        first = last > WriteRingSize ? last - WriteRingSize : 0;
	std::vector<uint64_t> listed;
	uint32_t              shown = 0;
	for (uint64_t serial = last; serial > first && shown < WritersReported; serial--) {
		const auto& w = g_writes[serial % WriteRingSize];
		if (w.serial.load(std::memory_order_acquire) != serial || w.vaddr >= end ||
		    w.vaddr + w.size <= begin) {
			continue;
		}
		const auto command = w.next_command;
		Write(fmt::format("[DEVLOST]   {} 0x{:016x}+0x{:x} value=0x{:x} before command #{} | next "
		                  "recorded {}\n",
		                  SourceName(w.source), w.vaddr, w.size, w.value, command,
		                  Describe(command)));
		shown++;
		const auto& next = g_ring[command % RingSize];
		if (w.source == WriteSource::Bound && next.id.load(std::memory_order_acquire) == command &&
		    next.kind != Kind::Internal && listed.size() < ListingsReported &&
		    std::find(listed.begin(), listed.end(), next.hash0) == listed.end()) {
			listed.push_back(next.hash0);
		}
	}
	if (shown == 0) {
		Write("[DEVLOST]   none\n");
	}
	ReportListing(entry.hash0, "dispatch-indirect");
	for (const auto hash : listed) {
		if (hash != entry.hash0) {
			ReportListing(hash, "writer");
		}
	}
}

void ReportRangeWriters(uint64_t begin, uint64_t end, uint32_t limit) {
	const uint64_t last  = g_next_write.load(std::memory_order_acquire);
	const uint64_t first = last > WriteRingSize ? last - WriteRingSize : 0;
	uint32_t       shown = 0;
	for (uint64_t serial = last; serial > first && shown < limit; serial--) {
		const auto& w = g_writes[serial % WriteRingSize];
		if (w.serial.load(std::memory_order_acquire) != serial || w.vaddr >= end ||
		    w.vaddr + w.size <= begin) {
			continue;
		}
		Write(fmt::format("[DEVLOST]     writer {} 0x{:016x}+0x{:x} value=0x{:x} before command #{} | "
		                  "next recorded {}\n",
		                  SourceName(w.source), w.vaddr, w.size, w.value, w.next_command,
		                  Describe(w.next_command)));
		shown++;
	}
}

void ReportBinds(uint32_t focus) {
	const uint32_t from = focus > BindWindow ? focus - BindWindow : 1;
	Write(fmt::format("[DEVLOST] storage buffers bound before commands #{}..#{} (newest first):\n",
	                  from, focus));
	constexpr uint64_t    FullDumpBytes    = 0x2000;
	constexpr size_t      WordsPerDumpLine = 16;
	std::vector<uint64_t> dumped;
	const uint64_t last  = g_next_bind.load(std::memory_order_acquire);
	const uint64_t first = last > BindRingSize ? last - BindRingSize : 0;
	uint32_t       shown = 0;
	for (uint64_t serial = last; serial > first && shown < BindsReported; serial--) {
		const auto& b = g_binds[serial % BindRingSize];
		if (b.serial.load(std::memory_order_acquire) != serial || b.next_command > focus) {
			continue;
		}
		if (b.next_command < from) {
			break;
		}
		std::array<uint32_t, GuestWordsShown> words {};
		const bool have_words = b.vaddr != 0 && b.size >= sizeof(words) &&
		                  LibKernel::Memory::CopySparseMemory(b.vaddr, words.data(), sizeof(words));
		Write(fmt::format("[DEVLOST]   bind 0x{:016x}+0x{:x} {} before command #{} guest words now: {}\n",
		                  b.vaddr, b.size, b.written ? "written" : "read", b.next_command,
		                  have_words ? fmt::format("{:08x} {:08x} {:08x} {:08x}", words[0], words[1],
		                                     words[2], words[3])
		                       : std::string {"-"}));
		shown++;
		if (!b.written && b.vaddr != 0 && b.size >= sizeof(uint32_t) && b.size <= FullDumpBytes &&
		    std::find(dumped.begin(), dumped.end(), b.vaddr) == dumped.end()) {
			dumped.push_back(b.vaddr);
			std::vector<uint32_t> all(b.size / sizeof(uint32_t));
			if (LibKernel::Memory::CopySparseMemory(b.vaddr, all.data(), all.size() * sizeof(uint32_t))) {
				for (size_t i = 0; i < all.size(); i += WordsPerDumpLine) {
					std::string line = fmt::format("[DEVLOST]     words 0x{:016x}:", b.vaddr + i * sizeof(uint32_t));
					for (size_t j = i; j < std::min(all.size(), i + WordsPerDumpLine); j++) {
						line += fmt::format(" {:08x}", all[j]);
					}
					Write(line + "\n");
				}
			} else {
				Write("[DEVLOST]     words: not readable\n");
			}
		}
		if (b.vaddr != 0) {
			ReportRangeWriters(b.vaddr, b.vaddr + b.size, WritersPerBind);
		}
	}
	if (shown == 0) {
		Write("[DEVLOST]   none\n");
	}
}

void ReportFault() {
	if (!g_graphics->device_fault_enabled) {
		Write("[DEVLOST] VK_EXT_device_fault: not available on this device/driver\n");
		return;
	}
	vk::DeviceFaultCountsEXT counts {};
	auto                     result = g_graphics->device.getFaultInfoEXT(&counts, nullptr);
	if (result != vk::Result::eSuccess && result != vk::Result::eIncomplete) {
		Write(
		    fmt::format("[DEVLOST] vkGetDeviceFaultInfoEXT(counts): {}\n", vk::to_string(result)));
		return;
	}
	std::vector<vk::DeviceFaultAddressInfoEXT> addresses(counts.addressInfoCount);
	std::vector<vk::DeviceFaultVendorInfoEXT>  vendors(counts.vendorInfoCount);
	counts.vendorBinarySize = 0;
	vk::DeviceFaultInfoEXT info {};
	info.pAddressInfos = addresses.empty() ? nullptr : addresses.data();
	info.pVendorInfos  = vendors.empty() ? nullptr : vendors.data();
	result             = g_graphics->device.getFaultInfoEXT(&counts, &info);
	if (result != vk::Result::eSuccess && result != vk::Result::eIncomplete) {
		Write(fmt::format("[DEVLOST] vkGetDeviceFaultInfoEXT(info): {}\n", vk::to_string(result)));
		return;
	}
	Write(fmt::format("[DEVLOST] device fault: \"{}\" addresses={} vendor_infos={}\n",
	                  info.description.data(), counts.addressInfoCount, counts.vendorInfoCount));
	for (uint32_t i = 0; i < counts.addressInfoCount; i++) {
		const auto& a = addresses[i];
		Write(fmt::format("[DEVLOST]   address[{}] {} reported=0x{:016x} precision=0x{:x}\n", i,
		                  vk::to_string(a.addressType), a.reportedAddress, a.addressPrecision));
	}
	for (uint32_t i = 0; i < counts.vendorInfoCount; i++) {
		const auto& v = vendors[i];
		Write(fmt::format("[DEVLOST]   vendor[{}] \"{}\" code=0x{:016x} data=0x{:016x}\n", i,
		                  v.description.data(), v.vendorFaultCode, v.vendorFaultData));
	}
}

void ReportNvCheckpoints() {
	uint32_t count = 0;
	g_graphics->queue.getCheckpointDataNV(&count, nullptr);
	std::vector<vk::CheckpointDataNV> data(count);
	g_graphics->queue.getCheckpointDataNV(&count, data.data());
	Write(fmt::format("[DEVLOST] NV checkpoints: {}\n", count));
	for (uint32_t i = 0; i < count; i++) {
		const auto marker = reinterpret_cast<uintptr_t>(data[i].pCheckpointMarker);
		const auto id     = static_cast<uint32_t>(marker >> 1u);
		Write(fmt::format("[DEVLOST]   stage {} reached {} of {}\n", vk::to_string(data[i].stage),
		                  (marker & 1u) != 0 ? "END" : "BEGIN", Describe(id)));
	}
}

} // namespace

void Init(GraphicContext& graphics) {
	g_graphics = &graphics;
	if (graphics.amd_buffer_marker_enabled) {
		g_markers = CreateHostBuffer(graphics, 64, g_marker_buffer, g_marker_memory);
	}
	g_args =
	    CreateHostBuffer(graphics, vk::DeviceSize {ArgsSlots} * ArgsSlotWords * sizeof(uint32_t),
	                     g_args_buffer, g_args_memory);
	g_guard = CreateHostBuffer(graphics, LoopGuardBytes, g_guard_buffer, g_guard_memory,
	                           vk::BufferUsageFlagBits::eStorageBuffer |
	                               vk::BufferUsageFlagBits::eShaderDeviceAddress,
	                           true);
	if (g_guard != nullptr) {
		vk::BufferDeviceAddressInfo address_info {};
		address_info.buffer = g_guard_buffer;
		g_guard_address     = graphics.device.getBufferAddress(address_info);
	}
	Write(fmt::format("[DEVLOST] device-loss diagnostics: device_fault={} nv_checkpoints={} "
	                  "amd_buffer_marker={} indirect_args={} loop_guard={}\n",
	                  graphics.device_fault_enabled, graphics.nv_checkpoints_enabled,
	                  g_markers != nullptr, g_args != nullptr, g_guard_address != 0));
}

uint64_t LoopGuardAddress() {
	return g_guard_address;
}

static void PollLoopGuard() {
	if (g_guard == nullptr) {
		return;
	}
	const auto shaders = Lab::GuardedShaderList();
	for (size_t slot = 0; slot < shaders.size() && slot < GuardSlots; ++slot) {
		const uint32_t mask     = g_guard[2u * (slot + 1u)];
		const uint32_t hits     = g_guard[2u * (slot + 1u) + 1u];
		const bool     new_mask = mask != 0 && g_guard_mask_seen[slot].exchange(mask) != mask;
		uint32_t       logged   = g_guard_hits_logged[slot].load(std::memory_order_relaxed);
		const bool     doubled  = hits != 0 && hits >= 2u * logged &&
		                     g_guard_hits_logged[slot].compare_exchange_strong(logged, hits);
		if (new_mask || doubled) {
			Write(fmt::format("[lab-guard] loop guard hit: shader=0x{:016x} mask=0x{:08x} hits={}\n",
			                  shaders[slot], mask, hits));
		}
	}
}

void NoteBind(uint64_t vaddr, uint64_t size, bool written) {
	if (g_graphics == nullptr) {
		return;
	}
	const uint64_t serial = g_next_bind.fetch_add(1, std::memory_order_relaxed) + 1;
	auto&          b      = g_binds[serial % BindRingSize];
	b.serial.store(0, std::memory_order_relaxed);
	b.next_command = g_next_id.load(std::memory_order_relaxed) + 1;
	b.vaddr        = vaddr;
	b.size         = size;
	b.written      = written;
	b.serial.store(serial, std::memory_order_release);
}

void SetGroups(uint32_t id, uint32_t x, uint32_t y, uint32_t z) {
	if (g_graphics == nullptr || id == 0) {
		return;
	}
	auto& e = g_ring[id % RingSize];
	if (e.id.load(std::memory_order_acquire) == id) {
		e.groups = {x, y, z};
	}
}

static uint32_t Record(vk::CommandBuffer buffer, Kind kind, uint64_t hash0, uint64_t hash1,
                       uint64_t tick, const char* site, const IndirectArgs& args) {
	if (g_graphics == nullptr) {
		return 0;
	}
	PollLoopGuard();
	uint32_t id = g_next_id.fetch_add(1, std::memory_order_relaxed) + 1;
	if (id == 0) {
		id = g_next_id.fetch_add(1, std::memory_order_relaxed) + 1;
	}
	auto& e = g_ring[id % RingSize];
	e.id.store(0, std::memory_order_relaxed);
	e.kind  = kind;
	e.hash0 = hash0;
	e.hash1 = hash1;
	e.tick  = tick;
	e.site  = site;
	e.args  = args;
	e.groups = {};
	e.id.store(id, std::memory_order_release);
	if (g_args != nullptr && args.buffer && args.gpu_copy) {
		CaptureArgs(buffer, id, args);
	}
	if (g_graphics->nv_checkpoints_enabled) {
		buffer.setCheckpointNV(reinterpret_cast<const void*>(static_cast<uintptr_t>(id) << 1u));
	}
	if (g_markers != nullptr) {
		buffer.writeBufferMarkerAMD(vk::PipelineStageFlagBits::eTopOfPipe, g_marker_buffer,
		                            StartedOffset, id);
	}
	return id;
}

void NoteWrite(WriteSource source, uint64_t vaddr, uint64_t size, uint64_t value) {
	if (g_graphics == nullptr || size == 0) {
		return;
	}
	const uint64_t serial = g_next_write.fetch_add(1, std::memory_order_relaxed) + 1;
	auto&          w      = g_writes[serial % WriteRingSize];
	w.serial.store(0, std::memory_order_relaxed);
	w.next_command = g_next_id.load(std::memory_order_relaxed) + 1;
	w.source       = source;
	w.vaddr        = vaddr;
	w.size         = size;
	w.value        = value;
	w.serial.store(serial, std::memory_order_release);
}

uint32_t Begin(vk::CommandBuffer buffer, Kind kind, uint64_t hash0, uint64_t hash1, uint64_t tick,
               const IndirectArgs& args) {
	return Record(buffer, kind, hash0, hash1, tick, nullptr, args);
}

uint32_t BeginInternal(vk::CommandBuffer buffer, const char* site) {
	return Record(buffer, Kind::Internal, 0, 0, 0, site, {});
}

uint32_t BeginInternalRanges(vk::CommandBuffer buffer, const char* site, uint64_t source_offset,
                             uint64_t source_size, uint64_t target_offset, uint64_t target_size,
                             bool same_buffer) {
	const bool overlap = same_buffer && source_offset < target_offset + target_size &&
	                     target_offset < source_offset + source_size;
	const uint64_t flags = (uint64_t {same_buffer} << 63u) | (uint64_t {overlap} << 62u);
	const uint64_t sizes = (std::min<uint64_t>(source_size, UINT32_MAX) << 32u) |
	                       std::min<uint64_t>(target_size, UINT32_MAX);
	return Record(buffer, Kind::Internal, source_offset, target_offset | flags, sizes, site, {});
}

void End(vk::CommandBuffer buffer, uint32_t id) {
	if (g_graphics == nullptr || id == 0) {
		return;
	}
	if (g_graphics->nv_checkpoints_enabled) {
		buffer.setCheckpointNV(
		    reinterpret_cast<const void*>((static_cast<uintptr_t>(id) << 1u) | 1u));
	}
	if (g_markers != nullptr) {
		buffer.writeBufferMarkerAMD(vk::PipelineStageFlagBits::eBottomOfPipe, g_marker_buffer,
		                            FinishedOffset, id);
	}
}

void Report(const char* where, vk::Result result, uint64_t known_gpu_tick) {
	if (g_graphics == nullptr || g_reported.exchange(true)) {
		return;
	}
	const auto last = g_next_id.load(std::memory_order_relaxed);
	Write(fmt::format("[DEVLOST] ===== {} returned {} ; last known finished tick={} ; recorded "
	                  "commands={} =====\n",
	                  where, vk::to_string(result), known_gpu_tick, last));
	ReportFault();
	uint32_t focus = 0;
	if (g_graphics->nv_checkpoints_enabled) {
		ReportNvCheckpoints();
	}
	if (g_markers != nullptr) {
		const uint32_t started  = g_markers[0];
		const uint32_t finished = g_markers[1];
		Write(fmt::format("[DEVLOST] AMD markers: last started {} | last finished {}\n",
		                  Describe(started), Describe(finished)));
		focus = finished + 1;
	}
	if (focus == 0 || focus > last) {
		focus = last > ContextEntries / 2 ? last - ContextEntries / 2 : 1;
	}
	const uint32_t from = focus > ContextEntries / 2 ? focus - ContextEntries / 2 : 1;
	const uint32_t to   = std::min(last, from + ContextEntries - 1);
	Write(fmt::format("[DEVLOST] recorded commands #{}..#{}:\n", from, to));
	for (uint32_t id = from; id <= to && id != 0; id++) {
		Write(fmt::format("[DEVLOST]   {}{}\n", Describe(id),
		                  id == focus ? "   <== first unfinished" : ""));
	}
	ReportIndirectArgs(focus);
	ReportWriters(focus);
	ReportBinds(focus);
	if (g_guard != nullptr) {
		const auto shaders = Lab::GuardedShaderList();
		for (size_t slot = 0; slot < shaders.size() && slot < GuardSlots; ++slot) {
			Write(fmt::format("[DEVLOST] loop guard: shader=0x{:016x} mask=0x{:08x} hits={}\n", shaders[slot],
			                  g_guard[2u * (slot + 1u)], g_guard[2u * (slot + 1u) + 1u]));
		}
	}
	Write("[DEVLOST] ===== end =====\n");
}

} // namespace Libs::Graphics::DeviceLossDiag
