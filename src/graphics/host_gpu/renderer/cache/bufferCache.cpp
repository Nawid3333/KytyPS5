#include "graphics/host_gpu/renderer/cache/bufferCache.h"

#include "common/alignment.h"
#include "common/assert.h"
#include "common/debugCounters.h"
#include "common/fidelityCensus.h"
#include "common/logging/log.h"
#include "common/nanProbe.h"
#include "common/profiler.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/textureCache.h"
#include "graphics/host_gpu/renderer/cache/speedLog.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "kernel/memory.h"

#include <algorithm>
#include <bit>
#include <cinttypes>
#include <cstring>
#include <fmt/format.h>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace Libs::Graphics {

namespace {

constexpr uint64_t MiB           = 1024 * 1024;
constexpr uint64_t GdsBufferSize = 64 * 1024;
// GPU-modified ranges come as many small scattered islands, so a readback widens to a window.
constexpr uint64_t DownloadWindowSize = 512 * 1024;

constexpr uint64_t HotFlips      = 8;
constexpr size_t   HotPagesMax   = 1024;
constexpr uint64_t HotNotePages  = 16;
constexpr uint64_t PublishBudget = 1 * MiB;

void RecordDownloadCopies(vk::CommandBuffer native, const Buffer& source, const Buffer& target,
                          std::span<const vk::BufferCopy> copies, uint64_t offset, uint64_t size) {
	vk::BufferMemoryBarrier before {};
	before.srcAccessMask       = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite;
	before.dstAccessMask       = vk::AccessFlagBits::eTransferRead;
	before.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	before.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	before.buffer              = source.Handle();
	before.offset              = 0;
	before.size                = source.Size();
	native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                       vk::PipelineStageFlagBits::eTransfer, {}, 0, nullptr, 1, &before, 0,
	                       nullptr);
	native.copyBuffer(source.Handle(), target.Handle(), static_cast<uint32_t>(copies.size()),
	                  copies.data());

	auto after          = before;
	after.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
	after.dstAccessMask = vk::AccessFlagBits::eHostRead;
	after.buffer        = target.Handle();
	after.offset        = offset;
	after.size          = size;
	native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                       vk::PipelineStageFlagBits::eAllCommands |
	                           vk::PipelineStageFlagBits::eHost,
	                       {}, 0, nullptr, 1, &after, 0, nullptr);
}

std::pair<Buffer*, uint64_t> UploadMemory(GraphicContext& graphics, CommandScheduler& scheduler,
                                        StreamBuffer& staging, uint64_t size, uint64_t alignment,
                                        vk::BufferUsageFlags usage, const auto& write) {
	const auto [mapped, offset] = staging.Map(size, alignment);
	if (mapped != nullptr) {
		write(mapped, offset);
		staging.Commit();
		return {&staging, offset};
	}

	// Large transfers use the same one-time host allocation as ordinary buffer uploads.
	auto temporary = std::make_unique<Buffer>(graphics, scheduler, MemoryUsage::Upload, 0,
	                                         usage, size);
	write(temporary->Mapped().data(), 0);
	temporary->Flush(0, size);
	auto* buffer = temporary.get();
	scheduler.DeferOperation([owner = std::move(temporary)]() mutable { owner.reset(); });
	return {buffer, 0};
}

} // namespace

void BufferCache::WriteDataBuffer(Buffer& buffer, uint64_t address, const void* source,
                                  uint64_t size) {
	auto* bytes = static_cast<const uint8_t*>(source);
	while (size != 0) {
		const auto chunk  = std::min(size, m_staging_buffer.Size());
		// Copy waits for ring reuse and flushes the fresh host data before submission.
		const auto offset = m_staging_buffer.Copy(bytes, chunk, 4);
		const auto destination_offset = buffer.Offset(address);
		EXIT_IF(destination_offset > buffer.Size() || chunk > buffer.Size() - destination_offset);
		m_scheduler.EndRendering();
		const auto command = m_scheduler.Current().Handle();
		vk::BufferMemoryBarrier2 before {};
		before.srcStageMask  = vk::PipelineStageFlagBits2::eAllCommands;
		before.srcAccessMask = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite;
		before.dstStageMask  = vk::PipelineStageFlagBits2::eTransfer;
		before.dstAccessMask = vk::AccessFlagBits2::eTransferWrite;
		before.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		before.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		before.buffer        = buffer.Handle();
		before.offset        = destination_offset;
		before.size          = chunk;
		vk::DependencyInfo dependency {};
		dependency.dependencyFlags          = vk::DependencyFlagBits::eByRegion;
		dependency.bufferMemoryBarrierCount = 1;
		dependency.pBufferMemoryBarriers    = &before;
		command.pipelineBarrier2(dependency);
		const vk::BufferCopy copy {offset, destination_offset, chunk};
		command.copyBuffer(m_staging_buffer.Handle(), buffer.Handle(), 1, &copy);
		auto after          = before;
		after.srcStageMask  = vk::PipelineStageFlagBits2::eTransfer;
		after.srcAccessMask = vk::AccessFlagBits2::eTransferWrite;
		after.dstStageMask  = vk::PipelineStageFlagBits2::eAllCommands;
		after.dstAccessMask = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite;
		dependency.pBufferMemoryBarriers = &after;
		command.pipelineBarrier2(dependency);
		bytes += chunk;
		address += chunk;
		size -= chunk;
	}
}

void BufferCache::Register(BufferId id) {
	ChangeRegister<true>(id);
}

void BufferCache::Unregister(BufferId id) {
	ChangeRegister<false>(id);
}

template <bool insert>
void BufferCache::ChangeRegister(BufferId id) {
	auto& buffer = m_slot_buffers[id];
	PageTable::PageRange pages {};
	EXIT_IF(!(GuestRange {buffer.CpuAddress(), buffer.Size()}.Valid()) ||
	        !PageTable::TryGetPageRange(buffer.CpuAddress(), buffer.Size(), pages));
	for (size_t page = pages.first; page < pages.last_exclusive; ++page) {
		if constexpr (insert) {
			m_page_table[page] = id;
		} else {
			m_page_table[page] = {};
		}
	}
	if constexpr (insert) {
		m_buffers.emplace(buffer.CpuAddress(), id);
		m_total_used_memory += buffer.Size();
		buffer.lru_id = m_lru_cache.Insert(id, m_gc_tick);
		WriteBdaEntries(buffer, BDA_ACCESSED_BIT);
		QueueBdaSync(buffer.CpuAddress(), buffer.Size());
	} else {
		m_buffers.erase(m_buffers.find(buffer.CpuAddress()));
		m_total_used_memory -= buffer.Size();
		m_lru_cache.Free(buffer.lru_id);
		m_bda_pagetable_buffer.Fill(
		    PageIndex(buffer.CpuAddress()) * sizeof(vk::DeviceAddress),
		    (pages.last_exclusive - pages.first) * sizeof(vk::DeviceAddress), 0);
		m_guest_entries.Subtract(buffer.CpuAddress(), buffer.Size());
		QueueBdaSync(buffer.CpuAddress(), buffer.Size());
		buffer.is_deleted = true;
	}
}

void BufferCache::WriteBdaEntries(const Buffer& buffer, vk::DeviceAddress accessed_bit) {
	std::vector<vk::DeviceAddress> entries(buffer.Size() >> CACHING_PAGEBITS);
	for (size_t page = 0; page < entries.size(); ++page) {
		entries[page] = (buffer.BufferDeviceAddress() + (page << CACHING_PAGEBITS)) | accessed_bit;
	}
	WriteBdaEntries(buffer.CpuAddress(), entries);
}

void BufferCache::WriteBdaEntries(uint64_t vaddr, std::span<const vk::DeviceAddress> entries) {
	WriteDataBuffer(m_bda_pagetable_buffer, PageIndex(vaddr) * sizeof(vk::DeviceAddress),
	                entries.data(), entries.size_bytes());
}

void BufferCache::WriteGuestEntries(uint64_t begin, uint64_t end, bool mapped) {
	std::vector<vk::DeviceAddress> entries;
	const auto                     write_before = [&](uint64_t page) {
		if (!entries.empty()) {
			WriteBdaEntries(page - entries.size() * CACHING_PAGESIZE, entries);
			entries.clear();
		}
	};
	for (auto page = begin; page < end; page += CACHING_PAGESIZE) {
		const auto* owner = m_page_table.Find(page >> PageTable::kPageBits);
		if (owner != nullptr && *owner) {
			write_before(page);
			continue;
		}
		const auto offset = mapped ? LibKernel::Memory::BackingOffset(page) : std::nullopt;
		entries.push_back(offset ? m_guest_memory.Address(*offset) : 0);
	}
	write_before(end);
}

void BufferCache::UnmapMemory(uint64_t vaddr, uint64_t size) {
	if (m_scheduler.Active()) {
		m_guest_entries.ForEachInRange(vaddr, size, [this](uint64_t begin, uint64_t end) {
			WriteGuestEntries(begin, end, false);
		});
	}
	m_guest_entries.Subtract(vaddr, size);
}

bool BufferCache::MarkBdaAccess(uint64_t vaddr) {
	const auto* owner = m_page_table.Find(vaddr >> PageTable::kPageBits);
	if (owner == nullptr || !*owner) {
		return false;
	}
	auto& buffer = m_slot_buffers[*owner];
	TouchBuffer(buffer);
	if (std::exchange(buffer.bda_watch_tick, std::nullopt)) {
		WriteBdaEntries(buffer, BDA_ACCESSED_BIT);
	}
	return true;
}

void BufferCache::TouchBuffer(const Buffer& buffer) {
	m_lru_cache.Touch(buffer.lru_id, m_gc_tick);
}

void BufferCache::DeleteBuffer(BufferId id) {
	Unregister(id);
	if (m_scheduler.Active()) {
		m_scheduler.DeferOperation([this, id] { m_slot_buffers.erase(id); });
	} else {
		m_slot_buffers.erase(id);
	}
}

template <bool async>
bool BufferCache::DownloadBufferMemory(Buffer& buffer, uint64_t vaddr, uint64_t size,
                                       bool detached) {
	std::vector<vk::BufferCopy> copies;
	uint64_t                    total_size     = 0;
	const auto                  buffer_address = buffer.CpuAddress();
	m_memory_tracker.ForEachDownloadRange<false>(
	    vaddr, size, [&](uint64_t address, uint64_t bytes) noexcept {
		    m_memory_tracker.ValidateGpuDirtyPages(m_gpu_modified_ranges, address, bytes,
		                                           "buffer download");
		    m_gpu_modified_ranges.ForEachInRange(address, bytes, [&](uint64_t start, uint64_t end) {
			    copies.emplace_back(start - buffer_address, total_size, end - start);
			    // Start each packed range on its own 64-byte cache line.
			    total_size += Common::AlignUp(end - start, 64);
		    });
		    m_gpu_modified_ranges.Subtract(address, bytes);
		    ForgetMetadataChecks(address, bytes);
		    SupersedePublishes(address, bytes);
	    });
	if (copies.empty()) {
		return false;
	}
	Common::DebugCounters::Add(Common::DebugCounters::Counter::BufferDownloadBytes, total_size);

	auto download = m_download_buffer.MapDownload(total_size, 64, !detached);
	for (auto& copy: copies) {
		copy.dstOffset += download.offset;
	}

	if (!detached) {
		m_scheduler.Current().EndRendering();
	}
	RecordDownloadCopies(detached ? m_scheduler.BeginDetached() : m_scheduler.Current().Handle(),
	                     buffer, *download.buffer, copies, download.offset, total_size);
	auto publish = [total_size, buffer_address, copies = std::move(copies),
	                download = std::move(download)] {
		download.buffer->Invalidate(download.offset, total_size);
		for (const auto& copy: copies) {
			Libs::LibKernel::Memory::WriteBacking(
			    buffer_address + copy.srcOffset,
			    download.mapped + (copy.dstOffset - download.offset), copy.size);
		}
	};
	if constexpr (async) {
		m_scheduler.DeferPriorityOperation(std::move(publish));
	} else {
		const auto tick = m_scheduler.CurrentTick();
		if (detached) {
			m_scheduler.SubmitDetached();
			m_scheduler.WaitPriorityOperations(tick - 1);
		} else {
			m_scheduler.Wait(tick);
			m_scheduler.WaitPriorityOperations(tick);
		}
		publish();
	}
	return true;
}

RangeSet& BufferCache::UnsubmittedWrites() {
	if (m_scheduler.CurrentTick() > m_unsubmitted_tick) {
		m_unsubmitted_writes = {};
	}
	return m_unsubmitted_writes;
}

void BufferCache::MarkUnsubmittedWrite(uint64_t vaddr, uint64_t size) {
	UnsubmittedWrites().Add(vaddr, size);
	m_unsubmitted_tick = std::max(m_unsubmitted_tick, m_scheduler.CurrentTick());
}

void BufferCache::RecordPendingWrites(bool address_writes) {
	auto& writes = UnsubmittedWrites();
	if (address_writes) {
		writes.Add(0, UINT64_MAX);
	}
	m_unsubmitted_tick = m_scheduler.CurrentTick();
}

bool BufferCache::ClipToSubmittedWrites(uint64_t vaddr, uint64_t size, uint64_t& start,
                                        uint64_t& end) {
	const auto  first  = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	const auto  last   = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
	const auto& writes = UnsubmittedWrites();
	if (writes.Intersects(first, last - first)) {
		return false;
	}
	writes.ForEachInRange(start, end - start, [&](uint64_t write_start, uint64_t write_end) {
		if (write_end <= first) {
			start = Common::AlignUp(write_end, TRACKER_PAGE_SIZE);
		} else {
			end = std::min(end, Common::AlignDown(write_start, TRACKER_PAGE_SIZE));
		}
	});
	return true;
}

BufferCache::BufferCache(GraphicContext& graphics, CommandScheduler& scheduler,
                         PageManager& page_manager, TextureCache& texture_cache)
    : m_graphics(graphics), m_scheduler(scheduler), m_fault_manager(graphics, scheduler, *this),
      m_gds_buffer(graphics, scheduler, MemoryUsage::Stream, 0, AllFlags, GdsBufferSize),
      m_bda_pagetable_buffer(graphics, scheduler, MemoryUsage::DeviceLocal, 0, AllFlags,
                             BDA_PAGETABLE_SIZE),
      m_memory_tracker(page_manager), m_guest_memory(graphics),
      m_staging_buffer(graphics, scheduler, MemoryUsage::Upload, 512 * MiB),
      m_stream_buffer(graphics, scheduler, MemoryUsage::Stream, 64 * MiB),
      m_download_buffer(graphics, scheduler, MemoryUsage::Download, 64 * MiB),
      m_device_buffer(graphics, scheduler, MemoryUsage::DeviceLocal, 128 * MiB),
      m_texture_cache(texture_cache) {
	std::memset(m_gds_buffer.Mapped().data(), 0, static_cast<size_t>(m_gds_buffer.Size()));
	m_gds_buffer.Flush(0, m_gds_buffer.Size());
	SetVulkanObjectNameF(m_graphics.device, m_bda_pagetable_buffer.Handle(),
	                     "BDA Page Table Buffer");
	m_scheduler.BeginCommand();
	for (auto* buffer: {&m_bda_pagetable_buffer, m_fault_manager.GetFaultBuffer()}) {
		buffer->Fill(0, buffer->Size(), 0);
	}
	const auto null_id =
	    m_slot_buffers.insert(m_graphics, m_scheduler, MemoryUsage::DeviceLocal, 0, AllFlags, 16);
	EXIT_IF(null_id != NULL_BUFFER_ID);
	SetVulkanObjectNameF(m_graphics.device, GetBuffer(null_id).Handle(), "Kyty.NullBuffer");
	if (!m_graphics.CanReportMemoryUsage()) {
		return;
	}
	constexpr int64_t GiB              = 1024ll * 1024 * 1024;
	constexpr int64_t target_threshold = 8 * GiB;
	const auto        budget =
	    static_cast<int64_t>(std::min<uint64_t>(m_graphics.GetTotalMemoryBudget(), INT64_MAX));
	const auto threshold = std::min(budget, target_threshold);
	const auto expected  = std::min(budget - 6 * threshold / 10, budget - GiB);
	const auto critical  = std::min(budget - 2 * threshold / 10, budget - GiB / 2);
	m_trigger_gc_memory  = static_cast<uint64_t>(std::max<int64_t>(expected, GiB));
	m_critical_gc_memory = static_cast<uint64_t>(std::max<int64_t>(critical, 2 * GiB));
}

BufferCache::~BufferCache() {
	if (!m_gpu_modified_ranges.Empty()) {
		EXIT("BufferCache: destroyed with pending GPU-modified ranges\n");
	}
	for (const auto& [vaddr, id]: m_buffers) {
		(void)vaddr;
		const auto& buffer = m_slot_buffers[id];
		if (m_memory_tracker.IsRegionGpuModified(buffer.CpuAddress(), buffer.Size())) {
			EXIT("BufferCache: destroyed with GPU-modified buffer\n");
		}
	}
}

void BufferCache::InvalidateMemory(uint64_t vaddr, uint64_t size) {
	m_memory_tracker.InvalidateRegion(vaddr, size,
	                                  [this, vaddr, size] { ReadMemory(vaddr, size, true); });
	QueueBdaSync(vaddr, size);
}

void BufferCache::ReadMemory(uint64_t vaddr, uint64_t size, bool is_write) {
	if (!GuestGpu::IsGpuThread() && CommandScheduler::InDeferredOperation()) {
		EXIT("unsupported buffer readback from an asynchronous GPU completion, "
		     "addr=0x%016" PRIx64 " size=0x%016" PRIx64 "\n",
		     vaddr, size);
	}
	const auto cause = GuestGpu::IsGpuThread() ? SpeedLog::g_wait_cause : SpeedLog::WAIT_GUEST_READ;
	m_scheduler.Context().GetGpu().SendCommandSync([this, vaddr, size, is_write, cause] {
		const SpeedLog::WaitScope scope(cause);
		if (is_write && !IsRegionRegistered(vaddr, size)) {
			return;
		}
		auto& buffer = m_slot_buffers[FindBuffer(vaddr, size)];
		if (IsRegionGpuModified(vaddr, size)) {
			auto start =
			    std::max(Common::AlignDown(vaddr, DownloadWindowSize), buffer.CpuAddress());
			auto       end = std::min(std::max(start + DownloadWindowSize, vaddr + size),
			                          buffer.CpuAddress() + buffer.Size());
			const bool detached =
			    !m_scheduler.HasPriorityOperationsSince(m_scheduler.CurrentTick()) &&
			    ClipToSubmittedWrites(vaddr, size, start, end);
			if (DownloadBufferMemory<false>(buffer, start, end - start, detached)) {
				m_memory_tracker.UnmarkRegionAsGpuModified(start, end - start);
				NoteReadHot(vaddr, size);
			}
		}
		if (is_write) {
			m_memory_tracker.MarkRegionAsCpuModified(vaddr, size);
			QueueBdaSync(vaddr, size);
		}
	});
}

void BufferCache::NoteReadHot(uint64_t vaddr, uint64_t size) {
	const auto first = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	const auto last  = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
	if (last - first > HotNotePages * TRACKER_PAGE_SIZE) {
		return;
	}
	for (auto page = first; page < last; page += TRACKER_PAGE_SIZE) {
		if (auto it = m_hot_pages.find(page); it != m_hot_pages.end()) {
			it->second = m_hot_flip;
		} else if (m_hot_pages.size() < HotPagesMax) {
			m_hot_pages.emplace(page, m_hot_flip);
			m_hot_ranges.Add(page, TRACKER_PAGE_SIZE);
		}
	}
}

void BufferCache::DecayReadHot() {
	m_hot_flip++;
	std::erase_if(m_hot_pages, [this](const auto& page) {
		if (m_hot_flip - page.second <= HotFlips) {
			return false;
		}
		m_hot_ranges.Subtract(page.first, TRACKER_PAGE_SIZE);
		return true;
	});
}

void BufferCache::SupersedePublishes(uint64_t vaddr, uint64_t size) {
	const auto first = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	const auto last  = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
	for (auto& batch: m_inflight_publishes) {
		for (auto& entry: *batch) {
			entry.superseded |=
			    Common::AlignDown(entry.vaddr, TRACKER_PAGE_SIZE) < last &&
			    first < Common::AlignUp(entry.vaddr + entry.size, TRACKER_PAGE_SIZE);
		}
	}
}

void BufferCache::SupersedeAllPublishes() {
	for (auto& batch: m_inflight_publishes) {
		for (auto& entry: *batch) {
			entry.superseded = true;
		}
	}
}

void BufferCache::PublishReadHot() {
	if (m_publish_ranges.Empty()) {
		return;
	}
	struct Target {
		uint64_t vaddr;
		uint64_t offset;
		uint64_t size;
	};
	std::vector<std::pair<BufferId, std::vector<vk::BufferCopy>>> copies;
	std::vector<Target>                                           targets;
	auto     batch = std::make_shared<PublishBatch>();
	uint64_t total = 0;
	RangeSet retained;
	m_publish_ranges.ForEach([&](uint64_t start, uint64_t end) {
		const auto* owner = m_page_table.Find(start >> PageTable::kPageBits);
		if (owner == nullptr || IsBufferInvalid(*owner) ||
		    !m_slot_buffers[*owner].IsInBounds(start, end - start)) {
			return;
		}
		const auto id      = *owner;
		const auto address = m_slot_buffers[id].CpuAddress();
		m_gpu_modified_ranges.ForEachInRange(
		    start, end - start, [&](uint64_t first, uint64_t last) {
			    const auto bytes = last - first;
			    if (total + bytes > PublishBudget) {
				    retained.Add(first, bytes);
				    return;
			    }
			    if (copies.empty() || copies.back().first != id) {
				    copies.emplace_back(id, std::vector<vk::BufferCopy> {});
			    }
			    copies.back().second.emplace_back(first - address, total, bytes);
			    targets.push_back({first, total, bytes});
			    batch->push_back({first, bytes, false});
			    total += Common::AlignUp(bytes, 64);
		    });
	});
	if (batch->empty()) {
		m_publish_ranges = std::move(retained);
		return;
	}
	auto [mapped, offset] = m_download_buffer.Map(total, 64);
	if (mapped == nullptr) {
		return;
	}
	m_publish_ranges = std::move(retained);
	m_download_buffer.Commit();
	auto& command = m_scheduler.Current();
	command.EndRendering();
	for (auto& [id, list]: copies) {
		for (auto& copy: list) {
			copy.dstOffset += offset;
		}
		RecordDownloadCopies(command.Handle(), m_slot_buffers[id], m_download_buffer, list, offset,
		                     total);
	}
	m_scheduler.DeferPriorityOperation([this, mapped, offset, total, targets = std::move(targets)] {
		m_download_buffer.Invalidate(offset, total);
		for (const auto& target: targets) {
			Libs::LibKernel::Memory::WriteBacking(target.vaddr, mapped + target.offset,
			                                      target.size);
		}
	});
	m_inflight_publishes.push_back(batch);
	m_scheduler.DeferOperation([this, batch] { ConfirmPublish(batch); });
}

void BufferCache::ConfirmPublish(const std::shared_ptr<PublishBatch>& batch) {
	std::erase(m_inflight_publishes, batch);
	for (const auto& entry: *batch) {
		if (entry.superseded) {
			continue;
		}
		m_gpu_modified_ranges.Subtract(entry.vaddr, entry.size);
		ForgetMetadataChecks(entry.vaddr, entry.size);
	}
	for (const auto& entry: *batch) {
		if (entry.superseded) {
			continue;
		}
		const auto last = Common::AlignUp(entry.vaddr + entry.size, TRACKER_PAGE_SIZE);
		for (auto page = Common::AlignDown(entry.vaddr, TRACKER_PAGE_SIZE); page < last;
		     page += TRACKER_PAGE_SIZE) {
			if (!m_gpu_modified_ranges.Intersects(page, TRACKER_PAGE_SIZE) &&
			    m_memory_tracker.IsRegionGpuModified(page, TRACKER_PAGE_SIZE)) {
				m_memory_tracker.UnmarkRegionAsGpuModified(page, TRACKER_PAGE_SIZE);
			}
		}
	}
}

BufferId BufferCache::FindBuffer(uint64_t vaddr, uint64_t size) {
	if (vaddr == 0) {
		return NULL_BUFFER_ID;
	}
	if (!GuestRange {vaddr, size}.Valid()) {
		EXIT("BufferCache: invalid buffer discovery request\n");
	}
	const auto* owner = m_page_table.Find(vaddr >> PageTable::kPageBits);
	if (owner != nullptr && *owner) {
		auto& buffer = m_slot_buffers[*owner];
		if (buffer.IsInBounds(vaddr, size)) {
			return *owner;
		}
	}
	return CreateBuffer(vaddr, size);
}

BufferCache::OverlapResult BufferCache::ResolveOverlaps(uint64_t vaddr, uint64_t size) {
	static constexpr int      StreamLeapThreshold = 16;
	static constexpr uint64_t StreamLeapSize      = CACHING_PAGESIZE * 128;

	auto       begin      = vaddr;
	auto       end        = vaddr + size;
	const auto find_first = [&](uint64_t address) {
		auto first = m_buffers.lower_bound(address);
		if (first != m_buffers.begin()) {
			const auto  previous = std::prev(first);
			const auto& buffer   = m_slot_buffers[previous->second];
			if (buffer.CpuAddress() + buffer.Size() > address) {
				first = previous;
			}
		}
		return first;
	};
	auto first           = find_first(begin);
	auto last            = first;
	int  stream_score    = 0;
	bool has_stream_leap = false;
	for (; last != m_buffers.end() && last->first < end; ++last) {
		const auto& buffer        = m_slot_buffers[last->second];
		const auto  buffer_begin  = buffer.CpuAddress();
		const auto  buffer_end    = buffer_begin + buffer.Size();
		const bool  expands_left  = buffer_begin < begin;
		const bool  expands_right = buffer_end > end;
		begin                     = std::min(begin, buffer_begin);
		end                       = std::max(end, buffer_end);
		if (!has_stream_leap && (stream_score += buffer.StreamScore()) > StreamLeapThreshold) {
			has_stream_leap = true;
			// Reserve space in the incoming stream's direction of growth.
			// The old buffer extending left of the request predicts growth to the right, and vice versa.
			if (expands_left) {
				end += std::min(StreamLeapSize, (vaddr < LOWER_ADDRESS_SIZE ? LOWER_ADDRESS_SIZE
				                                       : LibKernel::Memory::kExtendedMemoryBase +
				                                             LibKernel::Memory::kExtendedMemorySize) - end);
			}
			if (expands_right) {
				const auto minimum = vaddr < LOWER_ADDRESS_SIZE
				                         ? CACHING_PAGESIZE * 2
				                         : LibKernel::Memory::kExtendedMemoryBase;
				if (begin > minimum) {
					begin -= std::min(StreamLeapSize, begin - minimum);
				}
				first = find_first(begin);
				begin = std::min(begin, first->first);
			}
		}
	}
	return {first, last, begin, end, has_stream_leap};
}

void BufferCache::JoinOverlap(BufferId new_id, BufferId overlap_id, bool accumulate_stream_score) {
	auto& new_buffer = m_slot_buffers[new_id];
	auto& overlap    = m_slot_buffers[overlap_id];
	if (accumulate_stream_score) {
		new_buffer.IncreaseStreamScore(overlap.StreamScore() + 1);
	}
	new_buffer.CopyFrom(m_scheduler.Current(), overlap, 0,
	                    overlap.CpuAddress() - new_buffer.CpuAddress(), overlap.Size());
	MarkUnsubmittedWrite(overlap.CpuAddress(), overlap.Size());
	DeleteBuffer(overlap_id);
}

BufferId BufferCache::CreateBuffer(uint64_t vaddr, uint64_t size) {
	const auto end = Common::AlignUp(vaddr + size, CACHING_PAGESIZE);
	vaddr = Common::AlignDown(vaddr, CACHING_PAGESIZE);
	size               = end - vaddr;
	const auto overlap = ResolveOverlaps(vaddr, size);

	const auto id = m_slot_buffers.insert(
	    m_graphics, m_scheduler, MemoryUsage::DeviceLocal, overlap.begin,
	    AllFlags | vk::BufferUsageFlagBits::eShaderDeviceAddress, overlap.end - overlap.begin);
	const auto& buffer = m_slot_buffers[id];
	SetVulkanObjectNameF(m_graphics.device, buffer.Handle(),
	                     "Kyty.GameBuffer[guest=0x{:016x} size=0x{:x}]", overlap.begin,
	                     overlap.end - overlap.begin);
	for (auto it = overlap.first; it != overlap.last;) {
		const auto old_id = (it++)->second;
		JoinOverlap(id, old_id, !overlap.has_stream_leap);
	}
	Register(id);
	return id;
}

bool BufferCache::SynchronizeBuffer(Buffer& buffer, uint64_t vaddr, uint64_t size, bool is_written,
                                    bool is_texel_buffer) {
	const SpeedLog::PhaseScope lab_phase(SpeedLog::Phase::Buffers);
	std::vector<vk::BufferCopy> copies;
	uint64_t                    total_size = 0;
	m_memory_tracker.ForEachUploadRange(
	    vaddr, size, is_written,
	    [&](uint64_t address, uint64_t bytes) noexcept {
		    copies.emplace_back(total_size, buffer.Offset(address), bytes);
		    total_size += bytes;
	    },
	    [&]() noexcept {
		    const BufferUpload upload {&buffer, copies.size()};
		    UploadCopies({&upload, 1}, copies, total_size);
	    });
	if (is_texel_buffer && !is_written) {
		return SynchronizeBufferFromImage(buffer, vaddr, size);
	}
	return false;
}

void BufferCache::UploadCopies(std::span<const BufferUpload> uploads,
                               std::span<vk::BufferCopy> copies, uint64_t total_size) {
	if (copies.empty()) {
		return;
	}
	Common::DebugCounters::Add(Common::DebugCounters::Counter::BufferUploadBytes, total_size);

	const auto source = UploadMemory(
	    m_graphics, m_scheduler, m_staging_buffer, total_size, 4,
	    vk::BufferUsageFlagBits::eTransferSrc, [&](uint8_t* mapped, uint64_t base_offset) {
		    size_t first = 0;
		    for (const auto& upload: uploads) {
			    for (auto& copy: copies.subspan(first, upload.end - first)) {
				    const auto address = upload.buffer->CpuAddress() + copy.dstOffset;
				    if (!LibKernel::Memory::CopySparseMemory(address, mapped + copy.srcOffset,
					                                         copy.size)) {
					    EXIT("BufferCache: failed to read sparse guest buffer memory\n");
				    }
				    copy.srcOffset += base_offset;
			    }
			    first = upload.end;
		    }
	    });
	auto& command = m_scheduler.Current();
	command.EndRendering();
	const auto              native = command.Handle();
	const vk::MemoryBarrier before {
	    .srcAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite |
		                 vk::AccessFlagBits::eTransferRead | vk::AccessFlagBits::eTransferWrite,
	    .dstAccessMask = vk::AccessFlagBits::eTransferWrite};
	native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                       vk::PipelineStageFlagBits::eTransfer, vk::DependencyFlagBits::eByRegion,
	                       1, &before, 0, nullptr, 0, nullptr);
	size_t first = 0;
	for (const auto& upload: uploads) {
		native.copyBuffer(source.first->Handle(), upload.buffer->Handle(),
		                  static_cast<uint32_t>(upload.end - first), copies.data() + first);
		first = upload.end;
	}
	const vk::MemoryBarrier after {.srcAccessMask = vk::AccessFlagBits::eTransferWrite,
	                               .dstAccessMask = vk::AccessFlagBits::eMemoryRead |
	                                                vk::AccessFlagBits::eMemoryWrite};
	native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                       vk::PipelineStageFlagBits::eAllCommands,
	                       vk::DependencyFlagBits::eByRegion, 1, &after, 0, nullptr, 0, nullptr);
}

std::pair<Buffer*, uint64_t> BufferCache::ObtainBuffer(uint64_t vaddr, uint64_t size,
                                                       bool is_written, bool is_texel_buffer,
                                                       BufferId id) {
	const SpeedLog::PhaseScope lab_phase(SpeedLog::Phase::Buffers);
	EXIT_IF(!(GuestRange {vaddr, size}.Valid()));

	if (!is_written && size <= CACHING_PAGESIZE &&
	    !m_memory_tracker.IsRegionGpuModified(vaddr, size) &&
	    m_memory_tracker.IsRegionCpuModified(vaddr, size)) {
		// Within one draw window the guest has no signal to rewrite the range. A copy made in this
		// tick at most an eighth of a lap ago is nearly a lap ahead of the ring's writes, like a
		// fresh copy, even if the draw's preparation submits the tick.
		auto& copy = m_stream_copies[(vaddr * 0x9e3779b97f4a7c15ull) >> (64u - STREAM_COPY_BITS)];
		const auto tick = m_scheduler.CurrentTick();
		if (copy.vaddr == vaddr && copy.size == size && copy.window == m_draw_window &&
		    copy.tick == tick &&
		    m_stream_buffer.Position() - copy.position <= m_stream_buffer.Size() / 8) {
			return {&m_stream_buffer, copy.offset};
		}
		const auto alignment = std::max<uint64_t>(
		    m_graphics.physical_device_properties.limits.minUniformBufferOffsetAlignment, 1);
		auto [mapped, offset] = m_stream_buffer.Map(size, alignment, false);
		if (mapped != nullptr) {
			if (!LibKernel::Memory::CopySparseMemory(vaddr, mapped, size)) {
				EXIT("BufferCache: failed to read sparse guest buffer memory\n");
			}
			m_stream_buffer.Commit();
			copy = {vaddr, size, m_draw_window, tick, offset, m_stream_buffer.Position()};
			return {&m_stream_buffer, offset};
		}
	}

	if (IsBufferInvalid(id) || !m_slot_buffers[id].IsInBounds(vaddr, size)) {
		id = FindBuffer(vaddr, size);
	}
	auto& buffer = m_slot_buffers[id];
	TouchBuffer(buffer);
	(void)SynchronizeBuffer(buffer, vaddr, size, is_written, is_texel_buffer);
	if (is_written) {
		m_gpu_modified_ranges.Add(vaddr, size);
		ForgetMetadataChecks(vaddr, size);
		SupersedePublishes(vaddr, size);
		m_hot_ranges.ForEachInRange(vaddr, size, [this](uint64_t start, uint64_t end) {
			m_publish_ranges.Add(start, end - start);
		});
		UnsubmittedWrites().Add(vaddr, size);
		m_unsubmitted_tick = UINT64_MAX;
	}
	return {&buffer, buffer.Offset(vaddr)};
}

std::pair<Buffer*, uint64_t> BufferCache::ObtainBufferForImage(uint64_t vaddr, uint64_t size) {
	const auto* owner = m_page_table.Find(vaddr >> PageTable::kPageBits);
	if (owner != nullptr && *owner) {
		auto& buffer = m_slot_buffers[*owner];
		if (buffer.IsInBounds(vaddr, size)) {
			TouchBuffer(buffer);
			(void)SynchronizeBuffer(buffer, vaddr, size, false, false);
			return {&buffer, buffer.Offset(vaddr)};
		}
	}
	if (IsRegionGpuModified(vaddr, size)) {
		return ObtainBuffer(vaddr, size, false, false);
	}

	return UploadMemory(m_graphics, m_scheduler, m_staging_buffer, size, 16,
	    vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eStorageBuffer,
	    [&](uint8_t* mapped, uint64_t) {
		if (!Libs::LibKernel::Memory::TryReadSparseBacking(vaddr, mapped, size)) {
			EXIT("BufferCache: failed to read mapped guest image backing\n");
		}
	});
}

static constexpr uint64_t HTILE_BLOCK_SIZE = 0x8000;

static uint32_t HtileClearState(uint32_t word) {
	constexpr uint32_t DEPTH_STATE_MASK   = 0x00fu;
	constexpr uint32_t STENCIL_STATE_MASK = 0x300u;
	return ((word & DEPTH_STATE_MASK) == 0 ? 1u : 0u) |
	       ((word & STENCIL_STATE_MASK) == 0 ? 2u : 0u);
}

void BufferCache::FillBuffer(uint64_t vaddr, uint64_t size, uint32_t value, bool is_gds) {
	if ((vaddr & 3u) != 0 || size == 0 || (size & 3u) != 0 || size > UINT64_MAX - vaddr) {
		EXIT("BufferCache: fill range must be dword aligned\n");
	}
	if (is_gds) {
		if (vaddr > m_gds_buffer.Size() || size > m_gds_buffer.Size() - vaddr) {
			EXIT("BufferCache: GDS fill range is out of bounds\n");
		}
		m_gds_buffer.Fill(vaddr, size, value);
		return;
	}
	if (vaddr == 0) {
		EXIT("BufferCache: invalid fill memory address\n");
	}
	if (!IsRegionGpuModified(vaddr, size)) {
		(void)m_scheduler.Context().InvalidateMemory(vaddr, size);
		auto* destination = reinterpret_cast<uint32_t*>(vaddr);
		std::fill(destination, destination + size / sizeof(uint32_t), value);
		return;
	}

	m_texture_cache.InvalidateMemoryFromGPU(vaddr, size);
	auto [dst, dst_offset] = ObtainBuffer(vaddr, size, true, true);
	dst->Fill(dst_offset, size, value);
	if (vaddr % HTILE_BLOCK_SIZE == 0 && size % HTILE_BLOCK_SIZE == 0) {
		m_htile_clears[HtileClearState(value)].Add(vaddr, size);
	}
	RecordPendingWrites();
}

void BufferCache::CopyBuffer(uint64_t dst_vaddr, uint64_t src_vaddr, uint64_t size, bool dst_gds,
                             bool src_gds) {
	const bool dst_memory = !dst_gds;
	const bool src_memory = !src_gds;
	if ((dst_memory && dst_vaddr == 0) || (src_memory && src_vaddr == 0) || size == 0 ||
	    ((dst_gds || src_gds) && ((dst_vaddr | src_vaddr | size) & 3u) != 0) ||
	    size > UINT64_MAX - dst_vaddr || size > UINT64_MAX - src_vaddr || (dst_gds && src_gds) ||
	    (dst_gds && (dst_vaddr > m_gds_buffer.Size() || size > m_gds_buffer.Size() - dst_vaddr)) ||
	    (src_gds && (src_vaddr > m_gds_buffer.Size() || size > m_gds_buffer.Size() - src_vaddr))) {
		EXIT("BufferCache: invalid copy range, src=0x%016" PRIx64 " dst=0x%016" PRIx64
		     " size=0x%016" PRIx64 " src_gds=%d dst_gds=%d\n",
		     src_vaddr, dst_vaddr, size, static_cast<int>(src_gds), static_cast<int>(dst_gds));
	}
	// A copy into whole levels of a GPU-written image lands on its GPU contents, not stale guest
	// bytes, while no buffer holds the range.
	if (src_memory && dst_memory && !IsRegionRegistered(dst_vaddr, size) &&
	    m_texture_cache.CopyToImage(dst_vaddr, src_vaddr, size)) {
		return;
	}
	if (src_memory && dst_memory && !IsRegionGpuModified(dst_vaddr, size) &&
	    !IsRegionGpuModified(src_vaddr, size) && !m_texture_cache.FindImageFromRange(src_vaddr, size)) {
		std::memcpy(reinterpret_cast<void*>(dst_vaddr), reinterpret_cast<const void*>(src_vaddr),
		            size);
		return;
	}

	auto& command = m_scheduler.Current();
	if (dst_memory) {
		m_texture_cache.InvalidateMemoryFromGPU(dst_vaddr, size);
	}
	const auto src_id      = src_memory ? FindBuffer(src_vaddr, size) : BufferId {};
	const auto dst_id      = dst_memory ? FindBuffer(dst_vaddr, size) : BufferId {};
	auto [src, src_offset] = src_memory ? ObtainBuffer(src_vaddr, size, false, true, src_id)
	                                    : std::pair {&m_gds_buffer, src_vaddr};
	auto [dst, dst_offset] = dst_memory ? ObtainBuffer(dst_vaddr, size, true, true, dst_id)
	                                    : std::pair {&m_gds_buffer, dst_vaddr};
	dst->CopyFrom(command, *src, src_offset, dst_offset, size);
	RecordPendingWrites();
}

bool BufferCache::IsRegionRegistered(uint64_t vaddr, uint64_t size) {
	if (!GuestRange {vaddr, size}.Valid()) {
		EXIT("BufferCache: invalid registered-region query\n");
	}
	// Cached buffers are ordered and non-overlapping. The last buffer beginning before the query
	// end is therefore the only possible intersection.
	const auto candidate = m_buffers.lower_bound(vaddr + size);
	if (candidate == m_buffers.begin()) {
		return false;
	}
	const auto& [address, id] = *std::prev(candidate);
	return address + m_slot_buffers[id].Size() > vaddr;
}

void BufferCache::MarkColorMetadataChecked(uint64_t vaddr, uint64_t size, uint32_t keys) {
	for (uint32_t slot = 0; slot < m_checked_color_metadata.size(); slot++) {
		if ((keys & (1u << slot)) != 0) {
			m_checked_color_metadata[slot].Add(vaddr, size);
		}
	}
}

bool BufferCache::IsColorMetadataChecked(uint64_t vaddr, uint64_t size, uint32_t keys) const {
	for (uint32_t slot = 0; slot < m_checked_color_metadata.size(); slot++) {
		if ((keys & (1u << slot)) != 0 && !m_checked_color_metadata[slot].Contains(vaddr, size)) {
			return false;
		}
	}
	return true;
}

void BufferCache::ForgetMetadataChecks(uint64_t vaddr, uint64_t size) {
	for (auto& checked: m_checked_color_metadata) {
		checked.Subtract(vaddr, size);
	}
	for (auto& cleared: m_htile_clears) {
		cleared.Subtract(vaddr, size);
	}
}

std::optional<vk::ImageAspectFlags> BufferCache::KnownHtileClears(uint64_t vaddr,
                                                                  uint64_t size) const {
	for (uint32_t state = 0; state < m_htile_clears.size(); state++) {
		if (m_htile_clears[state].Contains(vaddr, size)) {
			vk::ImageAspectFlags aspects;
			if ((state & 1u) != 0) aspects |= vk::ImageAspectFlagBits::eDepth;
			if ((state & 2u) != 0) aspects |= vk::ImageAspectFlagBits::eStencil;
			return aspects;
		}
	}
	return std::nullopt;
}

void BufferCache::FillHtile(uint64_t vaddr, uint64_t size, uint32_t word) {
	auto [buffer, offset] = ObtainBuffer(vaddr, size, true);
	buffer->Fill(offset, size, word);
	m_htile_clears[HtileClearState(word)].Add(vaddr, size);
	RecordPendingWrites();
}

void BufferCache::MarkHtileRanges(uint64_t vaddr, uint64_t size) {
	m_htile_clears[HTILE_RANGES_STATE].Add(vaddr, size);
}

bool BufferCache::HoldsHtileRanges(uint64_t vaddr, uint64_t size) const {
	return m_htile_clears[HTILE_RANGES_STATE].Contains(vaddr, size);
}

bool BufferCache::IsRegionGpuModified(uint64_t vaddr, uint64_t size) {
	return m_memory_tracker.IsRegionGpuModified(vaddr, size);
}

bool BufferCache::HasGpuDirtyBytes(uint64_t vaddr, uint64_t size) {
	return m_gpu_modified_ranges.Intersects(vaddr, size);
}

bool BufferCache::HasOnlyGpuDirtyBytes(uint64_t vaddr, uint64_t size) {
	return m_gpu_modified_ranges.Contains(vaddr, size);
}

bool BufferCache::IsRegionCpuModified(uint64_t vaddr, uint64_t size) {
	return m_memory_tracker.IsRegionCpuModified(vaddr, size);
}

void BufferCache::RunGarbageCollector() {
	const auto tick = m_gc_tick++;
	if (m_graphics.CanReportMemoryUsage()) {
		m_total_used_memory = m_graphics.GetDeviceMemoryUsage();
	}
	if (m_total_used_memory < m_trigger_gc_memory) {
		return;
	}

	const bool     aggressive = m_total_used_memory >= m_critical_gc_memory;
	const uint64_t age        = std::min<uint64_t>(aggressive ? 80 : 160, tick);
	const uint64_t watch_age  = aggressive ? 40 : 80;
	const size_t   limit      = aggressive ? 64 : 32;

	if (m_bda_used) {
		size_t watch_count = 0;
		m_lru_cache.ForEachItemBelow(tick - std::min(watch_age, tick), [&](BufferId id) {
			auto& buffer = m_slot_buffers[id];
			if (buffer.bda_watch_tick) {
				return false;
			}
			buffer.bda_watch_tick = tick;
			WriteBdaEntries(buffer, 0);
			return ++watch_count == limit;
		});
		if (HasUnreportedPages()) {
			return;
		}
	}

	std::vector<BufferId> dirty_buffers;
	size_t                retire_count = 0;
	m_lru_cache.ForEachItemBelow(tick - age, [&](BufferId id) {
		auto& buffer = m_slot_buffers[id];
		m_memory_tracker.ValidateGpuDirtyOwnership(m_gpu_modified_ranges, buffer.CpuAddress(),
		                                           buffer.Size(), "garbage collection");
		const bool dirty = m_memory_tracker.IsRegionGpuModified(buffer.CpuAddress(), buffer.Size());
		if (dirty && !aggressive) {
			return false;
		}
		if (m_bda_used && (!buffer.bda_watch_tick || tick - *buffer.bda_watch_tick < watch_age)) {
			return false;
		}
		if (dirty) {
			EXIT_NOT_IMPLEMENTED(!DownloadBufferMemory<true>(buffer, buffer.CpuAddress(), buffer.Size()));
			dirty_buffers.push_back(id);
		} else {
			m_memory_tracker.MarkRegionAsCpuModified(buffer.CpuAddress(), buffer.Size());
			DeleteBuffer(id);
			Common::DebugCounters::Add(Common::DebugCounters::Counter::BufferEvictions);
		}
		return ++retire_count == limit;
	});
	if (dirty_buffers.empty()) {
		return;
	}

	// Publish all queued downloads before releasing their tracked pages and owners.
	const auto completion_tick = m_scheduler.CurrentTick();
	m_scheduler.Wait(completion_tick);
	m_scheduler.WaitPriorityOperations(completion_tick);
	for (const auto id: dirty_buffers) {
		auto& buffer = m_slot_buffers[id];
		m_memory_tracker.UnmarkRegionAsGpuModified(buffer.CpuAddress(), buffer.Size());
		m_memory_tracker.MarkRegionAsCpuModified(buffer.CpuAddress(), buffer.Size());
		Unregister(id);
		m_slot_buffers.erase(id);
	}
}

void BufferCache::ProcessFaultBuffer() {
	m_fault_manager.ProcessFaultBuffer();
}

void BufferCache::ReportFaults() {
	constexpr size_t MaxRanges = 200;

	struct Range {
		uint64_t    first = 0;
		uint64_t    pages = 0;
		uint64_t    zeros = 0;
		const char* state = nullptr;
	};
	const auto store   = LibKernel::Memory::BackingStore();
	const auto is_zero = [&](std::optional<uint64_t> offset) {
		return offset && *offset + CACHING_PAGESIZE <= store.size() &&
		       std::ranges::all_of(store.subspan(*offset, CACHING_PAGESIZE),
		                           [](uint8_t byte) { return byte == 0; });
	};
	std::vector<Range> ranges;
	uint64_t           total = 0;
	const auto         words = m_fault_manager.FaultWords();
	for (size_t index = 0; index < words.size(); ++index) {
		for (auto word = words[index]; word != 0; word &= word - 1) {
			const uint64_t page = index * 32u + static_cast<uint32_t>(std::countr_zero(word));
			if (Common::NanProbe::Report(page)) {
				continue;
			}
			const auto  address = GuestAddress(page << CACHING_PAGEBITS);
			const auto* owner   = m_page_table.Find(address >> PageTable::kPageBits);
			const auto  offset  = LibKernel::Memory::BackingOffset(address);
			const char* state   = owner != nullptr && *owner ? "a buffer has it"
			                      : !offset                  ? "zeros, the game has no memory there"
			                                                 : m_guest_memory.Describe(*offset);
			++total;
			if (!ranges.empty() && ranges.back().state == state &&
			    ranges.back().first + ranges.back().pages * CACHING_PAGESIZE == address) {
				++ranges.back().pages;
			} else {
				ranges.push_back({address, 1, 0, state});
			}
			ranges.back().zeros += is_zero(offset) ? 1u : 0u;
		}
	}
	Log::WriteToConsoleAndLog(
	    fmt::format("[INPLACE] {}\n[INPLACE] {} pages reported in {} ranges\n",
	                m_guest_memory.Summary(), total, ranges.size()));
	for (size_t index = 0; index < std::min(ranges.size(), MaxRanges); ++index) {
		Log::WriteToConsoleAndLog(fmt::format("[INPLACE] 0x{:016x} {} pages ({} only zeros in "
		                                      "the game's memory): {}\n",
		                                      ranges[index].first, ranges[index].pages,
		                                      ranges[index].zeros, ranges[index].state));
	}
}

void BufferCache::QueueBdaSync(uint64_t vaddr, uint64_t size) {
	const auto begin = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	const auto end   = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
	std::lock_guard lock(m_bda_sync_mutex);
	m_bda_sync.Add(begin, end - begin);
}

void BufferCache::SynchronizeBda(const RangeSet& mapped) {
	m_bda_used        = true;
	const auto queued = [this] {
		std::lock_guard lock(m_bda_sync_mutex);
		return std::exchange(m_bda_sync, {});
	}();
	std::vector<vk::BufferCopy> copies;
	std::vector<BufferUpload>   uploads;
	uint64_t                    total_size = 0;
	queued.ForEach([&](uint64_t begin, uint64_t end) {
		mapped.ForEachInRange(begin, end - begin, [&](uint64_t start, uint64_t finish) {
			const auto first_page = Common::AlignDown(start, CACHING_PAGESIZE);
			const auto last_page  = Common::AlignUp(finish, CACHING_PAGESIZE);
			if (m_guest_memory.Available() &&
			    !m_guest_entries.Contains(first_page, last_page - first_page)) {
				WriteGuestEntries(first_page, last_page, true);
				m_guest_entries.Add(first_page, last_page - first_page);
			}
			auto it = m_buffers.upper_bound(start);
			if (it != m_buffers.begin()) {
				--it;
			}
			for (; it != m_buffers.end() && it->first < finish; ++it) {
				auto&      buffer = m_slot_buffers[it->second];
				const auto first  = std::max(buffer.CpuAddress(), start);
				const auto last   = std::min(buffer.CpuAddress() + buffer.Size(), finish);
				if (first < last) {
					// Reads follow every range's protection; a write in between re-queues its page.
					m_memory_tracker.ForEachUploadRange(
					    first, last - first, false,
					    [&](uint64_t address, uint64_t bytes) noexcept {
						    if (uploads.empty() || uploads.back().buffer != &buffer) {
							    uploads.push_back({&buffer, 0});
						    }
						    copies.emplace_back(total_size, buffer.Offset(address), bytes);
						    uploads.back().end = copies.size();
						    total_size += bytes;
					    },
					    []() noexcept {});
				}
			}
		});
	});
	UploadCopies(uploads, copies, total_size);
}

} // namespace Libs::Graphics
