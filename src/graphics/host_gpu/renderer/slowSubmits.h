#ifndef KYTY_GRAPHICS_HOST_GPU_RENDERER_SLOW_SUBMITS_H_
#define KYTY_GRAPHICS_HOST_GPU_RENDERER_SLOW_SUBMITS_H_

#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/masterSemaphore.h"
#include "libs/hangReport.h"
#include "libs/slowReport.h"

#include <array>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <stop_token>
#include <thread>

namespace Libs::Graphics {

class SlowSubmits {
public:
	SlowSubmits(GraphicContext& graphics, MasterSemaphore& master)
	    : m_graphics(graphics), m_master(master) {}

	~SlowSubmits() { Stop(); }

	void Begin(vk::CommandBuffer command, uint64_t tick) {
		if (m_pool == nullptr) {
			vk::QueryPoolCreateInfo create_info {};
			create_info.queryType  = vk::QueryType::eTimestamp;
			create_info.queryCount = SLOTS * 2;
			if (m_graphics.device.createQueryPool(&create_info, nullptr, &m_pool) !=
			    vk::Result::eSuccess) {
				m_pool = nullptr;
				return;
			}
			m_thread = std::jthread([this](std::stop_token stop) { Run(stop); });
		}
		const auto first = First(tick);
		command.resetQueryPool(m_pool, first, 2);
		command.writeTimestamp(vk::PipelineStageFlagBits::eTopOfPipe, m_pool, first);
		m_begun = tick;
	}

	void End(vk::CommandBuffer command) {
		if (m_pool != nullptr) {
			command.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, m_pool,
			                       First(m_begun) + 1);
		}
	}

	void Submitted(uint64_t tick) {
		if (m_pool == nullptr) {
			return;
		}
		const auto index  = SlowReport::g_submit_count.load(std::memory_order_relaxed);
		auto&      submit = SlowReport::g_submits[index % SlowReport::SUBMITS];
		submit.done_us.store(0, std::memory_order_relaxed);
		submit.tick.store(tick, std::memory_order_relaxed);
		submit.submitted_us.store(HangReport::CallTimeUs(), std::memory_order_relaxed);
		SlowReport::g_submit_count.store(index + 1, std::memory_order_release);
		{
			std::lock_guard lock(m_mutex);
			m_pending.push_back({tick, index, First(m_begun)});
		}
		m_available.notify_one();
	}

	void Stop() {
		if (m_thread.joinable()) {
			m_thread.request_stop();
			m_thread.join();
		}
		if (m_pool != nullptr) {
			m_graphics.device.destroyQueryPool(m_pool, nullptr);
			m_pool = nullptr;
		}
	}

private:
	struct Pending {
		uint64_t tick  = 0;
		uint64_t index = 0;
		uint32_t first = 0;
	};

	static constexpr uint32_t SLOTS = 1024;

	static uint32_t First(uint64_t tick) { return static_cast<uint32_t>(tick % SLOTS) * 2; }

	void Run(std::stop_token stop) {
		const auto period =
		    static_cast<double>(m_graphics.physical_device_properties.limits.timestampPeriod);
		while (true) {
			Pending pending;
			{
				std::unique_lock lock(m_mutex);
				if (!m_available.wait(lock, stop, [this] { return !m_pending.empty(); })) {
					return;
				}
				pending = m_pending.front();
				m_pending.pop_front();
			}
			const auto            semaphore = m_master.Handle();
			vk::SemaphoreWaitInfo wait_info {};
			wait_info.semaphoreCount = 1;
			wait_info.pSemaphores    = &semaphore;
			wait_info.pValues        = &pending.tick;
			if (m_graphics.device.waitSemaphores(&wait_info, UINT64_MAX) != vk::Result::eSuccess) {
				return;
			}
			const auto              done = HangReport::CallTimeUs();
			std::array<uint64_t, 2> times {};
			const auto              result = m_graphics.device.getQueryPoolResults(
			    m_pool, pending.first, 2, sizeof(times), times.data(), sizeof(uint64_t),
			    vk::QueryResultFlagBits::e64);
			auto& submit = SlowReport::g_submits[pending.index % SlowReport::SUBMITS];
			submit.gpu_ns.store(
			    result == vk::Result::eSuccess && times[1] >= times[0]
			        ? static_cast<uint64_t>(static_cast<double>(times[1] - times[0]) * period)
			        : 0,
			    std::memory_order_relaxed);
			submit.done_us.store(done, std::memory_order_release);
		}
	}

	GraphicContext&             m_graphics;
	MasterSemaphore&            m_master;
	vk::QueryPool               m_pool  = nullptr;
	uint64_t                    m_begun = 0;
	std::mutex                  m_mutex;
	std::condition_variable_any m_available;
	std::deque<Pending>         m_pending;
	std::jthread                m_thread;
};

} // namespace Libs::Graphics

#endif // KYTY_GRAPHICS_HOST_GPU_RENDERER_SLOW_SUBMITS_H_
