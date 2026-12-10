#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_GRAPHICSRUN_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_GRAPHICSRUN_H_

#include "common/abi.h"
#include "common/common.h"
#include "common/threads.h"
#include "common/uniqueFunction.h"
#include "graphics/guest_gpu/command_processor/commandProcessor.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <semaphore>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace Libs::Graphics {

extern thread_local std::array<uint64_t, 7> g_lab_draw_us;

class RenderContext;

class GuestGpu final {
public:
	explicit GuestGpu(RenderContext& renderer);
	~GuestGpu();
	KYTY_CLASS_NO_COPY(GuestGpu);

	void               Shutdown();
	[[nodiscard]] bool IsStopping();
	void               SendCommand(Common::UniqueFunction<void>&& command);
	void               SendCommandSync(Common::UniqueFunction<void>&& command);

	// Submitted command memory is borrowed and must remain valid until GPU execution completes.
	void Submit(std::span<const uint32_t> commands);
	void SubmitCompute(uint32_t queue, std::span<const uint32_t> commands);
	void SubmitFlipPreparation(uint64_t request_id);
	// Insert an ordered graphics drain; only a previous suspend point can block the caller.
	void SuspendPoint();
	// Wait for guest command processing, including all compute queues (not native GPU completion).
	void              WaitForIdle();
	[[nodiscard]] int GetFrameNum() const;

	[[nodiscard]] static bool IsGpuThread() noexcept;

private:
	static constexpr uint32_t ComputePipeCount     = 7;
	static constexpr uint32_t QueuesPerComputePipe = 8;
	static constexpr uint32_t ComputeQueueCount    = ComputePipeCount * QueuesPerComputePipe;
	static constexpr uint32_t ComputeQueueBase     = 0x20;
	static constexpr uint32_t QueueCount           = 1 + ComputeQueueCount;

	enum class SubmissionType { Commands, FlipPreparation, SuspendPoint };

	struct Submission {
		SubmissionType            type     = SubmissionType::Commands;
		uint32_t                  queue_id = 0;
		std::span<const uint32_t> commands;
		Pm4Execution              execution;
		bool                      blocked         = false;
		uint64_t                  flip_request_id = 0;
		std::vector<uint32_t>     lab_copy;
		bool                      lab_checked   = false;
		bool                      lab_reported  = false;
		uint64_t                  lab_submit_us = 0;
		std::vector<uint64_t>     lab_op_us;
		std::vector<uint32_t>     lab_op_count;
		uint64_t                  lab_start_us = 0;
		uint64_t                  lab_flush_us = 0;
		std::vector<uint64_t>     lab_counters;
		std::array<uint64_t, 7>   lab_draw_start {};
	};

	void              Enqueue(Submission submission);
	void              ProcessCommands();
	bool              Process(Submission& submission);
	static void       ThreadRun(void* data);
	CommandProcessor& GetProcessor(uint32_t queue_id);

	RenderContext&                                 m_renderer;
	Common::Mutex                                  m_queue_mutex;
	std::mutex                                     m_shutdown_mutex;
	Common::CondVar                                m_work_available;
	Common::CondVar                                m_idle;
	std::array<std::deque<Submission>, QueueCount> m_queues;
	std::deque<Common::UniqueFunction<void>>       m_commands;
	std::atomic_uint32_t                           m_pending_commands {0};
	uint32_t                                       m_next_queue        = 0;
	uint32_t                                       m_submission_count  = 0;
	bool                                           m_processing        = false;
	bool                                           m_accepting         = true;
	bool                                           m_stopping          = false;
	bool                                           m_shutdown_complete = false;
	std::binary_semaphore                          m_suspend_point_ready {1};

	std::unique_ptr<CommandProcessor>                                m_gfx_cp;
	std::array<std::unique_ptr<CommandProcessor>, ComputeQueueCount> m_compute_cp;

	std::atomic_int m_done_num = 0;
	std::jthread    m_thread;

	friend class CommandProcessor;
};

void LabGuestWrite(uint64_t vaddr, uint64_t size, const char* who);
void LabPartialUpload(uint64_t address, uint32_t format, uint32_t tile, uint32_t first_layer, uint32_t layers);
void LabTextureUpload(uint64_t address, uint64_t bytes, uint32_t reasons, uint32_t format, uint32_t width,
                      uint32_t height, uint32_t levels, uint32_t layers, uint32_t binding, bool target,
                      uint32_t tile);
void        LabR13Track(uint64_t address, uint64_t size);
uint64_t    LabR13Tracked(uint64_t address, uint64_t size);
bool        LabR13Allow(uint32_t kind, uint64_t key, uint32_t cap);
void        LabR13Line(const std::string& text);
std::string LabR13RecentWrites(uint64_t address, uint64_t size);
void        LabR13BackingWrite(uint64_t vaddr, uint64_t size);
void        LabR13DumpWrites();

class LabFaultScope final {
public:
	LabFaultScope(uint64_t vaddr, bool write);
	~LabFaultScope();
	LabFaultScope(const LabFaultScope&)            = delete;
	LabFaultScope& operator=(const LabFaultScope&) = delete;

private:
	uint64_t m_vaddr    = 0;
	uint64_t m_begin_us = 0;
	bool     m_write    = false;
	bool     m_hit      = false;
};
} // namespace Libs::Graphics

#endif /* EMULATOR_INCLUDE_EMULATOR_GRAPHICS_GRAPHICSRUN_H_ */
