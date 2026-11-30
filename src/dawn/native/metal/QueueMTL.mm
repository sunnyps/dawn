// Copyright 2018 The Dawn & Tint Authors
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// 1. Redistributions of source code must retain the above copyright notice, this
//    list of conditions and the following disclaimer.
//
// 2. Redistributions in binary form must reproduce the above copyright notice,
//    this list of conditions and the following disclaimer in the documentation
//    and/or other materials provided with the distribution.
//
// 3. Neither the name of the copyright holder nor the names of its
//    contributors may be used to endorse or promote products derived from
//    this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
// DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
// FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
// DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
// SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
// CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
// OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

#include "src/dawn/native/metal/QueueMTL.h"

#include <Metal/Metal.h>

#include "absl/strings/str_format.h"
#include "dawn/native/MetalBackend.h"
#include "dawn/platform/DawnPlatform.h"
#include "src/dawn/common/FutureUtils.h"
#include "src/dawn/common/Math.h"
#include "src/dawn/native/Buffer.h"
#include "src/dawn/native/CallbackTaskManager.h"
#include "src/dawn/native/CommandValidation.h"
#include "src/dawn/native/Commands.h"
#include "src/dawn/native/Device.h"
#include "src/dawn/native/DynamicUploader.h"
#include "src/dawn/native/ErrorInjector.h"
#include "src/dawn/native/Instance.h"
#include "src/dawn/native/PhysicalDevice.h"
#include "src/dawn/native/metal/CommandBufferMTL.h"
#include "src/dawn/native/metal/DeviceMTL.h"
#include "src/dawn/native/metal/mtl4/CommandAllocatorPoolMTL4.h"
#include "src/dawn/native/metal/mtl4/CommandRecordingContextMTL4.h"
#include "src/dawn/native/metal/mtl4/InlineUploadBufferMTL4.h"
#include "src/dawn/native/metal/mtl4/ResidencyManagerMTL4.h"
#include "src/dawn/platform/tracing/TraceEvent.h"
#include "src/utils/assert.h"
#include "src/utils/compiler.h"
#include "src/utils/log.h"

namespace dawn::native::metal {

namespace {
class CommandsScheduledEvent : public EventManager::TrackedEvent {
  public:
    // It's important to use AllowSpontaneous for these events since we don't want to leak them if
    // the client forgets about the associated future and never calls WaitAny on it.
    CommandsScheduledEvent() : TrackedEvent(wgpu::CallbackMode::AllowSpontaneous, false) {}

  private:
    void Complete(EventCompletionType completionType) override {
        // There's nothing to do here since there are no callbacks associated with this event.
    }
};
}  // namespace

ResultOrError<Ref<Queue>> Queue::Create(Device* device, const QueueDescriptor* descriptor) {
    Ref<Queue> queue = AcquireRef(new Queue(device, descriptor));
    DAWN_TRY(queue->Initialize());
    return queue;
}

Queue::Queue(Device* device, const QueueDescriptor* descriptor) : QueueBase(device, descriptor) {}

Queue::~Queue() = default;

void Queue::DestroyImpl(DestroyReason reason) {
    // Forget all pending commands.
    mCommandContext.AcquireCommands();
#if DAWN_METAL4_ENABLED
    if (mCommandContextMTL4 != nullptr) {
        if (@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)) {
            mCommandContextMTL4->AcquirePendingSubmission();
        }
        mCommandContextMTL4.reset();
    }
    mMtl4CommandQueue = nullptr;
#endif
    UpdateCommandsScheduledEvents(kMaxExecutionSerial);
    mLastSubmittedCommands->Reset();
    mCommandQueue = nullptr;
    mSharedFence = nullptr;
    // Don't free `mMtlSharedEvent` because it can be queried after device destruction for
    // synchronization needs. However, we destroy the `mSharedFence` to release its device ref.
}

MaybeError Queue::Initialize() {
    Device* device = ToBackend(GetDevice());
    id<MTLDevice> mtlDevice = device->GetMTLDevice();

    mMtlSharedEvent.Acquire([mtlDevice newSharedEvent]);
    if (mMtlSharedEvent == nil) {
        return DAWN_UNRECOVERABLE_ERROR("Failed to create MTLSharedEvent.");
    }
    DAWN_TRY_ASSIGN(mSharedFence, GetOrCreateSharedFence());

#if DAWN_METAL4_ENABLED
    if (device->UseMetal4()) {
        if (@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)) {
            NSPRef<id<MTL4CommandQueue>> mtl4Queue =
                AcquireNSPRef([mtlDevice newMTL4CommandQueue]);
            if (mtl4Queue == nil) {
                return DAWN_UNRECOVERABLE_ERROR("Failed to allocate MTL4CommandQueue.");
            }
            if (auto* residency = device->GetResidencyManagerMTL4()) {
                [*mtl4Queue addResidencySet:residency->GetMTLResidencySet()];
            }
            mMtl4CommandQueue = mtl4Queue.Get();
            mCommandContextMTL4 = std::make_unique<CommandRecordingContextMTL4>(device, this);
            DAWN_TRY(mCommandContextMTL4->Initialize());
            return {};
        }
    }
#endif

#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
    if (@available(macOS 15.0, *)) {
        if (gpu_info::IsApple(GetDevice()->GetPhysicalDevice()->GetVendorId()) &&
            GetDevice()->IsToggleEnabled(Toggle::EnableShaderPrint)) {
            // Add a logging callback to the command queue that forwards print output to the Dawn
            // logging callback.
            NSError* error = nil;
            MTLLogStateDescriptor* logStateDesc = [MTLLogStateDescriptor new];
            logStateDesc.bufferSize = 65536;
            logStateDesc.level = MTLLogLevelInfo;
            id<MTLLogState> mtlLogState = [mtlDevice newLogStateWithDescriptor:logStateDesc
                                                                         error:&error];
            if (error != nil) {
                return DAWN_UNRECOVERABLE_ERROR(
                    "Error creating MTLLogState:%s",
                    std::string([error.localizedDescription UTF8String]));
            }
            // NOTE: If TSan errors are ever seen here, see the solution in addCompletedHandler.
            [mtlLogState addLogHandler:[deviceRef = GetWeakRef(GetDevice())](
                                           NSString* substring, NSString* category,
                                           MTLLogLevel level, NSString* message) {
                if (auto device = deviceRef.Promote()) {
                    device->EmitLog([message UTF8String]);
                }
            }];

            MTLCommandQueueDescriptor* mtlQueueDescriptor = [MTLCommandQueueDescriptor new];
            mtlQueueDescriptor.logState = mtlLogState;
            mCommandQueue.Acquire([mtlDevice newCommandQueueWithDescriptor:mtlQueueDescriptor]);
        } else {
            mCommandQueue.Acquire([mtlDevice newCommandQueue]);
        }
    } else
#endif
    {
        mCommandQueue.Acquire([mtlDevice newCommandQueue]);
    }

    if (mCommandQueue == nil) {
        return DAWN_UNRECOVERABLE_ERROR("Failed to allocate MTLCommandQueue.");
    }

    return mCommandContext.PrepareNextCommandBuffer(*mCommandQueue);
}

void Queue::UpdateCommandsScheduledEvents(ExecutionSerial scheduledSerial) {
    std::vector<Ref<EventManager::TrackedEvent>> readyEvents;
    mCommandsScheduledEvents.Use([&](auto events) {
        for (auto& event : events->IterateUpTo(scheduledSerial)) {
            readyEvents.emplace_back(std::move(event));
        }
        events->ClearUpTo(scheduledSerial);
    });
    for (auto& event : readyEvents) {
        GetDevice()->GetInstance()->GetEventManager()->SetFutureReady(event.Get());
    }
}

MaybeError Queue::WaitForIdleForDestructionImpl() {
    // Forget all pending commands.
    mCommandContext.AcquireCommands();
#if DAWN_METAL4_ENABLED
    if (mCommandContextMTL4 != nullptr) {
        if (@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)) {
            mCommandContextMTL4->AcquirePendingSubmission();
        }
    }
#endif

    DAWN_TRY(WaitForQueueSerial(GetLastSubmittedCommandSerial(),
                                std::numeric_limits<Nanoseconds>::max()));
    return {};
}

void Queue::WaitForCommandsToBeScheduled() {
    if (!IsAlive()) {
        return;
    }
    if (GetDevice()->ConsumedError(SubmitPendingCommandBuffer())) {
        return;
    }

#if DAWN_METAL4_ENABLED
    if (ToBackend(GetDevice())->UseMetal4()) {
        // Metal 4 commits directly on MTL4CommandQueue; once SubmitPendingCommandBuffer() returns,
        // work has already been committed to the queue.
        return;
    }
#endif

    // Only lock the object while we take a reference to it, otherwise we could block further
    // progress if the driver calls the scheduled handler (which also acquires the lock) before
    // finishing the waitUntilScheduled.
    NSPRef<id<MTLCommandBuffer>> lastSubmittedCommands = mLastSubmittedCommands->Get();
    [*lastSubmittedCommands waitUntilScheduled];
}

FutureID Queue::GetCommandsScheduledFuture() {
    if (!IsAlive()) {
        return kNullFutureID;
    }

    auto commandsScheduledEvent = AcquireRef(new CommandsScheduledEvent());
    bool alreadyScheduled = false;

#if DAWN_METAL4_ENABLED
    if (ToBackend(GetDevice())->UseMetal4()) {
        alreadyScheduled = true;
    } else
#endif
    {
        mCommandsScheduledEvents.Use([&](auto events) {
            // `mLastSubmittedCommands` is set to null when the scheduled handler has run in which
            // case the commands are already scheduled; otherwise enqueue the event for completion
            // later. There's no race since `mLastSubmittedCommands` is cleared first in the
            // scheduled handler and we don't enqueue our new event if that has already happened.
            if (mLastSubmittedCommands->Get() == nullptr) {
                alreadyScheduled = true;
            } else {
                events->Enqueue(commandsScheduledEvent, GetLastSubmittedCommandSerial());
            }
        });
    }

    auto* eventManager = GetDevice()->GetInstance()->GetEventManager();
    if (alreadyScheduled) {
        eventManager->SetFutureReady(commandsScheduledEvent.Get());
    }
    return eventManager->TrackEvent(std::move(commandsScheduledEvent));
}

CommandRecordingContext* Queue::GetPendingCommandContext(SubmitMode submitMode) {
    if (submitMode == SubmitMode::Normal) {
        mCommandContext.SetNeedsSubmit();
    }
    mCommandContext.MarkUsed();
    return &mCommandContext;
}

#if DAWN_METAL4_ENABLED
CommandRecordingContextMTL4* Queue::GetPendingCommandContextMTL4(SubmitMode submitMode) {
    DAWN_ASSERT(mCommandContextMTL4 != nullptr);
    if (submitMode == SubmitMode::Normal) {
        mCommandContextMTL4->SetNeedsSubmit();
    }
    mCommandContextMTL4->MarkUsed();
    return mCommandContextMTL4.get();
}

void Queue::AddResidencySetMTL4(id<MTLResidencySet> residencySet) {
    if (mMtl4CommandQueue != nil && residencySet != nil) {
        id<MTL4CommandQueue> mtl4Queue = mMtl4CommandQueue.Get();
        [mtl4Queue addResidencySet:residencySet];
    }
}

void Queue::RemoveResidencySetMTL4(id<MTLResidencySet> residencySet) {
    if (mMtl4CommandQueue != nil && residencySet != nil) {
        id<MTL4CommandQueue> mtl4Queue = mMtl4CommandQueue.Get();
        [mtl4Queue removeResidencySet:residencySet];
    }
}

MaybeError Queue::PresentDrawableMTL4(id<CAMetalDrawable> drawable) {
    DAWN_TRY(SubmitPendingCommandBuffer());
    if (@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)) {
        if (mMtl4CommandQueue != nil && drawable != nil) {
            id<MTL4CommandQueue> mtl4Queue = mMtl4CommandQueue.Get();
            [mtl4Queue signalDrawable:drawable];
            [drawable present];
        }
    }
    return {};
}
#endif

MaybeError Queue::CheckExecutionError() const {
    return mExecutionError.Use([](auto executionError) -> MaybeError {
        if (executionError->has_value()) {
            return DAWN_MAKE_UNRECOVERABLE_ERROR(executionError->value());
        }
        return {};
    });
}

void Queue::SetExecutionError(std::string error) {
    mExecutionError.Use([&](auto executionError) {
        if (!executionError->has_value()) {
            *executionError = std::move(error);
        }
    });
}

#if DAWN_METAL4_ENABLED
MaybeError Queue::SubmitPendingCommandBufferMTL4() {
    DAWN_TRY(CheckExecutionError());

    if (mCommandContextMTL4 == nullptr || !mCommandContextMTL4->NeedsSubmit()) {
        return {};
    }

    Device* device = ToBackend(GetDevice());
    id<MTL4CommandQueue> mtl4Queue = mMtl4CommandQueue.Get();
    DAWN_ASSERT(mtl4Queue != nil);

    std::vector<QueuedOpMTL4> ops = mCommandContextMTL4->AcquirePendingSubmission();

    // Ensure at least one command buffer commit exists so the MTL4CommitFeedbackHandler always
    // executes to advance Dawn's completed ExecutionSerial.
    bool hasCommitOp = false;
    for (const QueuedOpMTL4& op : ops) {
        if (std::holds_alternative<CommitCommandBufferOpMTL4>(op)) {
            hasCommitOp = true;
            break;
        }
    }
    if (!hasCommitOp) {
        CommandAllocatorPoolMTL4* pool = device->GetCommandAllocatorPoolMTL4();
        NSPRef<id<MTL4CommandAllocator>> allocator;
        NSPRef<id<MTL4CommandBuffer>> cb;
        DAWN_TRY_ASSIGN(allocator, pool->AcquireAllocator());
        DAWN_TRY_ASSIGN(cb, pool->AcquireCommandBuffer());
        [*cb beginCommandBufferWithAllocator:allocator.Get()];
        [*cb endCommandBuffer];
        ops.push_back(CommitCommandBufferOpMTL4{cb.Get(), allocator.Get()});
    }

    // Commit staged residency set additions/removals before submitting command buffers.
    if (auto* residency = device->GetResidencyManagerMTL4()) {
        residency->CommitIfDirty();
    }

    ExecutionSerial pendingSerial = GetPendingCommandSerial();
    if (auto* uploadBuffer = device->GetInlineUploadBufferMTL4()) {
        uploadBuffer->FinishSubmission(pendingSerial);
    }

    // Find the index of the final CommitCommandBufferOpMTL4 so its feedback handler advances
    // Dawn's completed serial.
    size_t lastCommitOpIndex = 0;
    for (size_t i = 0; i < ops.size(); ++i) {
        if (std::holds_alternative<CommitCommandBufferOpMTL4>(ops[i])) {
            lastCommitOpIndex = i;
        }
    }

    TRACE_EVENT_BEGIN(DAWN_TRACE_CATEGORY("gpu_work"), "DeviceMTL4::SubmitPendingCommandBuffer",
                      perfetto::NamedTrack("DeviceMTL::CommandBuffer", uint64_t{pendingSerial}));

    CommandAllocatorPoolMTL4* pool = device->GetCommandAllocatorPoolMTL4();
    for (size_t i = 0; i < ops.size();) {
        if (std::holds_alternative<WaitSharedEventOpMTL4>(ops[i])) {
            const auto& waitOp = std::get<WaitSharedEventOpMTL4>(ops[i]);
            [mtl4Queue waitForEvent:static_cast<id<MTLSharedEvent>>(waitOp.event.Get())
                              value:waitOp.value];
            ++i;
            continue;
        }
        if (std::holds_alternative<WaitDrawableOpMTL4>(ops[i])) {
            const auto& waitOp = std::get<WaitDrawableOpMTL4>(ops[i]);
            [mtl4Queue waitForDrawable:waitOp.drawable.Get()];
            ++i;
            continue;
        }

        // Batch consecutive CommitCommandBufferOpMTL4 operations into one commit:count:options:.
        std::vector<id<MTL4CommandBuffer>> rawCommandBuffers;
        std::vector<CommitCommandBufferOpMTL4> batchEntries;
        bool isFinalBatch = false;
        while (i < ops.size() && std::holds_alternative<CommitCommandBufferOpMTL4>(ops[i])) {
            if (i == lastCommitOpIndex) {
                isFinalBatch = true;
            }
            auto entry = std::move(std::get<CommitCommandBufferOpMTL4>(ops[i]));
            rawCommandBuffers.push_back(
                static_cast<id<MTL4CommandBuffer>>(entry.commandBuffer.Get()));
            batchEntries.push_back(std::move(entry));
            ++i;
        }

        @autoreleasepool {
            NSRef<MTL4CommitOptions> commitOptions =
                AcquireNSRef([[MTL4CommitOptions alloc] init]);
            [(*commitOptions)
                addFeedbackHandler:[queue = Ref<Queue>(this), pendingSerial,
                                    isFinalBatch](id<MTL4CommitFeedback> feedback) {
                    DeviceBase* dev = queue->GetDevice();
                    if (isFinalBatch) {
                        TRACE_EVENT_END(DAWN_TRACE_CATEGORY("gpu_work"),
                                        perfetto::NamedTrack("DeviceMTL::CommandBuffer",
                                                             uint64_t{pendingSerial}));
                        auto deviceState = dev->GetState();
                        DAWN_CHECK(deviceState == DeviceBase::State::Alive ||
                                   deviceState == DeviceBase::State::Disconnecting);
                    }

                    NSError* error = feedback.error;
                    if (error != nil) [[unlikely]] {
                        std::string executionError =
                            absl::StrFormat("Metal 4 commit failed: %s (domain=%s, code=%ld)",
                                            [[error localizedDescription] UTF8String],
                                            [[error domain] UTF8String], error.code);
                        queue->SetExecutionError(std::move(executionError));
                        dev->SetDisconnectingIfAlive();
                    }

                    if (isFinalBatch) {
                        queue->UpdateCompletedSerialTo(QueuePriority::Lowest, pendingSerial);
                    }
                }];

            [mtl4Queue commit:rawCommandBuffers.data()
                        count:rawCommandBuffers.size()
                      options:commitOptions.Get()];
        }

        for (auto& entry : batchEntries) {
            pool->ReleaseAfterSerial(
                NSPRef<id<MTL4CommandAllocator>>(
                    static_cast<id<MTL4CommandAllocator>>(entry.allocator.Get())),
                NSPRef<id<MTL4CommandBuffer>>(
                    static_cast<id<MTL4CommandBuffer>>(entry.commandBuffer.Get())),
                pendingSerial);
        }
    }

    DAWN_ASSERT(mSharedFence);
    [mtl4Queue signalEvent:mSharedFence->GetMTLSharedEvent()
                     value:static_cast<uint64_t>(pendingSerial)];

    IncrementLastSubmittedCommandSerial();
    UpdateCommandsScheduledEvents(pendingSerial);
    return {};
}
#endif

MaybeError Queue::SubmitPendingCommandBuffer() {
#if DAWN_METAL4_ENABLED
    if (ToBackend(GetDevice())->UseMetal4()) {
        if (@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)) {
            return SubmitPendingCommandBufferMTL4();
        }
    }
#endif

    // Ensure that if there's been an error, we never try to submit anything. This is also where
    // we propagate the device loss and error message from a Metal command buffer execution error
    // (for example when this is called by Tick(), which happens even if nothing is pending).
    DAWN_TRY(CheckExecutionError());

    if (!mCommandContext.NeedsSubmit()) {
        return {};
    }

    // Acquire the pending command buffer, which is retained. It must be released later.
    NSPRef<id<MTLCommandBuffer>> pendingCommands = mCommandContext.AcquireCommands();

    // Replace mLastSubmittedCommands with the mutex held so we avoid races between the
    // scheduled handler and this code.
    mLastSubmittedCommands.Use(
        [&](auto lastSubmittedCommands) { *lastSubmittedCommands = pendingCommands; });

    // Update the completed serial once the completed handler is fired. Make a local copy of the
    // pending command serial so it is captured by value.
    ExecutionSerial pendingSerial = GetPendingCommandSerial();

    // These callbacks run on a thread internal to the Metal driver, so they must be thread-safe.
    //
    // - Hold a strong-ref to the queue in the callbacks. While technically it is already guaranteed
    //   that the queue won't be freed until it's finished executing, that's somewhat fragile and
    //   it's safer to just be explicit about it. We assume the callbacks will get called eventually
    //   and thus not leak.
    auto ScheduledHandler = [queue = Ref<Queue>(this),
                             pendingSerial](id<MTLCommandBuffer> commandBuffer) {
        DAWN_TSAN_ACQUIRE(commandBuffer);  // See DAWN_TSAN_RELEASE below.

        queue->mLastSubmittedCommands.Use([&](auto lastSubmittedCommands) {
            if (*lastSubmittedCommands == commandBuffer) {
                *lastSubmittedCommands = nullptr;
            }
        });
        queue->UpdateCommandsScheduledEvents(pendingSerial);  // Thread-safe.
    };
    auto CompletedHandler = [queue = Ref<Queue>(this),
                             pendingSerial](id<MTLCommandBuffer> commandBuffer) {
        DAWN_TSAN_ACQUIRE(commandBuffer);  // See DAWN_TSAN_RELEASE below.

        TRACE_EVENT_END(DAWN_TRACE_CATEGORY("gpu_work"),
                        perfetto::NamedTrack("DeviceMTL::CommandBuffer", uint64_t{pendingSerial}));

        DeviceBase* device = queue->GetDevice();  // Thread-safe (immutable data).

        {
            // Make sure we didn't disconnect the device before it finished executing.
            // This is just a safety check to make sure we didn't mess up the state of the device
            // somehow while it was still executing. It doesn't need to be in the same critical
            // section with the SetDisconnectingIfAlive and UpdateCompletedSerialTo.
            auto deviceState = device->GetState();  // Thread-safe.
            DAWN_CHECK(deviceState == DeviceBase::State::Alive ||
                       deviceState == DeviceBase::State::Disconnecting);
        }

        std::string executionError;
        MTLCommandBufferStatus status =
            INJECT_ERROR_OR_RUN(commandBuffer.status, MTLCommandBufferStatusError);
        if (status == MTLCommandBufferStatusError) [[unlikely]] {
            NSError* error = commandBuffer.error;
            executionError =
                error ? absl::StrFormat("Metal command buffer failed: %s (domain=%s, code=%ld)",
                                        [[error localizedDescription] UTF8String],
                                        [[error domain] UTF8String], error.code)
                      : "Metal command buffer failed (with unspecified error)";
        } else {
            for (id<MTLFunctionLog> log in commandBuffer.logs) [[unlikely]] {
                if (log.type != MTLFunctionLogTypeValidation) {
                    // "Validation" is currently the only log type. Guard against Metal adding
                    // something like "Warning" that we wouldn't want to lose the device over.
                    DAWN_ASSERT(false);
                    continue;
                }

                // This seems to show the same text as MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1.
                executionError =
                    absl::StrFormat("Metal command buffer had validation log: (((\n%s\n)))",
                                    [[log description] UTF8String]);
                // One log message is enough (they're typically really verbose).
                break;
            }
        }

        if (!executionError.empty()) [[unlikely]] {
            queue->SetExecutionError(executionError);  // Thread-safe.

            // Since we're not holding any lock here, we need to set the device as lost immediately
            // *before* updating the serial (as well as before any subsequent command buffers update
            // the serial). Otherwise, Dawn may assume that since the serial was advanced, the
            // command buffer actually completed doing its work.
            device->SetDisconnectingIfAlive();  // Thread-safe.
        }

        queue->UpdateCompletedSerialTo(QueuePriority::Lowest, pendingSerial);  // Thread-safe.
    };

    [*pendingCommands addScheduledHandler:std::move(ScheduledHandler)];
    [*pendingCommands addCompletedHandler:std::move(CompletedHandler)];

    // TSan has trouble tracking these callbacks, probably because they pass through uninstrumented
    // driver code. To prove to TSan that the callback object is initialized before it's executed,
    // insert a __tsan_release() here (after initialization of the driver's copies of the handlers)
    // to pair with the __tsan_acquire() in the callbacks (which happens before the callback code
    // attempts to access any of the captured data).
    //
    // For the synchronization address, we use the command buffer itself since the driver takes care
    // of that one for us, and it happens to have the correct scope/lifetime for this annotation. If
    // this weren't the case, we would need to find some other address to sync on, itself captured
    // as a raw pointer in the callback (because for some reason if the callback is not trivially
    // copyable then the lambda object itself internally points these at an allocation that isn't
    // synchronized).
    //
    // This issue has been specifically observed in Skia TSan builds, but not in dawn_end2end_tests
    // (perhaps because Skia has a different API usage pattern?).
    DAWN_TSAN_RELEASE(pendingCommands.Get());

    TRACE_EVENT_BEGIN(DAWN_TRACE_CATEGORY("gpu_work"), "DeviceMTL::SubmitPendingCommandBuffer",
                      perfetto::NamedTrack("DeviceMTL::CommandBuffer", uint64_t{pendingSerial}));

    DAWN_ASSERT(mSharedFence);
    [*pendingCommands encodeSignalEvent:mSharedFence->GetMTLSharedEvent()
                                  value:static_cast<uint64_t>(pendingSerial)];

    [*pendingCommands commit];
    IncrementLastSubmittedCommandSerial();

    return mCommandContext.PrepareNextCommandBuffer(*mCommandQueue);
}

id<MTLSharedEvent> Queue::GetMTLSharedEvent() const {
    return mMtlSharedEvent.Get();
}

ResultOrUnknownError<Ref<SharedFence>> Queue::GetOrCreateSharedFence() {
    if (mSharedFence) {
        return mSharedFence;
    }
    SharedFenceMTLSharedEventDescriptor desc;
    desc.sharedEvent = mMtlSharedEvent.Get();
    return SharedFence::Create(ToBackend(GetDevice()), "Internal MTLSharedEvent", &desc);
}

MaybeError Queue::SubmitImpl(Span<CommandBufferBase* const> commands) {
    @autoreleasepool {
#if DAWN_METAL4_ENABLED
        if (ToBackend(GetDevice())->UseMetal4()) {
            if (@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)) {
                CommandRecordingContextMTL4* commandContext = GetPendingCommandContextMTL4();
                {
                    TRACE_EVENT(DAWN_TRACE_CATEGORY("recording"),
                                "CommandBufferMTL4::RecordCommands");
                    for (CommandBufferBase* commandBuffer : commands) {
                        DAWN_TRY(ToBackend(commandBuffer)->RecordCommandsMTL4(commandContext));
                    }
                }
                return SubmitPendingCommandBufferMTL4();
            }
        }
#endif

        CommandRecordingContext* commandContext = GetPendingCommandContext();

        {
            TRACE_EVENT(DAWN_TRACE_CATEGORY("recording"), "CommandBufferMTL::RecordCommands");
            for (CommandBufferBase* commandBuffer : commands) {
                DAWN_TRY(ToBackend(commandBuffer)->RecordCommands(commandContext));
            }
        }

        DAWN_TRY(SubmitPendingCommandBuffer());

        return {};
    }
}

bool Queue::HasPendingCommands() const {
#if DAWN_METAL4_ENABLED
    if (mCommandContextMTL4 != nullptr) {
        return mCommandContextMTL4->NeedsSubmit();
    }
#endif
    return mCommandContext.NeedsSubmit();
}

MaybeError Queue::SubmitPendingCommandsImpl() {
    return SubmitPendingCommandBuffer();
}

ResultOrError<ExecutionSerial> Queue::CheckAndUpdateCompletedSerials() {
    // Metal serials are updated via a thread owned by Metal so we don't actually need to do
    // anything, just return the latest completed serial.
    return GetCompletedCommandSerial();
}

void Queue::ForceEventualFlushOfCommands() {
#if DAWN_METAL4_ENABLED
    if (mCommandContextMTL4 != nullptr) {
        if (mCommandContextMTL4->WasUsed()) {
            mCommandContextMTL4->SetNeedsSubmit();
        }
        return;
    }
#endif
    if (mCommandContext.WasUsed()) {
        mCommandContext.SetNeedsSubmit();
    }
}

}  // namespace dawn::native::metal
