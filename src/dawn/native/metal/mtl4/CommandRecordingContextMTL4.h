// Copyright 2026 The Dawn & Tint Authors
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
//    contributors may be used to endorse or promote products derived from the
//    software without specific prior written permission.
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

#ifndef SRC_DAWN_NATIVE_METAL_MTL4_COMMANDRECORDINGCONTEXTMTL4_H_
#define SRC_DAWN_NATIVE_METAL_MTL4_COMMANDRECORDINGCONTEXTMTL4_H_

#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>

#include <cstdint>
#include <variant>
#include <vector>

#include "partition_alloc/pointers/raw_ptr.h"
#include "src/dawn/common/NSRef.h"
#include "src/dawn/native/Error.h"
#include "src/dawn/native/metal/mtl4/Metal4Availability.h"
#include "src/utils/non_movable.h"

namespace dawn::native::metal {

class Device;
class Queue;

#if DAWN_METAL4_ENABLED

// Ordered queue-level operations accumulated during a Metal 4 recording batch.
// Because MTL4CommandBuffer cannot encode event/drawable waits inline (those live on
// MTL4CommandQueue), waits split command buffers into ordered steps executed on submit.
struct CommitCommandBufferOpMTL4 {
    NSPRef<id> commandBuffer;
    NSPRef<id> allocator;
};

struct WaitSharedEventOpMTL4 {
    NSPRef<id> event;
    uint64_t value = 0;
};

struct WaitDrawableOpMTL4 {
    NSPRef<id<CAMetalDrawable>> drawable;
};

using QueuedOpMTL4 =
    std::variant<CommitCommandBufferOpMTL4, WaitSharedEventOpMTL4, WaitDrawableOpMTL4>;

// Wraps Metal 4 command buffer recording, unified compute/blit encoding, render pass encoding,
// reusable per-stage MTL4ArgumentTables, and monotonic encoder IDs for BarrierTrackerMTL4.
class CommandRecordingContextMTL4 : NonMovable {
  public:
    CommandRecordingContextMTL4(Device* device, Queue* queue);
    ~CommandRecordingContextMTL4();

    // Allocates reusable stage MTL4ArgumentTables (31 buffer slots each, 0 texture/sampler slots
    // because Metal 4 requires Toggle::MetalUseArgumentBuffers).
    DAWN_METAL4_API_AVAILABLE MaybeError Initialize();

    Device* GetDevice() const { return mDevice; }
    Queue* GetQueue() const { return mQueue; }

    void SetNeedsSubmit();
    bool NeedsSubmit() const;
    void MarkUsed();
    bool WasUsed() const;

    // Ensures an active MTL4CommandBuffer (backed by a pooled MTL4CommandAllocator) is open.
    DAWN_METAL4_API_AVAILABLE MaybeError EnsureActiveCommandBuffer();
    DAWN_METAL4_API_AVAILABLE id<MTL4CommandBuffer> GetActiveCommandBuffer() const;

    // Ends any active encoder and returns all queued operations (wait events, wait drawables,
    // finalized command buffers) for submission on MTL4CommandQueue.
    DAWN_METAL4_API_AVAILABLE std::vector<QueuedOpMTL4> AcquirePendingSubmission();

    // Unified compute + blit encoder. Calling EnsureCompute() keeps an open compute encoder alive
    // across adjacent copy/clear/dispatch operations, reducing encoder switches and allowing
    // intra-encoder barriers.
    DAWN_METAL4_API_AVAILABLE ResultOrError<id<MTL4ComputeCommandEncoder>> EnsureCompute();
    DAWN_METAL4_API_AVAILABLE void EndCompute();

    // Render pass encoder. Automatically ends any open compute encoder first.
    DAWN_METAL4_API_AVAILABLE ResultOrError<id<MTL4RenderCommandEncoder>> BeginRender(
        MTL4RenderPassDescriptor* descriptor);
    DAWN_METAL4_API_AVAILABLE void EndRender();

    // Ends whichever encoder (compute or render) is currently active.
    DAWN_METAL4_API_AVAILABLE void EndActiveEncoder();

    // Monotonic encoder ID for the currently active encoder (>= 1).
    uint64_t GetCurrentEncoderId() const { return mCurrentEncoderId; }
    // Reserves a fresh monotonic encoder ID for non-encoder GPU writes (e.g., resolveCounterHeap).
    uint64_t ReserveEncoderId() { return mNextEncoderId++; }

    // Reusable per-stage argument tables (bound automatically when an encoder begins).
    DAWN_METAL4_API_AVAILABLE id<MTL4ArgumentTable> GetVertexArgumentTable() const {
        return mVertexArgTable.Get();
    }
    DAWN_METAL4_API_AVAILABLE id<MTL4ArgumentTable> GetFragmentArgumentTable() const {
        return mFragmentArgTable.Get();
    }
    DAWN_METAL4_API_AVAILABLE id<MTL4ArgumentTable> GetComputeArgumentTable() const {
        return mComputeArgTable.Get();
    }

    // Command-buffer-level timestamp write and counter heap resolution.
    DAWN_METAL4_API_AVAILABLE MaybeError WriteTimestamp(id<MTL4CounterHeap> heap, NSUInteger index);
    DAWN_METAL4_API_AVAILABLE MaybeError ResolveCounterHeap(id<MTL4CounterHeap> heap,
                                                            NSRange range,
                                                            MTL4BufferRange destinationRange);

    // Queue-level synchronization helpers. Any already-encoded commands are closed and queued
    // before the wait operation so subsequent commands execute strictly after the wait.
    DAWN_METAL4_API_AVAILABLE void WaitForSharedEvent(id<MTLSharedEvent> sharedEvent,
                                                      uint64_t signaledValue);
    DAWN_METAL4_API_AVAILABLE void WaitForDrawable(id<CAMetalDrawable> drawable);

    // Command-buffer debug groups.
    DAWN_METAL4_API_AVAILABLE MaybeError PushDebugGroup(NSString* label);
    DAWN_METAL4_API_AVAILABLE void PopDebugGroup();

  private:
    DAWN_METAL4_API_AVAILABLE ResultOrError<NSPRef<id<MTL4ArgumentTable>>> CreateStageArgumentTable(
        NSString* label);
    DAWN_METAL4_API_AVAILABLE void FinalizeActiveCommandBufferIfNeeded();

    raw_ptr<Device> mDevice = nullptr;
    raw_ptr<Queue> mQueue = nullptr;

    NSPRef<id> mActiveCommandBuffer;
    NSPRef<id> mActiveAllocator;
    bool mActiveCommandBufferHasCommands = false;

    std::vector<QueuedOpMTL4> mPendingOps;

    NSPRef<id> mCompute;
    NSPRef<id> mRender;

    NSPRef<id> mVertexArgTable;
    NSPRef<id> mFragmentArgTable;
    NSPRef<id> mComputeArgTable;

    // Reusable queue-scoped fences synchronizing encoders with command-buffer-level
    // resolveCounterHeap operations.
    NSPRef<id<MTLFence>> mEncoderSyncFence;
    NSPRef<id<MTLFence>> mResolveDoneFence;
    bool mHasPendingEncoderSyncFence = false;
    bool mHasPendingResolveFence = false;

    uint64_t mNextEncoderId = 1;
    uint64_t mCurrentEncoderId = 0;

    bool mInEncoder = false;
    bool mNeedsSubmit = false;
    bool mUsed = false;
};

#endif  // DAWN_METAL4_ENABLED

}  // namespace dawn::native::metal

#endif  // SRC_DAWN_NATIVE_METAL_MTL4_COMMANDRECORDINGCONTEXTMTL4_H_
