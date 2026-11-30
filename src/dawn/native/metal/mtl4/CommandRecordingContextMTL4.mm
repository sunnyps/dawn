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

#include "src/dawn/native/metal/mtl4/CommandRecordingContextMTL4.h"

#if DAWN_METAL4_ENABLED

#include <string>
#include <utility>

#include "src/dawn/common/Assert.h"
#include "src/dawn/native/metal/DeviceMTL.h"
#include "src/dawn/native/metal/PipelineLayoutMTL.h"
#include "src/dawn/native/metal/QueueMTL.h"
#include "src/dawn/native/metal/mtl4/CommandAllocatorPoolMTL4.h"

namespace dawn::native::metal {

CommandRecordingContextMTL4::CommandRecordingContextMTL4(Device* device, Queue* queue)
    : mDevice(device), mQueue(queue) {}

CommandRecordingContextMTL4::~CommandRecordingContextMTL4() {
    if (@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)) {
        EndActiveEncoder();
        if (mActiveCommandBuffer != nil) {
            id<MTL4CommandBuffer> cb = mActiveCommandBuffer.Get();
            [cb endCommandBuffer];
            if (auto* pool = mDevice->GetCommandAllocatorPoolMTL4()) {
                pool->RecycleUnused(
                    NSPRef<id<MTL4CommandAllocator>>(
                        static_cast<id<MTL4CommandAllocator>>(mActiveAllocator.Get())),
                    NSPRef<id<MTL4CommandBuffer>>(cb));
            }
            mActiveAllocator = nullptr;
            mActiveCommandBuffer = nullptr;
        }
    }
    mPendingOps.clear();
}

ResultOrError<NSPRef<id<MTL4ArgumentTable>>> CommandRecordingContextMTL4::CreateStageArgumentTable(
    NSString* label) {
    @autoreleasepool {
        NSRef<MTL4ArgumentTableDescriptor> desc =
            AcquireNSRef([[MTL4ArgumentTableDescriptor alloc] init]);
        (*desc).maxBufferBindCount = sizeof(detail::BufferSlots);
        (*desc).maxTextureBindCount = 0;
        (*desc).maxSamplerStateBindCount = 0;
        (*desc).label = label;

        NSError* error = nil;
        NSPRef<id<MTL4ArgumentTable>> table =
            AcquireNSPRef([mDevice->GetMTLDevice() newArgumentTableWithDescriptor:desc.Get()
                                                                            error:&error]);
        if (table == nil || error != nil) {
            return DAWN_UNRECOVERABLE_ERROR(
                "Failed to create MTL4ArgumentTable: %s",
                error != nil ? std::string([error.localizedDescription UTF8String])
                             : "unknown error");
        }
        return table;
    }
}

MaybeError CommandRecordingContextMTL4::Initialize() {
    NSPRef<id<MTL4ArgumentTable>> vertexTable;
    NSPRef<id<MTL4ArgumentTable>> fragmentTable;
    NSPRef<id<MTL4ArgumentTable>> computeTable;
    DAWN_TRY_ASSIGN(vertexTable, CreateStageArgumentTable(@"Dawn_MTL4VertexArgTable"));
    DAWN_TRY_ASSIGN(fragmentTable, CreateStageArgumentTable(@"Dawn_MTL4FragmentArgTable"));
    DAWN_TRY_ASSIGN(computeTable, CreateStageArgumentTable(@"Dawn_MTL4ComputeArgTable"));
    mVertexArgTable = vertexTable.Get();
    mFragmentArgTable = fragmentTable.Get();
    mComputeArgTable = computeTable.Get();

    mEncoderSyncFence = AcquireNSPRef([mDevice->GetMTLDevice() newFence]);
    mResolveDoneFence = AcquireNSPRef([mDevice->GetMTLDevice() newFence]);
    if (mEncoderSyncFence == nil || mResolveDoneFence == nil) {
        return DAWN_UNRECOVERABLE_ERROR("Failed to allocate MTLFence for Metal 4 context.");
    }
    return {};
}

void CommandRecordingContextMTL4::SetNeedsSubmit() {
    mNeedsSubmit = true;
}

bool CommandRecordingContextMTL4::NeedsSubmit() const {
    return mNeedsSubmit;
}

void CommandRecordingContextMTL4::MarkUsed() {
    mUsed = true;
}

bool CommandRecordingContextMTL4::WasUsed() const {
    return mUsed;
}

id<MTL4CommandBuffer> CommandRecordingContextMTL4::GetActiveCommandBuffer() const {
    return mActiveCommandBuffer.Get();
}

MaybeError CommandRecordingContextMTL4::EnsureActiveCommandBuffer() {
    if (mActiveCommandBuffer != nil) {
        return {};
    }
    CommandAllocatorPoolMTL4* pool = mDevice->GetCommandAllocatorPoolMTL4();
    DAWN_ASSERT(pool != nullptr);

    NSPRef<id<MTL4CommandAllocator>> allocator;
    NSPRef<id<MTL4CommandBuffer>> commandBuffer;
    DAWN_TRY_ASSIGN(allocator, pool->AcquireAllocator());
    DAWN_TRY_ASSIGN(commandBuffer, pool->AcquireCommandBuffer());

    id<MTLLogState> logState = mDevice->GetMTLLogStateMTL4();
    if (logState != nil) {
        NSRef<MTL4CommandBufferOptions> options =
            AcquireNSRef([[MTL4CommandBufferOptions alloc] init]);
        (*options).logState = logState;
        [*commandBuffer beginCommandBufferWithAllocator:allocator.Get() options:options.Get()];
    } else {
        [*commandBuffer beginCommandBufferWithAllocator:allocator.Get()];
    }
    mActiveAllocator = allocator.Get();
    mActiveCommandBuffer = commandBuffer.Get();
    mActiveCommandBufferHasCommands = false;
    return {};
}

void CommandRecordingContextMTL4::FinalizeActiveCommandBufferIfNeeded() {
    EndActiveEncoder();
    if (mActiveCommandBuffer == nil) {
        return;
    }

    id<MTL4CommandBuffer> cb = mActiveCommandBuffer.Get();
    [cb endCommandBuffer];
    if (mActiveCommandBufferHasCommands) {
        mPendingOps.push_back(CommitCommandBufferOpMTL4{std::move(mActiveCommandBuffer),
                                                        std::move(mActiveAllocator)});
    } else if (auto* pool = mDevice->GetCommandAllocatorPoolMTL4()) {
        pool->RecycleUnused(NSPRef<id<MTL4CommandAllocator>>(
                                static_cast<id<MTL4CommandAllocator>>(mActiveAllocator.Get())),
                            NSPRef<id<MTL4CommandBuffer>>(cb));
        mActiveAllocator = nullptr;
        mActiveCommandBuffer = nullptr;
    } else {
        mActiveAllocator = nullptr;
        mActiveCommandBuffer = nullptr;
    }
    mActiveCommandBufferHasCommands = false;
}

std::vector<QueuedOpMTL4> CommandRecordingContextMTL4::AcquirePendingSubmission() {
    FinalizeActiveCommandBufferIfNeeded();
    mNeedsSubmit = false;
    mUsed = false;
    return std::move(mPendingOps);
}

ResultOrError<id<MTL4ComputeCommandEncoder>> CommandRecordingContextMTL4::EnsureCompute() {
    if (mCompute != nil) {
        return mCompute.Get();
    }

    EndActiveEncoder();
    DAWN_TRY(EnsureActiveCommandBuffer());

    @autoreleasepool {
        id<MTL4CommandBuffer> cb = mActiveCommandBuffer.Get();
        id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return DAWN_UNRECOVERABLE_ERROR("Failed to create MTL4ComputeCommandEncoder.");
        }
        if (mHasPendingResolveFence) {
            [enc waitForFence:mResolveDoneFence.Get()
                beforeEncoderStages:MTLStageDispatch | MTLStageBlit];
            mHasPendingResolveFence = false;
        }
        [enc setArgumentTable:static_cast<id<MTL4ArgumentTable>>(mComputeArgTable.Get())];
        mCompute = enc;
        mCurrentEncoderId = mNextEncoderId++;
        mInEncoder = true;
        mActiveCommandBufferHasCommands = true;
        mNeedsSubmit = true;
        mUsed = true;
        return enc;
    }
}

void CommandRecordingContextMTL4::EndCompute() {
    if (mCompute != nil) {
        id<MTL4ComputeCommandEncoder> enc = mCompute.Get();
        [enc updateFence:mEncoderSyncFence.Get()
            afterEncoderStages:MTLStageDispatch | MTLStageBlit];
        mHasPendingEncoderSyncFence = true;
        [enc endEncoding];
        mCompute = nullptr;
        mInEncoder = false;
    }
}

ResultOrError<id<MTL4RenderCommandEncoder>> CommandRecordingContextMTL4::BeginRender(
    MTL4RenderPassDescriptor* descriptor) {
    EndActiveEncoder();
    DAWN_TRY(EnsureActiveCommandBuffer());

    @autoreleasepool {
        id<MTL4CommandBuffer> cb = mActiveCommandBuffer.Get();
        id<MTL4RenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:descriptor];
        if (enc == nil) {
            return DAWN_UNRECOVERABLE_ERROR("Failed to create MTL4RenderCommandEncoder.");
        }
        if (mHasPendingResolveFence) {
            [enc waitForFence:mResolveDoneFence.Get()
                beforeEncoderStages:MTLStageVertex | MTLStageFragment];
            mHasPendingResolveFence = false;
        }
        [enc setArgumentTable:static_cast<id<MTL4ArgumentTable>>(mVertexArgTable.Get())
                     atStages:MTLRenderStageVertex];
        [enc setArgumentTable:static_cast<id<MTL4ArgumentTable>>(mFragmentArgTable.Get())
                     atStages:MTLRenderStageFragment];
        mRender = enc;
        mCurrentEncoderId = mNextEncoderId++;
        mInEncoder = true;
        mActiveCommandBufferHasCommands = true;
        mNeedsSubmit = true;
        mUsed = true;
        return enc;
    }
}

void CommandRecordingContextMTL4::EndRender() {
    if (mRender != nil) {
        id<MTL4RenderCommandEncoder> enc = mRender.Get();
        [enc updateFence:mEncoderSyncFence.Get()
            afterEncoderStages:MTLStageVertex | MTLStageFragment];
        mHasPendingEncoderSyncFence = true;
        [enc endEncoding];
        mRender = nullptr;
        mInEncoder = false;
    }
}

void CommandRecordingContextMTL4::EndActiveEncoder() {
    EndCompute();
    EndRender();
}

MaybeError CommandRecordingContextMTL4::WriteTimestamp(id<MTL4CounterHeap> heap, NSUInteger index) {
    EndActiveEncoder();
    DAWN_TRY(EnsureActiveCommandBuffer());
    id<MTL4CommandBuffer> cb = mActiveCommandBuffer.Get();
    [cb writeTimestampIntoHeap:heap atIndex:index];
    mActiveCommandBufferHasCommands = true;
    mNeedsSubmit = true;
    mUsed = true;
    return {};
}

MaybeError CommandRecordingContextMTL4::ResolveCounterHeap(id<MTL4CounterHeap> heap,
                                                           NSRange range,
                                                           MTL4BufferRange destinationRange) {
    EndActiveEncoder();
    DAWN_TRY(EnsureActiveCommandBuffer());
    id<MTL4CommandBuffer> cb = mActiveCommandBuffer.Get();
    id<MTLFence> waitFence = mHasPendingEncoderSyncFence ? mEncoderSyncFence.Get() : nil;
    [cb resolveCounterHeap:heap
                 withRange:range
                intoBuffer:destinationRange
                 waitFence:waitFence
               updateFence:mResolveDoneFence.Get()];
    mHasPendingEncoderSyncFence = false;
    mHasPendingResolveFence = true;
    mActiveCommandBufferHasCommands = true;
    mNeedsSubmit = true;
    mUsed = true;
    return {};
}

void CommandRecordingContextMTL4::WaitForSharedEvent(id<MTLSharedEvent> sharedEvent,
                                                     uint64_t signaledValue) {
    if (sharedEvent == nil) {
        return;
    }
    // Close any commands recorded before this wait so the queue wait is ordered strictly between
    // prior work and subsequent work.
    FinalizeActiveCommandBufferIfNeeded();
    mPendingOps.push_back(WaitSharedEventOpMTL4{sharedEvent, signaledValue});
    mNeedsSubmit = true;
    mUsed = true;
}

void CommandRecordingContextMTL4::WaitForDrawable(id<CAMetalDrawable> drawable) {
    if (drawable == nil) {
        return;
    }
    FinalizeActiveCommandBufferIfNeeded();
    mPendingOps.push_back(WaitDrawableOpMTL4{drawable});
    mNeedsSubmit = true;
    mUsed = true;
}

MaybeError CommandRecordingContextMTL4::PushDebugGroup(NSString* label) {
    EndActiveEncoder();
    DAWN_TRY(EnsureActiveCommandBuffer());
    id<MTL4CommandBuffer> cb = mActiveCommandBuffer.Get();
    [cb pushDebugGroup:label];
    mActiveCommandBufferHasCommands = true;
    return {};
}

void CommandRecordingContextMTL4::PopDebugGroup() {
    EndActiveEncoder();
    if (mActiveCommandBuffer != nil) {
        id<MTL4CommandBuffer> cb = mActiveCommandBuffer.Get();
        [cb popDebugGroup];
        mActiveCommandBufferHasCommands = true;
    }
}

}  // namespace dawn::native::metal

#endif  // DAWN_METAL4_ENABLED
