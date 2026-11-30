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

#ifndef SRC_DAWN_NATIVE_METAL_MTL4_IMMEDIATESTRACKERMTL4_H_
#define SRC_DAWN_NATIVE_METAL_MTL4_IMMEDIATESTRACKERMTL4_H_

#import <Metal/Metal.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "src/dawn/common/Math.h"
#include "src/dawn/common/Span.h"
#include "src/dawn/native/Error.h"
#include "src/dawn/native/metal/ImmediatesTrackerMTL.h"
#include "src/dawn/native/metal/PipelineLayoutMTL.h"
#include "src/dawn/native/metal/mtl4/InlineUploadBufferMTL4.h"
#include "src/dawn/native/metal/mtl4/Metal4Availability.h"

namespace dawn::native::metal {

#if DAWN_METAL4_ENABLED

// Metal 4 replacement for ImmediateTracker<T, EncoderType>.
// Instead of calling set*Bytes: (removed in Metal 4), uploads the combined immediates + storage
// buffer lengths block into InlineUploadBufferMTL4 and binds its MTLGPUAddress into
// MTL4ArgumentTable at kImmediateBlockBufferSlot.
template <typename T>
class DAWN_METAL4_API_AVAILABLE ImmediateTrackerMTL4 : public T {
  public:
    ImmediateTrackerMTL4() = default;

    MaybeError ApplyForRender(id<MTL4ArgumentTable> vertexArgTable,
                              id<MTL4ArgumentTable> fragmentArgTable,
                              StorageBufferLengthTracker* lengthTracker,
                              InlineUploadBufferMTL4* uploadBuffer) {
        static_assert(kIsRenderImmediates);
        PrepareBlocks(lengthTracker);

        if (mDirtyStages & wgpu::ShaderStage::Vertex) {
            uint64_t gpuAddr = 0;
            DAWN_TRY_ASSIGN(gpuAddr,
                            uploadBuffer->Allocate(
                                ByteSpanFromRef(mImmediateBlockContent[SingleShaderStage::Vertex])
                                    .first(mDirtySize[SingleShaderStage::Vertex]),
                                kSetBytesAlignment));
            [vertexArgTable setAddress:gpuAddr atIndex:uint32_t{kImmediateBlockBufferSlot}];
        }

        if (mDirtyStages & wgpu::ShaderStage::Fragment) {
            uint64_t gpuAddr = 0;
            DAWN_TRY_ASSIGN(gpuAddr,
                            uploadBuffer->Allocate(
                                ByteSpanFromRef(mImmediateBlockContent[SingleShaderStage::Fragment])
                                    .first(mDirtySize[SingleShaderStage::Fragment]),
                                kSetBytesAlignment));
            [fragmentArgTable setAddress:gpuAddr atIndex:uint32_t{kImmediateBlockBufferSlot}];
        }

        mDirtyStages = wgpu::ShaderStage::None;
        this->mDirty.reset();
        return {};
    }

    MaybeError ApplyForCompute(id<MTL4ArgumentTable> computeArgTable,
                               StorageBufferLengthTracker* lengthTracker,
                               InlineUploadBufferMTL4* uploadBuffer) {
        static_assert(kIsComputeImmediates);
        PrepareBlocks(lengthTracker);

        if (mDirtyStages & wgpu::ShaderStage::Compute) {
            uint64_t gpuAddr = 0;
            DAWN_TRY_ASSIGN(gpuAddr,
                            uploadBuffer->Allocate(
                                ByteSpanFromRef(mImmediateBlockContent[SingleShaderStage::Compute])
                                    .first(mDirtySize[SingleShaderStage::Compute]),
                                kSetBytesAlignment));
            [computeArgTable setAddress:gpuAddr atIndex:uint32_t{kImmediateBlockBufferSlot}];
        }

        mDirtyStages = wgpu::ShaderStage::None;
        this->mDirty.reset();
        return {};
    }

  private:
    static constexpr bool kIsRenderImmediates = std::is_same_v<T, RenderImmediatesTracker>;
    static constexpr bool kIsComputeImmediates = std::is_same_v<T, ComputeImmediatesTracker>;
    static constexpr size_t kSetBytesAlignment = 16;

    static constexpr size_t kImmediateStructU32 = kIsRenderImmediates
                                                      ? sizeof(RenderImmediates) / sizeof(uint32_t)
                                                      : sizeof(UserImmediates) / sizeof(uint32_t);
    static constexpr size_t kMaxImmediateBlockSize =
        Align(kImmediateStructU32 + size_t{kBufferLengthArraySize},
              kSetBytesAlignment / kImmediateElementByteSize);

    void WriteImmediateBlocks(wgpu::ShaderStage stages,
                              size_t byteOffset,
                              Span<const std::byte> data) {
        for (auto stage : IterateStages(stages)) {
            ByteSpanFromRef(mImmediateBlockContent[stage])
                .subspan(byteOffset, data.size())
                .CopyFrom(data);
        }
        mDirtyStages |= stages;
    }

    void PrepareBlocks(StorageBufferLengthTracker* lengthTracker) {
        DAWN_ASSERT(this->mLastPipeline != nullptr);

        ImmediateMask pipelineMask = this->mLastPipeline->GetImmediateMask();
        ImmediateMask uploadBits = this->mDirty & pipelineMask;
        constexpr wgpu::ShaderStage stages =
            kIsRenderImmediates ? wgpu::ShaderStage::Vertex | wgpu::ShaderStage::Fragment
                                : wgpu::ShaderStage::Compute;

        for (auto [offset, size] : IterateRanges(uploadBits)) {
            uint32_t immediateContentStartOffset =
                static_cast<uint32_t>(offset) * kImmediateElementByteSize;
            size_t immediateRangeStartOffset =
                GetImmediateIndexInPipeline(static_cast<uint32_t>(offset), pipelineMask);
            WriteImmediateBlocks(stages, immediateRangeStartOffset * kImmediateElementByteSize,
                                 this->mContent.GetDataBytes(immediateContentStartOffset,
                                                             size * kImmediateElementByteSize));
        }

        uint32_t bufferSizeByteOffset = GetImmediateBufferSizesByteOffset(pipelineMask);

        for (auto stage : IterateStages(lengthTracker->dirtyStages)) {
            WriteImmediateBlocks(
                StageBit(stage), bufferSizeByteOffset,
                ByteSpanFromRef(lengthTracker->data[stage]).first(lengthTracker->dataSize[stage]));
        }

        for (auto stage : IterateStages(stages)) {
            mDirtySize[stage] =
                Align(bufferSizeByteOffset + lengthTracker->dataSize[stage], kSetBytesAlignment);
        }

        lengthTracker->dirtyStages = wgpu::ShaderStage::None;
    }

    PerStage<std::array<uint32_t, kMaxImmediateBlockSize>> mImmediateBlockContent;
    PerStage<size_t> mDirtySize;
    wgpu::ShaderStage mDirtyStages = wgpu::ShaderStage::None;
};

#endif  // DAWN_METAL4_ENABLED

}  // namespace dawn::native::metal

#endif  // SRC_DAWN_NATIVE_METAL_MTL4_IMMEDIATESTRACKERMTL4_H_
