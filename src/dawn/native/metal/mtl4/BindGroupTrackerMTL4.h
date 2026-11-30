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

#ifndef SRC_DAWN_NATIVE_METAL_MTL4_BINDGROUPTRACKERMTL4_H_
#define SRC_DAWN_NATIVE_METAL_MTL4_BINDGROUPTRACKERMTL4_H_

#import <Metal/Metal.h>

#include <cstddef>
#include <tuple>

#include "src/dawn/common/MatchVariant.h"
#include "src/dawn/common/Span.h"
#include "src/dawn/native/BindGroupTracker.h"
#include "src/dawn/native/Error.h"
#include "src/dawn/native/IntegerTypes.h"
#include "src/dawn/native/metal/BindGroupMTL.h"
#include "src/dawn/native/metal/BufferMTL.h"
#include "src/dawn/native/metal/PipelineLayoutMTL.h"
#include "src/dawn/native/metal/ResourceTableMTL.h"
#include "src/dawn/native/metal/StorageBufferLengthTrackerMTL.h"
#include "src/dawn/native/metal/mtl4/InlineUploadBufferMTL4.h"
#include "src/dawn/native/metal/mtl4/Metal4Availability.h"

namespace dawn::native::metal {

#if DAWN_METAL4_ENABLED

// Metal 4 bind group tracker that writes BindGroup argument buffer GPU addresses, dynamic offset
// buffer GPU addresses (allocated from InlineUploadBufferMTL4), and ResourceTable buffer addresses
// into stage MTL4ArgumentTables. Metal 4 always requires Toggle::MetalUseArgumentBuffers.
class DAWN_METAL4_API_AVAILABLE BindGroupTrackerMTL4 : public BindGroupTrackerBase<true> {
  public:
    BindGroupTrackerMTL4(StorageBufferLengthTracker* lengthTracker,
                         InlineUploadBufferMTL4* uploadBuffer)
        : BindGroupTrackerBase(), mLengthTracker(lengthTracker), mUploadBuffer(uploadBuffer) {}

    MaybeError ApplyForRender(id<MTL4ArgumentTable> vertexArgTable,
                              id<MTL4ArgumentTable> fragmentArgTable) {
        return ApplyImpl(vertexArgTable, fragmentArgTable, nil);
    }

    MaybeError ApplyForCompute(id<MTL4ArgumentTable> computeArgTable) {
        return ApplyImpl(nil, nil, computeArgTable);
    }

    void SetResourceTable(ResourceTable* resourceTable) { mResourceTable = resourceTable; }

  private:
    MaybeError ApplyImpl(id<MTL4ArgumentTable> vertexArgTable,
                         id<MTL4ArgumentTable> fragmentArgTable,
                         id<MTL4ArgumentTable> computeArgTable) {
        BeforeApply();

        if (mResourceTable != mLastAppliedResourceTable) {
            ApplyResourceTable(vertexArgTable, fragmentArgTable, computeArgTable);
            mLastAppliedResourceTable = mResourceTable;
        }

        for (BindGroupIndex index : mDirtyBindGroupsObjectChangedOrIsDynamic) {
            DAWN_TRY(ApplyBindGroup(vertexArgTable, fragmentArgTable, computeArgTable, index,
                                    ToBackend(mBindGroups[index]), GetDynamicOffsets(index),
                                    ToBackend(mPipeline->GetLayout())));
        }

        AfterApply();
        return {};
    }

    MaybeError ApplyBindGroup(
        id<MTL4ArgumentTable> vertexArgTable,
        id<MTL4ArgumentTable> fragmentArgTable,
        id<MTL4ArgumentTable> computeArgTable,
        BindGroupIndex index,
        BindGroup* group,
        ityp::span<DynamicOffsetsIndex, const BufferDynamicOffset> dynamicOffsets,
        PipelineLayout* pipelineLayout) {
        const bool isRender = (vertexArgTable != nil || fragmentArgTable != nil);
        const bool isCompute = (computeArgTable != nil);

        for (BindingIndex bindingIndex : Range(group->GetLayout()->GetBindingCount())) {
            const BindingInfo& bindingInfo = group->GetLayout()->GetBindingInfo(bindingIndex);

            const bool hasVertStage =
                (bindingInfo.visibility & wgpu::ShaderStage::Vertex) && isRender;
            const bool hasFragStage =
                (bindingInfo.visibility & wgpu::ShaderStage::Fragment) && isRender;
            const bool hasComputeStage =
                (bindingInfo.visibility & wgpu::ShaderStage::Compute) && isCompute;

            MatchVariant(
                bindingInfo.bindingLayout,
                [&](const BufferBindingInfo&) {
                    const BufferBinding& binding = group->GetBindingAsBufferBinding(bindingIndex);
                    ToBackend(binding.buffer)->TrackUsage();

                    if (hasVertStage) {
                        uint32_t vertIndex = pipelineLayout->GetBindingIndexInfo(
                            SingleShaderStage::Vertex)[index][bindingIndex];
                        mLengthTracker
                            ->data[SingleShaderStage::Vertex][PerStageBufferIndex{vertIndex}] =
                            checked_cast<BufferBindingSize32>(binding.size);
                        mLengthTracker->dirtyStages |= wgpu::ShaderStage::Vertex;
                    }
                    if (hasFragStage) {
                        uint32_t fragIndex = pipelineLayout->GetBindingIndexInfo(
                            SingleShaderStage::Fragment)[index][bindingIndex];
                        mLengthTracker
                            ->data[SingleShaderStage::Fragment][PerStageBufferIndex{fragIndex}] =
                            checked_cast<BufferBindingSize32>(binding.size);
                        mLengthTracker->dirtyStages |= wgpu::ShaderStage::Fragment;
                    }
                    if (hasComputeStage) {
                        uint32_t computeIndex = pipelineLayout->GetBindingIndexInfo(
                            SingleShaderStage::Compute)[index][bindingIndex];
                        mLengthTracker
                            ->data[SingleShaderStage::Compute][PerStageBufferIndex{computeIndex}] =
                            checked_cast<BufferBindingSize32>(binding.size);
                        mLengthTracker->dirtyStages |= wgpu::ShaderStage::Compute;
                    }
                },
                [](const SamplerBindingInfo&) {},
                [](const StaticSamplerBindingInfo&) { DAWN_UNREACHABLE(); },
                [](const TextureBindingInfo&) {}, [](const StorageTextureBindingInfo&) {},
                [](const TexelBufferBindingInfo&) { DAWN_UNREACHABLE(); },
                [](const InputAttachmentBindingInfo&) { DAWN_UNREACHABLE(); },
                [](const ExternalTextureBindingInfo&) { DAWN_UNREACHABLE(); });
        }

        MetalBufferIndex argumentBufferIdx, dynamicOffsetsBufferIdx;
        std::tie(argumentBufferIdx, dynamicOffsetsBufferIdx) =
            BindGroupIndexToArgumentBufferIndex(index);

        NSPRef<id<MTLBuffer>> argBuffer = group->GetArgumentBuffer();
        const uint64_t argBufferAddr = argBuffer != nil ? [*argBuffer gpuAddress] : 0;

        uint64_t dynamicOffsetsAddr = 0;
        const uint32_t dynamicOffsetsCount = uint32_t(dynamicOffsets.size());
        if (dynamicOffsetsCount > 0) {
            DAWN_TRY_ASSIGN(
                dynamicOffsetsAddr,
                mUploadBuffer->Allocate(
                    Span<const std::byte>(reinterpret_cast<const std::byte*>(dynamicOffsets.data()),
                                          dynamicOffsetsCount * sizeof(uint32_t)),
                    16));
        }

        if (isRender) {
            if (vertexArgTable != nil) {
                [vertexArgTable setAddress:argBufferAddr atIndex:uint32_t{argumentBufferIdx}];
                if (dynamicOffsetsCount > 0) {
                    [vertexArgTable setAddress:dynamicOffsetsAddr
                                       atIndex:uint32_t{dynamicOffsetsBufferIdx}];
                }
            }
            if (fragmentArgTable != nil) {
                [fragmentArgTable setAddress:argBufferAddr atIndex:uint32_t{argumentBufferIdx}];
                if (dynamicOffsetsCount > 0) {
                    [fragmentArgTable setAddress:dynamicOffsetsAddr
                                         atIndex:uint32_t{dynamicOffsetsBufferIdx}];
                }
            }
        } else {
            DAWN_ASSERT(computeArgTable != nil);
            [computeArgTable setAddress:argBufferAddr atIndex:uint32_t{argumentBufferIdx}];
            if (dynamicOffsetsCount > 0) {
                [computeArgTable setAddress:dynamicOffsetsAddr
                                    atIndex:uint32_t{dynamicOffsetsBufferIdx}];
            }
        }

        return {};
    }

    void ApplyResourceTable(id<MTL4ArgumentTable> vertexArgTable,
                            id<MTL4ArgumentTable> fragmentArgTable,
                            id<MTL4ArgumentTable> computeArgTable) {
        if (mResourceTable == nullptr) {
            return;
        }
        Buffer* metadataBuffer = ToBackend(mResourceTable->GetMetadataBuffer());
        auto scopedUseMetadataBuffer = metadataBuffer->UseInternal();
        metadataBuffer->TrackUsage();

        const uint64_t metadataAddr = [metadataBuffer->GetMTLBuffer() gpuAddress];
        const uint64_t argBufAddr = [mResourceTable->GetArgBuffer() gpuAddress];

        if (vertexArgTable != nil) {
            [vertexArgTable setAddress:argBufAddr atIndex:uint32_t{kResourceTableBindingSlot}];
            [vertexArgTable setAddress:metadataAddr atIndex:uint32_t{kResourceTableStorageSlot}];
        }
        if (fragmentArgTable != nil) {
            [fragmentArgTable setAddress:argBufAddr atIndex:uint32_t{kResourceTableBindingSlot}];
            [fragmentArgTable setAddress:metadataAddr atIndex:uint32_t{kResourceTableStorageSlot}];
        }
        if (computeArgTable != nil) {
            [computeArgTable setAddress:argBufAddr atIndex:uint32_t{kResourceTableBindingSlot}];
            [computeArgTable setAddress:metadataAddr atIndex:uint32_t{kResourceTableStorageSlot}];
        }
    }

    raw_ptr<StorageBufferLengthTracker> mLengthTracker;
    raw_ptr<InlineUploadBufferMTL4> mUploadBuffer;

    raw_ptr<ResourceTable> mResourceTable = nullptr;
    raw_ptr<ResourceTable> mLastAppliedResourceTable = nullptr;
};

#endif  // DAWN_METAL4_ENABLED

}  // namespace dawn::native::metal

#endif  // SRC_DAWN_NATIVE_METAL_MTL4_BINDGROUPTRACKERMTL4_H_
