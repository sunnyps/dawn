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

#include "src/dawn/native/metal/mtl4/BarrierTrackerMTL4.h"

#if DAWN_METAL4_ENABLED

#include <utility>

#include "src/dawn/native/metal/BufferMTL.h"
#include "src/dawn/native/metal/ResourceTableMTL.h"
#include "src/dawn/native/metal/TextureMTL.h"

namespace dawn::native::metal::mtl4 {

namespace {

Metal4Stages ShaderStagesToMetal4Stages(wgpu::ShaderStage shaderStages, bool isComputePass) {
    Metal4Stages stages = Metal4Stages::None;
    if (shaderStages & wgpu::ShaderStage::Vertex) {
        stages |= Metal4Stages::Vertex;
    }
    if (shaderStages & wgpu::ShaderStage::Fragment) {
        stages |= Metal4Stages::Fragment;
    }
    if (shaderStages & wgpu::ShaderStage::Compute) {
        stages |= Metal4Stages::Dispatch;
    }
    if (!HasAnyStage(stages)) {
        stages = isComputePass ? Metal4Stages::Dispatch
                               : (Metal4Stages::Vertex | Metal4Stages::Fragment);
    }
    return stages;
}

std::pair<Metal4Stages, Metal4Stages> ComputeBufferStages(const BufferSyncInfo& syncInfo,
                                                          bool isComputePass) {
    Metal4Stages readStages = Metal4Stages::None;
    Metal4Stages writeStages = Metal4Stages::None;

    const wgpu::BufferUsage usage = syncInfo.usage;
    if (usage == wgpu::BufferUsage::None) {
        return {readStages, writeStages};
    }

    const Metal4Stages shaderStages =
        ShaderStagesToMetal4Stages(syncInfo.shaderStages, isComputePass);

    if (usage & (wgpu::BufferUsage::Index | wgpu::BufferUsage::Vertex)) {
        readStages |= Metal4Stages::Vertex;
    }
    if (usage & (wgpu::BufferUsage::Indirect | kIndirectBufferForBackendResourceTracking)) {
        readStages |= isComputePass ? Metal4Stages::Dispatch : Metal4Stages::Vertex;
    }
    if (usage & (wgpu::BufferUsage::Uniform | kReadOnlyStorageBuffer | kReadOnlyTexelBuffer)) {
        readStages |= shaderStages;
    }
    if (usage & (wgpu::BufferUsage::Storage | kInternalStorageBuffer)) {
        readStages |= shaderStages;
        writeStages |= shaderStages;
    }
    if (usage & (wgpu::BufferUsage::CopySrc | kInternalCopySrcBuffer)) {
        readStages |= Metal4Stages::Blit;
    }
    if (usage & (wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::QueryResolve)) {
        writeStages |= Metal4Stages::Blit;
    }

    return {readStages, writeStages};
}

std::pair<Metal4Stages, Metal4Stages> ComputeTextureStages(const TextureSyncInfo& syncInfo,
                                                           bool isComputePass) {
    Metal4Stages readStages = Metal4Stages::None;
    Metal4Stages writeStages = Metal4Stages::None;

    const wgpu::TextureUsage usage = syncInfo.usage;
    if (usage == wgpu::TextureUsage::None) {
        return {readStages, writeStages};
    }

    const Metal4Stages shaderStages =
        ShaderStagesToMetal4Stages(syncInfo.shaderStages, isComputePass);

    if (usage & (wgpu::TextureUsage::TextureBinding | kReadOnlyStorageTexture)) {
        readStages |= shaderStages;
    }
    if (usage & wgpu::TextureUsage::StorageBinding) {
        readStages |= shaderStages;
        writeStages |= shaderStages;
    }
    if (usage & kWriteOnlyStorageTexture) {
        writeStages |= shaderStages;
    }
    if (usage & (kReadOnlyRenderAttachment | kResolveAttachmentLoadingUsage)) {
        readStages |= Metal4Stages::Fragment;
    }
    if (usage & wgpu::TextureUsage::RenderAttachment) {
        // Render attachments may both load/test and store pixels in the fragment stage.
        readStages |= Metal4Stages::Fragment;
        writeStages |= Metal4Stages::Fragment;
    }
    if (usage & wgpu::TextureUsage::CopySrc) {
        readStages |= Metal4Stages::Blit;
    }
    if (usage & wgpu::TextureUsage::CopyDst) {
        writeStages |= Metal4Stages::Blit;
    }

    return {readStages, writeStages};
}

}  // namespace

MTLStages ToMTLStages(Metal4Stages stages) {
    MTLStages result = 0;
    if (HasAnyStage(stages & Metal4Stages::Vertex)) {
        result |= MTLStageVertex;
    }
    if (HasAnyStage(stages & Metal4Stages::Fragment)) {
        result |= MTLStageFragment;
    }
    if (HasAnyStage(stages & Metal4Stages::Tile)) {
        result |= MTLStageTile;
    }
    if (HasAnyStage(stages & Metal4Stages::Dispatch)) {
        result |= MTLStageDispatch;
    }
    if (HasAnyStage(stages & Metal4Stages::Blit)) {
        result |= MTLStageBlit;
    }
    return result;
}

void EmitBarriers(id<MTL4CommandEncoder> encoder, const PendingBarriers& barriers) {
    if (encoder == nil) {
        return;
    }
    if (barriers.HasQueueBarrier()) {
        MTL4VisibilityOptions visibility =
            barriers.queueDeviceVisible ? MTL4VisibilityOptionDevice : MTL4VisibilityOptionNone;
        [encoder barrierAfterQueueStages:ToMTLStages(barriers.queueAfterStages)
                            beforeStages:ToMTLStages(barriers.queueBeforeStages)
                       visibilityOptions:visibility];
    }
    if (barriers.HasIntraEncoderBarrier()) {
        MTL4VisibilityOptions visibility =
            barriers.intraDeviceVisible ? MTL4VisibilityOptionDevice : MTL4VisibilityOptionNone;
        [encoder barrierAfterEncoderStages:ToMTLStages(barriers.intraAfterStages)
                       beforeEncoderStages:ToMTLStages(barriers.intraBeforeStages)
                         visibilityOptions:visibility];
    }
}

void TransitionBufferForStages(id<MTL4CommandEncoder> encoder,
                               uint64_t encoderId,
                               Buffer* buffer,
                               Metal4Stages readStages,
                               Metal4Stages writeStages) {
    if (buffer == nullptr) {
        return;
    }
    PendingBarriers barriers;
    TransitionResourceSyncState(&buffer->GetSyncStateMTL4(), encoderId, readStages, writeStages,
                                &barriers);
    EmitBarriers(encoder, barriers);
}

void TransitionBufferForCopy(id<MTL4CommandEncoder> encoder,
                             uint64_t encoderId,
                             Buffer* buffer,
                             bool isWrite) {
    TransitionBufferForStages(encoder, encoderId, buffer,
                              isWrite ? Metal4Stages::None : Metal4Stages::Blit,
                              isWrite ? Metal4Stages::Blit : Metal4Stages::None);
}

void TransitionTextureForCopy(id<MTL4CommandEncoder> encoder,
                              uint64_t encoderId,
                              Texture* texture,
                              const SubresourceRange& range,
                              bool isWrite) {
    if (texture == nullptr) {
        return;
    }
    PendingBarriers barriers;
    const Metal4Stages readStages = isWrite ? Metal4Stages::None : Metal4Stages::Blit;
    const Metal4Stages writeStages = isWrite ? Metal4Stages::Blit : Metal4Stages::None;
    texture->GetSubresourceSyncStatesMTL4().Update(
        range, [&](const SubresourceRange&, ResourceSyncState* state) {
            TransitionResourceSyncState(state, encoderId, readStages, writeStages, &barriers);
        });
    EmitBarriers(encoder, barriers);
}

void TransitionForSyncScope(id<MTL4CommandEncoder> encoder,
                            uint64_t encoderId,
                            const SyncScopeResourceUsage& scope,
                            bool isComputePass) {
    PendingBarriers barriers;

    for (size_t i = 0; i < scope.buffers.size(); ++i) {
        Buffer* buffer = ToBackend(scope.buffers[i]);
        auto [readStages, writeStages] =
            ComputeBufferStages(scope.bufferSyncInfos[i], isComputePass);
        TransitionResourceSyncState(&buffer->GetSyncStateMTL4(), encoderId, readStages, writeStages,
                                    &barriers);
    }

    for (size_t i = 0; i < scope.textures.size(); ++i) {
        Texture* texture = ToBackend(scope.textures[i]);
        texture->GetSubresourceSyncStatesMTL4().Merge(
            scope.textureSyncInfos[i], [&](const SubresourceRange&, ResourceSyncState* state,
                                           const TextureSyncInfo& syncInfo) {
                auto [readStages, writeStages] = ComputeTextureStages(syncInfo, isComputePass);
                TransitionResourceSyncState(state, encoderId, readStages, writeStages, &barriers);
            });
    }

    if (scope.resourceTable != nullptr) {
        ResourceTable* resourceTable = ToBackend(scope.resourceTable.Get());
        if (Buffer* metadataBuffer = ToBackend(resourceTable->GetMetadataBuffer())) {
            const Metal4Stages shaderStages = isComputePass
                                                  ? Metal4Stages::Dispatch
                                                  : (Metal4Stages::Vertex | Metal4Stages::Fragment);
            TransitionResourceSyncState(&metadataBuffer->GetSyncStateMTL4(), encoderId,
                                        shaderStages, Metal4Stages::None, &barriers);
        }
    }

    EmitBarriers(encoder, barriers);
}

}  // namespace dawn::native::metal::mtl4

#endif  // DAWN_METAL4_ENABLED
