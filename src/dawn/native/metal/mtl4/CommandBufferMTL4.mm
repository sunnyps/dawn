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

#include "src/dawn/native/metal/CommandBufferMTL.h"

#if DAWN_METAL4_ENABLED

#include <algorithm>
#include <utility>
#include <vector>

#include "src/dawn/common/Range.h"
#include "src/dawn/native/CommandEncoder.h"
#include "src/dawn/native/Commands.h"
#include "src/dawn/native/DynamicUploader.h"
#include "src/dawn/native/ExternalTexture.h"
#include "src/dawn/native/PassResourceUsage.h"
#include "src/dawn/native/RenderBundle.h"
#include "src/dawn/native/metal/BindGroupMTL.h"
#include "src/dawn/native/metal/BufferMTL.h"
#include "src/dawn/native/metal/ComputePipelineMTL.h"
#include "src/dawn/native/metal/DeviceMTL.h"
#include "src/dawn/native/metal/FencedReferencer.h"
#include "src/dawn/native/metal/MultiDrawEncoder.h"
#include "src/dawn/native/metal/PipelineLayoutMTL.h"
#include "src/dawn/native/metal/QuerySetMTL.h"
#include "src/dawn/native/metal/RenderPipelineMTL.h"
#include "src/dawn/native/metal/ResourceTableMTL.h"
#include "src/dawn/native/metal/StorageBufferLengthTrackerMTL.h"
#include "src/dawn/native/metal/TextureMTL.h"
#include "src/dawn/native/metal/UtilsMetal.h"
#include "src/dawn/native/metal/mtl4/BarrierTrackerMTL4.h"
#include "src/dawn/native/metal/mtl4/BindGroupTrackerMTL4.h"
#include "src/dawn/native/metal/mtl4/CommandRecordingContextMTL4.h"
#include "src/dawn/native/metal/mtl4/ImmediatesTrackerMTL4.h"
#include "src/dawn/native/metal/mtl4/InlineUploadBufferMTL4.h"

namespace dawn::native::metal {

namespace {

MTLIndexType MTLIndexFormatMTL4(wgpu::IndexFormat format) {
    switch (format) {
        case wgpu::IndexFormat::Uint16:
            return MTLIndexTypeUInt16;
        case wgpu::IndexFormat::Uint32:
            return MTLIndexTypeUInt32;
        case wgpu::IndexFormat::Undefined:
            DAWN_UNREACHABLE();
    }
}

NSRef<NSString> NextNSStringMTL4(CommandIterator* iter, size_t length) {
    std::string_view s = NextNullTerminatedString(iter, length);
    DAWN_ASSERT(s[s.length() - 1] == '\0');
    return AcquireNSRef([[NSString alloc] initWithBytes:s.data()
                                                 length:s.length() - 1
                                               encoding:NSUTF8StringEncoding]);
}

DAWN_METAL4_API_AVAILABLE MaybeError
EnsureDestinationTextureInitializedMTL4(CommandRecordingContextMTL4* commandContext,
                                        Texture* texture,
                                        const TextureCopy& dst,
                                        const Extent3D& size) {
    DAWN_ASSERT(texture == dst.texture.Get());
    SubresourceRange range = GetSubresourcesAffectedByCopy(dst, size);
    if (IsCompleteSubresourceCopiedTo(dst.texture.Get(), size, dst.mipLevel, dst.aspect)) {
        texture->SetIsSubresourceContentInitialized(true, range);
    } else {
        DAWN_TRY(texture->EnsureSubresourceContentInitializedMTL4(commandContext, range));
    }
    return {};
}

DAWN_METAL4_API_AVAILABLE NSRef<MTL4RenderPassDescriptor> CreateMTL4RenderPassDescriptor(
    Device* device,
    BeginRenderPassCmd* renderPass) {
    NSRef<MTL4RenderPassDescriptor> descriptorRef =
        AcquireNSRef([[MTL4RenderPassDescriptor alloc] init]);
    MTL4RenderPassDescriptor* descriptor = descriptorRef.Get();

    for (auto attachment : renderPass->attachmentState->GetColorAttachmentsMask()) {
        uint8_t i = static_cast<uint8_t>(attachment);
        auto& attachmentInfo = renderPass->colorAttachments[attachment];

        switch (attachmentInfo.loadOp) {
            case wgpu::LoadOp::Clear:
                descriptor.colorAttachments[i].loadAction = MTLLoadActionClear;
                descriptor.colorAttachments[i].clearColor =
                    MTLClearColorMake(attachmentInfo.clearColor.r, attachmentInfo.clearColor.g,
                                      attachmentInfo.clearColor.b, attachmentInfo.clearColor.a);
                break;

            case wgpu::LoadOp::Load:
                descriptor.colorAttachments[i].loadAction = MTLLoadActionLoad;
                break;

            case wgpu::LoadOp::ExpandResolveTexture:
                descriptor.colorAttachments[i].loadAction = MTLLoadActionDontCare;
                break;

            case wgpu::LoadOp::Undefined:
                DAWN_UNREACHABLE();
                break;
        }

        auto colorAttachment = ToBackend(attachmentInfo.view)->GetAttachmentInfo();
        descriptor.colorAttachments[i].texture = colorAttachment.texture.Get();
        descriptor.colorAttachments[i].level = colorAttachment.baseMipLevel;
        descriptor.colorAttachments[i].slice = colorAttachment.baseArrayLayer;
        descriptor.colorAttachments[i].depthPlane = attachmentInfo.depthSlice;

        if (attachmentInfo.resolveTarget != nullptr) {
            auto resolveAttachment = ToBackend(attachmentInfo.resolveTarget)->GetAttachmentInfo();
            descriptor.colorAttachments[i].resolveTexture = resolveAttachment.texture.Get();
            descriptor.colorAttachments[i].resolveLevel = resolveAttachment.baseMipLevel;
            descriptor.colorAttachments[i].resolveSlice = resolveAttachment.baseArrayLayer;

            switch (attachmentInfo.storeOp) {
                case wgpu::StoreOp::Store:
                    descriptor.colorAttachments[i].storeAction =
                        MTLStoreActionStoreAndMultisampleResolve;
                    break;
                case wgpu::StoreOp::Discard:
                    descriptor.colorAttachments[i].storeAction = MTLStoreActionMultisampleResolve;
                    break;
                case wgpu::StoreOp::Undefined:
                    DAWN_UNREACHABLE();
                    break;
            }
        } else {
            switch (attachmentInfo.storeOp) {
                case wgpu::StoreOp::Store:
                    descriptor.colorAttachments[i].storeAction = MTLStoreActionStore;
                    break;
                case wgpu::StoreOp::Discard:
                    descriptor.colorAttachments[i].storeAction = MTLStoreActionDontCare;
                    break;
                case wgpu::StoreOp::Undefined:
                    DAWN_UNREACHABLE();
                    break;
            }
        }
    }

    if (renderPass->attachmentState->HasDepthStencilAttachment()) {
        auto& attachmentInfo = renderPass->depthStencilAttachment;
        auto depthStencilAttachment = ToBackend(attachmentInfo.view)->GetAttachmentInfo();
        const Format& format = attachmentInfo.view->GetFormat();

        if (format.HasDepth()) {
            descriptor.depthAttachment.texture = depthStencilAttachment.texture.Get();
            descriptor.depthAttachment.level = depthStencilAttachment.baseMipLevel;
            descriptor.depthAttachment.slice = depthStencilAttachment.baseArrayLayer;

            switch (attachmentInfo.depthStoreOp) {
                case wgpu::StoreOp::Store:
                    descriptor.depthAttachment.storeAction = MTLStoreActionStore;
                    break;
                case wgpu::StoreOp::Discard:
                    descriptor.depthAttachment.storeAction = MTLStoreActionDontCare;
                    break;
                case wgpu::StoreOp::Undefined:
                    DAWN_UNREACHABLE();
                    break;
            }

            switch (attachmentInfo.depthLoadOp) {
                case wgpu::LoadOp::Clear:
                    descriptor.depthAttachment.loadAction = MTLLoadActionClear;
                    descriptor.depthAttachment.clearDepth = double{attachmentInfo.clearDepth};
                    break;
                case wgpu::LoadOp::Load:
                    descriptor.depthAttachment.loadAction = MTLLoadActionLoad;
                    break;
                case wgpu::LoadOp::ExpandResolveTexture:
                case wgpu::LoadOp::Undefined:
                    DAWN_UNREACHABLE();
                    break;
            }
        }

        if (format.HasStencil()) {
            descriptor.stencilAttachment.texture = depthStencilAttachment.texture.Get();
            descriptor.stencilAttachment.level = depthStencilAttachment.baseMipLevel;
            descriptor.stencilAttachment.slice = depthStencilAttachment.baseArrayLayer;

            switch (attachmentInfo.stencilStoreOp) {
                case wgpu::StoreOp::Store:
                    descriptor.stencilAttachment.storeAction = MTLStoreActionStore;
                    break;
                case wgpu::StoreOp::Discard:
                    descriptor.stencilAttachment.storeAction = MTLStoreActionDontCare;
                    break;
                case wgpu::StoreOp::Undefined:
                    DAWN_UNREACHABLE();
                    break;
            }

            switch (attachmentInfo.stencilLoadOp) {
                case wgpu::LoadOp::Clear:
                    descriptor.stencilAttachment.loadAction = MTLLoadActionClear;
                    descriptor.stencilAttachment.clearStencil = attachmentInfo.clearStencil;
                    break;
                case wgpu::LoadOp::Load:
                    descriptor.stencilAttachment.loadAction = MTLLoadActionLoad;
                    break;
                case wgpu::LoadOp::ExpandResolveTexture:
                case wgpu::LoadOp::Undefined:
                    DAWN_UNREACHABLE();
                    break;
            }
        }
    }

    if (renderPass->occlusionQuerySet.Get() != nullptr) {
        descriptor.visibilityResultBuffer =
            ToBackend(renderPass->occlusionQuerySet.Get())->GetVisibilityBuffer();
    }

    if (renderPass->attachmentState->HasPixelLocalStorage()) {
        const std::vector<wgpu::TextureFormat>& storageAttachmentSlots =
            renderPass->attachmentState->GetStorageAttachmentSlots();
        std::vector<ColorAttachmentIndex> storageAttachmentPacking =
            renderPass->attachmentState->ComputeStorageAttachmentPackingInColorAttachments();

        for (size_t attachment = 0; attachment < storageAttachmentSlots.size(); attachment++) {
            uint8_t i = static_cast<uint8_t>(storageAttachmentPacking[attachment]);
            MTLRenderPassColorAttachmentDescriptor* mtlAttachment = descriptor.colorAttachments[i];

            if (storageAttachmentSlots[attachment] == wgpu::TextureFormat::Undefined) {
                NSRef<MTLTextureDescriptor> texDescRef = AcquireNSRef([MTLTextureDescriptor new]);
                MTLTextureDescriptor* texDesc = texDescRef.Get();
                texDesc.textureType = MTLTextureType2D;
                texDesc.width = renderPass->width;
                texDesc.height = renderPass->height;
                texDesc.usage = MTLTextureUsageRenderTarget;
                texDesc.storageMode = MTLStorageModeMemoryless;
                texDesc.pixelFormat =
                    MetalPixelFormat(device, RenderPipelineBase::kImplicitPLSSlotFormat);

                NSPRef<id<MTLTexture>> implicitAttachment =
                    AcquireNSPRef([device->GetMTLDevice() newTextureWithDescriptor:texDesc]);
                device->GetFencedReferencer().RefUntilUnused(implicitAttachment.Get());

                mtlAttachment.loadAction = MTLLoadActionClear;
                mtlAttachment.clearColor = MTLClearColorMake(0, 0, 0, 0);
                mtlAttachment.storeAction = MTLStoreActionDontCare;
                mtlAttachment.texture = *implicitAttachment;
                continue;
            }

            auto& attachmentInfo = renderPass->storageAttachments[attachment];
            switch (attachmentInfo.loadOp) {
                case wgpu::LoadOp::Clear:
                    mtlAttachment.loadAction = MTLLoadActionClear;
                    mtlAttachment.clearColor =
                        MTLClearColorMake(attachmentInfo.clearColor.r, attachmentInfo.clearColor.g,
                                          attachmentInfo.clearColor.b, attachmentInfo.clearColor.a);
                    break;
                case wgpu::LoadOp::Load:
                    mtlAttachment.loadAction = MTLLoadActionLoad;
                    break;
                case wgpu::LoadOp::ExpandResolveTexture:
                    mtlAttachment.loadAction = MTLLoadActionDontCare;
                    break;
                case wgpu::LoadOp::Undefined:
                    DAWN_UNREACHABLE();
                    break;
            }

            switch (attachmentInfo.storeOp) {
                case wgpu::StoreOp::Store:
                    mtlAttachment.storeAction = MTLStoreActionStore;
                    break;
                case wgpu::StoreOp::Discard:
                    mtlAttachment.storeAction = MTLStoreActionDontCare;
                    break;
                case wgpu::StoreOp::Undefined:
                    DAWN_UNREACHABLE();
                    break;
            }

            auto storageAttachment = ToBackend(attachmentInfo.storage)->GetAttachmentInfo();
            mtlAttachment.texture = storageAttachment.texture.Get();
            mtlAttachment.level = storageAttachment.baseMipLevel;
            mtlAttachment.slice = storageAttachment.baseArrayLayer;
        }
    }

    return descriptorRef;
}

}  // namespace

MaybeError RecordCopyBufferToTextureMTL4(CommandRecordingContextMTL4* commandContext,
                                         id<MTLBuffer> mtlBuffer,
                                         uint64_t bufferSize,
                                         uint64_t offset,
                                         BlockCount blocksPerRow,
                                         BlockCount rowsPerImage,
                                         Texture* texture,
                                         uint32_t mipLevel,
                                         const BlockOrigin3D& origin,
                                         Aspect aspect,
                                         const BlockExtent3D& copySize) {
    id<MTL4ComputeCommandEncoder> encoder;
    DAWN_TRY_ASSIGN(encoder, commandContext->EnsureCompute());

    TextureBufferCopySplit splitCopies =
        ComputeTextureBufferCopySplit(texture, mipLevel, origin, copySize, bufferSize, offset,
                                      blocksPerRow, rowsPerImage, aspect);

    MTLBlitOption blitOption = texture->ComputeMTLBlitOption(aspect);

    for (const auto& copyInfo : splitCopies) {
        uint64_t bufferOffset = copyInfo.bufferOffset;
        switch (texture->GetDimension()) {
            case wgpu::TextureDimension::Undefined:
                DAWN_UNREACHABLE();
            case wgpu::TextureDimension::e1D: {
                [encoder copyFromBuffer:mtlBuffer
                           sourceOffset:bufferOffset
                      sourceBytesPerRow:copyInfo.bytesPerRow
                    sourceBytesPerImage:copyInfo.bytesPerImage
                             sourceSize:ToMTLSize(copyInfo.copyExtent)
                              toTexture:texture->GetMTLTexture(aspect)
                       destinationSlice:0
                       destinationLevel:mipLevel
                      destinationOrigin:ToMTLOrigin(copyInfo.textureOrigin)
                                options:blitOption];
                break;
            }
            case wgpu::TextureDimension::e2D: {
                const MTLOrigin textureOrigin = ToMTLOrigin(
                    {copyInfo.textureOrigin.x, copyInfo.textureOrigin.y, TexelCount(0u)});
                const MTLSize copyExtent = ToMTLSize(
                    {copyInfo.copyExtent.width, copyInfo.copyExtent.height, TexelCount(1u)});

                for (TexelCount z = copyInfo.textureOrigin.z;
                     z < copyInfo.textureOrigin.z + copyInfo.copyExtent.depthOrArrayLayers; ++z) {
                    [encoder copyFromBuffer:mtlBuffer
                               sourceOffset:bufferOffset
                          sourceBytesPerRow:copyInfo.bytesPerRow
                        sourceBytesPerImage:copyInfo.bytesPerImage
                                 sourceSize:copyExtent
                                  toTexture:texture->GetMTLTexture(aspect)
                           destinationSlice:dchecked_cast<uint32_t>(z)
                           destinationLevel:mipLevel
                          destinationOrigin:textureOrigin
                                    options:blitOption];
                    bufferOffset += copyInfo.bytesPerImage;
                }
                break;
            }
            case wgpu::TextureDimension::e3D: {
                [encoder copyFromBuffer:mtlBuffer
                           sourceOffset:bufferOffset
                      sourceBytesPerRow:copyInfo.bytesPerRow
                    sourceBytesPerImage:copyInfo.bytesPerImage
                             sourceSize:ToMTLSize(copyInfo.copyExtent)
                              toTexture:texture->GetMTLTexture(aspect)
                       destinationSlice:0
                       destinationLevel:mipLevel
                      destinationOrigin:ToMTLOrigin(copyInfo.textureOrigin)
                                options:blitOption];
                break;
            }
        }
    }
    return {};
}

MaybeError CommandBuffer::LazyClearSyncScopeMTL4(const SyncScopeResourceUsage& scope,
                                                 CommandRecordingContextMTL4* commandContext) {
    for (size_t i = 0; i < scope.textures.size(); ++i) {
        Texture* texture = ToBackend(scope.textures[i]);
        DAWN_TRY(scope.textureSyncInfos[i].Iterate(
            [&](const SubresourceRange& range, const TextureSyncInfo& syncInfo) -> MaybeError {
                if (syncInfo.usage & ~(wgpu::TextureUsage::RenderAttachment |
                                       wgpu::TextureUsage::StorageAttachment)) {
                    DAWN_TRY(
                        texture->EnsureSubresourceContentInitializedMTL4(commandContext, range));
                }
                return {};
            }));
    }
    for (BufferBase* bufferBase : scope.buffers) {
        DAWN_TRY(ToBackend(bufferBase)->EnsureDataInitializedMTL4(commandContext));
    }
    return {};
}

MaybeError CommandBuffer::RecordCommandsMTL4(CommandRecordingContextMTL4* commandContext) {
    PassIndex nextComputePassNumber{0u};
    PassIndex nextRenderPassNumber{0u};

    Command type;
    while (mCommands.NextCommandId(&type)) {
        switch (type) {
            case Command::BeginComputePass: {
                DAWN_TRY(RecordBeginComputePassMTL4(commandContext,
                                                    mCommands.NextCommand<BeginComputePassCmd>(),
                                                    &nextComputePassNumber));
                break;
            }
            case Command::BeginRenderPass: {
                DAWN_TRY(RecordBeginRenderPassMTL4(commandContext,
                                                   mCommands.NextCommand<BeginRenderPassCmd>(),
                                                   &nextRenderPassNumber));
                break;
            }
            case Command::CopyBufferToBuffer: {
                DAWN_TRY(RecordCopyBufferToBufferMTL4(
                    commandContext, mCommands.NextCommand<CopyBufferToBufferCmd>()));
                break;
            }
            case Command::CopyBufferToTexture: {
                DAWN_TRY(RecordCopyBufferToTextureMTL4(
                    commandContext, mCommands.NextCommand<CopyBufferToTextureCmd>()));
                break;
            }
            case Command::CopyTextureToBuffer: {
                DAWN_TRY(RecordCopyTextureToBufferMTL4(
                    commandContext, mCommands.NextCommand<CopyTextureToBufferCmd>()));
                break;
            }
            case Command::CopyTextureToTexture: {
                DAWN_TRY(RecordCopyTextureToTextureMTL4(
                    commandContext, mCommands.NextCommand<CopyTextureToTextureCmd>()));
                break;
            }
            case Command::ClearBuffer: {
                DAWN_TRY(
                    RecordClearBufferMTL4(commandContext, mCommands.NextCommand<ClearBufferCmd>()));
                break;
            }
            case Command::ResolveQuerySet: {
                DAWN_TRY(RecordResolveQuerySetMTL4(commandContext,
                                                   mCommands.NextCommand<ResolveQuerySetCmd>()));
                break;
            }
            case Command::WriteTimestamp: {
                WriteTimestampCmd* cmd = mCommands.NextCommand<WriteTimestampCmd>();
                QuerySet* querySet = ToBackend(cmd->querySet.Get());
                DAWN_TRY(commandContext->WriteTimestamp(
                    querySet->GetCounterHeapMTL4(),
                    NSUInteger(querySet->GetCounterHeapIndexMTL4(cmd->queryIndex))));
                UpdateQueryAvailability(cmd);
                break;
            }
            case Command::InsertDebugMarker: {
                SkipCommand(&mCommands, type);
                break;
            }
            case Command::PopDebugGroup: {
                mCommands.NextCommand<PopDebugGroupCmd>();
                commandContext->PopDebugGroup();
                break;
            }
            case Command::PushDebugGroup: {
                PushDebugGroupCmd* cmd = mCommands.NextCommand<PushDebugGroupCmd>();
                NSRef<NSString> label = NextNSStringMTL4(&mCommands, cmd->length);
                DAWN_TRY(commandContext->PushDebugGroup(label.Get()));
                break;
            }
            case Command::WriteBuffer: {
                DAWN_TRY(
                    RecordWriteBufferMTL4(commandContext, mCommands.NextCommand<WriteBufferCmd>()));
                break;
            }
            case Command::SetResourceUsage: {
                SetResourceUsageCmd* cmd = mCommands.NextCommand<SetResourceUsageCmd>();
                UsageBindingResource resource{
                    .buffer = cmd->buffer.Get(),
                    .texture = cmd->texture.Get(),
                };
                cmd->table->SetResourceUsage(&resource, cmd->usage);
                break;
            }
            default: {
                DAWN_UNREACHABLE();
            }
        }
    }

    commandContext->EndActiveEncoder();
    return {};
}

MaybeError CommandBuffer::RecordBeginComputePassMTL4(CommandRecordingContextMTL4* commandContext,
                                                     BeginComputePassCmd* cmd,
                                                     PassIndex* nextComputePassNumber) {
    const ComputePassResourceUsage& resourceUsage =
        GetResourceUsages().computePasses[*nextComputePassNumber];
    for (TextureBase* texture : resourceUsage.referencedTextures) {
        ToBackend(texture)->SynchronizeTextureBeforeUseMTL4(commandContext);
    }

    for (const SyncScopeResourceUsage& scope : resourceUsage.dispatchUsages) {
        DAWN_TRY(LazyClearSyncScopeMTL4(scope, commandContext));
    }

    DAWN_TRY(RecordComputePassMTL4(commandContext, cmd, resourceUsage));

    (*nextComputePassNumber)++;
    return {};
}

MaybeError CommandBuffer::RecordComputePassMTL4(CommandRecordingContextMTL4* commandContext,
                                                BeginComputePassCmd* computePassCmd,
                                                const ComputePassResourceUsage& resourceUsage) {
    Device* device = ToBackend(GetDevice());
    InlineUploadBufferMTL4* uploadBuffer = device->GetInlineUploadBufferMTL4();

    // Emit beginning-of-pass timestamp at the command buffer level before opening the compute
    // encoder so empty compute passes still record a valid non-zero timestamp.
    if (computePassCmd->timestampWrites.beginningOfPassWriteIndex != kQuerySetIndexUndefinedTyped) {
        QuerySet* querySet = ToBackend(computePassCmd->timestampWrites.querySet.Get());
        DAWN_TRY(commandContext->WriteTimestamp(
            querySet->GetCounterHeapMTL4(),
            NSUInteger(querySet->GetCounterHeapIndexMTL4(
                computePassCmd->timestampWrites.beginningOfPassWriteIndex))));
    }

    uint64_t currentDispatch = 0;
    uint64_t dispatchesSinceLastTimestamp = 0;
    ComputePipeline* lastPipeline = nullptr;
    StorageBufferLengthTracker storageBufferLengths{device};
    BindGroupTrackerMTL4 bindGroups(&storageBufferLengths, uploadBuffer);
    ImmediateTrackerMTL4<ComputeImmediatesTracker> immediates = {};

    id<MTL4ComputeCommandEncoder> encoder;
    DAWN_TRY_ASSIGN(encoder, commandContext->EnsureCompute());
    id<MTL4ArgumentTable> computeArgTable = commandContext->GetComputeArgumentTable();
    SetDebugName(device, encoder, "Dawn_MTL4ComputePassEncoder", computePassCmd->label);

    Command type;
    while (mCommands.NextCommandId(&type)) {
        switch (type) {
            case Command::EndComputePass: {
                mCommands.NextCommand<EndComputePassCmd>();
                if (computePassCmd->timestampWrites.endOfPassWriteIndex !=
                    kQuerySetIndexUndefinedTyped) {
                    QuerySet* querySet = ToBackend(computePassCmd->timestampWrites.querySet.Get());
                    DAWN_TRY(commandContext->WriteTimestamp(
                        querySet->GetCounterHeapMTL4(),
                        NSUInteger(querySet->GetCounterHeapIndexMTL4(
                            computePassCmd->timestampWrites.endOfPassWriteIndex))));
                }
                UpdateQueryAvailability(computePassCmd->timestampWrites);
                return {};
            }

            case Command::Dispatch: {
                DispatchCmd* dispatch = mCommands.NextCommand<DispatchCmd>();
                if (dispatch->x == 0 || dispatch->y == 0 || dispatch->z == 0) {
                    break;
                }

                DAWN_TRY(bindGroups.ApplyForCompute(computeArgTable));
                storageBufferLengths.Apply(lastPipeline);
                DAWN_TRY(immediates.ApplyForCompute(computeArgTable, &storageBufferLengths,
                                                    uploadBuffer));

                mtl4::TransitionForSyncScope(encoder, commandContext->GetCurrentEncoderId(),
                                             resourceUsage.dispatchUsages[currentDispatch],
                                             /*isComputePass=*/true);

                [encoder dispatchThreadgroups:MTLSizeMake(dispatch->x, dispatch->y, dispatch->z)
                        threadsPerThreadgroup:lastPipeline->GetLocalWorkGroupSize()];
                currentDispatch++;
                dispatchesSinceLastTimestamp++;
                break;
            }

            case Command::DispatchIndirect: {
                DispatchIndirectCmd* dispatch = mCommands.NextCommand<DispatchIndirectCmd>();

                DAWN_TRY(bindGroups.ApplyForCompute(computeArgTable));
                storageBufferLengths.Apply(lastPipeline);
                DAWN_TRY(immediates.ApplyForCompute(computeArgTable, &storageBufferLengths,
                                                    uploadBuffer));

                mtl4::TransitionForSyncScope(encoder, commandContext->GetCurrentEncoderId(),
                                             resourceUsage.dispatchUsages[currentDispatch],
                                             /*isComputePass=*/true);

                Buffer* buffer = ToBackend(dispatch->indirectBuffer.Get());
                buffer->TrackUsage();
                const uint64_t indirectGpuAddr =
                    [buffer->GetMTLBuffer() gpuAddress] + dispatch->indirectOffset;
                [encoder
                    dispatchThreadgroupsWithIndirectBuffer:indirectGpuAddr
                                     threadsPerThreadgroup:lastPipeline->GetLocalWorkGroupSize()];
                currentDispatch++;
                dispatchesSinceLastTimestamp++;
                break;
            }

            case Command::SetComputePipeline: {
                SetComputePipelineCmd* cmd = mCommands.NextCommand<SetComputePipelineCmd>();
                lastPipeline = ToBackend(cmd->pipeline).Get();

                bindGroups.OnSetPipeline(lastPipeline);
                immediates.OnSetPipeline(lastPipeline);
                storageBufferLengths.OnSetPipeline(lastPipeline);

                lastPipeline->EncodeMTL4(encoder);
                break;
            }

            case Command::SetBindGroup: {
                SetBindGroupCmd* cmd = mCommands.NextCommand<SetBindGroupCmd>();
                ityp::span<DynamicOffsetsIndex, const BufferDynamicOffset> dynamicOffsets;
                if (cmd->dynamicOffsetCount != DynamicOffsetsIndex{0u}) {
                    dynamicOffsets =
                        mCommands.NextData<BufferDynamicOffset>(cmd->dynamicOffsetCount);
                }

                bindGroups.OnSetBindGroup(cmd->index, ToBackend(cmd->group.Get()), dynamicOffsets);
                break;
            }

            case Command::SetImmediates: {
                SetImmediatesCmd* cmd = mCommands.NextCommand<SetImmediatesCmd>();
                DAWN_ASSERT(cmd->size > 0);
                Span<const std::byte> data = mCommands.NextData<std::byte>(cmd->size);
                immediates.SetImmediates(cmd->offset, data);
                break;
            }

            case Command::InsertDebugMarker: {
                InsertDebugMarkerCmd* cmd = mCommands.NextCommand<InsertDebugMarkerCmd>();
                NSRef<NSString> label = NextNSStringMTL4(&mCommands, cmd->length);
                [encoder insertDebugSignpost:label.Get()];
                break;
            }

            case Command::PopDebugGroup: {
                mCommands.NextCommand<PopDebugGroupCmd>();
                [encoder popDebugGroup];
                break;
            }

            case Command::PushDebugGroup: {
                PushDebugGroupCmd* cmd = mCommands.NextCommand<PushDebugGroupCmd>();
                NSRef<NSString> label = NextNSStringMTL4(&mCommands, cmd->length);
                [encoder pushDebugGroup:label.Get()];
                break;
            }

            case Command::WriteTimestamp: {
                WriteTimestampCmd* cmd = mCommands.NextCommand<WriteTimestampCmd>();
                QuerySet* querySet = ToBackend(cmd->querySet.Get());
                const NSUInteger heapIndex =
                    NSUInteger(querySet->GetCounterHeapIndexMTL4(cmd->queryIndex));
                if (dispatchesSinceLastTimestamp > 0) {
                    // Use Precise granularity because Relaxed caps writes per compute encoder, and
                    // only emit on the compute encoder when at least one dispatch preceded it.
                    [encoder writeTimestampWithGranularity:MTL4TimestampGranularityPrecise
                                                  intoHeap:querySet->GetCounterHeapMTL4()
                                                   atIndex:heapIndex];
                    dispatchesSinceLastTimestamp = 0;
                } else {
                    // Without a preceding dispatch, MTL4ComputeCommandEncoder may drop the write;
                    // fall back to a command-buffer-level timestamp write and reopen compute.
                    DAWN_TRY(
                        commandContext->WriteTimestamp(querySet->GetCounterHeapMTL4(), heapIndex));
                    DAWN_TRY_ASSIGN(encoder, commandContext->EnsureCompute());
                    SetDebugName(device, encoder, "Dawn_MTL4ComputePassEncoder",
                                 computePassCmd->label);
                    if (lastPipeline != nullptr) {
                        lastPipeline->EncodeMTL4(encoder);
                    }
                }
                UpdateQueryAvailability(cmd);
                break;
            }

            case Command::SetResourceTable: {
                return DAWN_UNRECOVERABLE_ERROR(
                    "ResourceTable currently not supported in Compute passes on Metal.");
            }

            case Command::SetResourceUsage: {
                SetResourceUsageCmd* cmd = mCommands.NextCommand<SetResourceUsageCmd>();
                UsageBindingResource resource{
                    .buffer = cmd->buffer.Get(),
                    .texture = cmd->texture.Get(),
                };
                cmd->table->SetResourceUsage(&resource, cmd->usage);
                break;
            }

            default: {
                DAWN_UNREACHABLE();
                break;
            }
        }
    }

    DAWN_UNREACHABLE();
}

MaybeError CommandBuffer::RecordBeginRenderPassMTL4(CommandRecordingContextMTL4* commandContext,
                                                    BeginRenderPassCmd* cmd,
                                                    PassIndex* nextRenderPassNumber) {
    const RenderPassResourceUsage& resourceUsage =
        GetResourceUsages().renderPasses[*nextRenderPassNumber];
    for (TextureBase* texture : resourceUsage.textures) {
        ToBackend(texture)->SynchronizeTextureBeforeUseMTL4(commandContext);
    }
    for (ExternalTextureBase* externalTexture : resourceUsage.externalTextures) {
        for (auto& view : externalTexture->GetTextureViews()) {
            if (view.Get()) {
                ToBackend(view->GetTexture())->SynchronizeTextureBeforeUseMTL4(commandContext);
            }
        }
    }
    DAWN_TRY(LazyClearSyncScopeMTL4(resourceUsage, commandContext));

    if (auto table = resourceUsage.resourceTable) {
        auto writables = GatherWritableTextures(resourceUsage);
        DAWN_TRY(ToBackend(table)->ApplyPendingUpdatesMTL4(commandContext, writables));
    }

    Device* device = ToBackend(GetDevice());

    // Convert multi-draws into Metal indirect command buffers before starting the render pass.
    const IndirectDrawMetadata& indirectMeta = GetIndirectDrawMetadata()[*nextRenderPassNumber];
    const auto& multiDraws = indirectMeta.GetIndirectMultiDraws();
    std::vector<MultiDrawExecutionData> multiDrawExecutions;
    if (!multiDraws.empty()) {
        DAWN_TRY_ASSIGN(multiDrawExecutions,
                        PrepareMultiDrawsMTL4(device, commandContext, multiDraws));
    }

    DAWN_TRY(LazyClearRenderPassAttachments(
        device, cmd, [&](TextureBase* texture, const SubresourceRange& range) {
            return ToBackend(texture)->EnsureSubresourceContentInitializedMTL4(commandContext,
                                                                               range);
        }));

    if (cmd->attachmentState->HasDepthStencilAttachment() &&
        ToBackend(cmd->depthStencilAttachment.view->GetTexture())->ShouldKeepInitialized()) {
        cmd->depthStencilAttachment.depthStoreOp = wgpu::StoreOp::Store;
        cmd->depthStencilAttachment.stencilStoreOp = wgpu::StoreOp::Store;
    }

    NSRef<MTL4RenderPassDescriptor> descriptor = CreateMTL4RenderPassDescriptor(device, cmd);

    id<MTL4RenderCommandEncoder> renderEncoder;
    DAWN_TRY_ASSIGN(renderEncoder, commandContext->BeginRender(descriptor.Get()));

    // Emit all cross-encoder consumer queue barriers required for this render pass sync scope.
    mtl4::TransitionForSyncScope(renderEncoder, commandContext->GetCurrentEncoderId(),
                                 resourceUsage, /*isComputePass=*/false);
    if (!multiDrawExecutions.empty()) {
        // Synchronize against PrepareMultiDrawsMTL4 compute dispatches writing the ICBs.
        mtl4::PendingBarriers icbBarriers;
        icbBarriers.queueAfterStages = mtl4::Metal4Stages::Dispatch;
        icbBarriers.queueBeforeStages = mtl4::Metal4Stages::Vertex;
        icbBarriers.queueDeviceVisible = true;
        mtl4::EmitBarriers(renderEncoder, icbBarriers);
    }

    EmptyOcclusionQueries emptyOcclusionQueries;
    bool didDrawInRenderPass = false;
    DAWN_TRY(
        RecordRenderPassMTL4(commandContext, renderEncoder, cmd,
                             device->IsToggleEnabled(Toggle::MetalFillEmptyOcclusionQueriesWithZero)
                                 ? &emptyOcclusionQueries
                                 : nullptr,
                             multiDrawExecutions, *nextRenderPassNumber, &didDrawInRenderPass));
    commandContext->EndRender();

    // If the render pass issued no draws, Metal 4 render encoders may skip stage timestamp writes;
    // fall back to command-buffer-level writes so empty render passes still produce timestamps.
    if (!didDrawInRenderPass) {
        if (cmd->timestampWrites.beginningOfPassWriteIndex != kQuerySetIndexUndefinedTyped) {
            QuerySet* querySet = ToBackend(cmd->timestampWrites.querySet.Get());
            DAWN_TRY(commandContext->WriteTimestamp(
                querySet->GetCounterHeapMTL4(),
                NSUInteger(querySet->GetCounterHeapIndexMTL4(
                    cmd->timestampWrites.beginningOfPassWriteIndex))));
        }
        if (cmd->timestampWrites.endOfPassWriteIndex != kQuerySetIndexUndefinedTyped) {
            QuerySet* querySet = ToBackend(cmd->timestampWrites.querySet.Get());
            DAWN_TRY(commandContext->WriteTimestamp(
                querySet->GetCounterHeapMTL4(), NSUInteger(querySet->GetCounterHeapIndexMTL4(
                                                    cmd->timestampWrites.endOfPassWriteIndex))));
        }
    }

    for (const auto& [querySet, queryIndex] : emptyOcclusionQueries) {
        id<MTL4ComputeCommandEncoder> computeEnc;
        DAWN_TRY_ASSIGN(computeEnc, commandContext->EnsureCompute());
        [computeEnc fillBuffer:querySet->GetVisibilityBuffer()
                         range:NSMakeRange(ToQueryStorageSize(queryIndex), kSingleQueryStorageSize)
                         value:0u];
    }

    (*nextRenderPassNumber)++;
    return {};
}

MaybeError CommandBuffer::RecordRenderPassMTL4(
    CommandRecordingContextMTL4* commandContext,
    id<MTL4RenderCommandEncoder> encoder,
    BeginRenderPassCmd* renderPassCmd,
    EmptyOcclusionQueries* emptyOcclusionQueries,
    const std::vector<MultiDrawExecutionData>& multiDrawExecutions,
    PassIndex renderPassIndex,
    bool* outDidDraw) {
    Device* device = ToBackend(GetDevice());
    InlineUploadBufferMTL4* uploadBuffer = device->GetInlineUploadBufferMTL4();
    id<MTL4ArgumentTable> vertexArgTable = commandContext->GetVertexArgumentTable();
    id<MTL4ArgumentTable> fragmentArgTable = commandContext->GetFragmentArgumentTable();

    bool enableVertexPulling = device->IsToggleEnabled(Toggle::MetalEnableVertexPulling);
    RenderPipeline* lastPipeline = nullptr;

    uint64_t indexBufferGpuAddress = 0;
    uint64_t indexBufferSize = 0;
    uint64_t indexBufferBaseOffset = 0;
    MTLIndexType indexBufferType = MTLIndexTypeUInt16;
    uint64_t indexFormatSize = 0;

    bool didDrawInCurrentOcclusionQuery = false;
    bool didDrawInRenderPass = false;

    const IndirectDrawMetadata& metadata = GetIndirectDrawMetadata()[renderPassIndex];
    IndirectDrawIndex indirectDrawIndex{0u};
    size_t multiDrawIndex = 0;

    StorageBufferLengthTracker storageBufferLengths{device};
    BindGroupTrackerMTL4 bindGroups(&storageBufferLengths, uploadBuffer);
    ImmediateTrackerMTL4<RenderImmediatesTracker> immediates = {};
    immediates.SetClampFragDepth(0.0, 1.0);

    SetDebugName(device, encoder, "Dawn_MTL4RenderPassEncoder", renderPassCmd->label);

    if (renderPassCmd->timestampWrites.beginningOfPassWriteIndex != kQuerySetIndexUndefinedTyped) {
        QuerySet* querySet = ToBackend(renderPassCmd->timestampWrites.querySet.Get());
        [encoder writeTimestampWithGranularity:MTL4TimestampGranularityPrecise
                                    afterStage:MTLRenderStageVertex
                                      intoHeap:querySet->GetCounterHeapMTL4()
                                       atIndex:NSUInteger(querySet->GetCounterHeapIndexMTL4(
                                                   renderPassCmd->timestampWrites
                                                       .beginningOfPassWriteIndex))];
    }

    auto EncodeRenderBundleCommand = [&](CommandIterator* iter, Command type) -> MaybeError {
        switch (type) {
            case Command::Draw: {
                DrawCmd* draw = iter->NextCommand<DrawCmd>();

                DAWN_TRY(bindGroups.ApplyForRender(vertexArgTable, fragmentArgTable));
                storageBufferLengths.Apply(lastPipeline);
                DAWN_TRY(immediates.ApplyForRender(vertexArgTable, fragmentArgTable,
                                                   &storageBufferLengths, uploadBuffer));

                if (draw->instanceCount != 0) {
                    if (draw->firstInstance == 0) {
                        [encoder drawPrimitives:lastPipeline->GetMTLPrimitiveTopology()
                                    vertexStart:draw->firstVertex
                                    vertexCount:draw->vertexCount
                                  instanceCount:draw->instanceCount];
                    } else {
                        [encoder drawPrimitives:lastPipeline->GetMTLPrimitiveTopology()
                                    vertexStart:draw->firstVertex
                                    vertexCount:draw->vertexCount
                                  instanceCount:draw->instanceCount
                                   baseInstance:draw->firstInstance];
                    }
                    didDrawInCurrentOcclusionQuery = true;
                    didDrawInRenderPass = true;
                }
                break;
            }

            case Command::DrawIndexed: {
                DrawIndexedCmd* draw = iter->NextCommand<DrawIndexedCmd>();

                DAWN_TRY(bindGroups.ApplyForRender(vertexArgTable, fragmentArgTable));
                storageBufferLengths.Apply(lastPipeline);
                DAWN_TRY(immediates.ApplyForRender(vertexArgTable, fragmentArgTable,
                                                   &storageBufferLengths, uploadBuffer));

                if (draw->indexCount != 0 && draw->instanceCount != 0) {
                    const uint64_t byteOffset =
                        indexBufferBaseOffset + draw->firstIndex * indexFormatSize;
                    const uint64_t remainingLength =
                        byteOffset < indexBufferSize ? (indexBufferSize - byteOffset) : 0;
                    const uint64_t indexAddress = indexBufferGpuAddress + byteOffset;

                    if (draw->baseVertex == 0 && draw->firstInstance == 0) {
                        [encoder drawIndexedPrimitives:lastPipeline->GetMTLPrimitiveTopology()
                                            indexCount:draw->indexCount
                                             indexType:indexBufferType
                                           indexBuffer:indexAddress
                                     indexBufferLength:remainingLength
                                         instanceCount:draw->instanceCount];
                    } else {
                        [encoder drawIndexedPrimitives:lastPipeline->GetMTLPrimitiveTopology()
                                            indexCount:draw->indexCount
                                             indexType:indexBufferType
                                           indexBuffer:indexAddress
                                     indexBufferLength:remainingLength
                                         instanceCount:draw->instanceCount
                                            baseVertex:draw->baseVertex
                                          baseInstance:draw->firstInstance];
                    }
                    didDrawInCurrentOcclusionQuery = true;
                    didDrawInRenderPass = true;
                }
                break;
            }

            case Command::DrawIndirect: {
                DrawIndirectCmd* draw = iter->NextCommand<DrawIndirectCmd>();

                DAWN_TRY(bindGroups.ApplyForRender(vertexArgTable, fragmentArgTable));
                storageBufferLengths.Apply(lastPipeline);
                DAWN_TRY(immediates.ApplyForRender(vertexArgTable, fragmentArgTable,
                                                   &storageBufferLengths, uploadBuffer));

                IndirectDrawMetadata::ValidatedIndirectDraw validatedDraw =
                    metadata.GetValidatedIndirectDraw(draw, indirectDrawIndex++);

                Buffer* buffer = ToBackend(validatedDraw.indirectBuffer.Get());
                DAWN_ASSERT(buffer != nullptr);
                buffer->TrackUsage();

                const uint64_t indirectAddress =
                    [buffer->GetMTLBuffer() gpuAddress] + validatedDraw.indirectOffset;
                [encoder drawPrimitives:lastPipeline->GetMTLPrimitiveTopology()
                         indirectBuffer:indirectAddress];
                didDrawInCurrentOcclusionQuery = true;
                didDrawInRenderPass = true;
                break;
            }

            case Command::DrawIndexedIndirect: {
                DrawIndexedIndirectCmd* draw = iter->NextCommand<DrawIndexedIndirectCmd>();

                DAWN_TRY(bindGroups.ApplyForRender(vertexArgTable, fragmentArgTable));
                storageBufferLengths.Apply(lastPipeline);
                DAWN_TRY(immediates.ApplyForRender(vertexArgTable, fragmentArgTable,
                                                   &storageBufferLengths, uploadBuffer));

                IndirectDrawMetadata::ValidatedIndirectDraw validatedDraw =
                    metadata.GetValidatedIndirectDraw(draw, indirectDrawIndex++);

                Buffer* buffer = ToBackend(validatedDraw.indirectBuffer.Get());
                DAWN_ASSERT(buffer != nullptr);
                buffer->TrackUsage();

                const uint64_t remainingLength = indexBufferBaseOffset < indexBufferSize
                                                     ? (indexBufferSize - indexBufferBaseOffset)
                                                     : 0;
                const uint64_t indexAddress = indexBufferGpuAddress + indexBufferBaseOffset;
                const uint64_t indirectAddress =
                    [buffer->GetMTLBuffer() gpuAddress] + validatedDraw.indirectOffset;

                [encoder drawIndexedPrimitives:lastPipeline->GetMTLPrimitiveTopology()
                                     indexType:indexBufferType
                                   indexBuffer:indexAddress
                             indexBufferLength:remainingLength
                                indirectBuffer:indirectAddress];
                didDrawInCurrentOcclusionQuery = true;
                didDrawInRenderPass = true;
                break;
            }

            case Command::MultiDrawIndirect: {
                iter->NextCommand<MultiDrawIndirectCmd>();

                DAWN_TRY(bindGroups.ApplyForRender(vertexArgTable, fragmentArgTable));
                storageBufferLengths.Apply(lastPipeline);
                DAWN_TRY(immediates.ApplyForRender(vertexArgTable, fragmentArgTable,
                                                   &storageBufferLengths, uploadBuffer));

                ExecuteMultiDrawMTL4(multiDrawExecutions[multiDrawIndex], encoder);
                multiDrawIndex++;
                didDrawInCurrentOcclusionQuery = true;
                didDrawInRenderPass = true;
                break;
            }

            case Command::MultiDrawIndexedIndirect: {
                iter->NextCommand<MultiDrawIndexedIndirectCmd>();

                DAWN_TRY(bindGroups.ApplyForRender(vertexArgTable, fragmentArgTable));
                storageBufferLengths.Apply(lastPipeline);
                DAWN_TRY(immediates.ApplyForRender(vertexArgTable, fragmentArgTable,
                                                   &storageBufferLengths, uploadBuffer));

                ExecuteMultiDrawMTL4(multiDrawExecutions[multiDrawIndex], encoder);
                multiDrawIndex++;
                didDrawInCurrentOcclusionQuery = true;
                didDrawInRenderPass = true;
                break;
            }

            case Command::InsertDebugMarker: {
                InsertDebugMarkerCmd* cmd = iter->NextCommand<InsertDebugMarkerCmd>();
                NSRef<NSString> label = NextNSStringMTL4(iter, cmd->length);
                [encoder insertDebugSignpost:label.Get()];
                break;
            }

            case Command::PopDebugGroup: {
                iter->NextCommand<PopDebugGroupCmd>();
                [encoder popDebugGroup];
                break;
            }

            case Command::PushDebugGroup: {
                PushDebugGroupCmd* cmd = iter->NextCommand<PushDebugGroupCmd>();
                NSRef<NSString> label = NextNSStringMTL4(iter, cmd->length);
                [encoder pushDebugGroup:label.Get()];
                break;
            }

            case Command::SetRenderPipeline: {
                SetRenderPipelineCmd* cmd = iter->NextCommand<SetRenderPipelineCmd>();
                RenderPipeline* newPipeline = ToBackend(cmd->pipeline).Get();
                if (newPipeline == lastPipeline) {
                    break;
                }

                bindGroups.OnSetPipeline(newPipeline);
                immediates.OnSetPipeline(newPipeline);
                storageBufferLengths.OnSetPipeline(newPipeline);

                [encoder setDepthStencilState:newPipeline->GetMTLDepthStencilState()];
                [encoder setFrontFacingWinding:newPipeline->GetMTLFrontFace()];
                [encoder setCullMode:newPipeline->GetMTLCullMode()];
                [encoder setDepthBias:static_cast<float>(newPipeline->GetDepthBias())
                           slopeScale:newPipeline->GetDepthBiasSlopeScale()
                                clamp:newPipeline->GetDepthBiasClamp()];

                MTLDepthClipMode clipMode =
                    newPipeline->HasUnclippedDepth() ? MTLDepthClipModeClamp : MTLDepthClipModeClip;
                [encoder setDepthClipMode:clipMode];

                newPipeline->EncodeMTL4(encoder);

                lastPipeline = newPipeline;
                break;
            }

            case Command::SetBindGroup: {
                SetBindGroupCmd* cmd = iter->NextCommand<SetBindGroupCmd>();
                ityp::span<DynamicOffsetsIndex, const BufferDynamicOffset> dynamicOffsets;
                if (cmd->dynamicOffsetCount != DynamicOffsetsIndex{0u}) {
                    dynamicOffsets = iter->NextData<BufferDynamicOffset>(cmd->dynamicOffsetCount);
                }

                bindGroups.OnSetBindGroup(cmd->index, ToBackend(cmd->group.Get()), dynamicOffsets);
                break;
            }

            case Command::SetImmediates: {
                SetImmediatesCmd* cmd = iter->NextCommand<SetImmediatesCmd>();
                DAWN_ASSERT(cmd->size > 0);
                Span<const std::byte> data = iter->NextData<std::byte>(cmd->size);
                immediates.SetImmediates(cmd->offset, data);
                break;
            }

            case Command::SetIndexBuffer: {
                SetIndexBufferCmd* cmd = iter->NextCommand<SetIndexBufferCmd>();
                Buffer* b = ToBackend(cmd->buffer.Get());
                b->TrackUsage();
                indexBufferGpuAddress = [b->GetMTLBuffer() gpuAddress];
                indexBufferSize = cmd->buffer->GetSize();
                indexBufferBaseOffset = cmd->offset;
                indexBufferType = MTLIndexFormatMTL4(cmd->format);
                indexFormatSize = IndexFormatSize(cmd->format);
                break;
            }

            case Command::SetVertexBuffer: {
                SetVertexBufferCmd* cmd = iter->NextCommand<SetVertexBufferCmd>();
                Buffer* buffer = ToBackend(cmd->buffer.Get());
                buffer->TrackUsage();

                if (enableVertexPulling) {
                    uint64_t bindingSize = std::max(4ull, cmd->buffer->GetSize() - cmd->offset);
                    DAWN_ASSERT(cmd->offset + bindingSize <= cmd->buffer->GetAllocatedSize());

                    storageBufferLengths.data[SingleShaderStage::Vertex]
                                             [VertexBufferSlotToLengthArrayIndex(cmd->slot)] =
                        checked_cast<BufferBindingSize32>(bindingSize);
                    storageBufferLengths.dirtyStages |= wgpu::ShaderStage::Vertex;
                }

                const uint64_t vertexGpuAddr = [buffer->GetMTLBuffer() gpuAddress] + cmd->offset;
                const uint32_t mtlIndex = uint32_t{VertexBufferSlotToMetalBufferIndex(cmd->slot)};
                [vertexArgTable setAddress:vertexGpuAddr atIndex:mtlIndex];
                break;
            }

            case Command::SetResourceTable: {
                SetResourceTableCmd* cmd = iter->NextCommand<SetResourceTableCmd>();
                bindGroups.SetResourceTable(ToBackend(cmd->table.Get()));
                break;
            }

            default:
                DAWN_UNREACHABLE();
                break;
        }
        return {};
    };

    Command type;
    while (mCommands.NextCommandId(&type)) {
        switch (type) {
            case Command::EndRenderPass: {
                mCommands.NextCommand<EndRenderPassCmd>();
                if (renderPassCmd->timestampWrites.endOfPassWriteIndex !=
                    kQuerySetIndexUndefinedTyped) {
                    QuerySet* querySet = ToBackend(renderPassCmd->timestampWrites.querySet.Get());
                    [encoder
                        writeTimestampWithGranularity:MTL4TimestampGranularityPrecise
                                           afterStage:MTLRenderStageFragment
                                             intoHeap:querySet->GetCounterHeapMTL4()
                                              atIndex:NSUInteger(querySet->GetCounterHeapIndexMTL4(
                                                          renderPassCmd->timestampWrites
                                                              .endOfPassWriteIndex))];
                }
                if (outDidDraw != nullptr) {
                    *outDidDraw = didDrawInRenderPass;
                }
                UpdateQueryAvailability(renderPassCmd->timestampWrites);
                return {};
            }

            case Command::SetStencilReference: {
                SetStencilReferenceCmd* cmd = mCommands.NextCommand<SetStencilReferenceCmd>();
                [encoder setStencilReferenceValue:cmd->reference];
                break;
            }

            case Command::SetViewport: {
                SetViewportCmd* cmd = mCommands.NextCommand<SetViewportCmd>();
                MTLViewport viewport;
                viewport.originX = double{cmd->x};
                viewport.originY = double{cmd->y};
                viewport.width = double{cmd->width};
                viewport.height = double{cmd->height};
                viewport.znear = double{cmd->minDepth};
                viewport.zfar = double{cmd->maxDepth};

                immediates.SetClampFragDepth(cmd->minDepth, cmd->maxDepth);
                [encoder setViewport:viewport];
                break;
            }

            case Command::SetScissorRect: {
                SetScissorRectCmd* cmd = mCommands.NextCommand<SetScissorRectCmd>();
                MTLScissorRect rect;
                rect.x = cmd->x;
                rect.y = cmd->y;
                rect.width = cmd->width;
                rect.height = cmd->height;
                [encoder setScissorRect:rect];
                break;
            }

            case Command::SetBlendConstant: {
                SetBlendConstantCmd* cmd = mCommands.NextCommand<SetBlendConstantCmd>();
                [encoder setBlendColorRed:static_cast<float>(cmd->color.r)
                                    green:static_cast<float>(cmd->color.g)
                                     blue:static_cast<float>(cmd->color.b)
                                    alpha:static_cast<float>(cmd->color.a)];
                break;
            }

            case Command::ExecuteBundles: {
                ExecuteBundlesCmd* cmd = mCommands.NextCommand<ExecuteBundlesCmd>();
                auto bundles = mCommands.NextData<Ref<RenderBundleBase>>(cmd->count);

                for (const auto& bundle : bundles) {
                    CommandIterator* iter = bundle->GetCommands();
                    iter->Reset();
                    while (iter->NextCommandId(&type)) {
                        DAWN_TRY(EncodeRenderBundleCommand(iter, type));
                    }
                }
                break;
            }

            case Command::BeginOcclusionQuery: {
                BeginOcclusionQueryCmd* cmd = mCommands.NextCommand<BeginOcclusionQueryCmd>();
                [encoder setVisibilityResultMode:MTLVisibilityResultModeBoolean
                                          offset:ToQueryStorageSize(cmd->queryIndex)];
                didDrawInCurrentOcclusionQuery = false;
                break;
            }

            case Command::EndOcclusionQuery: {
                EndOcclusionQueryCmd* cmd = mCommands.NextCommand<EndOcclusionQueryCmd>();
                [encoder setVisibilityResultMode:MTLVisibilityResultModeDisabled
                                          offset:ToQueryStorageSize(cmd->queryIndex)];
                if (emptyOcclusionQueries) {
                    auto key = std::make_pair(ToBackend(renderPassCmd->occlusionQuerySet.Get()),
                                              cmd->queryIndex);
                    if (!didDrawInCurrentOcclusionQuery) {
                        emptyOcclusionQueries->insert(std::move(key));
                    } else {
                        auto it = emptyOcclusionQueries->find(std::move(key));
                        if (it != emptyOcclusionQueries->end()) {
                            emptyOcclusionQueries->erase(it);
                        }
                    }
                }
                UpdateQueryAvailability(cmd);
                break;
            }

            case Command::WriteTimestamp: {
                WriteTimestampCmd* cmd = mCommands.NextCommand<WriteTimestampCmd>();
                QuerySet* querySet = ToBackend(cmd->querySet.Get());
                [encoder writeTimestampWithGranularity:MTL4TimestampGranularityPrecise
                                            afterStage:MTLRenderStageFragment
                                              intoHeap:querySet->GetCounterHeapMTL4()
                                               atIndex:NSUInteger(querySet->GetCounterHeapIndexMTL4(
                                                           cmd->queryIndex))];
                UpdateQueryAvailability(cmd);
                break;
            }

            default: {
                DAWN_TRY(EncodeRenderBundleCommand(&mCommands, type));
                break;
            }
        }
    }

    DAWN_UNREACHABLE();
}

MaybeError CommandBuffer::RecordCopyBufferToBufferMTL4(CommandRecordingContextMTL4* commandContext,
                                                       CopyBufferToBufferCmd* cmd) {
    if (cmd->size == 0) {
        return {};
    }

    Buffer* srcBuffer = ToBackend(cmd->source.Get());
    DAWN_TRY(srcBuffer->EnsureDataInitializedMTL4(commandContext));
    srcBuffer->TrackUsage();

    Buffer* dstBuffer = ToBackend(cmd->destination.Get());
    DAWN_TRY(dstBuffer->EnsureDataInitializedAsDestinationMTL4(commandContext,
                                                               cmd->destinationOffset, cmd->size));
    dstBuffer->TrackUsage();

    id<MTL4ComputeCommandEncoder> encoder;
    DAWN_TRY_ASSIGN(encoder, commandContext->EnsureCompute());
    mtl4::TransitionBufferForCopy(encoder, commandContext->GetCurrentEncoderId(), srcBuffer,
                                  /*isWrite=*/false);
    mtl4::TransitionBufferForCopy(encoder, commandContext->GetCurrentEncoderId(), dstBuffer,
                                  /*isWrite=*/true);

    [encoder copyFromBuffer:srcBuffer->GetMTLBuffer()
               sourceOffset:cmd->sourceOffset
                   toBuffer:dstBuffer->GetMTLBuffer()
          destinationOffset:cmd->destinationOffset
                       size:cmd->size];
    return {};
}

MaybeError CommandBuffer::RecordCopyBufferToTextureMTL4(CommandRecordingContextMTL4* commandContext,
                                                        CopyBufferToTextureCmd* cmd) {
    if (cmd->copySize.IsEmpty()) {
        return {};
    }

    auto& src = cmd->source;
    auto& dst = cmd->destination;
    auto& copySize = cmd->copySize;
    Buffer* buffer = ToBackend(src.buffer.Get());
    Texture* texture = ToBackend(dst.texture.Get());
    const TypedTexelBlockInfo& blockInfo = GetBlockInfo(dst);

    DAWN_TRY(buffer->EnsureDataInitializedMTL4(commandContext));
    DAWN_TRY(EnsureDestinationTextureInitializedMTL4(commandContext, texture, dst,
                                                     copySize.ToExtent3D()));

    buffer->TrackUsage();
    texture->SynchronizeTextureBeforeUseMTL4(commandContext);

    id<MTL4ComputeCommandEncoder> encoder;
    DAWN_TRY_ASSIGN(encoder, commandContext->EnsureCompute());
    mtl4::TransitionBufferForCopy(encoder, commandContext->GetCurrentEncoderId(), buffer,
                                  /*isWrite=*/false);
    mtl4::TransitionTextureForCopy(encoder, commandContext->GetCurrentEncoderId(), texture,
                                   GetSubresourcesAffectedByCopy(dst, copySize),
                                   /*isWrite=*/true);

    return metal::RecordCopyBufferToTextureMTL4(
        commandContext, buffer->GetMTLBuffer(), buffer->GetSize(), src.offset, src.blocksPerRow,
        src.rowsPerImage, texture, dst.mipLevel, blockInfo.ToBlock(dst.origin), dst.aspect,
        blockInfo.ToBlock(copySize));
}

MaybeError CommandBuffer::RecordCopyTextureToBufferMTL4(CommandRecordingContextMTL4* commandContext,
                                                        CopyTextureToBufferCmd* cmd) {
    if (cmd->copySize.IsEmpty()) {
        return {};
    }

    auto& src = cmd->source;
    auto& dst = cmd->destination;
    auto& copySize = cmd->copySize;
    Texture* texture = ToBackend(src.texture.Get());
    Buffer* buffer = ToBackend(dst.buffer.Get());
    const TypedTexelBlockInfo& blockInfo = GetBlockInfo(src);

    DAWN_TRY(buffer->EnsureDataInitializedAsDestinationMTL4(commandContext, cmd));

    texture->SynchronizeTextureBeforeUseMTL4(commandContext);
    SubresourceRange srcRange = GetSubresourcesAffectedByCopy(src, copySize);
    DAWN_TRY(texture->EnsureSubresourceContentInitializedMTL4(commandContext, srcRange));
    buffer->TrackUsage();

    id<MTL4ComputeCommandEncoder> encoder;
    DAWN_TRY_ASSIGN(encoder, commandContext->EnsureCompute());
    mtl4::TransitionTextureForCopy(encoder, commandContext->GetCurrentEncoderId(), texture,
                                   srcRange, /*isWrite=*/false);
    mtl4::TransitionBufferForCopy(encoder, commandContext->GetCurrentEncoderId(), buffer,
                                  /*isWrite=*/true);

    TextureBufferCopySplit splitCopies = ComputeTextureBufferCopySplit(
        texture, src.mipLevel, blockInfo.ToBlock(src.origin), blockInfo.ToBlock(copySize),
        buffer->GetSize(), dst.offset, dst.blocksPerRow, dst.rowsPerImage, src.aspect);

    for (const auto& copyInfo : splitCopies) {
        MTLBlitOption blitOption = texture->ComputeMTLBlitOption(src.aspect);
        uint64_t bufferOffset = copyInfo.bufferOffset;

        switch (texture->GetDimension()) {
            case wgpu::TextureDimension::Undefined:
                DAWN_UNREACHABLE();
            case wgpu::TextureDimension::e1D: {
                [encoder copyFromTexture:texture->GetMTLTexture(src.aspect)
                                 sourceSlice:0
                                 sourceLevel:src.mipLevel
                                sourceOrigin:ToMTLOrigin(copyInfo.textureOrigin)
                                  sourceSize:ToMTLSize(copyInfo.copyExtent.width)
                                    toBuffer:buffer->GetMTLBuffer()
                           destinationOffset:bufferOffset
                      destinationBytesPerRow:copyInfo.bytesPerRow
                    destinationBytesPerImage:copyInfo.bytesPerImage
                                     options:blitOption];
                break;
            }
            case wgpu::TextureDimension::e2D: {
                const MTLOrigin textureOrigin = ToMTLOrigin(
                    {copyInfo.textureOrigin.x, copyInfo.textureOrigin.y, TexelCount(0u)});
                const MTLSize copyExtent = ToMTLSize(
                    {copyInfo.copyExtent.width, copyInfo.copyExtent.height, TexelCount(1u)});

                for (TexelCount z = copyInfo.textureOrigin.z;
                     z < copyInfo.textureOrigin.z + copyInfo.copyExtent.depthOrArrayLayers; ++z) {
                    [encoder copyFromTexture:texture->GetMTLTexture(src.aspect)
                                     sourceSlice:dchecked_cast<uint32_t>(z)
                                     sourceLevel:src.mipLevel
                                    sourceOrigin:textureOrigin
                                      sourceSize:copyExtent
                                        toBuffer:buffer->GetMTLBuffer()
                               destinationOffset:bufferOffset
                          destinationBytesPerRow:copyInfo.bytesPerRow
                        destinationBytesPerImage:copyInfo.bytesPerImage
                                         options:blitOption];
                    bufferOffset += copyInfo.bytesPerImage;
                }
                break;
            }
            case wgpu::TextureDimension::e3D: {
                [encoder copyFromTexture:texture->GetMTLTexture(src.aspect)
                                 sourceSlice:0
                                 sourceLevel:src.mipLevel
                                sourceOrigin:ToMTLOrigin(copyInfo.textureOrigin)
                                  sourceSize:ToMTLSize(copyInfo.copyExtent)
                                    toBuffer:buffer->GetMTLBuffer()
                           destinationOffset:bufferOffset
                      destinationBytesPerRow:copyInfo.bytesPerRow
                    destinationBytesPerImage:copyInfo.bytesPerImage
                                     options:blitOption];
                break;
            }
        }
    }
    return {};
}

MaybeError CommandBuffer::RecordCopyTextureToTextureMTL4(
    CommandRecordingContextMTL4* commandContext,
    CopyTextureToTextureCmd* cmd) {
    if (cmd->copySize.IsEmpty()) {
        return {};
    }

    Device* device = ToBackend(GetDevice());
    Texture* srcTexture = ToBackend(cmd->source.texture.Get());
    Texture* dstTexture = ToBackend(cmd->destination.texture.Get());

    srcTexture->SynchronizeTextureBeforeUseMTL4(commandContext);
    dstTexture->SynchronizeTextureBeforeUseMTL4(commandContext);
    SubresourceRange srcRange = GetSubresourcesAffectedByCopy(cmd->source, cmd->copySize);
    SubresourceRange dstRange = GetSubresourcesAffectedByCopy(cmd->destination, cmd->copySize);
    DAWN_TRY(srcTexture->EnsureSubresourceContentInitializedMTL4(commandContext, srcRange));
    DAWN_TRY(EnsureDestinationTextureInitializedMTL4(commandContext, dstTexture, cmd->destination,
                                                     cmd->copySize.ToExtent3D()));

    id<MTL4ComputeCommandEncoder> encoder;
    DAWN_TRY_ASSIGN(encoder, commandContext->EnsureCompute());
    mtl4::TransitionTextureForCopy(encoder, commandContext->GetCurrentEncoderId(), srcTexture,
                                   srcRange, /*isWrite=*/false);
    mtl4::TransitionTextureForCopy(encoder, commandContext->GetCurrentEncoderId(), dstTexture,
                                   dstRange, /*isWrite=*/true);

    const MTLSize sizeOneSlice = MTLSizeMake(dchecked_cast<uint32_t>(cmd->copySize.width),
                                             dchecked_cast<uint32_t>(cmd->copySize.height), 1);

    uint32_t sourceLayer = 0;
    uint32_t sourceOriginZ = 0;
    uint32_t destinationLayer = 0;
    uint32_t destinationOriginZ = 0;

    uint32_t* sourceZPtr =
        (srcTexture->GetDimension() == wgpu::TextureDimension::e2D) ? &sourceLayer : &sourceOriginZ;
    uint32_t* destinationZPtr = (dstTexture->GetDimension() == wgpu::TextureDimension::e2D)
                                    ? &destinationLayer
                                    : &destinationOriginZ;

    NSPRef<id<MTLTexture>> dstTextureView =
        dstTexture->CreateFormatView(srcTexture->GetFormat().format);
    if (dstTextureView.Get() != dstTexture->GetMTLTexture(cmd->destination.aspect)) {
        // Keep the ephemeral format-reinterpreted texture view alive until GPU execution finishes
        // because MTL4CommandBuffer uses unretained references.
        device->GetFencedReferencer().RefUntilUnused(dstTextureView.Get());
    }

    for (TexelCount z{0u}; z < cmd->copySize.depthOrArrayLayers; ++z) {
        *sourceZPtr = dchecked_cast<uint32_t>(cmd->source.origin.z + z);
        *destinationZPtr = dchecked_cast<uint32_t>(cmd->destination.origin.z + z);

        [encoder copyFromTexture:srcTexture->GetMTLTexture(cmd->source.aspect)
                     sourceSlice:sourceLayer
                     sourceLevel:cmd->source.mipLevel
                    sourceOrigin:MTLOriginMake(dchecked_cast<uint32_t>(cmd->source.origin.x),
                                               dchecked_cast<uint32_t>(cmd->source.origin.y),
                                               sourceOriginZ)
                      sourceSize:sizeOneSlice
                       toTexture:dstTextureView.Get()
                destinationSlice:destinationLayer
                destinationLevel:cmd->destination.mipLevel
               destinationOrigin:MTLOriginMake(dchecked_cast<uint32_t>(cmd->destination.origin.x),
                                               dchecked_cast<uint32_t>(cmd->destination.origin.y),
                                               destinationOriginZ)];
    }
    return {};
}

MaybeError CommandBuffer::RecordClearBufferMTL4(CommandRecordingContextMTL4* commandContext,
                                                ClearBufferCmd* cmd) {
    if (cmd->size == 0) {
        return {};
    }

    Buffer* dstBuffer = ToBackend(cmd->buffer.Get());
    bool clearedToZero = false;
    DAWN_TRY_ASSIGN(clearedToZero, dstBuffer->EnsureDataInitializedAsDestinationMTL4(
                                       commandContext, cmd->offset, cmd->size));

    if (!clearedToZero) {
        dstBuffer->TrackUsage();
        id<MTL4ComputeCommandEncoder> encoder;
        DAWN_TRY_ASSIGN(encoder, commandContext->EnsureCompute());
        mtl4::TransitionBufferForCopy(encoder, commandContext->GetCurrentEncoderId(), dstBuffer,
                                      /*isWrite=*/true);
        [encoder fillBuffer:dstBuffer->GetMTLBuffer()
                      range:NSMakeRange(cmd->offset, cmd->size)
                      value:0u];
    }
    return {};
}

MaybeError CommandBuffer::RecordResolveQuerySetMTL4(CommandRecordingContextMTL4* commandContext,
                                                    ResolveQuerySetCmd* cmd) {
    if (cmd->queryCount == QueryIndex{0u}) {
        return {};
    }

    QuerySet* querySet = ToBackend(cmd->querySet.Get());
    Buffer* destination = ToBackend(cmd->destination.Get());

    DAWN_TRY(destination->EnsureDataInitializedAsDestinationMTL4(
        commandContext, cmd->destinationOffset, ToQueryStorageSize(cmd->queryCount)));

    if (querySet->GetQueryType() == wgpu::QueryType::Occlusion) {
        destination->TrackUsage();
        id<MTL4ComputeCommandEncoder> encoder;
        DAWN_TRY_ASSIGN(encoder, commandContext->EnsureCompute());
        // Synchronize against prior render pass fragment visibility writes before copying.
        mtl4::PendingBarriers visBarriers;
        visBarriers.queueAfterStages = mtl4::Metal4Stages::Fragment;
        visBarriers.queueBeforeStages = mtl4::Metal4Stages::Blit;
        visBarriers.queueDeviceVisible = true;
        mtl4::EmitBarriers(encoder, visBarriers);
        mtl4::TransitionBufferForCopy(encoder, commandContext->GetCurrentEncoderId(), destination,
                                      /*isWrite=*/true);

        [encoder copyFromBuffer:querySet->GetVisibilityBuffer()
                   sourceOffset:NSUInteger(ToQueryStorageSize(cmd->firstQuery))
                       toBuffer:destination->GetMTLBuffer()
              destinationOffset:NSUInteger(cmd->destinationOffset)
                           size:NSUInteger(ToQueryStorageSize(cmd->queryCount))];
        return {};
    }

    destination->TrackUsage();
    const NSUInteger firstIndex = NSUInteger(querySet->GetCounterHeapIndexMTL4(cmd->firstQuery));
    const NSUInteger queryCount = NSUInteger(uint32_t{cmd->queryCount});
    const uint64_t destGpuAddr = [destination->GetMTLBuffer() gpuAddress] + cmd->destinationOffset;
    const uint64_t destLength = ToQueryStorageSize(cmd->queryCount);

    DAWN_TRY(commandContext->ResolveCounterHeap(querySet->GetCounterHeapMTL4(),
                                                NSMakeRange(firstIndex, queryCount),
                                                MTL4BufferRangeMake(destGpuAddr, destLength)));

    // Record the resolve write in the destination buffer's barrier state so subsequent reads or
    // writes emit the required synchronization.
    mtl4::PendingBarriers unusedBarriers;
    mtl4::TransitionResourceSyncState(&destination->GetSyncStateMTL4(),
                                      commandContext->ReserveEncoderId(), mtl4::Metal4Stages::None,
                                      mtl4::Metal4Stages::Blit, &unusedBarriers);
    return {};
}

MaybeError CommandBuffer::RecordWriteBufferMTL4(CommandRecordingContextMTL4* commandContext,
                                                WriteBufferCmd* cmd) {
    const uint64_t offset = cmd->offset;
    Span<const std::byte> data = mCommands.NextData<std::byte>(cmd->size);

    if (data.empty()) {
        return {};
    }

    Buffer* dstBuffer = ToBackend(cmd->buffer.Get());
    Device* device = ToBackend(GetDevice());

    DAWN_TRY(device->GetDynamicUploader()->WithUploadReservation(
        data.size(), kCopyBufferToBufferOffsetAlignment,
        [&](UploadReservation reservation) -> MaybeError {
            reservation.mappedData.CopyFrom(data);
            DAWN_TRY(dstBuffer->EnsureDataInitializedAsDestinationMTL4(commandContext, offset,
                                                                       data.size()));

            Buffer* srcBuffer = ToBackend(reservation.buffer);
            dstBuffer->TrackUsage();

            id<MTL4ComputeCommandEncoder> encoder;
            DAWN_TRY_ASSIGN(encoder, commandContext->EnsureCompute());
            mtl4::TransitionBufferForCopy(encoder, commandContext->GetCurrentEncoderId(), srcBuffer,
                                          /*isWrite=*/false);
            mtl4::TransitionBufferForCopy(encoder, commandContext->GetCurrentEncoderId(), dstBuffer,
                                          /*isWrite=*/true);

            [encoder copyFromBuffer:srcBuffer->GetMTLBuffer()
                       sourceOffset:reservation.offsetInBuffer
                           toBuffer:dstBuffer->GetMTLBuffer()
                  destinationOffset:offset
                               size:data.size()];
            return {};
        }));
    return {};
}

}  // namespace dawn::native::metal

#endif  // DAWN_METAL4_ENABLED
