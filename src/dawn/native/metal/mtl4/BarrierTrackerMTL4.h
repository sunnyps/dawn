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

#ifndef SRC_DAWN_NATIVE_METAL_MTL4_BARRIERTRACKERMTL4_H_
#define SRC_DAWN_NATIVE_METAL_MTL4_BARRIERTRACKERMTL4_H_

#import <Metal/Metal.h>

#include <cstdint>

#include "src/dawn/native/PassResourceUsage.h"
#include "src/dawn/native/Subresource.h"
#include "src/dawn/native/metal/mtl4/BarrierStateMTL4.h"
#include "src/dawn/native/metal/mtl4/Metal4Availability.h"

namespace dawn::native::metal {

class Buffer;
class Texture;

#if DAWN_METAL4_ENABLED

namespace mtl4 {

// Converts platform-independent Metal4Stages bitmask to Metal's MTLStages.
DAWN_METAL4_API_AVAILABLE MTLStages ToMTLStages(Metal4Stages stages);

// Emits any accumulated intra-encoder and consumer-queue barriers onto `encoder`.
DAWN_METAL4_API_AVAILABLE void EmitBarriers(id<MTL4CommandEncoder> encoder,
                                            const PendingBarriers& barriers);

// Transitions a single buffer for arbitrary stage reads/writes and emits required barriers.
DAWN_METAL4_API_AVAILABLE void TransitionBufferForStages(id<MTL4CommandEncoder> encoder,
                                                         uint64_t encoderId,
                                                         Buffer* buffer,
                                                         Metal4Stages readStages,
                                                         Metal4Stages writeStages);

// Transitions a buffer for a blit copy/clear operation (MTLStageBlit).
DAWN_METAL4_API_AVAILABLE void TransitionBufferForCopy(id<MTL4CommandEncoder> encoder,
                                                       uint64_t encoderId,
                                                       Buffer* buffer,
                                                       bool isWrite);

// Transitions a texture subresource range for a blit copy operation (MTLStageBlit).
DAWN_METAL4_API_AVAILABLE void TransitionTextureForCopy(id<MTL4CommandEncoder> encoder,
                                                        uint64_t encoderId,
                                                        Texture* texture,
                                                        const SubresourceRange& range,
                                                        bool isWrite);

// Transitions all buffers and textures in a Dawn synchronization scope (compute dispatch or
// render pass) and emits coalesced intra-encoder and consumer-queue barriers onto `encoder`.
DAWN_METAL4_API_AVAILABLE void TransitionForSyncScope(id<MTL4CommandEncoder> encoder,
                                                      uint64_t encoderId,
                                                      const SyncScopeResourceUsage& scope,
                                                      bool isComputePass);

}  // namespace mtl4

#endif  // DAWN_METAL4_ENABLED

}  // namespace dawn::native::metal

#endif  // SRC_DAWN_NATIVE_METAL_MTL4_BARRIERTRACKERMTL4_H_
