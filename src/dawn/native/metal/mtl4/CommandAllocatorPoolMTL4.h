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

#ifndef SRC_DAWN_NATIVE_METAL_MTL4_COMMANDALLOCATORPOOLMTL4_H_
#define SRC_DAWN_NATIVE_METAL_MTL4_COMMANDALLOCATORPOOLMTL4_H_

#import <Metal/Metal.h>

#include <vector>

#include "partition_alloc/pointers/raw_ptr.h"
#include "src/dawn/common/MutexProtected.h"
#include "src/dawn/common/NSRef.h"
#include "src/dawn/common/SerialQueue.h"
#include "src/dawn/native/Error.h"
#include "src/dawn/native/ExecutionQueue.h"
#include "src/dawn/native/IntegerTypes.h"
#include "src/dawn/native/metal/mtl4/Metal4Availability.h"

namespace dawn::native::metal {

class Device;

#if DAWN_METAL4_ENABLED

// Pools reusable MTL4CommandAllocator and MTL4CommandBuffer instances keyed by ExecutionSerial.
// Allocators cannot be reset until GPU execution of the command buffers backed by them completes.
class CommandAllocatorPoolMTL4 final : public ExecutionQueueBase::SerialProcessor {
  public:
    explicit CommandAllocatorPoolMTL4(Device* device);
    ~CommandAllocatorPoolMTL4() override;

    // Acquires a reset MTL4CommandAllocator ready to back a new MTL4CommandBuffer.
    DAWN_METAL4_API_AVAILABLE ResultOrError<NSPRef<id<MTL4CommandAllocator>>> AcquireAllocator();

    // Acquires a reusable MTL4CommandBuffer.
    DAWN_METAL4_API_AVAILABLE ResultOrError<NSPRef<id<MTL4CommandBuffer>>> AcquireCommandBuffer();

    // Returns an in-flight allocator and command buffer to be recycled after `serial` completes.
    DAWN_METAL4_API_AVAILABLE void ReleaseAfterSerial(NSPRef<id<MTL4CommandAllocator>> allocator,
                                                      NSPRef<id<MTL4CommandBuffer>> commandBuffer,
                                                      ExecutionSerial serial);

    // Returns an unused allocator/command buffer immediately without waiting for GPU completion.
    DAWN_METAL4_API_AVAILABLE void RecycleUnused(NSPRef<id<MTL4CommandAllocator>> allocator,
                                                 NSPRef<id<MTL4CommandBuffer>> commandBuffer);

    // ExecutionQueueBase::SerialProcessor API.
    void UpdateCompletedSerialTo(ExecutionSerial completedSerial) override;

  private:
    raw_ptr<Device> mDevice = nullptr;

    struct InFlightEntry {
        NSPRef<id> allocator;
        NSPRef<id> commandBuffer;
    };

    struct State {
        std::vector<NSPRef<id>> freeAllocators;
        std::vector<NSPRef<id>> freeCommandBuffers;
        SerialQueue<ExecutionSerial, InFlightEntry> inFlight;
        ExecutionSerial completedSerial = kBeginningOfGPUTime;
    };
    MutexProtected<State> mState;
};

#endif  // DAWN_METAL4_ENABLED

}  // namespace dawn::native::metal

#endif  // SRC_DAWN_NATIVE_METAL_MTL4_COMMANDALLOCATORPOOLMTL4_H_
