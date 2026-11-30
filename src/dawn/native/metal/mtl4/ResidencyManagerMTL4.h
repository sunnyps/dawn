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

#ifndef SRC_DAWN_NATIVE_METAL_MTL4_RESIDENCYMANAGERMTL4_H_
#define SRC_DAWN_NATIVE_METAL_MTL4_RESIDENCYMANAGERMTL4_H_

#import <Metal/Metal.h>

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

// Manages a persistent device-wide MTLResidencySet attached to the MTL4CommandQueue.
// Metal 4 command buffers use unretained references and encoders do not support useResource:, so
// every GPU allocation (buffers, textures, argument buffers, ICBs, counter heaps) is added here at
// creation and deferred-removed once its last-used ExecutionSerial completes on the GPU.
class ResidencyManagerMTL4 final : public ExecutionQueueBase::SerialProcessor {
  public:
    DAWN_METAL4_API_AVAILABLE static ResultOrError<Ref<ResidencyManagerMTL4>> Create(
        Device* device);

    explicit ResidencyManagerMTL4(Device* device);
    ~ResidencyManagerMTL4() override;

    // Adds an allocation to the persistent residency set (thread-safe).
    DAWN_METAL4_API_AVAILABLE void AddAllocation(id<MTLAllocation> allocation);

    // Defers removal (and keeps a strong NSPRef alive) until the pending GPU serial completes.
    DAWN_METAL4_API_AVAILABLE void RemoveAllocationDeferred(id<MTLAllocation> allocation);

    // Commits staged add/remove updates to the underlying MTLResidencySet if dirty.
    // Must be called before MTL4CommandQueue::commit:count:options:.
    DAWN_METAL4_API_AVAILABLE void CommitIfDirty();

    DAWN_METAL4_API_AVAILABLE id<MTLResidencySet> GetMTLResidencySet() const;

    // ExecutionQueueBase::SerialProcessor API.
    void UpdateCompletedSerialTo(ExecutionSerial completedSerial) override;

  private:
    DAWN_METAL4_API_AVAILABLE MaybeError Initialize();

    raw_ptr<Device> mDevice = nullptr;

    struct State {
        // Stored as type-erased `id` so this class does not require class-level API_AVAILABLE.
        NSPRef<id> residencySet;
        SerialQueue<ExecutionSerial, NSPRef<id>> pendingRemovals;
        ExecutionSerial completedSerial = kBeginningOfGPUTime;
        bool dirty = false;
    };
    MutexProtected<State> mState;
};

#endif  // DAWN_METAL4_ENABLED

}  // namespace dawn::native::metal

#endif  // SRC_DAWN_NATIVE_METAL_MTL4_RESIDENCYMANAGERMTL4_H_
