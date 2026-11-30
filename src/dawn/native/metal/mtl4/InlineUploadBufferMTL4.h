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

#ifndef SRC_DAWN_NATIVE_METAL_MTL4_INLINEUPLOADBUFFERMTL4_H_
#define SRC_DAWN_NATIVE_METAL_MTL4_INLINEUPLOADBUFFERMTL4_H_

#import <Metal/Metal.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "partition_alloc/pointers/raw_ptr.h"
#include "src/dawn/common/MutexProtected.h"
#include "src/dawn/common/NSRef.h"
#include "src/dawn/common/SerialQueue.h"
#include "src/dawn/common/Span.h"
#include "src/dawn/native/Error.h"
#include "src/dawn/native/ExecutionQueue.h"
#include "src/dawn/native/IntegerTypes.h"
#include "src/dawn/native/metal/mtl4/Metal4Availability.h"

namespace dawn::native::metal {

class Device;

#if DAWN_METAL4_ENABLED

// Sub-allocates short-lived shared MTLBuffer slabs to replace Metal 3's set*Bytes: methods, which
// were removed in Metal 4. Returns a resident MTLGPUAddress bound directly into MTL4ArgumentTable.
class InlineUploadBufferMTL4 final : public ExecutionQueueBase::SerialProcessor {
  public:
    explicit InlineUploadBufferMTL4(Device* device);
    ~InlineUploadBufferMTL4() override;

    struct Allocation {
        id<MTLBuffer> buffer = nil;
        size_t offset = 0;
        void* mappedPtr = nullptr;
        uint64_t gpuAddress = 0;
    };

    // Sub-allocates `size` bytes aligned to `alignment` (power of 2) from a shared resident slab.
    // Valid until `FinishSubmission` + GPU completion of that serial.
    ResultOrError<Allocation> AllocateRegion(size_t size, size_t alignment = 16);

    // Copies `data` into a shared resident buffer slab aligned to `alignment` (power of 2) and
    // returns its MTLGPUAddress. Valid until `FinishSubmission` + GPU completion of that serial.
    ResultOrError<uint64_t> Allocate(Span<const std::byte> data, size_t alignment = 16);

    // Seals all slabs touched during the current pending submission so they will be recycled once
    // `serial` finishes executing on the GPU.
    void FinishSubmission(ExecutionSerial serial);

    // Releases all cached slabs and unregisters them from ResidencyManagerMTL4 during device
    // destruction.
    void Destroy();

    // ExecutionQueueBase::SerialProcessor API.
    void UpdateCompletedSerialTo(ExecutionSerial completedSerial) override;

  private:
    struct Slab {
        NSPRef<id<MTLBuffer>> buffer;
        void* mappedPtr = nullptr;
        uint64_t gpuAddress = 0;
        size_t size = 0;
    };

    ResultOrError<Slab> CreateSlab(size_t size);

    raw_ptr<Device> mDevice = nullptr;

    struct State {
        std::optional<Slab> currentSlab;
        size_t currentOffset = 0;
        std::vector<Slab> usedSlabs;
        std::vector<Slab> freeSlabs;
        SerialQueue<ExecutionSerial, Slab> inFlightSlabs;
        ExecutionSerial completedSerial = kBeginningOfGPUTime;
    };
    MutexProtected<State> mState;
};

#endif  // DAWN_METAL4_ENABLED

}  // namespace dawn::native::metal

#endif  // SRC_DAWN_NATIVE_METAL_MTL4_INLINEUPLOADBUFFERMTL4_H_
