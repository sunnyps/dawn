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

#ifndef SRC_DAWN_NATIVE_METAL_MTL4_COUNTERHEAPALLOCATORMTL4_H_
#define SRC_DAWN_NATIVE_METAL_MTL4_COUNTERHEAPALLOCATORMTL4_H_

#import <Metal/Metal.h>

#include <cstdint>
#include <vector>

#include "partition_alloc/pointers/raw_ptr.h"
#include "src/dawn/common/NSRef.h"
#include "src/dawn/native/Error.h"
#include "src/dawn/native/IntegerTypes.h"
#include "src/dawn/native/metal/mtl4/Metal4Availability.h"

namespace dawn::native::metal {

class Device;

#if DAWN_METAL4_ENABLED

// Creates a timestamp MTL4CounterHeap with `count` entries (clamped to >= 1) and assigns `label`.
DAWN_METAL4_API_AVAILABLE ResultOrError<NSPRef<id<MTL4CounterHeap>>>
CreateTimestampCounterHeapMTL4(Device* device, NSString* label, QueryIndex count);

// Pools large MTL4CounterHeap allocations and sub-allocates contiguous slices for timestamp
// QuerySets. Apple Silicon drivers enforce a strict 32-counter-heap per-process limit in Metal 4
// (matching Metal 3's 32-MTLCounterSampleBuffer limit), so pooling avoids OOM failures when
// applications create many small timestamp QuerySets.
class CounterHeapAllocatorMTL4 {
  public:
    struct Allocation {
        // Stored as type-erased `id` so owning classes do not require class-level availability
        // annotations on macOS/iOS deployment targets older than 26.0.
        id heap = nil;
        uint32_t baseIndex = 0;

        DAWN_METAL4_API_AVAILABLE id<MTL4CounterHeap> GetHeap() const { return heap; }
    };

    explicit CounterHeapAllocatorMTL4(Device* device);
    ~CounterHeapAllocatorMTL4();

    DAWN_METAL4_API_AVAILABLE ResultOrError<Allocation> Allocate(uint32_t count);
    void Deallocate(const Allocation& allocation, uint32_t count);

  private:
    struct PoolHeap {
        NSPRef<id> heap;
        std::vector<bool> occupied;
        uint32_t occupiedCount = 0;
    };

    raw_ptr<Device> mDevice;
    std::vector<PoolHeap> mPool;
};

#endif  // DAWN_METAL4_ENABLED

}  // namespace dawn::native::metal

#endif  // SRC_DAWN_NATIVE_METAL_MTL4_COUNTERHEAPALLOCATORMTL4_H_
