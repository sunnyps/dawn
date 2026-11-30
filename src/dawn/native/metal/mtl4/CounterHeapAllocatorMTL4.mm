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

#include "src/dawn/native/metal/mtl4/CounterHeapAllocatorMTL4.h"

#if DAWN_METAL4_ENABLED

#include <algorithm>
#include <string>
#include <utility>

#include "src/dawn/native/metal/DeviceMTL.h"
#include "src/dawn/native/metal/FencedReferencer.h"
#include "src/dawn/native/metal/UtilsMetal.h"

namespace dawn::native::metal {

namespace {
constexpr uint32_t kDefaultPooledCounterHeapSize = 4096u;
}  // namespace

ResultOrError<NSPRef<id<MTL4CounterHeap>>> CreateTimestampCounterHeapMTL4(Device* device,
                                                                          NSString* label,
                                                                          QueryIndex count) {
    @autoreleasepool {
        NSRef<MTL4CounterHeapDescriptor> descriptorRef =
            AcquireNSRef([[MTL4CounterHeapDescriptor alloc] init]);
        MTL4CounterHeapDescriptor* descriptor = descriptorRef.Get();
        descriptor.type = MTL4CounterHeapTypeTimestamp;
        descriptor.count = NSUInteger{std::max(count, QueryIndex(1u))};

        NSError* error = nil;
        NSPRef<id<MTL4CounterHeap>> heap =
            AcquireNSPRef([device->GetMTLDevice() newCounterHeapWithDescriptor:descriptor
                                                                         error:&error]);
        if (error != nil || heap == nil) {
            return DAWN_OUT_OF_MEMORY_ERROR(
                std::string("Error creating Metal 4 timestamp counter heap: ") +
                (error != nil ? [error.localizedDescription UTF8String] : "unknown error"));
        }

        (*heap).label = label;
        return heap;
    }
}

CounterHeapAllocatorMTL4::CounterHeapAllocatorMTL4(Device* device) : mDevice(device) {}

CounterHeapAllocatorMTL4::~CounterHeapAllocatorMTL4() {
    mPool.clear();
}

ResultOrError<CounterHeapAllocatorMTL4::Allocation> CounterHeapAllocatorMTL4::Allocate(
    uint32_t count) {
    const uint32_t allocCount = std::max(count, 1u);

    // Try to find an existing pooled heap with a contiguous block of `allocCount` free entries.
    for (auto& poolHeap : mPool) {
        uint32_t run = 0;
        for (uint32_t i = 0; i < poolHeap.occupied.size(); ++i) {
            if (!poolHeap.occupied[i]) {
                run++;
                if (run == allocCount) {
                    uint32_t firstIndex = i - allocCount + 1;
                    for (uint32_t j = 0; j < allocCount; ++j) {
                        poolHeap.occupied[firstIndex + j] = true;
                    }
                    poolHeap.occupiedCount += allocCount;
                    return Allocation{poolHeap.heap.Get(), firstIndex};
                }
            } else {
                run = 0;
            }
        }
    }

    // Allocate a new pooled counter heap.
    const uint32_t poolHeapSize = std::max(allocCount, kDefaultPooledCounterHeapSize);
    NSRef<NSString> label =
        MakeDebugName(mDevice.get(), "Dawn_QuerySet_MTL4TimestampCounterHeap", "Pooled");

    NSPRef<id<MTL4CounterHeap>> newHeap;
    DAWN_TRY_ASSIGN(newHeap, CreateTimestampCounterHeapMTL4(mDevice.get(), label.Get(),
                                                            QueryIndex(poolHeapSize)));

    PoolHeap poolHeap;
    poolHeap.heap = newHeap.Get();
    poolHeap.occupied.resize(poolHeapSize, false);
    poolHeap.occupiedCount = allocCount;
    for (uint32_t j = 0; j < allocCount; ++j) {
        poolHeap.occupied[j] = true;
    }

    id rawHeap = poolHeap.heap.Get();
    mPool.push_back(std::move(poolHeap));
    return Allocation{rawHeap, 0};
}

void CounterHeapAllocatorMTL4::Deallocate(const Allocation& allocation, uint32_t count) {
    const uint32_t allocCount = std::max(count, 1u);
    for (auto it = mPool.begin(); it != mPool.end(); ++it) {
        if (it->heap.Get() == allocation.heap) {
            for (uint32_t i = 0; i < allocCount; ++i) {
                it->occupied[allocation.baseIndex + i] = false;
            }

            it->occupiedCount -= allocCount;
            if (it->occupiedCount == 0) {
                // Keep the heap alive until any in-flight unretained MTL4CommandBuffer finishes.
                mDevice->GetFencedReferencer().RefUntilUnused(it->heap.Get());
                mPool.erase(it);
            }
            return;
        }
    }
}

}  // namespace dawn::native::metal

#endif  // DAWN_METAL4_ENABLED
