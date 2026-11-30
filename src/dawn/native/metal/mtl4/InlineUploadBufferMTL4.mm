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

#include "src/dawn/native/metal/mtl4/InlineUploadBufferMTL4.h"

#if DAWN_METAL4_ENABLED

#include <algorithm>
#include <cstring>
#include <utility>

#include "src/dawn/common/Math.h"
#include "src/dawn/native/metal/DeviceMTL.h"
#include "src/dawn/native/metal/mtl4/ResidencyManagerMTL4.h"

namespace dawn::native::metal {

namespace {
constexpr size_t kDefaultSlabSize = 256 * 1024;  // 256 KiB
constexpr size_t kSlabPageAlignment = 4096;
}  // namespace

InlineUploadBufferMTL4::InlineUploadBufferMTL4(Device* device) : mDevice(device) {}

InlineUploadBufferMTL4::~InlineUploadBufferMTL4() {
    Destroy();
}

ResultOrError<InlineUploadBufferMTL4::Slab> InlineUploadBufferMTL4::CreateSlab(size_t size) {
    @autoreleasepool {
        const size_t allocSize = Align(std::max(size, kDefaultSlabSize), kSlabPageAlignment);
        NSPRef<id<MTLBuffer>> buffer = AcquireNSPRef([mDevice->GetMTLDevice()
            newBufferWithLength:allocSize
                        options:MTLResourceStorageModeShared |
                                MTLResourceHazardTrackingModeUntracked]);
        if (buffer == nil) {
            return DAWN_OUT_OF_MEMORY_ERROR(
                "Failed to allocate Metal 4 inline upload buffer slab.");
        }
        (*buffer).label = @"Dawn_MTL4InlineUploadSlab";

        if (@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)) {
            if (auto* residency = mDevice->GetResidencyManagerMTL4()) {
                residency->AddAllocation(buffer.Get());
            }
        }

        Slab slab;
        slab.mappedPtr = [*buffer contents];
        slab.gpuAddress = [*buffer gpuAddress];
        slab.size = allocSize;
        slab.buffer = std::move(buffer);
        return slab;
    }
}

ResultOrError<InlineUploadBufferMTL4::Allocation> InlineUploadBufferMTL4::AllocateRegion(
    size_t size,
    size_t alignment) {
    DAWN_ASSERT(IsPowerOfTwo(alignment));
    const size_t requestSize = std::max<size_t>(size, 1);

    // First try to allocate from the current slab or a cached free slab under the lock.
    std::optional<Allocation> result;
    mState.Use([&](auto state) {
        if (state->currentSlab.has_value()) {
            size_t alignedOffset = Align(state->currentOffset, alignment);
            if (alignedOffset + requestSize <= state->currentSlab->size) {
                Allocation alloc;
                alloc.buffer = state->currentSlab->buffer.Get();
                alloc.offset = alignedOffset;
                alloc.mappedPtr =
                    static_cast<std::byte*>(state->currentSlab->mappedPtr) + alignedOffset;
                alloc.gpuAddress = state->currentSlab->gpuAddress + alignedOffset;
                state->currentOffset = alignedOffset + requestSize;
                result = alloc;
                return;
            }
            state->usedSlabs.push_back(std::move(*state->currentSlab));
            state->currentSlab.reset();
            state->currentOffset = 0;
        }

        for (auto it = state->freeSlabs.begin(); it != state->freeSlabs.end(); ++it) {
            if (it->size >= requestSize) {
                Slab slab = std::move(*it);
                state->freeSlabs.erase(it);
                Allocation alloc;
                alloc.buffer = slab.buffer.Get();
                alloc.offset = 0;
                alloc.mappedPtr = slab.mappedPtr;
                alloc.gpuAddress = slab.gpuAddress;
                state->currentOffset = requestSize;
                state->currentSlab = std::move(slab);
                result = alloc;
                return;
            }
        }
    });

    if (result.has_value()) {
        return *result;
    }

    // Allocate a new slab outside the state mutex.
    Slab newSlab;
    DAWN_TRY_ASSIGN(newSlab, CreateSlab(requestSize));

    return mState.Use([&](auto state) -> Allocation {
        if (state->currentSlab.has_value()) {
            state->usedSlabs.push_back(std::move(*state->currentSlab));
        }
        Allocation alloc;
        alloc.buffer = newSlab.buffer.Get();
        alloc.offset = 0;
        alloc.mappedPtr = newSlab.mappedPtr;
        alloc.gpuAddress = newSlab.gpuAddress;
        state->currentOffset = requestSize;
        state->currentSlab = std::move(newSlab);
        return alloc;
    });
}

ResultOrError<uint64_t> InlineUploadBufferMTL4::Allocate(Span<const std::byte> data,
                                                         size_t alignment) {
    Allocation alloc;
    DAWN_TRY_ASSIGN(alloc, AllocateRegion(data.size(), alignment));
    if (!data.empty()) {
        std::memcpy(alloc.mappedPtr, data.data(), data.size());
    }
    return alloc.gpuAddress;
}

void InlineUploadBufferMTL4::FinishSubmission(ExecutionSerial serial) {
    mState.Use([&](auto state) {
        auto retireSlab = [&](Slab&& slab) {
            if (state->completedSerial >= serial) {
                state->freeSlabs.push_back(std::move(slab));
            } else {
                state->inFlightSlabs.Enqueue(std::move(slab), serial);
            }
        };

        if (state->currentSlab.has_value()) {
            if (state->currentOffset > 0) {
                retireSlab(std::move(*state->currentSlab));
                state->currentSlab.reset();
                state->currentOffset = 0;
            }
        }

        for (Slab& slab : state->usedSlabs) {
            retireSlab(std::move(slab));
        }
        state->usedSlabs.clear();
    });
}

void InlineUploadBufferMTL4::Destroy() {
    std::vector<NSPRef<id<MTLBuffer>>> buffersToRemove;
    mState.Use([&](auto state) {
        if (state->currentSlab.has_value()) {
            buffersToRemove.push_back(std::move(state->currentSlab->buffer));
            state->currentSlab.reset();
            state->currentOffset = 0;
        }
        for (Slab& slab : state->usedSlabs) {
            buffersToRemove.push_back(std::move(slab.buffer));
        }
        state->usedSlabs.clear();
        for (Slab& slab : state->freeSlabs) {
            buffersToRemove.push_back(std::move(slab.buffer));
        }
        state->freeSlabs.clear();
        for (Slab& slab : state->inFlightSlabs.IterateAll()) {
            buffersToRemove.push_back(std::move(slab.buffer));
        }
        state->inFlightSlabs.Clear();
    });

    if (@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)) {
        if (auto* residency = mDevice->GetResidencyManagerMTL4()) {
            for (const auto& buffer : buffersToRemove) {
                residency->RemoveAllocationDeferred(buffer.Get());
            }
        }
    }
}

void InlineUploadBufferMTL4::UpdateCompletedSerialTo(ExecutionSerial completedSerial) {
    std::vector<NSPRef<id<MTLBuffer>>> oversizedToRemove;
    mState.Use([&](auto state) {
        for (Slab& slab : state->inFlightSlabs.IterateUpTo(completedSerial)) {
            if (slab.size > kDefaultSlabSize) {
                oversizedToRemove.push_back(std::move(slab.buffer));
            } else {
                state->freeSlabs.push_back(std::move(slab));
            }
        }
        state->inFlightSlabs.ClearUpTo(completedSerial);
        state->completedSerial = std::max(state->completedSerial, completedSerial);
    });

    if (!oversizedToRemove.empty()) {
        if (@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)) {
            if (auto* residency = mDevice->GetResidencyManagerMTL4()) {
                for (const auto& buffer : oversizedToRemove) {
                    residency->RemoveAllocationDeferred(buffer.Get());
                }
            }
        }
    }
}

}  // namespace dawn::native::metal

#endif  // DAWN_METAL4_ENABLED
