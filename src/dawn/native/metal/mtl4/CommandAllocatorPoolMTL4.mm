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

#include "src/dawn/native/metal/mtl4/CommandAllocatorPoolMTL4.h"

#if DAWN_METAL4_ENABLED

#include <algorithm>
#include <utility>

#include "src/dawn/native/metal/DeviceMTL.h"

namespace dawn::native::metal {

CommandAllocatorPoolMTL4::CommandAllocatorPoolMTL4(Device* device) : mDevice(device) {}

CommandAllocatorPoolMTL4::~CommandAllocatorPoolMTL4() = default;

ResultOrError<NSPRef<id<MTL4CommandAllocator>>> CommandAllocatorPoolMTL4::AcquireAllocator() {
    NSPRef<id<MTL4CommandAllocator>> allocator;
    mState.Use([&](auto state) {
        if (!state->freeAllocators.empty()) {
            allocator = static_cast<id<MTL4CommandAllocator>>(state->freeAllocators.back().Get());
            state->freeAllocators.pop_back();
        }
    });

    if (allocator != nullptr) {
        [*allocator reset];
        return allocator;
    }

    @autoreleasepool {
        allocator = AcquireNSPRef([mDevice->GetMTLDevice() newCommandAllocator]);
        if (allocator == nil) {
            return DAWN_UNRECOVERABLE_ERROR("Failed to create MTL4CommandAllocator.");
        }
        return allocator;
    }
}

ResultOrError<NSPRef<id<MTL4CommandBuffer>>> CommandAllocatorPoolMTL4::AcquireCommandBuffer() {
    NSPRef<id<MTL4CommandBuffer>> commandBuffer;
    mState.Use([&](auto state) {
        if (!state->freeCommandBuffers.empty()) {
            commandBuffer =
                static_cast<id<MTL4CommandBuffer>>(state->freeCommandBuffers.back().Get());
            state->freeCommandBuffers.pop_back();
        }
    });

    if (commandBuffer != nullptr) {
        return commandBuffer;
    }

    @autoreleasepool {
        commandBuffer = AcquireNSPRef([mDevice->GetMTLDevice() newCommandBuffer]);
        if (commandBuffer == nil) {
            return DAWN_UNRECOVERABLE_ERROR("Failed to create MTL4CommandBuffer.");
        }
        return commandBuffer;
    }
}

void CommandAllocatorPoolMTL4::ReleaseAfterSerial(NSPRef<id<MTL4CommandAllocator>> allocator,
                                                  NSPRef<id<MTL4CommandBuffer>> commandBuffer,
                                                  ExecutionSerial serial) {
    mState.Use([&](auto state) {
        if (state->completedSerial >= serial) {
            if (allocator != nullptr) {
                state->freeAllocators.emplace_back(allocator.Get());
            }
            if (commandBuffer != nullptr) {
                state->freeCommandBuffers.emplace_back(commandBuffer.Get());
            }
            return;
        }
        state->inFlight.Enqueue(
            InFlightEntry{NSPRef<id>(allocator.Get()), NSPRef<id>(commandBuffer.Get())}, serial);
    });
}

void CommandAllocatorPoolMTL4::RecycleUnused(NSPRef<id<MTL4CommandAllocator>> allocator,
                                             NSPRef<id<MTL4CommandBuffer>> commandBuffer) {
    mState.Use([&](auto state) {
        if (allocator != nullptr) {
            state->freeAllocators.emplace_back(allocator.Get());
        }
        if (commandBuffer != nullptr) {
            state->freeCommandBuffers.emplace_back(commandBuffer.Get());
        }
    });
}

void CommandAllocatorPoolMTL4::UpdateCompletedSerialTo(ExecutionSerial completedSerial) {
    mState.Use([&](auto state) {
        for (InFlightEntry& entry : state->inFlight.IterateUpTo(completedSerial)) {
            if (entry.allocator != nullptr) {
                state->freeAllocators.push_back(std::move(entry.allocator));
            }
            if (entry.commandBuffer != nullptr) {
                state->freeCommandBuffers.push_back(std::move(entry.commandBuffer));
            }
        }
        state->inFlight.ClearUpTo(completedSerial);
        state->completedSerial = std::max(state->completedSerial, completedSerial);
    });
}

}  // namespace dawn::native::metal

#endif  // DAWN_METAL4_ENABLED
