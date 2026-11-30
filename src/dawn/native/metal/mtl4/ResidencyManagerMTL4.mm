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

#include "src/dawn/native/metal/mtl4/ResidencyManagerMTL4.h"

#if DAWN_METAL4_ENABLED

#include <algorithm>
#include <string>

#include "src/dawn/native/Queue.h"
#include "src/dawn/native/metal/DeviceMTL.h"

namespace dawn::native::metal {

namespace {
constexpr NSUInteger kInitialResidencySetCapacity = 256;
}  // namespace

// static
ResultOrError<Ref<ResidencyManagerMTL4>> ResidencyManagerMTL4::Create(Device* device) {
    Ref<ResidencyManagerMTL4> manager = AcquireRef(new ResidencyManagerMTL4(device));
    DAWN_TRY(manager->Initialize());
    return manager;
}

ResidencyManagerMTL4::ResidencyManagerMTL4(Device* device) : mDevice(device) {}

ResidencyManagerMTL4::~ResidencyManagerMTL4() {
    if (@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)) {
        mState.Use([](auto state) {
            if (state->residencySet != nullptr) {
                id<MTLResidencySet> set = state->residencySet.Get();
                for (const NSPRef<id>& alloc : state->pendingRemovals.IterateAll()) {
                    [set removeAllocation:static_cast<id<MTLAllocation>>(alloc.Get())];
                }
                state->pendingRemovals.Clear();
                [set endResidency];
                state->residencySet = nullptr;
            }
        });
    }
}

MaybeError ResidencyManagerMTL4::Initialize() {
    @autoreleasepool {
        NSRef<MTLResidencySetDescriptor> desc =
            AcquireNSRef([[MTLResidencySetDescriptor alloc] init]);
        (*desc).initialCapacity = kInitialResidencySetCapacity;
        (*desc).label = @"Dawn_MTL4ResidencySet";

        NSError* error = nil;
        NSPRef<id<MTLResidencySet>> residencySet =
            AcquireNSPRef([mDevice->GetMTLDevice() newResidencySetWithDescriptor:desc.Get()
                                                                           error:&error]);
        if (residencySet == nil || error != nil) {
            return DAWN_UNRECOVERABLE_ERROR(
                "Failed to create MTLResidencySet: %s",
                error != nil ? std::string([error.localizedDescription UTF8String])
                             : "unknown error");
        }

        [*residencySet commit];
        [*residencySet requestResidency];

        mState.Use([&](auto state) {
            state->residencySet = residencySet.Get();
            state->dirty = false;
        });
        return {};
    }
}

void ResidencyManagerMTL4::AddAllocation(id<MTLAllocation> allocation) {
    if (allocation == nil) {
        return;
    }
    mState.Use([&](auto state) {
        if (state->residencySet == nullptr) {
            return;
        }
        id<MTLResidencySet> set = state->residencySet.Get();
        [set addAllocation:allocation];
        state->dirty = true;
    });
}

void ResidencyManagerMTL4::RemoveAllocationDeferred(id<MTLAllocation> allocation) {
    if (allocation == nil) {
        return;
    }
    mState.Use([&](auto state) {
        if (state->residencySet == nullptr) {
            return;
        }
        id<MTLResidencySet> set = state->residencySet.Get();
        ExecutionSerial deletionSerial = mDevice->GetQueue()->GetPendingCommandSerial();
        if (state->completedSerial >= deletionSerial) {
            [set removeAllocation:allocation];
            state->dirty = true;
            return;
        }
        // Keep a strong NSPRef alive until the GPU finishes executing `deletionSerial`.
        state->pendingRemovals.Enqueue(allocation, deletionSerial);
    });
}

void ResidencyManagerMTL4::CommitIfDirty() {
    mState.Use([](auto state) {
        if (state->residencySet != nullptr && state->dirty) {
            id<MTLResidencySet> set = state->residencySet.Get();
            [set commit];
            state->dirty = false;
        }
    });
}

id<MTLResidencySet> ResidencyManagerMTL4::GetMTLResidencySet() const {
    return mState.Use(
        [](const auto& state) -> id<MTLResidencySet> { return state->residencySet.Get(); });
}

void ResidencyManagerMTL4::UpdateCompletedSerialTo(ExecutionSerial completedSerial) {
    if (@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 26.0, *)) {
        mState.Use([&](auto state) {
            if (state->residencySet == nullptr) {
                return;
            }
            id<MTLResidencySet> set = state->residencySet.Get();
            bool removedAny = false;
            for (const NSPRef<id>& alloc : state->pendingRemovals.IterateUpTo(completedSerial)) {
                [set removeAllocation:static_cast<id<MTLAllocation>>(alloc.Get())];
                removedAny = true;
            }
            state->pendingRemovals.ClearUpTo(completedSerial);
            state->completedSerial = std::max(state->completedSerial, completedSerial);
            if (removedAny) {
                state->dirty = true;
            }
        });
    }
}

}  // namespace dawn::native::metal

#endif  // DAWN_METAL4_ENABLED
