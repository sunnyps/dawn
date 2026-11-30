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
//    contributors may be used to endorse or promote products derived from
//    this software without specific prior written permission.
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

#ifndef SRC_DAWN_NATIVE_METAL_MTL4_BARRIERSTATEMTL4_H_
#define SRC_DAWN_NATIVE_METAL_MTL4_BARRIERSTATEMTL4_H_

#include <cstdint>

namespace dawn::native::metal::mtl4 {

// Platform-independent bitmask mirroring Metal's MTLStages so barrier tracking logic can be stored
// on Buffer/Texture and unit-tested without importing Objective-C Metal headers.
enum class Metal4Stages : uint32_t {
    None = 0,
    Vertex = 1u << 0,
    Fragment = 1u << 1,
    Tile = 1u << 2,
    Dispatch = 1u << 3,
    Blit = 1u << 4,
};

inline constexpr Metal4Stages operator|(Metal4Stages a, Metal4Stages b) {
    return static_cast<Metal4Stages>(static_cast<uint32_t>(a) | static_cast<uint32_t>(b));
}
inline constexpr Metal4Stages operator&(Metal4Stages a, Metal4Stages b) {
    return static_cast<Metal4Stages>(static_cast<uint32_t>(a) & static_cast<uint32_t>(b));
}
inline constexpr Metal4Stages operator~(Metal4Stages a) {
    return static_cast<Metal4Stages>(~static_cast<uint32_t>(a));
}
inline constexpr Metal4Stages& operator|=(Metal4Stages& a, Metal4Stages b) {
    a = a | b;
    return a;
}
inline constexpr bool HasAnyStage(Metal4Stages stages) {
    return stages != Metal4Stages::None;
}

// Per-resource (or per-texture-subresource) synchronization state for Metal 4 untracked resources.
// Tracks actual producing write/read stages and encoder IDs so Dawn emits direct producer->consumer
// barriers (respecting Metal 4's rule that barriers order work, not other barriers).
struct ResourceSyncState {
    Metal4Stages lastWriteStages = Metal4Stages::None;
    uint64_t lastWriteEncoderId = 0;

    // Stages that have already synchronized against `lastWriteStages` with device visibility,
    // split between the encoder that performed the write (intra-encoder) and subsequent encoders
    // (consumer queue barriers).
    Metal4Stages syncedIntraEncoderReadStages = Metal4Stages::None;
    Metal4Stages syncedQueueReadStages = Metal4Stages::None;

    // Reads observed since the last write, split between `lastReadEncoderId` and earlier encoders.
    Metal4Stages currentEncoderReadStages = Metal4Stages::None;
    Metal4Stages priorEncoderReadStages = Metal4Stages::None;
    uint64_t lastReadEncoderId = 0;

    bool operator==(const ResourceSyncState& other) const = default;
};

// Accumulated intra-encoder and cross-encoder (consumer queue) barriers for a synchronization
// scope.
struct PendingBarriers {
    Metal4Stages intraAfterStages = Metal4Stages::None;
    Metal4Stages intraBeforeStages = Metal4Stages::None;
    bool intraDeviceVisible = false;

    Metal4Stages queueAfterStages = Metal4Stages::None;
    Metal4Stages queueBeforeStages = Metal4Stages::None;
    bool queueDeviceVisible = false;

    bool HasIntraEncoderBarrier() const {
        return HasAnyStage(intraAfterStages) && HasAnyStage(intraBeforeStages);
    }

    bool HasQueueBarrier() const {
        return HasAnyStage(queueAfterStages) && HasAnyStage(queueBeforeStages);
    }
};

// Transitions `state` for an upcoming read and/or write in `currentEncoderId`, accumulating any
// required intra-encoder or consumer-queue barriers into `barriers`.
// `currentEncoderId` must be monotonically increasing (>= 1) across all encoders on the queue.
inline void TransitionResourceSyncState(ResourceSyncState* state,
                                        uint64_t currentEncoderId,
                                        Metal4Stages readStages,
                                        Metal4Stages writeStages,
                                        PendingBarriers* barriers) {
    const bool isWrite = HasAnyStage(writeStages);
    const bool isRead = HasAnyStage(readStages);
    if (!isRead && !isWrite) {
        return;
    }

    if (isWrite) {
        const Metal4Stages allNewStages = readStages | writeStages;

        // WAW (and RAW if also reading): synchronize against the last write with device visibility.
        if (HasAnyStage(state->lastWriteStages)) {
            if (state->lastWriteEncoderId == currentEncoderId) {
                barriers->intraAfterStages |= state->lastWriteStages;
                barriers->intraBeforeStages |= allNewStages;
                barriers->intraDeviceVisible = true;
            } else {
                barriers->queueAfterStages |= state->lastWriteStages;
                barriers->queueBeforeStages |= allNewStages;
                barriers->queueDeviceVisible = true;
            }
        }

        // WAR: synchronize against prior reads so we don't overwrite data still being read.
        const Metal4Stages priorReads =
            (state->lastReadEncoderId == currentEncoderId)
                ? state->priorEncoderReadStages
                : (state->priorEncoderReadStages | state->currentEncoderReadStages);
        if (HasAnyStage(priorReads)) {
            barriers->queueAfterStages |= priorReads;
            barriers->queueBeforeStages |= writeStages;
        }
        if (state->lastReadEncoderId == currentEncoderId &&
            HasAnyStage(state->currentEncoderReadStages)) {
            barriers->intraAfterStages |= state->currentEncoderReadStages;
            barriers->intraBeforeStages |= writeStages;
        }

        // Record the new write and clear prior read / synced tracking.
        state->lastWriteStages = writeStages;
        state->lastWriteEncoderId = currentEncoderId;
        state->syncedIntraEncoderReadStages = Metal4Stages::None;
        state->syncedQueueReadStages = Metal4Stages::None;
        state->currentEncoderReadStages = Metal4Stages::None;
        state->priorEncoderReadStages = Metal4Stages::None;
        state->lastReadEncoderId = 0;
        return;
    }

    // Read-only access: emit RAW barrier only for stages not yet synchronized against lastWrite.
    if (HasAnyStage(state->lastWriteStages)) {
        if (state->lastWriteEncoderId == currentEncoderId) {
            const Metal4Stages unsynced = readStages & ~state->syncedIntraEncoderReadStages;
            if (HasAnyStage(unsynced)) {
                barriers->intraAfterStages |= state->lastWriteStages;
                barriers->intraBeforeStages |= unsynced;
                barriers->intraDeviceVisible = true;
                state->syncedIntraEncoderReadStages |= unsynced;
            }
        } else {
            const Metal4Stages unsynced = readStages & ~state->syncedQueueReadStages;
            if (HasAnyStage(unsynced)) {
                barriers->queueAfterStages |= state->lastWriteStages;
                barriers->queueBeforeStages |= unsynced;
                barriers->queueDeviceVisible = true;
                state->syncedQueueReadStages |= unsynced;
            }
        }
    }

    // Track read stages for future WAR hazards.
    if (state->lastReadEncoderId != currentEncoderId) {
        state->priorEncoderReadStages |= state->currentEncoderReadStages;
        state->currentEncoderReadStages = readStages;
        state->lastReadEncoderId = currentEncoderId;
    } else {
        state->currentEncoderReadStages |= readStages;
    }
}

}  // namespace dawn::native::metal::mtl4

#endif  // SRC_DAWN_NATIVE_METAL_MTL4_BARRIERSTATEMTL4_H_
