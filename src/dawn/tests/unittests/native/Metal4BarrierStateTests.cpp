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

#include "gtest/gtest.h"
#include "src/dawn/native/metal/mtl4/BarrierStateMTL4.h"

namespace dawn::native::metal::mtl4 {
namespace {

TEST(Metal4BarrierStateTests, InitialAccessEmitsNoBarrier) {
    ResourceSyncState state;
    PendingBarriers barriers;
    TransitionResourceSyncState(&state, /*currentEncoderId=*/1, Metal4Stages::None,
                                Metal4Stages::Blit, &barriers);
    EXPECT_FALSE(barriers.HasIntraEncoderBarrier());
    EXPECT_FALSE(barriers.HasQueueBarrier());
}

TEST(Metal4BarrierStateTests, IntraEncoderReadAfterWrite) {
    ResourceSyncState state;
    PendingBarriers barriers;

    // Blit write in encoder 1.
    TransitionResourceSyncState(&state, 1, Metal4Stages::None, Metal4Stages::Blit, &barriers);
    EXPECT_FALSE(barriers.HasIntraEncoderBarrier());
    EXPECT_FALSE(barriers.HasQueueBarrier());

    // Dispatch read in same unified compute encoder 1.
    barriers = {};
    TransitionResourceSyncState(&state, 1, Metal4Stages::Dispatch, Metal4Stages::None, &barriers);
    EXPECT_TRUE(barriers.HasIntraEncoderBarrier());
    EXPECT_FALSE(barriers.HasQueueBarrier());
    EXPECT_EQ(barriers.intraAfterStages, Metal4Stages::Blit);
    EXPECT_EQ(barriers.intraBeforeStages, Metal4Stages::Dispatch);
    EXPECT_TRUE(barriers.intraDeviceVisible);

    // Second dispatch read in encoder 1 needs no duplicate RAW barrier.
    barriers = {};
    TransitionResourceSyncState(&state, 1, Metal4Stages::Dispatch, Metal4Stages::None, &barriers);
    EXPECT_FALSE(barriers.HasIntraEncoderBarrier());
    EXPECT_FALSE(barriers.HasQueueBarrier());
}

TEST(Metal4BarrierStateTests, CrossEncoderReadAfterWriteAndNonTransitiveStages) {
    ResourceSyncState state;
    PendingBarriers barriers;

    // Dispatch write in encoder 1.
    TransitionResourceSyncState(&state, 1, Metal4Stages::None, Metal4Stages::Dispatch, &barriers);

    // Fragment read in encoder 2 -> queue barrier Dispatch -> Fragment (device visible).
    barriers = {};
    TransitionResourceSyncState(&state, 2, Metal4Stages::Fragment, Metal4Stages::None, &barriers);
    EXPECT_FALSE(barriers.HasIntraEncoderBarrier());
    EXPECT_TRUE(barriers.HasQueueBarrier());
    EXPECT_EQ(barriers.queueAfterStages, Metal4Stages::Dispatch);
    EXPECT_EQ(barriers.queueBeforeStages, Metal4Stages::Fragment);
    EXPECT_TRUE(barriers.queueDeviceVisible);

    // Second Fragment read in encoder 3 -> already synced against lastWriteStages.
    barriers = {};
    TransitionResourceSyncState(&state, 3, Metal4Stages::Fragment, Metal4Stages::None, &barriers);
    EXPECT_FALSE(barriers.HasIntraEncoderBarrier());
    EXPECT_FALSE(barriers.HasQueueBarrier());

    // Vertex read in encoder 3 -> must emit direct Dispatch -> Vertex queue barrier because
    // Metal 4 barriers are non-transitive across distinct stages.
    barriers = {};
    TransitionResourceSyncState(&state, 3, Metal4Stages::Vertex, Metal4Stages::None, &barriers);
    EXPECT_FALSE(barriers.HasIntraEncoderBarrier());
    EXPECT_TRUE(barriers.HasQueueBarrier());
    EXPECT_EQ(barriers.queueAfterStages, Metal4Stages::Dispatch);
    EXPECT_EQ(barriers.queueBeforeStages, Metal4Stages::Vertex);
    EXPECT_TRUE(barriers.queueDeviceVisible);
}

TEST(Metal4BarrierStateTests, WriteAfterReadIntraAndCrossEncoder) {
    ResourceSyncState state;
    PendingBarriers barriers;

    // Read in encoder 1 (Fragment), then read in encoder 2 (Dispatch), then write in encoder 2
    // (Blit). Must emit a queue barrier for Fragment and an intra-encoder barrier for Dispatch,
    // without requiring device visibility (pure WAR).
    TransitionResourceSyncState(&state, 1, Metal4Stages::Fragment, Metal4Stages::None, &barriers);
    barriers = {};
    TransitionResourceSyncState(&state, 2, Metal4Stages::Dispatch, Metal4Stages::None, &barriers);
    EXPECT_FALSE(barriers.HasIntraEncoderBarrier());
    EXPECT_FALSE(barriers.HasQueueBarrier());

    barriers = {};
    TransitionResourceSyncState(&state, 2, Metal4Stages::None, Metal4Stages::Blit, &barriers);
    EXPECT_TRUE(barriers.HasQueueBarrier());
    EXPECT_EQ(barriers.queueAfterStages, Metal4Stages::Fragment);
    EXPECT_EQ(barriers.queueBeforeStages, Metal4Stages::Blit);
    EXPECT_FALSE(barriers.queueDeviceVisible);

    EXPECT_TRUE(barriers.HasIntraEncoderBarrier());
    EXPECT_EQ(barriers.intraAfterStages, Metal4Stages::Dispatch);
    EXPECT_EQ(barriers.intraBeforeStages, Metal4Stages::Blit);
    EXPECT_FALSE(barriers.intraDeviceVisible);
}

TEST(Metal4BarrierStateTests, WriteAfterWriteAndReadModifyWrite) {
    ResourceSyncState state;
    PendingBarriers barriers;

    // Storage buffer RMW in encoder 1.
    TransitionResourceSyncState(&state, 1, Metal4Stages::Dispatch, Metal4Stages::Dispatch,
                                &barriers);
    EXPECT_FALSE(barriers.HasIntraEncoderBarrier());
    EXPECT_FALSE(barriers.HasQueueBarrier());

    // Second storage buffer RMW in same encoder 1 -> intra-encoder device-visible barrier.
    barriers = {};
    TransitionResourceSyncState(&state, 1, Metal4Stages::Dispatch, Metal4Stages::Dispatch,
                                &barriers);
    EXPECT_TRUE(barriers.HasIntraEncoderBarrier());
    EXPECT_FALSE(barriers.HasQueueBarrier());
    EXPECT_EQ(barriers.intraAfterStages, Metal4Stages::Dispatch);
    EXPECT_EQ(barriers.intraBeforeStages, Metal4Stages::Dispatch);
    EXPECT_TRUE(barriers.intraDeviceVisible);

    // Fragment render attachment write in encoder 2 -> queue device-visible barrier.
    barriers = {};
    TransitionResourceSyncState(&state, 2, Metal4Stages::Fragment, Metal4Stages::Fragment,
                                &barriers);
    EXPECT_FALSE(barriers.HasIntraEncoderBarrier());
    EXPECT_TRUE(barriers.HasQueueBarrier());
    EXPECT_EQ(barriers.queueAfterStages, Metal4Stages::Dispatch);
    EXPECT_EQ(barriers.queueBeforeStages, Metal4Stages::Fragment);
    EXPECT_TRUE(barriers.queueDeviceVisible);
}

}  // namespace
}  // namespace dawn::native::metal::mtl4
