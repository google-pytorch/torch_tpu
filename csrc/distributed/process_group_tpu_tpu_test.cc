/*
 * Copyright 2026 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <cstdint>
#include <vector>

#include "c10/util/intrusive_ptr.h"
#include "csrc/distributed/process_group_tpu.h"
#include "csrc/pjrt/pjrt_state.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "torch/csrc/distributed/c10d/HashStore.hpp"
#include "torch/csrc/distributed/c10d/Store.hpp"

namespace torch_tpu {
namespace {

using ::testing::ElementsAre;
using ::testing::IsEmpty;

TEST(ProcessGroupTpuTpuTest,
     GlobalWorldRankAndLiveProcessGroupSnapshotsLifecycle) {
  EXPECT_EQ(GetGlobalWorldRank(), -1);
  EXPECT_THAT(ProcessGroupTpu::GetLiveProcessGroupSnapshots(), IsEmpty());

  PjrtBackend::GetInstance().SetPjRtInitializationOptions(
      {.device_type = "tpu"});
  c10::intrusive_ptr<c10d::Store> store1 =
      c10::make_intrusive<c10d::HashStore>();
  c10::intrusive_ptr<c10d::Store> store2 =
      c10::make_intrusive<c10d::HashStore>();

  auto pg1 = c10::make_intrusive<ProcessGroupTpu>(store1, /*rank=*/0,
                                                  /*group_size=*/1);
  EXPECT_EQ(GetGlobalWorldRank(), 0);
  const int64_t expected_dev_id = pg1->rank_to_device_id().at(0);

  std::vector<ProcessGroupTpu::LiveProcessGroupSnapshot> snapshots =
      ProcessGroupTpu::GetLiveProcessGroupSnapshots();
  ASSERT_EQ(snapshots.size(), 1);
  const int64_t first_id = snapshots[0].pg_id;
  EXPECT_GE(first_id, 0);
  EXPECT_THAT(snapshots[0].member_world_ranks, ElementsAre(0));
  ASSERT_EQ(snapshots[0].subgroup_member_world_ranks.size(), 1);
  EXPECT_THAT(snapshots[0].subgroup_member_world_ranks[0], ElementsAre(0));
  EXPECT_THAT(snapshots[0].device_assignment.local,
              ElementsAre(expected_dev_id));
  EXPECT_THAT(snapshots[0].device_assignment.global,
              ElementsAre(expected_dev_id));

  auto pg2 = c10::make_intrusive<ProcessGroupTpu>(store2, /*rank=*/0,
                                                  /*group_size=*/1);
  snapshots = ProcessGroupTpu::GetLiveProcessGroupSnapshots();
  ASSERT_EQ(snapshots.size(), 2);
  EXPECT_EQ(snapshots[0].pg_id, first_id);
  EXPECT_GT(snapshots[1].pg_id, first_id);

  // Shutting down the first group removes only its snapshot; repeated shutdown
  // is a safe no-op.
  pg1->shutdown();
  pg1->shutdown();
  snapshots = ProcessGroupTpu::GetLiveProcessGroupSnapshots();
  ASSERT_EQ(snapshots.size(), 1);
  const ProcessGroupTpu::LiveProcessGroupSnapshot pg2_snapshot = snapshots[0];
  EXPECT_GT(pg2_snapshot.pg_id, first_id);
  EXPECT_THAT(pg2_snapshot.member_world_ranks, ElementsAre(0));
  ASSERT_EQ(pg2_snapshot.subgroup_member_world_ranks.size(), 1);
  EXPECT_THAT(pg2_snapshot.subgroup_member_world_ranks[0], ElementsAre(0));
  EXPECT_THAT(pg2_snapshot.device_assignment.local,
              ElementsAre(expected_dev_id));
  EXPECT_THAT(pg2_snapshot.device_assignment.global,
              ElementsAre(expected_dev_id));

  // Dropping the last reference without calling shutdown() unregisters the
  // group on destruction while prior copied snapshots remain intact.
  pg2.reset();
  EXPECT_THAT(ProcessGroupTpu::GetLiveProcessGroupSnapshots(), IsEmpty());
  EXPECT_GT(pg2_snapshot.pg_id, first_id);
  EXPECT_THAT(pg2_snapshot.member_world_ranks, ElementsAre(0));
  ASSERT_EQ(pg2_snapshot.subgroup_member_world_ranks.size(), 1);
  EXPECT_THAT(pg2_snapshot.subgroup_member_world_ranks[0], ElementsAre(0));
  EXPECT_THAT(pg2_snapshot.device_assignment.local,
              ElementsAre(expected_dev_id));
  EXPECT_THAT(pg2_snapshot.device_assignment.global,
              ElementsAre(expected_dev_id));
  EXPECT_EQ(GetGlobalWorldRank(), 0);
}

}  // namespace
}  // namespace torch_tpu
