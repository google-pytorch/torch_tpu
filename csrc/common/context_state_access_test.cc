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

#include <memory>
#include <optional>
#include <thread>  // NOLINT(build/c++11)
#include <vector>

#include "absl/cleanup/cleanup.h"
#include "c10/util/ThreadLocalDebugInfo.h"
#include "csrc/common/context_manager.h"
#include "csrc/common/context_states.h"
#include "csrc/eager/eager_mode.h"
#include "gtest/gtest.h"

namespace torch_tpu {
namespace {

TEST(ContextStateAccess, IsAllowedByDefault) {
  EXPECT_EQ(GetContextState<EagerModeContextState>(), std::nullopt);
}

TEST(ContextStateAccessDeathTest, CrashOnGetContextStateIfDisallowed) {
  EXPECT_DEATH(
      {
        std::thread t([&]() {
          DisallowThisThreadToAccessContextState();
          GetContextState<EagerModeContextState>();
        });
        t.join();
      },
      "dispatch thread");
}

TEST(ContextStateMutation, IsAllowedByDefault) {
  PushContextState(EagerMode::kDeferAndFuse);
  absl::Cleanup cleanup =
      absl::MakeCleanup([]() { PopContextState<EagerModeContextState>(); });

  EXPECT_EQ(GetContextState<EagerModeContextState>(), EagerMode::kDeferAndFuse);
}

TEST(ContextStateMutationDeathTest, CrashOnPushAndPopContextStateIfDisallowed) {
  EXPECT_DEATH(
      {
        std::thread t([&]() {
          DisallowThisThreadToAccessContextState();
          PushContextState(EagerMode::kDeferAndFuse);
        });
        t.join();
      },
      "dispatch thread");

  EXPECT_DEATH(
      {
        std::thread t([&]() {
          DisallowThisThreadToAccessContextState();
          PopContextState<EagerModeContextState>();
        });
        t.join();
      },
      "dispatch thread");
}

TEST(ContextStateAccess, IsIsolatedAcrossThreads) {
  EXPECT_EQ(GetContextState<EagerModeContextState>(), std::nullopt);

  EXPECT_DEATH(
      {
        std::thread worker([&]() {
          DisallowThisThreadToAccessContextState();
          GetContextState<EagerModeContextState>();
        });
        worker.join();
      },
      "dispatch thread");

  EXPECT_EQ(GetContextState<EagerModeContextState>(), std::nullopt);
}

TEST(ContextStateSnapshotTest, PropagatesMultipleStatesAcrossThreads) {
  ContextStateSnapshot snapshot;
  {
    PushContextState<EagerModeContextState>(EagerMode::kDeferAndFuse);
    absl::Cleanup pop_eager =
        absl::MakeCleanup([]() { PopContextState<EagerModeContextState>(); });
    PushContextState<EnableTracebacksContextState>(TracebackMode::kDisabled);
    absl::Cleanup pop_tracebacks = absl::MakeCleanup(
        []() { PopContextState<EnableTracebacksContextState>(); });
    PushContextState<IsSpmdSafeContextState>(true);
    absl::Cleanup pop_spmd =
        absl::MakeCleanup([]() { PopContextState<IsSpmdSafeContextState>(); });

    snapshot = CaptureContextState();
  }

  // Submitting thread has exited all scopes; snapshot must remain valid.
  EXPECT_EQ(GetContextState<EagerModeContextState>(), std::nullopt);
  EXPECT_EQ(GetContextState<EnableTracebacksContextState>(), std::nullopt);
  EXPECT_EQ(GetContextState<IsSpmdSafeContextState>(), std::nullopt);

  std::optional<EagerModeContextState> worker_eager;
  std::optional<EnableTracebacksContextState> worker_tracebacks;
  std::optional<IsSpmdSafeContextState> worker_spmd;
  std::optional<EagerModeContextState> worker_eager_after;
  std::optional<IsSpmdSafeContextState> worker_spmd_after;

  std::thread worker([&]() {
    // Give the worker pre-existing state to verify exact replacement and
    // restoration (not merging).
    PushContextState<EagerModeContextState>(EagerMode::kDeferNever);
    absl::Cleanup pop_worker_baseline =
        absl::MakeCleanup([]() { PopContextState<EagerModeContextState>(); });

    {
      PushContextStateSnapshot(snapshot);
      absl::Cleanup pop_snapshot =
          absl::MakeCleanup([]() { PopContextStateSnapshot(); });
      worker_eager = GetContextState<EagerModeContextState>();
      worker_tracebacks = GetContextState<EnableTracebacksContextState>();
      worker_spmd = GetContextState<IsSpmdSafeContextState>();

      // Worker-local pushes inside the snapshot must not leak or corrupt
      // restoration.
      PushContextState<IsSpmdSafeContextState>(false);
      EXPECT_EQ(GetContextState<IsSpmdSafeContextState>(), false);
      PopContextState<IsSpmdSafeContextState>();
    }

    worker_eager_after = GetContextState<EagerModeContextState>();
    worker_spmd_after = GetContextState<IsSpmdSafeContextState>();
  });
  worker.join();

  EXPECT_EQ(worker_eager, EagerMode::kDeferAndFuse);
  EXPECT_EQ(worker_tracebacks, std::optional(TracebackMode::kDisabled));
  EXPECT_EQ(worker_spmd, true);
  EXPECT_EQ(worker_eager_after, EagerMode::kDeferNever);
  EXPECT_EQ(worker_spmd_after, std::nullopt);
}

TEST(ContextStateSnapshotTest, EmptySnapshotClearsAndRestoresWorkerState) {
  const ContextStateSnapshot empty_snapshot = CaptureContextState();

  std::optional<EagerModeContextState> worker_eager_inside;
  std::optional<EagerModeContextState> worker_eager_after_push;
  std::optional<IsSpmdSafeContextState> worker_spmd_after_push;
  std::optional<EagerModeContextState> worker_eager_after_guard;

  std::thread worker([&]() {
    PushContextState<EagerModeContextState>(EagerMode::kDeferNever);
    absl::Cleanup pop_baseline =
        absl::MakeCleanup([]() { PopContextState<EagerModeContextState>(); });

    {
      PushContextStateSnapshot(empty_snapshot);
      absl::Cleanup pop_snapshot =
          absl::MakeCleanup([]() { PopContextStateSnapshot(); });
      worker_eager_inside = GetContextState<EagerModeContextState>();

      // Pushing on top of an empty snapshot must not uncover the masked worker
      // baseline.
      PushContextState<IsSpmdSafeContextState>(true);
      worker_eager_after_push = GetContextState<EagerModeContextState>();
      worker_spmd_after_push = GetContextState<IsSpmdSafeContextState>();
      PopContextState<IsSpmdSafeContextState>();
    }

    worker_eager_after_guard = GetContextState<EagerModeContextState>();
  });
  worker.join();

  EXPECT_EQ(worker_eager_inside, std::nullopt);
  EXPECT_EQ(worker_eager_after_push, std::nullopt);
  EXPECT_EQ(worker_spmd_after_push, true);
  EXPECT_EQ(worker_eager_after_guard, EagerMode::kDeferNever);
}

TEST(ContextStateSnapshotTest, DoesNotExportOrClobberOtherDebugInfoKinds) {
  struct DummyDebugInfo : public c10::DebugInfoBase {
    explicit DummyDebugInfo(int id) : id(id) {}
    int id;
  };

  ContextStateSnapshot snapshot;
  {
    c10::ThreadLocalDebugInfo::_push(c10::DebugInfoKind::TEST_INFO_2,
                                     std::make_shared<DummyDebugInfo>(1));
    absl::Cleanup pop_submitter_info = absl::MakeCleanup([]() {
      c10::ThreadLocalDebugInfo::_pop(c10::DebugInfoKind::TEST_INFO_2);
    });
    PushContextState<IsSpmdSafeContextState>(true);
    absl::Cleanup pop_spmd =
        absl::MakeCleanup([]() { PopContextState<IsSpmdSafeContextState>(); });
    snapshot = CaptureContextState();
  }

  int worker_other_id_inside = -1;
  int worker_other_id_after = -1;
  std::optional<IsSpmdSafeContextState> worker_spmd_inside;

  std::thread worker([&]() {
    c10::ThreadLocalDebugInfo::_push(c10::DebugInfoKind::TEST_INFO_2,
                                     std::make_shared<DummyDebugInfo>(2));
    absl::Cleanup pop_worker_info = absl::MakeCleanup([]() {
      c10::ThreadLocalDebugInfo::_pop(c10::DebugInfoKind::TEST_INFO_2);
    });

    {
      PushContextStateSnapshot(snapshot);
      absl::Cleanup pop_snapshot =
          absl::MakeCleanup([]() { PopContextStateSnapshot(); });
      worker_spmd_inside = GetContextState<IsSpmdSafeContextState>();
      const auto* info = dynamic_cast<const DummyDebugInfo*>(
          c10::ThreadLocalDebugInfo::get(c10::DebugInfoKind::TEST_INFO_2));
      if (info != nullptr) {
        worker_other_id_inside = info->id;
      }
    }

    const auto* info = dynamic_cast<const DummyDebugInfo*>(
        c10::ThreadLocalDebugInfo::get(c10::DebugInfoKind::TEST_INFO_2));
    if (info != nullptr) {
      worker_other_id_after = info->id;
    }
  });
  worker.join();

  EXPECT_EQ(worker_spmd_inside, true);
  EXPECT_EQ(worker_other_id_inside, 2);
  EXPECT_EQ(worker_other_id_after, 2);
}

TEST(ContextStateSnapshotTest, ReusableAcrossConcurrentWorkers) {
  ContextStateSnapshot snapshot;
  {
    PushContextState<IsSpmdSafeContextState>(true);
    absl::Cleanup pop_spmd =
        absl::MakeCleanup([]() { PopContextState<IsSpmdSafeContextState>(); });
    snapshot = CaptureContextState();
  }

  constexpr int kNumWorkers = 8;
  std::vector<std::optional<IsSpmdSafeContextState>> observed(kNumWorkers);
  std::vector<std::thread> workers;
  workers.reserve(kNumWorkers);
  for (int i = 0; i < kNumWorkers; ++i) {
    workers.emplace_back([&, i]() {
      PushContextStateSnapshot(snapshot);
      absl::Cleanup pop_snapshot =
          absl::MakeCleanup([]() { PopContextStateSnapshot(); });
      observed[i] = GetContextState<IsSpmdSafeContextState>();
    });
  }
  for (std::thread& worker : workers) {
    worker.join();
  }

  for (int i = 0; i < kNumWorkers; ++i) {
    EXPECT_EQ(observed[i], true);
  }
}

TEST(ContextStateSnapshotDeathTest, CrashOnSnapshotOpsIfDisallowed) {
  EXPECT_DEATH(
      {
        std::thread t([&]() {
          DisallowThisThreadToAccessContextState();
          [[maybe_unused]] const auto snapshot = CaptureContextState();
        });
        t.join();
      },
      "dispatch thread");

  EXPECT_DEATH(
      {
        std::thread t([&]() {
          DisallowThisThreadToAccessContextState();
          PushContextStateSnapshot(ContextStateSnapshot{});
        });
        t.join();
      },
      "dispatch thread");

  EXPECT_DEATH(
      {
        std::thread t([&]() {
          PushContextStateSnapshot(ContextStateSnapshot{});
          DisallowThisThreadToAccessContextState();
          PopContextStateSnapshot();
        });
        t.join();
      },
      "dispatch thread");
}

}  // namespace
}  // namespace torch_tpu
