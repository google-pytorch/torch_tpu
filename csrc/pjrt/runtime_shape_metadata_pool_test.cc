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

#include "csrc/pjrt/runtime_shape_metadata_pool.h"

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/blocking_counter.h"
#include "absl/synchronization/notification.h"
#include "absl/types/span.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/status_test_utils.h"
#include "csrc/common/thread_pool.h"
#include "csrc/pjrt/pjrt_state.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "xla/layout.h"
#include "xla/literal.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/shape.h"
#include "xla/xla_data.pb.h"

namespace torch_tpu {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::testing::ElementsAre;

xla::Layout MakeMetadataLayout(const int64_t tile = 128) {
  return xla::Layout({0}, {xla::Tile({tile})});
}

class RuntimeShapeMetadataPoolTest : public testing::Test {
 protected:
  void SetUp() override {
    PjrtBackend& backend = PjrtBackend::GetInstance();
    backend.SetPjRtInitializationOptions({.device_type = "tpu"});
    TT_ASSERT_OK_AND_ASSIGN(device_, backend.GetDevice());
    pool_ = RuntimeShapeMetadataPool::Create(device_);
  }

  void TearDown() override {
    pool_.reset();
    PjrtBackend::GetInstance().Shutdown();
  }

  absl::StatusOr<std::shared_ptr<xla::PjRtBuffer>> Acquire(
      const std::vector<int32_t>& dimensions) {
    return pool_->Acquire(dimensions, MakeMetadataLayout());
  }

  static absl::StatusOr<std::vector<int32_t>> Read(xla::PjRtBuffer& buffer) {
    TT_ASSIGN_OR_RETURN(const std::shared_ptr<xla::Literal> literal,
                        WrapXlaError(buffer.ToLiteral().Await(),
                                     /*context=*/"failed to read the buffer"));
    const absl::Span<const int32_t> elements = literal->data<int32_t>();
    return std::vector<int32_t>(elements.begin(), elements.end());
  }

  xla::PjRtDevice* device_ = nullptr;
  std::shared_ptr<RuntimeShapeMetadataPool> pool_;
};

TEST_F(RuntimeShapeMetadataPoolTest, ReturnsPinnedHostBufferOfDimensions) {
  TT_ASSERT_OK_AND_ASSIGN(const std::shared_ptr<xla::PjRtBuffer> buffer,
                          Acquire({3, 5}));

  EXPECT_EQ(buffer->memory_space()->kind(), "pinned_host");
  EXPECT_EQ(buffer->on_device_shape().element_type(), xla::S32);
  EXPECT_THAT(buffer->on_device_shape().dimensions(), ElementsAre(2));
  EXPECT_EQ(buffer->on_device_shape().layout().tiles(),
            MakeMetadataLayout().tiles());
  EXPECT_THAT(Read(*buffer), IsOkAndHolds(ElementsAre(3, 5)));
}

TEST_F(RuntimeShapeMetadataPoolTest, AcceptsUntiledAndExplicit32BitLayouts) {
  xla::Layout untiled = MakeMetadataLayout();
  untiled.clear_tiles();
  TT_ASSERT_OK_AND_ASSIGN(const std::shared_ptr<xla::PjRtBuffer> untiled_buffer,
                          pool_->Acquire({3, 5}, untiled));
  EXPECT_THAT(Read(*untiled_buffer), IsOkAndHolds(ElementsAre(3, 5)));

  xla::Layout explicit_32_bit = MakeMetadataLayout();
  explicit_32_bit.set_element_size_in_bits(32);
  TT_ASSERT_OK_AND_ASSIGN(
      const std::shared_ptr<xla::PjRtBuffer> explicit_32_bit_buffer,
      pool_->Acquire({7, 11}, explicit_32_bit));
  EXPECT_THAT(Read(*explicit_32_bit_buffer), IsOkAndHolds(ElementsAre(7, 11)));
}

TEST_F(RuntimeShapeMetadataPoolTest, OverwritesReleasedBuffer) {
  TT_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::PjRtBuffer> first,
                          Acquire({3, 5}));
  const xla::PjRtBuffer* const released = first.get();
  first.reset();

  TT_ASSERT_OK_AND_ASSIGN(const std::shared_ptr<xla::PjRtBuffer> second,
                          Acquire({7, 11}));

  EXPECT_EQ(second.get(), released);
  EXPECT_THAT(Read(*second), IsOkAndHolds(ElementsAre(7, 11)));
}

TEST_F(RuntimeShapeMetadataPoolTest, KeepsBufferUntilLastCopyIsDestroyed) {
  TT_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::PjRtBuffer> first,
                          Acquire({3, 5}));
  const xla::PjRtBuffer* const first_ptr = first.get();
  std::shared_ptr<xla::PjRtBuffer> copy = first;
  first.reset();

  // The first buffer is still in use, even for the same dimensions.
  TT_ASSERT_OK_AND_ASSIGN(const std::shared_ptr<xla::PjRtBuffer> second,
                          Acquire({3, 5}));

  EXPECT_NE(second.get(), first_ptr);
  EXPECT_THAT(Read(*copy), IsOkAndHolds(ElementsAre(3, 5)));
  copy.reset();
  // Once the last copy is gone, the first buffer returns to the pool.
  TT_ASSERT_OK_AND_ASSIGN(const std::shared_ptr<xla::PjRtBuffer> reused,
                          Acquire({13, 17}));
  EXPECT_EQ(reused.get(), first_ptr);
}

TEST_F(RuntimeShapeMetadataPoolTest, KeysIdleBuffersByRankAndLayout) {
  const xla::Layout other_layout = MakeMetadataLayout(/*tile=*/256);
  TT_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::PjRtBuffer> rank_2,
                          Acquire({3, 5}));
  const xla::PjRtBuffer* const idle = rank_2.get();
  rank_2.reset();

  TT_ASSERT_OK_AND_ASSIGN(const std::shared_ptr<xla::PjRtBuffer> rank_3,
                          Acquire({2, 3, 5}));
  TT_ASSERT_OK_AND_ASSIGN(const std::shared_ptr<xla::PjRtBuffer> other_tile,
                          pool_->Acquire({7, 11}, other_layout));

  EXPECT_NE(rank_3.get(), idle);
  EXPECT_NE(other_tile.get(), idle);
  EXPECT_THAT(Read(*rank_3), IsOkAndHolds(ElementsAre(2, 3, 5)));
  EXPECT_THAT(Read(*other_tile), IsOkAndHolds(ElementsAre(7, 11)));
  EXPECT_EQ(other_tile->on_device_shape().layout().tiles(),
            other_layout.tiles());
}

TEST_F(RuntimeShapeMetadataPoolTest, DropsExcessIdleBuffersPerShape) {
  constexpr int64_t kCap = RuntimeShapeMetadataPool::kMaxIdleEntriesPerShape;
  const xla::Layout layout = MakeMetadataLayout();

  // Hold one buffer more than the cap, then release all of them in order: the
  // pool keeps the first `kCap` and drops the last one.
  std::vector<std::shared_ptr<xla::PjRtBuffer>> held;
  std::vector<const xla::PjRtBuffer*> kept;
  for (int64_t i = 0; i <= kCap; ++i) {
    TT_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::PjRtBuffer> buffer,
                            pool_->Acquire({1, 2}, layout));
    if (i < kCap) {
      kept.push_back(buffer.get());
    }
    held.push_back(std::move(buffer));
  }
  for (std::shared_ptr<xla::PjRtBuffer>& buffer : held) {
    buffer.reset();
  }

  // Another rank is not starved while rank 2 is at capacity.
  TT_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::PjRtBuffer> r3_first,
                          pool_->Acquire({1, 2, 3}, layout));
  const xla::PjRtBuffer* const r3_ptr = r3_first.get();
  r3_first.reset();
  TT_ASSERT_OK_AND_ASSIGN(const std::shared_ptr<xla::PjRtBuffer> r3_reused,
                          pool_->Acquire({4, 5, 6}, layout));
  EXPECT_EQ(r3_reused.get(), r3_ptr);

  // LIFO reuse starts at the last kept buffer, which proves that the buffer
  // released after it was dropped.
  std::vector<std::shared_ptr<xla::PjRtBuffer>> reused;
  for (int64_t i = kCap - 1; i >= 0; --i) {
    TT_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::PjRtBuffer> buffer,
                            pool_->Acquire({3, 4}, layout));
    EXPECT_EQ(buffer.get(), kept[i]);
    reused.push_back(std::move(buffer));
  }
}

TEST_F(RuntimeShapeMetadataPoolTest, DestroysBufferReleasedAfterPoolIsGone) {
  TT_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::PjRtBuffer> in_use,
                          Acquire({3, 5}));

  pool_.reset();

  // The caller still owns its buffer and destroys it safely on scope exit.
  EXPECT_THAT(Read(*in_use), IsOkAndHolds(ElementsAre(3, 5)));
}

TEST_F(RuntimeShapeMetadataPoolTest, DoesNotReuseDeletedBuffer) {
  TT_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::PjRtBuffer> deleted,
                          Acquire({3, 5}));
  deleted->Delete();
  deleted.reset();

  TT_ASSERT_OK_AND_ASSIGN(const std::shared_ptr<xla::PjRtBuffer> next,
                          Acquire({7, 11}));

  EXPECT_FALSE(next->IsDeleted());
  EXPECT_THAT(Read(*next), IsOkAndHolds(ElementsAre(7, 11)));
}

TEST_F(RuntimeShapeMetadataPoolTest,
       HandlesConcurrentAcquireReleaseAndDestruction) {
  constexpr int kNumThreads = 8;
  constexpr int kIterations = 32;
  // Each thread keeps its last buffer, so the buffers outlive the pool.
  std::vector<std::shared_ptr<xla::PjRtBuffer>> kept(kNumThreads);
  {
    ThreadPool threads("pool_test", kNumThreads);
    for (int t = 0; t < kNumThreads; ++t) {
      threads.Schedule([this, t, &kept] {
        for (int i = 1; i <= kIterations; ++i) {
          // All threads use the same shape, so they share the idle buffers.
          TT_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::PjRtBuffer> buffer,
                                  Acquire({t + 1, i}));
          EXPECT_THAT(Read(*buffer), IsOkAndHolds(ElementsAre(t + 1, i)));
          // Releases the buffer of the previous iteration to the pool.
          kept[t] = std::move(buffer);
        }
      });
    }
  }  // Waits for all threads.
  for (int t = 0; t < kNumThreads; ++t) {
    ASSERT_NE(kept[t], nullptr);
    EXPECT_THAT(Read(*kept[t]), IsOkAndHolds(ElementsAre(t + 1, kIterations)));
  }

  // Release the buffers while the pool is destroyed. Every worker blocks on
  // `start` before the pool is destroyed, so the releases race with it.
  absl::BlockingCounter ready(kNumThreads);
  absl::Notification start;
  {
    ThreadPool threads("pool_test", kNumThreads);
    for (int t = 0; t < kNumThreads; ++t) {
      threads.Schedule([t, &kept, &ready, &start] {
        ready.DecrementCount();
        start.WaitForNotification();
        kept[t].reset();
      });
    }
    ready.Wait();
    start.Notify();
    pool_.reset();
  }  // Waits for all threads.
}

TEST_F(RuntimeShapeMetadataPoolTest, BackendDestroysPoolOnShutdown) {
  // Drop the fixture's local pool before shutting down the backend.
  pool_.reset();

  PjrtBackend& backend = PjrtBackend::GetInstance();
  TT_ASSERT_OK_AND_ASSIGN(RuntimeShapeMetadataPool* const backend_pool,
                          backend.GetRuntimeShapeMetadataPool());

  const std::weak_ptr<RuntimeShapeMetadataPool> weak_pool =
      backend_pool->weak_from_this();
  TT_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::PjRtBuffer> buffer,
                          backend_pool->Acquire({3, 5}, MakeMetadataLayout()));
  // Return the buffer, so that the pool holds an idle buffer at shutdown.
  buffer.reset();

  // The backend holds the only reference, so `Shutdown()` destroys the pool and
  // its idle buffer before the client.
  backend.Shutdown();

  EXPECT_TRUE(weak_pool.expired());
}

}  // namespace
}  // namespace torch_tpu
