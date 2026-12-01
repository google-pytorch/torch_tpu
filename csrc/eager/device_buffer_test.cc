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

#include "csrc/eager/device_buffer.h"

#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "absl/cleanup/cleanup.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/shape.h"
#include "csrc/common/status_test_utils.h"
#include "csrc/eager/eager_mode.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/python_context.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "xla/future.h"

namespace torch_tpu {
namespace {

TEST(DeviceBufferRefTest, WeakTest) {
  // Creates a DeviceBufferRef.
  std::optional<DeviceBufferRef> keepalive;
  TT_ASSERT_OK_AND_ASSIGN(
      keepalive, DeviceBufferList::CreatePlaceholder(Dimensions({2, 3}),
                                                     mlir::ElementType::F32));
  ASSERT_TRUE(keepalive.has_value());

  const DeviceBufferList* const list_addr =
      keepalive->device_buffer_list().get();
  const int64_t index = keepalive->index();

  // Make a weak reference to it.
  DeviceBufferRef::Weak weak = keepalive->weak();

  {
    // Check that we can recover the original DeviceBufferRef while it exists.
    EXPECT_FALSE(weak.expired());
    std::optional<DeviceBufferRef> recovered = weak.lock();
    ASSERT_TRUE(recovered.has_value());
    EXPECT_EQ(recovered->device_buffer_list().get(), list_addr);
    EXPECT_EQ(recovered->index(), index);
  }

  // The original DeviceBufferRef is dropped.
  keepalive.reset();

  // Check that the weak reference is now empty.
  EXPECT_TRUE(weak.expired());
  std::optional<DeviceBufferRef> recovered = weak.lock();
  EXPECT_FALSE(recovered.has_value());
}

TEST(DeviceBufferRefTest, RecordInPlaceWriteTracksLatestReadyFuture) {
  TT_ASSERT_OK_AND_ASSIGN(
      DeviceBufferRef ref,
      DeviceBufferList::CreatePendingExecution(
          Shape(Dimensions({4}), mlir::ElementType::F32), /*device_index=*/0,
          /*stream_id=*/0));
  EXPECT_FALSE(ref.device_buffer_list()->GetInPlaceReadyFuture().has_value());

  auto [promise, future] = xla::MakePromise<void>();
  ref.RecordInPlaceWrite(std::move(future));
  const std::optional<xla::Future<void>> recorded =
      ref.device_buffer_list()->GetInPlaceReadyFuture();
  ASSERT_TRUE(recorded.has_value());
  EXPECT_FALSE(recorded->IsKnownReady());

  promise.Set();
  EXPECT_TRUE(recorded->IsKnownReady());
}

TEST(DeviceBufferListTest, CreateDeferredFiltersDonatedIndices) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  const EagerMode prev_mode = GetEagerMode();
  const absl::Cleanup restore_mode = [prev_mode] { SetEagerMode(prev_mode); };

  const Shape non_empty_shape(Dimensions({4}), mlir::ElementType::F32);
  const Shape zero_elem_shape(Dimensions({0}), mlir::ElementType::F32);
  TT_ASSERT_OK_AND_ASSIGN(
      DeviceBufferRef non_empty,
      DeviceBufferList::CreatePendingExecution(
          non_empty_shape, /*device_index=*/0, /*stream_id=*/0));
  non_empty.device_buffer_list()->IncrementLiveDataPtrs(non_empty.index());
  TT_ASSERT_OK_AND_ASSIGN(
      DeviceBufferRef zero_elem,
      DeviceBufferList::CreatePendingExecution(
          zero_elem_shape, /*device_index=*/0, /*stream_id=*/0));
  zero_elem.device_buffer_list()->IncrementLiveDataPtrs(zero_elem.index());
  TT_ASSERT_OK_AND_ASSIGN(
      DeviceBufferRef aliased,
      DeviceBufferList::CreatePendingExecution(
          non_empty_shape, /*device_index=*/0, /*stream_id=*/0));
  aliased.device_buffer_list()->IncrementLiveDataPtrs(aliased.index());
  aliased.device_buffer_list()->IncrementLiveDataPtrs(aliased.index());

  const auto create_with_donations = [&non_empty, &zero_elem, &aliased,
                                      &non_empty_shape](const EagerMode mode)
      -> absl::StatusOr<std::vector<DeviceBufferRef>> {
    SetEagerMode(mode);
    auto noop_builder = [](mlir::MlirBuilder&, absl::Span<mlir::MlirOp> inputs)
        -> absl::StatusOr<DynamicMlirOpResults> {
      return DynamicMlirOpResults{inputs[0]};
    };
    return DeviceBufferList::CreateDeferred(
        OpName::kAdd, std::move(noop_builder),
        /*inputs=*/{non_empty, zero_elem, aliased}, OpParamCacheKeys::Empty(),
        {non_empty_shape}, OpSplitMode::kNone, /*donated_indices=*/{0, 1, 2});
  };

  // When SupportsInplaceBufferDonation(mode) is true, only non-empty buffers
  // with exclusive ownership (`live_data_ptrs() == 1`) remain donated.
  TT_ASSERT_OK_AND_ASSIGN(std::vector<DeviceBufferRef> eager_outputs,
                          create_with_donations(EagerMode::kDeferAndFuse));
  ASSERT_EQ(eager_outputs.size(), 1);
  ASSERT_TRUE(eager_outputs[0].device_buffer_list()->deferred_op() != nullptr);
  EXPECT_THAT(
      eager_outputs[0].device_buffer_list()->deferred_op()->donated_indices(),
      testing::ElementsAre(0));

  // When SupportsInplaceBufferDonation(mode) is false, aliased non-empty inputs
  // stay donated, while 0-element inputs are still filtered out.
  TT_ASSERT_OK_AND_ASSIGN(
      std::vector<DeviceBufferRef> trace_outputs,
      create_with_donations(EagerMode::kInternalCompileFxGraph));
  ASSERT_EQ(trace_outputs.size(), 1);
  ASSERT_TRUE(trace_outputs[0].device_buffer_list()->deferred_op() != nullptr);
  EXPECT_THAT(
      trace_outputs[0].device_buffer_list()->deferred_op()->donated_indices(),
      testing::ElementsAre(0, 2));
}

}  // namespace
}  // namespace torch_tpu
