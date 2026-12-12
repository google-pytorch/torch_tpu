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
#include <memory>
#include <optional>
#include <vector>

#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/shape.h"
#include "csrc/common/status_test_utils.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/python_context.h"
#include "gtest/gtest.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"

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
  const DeviceBufferRef::Weak weak = keepalive->weak();

  {
    // Check that we can recover the original DeviceBufferRef while it exists.
    EXPECT_FALSE(weak.expired());
    const std::optional<DeviceBufferRef> recovered = weak.lock();
    ASSERT_TRUE(recovered.has_value());
    EXPECT_EQ(recovered->device_buffer_list().get(), list_addr);
    EXPECT_EQ(recovered->index(), index);
  }

  // The original DeviceBufferRef is dropped.
  keepalive.reset();

  // Check that the weak reference is now empty.
  EXPECT_TRUE(weak.expired());
  const std::optional<DeviceBufferRef> recovered = weak.lock();
  EXPECT_FALSE(recovered.has_value());
}

TEST(DeviceBufferRefTest, CreatePendingExecutionBoundedDynamicProducer) {
  const Shape shape(Dimensions{4}, mlir::ElementType::F32);
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef static_pending,
      DeviceBufferList::CreatePendingExecution(shape, 0, 0));
  EXPECT_EQ(static_pending.known_device_shape(), nullptr);
  EXPECT_FALSE(
      static_pending.device_buffer_list()->has_bounded_dynamic_producer());
  EXPECT_FALSE(static_pending.may_have_dynamic_on_device_shape());
  EXPECT_FALSE(static_pending.on_device_shape_is_dynamic());
  EXPECT_FALSE(MayHaveDynamicShapeInDeferredGraph(static_pending));

  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef dynamic_pending,
      DeviceBufferList::CreatePendingExecution(
          shape, 0, 0, PendingExecutionShapeKind::kBoundedDynamic));
  EXPECT_EQ(dynamic_pending.known_device_shape(), nullptr);
  EXPECT_TRUE(
      dynamic_pending.device_buffer_list()->has_bounded_dynamic_producer());
  EXPECT_TRUE(dynamic_pending.may_have_dynamic_on_device_shape());
  EXPECT_FALSE(dynamic_pending.on_device_shape_is_dynamic());
  EXPECT_TRUE(MayHaveDynamicShapeInDeferredGraph(dynamic_pending));
}

absl::StatusOr<DynamicMlirOpResults> DummyMlirBuilder(
    mlir::MlirBuilder& /*builder*/, absl::Span<mlir::MlirOp> /*inputs*/) {
  return DynamicMlirOpResults{};
}

TEST(DeviceBufferRefTest,
     MayHaveDynamicShapeInDeferredGraphTraversesDeferredInputs) {
  ScopedPythonContextCapturer capturer(OpName::kEmpty);
  const Shape shape(Dimensions{4}, mlir::ElementType::F32);
  TT_ASSERT_OK_AND_ASSIGN(
      std::vector<DeviceBufferRef> leaf_a_refs,
      DeviceBufferList::CreateDeferred(OpName::kAdd, DummyMlirBuilder, {},
                                       OpParamCacheKeys::Empty(), {shape}));
  TT_ASSERT_OK_AND_ASSIGN(
      std::vector<DeviceBufferRef> leaf_b_refs,
      DeviceBufferList::CreateDeferred(OpName::kAdd, DummyMlirBuilder, {},
                                       OpParamCacheKeys::Empty(), {shape}));
  DeviceBufferRef leaf_a = leaf_a_refs[0];
  DeviceBufferRef leaf_b = leaf_b_refs[0];

  TT_ASSERT_OK_AND_ASSIGN(
      std::vector<DeviceBufferRef> mid_left_refs,
      DeviceBufferList::CreateDeferred(OpName::kAdd, DummyMlirBuilder, {leaf_a},
                                       OpParamCacheKeys::Empty(), {shape}));
  TT_ASSERT_OK_AND_ASSIGN(std::vector<DeviceBufferRef> mid_right_refs,
                          DeviceBufferList::CreateDeferred(
                              OpName::kAdd, DummyMlirBuilder, {leaf_a, leaf_b},
                              OpParamCacheKeys::Empty(), {shape}));
  TT_ASSERT_OK_AND_ASSIGN(
      std::vector<DeviceBufferRef> root_refs,
      DeviceBufferList::CreateDeferred(OpName::kAdd, DummyMlirBuilder,
                                       {mid_left_refs[0], mid_right_refs[0]},
                                       OpParamCacheKeys::Empty(), {shape}));

  EXPECT_FALSE(MayHaveDynamicShapeInDeferredGraph(root_refs[0]));

  // Mark an ancestor dynamic after CreateDeferred so downstream buffers keep
  // has_bounded_dynamic_producer() == false and require DFS input traversal.
  ASSERT_TRUE(leaf_b
                  .MarkDynamic(/*dimension=*/0, /*lower_bound=*/2,
                               /*upper_bound=*/4)
                  .ok());
  EXPECT_FALSE(
      mid_right_refs[0].device_buffer_list()->has_bounded_dynamic_producer());
  EXPECT_FALSE(
      root_refs[0].device_buffer_list()->has_bounded_dynamic_producer());
  EXPECT_FALSE(MayHaveDynamicShapeInDeferredGraph(mid_left_refs[0]));
  EXPECT_TRUE(MayHaveDynamicShapeInDeferredGraph(mid_right_refs[0]));
  EXPECT_TRUE(MayHaveDynamicShapeInDeferredGraph(root_refs[0]));
}

TEST(DeferredOpTest, IsSideEffectingOpTracksDistributedAndExplicitSideEffects) {
  ScopedPythonContextCapturer capturer(OpName::kEmpty);
  const Shape shape(Dimensions{4}, mlir::ElementType::F32);

  TT_ASSERT_OK_AND_ASSIGN(
      std::vector<DeviceBufferRef> multi_device_pure_refs,
      DeviceBufferList::CreateDeferred(
          OpName::kCustomKernel, DummyMlirBuilder, {},
          OpParamCacheKeys::Empty(), {shape}, OpSplitMode::kNone,
          /*donated_indices=*/{},
          DeviceAssignment(/*local=*/{0, 1}, /*global=*/{0, 1, 2, 3},
                           /*contains_pallas_kernel=*/true),
          OpSideEffects::kNone));
  EXPECT_EQ(multi_device_pure_refs[0].deferred_op()->side_effects(),
            OpSideEffects::kNone);
  EXPECT_FALSE(IsSideEffectingOp(*multi_device_pure_refs[0].deferred_op()));

  TT_ASSERT_OK_AND_ASSIGN(
      std::vector<DeviceBufferRef> explicit_effect_refs,
      DeviceBufferList::CreateDeferred(
          OpName::kCustomKernel, DummyMlirBuilder, {},
          OpParamCacheKeys::Empty(), {shape}, OpSplitMode::kNone,
          /*donated_indices=*/{}, DeviceAssignment{}, OpSideEffects::kLocal));
  EXPECT_EQ(explicit_effect_refs[0].deferred_op()->side_effects(),
            OpSideEffects::kLocal);
  EXPECT_TRUE(IsSideEffectingOp(*explicit_effect_refs[0].deferred_op()));

  for (const OpName op_name :
       {OpName::kDistributedAllReduce, OpName::kRaggedAllToAll,
        OpName::kRaggedAllToAllOut}) {
    TT_ASSERT_OK_AND_ASSIGN(
        std::vector<DeviceBufferRef> distributed_refs,
        DeviceBufferList::CreateDeferred(op_name, DummyMlirBuilder, {},
                                         OpParamCacheKeys::Empty(), {shape}));
    EXPECT_EQ(distributed_refs[0].deferred_op()->side_effects(),
              OpSideEffects::kCollective);
    EXPECT_TRUE(IsSideEffectingOp(*distributed_refs[0].deferred_op()));
  }
}

}  // namespace
}  // namespace torch_tpu
