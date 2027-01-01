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

// ANY_OP_IMPL_FILENAME_OK=unit test file

#include "csrc/ops/view_decomposition/contiguous_to_view.h"

#include <cstdint>
#include <optional>
#include <vector>

#include "ATen/core/ATen_fwd.h"
#include "ATen/core/TensorBody.h"
#include "c10/core/ScalarType.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/status_test_utils.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/device_buffer_utils.h"
#include "csrc/eager/eager_mode.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/python_context.h"
#include "gtest/gtest.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"

namespace torch_tpu {
namespace {

class ContiguousToViewTest : public testing::Test {
 protected:
  void SetUp() override {
    prev_mode_ = GetEagerMode();
    SetEagerMode(EagerMode::kInternalDeferAll);
  }

  void TearDown() override { SetEagerMode(prev_mode_); }

 private:
  ScopedPythonContextCapturer capturer_{OpName::kTorchTpuOptimizationBarrier};
  EagerMode prev_mode_ = EagerMode::kDeferAndFuse;
};

TEST_F(ContiguousToViewTest, Fp4FastPathsReuseBufferAndAvoidExtraViewOp) {
  // Contiguous odd packed width (2, 3) -> unpacked (2, 6) reuses buffer.
  TT_ASSERT_OK_AND_ASSIGN(
      DeviceBufferRef odd_buf,
      CreateEmptyDeviceBufferRef({2, 6}, mlir::ElementType::F4E2M1FN));
  TT_ASSERT_OK_AND_ASSIGN(
      at::Tensor odd_tensor,
      ContiguousToView(odd_buf, /*target_strides=*/{3, 1},
                       /*target_storage_offset=*/0, /*packed_dim=*/1));
  EXPECT_EQ(odd_tensor.scalar_type(), at::kFloat4_e2m1fn_x2);
  EXPECT_EQ(odd_tensor.sizes(), at::IntArrayRef({2, 3}));
  EXPECT_EQ(odd_tensor.strides(), at::IntArrayRef({3, 1}));
  EXPECT_EQ(odd_tensor.storage_offset(), 0);
  TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef odd_base, GetBaseBuffer(odd_tensor));
  EXPECT_EQ(odd_base, odd_buf);

  // Non-overlapping transposed view (4, 4).t() -> unpacked (8, 4) skips
  // synthesizing a redundant view op in GetNonOverlappingWindows.
  TT_ASSERT_OK_AND_ASSIGN(
      DeviceBufferRef trans_buf,
      CreateEmptyDeviceBufferRef({8, 4}, mlir::ElementType::F4E2M1FN));
  TT_ASSERT_OK_AND_ASSIGN(
      at::Tensor trans_tensor,
      ContiguousToView(trans_buf, /*target_strides=*/{1, 4},
                       /*target_storage_offset=*/0, /*packed_dim=*/0));
  EXPECT_EQ(trans_tensor.sizes(), at::IntArrayRef({4, 4}));
  EXPECT_EQ(trans_tensor.strides(), at::IntArrayRef({1, 4}));
  TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef trans_base,
                          GetBaseBuffer(trans_tensor));
  EXPECT_EQ(trans_base.dimensions(), Dimensions({4, 8}));
  EXPECT_EQ(trans_buf.device_buffer_list()->num_child_ops(), 1);
}

TEST_F(ContiguousToViewTest, Fp4OddTrailingBaseShapeFlattensToEvenLastDim) {
  // (1, 3).t() -> packed (3, 1), strides (1, 3), unpacked (6, 1).
  TT_ASSERT_OK_AND_ASSIGN(
      DeviceBufferRef buf,
      CreateEmptyDeviceBufferRef({6, 1}, mlir::ElementType::F4E2M1FN));
  TT_ASSERT_OK_AND_ASSIGN(
      at::Tensor out,
      ContiguousToView(buf, /*target_strides=*/{1, 3},
                       /*target_storage_offset=*/0, /*packed_dim=*/0));
  EXPECT_EQ(out.sizes(), at::IntArrayRef({3, 1}));
  EXPECT_EQ(out.strides(), at::IntArrayRef({1, 3}));
  TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef base, GetBaseBuffer(out));
  EXPECT_EQ(base.dimensions(), Dimensions({6}));

  // Empty 3D transposed with odd trailing dim: (0, 3, 5).transpose(1, 2) ->
  // packed (0, 5, 3), strides (15, 1, 5), unpacked (0, 10, 3).
  TT_ASSERT_OK_AND_ASSIGN(
      DeviceBufferRef empty_buf,
      CreateZeroSizeDeviceBufferRef({0, 10, 3}, mlir::ElementType::F4E2M1FN));
  TT_ASSERT_OK_AND_ASSIGN(
      at::Tensor empty_out,
      ContiguousToView(empty_buf, /*target_strides=*/{15, 1, 5},
                       /*target_storage_offset=*/0, /*packed_dim=*/1));
  EXPECT_EQ(empty_out.sizes(), at::IntArrayRef({0, 5, 3}));
  EXPECT_EQ(empty_out.strides(), at::IntArrayRef({15, 1, 5}));
  TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef empty_base, GetBaseBuffer(empty_out));
  EXPECT_EQ(empty_base.dimensions(), Dimensions({0}));
}

TEST_F(ContiguousToViewTest, Fp4InvalidPackedDimReturnsInvalidArgument) {
  struct InvalidCase {
    Dimensions unpacked_dims;
    Strides target_strides;
    std::optional<int64_t> packed_dim;
  };
  const std::vector<InvalidCase> cases = {
      {{2, 6}, {3, 1}, std::nullopt},  // Missing packed_dim.
      {{2, 6}, {3, 1}, -1},            // Negative packed_dim.
      {{2, 6}, {3, 1}, 2},             // packed_dim >= rank.
      {{2, 6}, {6, 2}, 1},             // Non-unit stride on packed_dim.
      {{2, 3}, {3, 1}, 1},             // Odd unpacked dim on packed_dim.
  };
  for (const auto& c : cases) {
    TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef buf,
                            CreateEmptyDeviceBufferRef(
                                c.unpacked_dims, mlir::ElementType::F4E2M1FN));
    EXPECT_EQ(ContiguousToView(buf, c.target_strides,
                               /*target_storage_offset=*/0, c.packed_dim)
                  .status()
                  .code(),
              error::kInvalidArgument);
  }
}

}  // namespace
}  // namespace torch_tpu
