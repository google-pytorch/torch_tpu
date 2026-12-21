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

#include "csrc/experimental/precompiled_kernels/matmul.h"

#include <cstdint>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/log/absl_check.h"
#include "absl/status/statusor.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/fingerprint_utils.h"
#include "csrc/common/shape.h"
#include "csrc/common/unbounded_dynamic_kernel_registry.h"
#include "csrc/experimental/precompiled_kernels/kernel_utils.h"
#include "csrc/ops/op_names.h"
#include "gtest/gtest.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"

namespace torch_tpu {
namespace {

using ::mlir::ElementType;
using ::mlir::stablehlo::Precision;

// Returns a matrix in the row-major layout of the kernels; see matmul.h.
Shape Matrix(const int64_t rows, const int64_t cols, const ElementType dtype) {
  Shape shape({rows, cols}, dtype);
  if (dtype == ElementType::BF16) {
    shape.set_layout({.minor_to_major = {1, 0}, .tiles = {{8, 128}, {2, 1}}});
  } else {
    shape.set_layout({.minor_to_major = {1, 0}, .tiles = {{8, 128}}});
  }
  return shape;
}

OpParamCacheKeys PrecisionParams(const Precision precision) {
  absl::StatusOr<OpParamCacheKeys> params =
      *OpParamCacheKeysBuilder().SetParam("precision", precision);
  ABSL_CHECK_OK(params);  // CRASH_OK=test setup
  return *std::move(params);
}

// Returns the extentless key under which tier-2 caches persist the kernel for
// two `dtype` matrices at `precision`.
ExtentlessKey MmKernelKey(const ElementType dtype, const Precision precision) {
  return ExtentlessKey(FingerprintCat(
      OpName::kMmOut, dtype,
      std::string_view(mlir::stablehlo::stringifyPrecision(precision))));
}

// torch.mm traces its precision op param and two rank-2 inputs and a rank-2
// output of one dtype; ATen rejects other operands first. So Python can't reach
// these.
TEST(MatmulTest, RejectsRequestsThatTorchMmCannotTrace) {
  const KernelBuilderRegistration registration =
      GetMatmulUnboundedDynamicKernel();
  const auto is_compatible = [&](const std::vector<Shape>& inputs,
                                 const std::vector<Shape>& outputs,
                                 const OpParamCacheKeys* params) {
    return registration.is_compatible({.op_name = OpName::kMmOut,
                                       .input_shapes = inputs,
                                       .output_shapes = outputs,
                                       .op_param_cache_keys = params});
  };
  const Shape a = Matrix(16, 128, ElementType::F32);
  const Shape b = Matrix(128, 128, ElementType::F32);
  const Shape out = Matrix(16, 128, ElementType::F32);
  const OpParamCacheKeys params =
      PrecisionParams(Precision::DEFAULT);  // EXPLICIT_PRECISION_OK=unit
  ASSERT_TRUE(is_compatible({a, b}, {out}, &params));

  absl::StatusOr<OpParamCacheKeys> extra_params =
      *OpParamCacheKeysBuilder()
           .SetParam("precision",
                     Precision::DEFAULT)  // EXPLICIT_PRECISION_OK=unit
           .SetParam("dim", int64_t{0});
  ASSERT_TRUE(extra_params.ok());
  EXPECT_FALSE(is_compatible({a, b}, {out}, nullptr));
  EXPECT_FALSE(is_compatible({a, b}, {out}, &*extra_params));
  EXPECT_FALSE(is_compatible({a}, {out}, &params));
  EXPECT_FALSE(is_compatible({a, b, b}, {out}, &params));
  EXPECT_FALSE(is_compatible({a, b}, {out, out}, &params));
  EXPECT_FALSE(
      is_compatible({a, Matrix(128, 128, ElementType::BF16)}, {out}, &params));
  EXPECT_FALSE(
      is_compatible({a, b}, {Matrix(16, 128, ElementType::BF16)}, &params));
  EXPECT_FALSE(is_compatible({Shape({2, 16, 128}, ElementType::F32), b}, {out},
                             &params));
}

// Tier-2 caches persist the storage keys, which no Python API exposes.
TEST(MatmulTest, BuilderReturnsTheStorageKeys) {
  const KernelBuilderRegistration registration =
      GetMatmulUnboundedDynamicKernel();
  const auto key =
      [&](const ElementType dtype,
          const Precision precision) -> std::optional<CompilationCacheKey> {
    const std::vector<Shape> inputs = {Matrix(16, 128, dtype),
                                       Matrix(128, 128, dtype)};
    const std::vector<Shape> outputs = {Matrix(16, 128, dtype)};
    const OpParamCacheKeys params = PrecisionParams(precision);
    const UnboundedDynamicKernelRequest request{.op_name = OpName::kMmOut,
                                                .input_shapes = inputs,
                                                .output_shapes = outputs,
                                                .op_param_cache_keys = &params};
    if (!registration.is_compatible(request)) {
      return std::nullopt;
    }
    std::optional<UnboundedDynamicKernel> kernel =
        registration.builder(request);
    if (!kernel.has_value()) {
      return std::nullopt;
    }
    return kernel->key;
  };

  // ID 1 is MatmulKernelId::kBlock512. BF16 shares the default precision key.
  for (const Precision precision : {
           Precision::DEFAULT,  // EXPLICIT_PRECISION_OK=unit
           Precision::HIGH,     // EXPLICIT_PRECISION_OK=unit
           Precision::HIGHEST,  // EXPLICIT_PRECISION_OK=unit
       }) {
    EXPECT_EQ(key(ElementType::F32, precision),
              MakeUnboundedDynamicKernelCacheKey(
                  MmKernelKey(ElementType::F32, precision), /*id_key=*/1));
    EXPECT_EQ(
        key(ElementType::BF16, precision),
        MakeUnboundedDynamicKernelCacheKey(
            MmKernelKey(ElementType::BF16,
                        Precision::DEFAULT),  // EXPLICIT_PRECISION_OK=unit
            /*id_key=*/1));
  }
}

}  // namespace
}  // namespace torch_tpu
