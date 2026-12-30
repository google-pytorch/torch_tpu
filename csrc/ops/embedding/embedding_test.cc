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

#include "csrc/ops/embedding/embedding.h"

#include <cstdint>
#include <limits>
#include <optional>
#include <string>

#include "absl/status/statusor.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/status_test_utils.h"
#include "gtest/gtest.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Support/LLVM.h"
#include "stablehlo/dialect/Register.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/FuncBuilder.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"

namespace torch_tpu {
namespace {

class EmbeddingRenormShloTest : public testing::Test {
 protected:
  EmbeddingRenormShloTest()
      : context_(), module_builder_(context_, mlir::unknownLoc(context_)) {
    mlir::DialectRegistry registry;
    mlir::stablehlo::registerAllDialects(registry);
    context_.appendDialectRegistry(registry);
    context_.loadAllAvailableDialects();
  }

  absl::StatusOr<mlir::OwningOpRef<mlir::ModuleOp>> LowerEmbeddingRenorm(
      const int64_t num_weights, const int64_t embedding_dim,
      const int64_t num_indices, const mlir::Type index_elem_type,
      const mlir::Type weight_elem_type = nullptr) {
    mlir::func::FunctionBuilder fb(module_builder_, "main");
    const mlir::Type resolved_weight_elem_type =
        weight_elem_type ? weight_elem_type : mlir::Float32Type::get(&context_);
    const mlir::RankedTensorType weight_type = mlir::RankedTensorType::get(
        {num_weights, embedding_dim}, resolved_weight_elem_type);
    const mlir::RankedTensorType indices_type =
        mlir::RankedTensorType::get({num_indices}, index_elem_type);
    mlir::MlirOp weight = mlir::func::Argument(fb, weight_type);
    mlir::MlirOp indices = mlir::func::Argument(fb, indices_type);

    TT_ASSIGN_OR_RETURN(
        mlir::MlirOp lowered,
        BuildEmbeddingRenormShlo(weight, indices, /*max_norm=*/1.0,
                                 /*norm_type=*/2.0));
    mlir::func::Return(fb, lowered);
    return module_builder_.build();
  }

  void VerifyInt32IndexWrapping(const int64_t num_weights,
                                const bool expect_widened_to_i64) {
    TT_ASSERT_OK_AND_ASSIGN(
        mlir::OwningOpRef<mlir::ModuleOp> module,
        LowerEmbeddingRenorm(num_weights, /*embedding_dim=*/4,
                             /*num_indices=*/2,
                             mlir::IntegerType::get(&context_, 32)));
    ASSERT_TRUE(mlir::succeeded(mlir::verify(*module)));

    bool found_i32_to_i64_convert = false;
    std::optional<int64_t> wrap_constant;
    const unsigned expected_bits = expect_widened_to_i64 ? 64 : 32;
    module->walk([&](mlir::stablehlo::ConvertOp convert_op) {
      const auto src_type =
          mlir::cast<mlir::RankedTensorType>(convert_op.getOperand().getType());
      const auto dst_type =
          mlir::cast<mlir::RankedTensorType>(convert_op.getType());
      if (src_type.getElementType().isInteger(32) &&
          dst_type.getElementType().isInteger(64)) {
        found_i32_to_i64_convert = true;
      }
    });
    module->walk([&](mlir::stablehlo::AddOp add_op) {
      const auto result_type =
          mlir::cast<mlir::RankedTensorType>(add_op.getType());
      if (!result_type.getElementType().isInteger(expected_bits)) {
        return;
      }
      if (auto rhs_const =
              add_op.getRhs().getDefiningOp<mlir::stablehlo::ConstantOp>()) {
        if (const auto dense =
                mlir::dyn_cast<mlir::DenseElementsAttr>(rhs_const.getValue());
            dense && dense.isSplat()) {
          wrap_constant =
              expect_widened_to_i64
                  ? dense.getSplatValue<int64_t>()
                  : static_cast<int64_t>(dense.getSplatValue<int32_t>());
        }
      }
    });

    EXPECT_EQ(found_i32_to_i64_convert, expect_widened_to_i64);
    EXPECT_EQ(wrap_constant, num_weights);
  }

  mlir::MLIRContext context_;
  mlir::ModuleBuilder module_builder_;
};

TEST_F(EmbeddingRenormShloTest,
       Int32IndicesWidenedToI64WhenNumWeightsExceedsInt32Max) {
  constexpr int64_t kNumWeights =
      static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1;
  VerifyInt32IndexWrapping(kNumWeights, /*expect_widened_to_i64=*/true);
}

TEST_F(EmbeddingRenormShloTest, Int32IndicesStayI32AtInt32MaxNumWeights) {
  constexpr int64_t kNumWeights = std::numeric_limits<int32_t>::max();
  VerifyInt32IndexWrapping(kNumWeights, /*expect_widened_to_i64=*/false);
}

TEST_F(EmbeddingRenormShloTest, Complex128UsesComplexOpInsteadOfDirectConvert) {
  const mlir::Type c128 =
      mlir::ComplexType::get(mlir::Float64Type::get(&context_));
  TT_ASSERT_OK_AND_ASSIGN(
      mlir::OwningOpRef<mlir::ModuleOp> module,
      LowerEmbeddingRenorm(/*num_weights=*/4, /*embedding_dim=*/3,
                           /*num_indices=*/2,
                           mlir::IntegerType::get(&context_, 64), c128));
  ASSERT_TRUE(mlir::succeeded(mlir::verify(*module)));

  bool found_complex_convert = false;
  bool found_complex_op = false;
  module->walk([&](mlir::stablehlo::ConvertOp convert_op) {
    const auto src_elem =
        mlir::cast<mlir::RankedTensorType>(convert_op.getOperand().getType())
            .getElementType();
    const auto dst_elem =
        mlir::cast<mlir::RankedTensorType>(convert_op.getType())
            .getElementType();
    if (mlir::isa<mlir::ComplexType>(src_elem) ||
        mlir::isa<mlir::ComplexType>(dst_elem)) {
      found_complex_convert = true;
    }
  });
  module->walk([&](mlir::stablehlo::ComplexOp) { found_complex_op = true; });

  EXPECT_FALSE(found_complex_convert);
  EXPECT_TRUE(found_complex_op);

  int f64_scatter_count = 0;
  bool found_complex_scatter = false;
  module->walk([&](mlir::stablehlo::ScatterOp scatter_op) {
    const auto elem_type =
        mlir::cast<mlir::RankedTensorType>(scatter_op.getResult(0).getType())
            .getElementType();
    if (elem_type.isF64()) {
      ++f64_scatter_count;
    } else if (mlir::isa<mlir::ComplexType>(elem_type)) {
      found_complex_scatter = true;
    }
  });
  EXPECT_EQ(f64_scatter_count, 2);
  EXPECT_FALSE(found_complex_scatter);
}

TEST_F(EmbeddingRenormShloTest, Complex64UsesSingleComplexScatter) {
  const mlir::Type c64 =
      mlir::ComplexType::get(mlir::Float32Type::get(&context_));
  TT_ASSERT_OK_AND_ASSIGN(
      mlir::OwningOpRef<mlir::ModuleOp> module,
      LowerEmbeddingRenorm(/*num_weights=*/4, /*embedding_dim=*/3,
                           /*num_indices=*/2,
                           mlir::IntegerType::get(&context_, 64), c64));
  ASSERT_TRUE(mlir::succeeded(mlir::verify(*module)));

  int complex64_scatter_count = 0;
  module->walk([&](mlir::stablehlo::ScatterOp scatter_op) {
    const auto elem_type =
        mlir::cast<mlir::RankedTensorType>(scatter_op.getResult(0).getType())
            .getElementType();
    if (elem_type == c64) {
      ++complex64_scatter_count;
    }
  });
  EXPECT_EQ(complex64_scatter_count, 1);
}

enum class DenseBackwardGradDtype { kBFloat16, kFloat16, kFloat32 };

class EmbeddingDenseBackwardShloTest
    : public EmbeddingRenormShloTest,
      public testing::WithParamInterface<DenseBackwardGradDtype> {
 protected:
  mlir::Type GetGradElementType() {
    switch (GetParam()) {
      case DenseBackwardGradDtype::kBFloat16:
        return mlir::BFloat16Type::get(&context_);
      case DenseBackwardGradDtype::kFloat16:
        return mlir::Float16Type::get(&context_);
      case DenseBackwardGradDtype::kFloat32:
        return mlir::Float32Type::get(&context_);
    }
  }
};

TEST_P(EmbeddingDenseBackwardShloTest,
       AccumulatesInFloat32WithoutScaleGradByFreq) {
  const mlir::Type grad_elem_type = GetGradElementType();
  mlir::func::FunctionBuilder fb(module_builder_, "main");
  mlir::MlirOp grad_output = mlir::func::Argument(
      fb, mlir::RankedTensorType::get({4, 8}, grad_elem_type));
  mlir::MlirOp indices = mlir::func::Argument(
      fb,
      mlir::RankedTensorType::get({4}, mlir::IntegerType::get(&context_, 64)));

  TT_ASSERT_OK_AND_ASSIGN(
      mlir::MlirOp lowered,
      BuildEmbeddingDenseBackwardShlo(grad_output, indices,
                                      /*num_weights=*/16,
                                      /*padding_idx=*/-1,
                                      /*scale_grad_by_freq=*/false));
  mlir::func::Return(fb, lowered);
  mlir::OwningOpRef<mlir::ModuleOp> module = module_builder_.build();
  ASSERT_TRUE(mlir::succeeded(mlir::verify(*module)));

  int f32_scatter_count = 0;
  module->walk([&](mlir::stablehlo::ScatterOp scatter_op) {
    const auto elem_type =
        mlir::cast<mlir::RankedTensorType>(scatter_op.getResult(0).getType())
            .getElementType();
    if (elem_type.isF32()) {
      ++f32_scatter_count;
    }
  });
  EXPECT_EQ(f32_scatter_count, 1);
  EXPECT_EQ(
      mlir::cast<mlir::RankedTensorType>(lowered.getType()).getElementType(),
      grad_elem_type);
}

INSTANTIATE_TEST_SUITE_P(
    GradDtypes, EmbeddingDenseBackwardShloTest,
    testing::Values(DenseBackwardGradDtype::kBFloat16,
                    DenseBackwardGradDtype::kFloat16,
                    DenseBackwardGradDtype::kFloat32),
    [](const testing::TestParamInfo<DenseBackwardGradDtype>& info)
        -> std::string {
      switch (info.param) {
        case DenseBackwardGradDtype::kBFloat16:
          return "BFloat16";
        case DenseBackwardGradDtype::kFloat16:
          return "Float16";
        case DenseBackwardGradDtype::kFloat32:
          return "Float32";
      }
    });

}  // namespace
}  // namespace torch_tpu
