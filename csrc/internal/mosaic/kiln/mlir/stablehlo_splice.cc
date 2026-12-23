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

#include "csrc/internal/mosaic/kiln/mlir/stablehlo_splice.h"

#include <cstdint>
#include <string_view>

#include "absl/base/casts.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "csrc/common/error_utils.h"
#include "csrc/internal/mosaic/kiln/core/context.h"
#include "csrc/internal/mosaic/kiln/core/dtype.h"
#include "csrc/internal/mosaic/kiln/core/tile.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/LogicalResult.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/Passes.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/FuncBuilder.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"
#include "stablehlo/transforms/PassUtils.h"
#include "stablehlo/transforms/Passes.h"

namespace torch_tpu::kiln {
namespace {

using TensorValue = mlir::TypedValue<mlir::RankedTensorType>;
using VectorValue = mlir::TypedValue<mlir::VectorType>;

// Kiln tiles (and Mosaic's native IR) are vectors; the spliced StableHLO ops
// take and produce tensors. These two bridges convert between them.
TensorValue VectorToTensor(mlir::ImplicitLocOpBuilder& b, VectorValue vec) {
  mlir::VectorType vty = vec.getType();
  mlir::Value empty =
      mlir::tensor::EmptyOp::create(b, vty.getShape(), vty.getElementType());

  mlir::Value c0 = mlir::arith::ConstantIndexOp::create(b, 0);
  llvm::SmallVector<mlir::Value> indices(vty.getRank(), c0);
  llvm::SmallVector<bool> in_bounds(vty.getRank(), true);

  return mlir::vector::TransferWriteOp::create(b, vec, empty, indices,
                                               llvm::ArrayRef<bool>(in_bounds))
      .getResult();
}

VectorValue TensorToVector(mlir::ImplicitLocOpBuilder& b, TensorValue tensor) {
  mlir::RankedTensorType tty = tensor.getType();
  auto vty = mlir::VectorType::get(tty.getShape(), tty.getElementType());

  mlir::Value c0 = mlir::arith::ConstantIndexOp::create(b, 0);
  llvm::SmallVector<mlir::Value> indices(tty.getRank(), c0);
  llvm::SmallVector<bool> in_bounds(tty.getRank(), true);
  // The whole tensor is read in bounds, so the padding is never used.
  mlir::Value padding = mlir::arith::ConstantOp::create(
      b, tty.getElementType(), b.getZeroAttr(tty.getElementType()));

  return mlir::vector::TransferReadOp::create(b, vty, tensor, indices, padding,
                                              llvm::ArrayRef<bool>(in_bounds))
      .getResult();
}

// Demotes every f64 result (and constant) of `op` to f32. Operands are already
// demoted because producers are visited first.
void DemoteF64(mlir::Operation* op) {
  auto f32 = mlir::Float32Type::get(op->getContext());
  for (mlir::OpResult result : op->getResults()) {
    auto shaped = mlir::dyn_cast<mlir::RankedTensorType>(result.getType());
    if (shaped && shaped.getElementType().isF64()) {
      result.setType(mlir::RankedTensorType::get(shaped.getShape(), f32));
    }
  }
  if (auto constant = mlir::dyn_cast<mlir::stablehlo::ConstantOp>(op)) {
    auto attr = mlir::dyn_cast<mlir::DenseElementsAttr>(constant.getValue());
    if (attr && attr.getElementType().isF64()) {
      constant.setValueAttr(attr.mapValues(f32, [](const llvm::APFloat& v) {
        const float f = static_cast<float>(v.convertToDouble());
        return llvm::APInt(32, absl::bit_cast<uint32_t>(f));
      }));
    }
  }
}

// The Taylor series x + x^2/2 + x^3/6 + x^4/24, as the product
// x * (1 + x/2 * (1 + x/3 * (1 + x/4))). The product form keeps -0 as -0.
mlir::Value Expm1TaylorSeries(mlir::ImplicitLocOpBuilder& b, mlir::Value x) {
  const mlir::Value one =
      mlir::stablehlo::getConstantLike(b, b.getLoc(), 1.0, x);
  mlir::Value series = one;
  for (const double n : {4.0, 3.0, 2.0}) {
    // series = 1 + x/n * series
    const mlir::Value x_over_n = mlir::stablehlo::MulOp::create(
        b, x, mlir::stablehlo::getConstantLike(b, b.getLoc(), 1 / n, x));
    series = mlir::stablehlo::AddOp::create(
        b, one, mlir::stablehlo::MulOp::create(b, x_over_n, series));
  }
  return mlir::stablehlo::MulOp::create(b, x, series);
}

// Builds expm1(x) = exp(x) - 1 from ops that Mosaic supports, in f32.
// Near 0, exp(x) - 1 subtracts two numbers that are almost equal. TPU exp has a
// relative error of about 2e-6, so the result is off by about 2e-6 / |x|.
// For |x| < 0.2, the Taylor series is more accurate: its relative error is
// about x^4/120. At |x| = 0.2, both errors are about 1e-5.
mlir::Value Expm1(mlir::ImplicitLocOpBuilder& b, mlir::Value x) {
  const auto type = mlir::cast<mlir::RankedTensorType>(x.getType());
  if (!type.getElementType().isF32()) {
    const mlir::Value x_f32 = mlir::stablehlo::ConvertOp::create(
        b, mlir::RankedTensorType::get(type.getShape(), b.getF32Type()), x);
    return mlir::stablehlo::ConvertOp::create(b, type, Expm1(b, x_f32));
  }

  const mlir::Value series = Expm1TaylorSeries(b, x);

  const mlir::Value exp_minus_one = mlir::stablehlo::SubtractOp::create(
      b, mlir::stablehlo::ExpOp::create(b, x),
      mlir::stablehlo::getConstantLike(b, b.getLoc(), 1.0, x));

  const mlir::Value small = mlir::stablehlo::CompareOp::create(
      b, mlir::stablehlo::AbsOp::create(b, x),
      mlir::stablehlo::getConstantLike(b, b.getLoc(), 0.2, x),
      mlir::stablehlo::ComparisonDirection::LT);
  return mlir::stablehlo::SelectOp::create(b, small, series, exp_minus_one);
}

// Float sign(x) = x > 0 ? 1 : (x < 0 ? -1 : x); returning x keeps +-0 and NaN.
mlir::Value Sign(mlir::ImplicitLocOpBuilder& b, mlir::Value x) {
  const mlir::Value zero =
      mlir::stablehlo::getConstantLike(b, b.getLoc(), 0.0, x);
  const mlir::Value negative = mlir::stablehlo::CompareOp::create(
      b, x, zero, mlir::stablehlo::ComparisonDirection::LT);
  const mlir::Value positive = mlir::stablehlo::CompareOp::create(
      b, x, zero, mlir::stablehlo::ComparisonDirection::GT);
  const mlir::Value negative_or_x = mlir::stablehlo::SelectOp::create(
      b, negative, mlir::stablehlo::getConstantLike(b, b.getLoc(), -1.0, x), x);
  return mlir::stablehlo::SelectOp::create(
      b, positive, mlir::stablehlo::getConstantLike(b, b.getLoc(), 1.0, x),
      negative_or_x);
}

// Rebuilds ops Mosaic can't legalize from supported ones: expm1 (math.expm1)
// and float sign (math.copysign), which TorchTPU's tanh lowering uses. Returns
// false, emitting nothing, for any other op.
bool RewriteUnsupportedOp(mlir::ImplicitLocOpBuilder& b, mlir::Operation& op,
                          mlir::IRMapping& mapping) {
  if (!mlir::isa<mlir::stablehlo::Expm1Op, mlir::stablehlo::SignOp>(op)) {
    return false;
  }
  const mlir::Value x = mapping.lookup(op.getOperand(0));
  if (!mlir::isa<mlir::FloatType>(
          mlir::cast<mlir::RankedTensorType>(x.getType()).getElementType())) {
    return false;
  }
  mapping.map(op.getResult(0), mlir::isa<mlir::stablehlo::Expm1Op>(op)
                                   ? Expm1(b, x)
                                   : Sign(b, x));
  return true;
}

// Clones `op` at the insertion point. Converts that become identities after
// f64 demotion are dropped.
void CloneOp(mlir::ImplicitLocOpBuilder& b, mlir::Operation& op,
             mlir::IRMapping& mapping) {
  if (auto convert = mlir::dyn_cast<mlir::stablehlo::ConvertOp>(op)) {
    mlir::Value in = mapping.lookup(convert.getOperand());
    mlir::Type out_elt =
        mlir::cast<mlir::RankedTensorType>(convert.getType()).getElementType();
    if (out_elt.isF64()) out_elt = b.getF32Type();
    if (out_elt ==
        mlir::cast<mlir::RankedTensorType>(in.getType()).getElementType()) {
      mapping.map(convert.getResult(), in);
      return;
    }
  }
  if (RewriteUnsupportedOp(b, op, mapping)) return;
  DemoteF64(b.clone(op, mapping));
}

// Kiln dtype of a spliced result; f64 results are demoted to f32.
absl::StatusOr<DType> DTypeOf(mlir::Type element_type) {
  if (element_type.isF32() || element_type.isF64()) return f32;
  if (element_type.isBF16()) return bf16;
  if (element_type.isF16()) return f16;
  if (element_type.isInteger(1)) return bool_;
  if (element_type.isUnsignedInteger(8)) return u8;
  if (element_type.isUnsignedInteger(16)) return u16;
  if (element_type.isUnsignedInteger(32)) return u32;
  if (element_type.isInteger(8)) return i8;
  if (element_type.isInteger(16)) return i16;
  if (element_type.isInteger(32)) return i32;
  return TT_ERROR(  // ERROR_COV_INFEASIBLE=mod_to_mlir enforces float32 or bool
                    // return dtype.
             error::kInvalidArgument)
         << "unsupported StableHLO result element type";
}

absl::StatusOr<Tile> SpliceStablehloModule(
    mlir::OwningOpRef<mlir::ModuleOp> module, llvm::ArrayRef<Tile> args) {
  mlir::ImplicitLocOpBuilder& b = internal::CurrentBuilder();
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=mod_to_mlir always produces valid MLIR.
      module, error::kInvalidArgument)
      << "failed to parse the StableHLO module";
  // Add CHLO pass (needed for some ops like integer floor division)
  mlir::PassManager pm(b.getContext());
  pm.nest<mlir::func::FuncOp>().addPass(
      mlir::stablehlo::createChloLegalizeToStablehloPass());
  pm.addPass(mlir::createCanonicalizerPass());
  const bool legalized = llvm::succeeded(pm.run(*module));
  TT_RET_CHECK(legalized, error::kInternal)  // ERROR_COV_INFEASIBLE=not by mods
      << "failed to legalize the module to StableHLO";
  auto main = module->lookupSymbol<mlir::func::FuncOp>("main");
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=mod_to_mlir always emits @main.
      main, error::kInvalidArgument)
      << "module has no @main";
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=mod_to_mlir matches ApplyMods argument
                 // count.
      main.getNumArguments() == args.size(), error::kInvalidArgument)
      << "@main takes " << main.getNumArguments() << " arguments, got "
      << args.size();
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=mod_to_mlir always returns a single
                 // tensor.
      main.getNumResults() == 1, error::kInvalidArgument)
      << "@main must return exactly one tensor";
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=mod_to_mlir always emits a single-block
                 // @main.
      main.getBody().hasOneBlock(), error::kInvalidArgument)
      << "@main must have exactly one block";
  auto ret = mlir::dyn_cast<mlir::func::ReturnOp>(main.front().getTerminator());
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=mod_to_mlir always ends in func.return.
      ret, error::kInvalidArgument)
      << "@main must end in func.return";

  // Validate against the signature before emitting anything, so a failed
  // splice leaves the kernel untouched.
  llvm::SmallVector<VectorValue> vectors;
  for (int64_t i = 0; i < args.size(); ++i) {
    vectors.push_back(mlir::cast<VectorValue>(internal::unwrap(args[i])));
    mlir::VectorType vty = vectors.back().getType();
    TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=mod_to_mlir traces args at the exact
                   // tile shape and dtypes.
        mlir::RankedTensorType::get(vty.getShape(), vty.getElementType()) ==
            main.getArgument(i).getType(),
        error::kInvalidArgument)
        << "@main argument " << i << " does not match the tile's type";
  }
  auto result_type =
      mlir::dyn_cast<mlir::RankedTensorType>(main.getResultTypes().front());
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=mod_to_mlir always returns a ranked
                 // tensor.
      result_type, error::kInvalidArgument)
      << "@main must return a ranked tensor";
  TT_ASSIGN_OR_RETURN(const DType dtype, DTypeOf(result_type.getElementType()));
  // If @main returns one of its arguments (an identity mod), emit nothing and
  // return that argument.
  if (auto arg = mlir::dyn_cast<mlir::BlockArgument>(ret.getOperand(0))) {
    return args[arg.getArgNumber()];
  }

  mlir::IRMapping mapping;
  for (int64_t i = 0; i < args.size(); ++i) {
    mapping.map(main.getArgument(i), VectorToTensor(b, vectors[i]));
  }
  for (mlir::Operation& op : main.front().without_terminator()) {
    CloneOp(b, op, mapping);
  }
  auto result = mlir::cast<TensorValue>(mapping.lookup(ret.getOperand(0)));
  // The IR of tiles is signless.
  if (!result.getType().getElementType().isSignlessIntOrFloat()) {
    result = mlir::cast<TensorValue>(
        mlir::stablehlo::BitcastConvertOp::create(
            b, result_type.clone(internal::ToMlirType(dtype)), result)
            .getResult());
  }
  return internal::wrap<Tile>(TensorToVector(b, result), dtype);
}

}  // namespace

absl::StatusOr<Tile> SpliceStablehlo(std::string_view mlir_text,
                                     llvm::ArrayRef<Tile> args) {
  return SpliceStablehloModule(
      mlir::parseSourceString<mlir::ModuleOp>(
          llvm::StringRef(mlir_text.data(), mlir_text.size()),
          internal::CurrentBuilder().getContext()),
      args);
}

absl::StatusOr<Tile> SpliceStablehlo(StablehloBuilderFn tile_builder,
                                     llvm::ArrayRef<Tile> args) {
  mlir::ImplicitLocOpBuilder& kernel_builder = internal::CurrentBuilder();
  mlir::ModuleBuilder module_builder(*kernel_builder.getContext(),
                                     kernel_builder.getLoc());
  mlir::func::FunctionBuilder function_builder(module_builder, "main");
  llvm::SmallVector<mlir::MlirOp> argument_ops;
  for (const Tile& arg : args) {
    auto tile_type =
        mlir::cast<mlir::VectorType>(internal::unwrap(arg).getType());
    auto tensor_type = mlir::RankedTensorType::get(tile_type.getShape(),
                                                   tile_type.getElementType());
    mlir::MlirOp argument_op =
        mlir::func::Argument(function_builder, tensor_type);
    // The IR of unsigned tiles is signless, but op builders read the signedness
    // from the element type.
    if (arg.dtype().IsUnsigned()) {
      argument_op = mlir::stablehlo::BitcastConvert(
          tensor_type.clone(kernel_builder.getIntegerType(
              arg.dtype().GetIntOrFloatBitWidth(), /*isSigned=*/false)),
          argument_op);
    }
    argument_ops.push_back(argument_op);
  }
  TT_ASSIGN_OR_RETURN(mlir::MlirOp result_op,
                      tile_builder(absl::MakeSpan(argument_ops)));
  mlir::func::Return(function_builder, result_op);
  return SpliceStablehloModule(module_builder.build(), args);
}

}  // namespace torch_tpu::kiln
