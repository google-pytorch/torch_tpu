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

#include "csrc/internal/compile/dispatch_while_loop.h"

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "ATen/core/TensorBody.h"
#include "absl/cleanup/cleanup.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/absl_check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "c10/core/Device.h"
#include "c10/core/StorageImpl.h"
#include "c10/util/ArrayRef.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/compilation.h"
#include "csrc/common/device_type.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/dtype.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/mlir_error_utils.h"
#include "csrc/common/shape.h"
#include "csrc/common/to_string.h"
#include "csrc/common/utils.h"
#include "csrc/eager/current_stream.h"
#include "csrc/eager/device_assignment.h"
#include "csrc/eager/device_assignment_pipeline.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/device_buffer_utils.h"
#include "csrc/eager/op_dispatcher.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/python_context.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/LLVM.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "torch/headeronly/core/DeviceType.h"
#include "xla/mlir/utils/error_util.h"
#include "xla/shape.h"

namespace torch_tpu {
namespace {

[[nodiscard]] std::string FormatTensorType(const mlir::Type type) {
  if (const auto unranked = mlir::dyn_cast<mlir::UnrankedTensorType>(type)) {
    return absl::StrCat("unranked ",
                        FormatElementTypeForError(unranked.getElementType()),
                        " tensor");
  }
  const auto ranked = mlir::dyn_cast<mlir::RankedTensorType>(type);
  if (ranked == nullptr) {
    return "non-tensor type";
  }
  std::string result =
      absl::StrCat(ranked.getRank(), "D ",
                   FormatElementTypeForError(ranked.getElementType()),
                   " tensor with shape ", MlirShapeToString(ranked.getShape()));
  if (ranked.getEncoding() != nullptr) {
    absl::StrAppend(&result, " and encoding");
  }
  return result;
}

absl::Status ValidateStaticInputMatches(const DeviceBufferRef& input,
                                        const mlir::Type expected_type) {
  const Shape& actual = input.shape();
  const xla::Shape* const known_shape = input.known_device_shape();
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Validated earlier by while_loop.py.
      actual.dynamic_dimensions().empty() &&
          !actual.on_device_shape_is_dynamic() &&
          (known_shape == nullptr || !known_shape->is_dynamic()),
      error::kInvalidArgument)
      << "expected static shape, got dynamic shape "
      << ToString(actual.dimensions());
  const mlir::Type actual_type = mlir::makeTensorType(
      *expected_type.getContext(), actual.dimensions(), actual.dtype());
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Validated earlier by while_loop.py and
                 // build_mlir.
      expected_type == actual_type, error::kInvalidArgument)
      << "expected " << FormatTensorType(expected_type) << ", got "
      << FormatTensorType(actual_type);
  return absl::OkStatus();
}

// Returns whether `buffer_dims` equals `input_sizes` with the last dimension
// multiplied by `packing_factor`.
[[nodiscard]] bool IsPackedAlongLastDimension(
    const Dimensions& buffer_dims, const c10::IntArrayRef input_sizes,
    const int64_t packing_factor) {
  if (buffer_dims.empty() || buffer_dims.size() != input_sizes.size()) {
    return false;
  }
  const size_t last = buffer_dims.size() - 1;
  return std::equal(buffer_dims.begin(), buffer_dims.begin() + last,
                    input_sizes.begin()) &&
         buffer_dims[last] % packing_factor == 0 &&
         buffer_dims[last] / packing_factor == input_sizes[last];
}

// Verifies that packed sub-byte inputs (e.g., `float4_e2m1fn_x2`) have their
// packing factor applied to the last dimension, so their buffers match the
// traced `@main` argument types and `MakeTensor` recovers
// `carries[i].sizes()` from `output_shapes[i]`.
absl::Status ValidatePackedSubByteInputs(
    const absl::Span<const at::Tensor> carries,
    const absl::Span<const at::Tensor> additional_inputs,
    const absl::Span<const DeviceBufferRef> input_refs) {
  for (size_t i = 0; i < input_refs.size(); ++i) {
    const mlir::ElementType dtype = input_refs[i].shape().dtype();
    if (!IsPackedSubByteType(dtype)) {
      continue;
    }
    const Dimensions& dims = input_refs[i].shape().dimensions();
    const c10::IntArrayRef input_sizes =
        i < carries.size() ? carries[i].sizes()
                           : additional_inputs[i - carries.size()].sizes();
    TT_RET_CHECK(IsPackedAlongLastDimension(dims, input_sizes,
                                            TorchPackingFactor(dtype)),
                 error::kPythonNotImplementedError)
        << "packed sub-byte input " << i << " must be packed along the last "
        << "dimension; got buffer shape " << ToString(dims)
        << " for input shape " << ToString(input_sizes);
  }
  return absl::OkStatus();
}

absl::StatusOr<mlir::func::FuncOp> LookupAndValidateModuleStructure(
    const std::shared_ptr<ContextedModule>& module,
    const std::string_view label, const size_t expected_num_inputs) {
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=build_mlir returns a non-null module.
      module != nullptr && module->get() != nullptr, error::kInvalidArgument)
      << label << " must not be null";
  const DeviceAssignment& da = module->device_assignment();
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Extracted modules only populate global
                 // or contains_pallas_kernel with a non-empty local
                 // device_assignment.
      !da.local.empty() || (da.global.empty() && !da.contains_pallas_kernel),
      error::kInternal)
      << label
      << " cannot set global device_assignment or Pallas kernel flag when "
         "local device_assignment is empty";

  mlir::ModuleOp src_mod = module->get();
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=build_mlir emits modules without
                 // top-level discardable or DLTI attributes.
      src_mod->getDiscardableAttrs().empty() && !src_mod.getDltiAttr(),
      error::kPythonNotImplementedError)
      << label << " with module attributes is not yet supported";

  mlir::func::FuncOp main_func =
      src_mod.lookupSymbol<mlir::func::FuncOp>("main");
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=build_mlir always defines @main.
      main_func != nullptr && !main_func.isDeclaration(),
      error::kInvalidArgument)
      << label << " must define a @main function";

  for (mlir::Operation& op : src_mod.getBody()->getOperations()) {
    if (&op == main_func.getOperation()) {
      continue;
    }
    auto helper = mlir::dyn_cast<mlir::func::FuncOp>(op);
    TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=build_mlir only emits defined helper
                   // functions at module scope.
        helper != nullptr && !helper.isDeclaration(), error::kInvalidArgument)
        << label << " top-level helper operations must be defined functions";
  }
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=build_mlir never emits recursive calls
                 // to @main.
      mlir::SymbolTable::symbolKnownUseEmpty(main_func.getOperation(),
                                             src_mod.getOperation()),
      error::kInvalidArgument)
      << label << " must not reference @main";

  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=build_mlir emits single-block @main.
      main_func.getBlocks().size() == 1, error::kInvalidArgument)
      << "expected " << label << " @main to have 1 block, got "
      << main_func.getBlocks().size();
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=build_mlir terminates @main with
                 // func.return.
      mlir::isa<mlir::func::ReturnOp>(main_func.front().getTerminator()),
      error::kInvalidArgument)
      << label << " @main must end with a return terminator";

  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=build_mlir emits @main without
                 // function-level attributes.
      main_func->getDiscardableAttrs().empty() && !main_func.getDltiAttr(),
      error::kPythonNotImplementedError)
      << label << " @main attributes are not yet supported";
  for (unsigned i = 0; i < main_func.getNumArguments(); ++i) {
    const mlir::DictionaryAttr arg_attrs = main_func.getArgAttrDict(i);
    // Allow `jax.buffer_donor` on `@main` arguments so carry donation can be
    // forwarded from `body_module` in `ExtractDonatedCarryIndices`.
    const bool has_unsupported_arg_attr =
        arg_attrs != nullptr &&
        llvm::any_of(arg_attrs, [](const mlir::NamedAttribute attr) {
          return attr.getName() != "jax.buffer_donor";
        });
    TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=build_mlir only attaches
                   // jax.buffer_donor on @main arguments.
        !has_unsupported_arg_attr, error::kPythonNotImplementedError)
        << label << " @main argument " << i
        << " attributes are not yet supported";
  }
  for (unsigned i = 0; i < main_func.getNumResults(); ++i) {
    const mlir::DictionaryAttr result_attrs = main_func.getResultAttrDict(i);
    TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Validated earlier by while_loop.py
                   // (pinned-host outputs are rejected before build_mlir).
        result_attrs == nullptr || result_attrs.empty(),
        error::kPythonNotImplementedError)
        << label << " @main result " << i
        << " attributes are not yet supported";
  }

  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=while_loop.py passes matching argument
                 // counts to build_mlir.
      main_func.getNumArguments() == expected_num_inputs,
      error::kInvalidArgument)
      << "expected " << label << " @main to take "
      << FormatCount(static_cast<int64_t>(expected_num_inputs), "argument",
                     "arguments")
      << ", got " << main_func.getNumArguments();
  return main_func;
}

absl::Status ValidateInputsMatch(
    mlir::func::FuncOp main_func, const std::string_view label,
    const absl::Span<const DeviceBufferRef> inputs) {
  const mlir::ArrayRef<mlir::Type> arg_types = main_func.getArgumentTypes();
  for (size_t i = 0; i < inputs.size(); ++i) {
    TT_RETURN_IF_ERROR(ValidateStaticInputMatches(inputs[i], arg_types[i]))
            .SetPrepend()
        << "failed to validate " << label << " input " << i << ": ";
  }
  return absl::OkStatus();
}

[[nodiscard]] mlir::OwningOpRef<mlir::ModuleOp> ParseSerializedWhileModule(
    mlir::MLIRContext& context, const std::string_view bytecode) {
  mlir::BaseScopedDiagnosticHandler diag_handler(&context);
  mlir::OwningOpRef<mlir::ModuleOp> src_mod =
      mlir::parseSourceString<mlir::ModuleOp>(bytecode,
                                              mlir::ParserConfig{&context});
  ABSL_CHECK(src_mod.get() != nullptr)  // CRASH_OK=Serialized from valid
                                        // module.
      << ConsumeMlirDiagnostics(diag_handler,
                                "failed to parse serialized while_loop module");
  return src_mod;
}

[[nodiscard]] mlir::func::FuncOp LookupSerializedMain(mlir::ModuleOp src_mod) {
  mlir::func::FuncOp src_main =
      src_mod.lookupSymbol<mlir::func::FuncOp>("main");
  ABSL_CHECK(src_main != nullptr)  // CRASH_OK=Validated at dispatch time.
      << "Missing @main function in serialized while_loop module. This is a "
         "TorchTPU bug.";
  return src_main;
}

absl::Status ValidateLoweredInputsMatch(
    mlir::func::FuncOp src_main, const std::string_view label,
    const absl::Span<const mlir::MlirOp> op_inputs) {
  const mlir::ArrayRef<mlir::Type> expected_types = src_main.getArgumentTypes();
  ABSL_CHECK_EQ(op_inputs.size(), expected_types.size())  // CRASH_OK=Validated
                                                          // at dispatch time.
      << "Expected input count to match. This is a TorchTPU bug.";
  for (size_t i = 0; i < op_inputs.size(); ++i) {
    const mlir::Type actual_type = op_inputs[i].getValue().getType();
    TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Internal invariant validated at
                   // dispatch time; not reachable from public APIs.
        actual_type == expected_types[i], error::kInternal)
        << "expected " << label << " input " << i << " to be "
        << FormatTensorType(expected_types[i]) << ", got "
        << FormatTensorType(actual_type);
  }
  return absl::OkStatus();
}

// Imports `src_mod`'s helper functions into `dst_st`, renaming all colliding
// symbols before cloning so nested `@outer -> @inner` chains stay valid.
absl::Status ImportWhileHelpers(mlir::SymbolTable& dst_st,
                                mlir::ModuleOp src_mod,
                                mlir::func::FuncOp src_main) {
  llvm::SmallVector<mlir::func::FuncOp> helpers;
  for (mlir::func::FuncOp func : src_mod.getOps<mlir::func::FuncOp>()) {
    if (func != src_main) {
      helpers.push_back(func);
    }
  }
  // TODO: b/556849778 - Consolidate symbol-table cloning and renaming with
  // ImportSubgraphSymbols and ImportStepFunctionCallees.
  if (helpers.empty()) {
    return absl::OkStatus();
  }
  mlir::SymbolTable src_st(src_mod);
  for (mlir::func::FuncOp helper : helpers) {
    if (dst_st.lookup(helper.getName()) != nullptr) {
      TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Helper symbol references stay
                     // local to src_mod and are always rewritable.
          mlir::succeeded(
              src_st.renameToUnique(helper.getOperation(), &dst_st)),
          error::kInternal)
          << "failed to rename colliding while_loop helper symbol '"
          << helper.getName().str() << "'";
    }
  }
  for (mlir::func::FuncOp helper : helpers) {
    auto cloned = mlir::cast<mlir::func::FuncOp>(helper->clone());
    cloned.setVisibility(mlir::SymbolTable::Visibility::Private);
    dst_st.insert(cloned);
  }
  return absl::OkStatus();
}

// Clones `src_main`'s operations into the current insertion block with
// `carry_values` and `additional_ops` bound to `src_main`'s arguments, and
// returns the mapped `func.return` operands.
[[nodiscard]] llvm::SmallVector<mlir::Value> CloneMainOps(
    mlir::OpBuilder& op_builder, mlir::func::FuncOp src_main,
    const mlir::ValueRange carry_values,
    const absl::Span<const mlir::MlirOp> additional_ops) {
  mlir::IRMapping mapper;
  const size_t num_carries = carry_values.size();
  for (size_t i = 0; i < num_carries; ++i) {
    mapper.map(src_main.getArgument(i), carry_values[i]);
  }
  for (size_t j = 0; j < additional_ops.size(); ++j) {
    mapper.map(src_main.getArgument(num_carries + j),
               additional_ops[j].getValue());
  }

  mlir::Block& src_block = src_main.front();
  for (mlir::Operation& op : src_block.without_terminator()) {
    op_builder.clone(op, mapper);
  }

  mlir::Operation* const terminator = src_block.getTerminator();
  llvm::SmallVector<mlir::Value> return_values;
  return_values.reserve(terminator->getNumOperands());
  for (const mlir::Value operand : terminator->getOperands()) {
    return_values.push_back(mapper.lookup(operand));
  }
  return return_values;
}

// Clones `src_main` into `dst_region` with `additional_ops` captured from
// above.
void PopulateWhileRegion(mlir::MlirBuilder& builder, mlir::Region& dst_region,
                         mlir::func::FuncOp src_main,
                         const absl::Span<const mlir::MlirOp> additional_ops) {
  mlir::OpBuilder& op_builder = builder.getOpBuilder();
  mlir::OpBuilder::InsertionGuard guard(op_builder);
  mlir::Block* const dst_block = op_builder.createBlock(&dst_region);
  const mlir::TypeRange carry_types =
      dst_region.getParentOp()->getResultTypes();
  for (size_t i = 0; i < carry_types.size(); ++i) {
    dst_block->addArgument(carry_types[i], src_main.getArgument(i).getLoc());
  }

  const llvm::SmallVector<mlir::Value> return_values = CloneMainOps(
      op_builder, src_main, dst_block->getArguments(), additional_ops);
  mlir::stablehlo::ReturnOp::create(
      op_builder, src_main.front().getTerminator()->getLoc(), return_values);
}

// Extracts carry input indices eligible for buffer donation to the outer
// compilation. Only carry indices `0 <= i < carries.size()` marked with
// `jax.buffer_donor = true` on `body_main` are considered; loop-invariant
// `additional_inputs` are read across iterations and never donated.
//
// Donation requires carry `i` to be non-empty, non-negated, and backed
// directly by its full base buffer (slices, offsets, reshapes, and conjugate or
// dtype-reinterpreting views reach the loop through a deferred view op), and to
// not alias any other carry or additional input via either `DeviceBufferRef` or
// `c10::StorageImpl*` (protecting disjoint views over a shared storage such as
// `pool[:N]` and `pool[N:]`).
[[nodiscard]] bool AliasesOtherLoopInput(
    const size_t index, const c10::StorageImpl* const storage_impl,
    const absl::Span<const at::Tensor> carries,
    const absl::Span<const at::Tensor> additional_inputs,
    const absl::Span<const DeviceBufferRef> input_refs) {
  const size_t num_carries = carries.size();
  for (size_t j = 0; j < input_refs.size(); ++j) {
    if (j == index) {
      continue;
    }
    if (input_refs[j] == input_refs[index]) {
      return true;
    }
    const at::Tensor& other =
        (j < num_carries) ? carries[j] : additional_inputs[j - num_carries];
    if (other.has_storage() &&
        other.storage().unsafeGetStorageImpl() == storage_impl) {
      return true;
    }
  }
  return false;
}

[[nodiscard]] absl::StatusOr<Indices> ExtractDonatedCarryIndices(
    mlir::func::FuncOp body_main, const absl::Span<const at::Tensor> carries,
    const absl::Span<const at::Tensor> additional_inputs,
    const absl::Span<const DeviceBufferRef> input_refs) {
  Indices donated_indices;
  const size_t num_carries = carries.size();
  for (size_t i = 0; i < num_carries; ++i) {
    const mlir::BoolAttr donor =
        body_main.getArgAttrOfType<mlir::BoolAttr>(i, "jax.buffer_donor");
    if (!donor || !donor.getValue()) {
      continue;
    }
    const at::Tensor& carry = carries[i];
    if (carry.is_neg() || !TensorHasTrivialLayout(carry)) {
      continue;
    }
    // Compare buffers rather than `storage().nbytes()` with `nbytes()`: the
    // storage of a packed sub-byte carry (e.g. `float4_e2m1fn_x2`) spans its
    // unpacked device buffer, and a full-storage view still needs a view op.
    TT_ASSIGN_OR_RETURN(const std::optional<DeviceBufferRef> base,
                        PeekBufferWithoutCreatingView(carry));
    if (!base.has_value()) {
      continue;
    }
    if (!AliasesOtherLoopInput(i, carry.storage().unsafeGetStorageImpl(),
                               carries, additional_inputs, input_refs)) {
      donated_indices.push_back(static_cast<int64_t>(i));
    }
  }
  internal::FilterCowDonatedIndices(carries, donated_indices);
  return donated_indices;
}

absl::StatusOr<DeviceAssignment> ResolveWhileLoopDeviceAssignment(
    const DeviceAssignment& cond_da, const DeviceAssignment& body_da) {
  llvm::SmallVector<OpDeviceAssignment, 2> ops;
  llvm::SmallVector<PallasDeviceAssignment, 2> pallas_ops;
  const auto add_da = [&ops, &pallas_ops](const DeviceAssignment& da) {
    if (da.local.empty()) {
      return;
    }
    if (da.contains_pallas_kernel) {
      pallas_ops.push_back(PallasDeviceAssignment{da.local});
    } else {
      ops.push_back(OpDeviceAssignment{
          .op_name = OpName::kTorchTpuInternalWhileLoop,
          .device_assignment = da.local,
          .global_device_assignment = da.global,
      });
    }
  };
  add_da(cond_da);
  add_da(body_da);
  TT_ASSIGN_OR_RETURN(DeviceAssignment resolved,
                      ResolveCombinedDeviceAssignment(ops, pallas_ops),
                      _.SetPrepend()
                          << "failed to reconcile cond_fn device assignment "
                          << ToString(cond_da.local)
                          << " with body_fn device assignment "
                          << ToString(body_da.local) << ": ");
  return resolved;
}

struct StackChunkConfig {
  int64_t max_steps = 0;
  int64_t num_stacked_carries = 0;
};

struct WhileLoopBuildParams {
  std::shared_ptr<const std::string> cond_bytecode;
  std::shared_ptr<const std::string> body_bytecode;
  DeviceAssignment cond_da;
  DeviceAssignment body_da;
  std::vector<int64_t> resolved_da_local;  // INT_VEC_OK
  size_t num_carries = 0;
  std::optional<StackChunkConfig> stack_chunk;
};

[[nodiscard]] mlir::Value EmitGuardedCondCall(
    mlir::MlirBuilder& builder, const mlir::Location loc,
    const mlir::Value step, const mlir::Value limit,
    const mlir::stablehlo::ComparisonDirection dir,
    mlir::func::FuncOp cond_main, const mlir::ValueRange carries,
    const absl::Span<const mlir::MlirOp> additional_ops) {
  mlir::OpBuilder& op_builder = builder.getOpBuilder();
  const mlir::Value pred =
      mlir::stablehlo::CompareOp::create(op_builder, loc, step, limit, dir)
          .getResult();
  auto if_op = mlir::stablehlo::IfOp::create(op_builder, loc,
                                             cond_main.getResultTypes(), pred);
  {
    mlir::OpBuilder::InsertionGuard guard(op_builder);
    op_builder.createBlock(&if_op.getTrueBranch());
    const llvm::SmallVector<mlir::Value> cond_res =
        CloneMainOps(op_builder, cond_main, carries, additional_ops);
    mlir::stablehlo::ReturnOp::create(
        op_builder, cond_main.front().getTerminator()->getLoc(), cond_res);
  }
  {
    mlir::OpBuilder::InsertionGuard guard(op_builder);
    op_builder.createBlock(&if_op.getFalseBranch());
    mlir::stablehlo::ReturnOp::create(
        op_builder, loc,
        MakeScalarConstant(builder, false, op_builder.getI1Type()).getValue());
  }
  return if_op.getResult(0);
}

[[nodiscard]] DynamicMlirOpResults BuildWhileLoopStackChunk(
    mlir::MlirBuilder& builder, mlir::func::FuncOp cond_main,
    mlir::func::FuncOp body_main, const absl::Span<const mlir::MlirOp> carries,
    const absl::Span<const mlir::MlirOp> additional_ops,
    const StackChunkConfig& stack_chunk) {
  const size_t num_carries = carries.size();
  const int64_t max_steps = stack_chunk.max_steps;
  const size_t num_stacked =
      static_cast<size_t>(stack_chunk.num_stacked_carries);

  mlir::OpBuilder& op_builder = builder.getOpBuilder();
  const mlir::Location loc = builder.getLoc();
  const mlir::IntegerType i32 = op_builder.getI32Type();
  const mlir::Value zero =
      MakeScalarConstant(builder, int32_t{0}, i32).getValue();
  const mlir::Value limit =
      MakeScalarConstant(builder, static_cast<int32_t>(max_steps), i32)
          .getValue();

  llvm::SmallVector<mlir::Value> loop_operands;
  loop_operands.reserve(1 + num_carries + num_stacked);
  loop_operands.push_back(zero);
  for (const mlir::MlirOp& carry : carries) {
    loop_operands.push_back(carry.getValue());
  }
  for (size_t k = 0; k < num_stacked; ++k) {
    const auto carry_type =
        mlir::cast<mlir::RankedTensorType>(carries[k].getValue().getType());
    llvm::SmallVector<int64_t> stack_shape = {max_steps};
    llvm::append_range(stack_shape, carry_type.getShape());
    loop_operands.push_back(
        MakeConstant(builder, 0, carry_type.getElementType(), stack_shape)
            .getValue());
  }

  auto while_op =
      mlir::stablehlo::WhileOp::create(op_builder, loc, loop_operands);
  const llvm::SmallVector<mlir::Location> arg_locs(while_op.getNumResults(),
                                                   loc);
  {
    mlir::OpBuilder::InsertionGuard guard(op_builder);
    mlir::Block* const cond_block = op_builder.createBlock(
        &while_op.getCond(), {}, while_op.getResultTypes(), arg_locs);
    const mlir::Value pred = EmitGuardedCondCall(
        builder, loc, cond_block->getArgument(0), limit,
        mlir::stablehlo::ComparisonDirection::LT, cond_main,
        cond_block->getArguments().slice(1, num_carries), additional_ops);
    mlir::stablehlo::ReturnOp::create(op_builder, loc, pred);
  }
  {
    mlir::OpBuilder::InsertionGuard guard(op_builder);
    mlir::Block* const body_block = op_builder.createBlock(
        &while_op.getBody(), {}, while_op.getResultTypes(), arg_locs);
    const mlir::Value step = body_block->getArgument(0);
    const llvm::SmallVector<mlir::Value> next_carries = CloneMainOps(
        op_builder, body_main, body_block->getArguments().slice(1, num_carries),
        additional_ops);
    const mlir::Value one =
        MakeScalarConstant(builder, int32_t{1}, i32).getValue();

    llvm::SmallVector<mlir::Value> return_values;
    return_values.reserve(1 + num_carries + num_stacked);
    return_values.push_back(
        mlir::stablehlo::AddOp::create(op_builder, loc, step, one).getResult());
    return_values.append(next_carries.begin(), next_carries.end());
    for (size_t k = 0; k < num_stacked; ++k) {
      const mlir::Value stack_buf =
          body_block->getArgument(1 + num_carries + k);
      const auto carry_type =
          mlir::cast<mlir::RankedTensorType>(next_carries[k].getType());
      if (carry_type.getNumElements() == 0) {
        return_values.push_back(stack_buf);
        continue;
      }
      llvm::SmallVector<int64_t> slice_shape = {1};
      llvm::append_range(slice_shape, carry_type.getShape());
      const mlir::Value slice =
          mlir::stablehlo::ReshapeOp::create(
              op_builder, loc,
              mlir::RankedTensorType::get(slice_shape,
                                          carry_type.getElementType()),
              next_carries[k])
              .getResult();
      llvm::SmallVector<mlir::Value, 4> start_indices(slice_shape.size(), zero);
      start_indices[0] = step;
      return_values.push_back(mlir::stablehlo::DynamicUpdateSliceOp::create(
                                  op_builder, loc, stack_buf.getType(),
                                  stack_buf, slice, start_indices)
                                  .getResult());
    }
    mlir::stablehlo::ReturnOp::create(
        op_builder, body_main.front().getTerminator()->getLoc(), return_values);
  }

  const mlir::Value executed_steps = while_op.getResult(0);
  const mlir::Value has_more = EmitGuardedCondCall(
      builder, loc, executed_steps, limit,
      mlir::stablehlo::ComparisonDirection::EQ, cond_main,
      while_op.getResults().slice(1, num_carries), additional_ops);

  DynamicMlirOpResults results;
  results.reserve(2 + num_carries + num_stacked);
  results.push_back(mlir::MlirOp(builder, executed_steps));
  results.push_back(mlir::MlirOp(builder, has_more));
  for (size_t i = 1; i < while_op.getNumResults(); ++i) {
    results.push_back(mlir::MlirOp(builder, while_op.getResult(i)));
  }
  return results;
}

absl::StatusOr<DynamicMlirOpResults> BuildWhileLoop(
    mlir::MlirBuilder& builder, const WhileLoopBuildParams& params,
    const absl::Span<const mlir::MlirOp> op_inputs) {
  mlir::MLIRContext& context = builder.getContext();
  mlir::OwningOpRef<mlir::ModuleOp> cond_mod =
      ParseSerializedWhileModule(context, *params.cond_bytecode);
  mlir::OwningOpRef<mlir::ModuleOp> body_mod =
      ParseSerializedWhileModule(context, *params.body_bytecode);
  mlir::func::FuncOp cond_main = LookupSerializedMain(*cond_mod);
  mlir::func::FuncOp body_main = LookupSerializedMain(*body_mod);
  ABSL_CHECK(  // CRASH_OK=Both validated against identical inputs at dispatch.
      cond_main.getArgumentTypes() == body_main.getArgumentTypes())
      << "Expected cond_module and body_module @main argument types to match. "
         "This is a TorchTPU bug.";
  TT_RETURN_IF_ERROR(
      ValidateLoweredInputsMatch(cond_main, "cond_module", op_inputs));

  // Reconcile each region module's collectives (including any private helper
  // functions) into `resolved_da_local` before cloning into the `WhileOp` and
  // parent module. Any further outer-program permutation or tiling is applied
  // by `Traversal::BuildMlirModule`.
  TT_RETURN_IF_ERROR(RewriteAndTileOperationForSubgroup(
      cond_mod->getOperation(), params.cond_da.local, params.resolved_da_local,
      params.cond_da.global));
  TT_RETURN_IF_ERROR(RewriteAndTileOperationForSubgroup(
      body_mod->getOperation(), params.body_da.local, params.resolved_da_local,
      params.body_da.global));

  mlir::SymbolTable dst_st(GetModuleOp(builder));
  TT_RETURN_IF_ERROR(ImportWhileHelpers(dst_st, *cond_mod, cond_main));
  TT_RETURN_IF_ERROR(ImportWhileHelpers(dst_st, *body_mod, body_main));

  const absl::Span<const mlir::MlirOp> carries =
      op_inputs.first(params.num_carries);
  const absl::Span<const mlir::MlirOp> additional_ops =
      op_inputs.subspan(params.num_carries);
  if (params.stack_chunk.has_value()) {
    return BuildWhileLoopStackChunk(builder, cond_main, body_main, carries,
                                    additional_ops, *params.stack_chunk);
  }

  llvm::SmallVector<mlir::Value> carry_operands;
  carry_operands.reserve(params.num_carries);
  for (const mlir::MlirOp& carry : carries) {
    carry_operands.push_back(carry.getValue());
  }
  auto while_op = mlir::stablehlo::WhileOp::create(
      builder.getOpBuilder(), builder.getLoc(), carry_operands);

  PopulateWhileRegion(builder, while_op.getCond(), cond_main, additional_ops);
  PopulateWhileRegion(builder, while_op.getBody(), body_main, additional_ops);

  DynamicMlirOpResults results;
  results.reserve(params.num_carries);
  for (size_t i = 0; i < params.num_carries; ++i) {
    results.push_back(mlir::MlirOp(builder, while_op.getResult(i)));
  }
  return results;
}

absl::Status ValidateWhileLoopModuleSignatures(mlir::func::FuncOp cond_main,
                                               mlir::func::FuncOp body_main,
                                               const size_t num_carries) {
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=while_loop.py passes 1 cond result
                 // to build_mlir.
      cond_main.getNumResults() == 1, error::kInvalidArgument)
      << "expected cond_module @main to return 1 result, got "
      << cond_main.getNumResults();
  const mlir::Type cond_result_type = cond_main.getResultTypes()[0];
  const auto cond_ranked =
      mlir::dyn_cast<mlir::RankedTensorType>(cond_result_type);
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Validated earlier by while_loop.py.
      cond_ranked != nullptr && cond_ranked.getRank() == 0 &&
          cond_ranked.getElementType().isSignlessInteger(1) &&
          cond_ranked.getEncoding() == nullptr,
      error::kInvalidArgument)
      << "expected cond_module @main result to be 0D bool tensor, got "
      << FormatTensorType(cond_result_type);

  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Validated earlier by while_loop.py.
      body_main.getNumResults() == num_carries, error::kInvalidArgument)
      << "expected body_module @main to return "
      << FormatCount(static_cast<int64_t>(num_carries), "result", "results")
      << ", got " << body_main.getNumResults();
  const mlir::ArrayRef<mlir::Type> body_args = body_main.getArgumentTypes();
  const mlir::ArrayRef<mlir::Type> body_results = body_main.getResultTypes();
  for (size_t i = 0; i < num_carries; ++i) {
    TT_RET_CHECK(body_results[i] == body_args[i], error::kInvalidArgument)
        << "expected body_module @main result " << i << " to be "
        << FormatTensorType(body_args[i]) << ", got "
        << FormatTensorType(body_results[i]);
  }
  return absl::OkStatus();
}

absl::StatusOr<c10::DeviceIndex> ValidateTensorDevice(
    const at::Tensor& tensor,
    const std::optional<c10::DeviceIndex> expected_device_index) {
  constexpr c10::DeviceType kExpectedDeviceType = GetPrivateUse1DeviceType();
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Validated earlier by while_loop.py.
      tensor.defined(), error::kInvalidArgument)
      << "tensor is undefined";
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Validated earlier by while_loop.py.
      tensor.device().type() == kExpectedDeviceType, error::kInvalidArgument)
      << "expected tensor to be on " << GetPrivateUse1DeviceDebugName()
      << ", got " << tensor.device().str();
  const c10::DeviceIndex idx = tensor.device().index();
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=PyTorch TPU tensors have valid
                 // device indices in [0, kMaxDevices).
      idx >= 0 && idx < kMaxDevices, error::kInvalidArgument)
      << "expected tensor device index in [0, " << kMaxDevices << "), got "
      << static_cast<int>(idx);
  if (expected_device_index.has_value()) {
    TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Validated earlier by
                   // while_loop.py.
        idx == *expected_device_index, error::kInvalidArgument)
        << "expected all inputs to be on the same device, got "
        << GetPrivateUse1DeviceDebugName() << ":"
        << static_cast<int>(*expected_device_index) << " and "
        << GetPrivateUse1DeviceDebugName() << ":" << static_cast<int>(idx);
  }
  return idx;
}

absl::StatusOr<c10::DeviceIndex> ValidateAndResolveCommonDeviceIndex(
    const absl::Span<const at::Tensor> carries,
    const absl::Span<const at::Tensor> additional_inputs) {
  std::optional<c10::DeviceIndex> device_index;
  for (const at::Tensor& carry : carries) {
    TT_ASSIGN_OR_RETURN(device_index,
                        ValidateTensorDevice(carry, device_index));
  }
  for (const at::Tensor& additional : additional_inputs) {
    TT_ASSIGN_OR_RETURN(device_index,
                        ValidateTensorDevice(additional, device_index));
  }
  ABSL_CHECK(device_index.has_value())  // CRASH_OK=carries is non-empty.
      << "Expected at least 1 carry tensor. This is a TorchTPU bug.";
  return *device_index;
}

absl::StatusOr<OpParamCacheKeys> BuildWhileLoopCacheKeys(
    const ContextedModule& cond_module, const ContextedModule& body_module,
    const DeviceAssignment& resolved_da, const bool rewrite_cond,
    const bool rewrite_body,
    const std::optional<StackChunkConfig>& stack_chunk) {
  const DeviceAssignment& cond_da = cond_module.device_assignment();
  const DeviceAssignment& body_da = body_module.device_assignment();
  // `Traversal::BuildGraphKey` hashes `resolved_da.local` and
  // `resolved_da.global` from `DeferredOp::device_assignment`, so record
  // `contains_pallas_kernel` plus any pre-rewrite region device assignments
  // that alter the collectives emitted by `BuildWhileLoop`.
  OpParamCacheKeysBuilder cache_keys_builder;
  cache_keys_builder.SetParam("cond_mlir", cond_module.GetCacheKeyFingerprint())
      .SetParam("body_mlir", body_module.GetCacheKeyFingerprint())
      .SetParam("contains_pallas_kernel", resolved_da.contains_pallas_kernel);
  if (stack_chunk.has_value()) {
    cache_keys_builder.SetParam("max_steps", stack_chunk->max_steps)
        .SetParam("num_stacked_carries", stack_chunk->num_stacked_carries);
  }
  if (rewrite_cond) {
    cache_keys_builder.SetParam("cond_device_assignment", cond_da.local);
    // `SetParam` drops empty vectors, so only skip `global == local` to
    // canonicalize explicit global layouts equal to local.
    if (cond_da.global != cond_da.local) {
      cache_keys_builder.SetParam("cond_global_device_assignment",
                                  cond_da.global);
    }
  }
  if (rewrite_body) {
    cache_keys_builder.SetParam("body_device_assignment", body_da.local);
    if (body_da.global != body_da.local) {
      cache_keys_builder.SetParam("body_global_device_assignment",
                                  body_da.global);
    }
  }
  return *std::move(cache_keys_builder);
}

[[nodiscard]] std::vector<Shape> BuildWhileLoopOutputShapes(
    const absl::Span<const DeviceBufferRef> input_refs,
    const size_t num_carries,
    const std::optional<StackChunkConfig>& stack_chunk) {
  std::vector<Shape> output_shapes;
  // Construct logical output shapes without copying physical `CustomLayout`
  // from materialized inputs; while_loop outputs do not preserve input layouts.
  const size_t num_stacked =
      stack_chunk.has_value()
          ? static_cast<size_t>(stack_chunk->num_stacked_carries)
          : 0;
  output_shapes.reserve(num_carries +
                        (stack_chunk.has_value() ? 2 + num_stacked : 0));
  if (stack_chunk.has_value()) {
    output_shapes.emplace_back(Dimensions{}, mlir::ElementType::I32);
    output_shapes.emplace_back(Dimensions{}, mlir::ElementType::PRED);
  }
  for (size_t i = 0; i < num_carries; ++i) {
    output_shapes.emplace_back(input_refs[i].shape().dimensions(),
                               input_refs[i].shape().dtype());
  }
  for (size_t k = 0; k < num_stacked; ++k) {
    const Shape& carry_shape = input_refs[k].shape();
    Dimensions stack_dims = {stack_chunk->max_steps};
    stack_dims.insert(stack_dims.end(), carry_shape.dimensions().begin(),
                      carry_shape.dimensions().end());
    output_shapes.emplace_back(std::move(stack_dims), carry_shape.dtype());
  }
  return output_shapes;
}

[[nodiscard]] std::vector<at::Tensor> DispatchWhileLoop(
    const std::vector<at::Tensor>& carries,
    const std::vector<at::Tensor>& additional_inputs,
    const std::shared_ptr<ContextedModule>& cond_module,
    const std::shared_ptr<ContextedModule>& body_module,
    const std::optional<StackChunkConfig> stack_chunk) {
  ScopedPythonContextCapturer capturer(OpName::kTorchTpuInternalWhileLoop);

  TT_CHECK_THROW(  // ERROR_COV_INFEASIBLE=Validated earlier by while_loop.py.
      !carries.empty(), error::kInvalidArgument)
      << "expected at least 1 carry tensor, got 0";

  const size_t num_carries = carries.size();
  if (stack_chunk.has_value()) {
    TT_CHECK_THROW(  // ERROR_COV_INFEASIBLE=Validated earlier by while_loop.py.
        stack_chunk->max_steps >= 1 &&
            stack_chunk->max_steps <= std::numeric_limits<int32_t>::max(),
        error::kInvalidArgument)
        << "expected max_steps in [1, " << std::numeric_limits<int32_t>::max()
        << "], got " << stack_chunk->max_steps;
    TT_CHECK_THROW(  // ERROR_COV_INFEASIBLE=Validated earlier by while_loop.py.
        stack_chunk->num_stacked_carries >= 1 &&
            stack_chunk->num_stacked_carries <=
                static_cast<int64_t>(num_carries),
        error::kInvalidArgument)
        << "expected num_stacked_carries in [1, " << num_carries << "], got "
        << stack_chunk->num_stacked_carries;
  }

  const size_t total_inputs = num_carries + additional_inputs.size();

  // Validate module structure before inspecting/materializing input buffers
  // (which may run view decomposition for non-contiguous tensors).
  TT_ASSIGN_OR_THROW(mlir::func::FuncOp cond_main,
                     LookupAndValidateModuleStructure(
                         cond_module, "cond_module", total_inputs));
  TT_ASSIGN_OR_THROW(mlir::func::FuncOp body_main,
                     LookupAndValidateModuleStructure(
                         body_module, "body_module", total_inputs));

  TT_THROW_IF_ERROR(
      ValidateWhileLoopModuleSignatures(cond_main, body_main, num_carries));

  // Validate TPU device membership and determine the common `device_index`
  // before `GetBuffers(...)`, so view materialization runs with the target
  // device active.
  TT_ASSIGN_OR_THROW(
      const c10::DeviceIndex device_index,
      ValidateAndResolveCommonDeviceIndex(carries, additional_inputs));

  // Ensure both view materialization in `GetBuffers` and the deferred
  // `DeviceBufferList` inherit the inputs' device index and active stream.
  const c10::DeviceIndex prev_device_index =
      ExchangeCurrentDeviceIndex(device_index);
  const absl::Cleanup restore_device_index = [prev_device_index] {
    ExchangeCurrentDeviceIndex(prev_device_index);
  };

  TT_ASSIGN_OR_THROW(std::vector<DeviceBufferRef> input_refs,
                     GetBuffers(carries));
  TT_ASSIGN_OR_THROW(std::vector<DeviceBufferRef> additional_refs,
                     GetBuffers(additional_inputs));
  input_refs.insert(input_refs.end(),
                    std::make_move_iterator(additional_refs.begin()),
                    std::make_move_iterator(additional_refs.end()));

  for (size_t i = 0; i < input_refs.size(); ++i) {
    TT_CHECK_THROW(  // ERROR_COV_INFEASIBLE=Requires cross-device storage slot
                     // mismatch without a DeviceGuard.
        input_refs[i].device_index() == device_index, error::kInvalidArgument)
        << "expected input " << i << " buffer device to match tensor device "
        << GetPrivateUse1DeviceDebugName() << ":"
        << static_cast<int>(device_index) << ", got "
        << GetPrivateUse1DeviceDebugName() << ":"
        << static_cast<int>(input_refs[i].device_index());
    TT_CHECK_THROW(  // ERROR_COV_INFEASIBLE=Validated earlier by while_loop.py.
        !input_refs[i].is_pinned_host(), error::kPythonNotImplementedError)
        << "pinned host tensors are not supported as while_loop inputs";
  }

  TT_THROW_IF_ERROR(
      ValidatePackedSubByteInputs(carries, additional_inputs, input_refs));
  TT_THROW_IF_ERROR(ValidateInputsMatch(cond_main, "cond_module", input_refs));
  TT_THROW_IF_ERROR(ValidateInputsMatch(body_main, "body_module", input_refs));

  std::vector<Shape> output_shapes =
      BuildWhileLoopOutputShapes(input_refs, num_carries, stack_chunk);

  const DeviceAssignment& cond_da = cond_module->device_assignment();
  const DeviceAssignment& body_da = body_module->device_assignment();
  TT_ASSIGN_OR_THROW(DeviceAssignment resolved_da,
                     ResolveWhileLoopDeviceAssignment(cond_da, body_da));

  const bool rewrite_cond = cond_da.local != resolved_da.local;
  const bool rewrite_body = body_da.local != resolved_da.local;

  TT_ASSIGN_OR_THROW(
      OpParamCacheKeys op_param_cache_keys,
      BuildWhileLoopCacheKeys(*cond_module, *body_module, resolved_da,
                              rewrite_cond, rewrite_body, stack_chunk));
  TT_ASSIGN_OR_THROW(std::shared_ptr<const std::string> cond_bytecode,
                     cond_module->GetSerializedBytecode());
  TT_ASSIGN_OR_THROW(std::shared_ptr<const std::string> body_bytecode,
                     body_module->GetSerializedBytecode());

  // Stack-chunk callers retain initial carries (for zero-trip handling or
  // autograd checkpoints), so carry buffers are never donated in that mode.
  Indices donated_indices;
  if (!stack_chunk.has_value()) {
    TT_ASSIGN_OR_THROW(donated_indices,
                       ExtractDonatedCarryIndices(
                           body_main, carries, additional_inputs, input_refs));
  }

  WhileLoopBuildParams build_params{
      .cond_bytecode = std::move(cond_bytecode),
      .body_bytecode = std::move(body_bytecode),
      .cond_da = rewrite_cond ? cond_da : DeviceAssignment{},
      .body_da = rewrite_body ? body_da : DeviceAssignment{},
      .resolved_da_local = (rewrite_cond || rewrite_body)
                               ? resolved_da.local
                               : std::vector<int64_t>{},  // INT_VEC_OK
      .num_carries = num_carries,
      .stack_chunk = stack_chunk,
  };

  auto op_builder = [build_params = std::move(build_params)](
                        mlir::MlirBuilder& builder,
                        const absl::Span<mlir::MlirOp> op_inputs)
      -> absl::StatusOr<DynamicMlirOpResults> {
    return BuildWhileLoop(builder, build_params, op_inputs);
  };

  TT_ASSIGN_OR_THROW(
      std::vector<DeviceBufferRef> outputs,
      internal::CreateDeferredDeviceBufferList(internal::DeferredOpParams{
          .op_name = OpName::kTorchTpuInternalWhileLoop,
          .op_builder = std::move(op_builder),
          .op_param_cache_keys = std::move(op_param_cache_keys),
          .inputs = std::move(input_refs),
          .output_shapes = std::move(output_shapes),
          .donated_indices = std::move(donated_indices),
          .device_assignment = std::move(resolved_da),
      }));

  std::vector<at::Tensor> result_tensors;
  result_tensors.reserve(outputs.size());
  for (DeviceBufferRef& output : outputs) {
    result_tensors.push_back(MakeTensor(std::move(output)));
  }
  return result_tensors;
}

// Returns whether a deferred `op_name` output records a static `Shape` but
// lowers to a bounded dynamic tensor via `stablehlo.set_dimension_size` or a
// bounded `stablehlo.dynamic_reshape`.
// TODO: b/586640131 - Share this op list and the deferred-graph walk in
// `HasDynamicShapeWithoutMaterializing` with graph capture's `HasDynamicShape`
// in `eager/graph_capture_storage.cc`.
[[nodiscard]] bool LowersToBoundedDynamicTensor(const OpName op_name) {
  switch (op_name) {
    case OpName::kDynamicArange:
    case OpName::kDynamicBroadcast:
    case OpName::kDynamicReshape:
    case OpName::kPadRealToStatic:
    case OpName::kSetDimensionLogicalSize:
      return true;
    default:
      return false;
  }
}

}  // namespace

absl::StatusOr<bool> HasDynamicShapeWithoutMaterializing(
    const at::Tensor& tensor) {
  if (!tensor.has_storage()) {
    return false;
  }
  TT_ASSIGN_OR_RETURN(DeviceBufferRef base, PeekBaseBuffer(tensor));
  const auto is_dynamic = [](const DeviceBufferRef& ref) {
    const xla::Shape* const known_shape = ref.known_device_shape();
    return ref.on_device_shape_is_dynamic() ||
           !ref.dynamic_dimensions().empty() ||
           (known_shape != nullptr && known_shape->is_dynamic());
  };
  std::vector<DeviceBufferRef> stack = {std::move(base)};
  absl::flat_hash_set<const DeviceBufferList*> visited;
  while (!stack.empty()) {
    const DeviceBufferRef ref = std::move(stack.back());
    stack.pop_back();
    if (is_dynamic(ref)) {
      return true;
    }
    const std::shared_ptr<DeferredOp> deferred = ref.deferred_op();
    if (deferred == nullptr ||
        !visited.insert(ref.device_buffer_list().get()).second) {
      continue;
    }
    if (LowersToBoundedDynamicTensor(deferred->op_name())) {
      return true;
    }
    stack.insert(stack.end(), deferred->inputs().begin(),
                 deferred->inputs().end());
  }
  return false;
}

std::vector<at::Tensor> PyCreateWhileLoopOp(
    const std::vector<at::Tensor>& carries,
    const std::vector<at::Tensor>& additional_inputs,
    const std::shared_ptr<ContextedModule>& cond_module,
    const std::shared_ptr<ContextedModule>& body_module) {
  return DispatchWhileLoop(carries, additional_inputs, cond_module, body_module,
                           /*stack_chunk=*/std::nullopt);
}

std::vector<at::Tensor> PyCreateWhileLoopStackChunkOp(
    const std::vector<at::Tensor>& carries,
    const std::vector<at::Tensor>& additional_inputs,
    const std::shared_ptr<ContextedModule>& cond_module,
    const std::shared_ptr<ContextedModule>& body_module,
    const int64_t max_steps, const int64_t num_stacked_carries) {
  return DispatchWhileLoop(carries, additional_inputs, cond_module, body_module,
                           StackChunkConfig{
                               .max_steps = max_steps,
                               .num_stacked_carries = num_stacked_carries,
                           });
}

}  // namespace torch_tpu
