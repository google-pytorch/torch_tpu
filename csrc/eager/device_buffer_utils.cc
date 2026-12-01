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

#include "csrc/eager/device_buffer_utils.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "absl/base/optimization.h"
#include "absl/log/absl_check.h"
#include "absl/log/absl_log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "c10/util/accumulate.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/dtype.h"
#include "csrc/common/env_vars.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/layout_utils.h"
#include "csrc/common/shape.h"
#include "csrc/common/to_string.h"
#include "csrc/common/utils.h"
#include "csrc/eager/current_stream.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/eager_mode.h"
#include "csrc/eager/events_queue.h"
#include "csrc/eager/graph_capture_state.h"
#include "csrc/eager/materialize.h"
#include "csrc/eager/split_traversal.h"
#include "csrc/eager/structured_log_buffer.h"
#include "csrc/ops/macros/kernel.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/python_context.h"
#include "csrc/ops/stride/stride_helper.h"
#include "csrc/ops/view_decomposition/decomposition.h"
#include "csrc/ops/view_decomposition/inversion.h"
#include "csrc/ops/view_decomposition/strided_layout.h"
#include "csrc/ops/view_decomposition/view_sequence.h"
#include "llvm/ADT/ArrayRef.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Types.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"

namespace torch_tpu {
namespace {

// Upcasts inputs to computation_dtype if specified.
std::vector<mlir::MlirOp> CastInputs(
    mlir::MlirBuilder& builder, absl::Span<mlir::MlirOp> inputs,
    std::optional<mlir::ElementType> computation_dtype) {
  std::vector<mlir::MlirOp> casted_inputs;
  casted_inputs.reserve(inputs.size());
  if (computation_dtype) {
    mlir::Type computation_type =
        mlir::getElementType(builder.getContext(), *computation_dtype);
    for (auto input : inputs) {
      const mlir::RankedTensorType input_type = GetTensorTypeOrDie(input);
      if (input_type.getElementType() != computation_type) {
        input = mlir::stablehlo::ConvertElementType(input, *computation_dtype);
      }
      casted_inputs.push_back(input);
    }
  } else {
    casted_inputs.assign(inputs.begin(), inputs.end());
  }
  return casted_inputs;
}

// Downcasts outputs to their expected dtypes.
DynamicMlirOpResults CastOutputs(
    mlir::MlirBuilder& builder, const DynamicMlirOpResults& results,
    absl::Span<const mlir::ElementType> expected_out_dtypes) {
  DynamicMlirOpResults casted_results;
  casted_results.reserve(results.size());
  for (size_t i = 0; i < results.size(); ++i) {
    mlir::MlirOp res = results[i];
    const mlir::RankedTensorType res_type = GetTensorTypeOrDie(res);
    const mlir::Type expected_type =
        mlir::getElementType(builder.getContext(), expected_out_dtypes[i]);
    if (res_type.getElementType() != expected_type) {
      res = mlir::stablehlo::ConvertElementType(res, expected_out_dtypes[i]);
    }
    casted_results.push_back(res);
  }
  return casted_results;
}

// Modifies the op_builder to reflect the computation dtype of the op, if
// specified.
void ApplyComputationDtype(internal::DeferredOpParams& params) {
  std::vector<mlir::ElementType> expected_out_dtypes;
  expected_out_dtypes.reserve(params.output_shapes.size());
  for (const auto& shape : params.output_shapes) {
    expected_out_dtypes.push_back(shape.dtype());
  }

  params.op_builder = [computation_dtype = params.computation_dtype,
                       expected_out_dtypes = std::move(expected_out_dtypes),
                       op_builder = std::move(params.op_builder)](
                          mlir::MlirBuilder& builder,
                          absl::Span<mlir::MlirOp> inputs)
      -> absl::StatusOr<DynamicMlirOpResults> {
    std::vector<mlir::MlirOp> casted_inputs =
        CastInputs(builder, inputs, computation_dtype);

    // 2. Run the original op builder.
    TT_ASSIGN_OR_RETURN(DynamicMlirOpResults results,
                        op_builder(builder, absl::MakeSpan(casted_inputs)));

    // 3. Verify that the number of outputs matches expected.
    ABSL_CHECK_EQ(results.size(),  // CRASH_OK=bug in torch_tpu
                  expected_out_dtypes.size())
        << "expected " << expected_out_dtypes.size()
        << " outputs from op, but got " << results.size();

    // 4. Downcast outputs to their expected dtypes.
    return CastOutputs(builder, results, expected_out_dtypes);
  };
}

// Executes the deferred ops recorded on the current stream, as the kDeferNever
// eager modes do after creating an op: kDeferNever starts the execution in the
// background without waiting for it, and kDeferNeverAndLaunchBlocking also
// waits for it to complete and surfaces any error. `eager_mode` must be one of
// these two modes.
//
// Deferred ops whose outputs are referenced by live tensors are always
// materialized; `must_materialize` lists additional deferred ops to
// materialize.
absl::Status ExecuteCurrentStreamForDeferNever(
    const EagerMode eager_mode,
    absl::Span<const SharedDeviceBufferList> must_materialize) {
  ABSL_DCHECK(IsDeferNeverMode(eager_mode));
  // materialize.cc and events_queue.h will respect OpSplitMode, even with
  // GraphSplitMode::kFullGraph.
  const MaterializationReason reason = MaterializationReason::kDebugMode;
  const GraphSplitMode graph_split_mode = GraphSplitMode::kFullGraph;
  if (eager_mode == EagerMode::kDeferNeverAndLaunchBlocking) {
    // In DeferNeverAndLaunchBlocking, we do a full stream sync after every op.
    TT_ASSIGN_OR_RETURN(
        EventSnapshot snapshot,
        MaterializeCurrentStream(reason, graph_split_mode, must_materialize));
    return snapshot.Synchronize();
  }
  // In DeferNever, we don't block at all, we initiate and continue.
  return EagerlyExecuteCurrentStream(reason, graph_split_mode,
                                     must_materialize);
}

// Records `device_buffer_list` on its stream and, unless `op_name` is
// metadata-only or `!allow_materialization`, atomically inserts the
// `kDeferNever` / `kDeferNeverAndLaunchBlocking` graph break or snapshot.
absl::Status RecordAndDispatchForDeferNever(
    const SharedDeviceBufferList& device_buffer_list, const OpName op_name,
    const EagerMode eager_mode, const bool allow_materialization) {
  ABSL_DCHECK(IsDeferNeverMode(eager_mode));
  if (IsMetadataOnly(op_name) || !allow_materialization) {
    // Metadata-only ops are not materialized eagerly, and postponed ops
    // materialize in RunPostponedMaterialization().
    return RecordDeferredOpCreated(device_buffer_list);
  }
  const MaterializationReason reason = MaterializationReason::kDebugMode;
  const GraphSplitMode graph_split_mode = GraphSplitMode::kFullGraph;
  if (eager_mode == EagerMode::kDeferNeverAndLaunchBlocking) {
    TT_ASSIGN_OR_RETURN(EventSnapshot snapshot,
                        RecordDeferredOpAndRequestSnapshot(
                            device_buffer_list, reason, graph_split_mode));
    NotifyMaterializationWorker(device_buffer_list->device_index(),
                                device_buffer_list->stream_id());
    return snapshot.Synchronize();
  }
  TT_RETURN_IF_ERROR(RecordDeferredOpAndInsertGraphBreak(
      device_buffer_list, reason, graph_split_mode));
  NotifyMaterializationWorker(device_buffer_list->device_index(),
                              device_buffer_list->stream_id());
  return absl::OkStatus();
}

constexpr std::string_view kRepeatedOpSafeMode = "safe";
constexpr std::string_view kRepeatedOpAggressiveMode = "aggressive";

bool MustApplyRepeatedOpsHeuristic() {
  const std::string& detect_repeated_ops =
      GetEnvOnce<kTorchTpuInternalDetectRepeatedOpsEnvVar>().value_or(
          std::string(kRepeatedOpSafeMode));
  return (detect_repeated_ops == kRepeatedOpSafeMode ||
          detect_repeated_ops == kRepeatedOpAggressiveMode);
}

GraphSplitMode GetRepeatedOpsGraphSplitMode() {
  const std::string& detect_repeated_ops =
      GetEnvOnce<kTorchTpuInternalDetectRepeatedOpsEnvVar>().value_or(
          std::string(kRepeatedOpSafeMode));
  return (detect_repeated_ops == kRepeatedOpAggressiveMode)
             ? GraphSplitMode::kFullGraph
             : GraphSplitMode::kSplitGraph;
}

// Handles post-op creation events for the kDeferAndFuse eager mode.
absl::Status DeferAndFuseDispatch(absl::Span<const DeviceBufferRef> results,
                                  const bool allow_materialization) {
  const auto& device_buffer_list = results[0].device_buffer_list();

  if (MustApplyRepeatedOpsHeuristic()) {
    // Keep the heuristic from splitting the sequence of ops that this op
    // belongs to when `!allow_materialization`, until
    // RunPostponedMaterialization() is called.
    const RepeatedOpsBreakPolicy break_policy =
        allow_materialization ? RepeatedOpsBreakPolicy::kPreserve
                              : RepeatedOpsBreakPolicy::kSuspend;
    // Record the deferred op and detect any repetitions, atomically inserting
    // the graph break on the stream if a repetition completes while graph
    // breaks are not suspended.
    TT_ASSIGN_OR_RETURN(
        const bool should_materialize,
        RecordDeferredOpAndDetectRepetition(device_buffer_list, break_policy,
                                            GetRepeatedOpsGraphSplitMode()));
    if (should_materialize) {
      // Start a background materialization of the current stream; don't
      // wait for it to complete.
      NotifyMaterializationWorker(device_buffer_list->device_index(),
                                  device_buffer_list->stream_id());
    }
  } else {
    TT_RETURN_IF_ERROR(RecordDeferredOpCreated(device_buffer_list));
  }
  return absl::OkStatus();
}

// Returns an error if a thread other than the current one captures a graph on
// the current stream, or on the stream of a deferred input. Graph capture
// records the operations of the capturing thread only, and the deferred ops on
// a stream being captured belong to the graph and never run on their own.
absl::Status ValidateNoGraphCaptureOnAnotherThread(
    absl::Span<const DeviceBufferRef> inputs) {
  const auto [device_index, stream_id] = GetCurrentDeviceStreamId();
  if (ABSL_PREDICT_FALSE(
          IsStreamCapturedByAnotherThread(device_index, stream_id))) {
    return StreamCapturedByAnotherThreadError();
  }
  for (const DeviceBufferRef& input : inputs) {
    if (ABSL_PREDICT_FALSE(IsDeferredNodeOfAnotherThreadGraphCapture(
            *input.device_buffer_list()))) {
      return TensorAccessedByGraphCaptureError();
    }
  }
  return absl::OkStatus();
}

// Creates the deferred op of `params` for the graph that the current thread
// captures on `capture_stream`, and records it on the capture stream without
// running it, whatever the eager mode: only the replays of the graph run it.
absl::StatusOr<std::vector<DeviceBufferRef>> CreateCapturedDeferredOp(
    internal::DeferredOpParams&& params, const DeviceStreamId capture_stream) {
  // The deferred op would be recorded on the current stream, so the graph
  // would miss it if the current stream is not the capture stream.
  TT_RETURN_IF_ERROR(
      ValidateGraphCaptureStream(capture_stream, GetCurrentDeviceStreamId()));
  // Every replay reads the buffers that the tensors read during capture hold
  // at replay time, which other tensors can share, so the graph must not
  // donate them. Without donation, XLA writes the outputs to new buffers.
  params.donated_indices.clear();
  TT_ASSIGN_OR_RETURN(
      std::vector<DeviceBufferRef> results,
      DeviceBufferList::CreateDeferred(
          params.op_name, std::move(params.op_builder),
          std::move(params.inputs), std::move(params.op_param_cache_keys),
          std::move(params.output_shapes), params.split_mode,
          std::move(params.donated_indices),
          std::move(params.device_assignment)));
  TT_RETURN_IF_ERROR(RecordDeferredOpCreated(results[0].device_buffer_list()));
  return results;
}

}  // namespace

namespace internal {

absl::StatusOr<std::vector<DeviceBufferRef>> CreateDeferredDeviceBufferList(
    DeferredOpParams&& params) {
  MaybeEndOrphanedGraphCaptures();
  ApplyComputationDtype(params);

  const EagerMode eager_mode = GetEagerMode();
  // An explicit FX trace, such as the tracing of a higher-order op like `scan`
  // during capture, records nothing on device.
  if (eager_mode != EagerMode::kInternalCompileFxGraph) {
    TT_RETURN_IF_ERROR(ValidateNoGraphCaptureOnAnotherThread(params.inputs));
    if (const std::optional<DeviceStreamId> capture_stream =
            GetCurrentThreadGraphCaptureStream();
        ABSL_PREDICT_FALSE(capture_stream.has_value())) {
      return CreateCapturedDeferredOp(std::move(params), *capture_stream);
    }
  }

  TT_ASSIGN_OR_RETURN(
      std::vector<DeviceBufferRef> results,
      DeviceBufferList::CreateDeferred(
          params.op_name, std::move(params.op_builder),
          std::move(params.inputs), std::move(params.op_param_cache_keys),
          std::move(params.output_shapes), params.split_mode,
          std::move(params.donated_indices),
          std::move(params.device_assignment)));

  switch (eager_mode) {
    case EagerMode::kDeferNever:
    case EagerMode::kDeferNeverAndLaunchBlocking:
      TT_RETURN_IF_ERROR(RecordAndDispatchForDeferNever(
          results[0].device_buffer_list(), params.op_name, eager_mode,
          params.allow_materialization));
      break;
    case EagerMode::kDeferAndFuse:
      TT_RETURN_IF_ERROR(
          DeferAndFuseDispatch(results, params.allow_materialization));
      break;
    case EagerMode::kInternalDeferAll:
      // Record the deferred op, but leave it deferred.
      TT_RETURN_IF_ERROR(
          RecordDeferredOpCreated(results[0].device_buffer_list()));
      break;
    case EagerMode::kInternalCompileFxGraph:
      // Do not record the deferred op.
      break;
  }
  return results;
}

absl::Status RunPostponedMaterialization() {
  // The ops that a thread records while capturing a graph run only when the
  // graph replays.
  if (IsCurrentThreadCapturingGraph()) {
    return absl::OkStatus();
  }
  const EagerMode eager_mode = GetEagerMode();
  switch (eager_mode) {
    case EagerMode::kDeferNever:
    case EagerMode::kDeferNeverAndLaunchBlocking:
      // The outputs of the postponed ops are referenced by their destination
      // tensors by now, so they are materialized without being listed
      // explicitly.
      return ExecuteCurrentStreamForDeferNever(eager_mode,
                                               /*must_materialize=*/{});
    case EagerMode::kDeferAndFuse: {
      const auto [device_index, stream_id] = GetCurrentDeviceStreamId();
      if (ResumeRepeatedOpsGraphBreaks(device_index, stream_id,
                                       GetRepeatedOpsGraphSplitMode())) {
        // Start a background materialization of the current stream; don't
        // wait for it to complete.
        NotifyMaterializationWorker(device_index, stream_id);
      }
      return absl::OkStatus();
    }
    case EagerMode::kInternalDeferAll:
    case EagerMode::kInternalCompileFxGraph:
      // These modes never materialize eagerly.
      return absl::OkStatus();
  }
}

absl::StatusOr<OpParamCacheKeys> ComputeConstantDeviceBufferRefOpParamCacheKeys(
    absl::Span<const char> cpu_tensor_data, const Dimensions& dimensions,
    mlir::ElementType element_type) {
  auto op_param_cache_keys = OpParamCacheKeys::Empty();
  TT_RETURN_IF_ERROR(op_param_cache_keys.SetParam(
      "data",
      std::string_view(cpu_tensor_data.data(), cpu_tensor_data.size())));
  TT_RETURN_IF_ERROR(op_param_cache_keys.SetParam("dimensions", dimensions));
  TT_RETURN_IF_ERROR(
      op_param_cache_keys.SetParam("element_type", element_type));
  return op_param_cache_keys;
}

}  // namespace internal

namespace {

// Common pathway for CreateConstantDeviceBufferRef and
// CreateZeroSizeDeviceBufferRef, allowing for different op names.
absl::StatusOr<DeviceBufferRef> CreateConstantDeviceBufferRefImpl(
    std::vector<char> cpu_tensor_data, Dimensions dimensions,
    mlir::ElementType element_type, OpName op_name) {
  // Create the components of the DeferredOp.
  ScopedPythonContextCapturer capturer(op_name);

  // Create the cache keys for the op parameters.
  TT_ASSIGN_OR_RETURN(auto op_param_cache_keys,
                      internal::ComputeConstantDeviceBufferRefOpParamCacheKeys(
                          cpu_tensor_data, dimensions, element_type));

  // The op returns a single tensor with the given shape and dtype.
  std::vector<Shape> output_shapes;
  output_shapes.push_back(Shape(dimensions, element_type));  // intentional copy

  auto op_builder = [cpu_tensor_data = std::move(cpu_tensor_data), element_type,
                     dimensions = std::move(dimensions)](
                        mlir::MlirBuilder& builder,
                        absl::Span<mlir::MlirOp> inputs)
      -> absl::StatusOr<DynamicMlirOpResults> {
    TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=internal op_builder invariant; inputs
                   // is always empty
        inputs.empty(), error::kInvalidArgument)
        << "unexpected input to constant op";

    auto ranked_tensor_type =
        mlir::makeTensorType(builder.getContext(), dimensions, element_type);

    if (element_type == mlir::ElementType::PRED) {
      // Special case for boolean tensors.
      //
      // PyTorch stores booleans as one-per-byte on CPU, but XLA uses packed
      // 1-bit booleans. So we just make a constant byte tensor and use
      // stablehlo.convert, which will do the packing.
      //
      // DenseIntElementsAttr::get has an assertion that checks if the
      // signedness of the data, as indicated by
      // std::numeric_limits<char>::is_signed, matches the signedness of the
      // element type. However, whether or not char is signed is implementation
      // defined, which can cause assertion failures in some environments.
      // So we match the signedness of the byte tensor (using I8 or UI8) to the
      // signedness of char according to the current implementation.
      const auto byte_element_type = std::numeric_limits<char>::is_signed
                                         ? mlir::ElementType::I8
                                         : mlir::ElementType::UI8;

      auto shaped_byte_tensor_type = mlir::makeTensorType(
          builder.getContext(), dimensions, byte_element_type);
      auto shaped_byte_constant = mlir::stablehlo::Constant(
          builder, mlir::DenseIntElementsAttr::get(shaped_byte_tensor_type,
                                                   cpu_tensor_data));
      return DynamicMlirOpResults{
          mlir::stablehlo::Convert(ranked_tensor_type, shaped_byte_constant)};
    }

    auto dense_elements_attr = mlir::DenseElementsAttr::getFromRawBuffer(
        ranked_tensor_type, cpu_tensor_data);
    return DynamicMlirOpResults{
        mlir::stablehlo::Constant(builder, dense_elements_attr)};
  };

  internal::DeferredOpParams params{
      .op_name = op_name,
      .op_builder = std::move(op_builder),
      .op_param_cache_keys = std::move(op_param_cache_keys),
      .inputs = {},
      .output_shapes = std::move(output_shapes),
  };

  TT_ASSIGN_OR_RETURN(auto results, internal::CreateDeferredDeviceBufferList(
                                        std::move(params)));
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=internal invariant; output_shapes
                 // always has size 1
      results.size() == 1, error::kInternal)
      << "CreateConstantDeviceBufferRef should return exactly one output";
  return std::move(results[0]);
}

}  // namespace

absl::StatusOr<DeviceBufferRef> CreateConstantDeviceBufferRef(
    std::vector<char> cpu_tensor_data, Dimensions dimensions,
    mlir::ElementType element_type) {
  return CreateConstantDeviceBufferRefImpl(std::move(cpu_tensor_data),
                                           std::move(dimensions), element_type,
                                           OpName::kTorchTpuInternalConstant);
}

absl::StatusOr<DeviceBufferRef> CreateEmptyDeviceBufferRef(
    Dimensions dimensions, mlir::ElementType element_type) {
  TT_RETURN_IF_ERROR(ValidateTensorByteSize(dimensions, element_type));
  auto op_builder = [dimensions =
                         CopyIntVector(absl::MakeConstSpan(dimensions)),
                     element_type](mlir::MlirBuilder& builder,
                                   absl::Span<mlir::MlirOp> inputs)
      -> absl::StatusOr<DynamicMlirOpResults> {
    TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=internal op_builder invariant; inputs
                   // is always empty
        inputs.empty(), error::kInvalidArgument)
        << "CreateEmptyDeviceBufferRef should not be called with any inputs";
    return DynamicMlirOpResults{
        BuildFillUninitialized(builder, element_type, dimensions)};
  };
  Shape output_shape(std::move(dimensions), element_type);

  internal::DeferredOpParams params{
      .op_name = OpName::kEmpty,
      .op_builder = std::move(op_builder),
      .op_param_cache_keys = OpParamCacheKeys::Empty(),
      .inputs = {},
      .output_shapes = {std::move(output_shape)},
  };
  TT_ASSIGN_OR_RETURN(auto results, internal::CreateDeferredDeviceBufferList(
                                        std::move(params)));
  ABSL_CHECK_EQ(results.size(), 1);  // CRASH_OK
  return std::move(results[0]);
}

absl::StatusOr<DeviceBufferRef> CreateZeroSizeDeviceBufferRef(
    Dimensions dimensions, mlir::ElementType element_type) {
  bool is_zero_sized = false;
  for (int64_t dim : dimensions) {
    if (dim == 0) {
      is_zero_sized = true;
      break;
    }
  }
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=callers check for zero-sized dimensions
                 // first
      is_zero_sized, error::kInvalidArgument)
      << "CreateZeroSizeDeviceBufferRef requires a zero-sized tensor, but got: "
      << ToString(dimensions);
  return CreateConstantDeviceBufferRefImpl({}, std::move(dimensions),
                                           element_type,
                                           OpName::kTorchTpuInternalZeroSize);
}

namespace {

absl::StatusOr<int64_t> RequiredStorageBytes(
    absl::Span<const int64_t> view_dimensions,
    absl::Span<const int64_t> view_strides, mlir::ElementType view_element_type,
    int64_t view_storage_offset) {
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=at::Tensor sizes and strides always
                 // have equal length
      view_dimensions.size() == view_strides.size(), error::kInvalidArgument)
      << "view dimensions and strides must have the same size.";
  // The number of storage elements required is
  //  storage_offset + 1 + maximum element index.
  // This accounts for overlapping or non-dense views, which can span more or
  // fewer storage elements than there are logical elements in the tensor.
  int64_t required_numel = view_storage_offset + 1;
  for (auto i = 0; i < view_dimensions.size(); ++i) {
    if (view_dimensions[i] == 0) return 0;
    required_numel += (view_dimensions[i] - 1) * view_strides[i];
  }
  // Multiply by the size of the scalar type to get the number of bits.
  // Round up to the nearest byte, in the case of sub-byte-size types
  const int64_t element_bitwidth = TorchEquivalentBitwidth(view_element_type);
  return (required_numel * element_bitwidth + 7) / 8;
}

// A builder and its required inputs for a view inversion (simulated write),
// along with the donated indices.
struct AsStridedInverseBuilderResult {
  // The MlirOpBuilder to put in the constructed DeferredOp.
  MlirOpBuilder builder;
  // Either the write buffer only (if the view covers the entire base), or both
  // the write buffer and the base buffer (if the write is only partial).
  std::vector<DeviceBufferRef> inputs;
  Indices donated_indices;
};

// Slices an MLIR input operand down to view_dimensions if its compiled type
// shape (with bounded dynamic dimensions at their upper bounds) differs.
//
// A bounded dynamic dimension whose upper bound equals the view dimension is
// kept as is: slicing it would turn it into a static dimension, which then
// can't be combined with other bounded operands (e.g. in a broadcast).
mlir::MlirOp SliceOperandIfNeeded(mlir::MlirOp input,
                                  const Dimensions& view_dimensions) {
  const bool should_slice = GetStaticShape(input) != view_dimensions;
  if (should_slice) {
    Indices start_indices(view_dimensions.size(), 0);
    Strides strides(view_dimensions.size(), 1);
    return mlir::stablehlo::Slice(input, start_indices, view_dimensions,
                                  strides);
  }
  return input;
}

// Helper function for AssignBufferToAtTensor to switch between two cases:
//   * If the view is not a slice (so that the inversion fully overwrites the
//     original tensor), then we don't care what the original tensor's values
//     were, and the DeferredOp is unary.
//   * If the view is a slice, then some amount of its original data will be
//     retained, so we need to carry a dependency on the original base_buffer,
//     and the DeferredOp is binary.
//
// Accepts view_dimensions to allow the op builder to check and slice dynamic
// update operands down to the target view's static shape if dynamic bounds
// exceed it.
//
// Returns the appropriate builder and inputs for the DeferredOp.
AsStridedInverseBuilderResult MakeAsStridedInverseBuilder(
    InverseViewOperation inverse_view_operation,
    DeviceBufferRef base_buffer_ref, DeviceBufferRef write_buf,
    Dimensions view_dimensions, bool donate_base) {
  if (inverse_view_operation.stages.size() == 1) {
    ABSL_VLOG(3)
        << "[MakeAsStridedInverseBuilder] View elements are 1:1 with base, "
           "creating an inverse DeferredOp that overwrites the base.";
    // Merge the view bitcast with the inverse sequence.
    ViewSequence merged_sequence;
    merged_sequence.reserve(inverse_view_operation.bitcast_view.size() +
                            inverse_view_operation.stages[0].inverse.size());
    for (auto& primitive : inverse_view_operation.bitcast_view) {
      merged_sequence.push_back(std::move(primitive));
    }
    for (auto& inverse_primitive : inverse_view_operation.stages[0].inverse) {
      std::visit(
          [&merged_sequence](auto& prim) {
            merged_sequence.push_back(std::move(prim));
          },
          inverse_primitive);
    }

    auto op_builder = [view_sequence = std::move(merged_sequence),
                       view_dimensions = std::move(view_dimensions)](
                          mlir::MlirBuilder& builder,
                          absl::Span<mlir::MlirOp> inputs)
        -> absl::StatusOr<DynamicMlirOpResults> {
      TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=internal op_builder invariant;
                     // inputs always has size 1
          inputs.size() == 1, error::kInternal)
          << "expected 1 input, got " << inputs.size();
      mlir::MlirOp sliced_input =
          SliceOperandIfNeeded(inputs[0], view_dimensions);
      TT_ASSIGN_OR_RETURN(auto output,
                          ViewSequenceShlo(sliced_input, view_sequence));
      return DynamicMlirOpResults{std::move(output)};
    };
    auto inputs = {std::move(write_buf)};
    // Since the base is fully overwritten, there's no dependency on it and it
    // can just be dropped (no donation required).
    return {.builder = std::move(op_builder),
            .inputs = std::move(inputs),
            .donated_indices = Indices()};
  }

  // Otherwise, apply the full operation.
  ABSL_VLOG(3) << "[MakeAsStridedInverseBuilder] View is a slice, creating an "
                  "inverse DeferredOp that partially overwrites the base.";
  auto op_builder = [inverse_view_operation = std::move(inverse_view_operation),
                     view_dimensions = std::move(view_dimensions)](
                        mlir::MlirBuilder& builder,
                        absl::Span<mlir::MlirOp> inputs)
      -> absl::StatusOr<DynamicMlirOpResults> {
    TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=internal op_builder invariant; inputs
                   // always has size 2
        inputs.size() == 2, error::kInternal)
        << "expected 2 inputs, got " << inputs.size();
    mlir::MlirOp sliced_input =
        SliceOperandIfNeeded(inputs[1], view_dimensions);
    TT_ASSIGN_OR_RETURN(auto output,
                        InverseViewOperationShlo(inputs[0], sliced_input,
                                                 inverse_view_operation));
    return DynamicMlirOpResults{std::move(output)};
  };
  auto inputs = {std::move(base_buffer_ref), std::move(write_buf)};
  Indices donated_indices;
  if (donate_base) {
    donated_indices.push_back(0);
  }
  return {std::move(op_builder), std::move(inputs), std::move(donated_indices)};
}

}  // namespace

absl::StatusOr<DeviceBufferRef> CreateViewDeviceBufferRef(
    DeviceBufferRef base_buffer_ref, const TpuLayout& tpu_layout,
    bool view_is_conj, DonateBase donate_base) {
  absl::Span<const int64_t> view_dimensions = tpu_layout.sizes;
  absl::Span<const int64_t> view_strides = tpu_layout.strides;
  int64_t view_storage_offset = tpu_layout.storage_offset;
  mlir::ElementType view_element_type = tpu_layout.element_type;
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=at::Tensor sizes and strides always
                 // have equal length
      view_dimensions.size() == view_strides.size(), error::kInvalidArgument)
      << "view dimensions and strides must have the same size.";
  // If the view is zero-sized, then we don't need a view decomposition; a view
  // of nothing is valid.
  if (std::any_of(view_dimensions.begin(), view_dimensions.end(),
                  [](int64_t dim) { return dim == 0; })) {
    ABSL_VLOG(1) << "[CreateViewDeviceBufferRef] View is zero-sized, "
                    "returning zero-sized constant.";
    return CreateZeroSizeDeviceBufferRef(CopyIntVector(view_dimensions),
                                         view_element_type);
  }

  // We need to apply a view decomposition.
  // Check to make sure we have enough data to read the tensor.
  TT_ASSIGN_OR_RETURN(
      const int64_t required_bytes,
      RequiredStorageBytes(view_dimensions, view_strides, view_element_type,
                           view_storage_offset));
  const int64_t actual_bytes =
      (base_buffer_ref.num_elements() *
           TorchEquivalentBitwidth(base_buffer_ref.element_type()) +
       7) /
      8;

  TT_RET_CHECK(required_bytes <= actual_bytes, error::kPythonIndexError)
      << "cannot read " << required_bytes << " bytes ("
      << c10::multiply_integers(view_dimensions) << " elements of type "
      << ToString(view_element_type) << " with an offset of "
      << view_storage_offset << " elements) from a storage buffer with "
      << actual_bytes << " bytes";

  // Compute the steps in the decomposition.
  StridedLayout view_layout = {.storage_offset = view_storage_offset};
  view_layout.strided_dims.reserve(view_dimensions.size());
  for (auto i = 0; i < view_dimensions.size(); ++i) {
    view_layout.strided_dims.push_back(
        {.size = view_dimensions[i], .stride = view_strides[i]});
  }
  TT_ASSIGN_OR_RETURN(
      ViewSequence view_sequence,
      DecomposeIntoViewSequence(base_buffer_ref.dimensions(),
                                base_buffer_ref.element_type(), view_layout,
                                view_element_type, view_is_conj));
  Simplify(view_sequence, base_buffer_ref.dimensions());
  ABSL_VLOG(1) << "[GetBuffer] Decomposed base buffer dtype and shape "
               << ToString(base_buffer_ref.element_type())
               << ToString(base_buffer_ref.dimensions())
               << " into view sequence " << ToString(view_sequence)
               << " to achieve target view layout " << view_layout
               << " (is_conj=" << view_is_conj << ")";

  // Create cache key for the view sequence before moving into builder
  TT_ASSIGN_OR_RETURN(
      OpParamCacheKeys param_keys,
      ViewSequenceCacheKey(view_sequence, view_strides, view_storage_offset));

  // Build the values to construct an ephemeral DeferredOp.
  const auto op_name = OpName::kAsStrided;
  ScopedPythonContextCapturer capturer(op_name);

  auto op_builder = [view_sequence = std::move(view_sequence)](
                        mlir::MlirBuilder& builder,
                        absl::Span<mlir::MlirOp> inputs)
      -> absl::StatusOr<DynamicMlirOpResults> {
    TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=internal op_builder invariant; inputs
                   // always has size 1
        inputs.size() == 1, error::kInternal)
        << "expected 1 input, got " << inputs.size();
    TT_ASSIGN_OR_RETURN(auto output,
                        ViewSequenceShlo(inputs[0], view_sequence));
    return DynamicMlirOpResults{std::move(output)};
  };

  std::vector<DeviceBufferRef> inputs = {std::move(base_buffer_ref)};

  std::vector<Shape> output_shapes;
  output_shapes.emplace_back(CopyIntVector(view_dimensions), view_element_type);

  // Donate the input if requested.
  Indices donated_indices;
  if (donate_base == DonateBase::kDonate) {
    donated_indices.push_back(0);
  }

  // Create the deferred op.
  internal::DeferredOpParams params{
      .op_name = op_name,
      .op_builder = std::move(op_builder),
      .op_param_cache_keys = std::move(param_keys),
      .inputs = std::move(inputs),
      .output_shapes = std::move(output_shapes),
      .donated_indices = std::move(donated_indices),
      // A view that donates its base must be compiled into the same graph as
      // the later ops that read the base (see DonateBase::kDonate).
      .allow_materialization = donate_base == DonateBase::kDoNotDonate,
  };
  TT_ASSIGN_OR_RETURN(auto results, internal::CreateDeferredDeviceBufferList(
                                        std::move(params)));
  ABSL_CHECK_EQ(results.size(), 1);  // CRASH_OK
  return std::move(results[0]);
}

absl::StatusOr<DeviceBufferRef> CreateInverseViewDeviceBufferRef(
    DeviceBufferRef base_buffer_ref, DeviceBufferRef write_buf,
    const TpuLayout& tpu_layout, bool view_is_conj, bool donate_base) {
  absl::Span<const int64_t> view_dimensions = tpu_layout.sizes;
  absl::Span<const int64_t> view_strides = tpu_layout.strides;
  int64_t view_storage_offset = tpu_layout.storage_offset;
  mlir::ElementType view_element_type = tpu_layout.element_type;
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=at::Tensor sizes and strides always
                 // have equal length
      view_dimensions.size() == view_strides.size(), error::kInvalidArgument)
      << "view dimensions and strides must have the same size.";
  TT_RET_CHECK(!IsOverlapping(view_dimensions, view_strides),
               error::kFailedPrecondition)
      << "inplace writes to overlapping views are undefined behavior and are "
         "not supported.\n"
      << "Because multiple logical tensor indices point to the same buffer "
         "elements, writes from multiple indices may overwrite each other.\n"
      << "Please use clone() or contiguous() to copy the tensor before "
         "writing";

  ABSL_VLOG(2) << "[AssignBufferToAtTensor] Assigning to non-contiguous base.";

  // Compute the operations needed to invert the view sequence.
  StridedLayout view_layout{.storage_offset = view_storage_offset};
  view_layout.strided_dims.reserve(view_dimensions.size());
  for (auto i = 0; i < view_dimensions.size(); ++i) {
    view_layout.strided_dims.push_back(
        {.size = view_dimensions[i], .stride = view_strides[i]});
  }
  // If we're donating the base, we need to ensure it's shape and dtype do not
  // change. If the base is not being donated, we can write-back a buffer of
  // a different shape and dtype if doing so is more efficient.
  const bool preserve_base = donate_base;
  TT_ASSIGN_OR_RETURN(
      InverseViewOperation inverse_view_operation,
      ComputeInverseViewOperation(
          base_buffer_ref.dimensions(), base_buffer_ref.element_type(),
          view_layout, view_element_type, view_is_conj, preserve_base));

  // Create a new DeferredOp representing the updated base value
  // Build the values to construct an ephemeral DeferredOp.
  const auto op_name = OpName::kAsStridedInverse;
  ScopedPythonContextCapturer capturer(op_name);

  std::vector<Shape> output_shapes = {inverse_view_operation.final_shape};

  Dimensions base_dimensions = CopyIntVector(base_buffer_ref.dimensions());
  Dimensions view_dims = CopyIntVector(view_dimensions);

  auto [op_builder, inputs, donated_indices] = MakeAsStridedInverseBuilder(
      std::move(inverse_view_operation), std::move(base_buffer_ref),
      std::move(write_buf), std::move(view_dims), donate_base);

  TT_ASSIGN_OR_RETURN(OpParamCacheKeys param_keys,
                      TT_MAKE_OP_PARAM_CACHE_KEYS(
                          view_dimensions, base_dimensions, view_strides,
                          view_storage_offset, view_is_conj, donate_base));

  // Create the deferred DeviceBufferRef.
  internal::DeferredOpParams params{
      .op_name = op_name,
      .op_builder = std::move(op_builder),
      .op_param_cache_keys = std::move(param_keys),
      .inputs = std::move(inputs),
      .output_shapes = std::move(output_shapes),
      .donated_indices = std::move(donated_indices),
      // A write-back that donates the base is created while the tensor's
      // c10::DataPtr still references the base; the DataPtr is updated to the
      // result only afterwards (see AssignBufferToAtTensor).
      .allow_materialization = !donate_base,
  };
  TT_ASSIGN_OR_RETURN(auto results, internal::CreateDeferredDeviceBufferList(
                                        std::move(params)));
  ABSL_CHECK_EQ(results.size(), 1);  // CRASH_OK
  return std::move(results[0]);
}

}  // namespace torch_tpu
