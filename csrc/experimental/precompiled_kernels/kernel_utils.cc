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

#include "csrc/experimental/precompiled_kernels/kernel_utils.h"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/log/absl_check.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/compilation.h"
#include "csrc/common/compilation_spec.h"
#include "csrc/common/compile_options_key.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/dtype.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/layout_utils.h"
#include "csrc/common/libtpu_version.h"
#include "csrc/common/shape.h"
#include "csrc/common/unbounded_dynamic_kernel_registry.h"
#include "csrc/common/version.h"
#include "csrc/experimental/precompiled_kernels/mosaic_custom_call.h"
#include "csrc/internal/mosaic/kiln/kiln.h"
#include "csrc/ops/op_names.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "xla/client/executable_build_options.h"
#include "xla/hlo/builder/xla_computation.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/layout.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/primitive_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"

namespace torch_tpu {

CompilationCacheKey MakeUnboundedDynamicKernelCacheKey(const ExtentlessKey key,
                                                       const int id_key) {
  ABSL_CHECK_GE(  // CRASH_OK=negative id_key is reserved for static keys
      id_key, 0)
      << "Unbounded dynamic kernel id_key must be non-negative, got " << id_key
      << ". This is a TorchTPU bug.";
  return CompilationCacheKey(GraphKey(key, DimensionsKey({})),
                             CompileOptionsKey({}), id_key);
}

absl::StatusOr<std::unique_ptr<xla::PjRtLoadedExecutable>> CompileMosaicKernel(
    xla::PjRtClient& client, UniqueCompileOptions compile_options,
    kiln::Kernel kernel, absl::Span<const xla::Shape> inputs,
    const xla::Shape& output, absl::Span<const int64_t> operand_to_metadata,
    int aliased_parameter, OperandsTransform operands_transform) {
  TT_ASSIGN_OR_RETURN(const std::string serialized_kernel,
                      std::move(kernel).Serialize());
  TT_ASSIGN_OR_RETURN(
      const std::unique_ptr<xla::HloModule> hlo,
      BuildMosaicCustomCall(serialized_kernel, inputs, output,
                            operand_to_metadata, aliased_parameter,
                            std::move(operands_transform)));
  // The kernel runs on a single device. Compile it without a device
  // assignment, so that every process of a multi-process job can share one
  // executable (also through the persistent caches) and run it on its own
  // device; see `Execute`.
  compile_options->compile_portable_executable = true;
  xla::ExecutableBuildOptions& build =
      compile_options->executable_build_options;
  build.set_run_backend_only(true);
  build.set_result_layout(hlo->entry_computation_layout().result_shape());
  compile_options->argument_layouts =
      std::vector<xla::Shape>(inputs.begin(), inputs.end());
  const xla::XlaComputation computation(hlo->ToProto());
  return WrapXlaError(
      client.CompileAndLoad(computation, std::move(*compile_options)),
      /*context=*/"failed to compile the Mosaic kernel");
}

int64_t Default1DTileMinor(const int64_t size) {
  if (size <= kLanes) {
    return kLanes;
  }
  if (size >= kTile) {
    return kTile;
  }
  return static_cast<int64_t>(std::bit_ceil(static_cast<uint64_t>(size)));
}

xla::Layout Default1DLayout(const int64_t tile_minor) {
  return xla::Layout({0}, {xla::Tile({tile_minor})});
}

int64_t ElementsPerWord(const xla::PrimitiveType type) {
  return std::max(32 / xla::primitive_util::StorageBitWidth(type), 1);
}

int64_t Default1DTileMinor(const xla::PrimitiveType type, const int64_t size) {
  return std::max(Default1DTileMinor(size), ElementsPerWord(type) * kLanes);
}

xla::Layout Default1DLayout(const xla::PrimitiveType type,
                            const int64_t tile_minor) {
  const int64_t packing = ElementsPerWord(type);
  if (packing == 1) {
    return Default1DLayout(tile_minor);
  }
  return xla::Layout({0}, {xla::Tile({tile_minor}), xla::Tile({kLanes}),
                           xla::Tile({packing, 1})});
}

xla::Shape MakeUnboundedShape(const xla::PrimitiveType type, const int64_t rank,
                              absl::Span<const xla::Tile> tiles) {
  xla::Shape shape = xla::ShapeUtil::MakeShape(
      type, Dimensions(rank, xla::Shape::kUnboundedSize),
      std::vector<bool>(rank, true));
  for (const xla::Tile& tile : tiles) {
    *shape.mutable_layout()->add_tiles() = tile;
  }
  return shape;
}

xla::Shape MakeS32RowViewShape() {
  return MakeUnboundedShape(xla::S32, /*rank=*/2, {xla::Tile({1, kLanes})});
}

absl::StatusOr<xla::Shape> Vector32RowViewShape(const Shape& logical,
                                                const xla::Layout& layout) {
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Covered by kernel_utils_test.
      logical.dimensions().size() == 1 && logical.dimensions()[0] >= 0,
      error::kInvalidArgument)
      << "expected a rank-one shape, got " << ToString(logical);
  const int64_t k = logical.dimensions()[0];
  const xla::PrimitiveType type =
      ConvertTo<xla::PrimitiveType>(logical.dtype());
  const int bits = xla::primitive_util::StorageBitWidth(type);
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Covered by kernel_utils_test.
      bits == 8 || bits == 16 || bits == 32, error::kInvalidArgument)
      << "expected an 8-bit, 16-bit or 32-bit dtype, got " << ToString(logical);
  const int64_t tile = Default1DTileMinor(type, k);
  const int64_t rows =
      ((k + tile - 1) / tile) * (tile / (ElementsPerWord(type) * kLanes));
  xla::Shape shape = xla::ShapeUtil::MakeShape(xla::S32, {rows, kLanes});
  *shape.mutable_layout() = layout;
  return shape;
}

absl::StatusOr<std::vector<std::unique_ptr<xla::PjRtBuffer>>>
BitcastToLogical1D(std::vector<std::unique_ptr<xla::PjRtBuffer>> results,
                   const absl::Span<const Shape> logical_output_shapes) {
  const Shape& output_shape = logical_output_shapes[0];
  const int64_t k = output_shape.dimensions()[0];
  const xla::PrimitiveType type =
      ConvertTo<xla::PrimitiveType>(output_shape.dtype());
  const xla::Layout layout = Default1DLayout(type, Default1DTileMinor(type, k));
  TT_ASSIGN_OR_RETURN(results[0],
                      WrapXlaError(results[0]->Bitcast(type, {k}, &layout),
                                   /*context=*/"failed to bitcast the kernel "
                                               "result to its logical type"));
  return results;
}

xla::Shape MakeRuntimeDimsShape(const int64_t rank) {
  xla::Shape dims = xla::ShapeUtil::MakeShape(xla::S32, {rank});
  *dims.mutable_layout() = Default1DLayout(kLanes);
  dims.mutable_layout()->set_memory_space(xla::Layout::kHostMemorySpace);
  return dims;
}

xla::PrimitiveType KernelInputType(const xla::PrimitiveType type) {
  switch (type) {
    case xla::F16:
      return xla::S16;
    case xla::PRED:
      return xla::U8;
    default:
      return type;
  }
}

OperandsTransform MakeKernelInputTypeTransform(const xla::PrimitiveType type,
                                               const int operand_idx) {
  const xla::PrimitiveType kernel_type = KernelInputType(type);
  if (kernel_type == type) {
    return nullptr;
  }
  return [type, kernel_type, operand_idx](
             xla::HloComputation::Builder& builder,
             absl::Span<xla::HloInstruction*> operands) {
    ABSL_CHECK(operand_idx >= 0 &&  // CRASH_OK=kernel construction bug
               operand_idx < static_cast<int>(operands.size()))
        << "The kernel has no operand " << operand_idx
        << " to bitcast. This is a TorchTPU bug.";
    ABSL_CHECK_EQ(  // CRASH_OK=kernel construction bug
        operands[operand_idx]->shape().element_type(), type)
        << "The kernel input has an unexpected element type. This is a "
           "TorchTPU bug.";
    xla::Shape shape = operands[operand_idx]->shape();
    shape.set_element_type(kernel_type);
    operands[operand_idx] = builder.AddInstruction(
        xla::HloInstruction::CreateBitcast(shape, operands[operand_idx]));
  };
}

bool IsUnboundedDynamicBitcastSupported() {
  constexpr Version kMinLibtpuForUnboundedDynamicBitcast(
      0, 0, 54, Version::Dev(20261125));
  return GetLibtpuVersion() >= kMinLibtpuForUnboundedDynamicBitcast;
}

bool IsUnaryRequestWithoutOpParams(
    const UnboundedDynamicKernelRequest& request) {
  return (request.op_param_cache_keys == nullptr ||
          request.op_param_cache_keys->empty()) &&
         request.input_shapes.size() == 1 && request.output_shapes.size() == 1;
}

UnboundedDynamicExecutionMetadata MakeUnaryDonatedOutputMetadata(
    std::vector<xla::Shape> pjrt_param_shapes,
    UnboundedDynamicExecutionMetadata::PhysicalOutputShapeFunc
        physical_shape_fn,
    UnboundedDynamicExecutionMetadata::OutputTransform output_transform,
    UnboundedDynamicExecutionMetadata::CompatibilityFunc is_compatible) {
  ABSL_CHECK_EQ(  // CRASH_OK=static-init registration bug
      pjrt_param_shapes.size(), 4)
      << "A unary donated-output kernel must have 4 PJRT parameters. This is a "
         "TorchTPU bug.";
  return UnboundedDynamicExecutionMetadata{
      .logical_input_to_pjrt_param = {0},
      .donated_output_params = {
          UnboundedDynamicExecutionMetadata::DonatedOutputParam{
              .logical_output_idx = 0,
              .pjrt_param_idx = 1,
              .physical_shape_fn = std::move(physical_shape_fn),
          },
      },
      .metadata_params = {
          UnboundedDynamicExecutionMetadata::MetadataParamBinding{
              .buffer_pjrt_idx = 0,  // Input -> its dimensions
              .shape_pjrt_idx = 2,
          },
          UnboundedDynamicExecutionMetadata::MetadataParamBinding{
              .buffer_pjrt_idx = 1,  // Output view -> its dimensions
              .shape_pjrt_idx = 3,
          },
      },
      .pjrt_param_shapes = std::move(pjrt_param_shapes),
      .output_transform = std::move(output_transform),
      .is_compatible = std::move(is_compatible),
  };
}

ExtentlessKey UnaryOpExtentlessKey(const OpName op_name, const int64_t in_rank,
                                   const mlir::ElementType in_dtype,
                                   const int64_t out_rank,
                                   const mlir::ElementType out_dtype) {
  // Only ranks and dtypes reach the extentless key, so extents are
  // placeholders.
  const Dimensions in_dims(in_rank, -1);
  const Dimensions out_dims(out_rank, -1);
  GraphSignature graph;
  graph.SetCorePinningMode(CorePinningMode::kUnpinned);
  const int in = graph.AddInput(in_dims, in_dtype);
  int out = -1;
  graph.AddOp(
      op_name, OpParamCacheKeys::Empty(), /*donated_inputs=*/{},
      [in, &out, &out_dims, out_dtype](GraphSignature::OpSignatureBuilder& op) {
        op.AddInput(in);
        out = op.AddOutput(out_dims, out_dtype);
      });
  graph.AddGraphOutput(out);
  return graph.GetKey().extentless_key();
}

bool HasDeviceLayouts(absl::Span<const Shape> shapes,
                      absl::Span<const xla::Layout> layouts) {
  const absl::StatusOr<std::vector<xla::Layout>> resolved =
      ResolveXlaLayouts(shapes);
  return resolved.ok() && absl::Span<const xla::Layout>(*resolved) == layouts;
}

}  // namespace torch_tpu
