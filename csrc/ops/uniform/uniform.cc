/*
 * Copyright 2025 Google LLC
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

#include "csrc/ops/uniform/uniform.h"

#include <cstdint>
#include <limits>
#include <optional>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "csrc/common/dtype.h"
#include "csrc/common/env_vars.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/to_string.h"
#include "csrc/ops/op_builder_utils.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"

namespace torch_tpu {

namespace stablehlo = mlir::stablehlo;

// Converts random bits to a uniform distribution in [from, to). The idea is
// to reinterpret as float types, and set the exponent bits to logically
// represent 1.
absl::StatusOr<mlir::MlirOp> BitsToUniform(mlir::MlirOp random_bits,
                                           mlir::MlirOp from, mlir::MlirOp to) {
  auto& builder = random_bits.getBuilder();
  auto& op_builder = builder.getOpBuilder();
  // We will create a f64, f32 or f16 depending on the bit width of random bits,
  // and then cast it to the output type.
  mlir::MlirOp clear_exponent_mask;
  mlir::MlirOp set_exp_to_bias_mask;
  mlir::RankedTensorType random_bits_as_float_type;
  mlir::RankedTensorType random_bits_type = GetTensorTypeOrDie(random_bits);
  mlir::RankedTensorType from_type = GetTensorTypeOrDie(from);
  // Dispatch on element type rather than bit width (bf16 and f16 are both
  // 16-bit but have different layouts).
  auto from_elem_type = from_type.getElementType();
  if (from_elem_type.isF64()) {
    clear_exponent_mask =
        MakeConstantLike(random_bits, 0x000F'FFFF'FFFF'FFFFUL);
    set_exp_to_bias_mask =
        MakeConstantLike(random_bits, 0x3FF0'0000'0000'0000UL);
    random_bits_as_float_type = random_bits_type.clone(op_builder.getF64Type());
  } else if (from_elem_type.isF32()) {
    // f32: 8 exp, 23 mantissa, bias=127
    clear_exponent_mask = MakeConstantLike(random_bits, 0x007F'FFFFUL);
    set_exp_to_bias_mask = MakeConstantLike(random_bits, 0x3F80'0000UL);
    random_bits_as_float_type = random_bits_type.clone(op_builder.getF32Type());
  } else if (from_elem_type.isBF16()) {
    // bf16: 8 exp, 7 mantissa, bias=127
    clear_exponent_mask = MakeConstantLike(random_bits, 0x007FU);
    set_exp_to_bias_mask = MakeConstantLike(random_bits, 0x3F80U);
    random_bits_as_float_type =
        random_bits_type.clone(op_builder.getBF16Type());
  } else if (from_elem_type.isF16()) {
    // f16: 5 exp, 10 mantissa, bias=15
    clear_exponent_mask = MakeConstantLike(random_bits, 0x03FFU);
    set_exp_to_bias_mask = MakeConstantLike(random_bits, 0x3C00U);
    random_bits_as_float_type = random_bits_type.clone(op_builder.getF16Type());
  } else {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Callers validate standard
                      // floating-point dtypes before lowering.
               error::kInvalidArgument)
           << "expected the float type to be one of float64, float32, "
              "bfloat16, or float16, got "
           << ToString(from_elem_type);
  }

  // Float is 1 sign bit, k exponent bits, and n mantissa bits. Exponent is
  // an unsigned integer minus a bias; setting it to bias gives 1.0.
  //   f64:  k=11, n=52, bias=1023 →
  //   mask=0x000F'FFFF'FFFF'FFFF, 1.0=0x3FF0'0000'0000'0000 f32:  k=8,  n=23,
  //   bias=127  → mask=0x007F'FFFF,           1.0=0x3F80'0000 bf16: k=8,  n=7,
  //   bias=127  → mask=0x007F,                1.0=0x3F80 f16:  k=5,  n=10,
  //   bias=15   → mask=0x03FF,                1.0=0x3C00
  mlir::MlirOp random_mantissa =
      stablehlo::And(random_bits, clear_exponent_mask);

  mlir::MlirOp random_between_one_and_two =
      stablehlo::Or(random_mantissa, set_exp_to_bias_mask);

  // Interpret as floats
  random_between_one_and_two = stablehlo::BitcastConvert(
      random_bits_as_float_type, random_between_one_and_two);
  mlir::RankedTensorType target_float_type =
      random_bits_type.clone(from_elem_type);
  random_between_one_and_two =
      stablehlo::Convert(target_float_type, random_between_one_and_two);
  // Subtract 1.0
  mlir::MlirOp one_const = MakeConstantLike(random_between_one_and_two, 1.0);
  mlir::MlirOp random_between_zero_and_one =
      stablehlo::Subtract(random_between_one_and_two, one_const);
  // Scale to [from, to)
  TT_ASSIGN_OR_RETURN((auto [to_bcast, from_bcast]),
                      ApplyBroadcastIfNeeded(to, from));
  auto diff_op = stablehlo::Subtract(to_bcast, from_bcast);
  TT_ASSIGN_OR_RETURN(
      (auto [diff_bcast, rand_bcast]),
      ApplyBroadcastIfNeeded(diff_op, random_between_zero_and_one));
  auto scaled_op = stablehlo::Mul(diff_bcast, rand_bcast);
  TT_ASSIGN_OR_RETURN((auto [from_final, scaled_final]),
                      ApplyBroadcastIfNeeded(from_bcast, scaled_op));
  return stablehlo::Add(from_final, scaled_final);
}

absl::StatusOr<MlirOpResults<1>> BuildUniformShlo(
    mlir::MlirOp rng_input_state, const double from, const double to,
    mlir::RankedTensorType output_tensor_type,
    std::optional<mlir::MlirOp> shape_reference) {
  auto& builder = rng_input_state.getBuilder();
  auto& op_builder = builder.getOpBuilder();

  auto elem_type = output_tensor_type.getElementType();
  int64_t bit_width = elem_type.getIntOrFloatBitWidth();
  const mlir::stablehlo::RngAlgorithmAttr rng_alg =
      stablehlo::RngAlgorithmAttr::get(op_builder.getContext(),
                                       stablehlo::RngAlgorithm::DEFAULT);

  mlir::RankedTensorType rng_bits_type =
      output_tensor_type.clone(op_builder.getIntegerType(bit_width,
                                                         /*isSigned=*/false));
  auto [rng_output_state, rng_bits] = RngBitGeneratorLike(
      rng_input_state, rng_bits_type, rng_alg, shape_reference);

  mlir::MlirOp from_op = MakeConstantLike(rng_bits, from, elem_type);
  mlir::MlirOp to_op = MakeConstantLike(rng_bits, to, elem_type);
  return BitsToUniform(rng_bits, from_op, to_op);
}

absl::StatusOr<MlirOpResults<1>> BuildUniformShlo(
    mlir::MlirOp rng_input_state, const double from, const double to,
    const llvm::ArrayRef<int64_t> sizes, const mlir::ElementType mlir_type) {
  auto& builder = rng_input_state.getBuilder();
  mlir::RankedTensorType output_tensor_type =
      makeTensorType(builder.getContext(), sizes, mlir_type);
  return BuildUniformShlo(rng_input_state, from, to, output_tensor_type);
}

namespace {

// Upper bound on the number of chunks of a chunked random fill, which bounds
// the loop overhead when the dimensions have no suitable divisors.
constexpr int64_t kMaxRngFillChunks = 1024;
// Bits per Philox RNG step (matches ComputePhiloxStepCount). Each chunk must
// be a multiple of this so `num_chunks * chunk_steps` matches the full fill's
// generator advance and subsequent RNG ops cannot reuse Philox counters.
constexpr int64_t kPhiloxBlockBits = 128;

// Returns the start indices of chunk `chunk_index` (a scalar I32 op) in a
// tensor of shape `dims` split as described by `chunking`.
llvm::SmallVector<mlir::MlirOp> GetChunkStartIndices(
    mlir::MlirBuilder& builder, mlir::MlirOp chunk_index,
    const llvm::ArrayRef<int64_t> dims, const RngFillChunking& chunking) {
  const auto make_i32 = [&builder](const int64_t value) {
    return MakeScalarConstant(builder, static_cast<int32_t>(value),
                              mlir::ElementType::I32);
  };
  const int64_t split_dim = chunking.split_dim;
  llvm::SmallVector<mlir::MlirOp> start_indices(dims.size(), make_i32(0));
  mlir::MlirOp chunk_size = make_i32(chunking.chunk_dims[split_dim]);
  if (split_dim == 0) {
    start_indices[0] = stablehlo::Mul(chunk_index, chunk_size);
    return start_indices;
  }
  // Chunk `i` covers chunk `i % chunks_per_split_dim` of `split_dim` at the
  // index `i / chunks_per_split_dim` of the dimensions before it, flattened in
  // row-major order.
  mlir::MlirOp chunks_per_split_dim = make_i32(chunking.chunks_per_split_dim);
  mlir::MlirOp index_in_split_dim =
      stablehlo::Rem(chunk_index, chunks_per_split_dim);
  start_indices[split_dim] = stablehlo::Mul(index_in_split_dim, chunk_size);
  mlir::MlirOp outer_index = stablehlo::Div(chunk_index, chunks_per_split_dim);
  for (int64_t dim = split_dim - 1; dim >= 0; --dim) {
    mlir::MlirOp dim_size = make_i32(dims[dim]);
    start_indices[dim] = stablehlo::Rem(outer_index, dim_size);
    outer_index = stablehlo::Div(outer_index, dim_size);
  }
  return start_indices;
}

// Builds the chunk of a chunked random fill from `chunk_state` with
// `build_chunk`, and checks that it has type `chunk_type`.
absl::StatusOr<mlir::MlirOp> BuildRngFillChunk(
    const RngFillChunkBuilder build_chunk, mlir::MlirOp chunk_state,
    const mlir::RankedTensorType chunk_type) {
  TT_ASSIGN_OR_RETURN(mlir::MlirOp chunk,
                      build_chunk(chunk_state, chunk_type.getShape()));
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=internal invariant
      GetTensorTypeOrDie(chunk) == chunk_type, error::kInternal)
      << "expected a random fill chunk of type "
      << ToString(mlir::Type(chunk_type)) << ", got "
      << ToString(mlir::Type(GetTensorTypeOrDie(chunk)));
  return chunk;
}

}  // namespace

std::optional<RngFillChunking> GetRngFillChunking(
    const llvm::ArrayRef<int64_t> dims, const mlir::ElementType type) {
  if (dims.empty() ||
      GetBooleanEnvOnce<kTorchTpuInternalDisableChunkedRngFillEnvVar>()
          .value_or(false)) {
    return std::nullopt;
  }
  const int64_t bit_width = TorchEquivalentBitwidth(type);
  if (bit_width < 8) {
    return std::nullopt;
  }
  int64_t num_elements = 1;
  for (const int64_t dim : dims) {
    // Chunk start indices are I32, and the number of bits must not overflow.
    if (mlir::ShapedType::isDynamic(dim) || dim <= 0 ||
        dim > std::numeric_limits<int32_t>::max() ||
        num_elements > std::numeric_limits<int64_t>::max() / bit_width / dim) {
      return std::nullopt;
    }
    num_elements *= dim;
  }
  const int64_t num_bytes = num_elements * bit_width / 8;
  if (num_bytes <= kMaxRngFillChunkBytes) {
    return std::nullopt;
  }
  const int64_t min_num_chunks =
      (num_bytes + kMaxRngFillChunkBytes - 1) / kMaxRngFillChunkBytes;

  // Split the outermost dimension that can be split into equal chunks that are
  // small enough, into as few chunks as possible.
  int64_t num_outer_indices = 1;
  for (int64_t split_dim = 0; split_dim < static_cast<int64_t>(dims.size());
       ++split_dim) {
    const int64_t dim = dims[split_dim];
    for (int64_t chunks_per_split_dim = 1; chunks_per_split_dim <= dim;
         ++chunks_per_split_dim) {
      const int64_t num_chunks = num_outer_indices * chunks_per_split_dim;
      if (num_chunks > kMaxRngFillChunks) {
        break;
      }
      if (num_chunks < min_num_chunks || dim % chunks_per_split_dim != 0 ||
          ((num_elements / num_chunks) * bit_width) % kPhiloxBlockBits != 0) {
        continue;
      }
      RngFillChunking chunking{.split_dim = split_dim,
                               .chunks_per_split_dim = chunks_per_split_dim,
                               .num_chunks = num_chunks,
                               .chunk_dims = llvm::SmallVector<int64_t>(dims)};
      for (int64_t outer_dim = 0; outer_dim < split_dim; ++outer_dim) {
        chunking.chunk_dims[outer_dim] = 1;
      }
      chunking.chunk_dims[split_dim] = dim / chunks_per_split_dim;
      return chunking;
    }
    num_outer_indices *= dim;
    if (num_outer_indices > kMaxRngFillChunks) {
      break;
    }
  }
  return std::nullopt;
}

absl::StatusOr<mlir::MlirOp> BuildChunkedRngFillShlo(
    mlir::MlirOp rng_state, const llvm::ArrayRef<int64_t> dims,
    const mlir::ElementType type, const RngFillChunking& chunking,
    const RngFillChunkBuilder build_chunk) {
  mlir::MlirBuilder& builder = rng_state.getBuilder();
  int64_t chunk_num_elements = 1;
  for (const int64_t dim : chunking.chunk_dims) {
    chunk_num_elements *= dim;
  }
  TT_ASSIGN_OR_RETURN(const uint64_t chunk_steps,
                      ComputePhiloxStepCount(chunk_num_elements,
                                             TorchEquivalentBitwidth(type)));
  const mlir::RankedTensorType chunk_type =
      makeTensorType(builder.getContext(), chunking.chunk_dims, type);

  // Every element is overwritten by exactly one chunk.
  TT_ASSIGN_OR_RETURN(mlir::MlirOp init_out,
                      BroadcastIfNeeded(MakeScalarConstant(builder, 0.0, type),
                                        absl::MakeConstSpan(dims)));
  mlir::MlirOp init_index =
      MakeScalarConstant(builder, int32_t{0}, mlir::ElementType::I32);

  // The loop carries `(i, rng_state, out)`: the index of the next chunk, the
  // RNG state of the next chunk, and the output with the chunks before `i`.
  absl::Status body_status = absl::OkStatus();
  mlir::SmallVector<mlir::MlirOp> loop = stablehlo::While(
      builder, {init_index, rng_state, init_out},
      [&chunking](
          mlir::RegionBuilder& cond) {  // REF_CAPTURE_OK=called synchronously
        mlir::SmallVector<mlir::MlirOp> args =
            stablehlo::Arguments(cond, cond.getOp<stablehlo::WhileOp>());
        mlir::MlirOp num_chunks =
            MakeScalarConstant(cond, static_cast<int32_t>(chunking.num_chunks),
                               mlir::ElementType::I32);
        stablehlo::Return(
            cond, stablehlo::Compare(args[0], num_chunks,
                                     stablehlo::ComparisonDirection::LT));
      },
      [&](mlir::RegionBuilder& body) {  // REF_CAPTURE_OK=called synchronously
        mlir::SmallVector<mlir::MlirOp> args =
            stablehlo::Arguments(body, body.getOp<stablehlo::WhileOp>());
        mlir::MlirOp chunk_index = args[0];
        mlir::MlirOp chunk_state = args[1];
        mlir::MlirOp out = args[2];
        absl::StatusOr<mlir::MlirOp> chunk =
            BuildRngFillChunk(build_chunk, chunk_state, chunk_type);
        if (!chunk.ok()) {
          body_status = chunk.status();
          stablehlo::Return(body, args);
          return;
        }
        mlir::MlirOp next_out = stablehlo::DynamicUpdateSlice(
            out, *chunk,
            GetChunkStartIndices(body, chunk_index, dims, chunking));
        mlir::MlirOp next_state =
            BuildRngStepOffsetShlo(chunk_state, chunk_steps);
        mlir::MlirOp one =
            MakeScalarConstant(body, int32_t{1}, mlir::ElementType::I32);
        mlir::MlirOp next_index = stablehlo::Add(chunk_index, one);
        stablehlo::Return(body, {next_index, next_state, next_out});
      });
  TT_RETURN_IF_ERROR(body_status);
  return loop[2];
}

}  // namespace torch_tpu
