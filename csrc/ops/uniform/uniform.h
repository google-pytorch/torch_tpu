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

#ifndef TORCH_TPU_CSRC_OPS_UNIFORM_UNIFORM_H_
#define TORCH_TPU_CSRC_OPS_UNIFORM_UNIFORM_H_

#include <cstdint>
#include <optional>

#include "absl/functional/function_ref.h"
#include "absl/status/statusor.h"
#include "csrc/ops/op_builder_utils.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/BuiltinTypes.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"

namespace torch_tpu {

// Uses the philox algorithm and `rng_input_state` to generate random u64s and
// convert them to uniformly distributed random number in [to, from) of the
// desired type and shape.
absl::StatusOr<MlirOpResults<1>> BuildUniformShlo(mlir::MlirOp rng_input_state,
                                                  double from, double to,
                                                  llvm::ArrayRef<int64_t> sizes,
                                                  mlir::ElementType mlir_type);

absl::StatusOr<MlirOpResults<1>> BuildUniformShlo(
    mlir::MlirOp rng_input_state, double from, double to,
    mlir::RankedTensorType output_tensor_type,
    std::optional<mlir::MlirOp> shape_reference = std::nullopt);

// Random fills whose random bits take more bytes than this are generated in
// chunks of at most this many bytes of random bits by BuildChunkedRngFillShlo.
inline constexpr int64_t kMaxRngFillChunkBytes = int64_t{64} << 20;

// How BuildChunkedRngFillShlo splits a random fill into equal chunks.
struct RngFillChunking {
  // The dimension that is split. Chunks span one index of each dimension
  // before it and all of each dimension after it.
  int64_t split_dim = 0;
  // The number of chunks along `split_dim`.
  int64_t chunks_per_split_dim = 1;
  // The total number of chunks.
  int64_t num_chunks = 1;
  // The shape of each chunk.
  llvm::SmallVector<int64_t> chunk_dims;
};

// Returns how to split a random fill of shape `dims` and element type `type`
// into the fewest equal chunks with at most kMaxRngFillChunkBytes of random
// bits each (and a whole number of 128-bit Philox steps per chunk), or
// std::nullopt if it should be generated at once: when its random bits take at
// most kMaxRngFillChunkBytes, `dims` is rank 0 or not static, no such split
// exists, or TORCH_TPU_INTERNAL_DISABLE_CHUNKED_RNG_FILL is set.
[[nodiscard]] std::optional<RngFillChunking> GetRngFillChunking(
    llvm::ArrayRef<int64_t> dims, mlir::ElementType type);

// Builds one chunk of random values of shape `chunk_dims` from `rng_state`.
using RngFillChunkBuilder = absl::FunctionRef<absl::StatusOr<mlir::MlirOp>(
    mlir::MlirOp rng_state, llvm::ArrayRef<int64_t> chunk_dims)>;

// Builds a random tensor of shape `dims` and element type `type` chunk by chunk
// in a stablehlo.while loop, so that only one chunk of random bits is alive at
// a time. This bounds the program stack, which TPU runtimes keep reserved at
// its high-water mark, instead of needing a temporary buffer as large as the
// output.
//
// Chunk `i` is built by `build_chunk` from `rng_state` with its offset advanced
// by `i` times the Philox steps of a chunk, i.e. from the same RNG state as the
// `i`-th of `chunking.num_chunks` consecutive fills of shape
// `chunking.chunk_dims`. `build_chunk` is called once, in the loop body, and
// must create its ops with the builder of the `rng_state` it is given.
absl::StatusOr<mlir::MlirOp> BuildChunkedRngFillShlo(
    mlir::MlirOp rng_state, llvm::ArrayRef<int64_t> dims,
    mlir::ElementType type, const RngFillChunking& chunking,
    RngFillChunkBuilder build_chunk);

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_OPS_UNIFORM_UNIFORM_H_
