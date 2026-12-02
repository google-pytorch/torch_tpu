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

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "ATen/core/Dict.h"
#include "ATen/core/List.h"
#include "ATen/core/TensorBody.h"
#include "ATen/core/ivalue.h"
#include "ATen/ops/empty.h"
#include "ATen/ops/full.h"
#include "ATen/ops/zeros.h"
#include "Eigen/Core"
#include "absl/container/flat_hash_map.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "c10/core/ScalarType.h"
#include "csrc/common/api_error_utils.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/status_builder.h"
#include "csrc/ops/python_context.h"
#include "torch/library.h"

// JAX input preprocessing library
// Note: Despite the jax_* prefix in paths and namespaces, the core C++
// preprocessing library is independent of JAX and framework-agnostic.
#include "jax_tpu_embedding/sparsecore/lib/core/abstract_input_batch.h"
#include "jax_tpu_embedding/sparsecore/lib/core/input_preprocessing.h"
#include "jax_tpu_embedding/sparsecore/lib/core/input_preprocessing_util.h"
#include "jax_tpu_embedding/sparsecore/lib/core/ragged_tensor_input_batch.h"

namespace torch_tpu {
namespace {

namespace sc_preprocessing = jax_sc_embedding;

template <typename ValueT, typename OffsetT>
std::unique_ptr<sc_preprocessing::AbstractInputBatch> MakeRaggedInputBatch(
    const at::Tensor& contiguous_indices, const at::Tensor& contiguous_offsets,
    const std::string& table_name) {
  absl::Span<const ValueT> val_span(contiguous_indices.data_ptr<ValueT>(),
                                    contiguous_indices.numel());
  absl::Span<const OffsetT> off_span(contiguous_offsets.data_ptr<OffsetT>(),
                                     contiguous_offsets.numel());
  return std::make_unique<sc_preprocessing::RaggedTensorInputBatch<
      absl::Span<const ValueT>, absl::Span<const OffsetT>>>(val_span, off_span,
                                                            table_name);
}

std::unique_ptr<sc_preprocessing::AbstractInputBatch> CreateInputBatch(
    const at::Tensor& contiguous_indices, const at::Tensor& contiguous_offsets,
    const std::string& table_name) {
  if (contiguous_indices.dtype() == at::kLong) {
    if (contiguous_offsets.dtype() == at::kLong) {
      return MakeRaggedInputBatch<int64_t, int64_t>(
          contiguous_indices, contiguous_offsets, table_name);
    }
    return MakeRaggedInputBatch<int64_t, int32_t>(
        contiguous_indices, contiguous_offsets, table_name);
  }
  if (contiguous_offsets.dtype() == at::kLong) {
    return MakeRaggedInputBatch<int32_t, int64_t>(
        contiguous_indices, contiguous_offsets, table_name);
  }
  return MakeRaggedInputBatch<int32_t, int32_t>(contiguous_indices,
                                                contiguous_offsets, table_name);
}

// Infers the maximum column ID per SparseCore shard to pass to
// jax_tpu_embedding as `max_col_id` when int64 embedding IDs exceed int32.
//
// Returns:
//   - `std::nullopt` if no override is needed: `contiguous_indices` isn't
//     int64, is empty, `global_device_count * num_sc_per_device` <= 0, or all
//     IDs are < INT32_MAX (jax_tpu_embedding then infers the vocabulary
//     itself).
//   - The maximum column ID, `max_id / (global_device_count *
//     num_sc_per_device)`, if the largest ID is >= INT32_MAX but the resulting
//     per-SparseCore shard vocabulary size (`max_col_id + 1`) fits in int32.
//   - A `kInvalidArgument` error if the per-SparseCore shard vocabulary size
//     doesn't fit in int32.
absl::StatusOr<std::optional<int64_t>> InferMaxColId(
    const at::Tensor& contiguous_indices, int64_t global_device_count,
    int64_t num_sc_per_device, std::string_view table_name) {
  const int64_t num_scs = global_device_count * num_sc_per_device;
  if (contiguous_indices.dtype() != at::kLong ||
      contiguous_indices.numel() == 0 || num_scs <= 0) {
    return std::nullopt;
  }
  absl::Span<const int64_t> vals(contiguous_indices.data_ptr<int64_t>(),
                                 contiguous_indices.numel());
  const int64_t max_id = *std::max_element(vals.begin(), vals.end());
  constexpr int64_t kInt32Max = std::numeric_limits<int32_t>::max();
  if (max_id < kInt32Max) {
    return std::nullopt;
  }
  const int64_t max_col_id = max_id / num_scs;
  // Each SparseCore shard holds column IDs [0, max_col_id], which must fit in
  // int32. Check this here rather than leaving it to jax_tpu_embedding, so that
  // the error describes the user's input.
  TT_RET_CHECK(max_col_id < kInt32Max, error::kInvalidArgument)
      << "expected the per-SparseCore shard vocabulary size of table '"
      << table_name << "' to fit in int32 (<= " << kInt32Max << "), got "
      << static_cast<uint64_t>(max_col_id) + 1;
  return max_col_id;
}

}  // namespace

// TT_KERNEL is not required because this is a wrapper on the input
// preprocessing from jax_tpu_embedding (which is framework-independent).
TORCH_LIBRARY_FRAGMENT(tpu, m) {
  // Preprocesses sparse dense matmul inputs for TPU embedding execution per
  // table and single feature. Returns a Dict<std::string, Tensor> containing
  // CSR buffers and stats:
  //   * "row_pointers": 1D int32 Tensor of size (local_device_count *
  //     row_pointers_size_per_device). Row offsets per SparseCore partition.
  //   * "embedding_ids": 1D int32 Tensor of size (local_device_count *
  //     buffer_size). Flattened embedding IDs for lookup.
  //   * "sample_ids": 1D int32 Tensor of size (local_device_count *
  //     buffer_size). Sample/row index for each embedding ID.
  //   * "gains": 1D float32 Tensor of size (local_device_count *
  //     buffer_size). Scalar gain/weight for each embedding ID.
  //   * "max_ids_per_partition": 1D int32 Tensor (num_sc)
  //     Max count of embedding IDs routed to each SparseCore partition.
  //   * "max_unique_ids_per_partition": 1D int32 Tensor (num_sc)
  //     Max count of unique embedding IDs assigned to each SparseCore
  //     partition.
  //   * "required_buffer_sizes": 1D int32 Tensor (num_sc)
  //     Minimum buffer size required for each SparseCore partition to avoid
  //     overflow.
  //   * "dropped_id_count": 1D int32 Tensor (size 1)
  //     Total count of dropped IDs for the table when buffer capacity is
  //     exceeded.
  auto func =
      [](const at::Tensor& input_indices, const at::Tensor& input_offsets,
         int64_t max_ids_per_partition, int64_t max_unique_ids_per_partition,
         int64_t suggested_coo_buffer_size, int64_t batch_size,
         std::string_view combiner, int64_t local_device_count,
         int64_t global_device_count, int64_t num_sc_per_device,
         int64_t sc_simd_width, int64_t hbm_word_size_in_4b,
         bool allow_id_dropping, std::string_view table_name,
         bool enable_minibatching) -> c10::Dict<std::string, at::Tensor> {
    return RunWithApiErrorHandling(
        "preprocess_sparse_dense_matmul_input",
        [&input_indices, &input_offsets, max_ids_per_partition,
         max_unique_ids_per_partition, suggested_coo_buffer_size, batch_size,
         combiner, local_device_count, global_device_count, num_sc_per_device,
         sc_simd_width, hbm_word_size_in_4b, allow_id_dropping, table_name,
         enable_minibatching]() -> c10::Dict<std::string, at::Tensor> {
          TT_CHECK_THROW(input_indices.dtype() == at::kInt ||
                             input_indices.dtype() == at::kLong,
                         error::kInvalidArgument)
              << "indices must be int32 or int64";
          TT_CHECK_THROW(input_offsets.dtype() == at::kInt ||
                             input_offsets.dtype() == at::kLong,
                         error::kInvalidArgument)
              << "offsets must be int32 or int64";

          std::string table_name_str(table_name);
          auto contiguous_indices = input_indices.contiguous();
          auto contiguous_offsets = input_offsets.contiguous();

          std::vector<std::unique_ptr<sc_preprocessing::AbstractInputBatch>>
              input_batches;
          input_batches.push_back(CreateInputBatch(
              contiguous_indices, contiguous_offsets, table_name_str));
          TT_ASSIGN_OR_THROW(
              const std::optional<int64_t> max_col_id,
              InferMaxColId(contiguous_indices, global_device_count,
                            num_sc_per_device, table_name_str));

          sc_preprocessing::OutputCsrArrays sc_output_buffers;

          sc_preprocessing::PreprocessSparseDenseMatmulInputOptions sc_options{
              .local_device_count = static_cast<int>(local_device_count),
              .global_device_count = static_cast<int>(global_device_count),
              .num_sc_per_device = static_cast<int>(num_sc_per_device),
              .sc_simd_width = static_cast<int>(sc_simd_width),
              .hbm_word_size_in_4b = static_cast<int>(hbm_word_size_in_4b),
              .sharding_strategy = sc_preprocessing::ShardingStrategy::kMod,
              .allow_id_dropping = allow_id_dropping,
              .minibatching_mode =
                  enable_minibatching
                      ? sc_preprocessing::MinibatchingMode::kDevice
                      : sc_preprocessing::MinibatchingMode::kDisabled,
          };
          const int row_pointers_size_per_device =
              sc_options.GetRowPointersSizePerDevice();

          int32_t required_buffer_size =
              static_cast<int32_t>(suggested_coo_buffer_size);
          if (required_buffer_size <= 0) {
            required_buffer_size = 128;  // Default fallback
          }

          int total_row_pointers_size =
              local_device_count * row_pointers_size_per_device;
          int total_coo_buffer_size = local_device_count * required_buffer_size;

          at::Tensor row_pointers =
              at::zeros({total_row_pointers_size}, at::kInt);
          at::Tensor embedding_ids =
              at::empty({total_coo_buffer_size}, at::kInt);
          at::Tensor sample_ids = at::empty({total_coo_buffer_size}, at::kInt);
          at::Tensor gains = at::empty({total_coo_buffer_size}, at::kFloat);

          // Wrap PyTorch data tensors DIRECTLY
          Eigen::Map<sc_preprocessing::MatrixXi> row_pointers_map(
              row_pointers.data_ptr<int32_t>(), local_device_count,
              row_pointers_size_per_device);
          Eigen::Map<sc_preprocessing::MatrixXi> embedding_ids_map(
              embedding_ids.data_ptr<int32_t>(), local_device_count,
              required_buffer_size);
          Eigen::Map<sc_preprocessing::MatrixXi> sample_ids_map(
              sample_ids.data_ptr<int32_t>(), local_device_count,
              required_buffer_size);
          Eigen::Map<sc_preprocessing::MatrixXf> gains_map(
              gains.data_ptr<float>(), local_device_count,
              required_buffer_size);

          sc_output_buffers.lhs_row_pointers.emplace(table_name_str,
                                                     row_pointers_map);
          sc_output_buffers.lhs_embedding_ids.emplace(table_name_str,
                                                      embedding_ids_map);
          sc_output_buffers.lhs_sample_ids.emplace(table_name_str,
                                                   sample_ids_map);
          sc_output_buffers.lhs_gains.emplace(table_name_str, gains_map);

          const auto preprocess_result = WrapJaxError(
              sc_preprocessing::PreprocessSparseDenseMatmulInput(
                  absl::MakeSpan(input_batches),
                  {{table_name_str,
                    {sc_preprocessing::FeatureMetadataInStack(
                        absl::StrCat(table_name_str, "_feature_0"),
                        /*feature_index=*/0,
                        static_cast<int>(max_ids_per_partition),
                        static_cast<int>(max_unique_ids_per_partition),
                        /*row_offset=*/0,
                        /*col_offset=*/0,
                        /*col_shift=*/0, batch_size,
                        suggested_coo_buffer_size > 0
                            ? std::make_optional(
                                  static_cast<int>(suggested_coo_buffer_size))
                            : std::nullopt,
                        sc_preprocessing::GetRowCombiner(combiner),
                        max_col_id)}}},
                  sc_options, &sc_output_buffers),
              "failed to preprocess sparse-dense matmul inputs");
          if (!preprocess_result.ok()) {
            TT_THROW_TT_ERROR_(
                internal::SetRootOpNamePayload(preprocess_result.status(),
                                               GetRootOpName(std::nullopt)),
                TT_SOURCE_LOCATION);
          }

          c10::Dict<std::string, at::Tensor> outputs;
          outputs.insert("row_pointers", row_pointers);
          outputs.insert("embedding_ids", embedding_ids);
          outputs.insert("sample_ids", sample_ids);
          outputs.insert("gains", gains);

          const auto& stats = preprocess_result->stats;
          auto insert_vector_stat = [&]  // REF_CAPTURE_OK=called locally
              (std::string_view key, const auto& map) {
                if (auto it = map.find(table_name_str); it != map.end()) {
                  const auto& vec = it->second;
                  at::Tensor tensor =
                      at::empty({static_cast<int64_t>(vec.size())}, at::kInt);
                  std::memcpy(tensor.data_ptr<int32_t>(), vec.data(),
                              vec.size() * sizeof(int32_t));
                  outputs.insert(key, tensor);
                }
              };

          insert_vector_stat("max_ids_per_partition",
                             stats.max_ids_per_partition);
          insert_vector_stat("max_unique_ids_per_partition",
                             stats.max_unique_ids_per_partition);
          insert_vector_stat("required_buffer_sizes",
                             stats.required_buffer_sizes);

          if (auto it = stats.dropped_id_count.find(table_name_str);
              it != stats.dropped_id_count.end()) {
            outputs.insert("dropped_id_count",
                           at::full({1}, it->second, at::kInt));
          }

          return outputs;
        });
  };

  // Registers preprocess_sparse_dense_matmul_input op.
  // Args:
  //   input_indices: Tensor - Feature indices tensor for the table.
  //   input_offsets: Tensor - Feature offsets tensor for the table.
  //   max_ids_per_partition: int - Maximum IDs per SparseCore partition.
  //   max_unique_ids_per_partition: int - Maximum unique IDs per SparseCore
  //     partition.
  //   suggested_coo_buffer_size: int - Suggested COO buffer size per device.
  //   batch_size: int - Batch size per device.
  //   combiner: str - Row combiner ("sum", "mean", etc.).
  //   local_device_count: int - Number of local TPU devices.
  //   global_device_count: int - Total TPU device count across hosts.
  //   num_sc_per_device: int - Number of SparseCore units per TPU device.
  //   sc_simd_width: int - SIMD width of each SparseCore tile.
  //   hbm_word_size_in_4b: int - HBM word size in 4-byte words.
  //   allow_id_dropping: bool - Whether to allow dropping excess IDs.
  //   table_name: str - Table name for logging and identification.
  // Returns:
  //   Dict[str, Tensor] containing CSR buffers ("row_pointers",
  //   "embedding_ids", "sample_ids", "gains") and stats
  //   ("max_ids_per_partition", "max_unique_ids_per_partition",
  //   "required_buffer_sizes", "dropped_id_count").
  m.def(
      "preprocess_sparse_dense_matmul_input("
      "    Tensor input_indices, "
      "    Tensor input_offsets, "
      "    int max_ids_per_partition, "
      "    int max_unique_ids_per_partition, "
      "    int suggested_coo_buffer_size, "
      "    int batch_size, "
      "    str combiner, "
      "    int local_device_count, "
      "    int global_device_count, "
      "    int num_sc_per_device, "
      "    int sc_simd_width, "
      "    int hbm_word_size_in_4b, "
      "    bool allow_id_dropping, "
      "    str table_name, "
      "    bool enable_minibatching=False"
      ") -> Dict(str, Tensor)",
      func);
}

}  // namespace torch_tpu
