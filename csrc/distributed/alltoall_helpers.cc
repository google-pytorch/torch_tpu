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

#include "csrc/distributed/alltoall_helpers.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/log/absl_check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "c10/util/ArrayRef.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/fingerprint_utils.h"
#include "csrc/common/to_string.h"
#include "csrc/distributed/alltoall.h"
#include "torch/csrc/distributed/c10d/Store.hpp"
#include "torch/headeronly/core/ScalarType.h"

namespace torch_tpu {
namespace {

// Bit shift used to split and reconstruct a 64-bit shape fingerprint across two
// 32-bit wire slots in `UnevenMetadataPayloadLayout`.
constexpr int kUint32Bits = 32;

// Holds local tensor capacities, dtype, rank, and trailing-shape fingerprint.
// Each rank publishes this metadata to `c10d::Store` so peers check cross-rank
// agreement before running an uneven `all_to_all_single`.
struct LocalBufferMetadata {
  int32_t input_buffer_size = 0;
  int32_t output_buffer_size = 0;
  c10::ScalarType scalar_type = c10::ScalarType::Undefined;
  int32_t tensor_dim = 0;
  uint64_t trailing_shape_fingerprint = 0;
};

// Stores `int32_t` slot offsets and total size for the serialized metadata
// payload. `SerializeUnevenMetadataPayload` and `ValidateAndReducePeerPayload`
// share this layout so all ranks pack and read `c10d::Store` bytes at matching
// positions.
struct UnevenMetadataPayloadLayout {
  size_t recv_sizes;
  size_t send_sizes;
  size_t in_cap;
  size_t out_cap;
  size_t scalar_type;
  size_t tensor_dim;
  size_t trailing_shape_fp_lo;
  size_t trailing_shape_fp_hi;
  size_t total_ints;
};

// Holds per-peer remote write offsets and the group-wide split GCD from the
// `c10d::Store` exchange. `ComputeRaggedAllToAllOffsets` uses `output_offsets`
// for `ragged_all_to_all` destinations and `group_split_gcd` so every rank
// selects the same 1D tile factoring.
struct SynchronizedPeerMetadata {
  std::vector<int32_t> output_offsets;
  int64_t group_split_gcd = 0;
};

int64_t AccumulateSpanGcd(int64_t gcd_val,
                          const absl::Span<const int32_t> values) {
  // Fold every split size into `gcd_val` so all ranks compute the same
  // group-wide slice alignment.
  for (const int32_t v : values) {
    gcd_val = std::gcd(gcd_val, static_cast<int64_t>(v));
  }
  return gcd_val;
}

// Builds the packed `int32_t` wire layout for a group of `group_size` ranks.
// `recv_sizes` occupies `[0, group_size)` and `send_sizes` occupies
// `[group_size, 2 * group_size)`. The `2 * group_size` base skips both
// per-peer split arrays. Six fixed scalar fields then occupy consecutive slots
// `+ 0` (`in_cap`) through `+ 5` (`trailing_shape_fp_hi`). This layout produces
// `total_ints = 2 * group_size + 6`.
UnevenMetadataPayloadLayout MakeUnevenMetadataPayloadLayout(
    const size_t group_size) {
  const size_t scalar_base = 2 * group_size;
  return UnevenMetadataPayloadLayout{
      .recv_sizes = 0,
      .send_sizes = group_size,
      .in_cap = scalar_base,
      .out_cap = scalar_base + 1,
      .scalar_type = scalar_base + 2,
      .tensor_dim = scalar_base + 3,
      .trailing_shape_fp_lo = scalar_base + 4,
      .trailing_shape_fp_hi = scalar_base + 5,
      .total_ints = scalar_base + 6,
  };
}

std::vector<uint8_t> SerializeUnevenMetadataPayload(
    const UnevenMetadataPayloadLayout& layout,
    const absl::Span<const int32_t> send_sizes,
    const absl::Span<const int32_t> recv_sizes,
    const LocalBufferMetadata& buffer_info) {
  std::vector<int32_t> payload(layout.total_ints);
  absl::c_copy(recv_sizes, payload.begin() + layout.recv_sizes);
  absl::c_copy(send_sizes, payload.begin() + layout.send_sizes);
  payload[layout.in_cap] = buffer_info.input_buffer_size;
  payload[layout.out_cap] = buffer_info.output_buffer_size;
  payload[layout.scalar_type] = static_cast<int32_t>(buffer_info.scalar_type);
  payload[layout.tensor_dim] = buffer_info.tensor_dim;
  payload[layout.trailing_shape_fp_lo] = static_cast<int32_t>(
      static_cast<uint32_t>(buffer_info.trailing_shape_fingerprint));
  payload[layout.trailing_shape_fp_hi] =
      static_cast<int32_t>(static_cast<uint32_t>(
          buffer_info.trailing_shape_fingerprint >> kUint32Bits));

  std::vector<uint8_t> bytes(payload.size() * sizeof(int32_t));
  // NOLINTNEXTLINE - oss portability
  std::memcpy(bytes.data(), payload.data(), bytes.size());
  return bytes;
}

absl::Status ValidateAndReducePeerPayload(
    const size_t peer, const int my_rank, const size_t group_size,
    const UnevenMetadataPayloadLayout& layout,
    const absl::Span<const uint8_t> peer_val,
    const absl::Span<const int32_t> send_sizes,
    const absl::Span<const int32_t> recv_sizes,
    const LocalBufferMetadata& buffer_info, SynchronizedPeerMetadata& result) {
  // Every peer serializes its payload with `SerializeUnevenMetadataPayload`
  // using the same `layout.total_ints`.
  const size_t expected_payload_bytes = layout.total_ints * sizeof(int32_t);
  ABSL_CHECK_EQ(peer_val.size(), expected_payload_bytes)  // CRASH_OK
      << "Peer " << peer << " payload size mismatch. This is a TorchTPU bug.";
  std::vector<int32_t> peer_data_vec(layout.total_ints);
  // NOLINTNEXTLINE - oss portability
  std::memcpy(peer_data_vec.data(), peer_val.data(), expected_payload_bytes);
  const absl::Span<const int32_t> peer_data(peer_data_vec);

  // Verify symmetric buffer capacities across ranks to prevent RDMA address
  // divergence on TPU hardware.
  const int32_t peer_input_size = peer_data[layout.in_cap];
  TT_RET_CHECK(peer_input_size == buffer_info.input_buffer_size,
               error::kInvalidArgument)
      << "asymmetric input buffer sizes across ranks are not supported on "
         "TPU. "
      << "Rank " << my_rank << " has input buffer size "
      << buffer_info.input_buffer_size << ", but peer rank " << peer
      << " has input buffer size " << peer_input_size
      << ". All ranks must allocate symmetric input buffer capacities; use "
         "padding if necessary";

  const int32_t peer_output_size = peer_data[layout.out_cap];
  TT_RET_CHECK(peer_output_size == buffer_info.output_buffer_size,
               error::kInvalidArgument)
      << "asymmetric output buffer sizes across ranks are not supported on "
         "TPU. "
      << "Rank " << my_rank << " has output buffer size "
      << buffer_info.output_buffer_size << ", but peer rank " << peer
      << " has output buffer size " << peer_output_size
      << ". All ranks must allocate symmetric output buffer capacities; use "
         "padding if necessary";

  // Verify both directions of the pairwise contract so every rank fails fast
  // before dispatching mismatched RDMAs onto the TPU.
  const int32_t peer_expected_recv = peer_data[layout.recv_sizes + my_rank];
  TT_RET_CHECK(peer_expected_recv == send_sizes[peer], error::kInvalidArgument)
      << "send and recv slice size mismatch between rank " << my_rank
      << " and peer rank " << peer << ": rank " << my_rank << " sends "
      << send_sizes[peer] << " elements, but peer rank " << peer
      << " expects to receive " << peer_expected_recv;

  const int32_t peer_send_to_me = peer_data[layout.send_sizes + my_rank];
  TT_RET_CHECK(peer_send_to_me == recv_sizes[peer], error::kInvalidArgument)
      << "send and recv slice size mismatch between rank " << my_rank
      << " and peer rank " << peer << ": peer rank " << peer << " sends "
      << peer_send_to_me << " elements, but rank " << my_rank
      << " expects to receive " << recv_sizes[peer];

  // PyTorch only validates input vs. output dtype on the local rank, so check
  // cross-rank agreement before emitting an SPMD collective. Compare the raw
  // int32 value before narrowing to `c10::ScalarType` so corrupted store data
  // cannot pass an out-of-range enum value to `ToString`.
  const int32_t peer_scalar_type_raw = peer_data[layout.scalar_type];
  if (peer_scalar_type_raw != static_cast<int32_t>(buffer_info.scalar_type)) {
    const std::string peer_dtype_str =
        (peer_scalar_type_raw >= 0 &&
         peer_scalar_type_raw <
             static_cast<int32_t>(c10::ScalarType::NumOptions))
            ? std::string(
                  ToString(static_cast<c10::ScalarType>(peer_scalar_type_raw)))
            : absl::StrCat("unknown(", peer_scalar_type_raw, ")");
    TT_RET_CHECK(false, error::kInvalidArgument)
        << "expected matching element dtype across ranks, got "
        << ToString(buffer_info.scalar_type) << " on rank " << my_rank
        << " and " << peer_dtype_str << " on peer rank " << peer;
  }

  // All ranks must agree on tensor rank and trailing dimensions so every
  // replica chooses the same 1D factoring decision and SPMD HLO rank.
  const int32_t peer_tensor_dim = peer_data[layout.tensor_dim];
  const uint64_t peer_trailing_fp =
      (static_cast<uint64_t>(
           static_cast<uint32_t>(peer_data[layout.trailing_shape_fp_hi]))
       << kUint32Bits) |
      static_cast<uint64_t>(
          static_cast<uint32_t>(peer_data[layout.trailing_shape_fp_lo]));
  TT_RET_CHECK(peer_tensor_dim == buffer_info.tensor_dim,
               error::kInvalidArgument)
      << "expected matching tensor dimensionality across ranks, got "
      << buffer_info.tensor_dim << "D on rank " << my_rank << " and "
      << peer_tensor_dim << "D on peer rank " << peer;
  TT_RET_CHECK(peer_trailing_fp == buffer_info.trailing_shape_fingerprint,
               error::kInvalidArgument)
      << "expected matching trailing dimensions across ranks, got mismatched "
         "trailing dimensions for "
      << buffer_info.tensor_dim << "D tensors on rank " << my_rank
      << " and peer rank " << peer;

  // `ragged_all_to_all` writes rank `my_rank`'s slice into `peer`'s output
  // buffer directly after slices received from ranks `0..my_rank - 1`.
  const absl::Span<const int32_t> peer_recv_sizes =
      peer_data.subspan(layout.recv_sizes, group_size);
  const absl::Span<const int32_t> peer_send_sizes =
      peer_data.subspan(layout.send_sizes, group_size);
  result.output_offsets[peer] =
      absl::c_accumulate(peer_recv_sizes.subspan(0, my_rank), int32_t{0});

  // Fold every peer's buffer sizes and splits into `group_split_gcd` so every
  // rank computes the exact same alignment across all offsets and slice sizes.
  result.group_split_gcd =
      std::gcd(result.group_split_gcd, static_cast<int64_t>(peer_input_size));
  result.group_split_gcd =
      std::gcd(result.group_split_gcd, static_cast<int64_t>(peer_output_size));
  result.group_split_gcd =
      AccumulateSpanGcd(result.group_split_gcd, peer_recv_sizes);
  result.group_split_gcd =
      AccumulateSpanGcd(result.group_split_gcd, peer_send_sizes);
  return absl::OkStatus();
}

// Synchronizes peer metadata over `store`, validates cross-rank invariants,
// derives remote `output_offsets`, and computes `group_split_gcd`.
absl::StatusOr<SynchronizedPeerMetadata> SynchronizeRaggedAllToAllMetadata(
    c10d::Store* const store, const int my_rank, const uint64_t seq,
    const absl::Span<const int32_t> send_sizes,
    const absl::Span<const int32_t> recv_sizes,
    const LocalBufferMetadata& buffer_info, const int64_t local_split_gcd) {
  const size_t group_size = send_sizes.size();
  SynchronizedPeerMetadata result{
      .output_offsets = std::vector<int32_t>(group_size, 0),
      .group_split_gcd = local_split_gcd,
  };
  if (group_size <= 1) {
    return result;
  }
  // `ProcessGroupTpu` requires a non-null `store_` when `group_size > 1`.
  ABSL_CHECK_NE(store, nullptr)  // CRASH_OK
      << "Expected non-null c10d::Store for multi-rank uneven all-to-all. "
         "This is a TorchTPU bug.";

  // Both callers of `AllToAllBaseUnevenSplits` validate split sums against
  // dim 0 before calling `ComputeRaggedAllToAllOffsets`.
  const int64_t total_send_size = absl::c_accumulate(send_sizes, int64_t{0});
  ABSL_CHECK_LE(total_send_size, buffer_info.input_buffer_size)  // CRASH_OK
      << "Expected sum of send_sizes to be <= input buffer size. "
         "This is a TorchTPU bug.";
  const int64_t total_recv_size = absl::c_accumulate(recv_sizes, int64_t{0});
  ABSL_CHECK_LE(total_recv_size, buffer_info.output_buffer_size)  // CRASH_OK
      << "Expected sum of recv_sizes to be <= output buffer size. "
         "This is a TorchTPU bug.";

  const UnevenMetadataPayloadLayout layout =
      MakeUnevenMetadataPayloadLayout(group_size);
  const std::vector<uint8_t> my_bytes = SerializeUnevenMetadataPayload(
      layout, send_sizes, recv_sizes, buffer_info);

  const std::string key_prefix = absl::StrCat("alltoall_offsets:", seq, ":");
  const std::string my_key = absl::StrCat(key_prefix, my_rank);
  // Publish this rank's metadata before `multiGet` so peer fetches cannot
  // deadlock waiting on an unwritten key.
  store->set(my_key, my_bytes);

  std::vector<std::string> peer_keys;
  peer_keys.reserve(group_size);
  for (size_t peer = 0; peer < group_size; ++peer) {
    peer_keys.push_back(absl::StrCat(key_prefix, peer));
  }
  const std::vector<std::vector<uint8_t>> peer_values =
      store->multiGet(peer_keys);
  ABSL_CHECK_EQ(peer_values.size(), group_size)  // CRASH_OK
      << "Expected " << group_size << " peer values. This is a TorchTPU bug.";

  // Reduce across every peer (including `my_rank`) so all ranks validate the
  // same pairwise contracts and compute the same `group_split_gcd`.
  for (size_t peer = 0; peer < group_size; ++peer) {
    TT_RETURN_IF_ERROR(ValidateAndReducePeerPayload(
        peer, my_rank, group_size, layout, peer_values[peer], send_sizes,
        recv_sizes, buffer_info, result));
  }
  return result;
}

absl::StatusOr<int32_t> ValidateDimToInt32(const int64_t value,
                                           const std::string_view label) {
  // `ragged_all_to_all` metadata uses 32-bit offsets and counts, so reject
  // sizes that would silently wrap before narrowing.
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Allocating >INT32_MAX elements per
                 // rank exceeds test TPU HBM.
      value >= 0 && value <= std::numeric_limits<int32_t>::max(),
      error::kInvalidArgument)
      << "expected " << label << " to be in [0, "
      << std::numeric_limits<int32_t>::max() << "], got " << value;
  return static_cast<int32_t>(value);
}

}  // namespace

absl::StatusOr<std::vector<int32_t>> BuildAllToAllSplitSizes(
    const c10::IntArrayRef split_sizes, const int64_t total_dim0,
    const size_t group_size) {
  ABSL_CHECK_GT(group_size, 0u)  // CRASH_OK
      << "Expected group_size > 0. This is a TorchTPU bug.";
  ABSL_CHECK(  // CRASH_OK
      split_sizes.empty() || split_sizes.size() == group_size)
      << "Expected split_sizes to be empty or match group_size. "
         "This is a TorchTPU bug.";
  // PyTorch allows omitting one split vector while the other is uneven, so
  // expand empty split lists into explicit uniform counts for validation.
  if (split_sizes.empty()) {
    ABSL_CHECK_GE(total_dim0, 0)  // CRASH_OK
        << "Expected non-negative total_dim0. This is a TorchTPU bug.";
    ABSL_CHECK_EQ(  // CRASH_OK
        total_dim0 % static_cast<int64_t>(group_size), 0)
        << "Expected total_dim0 to be divisible by group_size for uniform "
           "splits. This is a TorchTPU bug.";
    TT_ASSIGN_OR_RETURN(
        const int32_t chunk,
        ValidateDimToInt32(total_dim0 / static_cast<int64_t>(group_size),
                           "uniform split size"));
    return std::vector<int32_t>(group_size, chunk);
  }
  std::vector<int32_t> result(group_size, 0);
  for (size_t i = 0; i < group_size; ++i) {
    TT_ASSIGN_OR_RETURN(result[i],
                        ValidateDimToInt32(split_sizes[i], "split size"));
  }
  return result;
}

absl::StatusOr<RaggedAllToAllOffsets> ComputeRaggedAllToAllOffsets(
    c10d::Store* absl_nullable const store, const int rank, const uint64_t seq,
    const absl::Span<const int32_t> send_sizes,
    const absl::Span<const int32_t> recv_sizes,
    const c10::IntArrayRef input_sizes, const c10::IntArrayRef output_sizes,
    const c10::ScalarType scalar_type) {
  ABSL_CHECK(!input_sizes.empty() && !output_sizes.empty())  // CRASH_OK
      << "Expected non-scalar input and output tensors. "
         "This is a TorchTPU bug.";
  ABSL_CHECK(input_sizes.slice(1) == output_sizes.slice(1))  // CRASH_OK
      << "Expected matching trailing dimensions between input and output "
         "tensors. This is a TorchTPU bug.";
  ABSL_CHECK_EQ(send_sizes.size(), recv_sizes.size())  // CRASH_OK
      << "Expected send_sizes and recv_sizes to have equal length. "
         "This is a TorchTPU bug.";
  const size_t group_size = send_sizes.size();
  ABSL_CHECK(rank >= 0 && static_cast<size_t>(rank) < group_size)  // CRASH_OK
      << "Expected rank in [0, group_size). This is a TorchTPU bug.";
  TT_ASSIGN_OR_RETURN(const int32_t input_buffer_size,
                      ValidateDimToInt32(input_sizes[0], "input dim 0"));
  TT_ASSIGN_OR_RETURN(const int32_t output_buffer_size,
                      ValidateDimToInt32(output_sizes[0], "output dim 0"));

  RaggedAllToAllOffsets offsets{
      .input_offsets = std::vector<int32_t>(group_size, 0),
      .send_sizes = std::vector<int32_t>(send_sizes.begin(), send_sizes.end()),
      .recv_sizes = std::vector<int32_t>(recv_sizes.begin(), recv_sizes.end()),
  };
  int64_t in_offset = 0;
  for (size_t i = 0; i < group_size; ++i) {
    ABSL_CHECK_GE(send_sizes[i], 0)  // CRASH_OK
        << "Expected non-negative send_sizes. This is a TorchTPU bug.";
    offsets.input_offsets[i] = static_cast<int32_t>(in_offset);
    in_offset += send_sizes[i];
    ABSL_CHECK_LE(in_offset, input_buffer_size)  // CRASH_OK
        << "Expected sum of send_sizes to be <= input buffer size. "
           "This is a TorchTPU bug.";
  }

  int64_t local_split_gcd = std::gcd(static_cast<int64_t>(input_buffer_size),
                                     static_cast<int64_t>(output_buffer_size));
  local_split_gcd = AccumulateSpanGcd(local_split_gcd, send_sizes);
  local_split_gcd = AccumulateSpanGcd(local_split_gcd, recv_sizes);

  const c10::IntArrayRef trailing_dims = input_sizes.slice(1);
  const LocalBufferMetadata buffer_info{
      .input_buffer_size = input_buffer_size,
      .output_buffer_size = output_buffer_size,
      .scalar_type = scalar_type,
      .tensor_dim = static_cast<int32_t>(input_sizes.size()),
      .trailing_shape_fingerprint = Fingerprint(absl::Span<const int64_t>(
          trailing_dims.data(), trailing_dims.size())),
  };

  TT_ASSIGN_OR_RETURN(SynchronizedPeerMetadata synchronized,
                      SynchronizeRaggedAllToAllMetadata(
                          store, rank, seq, send_sizes, recv_sizes, buffer_info,
                          local_split_gcd));
  offsets.output_offsets = std::move(synchronized.output_offsets);
  offsets.group_split_gcd = synchronized.group_split_gcd;
  return offsets;
}

}  // namespace torch_tpu
