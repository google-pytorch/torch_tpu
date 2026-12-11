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

#include "csrc/ops/copy_from/cpu_to_tpu.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "ATen/core/ATen_fwd.h"
#include "ATen/core/TensorBody.h"
#include "absl/cleanup/cleanup.h"
#include "absl/log/absl_log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "c10/core/ScalarType.h"
#include "csrc/common/context_manager.h"
#include "csrc/common/context_states.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/layout_utils.h"
#include "csrc/common/shape.h"
#include "csrc/common/to_string.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/events_queue.h"
#include "csrc/eager/host_allocator.h"
#include "csrc/eager/materialize.h"
#include "csrc/eager/structured_log_buffer.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "csrc/ops/copy_from/copy_common.h"
#include "csrc/ops/copy_from/tpu_to_tpu.h"
#include "csrc/pjrt/pjrt_transfer.h"
#include "csrc/pjrt/pjrt_utils.h"
#include "torch/headeronly/core/ScalarType.h"
#include "xla/layout.h"

namespace torch_tpu {
namespace {

// Returns `tensor`'s layout on the TPU if it isn't the default for its shape,
// e.g. the SparseCore layout of an embedding table.
std::optional<xla::Layout> GetNonDefaultLayout(const at::Tensor& tensor) {
  const absl::StatusOr<std::optional<DeviceBufferRef>> existing_buffer =
      PeekBufferWithoutCreatingView(tensor);
  if (!existing_buffer.ok() || !existing_buffer->has_value()) {
    return std::nullopt;
  }
  const DeviceBufferRef& buffer = **existing_buffer;
  // Buffers in pinned host memory have host layouts.
  if (buffer.is_pinned_host() || !buffer.shape().layout().has_value() ||
      IsDefaultDeviceLayout(*buffer.shape().layout(), buffer.element_type(),
                            buffer.dimensions())) {
    return std::nullopt;
  }
  const absl::StatusOr<xla::Layout> default_layout =
      GetDefaultDeviceLayout(buffer.element_type(), buffer.dimensions());
  if (!default_layout.ok()) return std::nullopt;
  // The buffer's layout records the dtype's width as its element size. Like
  // LayoutContext, use the default element size instead.
  xla::Layout layout = ToXlaLayout(*buffer.shape().layout());
  layout.set_element_size_in_bits(default_layout->element_size_in_bits());
  return layout;
}

// Returns whether to convert `src` to `dest`'s dtype on the host, so that the
// copy keeps `dest`'s layout. Otherwise, a TPU-to-TPU copy converts it, which
// gives `dest` a buffer in the default layout.
bool ShouldConvertOnHostToKeepLayout(const at::Tensor& src,
                                     const at::Tensor& dest) {
  // FP4 can't be converted on the host.
  return src.sizes() == dest.sizes() &&
         src.scalar_type() != dest.scalar_type() &&
         src.scalar_type() != at::kFloat4_e2m1fn_x2 &&
         dest.scalar_type() != at::kFloat4_e2m1fn_x2 &&
         !GetContextState<LayoutContextState>().has_value() &&
         GetNonDefaultLayout(dest).has_value();
}

// Validates the layout of the active LayoutContext against the dimensions of
// the tensor being copied, so that an invalid TpuLayout is reported in
// PyTorch terms instead of failing inside the host-to-device transfer.
absl::Status ValidateLayoutContext(const xla::Layout& layout,
                                   absl::Span<const int64_t> dimensions) {
  const int64_t rank = dimensions.size();
  const absl::Span<const int64_t> minor_to_major = layout.minor_to_major();
  bool is_permutation = static_cast<int64_t>(minor_to_major.size()) == rank;
  std::vector<bool> seen(rank, false);
  for (const int64_t dim : minor_to_major) {
    if (!is_permutation) break;
    is_permutation = dim >= 0 && dim < rank && !seen[dim];
    if (is_permutation) seen[dim] = true;
  }
  TT_RET_CHECK(is_permutation, error::kInvalidArgument)
      << "expected minor_to_major of the TpuLayout to be a permutation of "
         "the dimensions of the "
      << rank << "D tensor, got " << ToString(minor_to_major);
  // Each tile level splits its tiled dimensions into (outer, inner), expanding
  // the tiled rank; 0D scalars are left-padded to rank 1 for tiling in XLA.
  int64_t tiled_rank = std::max<int64_t>(rank, 1);
  for (const xla::Tile& tile : layout.tiles()) {
    const absl::Span<const int64_t> tile_dims = tile.dimensions();
    const int64_t tile_rank = static_cast<int64_t>(tile_dims.size());
    TT_RET_CHECK(tile_rank >= 1 && tile_rank <= tiled_rank,
                 error::kInvalidArgument)
        << "expected tile of the TpuLayout to have "
        << (tiled_rank == 1
                ? "1 dimension"
                : absl::StrCat("between 1 and ", tiled_rank, " dimensions"))
        << ", got tile " << ToString(tile_dims);
    for (const int64_t tile_dim : tile_dims) {
      TT_RET_CHECK(tile_dim > 0 || tile_dim == xla::Tile::kCombineDimension ||
                       tile_dim == xla::Tile::kMatchDimension,
                   error::kInvalidArgument)
          << "expected tile dimensions of the TpuLayout to be > 0, got tile "
          << ToString(tile_dims);
    }
    tiled_rank += tile_rank;
  }
  TT_RET_CHECK(layout.element_size_in_bits() >= 0, error::kInvalidArgument)
      << "expected element_size_in_bits of the TpuLayout to be >= 0, got "
      << layout.element_size_in_bits();
  return absl::OkStatus();
}

// Pushes `dest`'s non-default layout into `LayoutContextState` when no
// `LayoutContext` is already active, so e.g. `load_state_dict()` preserves
// custom layouts. Returns whether a state was pushed.
bool MaybePushDestLayoutContext(const at::Tensor& dest) {
  if (GetContextState<LayoutContextState>().has_value()) {
    return false;
  }
  std::optional<xla::Layout> non_default_layout = GetNonDefaultLayout(dest);
  if (!non_default_layout.has_value()) {
    return false;
  }
  PushContextState<LayoutContextState>(
      std::make_shared<const xla::Layout>(std::move(*non_default_layout)));
  return true;
}

absl::Status ValidateActiveLayoutContext(
    const absl::Span<const int64_t> sizes) {
  const std::optional<LayoutContextState> layout_context =
      GetContextState<LayoutContextState>();
  if (layout_context.has_value()) {
    return ValidateLayoutContext(**layout_context, sizes);
  }
  return absl::OkStatus();
}

}  // namespace

absl::StatusOr<std::optional<xla::Layout>> ResolveCpuToTpuCustomLayout(
    const at::Tensor& dest, absl::Span<const int64_t> src_dimensions,
    const c10::ScalarType src_dtype) {
  const std::optional<LayoutContextState> layout_context =
      GetContextState<LayoutContextState>();
  if (layout_context.has_value()) {
    TT_RETURN_IF_ERROR(ValidateLayoutContext(**layout_context, src_dimensions));
    return **layout_context;
  }
  if (src_dtype == dest.scalar_type()) {
    return GetNonDefaultLayout(dest);
  }
  return std::nullopt;
}

absl::Status CopyCpuToTpu(const at::Tensor& src, const at::Tensor& dest,
                          TransferSyncMode transfer_sync_mode) {
  ABSL_VLOG(1) << "[AtenCopyFrom] CPU -> TPU copy path for "
               << ToString(src, "src");
  if (src.numel() == 0) {
    // Copying nothing is a no-op, but only if src is broadcastable to dest.
    TT_RETURN_IF_ERROR(ValidateBroadcastableToDest(src, dest));
    return absl::OkStatus();
  }

  if (ShouldConvertOnHostToKeepLayout(src, dest)) {
    return CopyCpuToTpu(src.to(dest.scalar_type()), dest, transfer_sync_mode);
  }

  // In the most common case of `.to("tpu")`, src and dest will be the same size
  // and dtype. However, `copy_()` allows broadcasting and dtype conversion.
  // In these cases, we do a CPU->TPU copy with no broadcasting or dtype
  // conversion, and then do a TPU->TPU copy to the target shape and dtype.
  // The TPU->TPU copy will handle broadcasting and dtype conversion in a
  // non-blocking fashion.
  if (src.sizes() != dest.sizes() || src.scalar_type() != dest.scalar_type()) {
    TT_ASSIGN_OR_RETURN(
        at::Tensor src_tpu,
        MakeEmptyTensor(src.sizes(), src.scalar_type(), dest.device()));
    TT_RETURN_IF_ERROR(CopyCpuToTpu(src, src_tpu, transfer_sync_mode));
    return CopyTpuToTpu(src_tpu, dest);
  }

  // Ensure the source tensor is contiguous.
  at::Tensor effective_src = src.contiguous();

  // Ensure that we're copying from pinned memory if the copy is non-blocking.
  // This is reference-counted to prevent use-after-free if the user drops the
  // source tensor before the copy completes.
  // If the copy is blocking, then the copy will complete before we drop
  // effective_src, so we don't need to pin.
  if (transfer_sync_mode == TransferSyncMode::kEagerNonBlocking &&
      !IsTpuPinnedPtr(effective_src.storage().data_ptr().get())) {
    effective_src = effective_src.pin_memory(dest.device());
  }

  // The copy gives `dest` a new buffer. Unless a LayoutContext is active,
  // create it in `dest`'s current layout, so that e.g. load_state_dict() keeps
  // custom layouts.
  const bool dest_layout_pushed = MaybePushDestLayoutContext(dest);
  absl::Cleanup exit_layout_context = [dest_layout_pushed] {
    if (dest_layout_pushed) PopContextState<LayoutContextState>();
  };

  TT_ASSIGN_OR_RETURN(TpuLayout tpu_layout, ResolveTpuLayout(effective_src));
  if (!dest_layout_pushed) {
    TT_RETURN_IF_ERROR(ValidateActiveLayoutContext(tpu_layout.sizes));
  }

  // NOTE: we are intentionally copying from Tensor::data_ptr() here,
  // and **not** Tensor::storage().data_ptr().get().
  // On CPU, Tensor::data_ptr() will account for the storage offset, while
  // Tensor::storage().data_ptr().get() will not.
  // However, we also need to pass in the storage pointer to indicate that the
  // host buffer should be kept alive during the transfer if it's pinned.
  auto transfer = HostToDeviceTransfer::FromTensor(
      effective_src.data_ptr(), effective_src.storage().data_ptr().get(),
      tpu_layout.element_type, tpu_layout.sizes);
  if (transfer_sync_mode == TransferSyncMode::kIsolated) {
    // Do the transfer immediately and block on completion; don't touch any
    // streams.
    TT_ASSIGN_OR_RETURN(DeviceBufferRef tpu_buf, transfer.Run());
    TT_RETURN_IF_ERROR(WrapXlaError(
        tpu_buf.Synchronize(),
        /* context= */ "failed to copy buffer from host to device"));
    TT_RETURN_IF_ERROR(AssignBufferToAtTensor(std::move(tpu_buf), dest));
    return absl::OkStatus();
  }

  // Schedule the transfer on the stream in either kEagerBlocking or
  // kEagerNonBlocking mode, but only block if kEagerBlocking.
  TT_ASSIGN_OR_RETURN(DeviceBufferRef tpu_buf,
                      ScheduleHostToDeviceTransfer(std::move(transfer)));
  TT_RETURN_IF_ERROR(AssignBufferToAtTensor(std::move(tpu_buf), dest));

  if (transfer_sync_mode == TransferSyncMode::kEagerBlocking) {
    TT_ASSIGN_OR_RETURN(
        EventSnapshot snapshot,
        MaterializeCurrentStream(MaterializationReason::kCpuTransfer));
    TT_RETURN_IF_ERROR(snapshot.Synchronize());
  }
  return absl::OkStatus();
}

}  // namespace torch_tpu
