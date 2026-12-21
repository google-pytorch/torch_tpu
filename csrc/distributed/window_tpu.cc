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

#include "csrc/distributed/window_tpu.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <utility>
#include <vector>

#include "ATen/core/TensorBody.h"
#include "c10/core/Allocator.h"
#include "c10/core/Storage.h"
#include "c10/util/intrusive_ptr.h"
#include "csrc/common/api_error_utils.h"
#include "csrc/common/macro_utils.h"
#include "csrc/pjrt/pjrt_transfer.h"
#include "torch/csrc/distributed/c10d/Backend.hpp"
#include "torch/csrc/distributed/c10d/Types.hpp"
#include "xla/future.h"
#if TT_TORCH_VERSION_GE(2, 14)
#include "torch/csrc/distributed/c10d/Window.hpp"
#endif
#include "csrc/common/device_type.h"
#include "csrc/common/error_utils.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/host_allocator.h"
#include "csrc/eager/structured_log_buffer.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "torch/csrc/distributed/c10d/Work.hpp"

namespace torch_tpu {

static std::atomic<int> g_window_num_stripes{4};
static std::atomic<int64_t> g_window_stripe_chunk_mb{8};

void PySetWindowNumStripes(int num_stripes) {
  TT_CHECK_THROW(num_stripes > 0, error::kInvalidArgument)
      << "expected window_num_stripes to be > 0, got " << num_stripes;
  g_window_num_stripes.store(num_stripes);
}

int PyGetWindowNumStripes() { return g_window_num_stripes.load(); }

void PySetWindowStripeChunkMb(int64_t chunk_mb) {
  TT_CHECK_THROW(chunk_mb > 0, error::kInvalidArgument)
      << "expected window_stripe_chunk_mb to be > 0, got " << chunk_mb;
  g_window_stripe_chunk_mb.store(chunk_mb);
}

int64_t PyGetWindowStripeChunkMb() { return g_window_stripe_chunk_mb.load(); }

namespace {

// Retrieves configured stripe chunk size in bytes (minimum bytes per DMA
// stripe). Default is 8 MB per stripe chunk.
int64_t GetStripeChunkSizeBytes() {
  return PyGetWindowStripeChunkMb() * 1024 * 1024;
}

// Retrieves maximum parallel DMA streams/stripes. Default is 4 (for TPU
// v5e/v6e).
int GetMaxStripes() { return PyGetWindowNumStripes(); }

}  // namespace

// Computes the optimal stripe count for a tensor of given byte size.
// Dynamically scales (assuming default 8 MB chunk size and max_stripes = 4):
//   - < 16 MB: 1 stripe (single DMA, minimizes dispatch latency)
//   - 16 MB - 23 MB: 2 stripes
//   - 24 MB - 31 MB: 3 stripes
//   - >= 32 MB: 4 stripes (saturates physical HBM/DMA channels)
int PyComputeWindowStripeCount(int64_t total_bytes) {
  if (total_bytes <= 0) return 1;
  const int64_t chunk_bytes = GetStripeChunkSizeBytes();
  const int max_stripes = GetMaxStripes();
  const int desired_stripes = total_bytes / chunk_bytes;
  return std::clamp(desired_stripes, 1, max_stripes);
}

#if TT_TORCH_VERSION_GE(2, 14)

namespace {

int64_t ComputeAndValidateDmaOffsetBytes(const at::Tensor& tensor,
                                         int64_t target_offset_nelems,
                                         int64_t registered_bytes) {
  TT_CHECK_THROW(target_offset_nelems >= 0, error::kInvalidArgument)
      << "expected target offset to be >= 0, got " << target_offset_nelems;
  const int64_t element_size = tensor.element_size();
  TT_ASSIGN_OR_THROW(
      const int64_t dst_byte_offset,
      SafeMultiply(target_offset_nelems, element_size),
      _.SetPrepend() << "target byte offset overflowed for offset "
                     << target_offset_nelems << " elements and element size "
                     << element_size << " bytes: ");
  const int64_t copy_bytes = tensor.nbytes();
  TT_ASSIGN_OR_THROW(
      const int64_t end_byte_offset, SafeAdd(dst_byte_offset, copy_bytes),
      _.SetPrepend() << "target end byte offset overflowed for offset "
                     << dst_byte_offset << " bytes and size " << copy_bytes
                     << " bytes: ");
  TT_CHECK_THROW(end_byte_offset <= registered_bytes, error::kInvalidArgument)
      << "expected target offset (" << dst_byte_offset << " bytes) + size ("
      << copy_bytes << " bytes) to be <= registered window buffer size ("
      << registered_bytes << " bytes), got " << end_byte_offset << " bytes";
  return dst_byte_offset;
}

}  // namespace

WindowTpu::WindowTpu(c10::intrusive_ptr<c10d::Backend> backend, int64_t rank)
    : backend_(std::move(backend)), local_rank_(rank) {}

void WindowTpu::tensor_register(const at::Tensor& tensor, bool owning) {
  RunWithApiErrorHandling("tensor_register", &WindowTpu::TensorRegisterImpl,
                          this, tensor, owning);
}

void WindowTpu::TensorRegisterImpl(const at::Tensor& tensor, bool owning) {
  TT_CHECK_THROW(tensor.is_contiguous(), error::kInvalidArgument)
      << "expected window tensor to be contiguous, got non-contiguous tensor "
         "with shape "
      << tensor.sizes() << " and strides " << tensor.strides();
  registered_tensor_ = tensor;
}

void WindowTpu::tensor_deregister() { registered_tensor_.reset(); }

c10::intrusive_ptr<c10d::Work> WindowTpu::PutDeviceToHostDma(
    const at::Tensor& tensor, int64_t targetOffsetNelems, bool asyncOp) {
  TT_CHECK_THROW(tensor.is_contiguous(), error::kInvalidArgument)
      << "expected source TPU tensor to be contiguous for zero-copy DMA, got "
         "non-contiguous tensor with shape "
      << tensor.sizes() << " and strides " << tensor.strides();
  const int64_t dst_byte_offset = ComputeAndValidateDmaOffsetBytes(
      tensor, targetOffsetNelems, registered_tensor_->nbytes());
  const int64_t copy_bytes = tensor.nbytes();

  uint8_t* dst_ptr =
      reinterpret_cast<uint8_t*>(registered_tensor_->data_ptr()) +
      dst_byte_offset;

  TT_ASSIGN_OR_THROW(
      const DeviceBufferRef buffer_ref,
      MaterializeAndReturn(tensor, MaterializationReason::kCpuTransfer));

  TT_ASSIGN_OR_THROW(xla::Future<> dma_future,
                     TpuAsyncDmaCopyDtoH(buffer_ref, dst_ptr, copy_bytes));
  // Hold pinned host memory in TpuPinnedAllocator until DMA completes (GIL-free
  // and safe against untyped_storage().resize_(0)). Pageable host memory cannot
  // be held, so complete synchronously, matching CopyTpuToCpu and
  // cudaMemcpyAsync.
  const bool wait_sync =
      !asyncOp ||
      !HoldPinnedPointerUntil(registered_tensor_->storage().data_ptr().get(),
                              dma_future);

  auto work = c10::make_intrusive<WorkTpu>(std::move(dma_future));
  if (wait_sync) {
    work->wait(kNoTimeout);
  }
  return work;
}

c10::intrusive_ptr<c10d::Work> WindowTpu::PutHostToDeviceDma(
    const at::Tensor& tensor, int64_t targetOffsetNelems, bool asyncOp) {
  TT_CHECK_THROW(tensor.is_contiguous(), error::kInvalidArgument)
      << "expected source CPU tensor to be contiguous for zero-copy DMA, got "
         "non-contiguous tensor with shape "
      << tensor.sizes() << " and strides " << tensor.strides();
  const int64_t dst_byte_offset = ComputeAndValidateDmaOffsetBytes(
      tensor, targetOffsetNelems, registered_tensor_->nbytes());
  const int64_t copy_bytes = tensor.nbytes();

  // Stage unpinned async H2D sources directly into TpuPinnedAllocator memory so
  // HoldPinnedPointerUntil can retain the buffer GIL-free until DMA finishes,
  // without dispatching through ATen/Autograd. Call data_ptr() before reading
  // storage().data_ptr() so any copy-on-write CPU storage is materialized
  // before we capture its backing buffer pointer.
  c10::DataPtr staged_buf;
  const uint8_t* src_ptr = reinterpret_cast<const uint8_t*>(tensor.data_ptr());
  const void* storage_ptr = tensor.storage().data_ptr().get();
  if (asyncOp && copy_bytes > 0 && !IsTpuPinnedPtr(storage_ptr)) {
    staged_buf = GetTpuPinnedAllocator()->allocate(copy_bytes);
    std::memcpy(staged_buf.get(), src_ptr, copy_bytes);
    storage_ptr = staged_buf.get();
    src_ptr = reinterpret_cast<const uint8_t*>(staged_buf.get());
  }

  TT_ASSIGN_OR_THROW(const DeviceBufferRef buffer_ref,
                     MaterializeAndReturn(*registered_tensor_,
                                          MaterializationReason::kCpuTransfer));

  TT_ASSIGN_OR_THROW(
      xla::Future<> dma_future,
      TpuAsyncDmaCopyHtoD(src_ptr, buffer_ref, dst_byte_offset, copy_bytes));
  const bool wait_sync =
      !asyncOp || !HoldPinnedPointerUntil(storage_ptr, dma_future);

  auto work = c10::make_intrusive<WorkTpu>(std::move(dma_future));
  if (wait_sync) {
    work->wait(kNoTimeout);
  }
  return work;
}

bool WorkTpu::wait(std::chrono::milliseconds timeout) {
  return RunWithApiErrorHandling("wait", &WorkTpu::WaitImpl, this, timeout);
}

void WorkTpu::synchronize() {
  RunWithApiErrorHandling("synchronize", &WorkTpu::WaitImpl, this, kNoTimeout);
}

bool WorkTpu::WaitImpl(std::chrono::milliseconds /*timeout*/) {
  TT_THROW_IF_ERROR(future_.Await()).SetPrepend()
      << "failed to wait for TPU window DMA: ";
  return true;
}

bool CompositeWorkTpu::isCompleted() {
  for (const auto& w : sub_works_) {
    if (w && !w->isCompleted()) return false;
  }
  return true;
}

bool CompositeWorkTpu::wait(std::chrono::milliseconds timeout) {
  return RunWithApiErrorHandling("wait", &CompositeWorkTpu::WaitImpl, this,
                                 timeout);
}

void CompositeWorkTpu::synchronize() {
  RunWithApiErrorHandling("synchronize", &CompositeWorkTpu::WaitImpl, this,
                          kNoTimeout);
}

bool CompositeWorkTpu::WaitImpl(std::chrono::milliseconds timeout) {
  if (timeout == kNoTimeout) {
    for (auto& w : sub_works_) {
      if (w && !w->wait(kNoTimeout)) {
        return false;
      }
    }
    return true;
  }

  const auto deadline = std::chrono::steady_clock::now() + timeout;
  for (auto& w : sub_works_) {
    if (!w) continue;
    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) {
      return false;
    }
    const auto remaining =
        std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now);
    if (!w->wait(remaining)) {
      return false;
    }
  }
  return true;
}

namespace {

// Flattens a contiguous tensor into a 1D view so PyTorch chunking evenly
// divides elements across stripes regardless of tensor shape, returning chunk
// views.
inline std::vector<at::Tensor> ChunkTensorForStriping(const at::Tensor& tensor,
                                                      int num_stripes) {
  TT_CHECK_THROW(  // ERROR_COV_INFEASIBLE=Callers pass contiguous tensors.
      tensor.is_contiguous(), error::kInvalidArgument)
      << "expected a contiguous tensor to split into stripes, got a "
         "non-contiguous tensor";
  // Dimension -1 infers total elements for flattening into a 1D view.
  return tensor.view(-1).chunk(num_stripes, /*dim=*/0);
}

}  // namespace

// TODO(cbasile): Replace two-sided backend_->send() with true one-sided
// hardware RDMA over ICI once the PJRT C API exports direct cross-chip DMA.
c10::intrusive_ptr<c10d::Work> WindowTpu::PutPeerP2P(const at::Tensor& tensor,
                                                     int64_t dstRank,
                                                     bool asyncOp) {
  at::Tensor contiguous_tensor = tensor.contiguous();
  const int num_stripes =
      PyComputeWindowStripeCount(contiguous_tensor.nbytes());
  if (num_stripes <= 1) {
    std::vector<at::Tensor> tensors = {contiguous_tensor};
    auto work = backend_->send(tensors, static_cast<int>(dstRank), /*tag=*/0);
    if (!asyncOp) {
      work->wait(kNoTimeout);
    }
    return work;
  }

  // Multi-stream striping across parallel DMA channels.
  auto chunks = ChunkTensorForStriping(contiguous_tensor, num_stripes);
  std::vector<c10::intrusive_ptr<c10d::Work>> sub_works;
  sub_works.reserve(chunks.size());
  for (size_t i = 0; i < chunks.size(); ++i) {
    std::vector<at::Tensor> chunk_tensors = {chunks[i]};
    sub_works.push_back(backend_->send(chunk_tensors, static_cast<int>(dstRank),
                                       static_cast<int>(i)));
  }

  auto composite_work =
      c10::make_intrusive<CompositeWorkTpu>(std::move(sub_works));
  if (!asyncOp) {
    composite_work->wait(kNoTimeout);
  }
  return composite_work;
}

c10::intrusive_ptr<c10d::Work> WindowTpu::put(const at::Tensor& tensor,
                                              int64_t dstRank,
                                              int64_t targetOffsetNelems,
                                              bool asyncOp,
                                              const c10d::PutOptions& opts) {
  return RunWithApiErrorHandling("put", &WindowTpu::PutImpl, this, tensor,
                                 dstRank, targetOffsetNelems, asyncOp, opts);
}

c10::intrusive_ptr<c10d::Work> WindowTpu::PutImpl(
    const at::Tensor& tensor, int64_t dstRank, int64_t targetOffsetNelems,
    bool asyncOp, const c10d::PutOptions& opts) {
  TT_CHECK_THROW(registered_tensor_.has_value(), error::kFailedPrecondition)
      << "expected a registered window tensor before calling put(), got "
         "unregistered window";

  const bool is_device_window =
      registered_tensor_->device().type() == GetPrivateUse1DeviceType();

  // Case 1: Local Device-to-Host (D2H) DMA transfer
  if (dstRank == local_rank_ && !is_device_window &&
      tensor.device().type() == GetPrivateUse1DeviceType()) {
    return PutDeviceToHostDma(tensor, targetOffsetNelems, asyncOp);
  }

  // Case 2: Local Host-to-Device (H2D) DMA transfer
  if (dstRank == local_rank_ && is_device_window && tensor.is_cpu()) {
    return PutHostToDeviceDma(tensor, targetOffsetNelems, asyncOp);
  }

  // Case 3: Peer Rank P2P transfer (currently emulated via ProcessGroup P2P)
  TT_CHECK_THROW(targetOffsetNelems == 0, error::kInvalidArgument)
      << "expected target_offset_nelems to be 0 for remote peer P2P "
         "transfers, got "
      << targetOffsetNelems;
  return PutPeerP2P(tensor, dstRank, asyncOp);
}

// TODO(cbasile): Transition signal and wait_signal to lightweight atomic
// counters once peer P2P transfers are true one-sided RDMA.
c10::intrusive_ptr<c10d::Work> WindowTpu::signal(
    int64_t peerRank, bool asyncOp, const c10d::SignalOptions& opts) {
  return RunWithApiErrorHandling("signal", &WindowTpu::SignalImpl, this,
                                 peerRank, asyncOp, opts);
}

c10::intrusive_ptr<c10d::Work> WindowTpu::SignalImpl(
    int64_t peerRank, bool asyncOp, const c10d::SignalOptions& opts) {
  TT_CHECK_THROW(registered_tensor_.has_value(), error::kFailedPrecondition)
      << "expected a registered window tensor before calling signal(), got "
         "unregistered window";
  const int num_stripes =
      PyComputeWindowStripeCount(registered_tensor_->nbytes());
  if (num_stripes <= 1) {
    std::vector<at::Tensor> tensors = {*registered_tensor_};
    auto work = backend_->send(tensors, static_cast<int>(peerRank), /*tag=*/0);
    if (!asyncOp) {
      work->wait(kNoTimeout);
    }
    return work;
  }

  auto chunks = ChunkTensorForStriping(*registered_tensor_, num_stripes);
  std::vector<c10::intrusive_ptr<c10d::Work>> sub_works;
  sub_works.reserve(chunks.size());
  for (size_t i = 0; i < chunks.size(); ++i) {
    std::vector<at::Tensor> chunk_tensors = {chunks[i]};
    sub_works.push_back(backend_->send(
        chunk_tensors, static_cast<int>(peerRank), static_cast<int>(i)));
  }

  auto composite_work =
      c10::make_intrusive<CompositeWorkTpu>(std::move(sub_works));
  if (!asyncOp) {
    composite_work->wait(kNoTimeout);
  }
  return composite_work;
}

c10::intrusive_ptr<c10d::Work> WindowTpu::wait_signal(
    int64_t peerRank, bool asyncOp, const c10d::WaitSignalOptions& opts) {
  return RunWithApiErrorHandling("wait_signal", &WindowTpu::WaitSignalImpl,
                                 this, peerRank, asyncOp, opts);
}

c10::intrusive_ptr<c10d::Work> WindowTpu::WaitSignalImpl(
    int64_t peerRank, bool asyncOp, const c10d::WaitSignalOptions& opts) {
  TT_CHECK_THROW(registered_tensor_.has_value(), error::kFailedPrecondition)
      << "expected a registered window tensor before calling wait_signal(), "
         "got unregistered window";
  const int num_stripes =
      PyComputeWindowStripeCount(registered_tensor_->nbytes());
  if (num_stripes <= 1) {
    std::vector<at::Tensor> tensors = {*registered_tensor_};
    auto work = backend_->recv(tensors, static_cast<int>(peerRank), /*tag=*/0);
    if (!asyncOp) {
      work->wait(kNoTimeout);
    }
    return work;
  }

  auto chunks = ChunkTensorForStriping(*registered_tensor_, num_stripes);
  std::vector<c10::intrusive_ptr<c10d::Work>> sub_works;
  sub_works.reserve(chunks.size());
  for (size_t i = 0; i < chunks.size(); ++i) {
    std::vector<at::Tensor> chunk_tensors = {chunks[i]};
    sub_works.push_back(backend_->recv(
        chunk_tensors, static_cast<int>(peerRank), static_cast<int>(i)));
  }

  auto composite_work =
      c10::make_intrusive<CompositeWorkTpu>(std::move(sub_works));
  if (!asyncOp) {
    composite_work->wait(kNoTimeout);
  }
  return composite_work;
}

at::Tensor WindowTpu::map_remote_tensor(int64_t rank) {
  return RunWithApiErrorHandling("map_remote_tensor",
                                 &WindowTpu::MapRemoteTensorImpl, this, rank);
}

at::Tensor WindowTpu::MapRemoteTensorImpl(int64_t rank) {
  TT_CHECK_THROW(registered_tensor_.has_value(), error::kFailedPrecondition)
      << "expected a registered window tensor, got unregistered window";
  return *registered_tensor_;
}

c10d::WindowAttr WindowTpu::get_attr(int64_t peerRank) {
  c10d::WindowAttr attr;
  attr.access_type = c10d::WindowAccessType::UNIFIED;
  return attr;
}

#endif  // TT_TORCH_VERSION_GE(2, 14)

}  // namespace torch_tpu
