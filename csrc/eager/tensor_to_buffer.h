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

#ifndef TORCH_TPU_CSRC_EAGER_TENSOR_TO_BUFFER_H_
#define TORCH_TPU_CSRC_EAGER_TENSOR_TO_BUFFER_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "ATen/core/ATen_fwd.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "c10/core/Allocator.h"
#include "c10/core/Device.h"
#include "c10/core/Storage.h"
#include "c10/util/Optional.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/device_buffer_utils.h"
#include "csrc/eager/structured_log_buffer.h"
#include "torch/headeronly/core/Layout.h"
#include "torch/headeronly/core/MemoryFormat.h"
#include "torch/headeronly/core/ScalarType.h"
#include "xla/tsl/framework/allocator.h"

// This library connects the DeviceBufferRef/DeviceBufferList/DeferredOp graph
// structure with aten, offering bidirectional conversion between the two.
//
// The aten/c10 pointer hierarchy is:
//   at::Tensor
//   -> c10::TensorImpl { .storage = c10::Storage }
//   -> c10::StorageImpl {
//     .data_ptr = c10::DataPtr, .allocator = c10::Allocator }
//   -> c10::UniqueVoidPtr { .data_ = void*, .ctx_ = void* }
//
// In order to register a custom backend, we need to supply two things:
//  1. A c10::Allocator subclass that is able to create c10::DataPtrs of a
//     specified size_t bytes (but no shape or type information)
//  2. A mechanism to cast the void* pointers within a c10::DataPtr to concrete
//     types as required to resolve registered aten kernels.
//
// For torch_tpu, we satisfy these requirements by:
//  -  Defining a global allocator (accessed by calling GetTpuAllocator()),
//     which will create one-dimensionsal u8 tensors when requested
//  -  Defining a DeviceBufferList class, which describes the shapes, types, and
//     current evaluation state (materialized, deferred, or nonexistent) of the
//     data on the XLA device.
//  -  Defining a class for the referent of the c10::DataPtr, the
//     DeviceBufferRef. See `device_buffer.h` for more details.
//  -  Providing getter functions to resolve the DeviceBufferRef from a given
//     c10::Storage or at::Tensor. This includes the logic necessary to convert
//     from a contiguous base DeviceBufferRef to a strided view; this logic
//     is defined in view_decomposition.h and applied in GetBuffer.
//
// These functions primarily operate at the boundaries of any call from aten;
// a function call provides at::Tensors, which we extract DeviceBufferRefs from,
// perform an operation, and then either return a new tensor (using MakeTensor)
// or update an existing tensor (using AssignBufferToAtTensor).
namespace torch_tpu {

// Creates a c10::DataPtr to hold the given DeviceBufferRef on the given
// PrivateUse1 device index.
//
// Throws if a graph capture is active in the process and either the current
// stream or `device_idx` does not match the capture stream (see
// BeginGraphCaptureStorageTracking()).
[[nodiscard]] c10::DataPtr MakeDataPtr(DeviceBufferRef buffer_ref,
                                       c10::DeviceIndex device_idx);

// Returns the device buffer for the given tensor's base tensor.
//
// Every tensor has a base: for a view tensor, the base is the actual tensor
// that backs up the view; for an independent tensor, the base is itself.
//
// The tensor must be allocated by the TpuAllocator
// and have a valid DeviceBufferRef via the data_ptr context.
//
// The returned DeviceBufferRef is always the contiguous buffer that was used
// to create the c10::StorageImpl backing the tensor; if tensor is a view, then
// the returned DeviceBufferRef may have different dimensions than the tensor.
absl::StatusOr<DeviceBufferRef> GetBaseBuffer(const at::Tensor& tensor);
absl::StatusOr<DeviceBufferRef> GetBaseBuffer(const c10::Storage& storage);

// Like GetBaseBuffer(), except that it reads the storage's current
// DeviceBufferRef while skipping all graph-capture read checks (capture-stream
// validation, copy-on-write storage rejection, and placeholder installation).
absl::StatusOr<DeviceBufferRef> PeekBaseBuffer(const at::Tensor& tensor);
absl::StatusOr<DeviceBufferRef> PeekBaseBuffer(const c10::Storage& storage);

// Returns the tensor's existing base DeviceBufferRef if `tensor` directly
// matches its storage's base buffer (non-conjugated, contiguous, zero storage
// offset, with the same dimensions and element type as the base buffer).
//
// Unlike GetBuffer(), this never synthesizes a deferred view op (if `tensor`
// is a view that does not directly match its base buffer, returns
// `std::nullopt`) and, like PeekBaseBuffer(), skips all graph-capture read
// checks (capture-stream validation, copy-on-write storage rejection, and
// placeholder installation). Intended for metadata inspection (e.g., layout or
// dynamism queries), not op inputs. Returns an error status for undefined
// tensors, non-TPU tensors, or tensors with a null storage data_ptr (e.g.,
// FakeTensor).
absl::StatusOr<std::optional<DeviceBufferRef>> PeekBufferWithoutCreatingView(
    const at::Tensor& tensor);

// Extracts the DeviceBufferRef from the given ATen tensor.
//
// If the tensor is a view, the buffer will be a view of the base buffer.
// Otherwise, the buffer will be the base buffer itself.
//
// The tensor must be allocated by the TpuAllocator
// and have a valid DeviceBufferRef via the data_ptr context.
//
// If the tensor is a view, then the returned DeviceBufferRef will always be
// in the kDeferred state, with a DeferredOp that will convert the inner
// contiguous base buffer into the view's layout.
//
// The returned value may be in any state, including placeholder, deferred,
// materializing, or materialized. Callers are responsible for handling any
// unexpected states; for example, erroring on a placeholder state before
// calling a PjRtLoadedExecutable.
//
// If donate_base is kDonate, and a view deferred op is created, then the base
// buffer will be donated to the view.
// WARNING: if the base is donated, then it can only be used by other ops
// that are compiled in the same traversal as the constructed view.
// Materializing the view separately will invalidate the base and should only
// be performed if all Tensor references to the base will be dropped before
// returning to Python.
absl::StatusOr<DeviceBufferRef> GetBuffer(const at::Tensor& tensor);
absl::StatusOr<DeviceBufferRef> GetBuffer(const at::Tensor& tensor,
                                          DonateBase donate_base);

// Extracts all DeviceBufferRefs from the list of AtenTensors.
// This is just GetBuffer in a loop, exiting on the first error.
// If donated_indices is not empty, then tensors at the given indices will be
// donated to any created view ops.
// WARNING: if any base is donated, then it can only be used by other ops
// that are compiled in the same traversal as the constructed view.
// Materializing the view separately will invalidate the base and should only
// be performed if all Tensor references to the base will be dropped before
// returning to Python.
absl::StatusOr<std::vector<DeviceBufferRef>> GetBuffers(
    absl::Span<const at::Tensor> tensors);
absl::StatusOr<std::vector<DeviceBufferRef>> GetBuffers(
    absl::Span<const at::Tensor> tensors,
    absl::Span<const int64_t> donated_indices);

// Creates a c10::Storage pointer to a new c10::StorageImpl, which holds a
// c10::DataPtr to the given DeviceBufferRef.
// The nbytes of the c10::StorageImpl will be set to the size
// of the DeviceBufferRef.
// The DeviceBufferRef must be in a valid state.
// If device_idx is not provided, the device index of the DeviceBufferRef is
// used, so that the tensor's device metadata matches the device (and events
// queue) the buffer actually belongs to.
c10::Storage MakeStorage(
    DeviceBufferRef buffer_ref,
    std::optional<c10::DeviceIndex> device_idx = std::nullopt);

// Returns an ATen tensor with the given DeviceBufferRef.
//
// This creates a full pointer chain of a new c10::DataPtr,
// c10::StorageImpl/c10::Storage, c10::TensorImpl, and at::Tensor.
//
// The resulting tensor will have the same sizes and dtype as the
// DeviceBufferRef (converting from mlir::ElementType to ScalarType) and will
// be contiguous.
// If device_idx is not provided, the device index of the DeviceBufferRef is
// used (see MakeStorage).
at::Tensor MakeTensor(
    DeviceBufferRef device_buffer_ref,
    std::optional<c10::DeviceIndex> device_idx = std::nullopt);

// Assigns the given DeviceBufferRef to the given ATen tensor.
//
// This is typically used for inplace operations that overwrite a "self" tensor,
// and "out"-tensor operations that use a provided destination tensor.
//
// Args:
//    result_buf: the result buffer.
//    tensor: reference to the tensor into which to copy result_buf.
//    enable_autodonation: if true and the base buffer of the tensor has only
//      one live data pointer that is about to be overwritten, then donate the
//      base buffer to the result if possible.
//    bump_version: if true, bumps the version counter of the tensor, like
//      in-place ops do. Pass false only for writes that PyTorch's CPU and CUDA
//      kernels make without bumping it, e.g. `native_batch_norm` updating the
//      running statistics that autograd saves for the backward.
// Requires:
//    result_buf and tensor must have the same shape and dtype.
absl::Status AssignBufferToAtTensor(DeviceBufferRef result_buf,
                                    const at::Tensor& tensor,
                                    bool enable_autodonation = false,
                                    bool bump_version = true);

// Returns true if `tensor` is a pure reinterpretation of all the bytes of
// `base` (the base DeviceBufferRef of its storage).
bool IsFullStorageReinterpretView(const at::Tensor& tensor,
                                  const DeviceBufferRef& base);

// Replaces the base DeviceBufferRef of `tensor`'s storage with `new_base`,
// without moving any data.
//
// Unlike AssignBufferToAtTensor, `new_base` may have a different element type
// and shape than `tensor`, as long as `tensor` is a full-storage
// reinterpretation of `new_base` (see IsFullStorageReinterpretView).
absl::Status AssignBufferAsStorageBase(DeviceBufferRef new_base,
                                       const at::Tensor& tensor);

// Replaces `storage`'s DataPtr with `new_data_ptr`, updating active graph
// capture created-slot tracking while a graph capture is active in the process.
// Returns an error during an active capture if `storage` existed before capture
// began, if the current stream or `storage`'s device does not match the
// capture stream, if either `storage` or `new_data_ptr` is a copy-on-write
// storage, or if a non-null `new_data_ptr` is not an owning TPU DataPtr on
// `storage.device()`.
absl::Status ReplaceStorageDataPtr(const c10::Storage& storage,
                                   c10::DataPtr new_data_ptr);

// Replaces the base DeviceBufferRef of `storage` with `buffer`, without moving
// any data. Callers must ensure `buffer` matches the physical byte size and
// device index of `storage`, and must only call this outside graph capture.
// Throws `TtError` if `storage` is a copy-on-write storage without
// `TpuAllocator`.
void AssignBufferToStorage(DeviceBufferRef buffer, const c10::Storage& storage);

// Returns the C10 allocator singleton for TPU.
// Not to be confused with TpuPinnedAllocator (see host_allocator.h) which is
// the host-side allocator; this allocator is for device-side memory that is
// managed by the TPU backend.
c10::Allocator* GetTpuAllocator();

// Registers the TpuAllocator as the allocator for the PrivateUse1 device,
// and the TpuPinnedAllocator as the pinned host allocator.
// This must be called before using the allocator for any device operations.
void RegisterTpuAllocator();

namespace internal {

// Returns the free and total device memory in bytes from the allocator stats of
// a device, like `cudaMemGetInfo`. Memory that the runtime reserves, e.g. for
// compiled programs, comes out of the same allocatable range as the buffers, so
// it isn't free either. The free memory is clamped at 0, and both values are 0
// if the stats have no limit. Exposed for testing.
[[nodiscard]] std::pair<size_t, size_t>  // STD_PAIR_OK=dictated by PyTorch.
GetFreeAndTotalMemory(const tsl::AllocatorStats& stats);

}  // namespace internal

// Returns a materialized DeviceBufferRef for the logical data in the tensor.
// This will materialize the base tensor in-place (see Materialize()) if it is
// deferred.
// If the tensor is a contiguous base tensor, then it will return this tensor.
// If it is a view, then an ephemeral DeviceBufferList will be created and
// materialized.
// Errors if the tensor's base DeviceBufferRef is a placeholder.
absl::StatusOr<DeviceBufferRef> MaterializeAndReturn(
    const at::Tensor& tensor, MaterializationReason reason);

absl::StatusOr<at::Tensor> MakeEmptyTensor(
    at::IntArrayRef size, c10::ScalarType dtype,
    c10::optional<at::Device> device_opt = c10::nullopt);

absl::StatusOr<at::Tensor> MakeEmptyMemoryFormat(
    at::IntArrayRef size, c10::optional<at::ScalarType> dtype_opt,
    c10::optional<at::Layout> layout_opt, c10::optional<at::Device> device_opt,
    c10::optional<bool> pin_memory_opt,
    c10::optional<at::MemoryFormat> memory_format_opt);

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_EAGER_TENSOR_TO_BUFFER_H_
