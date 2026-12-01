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
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "ATen/core/ATen_fwd.h"
#include "absl/base/nullability.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "c10/core/Allocator.h"
#include "c10/core/Device.h"
#include "c10/core/Storage.h"
#include "c10/util/Optional.h"
#include "csrc/eager/current_stream.h"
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
// Throws if the current thread captures a graph, and either the current stream
// is not the capture stream, or `buffer_ref` is the result of an operation
// issued on a device or stream other than the capture stream (see
// BeginGraphCaptureStorageTracking()). Also throws if `buffer_ref` belongs to
// the graph capture of another thread.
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

// Returns the tensor's existing base DeviceBufferRef if `tensor` directly
// matches its storage's base buffer (non-conjugated, contiguous, zero storage
// offset, with the same dimensions and element type as the base buffer).
//
// Unlike GetBuffer(), this never synthesizes a deferred view op: if `tensor`
// is a view that does not directly match its base buffer, returns
// `std::nullopt`. Returns an error status for undefined tensors, non-TPU
// tensors, or tensors with a null storage data_ptr (e.g., FakeTensor).
absl::StatusOr<std::optional<DeviceBufferRef>> GetBufferWithoutCreatingView(
    const at::Tensor& tensor);

// Like GetBaseBuffer(), except that it reads the storage's current
// DeviceBufferRef without installing a graph capture placeholder.
absl::StatusOr<DeviceBufferRef> PeekBaseBuffer(const at::Tensor& tensor);
absl::StatusOr<DeviceBufferRef> PeekBaseBuffer(const c10::Storage& storage);

// Returns the number of physical storage bytes backing `buffer`. For sub-byte
// packed F4E2M1FN, the unpacked XLA shape doubles the innermost dimension, so
// its XLA size is twice the physical PyTorch storage size.
[[nodiscard]] size_t PhysicalByteSize(const DeviceBufferRef& buffer);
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

// A tensor storage holding a buffer produced during graph capture.
struct CapturedStorageWrite {
  c10::Storage storage;
  // The DeviceBufferRef held by `storage` at the end of capture.
  DeviceBufferRef final_buffer;
  // True if `storage` was created during capture.
  bool created = false;
};

// Summary of the tensor storages read or written during a graph capture.
struct CapturedGraphStorages {
  // Maps each placeholder buffer, installed on the first read of a storage
  // that existed before capture, to that storage.
  absl::flat_hash_map<DeviceBufferRef, c10::Storage> placeholder_to_storage;
  // Maps each placeholder buffer standing for the contents of a pinned CPU
  // tensor that capture copied to the device to that CPU tensor.
  absl::flat_hash_map<DeviceBufferRef, at::Tensor> placeholder_to_host_tensor;
  // Outputs of precompiled executables captured during graph capture.
  absl::flat_hash_set<DeviceBufferRef> captured_executable_outputs;
  // Storages that existed before capture and were written during capture,
  // and storages created during capture that are still alive.
  std::vector<CapturedStorageWrite> writes;
};

// Tracks the tensor storages that a graph capture reads and writes on the
// thread that owns the capture.
struct GraphCaptureStorageState;

// Begins tracking the tensor storages that the current thread reads and writes
// for the `torch.accelerator.Graph` capture on `capture_stream`, which the
// current thread owns. The caller keeps the returned state alive until
// EndGraphCaptureStorageTracking().
//
// While tracking, the first read of a storage that existed before capture
// replaces its buffer with a placeholder on `capture_stream`, so that the
// captured graph reads the storage's contents at replay time instead of baking
// in its current value. Every storage accessed or created during capture is
// kept alive until tracking ends. Writing to a storage on a stream other than
// `capture_stream`, or writing the result of an operation issued on a device
// or stream other than `capture_stream`, is an error, as capture does not
// record such operations. The storages that an explicit FX trace accesses
// during capture are not tracked.
//
// Until tracking ends, other threads raise instead of reading or writing the
// storages that the capture read or wrote. Since installing a placeholder
// modifies a storage, reading a tensor during capture races with the reads of
// the same tensor by other threads, which PyTorch otherwise allows. Other
// threads must not use the tensors that a capture may read until it ends.
[[nodiscard]] absl_nonnull std::shared_ptr<GraphCaptureStorageState>
BeginGraphCaptureStorageTracking(DeviceStreamId capture_stream);

// Ends the tracking of tensor storages with `state`, restores the original
// buffers of the storages that existed before capture, and returns the
// captured storages. Stops tracking on the current thread if the current
// thread tracks storages with `state`.
CapturedGraphStorages EndGraphCaptureStorageTracking(
    GraphCaptureStorageState& state);

// Records that the current thread no longer tracks tensor storages for a
// graph capture.
void ClearCurrentThreadGraphCaptureStorage();

// Returns a placeholder for the contents of `host`, a pinned CPU tensor that
// the graph capture in progress on the current thread copies to the TPU device
// `device_index`, so that every replay copies the contents that `host` has at
// replay time. Returns an error if the copy is not on an enrolled capture
// stream.
absl::StatusOr<DeviceBufferRef> CreateCapturedHostInput(
    const at::Tensor& host, c10::DeviceIndex device_index);

// Hook invoked when `CreateCapturedHostInput` records a pinned host-to-device
// copy on an enrolled capture stream.
using CaptureHostInputHook =
    absl::Status (*)(const DeviceBufferRef& placeholder, DeviceStreamId stream);
void RegisterCaptureHostInputHook(CaptureHostInputHook hook);

// Hook invoked when a graph capture overwrites a non-empty tensor storage on an
// enrolled capture stream.
using CaptureStorageWriteHook = void (*)(DeviceStreamId stream);
void RegisterCaptureStorageWriteHook(CaptureStorageWriteHook hook);

// Registers `outputs` (pending buffers representing outputs of a precompiled
// executable captured on `state.capture_stream`) so other threads cannot read
// or overwrite them during capture and `ClearCapturedDeferredStorages()` clears
// any created storages holding them when capture ends.
void RegisterCapturedExecutableOutputs(
    GraphCaptureStorageState& state, absl::Span<const DeviceBufferRef> outputs);

enum class StorageClearMode { kNormal, kAborted };
// Replaces the buffers of storages created during capture that still hold a
// captured DeferredOp or placeholder. When `mode` is `kNormal`, replaces them
// with empty buffers so they remain readable before the first replay (must be
// called after EndGraphCapture() so creating empty buffers is not captured).
// When `mode` is `kAborted`, poisons them under slot locks without acquiring
// the Python GIL or constructing a Python context, so abort paths can run under
// `abort_mu_` and before EndGraphCapture(). Must be called after the captured
// DeferredOps have been extracted from the capture stream.
absl::Status ClearCapturedDeferredStorages(
    const CapturedGraphStorages& captured,
    StorageClearMode mode = StorageClearMode::kNormal);

// Returns an error if a graph capture is in progress on the current thread and
// `storage` existed before it began: capture cannot restore the original size
// of such a storage when it ends.
absl::Status ValidateStorageResizableDuringGraphCapture(
    const c10::Storage& storage);

// Returns an error if `storage` holds a copy-on-write DataPtr that cannot be
// overwritten on TPU.
absl::Status ValidateStorageWritable(const c10::Storage& storage);

// Replaces `storage`'s DataPtr with `new_data_ptr`, updating active graph
// capture created-slot tracking if the calling thread is capturing a graph.
void ReplaceStorageDataPtr(const c10::Storage& storage,
                           c10::DataPtr new_data_ptr);

// Replaces the base DeviceBufferRef of `storage` with `buffer`, without moving
// any data. Requires `buffer` to have the same size in bytes as the current
// base buffer of `storage`.
absl::Status AssignBufferToStorage(DeviceBufferRef buffer,
                                   const c10::Storage& storage);

// Returns the C10 allocator singleton for TPU.
// Not to be confused with TpuPinnedAllocator (see host_allocator.h) which is
// the host-side allocator; this allocator is for device-side memory that is
// managed by the TPU backend.
c10::Allocator* GetTpuAllocator();

// Allocates a fresh non-zero memory pool ID for `torch.accelerator.Graph`.
[[nodiscard]] c10::MempoolId_t AllocateGraphMempoolId();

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
