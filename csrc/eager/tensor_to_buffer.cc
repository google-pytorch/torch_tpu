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

#include "csrc/eager/tensor_to_buffer.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "ATen/core/ATen_fwd.h"
#include "ATen/core/CachingHostAllocator.h"
#include "absl/algorithm/container.h"
#include "absl/base/no_destructor.h"
#include "absl/base/nullability.h"
#include "absl/base/optimization.h"
#include "absl/log/absl_check.h"
#include "absl/log/absl_log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_join.h"
#include "absl/types/span.h"
#include "c10/core/Allocator.h"
#include "c10/core/CachingDeviceAllocator.h"
#include "c10/core/DefaultDtype.h"
#include "c10/core/Device.h"
#include "c10/core/DispatchKey.h"
#include "c10/core/DispatchKeySet.h"
#include "c10/core/ScalarTypeToTypeMeta.h"
#include "c10/core/Storage.h"
#include "c10/core/StorageImpl.h"
#include "c10/core/Stream.h"
#include "c10/core/TensorImpl.h"
#include "c10/core/impl/COW.h"
#include "c10/core/impl/COWDeleter.h"
#include "c10/core/impl/DeviceGuardImplInterface.h"
#include "c10/core/impl/VirtualGuardImpl.h"
#include "c10/util/Optional.h"
#include "c10/util/UniqueVoidPtr.h"
#include "c10/util/intrusive_ptr.h"
#include "csrc/common/device_type.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/dtype.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/layout_utils.h"
#include "csrc/common/macro_utils.h"
#include "csrc/common/to_string.h"
#include "torch/headeronly/core/DeviceType.h"
#include "torch/headeronly/core/Layout.h"
#include "torch/headeronly/core/MemoryFormat.h"
#include "torch/headeronly/core/ScalarType.h"
#include "xla/tsl/framework/allocator.h"
#if !TT_TORCH_VERSION_GE(2, 16)
#include <variant>
#endif
#include "csrc/common/utils.h"
#include "csrc/common/warnings.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/device_buffer_utils.h"
#include "csrc/eager/eager_mode.h"
#include "csrc/eager/graph_capture_state.h"
#include "csrc/eager/graph_capture_storage.h"
#include "csrc/eager/host_allocator.h"
#include "csrc/eager/materialize.h"
#include "csrc/eager/storage_slot.h"
#include "csrc/eager/structured_log_buffer.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/python_context.h"
#include "csrc/pjrt/pjrt_state.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "tsl/profiler/lib/traceme.h"

namespace torch_tpu {
namespace {

// Overwrites `storage`'s buffer outside graph capture. For a unique
// copy-on-write storage, unwraps the COW wrapper in place without cloning so
// `storage.data_ptr().get()` is preserved. For a shared copy-on-write storage,
// replaces the COW `DataPtr` directly with a fresh owning `DataPtr`, avoiding a
// throwaway `FillUninitialized` buffer allocation that could prematurely
// execute the stream mid-dispatch in `kDeferNever` modes.
absl::Status OverwriteNonCapturedStorageSlot(const c10::Storage& storage,
                                             DeviceBufferRef buffer_ref) {
  if (ABSL_PREDICT_FALSE(c10::impl::cow::is_cow_data_ptr(storage.data_ptr()))) {
    TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Requires C++ construction of an
                   // allocator-less PrivateUse1 COW storage.
        storage.allocator() == GetTpuAllocator(), error::kFailedPrecondition)
        << "cannot materialize a copy-on-write TPU storage without "
           "TpuAllocator";
#if TT_TORCH_VERSION_GE(2, 16)
    const auto* const cow_ref =
        storage.data_ptr().cast_context<c10::impl::cow::COWReference>(
            c10::impl::cow::cow_deleter);
    if (cow_ref != nullptr && cow_ref->ctx != nullptr &&
        cow_ref->ctx->is_unique()) {
      // Unwraps the unique COW reference in place: `materialize_cow()` takes
      // back the original slot without cloning, preserving `data_ptr().get()`.
      storage.mutable_data_ptr();
    } else {
      storage.set_data_ptr_noswap(
          MakeDataPtr(std::move(buffer_ref), storage.device().index()));
      return absl::OkStatus();
    }
#else
    // PyTorch < 2.16 stores `COWDeleterContext*` directly as the `DataPtr`
    // context (before `COWReference` and `is_unique()` were added).
    auto* const cow_ctx =
        storage.data_ptr().cast_context<c10::impl::cow::COWDeleterContext>(
            c10::impl::cow::cow_deleter);
    const c10::Device device = storage.device();
    if (cow_ctx != nullptr) {
      auto result = cow_ctx->decrement_refcount();
      // The refcount was already decremented above, so release the old context
      // before replacing `data_ptr_` so `cow_deleter` does not run twice.
      storage.unsafeGetStorageImpl()
          ->_mutable_data_ptr_no_checks()
          .release_context();
      if (auto* last_ref =
              std::get_if<c10::impl::cow::COWDeleterContext::LastReference>(
                  &result)) {
        const c10::DeleterFnPtr deleter = last_ref->get_deleter();
        void* const raw_ptr = last_ref->release();
        internal::SetDataPtrNoSwapClearingMaterializer(
            storage, c10::DataPtr(raw_ptr, raw_ptr, deleter, device));
      } else {
        internal::SetDataPtrNoSwapClearingMaterializer(
            storage, MakeDataPtr(std::move(buffer_ref), device.index()));
        return absl::OkStatus();
      }
    } else {
      internal::SetDataPtrNoSwapClearingMaterializer(
          storage, MakeDataPtr(std::move(buffer_ref), device.index()));
      return absl::OkStatus();
    }
#endif
  }
  DeviceBufferRef& slot = internal::GetStorageSlot(storage);
  if (slot == buffer_ref) {
    return absl::OkStatus();
  }
  internal::ReplaceSlotBuffer(slot, std::move(buffer_ref));
  return absl::OkStatus();
}

// Overwrites the referent of the storage's data_ptr to be the new buffer_ref.
//
// This does *not* modify the ctx_ or deleter of the data_ptr. This is because
// PyTorch will sometimes create "borrowing" DataPtrs, which share the data_
// of another "owning" DataPtr, but where the deleter is a no-op for the
// borrowing pointer and DeleteDeviceBufferRef for the owning pointer.
//
// An in-place write (AssignBufferToAtTensor) on a "borrowing" DataPtr should
// be reflected in the owning DataPtr and other borrowing DataPtrs as well;
// this means that the address of the data_ must be unchanged, but needs to be
// replaced with the SharedDeviceBufferList and list index of the new
// buffer_ref so that it references the updated data. The one exception is
// materializing a shared copy-on-write storage outside capture, which installs
// a fresh owning slot so lazy clones keep observing the original buffer.
absl::Status OverwriteDataPtr(const c10::Storage& storage,
                              DeviceBufferRef buffer_ref) {
  if (ABSL_PREDICT_FALSE(internal::IsGraphCaptureStorageTrackingActive())) {
    TT_ASSIGN_OR_RETURN(
        std::optional<DeviceBufferRef> unconsumed,
        internal::TryWriteCapturedStorage(storage, std::move(buffer_ref)));
    if (!unconsumed.has_value()) {
      return absl::OkStatus();
    }
    buffer_ref = std::move(*unconsumed);
  }
  return OverwriteNonCapturedStorageSlot(storage, std::move(buffer_ref));
}

absl::Status NullDataPtrFakeTensorError() {
  return TT_ERROR(  // ERROR_COV_INFEASIBLE=FakeTensor __torch_dispatch__
                    // intercepts ops before reaching C++
             error::kPythonNotImplementedError)
         << "tensor is on the custom PrivateUse1 device. But its storage "
            "data_ptr is null. This is usually caused by FakeTensor being "
            "run on TPU ops. And it is not supported";
}

absl::Status ValidateTpuStorage(const c10::Storage& storage) {
  TT_RET_CHECK(storage.device_type() == GetPrivateUse1DeviceType(),
               error::kInvalidArgument)
      << "expected storage to be on " << GetPrivateUse1DeviceDebugName()
      << ", got " << storage.device();

  if (ABSL_PREDICT_FALSE(!storage.data_ptr())) {
    return NullDataPtrFakeTensorError();
  }

  ABSL_CHECK(storage.allocator() == nullptr ||  // CRASH_OK
             storage.allocator() == GetTpuAllocator())
      << "Owning tensor storage must be allocated by TpuAllocator. This is a "
         "TorchTPU bug.";
  return absl::OkStatus();
}

absl::Status ValidateTpuTensorStorage(const at::Tensor& tensor) {
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=checked by dispatcher/caller before
                 // GetBufferImpl
      tensor.defined(), error::kInvalidArgument)
      << "tensor is undefined";

  TT_RET_CHECK(tensor.device().type() == GetPrivateUse1DeviceType(),
               error::kInvalidArgument)
      << "expected tensor to be on " << GetPrivateUse1DeviceDebugName()
      << ", got " << tensor.device();

  const c10::Storage& storage = tensor.storage();
  if (ABSL_PREDICT_FALSE(!storage.data_ptr() &&
                         storage.device_type() == c10::DeviceType::Meta)) {
    return NullDataPtrFakeTensorError();
  }

  return ValidateTpuStorage(storage);
}

absl::StatusOr<std::optional<DeviceBufferRef>> GetBufferImpl(
    const at::Tensor& tensor, std::optional<DonateBase> donate_base,
    const internal::CaptureReadMode read_mode) {
  ABSL_DCHECK(read_mode == internal::CaptureReadMode::kTrackCapture ||
              !donate_base.has_value());
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=checked by dispatcher/caller before
                 // GetBufferImpl
      tensor.defined(), error::kInvalidArgument)
      << "tensor is undefined";
  TT_ASSIGN_OR_RETURN(DeviceBufferRef base_buffer_ref,
                      read_mode == internal::CaptureReadMode::kPeek
                          ? PeekBaseBuffer(tensor)
                          : GetBaseBuffer(tensor));
  TT_ASSIGN_OR_RETURN(const TpuLayout tpu_layout, ResolveTpuLayout(tensor));

  if (!tensor.is_conj() && tensor.is_contiguous() &&
      tensor.storage_offset() == 0 &&
      tpu_layout.sizes == base_buffer_ref.dimensions() &&
      tpu_layout.element_type == base_buffer_ref.element_type()) {
    ABSL_VLOG(1) << "[GetBuffer] Tensor is a contiguous base, "
                    "returning base buffer.";
    return base_buffer_ref;
  }

  if (!donate_base.has_value()) {
    return std::nullopt;
  }
  return CreateViewDeviceBufferRef(base_buffer_ref, tpu_layout,
                                   tensor.is_conj(), *donate_base);
}

absl::StatusOr<DeviceBufferRef> ReadStorageSlot(
    const c10::Storage& storage, const internal::CaptureReadMode read_mode) {
  if (ABSL_PREDICT_FALSE(internal::IsGraphCaptureStorageTrackingActive())) {
    return internal::ReadCapturedStorageSlot(storage, read_mode);
  }
  return internal::GetStorageSlot(storage);
}

}  // namespace

absl::Status ReplaceStorageDataPtr(const c10::Storage& storage,
                                   c10::DataPtr new_data_ptr) {
  if (ABSL_PREDICT_FALSE(internal::IsGraphCaptureStorageTrackingActive())) {
    return internal::ReplaceCapturedStorageDataPtr(storage,
                                                   std::move(new_data_ptr));
  }
  internal::SetDataPtrNoSwapClearingMaterializer(storage,
                                                 std::move(new_data_ptr));
  return absl::OkStatus();
}

absl::Status AssignBufferToAtTensor(DeviceBufferRef result_buf,
                                    const at::Tensor& tensor,
                                    bool enable_autodonation,
                                    bool bump_version) {
  TT_RET_CHECK(tensor.device().type() == GetPrivateUse1DeviceType(),
               error::kInvalidArgument)
      << "expected tensor to be on " << GetPrivateUse1DeviceDebugName()
      << ", got " << tensor.device().str();
  ABSL_VLOG(1)
      << "[AssignBufferToAtTensor] Assigning DeviceBufferRef to existing "
         "tensor\n"
      << result_buf.DebugString() << "\n"
      << "\nTensor:" << ToString(tensor)
      << "\n\tscalar_type: " << ToString(tensor.scalar_type())
      << "\n\tsizes: " << ToString(tensor.sizes())
      << "\n\tstrides: " << ToString(tensor.strides())
      << (tensor.is_contiguous() ? " (contiguous)" : " (non-contiguous)")
      << "\n\tstorage nbytes: " << tensor.storage().nbytes()
      << "\n\tstorage offset: " << tensor.storage_offset();

  // It's a critical failure if we are trying to write a buffer to a tensor
  // with the wrong amount or type of data; we need a 1:1 byte mapping from
  // the logical tensor elements to the buffer elements.
  // However, we do allow at::Tensors to be backed by DeviceBufferRefs of
  // view-equivalent shapes, for example, a (10, 10) tensor may be backed by
  // a DeviceBufferRef of shape (100,), or vice-versa.
  // Shape alignments will be handled by view decomposition logic on extraction
  // during GetBuffer later, if and only if required.
  TT_ASSIGN_OR_RETURN(const TpuLayout tpu_layout, ResolveTpuLayout(tensor));
  ABSL_CHECK_EQ(result_buf.element_type(),  // CRASH_OK
                tpu_layout.element_type);

  // Calculate expected number of elements from the resolved TPU layout.
  // This already accounts for FP4 size doubling.
  int64_t expected_elements = 1;
  for (const int64_t size : tpu_layout.sizes) {
    TT_ASSIGN_OR_RETURN(expected_elements,
                        SafeMultiply(expected_elements, size));
  }

  ABSL_CHECK_EQ(result_buf.num_elements(), expected_elements)  // CRASH_OK
      << "Cannot assign buffer of size " << result_buf.num_elements()
      << " to tensor of shape " << ToString(tensor.sizes())
      << " (resolved TPU layout shape: " << ToString(tpu_layout.sizes)
      << ", expected elements: " << expected_elements << ")."
      << (tpu_layout.element_type == mlir::ElementType::F4E2M1FN
              ? " For FP4 tensors, the expected element count is doubled "
                "because they are packed 2-per-byte in PyTorch."
              : "");

  if (result_buf.num_elements() == 0) {
    // Writing 0 elements is a no-op.
    return absl::OkStatus();
  }

  // A full overwrite will replace every byte of the original base buffer, so
  // the base buffer can simply be dropped and doesn't need explicit donation.
  const bool full_overwrite =
      tensor.storage_offset() == 0 &&
      tensor.storage().nbytes() == result_buf.size_bytes();
  // A full overwrite that is also contiguous and non-conjugate doesn't require
  // a view inversion at all.
  const bool is_contiguous_overwrite =
      full_overwrite && tensor.is_contiguous() && !tensor.is_conj();

  if (is_contiguous_overwrite) {
    TT_RETURN_IF_ERROR(ValidateTpuTensorStorage(tensor));
    // The result_buf can be used directly as the new storage buffer.
    //
    // It's possible for an operation like
    // ```
    //   a = torch.zeros(100)
    //   b = a.view(10, 10)
    //   b.add_(1.0)
    // ```
    // to change the shape of the base DeviceBufferRef from one contiguous shape
    // to another equivalent shape, in this case (100,) -> (10, 10). In some
    // sense, this changes from `b` being a view of `a`, to `a` being a view
    // of `b`, in a "last write wins" ordering.
    //
    // In this case, the base can still be donated to the `add_` operation, but
    // not into an AsStridedInverse view operation (since none is created).
    ABSL_VLOG(2) << "[AssignBufferToAtTensor] Directly assigning contiguous "
                    "base buffer of "
                 << result_buf.size_bytes() << " bytes.";

    // Overwrite the c10::DataPtr in storage to use the new DeviceBufferRef.
    // This ensures that all active views on this same contiguous base tensor
    // will be updated by the write.
    TT_RETURN_IF_ERROR(
        OverwriteDataPtr(tensor.storage(), std::move(result_buf)));
  } else {
    TT_ASSIGN_OR_RETURN(DeviceBufferRef base_buffer_ref, GetBaseBuffer(tensor));
    // Writing non-boolean data to a boolean buffer requires changing the
    // data type of the storage to UINT8 to avoid losing data; this prevents
    // donation.
    const bool write_bytes_to_bool =
        base_buffer_ref.element_type() == mlir::ElementType::PRED &&
        result_buf.element_type() != mlir::ElementType::PRED;

    // We can donate the base buffer if:
    //  - Autodonation is enabled, and
    //  - The write is not a full overwrite of the base buffer, and
    //  - The base buffer doesn't need expansion to hold non-boolean data, and
    //  - The storage holds an owning non-COW TPU DataPtr, and
    //  - We're overwriting the last live data pointer of the base buffer.
    const bool auto_donate =
        enable_autodonation && !full_overwrite && !write_bytes_to_bool &&
        internal::IsOwningTpuDataPtr(tensor.storage().data_ptr()) &&
        base_buffer_ref.live_data_ptrs() <= 1;

    TT_ASSIGN_OR_RETURN(DeviceBufferRef new_base_buffer_ref,
                        CreateInverseViewDeviceBufferRef(
                            std::move(base_buffer_ref), std::move(result_buf),
                            tpu_layout, tensor.is_conj(),
                            /*donate_base=*/auto_donate));

    // Overwrite the c10::DataPtr in storage to use the new DeviceBufferRef.
    // All reads that happened before the write will be unaffected, but reads
    // to all extant views will reflect the new value on later accesses.
    TT_RETURN_IF_ERROR(
        OverwriteDataPtr(tensor.storage(), std::move(new_base_buffer_ref)));
  }

  // Bump the version counter for autograd in-place tracking and
  // functionalization.
  if (bump_version) {
    tensor.unsafeGetTensorImpl()->bump_version();
  }

  ABSL_VLOG(1) << "[AssignBufferToAtTensor] Final tensor after assignment:"
               << ToString(tensor)
               << "\nscalar_type: " << ToString(tensor.scalar_type())
               << "\nsizes: " << ToString(tensor.sizes())
               << "\nstrides: " << ToString(tensor.strides())
               << (tensor.is_contiguous() ? " (contiguous)"
                                          : " (non-contiguous)")
               << "\nstorage nbytes: " << tensor.storage().nbytes()
               << "\nstorage offset: " << tensor.storage_offset();
  return absl::OkStatus();
}

bool IsFullStorageReinterpretView(const at::Tensor& tensor,
                                  const DeviceBufferRef& base) {
  if (!tensor.defined() || tensor.is_conj() || !tensor.is_contiguous() ||
      tensor.storage_offset() != 0) {
    return false;
  }
  if (!base.dynamic_dimensions().empty() || base.on_device_shape_is_dynamic()) {
    return false;
  }
  const size_t base_bytes = base.size_bytes();
  if (tensor.nbytes() != base_bytes ||
      tensor.storage().nbytes() != base_bytes) {
    return false;
  }
  const absl::StatusOr<mlir::ElementType> tensor_type =
      ConvertTo<mlir::ElementType>(tensor.scalar_type());
  if (!tensor_type.ok()) {
    return false;
  }
  // Only types whose XLA representation is a whole number of bytes can be
  // reinterpreted byte-for-byte; this excludes PRED (1 bit) and the packed
  // 4-bit types.
  return XlaEquivalentBitwidth(*tensor_type) % 8 == 0 &&
         XlaEquivalentBitwidth(base.element_type()) % 8 == 0;
}

absl::Status AssignBufferAsStorageBase(DeviceBufferRef new_base,
                                       const at::Tensor& tensor) {
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Checked by caller.
      IsFullStorageReinterpretView(tensor, new_base), error::kInvalidArgument)
      << "tensor of dtype " << ToString(tensor.scalar_type()) << " and shape "
      << ToString(tensor.sizes()) << " with storage of "
      << tensor.storage().nbytes()
      << " bytes is not a full-storage reinterpretation of buffer "
      << new_base.DebugString();
  ABSL_VLOG(2) << "[AssignBufferAsStorageBase] Replacing storage base with "
               << new_base.DebugString() << " for tensor of dtype "
               << ToString(tensor.scalar_type()) << " and shape "
               << ToString(tensor.sizes());

  // Overwrite the c10::DataPtr in storage to use the new DeviceBufferRef, so
  // that all views sharing the storage observe the write.
  TT_RETURN_IF_ERROR(OverwriteDataPtr(tensor.storage(), std::move(new_base)));

  // Bump the version to tell PyTorch how to handle functionalization
  tensor.unsafeGetTensorImpl()->bump_version();
  return absl::OkStatus();
}

absl::StatusOr<DeviceBufferRef> GetBaseBuffer(const at::Tensor& tensor) {
  TT_RETURN_IF_ERROR(ValidateTpuTensorStorage(tensor));
  return ReadStorageSlot(tensor.storage(),
                         internal::CaptureReadMode::kTrackCapture);
}

absl::StatusOr<DeviceBufferRef> GetBaseBuffer(const c10::Storage& storage) {
  TT_RETURN_IF_ERROR(ValidateTpuStorage(storage));
  return ReadStorageSlot(storage, internal::CaptureReadMode::kTrackCapture);
}

absl::StatusOr<DeviceBufferRef> PeekBaseBuffer(const at::Tensor& tensor) {
  TT_RETURN_IF_ERROR(ValidateTpuTensorStorage(tensor));
  return ReadStorageSlot(tensor.storage(), internal::CaptureReadMode::kPeek);
}

absl::StatusOr<DeviceBufferRef> PeekBaseBuffer(const c10::Storage& storage) {
  TT_RETURN_IF_ERROR(ValidateTpuStorage(storage));
  return ReadStorageSlot(storage, internal::CaptureReadMode::kPeek);
}

absl::StatusOr<std::optional<DeviceBufferRef>> PeekBufferWithoutCreatingView(
    const at::Tensor& tensor) {
  return GetBufferImpl(tensor, /*donate_base=*/std::nullopt,
                       internal::CaptureReadMode::kPeek);
}

absl::StatusOr<DeviceBufferRef> GetBuffer(const at::Tensor& tensor,
                                          DonateBase donate_base) {
  TT_ASSIGN_OR_RETURN(std::optional<DeviceBufferRef> buffer,
                      GetBufferImpl(tensor, donate_base,
                                    internal::CaptureReadMode::kTrackCapture));
  return std::move(*buffer);
}

absl::StatusOr<DeviceBufferRef> GetBuffer(const at::Tensor& tensor) {
  return GetBuffer(tensor, DonateBase::kDoNotDonate);
}

absl::StatusOr<std::vector<DeviceBufferRef>> GetBuffers(
    absl::Span<const at::Tensor> tensors,
    absl::Span<const int64_t> donated_indices) {
  std::vector<DeviceBufferRef> buffers;
  buffers.reserve(tensors.size());
  if (donated_indices.empty()) {
    for (const auto& tensor : tensors) {
      TT_ASSIGN_OR_RETURN(DeviceBufferRef buffer, GetBuffer(tensor));
      buffers.push_back(std::move(buffer));
    }
  } else {
    for (int64_t i = 0; i < tensors.size(); ++i) {
      const DonateBase donate_base =
          (absl::c_find(donated_indices, i) != donated_indices.end())
              ? DonateBase::kDonate
              : DonateBase::kDoNotDonate;
      TT_ASSIGN_OR_RETURN(DeviceBufferRef buffer,
                          GetBuffer(tensors[i], donate_base));
      buffers.push_back(std::move(buffer));
    }
  }
  return buffers;
}

absl::StatusOr<std::vector<DeviceBufferRef>> GetBuffers(
    absl::Span<const at::Tensor> tensors) {
  return GetBuffers(tensors, {});
}

c10::Storage MakeStorage(DeviceBufferRef buffer_ref,
                         std::optional<c10::DeviceIndex> device_idx_opt) {
  const c10::DeviceIndex device_idx =
      device_idx_opt.value_or(buffer_ref.device_index());
  ABSL_VLOG(1) << "[MakeStorage] Received DeviceBufferRef with dims: ["
               << absl::StrJoin(buffer_ref.dimensions(), ",") << "]"
               << " and dtype: " << ToString(buffer_ref.element_type())
               << " on device_idx: " << static_cast<int>(device_idx);
  const auto size = buffer_ref.size_bytes();
  c10::Storage storage(c10::make_intrusive<c10::StorageImpl>(
      c10::StorageImpl::use_byte_size_t(), size,
      MakeDataPtr(std::move(buffer_ref), device_idx), GetTpuAllocator(),
      /*resizable=*/true));
  if (ABSL_PREDICT_FALSE(internal::IsGraphCaptureStorageTrackingActive())) {
    internal::RecordCreatedCapturedStorage(storage);
  }
  return storage;
}

at::Tensor MakeTensor(DeviceBufferRef buffer_ref,
                      std::optional<c10::DeviceIndex> device_idx_opt) {
  const c10::DeviceIndex device_idx =
      device_idx_opt.value_or(buffer_ref.device_index());
  ABSL_VLOG(1) << "[MakeTensor] Creating new ATen tensor for "
               << buffer_ref.DebugString()
               << " on device_idx: " << static_cast<int>(device_idx);

  const auto dtype = ConvertTo<at::ScalarType>(buffer_ref.element_type());
  auto caffe2_type_meta = c10::scalarTypeToTypeMeta(dtype);
  Dimensions sizes = CopyIntVector(buffer_ref.dimensions());
  if (buffer_ref.element_type() == mlir::ElementType::F4E2M1FN) {
    ABSL_CHECK(!sizes.empty());         // CRASH_OK
    ABSL_CHECK_EQ(sizes.back() % 2, 0)  // CRASH_OK
        << "Last dimension of FP4 must be even, got " << sizes.back();
    sizes.back() /= 2;
  }

  c10::Storage storage = MakeStorage(std::move(buffer_ref), device_idx);
  at::Tensor tensor(c10::make_intrusive<c10::TensorImpl>(
      std::move(storage), c10::DispatchKeySet(c10::DispatchKey::PrivateUse1),
      caffe2_type_meta));
  tensor.unsafeGetTensorImpl()->set_sizes_contiguous(sizes);
  tensor.unsafeGetTensorImpl()->set_storage_offset(0);
  ABSL_VLOG(1) << "[MakeTensor] Final ATen tensor created:" << ToString(tensor)
               << "\nscalar_type: " << ToString(tensor.scalar_type())
               << "\nsizes: " << ToString(tensor.sizes())
               << "\nstrides: " << ToString(tensor.strides())
               << (tensor.is_contiguous() ? " (contiguous)"
                                          : " (non-contiguous)")
               << "\nstorage nbytes: " << tensor.storage().nbytes()
               << "\nstorage offset: " << tensor.storage_offset();
  ABSL_CHECK_EQ(tensor.device().type(),  // CRASH_OK
                GetPrivateUse1DeviceType())
      << "Tensor created does NOT have PrivateUse1 device type.";
  return tensor;
}

class TpuAllocator final : public c10::DeviceAllocator {
 public:
  TpuAllocator() = default;

  // This class is move-only.
  TpuAllocator(TpuAllocator&& other) = default;
  TpuAllocator& operator=(TpuAllocator&& other) = default;
  TpuAllocator(const TpuAllocator&) = delete;
  TpuAllocator& operator=(const TpuAllocator&) = delete;

  c10::DataPtr allocate(size_t nbytes) override {
    ScopedPythonContextCapturer _(OpName::kTorchTpuStorageAllocate);
    return TranslateTtErrorToC10Error([nbytes]() -> c10::DataPtr {
      // Graph capture tracks the storages created by MakeStorage. A storage
      // allocated directly via TpuAllocator would be mistaken for one that
      // existed before capture. FX sub-traces bypass capture tracking.
      TT_CHECK_THROW(GetEagerMode() == EagerMode::kInternalCompileFxGraph ||
                         !IsGraphCaptureActive(),
                     error::kFailedPrecondition)
          << "cannot allocate an untyped storage while capturing a graph";
      // Propagate the initialization error (e.g. VFIO collision) instead of a
      // generic one.
      TT_THROW_IF_ERROR(PjrtBackend::GetInstance().EnsureInitialized());
      // Check that the size_t does not overflow an int64_t.
      // This function is only ever called from PyTorch so safe to throw an
      // exception on failure.
      TT_CHECK_THROW(  // ERROR_COV_INFEASIBLE=PyTorch checks size overflow
                       // before TpuAllocator::allocate
          nbytes <= static_cast<size_t>(std::numeric_limits<int64_t>::max()),
          error::kResourceExhausted)
          << "allocation size " << nbytes
          << " overflows as a signed 64-bit integer";

      // Allocated DeviceBufferRef will be equivalent to
      // torch.empty(nbytes, dtype=torch.uint8) with
      // fill_uninitialized_memory=True, which fills the buffer with 0xFF bytes.
      TT_ASSIGN_OR_THROW(auto buffer_ref, CreateEmptyDeviceBufferRef(
                                              {static_cast<int64_t>(nbytes)},
                                              mlir::ElementType::UI8));
      // Tag the DataPtr with the device index the buffer was created on (the
      // current device of the calling thread), so that the tensor's device
      // metadata matches the events queue the buffer belongs to.
      const c10::DeviceIndex device_idx = buffer_ref.device_index();
      return MakeDataPtr(std::move(buffer_ref), device_idx);
    });
  }

  // Performs an O(1) shallow copy of the immutable `DeviceBufferRef` slot from
  // `src` to `dest` (used by PyTorch's copy-on-write storage materialization).
  void copy_data(void* dest, const void* src,
                 std::size_t /*count*/) const override {
    TranslateTtErrorToC10Error([dest, src]() { CopySlotData(dest, src); });
  }

  bool is_simple_data_ptr(const c10::DataPtr& data_ptr) const override {
    return data_ptr.get() == data_ptr.get_context() &&
           internal::IsOwningTpuDataPtr(data_ptr);
  }

  c10::DeleterFnPtr raw_deleter() const override {
    return internal::DeleteDeviceBufferRef;
  }

  // `torch.accelerator.memory_stats()` and `reset_peak_memory_stats()` skip
  // the allocator until it's initialized, so that, like CUDA's, querying memory
  // before the TPU runtime is initialized doesn't initialize it.
  bool initialized() override {
    return PjrtBackend::GetInstance().IsInitialized();
  }

  void emptyCache(c10::MempoolId_t mempool_id) override {
    // No-op for now as PjRt handles memory management.
  }

  void recordStream(const c10::DataPtr& ptr, c10::Stream stream) override {
    // No-op for now.
  }

  c10::CachingDeviceAllocator::DeviceStats getDeviceStats(
      c10::DeviceIndex device) override {
    ValidateDevice(device);
    c10::CachingDeviceAllocator::DeviceStats stats;
    auto pjrt_stats_or = PjrtBackend::GetInstance().GetAllocatorStats();
    if (!pjrt_stats_or.ok()) {
      TT_WARN(WarningCategory::kPerformance,
              "Failed to get allocator stats: ", pjrt_stats_or.status());
      return stats;
    }
    const auto& pjrt_stats = pjrt_stats_or.value();

    // Map available stats
    using StatType = c10::CachingAllocator::StatType;

    stats.allocated_bytes[static_cast<size_t>(StatType::AGGREGATE)].current =
        pjrt_stats.bytes_in_use + pjrt_stats.bytes_reserved;
    stats.allocated_bytes[static_cast<size_t>(StatType::AGGREGATE)].peak =
        pjrt_stats.peak_allocated_bytes;

    stats.active_bytes[static_cast<size_t>(StatType::AGGREGATE)].current =
        pjrt_stats.bytes_in_use;
    stats.active_bytes[static_cast<size_t>(StatType::AGGREGATE)].peak =
        pjrt_stats.peak_bytes_in_use;

    // The reserved memory is the memory that the allocator holds. Unlike
    // PyTorch's caching allocators, PJRT doesn't hold on to freed memory, so
    // it's the allocated memory, which includes the memory that the runtime
    // reserves, e.g. for the temporaries of programs.
    stats.reserved_bytes[static_cast<size_t>(StatType::AGGREGATE)] =
        stats.allocated_bytes[static_cast<size_t>(StatType::AGGREGATE)];

    // num_allocs -> allocation[all].current
    stats.allocation[static_cast<size_t>(StatType::AGGREGATE)].current =
        pjrt_stats.num_allocs;

    return stats;
  }

  void resetAccumulatedStats(c10::DeviceIndex device) override {
    ValidateDevice(device);
    TT_WARN_ONCE(
        WarningCategory::kTorchTpu,
        "torch.accelerator.memory.reset_accumulated_memory_stats is not "
        "implemented for TPU.");
  }

  void resetPeakStats(c10::DeviceIndex device) override {
    // Like `initialized()`, so that resetting the peak stats before the TPU
    // runtime is initialized doesn't initialize it (`ValidateDevice()` would).
    // PyTorch 2.13+ already skips this call until `initialized()`; older
    // PyTorch doesn't.
    // TODO: b/585211199 - Remove once the minimum PyTorch version is >= 2.13.
    if (!initialized()) {
      return;
    }
    ValidateDevice(device);
    auto status = PjrtBackend::GetInstance().ClearAllocatorStats();
    if (!status.ok()) {
      TT_WARN(WarningCategory::kPerformance,
              "Failed to reset peak memory stats: ", status.ToString());
    }
  }

  std::pair<size_t, size_t>  // STD_PAIR_OK=dictated by PyTorch.
  getMemoryInfo(c10::DeviceIndex device) override {
    ValidateDevice(device);
    auto pjrt_stats_or = PjrtBackend::GetInstance().GetAllocatorStats();
    if (!pjrt_stats_or.ok()) {
      TT_WARN(WarningCategory::kPerformance,
              "Failed to get allocator stats: ", pjrt_stats_or.status());
      return {0, 0};
    }
    return internal::GetFreeAndTotalMemory(pjrt_stats_or.value());
  }

 private:
  static void CopySlotData(void* const dest, const void* const src) {
    ABSL_CHECK_NE(dest, nullptr)  // CRASH_OK=PyTorch allocator contract.
        << "Destination DataPtr is null. This is a TorchTPU bug.";
    ABSL_CHECK_NE(src, nullptr)  // CRASH_OK=PyTorch allocator contract.
        << "Source DataPtr is null. This is a TorchTPU bug.";
    auto* const dest_slot = static_cast<DeviceBufferRef*>(dest);
    const auto* const src_slot = static_cast<const DeviceBufferRef*>(src);
    TT_CHECK_THROW(  // ERROR_COV_INFEASIBLE=Requires cross-device COW
                     // materialization without a DeviceGuard.
        dest_slot->device_index() == src_slot->device_index(),
        error::kInvalidArgument)
        << "cannot materialize copy-on-write storage across different TPU "
           "devices (source device "
        << static_cast<int>(src_slot->device_index()) << ", destination device "
        << static_cast<int>(dest_slot->device_index()) << ")";
    internal::ReplaceSlotBuffer(*dest_slot, *src_slot);
  }

  static void ValidateDevice(c10::DeviceIndex device) {
    if (c10::impl::hasDeviceGuardImpl(GetPrivateUse1DeviceType())) {
      c10::impl::VirtualGuardImpl guard_impl(GetPrivateUse1DeviceType());
      guard_impl.getDefaultStream(
          c10::Device(GetPrivateUse1DeviceType(), device));
    }
  }
};

c10::Allocator* GetTpuAllocator() {
  static absl::NoDestructor<TpuAllocator> g_tpu_allocator;
  return g_tpu_allocator.get();
}

void RegisterTpuAllocator() {
  c10::SetAllocator(GetPrivateUse1DeviceType(), GetTpuAllocator());
  at::setHostAllocator(GetPrivateUse1DeviceType(), GetTpuPinnedAllocator());
}

namespace internal {

std::pair<size_t, size_t>  // STD_PAIR_OK=dictated by PyTorch.
GetFreeAndTotalMemory(const tsl::AllocatorStats& stats) {
  const size_t limit = stats.bytes_limit.value_or(0);
  const size_t used = stats.bytes_in_use + stats.bytes_reserved;
  return {used < limit ? limit - used : 0, limit};
}

}  // namespace internal

c10::DataPtr MakeDataPtr(DeviceBufferRef buffer_ref,
                         const c10::DeviceIndex device_idx) {
  if (ABSL_PREDICT_FALSE(internal::IsGraphCaptureStorageTrackingActive())) {
    TT_THROW_IF_ERROR(internal::ValidateMakeCapturedDataPtr(device_idx));
  }
  internal::AddDataPtrAlias(buffer_ref);
  auto* absl_nonnull const raw_ref_ptr =
      new DeviceBufferRef(std::move(buffer_ref));
  return c10::DataPtr(raw_ref_ptr, raw_ref_ptr, internal::DeleteDeviceBufferRef,
                      c10::Device(GetPrivateUse1DeviceType(), device_idx));
}

absl::StatusOr<DeviceBufferRef> MaterializeAndReturn(
    const at::Tensor& tensor, MaterializationReason reason) {
  tsl::profiler::TraceMe trace("MaterializeAndReturn");
  // There are three cases here, all handled the same way:
  //   1. `tensor` is not a view. In this case, materializing the view is the
  //      same as materializing the base, and will execute everything on the
  //      stream that `tensor` was created on.
  //   2. `tensor` is a view, and its base was created on the current stream. In
  //      this case, materializing the view will also force the base to
  //      materialize (because it has a live Tensor using it) as part of the
  //      same execution graph, along with everything else on `tensor'`s stream.
  //   3. `tensor` is a view, and its base was created on a different stream.
  //      This represents a cross-stream dependency; users are expected to
  //      coordinate cross-stream dependencies using Event.wait and syncs, so
  //      we assume that no further coordination is needed here. If this is not
  //      the case, we detect the error and fail (see execution_task.cc).
  //      Currently we also enforce this by blocking on Event creation (see
  //      tpu_hooks.cc) which handles the single-thread, multi-stream case.
  TT_ASSIGN_OR_RETURN(DeviceBufferRef view_buffer_ref, GetBuffer(tensor));
  TT_RETURN_IF_ERROR(Materialize(view_buffer_ref, reason));
  return view_buffer_ref;
}

namespace {

std::string LayoutToString(c10::optional<at::Layout> layout_opt) {
  if (layout_opt == at::Layout::Jagged) {
    return "torch.jagged";
  }
  if (layout_opt.has_value()) {
    std::stringstream ss;
    ss << layout_opt.value();
    return ss.str();
  }
  return "nullopt";  // Should not be reached.
}

}  // namespace

absl::StatusOr<at::Tensor> MakeEmptyMemoryFormat(
    at::IntArrayRef size, c10::optional<at::ScalarType> dtype_opt,
    c10::optional<at::Layout> layout_opt, c10::optional<at::Device> device_opt,
    c10::optional<bool> pin_memory_opt,
    c10::optional<at::MemoryFormat> memory_format_opt) {
  TT_RET_CHECK(!dtype_opt.has_value() ||
                   dtype_opt.value() != at::ScalarType::ComplexHalf,
               error::kPythonNotImplementedError)
      << "TorchTPU does not yet support dtype complex32";
  // Check that we support all the provided options.
  CheckDeviceIsTpu(device_opt, "empty");
  const auto layout = layout_opt.value_or(at::Layout::Strided);
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=PyTorch catches other layouts first.
      layout == at::Layout::Strided || layout == at::Layout::Jagged,
      error::kPythonNotImplementedError)
      << "expected layout to be either torch.strided or torch.jagged (other "
         "layouts are not yet supported), got "
      << LayoutToString(layout_opt);

  // If device_opt is unspecified, we use the global default dtype.
  TT_ASSIGN_OR_RETURN(const auto dtype,
                      ConvertTo<mlir::ElementType>(dtype_opt.value_or(
                          c10::get_default_dtype_as_scalartype())));

  Dimensions xla_sizes = CopyIntVector(size);
  if (dtype == mlir::ElementType::F4E2M1FN) {
    TT_RET_CHECK(!xla_sizes.empty(), error::kInvalidArgument)
        << "expected float4_e2m1fn_x2 tensors to be at least 1D, "
           "got 0D";
    // A PyTorch tensor of shape [..., N] of dtype float4_e2m1fn_x2 represents
    // N container elements (each 1 byte), which contain 2N packed FP4 values.
    // On the TPU/XLA side, FP4 elements are represented as unpacked 1-byte
    // elements. To store all 2N values, the TPU buffer must have a physical
    // size of 2N bytes. We achieve this by doubling the size of the last
    // dimension in the XLA shape.
    xla_sizes.back() *= 2;
  }

  // Create an empty DeviceBufferRef.
  TT_ASSIGN_OR_RETURN(DeviceBufferRef buffer,
                      CreateEmptyDeviceBufferRef(std::move(xla_sizes), dtype));
  at::Tensor result = MakeTensor(std::move(buffer));

  // MakeTensor defaults to a contiguous tensor, and so
  // does aten::empty().
  if (memory_format_opt.value_or(at::MemoryFormat::Contiguous) !=
      at::MemoryFormat::Contiguous) {
    // This may throw an error if the memory format is not supported for
    // the given tensor shape.
    result.unsafeGetTensorImpl()->empty_tensor_restride(
        memory_format_opt.value());
  }
  return result;
}

absl::StatusOr<at::Tensor> MakeEmptyTensor(
    at::IntArrayRef size, c10::ScalarType dtype,
    c10::optional<at::Device> device_opt) {
  return MakeEmptyMemoryFormat(size, dtype, /*layout_opt=*/c10::nullopt,
                               device_opt, /*pin_memory_opt=*/c10::nullopt,
                               /*memory_format_opt=*/c10::nullopt);
}

void AssignBufferToStorage(DeviceBufferRef buffer,
                           const c10::Storage& storage) {
  ABSL_DCHECK(!IsGraphCaptureActive());
  ABSL_DCHECK(!internal::IsGraphCaptureStorageTrackingActive());
  ABSL_DCHECK_EQ(PhysicalByteSize(buffer),
                 PhysicalByteSize(internal::GetStorageSlot(storage)));
  ABSL_DCHECK_EQ(buffer.device_index(), storage.device().index());
  TT_THROW_IF_ERROR(
      OverwriteNonCapturedStorageSlot(storage, std::move(buffer)));
}

}  // namespace torch_tpu
