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

#include "csrc/ops/resize/resize_aten_kernels.h"

#include <cstdint>
#include <utility>

#include "ATen/core/ATen_fwd.h"
#include "ATen/core/TensorBody.h"
#include "absl/log/absl_check.h"
#include "absl/log/absl_log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "c10/util/ArrayRef.h"
#include "c10/util/Optional.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/dtype.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/utils.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/graph_capture_storage.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "csrc/ops/as_strided/as_strided_aten_kernels.h"
#include "csrc/ops/macros/kernel.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/stride/stride_helper.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "torch/headeronly/core/MemoryFormat.h"
#include "torch/headeronly/core/ScalarType.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"

namespace torch_tpu {
namespace {

struct ResizePlan {
  Dimensions base_logical_dims;
  int64_t required_storage_bytes = 0;
  bool needs_growth = false;
};

absl::StatusOr<ResizePlan> PlanResizeTensor(const at::Tensor& self,
                                            c10::IntArrayRef size) {
  // Validate the requested new size against the tensor's logical dtype.
  // Compare the required storage span in bytes (storage_offset plus the new
  // elements when non-empty) against the current physical storage capacity in
  // bytes (implied by the base buffer) to determine whether storage must grow.
  TT_ASSIGN_OR_RETURN(const DeviceBufferRef peeked_base_buffer,
                      PeekBaseBuffer(self));
  Dimensions base_logical_dims = CopyIntVector(peeked_base_buffer.dimensions());
  if (peeked_base_buffer.element_type() == mlir::ElementType::F4E2M1FN) {
    ABSL_CHECK(!base_logical_dims.empty() &&  // CRASH_OK
               base_logical_dims.back() % 2 == 0);
    base_logical_dims.back() /= 2;
  }
  TT_ASSIGN_OR_RETURN(
      const int64_t old_storage_capacity_bytes,
      ValidateTensorByteSize(base_logical_dims,
                             peeked_base_buffer.element_type()));
  TT_ASSIGN_OR_RETURN(const auto self_mlir_dtype,
                      ConvertTo<mlir::ElementType>(self.scalar_type()));
  Dimensions new_size_vec = CopyIntVector(size);
  TT_ASSIGN_OR_RETURN(const int64_t new_tensor_bytes,
                      ValidateTensorByteSize(new_size_vec, self_mlir_dtype));
  // Match PyTorch's maybe_resize_storage_cpu and maybe_resize_storage_cuda:
  // zero-element tensors never grow storage even with a positive
  // storage_offset; non-empty tensors require capacity for both storage_offset
  // and the new elements.
  int64_t required_storage_bytes = 0;
  if (new_tensor_bytes > 0) {
    const int64_t self_element_size_bytes =
        xla::ShapeUtil::ByteSizeOfPrimitiveType(
            ConvertTo<xla::PrimitiveType>(self_mlir_dtype));
    TT_ASSIGN_OR_RETURN(
        const int64_t offset_bytes,
        SafeMultiply(self.storage_offset(), self_element_size_bytes));
    TT_ASSIGN_OR_RETURN(required_storage_bytes,
                        SafeAdd(offset_bytes, new_tensor_bytes));
  }
  const bool needs_growth = required_storage_bytes > old_storage_capacity_bytes;
  if (needs_growth) {
    TT_RETURN_IF_ERROR(
        ValidateStorageResizableDuringGraphCapture(self.storage()));
  }
  return ResizePlan{
      .base_logical_dims = std::move(base_logical_dims),
      .required_storage_bytes = required_storage_bytes,
      .needs_growth = needs_growth,
  };
}

}  // namespace

absl::Status ValidateResizeTensor(const at::Tensor& self,
                                  c10::IntArrayRef size) {
  return PlanResizeTensor(self, size).status();
}

absl::Status ResizeTensor(const at::Tensor& self, c10::IntArrayRef size) {
  TT_ASSIGN_OR_RETURN(const ResizePlan plan, PlanResizeTensor(self, size));
  if (!plan.needs_growth) {
    ABSL_VLOG(1) << "[C++ KERNEL AtenResize_] Required storage fits within "
                    "existing capacity. Updating layout on existing tensor "
                    "without allocating new storage.";
  } else {
    TT_ASSIGN_OR_RETURN(DeviceBufferRef base_buffer_ref, GetBaseBuffer(self));
    ABSL_VLOG(1) << "[C++ KERNEL AtenResize_] Resize is growing. Swapping "
                    "tensor storage with a new empty storage.";

    // Since the tensor being resized (self) might be a view with a different
    // dtype than its physical storage (e.g. a bool view of a uint32 tensor), we
    // must allocate the new storage using the base buffer's element type
    // (storage type). This preserves the element type of the shared storage and
    // avoids type mismatches when copying the existing data from the old
    // storage to the new one.
    const int64_t base_element_size_bytes =
        xla::ShapeUtil::ByteSizeOfPrimitiveType(
            ConvertTo<xla::PrimitiveType>(base_buffer_ref.element_type()));
    // required_storage_bytes > old_storage_capacity_bytes >= 0, so subtracting
    // 1 before dividing computes ceil_div without signed overflow near
    // INT64_MAX.
    const int64_t base_elements_needed =
        1 + (plan.required_storage_bytes - 1) / base_element_size_bytes;
    at::ScalarType base_scalar_type =
        ConvertTo<at::ScalarType>(base_buffer_ref.element_type());
    TT_ASSIGN_OR_RETURN(at::Tensor larger_empty,
                        MakeEmptyTensor({base_elements_needed},
                                        base_scalar_type, self.device()));

    // Take a view on the new tensor corresponding to the existing data.
    Strides base_strides = CalculateStridesContiguous(plan.base_logical_dims);
    TT_ASSIGN_OR_RETURN(at::Tensor view_on_empty,
                        AsStrided(larger_empty, plan.base_logical_dims,
                                  base_strides, /*storage_offset=*/0));

    // Copy the existing data into the view window. This will leave some
    // elements uninitialized in the resized tensor.
    TT_RETURN_IF_ERROR(AssignBufferToAtTensor(base_buffer_ref, view_on_empty));

    // Then, set the c10::DataPtr of the existing tensor to be this newly-
    // resized data buffer, and update the size on the c10::Storage.
    // This ensures that all views will use this new larger storage; this
    // will not invalidate any existing views as they will all have at least as
    // much data as they require.
    TT_RETURN_IF_ERROR(ReplaceStorageDataPtr(
        self.storage(), std::move(larger_empty.storage().mutable_data_ptr())));
    self.storage().set_nbytes(larger_empty.storage().nbytes());
  }
  // The tensor is always interpreted as contiguous after a resize, preserving
  // storage_offset.
  self.unsafeGetTensorImpl()->set_sizes_contiguous(size);
  return absl::OkStatus();
}

const at::Tensor& AtenResize_(
    const at::Tensor& self, c10::IntArrayRef size,
    c10::optional<at::MemoryFormat> memory_format_opt) {
  TT_KERNEL(OpName::kResize_, _,
            (self, IgnoreInCacheKey(size, "Doesn't affect SHLO"),
             IgnoreInCacheKey(memory_format_opt, "Doesn't affect SHLO")),
            {
              TT_CHECK_THROW(
                  !memory_format_opt.has_value() ||
                      *memory_format_opt == at::MemoryFormat::Contiguous,
                  error::kPythonNotImplementedError)
                  << "non-contiguous memory formats are not yet supported";

              if (self.sizes() == size && !memory_format_opt.has_value()) {
                return self;
              }

              TT_THROW_IF_ERROR(ResizeTensor(self, size));
              return self;
            });
}

}  // namespace torch_tpu
