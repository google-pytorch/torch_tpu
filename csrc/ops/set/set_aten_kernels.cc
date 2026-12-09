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

#include "csrc/ops/set/set_aten_kernels.h"

#include <cstdint>
#include <utility>

#include "ATen/core/TensorBody.h"
#include "c10/core/Device.h"
#include "c10/core/Storage.h"
#include "c10/core/SymInt.h"
#include "c10/core/SymIntArrayRef.h"
#include "c10/core/TensorImpl.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/dtype.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/layout_utils.h"
#include "csrc/common/to_string.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/device_buffer_utils.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "csrc/ops/macros/kernel.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/stride/stride_helper.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"

namespace torch_tpu {

at::Tensor& AtenSet_(at::Tensor& self) {
  TT_KERNEL(OpName::kSet_, _, (self), {
    TT_ASSIGN_OR_THROW(auto element_type,
                       ConvertTo<mlir::ElementType>(self.scalar_type()));
    TT_ASSIGN_OR_THROW(DeviceBufferRef zero_size_buffer_ref,
                       CreateZeroSizeDeviceBufferRef({0}, element_type));
    c10::Storage storage = MakeStorage(zero_size_buffer_ref);
    c10::TensorImpl* impl = self.unsafeGetTensorImpl();
    impl->set_storage_keep_dtype(std::move(storage));
    impl->set_storage_offset(0);
    impl->set_sizes_contiguous({0});
    return self;
  });
}

namespace {

void ValidateSameDevice(const at::Tensor& self, const c10::Device& src_device) {
  TT_CHECK_THROW(self.device() == src_device, error::kInvalidArgument)
      << "expected self and source to be on the same device, got "
      << ToString(self.device()) << " and " << ToString(src_device);
}

}  // namespace

at::Tensor& AtenSet_SourceStorage(at::Tensor& self, c10::Storage src) {
  TT_KERNEL(OpName::kSet_SourceStorage, _,
            (self, IgnoreInCacheKey(src, "Doesn't affect SHLO")), {
              TT_THROW_IF_ERROR(PeekBaseBuffer(src).status());
              ValidateSameDevice(self, src.device());
              c10::TensorImpl* impl = self.unsafeGetTensorImpl();
              const int64_t element_size = self.element_size();
              const int64_t numel =
                  element_size > 0 ? src.nbytes() / element_size : 0;
              impl->set_storage_keep_dtype(std::move(src));
              impl->set_storage_offset(0);
              impl->set_sizes_contiguous({numel});
              return self;
            });
}

at::Tensor& AtenSet_SourceStorageOffset(at::Tensor& self, c10::Storage src,
                                        c10::SymInt storage_offset,
                                        c10::SymIntArrayRef size,
                                        c10::SymIntArrayRef stride) {
  int64_t concrete_storage_offset =
      storage_offset.guard_int(__FILE__, __LINE__);

  Dimensions size_vec;
  for (const auto& s : size) {
    size_vec.push_back(s.guard_int(__FILE__, __LINE__));
  }
  Strides stride_vec;
  for (const auto& s : stride) {
    stride_vec.push_back(s.guard_int(__FILE__, __LINE__));
  }
  TT_KERNEL(
      OpName::kSet_SourceStorageOffset, _,
      (self, IgnoreInCacheKey(src, "Doesn't affect SHLO"),
       IgnoreInCacheKey(concrete_storage_offset, "Doesn't affect SHLO"),
       IgnoreInCacheKey(size_vec, "Doesn't affect SHLO"),
       IgnoreInCacheKey(stride_vec, "Doesn't affect SHLO")),
      {
        c10::TensorImpl* impl = self.unsafeGetTensorImpl();
        TT_ASSIGN_OR_THROW(const DeviceBufferRef buffer_ref,
                           PeekBaseBuffer(src));
        ValidateSameDevice(self, src.device());
        const int64_t storage_numel = buffer_ref.num_elements();
        const mlir::ElementType storage_dtype = buffer_ref.element_type();
        TT_ASSIGN_OR_THROW(const mlir::ElementType tensor_dtype,
                           ConvertTo<mlir::ElementType>(self.scalar_type()));
        TT_THROW_IF_ERROR(ValidateProvidedLayoutDataFitsInStorage(
            storage_numel, storage_dtype, size_vec, stride_vec,
            concrete_storage_offset, tensor_dtype));
        impl->set_storage_keep_dtype(std::move(src));
        impl->set_sizes_and_strides(/*sizes=*/size_vec,
                                    /*strides=*/stride_vec,
                                    /*storage_offset=*/concrete_storage_offset);
        return self;
      });
}

at::Tensor& AtenSet_SourceTensor(at::Tensor& self, const at::Tensor& src) {
  TT_KERNEL(OpName::kSet_SourceTensor, _, (self, src), {
    if (self.unsafeGetTensorImpl() == src.unsafeGetTensorImpl()) {
      return self;
    }
    ValidateSameDevice(self, src.device());
    TT_CHECK_THROW(self.scalar_type() == src.scalar_type(),
                   error::kInvalidArgument)
        << "expected self and source to have the same dtype, got "
        << ToString(self.scalar_type()) << " and "
        << ToString(src.scalar_type());

    TT_ASSIGN_OR_THROW(const DeviceBufferRef buffer_ref, PeekBaseBuffer(src));
    TT_ASSIGN_OR_THROW(TpuLayout tpu_layout, ResolveTpuLayout(src));
    TT_THROW_IF_ERROR(ValidateProvidedLayoutDataFitsInStorage(
        buffer_ref.num_elements(), buffer_ref.element_type(),
        std::move(tpu_layout.sizes), std::move(tpu_layout.strides),
        tpu_layout.storage_offset, tpu_layout.element_type));

    const c10::TensorImpl* src_impl = src.unsafeGetTensorImpl();
    c10::Storage src_storage = src_impl->storage();
    c10::TensorImpl* impl = self.unsafeGetTensorImpl();
    if (!self.storage().is_alias_of(src_storage)) {
      impl->set_storage_keep_dtype(std::move(src_storage));
    }
    impl->set_sizes_and_strides(/*sizes=*/src_impl->sizes(),
                                /*strides=*/src_impl->strides(),
                                /*storage_offset=*/src_impl->storage_offset());
    return self;
  });
}

}  // namespace torch_tpu
