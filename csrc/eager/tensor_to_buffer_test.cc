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

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "ATen/core/ATen_fwd.h"
#include "absl/cleanup/cleanup.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/types/span.h"
#include "c10/core/Allocator.h"
#include "c10/core/Device.h"
#include "c10/core/DispatchKey.h"
#include "c10/core/DispatchKeySet.h"
#include "c10/core/ScalarType.h"
#include "c10/core/ScalarTypeToTypeMeta.h"
#include "c10/core/Storage.h"
#include "c10/core/StorageImpl.h"
#include "c10/core/TensorImpl.h"
#include "c10/core/impl/COW.h"
#include "c10/util/Exception.h"
#include "c10/util/UniqueVoidPtr.h"
#include "c10/util/intrusive_ptr.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/shape.h"
#include "csrc/common/status_test_utils.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/device_buffer_utils.h"
#include "csrc/eager/eager_mode.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/python_context.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "torch/headeronly/core/DeviceType.h"
#include "xla/tsl/framework/allocator.h"

namespace torch_tpu {
namespace {

TEST(TensorToBufferTest, GetBufferContiguous) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  EagerMode prev_mode = GetEagerMode();
  SetEagerMode(EagerMode::kInternalDeferAll);
  auto cleanup_mode =
      absl::MakeCleanup([prev_mode]() { SetEagerMode(prev_mode); });
  constexpr auto f32_type = mlir::ElementType::F32;

  // Create a buffer and lift it to a contiguous tensor.
  TT_ASSERT_OK_AND_ASSIGN(auto dummy_buffer,
                          CreateEmptyDeviceBufferRef({2, 3}, f32_type));
  at::Tensor tensor = MakeTensor(dummy_buffer);

  // Reading the buffer from the tensor should yield the same buffer.
  TT_ASSERT_OK_AND_ASSIGN(auto read_buffer, GetBuffer(tensor));
  EXPECT_EQ(read_buffer, dummy_buffer);
}

TEST(TensorToBufferTest, PeekBufferWithoutCreatingViewReturnsContiguousBase) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  const EagerMode prev_mode = GetEagerMode();
  SetEagerMode(EagerMode::kInternalDeferAll);
  const auto cleanup_mode =
      absl::MakeCleanup([prev_mode]() { SetEagerMode(prev_mode); });

  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef dummy_buffer,
      CreateEmptyDeviceBufferRef({2, 3}, mlir::ElementType::F32));
  const at::Tensor tensor = MakeTensor(dummy_buffer);

  TT_ASSERT_OK_AND_ASSIGN(const std::optional<DeviceBufferRef> read_buffer,
                          PeekBufferWithoutCreatingView(tensor));
  EXPECT_THAT(read_buffer, testing::Optional(dummy_buffer));
  EXPECT_EQ(dummy_buffer.device_buffer_list()->num_child_ops(), 0);
}

TEST(TensorToBufferTest,
     PeekBufferWithoutCreatingViewReturnsNulloptForViewsWithoutOp) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  const EagerMode prev_mode = GetEagerMode();
  SetEagerMode(EagerMode::kInternalDeferAll);
  const auto cleanup_mode =
      absl::MakeCleanup([prev_mode]() { SetEagerMode(prev_mode); });

  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef dummy_buffer,
      CreateEmptyDeviceBufferRef({2, 3}, mlir::ElementType::F32));
  const at::Tensor base_tensor = MakeTensor(dummy_buffer);

  // Non-contiguous (transposed) view.
  at::Tensor transposed = MakeTensor(dummy_buffer);
  transposed.t_();
  TT_ASSERT_OK_AND_ASSIGN(const std::optional<DeviceBufferRef> transposed_buf,
                          PeekBufferWithoutCreatingView(transposed));
  EXPECT_EQ(transposed_buf, std::nullopt);

  // Contiguous reshaped view with different dimensions.
  at::Tensor reshaped(c10::make_intrusive<c10::TensorImpl>(
      c10::Storage(base_tensor.storage()), base_tensor.key_set(),
      base_tensor.dtype()));
  reshaped.unsafeGetTensorImpl()->set_sizes_contiguous({6});
  TT_ASSERT_OK_AND_ASSIGN(const std::optional<DeviceBufferRef> reshaped_buf,
                          PeekBufferWithoutCreatingView(reshaped));
  EXPECT_EQ(reshaped_buf, std::nullopt);

  // Contiguous view with non-zero storage offset.
  at::Tensor offset_slice(c10::make_intrusive<c10::TensorImpl>(
      c10::Storage(base_tensor.storage()), base_tensor.key_set(),
      base_tensor.dtype()));
  offset_slice.unsafeGetTensorImpl()->set_sizes_contiguous({1, 3});
  offset_slice.unsafeGetTensorImpl()->set_storage_offset(3);
  TT_ASSERT_OK_AND_ASSIGN(const std::optional<DeviceBufferRef> offset_buf,
                          PeekBufferWithoutCreatingView(offset_slice));
  EXPECT_EQ(offset_buf, std::nullopt);

  // Contiguous view with reinterpreted element type.
  at::Tensor reinterpreted(c10::make_intrusive<c10::TensorImpl>(
      c10::Storage(base_tensor.storage()), base_tensor.key_set(),
      c10::scalarTypeToTypeMeta(at::kInt)));
  reinterpreted.unsafeGetTensorImpl()->set_sizes_contiguous({2, 3});
  TT_ASSERT_OK_AND_ASSIGN(
      const std::optional<DeviceBufferRef> reinterpreted_buf,
      PeekBufferWithoutCreatingView(reinterpreted));
  EXPECT_EQ(reinterpreted_buf, std::nullopt);

  // Conjugated view on a complex buffer.
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef complex_buffer,
      CreateEmptyDeviceBufferRef({2, 3}, mlir::ElementType::COMPLEXF32));
  at::Tensor conjugated = MakeTensor(complex_buffer);
  conjugated.unsafeGetTensorImpl()->_set_conj(true);
  TT_ASSERT_OK_AND_ASSIGN(const std::optional<DeviceBufferRef> conjugated_buf,
                          PeekBufferWithoutCreatingView(conjugated));
  EXPECT_EQ(conjugated_buf, std::nullopt);

  // None of the view lookups should have created a deferred child op.
  EXPECT_EQ(dummy_buffer.device_buffer_list()->num_child_ops(), 0);
  EXPECT_EQ(complex_buffer.device_buffer_list()->num_child_ops(), 0);
}

TEST(TensorToBufferTest, PeekBufferWithoutCreatingViewRejectsInvalidTensors) {
  const at::Tensor undefined_tensor;  // UNINITIALIZED_TENSOR_OK
  EXPECT_FALSE(PeekBufferWithoutCreatingView(undefined_tensor).ok());

  // A non-TPU tensor must still return an error even when non-contiguous /
  // non-zero offset (not std::nullopt).
  at::Tensor cpu_tensor(c10::make_intrusive<c10::TensorImpl>(
      c10::Storage::create_legacy(c10::Device(c10::DeviceType::CPU)),
      c10::DispatchKeySet(c10::DispatchKey::CPU),
      c10::scalarTypeToTypeMeta(at::kFloat)));
  cpu_tensor.unsafeGetTensorImpl()->set_sizes_and_strides(
      at::IntArrayRef({2, 3}), at::IntArrayRef({1, 2}));
  cpu_tensor.unsafeGetTensorImpl()->set_storage_offset(1);
  EXPECT_FALSE(PeekBufferWithoutCreatingView(cpu_tensor).ok());
}

TEST(TensorToBufferTest, GetBufferContiguousDonated) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  EagerMode prev_mode = GetEagerMode();
  SetEagerMode(EagerMode::kInternalDeferAll);
  auto cleanup_mode =
      absl::MakeCleanup([prev_mode]() { SetEagerMode(prev_mode); });
  constexpr auto f32_type = mlir::ElementType::F32;

  // Create a buffer and lift it to a contiguous tensor.
  TT_ASSERT_OK_AND_ASSIGN(auto dummy_buffer,
                          CreateEmptyDeviceBufferRef({2, 3}, f32_type));
  at::Tensor tensor = MakeTensor(dummy_buffer);

  // Reading the buffer from the tensor should yield the same buffer.
  // Since no view was created, the donation annotation is ignored.
  TT_ASSERT_OK_AND_ASSIGN(auto read_buffer,
                          GetBuffer(tensor, DonateBase::kDonate));
  EXPECT_EQ(read_buffer, dummy_buffer);
}

TEST(TensorToBufferTest, GetBufferNonContiguous) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  EagerMode prev_mode = GetEagerMode();
  SetEagerMode(EagerMode::kInternalDeferAll);
  auto cleanup_mode =
      absl::MakeCleanup([prev_mode]() { SetEagerMode(prev_mode); });
  constexpr auto f32_type = mlir::ElementType::F32;

  // Create a buffer and lift it to a contiguous tensor.
  TT_ASSERT_OK_AND_ASSIGN(auto dummy_buffer,
                          CreateEmptyDeviceBufferRef({2, 3}, f32_type));
  at::Tensor tensor = MakeTensor(dummy_buffer);
  // Make the tensor no longer contiguous.
  tensor.t_();

  // Reading the buffer from the tensor should yield a deferred view.
  TT_ASSERT_OK_AND_ASSIGN(auto read_buffer, GetBuffer(tensor));
  EXPECT_NE(read_buffer, dummy_buffer);
  auto read_deferred_op = read_buffer.deferred_op();
  ASSERT_TRUE(read_deferred_op != nullptr);
  EXPECT_EQ(read_deferred_op->op_name(), OpName::kAsStrided);
  // The input should not be donated.
  EXPECT_TRUE(read_deferred_op->donated_indices().empty());
}

TEST(TensorToBufferTest, GetBufferNonContiguousDonated) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  EagerMode prev_mode = GetEagerMode();
  SetEagerMode(EagerMode::kInternalDeferAll);
  auto cleanup_mode =
      absl::MakeCleanup([prev_mode]() { SetEagerMode(prev_mode); });
  constexpr auto f32_type = mlir::ElementType::F32;

  // Create a buffer and lift it to a contiguous tensor.
  TT_ASSERT_OK_AND_ASSIGN(auto dummy_buffer,
                          CreateEmptyDeviceBufferRef({2, 3}, f32_type));
  at::Tensor tensor = MakeTensor(dummy_buffer);
  // Make the tensor no longer contiguous.
  tensor.t_();

  // Reading the buffer from the tensor should yield a deferred view.
  TT_ASSERT_OK_AND_ASSIGN(auto read_buffer,
                          GetBuffer(tensor, DonateBase::kDonate));
  EXPECT_NE(read_buffer, dummy_buffer);
  auto read_deferred_op = read_buffer.deferred_op();
  ASSERT_TRUE(read_deferred_op != nullptr);
  EXPECT_EQ(read_deferred_op->op_name(), OpName::kAsStrided);
  // The input should be donated.
  EXPECT_THAT(read_deferred_op->donated_indices(), testing::ElementsAre(0));
}

TEST(TensorToBufferTest, GetBuffers) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  EagerMode prev_mode = GetEagerMode();
  SetEagerMode(EagerMode::kInternalDeferAll);
  auto cleanup_mode =
      absl::MakeCleanup([prev_mode]() { SetEagerMode(prev_mode); });
  constexpr auto f32_type = mlir::ElementType::F32;

  // Create two buffers, one contiguous and one not.
  TT_ASSERT_OK_AND_ASSIGN(auto base_buffer_a,
                          CreateEmptyDeviceBufferRef({2, 3}, f32_type));
  TT_ASSERT_OK_AND_ASSIGN(auto base_buffer_b,
                          CreateEmptyDeviceBufferRef({2, 3}, f32_type));
  at::Tensor tensor_a = MakeTensor(base_buffer_a);
  at::Tensor tensor_b = MakeTensor(base_buffer_b);
  tensor_b.t_();
  std::vector<at::Tensor> tensors = {tensor_a, tensor_b};

  TT_ASSERT_OK_AND_ASSIGN(auto read_buffers, GetBuffers(tensors));
  ASSERT_EQ(read_buffers.size(), 2);
  // a is contiguous, so reading it should yield the same buffer.
  EXPECT_EQ(read_buffers[0], base_buffer_a);

  // b is non-contiguous, so reading it should yield a deferred view.
  EXPECT_NE(read_buffers[1], base_buffer_b);
  auto read_deferred_op = read_buffers[1].deferred_op();
  ASSERT_TRUE(read_deferred_op != nullptr);
  EXPECT_EQ(read_deferred_op->op_name(), OpName::kAsStrided);
  ASSERT_EQ(read_deferred_op->inputs().size(), 1);
  EXPECT_EQ(read_deferred_op->inputs()[0], base_buffer_b);
}

TEST(TensorToBufferTest, GetBuffersInvalidDonation) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  EagerMode prev_mode = GetEagerMode();
  SetEagerMode(EagerMode::kInternalDeferAll);
  auto cleanup_mode =
      absl::MakeCleanup([prev_mode]() { SetEagerMode(prev_mode); });
  constexpr auto f32_type = mlir::ElementType::F32;

  // Create two buffers, one contiguous and one not.
  TT_ASSERT_OK_AND_ASSIGN(auto base_buffer_a,
                          CreateEmptyDeviceBufferRef({2, 3}, f32_type));
  TT_ASSERT_OK_AND_ASSIGN(auto base_buffer_b,
                          CreateEmptyDeviceBufferRef({2, 3}, f32_type));
  at::Tensor tensor_a = MakeTensor(base_buffer_a);
  at::Tensor tensor_b = MakeTensor(base_buffer_b);
  tensor_b.t_();
  std::vector<at::Tensor> tensors = {tensor_a, tensor_b};

  // Pass in invalid donation indices.
  Indices donated_indices = {-1, 999};
  TT_ASSERT_OK_AND_ASSIGN(auto read_buffers,
                          GetBuffers(tensors, donated_indices));

  // Invalid donation indices should be ignored.
  ASSERT_EQ(read_buffers.size(), 2);
  // a is contiguous, so reading it should yield the same buffer.
  EXPECT_EQ(read_buffers[0], base_buffer_a);

  // b is non-contiguous, so reading it should yield a deferred view.
  EXPECT_NE(read_buffers[1], base_buffer_b);
  auto read_deferred_op = read_buffers[1].deferred_op();
  ASSERT_TRUE(read_deferred_op != nullptr);
  EXPECT_EQ(read_deferred_op->op_name(), OpName::kAsStrided);
  ASSERT_EQ(read_deferred_op->inputs().size(), 1);
  EXPECT_EQ(read_deferred_op->inputs()[0], base_buffer_b);
}

TEST(TensorToBufferTest, GetBuffersDonated) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  EagerMode prev_mode = GetEagerMode();
  SetEagerMode(EagerMode::kInternalDeferAll);
  auto cleanup_mode =
      absl::MakeCleanup([prev_mode]() { SetEagerMode(prev_mode); });
  constexpr auto f32_type = mlir::ElementType::F32;

  // Create two buffers, one contiguous and one not.
  TT_ASSERT_OK_AND_ASSIGN(auto base_buffer_a,
                          CreateEmptyDeviceBufferRef({2, 3}, f32_type));
  TT_ASSERT_OK_AND_ASSIGN(auto base_buffer_b,
                          CreateEmptyDeviceBufferRef({2, 3}, f32_type));
  at::Tensor tensor_a = MakeTensor(base_buffer_a);
  at::Tensor tensor_b = MakeTensor(base_buffer_b);
  tensor_b.t_();
  std::vector<at::Tensor> tensors = {tensor_a, tensor_b};

  // Indicate that both tensors should be donated.
  Indices donated_indices = {0, 1};
  TT_ASSERT_OK_AND_ASSIGN(auto read_buffers,
                          GetBuffers(tensors, donated_indices));

  ASSERT_EQ(read_buffers.size(), 2);
  // a is contiguous, so reading it should yield the same buffer.
  // No view is constructed, so the donation is ignored.
  EXPECT_EQ(read_buffers[0], base_buffer_a);

  // b is non-contiguous, so reading it should yield a deferred view.
  // The input is donated, so the view op is marked as such.
  EXPECT_NE(read_buffers[1], base_buffer_b);
  auto read_deferred_op = read_buffers[1].deferred_op();
  ASSERT_TRUE(read_deferred_op != nullptr);
  EXPECT_EQ(read_deferred_op->op_name(), OpName::kAsStrided);
  ASSERT_EQ(read_deferred_op->inputs().size(), 1);
  EXPECT_EQ(read_deferred_op->inputs()[0], base_buffer_b);
  EXPECT_THAT(read_deferred_op->donated_indices(), testing::ElementsAre(0));
}

TEST(TensorToBufferTest, GetBuffersDonatedAliased) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  EagerMode prev_mode = GetEagerMode();
  SetEagerMode(EagerMode::kInternalDeferAll);
  auto cleanup_mode =
      absl::MakeCleanup([prev_mode]() { SetEagerMode(prev_mode); });
  constexpr auto f32_type = mlir::ElementType::F32;

  // Create one buffer with three aliased tensors sharing the same storage:
  // one contiguous, and two strided in the same way.
  TT_ASSERT_OK_AND_ASSIGN(auto base_buffer,
                          CreateEmptyDeviceBufferRef({2, 3}, f32_type));
  at::Tensor tensor_a = MakeTensor(base_buffer);
  auto make_alias = [](const at::Tensor& src) {
    at::Tensor alias(c10::make_intrusive<c10::TensorImpl>(
        c10::Storage(src.storage()), src.key_set(), src.dtype()));
    alias.unsafeGetTensorImpl()->set_sizes_contiguous(src.sizes());
    return alias;
  };
  at::Tensor tensor_b = make_alias(tensor_a);
  tensor_b.t_();
  at::Tensor tensor_c = make_alias(tensor_a);
  tensor_c.t_();
  ASSERT_TRUE(tensor_a.is_alias_of(tensor_b));
  ASSERT_TRUE(tensor_a.is_alias_of(tensor_c));
  std::vector<at::Tensor> tensors = {tensor_a, tensor_b, tensor_c};

  // Indicate that all tensors should be donated.
  Indices donated_indices = {0, 1, 2};
  TT_ASSERT_OK_AND_ASSIGN(auto read_buffers,
                          GetBuffers(tensors, donated_indices));

  ASSERT_EQ(read_buffers.size(), 3);
  // a is contiguous, so reading it should yield the same buffer.
  // No view is constructed, so the donation is ignored.
  EXPECT_EQ(read_buffers[0], base_buffer);

  // b is non-contiguous, so reading it should yield a deferred view.
  // The input is donated, so the view op is marked as such.
  EXPECT_NE(read_buffers[1], base_buffer);
  auto read1_deferred_op = read_buffers[1].deferred_op();
  ASSERT_TRUE(read1_deferred_op != nullptr);
  EXPECT_EQ(read1_deferred_op->op_name(), OpName::kAsStrided);
  ASSERT_EQ(read1_deferred_op->inputs().size(), 1);
  EXPECT_EQ(read1_deferred_op->inputs()[0], base_buffer);
  EXPECT_THAT(read1_deferred_op->donated_indices(), testing::ElementsAre(0));

  // c is constructed as a separate view which also wants its input to be
  // donated.
  // This is valid if and only if these views are consumed by a single output
  // operation that is executed as a single graph, with a single output to
  // donate to.
  EXPECT_NE(read_buffers[2], base_buffer);
  EXPECT_NE(read_buffers[2], read_buffers[1]);
  auto read2_deferred_op = read_buffers[2].deferred_op();
  ASSERT_TRUE(read2_deferred_op != nullptr);
  EXPECT_EQ(read2_deferred_op->op_name(), OpName::kAsStrided);
  ASSERT_EQ(read2_deferred_op->inputs().size(), 1);
  EXPECT_EQ(read2_deferred_op->inputs()[0], base_buffer);
  EXPECT_THAT(read2_deferred_op->donated_indices(), testing::ElementsAre(0));
}

TEST(TensorToBufferTest, AssignBufferToAtTensorBumpVersion) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  EagerMode prev_mode = GetEagerMode();
  SetEagerMode(EagerMode::kInternalDeferAll);
  auto cleanup_mode =
      absl::MakeCleanup([prev_mode]() { SetEagerMode(prev_mode); });
  constexpr auto f32_type = mlir::ElementType::F32;

  TT_ASSERT_OK_AND_ASSIGN(auto buf0,
                          CreateEmptyDeviceBufferRef({2, 3}, f32_type));
  TT_ASSERT_OK_AND_ASSIGN(auto buf1,
                          CreateEmptyDeviceBufferRef({2, 3}, f32_type));
  TT_ASSERT_OK_AND_ASSIGN(auto buf2,
                          CreateEmptyDeviceBufferRef({2, 3}, f32_type));
  TT_ASSERT_OK_AND_ASSIGN(auto buf3,
                          CreateEmptyDeviceBufferRef({2, 3}, f32_type));
  at::Tensor tensor = MakeTensor(buf0);
  c10::Storage storage_copy = tensor.storage();
  at::Tensor view(c10::make_intrusive<c10::TensorImpl>(
      c10::TensorImpl::VIEW, std::move(storage_copy), tensor.key_set(),
      tensor.dtype()));
  view.unsafeGetTensorImpl()->set_version_counter(
      tensor.unsafeGetTensorImpl()->version_counter());
  uint32_t initial_version =
      tensor.unsafeGetTensorImpl()->version_counter().current_version();
  EXPECT_EQ(view.unsafeGetTensorImpl()->version_counter().current_version(),
            initial_version);

  // By default (bump_version = true), assigning a buffer bumps the version on
  // both the tensor and its view.
  ASSERT_TRUE(AssignBufferToAtTensor(buf1, tensor).ok());
  TT_ASSERT_OK_AND_ASSIGN(auto read_buf1, GetBuffer(tensor));
  EXPECT_EQ(read_buf1, buf1);
  EXPECT_EQ(tensor.unsafeGetTensorImpl()->version_counter().current_version(),
            initial_version + 1);
  EXPECT_EQ(view.unsafeGetTensorImpl()->version_counter().current_version(),
            initial_version + 1);

  // With bump_version = false, the buffer is updated without bumping the
  // version counter on either the tensor or its view.
  ASSERT_TRUE(AssignBufferToAtTensor(buf2, tensor,
                                     /*enable_autodonation=*/false,
                                     /*bump_version=*/false)
                  .ok());
  TT_ASSERT_OK_AND_ASSIGN(auto read_buf2, GetBuffer(tensor));
  EXPECT_EQ(read_buf2, buf2);
  EXPECT_EQ(tensor.unsafeGetTensorImpl()->version_counter().current_version(),
            initial_version + 1);
  EXPECT_EQ(view.unsafeGetTensorImpl()->version_counter().current_version(),
            initial_version + 1);

  // A subsequent assignment with bump_version = true continues to bump the
  // version counter to initial_version + 2 across views.
  ASSERT_TRUE(AssignBufferToAtTensor(buf3, tensor).ok());
  TT_ASSERT_OK_AND_ASSIGN(auto read_buf3, GetBuffer(tensor));
  EXPECT_EQ(read_buf3, buf3);
  EXPECT_EQ(tensor.unsafeGetTensorImpl()->version_counter().current_version(),
            initial_version + 2);
  EXPECT_EQ(view.unsafeGetTensorImpl()->version_counter().current_version(),
            initial_version + 2);
}

TEST(GetFreeAndTotalMemoryTest, ExcludesInUseAndReservedMemory) {
  tsl::AllocatorStats stats;
  stats.bytes_limit = 1000;
  stats.bytes_in_use = 300;
  stats.bytes_reserved = 200;

  EXPECT_THAT(internal::GetFreeAndTotalMemory(stats), testing::Pair(500, 1000));
}

TEST(GetFreeAndTotalMemoryTest, ClampsFreeMemoryAtZero) {
  tsl::AllocatorStats stats;
  stats.bytes_limit = 1000;
  stats.bytes_in_use = 800;
  stats.bytes_reserved = 300;

  EXPECT_THAT(internal::GetFreeAndTotalMemory(stats), testing::Pair(0, 1000));
}

TEST(GetFreeAndTotalMemoryTest, IsZeroWithoutLimit) {
  tsl::AllocatorStats stats;
  stats.bytes_in_use = 300;

  EXPECT_THAT(internal::GetFreeAndTotalMemory(stats), testing::Pair(0, 0));
}

TEST(TensorToBufferTest, PhysicalByteSizeAndAssignBufferToStorageHandlesFp4) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  const EagerMode prev_mode = GetEagerMode();
  SetEagerMode(EagerMode::kInternalDeferAll);
  const auto cleanup_mode =
      absl::MakeCleanup([prev_mode]() { SetEagerMode(prev_mode); });

  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef fp4_buf,
      CreateEmptyDeviceBufferRef({8}, mlir::ElementType::F4E2M1FN));
  EXPECT_EQ(PhysicalByteSize(fp4_buf), 4);
  at::Tensor fp4_tensor = MakeTensor(fp4_buf);

  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef u8_buf,
      CreateEmptyDeviceBufferRef({4}, mlir::ElementType::UI8));
  EXPECT_EQ(PhysicalByteSize(u8_buf), 4);
  AssignBufferToStorage(u8_buf, fp4_tensor.storage());
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef read_buf,
                          GetBaseBuffer(fp4_tensor));
  EXPECT_EQ(read_buf, u8_buf);
}

TEST(TensorToBufferTest, PeekBaseBufferRejectsMetaStorageAsWrongDevice) {
  const c10::Storage meta_storage(
      c10::Storage::use_byte_size_t(), /*size_bytes=*/16,
      c10::DataPtr(nullptr, c10::Device(c10::DeviceType::Meta)),
      /*allocator=*/nullptr, /*resizable=*/false);
  EXPECT_THAT(
      PeekBaseBuffer(meta_storage).status(),
      absl_testing::StatusIs(error::kInvalidArgument,
                             testing::HasSubstr("expected storage to be on")));
}

TEST(TensorToBufferTest, TpuAllocatorCopyDataRejectsCrossDeviceCopy) {
  TT_ASSERT_OK_AND_ASSIGN(
      DeviceBufferRef dev0_slot,
      DeviceBufferList::CreatePendingExecution(
          Shape({4}, mlir::ElementType::F32), /*device_index=*/0,
          /*stream_id=*/0));
  TT_ASSERT_OK_AND_ASSIGN(
      DeviceBufferRef dev1_slot,
      DeviceBufferList::CreatePendingExecution(
          Shape({4}, mlir::ElementType::F32), /*device_index=*/1,
          /*stream_id=*/0));
  EXPECT_THROW(GetTpuAllocator()->copy_data(&dev0_slot, &dev1_slot,
                                            sizeof(DeviceBufferRef)),
               c10::Error);
}

TEST(TensorToBufferTest, MaterializeCowRejectsAllocatorLessTpuStorage) {
  using absl_testing::IsOkAndHolds;
  using absl_testing::StatusIs;
  using testing::HasSubstr;

  ScopedPythonContextCapturer capturer(OpName::kAdd);
  const EagerMode prev_mode = GetEagerMode();
  SetEagerMode(EagerMode::kInternalDeferAll);
  const auto cleanup_mode =
      absl::MakeCleanup([prev_mode]() { SetEagerMode(prev_mode); });

  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef init_buf,
      CreateEmptyDeviceBufferRef({4}, mlir::ElementType::F32));
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef new_buf,
      CreateEmptyDeviceBufferRef({4}, mlir::ElementType::F32));
  const at::Tensor owner = MakeTensor(init_buf);
  void* const raw_slot = owner.storage().data_ptr().get();

  // TpuAllocator::is_simple_data_ptr rejects non-owning DataPtrs even when
  // data == ctx.
  const c10::DataPtr non_owning_ptr(
      raw_slot, /*ctx=*/raw_slot, &c10::detail::deleteNothing, owner.device());
  EXPECT_FALSE(GetTpuAllocator()->is_simple_data_ptr(non_owning_ptr));
  EXPECT_TRUE(
      GetTpuAllocator()->is_simple_data_ptr(owner.storage().data_ptr()));

  // An allocator-less PrivateUse1 storage with data == ctx can still be lazily
  // cloned because c10::impl::cow::lazy_clone_storage only checks for a
  // non-null allocator on CUDA.
  c10::Storage external_storage(c10::make_intrusive<c10::StorageImpl>(
      c10::StorageImpl::use_byte_size_t(), owner.storage().nbytes(),
      c10::DataPtr(raw_slot, /*ctx=*/raw_slot, &c10::detail::deleteNothing,
                   owner.device()),
      /*allocator=*/nullptr, /*resizable=*/false));
  const c10::intrusive_ptr<c10::StorageImpl> cow_clone_impl =
      c10::impl::cow::lazy_clone_storage(
          *external_storage.unsafeGetStorageImpl());
  ASSERT_NE(cow_clone_impl, nullptr);
  const c10::Storage cow_clone_storage(cow_clone_impl);
  at::Tensor external_tensor(c10::make_intrusive<c10::TensorImpl>(
      c10::Storage(external_storage), owner.key_set(), owner.dtype()));
  external_tensor.unsafeGetTensorImpl()->set_sizes_contiguous(owner.sizes());

  EXPECT_THAT(AssignBufferToAtTensor(new_buf, external_tensor),
              StatusIs(error::kFailedPrecondition, HasSubstr("TpuAllocator")));
  try {
    AssignBufferToStorage(new_buf, external_storage);
    FAIL() << "Expected AssignBufferToStorage to reject allocator-less COW "
              "storage";
  } catch (const TtError& e) {
    EXPECT_THAT(e.status(), StatusIs(error::kFailedPrecondition,
                                     HasSubstr("TpuAllocator")));
  }
  EXPECT_THAT(PeekBaseBuffer(external_storage), IsOkAndHolds(init_buf));
}

TEST(TensorToBufferTest,
     AssignBufferToAtTensorSkipsAutoDonationForBorrowingStorage) {
  using absl_testing::IsOk;
  using testing::IsEmpty;

  ScopedPythonContextCapturer capturer(OpName::kAdd);
  const EagerMode prev_mode = GetEagerMode();
  SetEagerMode(EagerMode::kInternalDeferAll);
  const auto cleanup_mode =
      absl::MakeCleanup([prev_mode]() { SetEagerMode(prev_mode); });

  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef base_buf,
      CreateEmptyDeviceBufferRef({4}, mlir::ElementType::F32));
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef slice_buf,
      CreateEmptyDeviceBufferRef({2}, mlir::ElementType::F32));
  const at::Tensor owner = MakeTensor(base_buf);
  c10::Storage borrowing_storage(c10::make_intrusive<c10::StorageImpl>(
      c10::StorageImpl::use_byte_size_t(), owner.storage().nbytes(),
      c10::DataPtr(owner.storage().data_ptr().get(), /*ctx=*/nullptr,
                   &c10::detail::deleteNothing, owner.device()),
      /*allocator=*/nullptr, /*resizable=*/false));
  at::Tensor borrowing_slice(c10::make_intrusive<c10::TensorImpl>(
      std::move(borrowing_storage), owner.key_set(), owner.dtype()));
  borrowing_slice.unsafeGetTensorImpl()->set_sizes_contiguous({2});
  borrowing_slice.unsafeGetTensorImpl()->set_storage_offset(1);

  ASSERT_THAT(AssignBufferToAtTensor(slice_buf, borrowing_slice,
                                     /*enable_autodonation=*/true),
              IsOk());
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef updated_base,
                          GetBaseBuffer(owner));
  ASSERT_TRUE(updated_base.deferred_op() != nullptr);
  EXPECT_THAT(updated_base.deferred_op()->donated_indices(), IsEmpty());
}

TEST(TensorToBufferTest,
     AssignBufferToStorageSelfAssignNoOpsAndPreservesUniqueCowUnwrap) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  const EagerMode prev_mode = GetEagerMode();
  SetEagerMode(EagerMode::kInternalDeferAll);
  const auto cleanup_mode =
      absl::MakeCleanup([prev_mode]() { SetEagerMode(prev_mode); });

  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef buf,
      CreateEmptyDeviceBufferRef({4}, mlir::ElementType::F32));
  const at::Tensor tensor = MakeTensor(buf);
  EXPECT_EQ(buf.live_data_ptrs(), 1);

  // Re-assigning the identical DeviceBufferRef onto the same storage is a
  // no-op and preserves the slot and live pointer count.
  AssignBufferToStorage(buf, tensor.storage());
  EXPECT_EQ(buf.live_data_ptrs(), 1);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef read_buf,
                          GetBaseBuffer(tensor));
  EXPECT_EQ(read_buf, buf);

  // Self-assigning on a unique COW storage still unwraps the COW wrapper
  // before hitting the `slot == buffer_ref` fast path.
  {
    const c10::intrusive_ptr<c10::StorageImpl> cow_impl =
        c10::impl::cow::lazy_clone_storage(
            *tensor.storage().unsafeGetStorageImpl());
    ASSERT_NE(cow_impl, nullptr);
  }
  const c10::Storage& storage = tensor.storage();
  ASSERT_TRUE(c10::impl::cow::is_cow_data_ptr(storage.data_ptr()));
  AssignBufferToStorage(buf, storage);
  EXPECT_FALSE(c10::impl::cow::is_cow_data_ptr(storage.data_ptr()));
  EXPECT_EQ(buf.live_data_ptrs(), 1);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef after_unwrap,
                          GetBaseBuffer(tensor));
  EXPECT_EQ(after_unwrap, buf);
}

}  // namespace
}  // namespace torch_tpu
