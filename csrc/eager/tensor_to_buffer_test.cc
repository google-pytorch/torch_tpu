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
#include "absl/types/span.h"
#include "c10/core/Allocator.h"
#include "c10/core/Device.h"
#include "c10/core/Storage.h"
#include "c10/core/StorageImpl.h"
#include "c10/core/TensorImpl.h"
#include "c10/util/UniqueVoidPtr.h"
#include "c10/util/intrusive_ptr.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/shape.h"
#include "csrc/common/status_test_utils.h"
#include "csrc/eager/current_stream.h"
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
#include "xla/future.h"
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

TEST(TensorToBufferTest, GetBufferWithoutCreatingViewReturnsContiguousBase) {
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
                          GetBufferWithoutCreatingView(tensor));
  EXPECT_THAT(read_buffer, testing::Optional(dummy_buffer));
  EXPECT_EQ(dummy_buffer.device_buffer_list()->num_child_ops(), 0);
}

TEST(TensorToBufferTest,
     GetBufferWithoutCreatingViewReturnsNulloptForViewsWithoutOp) {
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
                          GetBufferWithoutCreatingView(transposed));
  EXPECT_EQ(transposed_buf, std::nullopt);

  // Contiguous reshaped view with different dimensions.
  at::Tensor reshaped(c10::make_intrusive<c10::TensorImpl>(
      c10::Storage(base_tensor.storage()), base_tensor.key_set(),
      base_tensor.dtype()));
  reshaped.unsafeGetTensorImpl()->set_sizes_contiguous({6});
  TT_ASSERT_OK_AND_ASSIGN(const std::optional<DeviceBufferRef> reshaped_buf,
                          GetBufferWithoutCreatingView(reshaped));
  EXPECT_EQ(reshaped_buf, std::nullopt);

  // Contiguous view with non-zero storage offset.
  at::Tensor offset_slice(c10::make_intrusive<c10::TensorImpl>(
      c10::Storage(base_tensor.storage()), base_tensor.key_set(),
      base_tensor.dtype()));
  offset_slice.unsafeGetTensorImpl()->set_sizes_contiguous({1, 3});
  offset_slice.unsafeGetTensorImpl()->set_storage_offset(3);
  TT_ASSERT_OK_AND_ASSIGN(const std::optional<DeviceBufferRef> offset_buf,
                          GetBufferWithoutCreatingView(offset_slice));
  EXPECT_EQ(offset_buf, std::nullopt);

  // Contiguous view with reinterpreted element type.
  at::Tensor reinterpreted(c10::make_intrusive<c10::TensorImpl>(
      c10::Storage(base_tensor.storage()), base_tensor.key_set(),
      c10::scalarTypeToTypeMeta(at::kInt)));
  reinterpreted.unsafeGetTensorImpl()->set_sizes_contiguous({2, 3});
  TT_ASSERT_OK_AND_ASSIGN(
      const std::optional<DeviceBufferRef> reinterpreted_buf,
      GetBufferWithoutCreatingView(reinterpreted));
  EXPECT_EQ(reinterpreted_buf, std::nullopt);

  // Conjugated view on a complex buffer.
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef complex_buffer,
      CreateEmptyDeviceBufferRef({2, 3}, mlir::ElementType::COMPLEXF32));
  at::Tensor conjugated = MakeTensor(complex_buffer);
  conjugated.unsafeGetTensorImpl()->_set_conj(true);
  TT_ASSERT_OK_AND_ASSIGN(const std::optional<DeviceBufferRef> conjugated_buf,
                          GetBufferWithoutCreatingView(conjugated));
  EXPECT_EQ(conjugated_buf, std::nullopt);

  // None of the view lookups should have created a deferred child op.
  EXPECT_EQ(dummy_buffer.device_buffer_list()->num_child_ops(), 0);
  EXPECT_EQ(complex_buffer.device_buffer_list()->num_child_ops(), 0);
}

TEST(TensorToBufferTest, GetBufferWithoutCreatingViewRejectsInvalidTensors) {
  const at::Tensor undefined_tensor;  // UNINITIALIZED_TENSOR_OK
  EXPECT_FALSE(GetBufferWithoutCreatingView(undefined_tensor).ok());

  // A non-TPU tensor must still return an error even when non-contiguous /
  // non-zero offset (not std::nullopt).
  at::Tensor cpu_tensor(c10::make_intrusive<c10::TensorImpl>(
      c10::Storage::create_legacy(c10::Device(c10::DeviceType::CPU)),
      c10::DispatchKeySet(c10::DispatchKey::CPU),
      c10::scalarTypeToTypeMeta(at::kFloat)));
  cpu_tensor.unsafeGetTensorImpl()->set_sizes_and_strides(
      at::IntArrayRef({2, 3}), at::IntArrayRef({1, 2}));
  cpu_tensor.unsafeGetTensorImpl()->set_storage_offset(1);
  EXPECT_FALSE(GetBufferWithoutCreatingView(cpu_tensor).ok());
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

TEST(TensorToBufferTest,
     GraphCaptureTracksPreexistingStoragesAndRestoresOriginalBuffers) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  const EagerMode prev_mode = GetEagerMode();
  SetEagerMode(EagerMode::kInternalDeferAll);
  const auto cleanup_mode =
      absl::MakeCleanup([prev_mode]() { SetEagerMode(prev_mode); });
  constexpr auto f32_type = mlir::ElementType::F32;

  TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef init_read_only,
                          CreateEmptyDeviceBufferRef({4}, f32_type));
  ASSERT_TRUE(init_read_only.MarkDynamic(0, 2, 8).ok());
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef init_pinned,
                          CreateEmptyDeviceBufferRef({4}, f32_type));
  init_pinned.set_is_pinned_host();
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef init_write_first_base,
                          CreateEmptyDeviceBufferRef({4}, f32_type));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef init_write_first_assign,
                          CreateEmptyDeviceBufferRef({4}, f32_type));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef init_read_then_write,
                          CreateEmptyDeviceBufferRef({4}, f32_type));

  at::Tensor read_only = MakeTensor(init_read_only);
  c10::Storage borrowed_read_only_storage(c10::make_intrusive<c10::StorageImpl>(
      c10::StorageImpl::use_byte_size_t(), read_only.storage().nbytes(),
      c10::DataPtr(read_only.storage().data_ptr().get(),
                   /*ctx=*/nullptr, &c10::detail::deleteNothing,
                   read_only.device()),
      /*allocator=*/nullptr, /*resizable=*/false));
  at::Tensor borrowed_read_only(c10::make_intrusive<c10::TensorImpl>(
      std::move(borrowed_read_only_storage), read_only.key_set(),
      read_only.dtype()));
  borrowed_read_only.unsafeGetTensorImpl()->set_sizes_contiguous(
      read_only.sizes());

  at::Tensor pinned_read_only = MakeTensor(init_pinned);
  at::Tensor write_first_base = MakeTensor(init_write_first_base);
  at::Tensor write_first_assign = MakeTensor(init_write_first_assign);
  at::Tensor read_then_write = MakeTensor(init_read_then_write);

  const DeviceStreamId capture_stream{
      .device_index = 0, .stream_id = NextStreamId(/*device_index=*/0)};
  const StreamId prev_stream = ExchangeCurrentStreamId(
      capture_stream.device_index, capture_stream.stream_id);
  const auto restore_stream = absl::MakeCleanup([capture_stream, prev_stream] {
    ExchangeCurrentStreamId(capture_stream.device_index, prev_stream);
  });
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef written_first_base_buf,
                          CreateEmptyDeviceBufferRef({4}, f32_type));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef written_first_assign_buf,
                          CreateEmptyDeviceBufferRef({4}, f32_type));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef written_after_read_buf,
                          CreateEmptyDeviceBufferRef({4}, f32_type));
  const auto state = BeginGraphCaptureStorageTracking(capture_stream);
  absl::Cleanup end_tracking = [&state] {
    EndGraphCaptureStorageTracking(*state);
  };

  // First read installs a static-shape placeholder on `capture_stream`; reading
  // again or through a second storage borrowing the same DeviceBufferRef slot
  // returns the same placeholder without installing another or marking a write.
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef placeholder_ro_1,
                          GetBuffer(read_only));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef placeholder_ro_2,
                          GetBuffer(read_only));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef placeholder_ro_borrowed,
                          GetBuffer(borrowed_read_only));
  EXPECT_NE(placeholder_ro_1, init_read_only);
  EXPECT_EQ(placeholder_ro_1, placeholder_ro_2);
  EXPECT_EQ(placeholder_ro_1, placeholder_ro_borrowed);
  EXPECT_EQ(placeholder_ro_1.device_index(), capture_stream.device_index);
  EXPECT_EQ(placeholder_ro_1.stream_id(), capture_stream.stream_id);
  EXPECT_TRUE(placeholder_ro_1.is_materializing());
  EXPECT_FALSE(placeholder_ro_1.is_deferred());
  EXPECT_TRUE(placeholder_ro_1.dynamic_dimensions().empty());

  // Placeholders preserve pinned-host status from the pre-existing buffer.
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef placeholder_pinned,
                          GetBuffer(pinned_read_only));
  EXPECT_TRUE(placeholder_pinned.is_pinned_host());

  // Contiguously overwriting a pre-existing storage before any read (via either
  // AssignBufferAsStorageBase or AssignBufferToAtTensor) records the write
  // without installing an unused capture placeholder.
  ASSERT_TRUE(
      AssignBufferAsStorageBase(written_first_base_buf, write_first_base).ok());
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef read_after_base_write,
                          GetBuffer(write_first_base));
  EXPECT_EQ(read_after_base_write, written_first_base_buf);

  ASSERT_TRUE(
      AssignBufferToAtTensor(written_first_assign_buf, write_first_assign)
          .ok());
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef read_after_assign_write,
                          GetBuffer(write_first_assign));
  EXPECT_EQ(read_after_assign_write, written_first_assign_buf);

  // Reading then writing records both the placeholder and the final write.
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef placeholder_rtw,
                          GetBuffer(read_then_write));
  EXPECT_NE(placeholder_rtw, init_read_then_write);
  ASSERT_TRUE(
      AssignBufferToAtTensor(written_after_read_buf, read_then_write).ok());

  std::move(end_tracking).Cancel();
  const CapturedGraphStorages captured = EndGraphCaptureStorageTracking(*state);

  ASSERT_EQ(captured.placeholder_to_storage.size(), 3);
  EXPECT_TRUE(captured.placeholder_to_storage.contains(placeholder_ro_1));
  EXPECT_TRUE(captured.placeholder_to_storage.contains(placeholder_pinned));
  EXPECT_TRUE(captured.placeholder_to_storage.contains(placeholder_rtw));

  ASSERT_EQ(captured.writes.size(), 3);
  EXPECT_EQ(captured.writes[0].storage.unsafeGetStorageImpl(),
            write_first_base.storage().unsafeGetStorageImpl());
  EXPECT_EQ(captured.writes[0].final_buffer, written_first_base_buf);
  EXPECT_FALSE(captured.writes[0].created);
  EXPECT_EQ(captured.writes[1].storage.unsafeGetStorageImpl(),
            write_first_assign.storage().unsafeGetStorageImpl());
  EXPECT_EQ(captured.writes[1].final_buffer, written_first_assign_buf);
  EXPECT_FALSE(captured.writes[1].created);
  EXPECT_EQ(captured.writes[2].storage.unsafeGetStorageImpl(),
            read_then_write.storage().unsafeGetStorageImpl());
  EXPECT_EQ(captured.writes[2].final_buffer, written_after_read_buf);
  EXPECT_FALSE(captured.writes[2].created);

  // All pre-existing storages (including pre-marked dynamic bounds) are
  // restored to their pre-capture buffers.
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef restored_ro,
                          GetBuffer(read_only));
  EXPECT_EQ(restored_ro, init_read_only);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef restored_ro_borrowed,
                          GetBuffer(borrowed_read_only));
  EXPECT_EQ(restored_ro_borrowed, init_read_only);
  ASSERT_EQ(restored_ro.dynamic_dimensions().size(), 1);
  EXPECT_EQ(restored_ro.dynamic_dimensions()[0].upper_bound, 8);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef restored_pinned,
                          GetBuffer(pinned_read_only));
  EXPECT_EQ(restored_pinned, init_pinned);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef restored_wf_base,
                          GetBuffer(write_first_base));
  EXPECT_EQ(restored_wf_base, init_write_first_base);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef restored_wf_assign,
                          GetBuffer(write_first_assign));
  EXPECT_EQ(restored_wf_assign, init_write_first_assign);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef restored_rtw,
                          GetBuffer(read_then_write));
  EXPECT_EQ(restored_rtw, init_read_then_write);
}

TEST(TensorToBufferTest,
     GraphCaptureTracksLiveCreatedStoragesAndClearsDeferredBuffers) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  const EagerMode prev_mode = GetEagerMode();
  SetEagerMode(EagerMode::kInternalDeferAll);
  const auto cleanup_mode =
      absl::MakeCleanup([prev_mode]() { SetEagerMode(prev_mode); });
  constexpr auto f32_type = mlir::ElementType::F32;

  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef init_preexisting_read,
                          CreateEmptyDeviceBufferRef({2, 3}, f32_type));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef init_preexisting_written,
                          CreateEmptyDeviceBufferRef({2, 3}, f32_type));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef preexisting_new_buf,
                          CreateEmptyDeviceBufferRef({2, 3}, f32_type));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef deferred_live,
                          CreateEmptyDeviceBufferRef({2, 3}, f32_type));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef non_deferred_live,
                          DeviceBufferList::CreatePendingExecution(
                              Shape({2, 3}, f32_type), /*device_index=*/0,
                              /*stream_id=*/0));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef deferred_freed,
                          CreateEmptyDeviceBufferRef({2, 3}, f32_type));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef deferred_freed_written,
                          CreateEmptyDeviceBufferRef({2, 3}, f32_type));

  at::Tensor preexisting_read = MakeTensor(init_preexisting_read);
  at::Tensor preexisting_written = MakeTensor(init_preexisting_written);

  const auto state =
      BeginGraphCaptureStorageTracking(GetCurrentDeviceStreamId());
  absl::Cleanup end_tracking = [&state] {
    EndGraphCaptureStorageTracking(*state);
  };

  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef captured_placeholder,
                          GetBuffer(preexisting_read));
  ASSERT_TRUE(
      AssignBufferToAtTensor(preexisting_new_buf, preexisting_written).ok());

  at::Tensor live_deferred_tensor = MakeTensor(deferred_live);
  at::Tensor live_placeholder_tensor = MakeTensor(captured_placeholder);
  at::Tensor live_materialized_tensor = MakeTensor(non_deferred_live);
  {
    at::Tensor freed_tensor = MakeTensor(deferred_freed);
    TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef freed_read,
                            GetBuffer(freed_tensor));
    EXPECT_EQ(freed_read, deferred_freed);
    ASSERT_TRUE(
        AssignBufferToAtTensor(deferred_freed_written, freed_tensor).ok());
  }

  std::move(end_tracking).Cancel();
  const CapturedGraphStorages captured = EndGraphCaptureStorageTracking(*state);

  ASSERT_EQ(captured.placeholder_to_storage.size(), 1);
  EXPECT_TRUE(captured.placeholder_to_storage.contains(captured_placeholder));
  ASSERT_EQ(captured.writes.size(), 4);
  EXPECT_EQ(captured.writes[0].storage.unsafeGetStorageImpl(),
            live_deferred_tensor.storage().unsafeGetStorageImpl());
  EXPECT_EQ(captured.writes[0].final_buffer, deferred_live);
  EXPECT_TRUE(captured.writes[0].created);
  EXPECT_EQ(captured.writes[1].storage.unsafeGetStorageImpl(),
            live_placeholder_tensor.storage().unsafeGetStorageImpl());
  EXPECT_EQ(captured.writes[1].final_buffer, captured_placeholder);
  EXPECT_TRUE(captured.writes[1].created);
  EXPECT_EQ(captured.writes[2].storage.unsafeGetStorageImpl(),
            live_materialized_tensor.storage().unsafeGetStorageImpl());
  EXPECT_EQ(captured.writes[2].final_buffer, non_deferred_live);
  EXPECT_TRUE(captured.writes[2].created);
  EXPECT_EQ(captured.writes[3].storage.unsafeGetStorageImpl(),
            preexisting_written.storage().unsafeGetStorageImpl());
  EXPECT_EQ(captured.writes[3].final_buffer, preexisting_new_buf);
  EXPECT_FALSE(captured.writes[3].created);

  ASSERT_TRUE(ClearCapturedDeferredStorages(captured).ok());

  // Created storages holding captured deferred ops or placeholders are replaced
  // with fresh empty buffers.
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef cleared_deferred,
                          GetBaseBuffer(live_deferred_tensor.storage()));
  EXPECT_NE(cleared_deferred, deferred_live);
  EXPECT_THAT(cleared_deferred.dimensions(), testing::ElementsAre(2, 3));
  EXPECT_EQ(cleared_deferred.element_type(), f32_type);

  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef cleared_placeholder,
                          GetBaseBuffer(live_placeholder_tensor.storage()));
  EXPECT_NE(cleared_placeholder, captured_placeholder);
  EXPECT_TRUE(cleared_placeholder.is_deferred());
  EXPECT_THAT(cleared_placeholder.dimensions(), testing::ElementsAre(2, 3));
  EXPECT_EQ(cleared_placeholder.element_type(), f32_type);

  // Created storages holding non-deferred buffers and pre-existing written
  // storages (already restored) are left untouched by
  // ClearCapturedDeferredStorages.
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef kept_materialized,
                          GetBaseBuffer(live_materialized_tensor.storage()));
  EXPECT_EQ(kept_materialized, non_deferred_live);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef kept_preexisting,
                          GetBaseBuffer(preexisting_written.storage()));
  EXPECT_EQ(kept_preexisting, init_preexisting_written);
}

TEST(TensorToBufferTest,
     AssignBufferToStorageUpdatesSlotAndAllocateGraphMempoolIdIsUnique) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  const EagerMode prev_mode = GetEagerMode();
  SetEagerMode(EagerMode::kInternalDeferAll);
  const auto cleanup_mode =
      absl::MakeCleanup([prev_mode]() { SetEagerMode(prev_mode); });
  constexpr auto f32_type = mlir::ElementType::F32;

  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef buf0,
                          CreateEmptyDeviceBufferRef({2, 3}, f32_type));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef buf1,
                          CreateEmptyDeviceBufferRef({2, 3}, f32_type));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef wrong_size_buf,
                          CreateEmptyDeviceBufferRef({4, 3}, f32_type));

  at::Tensor tensor = MakeTensor(buf0);
  ASSERT_TRUE(AssignBufferToStorage(buf1, tensor.storage()).ok());
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef read_buf, GetBuffer(tensor));
  EXPECT_EQ(read_buf, buf1);
  EXPECT_FALSE(AssignBufferToStorage(wrong_size_buf, tensor.storage()).ok());

  const c10::MempoolId_t pool1 = AllocateGraphMempoolId();
  const c10::MempoolId_t pool2 = AllocateGraphMempoolId();
  EXPECT_NE(pool1.first, 0);
  EXPECT_EQ(pool1.second, 0);
  EXPECT_NE(pool2.first, pool1.first);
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
  ASSERT_TRUE(AssignBufferToStorage(u8_buf, fp4_tensor.storage()).ok());
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef read_buf,
                          PeekBaseBuffer(fp4_tensor));
  EXPECT_EQ(read_buf, u8_buf);

  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef wrong_u8_buf,
      CreateEmptyDeviceBufferRef({5}, mlir::ElementType::UI8));
  EXPECT_FALSE(AssignBufferToStorage(wrong_u8_buf, fp4_tensor.storage()).ok());
}

TEST(TensorToBufferTest,
     PeekBaseBufferReadsDynamicInfoWithoutInstallingPlaceholder) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  const EagerMode prev_mode = GetEagerMode();
  SetEagerMode(EagerMode::kInternalDeferAll);
  const auto cleanup_mode =
      absl::MakeCleanup([prev_mode]() { SetEagerMode(prev_mode); });

  TT_ASSERT_OK_AND_ASSIGN(
      DeviceBufferRef dyn_buf,
      CreateEmptyDeviceBufferRef({4}, mlir::ElementType::F32));
  ASSERT_TRUE(dyn_buf.MarkDynamic(0, 2, 8).ok());
  at::Tensor dyn_tensor = MakeTensor(dyn_buf);

  const auto state =
      BeginGraphCaptureStorageTracking(GetCurrentDeviceStreamId());
  absl::Cleanup end_tracking = [&state] {
    EndGraphCaptureStorageTracking(*state);
  };

  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef peeked,
                          PeekBaseBuffer(dyn_tensor));
  EXPECT_EQ(peeked, dyn_buf);
  EXPECT_FALSE(peeked.is_placeholder());
  ASSERT_EQ(peeked.dynamic_dimensions().size(), 1);
  EXPECT_EQ(peeked.dynamic_dimensions()[0].upper_bound, 8);

  std::move(end_tracking).Cancel();
  const CapturedGraphStorages captured = EndGraphCaptureStorageTracking(*state);
  EXPECT_TRUE(captured.placeholder_to_storage.empty());
  EXPECT_TRUE(captured.writes.empty());
}

TEST(TensorToBufferTest, ClearCapturedDeferredStoragesAbortedSetsErrorBuffers) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  const EagerMode prev_mode = GetEagerMode();
  SetEagerMode(EagerMode::kInternalDeferAll);
  const auto cleanup_mode =
      absl::MakeCleanup([prev_mode]() { SetEagerMode(prev_mode); });

  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef deferred_one,
      CreateEmptyDeviceBufferRef({2, 3}, mlir::ElementType::F32));
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef deferred_two,
      CreateEmptyDeviceBufferRef({2, 3}, mlir::ElementType::F32));

  const auto state =
      BeginGraphCaptureStorageTracking(GetCurrentDeviceStreamId());
  absl::Cleanup end_tracking = [&state] {
    EndGraphCaptureStorageTracking(*state);
  };

  at::Tensor t1 = MakeTensor(deferred_one);
  at::Tensor t2 = MakeTensor(deferred_two);

  std::move(end_tracking).Cancel();
  const CapturedGraphStorages captured = EndGraphCaptureStorageTracking(*state);
  ASSERT_EQ(captured.writes.size(), 2);

  ASSERT_TRUE(
      ClearCapturedDeferredStorages(captured, StorageClearMode::kAborted).ok());
  for (const at::Tensor& tensor : {t1, t2}) {
    TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef buf, PeekBaseBuffer(tensor));
    const xla::Future<> future =
        buf.device_buffer_list()->GetMaterializationFuture();
    ASSERT_TRUE(future.IsValid());
    ASSERT_TRUE(future.IsKnownReady());
    const absl::Status status = future.Await();
    EXPECT_FALSE(status.ok());
    EXPECT_THAT(status.message(), testing::HasSubstr("aborted graph capture"));
  }
}

TEST(TensorToBufferTest, GetBaseBufferAndPeekBaseBufferRejectInvalidStorages) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);

  c10::Storage undefined_storage;
  EXPECT_THAT(GetBaseBuffer(undefined_storage).status().message(),
              testing::HasSubstr("storage is undefined"));
  EXPECT_THAT(PeekBaseBuffer(undefined_storage).status().message(),
              testing::HasSubstr("storage is undefined"));

  int dummy_cpu_val = 42;
  c10::Storage cpu_storage(c10::make_intrusive<c10::StorageImpl>(
      c10::StorageImpl::use_byte_size_t(), sizeof(dummy_cpu_val),
      c10::DataPtr(&dummy_cpu_val, c10::Device(c10::DeviceType::CPU)),
      /*allocator=*/nullptr, /*resizable=*/false));
  EXPECT_THAT(GetBaseBuffer(cpu_storage).status().message(),
              testing::HasSubstr("expected storage to be on"));
  EXPECT_THAT(PeekBaseBuffer(cpu_storage).status().message(),
              testing::HasSubstr("expected storage to be on"));

  c10::Storage null_tpu_storage(c10::make_intrusive<c10::StorageImpl>(
      c10::StorageImpl::use_byte_size_t(), 4,
      c10::DataPtr(nullptr, c10::Device(c10::DeviceType::PrivateUse1, 0)),
      /*allocator=*/nullptr, /*resizable=*/false));
  EXPECT_THAT(GetBaseBuffer(null_tpu_storage).status().message(),
              testing::HasSubstr("storage data_ptr is null"));
  EXPECT_THAT(PeekBaseBuffer(null_tpu_storage).status().message(),
              testing::HasSubstr("storage data_ptr is null"));
}

}  // namespace
}  // namespace torch_tpu
