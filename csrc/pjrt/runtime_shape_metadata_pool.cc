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

#include "csrc/pjrt/runtime_shape_metadata_pool.h"

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "csrc/common/error_utils.h"
#include "xla/layout.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"

namespace torch_tpu {

absl::StatusOr<std::unique_ptr<RuntimeShapeMetadataPool::Entry>>
RuntimeShapeMetadataPool::CreateEntry(const xla::Shape& shape,
                                      const xla::PjRtDevice& device) {
  TT_ASSIGN_OR_RETURN(
      xla::PjRtMemorySpace* const memory_space,
      WrapXlaError(device.memory_space_by_kind("pinned_host"),
                   /*context=*/"failed to get the pinned host memory space"));
  auto entry = std::make_unique<Entry>();
  entry->shape = shape;
  TT_ASSIGN_OR_RETURN(
      entry->buffer,
      WrapXlaError(
          device.client()->CreateUninitializedBuffer(shape, memory_space),
          /*context=*/"failed to create a runtime shape metadata buffer"));
  // TPU allocates the pinned host memory asynchronously. Wait for it so that a
  // failed allocation returns an error instead of a crash in
  // `AcquireExternalReference()`.
  TT_RETURN_IF_ERROR(WrapXlaError(
      entry->buffer->GetReadyFuture().Await(),
      /*context=*/"failed to allocate a runtime shape metadata buffer"));
  TT_ASSIGN_OR_RETURN(
      entry->host_memory,
      WrapXlaError(entry->buffer->AcquireExternalReference(),
                   /*context=*/"failed to get the host memory of a runtime "
                               "shape metadata buffer"));
  return entry;
}

void RuntimeShapeMetadataPool::Release(std::unique_ptr<Entry> entry) {
  // Never reuse a buffer that the caller deleted; destroy it instead.
  if (entry->buffer->IsDeleted()) {
    return;
  }
  absl::MutexLock lock(mu_);
  std::vector<std::unique_ptr<Entry>>& idle_for_shape = idle_[entry->shape];
  if (static_cast<int64_t>(idle_for_shape.size()) < kMaxIdleEntriesPerShape) {
    idle_for_shape.push_back(std::move(entry));
  }
  // If the pool is at capacity, `entry` is destroyed outside `mu_`, because a
  // parameter is destroyed after the local `lock`.
}

absl::StatusOr<absl_nonnull std::shared_ptr<xla::PjRtBuffer>>
RuntimeShapeMetadataPool::Acquire(const absl::Span<const int32_t> dimensions,
                                  const xla::Layout& layout) {
  xla::Shape shape = xla::ShapeUtil::MakeShape(
      xla::S32, {static_cast<int64_t>(dimensions.size())});
  *shape.mutable_layout() = layout;
  shape.mutable_layout()->set_memory_space(xla::Layout::kHostMemorySpace);

  std::unique_ptr<Entry> entry;
  {
    absl::MutexLock lock(mu_);
    if (const auto it = idle_.find(shape);
        it != idle_.end() && !it->second.empty()) {
      entry = std::move(it->second.back());
      it->second.pop_back();
    }
  }
  if (entry == nullptr) {
    TT_ASSIGN_OR_RETURN(entry, CreateEntry(shape, *device_));
  }

  // Only this thread owns `entry`, and an `S32[rank]` layout with at most one
  // 1D tile stores the `rank` elements contiguously from the start, so a flat
  // copy into the pinned host buffer is safe.
  absl::c_copy(dimensions,
               static_cast<int32_t*>(
                   entry->host_memory->OpaqueDeviceMemoryDataPointer()));

  xla::PjRtBuffer* const buffer = entry->buffer.get();
  return std::shared_ptr<xla::PjRtBuffer>(
      buffer, [weak = weak_from_this(),
               entry = std::move(entry)](xla::PjRtBuffer*) mutable {
        // The deleter owns `entry` (which owns the buffer) and ignores its
        // argument. Move `entry` out so it is destroyed at strong count zero
        // even if a `weak_ptr` keeps the control block alive.
        std::unique_ptr<Entry> owned = std::move(entry);
        if (std::shared_ptr<RuntimeShapeMetadataPool> pool = weak.lock()) {
          pool->Release(std::move(owned));
        }
      });
}

}  // namespace torch_tpu
