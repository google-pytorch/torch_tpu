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

#ifndef TORCH_TPU_CSRC_PJRT_RUNTIME_SHAPE_METADATA_POOL_H_
#define TORCH_TPU_CSRC_PJRT_RUNTIME_SHAPE_METADATA_POOL_H_

#include <cstdint>
#include <memory>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "xla/layout.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/shape.h"

namespace torch_tpu {

// Thread-safe pool of `S32[rank]` buffers in pinned host memory (`S(5)`) for
// runtime shape metadata parameters of unbounded dynamic executables. Each
// buffer holds the runtime dimensions of one dynamic operand.
//
// Idle buffers are keyed by their `xla::Shape` (rank and layout) and
// overwritten in place on reuse. Each shape keeps at most
// `kMaxIdleEntriesPerShape` idle buffers. All buffers belong to the device of
// the pool. Destroy the pool and all acquired buffers before destroying the
// `xla::PjRtClient`.
class RuntimeShapeMetadataPool
    : public std::enable_shared_from_this<RuntimeShapeMetadataPool> {
 public:
  // Maximum idle buffers retained per metadata shape (one 4 KiB page each, up
  // to 512 KiB per shape). Covers the default TPU PjRt limit of 32 in-flight
  // executions with up to 3 same-shape metadata buffers per kernel.
  static constexpr int64_t kMaxIdleEntriesPerShape = 128;

  // Returns a pool of buffers on `device`, which must outlive the pool.
  [[nodiscard]] static absl_nonnull std::shared_ptr<RuntimeShapeMetadataPool>
  Create(const xla::PjRtDevice* absl_nonnull device) {
    return std::shared_ptr<RuntimeShapeMetadataPool>(
        new RuntimeShapeMetadataPool(device));
  }

  RuntimeShapeMetadataPool(const RuntimeShapeMetadataPool&) = delete;
  RuntimeShapeMetadataPool& operator=(const RuntimeShapeMetadataPool&) = delete;

  // Returns a pinned host buffer holding `dimensions`, whose shape is
  // `S32[dimensions.size()]` with `layout` in host memory (`S(5)`). Reuses an
  // idle buffer if available, or allocates one on the device of the pool.
  // `layout` must store the elements contiguously from the start, e.g.
  // `{0:T(128)}` with at most one 1D tile; `Acquire()` does not check it.
  //
  // Releasing the last copy of the returned pointer returns the buffer to the
  // pool, or destroys it if the pool is gone, the buffer is deleted, or the
  // pool is full for its shape. Keep a copy until every execution that reads
  // the buffer completes.
  absl::StatusOr<absl_nonnull std::shared_ptr<xla::PjRtBuffer>> Acquire(
      absl::Span<const int32_t> dimensions, const xla::Layout& layout)
      ABSL_LOCKS_EXCLUDED(mu_);

 private:
  // A pooled buffer with its cached `idle_` key and pinned host pointer.
  // Holding `host_memory` across calls is safe because checked-out entries
  // have exclusive host access and are never donated.
  struct Entry {
    xla::Shape shape;
    std::unique_ptr<xla::PjRtBuffer> buffer;
    // Declared after `buffer` so the external reference is released first.
    std::unique_ptr<xla::PjRtBuffer::ExternalReference> host_memory;
  };

  explicit RuntimeShapeMetadataPool(const xla::PjRtDevice* absl_nonnull device)
      : device_(device) {}

  static absl::StatusOr<std::unique_ptr<Entry>> CreateEntry(
      const xla::Shape& shape, const xla::PjRtDevice& device);

  void Release(std::unique_ptr<Entry> entry) ABSL_LOCKS_EXCLUDED(mu_);

  // Idle buffers are keyed by `shape` only, so all of them must be on this
  // device.
  const xla::PjRtDevice* absl_nonnull const device_;
  absl::Mutex mu_;
  // Idle entries keyed by metadata `xla::Shape` (e.g.
  // `S32[rank]{0:T(128)S(5)}`). Entries are popped while in use and pushed back
  // on release.
  absl::flat_hash_map<xla::Shape, std::vector<std::unique_ptr<Entry>>> idle_
      ABSL_GUARDED_BY(mu_);
};

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_PJRT_RUNTIME_SHAPE_METADATA_POOL_H_
