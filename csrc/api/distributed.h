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

#ifndef TORCH_TPU_CSRC_API_DISTRIBUTED_H_
#define TORCH_TPU_CSRC_API_DISTRIBUTED_H_

#include <string>
#include <string_view>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/time/time.h"
#include "c10/util/intrusive_ptr.h"
#include "torch/csrc/distributed/c10d/ProcessGroup.hpp"
#include "torch/csrc/distributed/c10d/Store.hpp"

namespace torch_tpu {

// Configuration for pure-C++ `ProcessGroupTpu` initialization and registration
// in PyTorch's `c10d` group registry (with zero `torch_python` dependency).
struct DistributedProcessGroupOptions {
  // Unique name under which the `c10d::ProcessGroup` is registered via
  // `c10d::register_process_group`. Must match the group name referenced in
  // the AOT-compiled module (`"0"` for the default world group in PyTorch).
  std::string group_name = "0";

  // Required rank of this process inside the process group
  // (`0 <= rank < group_size`).
  int rank = -1;

  // Required number of ranks in the process group (`> 0`).
  int group_size = 0;

  // Optional caller-provided `c10d::Store`. When null, a `c10d::TCPStore` is
  // constructed from `MASTER_ADDR` and `MASTER_PORT` environment variables,
  // with rank 0 hosting the server. Caller-provided stores keep their existing
  // timeout unmodified.
  c10::intrusive_ptr<c10d::Store> store;

  // Optional store key prefix (e.g. `"1/"`). When non-empty, wraps the
  // underlying store in `c10d::PrefixStore(store_prefix, store)` so subgroups
  // sharing one root store remain isolated.
  std::string store_prefix;

  // Rendezvous and store timeout applied when creating a new `TCPStore`
  // (must be finite and in `[1ms, 365d]`).
  absl::Duration timeout = absl::Minutes(5);
};

// Initializes a `ProcessGroupTpu`-backed `c10d::ProcessGroup`, retains strong
// ownership (since `c10d` holds weak pointers), and registers it under
// `options.group_name` via `c10d::register_process_group`.
//
// Requires `torch_tpu::Init()` to have been called first.
// `torch_tpu::Shutdown()` automatically unregisters and shuts down all retained
// process groups before tearing down PJRT state; callers must drop any
// returned `c10::intrusive_ptr<c10d::ProcessGroup>` handles before calling
// `Shutdown()`.
absl::StatusOr<c10::intrusive_ptr<c10d::ProcessGroup>> InitProcessGroup(
    const DistributedProcessGroupOptions& options);

// Unregisters and shuts down a process group created by `InitProcessGroup`.
// Returns `NOT_FOUND` if `group_name` was not registered via this API.
absl::Status DestroyProcessGroup(std::string_view group_name);

// Unregisters and shuts down all process groups retained by `InitProcessGroup`.
void DestroyAllProcessGroups();

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_API_DISTRIBUTED_H_
