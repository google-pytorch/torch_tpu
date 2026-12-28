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

#include "csrc/api/runtime.h"

#include "ATen/core/TensorBody.h"
#include "ATen/ops/allclose.h"
#include "ATen/ops/full.h"
#include "absl/status/status.h"
#include "c10/core/Device.h"
#include "gtest/gtest.h"

namespace torch_tpu {
namespace {

TEST(RuntimeTest, InitSetsUpTpuDeviceUntilShutdown) {
  ASSERT_EQ(Init(), absl::OkStatus());
  // A second call does nothing.
  ASSERT_EQ(Init(), absl::OkStatus());

  {
    const at::Tensor cpu = at::full({2, 3}, 2.5f);
    const at::Tensor tpu = cpu.to(c10::Device("tpu"));

    EXPECT_TRUE(tpu.device().is_privateuseone());
    EXPECT_TRUE(at::allclose(tpu.add(tpu).cpu(), cpu.add(cpu)));
  }

  Shutdown();
  // A second call does nothing.
  Shutdown();
}

}  // namespace
}  // namespace torch_tpu
