# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""End-to-end tests for on-device argument relayout fallback in torch.compile."""

import os
from absl.testing import absltest
from absl.testing import parameterized
import torch
import torch_tpu  # pylint: disable=unused-import  # noqa: F401
from torch_tpu._internal.compile import tpu_torch_compile
from torch_tpu._internal.utils import test_utils as utils
from tests import seed_test_utils


def _is_fallback_disabled() -> bool:
  val = os.environ.get(
      "TORCH_TPU_INTERNAL_DISABLE_ARGUMENT_RELAYOUT_FALLBACK", ""
  ).lower()
  return val in ("1", "true", "yes")


class ArgumentRelayoutFallbackTest(seed_test_utils.RepeatableTest):

  def setUp(self):
    super().setUp()
    torch._dynamo.reset()
    tpu_torch_compile.reset_argument_relayout_fallback_count()

  def _make_custom_layout_tensor(
      self,
      cpu_tensor: torch.Tensor,
      layout: torch.tpu.TpuLayout,
  ) -> torch.Tensor:
    with torch.tpu.LayoutContext(layout):
      tpu_tensor = cpu_tensor.to("tpu")
    torch.accelerator.synchronize()
    return tpu_tensor

  @parameterized.named_parameters(
      ("bf16_2d", (32, 64), torch.bfloat16, [0, 1], [[8, 128]]),
      ("f32_2d", (32, 64), torch.float32, [0, 1], [[8, 128]]),
      ("bf16_3d", (4, 16, 32), torch.bfloat16, [0, 2, 1], [[8, 128]]),
      ("f32_3d", (4, 16, 32), torch.float32, [0, 2, 1], [[8, 128]]),
  )
  def test_compiled_graph_relayouts_mismatched_argument_layout(
      self, shape, dtype, minor_to_major, tiles
  ):
    weight_cpu = torch.randn(shape[-1], shape[-1], dtype=dtype)
    weight_tpu = weight_cpu.to("tpu")

    def fn(x):
      return torch.matmul(x, weight_tpu) + x

    compiled_fn = torch.compile(fn, backend="tpu")

    # Warm up on a default-layout tensor so the compiled executable expects the
    # default layout. Use HIGHEST precision for float32 matmuls so CPU reference
    # comparison is exact.
    prec = (
        torch.tpu.Precision.HIGHEST
        if dtype == torch.float32
        else torch.tpu.Precision.DEFAULT
    )
    with torch.tpu.precision(prec):
      x_default_cpu = torch.randn(*shape, dtype=dtype)
      x_default = x_default_cpu.to("tpu")
      y_default = compiled_fn(x_default)
      torch.accelerator.synchronize()
      utils.assert_close(
          y_default.cpu(),
          torch.matmul(x_default_cpu, weight_cpu) + x_default_cpu,
          rtol=2e-2,
          atol=2e-2,
      )
      self.assertEqual(
          tpu_torch_compile.get_argument_relayout_fallback_count(), 0
      )

      # Create a same-shape, same-stride tensor with a different on-device
      # layout.
      x_custom_cpu = torch.randn(*shape, dtype=dtype)
      custom_layout = torch.tpu.TpuLayout(
          minor_to_major=minor_to_major, tiles=tiles
      )
      x_custom = self._make_custom_layout_tensor(x_custom_cpu, custom_layout)
      default_device_layout = torch.tpu.get_device_layout_if_materialized(
          x_default
      )
      custom_device_layout = torch.tpu.get_device_layout_if_materialized(
          x_custom
      )
      self.assertNotEqual(custom_device_layout, default_device_layout)

      if _is_fallback_disabled():
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Tests fallback kill switch.
            RuntimeError, "expected argument .* to have on-device layout"
        ):
          y_err = compiled_fn(x_custom)
          _ = y_err.cpu()
        self.assertEqual(
            tpu_torch_compile.get_argument_relayout_fallback_count(), 0
        )
        return

      # First mismatched call triggers relayout fallback and caches the copy.
      y_custom = compiled_fn(x_custom)
      torch.accelerator.synchronize()
      expected = torch.matmul(x_custom_cpu, weight_cpu) + x_custom_cpu
      utils.assert_close(y_custom.cpu(), expected, rtol=2e-2, atol=2e-2)
      self.assertEqual(
          tpu_torch_compile.get_argument_relayout_fallback_count(), 1
      )
      cache_size_after_first = (
          tpu_torch_compile.get_argument_relayout_cache_size()
      )
      self.assertGreaterEqual(cache_size_after_first, 1)

      # Caller's original tensor remains valid with its original layout.
      self.assertEqual(
          torch.tpu.get_device_layout_if_materialized(x_custom),
          custom_device_layout,
      )
      utils.assert_close(x_custom.cpu(), x_custom_cpu, rtol=0.0, atol=0.0)

      # Second mismatched call hits the relayout executable cache.
      x_custom_2_cpu = torch.randn(*shape, dtype=dtype)
      x_custom_2 = self._make_custom_layout_tensor(
          x_custom_2_cpu, custom_layout
      )
      y_custom_2 = compiled_fn(x_custom_2)
      torch.accelerator.synchronize()
      utils.assert_close(
          y_custom_2.cpu(),
          torch.matmul(x_custom_2_cpu, weight_cpu) + x_custom_2_cpu,
          rtol=2e-2,
          atol=2e-2,
      )
      self.assertEqual(
          tpu_torch_compile.get_argument_relayout_fallback_count(), 2
      )
      self.assertEqual(
          tpu_torch_compile.get_argument_relayout_cache_size(),
          cache_size_after_first,
      )

      # Subsequent matched-layout call stays on the zero-overhead fast path.
      y_default_2 = compiled_fn(x_default)
      torch.accelerator.synchronize()
      utils.assert_close(
          y_default_2.cpu(),
          torch.matmul(x_default_cpu, weight_cpu) + x_default_cpu,
          rtol=2e-2,
          atol=2e-2,
      )
      self.assertEqual(
          tpu_torch_compile.get_argument_relayout_fallback_count(), 2
      )

  def test_aliased_mismatched_arguments_are_deduplicated(self):
    if _is_fallback_disabled():
      self.skipTest("Requires argument relayout fallback to be enabled.")

    def fn(a, b):
      return a + 2.0 * b

    compiled_fn = torch.compile(fn, backend="tpu")

    # Warm up on an aliased pair `(a_def, a_def)` so TorchDynamo guards match
    # `(x_custom, x_custom)` without recompiling.
    a_def = torch.randn(32, 32, dtype=torch.float32, device="tpu")
    _ = compiled_fn(a_def, a_def)
    torch.accelerator.synchronize()
    self.assertEqual(
        tpu_torch_compile.get_argument_relayout_fallback_count(), 0
    )

    x_cpu = torch.randn(32, 32, dtype=torch.float32)
    x_custom = self._make_custom_layout_tensor(
        x_cpu, torch.tpu.TpuLayout(minor_to_major=[0, 1], tiles=[[8, 128]])
    )
    out = compiled_fn(x_custom, x_custom)
    torch.accelerator.synchronize()
    utils.assert_close(out.cpu(), 3.0 * x_cpu, rtol=1e-4, atol=1e-4)
    # Deduplicated: 1 relayout for 2 aliased argument slots.
    self.assertEqual(
        tpu_torch_compile.get_argument_relayout_fallback_count(), 1
    )
    utils.assert_close(x_custom.cpu(), x_cpu, rtol=0.0, atol=0.0)

  def test_multiple_distinct_mismatched_arguments(self):
    if _is_fallback_disabled():
      self.skipTest("Requires argument relayout fallback to be enabled.")

    def fn(a, b):
      return a * 3.0 - b

    compiled_fn = torch.compile(fn, backend="tpu")

    a_def = torch.randn(4, 16, 32, dtype=torch.float32, device="tpu")
    b_def = torch.randn(4, 16, 32, dtype=torch.float32, device="tpu")
    _ = compiled_fn(a_def, b_def)
    torch.accelerator.synchronize()
    self.assertEqual(
        tpu_torch_compile.get_argument_relayout_fallback_count(), 0
    )

    a_cpu = torch.randn(4, 16, 32, dtype=torch.float32)
    b_cpu = torch.randn(4, 16, 32, dtype=torch.float32)
    a_custom = self._make_custom_layout_tensor(
        a_cpu, torch.tpu.TpuLayout(minor_to_major=[0, 2, 1], tiles=[[8, 128]])
    )
    b_custom = self._make_custom_layout_tensor(
        b_cpu, torch.tpu.TpuLayout(minor_to_major=[1, 0, 2], tiles=[[8, 128]])
    )
    out = compiled_fn(a_custom, b_custom)
    torch.accelerator.synchronize()
    utils.assert_close(out.cpu(), a_cpu * 3.0 - b_cpu, rtol=1e-4, atol=1e-4)
    self.assertEqual(
        tpu_torch_compile.get_argument_relayout_fallback_count(), 2
    )

  def test_sparsecore_t8_layout_is_rejected(self):
    def fn(x):
      return x + 1.0

    compiled_fn = torch.compile(fn, backend="tpu")
    x_def = torch.randn(32, 64, dtype=torch.float32, device="tpu")
    _ = compiled_fn(x_def)
    torch.accelerator.synchronize()

    x_t8 = self._make_custom_layout_tensor(
        torch.randn(32, 64, dtype=torch.float32),
        torch.tpu.TpuLayout(minor_to_major=[1, 0], tiles=[[8]]),
    )
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Tests SparseCore T(8) rejection.
        RuntimeError, "expected argument .* to have on-device layout"
    ):
      _ = compiled_fn(x_t8).cpu()
    self.assertEqual(
        tpu_torch_compile.get_argument_relayout_fallback_count(), 0
    )


if __name__ == "__main__":
  absltest.main()
