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

"""CPU unit tests for TPU Meta kernel overrides."""

from collections.abc import Callable
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch._subclasses import fake_tensor
from torch.fx.experimental import symbolic_shapes
from torch_tpu import _loader
from torch_tpu._internal.compile import meta_registration_overrides

aten = torch.ops.aten


class MetaOverridesTest(parameterized.TestCase):  # ABSLTEST_OK=No RNG used.
  """Tests FFT Meta overrides on CUDA and TPU in FakeTensorMode."""

  @classmethod
  def setUpClass(cls) -> None:
    super().setUpClass()
    # Register the "tpu" PrivateUse1 device name on CPU-only test runners.
    _loader._init_device("tpu")  # pylint: disable=protected-access  # INIT_DEVICE_OK=CPU runner
    meta_registration_overrides.register()

  def _check_tpu_vs_gpu_out_metadata(
      self, op_fn: Callable[[str], torch.Tensor]
  ) -> None:
    with fake_tensor.FakeTensorMode():
      tpu_out = op_fn("tpu")
      cuda_out = op_fn("cuda")
      self.assertEqual(tpu_out.shape, cuda_out.shape)
      self.assertEqual(tpu_out.stride(), cuda_out.stride())
      self.assertEqual(tpu_out.dtype, cuda_out.dtype)
      self.assertEqual(tpu_out.layout, cuda_out.layout)

  def test_fft_c2c(self) -> None:
    def fft(device: str) -> torch.Tensor:
      x = torch.empty((2, 8), dtype=torch.complex64, device=device)
      return aten._fft_c2c.default(x, [-1], 0, True)

    self._check_tpu_vs_gpu_out_metadata(fft)

  def test_fft_r2c(self) -> None:
    def fft(device: str) -> torch.Tensor:
      x = torch.empty((2, 8), dtype=torch.bfloat16, device=device)
      return aten._fft_r2c.default(x, [-1], 0, True)

    self._check_tpu_vs_gpu_out_metadata(fft)

  def test_fft_c2r(self) -> None:
    def fft(device: str) -> torch.Tensor:
      x = torch.empty((2, 5), dtype=torch.complex64, device=device)
      return aten._fft_c2r.default(x, [-1], 0, 8)

    self._check_tpu_vs_gpu_out_metadata(fft)

  @parameterized.named_parameters(
      ("r2c", aten._fft_r2c.default, torch.float32, ([], 0, True)),
      ("c2r", aten._fft_c2r.default, torch.complex64, ([], 0, 8)),
  )
  def test_fft_empty_dim(
      self,
      op: Callable[..., torch.Tensor],
      dtype: torch.dtype,
      args: tuple[Any, ...],
  ) -> None:
    with fake_tensor.FakeTensorMode():
      x = torch.empty((2, 8), dtype=dtype, device="tpu")
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=TPU Meta empty-dim check.
          RuntimeError,
          "expected at least 1 transform dimension, got 0",
      ):
        op(x, *args)

  @parameterized.named_parameters(
      ("8x5", (8, 5)),
      ("6x3", (6, 3)),
  )
  def test_fft_non_contiguous_input(self, shape: tuple[int, int]) -> None:
    lastdim = 2 * (shape[1] - 1)
    with fake_tensor.FakeTensorMode():
      with self.subTest("c2c"):
        x = torch.empty(shape, dtype=torch.complex64, device="tpu").t()
        self.assertFalse(x.is_contiguous())
        tpu_out = aten._fft_c2c.default(x, [0], 0, True)
        self.assertTrue(tpu_out.is_contiguous())
      with self.subTest("r2c"):
        x = torch.empty(shape, dtype=torch.float32, device="tpu").t()
        self.assertFalse(x.is_contiguous())
        tpu_out = aten._fft_r2c.default(x, [0], 0, True)
        self.assertTrue(tpu_out.is_contiguous())
      with self.subTest("c2r"):
        x = torch.empty(shape, dtype=torch.complex64, device="tpu").t()
        self.assertFalse(x.is_contiguous())
        tpu_out = aten._fft_c2r.default(x, [0], 0, lastdim)
        self.assertTrue(tpu_out.is_contiguous())

  def test_fft_c2c_empty_dim(self) -> None:
    with fake_tensor.FakeTensorMode():
      x = torch.empty((8, 4), dtype=torch.complex64, device="tpu").t()
      self.assertFalse(x.is_contiguous())
      tpu_out = aten._fft_c2c.default(x, [], 0, True)
      self.assertEqual(tpu_out.shape, x.shape)
      self.assertEqual(tpu_out.dtype, x.dtype)
      self.assertTrue(tpu_out.is_contiguous())

  def test_masked_scatter_inplace_meta_checks_broadcast_and_couples_dims(
      self,
  ) -> None:
    shape_env = symbolic_shapes.ShapeEnv(duck_shape=False)
    with fake_tensor.FakeTensorMode(shape_env=shape_env):
      s_x = shape_env.create_symintnode(
          shape_env.create_symbol(
              4, source=torch._dynamo.source.LocalSource("s_x")
          ),
          hint=4,
      )
      s_m = shape_env.create_symintnode(
          shape_env.create_symbol(
              4, source=torch._dynamo.source.LocalSource("s_m")
          ),
          hint=4,
      )
      s_b = shape_env.create_symintnode(
          shape_env.create_symbol(
              3, source=torch._dynamo.source.LocalSource("s_b")
          ),
          hint=3,
      )
      # Run on CPU to match FakeTensor dimension-coupling discovery.
      x = torch.empty((s_b, s_x), dtype=torch.float32, device="cpu")
      mask = torch.empty((1, s_m), dtype=torch.bool, device="cpu")
      source = torch.empty((12,), dtype=torch.float32, device="cpu")
      out = aten.masked_scatter_.default(x, mask, source)
      self.assertIs(out, x)
      self.assertEqual(
          shape_env.replace(s_m.node.expr), shape_env.replace(s_x.node.expr)
      )

      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Meta broadcast validation.
          RuntimeError,
          r"output with shape torch\.Size\(\[1, 3\]\) doesn't match the"
          r" broadcast shape \(4, 3\)",
      ):
        aten.masked_scatter_.default(
            torch.empty((1, 3), dtype=torch.float32, device="cpu"),
            torch.empty((4, 3), dtype=torch.bool, device="cpu"),
            torch.empty((12,), dtype=torch.float32, device="cpu"),
        )


if __name__ == "__main__":
  absltest.main()
