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
import importlib
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch._subclasses import fake_tensor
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

  @parameterized.named_parameters(
      ("single", False, 2, {"precalculated_scale": None}),
      (
          "dual",
          True,
          4,
          {"precalculated_scale": None, "precalculated_scale_reverse": None},
      ),
  )
  def test_quantize_tensor_meta_accepts_none_precalculated_scale(
      self,
      dual: bool,
      expected_len: int,
      scale_kwargs: dict[str, Any],
  ) -> None:
    if not hasattr(torch.nn.functional, "quantize_tensor"):
      self.skipTest("quantize_tensor requires PyTorch 2.16+")
    nn_functional = torch.nn.functional
    qval = importlib.import_module("torch.utils._quantize_tensor_validation")
    with fake_tensor.FakeTensorMode():
      x = torch.empty((32, 32), dtype=torch.bfloat16, device="tpu")
      out = meta_registration_overrides._tpu_quantize_meta(  # pylint: disable=protected-access
          x,
          [-2, -1],
          nn_functional.ScalingType.BlockWise1x32.value,
          torch.float8_e4m3fn,
          nn_functional.ScalingAlgorithm.MXFP_E8M0_RU.value,
          nn_functional.SwizzleType.SWIZZLE_32_4_4.value,
          False,
          qval=qval,
          dual=dual,
          **scale_kwargs,
      )
      self.assertLen(out, expected_len)

  @parameterized.named_parameters(
      ("single_nonempty", False, {"precalculated_scale": [None]}),
      ("single_empty", False, {"precalculated_scale": []}),
      ("dual_first", True, {"precalculated_scale": []}),
      ("dual_reverse", True, {"precalculated_scale_reverse": []}),
  )
  def test_quantize_tensor_meta_rejects_precalculated_scale(
      self,
      dual: bool,
      scale_kwargs: dict[str, Any],
  ) -> None:
    if not hasattr(torch.nn.functional, "quantize_tensor"):
      self.skipTest("quantize_tensor requires PyTorch 2.16+")
    nn_functional = torch.nn.functional
    qval = importlib.import_module("torch.utils._quantize_tensor_validation")
    with fake_tensor.FakeTensorMode():
      x = torch.empty((32, 32), dtype=torch.bfloat16, device="tpu")
      resolved_kwargs = {
          k: (
              [torch.empty((1,), dtype=torch.float32, device="tpu")]
              if v == [None]
              else v
          )
          for k, v in scale_kwargs.items()
      }
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=TPU Meta precalculated_scale check.
          ValueError,
          "does not support precalculated_scale",
      ):
        meta_registration_overrides._tpu_quantize_meta(  # pylint: disable=protected-access
            x,
            [-2, -1],
            nn_functional.ScalingType.BlockWise1x32.value,
            torch.float8_e4m3fn,
            nn_functional.ScalingAlgorithm.MXFP_E8M0_RU.value,
            nn_functional.SwizzleType.SWIZZLE_32_4_4.value,
            False,
            qval=qval,
            dual=dual,
            **resolved_kwargs,
        )


if __name__ == "__main__":
  absltest.main()
