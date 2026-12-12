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

"""Tests for C++ `aten.addmm` scalar elision and bfloat16 alpha folding."""

from collections.abc import Callable

from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch_tpu._internal import execution_mode
from torch_tpu._internal.compile import debug
from torch_tpu._internal.compile import tpu_torch_compile
from torch_tpu._internal.utils import test_utils as utils
from tests import seed_test_utils


def _inputs(
    dtype: torch.dtype, m: int = 256, k: int = 32, n: int = 384
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  # A LoRA-shaped product: rank-32 `mat1 @ mat2` added to a base output.
  generator = torch.Generator().manual_seed(0)
  self_ = torch.randn(m, n, generator=generator)
  mat1 = torch.randn(m, k, generator=generator)
  mat2 = torch.randn(k, n, generator=generator)
  return self_.to(dtype), mat1.to(dtype), mat2.to(dtype)


def _compile_and_capture_mlir(
    fn: Callable[..., torch.Tensor],
    *args: torch.Tensor,
) -> tuple[torch.Tensor, str]:
  torch._dynamo.reset()
  debugs: list[debug.TpuCompileDebug] = []
  options = {"serializable": False, "debug_callback": debugs.append}
  compiled = torch.compile(fn, backend="tpu", fullgraph=True, options=options)
  out = compiled(*args)
  return out, debugs[0].stablehlo_forward_text[0]


class AddmmLoweringTest(seed_test_utils.RepeatableTest):

  def test_bfloat16_unit_scalars_elide_multiplies_and_keep_bf16_dot(self):
    tpu_inputs = tuple(tensor.to("tpu") for tensor in _inputs(torch.bfloat16))
    _, mlir = _compile_and_capture_mlir(torch.addmm, *tpu_inputs)
    self.assertNotIn("stablehlo.multiply", mlir)
    self.assertIn("stablehlo.dot", mlir)
    self.assertIn(
        "(tensor<256x32xbf16>, tensor<32x384xbf16>) -> tensor<256x384xf32>",
        mlir,
    )

  def test_eager_bfloat16_unit_scalars_elide_multiplies_and_scalar_args(self):
    for scalar_kwargs in (
        {},
        {"beta": 1, "alpha": 1},
        {"beta": 1.0, "alpha": 1.0},
    ):
      with self.subTest(scalar_kwargs=scalar_kwargs):
        self_, mat1, mat2 = (
            tensor.to("tpu") for tensor in _inputs(torch.bfloat16)
        )
        torch.accelerator.synchronize()
        with execution_mode.set_eager_mode(
            execution_mode.EagerMode.DEFER_AND_FUSE
        ):
          out = torch.addmm(self_, mat1, mat2, **scalar_kwargs)
        mlir = tpu_torch_compile.serialize_mlir_text(
            tpu_torch_compile.build_mlir([out], [self_, mat1, mat2])
        )
        self.assertNotIn("stablehlo.multiply", mlir)
        self.assertNotIn("%arg3", mlir)
        self.assertIn("stablehlo.dot", mlir)
        self.assertIn(
            "(tensor<256x32xbf16>, tensor<32x384xbf16>) -> tensor<256x384xf32>",
            mlir,
        )
        _ = out.cpu()

  @parameterized.parameters(0.5, 0.25, 2.0**-10, 2.0**-63)
  def test_bfloat16_power_of_two_alpha_folds_into_mat1(self, alpha):
    tpu_inputs = tuple(tensor.to("tpu") for tensor in _inputs(torch.bfloat16))
    _, mlir = _compile_and_capture_mlir(
        lambda self_, mat1, mat2: torch.addmm(self_, mat1, mat2, alpha=alpha),
        *tpu_inputs,
    )
    # Alpha scales `mat1` in bf16 before `dot`, leaving no post-dot f32 mul.
    self.assertIn(
        "(tensor<256x32xbf16>, tensor<32x384xbf16>) -> tensor<256x384xf32>",
        mlir,
    )
    mul_lines = [
        line for line in mlir.splitlines() if "stablehlo.multiply" in line
    ]
    self.assertLen(mul_lines, 1)
    self.assertIn("tensor<256x32xbf16>", mul_lines[0])
    self.assertNotIn("tensor<256x384xf32>", mul_lines[0])

  @parameterized.parameters(
      torch.tpu.Precision.HIGH,
      torch.tpu.Precision.HIGHEST,
  )
  def test_non_default_precision_does_not_fold_alpha_into_mat1(self, precision):
    tpu_inputs = tuple(tensor.to("tpu") for tensor in _inputs(torch.bfloat16))
    with torch.tpu.precision(precision):
      _, mlir = _compile_and_capture_mlir(
          lambda self_, mat1, mat2: torch.addmm(self_, mat1, mat2, alpha=0.5),
          *tpu_inputs,
      )
    mul_lines = [
        line for line in mlir.splitlines() if "stablehlo.multiply" in line
    ]
    self.assertLen(mul_lines, 1)
    self.assertIn("tensor<256x384xf32>", mul_lines[0])

  def test_highest_precision_preserves_extreme_exponent_semantics(self):
    self_zero = torch.zeros(1, 1, dtype=torch.bfloat16, device="tpu")
    mat1_min = torch.tensor([[2.0**-126]], dtype=torch.bfloat16, device="tpu")
    mat2_max = torch.tensor([[2.0**126]], dtype=torch.bfloat16, device="tpu")

    self_neg_inf = torch.tensor(
        [[float("-inf")]], dtype=torch.bfloat16, device="tpu"
    )
    mat1_large = torch.tensor([[2.0**127]], dtype=torch.bfloat16, device="tpu")
    mat2_two = torch.tensor([[2.0]], dtype=torch.bfloat16, device="tpu")

    def fn(self_, mat1, mat2):
      return torch.addmm(self_, mat1, mat2, alpha=0.5)

    with torch.tpu.precision(torch.tpu.Precision.HIGHEST):
      eager_underflow = fn(self_zero, mat1_min, mat2_max).cpu()
      compiled_underflow, _ = _compile_and_capture_mlir(
          fn, self_zero, mat1_min, mat2_max
      )
      eager_overflow = fn(self_neg_inf, mat1_large, mat2_two).cpu()
      compiled_overflow, _ = _compile_and_capture_mlir(
          fn, self_neg_inf, mat1_large, mat2_two
      )

    expected = torch.tensor([[0.5]], dtype=torch.bfloat16)
    utils.assert_close(eager_underflow, expected)
    utils.assert_close(compiled_underflow.cpu(), expected)
    self.assertTrue(torch.isnan(eager_overflow).item())
    self.assertTrue(torch.isnan(compiled_overflow.cpu()).item())

  @parameterized.parameters(0.3, 2.0, -0.5, 2.0**-64, 2.0**-100, 2.0**-127)
  def test_inexact_or_tiny_alpha_scales_float32_dot_output(self, alpha):
    tpu_inputs = tuple(tensor.to("tpu") for tensor in _inputs(torch.bfloat16))
    _, mlir = _compile_and_capture_mlir(
        lambda self_, mat1, mat2: torch.addmm(self_, mat1, mat2, alpha=alpha),
        *tpu_inputs,
    )
    mul_lines = [
        line for line in mlir.splitlines() if "stablehlo.multiply" in line
    ]
    self.assertLen(mul_lines, 1)
    self.assertIn("tensor<256x384xf32>", mul_lines[0])

  @parameterized.parameters(torch.float16, torch.float32)
  def test_other_dtypes_do_not_fold_alpha_into_mat1(self, dtype):
    tpu_inputs = tuple(tensor.to("tpu") for tensor in _inputs(dtype))
    _, mlir = _compile_and_capture_mlir(
        lambda self_, mat1, mat2: torch.addmm(self_, mat1, mat2, alpha=0.5),
        *tpu_inputs,
    )
    mul_lines = [
        line for line in mlir.splitlines() if "stablehlo.multiply" in line
    ]
    self.assertLen(mul_lines, 1)
    self.assertIn("tensor<256x384xf32>", mul_lines[0])

  def test_bfloat16_float32_out_dtype_does_not_fold_alpha_into_mat1(self):
    tpu_inputs = tuple(tensor.to("tpu") for tensor in _inputs(torch.bfloat16))
    _, mlir = _compile_and_capture_mlir(
        lambda self_, mat1, mat2: torch.ops.aten.addmm.dtype(
            self_, mat1, mat2, torch.float32, alpha=0.5
        ),
        *tpu_inputs,
    )
    mul_lines = [
        line for line in mlir.splitlines() if "stablehlo.multiply" in line
    ]
    self.assertLen(mul_lines, 1)
    self.assertIn("tensor<256x384xf32>", mul_lines[0])

  def test_zero_beta_ignores_nan_and_inf_in_self(self):
    self_, mat1, mat2 = _inputs(torch.bfloat16)
    self_[0, 0] = float("nan")
    self_[0, 1] = float("inf")
    expected = (0.5 * (mat1.double() @ mat2.double())).to(torch.bfloat16)

    eager = torch.addmm(
        self_.to("tpu"), mat1.to("tpu"), mat2.to("tpu"), beta=0.0, alpha=0.5
    ).cpu()
    utils.assert_close(eager, expected)

    compiled_out, _ = _compile_and_capture_mlir(
        lambda self_, mat1, mat2: torch.addmm(
            self_, mat1, mat2, beta=0.0, alpha=0.5
        ),
        self_.to("tpu"),
        mat1.to("tpu"),
        mat2.to("tpu"),
    )
    utils.assert_close(compiled_out.cpu(), expected)

  @parameterized.product(
      alpha=(1.0, 0.5, 0.25, 0.3, 2.0),
      beta=(1.0, 0.0, 0.7),
  )
  def test_eager_and_compiled_match_float64_reference(self, alpha, beta):
    dtype = torch.bfloat16
    self_, mat1, mat2 = _inputs(dtype)

    def fn(self_, mat1, mat2):
      return torch.addmm(self_, mat1, mat2, beta=beta, alpha=alpha)

    expected = fn(self_.double(), mat1.double(), mat2.double()).to(dtype)
    tpu_args = tuple(tensor.to("tpu") for tensor in (self_, mat1, mat2))
    utils.assert_close(fn(*tpu_args).cpu(), expected)

    compiled_out, _ = _compile_and_capture_mlir(fn, *tpu_args)
    utils.assert_close(compiled_out.cpu(), expected)

  def test_compiled_gradients_match_eager(self):
    self_, mat1, mat2 = _inputs(torch.bfloat16)

    def loss(self_, mat1, mat2):
      return torch.addmm(self_, mat1, mat2, alpha=0.5).float().square().mean()

    eager_inputs = [
        tensor.to("tpu").requires_grad_() for tensor in (self_, mat1, mat2)
    ]
    loss(*eager_inputs).backward()
    compiled_inputs = [
        tensor.to("tpu").requires_grad_() for tensor in (self_, mat1, mat2)
    ]
    torch._dynamo.reset()
    torch.compile(loss, backend="tpu", fullgraph=True)(
        *compiled_inputs
    ).backward()
    for eager, compiled in zip(eager_inputs, compiled_inputs, strict=True):
      utils.assert_close(compiled.grad.cpu(), eager.grad.cpu())

  def test_large_uint64_alpha_and_beta_match_cpu(self):
    # Use non-cancelling exact dyadic entries so CPU BLAS accumulation order
    # cannot absorb `self_` into `alpha * mat1 @ mat2` before terms cancel.
    self_ = torch.tensor([[1.0, 2.0]], dtype=torch.float32)
    mat1 = torch.tensor([[0.5, -0.5]], dtype=torch.float32)
    mat2 = torch.tensor([[4.0, 0.5], [1.0, 3.0]], dtype=torch.float32)
    large_uint64 = 1 << 63

    expected_alpha = torch.addmm(self_, mat1, mat2, alpha=large_uint64)
    actual_alpha = torch.addmm(
        self_.to("tpu"), mat1.to("tpu"), mat2.to("tpu"), alpha=large_uint64
    ).cpu()
    utils.assert_close(actual_alpha, expected_alpha)

    expected_beta = torch.addmm(self_, mat1, mat2, beta=large_uint64)
    actual_beta = torch.addmm(
        self_.to("tpu"), mat1.to("tpu"), mat2.to("tpu"), beta=large_uint64
    ).cpu()
    utils.assert_close(actual_beta, expected_beta)

  def test_bounded_dynamism_elides_unit_scalars(self):
    def fn(self_, mat1, mat2):
      return torch.addmm(self_, mat1, mat2, alpha=1.0)

    torch._dynamo.reset()
    self_, mat1, mat2 = (
        tensor.to("tpu") for tensor in _inputs(torch.bfloat16, m=128)
    )
    expected = fn(self_, mat1, mat2).cpu()
    torch._dynamo.mark_dynamic(self_, 0, min=32, max=256)
    torch._dynamo.mark_dynamic(mat1, 0, min=32, max=256)
    debugs: list[debug.TpuCompileDebug] = []
    options = {"serializable": False, "debug_callback": debugs.append}
    compiled = torch.compile(
        fn, backend="tpu", fullgraph=True, dynamic=None, options=options
    )
    out = compiled(self_, mat1, mat2)
    mlir = debugs[0].stablehlo_forward_text[0]
    utils.assert_close(out.cpu(), expected)
    self.assertIn("#stablehlo.bounds", mlir)
    self.assertNotIn("stablehlo.multiply", mlir)

    self2, mat1_2, mat2_2 = (
        tensor.to("tpu") for tensor in _inputs(torch.bfloat16, m=64)
    )
    expected2 = fn(self2, mat1_2, mat2_2).cpu()
    with torch._dynamo.config.patch(error_on_recompile=True):
      out2 = compiled(self2, mat1_2, mat2_2)
    utils.assert_close(out2.cpu(), expected2)

  def test_bounded_dynamism_folds_power_of_two_alpha(self):
    def fn(self_, mat1, mat2):
      return torch.addmm(self_, mat1, mat2, alpha=0.5)

    torch._dynamo.reset()
    self_, mat1, mat2 = (
        tensor.to("tpu") for tensor in _inputs(torch.bfloat16, m=128)
    )
    expected = fn(self_, mat1, mat2).cpu()
    torch._dynamo.mark_dynamic(self_, 0, min=32, max=256)
    torch._dynamo.mark_dynamic(mat1, 0, min=32, max=256)
    debugs: list[debug.TpuCompileDebug] = []
    options = {"serializable": False, "debug_callback": debugs.append}
    compiled = torch.compile(
        fn, backend="tpu", fullgraph=True, dynamic=None, options=options
    )
    out = compiled(self_, mat1, mat2)
    mlir = debugs[0].stablehlo_forward_text[0]
    utils.assert_close(out.cpu(), expected)
    self.assertIn("#stablehlo.bounds", mlir)
    mul_lines = [
        line for line in mlir.splitlines() if "stablehlo.multiply" in line
    ]
    self.assertLen(mul_lines, 1)
    self.assertIn("bf16", mul_lines[0])
    self.assertNotIn("384xf32", mul_lines[0])

    self2, mat1_2, mat2_2 = (
        tensor.to("tpu") for tensor in _inputs(torch.bfloat16, m=64)
    )
    expected2 = fn(self2, mat1_2, mat2_2).cpu()
    with torch._dynamo.config.patch(error_on_recompile=True):
      out2 = compiled(self2, mat1_2, mat2_2)
    utils.assert_close(out2.cpu(), expected2)


if __name__ == "__main__":
  absltest.main()
