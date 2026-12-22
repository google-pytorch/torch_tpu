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

"""Rigorous TPU numerics tests for FlexGEMM FP32 accumulator promotion.

Compares compiled `flex_gemm` against both traditional unfused execution (which
rounds the GEMM output to bf16/fp16 before the epilogue) and an explicit
FP32-accumulating TPU reference, scored against CPU float64 ground truth.
"""

from collections.abc import Callable
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch._dynamo import testing as dynamo_testing
import torch.nn.functional as F
from torch_tpu._internal import testing as tt_testing
from torch_tpu._internal.utils import test_utils as utils
from tests import quantize_utils
from tests import seed_test_utils

_SKIP_NO_FLEX_GEMM = utils.skip_if_torch_lt(
    (2, 17),
    require_attr=(
        "nn.functional.flex_mm",
        "nn.functional.flex_bmm",
        "nn.functional.flex_scaled_mm",
        "nn.functional.flex_grouped_mm",
    ),
)

# Exact-representable cancellation parameters in both bf16 and fp16:
# 32 * 32 + 0.5 * 0.75 = 1024.375.
# At 1024.0, bf16 ULP is 8.0 and fp16 ULP is 1.0 (half-ULP 0.5), so 1024.375
# rounds to 1024.0 in both dtypes, whereas FP32 keeps the exact 0.375 residual.
_CANCEL_BASE = 1024.0
_CANCEL_RESIDUAL = 0.375


def _compile_tpu(fn: Callable[..., Any]) -> Callable[..., Any]:
  return torch.compile(fn, backend="tpu", fullgraph=True)


def _max_abs_err(actual: torch.Tensor, ref_f64: torch.Tensor) -> float:
  return (actual.cpu().double() - ref_f64).abs().max().item()


def _make_cancelling_pair(
    shape_a: tuple[int, ...],
    shape_b: tuple[int, ...],
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Builds exact inputs whose dot product is 1024.375 at every output entry."""
  mat_a = torch.zeros(shape_a, dtype=dtype)
  mat_b = torch.zeros(shape_b, dtype=dtype)
  mat_a[..., 0] = 32.0
  mat_a[..., 1] = 0.5
  mat_b[..., 0, :] = 32.0
  mat_b[..., 1, :] = 0.75
  return mat_a, mat_b


def _make_mxfp8_cancelling_inputs() -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
  """Builds MXFP8 (1x32) inputs whose dequantized product is 1024.375."""
  m, k, n = 128, 128, 128
  a_f32 = torch.zeros((m, k), dtype=torch.float32)
  b_raw_f32 = torch.zeros((n, k), dtype=torch.float32)
  # Block 0: (4 * 8) * (4 * 8) = 1024.0.
  a_f32[:, 0] = 4.0
  b_raw_f32[:, 0] = 4.0
  # Block 1: (0.5 * 1) * (0.75 * 1) = 0.375.
  a_f32[:, 32] = 0.5
  b_raw_f32[:, 32] = 0.75

  sa_logical = torch.ones((m, k // 32), dtype=torch.float32)
  sb_logical = torch.ones((k // 32, n), dtype=torch.float32)
  sa_logical[:, 0] = 8.0
  sb_logical[0, :] = 8.0

  a_fp8 = a_f32.to(torch.float8_e4m3fn)
  b_raw_fp8 = b_raw_f32.to(torch.float8_e4m3fn)
  sa_e8m0 = sa_logical.to(torch.float8_e8m0fnu)
  sb_e8m0 = sb_logical.to(torch.float8_e8m0fnu)
  sa_swiz = quantize_utils.swizzle_block_scale(sa_e8m0)
  sb_swiz = quantize_utils.swizzle_block_scale(sb_e8m0, transpose_rhs=True)
  return a_fp8, b_raw_fp8, sa_swiz, sb_swiz, sa_e8m0, sb_e8m0


def _make_nvfp4_cancelling_inputs() -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
  """Builds NVFP4 (1x16 + TensorWise) inputs whose product is 1024.375."""
  m, k_packed, n = 128, 64, 128
  k_logical = 2 * k_packed
  k_blocks = k_logical // 16

  a_f32 = torch.zeros((m, k_logical), dtype=torch.float32)
  b_raw_f32 = torch.zeros((n, k_logical), dtype=torch.float32)
  # Block 0: (4 * 8) * (4 * 8) = 1024.0.
  a_f32[:, 0] = 4.0
  b_raw_f32[:, 0] = 4.0
  # Block 1: (0.5 * 0.5) * (1.5 * 1.0) = 0.375.
  a_f32[:, 16] = 0.5
  b_raw_f32[:, 16] = 1.5

  a_fp4 = quantize_utils.quantize_to_float4_e2m1fn_x2(
      a_f32.reshape(2 * m, k_packed)
  )[:m]
  b_raw_fp4 = quantize_utils.quantize_to_float4_e2m1fn_x2(
      b_raw_f32.reshape(2 * n, k_packed)
  )[:n]

  sa_logical = torch.ones((m, k_blocks), dtype=torch.float32)
  sb_logical = torch.ones((k_blocks, n), dtype=torch.float32)
  sa_logical[:, 0] = 8.0
  sb_logical[0, :] = 8.0
  sa_logical[:, 1] = 0.5

  sa_swiz = quantize_utils.swizzle_block_scale(
      sa_logical.to(torch.float8_e4m3fn)
  )
  sb_swiz = quantize_utils.swizzle_block_scale(
      sb_logical.to(torch.float8_e4m3fn), transpose_rhs=True
  )
  # Non-trivial global scales whose product is 1.0.
  ga_cpu = torch.tensor([0.5], dtype=torch.float32)
  gb_cpu = torch.tensor([2.0], dtype=torch.float32)
  return a_fp4, b_raw_fp4, sa_swiz, ga_cpu, sb_swiz, gb_cpu


@_SKIP_NO_FLEX_GEMM
class FlexGemmNumericsTest(seed_test_utils.RepeatableTest):

  def setUp(self):
    super().setUp()
    if not torch.accelerator.is_available():
      self.skipTest("TPU accelerator not available in this test environment.")
    tt_testing.reset_eager_state()
    torch._dynamo.reset()
    self.device = torch.accelerator.current_accelerator()

  # ---------------------------------------------------------------------------
  # Suite 1: Catastrophic Cancellation Across All 6 Promoted Ops & Layouts
  # ---------------------------------------------------------------------------

  @parameterized.named_parameters(
      ("flex_mm_bf16", "mm", torch.bfloat16),
      ("flex_mm_fp16", "mm", torch.float16),
      ("flex_bmm_bf16", "bmm", torch.bfloat16),
      ("flex_bmm_fp16", "bmm", torch.float16),
      ("flex_grouped_mm_2dx3d_bf16", "grouped_2dx3d", torch.bfloat16),
      ("flex_grouped_mm_2dx3d_fp16", "grouped_2dx3d", torch.float16),
      ("flex_grouped_mm_2dx2d_bf16", "grouped_2dx2d", torch.bfloat16),
      ("addmm_hop_bf16", "addmm", torch.bfloat16),
      ("addmm_hop_fp16", "addmm", torch.float16),
      ("baddbmm_hop_bf16", "baddbmm", torch.bfloat16),
      ("baddbmm_hop_fp16", "baddbmm", torch.float16),
  )
  def test_cancellation_dense_and_grouped(self, op_kind, dtype):
    cancel = torch.full((16,), -_CANCEL_BASE, dtype=dtype, device=self.device)
    if op_kind == "mm":
      a_cpu, b_cpu = _make_cancelling_pair((16, 32), (32, 16), dtype)
      mat_a, mat_b = a_cpu.to(self.device), b_cpu.to(self.device)
      flex_fn = lambda x, y, c: F.flex_mm(x, y, epilogue_fn=lambda acc: acc + c)
      trad_fn = lambda x, y, c: torch.mm(x, y) + c
      ref_fn = lambda x, y, c: (
          torch.ops.aten.mm.dtype(x, y, torch.float32) + c
      ).to(dtype)
      args = (mat_a, mat_b, cancel)
      out_shape = (16, 16)
    elif op_kind == "bmm":
      a_cpu, b_cpu = _make_cancelling_pair((3, 16, 32), (3, 32, 16), dtype)
      mat_a, mat_b = a_cpu.to(self.device), b_cpu.to(self.device)
      flex_fn = lambda x, y, c: F.flex_bmm(
          x, y, epilogue_fn=lambda acc: acc + c
      )
      trad_fn = lambda x, y, c: torch.bmm(x, y) + c
      ref_fn = lambda x, y, c: (
          torch.ops.aten.bmm.dtype(x, y, torch.float32) + c
      ).to(dtype)
      args = (mat_a, mat_b, cancel)
      out_shape = (3, 16, 16)
    elif op_kind == "grouped_2dx3d":
      a_cpu, b_2d_cpu = _make_cancelling_pair((16, 32), (32, 16), dtype)
      b_cpu = b_2d_cpu.unsqueeze(0).expand(2, 32, 16).contiguous()
      offs = torch.tensor([8, 16], dtype=torch.int32, device=self.device)
      mat_a, mat_b = a_cpu.to(self.device), b_cpu.to(self.device)
      flex_fn = lambda x, y, o, c: F.flex_grouped_mm(
          x, y, offs=o, epilogue_fn=lambda acc: acc + c
      )
      trad_fn = lambda x, y, o, c: F.grouped_mm(x, y, offs=o) + c
      ref_fn = lambda x, y, o, c: (
          F.grouped_mm(x, y, offs=o, out_dtype=torch.float32) + c
      ).to(dtype)
      args = (mat_a, mat_b, offs, cancel)
      out_shape = (16, 16)
    elif op_kind == "grouped_2dx2d":
      a_cpu = torch.zeros((16, 64), dtype=dtype)
      b_cpu = torch.zeros((64, 16), dtype=dtype)
      for group_start in (0, 32):
        a_cpu[:, group_start] = 32.0
        a_cpu[:, group_start + 1] = 0.5
        b_cpu[group_start, :] = 32.0
        b_cpu[group_start + 1, :] = 0.75
      offs = torch.tensor([32, 64], dtype=torch.int32, device=self.device)
      mat_a, mat_b = a_cpu.to(self.device), b_cpu.to(self.device)
      flex_fn = lambda x, y, o, c: F.flex_grouped_mm(
          x, y, offs=o, epilogue_fn=lambda acc: acc + c
      )
      trad_fn = lambda x, y, o, c: F.grouped_mm(x, y, offs=o) + c
      ref_fn = lambda x, y, o, c: (
          F.grouped_mm(x, y, offs=o, out_dtype=torch.float32) + c
      ).to(dtype)
      args = (mat_a, mat_b, offs, cancel)
      out_shape = (2, 16, 16)
    elif op_kind in ("addmm", "baddbmm"):
      # beta * self (0.5 * 2048 = 1024) + alpha * (m1 @ m2) (1.5 * 0.25 = 0.375)
      # = 1024.375 at the addmm/baddbmm output boundary.
      is_batched = op_kind == "baddbmm"
      prefix = (3,) if is_batched else ()
      out_shape = (*prefix, 16, 16)
      inp_self = torch.full(out_shape, 2048.0, dtype=dtype, device=self.device)
      mat1 = torch.zeros((*prefix, 16, 32), dtype=dtype, device=self.device)
      mat2 = torch.zeros((*prefix, 32, 16), dtype=dtype, device=self.device)
      mat1[..., 0] = 0.5
      mat2[..., 0, :] = 0.5
      gemm_op = (
          torch.ops.aten.baddbmm.default
          if is_batched
          else torch.ops.aten.addmm.default
      )
      gemm_dtype_op = (
          torch.ops.aten.baddbmm.dtype
          if is_batched
          else torch.ops.aten.addmm.dtype
      )
      flex_fn = lambda s, x, y, c: torch._higher_order_ops.flex_gemm(
          gemm_op,
          (s, x, y),
          lambda acc: acc + c,
          gemm_kwargs={"beta": 0.5, "alpha": 1.5},
      )
      trad_fn = lambda s, x, y, c: gemm_op(s, x, y, beta=0.5, alpha=1.5) + c
      ref_fn = lambda s, x, y, c: (
          gemm_dtype_op(s, x, y, torch.float32, beta=0.5, alpha=1.5) + c
      ).to(dtype)
      args = (inp_self, mat1, mat2, cancel)
    else:
      self.fail(f"Unexpected op_kind: {op_kind}")

    flex_out = _compile_tpu(flex_fn)(*args)
    trad_out = _compile_tpu(trad_fn)(*args)
    ref_f32_tpu = _compile_tpu(ref_fn)(*args)

    expected = torch.full(out_shape, _CANCEL_RESIDUAL, dtype=dtype)
    zeros = torch.zeros(out_shape, dtype=dtype)
    utils.assert_close(flex_out.cpu(), ref_f32_tpu.cpu(), atol=0.0, rtol=0.0)
    utils.assert_close(flex_out.cpu(), expected, atol=0.0, rtol=0.0)
    utils.assert_close(trad_out.cpu(), zeros, atol=0.0, rtol=0.0)

  @parameterized.named_parameters(
      ("mxfp8_bf16", "mxfp8", torch.bfloat16),
      ("mxfp8_fp16", "mxfp8", torch.float16),
      ("nvfp4_bf16", "nvfp4", torch.bfloat16),
  )
  def test_cancellation_flex_scaled_mm(self, recipe_name, out_dtype):
    cancel = torch.full(
        (128,), -_CANCEL_BASE, dtype=out_dtype, device=self.device
    )
    if recipe_name == "mxfp8":
      a_cpu, b_raw_cpu, sa_cpu, sb_cpu, _, _ = _make_mxfp8_cancelling_inputs()
      mat_a = a_cpu.to(self.device)
      mat_b = b_raw_cpu.to(self.device).t()
      scale_a = sa_cpu.to(self.device)
      scale_b = sb_cpu.to(self.device)
      recipe = F.ScalingType.BlockWise1x32
      swizzle = F.SwizzleType.SWIZZLE_32_4_4

      def flex_fn(x, y, sa, sb, c):
        return F.flex_scaled_mm(
            x,
            y,
            sa,
            recipe,
            sb,
            recipe,
            swizzle_a=swizzle,
            swizzle_b=swizzle,
            output_dtype=out_dtype,
            epilogue_fn=lambda acc: acc + c,
        )

      def trad_fn(x, y, sa, sb, c):
        return (
            F.scaled_mm(
                x,
                y,
                sa,
                recipe,
                sb,
                recipe,
                swizzle_a=swizzle,
                swizzle_b=swizzle,
                output_dtype=out_dtype,
            )
            + c
        )

      def ref_fn(x, y, sa, sb, c):
        return (
            F.scaled_mm(
                x,
                y,
                sa,
                recipe,
                sb,
                recipe,
                swizzle_a=swizzle,
                swizzle_b=swizzle,
                output_dtype=torch.float32,
            )
            + c
        ).to(out_dtype)

      args = (mat_a, mat_b, scale_a, scale_b, cancel)
    else:
      a_cpu, b_raw_cpu, sa0_cpu, ga_cpu, sb0_cpu, gb_cpu = (
          _make_nvfp4_cancelling_inputs()
      )
      mat_a = a_cpu.to(self.device)
      mat_b = b_raw_cpu.to(self.device).t()
      sa0, ga = sa0_cpu.to(self.device), ga_cpu.to(self.device)
      sb0, gb = sb0_cpu.to(self.device), gb_cpu.to(self.device)
      recipes = [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise]
      swizzles = [F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE]

      def flex_fn(x, y, sa_blk, sa_glb, sb_blk, sb_glb, c):
        return F.flex_scaled_mm(
            x,
            y,
            [sa_blk, sa_glb],
            recipes,
            [sb_blk, sb_glb],
            recipes,
            swizzle_a=swizzles,
            swizzle_b=swizzles,
            output_dtype=out_dtype,
            epilogue_fn=lambda acc: acc + c,
        )

      def trad_fn(x, y, sa_blk, sa_glb, sb_blk, sb_glb, c):
        return (
            F.scaled_mm(
                x,
                y,
                [sa_blk, sa_glb],
                recipes,
                [sb_blk, sb_glb],
                recipes,
                swizzle_a=swizzles,
                swizzle_b=swizzles,
                output_dtype=out_dtype,
            )
            + c
        )

      def ref_fn(x, y, sa_blk, sa_glb, sb_blk, sb_glb, c):
        return (
            F.scaled_mm(
                x,
                y,
                [sa_blk, sa_glb],
                recipes,
                [sb_blk, sb_glb],
                recipes,
                swizzle_a=swizzles,
                swizzle_b=swizzles,
                output_dtype=torch.float32,
            )
            + c
        ).to(out_dtype)

      args = (mat_a, mat_b, sa0, ga, sb0, gb, cancel)

    flex_out = _compile_tpu(flex_fn)(*args)
    trad_out = _compile_tpu(trad_fn)(*args)
    ref_f32_tpu = _compile_tpu(ref_fn)(*args)

    expected = torch.full((128, 128), _CANCEL_RESIDUAL, dtype=out_dtype)
    zeros = torch.zeros((128, 128), dtype=out_dtype)
    utils.assert_close(flex_out.cpu(), ref_f32_tpu.cpu(), atol=0.0, rtol=0.0)
    utils.assert_close(flex_out.cpu(), expected, atol=0.0, rtol=0.0)
    utils.assert_close(trad_out.cpu(), zeros, atol=0.0, rtol=0.0)

  # ---------------------------------------------------------------------------
  # Suite 2: float16 Intermediate Overflow & Subnormal Underflow Rescue
  # ---------------------------------------------------------------------------

  @parameterized.named_parameters(
      ("flex_mm_rescale", "mm", "rescale"),
      ("flex_mm_subtract", "mm", "subtract"),
      ("flex_bmm_rescale", "bmm", "rescale"),
      ("flex_grouped_mm_2dx3d_rescale", "grouped_2dx3d", "rescale"),
  )
  def test_fp16_intermediate_overflow_rescue(self, op_kind, epilogue_kind):
    # 256.0 * 320.0 = 81920.0 > 65504.0 (fp16 max), overflowing unfused fp16.
    dtype = torch.float16
    if epilogue_kind == "rescale":
      epilogue = lambda acc: acc * 0.015625  # 81920 / 64 = 1280.0
      expected_val = 1280.0
    else:
      epilogue = lambda acc: (acc - 40960.0) - 40832.0  # 81920 - 81792 = 128.0
      expected_val = 128.0

    if op_kind == "mm":
      a_cpu = torch.zeros((16, 32), dtype=dtype)
      b_cpu = torch.zeros((32, 16), dtype=dtype)
      a_cpu[:, 0] = 256.0
      b_cpu[0, :] = 320.0
      mat_a, mat_b = a_cpu.to(self.device), b_cpu.to(self.device)
      flex_fn = lambda x, y: F.flex_mm(x, y, epilogue_fn=epilogue)
      trad_fn = lambda x, y: epilogue(torch.mm(x, y))
      ref_fn = lambda x, y: epilogue(
          torch.ops.aten.mm.dtype(x, y, torch.float32)
      ).to(dtype)
      args = (mat_a, mat_b)
      out_shape = (16, 16)
    elif op_kind == "bmm":
      a_cpu = torch.zeros((2, 16, 32), dtype=dtype)
      b_cpu = torch.zeros((2, 32, 16), dtype=dtype)
      a_cpu[:, :, 0] = 256.0
      b_cpu[:, 0, :] = 320.0
      mat_a, mat_b = a_cpu.to(self.device), b_cpu.to(self.device)
      flex_fn = lambda x, y: F.flex_bmm(x, y, epilogue_fn=epilogue)
      trad_fn = lambda x, y: epilogue(torch.bmm(x, y))
      ref_fn = lambda x, y: epilogue(
          torch.ops.aten.bmm.dtype(x, y, torch.float32)
      ).to(dtype)
      args = (mat_a, mat_b)
      out_shape = (2, 16, 16)
    else:
      a_cpu = torch.zeros((16, 32), dtype=dtype)
      b_cpu = torch.zeros((2, 32, 16), dtype=dtype)
      a_cpu[:, 0] = 256.0
      b_cpu[:, 0, :] = 320.0
      offs = torch.tensor([8, 16], dtype=torch.int32, device=self.device)
      mat_a, mat_b = a_cpu.to(self.device), b_cpu.to(self.device)
      flex_fn = lambda x, y, o: F.flex_grouped_mm(
          x, y, offs=o, epilogue_fn=epilogue
      )
      trad_fn = lambda x, y, o: epilogue(F.grouped_mm(x, y, offs=o))
      ref_fn = lambda x, y, o: epilogue(
          F.grouped_mm(x, y, offs=o, out_dtype=torch.float32)
      ).to(dtype)
      args = (mat_a, mat_b, offs)
      out_shape = (16, 16)

    flex_out = _compile_tpu(flex_fn)(*args)
    trad_out = _compile_tpu(trad_fn)(*args)
    ref_f32_tpu = _compile_tpu(ref_fn)(*args)

    self.assertTrue(torch.isinf(trad_out.cpu()).all().item())
    self.assertTrue(torch.isfinite(flex_out.cpu()).all().item())
    utils.assert_close(flex_out.cpu(), ref_f32_tpu.cpu(), atol=0.0, rtol=0.0)
    utils.assert_close(
        flex_out.cpu(),
        torch.full(out_shape, expected_val, dtype=dtype),
        atol=0.0,
        rtol=0.0,
    )

  @parameterized.named_parameters(
      ("flush_to_zero", False),
      ("subnormal_mantissa_loss", True),
  )
  def test_fp16_subnormal_underflow_rescue(self, add_subnormal_base):
    # 2^-13 * 2^-12 = 2^-25, below fp16 smallest subnormal (2^-24).
    # In fp16, 2^-25 flushes to 0.0 (or vanishes into 2^-21 = 16 * 2^-25).
    dtype = torch.float16
    a_cpu = torch.zeros((16, 32), dtype=dtype)
    b_cpu = torch.zeros((32, 16), dtype=dtype)
    a_cpu[:, 0] = 2.0**-13
    b_cpu[0, :] = 2.0**-12
    offset = 0.0
    if add_subnormal_base:
      a_cpu[:, 1] = 2.0**-11
      b_cpu[1, :] = 2.0**-10  # 2^-21 (fp16 subnormal)
      offset = 16.0

    # Multiply by 2^25 in two exact fp16 steps (2^15 * 2^10) then subtract base.
    epilogue = lambda acc: (acc * 32768.0) * 1024.0 - offset
    mat_a, mat_b = a_cpu.to(self.device), b_cpu.to(self.device)
    flex_out = _compile_tpu(lambda x, y: F.flex_mm(x, y, epilogue_fn=epilogue))(
        mat_a, mat_b
    )
    trad_out = _compile_tpu(lambda x, y: epilogue(torch.mm(x, y)))(mat_a, mat_b)
    ref_f32_tpu = _compile_tpu(
        lambda x, y: epilogue(torch.ops.aten.mm.dtype(x, y, torch.float32)).to(
            dtype
        )
    )(mat_a, mat_b)

    utils.assert_close(flex_out.cpu(), ref_f32_tpu.cpu(), atol=0.0, rtol=0.0)
    utils.assert_close(
        flex_out.cpu(), torch.ones((16, 16), dtype=dtype), atol=0.0, rtol=0.0
    )
    utils.assert_close(
        trad_out.cpu(), torch.zeros((16, 16), dtype=dtype), atol=0.0, rtol=0.0
    )

  # ---------------------------------------------------------------------------
  # Suite 3: Realistic LLM Epilogues & Large-K / Outlier Regimes
  # ---------------------------------------------------------------------------

  @parameterized.named_parameters(
      ("swiglu_outliers_bf16", "swiglu_outliers", torch.bfloat16),
      ("swiglu_outliers_fp16", "swiglu_outliers", torch.float16),
      ("mean_centering_bf16", "mean_centering", torch.bfloat16),
      ("shifted_exp_bf16", "shifted_exp", torch.bfloat16),
      ("multi_output_gelu_bf16", "multi_output_gelu", torch.bfloat16),
  )
  def test_realistic_llm_epilogues_beat_traditional(self, pattern, dtype):
    m, k, n = 32, 1024, 64
    scale = k**-0.5
    a_cpu = (torch.randn(m, k, dtype=torch.float32) * scale).to(dtype)
    b_cpu = (torch.randn(k, n, dtype=torch.float32) * scale).to(dtype)

    if pattern == "swiglu_outliers":
      # Outlier channel (+2048) cancelled by residual before SwiGLU.
      a_cpu[:, 0] = 64.0
      b_cpu[0, :] = 32.0
      bias_cpu = torch.full((n,), -2048.0, dtype=dtype)
      bias = bias_cpu.to(self.device)

      def epilogue(acc):
        gate, up = (acc + bias).chunk(2, dim=-1)
        return F.silu(gate) * up

      def ref_f64_fn(acc_f64):
        gate, up = (acc_f64 + bias_cpu.double()).chunk(2, dim=-1)
        return F.silu(gate) * up

      max_flex_err = 0.05 if dtype == torch.bfloat16 else 0.01
      min_ratio = 5.0
    elif pattern == "mean_centering":
      # High row offset (+1024) + O(1) variance, centered along N.
      a_cpu[:, 0] = 32.0
      b_cpu[0, :] = 32.0
      epilogue = lambda acc: acc - acc.mean(dim=-1, keepdim=True)
      ref_f64_fn = lambda acc_f64: acc_f64 - acc_f64.mean(dim=-1, keepdim=True)
      max_flex_err = 0.05
      min_ratio = 5.0
    elif pattern == "shifted_exp":
      # Large logit offset (+256) where bf16 ULP=2.0 gets exponentially
      # amplified by exp(acc - amax).
      a_cpu[:, 0] = 16.0
      b_cpu[0, :] = 16.0
      epilogue = lambda acc: torch.exp(acc - acc.amax(dim=-1, keepdim=True))
      ref_f64_fn = lambda acc_f64: torch.exp(
          acc_f64 - acc_f64.amax(dim=-1, keepdim=True)
      )
      max_flex_err = 0.05
      min_ratio = 5.0
    else:
      # Multi-output pre-activation + GELU after cancelling residual.
      a_cpu[:, 0] = 32.0
      b_cpu[0, :] = 32.0
      bias_cpu = torch.full((n,), -1024.0, dtype=dtype)
      bias = bias_cpu.to(self.device)

      def epilogue(acc):
        shifted = acc + bias
        return shifted, F.gelu(shifted)

      def ref_f64_fn(acc_f64):
        shifted = acc_f64 + bias_cpu.double()
        return shifted, F.gelu(shifted)

      max_flex_err = 0.05
      min_ratio = 10.0

    mat_a, mat_b = a_cpu.to(self.device), b_cpu.to(self.device)
    flex_out = _compile_tpu(lambda x, y: F.flex_mm(x, y, epilogue_fn=epilogue))(
        mat_a, mat_b
    )
    trad_out = _compile_tpu(lambda x, y: epilogue(torch.mm(x, y)))(mat_a, mat_b)

    def ref_f32_fn(x, y):
      out = epilogue(torch.ops.aten.mm.dtype(x, y, torch.float32))
      if isinstance(out, tuple):
        return tuple(t.to(dtype) for t in out)
      return out.to(dtype)

    ref_f32_tpu = _compile_tpu(ref_f32_fn)(mat_a, mat_b)
    ref_f64 = ref_f64_fn(torch.mm(a_cpu.double(), b_cpu.double()))

    flex_tensors = flex_out if isinstance(flex_out, tuple) else (flex_out,)
    trad_tensors = trad_out if isinstance(trad_out, tuple) else (trad_out,)
    ref_tpu_tensors = (
        ref_f32_tpu if isinstance(ref_f32_tpu, tuple) else (ref_f32_tpu,)
    )
    ref_f64_tensors = ref_f64 if isinstance(ref_f64, tuple) else (ref_f64,)

    for flex_t, trad_t, ref_tpu_t, ref_f64_t in zip(
        flex_tensors,
        trad_tensors,
        ref_tpu_tensors,
        ref_f64_tensors,
        strict=True,
    ):
      utils.assert_close(flex_t.cpu(), ref_tpu_t.cpu(), atol=0.0, rtol=0.0)
      flex_err = _max_abs_err(flex_t, ref_f64_t)
      trad_err = _max_abs_err(trad_t, ref_f64_t)
      self.assertLess(flex_err, max_flex_err)
      self.assertGreater(trad_err, flex_err * min_ratio)

  @parameterized.named_parameters(
      ("bfloat16", torch.bfloat16),
      ("float16", torch.float16),
  )
  def test_well_conditioned_randn_no_regression(self, dtype):
    m, k, n = 64, 1024, 64
    a_cpu = (torch.randn(m, k, dtype=torch.float32) * (k**-0.5)).to(dtype)
    b_cpu = (torch.randn(k, n, dtype=torch.float32) * (k**-0.5)).to(dtype)
    bias_cpu = torch.randn(n, dtype=dtype)
    mat_a, mat_b, bias = (t.to(self.device) for t in (a_cpu, b_cpu, bias_cpu))

    epilogue = lambda acc: F.silu(acc + bias)
    flex_out = _compile_tpu(lambda x, y: F.flex_mm(x, y, epilogue_fn=epilogue))(
        mat_a, mat_b
    )
    trad_out = _compile_tpu(lambda x, y: epilogue(torch.mm(x, y)))(mat_a, mat_b)
    ref_f32_tpu = _compile_tpu(
        lambda x, y: epilogue(torch.ops.aten.mm.dtype(x, y, torch.float32)).to(
            dtype
        )
    )(mat_a, mat_b)
    ref_f64 = F.silu(
        torch.mm(a_cpu.double(), b_cpu.double()) + bias_cpu.double()
    )

    utils.assert_close(flex_out.cpu(), ref_f32_tpu.cpu(), atol=0.0, rtol=0.0)
    self.assertLessEqual(
        _max_abs_err(flex_out, ref_f64),
        _max_abs_err(trad_out, ref_f64) + 1e-3,
    )

  # ---------------------------------------------------------------------------
  # Suite 4: In-Epilogue FP8 Quantization Numerics (amax / scale / qdata)
  # ---------------------------------------------------------------------------

  def test_in_epilogue_fp8_quantization_numerics(self):
    m, k, n = 32, 64, 64
    a_cpu = torch.zeros((m, k), dtype=torch.bfloat16)
    b_cpu = torch.zeros((k, n), dtype=torch.bfloat16)
    a_cpu[:, 0] = 32.0
    b_cpu[0, :] = 32.0
    # Smooth signal in [-2.0, 2.0] (below half-ULP 4.0 at 1024.0 in bf16).
    a_cpu[:, 1] = 1.0
    b_cpu[1, :] = torch.linspace(-2.0, 2.0, n, dtype=torch.bfloat16)
    cancel_cpu = torch.full((n,), -_CANCEL_BASE, dtype=torch.bfloat16)

    mat_a, mat_b, cancel = (
        t.to(self.device) for t in (a_cpu, b_cpu, cancel_cpu)
    )

    def quant_epilogue(acc):
      shifted = acc + cancel
      amax = shifted.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
      scale = amax / 448.0
      qdata = (shifted / scale).to(torch.float8_e4m3fn)
      return qdata, scale

    flex_q, flex_scale = _compile_tpu(
        lambda x, y: F.flex_mm(x, y, epilogue_fn=quant_epilogue)
    )(mat_a, mat_b)
    trad_q, trad_scale = _compile_tpu(
        lambda x, y: quant_epilogue(torch.mm(x, y))
    )(mat_a, mat_b)

    def ref_f32_fn(x, y):
      qdata, scale = quant_epilogue(
          torch.ops.aten.mm.dtype(x, y, torch.float32)
      )
      return qdata, scale.to(torch.bfloat16)

    ref_q, ref_scale = _compile_tpu(ref_f32_fn)(mat_a, mat_b)

    # .to(float8_e4m3fn) must act as a dtype barrier while scale preserves its
    # traced bf16 dtype.
    self.assertEqual(flex_q.dtype, torch.float8_e4m3fn)
    self.assertEqual(flex_scale.dtype, torch.bfloat16)
    utils.assert_close(
        flex_q.cpu().float(), ref_q.cpu().float(), atol=0.0, rtol=0.0
    )
    utils.assert_close(flex_scale.cpu(), ref_scale.cpu(), atol=0.0, rtol=0.0)

    ref_signal_f64 = (
        torch.mm(a_cpu.double(), b_cpu.double()) + cancel_cpu.double()
    )
    flex_dequant = flex_q.cpu().float() * flex_scale.cpu().float()
    trad_dequant = trad_q.cpu().float() * trad_scale.cpu().float()
    self.assertLess(_max_abs_err(flex_dequant, ref_signal_f64), 0.15)
    self.assertGreater(_max_abs_err(trad_dequant, ref_signal_f64), 1.5)

  # ---------------------------------------------------------------------------
  # Suite 5: TPU Matmul Precision Modes (DEFAULT, HIGH, HIGHEST)
  # ---------------------------------------------------------------------------

  @parameterized.named_parameters(
      ("default", torch.tpu.Precision.DEFAULT),
      ("high", torch.tpu.Precision.HIGH),
      ("highest", torch.tpu.Precision.HIGHEST),
  )
  def test_tpu_precision_modes_bf16(self, mode):
    a_cpu, b_cpu = _make_cancelling_pair((16, 32), (32, 16), torch.bfloat16)
    b_grp_cpu = b_cpu.unsqueeze(0).expand(2, 32, 16).contiguous()
    offs = torch.tensor([8, 16], dtype=torch.int32, device=self.device)
    cancel = torch.full(
        (16,), -_CANCEL_BASE, dtype=torch.bfloat16, device=self.device
    )
    mat_a, mat_b, mat_b_grp = (
        t.to(self.device) for t in (a_cpu, b_cpu, b_grp_cpu)
    )
    expected = torch.full((16, 16), _CANCEL_RESIDUAL, dtype=torch.bfloat16)

    with torch.tpu.precision(mode):
      mm_flex = _compile_tpu(
          lambda x, y, c: F.flex_mm(x, y, epilogue_fn=lambda acc: acc + c)
      )(mat_a, mat_b, cancel)
      mm_ref = _compile_tpu(
          lambda x, y, c: (torch.ops.aten.mm.dtype(x, y, torch.float32) + c).to(
              torch.bfloat16
          )
      )(mat_a, mat_b, cancel)
      grp_flex = _compile_tpu(
          lambda x, y, o, c: F.flex_grouped_mm(
              x, y, offs=o, epilogue_fn=lambda acc: acc + c
          )
      )(mat_a, mat_b_grp, offs, cancel)
      grp_ref = _compile_tpu(
          lambda x, y, o, c: (
              F.grouped_mm(x, y, offs=o, out_dtype=torch.float32) + c
          ).to(torch.bfloat16)
      )(mat_a, mat_b_grp, offs, cancel)

    utils.assert_close(mm_flex.cpu(), mm_ref.cpu(), atol=0.0, rtol=0.0)
    utils.assert_close(mm_flex.cpu(), expected, atol=0.0, rtol=0.0)
    utils.assert_close(grp_flex.cpu(), grp_ref.cpu(), atol=0.0, rtol=0.0)
    utils.assert_close(grp_flex.cpu(), expected, atol=0.0, rtol=0.0)

  @parameterized.named_parameters(
      ("flex_mm", "mm"),
      ("flex_grouped_mm_2dx3d", "grouped_2dx3d"),
  )
  def test_tpu_precision_modes_fp16(self, op_kind):
    # Use fp16 entries carrying low-order mantissa bits (2^-10) that bf16 drops.
    # Dot product is ~64.0 + O(0.125); subtracting 64.0 isolates mantissa drift.
    dtype = torch.float16
    k = 64
    a_cpu = torch.full((16, k), 1.0 + 2.0**-10, dtype=dtype)
    b_cpu = torch.full((k, 16), 1.0 + 3.0 * (2.0**-10), dtype=dtype)
    cancel_cpu = torch.full((16,), -float(k), dtype=dtype)
    ref_f64 = torch.mm(a_cpu.double(), b_cpu.double()) + cancel_cpu.double()

    mat_a = a_cpu.to(self.device)
    cancel = cancel_cpu.to(self.device)
    if op_kind == "mm":
      mat_b = b_cpu.to(self.device)
      flex_fn = lambda x, y, c: F.flex_mm(x, y, epilogue_fn=lambda acc: acc + c)
      ref_fn = lambda x, y, c: (
          torch.ops.aten.mm.dtype(x, y, torch.float32) + c
      ).to(dtype)
      args = (mat_a, mat_b, cancel)
    else:
      mat_b = b_cpu.unsqueeze(0).expand(2, k, 16).contiguous().to(self.device)
      offs = torch.tensor([8, 16], dtype=torch.int32, device=self.device)
      flex_fn = lambda x, y, o, c: F.flex_grouped_mm(
          x, y, offs=o, epilogue_fn=lambda acc: acc + c
      )
      ref_fn = lambda x, y, o, c: (
          F.grouped_mm(x, y, offs=o, out_dtype=torch.float32) + c
      ).to(dtype)
      args = (mat_a, mat_b, offs, cancel)

    errors_by_mode: dict[torch.tpu.Precision, float] = {}
    for mode in (
        torch.tpu.Precision.DEFAULT,
        torch.tpu.Precision.HIGH,
        torch.tpu.Precision.HIGHEST,
    ):
      torch._dynamo.reset()
      with torch.tpu.precision(mode):
        flex_out = _compile_tpu(flex_fn)(*args)
        ref_f32_tpu = _compile_tpu(ref_fn)(*args)
      utils.assert_close(flex_out.cpu(), ref_f32_tpu.cpu(), atol=0.0, rtol=0.0)
      errors_by_mode[mode] = _max_abs_err(flex_out, ref_f64)

    self.assertLess(errors_by_mode[torch.tpu.Precision.HIGHEST], 1e-3)
    self.assertGreater(
        errors_by_mode[torch.tpu.Precision.DEFAULT],
        errors_by_mode[torch.tpu.Precision.HIGHEST] * 10.0,
    )

  # ---------------------------------------------------------------------------
  # Suite 6: Promotion Boundaries, fast_math, and Eager-vs-Compiled Contract
  # ---------------------------------------------------------------------------

  def test_explicit_user_downcast_barrier_respected(self):
    # Note: same-dtype `acc.to(torch.bfloat16)` (copy=False) is elided by
    # PyTorch before flex_gemm captures body_graph. An explicit cross-dtype cast
    # (`acc.to(torch.float16)`) emits aten._to_copy in body_graph and must act
    # as a dtype barrier:
    #   a @ b = 32*32 + 1*1 + 0.5*0.5 = 1025.25
    #   - Unpromoted bf16 rounds 1025.25 -> 1024.0 before .to(float16).
    #   - Promoted FP32 preserves 1025.25 into .to(float16), which rounds to
    #     1025.0 (fp16 ULP at 1024 is 1.0) and stops FP32 promotion there, so
    #     (cast - 1024.0 == 1.0) and (cast - 1025.0 == 0.0, not 0.25).
    a_cpu = torch.zeros((16, 32), dtype=torch.bfloat16)
    b_cpu = torch.zeros((32, 16), dtype=torch.bfloat16)
    a_cpu[:, 0], b_cpu[0, :] = 32.0, 32.0  # 1024.0
    a_cpu[:, 1], b_cpu[1, :] = 1.0, 1.0  # 1.0
    a_cpu[:, 2], b_cpu[2, :] = 0.5, 0.5  # 0.25
    mat_a, mat_b = a_cpu.to(self.device), b_cpu.to(self.device)

    def epilogue(acc):
      cast = acc.to(torch.float16)
      return cast - 1024.0, cast - 1025.0

    flex_above, flex_below = _compile_tpu(
        lambda x, y: F.flex_mm(x, y, epilogue_fn=epilogue)
    )(mat_a, mat_b)
    trad_above, _ = _compile_tpu(lambda x, y: epilogue(torch.mm(x, y)))(
        mat_a, mat_b
    )
    ref_above, ref_below = _compile_tpu(
        lambda x, y: epilogue(torch.ops.aten.mm.dtype(x, y, torch.float32))
    )(mat_a, mat_b)

    self.assertEqual(flex_above.dtype, torch.float16)
    self.assertEqual(flex_below.dtype, torch.float16)
    utils.assert_close(flex_above.cpu(), ref_above.cpu(), atol=0.0, rtol=0.0)
    utils.assert_close(flex_below.cpu(), ref_below.cpu(), atol=0.0, rtol=0.0)
    utils.assert_close(
        flex_above.cpu(),
        torch.ones((16, 16), dtype=torch.float16),
        atol=0.0,
        rtol=0.0,
    )
    utils.assert_close(
        flex_below.cpu(),
        torch.zeros((16, 16), dtype=torch.float16),
        atol=0.0,
        rtol=0.0,
    )
    utils.assert_close(
        trad_above.cpu(),
        torch.zeros((16, 16), dtype=torch.float16),
        atol=0.0,
        rtol=0.0,
    )

  @parameterized.named_parameters(
      ("bitcast_view", "bitcast_view"),
      ("chained_mm", "chained_mm"),
  )
  def test_unpromoted_bailout_matches_traditional(self, bailout_kind):
    a_cpu = torch.randn(16, 32, dtype=torch.bfloat16)
    b_cpu = torch.randn(32, 16, dtype=torch.bfloat16)
    mat_a, mat_b = a_cpu.to(self.device), b_cpu.to(self.device)

    if bailout_kind == "bitcast_view":
      epilogue = lambda acc: (acc.view(torch.int16) & 0x7FFF).view(
          torch.bfloat16
      )
    else:
      w2 = torch.randn(16, 16, dtype=torch.bfloat16, device=self.device)
      epilogue = lambda acc: torch.mm(acc, w2)

    flex_out = _compile_tpu(lambda x, y: F.flex_mm(x, y, epilogue_fn=epilogue))(
        mat_a, mat_b
    )
    trad_out = _compile_tpu(lambda x, y: epilogue(torch.mm(x, y)))(mat_a, mat_b)
    utils.assert_close(flex_out.cpu(), trad_out.cpu(), atol=0.0, rtol=0.0)

  @parameterized.named_parameters(
      ("silu", "silu"),
      ("sigmoid", "sigmoid"),
      ("gelu", "gelu"),
  )
  def test_fast_math_exact_identities(self, activation):
    # Diagonal-like construction produces exact float32/bf16 values across
    # [-8, 8] in a @ b so activation tolerances stay tight.
    grid = torch.linspace(-8.0, 8.0, 64, dtype=torch.bfloat16)
    a_cpu = torch.zeros((64, 16), dtype=torch.bfloat16)
    b_cpu = torch.zeros((16, 16), dtype=torch.bfloat16)
    a_cpu[:, 0] = grid
    b_cpu[0, :] = 1.0
    mat_a, mat_b = a_cpu.to(self.device), b_cpu.to(self.device)

    if activation == "silu":
      epilogue = F.silu
      fast_ref_fn = lambda x: (x * 0.5) * torch.tanh(x * 0.5) + (x * 0.5)
      exact_ref_fn = F.silu
    elif activation == "sigmoid":
      epilogue = torch.sigmoid
      fast_ref_fn = lambda x: torch.tanh(x * 0.5) * 0.5 + 0.5
      exact_ref_fn = torch.sigmoid
    else:
      # TorchTPU lowers aten.gelu.default natively (absent from its decomp
      # table), so upstream's flex_gemm_body_decomposition_table leaves exact
      # erf-based GELU intact even when fast_math=True.
      epilogue = lambda acc: F.gelu(acc, approximate="none")
      fast_ref_fn = lambda x: F.gelu(x, approximate="none")
      exact_ref_fn = lambda x: F.gelu(x, approximate="none")

    fast_out = _compile_tpu(
        lambda x, y: F.flex_mm(
            x,
            y,
            epilogue_fn=epilogue,
            kernel_options={"backend": "QUACK", "fast_math": True},
        )
    )(mat_a, mat_b)
    exact_out = _compile_tpu(
        lambda x, y: F.flex_mm(
            x,
            y,
            epilogue_fn=epilogue,
            kernel_options={"backend": "QUACK", "fast_math": False},
        )
    )(mat_a, mat_b)
    fast_ref = _compile_tpu(
        lambda x, y: fast_ref_fn(
            torch.ops.aten.mm.dtype(x, y, torch.float32)
        ).to(torch.bfloat16)
    )(mat_a, mat_b)
    exact_ref = _compile_tpu(
        lambda x, y: exact_ref_fn(
            torch.ops.aten.mm.dtype(x, y, torch.float32)
        ).to(torch.bfloat16)
    )(mat_a, mat_b)

    utils.assert_close(fast_out.cpu(), fast_ref.cpu(), atol=0.0, rtol=0.0)
    utils.assert_close(exact_out.cpu(), exact_ref.cpu(), atol=0.0, rtol=0.0)

    if activation == "gelu":
      # Confirm exact GELU is preserved (differs from tanh approximation).
      tanh_ref = _compile_tpu(
          lambda x, y: F.gelu(
              torch.ops.aten.mm.dtype(x, y, torch.float32), approximate="tanh"
          ).to(torch.bfloat16)
      )(mat_a, mat_b)
      self.assertGreater(
          (fast_out.cpu().float() - tanh_ref.cpu().float()).abs().max().item(),
          1e-3,
      )

  def test_eager_vs_compiled_contract_and_fp32_passthrough(self):
    a_cpu, b_cpu = _make_cancelling_pair((16, 32), (32, 16), torch.bfloat16)
    cancel = torch.full(
        (16,), -_CANCEL_BASE, dtype=torch.bfloat16, device=self.device
    )
    mat_a, mat_b = a_cpu.to(self.device), b_cpu.to(self.device)

    fn = lambda x, y, c: F.flex_mm(x, y, epilogue_fn=lambda acc: acc + c)
    eager_out = fn(mat_a, mat_b, cancel)
    compiled_out = _compile_tpu(fn)(mat_a, mat_b, cancel)
    trad_out = _compile_tpu(lambda x, y, c: torch.mm(x, y) + c)(
        mat_a, mat_b, cancel
    )

    # Eager matches unfused dense reference (0.0); compiled preserves FP32.
    utils.assert_close(eager_out.cpu(), trad_out.cpu(), atol=0.0, rtol=0.0)
    utils.assert_close(
        compiled_out.cpu(),
        torch.full((16, 16), _CANCEL_RESIDUAL, dtype=torch.bfloat16),
        atol=0.0,
        rtol=0.0,
    )

    # float32 inputs are already FP32 and match traditional bit-for-bit.
    a_f32 = torch.randn(16, 32, dtype=torch.float32, device=self.device)
    b_f32 = torch.randn(32, 16, dtype=torch.float32, device=self.device)
    bias_f32 = torch.randn(16, dtype=torch.float32, device=self.device)
    flex_f32 = _compile_tpu(
        lambda x, y, b: F.flex_mm(x, y, epilogue_fn=lambda acc: F.silu(acc + b))
    )(a_f32, b_f32, bias_f32)
    trad_f32 = _compile_tpu(lambda x, y, b: F.silu(torch.mm(x, y) + b))(
        a_f32, b_f32, bias_f32
    )
    utils.assert_close(flex_f32.cpu(), trad_f32.cpu(), atol=0.0, rtol=0.0)

  # ---------------------------------------------------------------------------
  # Suite 7: Non-Tile-Aligned Shapes, Zero-K, Edge Values, and Bounded Dynamism
  # ---------------------------------------------------------------------------

  def test_non_tile_aligned_shape_reductions_and_cancellation(self):
    m, k, n = 17, 131, 29
    a_cpu, b_cpu = _make_cancelling_pair((m, k), (k, n), torch.bfloat16)
    cancel = torch.full(
        (n,), -_CANCEL_BASE, dtype=torch.bfloat16, device=self.device
    )
    mat_a, mat_b = a_cpu.to(self.device), b_cpu.to(self.device)

    def epilogue(acc):
      shifted = acc + cancel
      return shifted, shifted.sum(dim=-1), shifted.amax(dim=-1)

    flex_shifted, flex_sum, flex_max = _compile_tpu(
        lambda x, y: F.flex_mm(x, y, epilogue_fn=epilogue)
    )(mat_a, mat_b)
    trad_shifted, trad_sum, trad_max = _compile_tpu(
        lambda x, y: epilogue(torch.mm(x, y))
    )(mat_a, mat_b)
    ref_shifted, ref_sum, ref_max = _compile_tpu(
        lambda x, y: tuple(
            t.to(torch.bfloat16)
            for t in epilogue(torch.ops.aten.mm.dtype(x, y, torch.float32))
        )
    )(mat_a, mat_b)

    utils.assert_close(
        flex_shifted.cpu(), ref_shifted.cpu(), atol=0.0, rtol=0.0
    )
    utils.assert_close(flex_sum.cpu(), ref_sum.cpu(), atol=0.0, rtol=0.0)
    utils.assert_close(flex_max.cpu(), ref_max.cpu(), atol=0.0, rtol=0.0)
    utils.assert_close(
        flex_shifted.cpu(),
        torch.full((m, n), _CANCEL_RESIDUAL, dtype=torch.bfloat16),
        atol=0.0,
        rtol=0.0,
    )
    utils.assert_close(
        flex_sum.cpu(),
        torch.full((m,), n * _CANCEL_RESIDUAL, dtype=torch.bfloat16),
        atol=0.0,
        rtol=0.0,
    )
    utils.assert_close(
        flex_max.cpu(),
        torch.full((m,), _CANCEL_RESIDUAL, dtype=torch.bfloat16),
        atol=0.0,
        rtol=0.0,
    )
    utils.assert_close(
        trad_shifted.cpu(),
        torch.zeros((m, n), dtype=torch.bfloat16),
        atol=0.0,
        rtol=0.0,
    )
    utils.assert_close(
        trad_sum.cpu(),
        torch.zeros((m,), dtype=torch.bfloat16),
        atol=0.0,
        rtol=0.0,
    )
    utils.assert_close(
        trad_max.cpu(),
        torch.zeros((m,), dtype=torch.bfloat16),
        atol=0.0,
        rtol=0.0,
    )

  def test_zero_size_contracting_dim(self):
    mat_a = torch.empty((8, 0), dtype=torch.bfloat16, device=self.device)
    mat_b = torch.empty((0, 8), dtype=torch.bfloat16, device=self.device)
    bias_cpu = torch.arange(8, dtype=torch.bfloat16) - 3.0
    bias = bias_cpu.to(self.device)

    def epilogue(acc):
      shifted = acc + bias
      return shifted, shifted.amax(dim=-1)

    flex_shifted, flex_max = _compile_tpu(
        lambda x, y: F.flex_mm(x, y, epilogue_fn=epilogue)
    )(mat_a, mat_b)
    ref_shifted, ref_max = _compile_tpu(
        lambda x, y: tuple(
            t.to(torch.bfloat16)
            for t in epilogue(torch.ops.aten.mm.dtype(x, y, torch.float32))
        )
    )(mat_a, mat_b)

    utils.assert_close(
        flex_shifted.cpu(), ref_shifted.cpu(), atol=0.0, rtol=0.0
    )
    utils.assert_close(flex_max.cpu(), ref_max.cpu(), atol=0.0, rtol=0.0)
    utils.assert_close(
        flex_shifted.cpu(),
        bias_cpu.unsqueeze(0).expand(8, 8),
        atol=0.0,
        rtol=0.0,
    )
    utils.assert_close(
        flex_max.cpu(),
        torch.full((8,), bias_cpu.max().item(), dtype=torch.bfloat16),
        atol=0.0,
        rtol=0.0,
    )

  def test_nan_and_inf_propagation(self):
    a_cpu = torch.ones((8, 16), dtype=torch.bfloat16)
    a_cpu[0, 0] = float("nan")
    b_cpu = torch.ones((16, 8), dtype=torch.bfloat16)
    bias_cpu = torch.zeros((8,), dtype=torch.bfloat16)
    bias_cpu[1] = float("inf")
    bias_cpu[2] = float("-inf")
    mat_a, mat_b, bias = (t.to(self.device) for t in (a_cpu, b_cpu, bias_cpu))

    flex_out = _compile_tpu(
        lambda x, y, b: F.flex_mm(x, y, epilogue_fn=lambda acc: acc + b)
    )(mat_a, mat_b, bias)
    ref_f32_tpu = _compile_tpu(
        lambda x, y, b: (torch.ops.aten.mm.dtype(x, y, torch.float32) + b).to(
            torch.bfloat16
        )
    )(mat_a, mat_b, bias)

    flex_cpu = flex_out.cpu()
    ref_cpu = ref_f32_tpu.cpu()
    utils.assert_close(flex_cpu, ref_cpu, atol=0.0, rtol=0.0)
    self.assertTrue(torch.isnan(flex_cpu[0]).all().item())
    self.assertTrue(torch.isposinf(flex_cpu[1:, 1]).all().item())
    self.assertTrue(torch.isneginf(flex_cpu[1:, 2]).all().item())

  def test_bounded_dynamic_m_preserves_fp32_cancellation(self):
    def flex_fn(x, y, c):
      return F.flex_mm(x, y, epilogue_fn=lambda acc: acc + c)

    def trad_fn(x, y, c):
      return torch.mm(x, y) + c

    counter = dynamo_testing.CompileCounterWithBackend("tpu")
    compiled_flex = torch.compile(flex_fn, backend=counter, dynamic=None)
    compiled_trad = torch.compile(trad_fn, backend="tpu", dynamic=None)
    cancel = torch.full(
        (16,), -_CANCEL_BASE, dtype=torch.bfloat16, device=self.device
    )

    for m in (5, 17, 29):
      a_cpu, b_cpu = _make_cancelling_pair((m, 32), (32, 16), torch.bfloat16)
      mat_a, mat_b = a_cpu.to(self.device), b_cpu.to(self.device)
      torch._dynamo.mark_dynamic(mat_a, 0, min=4, max=32)

      flex_out = compiled_flex(mat_a, mat_b, cancel)
      trad_out = compiled_trad(mat_a, mat_b, cancel)
      utils.assert_close(
          flex_out.cpu(),
          torch.full((m, 16), _CANCEL_RESIDUAL, dtype=torch.bfloat16),
          atol=0.0,
          rtol=0.0,
      )
      utils.assert_close(
          trad_out.cpu(),
          torch.zeros((m, 16), dtype=torch.bfloat16),
          atol=0.0,
          rtol=0.0,
      )
    self.assertEqual(counter.frame_count, 1)


if __name__ == "__main__":
  absltest.main()
