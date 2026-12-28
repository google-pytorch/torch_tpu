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

"""TPU numerics tests for FlexGEMM FP32 accumulator promotion.

Every test verifies that compiled `flex_gemm` matches an explicit
FP32-accumulating TPU reference and strictly outperforms traditional unfused
execution (which rounds the GEMM output to bf16/fp16 before the epilogue) when
scored against CPU float64 ground truth.
"""

from collections.abc import Callable
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
import torch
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


def _mae(actual: torch.Tensor, ref_f64: torch.Tensor) -> float:
  return (actual.cpu().double() - ref_f64).abs().mean().item()


def _rmse(actual: torch.Tensor, ref_f64: torch.Tensor) -> float:
  return (actual.cpu().double() - ref_f64).square().mean().sqrt().item()


def _make_cancelling_pair(
    shape_a: tuple[int, ...],
    shape_b: tuple[int, ...],
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Builds exact inputs whose dot product is 1024.375 at every output entry."""
  mat_a = torch.zeros(shape_a, dtype=dtype)
  mat_b = torch.zeros(shape_b, dtype=dtype)
  mat_a[..., 0], mat_a[..., 1] = 32.0, 0.5
  mat_b[..., 0, :], mat_b[..., 1, :] = 32.0, 0.75
  return mat_a, mat_b


def _make_mxfp8_cancelling_inputs() -> (
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
):
  """Builds MXFP8 (1x32) inputs whose dequantized product is 1024.375."""
  m, k, n = 128, 128, 128
  a_f32 = torch.zeros((m, k), dtype=torch.float32)
  b_raw_f32 = torch.zeros((n, k), dtype=torch.float32)
  a_f32[:, 0], b_raw_f32[:, 0] = 4.0, 4.0  # (4*8)*(4*8) = 1024.0
  a_f32[:, 32], b_raw_f32[:, 32] = 0.5, 0.75  # (0.5*1)*(0.75*1) = 0.375
  sa_log = torch.ones((m, k // 32), dtype=torch.float32)
  sb_log = torch.ones((k // 32, n), dtype=torch.float32)
  sa_log[:, 0], sb_log[0, :] = 8.0, 8.0
  sa_swiz = quantize_utils.swizzle_block_scale(sa_log.to(torch.float8_e8m0fnu))
  sb_swiz = quantize_utils.swizzle_block_scale(
      sb_log.to(torch.float8_e8m0fnu), transpose_rhs=True
  )
  return (
      a_f32.to(torch.float8_e4m3fn),
      b_raw_f32.to(torch.float8_e4m3fn),
      sa_swiz,
      sb_swiz,
  )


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
  a_f32 = torch.zeros((m, k_logical), dtype=torch.float32)
  b_raw_f32 = torch.zeros((n, k_logical), dtype=torch.float32)
  a_f32[:, 0], b_raw_f32[:, 0] = 4.0, 4.0  # (4*8)*(4*8) = 1024.0
  a_f32[:, 16], b_raw_f32[:, 16] = 0.5, 1.5  # (0.5*0.5)*(1.5*1) = 0.375
  a_fp4 = quantize_utils.quantize_to_float4_e2m1fn_x2(
      a_f32.reshape(2 * m, k_packed)
  )[:m]
  b_raw_fp4 = quantize_utils.quantize_to_float4_e2m1fn_x2(
      b_raw_f32.reshape(2 * n, k_packed)
  )[:n]
  sa_log = torch.ones((m, k_logical // 16), dtype=torch.float32)
  sb_log = torch.ones((k_logical // 16, n), dtype=torch.float32)
  sa_log[:, 0], sb_log[0, :], sa_log[:, 1] = 8.0, 8.0, 0.5
  sa_swiz = quantize_utils.swizzle_block_scale(sa_log.to(torch.float8_e4m3fn))
  sb_swiz = quantize_utils.swizzle_block_scale(
      sb_log.to(torch.float8_e4m3fn), transpose_rhs=True
  )
  return (
      a_fp4,
      b_raw_fp4,
      sa_swiz,
      torch.tensor([0.5], dtype=torch.float32),
      sb_swiz,
      torch.tensor([2.0], dtype=torch.float32),
  )


def _make_mxfp8_random_inputs(
    m: int, k: int, n: int
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
  """Builds random MXFP8 (1x32) inputs and exact CPU float64 GEMM output."""
  a_fp8 = (torch.randn(m, k, dtype=torch.float32) * (k**-0.25)).to(
      torch.float8_e4m3fn
  )
  b_raw_fp8 = (torch.randn(n, k, dtype=torch.float32) * (k**-0.25)).to(
      torch.float8_e4m3fn
  )
  sa_log = (2.0 ** torch.randint(-1, 2, (m, k // 32), dtype=torch.float32)).to(
      torch.float8_e8m0fnu
  )
  sb_log = (2.0 ** torch.randint(-1, 2, (k // 32, n), dtype=torch.float32)).to(
      torch.float8_e8m0fnu
  )
  sa_swiz = quantize_utils.swizzle_block_scale(sa_log)
  sb_swiz = quantize_utils.swizzle_block_scale(sb_log, transpose_rhs=True)
  sa_exp = sa_log.double().repeat_interleave(32, dim=1)
  sb_exp = sb_log.double().repeat_interleave(32, dim=0)
  ref_acc_f64 = torch.mm(
      a_fp8.double() * sa_exp, b_raw_fp8.double().t() * sb_exp
  )
  return a_fp8, b_raw_fp8, sa_swiz, sb_swiz, ref_acc_f64


@_SKIP_NO_FLEX_GEMM
class FlexGemmNumericsTest(seed_test_utils.RepeatableTest):

  def setUp(self):
    super().setUp()
    if not torch.accelerator.is_available():
      self.skipTest("TPU accelerator not available in this test environment.")
    tt_testing.reset_eager_state()
    torch._dynamo.reset()
    self.device = torch.accelerator.current_accelerator()

  def _assert_beats_traditional(
      self,
      flex_out: torch.Tensor,
      trad_out: torch.Tensor,
      ref_f32_tpu: torch.Tensor,
      ref_f64: torch.Tensor,
      *,
      min_mae_ratio: float,
      min_rmse_ratio: float = 1.0,
  ) -> None:
    self.assertEqual(flex_out.dtype, ref_f32_tpu.dtype)
    utils.assert_close(flex_out.cpu(), ref_f32_tpu.cpu(), atol=0.0, rtol=0.0)
    flex_mae = _mae(flex_out, ref_f64)
    trad_mae = _mae(trad_out, ref_f64)
    flex_rmse = _rmse(flex_out, ref_f64)
    trad_rmse = _rmse(trad_out, ref_f64)
    self.assertLess(
        flex_mae * min_mae_ratio,
        trad_mae,
        msg=(
            f"Expected flex MAE ({flex_mae:.6g}) to beat traditional MAE"
            f" ({trad_mae:.6g}) by >{min_mae_ratio}x"
        ),
    )
    self.assertLess(
        flex_rmse * min_rmse_ratio,
        trad_rmse,
        msg=(
            f"Expected flex RMSE ({flex_rmse:.6g}) to beat traditional RMSE"
            f" ({trad_rmse:.6g}) by >{min_rmse_ratio}x"
        ),
    )

  # ---------------------------------------------------------------------------
  # Suite 1: Catastrophic Cancellation Across All 6 Promoted Ops
  # ---------------------------------------------------------------------------

  @parameterized.named_parameters(
      ("flex_mm_bf16_non_tile", "mm", torch.bfloat16),
      ("flex_mm_fp16", "mm", torch.float16),
      ("flex_bmm_bf16", "bmm", torch.bfloat16),
      ("flex_grouped_mm_2dx3d_bf16", "grouped_2dx3d", torch.bfloat16),
      ("flex_grouped_mm_2dx2d_bf16", "grouped_2dx2d", torch.bfloat16),
      ("addmm_hop_bf16", "addmm", torch.bfloat16),
      ("baddbmm_hop_bf16", "baddbmm", torch.bfloat16),
  )
  def test_cancellation_dense_and_grouped(self, op_kind, dtype):
    if op_kind == "mm":
      # Use non-tile-aligned dims for bf16 to also guard MXU tile padding.
      m, k, n = (17, 131, 29) if dtype == torch.bfloat16 else (16, 32, 16)
      a_cpu, b_cpu = _make_cancelling_pair((m, k), (k, n), dtype)
      args = (
          a_cpu.to(self.device),
          b_cpu.to(self.device),
          torch.full((n,), -_CANCEL_BASE, dtype=dtype, device=self.device),
      )

      def flex_fn(x, y, c):
        return F.flex_mm(x, y, epilogue_fn=lambda acc: acc + c)

      def trad_fn(x, y, c):
        return torch.mm(x, y) + c

      def ref_fn(x, y, c):
        return (torch.ops.aten.mm.dtype(x, y, torch.float32) + c).to(dtype)

      out_shape = (m, n)
    elif op_kind == "bmm":
      a_cpu, b_cpu = _make_cancelling_pair((3, 16, 32), (3, 32, 16), dtype)
      args = (
          a_cpu.to(self.device),
          b_cpu.to(self.device),
          torch.full((16,), -_CANCEL_BASE, dtype=dtype, device=self.device),
      )

      def flex_fn(x, y, c):
        return F.flex_bmm(x, y, epilogue_fn=lambda acc: acc + c)

      def trad_fn(x, y, c):
        return torch.bmm(x, y) + c

      def ref_fn(x, y, c):
        return (torch.ops.aten.bmm.dtype(x, y, torch.float32) + c).to(dtype)

      out_shape = (3, 16, 16)
    elif op_kind in ("grouped_2dx3d", "grouped_2dx2d"):
      if op_kind == "grouped_2dx3d":
        a_cpu, b_2d = _make_cancelling_pair((16, 32), (32, 16), dtype)
        b_cpu = b_2d.unsqueeze(0).expand(2, 32, 16).contiguous()
        offs_list, out_shape = [8, 16], (16, 16)
      else:
        a_cpu = torch.zeros((16, 64), dtype=dtype)
        b_cpu = torch.zeros((64, 16), dtype=dtype)
        for start in (0, 32):
          a_cpu[:, start], a_cpu[:, start + 1] = 32.0, 0.5
          b_cpu[start, :], b_cpu[start + 1, :] = 32.0, 0.75
        offs_list, out_shape = [32, 64], (2, 16, 16)
      args = (
          a_cpu.to(self.device),
          b_cpu.to(self.device),
          torch.tensor(offs_list, dtype=torch.int32, device=self.device),
          torch.full((16,), -_CANCEL_BASE, dtype=dtype, device=self.device),
      )

      def flex_fn(x, y, offs, c):
        return F.flex_grouped_mm(
            x, y, offs=offs, epilogue_fn=lambda acc: acc + c
        )

      def trad_fn(x, y, offs, c):
        return F.grouped_mm(x, y, offs=offs) + c

      def ref_fn(x, y, offs, c):
        return (F.grouped_mm(x, y, offs=offs, out_dtype=torch.float32) + c).to(
            dtype
        )

    else:
      # 0.5 * 2048 + 1.5 * (0.5 * 0.5) = 1024.375 at addmm/baddbmm boundary.
      is_batched = op_kind == "baddbmm"
      prefix = (3,) if is_batched else ()
      out_shape = (*prefix, 16, 16)
      m1 = torch.zeros((*prefix, 16, 32), dtype=dtype, device=self.device)
      m2 = torch.zeros((*prefix, 32, 16), dtype=dtype, device=self.device)
      m1[..., 0], m2[..., 0, :] = 0.5, 0.5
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
      args = (
          torch.full(out_shape, 2048.0, dtype=dtype, device=self.device),
          m1,
          m2,
          torch.full((16,), -_CANCEL_BASE, dtype=dtype, device=self.device),
      )

      def flex_fn(s, x, y, c):
        return torch._higher_order_ops.flex_gemm(
            gemm_op,
            (s, x, y),
            lambda acc: acc + c,
            gemm_kwargs={"beta": 0.5, "alpha": 1.5},
        )

      def trad_fn(s, x, y, c):
        return gemm_op(s, x, y, beta=0.5, alpha=1.5) + c

      def ref_fn(s, x, y, c):
        return (
            gemm_dtype_op(s, x, y, torch.float32, beta=0.5, alpha=1.5) + c
        ).to(dtype)

    flex_out = _compile_tpu(flex_fn)(*args)
    trad_out = _compile_tpu(trad_fn)(*args)
    ref_f32_tpu = _compile_tpu(ref_fn)(*args)

    utils.assert_close(flex_out.cpu(), ref_f32_tpu.cpu(), atol=0.0, rtol=0.0)
    utils.assert_close(
        flex_out.cpu(),
        torch.full(out_shape, _CANCEL_RESIDUAL, dtype=dtype),
        atol=0.0,
        rtol=0.0,
    )
    utils.assert_close(
        trad_out.cpu(), torch.zeros(out_shape, dtype=dtype), atol=0.0, rtol=0.0
    )
    if op_kind == "mm" and dtype == torch.bfloat16:
      # Eager flex_mm bypasses SplitCompiler and matches traditional bf16.
      utils.assert_close(
          flex_fn(*args).cpu(), trad_out.cpu(), atol=0.0, rtol=0.0
      )

  @parameterized.named_parameters(
      ("mxfp8_bf16", "mxfp8"),
      ("nvfp4_bf16", "nvfp4"),
  )
  def test_cancellation_flex_scaled_mm(self, recipe_name):
    out_dtype = torch.bfloat16
    cancel = torch.full(
        (128,), -_CANCEL_BASE, dtype=out_dtype, device=self.device
    )
    if recipe_name == "mxfp8":
      a_cpu, b_raw_cpu, sa_cpu, sb_cpu = _make_mxfp8_cancelling_inputs()
      a, b = a_cpu.to(self.device), b_raw_cpu.to(self.device).t()
      args = (a, b, sa_cpu.to(self.device), sb_cpu.to(self.device), cancel)

      def unpack(x, y, sa, sb, c):
        return (
            x,
            y,
            sa,
            F.ScalingType.BlockWise1x32,
            sb,
            F.ScalingType.BlockWise1x32,
            F.SwizzleType.SWIZZLE_32_4_4,
            c,
        )

    else:
      a_cpu, b_raw_cpu, sa0, ga, sb0, gb = _make_nvfp4_cancelling_inputs()
      a, b = a_cpu.to(self.device), b_raw_cpu.to(self.device).t()
      args = (
          a,
          b,
          sa0.to(self.device),
          ga.to(self.device),
          sb0.to(self.device),
          gb.to(self.device),
          cancel,
      )
      recipes = [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise]
      swizzles = [F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE]

      def unpack(x, y, sa_b, sa_g, sb_b, sb_g, c):
        return (
            x,
            y,
            [sa_b, sa_g],
            recipes,
            [sb_b, sb_g],
            recipes,
            swizzles,
            c,
        )

    def flex_fn(*fn_args):
      x, y, sa, ra, sb, rb, sw, c = unpack(*fn_args)
      return F.flex_scaled_mm(
          x,
          y,
          sa,
          ra,
          sb,
          rb,
          swizzle_a=sw,
          swizzle_b=sw,
          output_dtype=out_dtype,
          epilogue_fn=lambda acc: acc + c,
      )

    def scaled_fn(gemm_dtype, *fn_args):
      x, y, sa, ra, sb, rb, sw, c = unpack(*fn_args)
      out = (
          F.scaled_mm(
              x,
              y,
              sa,
              ra,
              sb,
              rb,
              swizzle_a=sw,
              swizzle_b=sw,
              output_dtype=gemm_dtype,
          )
          + c
      )
      return out.to(out_dtype)

    flex_out = _compile_tpu(flex_fn)(*args)
    trad_out = _compile_tpu(lambda *a: scaled_fn(out_dtype, *a))(*args)
    ref_out = _compile_tpu(lambda *a: scaled_fn(torch.float32, *a))(*args)

    utils.assert_close(flex_out.cpu(), ref_out.cpu(), atol=0.0, rtol=0.0)
    utils.assert_close(
        flex_out.cpu(),
        torch.full((128, 128), _CANCEL_RESIDUAL, dtype=out_dtype),
        atol=0.0,
        rtol=0.0,
    )
    utils.assert_close(
        trad_out.cpu(),
        torch.zeros((128, 128), dtype=out_dtype),
        atol=0.0,
        rtol=0.0,
    )

  # ---------------------------------------------------------------------------
  # Suite 2: float16 Intermediate Overflow & Subnormal Underflow Rescue
  # ---------------------------------------------------------------------------

  @parameterized.named_parameters(
      ("overflow", 256.0, 320.0, lambda acc: acc * 0.015625, 1280.0, True),
      (
          "underflow",
          2.0**-13,
          2.0**-12,
          lambda acc: (acc * 32768.0) * 1024.0,
          1.0,
          False,
      ),
  )
  def test_fp16_overflow_and_underflow_rescue(
      self, a_val, b_val, epilogue, expected_val, expect_trad_inf
  ):
    dtype = torch.float16
    a_cpu = torch.zeros((16, 32), dtype=dtype)
    b_cpu = torch.zeros((32, 16), dtype=dtype)
    a_cpu[:, 0], b_cpu[0, :] = a_val, b_val
    mat_a, mat_b = a_cpu.to(self.device), b_cpu.to(self.device)

    flex_out = _compile_tpu(lambda x, y: F.flex_mm(x, y, epilogue_fn=epilogue))(
        mat_a, mat_b
    )
    trad_out = _compile_tpu(lambda x, y: epilogue(torch.mm(x, y)))(mat_a, mat_b)
    ref_out = _compile_tpu(
        lambda x, y: epilogue(torch.ops.aten.mm.dtype(x, y, torch.float32)).to(
            dtype
        )
    )(mat_a, mat_b)

    utils.assert_close(flex_out.cpu(), ref_out.cpu(), atol=0.0, rtol=0.0)
    utils.assert_close(
        flex_out.cpu(),
        torch.full((16, 16), expected_val, dtype=dtype),
        atol=0.0,
        rtol=0.0,
    )
    if expect_trad_inf:
      self.assertTrue(torch.isinf(trad_out.cpu()).all().item())
    else:
      utils.assert_close(
          trad_out.cpu(), torch.zeros((16, 16), dtype=dtype), atol=0.0, rtol=0.0
      )

  # ---------------------------------------------------------------------------
  # Suite 3: Uncontrived Realistic LLM Epilogues on Pure Gaussian Inputs
  # ---------------------------------------------------------------------------

  @parameterized.named_parameters(
      ("bf16", torch.bfloat16),
      ("fp16", torch.float16),
  )
  def test_randn_bias_silu_beats_traditional(self, dtype):
    m, k, n = 64, 512, 64
    a_cpu = (torch.randn(m, k, dtype=torch.float32) * (k**-0.5)).to(dtype)
    b_cpu = (torch.randn(k, n, dtype=torch.float32) * (k**-0.5)).to(dtype)
    bias_cpu = (torch.randn(n, dtype=torch.float32) * 0.5).to(dtype)
    mat_a, mat_b, bias = (t.to(self.device) for t in (a_cpu, b_cpu, bias_cpu))

    def epilogue(acc):
      return F.silu(acc + bias)

    flex_out = _compile_tpu(lambda x, y: F.flex_mm(x, y, epilogue_fn=epilogue))(
        mat_a, mat_b
    )
    trad_out = _compile_tpu(lambda x, y: epilogue(torch.mm(x, y)))(mat_a, mat_b)
    ref_out = _compile_tpu(
        lambda x, y: epilogue(torch.ops.aten.mm.dtype(x, y, torch.float32)).to(
            dtype
        )
    )(mat_a, mat_b)
    ref_f64 = F.silu(
        torch.mm(a_cpu.double(), b_cpu.double()) + bias_cpu.double()
    )
    self._assert_beats_traditional(
        flex_out, trad_out, ref_out, ref_f64, min_mae_ratio=1.15
    )

  def test_randn_swiglu_float_epilogue_and_saved_preact(self):
    m, k, n = 64, 512, 128
    a_cpu = (torch.randn(m, k, dtype=torch.float32) * (k**-0.5)).to(
        torch.bfloat16
    )
    b_cpu = (torch.randn(k, n, dtype=torch.float32) * (k**-0.5)).to(
        torch.bfloat16
    )
    mat_a, mat_b = a_cpu.to(self.device), b_cpu.to(self.device)

    def epilogue(acc):
      gate, up = acc.float().chunk(2, dim=-1)
      return (F.silu(gate) * up).to(torch.bfloat16), acc

    flex_glu, flex_pre = _compile_tpu(
        lambda x, y: F.flex_mm(x, y, epilogue_fn=epilogue)
    )(mat_a, mat_b)
    trad_glu, trad_pre = _compile_tpu(lambda x, y: epilogue(torch.mm(x, y)))(
        mat_a, mat_b
    )
    ref_glu, ref_pre = _compile_tpu(
        lambda x, y: (lambda g, p: (g, p.to(torch.bfloat16)))(
            *epilogue(torch.ops.aten.mm.dtype(x, y, torch.float32))
        )
    )(mat_a, mat_b)

    ref_acc_f64 = torch.mm(a_cpu.double(), b_cpu.double())
    ref_gate, ref_up = ref_acc_f64.chunk(2, dim=-1)
    ref_glu_f64 = F.silu(ref_gate) * ref_up

    self._assert_beats_traditional(
        flex_glu, trad_glu, ref_glu, ref_glu_f64, min_mae_ratio=1.25
    )
    utils.assert_close(flex_pre.cpu(), ref_pre.cpu(), atol=0.0, rtol=0.0)
    utils.assert_close(flex_pre.cpu(), trad_pre.cpu(), atol=0.0, rtol=0.0)

  def test_randn_coda_rmsnorm_mixed_dtype_multi_output(self):
    m, k, n = 64, 512, 64
    a_cpu = (torch.randn(m, k, dtype=torch.float32) * (k**-0.5)).to(
        torch.bfloat16
    )
    b_cpu = (torch.randn(k, n, dtype=torch.float32) * (k**-0.5)).to(
        torch.bfloat16
    )
    mat_a, mat_b = a_cpu.to(self.device), b_cpu.to(self.device)

    def epilogue(acc):
      acc_f32 = acc.float()
      mean_sq = (acc_f32 * acc_f32).mean(dim=-1, keepdim=True)
      normed = (acc_f32 * torch.rsqrt(mean_sq + 1e-6)).to(torch.bfloat16)
      return normed, mean_sq

    flex_norm, flex_msq = _compile_tpu(
        lambda x, y: F.flex_mm(x, y, epilogue_fn=epilogue)
    )(mat_a, mat_b)
    trad_norm, trad_msq = _compile_tpu(lambda x, y: epilogue(torch.mm(x, y)))(
        mat_a, mat_b
    )
    ref_norm, ref_msq = _compile_tpu(
        lambda x, y: epilogue(torch.ops.aten.mm.dtype(x, y, torch.float32))
    )(mat_a, mat_b)

    ref_acc_f64 = torch.mm(a_cpu.double(), b_cpu.double())
    ref_msq_f64 = (ref_acc_f64 * ref_acc_f64).mean(dim=-1, keepdim=True)
    ref_norm_f64 = ref_acc_f64 * torch.rsqrt(ref_msq_f64 + 1e-6)

    self._assert_beats_traditional(
        flex_norm, trad_norm, ref_norm, ref_norm_f64, min_mae_ratio=1.25
    )
    self._assert_beats_traditional(
        flex_msq, trad_msq, ref_msq, ref_msq_f64, min_mae_ratio=100.0
    )

  def test_randn_moe_grouped_mm_interleaved_swiglu(self):
    total_m, k, n, num_experts = 64, 512, 128, 4
    a_cpu = (torch.randn(total_m, k, dtype=torch.float32) * (k**-0.5)).to(
        torch.bfloat16
    )
    b_cpu = (
        torch.randn(num_experts, k, n, dtype=torch.float32) * (k**-0.5)
    ).to(torch.bfloat16)
    offs_cpu = torch.tensor([12, 28, 48, 64], dtype=torch.int32)
    mat_a, mat_b, offs = (t.to(self.device) for t in (a_cpu, b_cpu, offs_cpu))

    def epilogue(acc):
      pair = acc.float().view(-1, n // 2, 2)
      return (F.silu(pair[..., 0]) * pair[..., 1]).to(torch.bfloat16)

    flex_out = _compile_tpu(
        lambda x, y, o: F.flex_grouped_mm(x, y, offs=o, epilogue_fn=epilogue)
    )(mat_a, mat_b, offs)
    trad_out = _compile_tpu(
        lambda x, y, o: epilogue(F.grouped_mm(x, y, offs=o))
    )(mat_a, mat_b, offs)
    ref_out = _compile_tpu(
        lambda x, y, o: epilogue(
            F.grouped_mm(x, y, offs=o, out_dtype=torch.float32)
        )
    )(mat_a, mat_b, offs)

    starts = [0, 12, 28, 48]
    ends = [12, 28, 48, 64]
    ref_acc_f64 = torch.cat([
        torch.mm(a_cpu[s:e].double(), b_cpu[i].double())
        for i, (s, e) in enumerate(zip(starts, ends, strict=True))
    ])
    ref_pair = ref_acc_f64.view(-1, n // 2, 2)
    ref_f64 = F.silu(ref_pair[..., 0]) * ref_pair[..., 1]

    self._assert_beats_traditional(
        flex_out, trad_out, ref_out, ref_f64, min_mae_ratio=1.25
    )

  def test_randn_scaled_mm_mxfp8_swiglu(self):
    a_fp8, b_raw_fp8, sa_swiz, sb_swiz, ref_acc_f64 = _make_mxfp8_random_inputs(
        128, 128, 128
    )
    a = a_fp8.to(self.device)
    b = b_raw_fp8.to(self.device).t()
    sa, sb = sa_swiz.to(self.device), sb_swiz.to(self.device)
    recipe = F.ScalingType.BlockWise1x32
    swizzle = F.SwizzleType.SWIZZLE_32_4_4

    def epilogue(acc):
      gate, up = acc.float().chunk(2, dim=-1)
      return (F.silu(gate) * up).to(torch.bfloat16)

    flex_out = _compile_tpu(
        lambda x, y, s_a, s_b: F.flex_scaled_mm(
            x,
            y,
            s_a,
            recipe,
            s_b,
            recipe,
            swizzle_a=swizzle,
            swizzle_b=swizzle,
            output_dtype=torch.bfloat16,
            epilogue_fn=epilogue,
        )
    )(a, b, sa, sb)
    trad_out = _compile_tpu(
        lambda x, y, s_a, s_b: epilogue(
            F.scaled_mm(
                x,
                y,
                s_a,
                recipe,
                s_b,
                recipe,
                swizzle_a=swizzle,
                swizzle_b=swizzle,
                output_dtype=torch.bfloat16,
            )
        )
    )(a, b, sa, sb)
    ref_out = _compile_tpu(
        lambda x, y, s_a, s_b: epilogue(
            F.scaled_mm(
                x,
                y,
                s_a,
                recipe,
                s_b,
                recipe,
                swizzle_a=swizzle,
                swizzle_b=swizzle,
                output_dtype=torch.float32,
            )
        )
    )(a, b, sa, sb)

    ref_gate, ref_up = ref_acc_f64.chunk(2, dim=-1)
    ref_f64 = F.silu(ref_gate) * ref_up
    self._assert_beats_traditional(
        flex_out, trad_out, ref_out, ref_f64, min_mae_ratio=1.25
    )

  def test_randn_bmm_scaled_softmax(self):
    batch, m, k, n = 4, 32, 256, 64
    a_cpu = torch.randn(batch, m, k, dtype=torch.bfloat16)
    b_cpu = torch.randn(batch, k, n, dtype=torch.bfloat16)
    mat_a, mat_b = a_cpu.to(self.device), b_cpu.to(self.device)
    inv_temp = 2.0 * (k**-0.5)

    def epilogue(acc):
      return F.softmax(acc.float() * inv_temp, dim=-1).to(torch.bfloat16)

    flex_out = _compile_tpu(
        lambda x, y: F.flex_bmm(x, y, epilogue_fn=epilogue)
    )(mat_a, mat_b)
    trad_out = _compile_tpu(lambda x, y: epilogue(torch.bmm(x, y)))(
        mat_a, mat_b
    )
    ref_out = _compile_tpu(
        lambda x, y: epilogue(torch.ops.aten.bmm.dtype(x, y, torch.float32))
    )(mat_a, mat_b)
    ref_f64 = F.softmax(
        torch.bmm(a_cpu.double(), b_cpu.double()) * inv_temp, dim=-1
    )
    self._assert_beats_traditional(
        flex_out, trad_out, ref_out, ref_f64, min_mae_ratio=1.25
    )

  def test_randn_blockwise_fp8_quantization_epilogue(self):
    m, k, n, block = 64, 512, 128, 32
    a_cpu = (torch.randn(m, k, dtype=torch.float32) * (k**-0.5)).to(
        torch.bfloat16
    )
    b_cpu = (torch.randn(k, n, dtype=torch.float32) * (k**-0.5)).to(
        torch.bfloat16
    )
    mat_a, mat_b = a_cpu.to(self.device), b_cpu.to(self.device)

    def quant_epilogue(acc):
      blocks = acc.float().view(m, n // block, block)
      scale = blocks.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 448.0
      qdata = (blocks / scale).to(torch.float8_e4m3fn).view(m, n)
      return qdata, scale.squeeze(-1)

    flex_q, flex_scale = _compile_tpu(
        lambda x, y: F.flex_mm(x, y, epilogue_fn=quant_epilogue)
    )(mat_a, mat_b)
    trad_q, trad_scale = _compile_tpu(
        lambda x, y: quant_epilogue(torch.mm(x, y))
    )(mat_a, mat_b)
    ref_q, ref_scale = _compile_tpu(
        lambda x, y: quant_epilogue(
            torch.ops.aten.mm.dtype(x, y, torch.float32)
        )
    )(mat_a, mat_b)

    ref_acc_f64 = torch.mm(a_cpu.double(), b_cpu.double())
    ref_blocks_f64 = ref_acc_f64.view(m, n // block, block)
    ref_scale_f64 = ref_blocks_f64.abs().amax(dim=-1).clamp(min=1e-12) / 448.0

    self.assertEqual(flex_q.dtype, torch.float8_e4m3fn)
    self.assertEqual(flex_scale.dtype, torch.float32)
    utils.assert_close(
        flex_q.cpu().float(), ref_q.cpu().float(), atol=0.0, rtol=0.0
    )
    self._assert_beats_traditional(
        flex_scale, trad_scale, ref_scale, ref_scale_f64, min_mae_ratio=100.0
    )
    # Dequantized FP8 product stays competitive with or better than unfused.
    flex_deq = (
        flex_q.cpu().double()
        * flex_scale.cpu().double().repeat_interleave(block, dim=-1)
    )
    trad_deq = (
        trad_q.cpu().double()
        * trad_scale.cpu().double().repeat_interleave(block, dim=-1)
    )
    self.assertLessEqual(
        _mae(flex_deq, ref_acc_f64), _mae(trad_deq, ref_acc_f64)
    )

  # ---------------------------------------------------------------------------
  # Suite 4: Explicit Lossy User Downcast Barrier
  # ---------------------------------------------------------------------------

  def test_explicit_user_downcast_barrier_respected(self):
    # a @ b = 32*32 + 1*1 + 0.5*0.5 = 1025.25.
    # Unfused bf16 rounds 1025.25 -> 1024.0 before .to(fp16); promoted FP32
    # keeps 1025.25 into .to(fp16) -> 1025.0 and stops promotion at the cast.
    a_cpu = torch.zeros((16, 32), dtype=torch.bfloat16)
    b_cpu = torch.zeros((32, 16), dtype=torch.bfloat16)
    a_cpu[:, 0], b_cpu[0, :] = 32.0, 32.0
    a_cpu[:, 1], b_cpu[1, :] = 1.0, 1.0
    a_cpu[:, 2], b_cpu[2, :] = 0.5, 0.5
    mat_a, mat_b = a_cpu.to(self.device), b_cpu.to(self.device)

    def epilogue(acc):
      cast = acc.to(torch.float16)
      return cast - 1024.0, cast - 1025.0

    flex_hi, flex_lo = _compile_tpu(
        lambda x, y: F.flex_mm(x, y, epilogue_fn=epilogue)
    )(mat_a, mat_b)
    trad_hi, _ = _compile_tpu(lambda x, y: epilogue(torch.mm(x, y)))(
        mat_a, mat_b
    )
    ref_hi, ref_lo = _compile_tpu(
        lambda x, y: epilogue(torch.ops.aten.mm.dtype(x, y, torch.float32))
    )(mat_a, mat_b)

    self.assertEqual(flex_hi.dtype, torch.float16)
    self.assertEqual(flex_lo.dtype, torch.float16)
    utils.assert_close(flex_hi.cpu(), ref_hi.cpu(), atol=0.0, rtol=0.0)
    utils.assert_close(flex_lo.cpu(), ref_lo.cpu(), atol=0.0, rtol=0.0)
    utils.assert_close(
        flex_hi.cpu(),
        torch.ones((16, 16), dtype=torch.float16),
        atol=0.0,
        rtol=0.0,
    )
    utils.assert_close(
        flex_lo.cpu(),
        torch.zeros((16, 16), dtype=torch.float16),
        atol=0.0,
        rtol=0.0,
    )
    utils.assert_close(
        trad_hi.cpu(),
        torch.zeros((16, 16), dtype=torch.float16),
        atol=0.0,
        rtol=0.0,
    )


if __name__ == "__main__":
  absltest.main()
