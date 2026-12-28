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

"""End-to-end TPU tests for PyTorch FlexGEMM under torch.compile and eager."""

import pickle
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch._dynamo import testing as dynamo_testing
from torch._dynamo.functional_export import dynamo_graph_capture_for_export
from torch._functorch._aot_autograd import aot_autograd_result
import torch.nn.functional as F
from torch_tpu._internal import testing as tt_testing
from torch_tpu._internal.compile import _backend
from torch_tpu._internal.compile import split_compiler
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


def _dequantize_blockwise_mm(
    a_f32: torch.Tensor,
    b_f32: torch.Tensor,
    sa_logical: torch.Tensor,
    sb_logical: torch.Tensor,
    block_size: int,
    global_factor: float = 1.0,
) -> torch.Tensor:
  sa_exp = sa_logical.float().repeat_interleave(block_size, dim=1)
  sb_exp = sb_logical.float().repeat_interleave(block_size, dim=0)
  return torch.mm(a_f32 * sa_exp, b_f32 * sb_exp) * global_factor


@_SKIP_NO_FLEX_GEMM
class FlexGemmCompileTest(seed_test_utils.RepeatableTest):

  def setUp(self):
    super().setUp()
    if not torch.accelerator.is_available():
      self.skipTest("TPU accelerator not available in this test environment.")
    tt_testing.reset_eager_state()
    torch._dynamo.reset()
    self.device = torch.accelerator.current_accelerator()

  @parameterized.named_parameters(
      ("bfloat16", torch.bfloat16),
      ("float16", torch.float16),
      ("float32", torch.float32),
  )
  def test_flex_mm_compile_and_eager(self, dtype):
    a_cpu = torch.randn(32, 64, dtype=dtype)
    b_cpu = (torch.randn(64, 48, dtype=torch.float32) / 8.0).to(dtype)
    bias_cpu = torch.randn(48, dtype=dtype)

    def fn(x, y, bias):
      return F.flex_mm(x, y, epilogue_fn=lambda acc: F.silu(acc + bias))

    expected = F.silu(
        torch.mm(a_cpu.float(), b_cpu.float()) + bias_cpu.float()
    ).to(dtype)

    a, b, bias = (t.to(self.device) for t in (a_cpu, b_cpu, bias_cpu))
    eager_out = fn(a, b, bias)
    compiled_out = torch.compile(fn, backend="tpu", fullgraph=True)(a, b, bias)
    self.assertEqual(eager_out.dtype, dtype)
    self.assertEqual(compiled_out.dtype, dtype)
    utils.assert_close(eager_out.cpu(), expected, atol=2e-2, rtol=2e-2)
    utils.assert_close(compiled_out.cpu(), expected, atol=2e-2, rtol=2e-2)

  def test_flex_bmm(self):
    a_cpu = torch.randn(4, 16, 32, dtype=torch.bfloat16)
    b_cpu = torch.randn(4, 32, 24, dtype=torch.bfloat16)

    def fn(x, y):
      return F.flex_bmm(x, y, epilogue_fn=lambda acc: torch.relu(acc * 0.5))

    expected = torch.relu(torch.bmm(a_cpu.float(), b_cpu.float()) * 0.5).to(
        torch.bfloat16
    )
    a, b = a_cpu.to(self.device), b_cpu.to(self.device)
    compiled_out = torch.compile(fn, backend="tpu", fullgraph=True)(a, b)
    self.assertEqual(compiled_out.dtype, torch.bfloat16)
    utils.assert_close(compiled_out.cpu(), expected, atol=2e-2, rtol=2e-2)

  def test_flex_scaled_mm_mxfp8(self):
    m, k, n = 128, 128, 128
    a_fp8 = torch.randn(m, k, dtype=torch.float32).to(torch.float8_e4m3fn)
    b_fp8 = torch.randn(n, k, dtype=torch.float32).to(torch.float8_e4m3fn)
    sa_logical = (
        2.0 ** torch.randint(-1, 2, (m, k // 32), dtype=torch.float32)
    ).to(torch.float8_e8m0fnu)
    sb_logical = (
        2.0 ** torch.randint(-1, 2, (k // 32, n), dtype=torch.float32)
    ).to(torch.float8_e8m0fnu)
    sa_swiz = quantize_utils.swizzle_block_scale(sa_logical)
    sb_swiz = quantize_utils.swizzle_block_scale(sb_logical, transpose_rhs=True)
    bias_cpu = torch.randn(n, dtype=torch.bfloat16)

    expected = torch.relu(
        _dequantize_blockwise_mm(
            a_fp8.float(), b_fp8.float().t(), sa_logical, sb_logical, 32
        )
        + bias_cpu.float()
    ).to(torch.bfloat16)

    a = a_fp8.to(self.device)
    b = b_fp8.to(self.device).t()
    sa = sa_swiz.to(self.device)
    sb = sb_swiz.to(self.device)
    bias = bias_cpu.to(self.device)

    def fn(x, y, scale_a, scale_b, bias_t):
      return F.flex_scaled_mm(
          x,
          y,
          scale_a,
          F.ScalingType.BlockWise1x32,
          scale_b,
          F.ScalingType.BlockWise1x32,
          swizzle_a=F.SwizzleType.SWIZZLE_32_4_4,
          swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
          output_dtype=torch.bfloat16,
          epilogue_fn=lambda acc: torch.relu(acc + bias_t),
      )

    compiled_out = torch.compile(fn, backend="tpu", fullgraph=True)(
        a, b, sa, sb, bias
    )
    self.assertEqual(compiled_out.dtype, torch.bfloat16)
    utils.assert_close(compiled_out.cpu(), expected, atol=5e-2, rtol=5e-2)

  def test_flex_scaled_mm_nvfp4(self):
    m, k_packed, n = 128, 64, 128
    k_blocks = (2 * k_packed) // 16
    a_cpu = quantize_utils.quantize_to_float4_e2m1fn_x2(
        torch.randn(2 * m, k_packed, dtype=torch.float32)
    )[:m]
    b_raw_cpu = quantize_utils.quantize_to_float4_e2m1fn_x2(
        torch.randn(2 * n, k_packed, dtype=torch.float32)
    )[:n]
    a_f32 = quantize_utils.decode_sub_byte_tensor(a_cpu)
    b_f32 = quantize_utils.decode_sub_byte_tensor(b_raw_cpu).t()
    sa_logical = (torch.rand(m, k_blocks, dtype=torch.float32) + 0.5).to(
        torch.float8_e4m3fn
    )
    sb_logical = (torch.rand(k_blocks, n, dtype=torch.float32) + 0.5).to(
        torch.float8_e4m3fn
    )
    sa_swiz = quantize_utils.swizzle_block_scale(sa_logical)
    sb_swiz = quantize_utils.swizzle_block_scale(sb_logical, transpose_rhs=True)
    ga_cpu = torch.tensor([0.5], dtype=torch.float32)
    gb_cpu = torch.tensor([0.25], dtype=torch.float32)

    expected = torch.relu(
        _dequantize_blockwise_mm(
            a_f32, b_f32, sa_logical, sb_logical, 16, global_factor=0.125
        )
    ).to(torch.bfloat16)

    a = a_cpu.to(self.device)
    b = b_raw_cpu.to(self.device).t()
    sa = [sa_swiz.to(self.device), ga_cpu.to(self.device)]
    sb = [sb_swiz.to(self.device), gb_cpu.to(self.device)]
    recipes = [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise]
    swizzles = [F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE]

    def fn(x, y, sa0, sa1, sb0, sb1):
      return F.flex_scaled_mm(
          x,
          y,
          [sa0, sa1],
          recipes,
          [sb0, sb1],
          recipes,
          swizzle_a=swizzles,
          swizzle_b=swizzles,
          output_dtype=torch.bfloat16,
          epilogue_fn=torch.relu,
      )

    compiled_out = torch.compile(fn, backend="tpu", fullgraph=True)(
        a, b, sa[0], sa[1], sb[0], sb[1]
    )
    self.assertEqual(compiled_out.dtype, torch.bfloat16)
    utils.assert_close(compiled_out.cpu(), expected, atol=5e-2, rtol=5e-2)

  @parameterized.named_parameters(
      ("var_m_2dx3d", (48, 32), (3, 32, 24), [16, 32, 48]),
      ("var_k_2dx2d", (16, 48), (48, 24), [16, 32, 48]),
  )
  def test_flex_grouped_mm(self, a_shape, b_shape, offs_list):
    a_cpu = torch.randn(*a_shape, dtype=torch.bfloat16)
    b_cpu = torch.randn(*b_shape, dtype=torch.bfloat16)
    offs_cpu = torch.tensor(offs_list, dtype=torch.int32)

    def fn(x, y, offs):
      return F.flex_grouped_mm(x, y, offs=offs, epilogue_fn=torch.relu)

    expected = torch.relu(
        F.grouped_mm(a_cpu.float(), b_cpu.float(), offs=offs_cpu)
    ).to(torch.bfloat16)
    a, b, offs = (t.to(self.device) for t in (a_cpu, b_cpu, offs_cpu))
    compiled_out = torch.compile(fn, backend="tpu", fullgraph=True)(a, b, offs)
    self.assertEqual(compiled_out.dtype, torch.bfloat16)
    utils.assert_close(compiled_out.cpu(), expected, atol=3e-2, rtol=3e-2)

  @parameterized.named_parameters(
      ("addmm", torch.ops.aten.addmm.default, (16, 24), (16, 32), (32, 24)),
      (
          "baddbmm",
          torch.ops.aten.baddbmm.default,
          (3, 16, 24),
          (3, 16, 32),
          (3, 32, 24),
      ),
  )
  def test_direct_hop_addmm_and_baddbmm(
      self, gemm_op, self_shape, m1_shape, m2_shape
  ):
    inp_cpu = torch.randn(*self_shape, dtype=torch.bfloat16)
    m1_cpu = torch.randn(*m1_shape, dtype=torch.bfloat16)
    m2_cpu = torch.randn(*m2_shape, dtype=torch.bfloat16)

    def fn(inp, m1, m2):
      return torch._higher_order_ops.flex_gemm(
          gemm_op,
          (inp, m1, m2),
          lambda acc: torch.relu(acc + 0.25),
          gemm_kwargs={"beta": 0.5, "alpha": 1.5},
      )

    expected_gemm = gemm_op(
        inp_cpu.float(), m1_cpu.float(), m2_cpu.float(), beta=0.5, alpha=1.5
    )
    expected = torch.relu(expected_gemm + 0.25).to(torch.bfloat16)

    inp, m1, m2 = (t.to(self.device) for t in (inp_cpu, m1_cpu, m2_cpu))
    compiled_out = torch.compile(fn, backend="tpu", fullgraph=True)(inp, m1, m2)
    self.assertEqual(compiled_out.dtype, torch.bfloat16)
    utils.assert_close(compiled_out.cpu(), expected, atol=3e-2, rtol=3e-2)

  def test_fp32_accumulator_precision_cancelling_bias(self):
    # Each output of a @ b is 1000.375 in FP32, which rounds to 1000.0 in bf16
    # (ULP=4.0). Subtracting 1000.0 yields 0.375 only with FP32 accumulation.
    a_cpu = torch.zeros((16, 32), dtype=torch.bfloat16)
    a_cpu[:, 0], a_cpu[:, 1] = 32.0, 0.5
    b_cpu = torch.zeros((32, 16), dtype=torch.bfloat16)
    b_cpu[0, :], b_cpu[1, :] = 31.25, 0.75
    cancel = torch.full(
        (16,), -1000.0, dtype=torch.bfloat16, device=self.device
    )
    expected = torch.full((16, 16), 0.375, dtype=torch.bfloat16)
    a, b = a_cpu.to(self.device), b_cpu.to(self.device)

    mm_out = torch.compile(
        lambda x, y, c: F.flex_mm(x, y, epilogue_fn=lambda acc: acc + c),
        backend="tpu",
        fullgraph=True,
    )(a, b, cancel)
    utils.assert_close(mm_out.cpu(), expected, atol=0.0, rtol=0.0)

    b_grp = b_cpu.unsqueeze(0).expand(2, 32, 16).contiguous().to(self.device)
    offs = torch.tensor([8, 16], dtype=torch.int32, device=self.device)
    grouped_out = torch.compile(
        lambda x, y, o, c: F.flex_grouped_mm(
            x, y, offs=o, epilogue_fn=lambda acc: acc + c
        ),
        backend="tpu",
        fullgraph=True,
    )(a, b_grp, offs, cancel)
    utils.assert_close(grouped_out.cpu(), expected, atol=0.0, rtol=0.0)

  def test_epilogue_patterns_captures_multi_output_glu_reduction_const(self):
    a_cpu = torch.randn(16, 32, dtype=torch.bfloat16)
    b_cpu = torch.randn(32, 32, dtype=torch.bfloat16)
    row_scale_cpu = torch.randn(16, 1, dtype=torch.bfloat16)
    col_bias_cpu = torch.randn(32, dtype=torch.bfloat16)

    def fn(x, y, row_scale, col_bias):
      def epilogue(acc):
        const = torch.tensor(0.5, device=acc.device, dtype=acc.dtype)
        shifted = acc * row_scale + col_bias + const
        gate, up = shifted.chunk(2, dim=-1)
        glu = F.silu(gate) * up
        row_max = shifted.amax(dim=-1, keepdim=True)
        return glu, row_max

      return F.flex_mm(x, y, epilogue_fn=epilogue)

    ref_shifted = (
        torch.mm(a_cpu.float(), b_cpu.float()) * row_scale_cpu.float()
        + col_bias_cpu.float()
        + 0.5
    )
    ref_gate, ref_up = ref_shifted.chunk(2, dim=-1)
    expected_glu = (F.silu(ref_gate) * ref_up).to(torch.bfloat16)
    expected_max = ref_shifted.amax(dim=-1, keepdim=True).to(torch.bfloat16)

    a, b, row_scale, col_bias = (
        t.to(self.device) for t in (a_cpu, b_cpu, row_scale_cpu, col_bias_cpu)
    )
    glu, row_max = torch.compile(fn, backend="tpu", fullgraph=True)(
        a, b, row_scale, col_bias
    )
    self.assertEqual(glu.dtype, torch.bfloat16)
    self.assertEqual(row_max.dtype, torch.bfloat16)
    utils.assert_close(glu.cpu(), expected_glu, atol=5e-2, rtol=5e-2)
    utils.assert_close(row_max.cpu(), expected_max, atol=3e-2, rtol=3e-2)

  def test_fast_math_accepted_with_cuda_parity(self):
    a_cpu = torch.randn(16, 32, dtype=torch.bfloat16)
    b_cpu = torch.randn(32, 24, dtype=torch.bfloat16)

    def fn(x, y):
      return F.flex_mm(
          x,
          y,
          epilogue_fn=lambda acc: F.silu(acc)
          + torch.sigmoid(acc)
          + F.gelu(acc),
          kernel_options={"backend": "QUACK", "fast_math": True},
      )

    ref_acc = torch.mm(a_cpu.float(), b_cpu.float())
    expected = (
        F.silu(ref_acc)
        + torch.sigmoid(ref_acc)
        + F.gelu(ref_acc, approximate="tanh")
    ).to(torch.bfloat16)
    a, b = a_cpu.to(self.device), b_cpu.to(self.device)
    out = torch.compile(fn, backend="tpu", fullgraph=True)(a, b)
    self.assertEqual(out.dtype, torch.bfloat16)
    utils.assert_close(out.cpu(), expected, atol=3e-2, rtol=3e-2)

  def test_custom_autograd_function_forward_and_backward(self):
    class FlexLinearRelu(torch.autograd.Function):

      @staticmethod
      def forward(ctx, x, w):
        out, mask = F.flex_mm(
            x, w, epilogue_fn=lambda acc: (torch.relu(acc), acc > 0)
        )
        ctx.save_for_backward(x, w, mask)
        return out

      @staticmethod
      def backward(ctx, grad_out):
        x, w, mask = ctx.saved_tensors
        grad_pre = grad_out * mask.to(grad_out.dtype)
        grad_x = F.flex_mm(grad_pre, w.t(), epilogue_fn=lambda acc: acc)
        grad_w = F.flex_mm(x.t(), grad_pre, epilogue_fn=lambda acc: acc)
        return grad_x, grad_w

    a_cpu = torch.randn(16, 32, dtype=torch.bfloat16, requires_grad=True)
    b_cpu = torch.randn(32, 24, dtype=torch.bfloat16, requires_grad=True)
    ref_out = torch.relu(torch.mm(a_cpu.float(), b_cpu.float())).to(
        torch.bfloat16
    )
    grad_out_cpu = torch.randn_like(ref_out)
    ref_out.backward(grad_out_cpu)

    a = a_cpu.detach().to(self.device).requires_grad_(True)
    b = b_cpu.detach().to(self.device).requires_grad_(True)
    compiled = torch.compile(
        FlexLinearRelu.apply, backend="tpu", fullgraph=True
    )
    out = compiled(a, b)
    out.backward(grad_out_cpu.to(self.device))

    utils.assert_close(out.cpu(), ref_out.detach(), atol=2e-2, rtol=2e-2)
    utils.assert_close(a.grad.cpu(), a_cpu.grad, atol=5e-2, rtol=5e-2)
    utils.assert_close(b.grad.cpu(), b_cpu.grad, atol=5e-2, rtol=5e-2)

  def test_no_autograd_preserved(self):
    a = torch.randn(
        8, 16, dtype=torch.bfloat16, device=self.device, requires_grad=True
    )
    b = torch.randn(
        16, 8, dtype=torch.bfloat16, device=self.device, requires_grad=True
    )
    compiled = torch.compile(
        lambda x, y: F.flex_mm(x, y, epilogue_fn=torch.relu),
        backend="tpu",
        fullgraph=True,
    )
    out = compiled(a, b)
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Verifies upstream PyTorch flex_gemm autograd error is preserved.
        NotImplementedError, "Autograd not implemented"
    ):
      out.sum().backward()

  def test_no_spurious_placeholder_clone_and_serialization(self):
    a_cpu = torch.randn(16, 32, dtype=torch.bfloat16)
    b_cpu = torch.randn(32, 24, dtype=torch.bfloat16)
    a, b = a_cpu.to(self.device), b_cpu.to(self.device)

    def fn(x, y):
      return x, F.flex_mm(x, y, epilogue_fn=torch.relu)

    with mock.patch.object(
        split_compiler.SplitCompiler,
        "_compile_graph",
        autospec=True,
        wraps=split_compiler.SplitCompiler._compile_graph,  # pylint: disable=protected-access
    ) as mock_compile_graph:
      gm = dynamo_graph_capture_for_export(fn)(a, b)
      backend = _backend.TpuBackend()
      compiled_fn = backend(gm, [a, b])
      out_x, out_mm = compiled_fn(a, b)

    captured_gms = [call.args[1] for call in mock_compile_graph.call_args_list]
    self.assertNotEmpty(captured_gms)
    flex_hop = torch.ops.higher_order.flex_gemm
    for captured_gm in captured_gms:
      for node in captured_gm.graph.nodes:
        self.assertNotEqual(node.target, flex_hop)
        if (
            node.op == "call_function"
            and node.target == torch.ops.aten.clone.default
        ):
          self.assertNotEqual(node.args[0].op, "placeholder")

    expected = torch.relu(torch.mm(a_cpu.float(), b_cpu.float())).to(
        torch.bfloat16
    )
    utils.assert_close(out_x.cpu(), a_cpu)
    utils.assert_close(out_mm.cpu(), expected, atol=2e-2, rtol=2e-2)

    entry = compiled_fn.serialize()
    self.assertIsNotNone(entry)
    restored = aot_autograd_result.deserialize_bundled_cache_entry(
        pickle.loads(pickle.dumps(entry))
    )
    restored_x, restored_mm = restored(a, b)
    utils.assert_close(restored_x.cpu(), a_cpu)
    utils.assert_close(restored_mm.cpu(), expected, atol=2e-2, rtol=2e-2)

  def test_flex_mm_dynamic_m_n_k_bias_and_symint_view(self):
    def fn_bias(x, y, bias):
      return F.flex_mm(x, y, epilogue_fn=lambda acc: torch.relu(acc + bias))

    counter = dynamo_testing.CompileCounterWithBackend("tpu")
    compiled_bias = torch.compile(fn_bias, backend=counter, dynamic=None)
    for m, k, n in ((8, 16, 12), (14, 24, 20), (6, 32, 8)):
      # Cancelling inputs prove bounded dynamism preserves FP32 accumulation.
      a_cpu = torch.zeros(m, k, dtype=torch.bfloat16)
      a_cpu[:, 0], a_cpu[:, 1] = 32.0, 0.5
      b_cpu = torch.zeros(k, n, dtype=torch.bfloat16)
      b_cpu[0, :], b_cpu[1, :] = 32.0, 0.75
      bias_cpu = torch.full((n,), -1024.0, dtype=torch.bfloat16)
      a, b, bias = (t.to(self.device) for t in (a_cpu, b_cpu, bias_cpu))
      torch._dynamo.mark_dynamic(a, 0, min=2, max=16)
      torch._dynamo.mark_dynamic(a, 1, min=8, max=32)
      torch._dynamo.mark_dynamic(b, 0, min=8, max=32)
      torch._dynamo.mark_dynamic(b, 1, min=4, max=24)
      torch._dynamo.mark_dynamic(bias, 0, min=4, max=24)
      out = compiled_bias(a, b, bias)
      utils.assert_close(
          out.cpu(),
          torch.full((m, n), 0.375, dtype=torch.bfloat16),
          atol=0.0,
          rtol=0.0,
      )
    self.assertEqual(counter.frame_count, 1)

    # SymInt operand captured inside epilogue view.
    def fn_symint_view(x, y):
      m_dim = x.shape[0]
      return F.flex_mm(
          x, y, epilogue_fn=lambda acc: acc.view(m_dim, 4, 2).sum(dim=-1)
      )

    view_counter = dynamo_testing.CompileCounterWithBackend("tpu")
    compiled_view = torch.compile(
        fn_symint_view, backend=view_counter, dynamic=None
    )
    for m in (4, 10, 16):
      a_cpu = torch.randn(m, 16, dtype=torch.bfloat16)
      b_cpu = torch.randn(16, 8, dtype=torch.bfloat16)
      a, b = a_cpu.to(self.device), b_cpu.to(self.device)
      torch._dynamo.mark_dynamic(a, 0, min=2, max=16)
      out = compiled_view(a, b)
      expected = (
          torch.mm(a_cpu.float(), b_cpu.float()).view(m, 4, 2).sum(dim=-1)
      ).to(torch.bfloat16)
      utils.assert_close(out.cpu(), expected, atol=3e-2, rtol=3e-2)
    self.assertEqual(view_counter.frame_count, 1)

  def test_edge_cases_zero_k_nan_inf_and_bitcast_bailout(self):
    # 1. Zero contracting dimension: 0 + bias.
    bias_cpu = torch.randn(8, dtype=torch.bfloat16)
    a0 = torch.empty((8, 0), dtype=torch.bfloat16, device=self.device)
    b0 = torch.empty((0, 8), dtype=torch.bfloat16, device=self.device)
    bias = bias_cpu.to(self.device)
    out0 = torch.compile(
        lambda x, y, b: F.flex_mm(x, y, epilogue_fn=lambda acc: acc + b),
        backend="tpu",
        fullgraph=True,
    )(a0, b0, bias)
    utils.assert_close(
        out0.cpu(), bias_cpu.unsqueeze(0).expand(8, 8), atol=0.0, rtol=0.0
    )

    # 2. NaN/Inf propagation through promoted epilogue.
    a_edge = torch.ones((4, 8), dtype=torch.bfloat16, device=self.device)
    b_edge = torch.ones((8, 4), dtype=torch.bfloat16, device=self.device)
    bias_edge = torch.tensor(
        [float("nan"), float("inf"), float("-inf"), 1.0],
        dtype=torch.bfloat16,
        device=self.device,
    )
    out_edge = torch.compile(
        lambda x, y, b: F.flex_mm(x, y, epilogue_fn=lambda acc: acc + b),
        backend="tpu",
        fullgraph=True,
    )(a_edge, b_edge, bias_edge).cpu()
    self.assertTrue(torch.isnan(out_edge[:, 0]).all())
    self.assertTrue(torch.isposinf(out_edge[:, 1]).all())
    self.assertTrue(torch.isneginf(out_edge[:, 2]).all())
    utils.assert_close(
        out_edge[:, 3], torch.full((4,), 9.0, dtype=torch.bfloat16)
    )

    # 3. Dtype-sensitive view(int16) bails out of FP32 promotion cleanly on TPU.
    a_cpu = torch.randn((8, 16), dtype=torch.bfloat16)
    b_cpu = torch.randn((16, 8), dtype=torch.bfloat16)
    a, b = a_cpu.to(self.device), b_cpu.to(self.device)
    out_bits = torch.compile(
        lambda x, y: F.flex_mm(
            x, y, epilogue_fn=lambda acc: acc.view(torch.int16)
        ),
        backend="tpu",
        fullgraph=True,
    )(a, b)
    trad_bits = torch.compile(
        lambda x, y: torch.mm(x, y).view(torch.int16),
        backend="tpu",
        fullgraph=True,
    )(a, b)
    self.assertEqual(out_bits.dtype, torch.int16)
    self.assertTrue(torch.equal(out_bits.cpu(), trad_bits.cpu()))

  def test_flex_grouped_mm_dynamic_total_k(self):
    # Note: 2D x 3D dynamic total_m is currently blocked by XLA chlo.ragged_dot
    # not propagating #stablehlo.bounds (DYNAMISM_DENY_LISTS, b/449736443).
    # 2D x 2D with dynamic contracting total_k + varying offs exercises full
    # bounded dynamism through inline_flex_gemm -> DynamicCompiler -> XLA.
    def fn(x, y, offs):
      return F.flex_grouped_mm(x, y, offs=offs, epilogue_fn=torch.relu)

    counter = dynamo_testing.CompileCounterWithBackend("tpu")
    compiled = torch.compile(fn, backend=counter, dynamic=None)
    for total_k, offs_list in (
        (16, [4, 10, 16]),
        (28, [8, 20, 28]),
        (12, [4, 4, 12]),
    ):
      a_cpu = torch.randn(8, total_k, dtype=torch.bfloat16)
      b_cpu = torch.randn(total_k, 12, dtype=torch.bfloat16)
      offs_cpu = torch.tensor(offs_list, dtype=torch.int32)
      a, b, offs = (t.to(self.device) for t in (a_cpu, b_cpu, offs_cpu))
      torch._dynamo.mark_dynamic(a, 1, min=4, max=32)
      torch._dynamo.mark_dynamic(b, 0, min=4, max=32)
      out = compiled(a, b, offs)
      expected = torch.relu(
          F.grouped_mm(a_cpu.float(), b_cpu.float(), offs=offs_cpu)
      ).to(torch.bfloat16)
      utils.assert_close(out.cpu(), expected, atol=3e-2, rtol=3e-2)
    self.assertEqual(counter.frame_count, 1)


if __name__ == "__main__":
  absltest.main()
