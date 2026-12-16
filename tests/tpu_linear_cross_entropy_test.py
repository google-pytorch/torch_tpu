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

"""Unit tests for fused chunked torch.ops.tpu._linear_cross_entropy on TPU."""

import math

from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch._dynamo.backends import common as dynamo_common
from torch._functorch import aot_autograd as functorch_aot
from torch.nn import functional as F
from torch_tpu._internal import testing as tt_testing
from torch_tpu._internal.utils import test_utils as utils
from tests import seed_test_utils


def _reference_tpu_linear_cross_entropy(
    x: torch.Tensor,
    weight: torch.Tensor,
    target: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    temperature: float = 1.0,
    logit_softcap: float | None = None,
    ignore_index: int = -100,
    return_entropy: bool = False,
    return_lse: bool = False,
    acc_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
  """Unfused float64 reference using Post-Cap temperature ordering."""
  out_dtype = (
      acc_dtype
      if acc_dtype is not None
      else (
          torch.float32
          if x.dtype in (torch.float16, torch.bfloat16)
          else x.dtype
      )
  )
  if x.ndim >= 2 and x.shape[0] == 0:
    zero = x.sum() * 0.0 + weight.sum() * 0.0
    if bias is not None:
      zero = zero + bias.sum() * 0.0
    empty = torch.zeros((0,), dtype=out_dtype, device=x.device) + zero.to(
        out_dtype
    )
    return (
        empty,
        empty.clone() if return_entropy else None,
        empty.clone() if return_lse else None,
    )

  logits = F.linear(
      x.to(torch.float64),
      weight.to(torch.float64),
      bias.to(torch.float64) if bias is not None else None,
  )
  if logit_softcap is not None:
    logits = logit_softcap * torch.tanh(logits / logit_softcap)
  if temperature != 1.0:
    logits = logits / temperature

  lse = torch.logsumexp(logits, dim=-1)
  log_p = F.log_softmax(logits, dim=-1)
  t64 = target.to(torch.int64)
  active = t64 != ignore_index
  safe_t = torch.where(active, t64, 0)
  loss = torch.where(
      active, -log_p.gather(-1, safe_t.unsqueeze(-1)).squeeze(-1), 0.0
  )
  entropy = None
  if return_entropy:
    probs = F.softmax(logits, dim=-1)
    entropy = -torch.where(probs == 0.0, 0.0, probs * log_p).sum(dim=-1)

  return (
      loss.to(out_dtype),
      entropy.to(out_dtype) if return_entropy else None,
      lse.to(out_dtype) if return_lse else None,
  )


def _tolerances(dtype: torch.dtype) -> tuple[float, float]:
  if dtype == torch.float64:
    return (1e-6, 1e-6)
  if dtype == torch.float32:
    return (1e-2, 1e-2)
  return (5e-2, 5e-2)


class TpuLinearCrossEntropyTest(seed_test_utils.RepeatableTest):

  def setUp(self):
    super().setUp()
    if not torch.accelerator.is_available():
      self.skipTest("TPU accelerator not available in this test environment.")
    tt_testing.reset_eager_state()
    self.device = torch.accelerator.current_accelerator()

  def _make_inputs(
      self,
      n: int,
      d: int,
      v: int,
      *,
      dtype: torch.dtype,
      target_dtype: torch.dtype = torch.int64,
      with_bias: bool = True,
      ignore_index: int = -100,
      all_ignored: bool = False,
  ):
    x = (torch.randn((n, d), dtype=torch.float32) * 0.3).to(dtype)
    w = (torch.randn((v, d), dtype=torch.float32) * 0.3).to(dtype)
    b = (
        (torch.randn((v,), dtype=torch.float32) * 0.2).to(dtype)
        if with_bias
        else None
    )
    if all_ignored:
      t = torch.full((n,), ignore_index, dtype=target_dtype)
    elif v > 0:
      t = torch.randint(0, v, (n,), dtype=target_dtype)
      if n >= 3 and (
          target_dtype == torch.int64 or -(1 << 31) <= ignore_index < (1 << 31)
      ):
        t[0] = ignore_index
        t[-1] = ignore_index
    else:
      t = torch.empty((n,), dtype=target_dtype)
    return x, w, b, t

  def _check_parity(
      self,
      x_cpu: torch.Tensor,
      w_cpu: torch.Tensor,
      b_cpu: torch.Tensor | None,
      t_cpu: torch.Tensor,
      *,
      temperature: float = 1.0,
      logit_softcap: float | None = None,
      ignore_index: int = -100,
      return_entropy: bool = False,
      return_lse: bool = False,
      chunk_size: int | None = 4,
      acc_dtype: torch.dtype | None = torch.float32,
      use_compile: bool = False,
      use_public_api: bool = False,
      req_x: bool = True,
      req_w: bool = True,
      req_b: bool = True,
      loss_fn=None,
      grad_outputs_tpu=None,
      grad_outputs_ref=None,
      rtol: float | None = None,
      atol: float | None = None,
      grad_rtol: float | None = None,
      grad_atol: float | None = None,
  ):
    with_bias = b_cpu is not None
    req_b = req_b and with_bias
    any_grad = req_x or req_w or req_b
    default_rtol, default_atol = _tolerances(x_cpu.dtype)
    rtol = default_rtol if rtol is None else rtol
    atol = default_atol if atol is None else atol
    grad_rtol = rtol if grad_rtol is None else grad_rtol
    grad_atol = atol if grad_atol is None else grad_atol

    x_ref = x_cpu.clone().requires_grad_(req_x)
    w_ref = w_cpu.clone().requires_grad_(req_w)
    b_ref = b_cpu.clone().requires_grad_(req_b) if with_bias else None
    ce_ref, ent_ref, lse_ref = _reference_tpu_linear_cross_entropy(
        x_ref,
        w_ref,
        t_cpu,
        b_ref,
        temperature=temperature,
        logit_softcap=logit_softcap,
        ignore_index=ignore_index,
        return_entropy=return_entropy,
        return_lse=return_lse,
        acc_dtype=acc_dtype,
    )
    if any_grad:
      if grad_outputs_ref is not None:
        torch.autograd.backward((ce_ref, ent_ref, lse_ref), grad_outputs_ref)
      else:
        loss_fn(ce_ref, ent_ref, lse_ref, x_ref.device).backward()

    def op_fn(x, w, t, b):
      if use_public_api:
        return torch.tpu.ops.linear_cross_entropy(
            x,
            w,
            t,
            bias=b,
            temperature=temperature,
            logit_softcap=logit_softcap,
            ignore_index=ignore_index,
            return_entropy=return_entropy,
            return_lse=return_lse,
            chunk_size=chunk_size,
            acc_dtype=acc_dtype,
        )
      return torch.ops.tpu._linear_cross_entropy(
          x,
          w,
          t,
          b,
          temperature,
          logit_softcap,
          ignore_index,
          return_entropy,
          return_lse,
          chunk_size,
          acc_dtype,
      )

    x_tpu = x_cpu.to(self.device).detach().requires_grad_(req_x)
    w_tpu = w_cpu.to(self.device).detach().requires_grad_(req_w)
    b_tpu = (
        b_cpu.to(self.device).detach().requires_grad_(req_b)
        if with_bias
        else None
    )
    t_tpu = t_cpu.to(self.device)

    if (
        use_compile
        and any_grad
        and loss_fn is not None
        and grad_outputs_tpu is None
    ):

      def compiled_loss(x, w, t, b):
        ce, ent, lse = op_fn(x, w, t, b)
        return (
            ce,
            ent,
            lse,
            loss_fn(
                ce,
                ent if return_entropy else None,
                lse if return_lse else None,
                x.device,
            ),
        )

      ce_tpu, ent_tpu, lse_tpu, total_loss = torch.compile(
          compiled_loss, backend="tpu", fullgraph=True
      )(x_tpu, w_tpu, t_tpu, b_tpu)
      total_loss.backward()
    else:
      call_fn = (
          torch.compile(op_fn, backend="tpu", fullgraph=True)
          if use_compile
          else op_fn
      )
      ce_tpu, ent_tpu, lse_tpu = call_fn(x_tpu, w_tpu, t_tpu, b_tpu)
      if any_grad:
        if grad_outputs_tpu is not None:
          torch.autograd.backward(
              (ce_tpu, ent_tpu, lse_tpu),
              tuple(g.to(self.device) for g in grad_outputs_tpu),
          )
        else:
          loss_fn(
              ce_tpu,
              ent_tpu if return_entropy else None,
              lse_tpu if return_lse else None,
              self.device,
          ).backward()
      else:
        self.assertFalse(ce_tpu.requires_grad)

    self.assertEqual(ce_tpu.dtype, ce_ref.dtype)
    self.assertEqual(ce_tpu.shape, ce_ref.shape)
    utils.assert_close(ce_tpu.cpu(), ce_ref, rtol=rtol, atol=atol)
    for enabled, out_tpu, out_ref in (
        (return_entropy, ent_tpu, ent_ref),
        (return_lse, lse_tpu, lse_ref),
    ):
      if enabled:
        self.assertIsNotNone(out_tpu)
        self.assertEqual(out_tpu.dtype, out_ref.dtype)
        self.assertEqual(out_tpu.shape, out_ref.shape)
        utils.assert_close(out_tpu.cpu(), out_ref, rtol=rtol, atol=atol)
      elif use_public_api:
        self.assertIsNone(out_tpu)
      else:
        self.assertEqual(out_tpu.shape, (0,))

    for tpu_tensor, ref_tensor, required in (
        (x_tpu, x_ref, req_x),
        (w_tpu, w_ref, req_w),
        (b_tpu, b_ref, req_b),
    ):
      if tpu_tensor is None:
        continue
      if required:
        self.assertTrue(torch.isfinite(tpu_tensor.grad.cpu()).all())
        utils.assert_close(
            tpu_tensor.grad.cpu(),
            ref_tensor.grad,
            rtol=grad_rtol,
            atol=grad_atol,
        )
      else:
        self.assertIsNone(tpu_tensor.grad)

  @parameterized.named_parameters(
      ("f32_eager", torch.float32, torch.float32, False),
      ("f32_compiled", torch.float32, torch.float32, True),
      ("bf16_f32acc_eager", torch.bfloat16, torch.float32, False),
      ("bf16_f32acc_compiled", torch.bfloat16, torch.float32, True),
      ("bf16_bf16acc_eager", torch.bfloat16, torch.bfloat16, False),
      ("f16_f32acc_eager", torch.float16, torch.float32, False),
      ("f16_f16acc_compiled", torch.float16, torch.float16, True),
      ("f64_eager", torch.float64, torch.float64, False),
  )
  def test_dtypes_eager_and_compiled(
      self, dtype: torch.dtype, acc_dtype: torch.dtype, use_compile: bool
  ):
    n = 11
    x_cpu, w_cpu, b_cpu, t_cpu = self._make_inputs(n, 7, 19, dtype=dtype)
    g_lp = torch.linspace(0.4, 1.3, n, dtype=acc_dtype)
    g_ent = torch.linspace(-0.5, 0.7, n, dtype=acc_dtype)
    g_lse = torch.linspace(0.2, -0.3, n, dtype=acc_dtype)
    self._check_parity(
        x_cpu,
        w_cpu,
        b_cpu,
        t_cpu,
        temperature=0.7,
        logit_softcap=30.0,
        return_entropy=True,
        return_lse=True,
        chunk_size=4,
        acc_dtype=acc_dtype,
        use_compile=use_compile,
        loss_fn=lambda lp, ent, lse, dev: (
            (lp * g_lp.to(dev)).sum()
            + (ent * g_ent.to(dev)).sum()
            + (lse * g_lse.to(dev)).sum()
        ),
    )

  @parameterized.named_parameters(
      ("lp_only_no_bias_t1", False, False, False, 1.0, None, 4),
      ("lp_ent_bias_t07_cap30", True, False, True, 0.7, 30.0, 4),
      ("lp_lse_no_bias_t20_cap20", False, True, False, 2.0, 20.0, 5),
      ("all_three_kdirect_exact", True, True, True, 0.8, 15.0, 10),
      ("all_three_kdirect_oversized", True, True, True, 1.3, None, 32),
      ("all_three_chunk1", True, True, False, 0.5, 10.0, 1),
  )
  def test_option_combinations_and_post_cap_ordering(
      self,
      return_entropy: bool,
      return_lse: bool,
      with_bias: bool,
      temperature: float,
      logit_softcap: float | None,
      chunk_size: int,
  ):
    n = 10
    x_cpu, w_cpu, b_cpu, t_cpu = self._make_inputs(
        n, 6, 17, dtype=torch.float32, with_bias=with_bias
    )
    # Amplify inputs when both softcap and temperature != 1.0 so pre-cap vs
    # post-cap produce clearly distinct saturation (|z| > cap when T < 1).
    amplified = logit_softcap is not None and temperature != 1.0
    if amplified:
      x_cpu = x_cpu * 15.0

    def loss_fn(lp, ent, lse, dev):
      out = (lp * torch.linspace(0.5, 1.5, n, device=dev)).sum()
      if ent is not None:
        out = out - 0.3 * ent.sum()
      if lse is not None:
        out = out + 0.1 * lse.square().sum()
      return out

    self._check_parity(
        x_cpu,
        w_cpu,
        b_cpu,
        t_cpu,
        temperature=temperature,
        logit_softcap=logit_softcap,
        return_entropy=return_entropy,
        return_lse=return_lse,
        chunk_size=chunk_size,
        loss_fn=loss_fn,
        grad_rtol=2e-2 if amplified else 1e-2,
        grad_atol=5e-2 if amplified else 1e-2,
    )

  @parameterized.named_parameters(
      ("int32_standard_ignore", torch.int32, -100, False),
      ("int32_ignore_outside_i32_range", torch.int32, (1 << 32) + 7, False),
      ("int64_all_ignored", torch.int64, -100, True),
  )
  def test_target_dtypes_and_ignore_index_semantics(
      self, target_dtype: torch.dtype, ignore_index: int, all_ignored: bool
  ):
    n = 9
    x_cpu, w_cpu, b_cpu, t_cpu = self._make_inputs(
        n,
        5,
        13,
        dtype=torch.float32,
        target_dtype=target_dtype,
        ignore_index=ignore_index,
        all_ignored=all_ignored,
    )
    g_lp = torch.ones(n, dtype=torch.float32)
    g_ent = torch.full((n,), 0.25, dtype=torch.float32)
    g_lse = torch.full((n,), -0.1, dtype=torch.float32)
    # Pass +inf on ignored rows in grad_loss to verify 0 * inf != NaN.
    g_lp_inf = g_lp.clone()
    g_lp_inf[t_cpu.to(torch.int64) == ignore_index] = float("inf")
    self._check_parity(
        x_cpu,
        w_cpu,
        b_cpu,
        t_cpu,
        ignore_index=ignore_index,
        return_entropy=True,
        return_lse=True,
        chunk_size=4,
        grad_outputs_ref=(g_lp, g_ent, g_lse),
        grad_outputs_tpu=(g_lp_inf, g_ent, g_lse),
    )

  @parameterized.named_parameters(
      ("dx_only_lora", True, False, False),
      ("dw_only", False, True, False),
      ("dbias_only", False, False, True),
      ("no_grad_inputs", False, False, False),
  )
  def test_partial_parameter_grads(self, req_x: bool, req_w: bool, req_b: bool):
    x_cpu, w_cpu, b_cpu, t_cpu = self._make_inputs(
        8, 6, 15, dtype=torch.float32
    )
    self._check_parity(
        x_cpu,
        w_cpu,
        b_cpu,
        t_cpu,
        return_entropy=True,
        chunk_size=3,
        req_x=req_x,
        req_w=req_w,
        req_b=req_b,
        loss_fn=lambda ce, ent, _lse, _dev: ce.sum() - 0.1 * ent.sum(),
    )

  @parameterized.named_parameters(
      ("entropy_grad_only", True, False),
      ("lse_grad_only", False, True),
      ("entropy_and_lse_only", True, True),
  )
  def test_partial_upstream_cotangents(self, use_ent: bool, use_lse: bool):
    n = 9
    x_cpu, w_cpu, b_cpu, t_cpu = self._make_inputs(
        n, 5, 14, dtype=torch.float32
    )

    def loss_fn(_lp, ent, lse, dev):
      out = torch.tensor(0.0, device=dev)
      if use_ent:
        out = out + (ent * torch.linspace(0.2, 1.0, n, device=dev)).sum()
      if use_lse:
        out = out + (lse * torch.linspace(-0.5, 0.5, n, device=dev)).sum()
      return out

    self._check_parity(
        x_cpu,
        w_cpu,
        b_cpu,
        t_cpu,
        temperature=0.7,
        logit_softcap=25.0,
        return_entropy=True,
        return_lse=True,
        chunk_size=4,
        use_compile=True,
        loss_fn=loss_fn,
    )

  @parameterized.named_parameters(
      ("zero_batch_nonzero_vocab", 0, 5, 11, True),
      ("zero_batch_zero_vocab", 0, 5, 0, False),
      ("zero_hidden_with_bias", 7, 0, 11, True),
      ("zero_hidden_no_bias", 7, 0, 11, False),
  )
  def test_zero_extent_edges(self, n: int, d: int, v: int, with_bias: bool):
    x_cpu, w_cpu, b_cpu, t_cpu = self._make_inputs(
        n, d, v, dtype=torch.float32, with_bias=with_bias
    )
    self._check_parity(
        x_cpu,
        w_cpu,
        b_cpu,
        t_cpu,
        return_entropy=True,
        return_lse=True,
        chunk_size=4,
        loss_fn=lambda lp, ent, lse, _dev: lp.sum() + ent.sum() + lse.sum(),
    )

  def test_numerical_stability_extreme_logits_and_fp16_large_vocab(self):
    # Extreme logits (1000.0 + -inf masked token): entropy and backward stay
    # finite with zero 0 * -inf = NaN.
    x_tpu = torch.zeros((4, 4), dtype=torch.float32, device=self.device)
    w_tpu = torch.zeros((8, 4), dtype=torch.float32, device=self.device)
    b_tpu = torch.tensor(
        [1000.0, 999.0, -1000.0, float("-inf"), 0.0, 1.0, -500.0, 998.5],
        dtype=torch.float32,
        device=self.device,
    )
    t_tpu = torch.tensor([0, 1, 5, 7], dtype=torch.int64, device=self.device)
    x_tpu.requires_grad_(True)
    w_tpu.requires_grad_(True)
    ce_tpu, ent_tpu, lse_tpu = torch.ops.tpu._linear_cross_entropy(
        x_tpu,
        w_tpu,
        t_tpu,
        b_tpu,
        1.0,
        None,
        -100,
        True,
        True,
        2,
        torch.float32,
    )
    (ce_tpu.sum() + ent_tpu.sum() + lse_tpu.sum()).backward()
    for tensor in (ce_tpu, ent_tpu, lse_tpu, x_tpu.grad):
      self.assertTrue(torch.isfinite(tensor.cpu()).all())
    self.assertTrue((ce_tpu.cpu() >= 0.0).all())
    self.assertTrue((ent_tpu.cpu() >= 0.0).all())

    # FP16 large vocab (V=131072 > 65504) with acc_dtype=float16 must not
    # overflow sumexp.
    x_fp16 = torch.zeros((2, 4), dtype=torch.float16, device=self.device)
    w_fp16 = torch.zeros((131072, 4), dtype=torch.float16, device=self.device)
    t_fp16 = torch.tensor([0, 131071], dtype=torch.int64, device=self.device)
    ce_f16, ent_f16, lse_f16 = torch.ops.tpu._linear_cross_entropy(
        x_fp16,
        w_fp16,
        t_fp16,
        None,
        1.0,
        None,
        -100,
        True,
        True,
        2,
        torch.float16,
    )
    log_v = torch.log(torch.tensor(131072.0, dtype=torch.float32)).item()
    for actual, expected in (
        (ce_f16, log_v),
        (ent_f16, log_v),
        (lse_f16, log_v),
    ):
      utils.assert_close(
          actual.cpu().float(),
          torch.full((2,), expected),
          rtol=1e-2,
          atol=1e-2,
      )

  def test_backward_all_nullopt_cotangents_returns_zeros(self):
    x = torch.randn((4, 3), dtype=torch.float32, device=self.device)
    w = torch.randn((7, 3), dtype=torch.float32, device=self.device)
    b = torch.randn((7,), dtype=torch.float32, device=self.device)
    t = torch.randint(0, 7, (4,), dtype=torch.int64, device=self.device)
    gx, gw, gb = torch.ops.tpu._linear_cross_entropy_backward(
        None,
        None,
        None,
        x,
        w,
        t,
        b,
        1.0,
        None,
        -100,
        2,
        torch.float32,
        True,
        True,
        True,
    )
    utils.assert_close(gx.cpu(), torch.zeros((4, 3)))
    utils.assert_close(gw.cpu(), torch.zeros((7, 3)))
    utils.assert_close(gb.cpu(), torch.zeros((7,)))

  def test_aot_autograd_saves_no_logits_tensor(self):
    n, d, v = 12, 8, 31
    x = torch.randn((n, d), dtype=torch.bfloat16, device=self.device)
    w = torch.randn((v, d), dtype=torch.bfloat16, device=self.device)
    b = torch.randn((v,), dtype=torch.bfloat16, device=self.device)
    t = torch.randint(0, v, (n,), dtype=torch.int64, device=self.device)
    x.requires_grad_(True)
    w.requires_grad_(True)
    b.requires_grad_(True)

    fw_targets = []
    bw_targets = []
    fw_output_shapes = []

    def make_recorder(sink, record_outputs: bool):
      def compiler(gm, example_inputs):
        del example_inputs
        sink.extend(
            node.target for node in gm.graph.nodes if node.op == "call_function"
        )
        if record_outputs:
          out_node = next(n for n in gm.graph.nodes if n.op == "output")
          for arg in out_node.args[0]:
            if hasattr(arg, "meta") and "val" in arg.meta:
              val = arg.meta["val"]
              if isinstance(val, torch.Tensor):
                fw_output_shapes.append(tuple(val.shape))
        return functorch_aot.make_boxed_func(gm.forward)

      return compiler

    torch._dynamo.reset()
    capture_backend = dynamo_common.aot_autograd(
        fw_compiler=make_recorder(fw_targets, record_outputs=True),
        bw_compiler=make_recorder(bw_targets, record_outputs=False),
    )

    def fn(x_in, w_in, b_in, t_in):
      ce, ent, lse = torch.ops.tpu._linear_cross_entropy(
          x_in,
          w_in,
          t_in,
          b_in,
          0.7,
          30.0,
          -100,
          True,
          True,
          4,
          torch.float32,
      )
      return ce.mean() - 0.01 * ent.mean() + 1e-4 * lse.square().mean()

    traced_fn = torch.compile(fn, backend=capture_backend, fullgraph=True)
    traced_fn(x, w, b, t).backward()

    self.assertNotIn(torch.ops.aten.mm.default, fw_targets + bw_targets)
    self.assertNotIn(torch.ops.aten.addmm.default, fw_targets + bw_targets)
    self.assertNotIn((n, v), fw_output_shapes)
    self.assertEqual(
        fw_targets.count(torch.ops.tpu._linear_cross_entropy.default),
        1,
    )
    self.assertEqual(
        bw_targets.count(torch.ops.tpu._linear_cross_entropy_backward.default),
        1,
    )

  @parameterized.named_parameters(
      ("1d_eager", (), False, False, False),
      ("2d_defaults_eager", (7,), True, False, False),
      ("3d_compiled_all_outputs", (2, 5), True, True, True),
  )
  def test_public_api_nd_shapes_defaults_and_optional_none(
      self,
      leading_shape: tuple[int, ...],
      return_entropy: bool,
      return_lse: bool,
      use_compile: bool,
  ):
    d, v = 6, 13
    x_2d, w_cpu, b_cpu, t_1d = self._make_inputs(
        math.prod(leading_shape), d, v, dtype=torch.bfloat16
    )
    self._check_parity(
        x_2d.reshape(*leading_shape, d),
        w_cpu,
        b_cpu,
        t_1d.reshape(leading_shape),
        temperature=0.7,
        logit_softcap=30.0,
        return_entropy=return_entropy,
        return_lse=return_lse,
        chunk_size=None,
        acc_dtype=None,
        use_compile=use_compile,
        use_public_api=True,
        loss_fn=lambda ce, ent, lse, _dev: (
            ce.sum()
            - (0.1 * ent.sum() if ent is not None else 0.0)
            + (0.05 * lse.square().sum() if lse is not None else 0.0)
        ),
    )


if __name__ == "__main__":
  absltest.main()
