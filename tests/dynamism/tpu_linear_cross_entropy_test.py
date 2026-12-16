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

"""Tests for bounded-dynamic chunked tpu::_linear_cross_entropy on TPU."""

from collections.abc import Mapping, Sequence
from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch._dynamo import testing as dynamo_testing
from torch.nn import functional as F
from torch_tpu._internal import testing as tt_testing
from torch_tpu._internal.utils import test_utils as utils
from tests import seed_test_utils


def _reference_tpu_lce(
    x: torch.Tensor,
    w: torch.Tensor,
    t: torch.Tensor,
    b: torch.Tensor,
    *,
    temperature: float = 1.0,
    logit_softcap: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  if x.shape[0] == 0:
    zero = x.sum() * 0.0 + w.sum() * 0.0 + b.sum() * 0.0
    empty = torch.zeros((0,), dtype=torch.float32, device=x.device) + zero.to(
        torch.float32
    )
    return empty, empty.clone(), empty.clone()
  logits = F.linear(
      x.to(torch.float64), w.to(torch.float64), b.to(torch.float64)
  )
  if logit_softcap is not None:
    logits = logit_softcap * torch.tanh(logits / logit_softcap)
  if temperature != 1.0:
    logits = logits / temperature
  lse = torch.logsumexp(logits, dim=-1)
  log_p = F.log_softmax(logits, dim=-1)
  t64 = t.to(torch.int64)
  active = t64 != -100
  safe_t = torch.where(active, t64, 0)
  loss = torch.where(
      active, -log_p.gather(1, safe_t.unsqueeze(1)).squeeze(1), 0.0
  )
  probs = F.softmax(logits, dim=-1)
  entropy = -torch.where(probs == 0.0, 0.0, probs * log_p).sum(dim=-1)
  return (
      loss.to(torch.float32),
      entropy.to(torch.float32),
      lse.to(torch.float32),
  )


class DynamicTpuLinearCrossEntropyTest(seed_test_utils.RepeatableTest):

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
      dtype: torch.dtype = torch.float32,
      target_dtype: torch.dtype = torch.int64,
      seed: int = 0,
  ):
    gen = torch.Generator().manual_seed(seed)
    x = (torch.randn((n, d), generator=gen, dtype=torch.float32) * 0.25).to(
        dtype
    )
    w = (torch.randn((v, d), generator=gen, dtype=torch.float32) * 0.25).to(
        dtype
    )
    b = (torch.randn((v,), generator=gen, dtype=torch.float32) * 0.25).to(dtype)
    t = torch.randint(0, v, (n,), generator=gen, dtype=target_dtype)
    if n >= 2:
      t[0] = -100
    return x, w, b, t

  @parameterized.named_parameters(
      ("dyn_n_f32", "n", torch.float32, torch.int64),
      ("dyn_d_f32", "d", torch.float32, torch.int64),
      ("dyn_v_f32", "v", torch.float32, torch.int32),
      ("dyn_ndv_f32", "ndv", torch.float32, torch.int64),
      ("dyn_ndv_bf16", "ndv", torch.bfloat16, torch.int64),
      ("dyn_ndv_f16", "ndv", torch.float16, torch.int64),
  )
  def test_dynamic_dims(
      self,
      axis: str,
      dtype: torch.dtype,
      target_dtype: torch.dtype,
  ):
    def fn(x, w, t, b):
      return torch.ops.tpu._linear_cross_entropy(
          x, w, t, b, 0.7, 30.0, -100, True, True, 4, torch.float32
      )

    compile_counter = dynamo_testing.CompileCounterWithBackend("tpu")
    compiled = torch.compile(fn, backend=compile_counter, fullgraph=True)
    shapes = {
        "n": [(n, 8, 12) for n in (6, 7, 3, 13)],
        "d": [(7, d, 10) for d in (5, 9, 3, 12)],
        "v": [(7, 6, v) for v in (5, 11, 4, 14)],
        "ndv": [(6, 5, 8), (11, 9, 13), (3, 4, 6), (9, 7, 11)],
    }[axis]
    tol = 1e-2 if dtype == torch.float32 else 5e-2

    for step, (n, d, v) in enumerate(shapes):
      with self.subTest(n=n, d=d, v=v):
        x_cpu, w_cpu, b_cpu, t_cpu = self._make_inputs(
            n, d, v, dtype=dtype, target_dtype=target_dtype, seed=step
        )
        g_loss = torch.linspace(0.4, 1.3, n, dtype=torch.float32)
        g_ent = torch.linspace(-0.4, 0.6, n, dtype=torch.float32)
        g_lse = torch.linspace(0.2, -0.3, n, dtype=torch.float32)

        x_ref = x_cpu.clone().requires_grad_(True)
        w_ref = w_cpu.clone().requires_grad_(True)
        b_ref = b_cpu.clone().requires_grad_(True)
        loss_ref, ent_ref, lse_ref = _reference_tpu_lce(
            x_ref,
            w_ref,
            t_cpu,
            b_ref,
            temperature=0.7,
            logit_softcap=30.0,
        )
        (
            (loss_ref * g_loss).sum()
            + (ent_ref * g_ent).sum()
            + (lse_ref * g_lse).sum()
        ).backward()

        x_tpu = x_cpu.to(self.device).detach().requires_grad_(True)
        w_tpu = w_cpu.to(self.device).detach().requires_grad_(True)
        b_tpu = b_cpu.to(self.device).detach().requires_grad_(True)
        t_tpu = t_cpu.to(self.device)
        if "n" in axis:
          torch._dynamo.mark_dynamic(x_tpu, 0, min=2, max=16)
          torch._dynamo.mark_dynamic(t_tpu, 0, min=2, max=16)
        if "d" in axis:
          torch._dynamo.mark_dynamic(x_tpu, 1, min=2, max=16)
          torch._dynamo.mark_dynamic(w_tpu, 1, min=2, max=16)
        if "v" in axis:
          torch._dynamo.mark_dynamic(w_tpu, 0, min=2, max=16)
          torch._dynamo.mark_dynamic(b_tpu, 0, min=2, max=16)

        loss_tpu, ent_tpu, lse_tpu = compiled(x_tpu, w_tpu, t_tpu, b_tpu)
        (
            (loss_tpu * g_loss.to(self.device)).sum()
            + (ent_tpu * g_ent.to(self.device)).sum()
            + (lse_tpu * g_lse.to(self.device)).sum()
        ).backward()

        utils.assert_close(loss_tpu.cpu(), loss_ref, rtol=tol, atol=tol)
        utils.assert_close(ent_tpu.cpu(), ent_ref, rtol=tol, atol=tol)
        utils.assert_close(lse_tpu.cpu(), lse_ref, rtol=tol, atol=tol)
        utils.assert_close(x_tpu.grad.cpu(), x_ref.grad, rtol=tol, atol=tol)
        utils.assert_close(w_tpu.grad.cpu(), w_ref.grad, rtol=tol, atol=tol)
        utils.assert_close(b_tpu.grad.cpu(), b_ref.grad, rtol=tol, atol=tol)

    self.assertEqual(compile_counter.frame_count, 1)

  def test_dynamic_runtime_zero_batch(self):
    # Test forward and backward with internal dynamic slicing `x_all[3:]` so
    # graph inputs stay nonzero while `N_runtime` drops to 0 at `total_rows=3`
    # (mirrors `linear_cross_entropy_test.py` for separate fwd/bwd graphs).
    def fwd_fn(x_all, w, t_all, b):
      return torch.ops.tpu._linear_cross_entropy(
          x_all[3:],
          w,
          t_all[3:],
          b,
          1.0,
          20.0,
          -100,
          True,
          True,
          4,
          torch.float32,
      )

    def bwd_fn(g_all, x_all, w, t_all, b):
      return torch.ops.tpu._linear_cross_entropy_backward(
          g_all[3:],
          g_all[3:],
          g_all[3:],
          x_all[3:],
          w,
          t_all[3:],
          b,
          1.0,
          20.0,
          -100,
          4,
          torch.float32,
          True,
          True,
          True,
      )

    d, v = 6, 8
    with torch.fx.experimental._config.patch(backed_size_oblivious=True):  # pylint: disable=protected-access
      fwd_counter = dynamo_testing.CompileCounterWithBackend("tpu")
      bwd_counter = dynamo_testing.CompileCounterWithBackend("tpu")
      compiled_fwd = torch.compile(fwd_fn, backend=fwd_counter, fullgraph=True)
      compiled_bwd = torch.compile(bwd_fn, backend=bwd_counter, fullgraph=True)
      # Compile at M=10 (N_runtime=7), then reuse at M=3 (N_runtime=0).
      for step, total_rows in enumerate((10, 3)):
        with self.subTest(total_rows=total_rows):
          x_cpu, w_cpu, b_cpu, t_cpu = self._make_inputs(
              total_rows, d, v, seed=step + 30
          )
          g_cpu = torch.ones((total_rows,), dtype=torch.float32)
          x_ref = x_cpu[3:].clone().requires_grad_(True)
          w_ref = w_cpu.clone().requires_grad_(True)
          b_ref = b_cpu.clone().requires_grad_(True)
          loss_ref, ent_ref, lse_ref = _reference_tpu_lce(
              x_ref, w_ref, t_cpu[3:], b_ref, logit_softcap=20.0
          )
          (loss_ref.sum() + ent_ref.sum() + lse_ref.sum()).backward()

          x_tpu = x_cpu.to(self.device)
          w_tpu = w_cpu.to(self.device)
          b_tpu = b_cpu.to(self.device)
          t_tpu = t_cpu.to(self.device)
          g_tpu = g_cpu.to(self.device)
          torch._dynamo.mark_dynamic(x_tpu, 0, min=3, max=16)
          torch._dynamo.mark_dynamic(t_tpu, 0, min=3, max=16)
          torch._dynamo.mark_dynamic(g_tpu, 0, min=3, max=16)

          loss_tpu, ent_tpu, lse_tpu = compiled_fwd(x_tpu, w_tpu, t_tpu, b_tpu)
          gx_tpu, gw_tpu, gb_tpu = compiled_bwd(
              g_tpu, x_tpu, w_tpu, t_tpu, b_tpu
          )

          self.assertEqual(loss_tpu.shape, loss_ref.shape)
          self.assertEqual(gx_tpu.shape, x_ref.grad.shape)
          utils.assert_close(loss_tpu.cpu(), loss_ref, rtol=1e-2, atol=1e-2)
          utils.assert_close(ent_tpu.cpu(), ent_ref, rtol=1e-2, atol=1e-2)
          utils.assert_close(lse_tpu.cpu(), lse_ref, rtol=1e-2, atol=1e-2)
          utils.assert_close(gx_tpu.cpu(), x_ref.grad, rtol=1e-2, atol=1e-2)
          utils.assert_close(gw_tpu.cpu(), w_ref.grad, rtol=1e-2, atol=1e-2)
          utils.assert_close(gb_tpu.cpu(), b_ref.grad, rtol=1e-2, atol=1e-2)
      self.assertEqual(fwd_counter.frame_count, 1)
      self.assertEqual(bwd_counter.frame_count, 1)

  @parameterized.named_parameters(
      dict(
          testcase_name="unequal_n_bounds_x_gt_t",
          shapes=[(6, 8, 12), (9, 8, 12), (4, 8, 12)],
          marks={"x": (0, 2, 18), "t": (0, 2, 12)},
      ),
      dict(
          testcase_name="unequal_d_bounds_x_lt_w",
          shapes=[(7, 5, 10), (7, 9, 10), (7, 4, 10)],
          marks={"x": (1, 2, 12), "w": (1, 2, 16)},
      ),
      dict(
          testcase_name="unequal_v_bounds_w_gt_b",
          shapes=[(7, 6, 5), (7, 6, 9), (7, 6, 4)],
          marks={"w": (0, 2, 16), "b": (0, 2, 12)},
          bias_requires_grad=False,
      ),
      dict(
          testcase_name="dyn_x_static_t",
          shapes=[(6, 8, 12)],
          marks={"x": (0, 2, 18)},
      ),
  )
  def test_mismatched_static_and_dynamic_bounds(
      self,
      shapes: Sequence[tuple[int, int, int]],
      marks: Mapping[str, tuple[int, int, int]],
      bias_requires_grad: bool = True,
  ):
    def fn(x, w, t, b):
      return torch.ops.tpu._linear_cross_entropy(
          x, w, t, b, 1.0, None, -100, True, True, 4, torch.float32
      )

    compile_counter = dynamo_testing.CompileCounterWithBackend("tpu")
    compiled = torch.compile(fn, backend=compile_counter, fullgraph=True)

    for step, (n, d, v) in enumerate(shapes):
      with self.subTest(n=n, d=d, v=v):
        x_cpu, w_cpu, b_cpu, t_cpu = self._make_inputs(n, d, v, seed=step + 100)
        x_ref = x_cpu.clone().requires_grad_(True)
        w_ref = w_cpu.clone().requires_grad_(True)
        b_ref = b_cpu.clone().requires_grad_(bias_requires_grad)
        loss_ref, ent_ref, lse_ref = _reference_tpu_lce(
            x_ref, w_ref, t_cpu, b_ref
        )
        (loss_ref.sum() + ent_ref.sum() + lse_ref.sum()).backward()

        x_tpu = x_cpu.to(self.device).detach().requires_grad_(True)
        w_tpu = w_cpu.to(self.device).detach().requires_grad_(True)
        b_tpu = (
            b_cpu.to(self.device).detach().requires_grad_(bias_requires_grad)
        )
        t_tpu = t_cpu.to(self.device)
        tensors = {"x": x_tpu, "w": w_tpu, "b": b_tpu, "t": t_tpu}
        for name, (dim, min_val, max_val) in marks.items():
          torch._dynamo.mark_dynamic(
              tensors[name], dim, min=min_val, max=max_val
          )

        loss_tpu, ent_tpu, lse_tpu = compiled(x_tpu, w_tpu, t_tpu, b_tpu)
        (loss_tpu.sum() + ent_tpu.sum() + lse_tpu.sum()).backward()

        utils.assert_close(loss_tpu.cpu(), loss_ref, rtol=1e-2, atol=1e-2)
        utils.assert_close(ent_tpu.cpu(), ent_ref, rtol=1e-2, atol=1e-2)
        utils.assert_close(lse_tpu.cpu(), lse_ref, rtol=1e-2, atol=1e-2)
        utils.assert_close(x_tpu.grad.cpu(), x_ref.grad, rtol=1e-2, atol=1e-2)
        utils.assert_close(w_tpu.grad.cpu(), w_ref.grad, rtol=1e-2, atol=1e-2)
        if bias_requires_grad:
          utils.assert_close(b_tpu.grad.cpu(), b_ref.grad, rtol=1e-2, atol=1e-2)

    self.assertEqual(compile_counter.frame_count, 1)

  def test_symbolic_chunk_size(self):
    def fn(x, w, t, b):
      chunk_size = x.shape[0] // 2
      return torch.ops.tpu._linear_cross_entropy(
          x, w, t, b, 0.7, 30.0, -100, True, True, chunk_size, torch.float32
      )

    compile_counter = dynamo_testing.CompileCounterWithBackend("tpu")
    compiled = torch.compile(fn, backend=compile_counter, fullgraph=True)

    for step, n in enumerate((6, 10, 4, 14)):
      with self.subTest(n=n):
        x_cpu, w_cpu, b_cpu, t_cpu = self._make_inputs(n, 8, 12, seed=step + 50)
        x_ref = x_cpu.clone().requires_grad_(True)
        w_ref = w_cpu.clone().requires_grad_(True)
        b_ref = b_cpu.clone().requires_grad_(True)
        loss_ref, ent_ref, lse_ref = _reference_tpu_lce(
            x_ref,
            w_ref,
            t_cpu,
            b_ref,
            temperature=0.7,
            logit_softcap=30.0,
        )
        (loss_ref.sum() - 0.1 * ent_ref.sum() + 0.05 * lse_ref.sum()).backward()

        x_tpu = x_cpu.to(self.device).detach().requires_grad_(True)
        w_tpu = w_cpu.to(self.device).detach().requires_grad_(True)
        b_tpu = b_cpu.to(self.device).detach().requires_grad_(True)
        t_tpu = t_cpu.to(self.device)
        torch._dynamo.mark_dynamic(x_tpu, 0, min=2, max=16)
        torch._dynamo.mark_dynamic(t_tpu, 0, min=2, max=16)

        loss_tpu, ent_tpu, lse_tpu = compiled(x_tpu, w_tpu, t_tpu, b_tpu)
        (loss_tpu.sum() - 0.1 * ent_tpu.sum() + 0.05 * lse_tpu.sum()).backward()

        utils.assert_close(loss_tpu.cpu(), loss_ref, rtol=1e-2, atol=1e-2)
        utils.assert_close(ent_tpu.cpu(), ent_ref, rtol=1e-2, atol=1e-2)
        utils.assert_close(lse_tpu.cpu(), lse_ref, rtol=1e-2, atol=1e-2)
        utils.assert_close(x_tpu.grad.cpu(), x_ref.grad, rtol=1e-2, atol=1e-2)
        utils.assert_close(w_tpu.grad.cpu(), w_ref.grad, rtol=1e-2, atol=1e-2)
        utils.assert_close(b_tpu.grad.cpu(), b_ref.grad, rtol=1e-2, atol=1e-2)

    self.assertEqual(compile_counter.frame_count, 1)


if __name__ == "__main__":
  absltest.main()
