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

"""Tests for bounded-dynamic chunked linear_cross_entropy on TPU."""

from collections.abc import Mapping, Sequence
import importlib
from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch._dynamo import testing as dynamo_testing
from torch_tpu._internal import testing as tt_testing
from torch_tpu._internal.utils import test_utils as utils
from tests import seed_test_utils

if utils.get_torch_version() >= (2, 14) and hasattr(
    torch.nn, "LinearCrossEntropyOptions"
):
  importlib.import_module("torch.nn.modules.linear_cross_entropy")


@utils.skip_if_torch_lt((2, 14), require_attr="nn.LinearCrossEntropyOptions")
class DynamicLinearCrossEntropyTest(seed_test_utils.RepeatableTest):

  def setUp(self):
    super().setUp()
    if not torch.accelerator.is_available():
      self.skipTest("TPU accelerator not available in this test environment.")
    tt_testing.reset_eager_state()
    self.device = torch.accelerator.current_accelerator()

  def _make_inputs(self, n: int, d: int, c: int, *, is_prob: bool, seed: int):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn((n, d), generator=gen, dtype=torch.float32) * 0.25
    w = torch.randn((c, d), generator=gen, dtype=torch.float32) * 0.25
    b = torch.randn((c,), generator=gen, dtype=torch.float32) * 0.25
    cw = torch.rand((c,), generator=gen, dtype=torch.float32) + 0.5
    if is_prob:
      t = torch.softmax(
          torch.randn((n, c), generator=gen, dtype=torch.float32), dim=1
      )
    else:
      t = torch.randint(0, c, (n,), generator=gen, dtype=torch.int64)
      if n >= 2:
        t[0] = -100
    return x, w, b, cw, t

  @parameterized.named_parameters(
      ("n_index_mean", "n", "mean", False),
      ("n_index_sum", "n", "sum", False),
      ("n_index_none", "n", "none", False),
      ("n_prob_mean", "n", "mean", True),
      ("n_prob_none", "n", "none", True),
      ("d_index_mean", "d", "mean", False),
      ("d_index_none", "d", "none", False),
      ("c_index_mean", "c", "mean", False),
      ("c_prob_none", "c", "none", True),
  )
  def test_linear_cross_entropy_dynamic_dims(
      self, axis: str, reduction: str, is_prob: bool
  ):
    if is_prob and reduction == "none" and utils.get_torch_version() < (2, 15):
      self.skipTest(
          "Chunked probability targets with reduction='none' require PyTorch"
          " >= 2.15."
      )
    options = torch.nn.LinearCrossEntropyOptions(
        batch_chunk_size=4 if axis == "n" else 3, allow_retain_graph=True
    )

    def fn(x, w, t, b, cw):
      return torch.nn.functional.linear_cross_entropy(
          x,
          w,
          t,
          linear_bias=b,
          weight=cw,
          reduction=reduction,
          options=options,
      )

    compile_counter = dynamo_testing.CompileCounterWithBackend("tpu")
    compiled = torch.compile(fn, backend=compile_counter, fullgraph=True)
    shapes = {
        "n": [(n, 8, 12) for n in (6, 7, 3, 13)],
        "d": [(7, d, 10) for d in (5, 9, 3, 12)],
        "c": [(7, 6, c) for c in (5, 11, 4, 14)],
    }[axis]

    for step, (n, d, c) in enumerate(shapes):
      with self.subTest(n=n, d=d, c=c):
        x_cpu, w_cpu, b_cpu, cw_cpu, t_cpu = self._make_inputs(
            n, d, c, is_prob=is_prob, seed=step
        )
        grad_out_cpu = (
            torch.linspace(0.5, 1.5, n, dtype=torch.float32)
            if reduction == "none"
            else torch.tensor(1.25, dtype=torch.float32)
        )
        x_ref = x_cpu.clone().requires_grad_(True)
        w_ref = w_cpu.clone().requires_grad_(True)
        b_ref = b_cpu.clone().requires_grad_(True)
        loss_ref = torch.nn.functional.linear_cross_entropy(
            x_ref,
            w_ref,
            t_cpu,
            linear_bias=b_ref,
            weight=cw_cpu,
            reduction=reduction,
            options=None,
        )
        loss_ref.backward(grad_out_cpu)

        x_tpu = x_cpu.to(self.device).detach().requires_grad_(True)
        w_tpu = w_cpu.to(self.device).detach().requires_grad_(True)
        b_tpu = b_cpu.to(self.device).detach().requires_grad_(True)
        cw_tpu = cw_cpu.to(self.device)
        t_tpu = t_cpu.to(self.device)
        if axis == "n":
          torch._dynamo.mark_dynamic(x_tpu, 0, min=2, max=16)
          torch._dynamo.mark_dynamic(t_tpu, 0, min=2, max=16)
        elif axis == "d":
          torch._dynamo.mark_dynamic(x_tpu, 1, min=2, max=16)
          torch._dynamo.mark_dynamic(w_tpu, 1, min=2, max=16)
        else:
          torch._dynamo.mark_dynamic(w_tpu, 0, min=2, max=16)
          torch._dynamo.mark_dynamic(b_tpu, 0, min=2, max=16)
          torch._dynamo.mark_dynamic(cw_tpu, 0, min=2, max=16)
          if is_prob:
            torch._dynamo.mark_dynamic(t_tpu, 1, min=2, max=16)

        loss_tpu = compiled(x_tpu, w_tpu, t_tpu, b_tpu, cw_tpu)
        loss_tpu.backward(grad_out_cpu.to(self.device))
        utils.assert_close(loss_tpu.cpu(), loss_ref, rtol=1e-2, atol=1e-2)
        utils.assert_close(x_tpu.grad.cpu(), x_ref.grad, rtol=1e-2, atol=1e-2)
        utils.assert_close(w_tpu.grad.cpu(), w_ref.grad, rtol=1e-2, atol=1e-2)
        utils.assert_close(b_tpu.grad.cpu(), b_ref.grad, rtol=1e-2, atol=1e-2)

    self.assertEqual(compile_counter.frame_count, 1)

  @parameterized.named_parameters(
      ("mean", "mean"),
      ("sum", "sum"),
      ("none", "none"),
  )
  def test_linear_cross_entropy_dynamic_runtime_zero_batch(
      self, reduction: str
  ):
    options = torch.nn.LinearCrossEntropyOptions(
        batch_chunk_size=4, allow_retain_graph=True
    )

    def fn(x_all, w, t_all, b):
      return torch.nn.functional.linear_cross_entropy(
          x_all[3:],
          w,
          t_all[3:],
          linear_bias=b,
          reduction=reduction,
          options=options,
      )

    d, c = 6, 8
    need_grad = reduction != "none"
    with torch.fx.experimental._config.patch(backed_size_oblivious=True):  # pylint: disable=protected-access
      compile_counter = dynamo_testing.CompileCounterWithBackend("tpu")
      compiled = torch.compile(fn, backend=compile_counter, fullgraph=True)
      # Compile at M=10 (N_runtime=7), then reuse at M=3 (N_runtime=0).
      for step, total_rows in enumerate((10, 3)):
        with self.subTest(total_rows=total_rows):
          x_cpu, w_cpu, b_cpu, _, t_cpu = self._make_inputs(
              total_rows, d, c, is_prob=False, seed=step + 30
          )
          w_ref = w_cpu.clone().requires_grad_(need_grad)
          b_ref = b_cpu.clone().requires_grad_(need_grad)
          loss_ref = torch.nn.functional.linear_cross_entropy(
              x_cpu[3:],
              w_ref,
              t_cpu[3:],
              linear_bias=b_ref,
              reduction=reduction,
              options=None,
          )
          x_tpu = x_cpu.to(self.device)
          w_tpu = w_cpu.to(self.device).detach().requires_grad_(need_grad)
          b_tpu = b_cpu.to(self.device).detach().requires_grad_(need_grad)
          t_tpu = t_cpu.to(self.device)
          torch._dynamo.mark_dynamic(x_tpu, 0, min=3, max=16)
          torch._dynamo.mark_dynamic(t_tpu, 0, min=3, max=16)
          loss_tpu = compiled(x_tpu, w_tpu, t_tpu, b_tpu)
          if need_grad:
            loss_ref.backward()
            loss_tpu.backward()
          self.assertEqual(loss_tpu.shape, loss_ref.shape)
          utils.assert_close(loss_tpu.cpu(), loss_ref, rtol=1e-2, atol=1e-2)
          if need_grad:
            utils.assert_close(
                w_tpu.grad.cpu(), w_ref.grad, rtol=1e-2, atol=1e-2
            )
            utils.assert_close(
                b_tpu.grad.cpu(), b_ref.grad, rtol=1e-2, atol=1e-2
            )
      self.assertEqual(compile_counter.frame_count, 1)

  @parameterized.named_parameters(
      dict(
          testcase_name="dyn_x_static_t_index_mean",
          reduction="mean",
          is_prob=False,
          shapes=[(6, 8, 12)],
          marks={"x": (0, 2, 18)},
          use_direct_op=False,
      ),
      dict(
          testcase_name="dyn_x_static_t_index_none",
          reduction="none",
          is_prob=False,
          shapes=[(6, 8, 12)],
          marks={"x": (0, 2, 18)},
          use_direct_op=False,
      ),
      dict(
          testcase_name="static_x_dyn_t_index_none",
          reduction="none",
          is_prob=False,
          shapes=[(6, 8, 12)],
          marks={"t": (0, 2, 18)},
          use_direct_op=False,
      ),
      dict(
          testcase_name="unequal_n_bounds_x_gt_t_index_none",
          reduction="none",
          is_prob=False,
          shapes=[(6, 8, 12), (9, 8, 12), (4, 8, 12)],
          marks={"x": (0, 2, 18), "t": (0, 2, 12)},
          use_direct_op=False,
      ),
      dict(
          testcase_name="unequal_n_bounds_x_lt_t_index_mean",
          reduction="mean",
          is_prob=False,
          shapes=[(6, 8, 12), (9, 8, 12), (4, 8, 12)],
          marks={"x": (0, 2, 12), "t": (0, 2, 18)},
          use_direct_op=False,
          # TODO(b/598116748): Remove once minimum libtpu >= 0.0.54.
          min_libtpu=(0, 0, 54),
      ),
      dict(
          testcase_name="static_w_dyn_cw_c_mean",
          reduction="mean",
          is_prob=False,
          shapes=[(7, 6, 10)],
          marks={"cw": (0, 2, 16)},
          use_direct_op=False,
      ),
      dict(
          testcase_name="unequal_c_w_cw_mean",
          reduction="mean",
          is_prob=False,
          shapes=[(7, 6, 5), (7, 6, 9), (7, 6, 4)],
          marks={"w": (0, 2, 16), "b": (0, 2, 16), "cw": (0, 2, 12)},
          use_direct_op=False,
      ),
      # Direct custom-op calls bypass F.linear_cross_entropy's Python shape
      # unification so D, bias/prob C, and prob N bound mismatches reach the
      # TPU lowering directly.
      dict(
          testcase_name="dyn_x_static_w_d_mean",
          reduction="mean",
          is_prob=False,
          shapes=[(7, 6, 10)],
          marks={"x": (1, 2, 16)},
          use_direct_op=True,
      ),
      dict(
          testcase_name="static_x_dyn_w_d_mean",
          reduction="mean",
          is_prob=False,
          shapes=[(7, 6, 10)],
          marks={"w": (1, 2, 16)},
          use_direct_op=True,
      ),
      dict(
          testcase_name="unequal_d_bounds_x_gt_w_mean",
          reduction="mean",
          is_prob=False,
          shapes=[(7, 5, 10), (7, 9, 10), (7, 4, 10)],
          marks={"x": (1, 2, 16), "w": (1, 2, 12)},
          use_direct_op=True,
      ),
      dict(
          testcase_name="unequal_d_bounds_x_lt_w_none",
          reduction="none",
          is_prob=False,
          shapes=[(7, 5, 10), (7, 9, 10), (7, 4, 10)],
          marks={"x": (1, 2, 12), "w": (1, 2, 16)},
          use_direct_op=True,
      ),
      dict(
          testcase_name="unequal_n_bounds_x_lt_t_prob_none",
          reduction="none",
          is_prob=True,
          shapes=[(6, 8, 12), (9, 8, 12), (4, 8, 12)],
          marks={"x": (0, 2, 12), "t": (0, 2, 18)},
          use_direct_op=True,
      ),
      dict(
          testcase_name="unequal_c_bounds_prob_mean",
          reduction="mean",
          is_prob=True,
          shapes=[(7, 6, 5), (7, 6, 9), (7, 6, 4)],
          marks={
              "w": (0, 2, 14),
              "b": (0, 2, 12),
              "cw": (0, 2, 10),
              "t": (1, 2, 18),
          },
          use_direct_op=True,
      ),
      dict(
          testcase_name="dyn_w_static_b_cw_c_prob_none",
          reduction="none",
          is_prob=True,
          shapes=[(7, 6, 10)],
          marks={"w": (0, 2, 16)},
          use_direct_op=True,
          bias_requires_grad=False,
      ),
  )
  def test_linear_cross_entropy_mismatched_static_and_dynamic_bounds(
      self,
      reduction: str,
      is_prob: bool,
      shapes: Sequence[tuple[int, int, int]],
      marks: Mapping[str, tuple[int, int, int]],
      use_direct_op: bool,
      bias_requires_grad: bool = True,
      min_libtpu: tuple[int, ...] | None = None,
  ):
    if is_prob and reduction == "none" and utils.get_torch_version() < (2, 15):
      self.skipTest(
          "Chunked probability targets with reduction='none' require PyTorch"
          " >= 2.15."
      )
    if (
        min_libtpu is not None
        and (libtpu_ver := utils.libtpu_version()) is not None
        and libtpu_ver < min_libtpu
    ):
      self.skipTest(
          f"Requires libtpu >= {'.'.join(map(str, min_libtpu))} for in-graph"
          " PadRealToStatic."
      )
    options = torch.nn.LinearCrossEntropyOptions(
        batch_chunk_size=4, allow_retain_graph=True
    )

    if use_direct_op and reduction != "none":

      def fn(x, w, t, b, cw):
        return torch.ops.torch_nn._linear_cross_entropy_batch_chunked(  # pylint: disable=protected-access
            x,
            w,
            t,
            b,
            cw,
            reduction,
            -100,
            0.0,
            4,
            "compact",
            torch.float32,
            True,
            True,
            True,
            True,
        )

    elif use_direct_op:

      def fn(x, w, t, b, cw):
        return torch.ops.torch_nn._linear_cross_entropy_batch_chunked_no_reduction(  # pylint: disable=protected-access
            x,
            w,
            t,
            b,
            cw,
            -100,
            4,
            "compact",
            torch.float32,
        )

    else:

      def fn(x, w, t, b, cw):
        return torch.nn.functional.linear_cross_entropy(
            x,
            w,
            t,
            linear_bias=b,
            weight=cw,
            reduction=reduction,
            options=options,
        )

    compile_counter = dynamo_testing.CompileCounterWithBackend("tpu")
    compiled = torch.compile(fn, backend=compile_counter, fullgraph=True)

    for step, (n, d, c) in enumerate(shapes):
      with self.subTest(n=n, d=d, c=c):
        x_cpu, w_cpu, b_cpu, cw_cpu, t_cpu = self._make_inputs(
            n, d, c, is_prob=is_prob, seed=step + 100
        )
        grad_out_cpu = (
            torch.linspace(0.5, 1.5, n, dtype=torch.float32)
            if reduction == "none"
            else torch.tensor(
                1.0 if use_direct_op else 1.25, dtype=torch.float32
            )
        )
        x_ref = x_cpu.clone().requires_grad_(True)
        w_ref = w_cpu.clone().requires_grad_(True)
        b_ref = b_cpu.clone().requires_grad_(True)
        loss_ref = torch.nn.functional.linear_cross_entropy(
            x_ref,
            w_ref,
            t_cpu,
            linear_bias=b_ref,
            weight=cw_cpu,
            reduction=reduction,
            options=None,
        )
        loss_ref.backward(grad_out_cpu)

        need_autograd = not (use_direct_op and reduction != "none")
        x_tpu = x_cpu.to(self.device).detach().requires_grad_(need_autograd)
        w_tpu = w_cpu.to(self.device).detach().requires_grad_(need_autograd)
        b_tpu = (
            b_cpu.to(self.device)
            .detach()
            .requires_grad_(need_autograd and bias_requires_grad)
        )
        cw_tpu = cw_cpu.to(self.device)
        t_tpu = t_cpu.to(self.device)
        tensors = {
            "x": x_tpu,
            "w": w_tpu,
            "b": b_tpu,
            "cw": cw_tpu,
            "t": t_tpu,
        }
        for name, (dim, min_val, max_val) in marks.items():
          torch._dynamo.mark_dynamic(
              tensors[name], dim, min=min_val, max=max_val
          )

        if use_direct_op and reduction != "none":
          loss_tpu, gx_tpu, gw_tpu, gb_tpu = compiled(
              x_tpu, w_tpu, t_tpu, b_tpu, cw_tpu
          )
        else:
          loss_tpu = compiled(x_tpu, w_tpu, t_tpu, b_tpu, cw_tpu)
          loss_tpu.backward(grad_out_cpu.to(self.device))
          gx_tpu, gw_tpu, gb_tpu = x_tpu.grad, w_tpu.grad, b_tpu.grad
        self.assertEqual(loss_tpu.shape, loss_ref.shape)
        self.assertEqual(gx_tpu.shape, x_ref.grad.shape)
        self.assertEqual(gw_tpu.shape, w_ref.grad.shape)
        utils.assert_close(loss_tpu.cpu(), loss_ref, rtol=1e-2, atol=1e-2)
        utils.assert_close(gx_tpu.cpu(), x_ref.grad, rtol=1e-2, atol=1e-2)
        utils.assert_close(gw_tpu.cpu(), w_ref.grad, rtol=1e-2, atol=1e-2)
        if bias_requires_grad:
          self.assertEqual(gb_tpu.shape, b_ref.grad.shape)
          utils.assert_close(gb_tpu.cpu(), b_ref.grad, rtol=1e-2, atol=1e-2)

    self.assertEqual(compile_counter.frame_count, 1)

  @parameterized.named_parameters(
      ("bf16_mean", "mean"),
      ("bf16_none", "none"),
  )
  @utils.skip_if_msan(
      "b/507536079: 3p py/torch MSan use-of-uninitialized-value in"
      " reduced_float_type_copy."
  )
  def test_linear_cross_entropy_dynamic_mixed_bias_and_weight_dtypes(
      self, reduction: str
  ):
    """Tests bounded-dynamic C/N with bfloat16 inputs and float32 bias/weight."""
    options = torch.nn.LinearCrossEntropyOptions(
        batch_chunk_size=3, allow_retain_graph=True
    )

    def fn(x, w, t, b, cw):
      return torch.nn.functional.linear_cross_entropy(
          x,
          w,
          t,
          linear_bias=b,
          weight=cw,
          reduction=reduction,
          options=options,
      )

    compile_counter = dynamo_testing.CompileCounterWithBackend("tpu")
    compiled = torch.compile(fn, backend=compile_counter, fullgraph=True)

    for step, (n, d, c) in enumerate(((7, 8, 6), (5, 8, 12), (9, 8, 9))):
      with self.subTest(n=n, c=c):
        x_f32, w_f32, b_cpu, cw_cpu, t_cpu = self._make_inputs(
            n, d, c, is_prob=False, seed=step + 50
        )
        x_cpu = x_f32.to(torch.bfloat16)
        w_cpu = w_f32.to(torch.bfloat16)
        grad_out_cpu = (
            torch.linspace(0.5, 1.5, n, dtype=torch.bfloat16)
            if reduction == "none"
            else torch.tensor(1.0, dtype=torch.bfloat16)
        )
        x_ref = x_cpu.clone().requires_grad_(True)
        w_ref = w_cpu.clone().requires_grad_(True)
        b_ref = b_cpu.clone().requires_grad_(True)
        loss_ref = torch.nn.functional.linear_cross_entropy(
            x_ref,
            w_ref,
            t_cpu,
            linear_bias=b_ref,
            weight=cw_cpu,
            reduction=reduction,
            options=options,
        )
        loss_ref.backward(grad_out_cpu)

        x_tpu = x_cpu.to(self.device).detach().requires_grad_(True)
        w_tpu = w_cpu.to(self.device).detach().requires_grad_(True)
        b_tpu = b_cpu.to(self.device).detach().requires_grad_(True)
        cw_tpu = cw_cpu.to(self.device)
        t_tpu = t_cpu.to(self.device)
        torch._dynamo.mark_dynamic(x_tpu, 0, min=2, max=12)
        torch._dynamo.mark_dynamic(t_tpu, 0, min=2, max=12)
        torch._dynamo.mark_dynamic(w_tpu, 0, min=2, max=16)
        torch._dynamo.mark_dynamic(b_tpu, 0, min=2, max=16)
        torch._dynamo.mark_dynamic(cw_tpu, 0, min=2, max=16)

        loss_tpu = compiled(x_tpu, w_tpu, t_tpu, b_tpu, cw_tpu)
        loss_tpu.backward(grad_out_cpu.to(self.device))

        self.assertEqual(b_tpu.grad.dtype, torch.float32)
        utils.assert_close(loss_tpu.cpu(), loss_ref, rtol=3e-2, atol=3e-2)
        utils.assert_close(x_tpu.grad.cpu(), x_ref.grad, rtol=3e-2, atol=3e-2)
        utils.assert_close(w_tpu.grad.cpu(), w_ref.grad, rtol=3e-2, atol=3e-2)
        utils.assert_close(b_tpu.grad.cpu(), b_ref.grad, rtol=3e-2, atol=3e-2)

    self.assertEqual(compile_counter.frame_count, 1)

  def test_linear_cross_entropy_out_of_range_int64_targets_no_i32_aliasing(
      self,
  ):
    """Ensures out-of-range int64 targets never alias valid classes via i32."""
    x_cpu, w_cpu, b_cpu, cw_cpu, _ = self._make_inputs(
        4, 8, 6, is_prob=False, seed=99
    )

    def run_static(
        targets, *, use_weight: bool, reduction: str = "none", ignore_index=-100
    ):
      x = x_cpu.to(self.device).detach().requires_grad_(True)
      w = w_cpu.to(self.device).detach().requires_grad_(True)
      b = b_cpu.to(self.device).detach().requires_grad_(True)
      cw = cw_cpu.to(self.device) if use_weight else None
      loss = torch.nn.functional.linear_cross_entropy(
          x,
          w,
          targets.to(self.device),
          linear_bias=b,
          weight=cw,
          ignore_index=ignore_index,
          reduction=reduction,
          options=torch.nn.LinearCrossEntropyOptions(batch_chunk_size=2),
      )
      (loss.sum() if reduction == "none" else loss).backward()
      return loss.detach().cpu(), x.grad.cpu(), w.grad.cpu(), b.grad.cpu()

    t_wrapped = torch.tensor(
        [1, 1 << 32, (1 << 32) + 2, -(1 << 32)], dtype=torch.int64
    )
    t_oob = torch.tensor([1, -100, -100, -100], dtype=torch.int64)
    t_aliased = torch.tensor([1, 0, 2, 0], dtype=torch.int64)
    t_boundaries = torch.tensor(
        [1 << 31, -(1 << 63), (1 << 63) - 1, -(1 << 32) + 1], dtype=torch.int64
    )
    t_equal_c = torch.tensor([6, 6, -1, -1], dtype=torch.int64)

    for use_weight in (False, True):
      with self.subTest(use_weight=use_weight, reduction="none"):
        loss_wrapped, gx_wrapped, gw_wrapped, gb_wrapped = run_static(
            t_wrapped, use_weight=use_weight
        )
        loss_oob, gx_oob, gw_oob, gb_oob = run_static(
            t_oob, use_weight=use_weight
        )
        loss_aliased, _, _, _ = run_static(t_aliased, use_weight=use_weight)

        # Out-of-range targets produce zero loss and zero grad directly.
        self.assertTrue(torch.equal(loss_wrapped[1:], torch.zeros(3)))
        self.assertTrue(torch.equal(gx_wrapped[1:], torch.zeros(3, 8)))
        utils.assert_close(loss_wrapped, loss_oob, rtol=1e-4, atol=1e-4)
        utils.assert_close(gx_wrapped, gx_oob, rtol=1e-4, atol=1e-4)
        utils.assert_close(gw_wrapped, gw_oob, rtol=1e-4, atol=1e-4)
        utils.assert_close(gb_wrapped, gb_oob, rtol=1e-4, atol=1e-4)
        self.assertGreater(
            (loss_wrapped - loss_aliased).abs().max().item(), 1e-2
        )

        # Boundary int64 values and target == C must also yield zeros.
        for t_zero_cases in (t_boundaries, t_equal_c):
          loss_z, gx_z, _, _ = run_static(t_zero_cases, use_weight=use_weight)
          self.assertTrue(torch.equal(loss_z, torch.zeros(4)))
          self.assertTrue(torch.equal(gx_z, torch.zeros(4, 8)))

      for reduction in ("mean", "sum"):
        with self.subTest(use_weight=use_weight, reduction=reduction):
          loss_w, gx_w, gw_w, gb_w = run_static(
              t_wrapped, use_weight=use_weight, reduction=reduction
          )
          loss_o, gx_o, gw_o, gb_o = run_static(
              t_oob, use_weight=use_weight, reduction=reduction
          )
          utils.assert_close(loss_w, loss_o, rtol=1e-4, atol=1e-4)
          utils.assert_close(gx_w, gx_o, rtol=1e-4, atol=1e-4)
          utils.assert_close(gw_w, gw_o, rtol=1e-4, atol=1e-4)
          utils.assert_close(gb_w, gb_o, rtol=1e-4, atol=1e-4)

    # Custom ignore_index values (-1, 0, 1 << 32).
    for ignore_index, t_case, t_ref in (
        (-1, [1, -1, 1 << 32, -2], [1, -1, -1, -1]),
        (0, [1, 0, 1 << 32, -(1 << 32)], [1, 0, -1, -1]),
        (1 << 32, [1, 1 << 32, 2, -1], [1, 1 << 32, 2, 1 << 32]),
    ):
      with self.subTest(ignore_index=ignore_index):
        loss_c, gx_c, gw_c, gb_c = run_static(
            torch.tensor(t_case, dtype=torch.int64),
            use_weight=True,
            ignore_index=ignore_index,
        )
        loss_r, gx_r, gw_r, gb_r = run_static(
            torch.tensor(t_ref, dtype=torch.int64),
            use_weight=True,
            ignore_index=ignore_index,
        )
        utils.assert_close(loss_c, loss_r, rtol=1e-4, atol=1e-4)
        utils.assert_close(gx_c, gx_r, rtol=1e-4, atol=1e-4)
        utils.assert_close(gw_c, gw_r, rtol=1e-4, atol=1e-4)
        utils.assert_close(gb_c, gb_r, rtol=1e-4, atol=1e-4)

    x10_cpu, w10_cpu, b10_cpu, cw10_cpu, _ = self._make_inputs(
        4, 8, 10, is_prob=False, seed=101
    )
    options = torch.nn.LinearCrossEntropyOptions(
        batch_chunk_size=2, allow_retain_graph=True
    )

    for use_weight in (False, True):
      with self.subTest(dynamic_c=True, use_weight=use_weight):

        def fn(x, w, t, b, cw):
          return torch.nn.functional.linear_cross_entropy(
              x,
              w,
              t,
              linear_bias=b,
              weight=cw,
              reduction="none",
              options=options,
          )

        compile_counter = dynamo_testing.CompileCounterWithBackend("tpu")
        compiled = torch.compile(fn, backend=compile_counter, fullgraph=True)

        def run_dyn(
            x_in, w_in, b_in, cw_in, targets, *, weighted: bool, cfn=compiled
        ):
          x_tpu = x_in.to(self.device).detach().requires_grad_(True)
          w_tpu = w_in.to(self.device).detach().requires_grad_(True)
          b_tpu = b_in.to(self.device).detach().requires_grad_(True)
          cw_tpu = cw_in.to(self.device) if weighted else None
          t_tpu = targets.to(self.device)
          torch._dynamo.mark_dynamic(w_tpu, 0, min=2, max=12)
          torch._dynamo.mark_dynamic(b_tpu, 0, min=2, max=12)
          if cw_tpu is not None:
            torch._dynamo.mark_dynamic(cw_tpu, 0, min=2, max=12)
          loss = cfn(x_tpu, w_tpu, t_tpu, b_tpu, cw_tpu)
          loss.sum().backward()
          return (
              loss.detach().cpu(),
              x_tpu.grad.cpu(),
              w_tpu.grad.cpu(),
              b_tpu.grad.cpu(),
          )

        # c=6: target=6 and target=9 are >= c_runtime=6 and yield zero loss/grad.
        t_wrapped_6 = torch.tensor([1, 1 << 32, 6, 9], dtype=torch.int64)
        loss_6, gx_6, gw_6, gb_6 = run_dyn(
            x_cpu, w_cpu, b_cpu, cw_cpu, t_wrapped_6, weighted=use_weight
        )
        loss_oob6, gx_oob6, gw_oob6, gb_oob6 = run_dyn(
            x_cpu, w_cpu, b_cpu, cw_cpu, t_oob, weighted=use_weight
        )
        self.assertTrue(torch.equal(loss_6[1:], torch.zeros(3)))
        self.assertTrue(torch.equal(gx_6[1:], torch.zeros(3, 8)))
        utils.assert_close(loss_6, loss_oob6, rtol=1e-4, atol=1e-4)
        utils.assert_close(gx_6, gx_oob6, rtol=1e-4, atol=1e-4)
        utils.assert_close(gw_6, gw_oob6, rtol=1e-4, atol=1e-4)
        utils.assert_close(gb_6, gb_oob6, rtol=1e-4, atol=1e-4)

        # c=10 reuses the same compiled graph: target=6 flips to valid, 10 is OOB.
        t_wrapped_10 = torch.tensor([1, 1 << 32, 6, 10], dtype=torch.int64)
        t_ref_10 = torch.tensor([1, -100, 6, -100], dtype=torch.int64)
        loss_10, gx_10, gw_10, gb_10 = run_dyn(
            x10_cpu,
            w10_cpu,
            b10_cpu,
            cw10_cpu,
            t_wrapped_10,
            weighted=use_weight,
        )
        loss_ref10, gx_ref10, gw_ref10, gb_ref10 = run_dyn(
            x10_cpu, w10_cpu, b10_cpu, cw10_cpu, t_ref_10, weighted=use_weight
        )
        self.assertGreater(loss_10[2].abs().item(), 1e-2)
        self.assertTrue(
            torch.equal(loss_10[torch.tensor([1, 3])], torch.zeros(2))
        )
        utils.assert_close(loss_10, loss_ref10, rtol=1e-4, atol=1e-4)
        utils.assert_close(gx_10, gx_ref10, rtol=1e-4, atol=1e-4)
        utils.assert_close(gw_10, gw_ref10, rtol=1e-4, atol=1e-4)
        utils.assert_close(gb_10, gb_ref10, rtol=1e-4, atol=1e-4)
        self.assertEqual(compile_counter.frame_count, 1)


if __name__ == "__main__":
  absltest.main()
