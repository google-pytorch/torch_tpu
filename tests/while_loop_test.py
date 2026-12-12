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

"""Single-chip TPU tests for `torch._higher_order_ops.while_loop`."""

import itertools
import re
from unittest import mock

from absl import logging
from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch._higher_order_ops import while_loop
import torch.export
from torch.fx.experimental import proxy_tensor
from torch_tpu._internal import execution_mode
from torch_tpu._internal import testing as tt_testing
from torch_tpu._internal.compile import debug as tpu_debug
from torch_tpu._internal.compile import tpu_torch_compile
from torch_tpu._internal.device import _device_ops_backend
from torch_tpu._internal.utils import test_utils as utils
from tests import seed_test_utils


class WhileLoopTest(seed_test_utils.RepeatableTest):

  def setUp(self):
    super().setUp()
    tt_testing.reset_eager_state()
    self.enterContext(
        execution_mode.set_eager_mode(execution_mode.EagerMode.DEFER_NEVER)
    )
    self.device = torch.device("tpu")

  def _run(self, fn, *args, compiled: bool):
    if compiled:
      compiled_fn = torch.compile(
          fn, backend="tpu", fullgraph=True, dynamic=False
      )
      return compiled_fn(*args)
    with execution_mode.set_eager_mode(execution_mode.EagerMode.DEFER_NEVER):
      return fn(*args)

  @parameterized.named_parameters(
      dict(testcase_name="eager_strict", compiled=False),
      dict(testcase_name="compiled", compiled=True),
  )
  def test_single_carry_loop(self, compiled: bool):
    def fn(counter):
      return torch.ops.higher_order.while_loop(
          lambda c: c < 4,
          lambda c: (c + 1,),
          (counter,),
          (),
      )

    (out_c,) = self._run(
        fn,
        torch.tensor(0, dtype=torch.int32, device=self.device),
        compiled=compiled,
    )
    utils.assert_close(out_c.cpu(), torch.tensor(4, dtype=torch.int32))

  @parameterized.product(
      compiled=[False, True],
      init_limit=[(0, 5), (5, 5), (4, 5)],
  )
  def test_counter_and_accumulator(
      self, compiled: bool, init_limit: tuple[int, int]
  ):
    init_i, limit = init_limit

    def fn(step, acc, max_steps, delta):
      return torch.ops.higher_order.while_loop(
          lambda s, a, m, d: s < m,
          lambda s, a, m, d: (s + 1, a + d),
          (step, acc),
          (max_steps, delta),
      )

    i_cpu = torch.tensor(init_i, dtype=torch.int32)
    x_cpu = torch.randn(3, 4, dtype=torch.float32)
    lim_cpu = torch.tensor(limit, dtype=torch.int32)
    delta_cpu = torch.randn(3, 4, dtype=torch.float32)

    out_i, out_x = self._run(
        fn,
        i_cpu.to(self.device),
        x_cpu.to(self.device),
        lim_cpu.to(self.device),
        delta_cpu.to(self.device),
        compiled=compiled,
    )

    trips = max(0, limit - init_i)
    utils.assert_close(
        out_i.cpu(), torch.tensor(init_i + trips, dtype=torch.int32)
    )
    utils.assert_close(out_x.cpu(), x_cpu + delta_cpu * trips)

  @parameterized.named_parameters(
      dict(testcase_name="eager_strict", compiled=False),
      dict(testcase_name="compiled", compiled=True),
  )
  def test_data_dependent_early_exit(self, compiled: bool):
    def fn(step, acc, threshold):
      return while_loop(
          lambda s, a: (s < 10) & (a.sum() < threshold),
          lambda s, a: (s + 1, a + 0.5),
          (step, acc),
      )

    step = torch.tensor(0, dtype=torch.int32, device=self.device)
    acc = torch.zeros((2, 2), dtype=torch.float32, device=self.device)
    # Each step adds 4 * 0.5 = 2.0, so sum reaches 6.0 after 3 trips.
    threshold = torch.tensor(6.0, dtype=torch.float32, device=self.device)

    out_step, out_acc = self._run(fn, step, acc, threshold, compiled=compiled)
    utils.assert_close(out_step.cpu(), torch.tensor(3, dtype=torch.int32))
    utils.assert_close(out_acc.cpu(), torch.full((2, 2), 1.5))

  @parameterized.named_parameters(
      dict(testcase_name="eager_strict", compiled=False),
      dict(testcase_name="compiled", compiled=True),
  )
  def test_pytree_carries(self, compiled: bool):
    def fn(step, state):
      def cond_fn(s, st):
        del st
        return s < 3

      def body_fn(s, st):
        x = st[0][0]
        y = st[1]["y"]
        return s + 1, ([x + y], {"y": y * 2.0})

      return while_loop(cond_fn, body_fn, (step, state))

    step_cpu = torch.tensor(0, dtype=torch.int64)
    x_cpu = torch.ones((2, 3), dtype=torch.float32)
    y_cpu = torch.full((2, 3), 1.5, dtype=torch.float32)

    out_step, out_state = self._run(
        fn,
        step_cpu.to(self.device),
        ([x_cpu.to(self.device)], {"y": y_cpu.to(self.device)}),
        compiled=compiled,
    )

    exp_x, exp_y = x_cpu.clone(), y_cpu.clone()
    for _ in range(3):
      exp_x, exp_y = exp_x + exp_y, exp_y * 2.0
    utils.assert_close(out_step.cpu(), torch.tensor(3, dtype=torch.int64))
    utils.assert_close(out_state[0][0].cpu(), exp_x)
    utils.assert_close(out_state[1]["y"].cpu(), exp_y)

  @parameterized.named_parameters(
      dict(testcase_name="eager_strict", compiled=False),
      dict(testcase_name="compiled", compiled=True),
  )
  def test_multiple_dtypes_and_bool_carry(self, compiled: bool):
    def fn(
        flag,
        step_i64,
        acc_i8,
        acc_u8,
        acc_f16,
        acc_bf16,
        acc_f32,
        acc_c64,
    ):
      return while_loop(
          lambda fl, s, i8, u8, f16, b, f, c: fl.clone(),
          lambda fl, s, i8, u8, f16, b, f, c: (
              s < 2,
              s + 1,
              i8 + 2,
              u8 + 3,
              f16 + 0.25,
              b + 0.5,
              f + 1.25,
              c + (1.0 + 2.0j),
          ),
          (flag, step_i64, acc_i8, acc_u8, acc_f16, acc_bf16, acc_f32, acc_c64),
      )

    (
        out_flag,
        out_step,
        out_i8,
        out_u8,
        out_f16,
        out_bf16,
        out_f32,
        out_c64,
    ) = self._run(
        fn,
        torch.tensor(True, dtype=torch.bool, device=self.device),
        torch.tensor(0, dtype=torch.int64, device=self.device),
        torch.zeros((2, 2), dtype=torch.int8, device=self.device),
        torch.zeros((2, 2), dtype=torch.uint8, device=self.device),
        torch.zeros((2, 2), dtype=torch.float16, device=self.device),
        torch.zeros((2, 2), dtype=torch.bfloat16, device=self.device),
        torch.zeros((2, 2), dtype=torch.float32, device=self.device),
        torch.zeros((2, 2), dtype=torch.complex64, device=self.device),
        compiled=compiled,
    )
    self.assertFalse(bool(out_flag.cpu().item()))
    utils.assert_close(out_step.cpu(), torch.tensor(3, dtype=torch.int64))
    utils.assert_close(out_i8.cpu(), torch.full((2, 2), 6, dtype=torch.int8))
    utils.assert_close(out_u8.cpu(), torch.full((2, 2), 9, dtype=torch.uint8))
    utils.assert_close(
        out_f16.cpu(), torch.full((2, 2), 0.75, dtype=torch.float16)
    )
    utils.assert_close(
        out_bf16.cpu(), torch.full((2, 2), 1.5, dtype=torch.bfloat16)
    )
    utils.assert_close(
        out_f32.cpu(), torch.full((2, 2), 3.75, dtype=torch.float32)
    )
    utils.assert_close(
        out_c64.cpu(),
        torch.full((2, 2), 3.0 + 6.0j, dtype=torch.complex64),
    )

  @parameterized.named_parameters(
      dict(testcase_name="eager_strict", compiled=False),
      dict(testcase_name="compiled", compiled=True),
  )
  def test_non_contiguous_carries_and_stride_preservation(self, compiled: bool):
    def fn(step, transposed_carry, unsqueezed_carry):
      def body_fn(s, t_c, u_c):
        # `.t().view(-1)` requires transposed_carry to retain its transposed
        # strides inside subgraph tracing; `u_c` has a size-1 dim between
        # transposed dims to cover `_has_dense_non_overlapping_strides`'s
        # `size > 1` filter.
        flat_t = t_c.t().view(-1)
        next_t = (flat_t + 1.0).view(t_c.t().shape).t()
        next_u = (
            (u_c.squeeze(1).t().view(-1) + 2.0)
            .view(u_c.squeeze(1).t().shape)
            .t()
            .unsqueeze(1)
        )
        return s + 1, next_t, next_u

      return while_loop(
          lambda s, t_c, u_c: s < 3,
          body_fn,
          (step, transposed_carry, unsqueezed_carry),
      )

    step = torch.tensor(0, dtype=torch.int32, device=self.device)
    base_t = torch.arange(6, dtype=torch.float32, device=self.device).view(2, 3)
    base_u = torch.arange(6, dtype=torch.float32, device=self.device).view(2, 3)
    transposed = base_t.t()
    unsqueezed = base_u.t().unsqueeze(1)
    self.assertFalse(transposed.is_contiguous())
    self.assertFalse(unsqueezed.is_contiguous())

    out_step, out_t, out_u = self._run(
        fn, step, transposed, unsqueezed, compiled=compiled
    )
    utils.assert_close(out_step.cpu(), torch.tensor(3, dtype=torch.int32))
    utils.assert_close(out_t.cpu(), transposed.cpu() + 3.0)
    utils.assert_close(out_u.cpu(), unsqueezed.cpu() + 6.0)
    self.assertEqual(out_t.stride(), transposed.stride())
    self.assertEqual(out_u.stride(), unsqueezed.stride())

  @parameterized.named_parameters(
      dict(
          testcase_name="column_slice",
          base_shape=(2, 4),
          col_slice=slice(1, 3),
          step_inc=2.0,
      ),
      dict(
          testcase_name="strided_slice",
          base_shape=(2, 5),
          col_slice=slice(None, None, 2),
          step_inc=1.0,
      ),
  )
  def test_eager_gapped_slice_carry_returns_dense_output(
      self, base_shape, col_slice, step_inc
  ):
    # Gapped slices are traced and returned densely, as in upstream eager
    # `while_loop`, instead of allocating their full strided span through
    # `force_strides`. Uses direct strict-eager HOP dispatch where `body_fn`
    # returns contiguous tensors (TorchDynamo rejects stride-changing carry
    # updates).
    step = torch.tensor(0, dtype=torch.int32, device=self.device)
    base_s = torch.arange(
        base_shape[0] * base_shape[1], dtype=torch.float32, device=self.device
    ).reshape(base_shape)
    sliced = base_s[:, col_slice]
    self.assertFalse(sliced.is_contiguous())

    with execution_mode.set_eager_mode(execution_mode.EagerMode.DEFER_NEVER):
      out_s_step, out_s = torch.ops.higher_order.while_loop(
          lambda s, sl_c: s < 3,
          lambda s, sl_c: (s + 1, sl_c + step_inc),
          (step, sliced),
          (),
      )
    utils.assert_close(out_s_step.cpu(), torch.tensor(3, dtype=torch.int32))
    utils.assert_close(out_s.cpu(), sliced.cpu() + 3 * step_inc)
    self.assertTrue(out_s.is_contiguous())

  def test_broadcast_and_overlapping_non_contiguous_inputs_eager_strict(self):
    # Broadcast (stride-0) carry whose rows become distinct inside `body_fn`,
    # paired with an overlapping `as_strided` additional input. Both must fall
    # back to contiguous placeholder tracing rather than collapsing axes via
    # `force_strides`. Tested in strict eager because TorchDynamo rejects
    # carries whose output stride `(4, 1)` differs from the broadcast `(0, 1)`.
    step = torch.tensor(0, dtype=torch.int32, device=self.device)
    row = torch.tensor([[1.0, 2.0, 3.0, 4.0]], device=self.device)
    broadcast_carry = row.expand(3, 4)
    row_offsets = torch.tensor(
        [[0.0], [10.0], [100.0]], dtype=torch.float32, device=self.device
    )
    base_overlap = torch.arange(6, dtype=torch.float32, device=self.device)
    overlapping_extra = base_overlap.as_strided((3, 4), (1, 1))
    self.assertFalse(broadcast_carry.is_contiguous())
    self.assertFalse(overlapping_extra.is_contiguous())

    with execution_mode.set_eager_mode(execution_mode.EagerMode.DEFER_NEVER):
      out_step, out_carry = torch.ops.higher_order.while_loop(
          lambda s, a, off, ov: s < 2,
          lambda s, a, off, ov: (s + 1, a + off + ov),
          (step, broadcast_carry),
          (row_offsets, overlapping_extra),
      )
    expected = (
        broadcast_carry.cpu()
        + 2.0 * row_offsets.cpu()
        + 2.0 * overlapping_extra.cpu()
    )
    utils.assert_close(out_step.cpu(), torch.tensor(2, dtype=torch.int32))
    utils.assert_close(out_carry.cpu(), expected)
    self.assertTrue(out_carry.is_contiguous())

  @parameterized.named_parameters(
      dict(testcase_name="eager_strict", compiled=False),
      dict(testcase_name="compiled", compiled=True),
  )
  def test_broadcast_and_overlapping_additional_inputs(self, compiled: bool):
    def fn(step, acc, broadcast_extra, overlapping_extra):
      return torch.ops.higher_order.while_loop(
          lambda s, a, br, ov: s < 2,
          lambda s, a, br, ov: (s + 1, a + br + ov),
          (step, acc),
          (broadcast_extra, overlapping_extra),
      )

    step = torch.tensor(0, dtype=torch.int32, device=self.device)
    acc = torch.zeros((3, 4), dtype=torch.float32, device=self.device)
    broadcast_extra = torch.tensor(
        [[1.0, 2.0, 3.0, 4.0]], device=self.device
    ).expand(3, 4)
    overlapping_extra = torch.arange(
        6, dtype=torch.float32, device=self.device
    ).as_strided((3, 4), (1, 1))
    self.assertFalse(broadcast_extra.is_contiguous())
    self.assertFalse(overlapping_extra.is_contiguous())

    out_step, out_acc = self._run(
        fn, step, acc, broadcast_extra, overlapping_extra, compiled=compiled
    )
    expected = 2.0 * (broadcast_extra.cpu() + overlapping_extra.cpu())
    utils.assert_close(out_step.cpu(), torch.tensor(2, dtype=torch.int32))
    utils.assert_close(out_acc.cpu(), expected)

  @parameterized.named_parameters(
      dict(testcase_name="eager_strict", compiled=False),
      dict(testcase_name="compiled", compiled=True),
  )
  def test_zero_element_carries_and_additional_inputs(self, compiled: bool):
    def fn(step, empty_carry, empty_transposed, empty_extra):
      return torch.ops.higher_order.while_loop(
          lambda s, e, et, ex: s < 3,
          lambda s, e, et, ex: (
              s + 1,
              e + ex,
              (et.transpose(0, 2) + 1.0).transpose(0, 2),
          ),
          (step, empty_carry, empty_transposed),
          (empty_extra,),
      )

    step = torch.tensor(0, dtype=torch.int32, device=self.device)
    empty_carry = torch.empty((0, 4), dtype=torch.float32, device=self.device)
    empty_transposed = torch.empty(
        (2, 0, 3), dtype=torch.float32, device=self.device
    ).transpose(0, 2)
    empty_extra = torch.empty((0, 4), dtype=torch.float32, device=self.device)

    out_step, out_empty, out_transposed = self._run(
        fn,
        step,
        empty_carry,
        empty_transposed,
        empty_extra,
        compiled=compiled,
    )
    utils.assert_close(out_step.cpu(), torch.tensor(3, dtype=torch.int32))
    self.assertEqual(tuple(out_empty.shape), (0, 4))
    self.assertEqual(tuple(out_transposed.shape), (3, 0, 2))
    utils.assert_close(out_empty.cpu(), empty_carry.cpu())
    utils.assert_close(out_transposed.cpu(), empty_transposed.cpu())

  def test_exported_program_subgraphs(self):
    class CondModule(torch.nn.Module):

      def forward(self, s, a, lim):
        del a
        return s < lim

    class BodyModule(torch.nn.Module):

      def forward(self, s, a, lim):
        del lim
        return s + 1, a * 2.0 + 1.0

    step = torch.tensor(0, dtype=torch.int32, device=self.device)
    x = torch.tensor([1.0, 2.0], dtype=torch.float32, device=self.device)
    limit = torch.tensor(3, dtype=torch.int32, device=self.device)

    cond_ep = torch.export.export(CondModule(), (step, x, limit))
    body_ep = torch.export.export(BodyModule(), (step, x, limit))

    with execution_mode.set_eager_mode(execution_mode.EagerMode.DEFER_NEVER):
      out_step, out_x = torch.ops.higher_order.while_loop(
          cond_ep, body_ep, (step, x), (limit,)
      )
    utils.assert_close(out_step.cpu(), torch.tensor(3, dtype=torch.int32))
    # Step 1: [3, 5]; Step 2: [7, 11]; Step 3: [15, 23].
    utils.assert_close(out_x.cpu(), torch.tensor([15.0, 23.0]))

  @parameterized.named_parameters(
      dict(testcase_name="eager_strict", compiled=False),
      dict(testcase_name="compiled", compiled=True),
  )
  def test_nested_and_chained_loops(self, compiled: bool):
    def fn(i0, acc):
      def outer_body(i, a):
        j0 = torch.zeros_like(i)
        _, inner_a = while_loop(
            lambda j, x: j < 3,
            lambda j, x: (j + 1, x + 1.0),
            (j0, a),
        )
        return i + 1, inner_a

      i1, a1 = while_loop(lambda i, a: i < 4, outer_body, (i0, acc))
      i2, a2 = while_loop(
          lambda i, a: i < 6,
          lambda i, a: (i + 1, a * 2.0),
          (i1, a1),
      )
      return i2, a2

    out_i, out_a = self._run(
        fn,
        torch.tensor(0, dtype=torch.int32, device=self.device),
        torch.zeros((2, 2), dtype=torch.float32, device=self.device),
        compiled=compiled,
    )
    utils.assert_close(out_i.cpu(), torch.tensor(6, dtype=torch.int32))
    # Inner loop adds 4 * 3 = 12, chained loop doubles twice -> 48.
    utils.assert_close(out_a.cpu(), torch.full((2, 2), 48.0))

  @parameterized.named_parameters(
      dict(testcase_name="eager_strict", compiled=False),
      dict(testcase_name="compiled", compiled=True),
  )
  def test_python_bool_cond_passthrough_and_duplicate_outputs(
      self, compiled: bool
  ):
    step = torch.tensor(0, dtype=torch.int32, device=self.device)
    x = torch.tensor([1.0, 2.0], device=self.device)
    y = torch.tensor([3.0, 4.0], device=self.device)

    # 1. cond_fn returning Python False -> 0 trips.
    def zero_trip_bool_cond(s0, a0):
      return torch.ops.higher_order.while_loop(
          lambda s, a: False,
          lambda s, a: (s + 1, a + 10.0),
          (s0, a0),
          (),
      )

    out_s, out_x = self._run(zero_trip_bool_cond, step, x, compiled=compiled)
    utils.assert_close(out_s.cpu(), torch.tensor(0, dtype=torch.int32))
    utils.assert_close(out_x.cpu(), x.cpu())

    # 2. Passthrough carry returned unchanged alongside a mutated carry.
    # TorchDynamo forbids direct input-to-output aliasing in `torch.compile`,
    # requiring `.clone()` there, whereas eager allows returning `a` directly.
    def passthrough_fn(s0, a0):
      return torch.ops.higher_order.while_loop(
          lambda s, a: s < 3,
          lambda s, a: (s + 1, a.clone() if compiled else a),
          (s0, a0),
          (),
      )

    pass_s, pass_x = self._run(passthrough_fn, step, x, compiled=compiled)
    utils.assert_close(pass_s.cpu(), torch.tensor(3, dtype=torch.int32))
    utils.assert_close(pass_x.cpu(), x.cpu())

    # 3. body_fn returning the same tensor twice (`return s + 1, c, c` in eager
    # exercises `_dedupe_result_tensors`; Dynamo requires `.clone()` to avoid
    # output-to-output aliasing under `torch.compile`).
    def dup_fn(s0, a0, b0):
      def dup_body(s, a, b):
        c = a + b
        return s + 1, c, c.clone() if compiled else c

      return torch.ops.higher_order.while_loop(
          lambda s, a, b: s < 2,
          dup_body,
          (s0, a0, b0),
          (),
      )

    dup_s, dup_a, dup_b = self._run(dup_fn, step, x, y, compiled=compiled)
    utils.assert_close(dup_s.cpu(), torch.tensor(2, dtype=torch.int32))
    # Step 1: (x+y, x+y) = ([4,6], [4,6]); Step 2: ([8,12], [8,12]).
    utils.assert_close(dup_a.cpu(), torch.tensor([8.0, 12.0]))
    utils.assert_close(dup_b.cpu(), torch.tensor([8.0, 12.0]))

  def test_compiled_emits_stablehlo_while_and_module_parameters(self):
    class LoopModule(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.full((2, 3), 2.0))
        self.register_buffer("bias", torch.full((2, 3), 0.5))

      def forward(self, step, x):
        return while_loop(
            lambda s, a: s < 3,
            lambda s, a: (s + 1, a * self.weight + self.bias),
            (step, x),
        )

    mod = LoopModule().to(self.device)
    debugs: list[tpu_debug.TpuCompileDebug] = []
    compiled = torch.compile(
        mod,
        backend="tpu",
        fullgraph=True,
        dynamic=False,
        options={"debug_callback": debugs.append},
    )

    with torch.no_grad():
      out_s, out_x = compiled(
          torch.tensor(0, dtype=torch.int32, device=self.device),
          torch.ones((2, 3), dtype=torch.float32, device=self.device),
      )

    self.assertLen(debugs, 1)
    self.assertIn("stablehlo.while", debugs[0].stablehlo_forward_text[0])
    utils.assert_close(out_s.cpu(), torch.tensor(3, dtype=torch.int32))
    # Step 1: 1*2+0.5=2.5; Step 2: 5.5; Step 3: 11.5.
    utils.assert_close(out_x.cpu(), torch.full((2, 3), 11.5))

  @parameterized.named_parameters(
      dict(testcase_name="eager_strict", compiled=False),
      dict(testcase_name="compiled", compiled=True),
  )
  def test_no_grad_with_requires_grad_carry(self, compiled: bool):
    def fn(step, x):
      return while_loop(
          lambda s, a: s < 3,
          lambda s, a: (s + 1, a * 2.0),
          (step, x),
      )

    step = torch.tensor(0, dtype=torch.int32, device=self.device)
    x = torch.ones((2, 2), dtype=torch.float32, device=self.device)
    x.requires_grad_(True)
    with torch.no_grad():
      out_s, out_x = self._run(fn, step, x, compiled=compiled)
    utils.assert_close(out_s.cpu(), torch.tensor(3, dtype=torch.int32))
    utils.assert_close(out_x.cpu(), torch.full((2, 2), 8.0))
    self.assertFalse(out_x.requires_grad)

  @parameterized.named_parameters(
      dict(testcase_name="eager_strict", compiled=False),
      dict(testcase_name="compiled", compiled=True),
  )
  def test_philox_rng_progression_determinism_and_persistence(
      self, compiled: bool
  ):
    steps = 4

    def fn(step, history, scale):
      # Draw both before and after `while_loop` inside the same function/trace
      # to verify outer export-generator restoration as well as persistence.
      pre_draw = torch.rand((8,), dtype=torch.float32, device=history.device)

      def cond_fn(s, h, sc):
        del h, sc
        return s < steps

      def body_fn(s, h, sc):
        draw = torch.rand((1, 8), dtype=torch.float32, device=h.device) * sc
        idx = s.to(torch.int64).reshape(1, 1).expand(1, 8)
        next_h = h.scatter(0, idx, draw)
        return s + 1, next_h

      out_s, out_h = torch.ops.higher_order.while_loop(
          cond_fn, body_fn, (step, history), (scale,)
      )
      in_trace_post = torch.rand(
          (8,), dtype=torch.float32, device=history.device
      )
      return pre_draw, out_s, out_h, in_trace_post

    run_fn = (
        torch.compile(fn, backend="tpu", fullgraph=True, dynamic=False)
        if compiled
        else fn
    )

    torch.tpu.manual_seed(12345)
    baseline_pre = torch.rand((8,), device=self.device).cpu()
    baseline_after_pre = torch.rand((8,), device=self.device).cpu()

    torch.tpu.manual_seed(12345)
    step0 = torch.tensor(0, dtype=torch.int32, device=self.device)
    hist0 = torch.zeros((steps, 8), dtype=torch.float32, device=self.device)
    scale = torch.tensor(2.0, dtype=torch.float32, device=self.device)
    with execution_mode.set_eager_mode(execution_mode.EagerMode.DEFER_NEVER):
      pre1, out_s1, hist1, post_in1 = run_fn(step0, hist0, scale)
      after_loop1 = torch.rand((8,), device=self.device).cpu()
    pre1_cpu = pre1.cpu()
    hist1_cpu = hist1.cpu()
    post_in1_cpu = post_in1.cpu()

    # Re-seeding must reproduce identical pre/loop/in-trace-post/eager-post
    # draws.
    torch.tpu.manual_seed(12345)
    with execution_mode.set_eager_mode(execution_mode.EagerMode.DEFER_NEVER):
      pre2, out_s2, hist2, post_in2 = run_fn(step0, hist0, scale)
      after_loop2 = torch.rand((8,), device=self.device).cpu()

    utils.assert_close(pre1_cpu, baseline_pre)
    utils.assert_close(pre1_cpu, pre2.cpu())
    utils.assert_close(out_s1.cpu(), torch.tensor(steps, dtype=torch.int32))
    utils.assert_close(out_s2.cpu(), torch.tensor(steps, dtype=torch.int32))
    utils.assert_close(hist1_cpu, hist2.cpu())
    utils.assert_close(post_in1_cpu, post_in2.cpu())
    utils.assert_close(after_loop1, after_loop2)

    # Every iteration plus the pre/post draws must advance Philox state.
    all_draws = [pre1_cpu, post_in1_cpu, after_loop1] + [
        hist1_cpu[i] / 2.0 for i in range(steps)
    ]
    for (i, draw_i), (j, draw_j) in itertools.combinations(
        enumerate(all_draws), 2
    ):
      self.assertFalse(
          torch.equal(draw_i, draw_j),
          f"Draws {i} and {j} produced identical RNG outputs",
      )
    # Post-loop draw inside the trace must reflect the loop's RNG advancement.
    self.assertFalse(torch.equal(post_in1_cpu, baseline_after_pre))

  @parameterized.named_parameters(
      dict(testcase_name="eager_strict", compiled=False),
      dict(testcase_name="compiled", compiled=True),
  )
  def test_zero_trip_rng_loop_preserves_generator_state(self, compiled: bool):
    def fn(step, acc):
      return torch.ops.higher_order.while_loop(
          lambda s, a: s < 0,
          lambda s, a: (s + 1, a + torch.rand_like(a)),
          (step, acc),
          (),
      )

    step0 = torch.tensor(0, dtype=torch.int32, device=self.device)
    acc0 = torch.zeros((4,), dtype=torch.float32, device=self.device)

    torch.tpu.manual_seed(77)
    expected_after = torch.rand((4,), device=self.device).cpu()

    torch.tpu.manual_seed(77)
    out_s, out_a = self._run(fn, step0, acc0, compiled=compiled)
    actual_after = torch.rand((4,), device=self.device).cpu()

    utils.assert_close(out_s.cpu(), torch.tensor(0, dtype=torch.int32))
    utils.assert_close(out_a.cpu(), torch.zeros((4,)))
    utils.assert_close(actual_after, expected_after)

  def test_explicit_export_generator_inside_body_fn(self):
    # Passing `generator=torch.tpu.default_generators[0]` inside `body_fn`
    # resolves to the active export-mode generator (`is_export_mode() == True`)
    # and advances RNG state cleanly across iterations, both from outer eager
    # mode and from inside an active `_INTERNAL_COMPILE_FX_GRAPH` trace.
    def body_fn(s, h):
      gen = torch.tpu.default_generators[0]
      draw = torch.rand(
          (1, 4), dtype=torch.float32, device=h.device, generator=gen
      )
      slot = s.to(torch.int64).reshape(1, 1).expand(1, 4)
      return s + 1, h.scatter(0, slot, draw)

    step0 = torch.tensor(0, dtype=torch.int32, device=self.device)
    hist0 = torch.zeros((3, 4), dtype=torch.float32, device=self.device)

    torch.tpu.manual_seed(321)
    with execution_mode.set_eager_mode(execution_mode.EagerMode.DEFER_NEVER):
      out_s1, hist1 = torch.ops.higher_order.while_loop(
          lambda s, h: s < 3, body_fn, (step0, hist0), ()
      )
    hist1_cpu = hist1.cpu()

    torch.tpu.manual_seed(321)
    with execution_mode.set_eager_mode(execution_mode.EagerMode.DEFER_NEVER):
      _, hist2 = torch.ops.higher_order.while_loop(
          lambda s, h: s < 3, body_fn, (step0, hist0), ()
      )

    utils.assert_close(out_s1.cpu(), torch.tensor(3, dtype=torch.int32))
    utils.assert_close(hist1_cpu, hist2.cpu())
    for i in range(3):
      for j in range(i + 1, 3):
        self.assertFalse(torch.equal(hist1_cpu[i], hist1_cpu[j]))

    # Also verify inside `_INTERNAL_COMPILE_FX_GRAPH` with a pre-installed
    # export generator (nested trace path).
    outer_gen = _device_ops_backend.make_export_mode_placeholder_generator(0)
    rng_in = tpu_torch_compile.get_device_state_tensor(outer_gen)
    try:
      tpu_torch_compile.set_export_mode_default_device_generator(outer_gen, 0)
      with execution_mode.set_eager_mode(
          execution_mode.EagerMode._INTERNAL_COMPILE_FX_GRAPH
      ):
        ph_step = tpu_torch_compile.placeholder([], torch.int32)
        ph_hist = tpu_torch_compile.placeholder([3, 4], torch.float32)
        out_s_ph, out_h_ph = torch.ops.higher_order.while_loop(
            lambda s, h: s < 3, body_fn, (ph_step, ph_hist), ()
        )
        rng_out = tpu_torch_compile.get_device_state_tensor(outer_gen)
        compile_res = tpu_torch_compile.traverse_and_compile(
            [out_s_ph, out_h_ph, rng_out], [ph_step, ph_hist, rng_in]
        )
    finally:
      tpu_torch_compile.clear_export_mode_default_device_generators()

    torch.tpu.manual_seed(321)
    default_gen = _device_ops_backend.get_default_generator(0)
    with tpu_torch_compile.MultiGeneratorLocker([default_gen]):
      init_rng = tpu_torch_compile.get_device_state_tensor(default_gen)
      traced_s, traced_h, _ = tpu_torch_compile.execute(
          compile_res.executable, [step0, hist0, init_rng]
      )
    utils.assert_close(traced_s.cpu(), torch.tensor(3, dtype=torch.int32))
    utils.assert_close(traced_h.cpu(), hist1_cpu)

  @parameterized.named_parameters(
      dict(testcase_name="eager_strict", compiled=False),
      dict(testcase_name="compiled", compiled=True),
  )
  def test_nested_while_loop_with_rng(self, compiled: bool):
    def fn(i0, history):
      def outer_body(i, h):
        j0 = torch.zeros_like(i)

        def inner_body(j, inner_h):
          draw = torch.rand((1, 4), dtype=torch.float32, device=inner_h.device)
          slot = (i * 2 + j).to(torch.int64).reshape(1, 1).expand(1, 4)
          return j + 1, inner_h.scatter(0, slot, draw)

        _, next_h = while_loop(
            lambda j, inner_h: j < 2,
            inner_body,
            (j0, h),
        )
        # Also draw after the inner loop inside `outer_body` to verify restoring
        # `prev_export_gen` after a nested traced loop.
        post_inner = torch.rand(
            (1, 4), dtype=torch.float32, device=next_h.device
        )
        post_slot = (4 + i).to(torch.int64).reshape(1, 1).expand(1, 4)
        next_h = next_h.scatter(0, post_slot, post_inner)
        return i + 1, next_h

      return while_loop(lambda i, h: i < 2, outer_body, (i0, history))

    run_fn = (
        torch.compile(fn, backend="tpu", fullgraph=True, dynamic=False)
        if compiled
        else fn
    )

    torch.tpu.manual_seed(99)
    i0 = torch.tensor(0, dtype=torch.int32, device=self.device)
    hist0 = torch.zeros((6, 4), dtype=torch.float32, device=self.device)
    with execution_mode.set_eager_mode(execution_mode.EagerMode.DEFER_NEVER):
      _, out1 = run_fn(i0, hist0)
      post1 = torch.rand((4,), device=self.device).cpu()
    out1_cpu = out1.cpu()

    torch.tpu.manual_seed(99)
    with execution_mode.set_eager_mode(execution_mode.EagerMode.DEFER_NEVER):
      _, out2 = run_fn(i0, hist0)
      post2 = torch.rand((4,), device=self.device).cpu()

    utils.assert_close(out1_cpu, out2.cpu())
    utils.assert_close(post1, post2)
    # Every (outer, inner) plus post-inner draw must advance Philox state and
    # produce pairwise-distinct draws.
    for a in range(6):
      for b in range(a + 1, 6):
        self.assertFalse(
            torch.equal(out1_cpu[a], out1_cpu[b]),
            f"Nested RNG slots {a} and {b} produced identical draws",
        )

  def test_exception_in_subgraph_restores_export_generator(self):
    step = torch.tensor(0, dtype=torch.int32, device=self.device)
    x = torch.zeros((4,), dtype=torch.float32, device=self.device)

    def failing_body(s, a):
      _ = torch.rand_like(a)
      raise ValueError("simulated body failure")

    def failing_cond(s, a):
      del s, a
      raise ValueError("simulated cond failure")

    # 1. Outside a nested trace, exceptions in body_fn or cond_fn must leave no
    # export-mode generator override behind.
    for cond_fn, body_fn, expected_err in (
        (lambda s, a: s < 2, failing_body, "simulated body failure"),
        (failing_cond, lambda s, a: (s + 1, a + 1.0), "simulated cond failure"),
    ):
      tpu_torch_compile.clear_export_mode_default_device_generators()
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=testing finally cleanup
          ValueError, expected_err
      ):
        torch.ops.higher_order.while_loop(cond_fn, body_fn, (step, x), ())
      with execution_mode.set_eager_mode(
          execution_mode.EagerMode._INTERNAL_COMPILE_FX_GRAPH
      ):
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=verifying no override leaked
            RuntimeError, "expected export mode default generator to be set"
        ):
          _ = _device_ops_backend.get_default_generator(0)

    # 2. Inside a nested trace with a pre-installed export generator, exceptions
    # in body_fn or cond_fn must restore that exact outer export generator.
    outer_gen = _device_ops_backend.make_export_mode_placeholder_generator(0)
    outer_state_ptr = tpu_torch_compile.get_device_state_tensor(
        outer_gen
    ).data_ptr()
    try:
      tpu_torch_compile.set_export_mode_default_device_generator(outer_gen, 0)
      with execution_mode.set_eager_mode(
          execution_mode.EagerMode._INTERNAL_COMPILE_FX_GRAPH
      ):
        ph_step = tpu_torch_compile.placeholder([], torch.int32)
        ph_x = tpu_torch_compile.placeholder([4], torch.float32)
        for cond_fn, body_fn, expected_err in (
            (lambda s, a: s < 2, failing_body, "simulated body failure"),
            (
                failing_cond,
                lambda s, a: (s + 1, a + 1.0),
                "simulated cond failure",
            ),
        ):
          with self.assertRaisesRegex(  # ASSERT_RAISES_OK=testing finally cleanup
              ValueError, expected_err
          ):
            torch.ops.higher_order.while_loop(
                cond_fn, body_fn, (ph_step, ph_x), ()
            )
          restored = _device_ops_backend.get_default_generator(0)
          self.assertEqual(
              tpu_torch_compile.get_device_state_tensor(restored).data_ptr(),
              outer_state_ptr,
          )
        # 3. On multi-device hosts, export generators installed on all TPU
        # devices must be cleared during subgraph tracing and restored on both
        # normal completion and exception exit.
        outer_gen1 = _device_ops_backend.make_export_mode_placeholder_generator(
            0
        )
        other_state_ptr = tpu_torch_compile.get_device_state_tensor(
            outer_gen1
        ).data_ptr()
        orig_get_default = _device_ops_backend.get_default_generator
        orig_clear = (
            tpu_torch_compile.clear_export_mode_default_device_generators
        )
        orig_set = tpu_torch_compile.set_export_mode_default_device_generator
        installed_export_gens: dict[int, torch.Generator] = {}

        def fake_get_default(dev_idx: int) -> torch.Generator:
          if (
              execution_mode.eager_mode
              == execution_mode.EagerMode._INTERNAL_COMPILE_FX_GRAPH
              and dev_idx == 1
          ):
            if 1 not in installed_export_gens:
              raise RuntimeError(
                  "expected export mode default generator to be set for device"
                  " 1"
              )
            return installed_export_gens[1]
          return orig_get_default(dev_idx)

        def fake_clear() -> None:
          installed_export_gens.clear()
          orig_clear()

        def fake_set(gen: torch.Generator | None, dev_idx: int) -> None:
          if gen is None:
            installed_export_gens.pop(dev_idx, None)
          else:
            installed_export_gens[dev_idx] = gen
          if dev_idx == 0:
            orig_set(gen, 0)

        with (
            mock.patch.object(
                _device_ops_backend,
                "get_addressable_device_count",
                return_value=2,
            ),
            mock.patch.object(
                _device_ops_backend,
                "get_default_generator",
                side_effect=fake_get_default,
            ),
            mock.patch.object(
                tpu_torch_compile,
                "clear_export_mode_default_device_generators",
                side_effect=fake_clear,
            ),
            mock.patch.object(
                tpu_torch_compile,
                "set_export_mode_default_device_generator",
                side_effect=fake_set,
            ),
        ):
          fake_set(outer_gen, 0)
          fake_set(outer_gen1, 1)

          seen_callbacks: list[str] = []

          def body_checking_cleared(s, a):
            seen_callbacks.append("body")
            self.assertNotIn(1, installed_export_gens)
            with self.assertRaisesRegex(  # ASSERT_RAISES_OK=verifying device 1 generator cleared during body tracing
                RuntimeError,
                "expected export mode default generator to be set for device 1",
            ):
              _ = _device_ops_backend.get_default_generator(1)
            return s + 1, a + 1.0

          def cond_checking_cleared(s, a):
            del a
            seen_callbacks.append("cond")
            self.assertNotIn(1, installed_export_gens)
            with self.assertRaisesRegex(  # ASSERT_RAISES_OK=verifying device 1 generator cleared during cond tracing
                RuntimeError,
                "expected export mode default generator to be set for device 1",
            ):
              _ = _device_ops_backend.get_default_generator(1)
            return s < 2

          torch.ops.higher_order.while_loop(
              cond_checking_cleared, body_checking_cleared, (ph_step, ph_x), ()
          )
          self.assertEqual(seen_callbacks, ["body", "cond"])
          self.assertIs(installed_export_gens.get(0), outer_gen)
          self.assertIs(installed_export_gens.get(1), outer_gen1)
          self.assertEqual(
              tpu_torch_compile.get_device_state_tensor(
                  _device_ops_backend.get_default_generator(1)
              ).data_ptr(),
              other_state_ptr,
          )

          def body_raising_after_check(s, a):
            self.assertNotIn(1, installed_export_gens)
            return failing_body(s, a)

          def cond_raising_after_check(s, a):
            self.assertNotIn(1, installed_export_gens)
            return failing_cond(s, a)

          for cond_fn, body_fn, expected_err in (
              (lambda s, a: s < 2, body_raising_after_check, "body"),
              (cond_raising_after_check, lambda s, a: (s + 1, a + 1.0), "cond"),
          ):
            with self.assertRaisesRegex(  # ASSERT_RAISES_OK=verifying multi-device restore after exception
                ValueError, f"simulated {expected_err} failure"
            ):
              torch.ops.higher_order.while_loop(
                  cond_fn, body_fn, (ph_step, ph_x), ()
              )
            self.assertIs(installed_export_gens.get(0), outer_gen)
            self.assertIs(installed_export_gens.get(1), outer_gen1)
            self.assertEqual(
                tpu_torch_compile.get_device_state_tensor(
                    _device_ops_backend.get_default_generator(0)
                ).data_ptr(),
                outer_state_ptr,
            )
            self.assertEqual(
                tpu_torch_compile.get_device_state_tensor(
                    _device_ops_backend.get_default_generator(1)
                ).data_ptr(),
                other_state_ptr,
            )
    finally:
      tpu_torch_compile.clear_export_mode_default_device_generators()

  @parameterized.named_parameters(
      dict(testcase_name="eager_strict", compiled=False),
      dict(testcase_name="compiled", compiled=True),
  )
  def test_non_overlapping_strided_view_additional_input(self, compiled: bool):
    base = torch.arange(10, dtype=torch.float32, device=self.device).reshape(
        2, 5
    )
    extra = base[:, ::2]
    step0 = torch.tensor(0, dtype=torch.int32, device=self.device)
    acc0 = torch.zeros((2, 3), dtype=torch.float32, device=self.device)

    def fn(s, a, ext):
      return torch.while_loop(
          lambda idx, t: idx < 2,
          lambda idx, t: (idx + 1, t + ext),
          (s, a),
      )

    out_step, out_acc = self._run(fn, step0, acc0, extra, compiled=compiled)
    self.assertEqual(int(out_step.cpu()), 2)
    expected = torch.tensor(
        [[0.0, 4.0, 8.0], [10.0, 14.0, 18.0]], dtype=torch.float32
    )
    self.assertEqual(out_acc.cpu().tolist(), expected.tolist())

  @parameterized.named_parameters(
      dict(testcase_name="eager_strict", compiled=False),
      dict(testcase_name="compiled", compiled=True),
  )
  def test_zero_element_normal_in_body(self, compiled: bool):
    step0 = torch.tensor(0, dtype=torch.int32, device=self.device)
    acc0 = torch.zeros((2,), dtype=torch.float32, device=self.device)

    def fn(s, a):
      def body(idx, t):
        # `empty_noise.sum()` keeps the 0-element `normal` op live in the traced
        # graph so `body_rng_begin` is referenced even though the generator
        # state tensor itself is unchanged (`uses_placeholder` branch).
        empty_noise = torch.normal(torch.zeros((0,), device=t.device), 1.0)
        return idx + 1, t + 1.0 + empty_noise.sum()

      return torch.while_loop(lambda idx, t: idx < 3, body, (s, a))

    torch.tpu.manual_seed(42)
    baseline_after = torch.rand((4,), device=self.device).cpu()

    torch.tpu.manual_seed(42)
    out_step, out_acc = self._run(fn, step0, acc0, compiled=compiled)
    actual_after = torch.rand((4,), device=self.device).cpu()

    self.assertEqual(int(out_step.cpu()), 3)
    self.assertEqual(out_acc.cpu().tolist(), [3.0, 3.0])
    # A 0-element normal draw leaves Philox state unchanged across iterations.
    utils.assert_close(actual_after, baseline_after)

  def test_nested_trace_non_rng_without_export_generator(self):
    # Tracing inside `_INTERNAL_COMPILE_FX_GRAPH` with no export-mode generator
    # installed must succeed for non-RNG loops and leave no override behind.
    tpu_torch_compile.clear_export_mode_default_device_generators()
    with execution_mode.set_eager_mode(
        execution_mode.EagerMode._INTERNAL_COMPILE_FX_GRAPH
    ):
      ph_step = tpu_torch_compile.placeholder([], torch.int32)
      ph_x = tpu_torch_compile.placeholder([2], torch.float32)
      out_step_ph, out_x_ph = torch.ops.higher_order.while_loop(
          lambda s, a: s < 3, lambda s, a: (s + 1, a + 2.0), (ph_step, ph_x), ()
      )
      compile_res = tpu_torch_compile.traverse_and_compile(
          [out_step_ph, out_x_ph], [ph_step, ph_x]
      )
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=verifying no override leaked
          RuntimeError, "expected export mode default generator to be set"
      ):
        _ = _device_ops_backend.get_default_generator(0)

    out_step, out_x = tpu_torch_compile.execute(
        compile_res.executable,
        [
            torch.tensor(0, dtype=torch.int32, device=self.device),
            torch.ones((2,), dtype=torch.float32, device=self.device),
        ],
    )
    utils.assert_close(out_step.cpu(), torch.tensor(3, dtype=torch.int32))
    utils.assert_close(out_x.cpu(), torch.full((2,), 7.0))

  def test_non_capture_build_mlir_error_propagates_unchanged(self):
    step = torch.tensor(0, dtype=torch.int32, device=self.device)
    q = torch.ones((2, 4, 16, 32), dtype=torch.float32, device=self.device)
    mask = torch.ones((2, 4, 16, 16), dtype=torch.bool, device=self.device)

    def body_with_lowering_error(s, x, attn_bias):
      out = torch.ops.aten._scaled_dot_product_fused_attention_overrideable(  # pylint: disable=protected-access
          x, x, x, attn_bias=attn_bias
      )[
          0
      ]
      return s + 1, out

    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=verifying non-capture RuntimeError re-raise
        RuntimeError, "boolean mask is not supported"
    ) as ctx:
      torch.ops.higher_order.while_loop(
          lambda s, x, m: s < 1,
          body_with_lowering_error,
          (step, q),
          (mask,),
      )
    self.assertNotIn("captured an external tensor", str(ctx.exception))

  def test_isolated_export_generator_rejects_outer_and_multi_device(self):
    step0 = torch.tensor(0, dtype=torch.int32, device=self.device)
    x0 = torch.zeros((4,), dtype=torch.float32, device=self.device)

    # 1. Explicit generator captured from an outer trace must be rejected in
    # both `cond_fn` and `body_fn` without mutating the outer generator state.
    outer_gen = _device_ops_backend.make_export_mode_placeholder_generator(0)
    outer_state_ptr = tpu_torch_compile.get_device_state_tensor(
        outer_gen
    ).data_ptr()
    try:
      tpu_torch_compile.set_export_mode_default_device_generator(outer_gen, 0)
      with execution_mode.set_eager_mode(
          execution_mode.EagerMode._INTERNAL_COMPILE_FX_GRAPH
      ):
        ph_step = tpu_torch_compile.placeholder([], torch.int32)
        ph_x = tpu_torch_compile.placeholder([4], torch.float32)

        def cond_with_outer_unused(s, a):
          del a
          _ = torch.rand((4,), device=self.device, generator=outer_gen)
          return s < 2

        def body_with_outer_unused(s, a):
          _ = torch.rand((4,), device=self.device, generator=outer_gen)
          return s + 1, a + 1.0

        def body_with_outer_used(s, a):
          return s + 1, a + torch.rand(
              (4,), device=self.device, generator=outer_gen
          )

        for cond_fn, body_fn in (
            (cond_with_outer_unused, lambda s, a: (s + 1, a + 1.0)),
            (lambda s, a: s < 2, body_with_outer_unused),
            (lambda s, a: s < 2, body_with_outer_used),
        ):
          with self.assertRaisesRegex(  # ASSERT_RAISES_OK=verifying outer generator isolation inside while_loop
              NotImplementedError,
              "explicit TPU generator is not supported during graph tracing",
          ):
            torch.ops.higher_order.while_loop(
                cond_fn, body_fn, (ph_step, ph_x), ()
            )
          self.assertEqual(
              tpu_torch_compile.get_device_state_tensor(outer_gen).data_ptr(),
              outer_state_ptr,
          )
    finally:
      tpu_torch_compile.clear_export_mode_default_device_generators()

    # 2. Reading `torch.tpu.default_generators` during isolated subgraph
    # tracing on a multi-device host must not install overrides on other TPUs.
    orig_make_placeholder = (
        _device_ops_backend.make_export_mode_placeholder_generator
    )
    orig_set_export_gen = (
        tpu_torch_compile.set_export_mode_default_device_generator
    )
    with (
        mock.patch.object(
            _device_ops_backend,
            "get_addressable_device_count",
            return_value=2,
        ),
        mock.patch.object(
            _device_ops_backend,
            "make_export_mode_placeholder_generator",
            side_effect=lambda dev: orig_make_placeholder(
                0 if dev == 1 else dev
            ),
        ),
        mock.patch.object(
            tpu_torch_compile,
            "set_export_mode_default_device_generator",
            side_effect=lambda gen, dev: (
                orig_set_export_gen(gen, 0) if dev == 0 else None
            ),
        ),
    ):
      seen_devices = {}

      def body_reading_default_generators(s, a):
        gens = torch.tpu.default_generators
        seen_devices["len"] = len(gens)
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=verifying no override installed on device 1
            RuntimeError,
            r"expected (export mode default generator to be set for device 1|"
            r"device_index between 0 and 0, got 1)",
        ):
          _ = _device_ops_backend.get_default_generator(1)
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=verifying detached device 1 generator cannot be passed explicitly
            NotImplementedError,
            "explicit TPU generator is not supported during graph tracing",
        ):
          _ = torch.rand((4,), device=self.device, generator=gens[1])
        draw = torch.rand((4,), device=self.device, generator=gens[0])
        return s + 1, a + draw

      out_s, out_a = self._run(
          lambda s, a: torch.ops.higher_order.while_loop(
              lambda si, ai: si < 2,
              body_reading_default_generators,
              (s, a),
              (),
          ),
          step0,
          x0,
          compiled=False,
      )
      self.assertEqual(seen_devices.get("len"), 2)
      self.assertEqual(int(out_s.cpu()), 2)
      self.assertEqual(out_a.shape, (4,))

    # 3. Nested `while_loop` tracing must reject `outer_gen` captured from
    # `outer_body`, yet restore `outer_gen` so `outer_body` can keep using it
    # after a clean inner RNG loop finishes.
    def outer_body_rejecting_inner_outer_gen(s, a):
      outer_gen = torch.tpu.default_generators[0]
      zero = torch.tensor(0, dtype=torch.int32, device=self.device)

      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=verifying outer generator cannot be captured into inner cond_fn
          NotImplementedError,
          "explicit TPU generator is not supported during graph tracing",
      ):
        torch.ops.higher_order.while_loop(
            lambda is_, ia: (
                torch.rand((1,), device=self.device, generator=outer_gen).sum()
                >= 0
            )
            & (is_ < 1),
            lambda is_, ia: (is_ + 1, ia),
            (zero, a),
            (),
        )

      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=verifying outer generator cannot be captured into inner body_fn
          NotImplementedError,
          "explicit TPU generator is not supported during graph tracing",
      ):
        torch.ops.higher_order.while_loop(
            lambda is_, ia: is_ < 1,
            lambda is_, ia: (
                is_ + 1,
                ia + torch.rand((4,), device=self.device, generator=outer_gen),
            ),
            (zero, a),
            (),
        )

      _, inner_a = torch.ops.higher_order.while_loop(
          lambda is_, ia: is_ < 2,
          lambda is_, ia: (is_ + 1, ia + torch.rand((4,), device=self.device)),
          (zero, a),
          (),
      )
      outer_draw = torch.rand((4,), device=self.device, generator=outer_gen)
      return s + 1, inner_a + outer_draw

    nested_s, nested_a = self._run(
        lambda s, a: torch.ops.higher_order.while_loop(
            lambda os_, oa: os_ < 2,
            outer_body_rejecting_inner_outer_gen,
            (s, a),
            (),
        ),
        step0,
        x0,
        compiled=False,
    )
    self.assertEqual(int(nested_s.cpu()), 2)
    self.assertEqual(nested_a.shape, (4,))
    self.assertTrue(torch.isfinite(nested_a.cpu()).all())

  @parameterized.named_parameters(
      dict(testcase_name="eager_strict", mode="eager_strict"),
      dict(testcase_name="eager_defer", mode="eager_defer"),
      dict(testcase_name="direct_hop", mode="direct_hop"),
      dict(testcase_name="compiled", mode="compiled"),
  )
  def test_inline_torch_tensor_literals_in_cond_and_body(self, mode: str):
    step0 = torch.tensor(0, dtype=torch.int32, device=self.device)
    acc0 = torch.tensor([10.0, 20.0], dtype=torch.float32, device=self.device)

    def fn(s0, a0):
      def cond_fn(s, a):
        del a
        return s < torch.tensor(3, dtype=torch.int32, device=s.device)

      def body_fn(s, a):
        inc = torch.tensor([1.0, 2.0], dtype=a.dtype, device=a.device)
        return s + 1, a + inc

      if mode == "direct_hop":
        return torch.ops.higher_order.while_loop(cond_fn, body_fn, (s0, a0), ())
      return while_loop(cond_fn, body_fn, (s0, a0))

    if mode == "compiled":
      out_s, out_a = self._run(fn, step0, acc0, compiled=True)
    elif mode == "eager_defer":
      with execution_mode.set_eager_mode(
          execution_mode.EagerMode.DEFER_AND_FUSE
      ):
        out_s, out_a = fn(step0, acc0)
    else:
      out_s, out_a = self._run(fn, step0, acc0, compiled=False)

    utils.assert_close(out_s.cpu(), torch.tensor(3, dtype=torch.int32))
    utils.assert_close(out_a.cpu(), torch.tensor([13.0, 26.0]))

    # Captured external tensors alongside inline literals must still fail.
    external = torch.ones((2,), dtype=torch.float32, device=self.device)
    torch.accelerator.synchronize()
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=verifying external captures remain rejected alongside inline literals
        RuntimeError, "captured an external tensor"
    ):
      torch.ops.higher_order.while_loop(
          lambda s, a: s < torch.tensor(2, dtype=torch.int32, device=s.device),
          lambda s, a: (
              s + 1,
              a
              + torch.tensor([1.0, 2.0], dtype=a.dtype, device=a.device)
              + external,
          ),
          (step0, acc0),
          (),
      )

  def test_while_loop_lifted_fp4_constant(self):
    """Lifting float4_e2m1fn_x2 constants unpacks odd and even packed shapes."""
    step0 = torch.tensor(0, dtype=torch.int32, device=self.device)
    cases = (
        torch.tensor([0x12, 0x34, 0x56], dtype=torch.uint8).view(
            torch.float4_e2m1fn_x2
        ),
        torch.arange(1, 9, dtype=torch.uint8)
        .reshape(2, 4)
        .view(torch.float4_e2m1fn_x2),
    )
    for raw_cpu in cases:
      with self.subTest(shape=tuple(raw_cpu.shape)):
        tpu_fp4 = raw_cpu.to(self.device)
        init_fp4 = torch.zeros_like(raw_cpu).to(self.device)
        out_s, out_fp4 = torch.ops.higher_order.while_loop(
            lambda s, a: s < 2,
            lambda s, a: (s + 1, torch.ops.aten.lift_fresh(tpu_fp4)),
            (step0, init_fp4),
            (),
        )
        utils.assert_close(out_s.cpu(), torch.tensor(2, dtype=torch.int32))
        self.assertEqual(out_fp4.dtype, torch.float4_e2m1fn_x2)
        self.assertEqual(out_fp4.shape, raw_cpu.shape)
        self.assertTrue(
            torch.equal(
                out_fp4.view(torch.uint8).cpu(), raw_cpu.view(torch.uint8)
            )
        )

  def test_compiled_split_graph_rng_parity(self):
    step0 = torch.tensor(0, dtype=torch.int32, device=self.device)
    acc0 = torch.zeros((4,), dtype=torch.float32, device=self.device)
    x0 = torch.ones((4,), dtype=torch.float32, device=self.device)

    const_step0 = torch.tensor(0, dtype=torch.int32, device=self.device)
    const_acc0 = torch.zeros((4,), dtype=torch.float32, device=self.device)
    torch.accelerator.synchronize()

    def rand_then_loop(x, s0, a0):
      mid = (x + 1.0).cpu().to(x.device)
      r1 = torch.rand_like(mid)
      _, loop_out = while_loop(
          lambda s, a: s < 2,
          lambda s, a: (s + 1, a + torch.rand((4,), device=a.device)),
          (s0, a0),
      )
      return r1, loop_out

    def loop_then_rand(x, s0):
      mid = (x + 1.0).cpu().to(x.device)
      _, loop_out = while_loop(
          lambda s, a: s < 2,
          lambda s, a: (s + 1, a + torch.rand((4,), device=a.device)),
          (s0, mid),
      )
      r2 = torch.rand((4,), device=x.device)
      return loop_out, r2

    def const_loop_to_cpu(x):
      r0 = torch.rand_like(x)
      _, loop_out = while_loop(
          lambda s, a: s < 2,
          lambda s, a: (s + 1, a + torch.rand((4,), device=a.device)),
          (const_step0, const_acc0),
      )
      return r0, loop_out.cpu()

    # Confirm Dynamo lifts closed-over `const_step0`/`const_acc0` as `get_attr`.
    traced_const = proxy_tensor.make_fx(const_loop_to_cpu)(x0)
    const_loop_nodes = [
        n
        for n in traced_const.graph.nodes
        if n.target is torch.ops.higher_order.while_loop
    ]
    self.assertLen(const_loop_nodes, 1)
    self.assertTrue(
        all(n.op == "get_attr" for n in const_loop_nodes[0].all_input_nodes)
    )

    def rand_then_nested_loop(x, s0, a0):
      mid = (x + 1.0).cpu().to(x.device)
      r1 = torch.rand_like(mid)

      def outer_body(s, a):
        zero = torch.zeros_like(s)
        _, inner_a = while_loop(
            lambda is_, ia: is_ < 2,
            lambda is_, ia: (is_ + 1, ia + torch.rand((4,), device=ia.device)),
            (zero, a),
        )
        return s + 1, inner_a

      _, loop_out = while_loop(
          lambda s, a: s < 2,
          outer_body,
          (s0, a0),
      )
      return r1, loop_out

    cases = (
        ("rand_then_loop", rand_then_loop, (x0, step0, acc0)),
        ("loop_then_rand", loop_then_rand, (x0, step0)),
        ("const_loop_to_cpu", const_loop_to_cpu, (x0,)),
        ("rand_then_nested_loop", rand_then_nested_loop, (x0, step0, acc0)),
    )
    for name, fn, args in cases:
      with self.subTest(case=name):
        compiled_fn = torch.compile(
            fn, backend="tpu", fullgraph=True, dynamic=False
        )
        for idx, seed in enumerate((11, 23)):
          torch.tpu.manual_seed(seed)
          eager_outs = [t.cpu() for t in fn(*args)]
          after_eager = torch.rand((4,), device=self.device).cpu()

          torch.tpu.manual_seed(seed)
          if idx == 0:
            with self.assertLogs(
                logging.get_absl_logger(), level="INFO"
            ) as logs:
              compiled_outs = [t.cpu() for t in compiled_fn(*args)]
            partitions = [
                int(n)
                for n in re.findall(
                    r"Split graph into (\d+) partitions", "\n".join(logs.output)
                )
            ]
            self.assertNotEmpty(partitions)
            self.assertGreater(max(partitions), 1)
          else:
            compiled_outs = [t.cpu() for t in compiled_fn(*args)]
          after_compiled = torch.rand((4,), device=self.device).cpu()

          for compiled_t, eager_t in zip(
              compiled_outs, eager_outs, strict=True
          ):
            utils.assert_close(compiled_t, eager_t)
          utils.assert_close(after_compiled, after_eager)


if __name__ == "__main__":
  absltest.main()
