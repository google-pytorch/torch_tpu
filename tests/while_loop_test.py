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

import gc
import importlib
import operator
import unittest.mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import torch
from torch._higher_order_ops import while_loop
from torch._subclasses import fake_tensor
import torch.export
from torch.fx.experimental import symbolic_shapes
from torch_tpu._internal import execution_mode
from torch_tpu._internal import pallas
from torch_tpu._internal import testing as tt_testing
from torch_tpu._internal.compile import compiler
from torch_tpu._internal.compile import debug as tpu_debug
from torch_tpu._internal.compile import split_compiler
from torch_tpu._internal.compile import tpu_torch_compile
from torch_tpu._internal.compile import while_loop as tpu_while_loop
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
    for i in range(len(all_draws)):
      for j in range(i + 1, len(all_draws)):
        self.assertFalse(
            torch.equal(all_draws[i], all_draws[j]),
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
        # 3. On multi-device hosts, export generators installed on other TPU
        # devices must be cleared during subgraph tracing so RNG ops targeting
        # another device cannot mutate the outer trace's generator state.
        if _device_ops_backend.get_addressable_device_count() >= 2:
          other_gen = (
              _device_ops_backend.make_export_mode_placeholder_generator(1)
          )
          other_state_ptr = tpu_torch_compile.get_device_state_tensor(
              other_gen
          ).data_ptr()
          tpu_torch_compile.set_export_mode_default_device_generator(
              other_gen, 1
          )

          def other_device_rng_body(s, a):
            _ = torch.rand((2,), device="tpu:1")
            return s + 1, a + 1.0

          def other_device_rng_cond(s, a):
            del a
            _ = torch.rand((2,), device="tpu:1")
            return s < 2

          for cond_fn, body_fn in (
              (lambda s, a: s < 2, other_device_rng_body),
              (other_device_rng_cond, lambda s, a: (s + 1, a + 1.0)),
          ):
            with self.assertRaisesRegex(  # ASSERT_RAISES_OK=verifying cross-device export generator isolation
                RuntimeError,
                "expected export mode default generator to be set for device 1",
            ):
              torch.ops.higher_order.while_loop(
                  cond_fn, body_fn, (ph_step, ph_x), ()
              )
            restored_other = _device_ops_backend.get_default_generator(1)
            self.assertEqual(
                tpu_torch_compile.get_device_state_tensor(
                    restored_other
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

  @parameterized.named_parameters(
      dict(
          testcase_name="fp32_384mib",
          dtype=torch.float32,
          kv_shape=(32, 32, 128, 768),
          op_name="while_loop_test::kv_update_fp32",
      ),
      dict(
          testcase_name="fp8_384mib",
          dtype=torch.float8_e4m3fn,
          kv_shape=(32, 32, 128, 3072),
          op_name="while_loop_test::kv_update_fp8",
      ),
  )
  def test_pallas_donated_carry_emits_buffer_donor_and_avoids_hbm_copy(
      self, dtype: torch.dtype, kv_shape: tuple[int, ...], op_name: str
  ):
    """Carry buffer donation keeps 384 MiB paged KV-cache updates in-place."""

    def _kv_update_jax(
        kv: jax.Array, update: jax.Array, slot: jax.Array
    ) -> jax.Array:
      return jax.lax.dynamic_update_slice(kv, update, (slot, 0, 0, 0))

    kv_update = pallas.jax_op(op_name, _kv_update_jax, donate_argnums=(0,))
    steps = 4

    def decode_loop(step0, kv, update_slice):
      def cond_fn(s, k):
        del k
        return s < steps

      def body_fn(s, k):
        next_k = kv_update(k, update_slice, s)
        return s + 1, next_k

      return while_loop(cond_fn, body_fn, (step0, kv))

    debugs: list[tpu_debug.TpuCompileDebug] = []
    compiled = torch.compile(
        decode_loop,
        backend="tpu",
        fullgraph=True,
        dynamic=False,
        options={"serializable": False, "debug_callback": debugs.append},
    )

    # Allocate a 384 MiB KV cache directly in `dtype` on TPU HBM (never
    # allocate a larger fp32 temporary or transfer the full buffer to CPU).
    kv = torch.zeros(kv_shape, dtype=dtype, device=self.device)
    self.assertEqual(kv.nbytes, 384 * 1024 * 1024)
    update_slice = torch.full(
        (1, *kv_shape[1:]), 2.0, dtype=dtype, device=self.device
    )
    step0 = torch.tensor(0, dtype=torch.int32, device=self.device)

    # Warmup compile + first run.
    out_step, kv = compiled(step0, kv, update_slice)
    torch.accelerator.synchronize()
    gc.collect()

    self.assertLen(debugs, 1)
    mlir_text = debugs[0].stablehlo_forward_text[0]
    self.assertIn("stablehlo.while", mlir_text)
    self.assertIn("jax.buffer_donor = true", mlir_text)

    # Steady-state measurement: reusing the 384 MiB KV buffer in-place must
    # stay well below +48 MiB (< 12.5% of buffer size).
    torch.accelerator.reset_peak_memory_stats()
    base_mem = torch.accelerator.memory_allocated()
    out_step, kv = compiled(step0, kv, update_slice)
    torch.accelerator.synchronize()
    peak_mem = torch.accelerator.max_memory_allocated()
    extra_mem = peak_mem - base_mem
    self.assertLess(
        extra_mem,
        kv.nbytes // 8,
        f"Expected donated carry peak HBM overhead < {kv.nbytes // 8} bytes, "
        f"got {extra_mem} bytes (base={base_mem}, peak={peak_mem})",
    )

    utils.assert_close(out_step.cpu(), torch.tensor(steps, dtype=torch.int32))
    # Verify updated pages [0..steps-1] hold 2.0 and untouched page `steps` is 0.
    for slot in range(steps):
      utils.assert_close(
          kv[slot, 0, 0, :8].to(torch.float32).cpu(),
          torch.full((8,), 2.0),
      )
    utils.assert_close(
        kv[steps, 0, 0, :8].to(torch.float32).cpu(),
        torch.zeros((8,)),
    )

  def test_pallas_donated_carry_eager_and_zero_trip(self):
    """Eager carry donation avoids HBM copies and handles zero-trip loops."""

    def _kv_update_jax(
        kv: jax.Array, update: jax.Array, slot: jax.Array
    ) -> jax.Array:
      return jax.lax.dynamic_update_slice(kv, update, (slot, 0, 0, 0))

    kv_update = pallas.jax_op(
        "while_loop_test::kv_update_eager", _kv_update_jax, donate_argnums=(0,)
    )
    kv_shape = (16, 16, 128, 1024)  # 128 MiB fp32
    steps = 3

    def run_eager(step_init, kv_buf, update_slice):
      return torch.ops.higher_order.while_loop(
          lambda s, k, upd: s < steps,
          lambda s, k, upd: (s + 1, kv_update(k, upd, s)),
          (step_init, kv_buf),
          (update_slice,),
      )

    kv = torch.zeros(kv_shape, dtype=torch.float32, device=self.device)
    self.assertEqual(kv.nbytes, 128 * 1024 * 1024)
    update_slice = torch.full(
        (1, *kv_shape[1:]), 3.0, dtype=torch.float32, device=self.device
    )
    step0 = torch.tensor(0, dtype=torch.int32, device=self.device)

    # Warmup compile + first strict eager run.
    with execution_mode.set_eager_mode(execution_mode.EagerMode.DEFER_NEVER):
      out_step, kv = run_eager(step0, kv, update_slice)
    torch.accelerator.synchronize()
    gc.collect()

    # Steady-state eager donation stays well below +16 MiB (< 12.5% of buffer).
    torch.accelerator.reset_peak_memory_stats()
    base_mem = torch.accelerator.memory_allocated()
    with execution_mode.set_eager_mode(execution_mode.EagerMode.DEFER_NEVER):
      out_step, kv = run_eager(step0, kv, update_slice)
    torch.accelerator.synchronize()
    peak_mem = torch.accelerator.max_memory_allocated()
    extra_mem = peak_mem - base_mem
    self.assertLess(
        extra_mem,
        kv.nbytes // 8,
        f"Expected eager donated carry peak HBM overhead < {kv.nbytes // 8}"
        f" bytes, got {extra_mem} bytes (base={base_mem}, peak={peak_mem})",
    )
    utils.assert_close(out_step.cpu(), torch.tensor(steps, dtype=torch.int32))
    utils.assert_close(kv[0, 0, 0, :8].cpu(), torch.full((8,), 3.0))
    utils.assert_close(kv[steps, 0, 0, :8].cpu(), torch.zeros((8,)))

    def _add_jax(a: jax.Array, b: jax.Array) -> jax.Array:
      return a + b

    donating_add = pallas.jax_op(
        "while_loop_test::donating_add_zero_trip",
        _add_jax,
        donate_argnums=(0,),
    )
    # Zero-trip donating loop returns the initial carry values intact.
    for compiled in (False, True):
      init_x = torch.full((4, 4), 5.0, dtype=torch.float32, device=self.device)
      init_s = torch.tensor(steps, dtype=torch.int32, device=self.device)
      delta = torch.ones((4, 4), dtype=torch.float32, device=self.device)

      def zero_trip_fn(s0, x0, d):
        return torch.ops.higher_order.while_loop(
            lambda s, x, inc: s < steps,
            lambda s, x, inc: (s + 1, donating_add(x, inc)),
            (s0, x0),
            (d,),
        )

      z_step, z_out = self._run(
          zero_trip_fn, init_s, init_x, delta, compiled=compiled
      )
      utils.assert_close(z_step.cpu(), torch.tensor(steps, dtype=torch.int32))
      utils.assert_close(z_out.cpu(), torch.full((4, 4), 5.0))

    # Non-donating loop leaves the caller's original carry intact in both modes.
    for compiled in (False, True):
      orig_x = torch.full((4, 4), 7.0, dtype=torch.float32, device=self.device)
      out_s, out_x = self._run(
          lambda s, x: torch.ops.higher_order.while_loop(
              lambda si, xi: si < 2,
              lambda si, xi: (si + 1, xi + 1.0),
              (s, x),
              (),
          ),
          step0,
          orig_x,
          compiled=compiled,
      )
      utils.assert_close(out_s.cpu(), torch.tensor(2, dtype=torch.int32))
      utils.assert_close(out_x.cpu(), torch.full((4, 4), 9.0))
      utils.assert_close(orig_x.cpu(), torch.full((4, 4), 7.0))

  def test_donated_carry_consumes_input_buffer(self):
    """Donated carries consume the caller's buffer in eager and compiled modes."""

    def _add_jax(a: jax.Array, b: jax.Array) -> jax.Array:
      return a + b

    donating_add = pallas.jax_op(
        "while_loop_test::donating_add_consumes_input",
        _add_jax,
        donate_argnums=(0,),
    )
    donated_re = (
        r"Buffer has been deleted or donated|cannot start a device to host copy"
        r" from a donated or deleted buffer"
    )
    step0 = torch.tensor(0, dtype=torch.int32, device=self.device)
    delta = torch.ones((4,), dtype=torch.float32, device=self.device)

    def run_loop(s0, x, d, limit):
      return torch.ops.higher_order.while_loop(
          lambda s, a, inc: s < limit,
          lambda s, a, inc: (s + 1, donating_add(a, inc)),
          (s0, x),
          (d,),
      )

    # 1. Eager donating loops consume a materialized caller carry in every
    # eager mode.
    for mode in (
        execution_mode.EagerMode.DEFER_NEVER,
        execution_mode.EagerMode.DEFER_AND_FUSE,
        execution_mode._EagerMode.INTERNAL_DEFER_ALL,
    ):
      with self.subTest(mode=mode.name):
        with execution_mode.set_eager_mode(mode):
          x_eager = torch.zeros((4,), dtype=torch.float32, device=self.device)
          # Materialize the carry: deferred modes fuse a still-deferred carry
          # into the loop's program instead of donating it.
          x_eager.cpu()
          _, out_eager = run_loop(step0, x_eager, delta, limit=2)
        utils.assert_close(out_eager.cpu(), torch.full((4,), 2.0))
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=verifies donated buffer consumption
            RuntimeError, donated_re
        ):
          x_eager.cpu()

    # 2. Eager zero-trip donating loops still consume the caller's carry, and
    # caller-held views sharing the carry's StorageImpl are consumed with it
    # (eager exclusivity checks storages, not views).
    with execution_mode.set_eager_mode(execution_mode.EagerMode.DEFER_NEVER):
      x_zero = torch.full((2, 4), 5.0, dtype=torch.float32, device=self.device)
      v_zero = x_zero[0]
      _, out_zero = run_loop(step0, x_zero, delta, limit=0)
    utils.assert_close(out_zero.cpu(), torch.full((2, 4), 5.0))
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=verifies donated buffer consumption
        RuntimeError, donated_re
    ):
      x_zero.cpu()
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=verifies donated buffer consumption
        RuntimeError, donated_re
    ):
      v_zero.cpu()

    # 3. Compiled donating loops consume the passed buffer unconditionally,
    # including when a shallow clone shares the underlying device buffer.
    # TODO: b/595969415 - Known limitation matching compiled Pallas donation:
    # torch.compile emits jax.buffer_donor unconditionally without a runtime
    # storage-exclusivity check.
    compiled = torch.compile(
        lambda s0, x, d: run_loop(s0, x, d, limit=2),
        backend="tpu",
        fullgraph=True,
        dynamic=False,
    )
    x_comp = torch.zeros((4,), dtype=torch.float32, device=self.device)
    x_comp_clone = x_comp.clone()
    _, out_comp = compiled(step0, x_comp, delta)
    utils.assert_close(out_comp.cpu(), torch.full((4,), 2.0))
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=verifies donated buffer consumption
        RuntimeError, donated_re
    ):
      x_comp.cpu()
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=verifies donated buffer consumption
        RuntimeError, donated_re
    ):
      x_comp_clone.cpu()

  def test_eager_donation_elides_for_clone_and_cow(self):
    """Eager donation elides when another live storage or COW clone shares it."""

    def _add_jax(a: jax.Array, b: jax.Array) -> jax.Array:
      return a + b

    donating_add = pallas.jax_op(
        "while_loop_test::donating_add_clone_elision",
        _add_jax,
        donate_argnums=(0,),
    )
    step0 = torch.tensor(0, dtype=torch.int32, device=self.device)
    delta = torch.ones((4,), dtype=torch.float32, device=self.device)

    for mode in (
        execution_mode.EagerMode.DEFER_NEVER,
        execution_mode.EagerMode.DEFER_AND_FUSE,
        execution_mode._EagerMode.INTERNAL_DEFER_ALL,
    ):
      with self.subTest(mode=mode.name):
        with execution_mode.set_eager_mode(mode):
          x_shared = torch.full(
              (4,), 3.0, dtype=torch.float32, device=self.device
          )
          # Materialize the carry so deferred modes check it for donation
          # rather than fusing it into the loop's program.
          x_shared.cpu()
          x_clone = x_shared.clone()
          _, out_shared = torch.ops.higher_order.while_loop(
              lambda s, a, d: s < 2,
              lambda s, a, d: (s + 1, donating_add(a, d)),
              (step0, x_shared),
              (delta,),
          )
        utils.assert_close(out_shared.cpu(), torch.full((4,), 5.0))
        utils.assert_close(x_shared.cpu(), torch.full((4,), 3.0))
        utils.assert_close(x_clone.cpu(), torch.full((4,), 3.0))

    # Copy-on-write lazy clone keeps live_data_ptrs == 1, so FilterCowDonated
    # must elide donation to protect both handles.
    with execution_mode.set_eager_mode(execution_mode.EagerMode.DEFER_NEVER):
      x_cow = torch.full((4,), 4.0, dtype=torch.float32, device=self.device)
      y_cow = torch._lazy_clone(x_cow)
      _, out_cow = torch.ops.higher_order.while_loop(
          lambda s, a, d: s < 2,
          lambda s, a, d: (s + 1, donating_add(a, d)),
          (step0, x_cow),
          (delta,),
      )
    utils.assert_close(out_cow.cpu(), torch.full((4,), 6.0))
    utils.assert_close(x_cow.cpu(), torch.full((4,), 4.0))
    utils.assert_close(y_cow.cpu(), torch.full((4,), 4.0))

  def test_compiled_donating_while_loop_returning_carry_placeholder(self):
    """SplitCompiler keeps returned carry placeholders valid under donation."""

    def _add_jax(a: jax.Array, b: jax.Array) -> jax.Array:
      return a + b

    donating_add = pallas.jax_op(
        "while_loop_test::donating_add_returned_carry",
        _add_jax,
        donate_argnums=(0,),
    )

    class _CondMod(torch.nn.Module):

      def forward(self, s, k, d):
        del k, d
        return s < 2

    class _BodyMod(torch.nn.Module):

      def forward(self, s, k, d):
        return (
            s + 1,
            torch.ops.while_loop_test.donating_add_returned_carry.default(k, d),
        )

    del donating_add
    cond_gm = torch.fx.symbolic_trace(_CondMod())
    body_gm = torch.fx.symbolic_trace(_BodyMod())
    root = torch.nn.Module()
    root.add_module("cond_fn", cond_gm)
    root.add_module("body_fn", body_gm)
    graph = torch.fx.Graph()
    p_step = graph.placeholder("step")
    p_kv = graph.placeholder("kv")
    p_delta = graph.placeholder("delta")
    g_cond = graph.get_attr("cond_fn")
    g_body = graph.get_attr("body_fn")
    loop_out = graph.call_function(
        torch.ops.higher_order.while_loop,
        (g_cond, g_body, (p_step, p_kv), (p_delta,)),
    )
    out_step_node = graph.call_function(operator.getitem, (loop_out, 0))
    out_kv_node = graph.call_function(operator.getitem, (loop_out, 1))
    graph.output((out_step_node, out_kv_node, p_kv, p_delta))
    gm = torch.fx.GraphModule(root, graph)

    step0 = torch.tensor(0, dtype=torch.int32, device=self.device)
    kv = torch.full((2, 4), 1.0, dtype=torch.float32, device=self.device)
    delta = torch.full((2, 4), 2.0, dtype=torch.float32, device=self.device)

    with fake_tensor.FakeTensorMode(
        shape_env=symbolic_shapes.ShapeEnv()
    ) as fake_mode:
      fake_inputs = tuple(
          fake_mode.from_tensor(t, static_shapes=True)
          for t in (step0, kv, delta)
      )
      executable = split_compiler.SplitCompiler(compiler.StaticCompiler())(
          gm, fake_inputs
      )
    out_step, out_kv, returned_kv, returned_delta = executable(step0, kv, delta)
    utils.assert_close(out_step.cpu(), torch.tensor(2, dtype=torch.int32))
    utils.assert_close(out_kv.cpu(), torch.full((2, 4), 5.0))
    utils.assert_close(returned_kv.cpu(), torch.full((2, 4), 1.0))
    self.assertIs(returned_delta, delta)
    utils.assert_close(returned_delta.cpu(), torch.full((2, 4), 2.0))

    # Positive control: compiling an identical graph without returning `p_kv`
    # does not clone it, so compiled donation consumes `kv_ctrl`.
    ctrl_graph = torch.fx.Graph()
    cp_step = ctrl_graph.placeholder("step")
    cp_kv = ctrl_graph.placeholder("kv")
    cp_delta = ctrl_graph.placeholder("delta")
    cg_cond = ctrl_graph.get_attr("cond_fn")
    cg_body = ctrl_graph.get_attr("body_fn")
    c_loop_out = ctrl_graph.call_function(
        torch.ops.higher_order.while_loop,
        (cg_cond, cg_body, (cp_step, cp_kv), (cp_delta,)),
    )
    c_out_step = ctrl_graph.call_function(operator.getitem, (c_loop_out, 0))
    c_out_kv = ctrl_graph.call_function(operator.getitem, (c_loop_out, 1))
    ctrl_graph.output((c_out_step, c_out_kv, cp_delta))
    ctrl_gm = torch.fx.GraphModule(root, ctrl_graph)
    kv_ctrl = torch.full((2, 4), 1.0, dtype=torch.float32, device=self.device)
    with fake_tensor.FakeTensorMode(
        shape_env=symbolic_shapes.ShapeEnv()
    ) as fake_mode:
      fake_inputs = tuple(
          fake_mode.from_tensor(t, static_shapes=True)
          for t in (step0, kv_ctrl, delta)
      )
      ctrl_exec = split_compiler.SplitCompiler(compiler.StaticCompiler())(
          ctrl_gm, fake_inputs
      )
    c_s, c_kv, _ = ctrl_exec(step0, kv_ctrl, delta)
    utils.assert_close(c_s.cpu(), torch.tensor(2, dtype=torch.int32))
    utils.assert_close(c_kv.cpu(), torch.full((2, 4), 5.0))
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=verifies donated buffer consumption
        RuntimeError, r"donated or deleted buffer"
    ):
      kv_ctrl.cpu()

  def test_donated_carry_elides_donation_on_aliased_views(self):
    """Eager donation elides when a carry aliases another carry or input view."""

    def _add_jax(a: jax.Array, b: jax.Array) -> jax.Array:
      return a + b

    donating_add = pallas.jax_op(
        "while_loop_test::donating_add_slices", _add_jax, donate_argnums=(0,)
    )
    step0 = torch.tensor(0, dtype=torch.int32, device=self.device)

    # Full-storage carry paired with a transposed view of the same storage
    # (`x` and `x.t()`) must elide donation via the StorageImpl check in
    # ExtractDonatedCarryIndices (live_data_ptrs() alone would be 1).
    x = torch.arange(9, dtype=torch.float32, device=self.device).reshape(3, 3)
    x_t = x.t()
    with execution_mode.set_eager_mode(execution_mode.EagerMode.DEFER_NEVER):
      out_s2, out_x, out_xt = torch.ops.higher_order.while_loop(
          lambda s, a, b: s < 2,
          lambda s, a, b: (s + 1, donating_add(a, b), b + 1.0),
          (step0, x, x_t),
          (),
      )
    orig_x = torch.arange(9, dtype=torch.float32).reshape(3, 3)
    orig_xt = orig_x.t()
    utils.assert_close(x.cpu(), orig_x)
    utils.assert_close(x_t.cpu(), orig_xt)
    utils.assert_close(out_s2.cpu(), torch.tensor(2, dtype=torch.int32))
    utils.assert_close(out_x.cpu(), orig_x + 2 * orig_xt + 1.0)
    utils.assert_close(out_xt.cpu(), orig_xt + 2.0)

    # Full-storage carry paired with a view passed in `additional_inputs` must
    # also elide donation via the j >= num_carries StorageImpl check.
    x2 = torch.arange(9, dtype=torch.float32, device=self.device).reshape(3, 3)
    x2_t = x2.t()
    with execution_mode.set_eager_mode(execution_mode.EagerMode.DEFER_NEVER):
      out_s3, out_x2 = torch.ops.higher_order.while_loop(
          lambda s, a, b: s < 2,
          lambda s, a, b: (s + 1, donating_add(a, b)),
          (step0, x2),
          (x2_t,),
      )
    utils.assert_close(x2.cpu(), orig_x)
    utils.assert_close(out_s3.cpu(), torch.tensor(2, dtype=torch.int32))
    utils.assert_close(out_x2.cpu(), orig_x + 2 * orig_xt)

  @parameterized.named_parameters(
      dict(testcase_name="eager_strict", compiled=False),
      dict(testcase_name="compiled", compiled=True),
  )
  def test_nested_donating_while_loop(self, compiled: bool):
    """Donation propagates through nested while_loops in eager and compiled."""

    def _add_jax(a: jax.Array, b: jax.Array) -> jax.Array:
      return a + b

    donating_add = pallas.jax_op(
        "while_loop_test::nested_donating_add",
        _add_jax,
        donate_argnums=(0,),
    )

    def nested_fn(outer_step, buf, inc):
      def inner_loop(s, b, d):
        return torch.ops.higher_order.while_loop(
            lambda is_, ib, id_: is_ < 2,
            lambda is_, ib, id_: (is_ + 1, donating_add(ib, id_)),
            (torch.zeros_like(s), b),
            (d,),
        )[1]

      return torch.ops.higher_order.while_loop(
          lambda os, ob, od: os < 2,
          lambda os, ob, od: (os + 1, inner_loop(os, ob, od)),
          (outer_step, buf),
          (inc,),
      )

    step0 = torch.tensor(0, dtype=torch.int32, device=self.device)
    buf = torch.full((4,), 1.0, dtype=torch.float32, device=self.device)
    inc = torch.ones((4,), dtype=torch.float32, device=self.device)

    if compiled:
      debugs: list[tpu_debug.TpuCompileDebug] = []
      compiled_fn = torch.compile(
          nested_fn,
          backend="tpu",
          fullgraph=True,
          dynamic=False,
          options={"serializable": False, "debug_callback": debugs.append},
      )
      out_s, out_buf = compiled_fn(step0, buf, inc)
      self.assertLen(debugs, 1)
      self.assertIn(
          "jax.buffer_donor = true", debugs[0].stablehlo_forward_text[0]
      )
      utils.assert_close(out_s.cpu(), torch.tensor(2, dtype=torch.int32))
      utils.assert_close(out_buf.cpu(), torch.full((4,), 5.0))
    else:
      out_s, out_buf = self._run(nested_fn, step0, buf, inc, compiled=False)
      utils.assert_close(out_s.cpu(), torch.tensor(2, dtype=torch.int32))
      utils.assert_close(out_buf.cpu(), torch.full((4,), 5.0))
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=verifies donated buffer consumption
          RuntimeError, r"donated or deleted buffer"
      ):
        buf.cpu()

  @parameterized.named_parameters(
      dict(testcase_name="eager_strict", compiled=False),
      dict(testcase_name="compiled", compiled=True),
  )
  def test_rng_with_donating_while_loop(self, compiled: bool):
    """Carry donation preserves RNG carry determinism without donating RNG."""

    def _add_jax(a: jax.Array, b: jax.Array) -> jax.Array:
      return a + b

    donating_add = pallas.jax_op(
        "while_loop_test::rng_donating_add",
        _add_jax,
        donate_argnums=(0,),
    )

    def rng_donating_fn(step0, acc):
      def cond_fn(s, a):
        del a
        return s < 3

      def body_fn(s, a):
        noise = torch.rand((4,), dtype=torch.float32, device=a.device)
        return s + 1, donating_add(a, noise)

      return torch.ops.higher_order.while_loop(
          cond_fn, body_fn, (step0, acc), ()
      )

    torch.manual_seed(123)
    ref_s = torch.zeros((), dtype=torch.int32, device=self.device)
    ref_acc = torch.zeros((4,), dtype=torch.float32, device=self.device)
    for _ in range(3):
      ref_acc = ref_acc + torch.rand(
          (4,), dtype=torch.float32, device=self.device
      )
    ref_after = torch.rand((4,), dtype=torch.float32, device=self.device)

    torch.manual_seed(123)
    acc = torch.zeros((4,), dtype=torch.float32, device=self.device)
    if compiled:
      debugs: list[tpu_debug.TpuCompileDebug] = []
      compiled_fn = torch.compile(
          rng_donating_fn,
          backend="tpu",
          fullgraph=True,
          dynamic=False,
          options={"serializable": False, "debug_callback": debugs.append},
      )
      out_s, out_acc = compiled_fn(ref_s, acc)
      self.assertLen(debugs, 1)
      mlir_text = debugs[0].stablehlo_forward_text[0]
      self.assertEqual(mlir_text.count("jax.buffer_donor = true"), 1)
      after = torch.rand((4,), dtype=torch.float32, device=self.device)
      utils.assert_close(out_s.cpu(), torch.tensor(3, dtype=torch.int32))
      utils.assert_close(out_acc.cpu(), ref_acc.cpu())
      utils.assert_close(after.cpu(), ref_after.cpu())
    else:
      out_s, out_acc = self._run(rng_donating_fn, ref_s, acc, compiled=False)
      after = torch.rand((4,), dtype=torch.float32, device=self.device)
      utils.assert_close(out_s.cpu(), torch.tensor(3, dtype=torch.int32))
      utils.assert_close(out_acc.cpu(), ref_acc.cpu())
      utils.assert_close(after.cpu(), ref_after.cpu())
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=verifies donated buffer consumption
          RuntimeError, r"donated or deleted buffer"
      ):
        acc.cpu()

  def test_compiled_nn_module_kv_buffer_decode_pattern(self):
    """Compiled nn.Module KV-buffer decode loop returns updated KV cleanly."""

    def _add_jax(a: jax.Array, b: jax.Array) -> jax.Array:
      return a + b

    donating_add = pallas.jax_op(
        "while_loop_test::module_kv_decode_add",
        _add_jax,
        donate_argnums=(0,),
    )

    class _DecodeModule(torch.nn.Module):

      def __init__(self, device: torch.device):
        super().__init__()
        self.register_buffer(
            "kv", torch.ones((4,), dtype=torch.float32, device=device)
        )

      def forward(self, step0: torch.Tensor, inc: torch.Tensor):
        out_s, new_kv = while_loop(
            lambda s, k: s < 3,
            lambda s, k: (s + 1, donating_add(k, inc)),
            (step0, self.kv),
        )
        self.kv.copy_(new_kv)
        return out_s, self.kv

    mod = _DecodeModule(self.device)
    compiled_mod = torch.compile(
        mod, backend="tpu", fullgraph=True, dynamic=False
    )
    step0 = torch.tensor(0, dtype=torch.int32, device=self.device)
    inc = torch.full((4,), 2.0, dtype=torch.float32, device=self.device)
    out_s, out_kv = compiled_mod(step0, inc)
    utils.assert_close(out_s.cpu(), torch.tensor(3, dtype=torch.int32))
    utils.assert_close(out_kv.cpu(), torch.full((4,), 7.0))
    utils.assert_close(mod.kv.cpu(), torch.full((4,), 7.0))

  @parameterized.product(
      compiled=[False, True],
      num_steps=[0, 1, 5, 16, 17, 50],
  )
  def test_while_loop_stack_output_trip_counts(
      self, compiled: bool, num_steps: int
  ):
    """Covers 0-trip, partial chunk, exact chunk boundary (16), multi-chunk, and 0-element carries."""

    def fn(step0, x0, empty0, limit, delta):
      return torch.ops.higher_order.while_loop_stack_output(
          lambda s, a, e, m, d: s < m,
          lambda s, a, e, m, d: (s + 1, a + d, e + 1.0),
          (step0, x0, empty0),
          (limit, delta),
      )

    step_cpu = torch.tensor(0, dtype=torch.int32)
    x_cpu = torch.randn((2, 3), dtype=torch.float32)
    empty_cpu = torch.empty((0, 3), dtype=torch.float32)
    lim_cpu = torch.tensor(num_steps, dtype=torch.int32)
    delta_cpu = torch.randn((2, 3), dtype=torch.float32)

    exp_s, exp_x, exp_e = fn(step_cpu, x_cpu, empty_cpu, lim_cpu, delta_cpu)

    step_tpu = step_cpu.to(self.device)
    x_tpu = x_cpu.to(self.device)
    out_s, out_x, out_e = self._run(
        fn,
        step_tpu,
        x_tpu,
        empty_cpu.to(self.device),
        lim_cpu.to(self.device),
        delta_cpu.to(self.device),
        compiled=compiled,
    )

    self.assertEqual(out_s.shape, exp_s.shape)
    self.assertEqual(out_x.shape, exp_x.shape)
    self.assertEqual(out_e.shape, exp_e.shape)
    utils.assert_close(out_s.cpu(), exp_s)
    utils.assert_close(out_x.cpu(), exp_x)
    # 0-trip must return a fresh clone rather than aliasing the carry input.
    if num_steps == 0:
      out_x.add_(100.0)
      utils.assert_close(x_tpu.cpu(), x_cpu)

  def test_while_loop_stack_output_byte_budget_cap(self):
    """Tight byte budget forces max_chunk_steps=1 across multiple chunks."""

    def fn(step0, x0):
      return torch.ops.higher_order.while_loop_stack_output(
          lambda s, a: s < 5,
          lambda s, a: (s + 1, a * 2.0 + 1.0),
          (step0, x0),
          (),
      )

    step_cpu = torch.tensor(0, dtype=torch.int32)
    x_cpu = torch.tensor([1.0, -0.5, 2.0], dtype=torch.float32)
    exp_s, exp_x = fn(step_cpu, x_cpu)

    chunk_sizes_seen: list[int] = []
    orig_chunk_op = tpu_torch_compile.create_while_loop_stack_chunk_op

    def _recording_chunk_op(*args, **kwargs):
      chunk_sizes_seen.append(args[4])
      return orig_chunk_op(*args, **kwargs)

    with (
        unittest.mock.patch.object(tpu_while_loop, "_MAX_STACK_CHUNK_BYTES", 1),
        unittest.mock.patch.object(
            tpu_torch_compile,
            "create_while_loop_stack_chunk_op",
            side_effect=_recording_chunk_op,
        ),
    ):
      out_s, out_x = fn(step_cpu.to(self.device), x_cpu.to(self.device))

    self.assertEqual(chunk_sizes_seen, [1, 1, 1, 1, 1])
    utils.assert_close(out_s.cpu(), exp_s)
    utils.assert_close(out_x.cpu(), exp_x)

  @parameterized.product(
      compiled=[False, True],
      num_steps=[0, 3, 20],
  )
  def test_while_loop_stack_output_rng_determinism(
      self, compiled: bool, num_steps: int
  ):
    """RNG inside body_fn advances identically across chunks and compiled boundaries."""

    def fn(step0, acc0, limit):
      pre = torch.rand((4,), dtype=torch.float32, device=acc0.device)
      stacked_s, stacked_a = torch.ops.higher_order.while_loop_stack_output(
          lambda s, a, m: s < m,
          lambda s, a, m: (
              s + 1,
              a + torch.rand((4,), dtype=torch.float32, device=a.device),
          ),
          (step0, acc0 + pre),
          (limit,),
      )
      post = torch.rand((4,), dtype=torch.float32, device=acc0.device)
      return stacked_s, stacked_a, post

    step_t = torch.tensor(0, dtype=torch.int32, device=self.device)
    acc_t = torch.zeros((4,), dtype=torch.float32, device=self.device)
    lim_t = torch.tensor(num_steps, dtype=torch.int32, device=self.device)

    torch.manual_seed(777)
    ref_a = acc_t + torch.rand((4,), dtype=torch.float32, device=self.device)
    ref_s = [step_t + k + 1 for k in range(num_steps)]
    ref_as = [
        ref_a := ref_a
        + torch.rand((4,), dtype=torch.float32, device=self.device)
        for _ in range(num_steps)
    ]
    ref_stacked_s = torch.stack(ref_s) if ref_s else step_t.unsqueeze(0)
    ref_stacked_a = torch.stack(ref_as) if ref_as else ref_a.unsqueeze(0)
    ref_post = torch.rand((4,), dtype=torch.float32, device=self.device)

    torch.manual_seed(777)
    out_s, out_a, out_post = self._run(
        fn, step_t, acc_t, lim_t, compiled=compiled
    )
    utils.assert_close(out_s.cpu(), ref_stacked_s.cpu())
    utils.assert_close(out_a.cpu(), ref_stacked_a.cpu())
    utils.assert_close(out_post.cpu(), ref_post.cpu())

  @parameterized.named_parameters(
      dict(testcase_name="eager_strict", compiled=False),
      dict(testcase_name="compiled", compiled=True),
  )
  def test_while_loop_stack_output_non_contiguous_and_no_donation(
      self, compiled: bool
  ):
    """Non-contiguous carries work and donating body ops never consume input."""

    def _add_jax(a: jax.Array, b: jax.Array) -> jax.Array:
      return a + b

    donating_add = pallas.jax_op(
        "while_loop_test::stack_output_donating_add",
        _add_jax,
        donate_argnums=(0,),
    )

    def fn(step0, x_t, buf, inc):
      return torch.ops.higher_order.while_loop_stack_output(
          lambda s, a, b, d: s < 3,
          lambda s, a, b, d: (s + 1, a + 1.0, donating_add(b, d)),
          (step0, x_t, buf),
          (inc,),
      )

    step_cpu = torch.tensor(0, dtype=torch.int32)
    base_cpu = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    x_t_cpu = base_cpu.t()  # non-contiguous (3, 2)
    buf_cpu = torch.ones((4,), dtype=torch.float32)
    inc_cpu = torch.full((4,), 2.0, dtype=torch.float32)

    buf_tpu = buf_cpu.to(self.device)
    out_s, out_x, out_buf = self._run(
        fn,
        step_cpu.to(self.device),
        x_t_cpu.to(self.device),
        buf_tpu,
        inc_cpu.to(self.device),
        compiled=compiled,
    )
    utils.assert_close(out_s.cpu(), torch.tensor([1, 2, 3], dtype=torch.int32))
    utils.assert_close(
        out_x.cpu(),
        torch.stack([x_t_cpu + 1.0, x_t_cpu + 2.0, x_t_cpu + 3.0], dim=0),
    )
    utils.assert_close(
        out_buf.cpu(),
        torch.stack([buf_cpu + 2.0, buf_cpu + 4.0, buf_cpu + 6.0], dim=0),
    )
    # Input carry buffer must remain readable (never donated).
    utils.assert_close(buf_tpu.cpu(), buf_cpu)

  def test_while_loop_stack_output_compiled_partitions_prefix_and_suffix(self):
    """Compiled prefix and static suffix compile on TPU around eager stack op."""

    def fn(step0, x0, weight, limit):
      # Static prefix (compiled TPU).
      x_in = x0 * weight + 1.0
      # Unbacked-shape region (eager TPU).
      _, stacked_x = torch.ops.higher_order.while_loop_stack_output(
          lambda s, a, w, m: s < m,
          lambda s, a, w, m: (s + 1, a * 0.5 + w[0]),
          (step0, x_in),
          (weight, limit),
      )
      last = stacked_x[-1]
      total = stacked_x.sum()
      ckpt = torch.cat([x_in.unsqueeze(0), stacked_x[:-1]], dim=0)
      # Static suffix consuming static `last` and `total` (compiled TPU).
      out = last * 2.0 + total
      return out, ckpt

    step_cpu = torch.tensor(0, dtype=torch.int32)
    x_cpu = torch.randn((3, 3), dtype=torch.float32)
    w_cpu = torch.randn((3, 3), dtype=torch.float32)
    lim_cpu = torch.tensor(4, dtype=torch.int32)
    exp_out, exp_ckpt = fn(step_cpu, x_cpu, w_cpu, lim_cpu)

    debugs: list[tpu_debug.TpuCompileDebug] = []
    compiled_fn = torch.compile(
        fn,
        backend="tpu",
        fullgraph=True,
        dynamic=False,
        options={"serializable": False, "debug_callback": debugs.append},
    )
    out, ckpt = compiled_fn(
        step_cpu.to(self.device),
        x_cpu.to(self.device),
        w_cpu.to(self.device),
        lim_cpu.to(self.device),
    )
    utils.assert_close(out.cpu(), exp_out)
    utils.assert_close(ckpt.cpu(), exp_ckpt)

    # Verify SplitCompiler compiled the static prefix and suffix TPU partitions
    # while leaving the `while_loop_stack_output` partition eager.
    self.assertLen(debugs, 1)
    (executable,) = debugs[0].compiled_executables
    self.assertGreaterEqual(len(executable.compiled_executables), 2)
    eager_submods = [
        m
        for m in executable._split_gm.children()  # pylint: disable=protected-access
        if isinstance(m, torch.fx.GraphModule)
    ]
    self.assertNotEmpty(eager_submods)

  def test_while_loop_autograd_op_direct(self):
    """Direct WhileLoopAutogradOp.apply forward & backward match CPU."""
    while_loop_hop = importlib.import_module(
        "torch._higher_order_ops.while_loop"
    )
    autograd_op = while_loop_hop.WhileLoopAutogradOp

    def cond_fn(s, a, b, scale, limit):
      del a, b, scale
      return s < limit

    def body_fn(s, a, b, scale, limit):
      del limit
      factor = 1.0 + 0.1 * s.to(a.dtype)
      return s + 1, a * scale + factor, b + a * 0.5

    step_cpu = torch.tensor(0, dtype=torch.int32)
    limit_cpu = torch.tensor(5, dtype=torch.int32)
    a_ref = torch.randn((3, 4), dtype=torch.float32, requires_grad=True)
    b_ref = torch.randn((3, 4), dtype=torch.float32, requires_grad=True)
    scale_ref = torch.randn((3, 4), dtype=torch.float32, requires_grad=True)

    ref_s, ref_a, ref_b = autograd_op.apply(
        cond_fn,
        body_fn,
        3,
        2,
        step_cpu,
        a_ref,
        b_ref,
        scale_ref,
        limit_cpu,
    )
    (ref_a * 2.0 + ref_b).sum().backward()

    a_tpu = a_ref.detach().clone().to(self.device).requires_grad_(True)
    b_tpu = b_ref.detach().clone().to(self.device).requires_grad_(True)
    scale_tpu = scale_ref.detach().clone().to(self.device).requires_grad_(True)
    out_s, out_a, out_b = autograd_op.apply(
        cond_fn,
        body_fn,
        3,
        2,
        step_cpu.to(self.device),
        a_tpu,
        b_tpu,
        scale_tpu,
        limit_cpu.to(self.device),
    )
    (out_a * 2.0 + out_b).sum().backward()

    utils.assert_close(out_s.cpu(), ref_s)
    utils.assert_close(out_a.detach().cpu(), ref_a.detach())
    utils.assert_close(out_b.detach().cpu(), ref_b.detach())
    utils.assert_close(a_tpu.grad.cpu(), a_ref.grad)
    utils.assert_close(b_tpu.grad.cpu(), b_ref.grad)
    utils.assert_close(scale_tpu.grad.cpu(), scale_ref.grad)

  @parameterized.named_parameters(
      dict(testcase_name="eager_strict", compiled=False),
      dict(testcase_name="compiled", compiled=True),
  )
  def test_while_loop_autograd_linear_module(self, compiled: bool):
    """Autograd with nn.Linear weights matches CPU in eager and compile."""
    old_precision = torch.get_float32_matmul_precision()
    self.addCleanup(torch.set_float32_matmul_precision, old_precision)
    torch.set_float32_matmul_precision("highest")

    class LoopLinear(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(3, 3)

      def forward(self, x):
        return while_loop(
            lambda a: a.sum() < 2.0,
            lambda a: (a * a + 1.0 + self.linear(a),),
            (x,),
        )[0]

    mod_ref = LoopLinear()
    mod_tpu = LoopLinear()
    mod_tpu.load_state_dict(mod_ref.state_dict())
    mod_tpu = mod_tpu.to(self.device)

    x_ref = torch.full((3, 3), -0.5, dtype=torch.float32, requires_grad=True)
    out_ref = mod_ref(x_ref)
    out_ref.sum().backward()

    x_tpu = x_ref.detach().clone().to(self.device).requires_grad_(True)
    out_tpu = self._run(mod_tpu, x_tpu, compiled=compiled)
    out_tpu.sum().backward()

    utils.assert_close(out_tpu.detach().cpu(), out_ref.detach())
    utils.assert_close(x_tpu.grad.cpu(), x_ref.grad)
    for name, param_ref in mod_ref.named_parameters():
      param_tpu = dict(mod_tpu.named_parameters())[name]
      utils.assert_close(param_tpu.grad.cpu(), param_ref.grad)

  @parameterized.named_parameters(
      dict(testcase_name="eager_strict", compiled=False),
      dict(testcase_name="compiled", compiled=True),
  )
  def test_while_loop_autograd_trip_counts_and_multichunk(self, compiled: bool):
    """Autograd across 0, 1, 5, 16, and 20 (multi-chunk) trips matches CPU."""

    def fn(step0, x0, bias, limit):
      return torch.ops.higher_order.while_loop(
          lambda s, a, b, m: s < m,
          lambda s, a, b, m: (
              s + 1,
              a * (0.9 + 0.01 * s.to(a.dtype)) + b,
          ),
          (step0, x0),
          (bias, limit),
      )

    run_fn = (
        torch.compile(fn, backend="tpu", fullgraph=True, dynamic=False)
        if compiled
        else fn
    )
    for trips in (0, 1, 5, 16, 20):
      with self.subTest(trips=trips):
        step_cpu = torch.tensor(0, dtype=torch.int32)
        lim_cpu = torch.tensor(trips, dtype=torch.int32)
        x_ref = torch.randn((2, 3), dtype=torch.float32, requires_grad=True)
        b_ref = torch.randn((2, 3), dtype=torch.float32, requires_grad=True)
        ref_s, ref_x = fn(step_cpu, x_ref, b_ref, lim_cpu)
        ref_x.sum().backward()

        step_tpu = step_cpu.to(self.device)
        x_tpu = x_ref.detach().clone().to(self.device).requires_grad_(True)
        b_tpu = b_ref.detach().clone().to(self.device).requires_grad_(True)
        lim_tpu = lim_cpu.to(self.device)
        out_s, out_x = run_fn(step_tpu, x_tpu, b_tpu, lim_tpu)
        out_x.sum().backward()

        utils.assert_close(out_s.cpu(), ref_s)
        utils.assert_close(out_x.detach().cpu(), ref_x.detach())
        utils.assert_close(x_tpu.grad.cpu(), x_ref.grad)
        utils.assert_close(b_tpu.grad.cpu(), b_ref.grad)
        self.assertIsNone(step_tpu.grad)

  @parameterized.named_parameters(
      dict(testcase_name="eager_strict", compiled=False),
      dict(testcase_name="compiled", compiled=True),
  )
  def test_while_loop_autograd_cpu_scalar_carry(self, compiled: bool):
    """Autograd with a 0D integer CPU carry next to a TPU carry matches CPU."""

    def fn(step0, x0):
      return torch.ops.higher_order.while_loop(
          lambda s, a: s < 3,
          lambda s, a: (s + 1, a * (1.0 + s.to(a.dtype))),
          (step0, x0),
          (),
      )

    x_ref = torch.tensor([0.5, -1.0], dtype=torch.float32, requires_grad=True)
    ref_s, ref_x = fn(torch.tensor(0, dtype=torch.int64), x_ref)
    ref_x.sum().backward()

    # The backward loop receives the stacked CPU counter as an additional
    # input and indexes it on TPU to replay each forward step.
    x_tpu = x_ref.detach().clone().to(self.device).requires_grad_(True)
    out_s, out_x = self._run(
        fn, torch.tensor(0, dtype=torch.int64), x_tpu, compiled=compiled
    )
    out_x.sum().backward()

    self.assertEqual(out_s.device.type, "cpu")
    utils.assert_close(out_s, ref_s)
    utils.assert_close(out_x.detach().cpu(), ref_x.detach())
    utils.assert_close(x_tpu.grad.cpu(), x_ref.grad)

  def test_while_loop_autograd_compiled_prefix_and_suffix(self):
    """Compiled autograd compiles static prefix/suffix around eager loops."""

    def fn(step0, x0, w0, b0, lim):
      x_pre = x0 * w0 + b0
      _, x_loop = torch.ops.higher_order.while_loop(
          lambda s, a, w, m: s < m,
          lambda s, a, w, m: (s + 1, a * 0.5 + w),
          (step0, x_pre),
          (w0, lim),
      )
      return (x_loop * x_loop + b0).sum()

    step_cpu = torch.tensor(0, dtype=torch.int32)
    lim_cpu = torch.tensor(4, dtype=torch.int32)
    x_ref = torch.randn((3, 3), dtype=torch.float32, requires_grad=True)
    w_ref = torch.randn((3, 3), dtype=torch.float32, requires_grad=True)
    b_ref = torch.randn((3, 3), dtype=torch.float32, requires_grad=True)
    loss_ref = fn(step_cpu, x_ref, w_ref, b_ref, lim_cpu)
    loss_ref.backward()

    debugs: list[tpu_debug.TpuCompileDebug] = []
    compiled_fn = torch.compile(
        fn,
        backend="tpu",
        fullgraph=True,
        dynamic=False,
        options={"serializable": False, "debug_callback": debugs.append},
    )
    x_tpu = x_ref.detach().clone().to(self.device).requires_grad_(True)
    w_tpu = w_ref.detach().clone().to(self.device).requires_grad_(True)
    b_tpu = b_ref.detach().clone().to(self.device).requires_grad_(True)
    loss_tpu = compiled_fn(
        step_cpu.to(self.device), x_tpu, w_tpu, b_tpu, lim_cpu.to(self.device)
    )
    loss_tpu.backward()

    utils.assert_close(loss_tpu.detach().cpu(), loss_ref.detach())
    utils.assert_close(x_tpu.grad.cpu(), x_ref.grad)
    utils.assert_close(w_tpu.grad.cpu(), w_ref.grad)
    utils.assert_close(b_tpu.grad.cpu(), b_ref.grad)
    # Forward and backward each compile static TPU partitions around an eager
    # TPU loop partition.
    self.assertLen(debugs, 1)
    self.assertGreaterEqual(len(debugs[0].compiled_executables), 2)
    for exe in debugs[0].compiled_executables:
      self.assertNotEmpty(exe.compiled_executables)
      eager_submods = [
          m
          for m in exe._split_gm.children()  # pylint: disable=protected-access
          if isinstance(m, torch.fx.GraphModule)
      ]
      self.assertNotEmpty(eager_submods)

  @parameterized.named_parameters(
      dict(testcase_name="eager_strict", compiled=False),
      dict(testcase_name="compiled", compiled=True),
  )
  def test_while_loop_cpu_scalar_carry(self, compiled: bool):
    """0D integer CPU carries promote to TPU and return on CPU."""

    def fn(cpu_idx, x, table):
      return torch.ops.higher_order.while_loop(
          lambda i, a, t: i < 3,
          lambda i, a, t: (i + 1, a + t.sum()),
          (cpu_idx, x),
          (table,),
      )

    idx_cpu = torch.zeros((), dtype=torch.int64)
    x_tpu = torch.ones((2,), dtype=torch.float32, device=self.device)
    table_tpu = torch.arange(6, dtype=torch.float32, device=self.device).view(
        3, 2
    )
    out_idx, out_x = self._run(fn, idx_cpu, x_tpu, table_tpu, compiled=compiled)
    self.assertEqual(out_idx.device.type, "cpu")
    self.assertEqual(out_x.device.type, "tpu")
    utils.assert_close(out_idx, torch.tensor(3, dtype=torch.int64))
    utils.assert_close(out_x.cpu(), torch.full((2,), 1.0 + 3.0 * 15.0))

  def test_while_loop_stack_output_cpu_carry_and_deferred_select(self):
    """Eager stack output CPU carry and negative/int16 deferred select.int."""
    idx_cpu = torch.zeros((), dtype=torch.int64)
    x_tpu = torch.ones((2,), dtype=torch.float32, device=self.device)
    stacked_idx, stacked_x = torch.ops.higher_order.while_loop_stack_output(
        lambda i, a: i < 2,
        lambda i, a: (i + 1, a + 1.0),
        (idx_cpu, x_tpu),
        (),
    )
    self.assertEqual(stacked_idx.device.type, "cpu")
    self.assertEqual(stacked_x.device.type, "tpu")
    utils.assert_close(stacked_idx, torch.tensor([1, 2], dtype=torch.int64))
    utils.assert_close(stacked_x.cpu(), torch.tensor([[2.0, 2.0], [3.0, 3.0]]))

    body_graph = torch.fx.Graph()
    p_i = body_graph.placeholder("i")
    p_acc = body_graph.placeholder("acc")
    p_tbl = body_graph.placeholder("tbl")
    neg_i = body_graph.call_function(
        torch.ops.aten.sub.Tensor, (p_i, 3)
    )  # negative index: -3, -2, -1
    scalar = body_graph.call_function(
        torch.ops.aten._local_scalar_dense.default, (neg_i,)
    )
    row = body_graph.call_function(
        torch.ops.aten.select.int, (p_tbl, 0, scalar)
    )
    next_i = body_graph.call_function(torch.ops.aten.add.Tensor, (p_i, 1))
    next_acc = body_graph.call_function(torch.ops.aten.add.Tensor, (p_acc, row))
    body_graph.output((next_i, next_acc))
    body_gm = torch.fx.GraphModule(torch.nn.Module(), body_graph)

    table_tpu = torch.arange(6, dtype=torch.float32, device=self.device).view(
        3, 2
    )
    i16_cpu = torch.zeros((), dtype=torch.int16)
    out_i16, out_acc = torch.ops.higher_order.while_loop(
        lambda i, a, t: i < 3,
        body_gm,
        (i16_cpu, torch.zeros((2,), dtype=torch.float32, device=self.device)),
        (table_tpu,),
    )
    self.assertEqual(out_i16.device.type, "cpu")
    utils.assert_close(out_i16, torch.tensor(3, dtype=torch.int16))
    utils.assert_close(out_acc.cpu(), table_tpu.cpu().sum(dim=0))


if __name__ == "__main__":
  absltest.main()
