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

"""End-to-end TPU tests for `tpu_torch_compile.create_while_loop_op`."""

from collections.abc import Callable, Sequence
import re

from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch_tpu._internal import dynamism
from torch_tpu._internal import execution_mode
from torch_tpu._internal.compile import tpu_torch_compile
from torch_tpu._internal.utils import test_utils as utils
from tests import seed_test_utils


def _trace_subgraph(
    fn: Callable[..., torch.Tensor | Sequence[torch.Tensor]],
    sample_inputs: Sequence[torch.Tensor],
) -> tpu_torch_compile.ContextedModule:
  """Traces `fn` into a `ContextedModule` using `tpu_torch_compile.build_mlir`."""
  with execution_mode.set_eager_mode(
      execution_mode.EagerMode._INTERNAL_COMPILE_FX_GRAPH
  ):
    placeholders = [
        tpu_torch_compile.placeholder(list(t.shape), t.dtype)
        for t in sample_inputs
    ]
    raw_outputs = fn(*placeholders)
    outputs = (
        [raw_outputs]
        if isinstance(raw_outputs, torch.Tensor)
        else list(raw_outputs)
    )
    return tpu_torch_compile.build_mlir(
        result_tensors=outputs,
        argument_tensors=placeholders,
        use_stablehlo_bounds=False,
    )


class WhileLoopDispatchTest(seed_test_utils.RepeatableTest):

  def setUp(self):
    super().setUp()
    self.device = torch.device('tpu')

  @parameterized.named_parameters(
      dict(testcase_name='multiple_trips', init_i=0, limit=5),
      dict(testcase_name='zero_trips', init_i=5, limit=5),
      dict(testcase_name='single_trip', init_i=4, limit=5),
  )
  def test_eager_counter_and_accumulator(self, init_i: int, limit: int):
    i = torch.tensor(init_i, dtype=torch.int32, device=self.device)
    x = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], device=self.device)
    lim = torch.tensor(limit, dtype=torch.int32, device=self.device)
    delta = torch.tensor([[0.5, 1.0, 1.5], [2.0, 2.5, 3.0]], device=self.device)

    cond_mod = _trace_subgraph(
        lambda step, acc, max_steps, inc: step < max_steps,
        [i, x, lim, delta],
    )
    body_mod = _trace_subgraph(
        lambda step, acc, max_steps, inc: (step + 1, acc + inc),
        [i, x, lim, delta],
    )

    orig_i = i.cpu().clone()
    orig_x = x.cpu().clone()

    out_i, out_x = tpu_torch_compile.create_while_loop_op(
        [i, x], [lim, delta], cond_mod, body_mod
    )

    trips = max(0, limit - init_i)
    expected_i = torch.tensor(init_i + trips, dtype=torch.int32)
    expected_x = orig_x + delta.cpu() * trips
    utils.assert_close(out_i.cpu(), expected_i)
    utils.assert_close(out_x.cpu(), expected_x)
    # Functional semantics: original carry tensors must remain intact.
    utils.assert_close(i.cpu(), orig_i)
    utils.assert_close(x.cpu(), orig_x)

  def test_compiled_traverse_and_execute(self):
    i = torch.tensor(0, dtype=torch.int32, device=self.device)
    x = torch.ones((2, 3), dtype=torch.float32, device=self.device)
    scale = torch.full((2, 3), 2.0, dtype=torch.float32, device=self.device)

    cond_mod = _trace_subgraph(
        lambda step, acc, s: step < 4,
        [i, x, scale],
    )
    body_mod = _trace_subgraph(
        lambda step, acc, s: (step + 1, acc * s),
        [i, x, scale],
    )

    with execution_mode.set_eager_mode(
        execution_mode.EagerMode._INTERNAL_COMPILE_FX_GRAPH
    ):
      p_i = tpu_torch_compile.placeholder([], torch.int32)
      p_x = tpu_torch_compile.placeholder([2, 3], torch.float32)
      p_s = tpu_torch_compile.placeholder([2, 3], torch.float32)
      out_i, out_x = tpu_torch_compile.create_while_loop_op(
          [p_i, p_x], [p_s], cond_mod, body_mod
      )
      # Emit a trailing op to exercise insertion-point restoration in Traversal.
      out_x_plus_one = out_x + 1.0
      compile_result = tpu_torch_compile.traverse_and_compile(
          [out_i, out_x_plus_one],
          [p_i, p_x, p_s],
          build_mlir_module=True,
      )

    mlir_text = tpu_torch_compile.serialize_mlir_text(compile_result.module)
    self.assertIn('stablehlo.while', mlir_text)

    res_i, res_x = tpu_torch_compile.execute(
        compile_result.executable, [i, x, scale]
    )
    utils.assert_close(res_i.cpu(), torch.tensor(4, dtype=torch.int32))
    utils.assert_close(res_x.cpu(), torch.full((2, 3), 17.0))

  def test_passthrough_duplicate_aliased_and_zero_size_carries(self):
    i = torch.tensor(0, dtype=torch.int32, device=self.device)
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=self.device)
    empty = torch.empty((0, 3), dtype=torch.float32, device=self.device)

    # Passthrough carry: `x` returned unmodified.
    cond_pass = _trace_subgraph(lambda step, a: step < 3, [i, x])
    body_pass = _trace_subgraph(lambda step, a: (step + 1, a), [i, x])
    out_i, out_x = tpu_torch_compile.create_while_loop_op(
        [i, x], [], cond_pass, body_pass
    )
    utils.assert_close(out_i.cpu(), torch.tensor(3, dtype=torch.int32))
    utils.assert_close(out_x.cpu(), x.cpu())

    # Duplicate carries (`[i, x, x]`) and carry aliased with additional_input.
    cond_dup = _trace_subgraph(lambda step, a, b, c: step < 2, [i, x, x, x])
    body_dup = _trace_subgraph(
        lambda step, a, b, c: (step + 1, a + c, b + 2.0 * c),
        [i, x, x, x],
    )
    dup_i, dup_a, dup_b = tpu_torch_compile.create_while_loop_op(
        [i, x, x], [x], cond_dup, body_dup
    )
    utils.assert_close(dup_i.cpu(), torch.tensor(2, dtype=torch.int32))
    utils.assert_close(dup_a.cpu(), x.cpu() * 3.0)
    utils.assert_close(dup_b.cpu(), x.cpu() * 5.0)

    # Zero-size carry tensor.
    cond_empty = _trace_subgraph(lambda step, z: step < 2, [i, empty])
    body_empty = _trace_subgraph(
        lambda step, z: (step + 1, z + 1.0), [i, empty]
    )
    empty_i, empty_z = tpu_torch_compile.create_while_loop_op(
        [i, empty], [], cond_empty, body_empty
    )
    utils.assert_close(empty_i.cpu(), torch.tensor(2, dtype=torch.int32))
    self.assertEqual(tuple(empty_z.shape), (0, 3))
    self.assertEqual(empty_z.cpu().numel(), 0)

  def test_nested_while_loop(self):
    outer_i = torch.tensor(0, dtype=torch.int32, device=self.device)
    acc = torch.zeros((2, 2), dtype=torch.float32, device=self.device)

    inner_j_sample = torch.tensor(0, dtype=torch.int32, device=self.device)
    inner_cond = _trace_subgraph(lambda j, a: j < 3, [inner_j_sample, acc])
    inner_body = _trace_subgraph(
        lambda j, a: (j + 1, a + 1.0), [inner_j_sample, acc]
    )

    outer_cond = _trace_subgraph(lambda step, a: step < 4, [outer_i, acc])

    def _outer_body_fn(step, a):
      j0 = torch.zeros_like(step)
      _, updated_a = tpu_torch_compile.create_while_loop_op(
          [j0, a], [], inner_cond, inner_body
      )
      return step + 1, updated_a

    outer_body = _trace_subgraph(_outer_body_fn, [outer_i, acc])
    out_i, out_acc = tpu_torch_compile.create_while_loop_op(
        [outer_i, acc], [], outer_cond, outer_body
    )
    utils.assert_close(out_i.cpu(), torch.tensor(4, dtype=torch.int32))
    utils.assert_close(out_acc.cpu(), torch.full((2, 2), 12.0))

  def test_view_and_non_contiguous_inputs(self):
    i = torch.tensor(0, dtype=torch.int32, device=self.device)
    base_carry = torch.arange(8, dtype=torch.float32, device=self.device).view(
        2, 4
    )
    # Sliced non-contiguous carry: shape (2, 2).
    sliced_carry = base_carry[:, 1:3]
    self.assertFalse(sliced_carry.is_contiguous())

    # Contiguous reshaped view over a larger storage: shape (2, 2).
    flat = torch.full((4,), 1.5, dtype=torch.float32, device=self.device)
    reshaped_view = flat.view(2, 2)

    # Transposed non-contiguous additional input: shape (2, 2).
    w = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=self.device)
    w_t = w.t()
    self.assertFalse(w_t.is_contiguous())

    cond_mod = _trace_subgraph(
        lambda step, c0, c1, add_t: step < 3,
        [i, sliced_carry, reshaped_view, w_t],
    )
    body_mod = _trace_subgraph(
        lambda step, c0, c1, add_t: (step + 1, c0 + add_t, c1 * 2.0),
        [i, sliced_carry, reshaped_view, w_t],
    )

    out_i, out_c0, out_c1 = tpu_torch_compile.create_while_loop_op(
        [i, sliced_carry, reshaped_view], [w_t], cond_mod, body_mod
    )
    utils.assert_close(out_i.cpu(), torch.tensor(3, dtype=torch.int32))
    utils.assert_close(out_c0.cpu(), sliced_carry.cpu() + 3.0 * w_t.cpu())
    utils.assert_close(out_c1.cpu(), reshaped_view.cpu() * 8.0)

  def test_data_dependent_termination_and_bool_bf16_carries(self):
    keep_going = torch.tensor(True, dtype=torch.bool, device=self.device)
    acc = torch.zeros((2, 2), dtype=torch.bfloat16, device=self.device)
    steps = torch.tensor(0, dtype=torch.int32, device=self.device)
    inc = torch.full((2, 2), 0.5, dtype=torch.bfloat16, device=self.device)

    # Loop until sum(acc) reaches 6.0 (each step adds 4 * 0.5 = 2.0 -> 3 trips).
    cond_mod = _trace_subgraph(
        lambda flag, a, s, delta: flag,
        [keep_going, acc, steps, inc],
    )

    def _body_fn(flag, a, s, delta):
      del flag
      next_a = a + delta
      next_flag = next_a.sum() < 6.0
      return next_flag, next_a, s + 1

    body_mod = _trace_subgraph(_body_fn, [keep_going, acc, steps, inc])
    out_flag, out_acc, out_steps = tpu_torch_compile.create_while_loop_op(
        [keep_going, acc, steps], [inc], cond_mod, body_mod
    )
    self.assertFalse(bool(out_flag.cpu().item()))
    utils.assert_close(out_steps.cpu(), torch.tensor(3, dtype=torch.int32))
    utils.assert_close(
        out_acc.cpu(), torch.full((2, 2), 1.5, dtype=torch.bfloat16)
    )

  def test_cache_hit_across_distinct_build_mlir_call_sites(self):
    # Two separate Python functions produce different `module @tt_jit_<file>_...`
    # sym_names and MLIR locations via `build_mlir`, but identical loop IR.
    def _cond_site_a(step, acc):
      return step < 3

    def _body_site_a(step, acc):
      return step + 1, acc + 2.0

    def _cond_site_b(step, acc):
      return step < 3

    def _body_site_b(step, acc):
      return step + 1, acc + 2.0

    i = torch.tensor(0, dtype=torch.int32, device=self.device)
    x = torch.ones((2, 3), dtype=torch.float32, device=self.device)

    cond_a = _trace_subgraph(_cond_site_a, [i, x])
    body_a = _trace_subgraph(_body_site_a, [i, x])
    cond_b = _trace_subgraph(_cond_site_b, [i, x])
    body_b = _trace_subgraph(_body_site_b, [i, x])

    # Confirm the traced modules really carry distinct ModuleOp sym_names.
    text_a = tpu_torch_compile.serialize_mlir_text(body_a)
    text_b = tpu_torch_compile.serialize_mlir_text(body_b)
    sym_a = re.search(r'module @(\S+)', text_a)
    sym_b = re.search(r'module @(\S+)', text_b)
    self.assertIsNotNone(sym_a)
    self.assertIsNotNone(sym_b)
    self.assertNotEqual(sym_a.group(1), sym_b.group(1))

    torch.tpu._clear_cache()
    hits_before = torch.tpu._get_cache_hits()

    with execution_mode.set_eager_mode(
        execution_mode.EagerMode._INTERNAL_COMPILE_FX_GRAPH
    ):
      p_i = tpu_torch_compile.placeholder([], torch.int32)
      p_x = tpu_torch_compile.placeholder([2, 3], torch.float32)
      out_a = tpu_torch_compile.create_while_loop_op(
          [p_i, p_x], [], cond_a, body_a
      )
      exec_a = tpu_torch_compile.traverse_and_compile(out_a, [p_i, p_x])

      p_i2 = tpu_torch_compile.placeholder([], torch.int32)
      p_x2 = tpu_torch_compile.placeholder([2, 3], torch.float32)
      out_b = tpu_torch_compile.create_while_loop_op(
          [p_i2, p_x2], [], cond_b, body_b
      )
      exec_b = tpu_torch_compile.traverse_and_compile(out_b, [p_i2, p_x2])

    hits_after = torch.tpu._get_cache_hits()
    self.assertEqual(hits_after - hits_before, 1)

    res_a = tpu_torch_compile.execute(exec_a.executable, [i, x])
    res_b = tpu_torch_compile.execute(exec_b.executable, [i, x])
    utils.assert_close(res_a[1].cpu(), torch.full((2, 3), 7.0))
    utils.assert_close(res_b[1].cpu(), torch.full((2, 3), 7.0))

  def test_pybind_error_translation_smoke(self):
    i = torch.tensor(0, dtype=torch.int32, device=self.device)
    x = torch.ones((2, 3), dtype=torch.float32, device=self.device)
    cond_mod = _trace_subgraph(lambda step, acc: step < 2, [i, x])
    body_mod = _trace_subgraph(lambda step, acc: (step + 1, acc + 1.0), [i, x])

    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=pybind smoke test verifying C++ while_loop exception translation
        RuntimeError, r'expected at least 1 carry tensor, got 0'
    ):
      tpu_torch_compile.create_while_loop_op([], [], cond_mod, body_mod)
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=pybind smoke test verifying C++ stack-chunk exception translation
        RuntimeError, r'expected max_steps in \[1,'
    ):
      tpu_torch_compile.create_while_loop_stack_chunk_op(
          [i, x], [], cond_mod, body_mod, 0, 2
      )

  def test_rejects_materialized_known_dynamic_shape_input(self):
    i = torch.tensor(0, dtype=torch.int32, device=self.device)
    x = torch.ones((4,), dtype=torch.float32, device=self.device)
    cond_mod = _trace_subgraph(lambda step, acc: step < 2, [i, x])
    body_mod = _trace_subgraph(lambda step, acc: (step + 1, acc + 1.0), [i, x])

    # `_set_dimension_logical_size` creates a materialized buffer whose
    # `known_device_shape()` is dynamic while `dynamic_dimensions()` is empty
    # and `on_device_shape_is_dynamic()` is false.
    size = torch.tensor(2, dtype=torch.int32, device=self.device)
    with execution_mode.set_eager_mode(execution_mode.EagerMode.DEFER_NEVER):
      dyn_x = torch.ops.tpu._set_dimension_logical_size(x, 0, size)
      torch.accelerator.synchronize()
    self.assertFalse(dynamism.get_dynamism_info(dyn_x))
    self.assertFalse(tpu_torch_compile.is_device_shape_dynamic(dyn_x))

    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=testing internal create_while_loop_op dynamic-shape check
        RuntimeError,
        r'failed to validate cond_module input 1: expected static shape, got'
        r' dynamic shape \[4\]',
    ):
      tpu_torch_compile.create_while_loop_op([i, dyn_x], [], cond_mod, body_mod)

  @parameterized.named_parameters(
      dict(testcase_name='zero_trips', init_i=5, limit=5, max_steps=4),
      dict(testcase_name='partial_chunk', init_i=0, limit=3, max_steps=8),
      dict(
          testcase_name='exact_chunk_boundary', init_i=0, limit=4, max_steps=4
      ),
      dict(
          testcase_name='exceeds_chunk_boundary', init_i=0, limit=7, max_steps=4
      ),
  )
  def test_stack_chunk_execution_boundaries(
      self, init_i: int, limit: int, max_steps: int
  ):
    i = torch.tensor(init_i, dtype=torch.int32, device=self.device)
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=self.device)
    lim = torch.tensor(limit, dtype=torch.int32, device=self.device)
    delta = torch.tensor([[0.5, 1.0], [1.5, 2.0]], device=self.device)

    cond_mod = _trace_subgraph(
        lambda step, acc, max_s, inc: step < max_s,
        [i, x, lim, delta],
    )
    body_mod = _trace_subgraph(
        lambda step, acc, max_s, inc: (step + 1, acc + inc),
        [i, x, lim, delta],
    )

    orig_i = i.cpu().clone()
    orig_x = x.cpu().clone()
    out = tpu_torch_compile.create_while_loop_stack_chunk_op(
        [i, x], [lim, delta], cond_mod, body_mod, max_steps, 2
    )
    self.assertLen(out, 6)
    executed_steps, has_more, final_i, final_x, stack_i, stack_x = out

    total_trips = max(0, limit - init_i)
    expected_steps = min(total_trips, max_steps)
    self.assertEqual(int(executed_steps.cpu().item()), expected_steps)
    self.assertEqual(bool(has_more.cpu().item()), total_trips > max_steps)
    utils.assert_close(
        final_i.cpu(), torch.tensor(init_i + expected_steps, dtype=torch.int32)
    )
    utils.assert_close(final_x.cpu(), orig_x + delta.cpu() * expected_steps)
    self.assertEqual(tuple(stack_i.shape), (max_steps,))
    self.assertEqual(tuple(stack_x.shape), (max_steps, 2, 2))
    if expected_steps > 0:
      expected_stack_i = torch.arange(
          init_i + 1, init_i + expected_steps + 1, dtype=torch.int32
      )
      expected_stack_x = torch.stack(
          [orig_x + delta.cpu() * s for s in range(1, expected_steps + 1)],
          dim=0,
      )
      utils.assert_close(stack_i[:expected_steps].cpu(), expected_stack_i)
      utils.assert_close(stack_x[:expected_steps].cpu(), expected_stack_x)
    # Initial carries must remain unmutated (no buffer donation).
    utils.assert_close(i.cpu(), orig_i)
    utils.assert_close(x.cpu(), orig_x)

    if total_trips > max_steps:
      # Second chunk resumes from `final_i, final_x` and finishes the loop.
      out2 = tpu_torch_compile.create_while_loop_stack_chunk_op(
          [final_i, final_x], [lim, delta], cond_mod, body_mod, max_steps * 2, 2
      )
      steps2, more2, final_i2, final_x2, stack_i2, stack_x2 = out2
      rem = total_trips - max_steps
      self.assertEqual(int(steps2.cpu().item()), rem)
      self.assertFalse(bool(more2.cpu().item()))
      utils.assert_close(final_i2.cpu(), torch.tensor(limit, dtype=torch.int32))
      utils.assert_close(final_x2.cpu(), orig_x + delta.cpu() * total_trips)
      full_i = torch.cat([stack_i[:expected_steps], stack_i2[:rem]], dim=0)
      full_x = torch.cat([stack_x[:expected_steps], stack_x2[:rem]], dim=0)
      utils.assert_close(
          full_i.cpu(),
          torch.arange(init_i + 1, limit + 1, dtype=torch.int32),
      )
      utils.assert_close(
          full_x.cpu(),
          torch.stack(
              [orig_x + delta.cpu() * s for s in range(1, total_trips + 1)],
              dim=0,
          ),
      )

  def test_stack_chunk_subset_stacked_dtypes_and_zero_size(self):
    step = torch.tensor(0, dtype=torch.int32, device=self.device)
    bf16_acc = torch.zeros((2,), dtype=torch.bfloat16, device=self.device)
    flag = torch.tensor(True, dtype=torch.bool, device=self.device)
    empty = torch.empty((0, 3), dtype=torch.float32, device=self.device)
    tail_state = torch.tensor([10, 20], dtype=torch.int32, device=self.device)

    cond_mod = _trace_subgraph(
        lambda s, a, f, z, tail: s < 3,
        [step, bf16_acc, flag, empty, tail_state],
    )
    body_mod = _trace_subgraph(
        lambda s, a, f, z, tail: (s + 1, a + 0.5, ~f, z + 1.0, tail + 1),
        [step, bf16_acc, flag, empty, tail_state],
    )

    # Stack only the first 4 carries, leaving `tail_state` unstacked.
    out = tpu_torch_compile.create_while_loop_stack_chunk_op(
        [step, bf16_acc, flag, empty, tail_state], [], cond_mod, body_mod, 4, 4
    )
    self.assertLen(out, 2 + 5 + 4)
    steps, has_more = out[0], out[1]
    final_carries = out[2:7]
    stacks = out[7:11]
    self.assertEqual(int(steps.cpu().item()), 3)
    self.assertFalse(bool(has_more.cpu().item()))
    utils.assert_close(
        final_carries[4].cpu(), torch.tensor([13, 23], dtype=torch.int32)
    )
    utils.assert_close(
        stacks[0][:3].cpu(), torch.tensor([1, 2, 3], dtype=torch.int32)
    )
    utils.assert_close(
        stacks[1][:3].cpu(),
        torch.tensor(
            [[0.5, 0.5], [1.0, 1.0], [1.5, 1.5]], dtype=torch.bfloat16
        ),
    )
    utils.assert_close(
        stacks[2][:3].cpu(),
        torch.tensor([False, True, False], dtype=torch.bool),
    )
    self.assertEqual(tuple(stacks[3].shape), (4, 0, 3))


if __name__ == '__main__':
  absltest.main()
