# Copyright 2025 Google LLC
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

"""Ensure we error out at torch.compile() when "dynamic" is applied."""

from collections.abc import Callable
import copy
import gc
import os
import pickle

from absl import logging
from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch._subclasses import fake_tensor
from torch.fx.experimental.proxy_tensor import make_fx
from torch_tpu._internal import testing as tt_testing
from torch_tpu._internal.compile import compiler
from torch_tpu._internal.compile import debug as compile_debug
from torch_tpu._internal.compile import torch_tpu_compiled_executable as tce
from torch_tpu._internal.compile import tpu_torch_compile
from torch_tpu._internal.utils import test_utils as utils
from tests import seed_test_utils


def _run_tpu_backend_with_injected_test_case(
    compiler_instance: compiler.StaticCompiler,
    inject_test_case: Callable[
        [torch.fx.GraphModule, list[torch.Tensor]],
        tuple[torch.fx.GraphModule, list[torch.Tensor]],
    ],
    map_output: Callable[[list[torch.Tensor]], list[torch.Tensor]],
):
  """Wraps a TpuBackend to inject graph/output modifications for testing.

  This function returns a backend function compatible with `torch.compile`. It
  intercepts the compilation process to inject modification of the FX graph
  via `inject_test_case` before it is compiled by `compiler.StaticCompiler`. It
  also
  wraps the resulting executable to modify its output via `map_output` before
  returning the results to the caller, so that the code runs correctly. This is
  useful for testing backend
  behavior with graph structures or outputs that are difficult to produce
  from Python source, such as outputs containing `None`.

  Args:
    compiler_instance: The `compiler.StaticCompiler` instance to use for
      compilation.
    inject_test_case: A callable `fn(gm, example_inputs)` that modifies the FX
      graph or example inputs and returns `(new_gm, new_example_inputs)`.
    map_output: A callable `fn(results)` that transforms the output of the
      compiled executable before it is returned.

  Returns:
    A backend function compatible with `torch.compile`.
  """

  def _inner(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor]):
    logging.info("before injecting test case %s", gm.code)
    # 1. Inject test-specific modifications to the graph and/or inputs.
    # Modify the graph and example inputs to reproduce a test scenario.
    gm, example_inputs = inject_test_case(gm, example_inputs)
    # 2. Compile the graph using the TPU backend.
    # If inject_test_case modified outputs to include None, the backend handles
    # this via allow_graph_modification=True, and executable() will return
    # outputs including None.
    logging.info("after injecting test case %s", gm.code)
    # Use the modified graph to test our code
    executable = compiler_instance(gm, example_inputs)

    # 3. If needed, transform the results from executable() before returning.
    # For example, if inject_test_case added a None to the output which
    # the backend preserved, map_output can remove it to match the
    # return signature expected by torch.compile for the original function.
    def wrapped_executable(*args):
      results = executable(list(args))
      # inject_test_case can modify the output of the executable. To make the
      # code run successfully, we must apply the mapping counterpart before
      # returning them.
      results = map_output(results)
      return results

    return wrapped_executable

  return _inner


class OutputModifyTest(seed_test_utils.RepeatableTest):

  def setUp(self):
    super().setUp()
    tt_testing.reset_eager_state()
    os.environ["TORCHDYNAMO_VERBOSE"] = "1"
    os.environ["TORCH_LOGS"] = "+dynamo"
    torch.compiler.reset()

  def test_none_in_graph_output(self):
    def _my_function(x, y):
      a = x + y
      return a

    # Note that _add_none_to_output must be paired with _remove_none_from_output
    def _add_none_to_output(
        gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor]
    ) -> tuple[torch.fx.GraphModule, list[torch.Tensor]]:
      for node in reversed(gm.graph.nodes):
        if node.op == "output":
          # Add a None to the beginning of the output
          new_args = [None] + list(node.args[0])
          node.args = (tuple(new_args),)
          break

      gm.recompile()
      return gm, example_inputs

    def _remove_none_from_output(
        results: list[torch.Tensor],
    ) -> list[torch.Tensor]:
      # Ignore the None we added
      self.assertIsNone(results[0])
      return results[1]

    in_a = torch.randn(5).to(torch.device("tpu"))
    in_b = torch.randn(5).to(torch.device("tpu"))

    compiled = torch.compile(
        _my_function,
        backend=_run_tpu_backend_with_injected_test_case(
            compiler.StaticCompiler(),
            inject_test_case=_add_none_to_output,
            map_output=_remove_none_from_output,
        ),
    )
    # This should not raise an error.
    result = compiled(in_a, in_b)
    result.to("cpu")

  def test_duplicate_in_graph_output(self):
    def _my_function(x, y):
      a = x + y
      b = x - y
      return a, b, a

    def _assert_no_duplicate_output(
        results: list[torch.Tensor],
    ) -> list[torch.Tensor]:
      # The third output should be dropped internally.
      self.assertLen(results, 2)
      return results

    in_a = torch.randn(5).to(torch.device("tpu"))
    in_b = torch.randn(5).to(torch.device("tpu"))
    compiled = torch.compile(
        _my_function,
        backend=_run_tpu_backend_with_injected_test_case(
            compiler.StaticCompiler(),
            inject_test_case=lambda gm, example_inputs: (gm, example_inputs),
            map_output=_assert_no_duplicate_output,
        ),
    )
    results = compiled(in_a, in_b)
    # After the compiled function returns, the duplicate output should be
    # restored.
    self.assertLen(results, 3)
    utils.assert_close(actual=results[0], expected=results[2])

  def test_static_compiler_raw_input_mutation(self):
    def fn(counts: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
      counts.add_(x)
      return (x * 2.0,)

    counts = torch.zeros(8, device="tpu")
    x = torch.arange(8.0, device="tpu")
    gm = make_fx(fn, tracing_mode="fake")(counts.clone(), x)
    compiled = compiler.StaticCompiler()(gm, [counts, x])

    # Mutating graphs stay on the C++ fast runner.
    # pylint: disable-next=protected-access
    self.assertIsNotNone(compiled._fast_runner)
    (out,) = compiled(counts, x)
    utils.assert_close(out.cpu(), (x.cpu() * 2.0))
    utils.assert_close(counts.cpu(), x.cpu())

  def test_static_compiler_raw_input_mutation_chained(self):
    def fn(counts: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
      counts.add_(x)
      counts.mul_(2.0)
      return (x + 1.0,)

    counts = torch.ones(8, device="tpu")
    x = torch.arange(8.0, device="tpu")
    gm = make_fx(fn, tracing_mode="fake")(counts.clone(), x)
    compiled = compiler.StaticCompiler()(gm, [counts, x])

    (out,) = compiled(counts, x)
    utils.assert_close(out.cpu(), x.cpu() + 1.0)
    utils.assert_close(counts.cpu(), (torch.ones(8) + x.cpu()) * 2.0)

  @parameterized.named_parameters(
      ("empty_tuple", lambda counts, x: (counts.add_(x), ())[1], ()),
      ("none_return", lambda counts, x: (counts.add_(x), None)[1], None),
      ("fill_constant", lambda counts, x: (counts.fill_(5.0), ())[1], ()),
  )
  def test_static_compiler_raw_input_mutation_pure_side_effect(
      self, fn, expected_res
  ):
    counts = torch.zeros(8, device="tpu")
    x = torch.arange(8.0, device="tpu")
    gm = make_fx(fn, tracing_mode="fake")(counts.clone(), x)
    compiled = compiler.StaticCompiler()(gm, [counts, x])

    self.assertIsInstance(compiled, tce.TorchTpuCompiledExecutable)
    res = compiled(counts, x)
    self.assertEqual(res, expected_res)
    expected = torch.zeros(8)
    fn(expected, x.cpu())
    utils.assert_close(counts.cpu(), expected)

  def test_static_compiler_raw_input_mutation_scalar_counter(self):
    def inc_step(step: torch.Tensor) -> tuple[()]:
      step.add_(1.0)
      return ()

    step = torch.zeros((), device="tpu")
    gm_step = make_fx(inc_step, tracing_mode="fake")(step.clone())
    compiled_step = compiler.StaticCompiler()(gm_step, [step])
    self.assertEqual(compiled_step(step), ())
    self.assertEqual(compiled_step(step), ())
    utils.assert_close(step.cpu(), torch.tensor(2.0))

  def test_static_compiler_raw_input_mutation_also_returned_dedups(self):
    def fn(counts: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
      counts.add_(x)
      return (counts, x * 2.0)

    counts = torch.zeros(8, device="tpu")
    view = counts[2:6]
    x = torch.arange(8.0, device="tpu")
    gm = make_fx(fn, tracing_mode="fake")(counts.clone(), x)
    dbg = compile_debug.TpuCompileDebug()
    compiled = compiler.StaticCompiler(debug=dbg)(gm, [counts, x])

    # Mutated `counts` is already explicitly returned, so MLIR must emit only 2
    # outputs rather than duplicating `counts`.
    self.assertLen(dbg.stablehlo_forward_text, 1)
    self.assertIn(
        "-> (tensor<8xf32>, tensor<8xf32>)", dbg.stablehlo_forward_text[0]
    )

    out_counts, out_x = compiled(counts, x)
    utils.assert_close(out_counts.cpu(), x.cpu())
    utils.assert_close(out_x.cpu(), x.cpu() * 2.0)
    utils.assert_close(counts.cpu(), x.cpu())
    utils.assert_close(view.cpu(), x.cpu()[2:6])

  def test_static_compiler_raw_input_mutation_views_and_slices(self):
    def mutate_slice(
        counts: torch.Tensor, y: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
      counts[2:6].add_(y)
      return (y.sum(),)

    counts = torch.zeros(8, device="tpu")
    y = torch.tensor([1.0, 2.0, 3.0, 4.0], device="tpu")
    gm_slice = make_fx(mutate_slice, tracing_mode="fake")(counts.clone(), y)
    compiled_slice = compiler.StaticCompiler()(gm_slice, [counts, y])

    (s,) = compiled_slice(counts, y)
    expected = torch.zeros(8)
    expected[2:6] = y.cpu()
    utils.assert_close(s.cpu(), y.cpu().sum())
    utils.assert_close(counts.cpu(), expected)

    def mutate_view(
        v: torch.Tensor, delta: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
      v.add_(delta)
      return (delta.sum(),)

    base = torch.arange(24.0, device="tpu").reshape(4, 6)
    base_orig = base.cpu().clone()
    v = base.t()
    delta = torch.ones(6, 4, device="tpu") * 3.0
    gm_t = make_fx(mutate_view, tracing_mode="fake")(v.clone(), delta)
    compiled_t = compiler.StaticCompiler()(gm_t, [v, delta])

    (s_t,) = compiled_t(v, delta)
    utils.assert_close(s_t.cpu(), delta.cpu().sum())
    utils.assert_close(v.cpu(), base_orig.t() + delta.cpu())
    utils.assert_close(base.cpu(), base_orig + delta.cpu().t())

    base2 = torch.zeros(4, 8, device="tpu")
    strided = base2[:, ::2]
    delta2 = torch.ones(4, 4, device="tpu") * 5.0
    gm_strided = make_fx(mutate_view, tracing_mode="fake")(
        strided.clone(), delta2
    )
    compiled_strided = compiler.StaticCompiler()(gm_strided, [strided, delta2])

    (s_strided,) = compiled_strided(strided, delta2)
    expected_base2 = torch.zeros(4, 8)
    expected_base2[:, ::2] = 5.0
    utils.assert_close(s_strided.cpu(), delta2.cpu().sum())
    utils.assert_close(base2.cpu(), expected_base2)

    # Non-zero storage_offset slice passed directly as a mutated input.
    base3 = torch.zeros(8, device="tpu")
    offset_slice = base3[2:6]
    delta3 = torch.tensor([1.0, 2.0, 3.0, 4.0], device="tpu")
    gm_offset = make_fx(mutate_view, tracing_mode="fake")(
        offset_slice.clone(), delta3
    )
    compiled_offset = compiler.StaticCompiler()(
        gm_offset, [offset_slice, delta3]
    )
    (s_offset,) = compiled_offset(offset_slice, delta3)
    expected_base3 = torch.zeros(8)
    expected_base3[2:6] = delta3.cpu()
    utils.assert_close(s_offset.cpu(), delta3.cpu().sum())
    utils.assert_close(offset_slice.cpu(), delta3.cpu())
    utils.assert_close(base3.cpu(), expected_base3)

  def test_static_compiler_raw_input_mutation_with_rng_state(self):
    def fn(counts: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
      r = torch.rand_like(x)
      counts.add_(r)
      return (r,)

    counts = torch.zeros(8, device="tpu")
    x = torch.zeros(8, device="tpu")
    gm = make_fx(fn, tracing_mode="fake")(counts.clone(), x)
    compiled = compiler.StaticCompiler()(gm, [counts, x])

    self.assertTrue(compiled.updates_default_generator_state())
    # RNG-bearing mutating graphs also stay on the C++ fast runner.
    # pylint: disable-next=protected-access
    self.assertIsNotNone(compiled._fast_runner)
    (r1,) = compiled(counts, x)
    r1_cpu = r1.cpu()
    utils.assert_close(counts.cpu(), r1_cpu)

    (r2,) = compiled(counts, x)
    r2_cpu = r2.cpu()
    self.assertFalse(torch.equal(r1_cpu, r2_cpu))
    utils.assert_close(counts.cpu(), r1_cpu + r2_cpu)

  def test_static_compiler_raw_input_mutation_with_non_tensor_leading_args(
      self,
  ):
    graph = torch.fx.Graph()
    scale_node = graph.placeholder("scale")
    gen_node = graph.placeholder("gen")
    counts_node = graph.placeholder("counts")
    x_node = graph.placeholder("x")
    r_node = graph.call_function(
        torch.ops.aten.rand.generator,
        args=([8],),
        kwargs={
            "generator": gen_node,
            "device": torch.device("tpu"),
            "dtype": torch.float32,
        },
    )
    delta_node = graph.call_function(
        torch.ops.aten.mul.Tensor, args=(r_node, scale_node)
    )
    sum_node = graph.call_function(
        torch.ops.aten.add.Tensor, args=(delta_node, x_node)
    )
    graph.call_function(
        torch.ops.aten.add_.Tensor, args=(counts_node, sum_node)
    )
    graph.output((r_node,))
    gm = torch.fx.GraphModule(torch.nn.Module(), graph)

    gen = torch.Generator(device="tpu").manual_seed(123)
    counts = torch.zeros(8, device="tpu")
    x = torch.ones(8, device="tpu")
    compiled = compiler.StaticCompiler()(gm, [2.0, gen, counts, x])

    # pylint: disable-next=protected-access
    self.assertIsNotNone(compiled._fast_runner)
    (r1,) = compiled(2.0, gen, counts, x)
    r1_cpu = r1.cpu()
    utils.assert_close(counts.cpu(), r1_cpu * 2.0 + 1.0)

    (r2,) = compiled(2.0, gen, counts, x)
    r2_cpu = r2.cpu()
    self.assertFalse(torch.equal(r1_cpu, r2_cpu))
    utils.assert_close(counts.cpu(), (r1_cpu + r2_cpu) * 2.0 + 2.0)

  def test_base_buffer_id_edge_cases(self):
    cpu_tensor = torch.zeros(4)
    self.assertIsNone(tpu_torch_compile.base_buffer_id(cpu_tensor))
    with fake_tensor.FakeTensorMode():
      fake_tpu = torch.empty(4, device="tpu")
      self.assertIsNone(tpu_torch_compile.base_buffer_id(fake_tpu))

    tpu_tensor = torch.zeros(4, device="tpu")
    before_id = tpu_torch_compile.base_buffer_id(tpu_tensor)
    self.assertIsNotNone(before_id)
    tpu_tensor.add_(1.0)
    after_id = tpu_torch_compile.base_buffer_id(tpu_tensor)
    self.assertIsNotNone(after_id)
    self.assertNotEqual(before_id, after_id)

  def test_static_compiler_raw_input_mutation_pickle_roundtrip(self):
    def fn(counts: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
      counts.add_(x)
      return (x * 2.0,)

    counts = torch.zeros(8, device="tpu")
    x = torch.arange(8.0, device="tpu")
    gm = make_fx(fn, tracing_mode="fake")(counts.clone(), x)
    compiled = compiler.StaticCompiler()(gm, [counts, x])

    # pylint: disable-next=g-unsafe-pickle-load
    restored = pickle.loads(pickle.dumps(compiled))
    (out,) = restored(counts, x)
    utils.assert_close(out.cpu(), x.cpu() * 2.0)
    utils.assert_close(counts.cpu(), x.cpu())

  def test_static_compiler_non_mutating_keeps_fast_runner(self):
    def fn(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, ...]:
      return (x + y,)

    x = torch.arange(8.0, device="tpu")
    y = torch.ones(8, device="tpu")
    gm = make_fx(fn, tracing_mode="fake")(x, y)
    dbg = compile_debug.TpuCompileDebug()
    compiled = compiler.StaticCompiler(debug=dbg)(gm, [x, y])

    # pylint: disable-next=protected-access
    self.assertIsNotNone(compiled._fast_runner)
    self.assertIn("-> tensor<8xf32>", dbg.stablehlo_forward_text[0])
    (out,) = compiled(x, y)
    utils.assert_close(out.cpu(), x.cpu() + y.cpu())

  def test_static_compiler_raw_input_mutation_requires_grad_and_donation(self):
    def fn(param: torch.Tensor, grad: torch.Tensor) -> tuple[torch.Tensor, ...]:
      param.add_(grad)
      return (grad.sum(),)

    param = torch.ones(8, device="tpu", requires_grad=True)
    grad = torch.arange(8.0, device="tpu")
    with torch.no_grad():
      gm = make_fx(fn, tracing_mode="fake")(param.detach().clone(), grad)
    compiled = compiler.StaticCompiler()(gm, [param, grad], donated_inputs=[0])

    # Snapshot shares the pre-call buffer to verify PJRT donated it while
    # `param` receives the mutated output buffer cleanly.
    param_orig = param.detach().cpu().clone()
    param_before = param.detach().clone()
    (s,) = compiled(param, grad)
    utils.assert_close(s.cpu(), grad.cpu().sum())
    utils.assert_close(param.detach().cpu(), param_orig + grad.cpu())
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=verify buffer donation
        RuntimeError,
        r"to_copy\(\): cannot start a device to host copy from a donated or"
        r" deleted buffer",
    ):
      param_before.cpu()

    # Subsequent step continues cleanly on the updated donated tensor.
    (s2,) = compiled(param, grad)
    utils.assert_close(s2.cpu(), grad.cpu().sum())
    utils.assert_close(param.detach().cpu(), param_orig + 2.0 * grad.cpu())

  def test_torch_compile_auto_functionalized_preserves_unmutated_read(self):
    @torch.library.custom_op(
        "output_modify_test::add_one_inplace", mutates_args={"x"}
    )
    def add_one_inplace(x: torch.Tensor) -> None:
      x.add_(1.0)

    @add_one_inplace.register_fake
    def _(x: torch.Tensor) -> None:
      del x
      return

    def fn(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
      orig = x * 2.0
      torch.ops.output_modify_test.add_one_inplace(x)
      return orig, x + 3.0

    x_eager = torch.arange(8.0, device="tpu")
    x_comp = x_eager.clone()
    compiled = torch.compile(fn, backend="tpu", fullgraph=True)

    orig_e, out_e = fn(x_eager)
    orig_c, out_c = compiled(x_comp)
    utils.assert_close(orig_c.cpu(), orig_e.cpu())
    utils.assert_close(out_c.cpu(), out_e.cpu())
    utils.assert_close(x_comp.cpu(), x_eager.cpu())

    # Functional `auto_functionalized` (v1, v2, and view-aliased) nodes
    # decomposed in place by StaticCompiler keep `_fast_runner` active and do
    # not mutate caller inputs.
    def af_fn(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
      _, updated = torch.ops.higher_order.auto_functionalized(
          torch.ops.output_modify_test.add_one_inplace.default, x=x
      )
      return (updated,)

    x_af = torch.arange(8.0, device="tpu")
    gm_af = make_fx(af_fn, tracing_mode="fake")(x_af)
    compiled_af = compiler.StaticCompiler()(gm_af, [x_af])
    # pylint: disable-next=protected-access
    self.assertIsNotNone(compiled_af._fast_runner)
    (updated_af,) = compiled_af(x_af)
    utils.assert_close(updated_af.cpu(), torch.arange(8.0) + 1.0)
    utils.assert_close(x_af.cpu(), torch.arange(8.0))

    def af_v2_fn(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
      _, updated = torch.ops.higher_order.auto_functionalized_v2(
          torch.ops.output_modify_test.add_one_inplace.default,
          _x_base_index=0,
          _all_bases=[x],
      )
      return (updated,)

    x_af2 = torch.arange(8.0, device="tpu")
    gm_af2 = make_fx(af_v2_fn, tracing_mode="fake")(x_af2)
    compiled_af2 = compiler.StaticCompiler()(gm_af2, [x_af2])
    # pylint: disable-next=protected-access
    self.assertIsNotNone(compiled_af2._fast_runner)
    (updated_af2,) = compiled_af2(x_af2)
    utils.assert_close(updated_af2.cpu(), torch.arange(8.0) + 1.0)
    utils.assert_close(x_af2.cpu(), torch.arange(8.0))

    def af_view_fn(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
      _, updated = torch.ops.higher_order.auto_functionalized(
          torch.ops.output_modify_test.add_one_inplace.default, x=x[2:6]
      )
      return (updated,)

    x_view = torch.arange(8.0, device="tpu")
    gm_view = make_fx(af_view_fn, tracing_mode="fake")(x_view)
    compiled_view = compiler.StaticCompiler()(gm_view, [x_view])
    # pylint: disable-next=protected-access
    self.assertIsNotNone(compiled_view._fast_runner)
    (updated_view,) = compiled_view(x_view)
    utils.assert_close(updated_view.cpu(), torch.arange(8.0)[2:6] + 1.0)
    utils.assert_close(x_view.cpu(), torch.arange(8.0))

  def test_static_compiler_hybrid_raw_mutation_and_auto_functionalized(self):
    @torch.library.custom_op(
        "output_modify_test::add_ten_inplace", mutates_args={"x"}
    )
    def add_ten_inplace(x: torch.Tensor) -> None:
      x.add_(10.0)

    @add_ten_inplace.register_fake
    def _(x: torch.Tensor) -> None:
      del x
      return

    def hybrid_fn(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
      x.add_(1.0)
      _, af_out = torch.ops.higher_order.auto_functionalized(
          torch.ops.output_modify_test.add_ten_inplace.default, x=x
      )
      return (af_out,)

    x = torch.arange(8.0, device="tpu")
    gm = make_fx(hybrid_fn, tracing_mode="fake")(x.clone())
    compiled = compiler.StaticCompiler(debug=True)(gm, [x])

    # pylint: disable-next=protected-access
    self.assertIsNotNone(compiled._fast_runner)
    self.assertIn("aten.clone", compiled.graph_module_debug_str)
    (af_out,) = compiled(x)
    # Only the raw `x.add_(1.0)` mutates `x`; `auto_functionalized` stays pure.
    utils.assert_close(af_out.cpu(), torch.arange(8.0) + 11.0)
    utils.assert_close(x.cpu(), torch.arange(8.0) + 1.0)

    # Also verify `auto_functionalized_v2` in a hybrid graph and explicit
    # `only_clone_these_tensors` marking for PyTorch 2.11 compatibility.
    def hybrid_v2_fn(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
      x.add_(1.0)
      _, af_out = torch.ops.higher_order.auto_functionalized_v2(
          torch.ops.output_modify_test.add_ten_inplace.default,
          _x_base_index=0,
          _all_bases=[x],
      )
      return (af_out,)

    x_v2 = torch.arange(8.0, device="tpu")
    gm_v2 = make_fx(hybrid_v2_fn, tracing_mode="fake")(x_v2.clone())
    compiled_v2 = compiler.StaticCompiler(debug=True)(gm_v2, [x_v2])
    self.assertIn("aten.clone", compiled_v2.graph_module_debug_str)
    (af_v2_out,) = compiled_v2(x_v2)
    utils.assert_close(af_v2_out.cpu(), torch.arange(8.0) + 11.0)
    utils.assert_close(x_v2.cpu(), torch.arange(8.0) + 1.0)

  def test_static_compiler_raw_input_mutation_python_fallback(self):
    def det_fn(
        counts: torch.Tensor, x: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
      counts.add_(x)
      return (x * 2.0,)

    counts = torch.zeros(8, device="tpu")
    x = torch.arange(8.0, device="tpu")
    gm_det = make_fx(det_fn, tracing_mode="fake")(counts.clone(), x)
    compiled_det = compiler.StaticCompiler()(gm_det, [counts, x])
    compiled_det._fast_runner = None  # pylint: disable=protected-access
    (out,) = compiled_det(counts, x)
    utils.assert_close(out.cpu(), x.cpu() * 2.0)
    utils.assert_close(counts.cpu(), x.cpu())

    def rng_fn(
        counts: torch.Tensor, x: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
      r = torch.rand_like(x)
      counts.add_(r)
      return (r,)

    counts_rng = torch.zeros(8, device="tpu")
    gm_rng = make_fx(rng_fn, tracing_mode="fake")(counts_rng.clone(), x)
    compiled_rng = compiler.StaticCompiler()(gm_rng, [counts_rng, x])
    compiled_rng._fast_runner = None  # pylint: disable=protected-access
    (r1,) = compiled_rng(counts_rng, x)
    utils.assert_close(counts_rng.cpu(), r1.cpu())

  def test_compiled_inplace_mutation_preserves_clones_views_and_batchnorm(self):
    def write_slice(buf: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
      buf[7:8] = update
      return update.sum()

    small_eager = torch.zeros(16, 16, device="tpu")
    small_comp = small_eager.clone()
    upd = torch.randn(1, 16, device="tpu")
    pre_clone_eager = small_eager.clone()
    pre_clone_comp = small_comp.clone()
    view_eager = small_eager[7:8]
    view_comp = small_comp[7:8]

    compiled_small = torch.compile(write_slice, backend="tpu", fullgraph=True)
    with torch.no_grad():
      out_eager = write_slice(small_eager, upd)
      out_comp = compiled_small(small_comp, upd)
    utils.assert_close(out_comp.cpu(), out_eager.cpu())
    utils.assert_close(small_comp.cpu(), small_eager.cpu())
    utils.assert_close(pre_clone_comp.cpu(), pre_clone_eager.cpu())
    utils.assert_close(view_comp.cpu(), view_eager.cpu())

    bn_eager = torch.nn.BatchNorm1d(16, device="tpu").train()
    bn_comp = copy.deepcopy(bn_eager)
    compiled_bn = torch.compile(bn_comp, backend="tpu", fullgraph=True)
    x1 = torch.randn(4, 16, device="tpu", requires_grad=True)
    x2 = torch.randn(4, 16, device="tpu", requires_grad=True)
    x1_c = x1.detach().clone().requires_grad_(True)
    x2_c = x2.detach().clone().requires_grad_(True)

    # Warm up two forward calls before one backward.
    (bn_eager(x1).sum() + bn_eager(x2).sum()).backward()
    (compiled_bn(x1_c).sum() + compiled_bn(x2_c).sum()).backward()
    utils.assert_close(bn_comp.running_mean.cpu(), bn_eager.running_mean.cpu())
    utils.assert_close(bn_comp.running_var.cpu(), bn_eager.running_var.cpu())
    utils.assert_close(x1_c.grad.cpu(), x1.grad.cpu())
    utils.assert_close(x2_c.grad.cpu(), x2.grad.cpu())

    # Steady-state two-batch BatchNorm must trigger zero extra compilations.
    bn_comp.zero_grad(set_to_none=True)
    x1_c.grad = None
    x2_c.grad = None
    with utils.count_tpu_compilations(clear_cache=False) as compilations:
      (compiled_bn(x1_c).sum() + compiled_bn(x2_c).sum()).backward()
    self.assertEqual(compilations.count, 0)

  # Compiled input mutations do not donate buffers yet; fixed by passing
  # lifted input-output aliases with runtime non-donatable buffer guards.
  @absltest.expectedFailure
  def test_compiled_inplace_mutation_donates_buffer(self):
    def write_slice(buf: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
      buf[7:8] = update
      return update.sum()

    buf = torch.zeros(1024, 8192, dtype=torch.float32, device="tpu")
    buf_bytes = buf.numel() * buf.element_size()
    large_upd = torch.randn(1, 8192, dtype=torch.float32, device="tpu")
    compiled_large = torch.compile(write_slice, backend="tpu", fullgraph=True)
    with torch.no_grad():
      # Warm up compilation and runtime allocations before measuring peak HBM.
      float(compiled_large(buf, large_upd).cpu())
      torch.accelerator.synchronize()
      gc.collect()
      torch.accelerator.reset_peak_memory_stats()
      mem_base = torch.accelerator.memory_allocated()

      float(compiled_large(buf, large_upd).cpu())
      torch.accelerator.synchronize()
    peak_above_base = torch.accelerator.max_memory_allocated() - mem_base
    # Buffer is donated in-place without allocating another 32 MiB copy.
    self.assertLess(peak_above_base, 0.5 * buf_bytes)


if __name__ == "__main__":
  absltest.main()
