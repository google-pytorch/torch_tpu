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

from absl import logging
from absl.testing import absltest
import torch
from torch.fx.experimental.proxy_tensor import make_fx
from torch_tpu._internal import testing as tt_testing
from torch_tpu._internal.compile import compiler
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

  # TODO(b/591862164): Remove once StaticCompiler propagates raw in-place writes
  # on input placeholders.
  @absltest.expectedFailure
  def test_static_compiler_raw_input_mutation(self):
    def fn(counts: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
      counts.add_(x)
      return (x * 2.0,)

    counts = torch.zeros(8, device="tpu")
    x = torch.arange(8.0, device="tpu")
    gm = make_fx(fn, tracing_mode="fake")(counts.clone(), x)
    compiled = compiler.StaticCompiler()(gm, [counts, x])

    (out,) = compiled(counts, x)
    utils.assert_close(out.cpu(), (x.cpu() * 2.0))
    utils.assert_close(counts.cpu(), x.cpu())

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

  # TODO(b/545738245): Remove once compiled input mutations donate buffers with
  # runtime non-donatable guards.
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
