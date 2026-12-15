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

import collections
from collections.abc import Callable, Iterator
import contextlib
import gc
import operator
import pickle
import re
from typing import Any, NamedTuple
import unittest.mock
from absl import logging
from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch._subclasses import fake_tensor as fake_tensor_mod
from torch.fx.experimental import proxy_tensor
from torch.fx.experimental import symbolic_shapes
from torch.utils import checkpoint
from torch_tpu._internal.compile import compiler
from torch_tpu._internal.compile import split_compiler
from torch_tpu._internal.compile import tpu_torch_compile
from torch_tpu._internal.distributed import collective_ops
from torch_tpu._internal.distributed import spmd_util
from torch_tpu._internal.utils import test_utils as utils
from tests import seed_test_utils


class _PicklablePairOutput(NamedTuple):
  sum: torch.Tensor
  diff: torch.Tensor


class SplitCompileTest(seed_test_utils.RepeatableTest):

  def setUp(self):
    super().setUp()
    if not torch.accelerator.is_available():
      self.skipTest("TPU accelerator not available in this test environment.")

  @contextlib.contextmanager
  def _assert_splits_on_mul(self) -> Iterator[None]:
    """Treats aten.mul as a collective and asserts the graph was split on it."""
    new_ops = collective_ops.COLLECTIVE_OPS + (torch.ops.aten.mul,)
    with (
        unittest.mock.patch.object(collective_ops, "COLLECTIVE_OPS", new_ops),
        self.assertLogs(logging.get_absl_logger(), level="INFO") as logs,
    ):
      yield
    num_partitions = [
        int(n)
        for n in re.findall(
            r"Split graph into (\d+) partitions", "\n".join(logs.output)
        )
    ]
    self.assertNotEmpty(num_partitions)
    self.assertGreater(max(num_partitions), 1)

  def test_split_graph_with_dynamic_tensor(self):
    def f(x):
      y = x * 2
      z = y + 3
      return z + 4

    # Force a split on 'mul' (x * 2).
    with self._assert_splits_on_mul():
      compiled_f = torch.compile(f, backend="tpu")

      x = torch.ones((2, 2), device="tpu")
      torch._dynamo.mark_dynamic(x, 0, min=2, max=8)
      torch._dynamo.mark_dynamic(x, 1, min=2, max=8)

      res = compiled_f(x)

    expected = torch.full((2, 2), 9.0, device="cpu")
    utils.assert_close(res.cpu(), expected)

  def test_split_graph_with_direct_symint_usage(self):
    def f(x):
      s1 = x.shape[0]
      s2 = x.shape[1]
      y = x * 2
      z = y.reshape(s1, 1, s2, 1)
      return z + 3

    # Force a split on 'mul' (x * 2).
    with self._assert_splits_on_mul():
      compiled_f = torch.compile(f, backend="tpu")

      x = torch.ones((8, 6), device="tpu")
      torch._dynamo.mark_dynamic(x, 0, min=2, max=16)
      torch._dynamo.mark_dynamic(x, 1, min=2, max=16)

      res = compiled_f(x)

    expected = torch.full((8, 1, 6, 1), 5.0, device="cpu")
    utils.assert_close(res.cpu(), expected)

  def test_split_graph_with_compound_symint_in_backward(self):
    """Verifies backward split when a partition only receives a compound SymInt.

    AOTAutograd saves `s0 // 2` from forward as a backward placeholder.
    Splitting backward on `mul` leaves the upstream partition (`(-y).sum()`
    grad) with only scalar `grad_out` and `s0 // 2`, while `s0` is only used
    downstream in `slice_backward`.
    """

    def f(x):
      y = x[: x.shape[0] // 2] * 2.0
      return (-y).sum()

    x_ref = (
        torch.arange(32, dtype=torch.float32).reshape(8, 4).requires_grad_(True)
    )
    out_ref = f(x_ref)
    out_ref.backward()

    with self._assert_splits_on_mul():
      compiled_f = torch.compile(f, backend="tpu")

      x = x_ref.detach().to("tpu").requires_grad_(True)
      torch._dynamo.mark_dynamic(x, 0, min=8, max=16)
      out = compiled_f(x)
      out.backward()

    utils.assert_close(out.detach().cpu(), out_ref.detach())
    utils.assert_close(x.grad.cpu(), x_ref.grad)

  def test_split_graph_with_embedded_constants(self):
    def f(x):
      y = x * 2
      c = torch.tensor(5.0)
      return y + c

    with self._assert_splits_on_mul():
      compiled_f = torch.compile(f, backend="tpu")

      x = torch.ones((2, 2), device="tpu")
      res = compiled_f(x)

    expected = torch.full((2, 2), 7.0, device="cpu")
    utils.assert_close(res.cpu(), expected)

  def test_split_graph_without_value_metadata(self):
    """Verifies that nodes of a graph without fake values are compiled for TPU."""

    def f(x):
      y = torch.ops.aten.sin(x)
      z = torch.ops.aten.mul(y, 2.0)
      return torch.ops.aten.add(z, 3.0)

    # Monkeypatch COLLECTIVE_OPS to force a split on 'mul'.
    orig_ops = collective_ops.COLLECTIVE_OPS
    new_ops = orig_ops + (torch.ops.aten.mul,)

    x = torch.ones((2, 2), device="tpu")
    with unittest.mock.patch.object(collective_ops, "COLLECTIVE_OPS", new_ops):
      split_comp = split_compiler.SplitCompiler(compiler.StaticCompiler())
      executable = split_comp(torch.fx.symbolic_trace(f), (x,))

    self.assertLen(executable.compiled_executables, 3)
    utils.assert_close(executable(x).cpu(), f(x).cpu())

  def test_split_graph_with_mutated_returned_placeholder(self):
    """Verifies that an FX graph returning in-place mutated input placeholders is correctly compiled by SplitCompiler and returns updated tensors."""
    graph = torch.fx.Graph()
    p_weight = graph.placeholder("weight")
    p_grad = graph.placeholder("grad")
    add_node = graph.call_function(
        torch.ops.aten.add_.Tensor, (p_weight, p_grad)
    )
    graph.output((add_node, p_weight))
    gm = torch.fx.GraphModule(torch.nn.Module(), graph)

    base_compiler = compiler.StaticCompiler()
    split_comp = split_compiler.SplitCompiler(base_compiler)

    weight = torch.ones((2, 2), device="tpu")
    grad = torch.full((2, 2), 2.0, device="tpu")
    executable = split_comp(gm, (weight, grad))
    res_add, res_weight = executable(weight, grad)

    expected = torch.full((2, 2), 3.0, device="cpu")
    utils.assert_close(res_add.cpu(), expected)
    utils.assert_close(res_weight.cpu(), expected)

  def test_compiled_forward_does_not_copy_saved_weights(self):
    """Verifies that a compiled forward holds no copies of the weights."""
    # Two 16 MiB weights: 4096 * 1024 * 4 bytes each.
    model = torch.nn.Sequential(
        torch.nn.Linear(1024, 4096, bias=False),
        torch.nn.SiLU(),
        torch.nn.Linear(4096, 1024, bias=False),
    ).to("tpu")
    x = torch.randn(8, 1024, device="tpu", requires_grad=True)
    compiled = torch.compile(
        model, backend="tpu", options={"serializable": False}
    )
    # Compiles the forward and backward and allocates the gradients.
    compiled(x).sum().backward()

    gc.collect()
    torch.accelerator.synchronize()
    mem_before = torch.accelerator.memory_allocated()
    y = compiled(x)
    torch.accelerator.synchronize()
    mem_held = torch.accelerator.memory_allocated() - mem_before
    y.sum().backward()

    # Backward needs both weights. The activations it needs and `y` take
    # less than 1 MiB, and copies of the weights would add 32 MiB.
    self.assertLess(mem_held, 5 * 1024 * 1024)  # < 5 MiB

  def test_compiled_forward_copies_buffer_it_updates(self):
    """Verifies backward after a forward that reads and then updates a buffer.

    The forward returns the buffer for backward, and AOTAutograd copies the
    new value into it after the forward runs. Unlike the weights in the test
    above, the buffer has to be returned as a copy.
    """

    class ScaleThenUpdate(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.register_buffer("scale", torch.ones(4))

      def forward(self, x):
        # Backward needs `scale + 1`. Eager autograd saves the sum, so the
        # update below is allowed, but the min-cut partitioner saves `scale`
        # itself and recomputes the sum in backward.
        y = x * (self.scale + 1)
        self.scale.add_(1)
        return y

    model = ScaleThenUpdate()
    tpu_model = ScaleThenUpdate().to("tpu")
    x = torch.randn(2, 4, requires_grad=True)
    tpu_x = x.detach().to("tpu").requires_grad_()
    compiled = torch.compile(
        tpu_model, backend="tpu", options={"serializable": False}
    )

    model(x).sum().backward()
    compiled(tpu_x).sum().backward()

    utils.assert_close(tpu_x.grad.cpu(), x.grad)
    utils.assert_close(tpu_model.scale.cpu(), model.scale)

  def test_compiling_get_attr_constant_does_not_copy_it(self):
    """Verifies that compiling a graph does not duplicate `get_attr` constants."""
    # 128 MiB parameter: 1024 * 32768 * 4 bytes = 134,217,728 bytes.
    rows, cols = 1024, 32768

    root = torch.nn.Module()
    root.weight = torch.zeros((rows, cols), dtype=torch.float32).to("tpu")

    graph = torch.fx.Graph()
    p_x = graph.placeholder("x")
    c = graph.get_attr("weight")
    out = graph.call_function(torch.matmul, (p_x, c))
    graph.output(out)
    gm = torch.fx.GraphModule(root, graph)

    base_compiler = compiler.StaticCompiler()
    split_comp = split_compiler.SplitCompiler(base_compiler)
    x = torch.zeros((1, rows), dtype=torch.float32, device="tpu")

    gc.collect()
    torch.accelerator.synchronize()
    torch.accelerator.reset_peak_memory_stats()
    mem_before = torch.accelerator.memory_allocated()

    split_comp(gm, (x,))

    torch.accelerator.synchronize()
    peak_mem_increase = torch.accelerator.max_memory_allocated() - mem_before

    # Assert that the peak memory increase is minimal, i.e. no large tensor
    # copies were made.
    self.assertLess(peak_mem_increase, 5 * 1024 * 1024)  # < 5 MiB

  def test_serializing_executable_does_not_retain_sunk_constants(self):
    """Verifies a compiled executable does not serialize the constants sunk into its submodules."""
    const_shape = (4096, 64, 128)

    root = torch.nn.Module()
    root.const = (
        torch.arange(4096 * 64 * 128, dtype=torch.float32)
        .reshape(const_shape)
        .to("tpu")
    )

    graph = torch.fx.Graph()
    p_x = graph.placeholder("x")
    c = graph.get_attr("const")
    graph.output(graph.call_function(torch.ops.aten.add.Tensor, (p_x, c)))
    gm = torch.fx.GraphModule(root, graph)

    x = torch.ones(const_shape, dtype=torch.float32, device="tpu")
    split_comp = split_compiler.SplitCompiler(compiler.StaticCompiler())
    executable = split_comp(gm, (x,))

    payload = pickle.dumps(executable)

    gc.collect()
    torch.accelerator.synchronize()
    mem_before = torch.accelerator.memory_allocated()

    restored = pickle.loads(payload)

    torch.accelerator.synchronize()
    mem_increase = torch.accelerator.memory_allocated() - mem_before
    self.assertLess(mem_increase, 5 * 1024 * 1024)  # < 5 MiB

    # We check that the constant is still present in the serialized executable
    # by ensuring the result is correct.
    utils.assert_close(
        restored(x)[0, 0, :4].cpu(), torch.tensor([1.0, 2.0, 3.0, 4.0])
    )

  @parameterized.named_parameters(
      ("single_field", 1),
      ("two_fields", 2),
  )
  def test_split_compile_preserves_namedtuple_output(self, num_fields: int):
    x = torch.randn(4, 4, device="tpu")
    y = torch.randn(4, 4, device="tpu")
    graph = torch.fx.Graph()
    px = graph.placeholder("x")
    py_node = graph.placeholder("y")
    sum_node = graph.call_function(torch.ops.aten.add.Tensor, (px, py_node))
    if num_fields == 1:
      out_type = collections.namedtuple("Single", ["sum"])
      graph.output(out_type(sum_node))
    else:
      out_type = collections.namedtuple("Pair", ["sum", "diff"])
      diff_node = graph.call_function(torch.ops.aten.sub.Tensor, (px, py_node))
      graph.output(out_type(sum_node, diff_node))
    gm = torch.fx.GraphModule(torch.nn.Module(), graph)

    executable = split_compiler.SplitCompiler(compiler.StaticCompiler())(
        gm, (x, y)
    )
    out = executable(x, y)

    self.assertIs(type(out), out_type)
    utils.assert_close(out.sum.cpu(), (x + y).cpu())
    if num_fields == 2:
      utils.assert_close(out.diff.cpu(), (x - y).cpu())

  def test_checkpointed_spmd_safe_block_is_not_split(self):
    """Verifies a checkpointed `@spmd_safe` block stays a single partition.

    `checkpoint.checkpoint` emits an unannotated outer higher-order op wrapping
    `safe_block`'s child `GraphModule`. Treating `aten.mul` as a collective
    checks that `SplitCompiler` inspects the child subgraph and keeps both
    forward and backward unsplit (`[1, 1]` partitions).
    """

    @spmd_util.spmd_safe
    def safe_block(x):
      return x + (x * 2.0) * 3.0

    def f(x):
      return checkpoint.checkpoint(safe_block, x, use_reentrant=False)

    new_ops = collective_ops.COLLECTIVE_OPS + (torch.ops.aten.mul,)
    x = torch.ones((2, 2), device="tpu", requires_grad=True)
    with (
        unittest.mock.patch.object(collective_ops, "COLLECTIVE_OPS", new_ops),
        self.assertLogs(logging.get_absl_logger(), level="INFO") as logs,
    ):
      compiled_f = torch.compile(
          f, backend="tpu", options={"serializable": False}
      )
      compiled_f(x).sum().backward()

    num_partitions = [
        int(n)
        for n in re.findall(
            r"Split graph into (\d+) partitions", "\n".join(logs.output)
        )
    ]
    self.assertEqual(num_partitions, [1, 1])
    utils.assert_close(x.grad.cpu(), torch.full((2, 2), 7.0))

  def test_move_constants_to_cpu(self):
    const = torch.tensor([1.0, 2.0], device="tpu")
    gm = proxy_tensor.make_fx(lambda x: x + const)(
        torch.ones((2,), device="tpu")
    )
    buffers = dict(gm.named_buffers())
    self.assertLen(buffers, 1)
    const_name = next(iter(buffers))

    split_compiler._move_constants_to_cpu(gm)

    moved = getattr(gm, const_name)
    self.assertEqual(moved.device.type, "cpu")
    utils.assert_close(moved, torch.tensor([1.0, 2.0]))

  def test_move_constants_to_cpu_nested_param(self):
    child_param = torch.nn.Parameter(
        torch.tensor([2.0], device="tpu"), requires_grad=True
    )

    def branch(t):
      return t + child_param

    def fn(pred, x):
      return torch.ops.higher_order.cond(pred, branch, branch, (x,))

    with torch.no_grad():
      parent_gm = proxy_tensor.make_fx(fn)(
          torch.tensor(True, device="tpu"), torch.ones((1,), device="tpu")
      )

    child_params = dict(parent_gm.true_graph_0.named_parameters())
    self.assertLen(child_params, 1)
    param_name = next(iter(child_params))

    split_compiler._move_constants_to_cpu(parent_gm)

    moved_param = getattr(parent_gm.true_graph_0, param_name)
    self.assertIsInstance(moved_param, torch.nn.Parameter)
    self.assertEqual(moved_param.device.type, "cpu")
    self.assertTrue(moved_param.requires_grad)

  def test_move_constants_to_cpu_under_fake_mode(self):
    const = torch.tensor([1.0], device="tpu")
    gm = proxy_tensor.make_fx(lambda x: x + const)(
        torch.ones((1,), device="tpu")
    )
    buffers = dict(gm.named_buffers())
    self.assertLen(buffers, 1)
    const_name = next(iter(buffers))

    with torch._subclasses.fake_tensor.FakeTensorMode():
      split_compiler._move_constants_to_cpu(gm)

    moved = getattr(gm, const_name)
    self.assertEqual(moved.device.type, "cpu")
    self.assertNotIsInstance(moved, torch._subclasses.fake_tensor.FakeTensor)

  @parameterized.named_parameters(
      ("generator", "generator", "generator"),
      ("pinned_host", "pinned_host", "pinned-host or custom-layout"),
      ("custom_layout", "custom_layout", "pinned-host or custom-layout"),
  )
  def test_pickle_graph_rejects_unsupported_inputs(
      self, kind: str, expected_regex: str
  ):
    gm = torch.fx.symbolic_trace(lambda x, extra: x * 2.0)

    x = torch.ones((2, 2), device="tpu")
    fake_mode = torch._subclasses.fake_tensor.FakeTensorMode()
    fake_x = fake_mode.from_tensor(x)
    if kind == "generator":
      extra = tpu_torch_compile.make_export_mode_device_generator(
          torch.Generator(device="tpu")
      )
    elif kind == "pinned_host":
      extra = fake_mode.from_tensor(torch.ones((2, 2), device="tpu"))
      extra._is_pinned_host = True
    else:
      extra = fake_mode.from_tensor(torch.ones((2, 2), device="tpu"))
      extra._tpu_device_layout = tpu_torch_compile.get_default_layout(
          x.dtype, x.shape
      )

    state = split_compiler._SnapshotState(
        gm, (fake_x, extra), is_fwd=True, module_name=None
    )
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Compiler unit test.
        pickle.PicklingError, expected_regex
    ):
      split_compiler._pickle_graph(state)

  def test_recompile_fn_pickle_preserves_cpu_placement(self):
    def fn(x):
      c = torch.tensor([1.0, 2.0, 3.0])
      return x * c.to(x.device) + (torch.ones(3) * c).to(x.device)

    x = torch.tensor([2.0, 3.0, 4.0], device="tpu")
    c = torch.tensor([1.0, 2.0, 3.0])
    with torch.no_grad():
      gm = proxy_tensor.make_fx(
          fn, tracing_mode="fake", _allow_non_fake_inputs=True
      )(x)
    fake_x = torch._subclasses.fake_tensor.FakeTensorMode().from_tensor(x)
    recompile_fn = split_compiler._RecompileFn(
        split_compiler.SplitCompiler(compiler.StaticCompiler()),
        split_compiler._SnapshotState(
            gm, (fake_x,), is_fwd=True, module_name=None
        ),
    )

    recompiled = pickle.loads(pickle.dumps(recompile_fn))()
    num_cpu_partitions = sum(
        isinstance(submod, torch.fx.GraphModule)
        for submod in recompiled._split_gm.children()
    )
    self.assertEqual(
        (len(recompiled.compiled_executables), num_cpu_partitions), (1, 1)
    )
    utils.assert_close(
        recompiled(x).cpu(), torch.tensor([2.0, 3.0, 4.0]) * c + c
    )

  @parameterized.named_parameters(
      ("select", lambda t: t[1], torch.tensor([0, 2])),
      ("float_select", lambda t: t[1], torch.tensor([0.0, 2.0])),
      ("strided_slice", lambda t: t[1::2], torch.tensor([0, 2, 0, 3, 0, 4])),
      ("transpose", lambda t: t.t(), torch.arange(6).reshape(2, 3)),
  )
  def test_cpu_view_argument_to_tpu_partition(self, view_fn, cpu_tensor):
    # `view_fn(cpu_tensor)` runs in a CPU partition and its output, a view with
    # a non-trivial layout, is an argument of the TPU partition.
    def f(x):
      return x * view_fn(cpu_tensor).to(x.device)

    x = torch.arange(6.0, device="tpu").reshape(2, 3)
    if view_fn(cpu_tensor).dim() == 2:
      x = x.reshape(3, 2)
    res = torch.compile(f, backend="tpu")(x)
    utils.assert_close(res.cpu(), f(x.cpu()))

  def test_cpu_argument_strides_are_preserved(self):
    # Dense CPU arguments keep their strides when copied to the device, and
    # views taken of them inside the TPU partition depend on those strides.
    c = torch.arange(9.0).view(3, 3)
    img = (
        torch.arange(24.0)
        .view(1, 2, 3, 4)
        .contiguous(memory_format=torch.channels_last)
    )

    def transpose_scaled(x, c):
      y = c.t().to(x.device)
      s = (x * y).sum().cpu()
      return y * s

    def as_strided_of_transpose(x, c):
      return torch.as_strided(c.t().to(x.device), (3,), (1,), 0) + x

    def transpose_back_and_flatten(x, c):
      return c.t().to(x.device).t().reshape(9) + x

    def channels_last_permute(x, img):
      return img.to(x.device).permute(0, 2, 3, 1).reshape(1, 3, 8) + x

    cases = (
        (transpose_scaled, torch.ones(3, 3), c),
        (as_strided_of_transpose, torch.zeros(3), c),
        (transpose_back_and_flatten, torch.zeros(9), c),
        (channels_last_permute, torch.zeros(1, 3, 8), img),
    )
    for f, x, arg in cases:
      with self.subTest(f.__name__):
        res = torch.compile(f, backend="tpu", fullgraph=True)(x.to("tpu"), arg)
        utils.assert_close(res.cpu(), f(x, arg))

  def test_split_graph_cross_device_subgraph_rng_ordering(self):
    # A higher-order op returning CPU tensors whose subgraph calls TPU RNG
    # must still chain onto the TPU RNG stream so earlier TPU RNG runs before it
    # and later TPU RNG runs after it.
    def fn(pred, x):
      r1 = torch.rand((4,), device=x.device)
      cond_out = torch.cond(
          pred,
          lambda t: (torch.rand((4,), device=t.device) + t).cpu(),
          lambda t: torch.zeros((4,), dtype=t.dtype, device="cpu") + t.cpu(),
          (x,),
      )
      r2 = torch.rand((4,), device=x.device)
      return r1, cond_out, r2

    pred_cpu = torch.tensor(True, dtype=torch.bool, device="cpu")
    x_tpu = torch.ones((4,), dtype=torch.float32, device="tpu")

    with torch._subclasses.fake_tensor.FakeTensorMode() as fake_mode:
      fake_pred = fake_mode.from_tensor(pred_cpu, static_shapes=True)
      fake_x = fake_mode.from_tensor(x_tpu, static_shapes=True)
      traced = proxy_tensor.make_fx(fn, tracing_mode="fake")(fake_pred, fake_x)
      devices = split_compiler._assign_devices(traced.graph)
      cond_nodes = [
          n
          for n in traced.graph.nodes
          if n.target is torch.ops.higher_order.cond
      ]
      self.assertLen(cond_nodes, 1)
      self.assertEqual(devices[cond_nodes[0]], split_compiler._Device.CPU)
      self.assertEqual(
          split_compiler._node_rng_devices(
              traced, cond_nodes[0], devices[cond_nodes[0]], {}
          ),
          (split_compiler._Device.TPU,),
      )

      compiled_exe = split_compiler.SplitCompiler(compiler.StaticCompiler())(
          traced, (fake_pred, fake_x)
      )
      self.assertGreaterEqual(len(list(compiled_exe._split_gm.children())), 3)  # pylint: disable=protected-access
      self.assertTrue(compiled_exe.updates_default_generator_state())
      self.assertTrue(
          pickle.loads(
              pickle.dumps(compiled_exe)
          ).updates_default_generator_state()
      )

    for pred_val in (True, False):
      pred = torch.tensor(pred_val, dtype=torch.bool, device="cpu")
      for seed in (17, 29):
        with self.subTest(pred_val=pred_val, seed=seed):
          torch.tpu.manual_seed(seed)
          eager_r1, eager_cond, eager_r2 = fn(pred, x_tpu)
          after_eager = torch.rand((4,), device="tpu").cpu()

          torch.tpu.manual_seed(seed)
          compiled_r1, compiled_cond, compiled_r2 = compiled_exe(pred, x_tpu)
          after_compiled = torch.rand((4,), device="tpu").cpu()

          utils.assert_close(compiled_r1.cpu(), eager_r1.cpu())
          utils.assert_close(compiled_cond, eager_cond)
          utils.assert_close(compiled_r2.cpu(), eager_r2.cpu())
          utils.assert_close(after_compiled, after_eager)

    # E2E torch.compile parity as well.
    compiled_fn = torch.compile(
        fn, backend="tpu", fullgraph=True, dynamic=False
    )
    for pred_val in (True, False):
      pred = torch.tensor(pred_val, dtype=torch.bool, device="cpu")
      with self.subTest(pred_val=pred_val, e2e=True):
        torch.tpu.manual_seed(31)
        eager_r1, eager_cond, eager_r2 = fn(pred, x_tpu)
        after_eager = torch.rand((4,), device="tpu").cpu()

        torch.tpu.manual_seed(31)
        compiled_r1, compiled_cond, compiled_r2 = compiled_fn(pred, x_tpu)
        after_compiled = torch.rand((4,), device="tpu").cpu()

        utils.assert_close(compiled_r1.cpu(), eager_r1.cpu())
        utils.assert_close(compiled_cond, eager_cond)
        utils.assert_close(compiled_r2.cpu(), eager_r2.cpu())
        utils.assert_close(after_compiled, after_eager)

  def test_split_graph_subgraph_only_rng_reports_stateful(self):
    # Verify `_has_tpu_subgraph_rng` alone makes `updates_default_generator_state()`
    # True (including across pickle) when no compiled TPU partition uses RNG.
    def cond_only_fn(pred, x):
      shifted = x + 1.0
      return torch.cond(
          pred,
          lambda t: (torch.rand((4,), device=t.device) + t).cpu(),
          lambda t: torch.zeros((4,), dtype=t.dtype, device="cpu") + t.cpu(),
          (shifted,),
      )

    pred_cpu = torch.tensor(True, dtype=torch.bool, device="cpu")
    x_tpu = torch.ones((4,), dtype=torch.float32, device="tpu")

    with torch._subclasses.fake_tensor.FakeTensorMode() as fake_mode:
      fake_pred = fake_mode.from_tensor(pred_cpu, static_shapes=True)
      fake_x = fake_mode.from_tensor(x_tpu, static_shapes=True)
      traced_cond_only = proxy_tensor.make_fx(
          cond_only_fn, tracing_mode="fake"
      )(fake_pred, fake_x)
      cond_only_exe = split_compiler.SplitCompiler(compiler.StaticCompiler())(
          traced_cond_only, (fake_pred, fake_x)
      )
      self.assertNotEmpty(cond_only_exe.compiled_executables)
      self.assertTrue(
          all(
              not exe.updates_default_generator_state()
              for exe in cond_only_exe.compiled_executables
          )
      )
      self.assertTrue(cond_only_exe.updates_default_generator_state())
      self.assertTrue(
          pickle.loads(
              pickle.dumps(cond_only_exe)
          ).updates_default_generator_state()
      )

    compiled_cond_only = torch.compile(
        cond_only_fn, backend="tpu", fullgraph=True, dynamic=False
    )
    for pred_val in (True, False):
      pred = torch.tensor(pred_val, dtype=torch.bool, device="cpu")
      for seed in (41, 53):
        with self.subTest(pred_val=pred_val, seed=seed):
          torch.tpu.manual_seed(seed)
          eager_cond = cond_only_fn(pred, x_tpu)
          after_eager = torch.rand((4,), device="tpu").cpu()

          torch.tpu.manual_seed(seed)
          direct_cond = cond_only_exe(pred, x_tpu)
          after_direct = torch.rand((4,), device="tpu").cpu()

          torch.tpu.manual_seed(seed)
          compiled_cond = compiled_cond_only(pred, x_tpu)
          after_compiled = torch.rand((4,), device="tpu").cpu()

          utils.assert_close(direct_cond, eager_cond)
          utils.assert_close(after_direct, after_eager)
          utils.assert_close(compiled_cond, eager_cond)
          utils.assert_close(after_compiled, after_eager)


class SplitCompileHermeticTest(seed_test_utils.RepeatableTest):

  def test_compiled_submodule_preserves_metadata(self):
    child = torch.fx.symbolic_trace(torch.nn.Identity())
    child.meta["compiler_annotation"] = (1, 3)

    parent_graph = torch.fx.Graph()
    parent_x = parent_graph.placeholder("x")
    parent_out = parent_graph.call_module("child", (parent_x,))
    parent_graph.output(parent_out)
    parent = torch.fx.GraphModule({"child": child}, parent_graph)

    compiled_modules = []

    def compiler_fn(gm, unused_args, module_name=None):
      del unused_args, module_name
      compiled_modules.append(gm)
      return gm

    fake_mode = torch._subclasses.fake_tensor.FakeTensorMode()
    submod_compiler = split_compiler._SubmodCompiler(
        parent, compiler_fn, fake_mode
    )
    submod_compiler.run(torch.ones((2, 2)))

    self.assertLen(compiled_modules, 1)
    compiled_child = compiled_modules[0]
    self.assertEqual(compiled_child.meta["compiler_annotation"], (1, 3))
    self.assertIsNot(compiled_child.meta, child.meta)

  # TODO: b/576283069 - Remove once minimum OSS PyTorch is >= 2.12.0.
  def test_register_output_namedtuple_globals_without_codegen_repr_fn(self):
    out_type = collections.namedtuple("LocalPair", ["sum", "diff"])
    graph = torch.fx.Graph()
    px = graph.placeholder("x")
    py_node = graph.placeholder("y")
    sum_node = graph.call_function(torch.ops.aten.add.Tensor, (px, py_node))
    diff_node = graph.call_function(torch.ops.aten.sub.Tensor, (px, py_node))
    graph.output(out_type(sum_node, diff_node))
    gm = torch.fx.GraphModule(torch.nn.Module(), graph)

    # Simulate PyTorch 2.11's CodeGen.generate_output, which formats output_args
    # via repr() without registering namedtuple classes through repr_fn.
    with unittest.mock.patch.object(
        gm.graph._codegen,
        "generate_output",
        side_effect=lambda output_args, *, descs=None: f"return {repr(output_args)}",
    ):
      split_compiler._register_output_namedtuple_globals(gm)
      gm.recompile()

    x = torch.tensor([3.0, 5.0])
    y = torch.tensor([1.0, 2.0])
    out = gm(x, y)
    self.assertIs(type(out), out_type)
    utils.assert_close(out.sum, x + y)
    utils.assert_close(out.diff, x - y)

  def _trace_dynamo(
      self, fn: Callable[..., Any], *args: Any
  ) -> torch.fx.GraphModule:
    """Returns the single pre-AOTAutograd FX graph that Dynamo traces for `fn`."""
    graphs = []

    def backend(
        gm: torch.fx.GraphModule, example_inputs: Any
    ) -> Callable[..., Any]:
      del example_inputs
      graphs.append(gm)
      return gm.forward

    torch.compile(fn, backend=backend)(*args)
    self.assertLen(graphs, 1)
    return graphs[0]

  def test_is_fully_spmd_safe_passthrough_and_tensor_indexing(self):
    """Verifies passthrough graphs return `False` and tensor indexing counts as an op."""
    self.assertFalse(
        split_compiler._is_fully_spmd_safe(torch.fx.symbolic_trace(lambda x: x))
    )

    @spmd_util.spmd_safe
    def safe_index(x):
      return x[0]

    gm = self._trace_dynamo(safe_index, torch.ones(2, 2))
    self.assertTrue(split_compiler._is_fully_spmd_safe(gm))

  def test_is_fully_spmd_safe_skips_subgraph_higher_order_op(self):
    """Verifies subgraph HOPs and tuple unpacks defer to the child subgraph.

    `checkpoint` emits an unannotated HOP plus tuple-unpacking `getitem`s in the
    outer graph; `_is_fully_spmd_safe` should skip those pass-through nodes and
    check the ops inside the child `GraphModule` instead.
    """

    @spmd_util.spmd_safe
    def safe_pair(x):
      return x * 2, x + 1

    @spmd_util.spmd_safe
    def safe_add(a, b):
      return a + b

    def safe_ckpt(x):
      a, b = checkpoint.checkpoint(safe_pair, x, use_reentrant=False)
      return safe_add(a, b)

    gm = self._trace_dynamo(safe_ckpt, torch.ones(2, 2, requires_grad=True))
    self.assertTrue(split_compiler._is_fully_spmd_safe(gm))

  # Dynamo resumes `torch.fx.traceback.annotate` after a graph break only on
  # PyTorch builds that have `_dynamo_annotate` (nightly 2.16.0a0 and later).
  @absltest.skipIf(
      not hasattr(torch.fx.traceback, "_dynamo_annotate"),
      "This PyTorch build cannot resume torch.fx.traceback.annotate after a"
      " graph break.",
  )
  def test_is_fully_spmd_safe_across_graph_break(self):
    """Verifies both subgraphs around a Dynamo graph break keep `spmd_safe` metadata."""

    @spmd_util.spmd_safe
    def fn(x):
      x = x * 2
      torch._dynamo.graph_break()  # pylint: disable=protected-access
      return x + 1

    graphs = []

    def backend(gm, example_inputs):
      del example_inputs
      graphs.append(gm)
      return gm.forward

    torch.compile(fn, backend=backend)(torch.ones(2, 2))
    self.assertLen(graphs, 2)
    for gm in graphs:
      self.assertTrue(split_compiler._is_fully_spmd_safe(gm))

  def test_clone_graph_module_clones_child_graph_modules(self):
    def fn(pred, x):
      return torch.cond(
          pred,
          lambda t: t + torch.tensor([1.0]),
          lambda t: t - torch.tensor([1.0]),
          (x,),
      )

    gm = proxy_tensor.make_fx(fn)(torch.tensor(True), torch.tensor([2.0]))
    gm.meta["tag"] = "parent"
    gm.true_graph_0.meta["tag"] = "child"

    child_buffers = dict(gm.true_graph_0.named_buffers())
    self.assertLen(child_buffers, 1)
    const_name, child_const = next(iter(child_buffers.items()))

    cloned = split_compiler._clone_graph_module(gm)

    self.assertIsNot(cloned, gm)
    self.assertIsNot(cloned.true_graph_0, gm.true_graph_0)
    self.assertIsNot(cloned.false_graph_0, gm.false_graph_0)
    self.assertIsNot(cloned.true_graph_0.graph, gm.true_graph_0.graph)
    self.assertIs(getattr(cloned.true_graph_0, const_name), child_const)
    self.assertEqual(cloned.meta, gm.meta)
    self.assertIsNot(cloned.meta, gm.meta)
    self.assertEqual(cloned.true_graph_0.meta, gm.true_graph_0.meta)
    self.assertIsNot(cloned.true_graph_0.meta, gm.true_graph_0.meta)

    setattr(cloned.true_graph_0, const_name, torch.tensor([2.0]))
    self.assertIs(getattr(gm.true_graph_0, const_name), child_const)

  def test_recompile_fn_rejects_unexpected_unpickled_payload(self):
    bad_payload = pickle.dumps("not_a_snapshot")
    recompile_fn = split_compiler._RecompileFn(
        split_compiler.SplitCompiler(compiler.StaticCompiler()), bad_payload
    )
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Compiler unit test.
        pickle.UnpicklingError, r"Expected _SnapshotState, got str\."
    ):
      recompile_fn()

  def test_assign_devices_collects_subgraph_op_tags_recursively(self):
    fake_mode = torch._subclasses.fake_tensor.FakeTensorMode()
    with fake_mode:
      tpu_step = torch.empty((), dtype=torch.int32, device="tpu")
      tpu_acc = torch.empty((4,), dtype=torch.float32, device="tpu")
      tpu_pred = torch.empty((), dtype=torch.bool, device="tpu")
      cpu_acc = torch.empty((4,), dtype=torch.float32, device="cpu")

    def make_cond_gm():
      cg = torch.fx.Graph()
      cs = cg.placeholder("s")
      ca = cg.placeholder("a")
      del ca
      p = cg.call_function(torch.ops.aten.lt.Scalar, (cs, 2))
      p.meta["val"] = tpu_pred
      cg.output(p)
      return torch.fx.GraphModule(torch.nn.Module(), cg)

    def make_rng_body_gm():
      bg = torch.fx.Graph()
      bs = bg.placeholder("s")
      ba = bg.placeholder("a")
      ns = bg.call_function(torch.ops.aten.add.Scalar, (bs, 1))
      ns.meta["val"] = tpu_step
      rnd = bg.call_function(
          torch.ops.aten.rand.default, ((4,),), {"device": tpu_acc.device}
      )
      rnd.meta["val"] = tpu_acc
      na = bg.call_function(torch.ops.aten.add.Tensor, (ba, rnd))
      na.meta["val"] = tpu_acc
      bg.output((ns, na))
      return torch.fx.GraphModule(torch.nn.Module(), bg)

    def make_const_body_gm():
      bg = torch.fx.Graph()
      bs = bg.placeholder("s")
      ba = bg.placeholder("a")
      ns = bg.call_function(torch.ops.aten.add.Scalar, (bs, 1))
      ns.meta["val"] = tpu_step
      na = bg.call_function(torch.ops.aten.add.Scalar, (ba, 1.0))
      na.meta["val"] = tpu_acc
      bg.output((ns, na))
      return torch.fx.GraphModule(torch.nn.Module(), bg)

    # Direct RNG while_loop with all-constant get_attr inputs flowing to CPU
    # must stay on TPU rather than being treated as an unconstrained constant.
    root_mod = torch.nn.Module()
    root_mod.register_buffer("c_step", torch.zeros((), dtype=torch.int32))
    root_mod.register_buffer("c_acc", torch.zeros((4,), dtype=torch.float32))
    root_mod.add_module("cond_rng", make_cond_gm())
    root_mod.add_module("body_rng", make_rng_body_gm())
    root_mod.add_module("cond_const", make_cond_gm())
    root_mod.add_module("body_const", make_const_body_gm())

    inner_cond = make_cond_gm()
    inner_body = make_rng_body_gm()
    nested_body_mod = torch.nn.Module()
    nested_body_mod.add_module("inner_cond", inner_cond)
    nested_body_mod.add_module("inner_body", inner_body)
    nbg = torch.fx.Graph()
    nbs = nbg.placeholder("s")
    nba = nbg.placeholder("a")
    ic = nbg.get_attr("inner_cond")
    ib = nbg.get_attr("inner_body")
    inner_loop = nbg.call_function(
        torch.ops.higher_order.while_loop, (ic, ib, (nbs, nba), ())
    )
    inner_loop.meta["val"] = (tpu_step, tpu_acc)
    inner_s = nbg.call_function(operator.getitem, (inner_loop, 0))
    inner_s.meta["val"] = tpu_step
    inner_a = nbg.call_function(operator.getitem, (inner_loop, 1))
    inner_a.meta["val"] = tpu_acc
    nbg.output((inner_s, inner_a))
    root_mod.add_module("nested_cond", make_cond_gm())
    root_mod.add_module(
        "nested_body", torch.fx.GraphModule(nested_body_mod, nbg)
    )

    g = torch.fx.Graph()
    c_step = g.get_attr("c_step")
    c_step.meta["val"] = tpu_step
    c_acc = g.get_attr("c_acc")
    c_acc.meta["val"] = tpu_acc

    rng_loop = g.call_function(
        torch.ops.higher_order.while_loop,
        (g.get_attr("cond_rng"), g.get_attr("body_rng"), (c_step, c_acc), ()),
    )
    rng_loop.meta["val"] = (tpu_step, tpu_acc)
    rng_item = g.call_function(operator.getitem, (rng_loop, 1))
    rng_item.meta["val"] = tpu_acc
    rng_cpu = g.call_function(
        torch.ops.aten._to_copy.default,
        (rng_item,),
        {"device": torch.device("cpu")},
    )
    rng_cpu.meta["val"] = cpu_acc

    nested_loop = g.call_function(
        torch.ops.higher_order.while_loop,
        (
            g.get_attr("nested_cond"),
            g.get_attr("nested_body"),
            (c_step, c_acc),
            (),
        ),
    )
    nested_loop.meta["val"] = (tpu_step, tpu_acc)
    nested_item = g.call_function(operator.getitem, (nested_loop, 1))
    nested_item.meta["val"] = tpu_acc
    nested_cpu = g.call_function(
        torch.ops.aten._to_copy.default,
        (nested_item,),
        {"device": torch.device("cpu")},
    )
    nested_cpu.meta["val"] = cpu_acc

    const_loop = g.call_function(
        torch.ops.higher_order.while_loop,
        (
            g.get_attr("cond_const"),
            g.get_attr("body_const"),
            (c_step, c_acc),
            (),
        ),
    )
    const_loop.meta["val"] = (tpu_step, tpu_acc)
    const_item = g.call_function(operator.getitem, (const_loop, 1))
    const_item.meta["val"] = tpu_acc
    const_cpu = g.call_function(
        torch.ops.aten._to_copy.default,
        (const_item,),
        {"device": torch.device("cpu")},
    )
    const_cpu.meta["val"] = cpu_acc

    const_tpu_loop = g.call_function(
        torch.ops.higher_order.while_loop,
        (
            g.get_attr("cond_const"),
            g.get_attr("body_const"),
            (c_step, c_acc),
            (),
        ),
    )
    const_tpu_loop.meta["val"] = (tpu_step, tpu_acc)
    g.output((rng_cpu, nested_cpu, const_cpu, const_tpu_loop))

    gm = torch.fx.GraphModule(root_mod, g)
    devices = split_compiler._assign_devices(gm.graph)

    self.assertEqual(devices[rng_loop], split_compiler._Device.TPU)
    self.assertEqual(devices[rng_item], split_compiler._Device.TPU)
    self.assertEqual(devices[rng_cpu], split_compiler._Device.CPU)
    self.assertEqual(devices[nested_loop], split_compiler._Device.TPU)
    self.assertEqual(devices[nested_item], split_compiler._Device.TPU)
    self.assertEqual(devices[nested_cpu], split_compiler._Device.CPU)
    self.assertEqual(devices[const_loop], split_compiler._Device.CPU)
    self.assertIsNone(devices[const_tpu_loop])

    op_info_cache: dict[
        torch.fx.GraphModule, split_compiler._SubgraphOpInfo
    ] = {}
    self.assertIn(
        torch.Tag.nondeterministic_seeded,
        split_compiler._node_op_tags(gm, rng_loop, op_info_cache),
    )
    self.assertIn(
        torch.Tag.nondeterministic_seeded,
        split_compiler._node_op_tags(gm, nested_loop, op_info_cache),
    )
    self.assertNotIn(
        torch.Tag.nondeterministic_seeded,
        split_compiler._node_op_tags(gm, const_loop, op_info_cache),
    )
    self.assertEqual(
        split_compiler._node_rng_devices(
            gm, rng_loop, devices[rng_loop], op_info_cache
        ),
        (split_compiler._Device.TPU,),
    )
    self.assertEqual(
        split_compiler._node_rng_devices(
            gm, nested_loop, devices[nested_loop], op_info_cache
        ),
        (split_compiler._Device.TPU,),
    )
    self.assertEqual(
        split_compiler._node_rng_devices(
            gm, const_loop, devices[const_loop], op_info_cache
        ),
        (),
    )

  def test_assign_devices_routes_tensorless_rng_hop_to_cpu_without_duplication(
      self,
  ):
    fake_mode = fake_tensor_mod.FakeTensorMode(
        shape_env=symbolic_shapes.ShapeEnv()
    )
    sym_n = fake_mode.shape_env.create_unbacked_symint()
    with fake_mode:
      cpu_r = torch.empty((2,), dtype=torch.float32, device="cpu")
      tpu_x = torch.empty((2,), dtype=torch.float32, device="tpu")

    # Tensorless RNG loop: int carry in, SymInt out, CPU rand inside body.
    cg = torch.fx.Graph()
    cs = cg.placeholder("s")
    cp = cg.call_function(operator.lt, (cs, 2))
    cp.meta["val"] = True
    cg.output(cp)
    cond_gm = torch.fx.GraphModule(torch.nn.Module(), cg)

    bg = torch.fx.Graph()
    bs = bg.placeholder("s")
    b_rnd = bg.call_function(
        torch.ops.aten.rand.default, ((2,),), {"device": cpu_r.device}
    )
    b_rnd.meta["val"] = cpu_r
    b_next = bg.call_function(operator.add, (bs, 1))
    b_next.meta["val"] = sym_n
    bg.output((b_next,))
    body_gm = torch.fx.GraphModule(torch.nn.Module(), bg)

    root_mod = torch.nn.Module()
    root_mod.add_module("cond_fn", cond_gm)
    root_mod.add_module("body_fn", body_gm)

    g = torch.fx.Graph()
    px = g.placeholder("x")
    px.meta["val"] = tpu_x
    r1 = g.call_function(
        torch.ops.aten.rand.default, ((2,),), {"device": cpu_r.device}
    )
    r1.meta["val"] = cpu_r
    loop = g.call_function(
        torch.ops.higher_order.while_loop,
        (g.get_attr("cond_fn"), g.get_attr("body_fn"), (0,), ()),
    )
    loop.meta["val"] = (sym_n,)
    n_val = g.call_function(operator.getitem, (loop, 0))
    n_val.meta["val"] = sym_n
    r2 = g.call_function(
        torch.ops.aten.rand.default, ((2,),), {"device": cpu_r.device}
    )
    r2.meta["val"] = cpu_r
    # Two downstream TPU users that would duplicate a `None`-assigned HOP.
    tpu_mid = g.call_function(torch.ops.aten.add.Scalar, (px, n_val))
    tpu_mid.meta["val"] = tpu_x
    tpu_other = g.call_function(torch.ops.aten.mul.Scalar, (tpu_mid, n_val))
    tpu_other.meta["val"] = tpu_x
    g.output((r1, r2, tpu_other))

    gm = torch.fx.GraphModule(root_mod, g)
    devices = split_compiler._assign_devices(gm.graph)
    self.assertEqual(devices[loop], split_compiler._Device.CPU)

    class _PassthroughCompiler(compiler.Compiler):

      def __call__(self, submod, example_inputs, **kwargs):
        del example_inputs, kwargs
        return submod

    exe = split_compiler.SplitCompiler(_PassthroughCompiler())._compile_graph(
        gm, (tpu_x,), materialize_collectives=False
    )
    call_order = [
        str(n.target)
        for n in exe._split_gm.graph.nodes  # pylint: disable=protected-access
        if n.op == "call_module"
    ]
    events_in_order = []
    loop_submod_count = 0
    for name in call_order:
      submod = exe._split_gm.get_submodule(name)  # pylint: disable=protected-access
      is_tpu_wrapper = isinstance(submod, split_compiler._WrapperModule)  # pylint: disable=protected-access
      if is_tpu_wrapper:
        submod = submod.submod
      has_loop = False
      for node in submod.graph.nodes:
        if node.target is torch.ops.higher_order.while_loop:
          self.assertFalse(is_tpu_wrapper)
          events_in_order.append("while_loop")
          has_loop = True
        elif node.target is torch.ops.aten.rand.default:
          events_in_order.append("rand")
      if has_loop:
        loop_submod_count += 1
    self.assertEqual(loop_submod_count, 1)
    self.assertEqual(events_in_order, ["rand", "while_loop", "rand"])

  def test_pickle_split_executable_with_hop_and_namedtuple_output(self):
    def fn(pred, x):
      cond_out = torch.cond(
          pred,
          lambda t: t + 1.0,
          lambda t: t - 1.0,
          (x,),
      )
      return cond_out, x

    pred_cpu = torch.tensor(True, dtype=torch.bool, device="cpu")
    x_cpu = torch.tensor([1.0, 2.0], dtype=torch.float32, device="cpu")

    class _PassthroughCompiler(compiler.Compiler):

      def __call__(self, submod, example_inputs, **kwargs):
        del example_inputs, kwargs
        return submod

    with fake_tensor_mod.FakeTensorMode() as fake_mode:
      fake_pred = fake_mode.from_tensor(pred_cpu, static_shapes=True)
      fake_x = fake_mode.from_tensor(x_cpu, static_shapes=True)
      traced = proxy_tensor.make_fx(fn, tracing_mode="fake")(fake_pred, fake_x)
      out_node = traced.graph.output_node()
      out_node.args = (_PicklablePairOutput(*out_node.args[0]),)
      traced.recompile()
      exe = split_compiler.SplitCompiler(_PassthroughCompiler())._compile_graph(  # pylint: disable=protected-access
          traced, (fake_pred, fake_x), materialize_collectives=False
      )

    add_globals = exe._split_gm.graph._codegen.additional_globals  # pylint: disable=protected-access
    self.assertIsInstance(
        add_globals,
        split_compiler._NamedtupleAdditionalGlobals,  # pylint: disable=protected-access
    )
    pickle.loads(pickle.dumps(add_globals))
    reloaded = pickle.loads(pickle.dumps(exe))
    for pred_val in (True, False):
      with self.subTest(pred_val=pred_val):
        pred = torch.tensor(pred_val, dtype=torch.bool, device="cpu")
        exp_sum, exp_diff = fn(pred, x_cpu)
        got = reloaded(pred, x_cpu)
        self.assertIs(type(got), _PicklablePairOutput)
        utils.assert_close(got.sum, exp_sum)
        utils.assert_close(got.diff, exp_diff)


if __name__ == "__main__":
  absltest.main()
