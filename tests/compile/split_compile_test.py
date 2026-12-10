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
import types
from typing import Any, NamedTuple
import unittest.mock
from absl import logging
from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch._functorch._aot_autograd import descriptors as _aot_descriptors
from torch._subclasses import fake_tensor as fake_tensor_mod
from torch.fx.experimental import proxy_tensor
from torch.fx.experimental import symbolic_shapes
from torch.fx.passes import fake_tensor_prop
from torch.utils import checkpoint
from torch_tpu._internal.compile import compiler
from torch_tpu._internal.compile import debug as tpu_debug
from torch_tpu._internal.compile import split_compiler
from torch_tpu._internal.compile import tpu_torch_compile
from torch_tpu._internal.distributed import collective_ops
from torch_tpu._internal.distributed import handshake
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

  def test_eager_tpu_index_select_with_integer_cpu_constants(self):
    # Integer CPU constants and inputs consumed by non-while_loop ops (like
    # index_select on unbacked EAGER_TPU tensors) must run on TPU without
    # triggering CPU-vs-TPU device mismatch errors.
    class _CondMod(torch.nn.Module):

      def forward(self, s, a, lim_inner):
        del a
        return s < lim_inner

    class _BodyMod(torch.nn.Module):

      def forward(self, s, a, lim_inner):
        del lim_inner
        return s + 1, a + 1.0

    const_idx = torch.tensor([0, 2], dtype=torch.int64, device="cpu")
    shared_idx = torch.tensor([2, 0], dtype=torch.int64, device="cpu")

    root = torch.nn.Module()
    root.add_module("cond_fn", torch.fx.symbolic_trace(_CondMod()))
    root.add_module("body_fn", torch.fx.symbolic_trace(_BodyMod()))
    root.register_buffer("const_idx", const_idx.clone())
    root.register_buffer("shared_idx", shared_idx.clone())

    graph = torch.fx.Graph()
    p_step = graph.placeholder("step0")
    p_x = graph.placeholder("x0")
    p_lim = graph.placeholder("lim")
    p_input_idx = graph.placeholder("input_idx")
    g_cond = graph.get_attr("cond_fn")
    g_body = graph.get_attr("body_fn")
    g_const = graph.get_attr("const_idx")
    g_shared = graph.get_attr("shared_idx")
    loop_out = graph.call_function(
        torch.ops.higher_order.while_loop_stack_output,
        (g_cond, g_body, (p_step, p_x), (p_lim,)),
    )
    stacked_node = graph.call_function(operator.getitem, (loop_out, 1))
    sel_const = graph.call_function(
        torch.ops.aten.index_select.default, (stacked_node, 0, g_const)
    )
    sel_shared = graph.call_function(
        torch.ops.aten.index_select.default, (stacked_node, 0, g_shared)
    )
    sel_input = graph.call_function(
        torch.ops.aten.index_select.default, (stacked_node, 0, p_input_idx)
    )
    cpu_shared = graph.call_function(torch.ops.aten.add.Tensor, (g_shared, 1))
    graph.output((sel_const, sel_shared, sel_input, cpu_shared))
    gm = torch.fx.GraphModule(root, graph)

    step_cpu = torch.tensor(0, dtype=torch.int32)
    x_cpu = torch.tensor([1.0, 2.0], dtype=torch.float32)
    lim_cpu = torch.tensor(3, dtype=torch.int32)
    idx_cpu = torch.tensor([1], dtype=torch.int64, device="cpu")
    step_tpu = step_cpu.to("tpu")
    x_tpu = x_cpu.to("tpu")
    lim_tpu = lim_cpu.to("tpu")

    with fake_tensor_mod.FakeTensorMode(
        shape_env=symbolic_shapes.ShapeEnv()
    ) as fake_mode:
      u0 = fake_mode.shape_env.create_unbacked_symint()
      fake_step = fake_mode.from_tensor(step_tpu, static_shapes=True)
      fake_x = fake_mode.from_tensor(x_tpu, static_shapes=True)
      fake_lim = fake_mode.from_tensor(lim_tpu, static_shapes=True)
      fake_idx = fake_mode.from_tensor(idx_cpu, static_shapes=True)
      fake_stacked = torch.empty((u0, 2), dtype=torch.float32, device="tpu")
      p_step.meta["val"] = fake_step
      p_x.meta["val"] = fake_x
      p_lim.meta["val"] = fake_lim
      p_input_idx.meta["val"] = fake_idx
      g_const.meta["val"] = fake_mode.from_tensor(const_idx, static_shapes=True)
      g_shared.meta["val"] = fake_mode.from_tensor(
          shared_idx, static_shapes=True
      )
      loop_out.meta["val"] = (fake_step, fake_stacked)
      stacked_node.meta["val"] = fake_stacked
      sel_const.meta["val"] = torch.empty(
          (2, 2), dtype=torch.float32, device="tpu"
      )
      sel_shared.meta["val"] = torch.empty(
          (2, 2), dtype=torch.float32, device="tpu"
      )
      sel_input.meta["val"] = torch.empty(
          (1, 2), dtype=torch.float32, device="tpu"
      )
      cpu_shared.meta["val"] = torch.empty(
          (2,), dtype=torch.int64, device="cpu"
      )

      devices = split_compiler._assign_devices(gm.graph)
      self.assertIsNone(devices[g_const])
      self.assertEqual(devices[g_shared], split_compiler._Device.CPU)
      self.assertEqual(devices[sel_const], split_compiler._Device.EAGER_TPU)
      self.assertEqual(devices[sel_shared], split_compiler._Device.EAGER_TPU)
      self.assertEqual(devices[sel_input], split_compiler._Device.EAGER_TPU)

      executable = split_compiler.SplitCompiler(compiler.StaticCompiler())(
          gm, (fake_step, fake_x, fake_lim, fake_idx)
      )

    _, ref_stacked = torch.ops.higher_order.while_loop_stack_output(
        _CondMod(), _BodyMod(), (step_cpu, x_cpu), (lim_cpu,)
    )
    out_const, out_shared, out_input, out_cpu = executable(
        step_tpu, x_tpu, lim_tpu, idx_cpu
    )
    utils.assert_close(
        out_const.cpu(), torch.index_select(ref_stacked, 0, const_idx)
    )
    utils.assert_close(
        out_shared.cpu(), torch.index_select(ref_stacked, 0, shared_idx)
    )
    utils.assert_close(
        out_input.cpu(), torch.index_select(ref_stacked, 0, idx_cpu)
    )
    utils.assert_close(out_cpu, shared_idx + 1)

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
    # Verify `has_tpu_subgraph_rng` alone makes `updates_default_generator_state()`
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

  def test_split_compiler_real_tensors_with_while_loop_stack_output(self):
    cond_graph = torch.fx.Graph()
    cs = cond_graph.placeholder("s")
    ca = cond_graph.placeholder("a")
    cl = cond_graph.placeholder("lim")
    del ca
    cond_graph.output(
        cond_graph.call_function(torch.ops.aten.lt.Tensor, (cs, cl))
    )
    cond_gm = torch.fx.GraphModule(torch.nn.Module(), cond_graph)

    body_graph = torch.fx.Graph()
    bs = body_graph.placeholder("s")
    ba = body_graph.placeholder("a")
    bl = body_graph.placeholder("lim")
    del bl
    body_graph.output((
        body_graph.call_function(torch.ops.aten.add.Scalar, (bs, 1)),
        body_graph.call_function(torch.ops.aten.add.Scalar, (ba, 1.0)),
    ))
    body_gm = torch.fx.GraphModule(torch.nn.Module(), body_graph)

    root_graph = torch.fx.Graph()
    rs = root_graph.placeholder("s0")
    rx = root_graph.placeholder("x0")
    rl = root_graph.placeholder("lim")
    x_pre = root_graph.call_function(torch.ops.aten.mul.Scalar, (rx, 2.0))
    cg = root_graph.get_attr("cond")
    bg = root_graph.get_attr("body")
    loop = root_graph.call_function(
        torch.ops.higher_order.while_loop_stack_output,
        (cg, bg, (rs, x_pre), (rl,)),
    )
    stacked = root_graph.call_function(operator.getitem, (loop, 1))
    total = root_graph.call_function(torch.ops.aten.sum.default, (stacked,))
    root_graph.output(total)

    root_mod = torch.nn.Module()
    root_mod.add_module("cond", cond_gm)
    root_mod.add_module("body", body_gm)
    root_gm = torch.fx.GraphModule(root_mod, root_graph)

    step_cpu = torch.tensor(0, dtype=torch.int32)
    x_cpu = torch.tensor([1.0, 2.0], dtype=torch.float32)
    lim_cpu = torch.tensor(3, dtype=torch.int32)
    expected = root_gm(step_cpu, x_cpu, lim_cpu)

    executable = split_compiler.SplitCompiler(compiler.StaticCompiler())(
        root_gm, [step_cpu.to("tpu"), x_cpu.to("tpu"), lim_cpu.to("tpu")]
    )
    self.assertNotEmpty(executable.compiled_executables)
    out = executable(step_cpu.to("tpu"), x_cpu.to("tpu"), lim_cpu.to("tpu"))
    utils.assert_close(out.cpu(), expected)

  def test_dispatch_stage_handshake_eager_tpu_unique_identifier(self):
    def eager_only_fn(s0, x0):
      return torch.ops.higher_order.while_loop_stack_output(
          lambda s, a: s < 2,
          lambda s, a: (s + 1, a + 1.0),
          (s0, x0),
          (),
      )

    def mixed_fn(offset: float):
      def fn(s0, x0):
        x_pre = x0 * 2.0
        _, stacked = torch.ops.higher_order.while_loop_stack_output(
            lambda s, a: s < 2,
            lambda s, a: (s + 1, a + offset),
            (s0, x_pre),
            (),
        )
        return stacked[0].sum()

      return fn

    step0 = torch.tensor(0, dtype=torch.int32, device="tpu")
    x0 = torch.ones((2, 3), dtype=torch.float32, device="tpu")

    seen_ids: list[str] = []
    with (
        unittest.mock.patch.object(
            tpu_torch_compile,
            "get_handshake_stage_env_var_once",
            autospec=True,
            return_value=tpu_torch_compile.HandshakeStage.DISPATCH_STAGE,
        ),
        unittest.mock.patch.object(
            handshake, "should_handshake", autospec=True, return_value=True
        ),
        unittest.mock.patch.object(
            split_compiler,
            "_submit_handshake",
            autospec=True,
            side_effect=lambda uid, *_args: seen_ids.append(uid) or True,
        ),
    ):
      debugs_eager: list[tpu_debug.TpuCompileDebug] = []
      compiled_eager = torch.compile(
          eager_only_fn,
          backend="tpu",
          fullgraph=True,
          dynamic=False,
          options={
              "serializable": False,
              "debug_callback": debugs_eager.append,
          },
      )
      out_s, out_stacked = compiled_eager(step0, x0)
      utils.assert_close(out_s.cpu(), torch.tensor([1, 2], dtype=torch.int32))
      self.assertEqual(out_stacked.shape, (2, 2, 3))
      self.assertLen(debugs_eager, 1)
      (eager_exe,) = debugs_eager[0].compiled_executables
      self.assertEmpty(eager_exe.compiled_executables)
      eager_uid = eager_exe.executable_unique_identifier()
      self.assertStartsWith(eager_uid, "eager_tpu:")
      self.assertEqual(seen_ids, [eager_uid])

      debugs_a: list[tpu_debug.TpuCompileDebug] = []
      compiled_a = torch.compile(
          mixed_fn(1.0),
          backend="tpu",
          fullgraph=True,
          dynamic=False,
          options={"serializable": False, "debug_callback": debugs_a.append},
      )
      out_a = compiled_a(step0, x0)
      utils.assert_close(out_a.cpu(), torch.tensor(18.0))

      debugs_b: list[tpu_debug.TpuCompileDebug] = []
      compiled_b = torch.compile(
          mixed_fn(3.0),
          backend="tpu",
          fullgraph=True,
          dynamic=False,
          options={"serializable": False, "debug_callback": debugs_b.append},
      )
      out_b = compiled_b(step0, x0)
      utils.assert_close(out_b.cpu(), torch.tensor(30.0))

      (exe_a,) = debugs_a[0].compiled_executables
      (exe_b,) = debugs_b[0].compiled_executables
      self.assertNotEmpty(exe_a.compiled_executables)
      self.assertNotEmpty(exe_b.compiled_executables)
      uid_a = exe_a.executable_unique_identifier()
      uid_b = exe_b.executable_unique_identifier()
      self.assertNotEqual(uid_a, uid_b)
      self.assertIn("eager_tpu:", uid_a)
      self.assertIn("eager_tpu:", uid_b)
      # `mixed_fn` compiles a prefix before and suffix after the EAGER_TPU op,
      # so the eager UID must sit between the two compiled submodule UIDs.
      pre_uid, post_uid = (
          exe.executable_unique_identifier()
          for exe in exe_a.compiled_executables
      )
      self.assertLess(uid_a.index(pre_uid), uid_a.index("eager_tpu:"))
      self.assertLess(uid_a.index("eager_tpu:"), uid_a.index(post_uid))

      restored_a = pickle.loads(pickle.dumps(exe_a))
      self.assertEqual(restored_a.executable_unique_identifier(), uid_a)

  def test_dispatch_stage_recompile_eager_tpu_shared_constants(self):
    step0 = torch.tensor(0, dtype=torch.int32, device="tpu")
    x0 = torch.tensor([1.0, 2.0], dtype=torch.float32, device="tpu")
    lim = torch.tensor(3, dtype=torch.int32, device="tpu")

    # (a) Dynamo lifts `torch.tensor(..., device="tpu")` into `get_attr` +
    # `lift_fresh_copy`; sharing it between CPU and EAGER_TPU passes a
    # CPU-moved tensor into EAGER_TPU on DISPATCH_STAGE recompile.
    def dynamo_shared_fn(s0, a0, m):
      c = torch.tensor([1.0, 2.0], dtype=torch.float32, device=a0.device)
      _, stacked = torch.ops.higher_order.while_loop_stack_output(
          lambda s, a, lim_inner, bias: s < lim_inner,
          lambda s, a, lim_inner, bias: (s + 1, a + bias),
          (s0, a0),
          (m, c),
      )
      return c.cpu(), stacked + c

    exp_c_cpu, exp_stacked = dynamo_shared_fn(step0.cpu(), x0.cpu(), lim.cpu())
    handshake_return = [True]
    debugs: list[tpu_debug.TpuCompileDebug] = []
    recorded_exe_args: list[tuple[Any, ...]] = []
    orig_split_call = split_compiler._SplitCompiledExecutable.__call__

    def spy_split_call(exe_self, *call_args, **call_kwargs):
      recorded_exe_args.append(call_args)
      return orig_split_call(exe_self, *call_args, **call_kwargs)

    with (
        unittest.mock.patch.object(
            tpu_torch_compile,
            "get_handshake_stage_env_var_once",
            autospec=True,
            return_value=tpu_torch_compile.HandshakeStage.DISPATCH_STAGE,
        ),
        unittest.mock.patch.object(
            handshake, "should_handshake", autospec=True, return_value=True
        ),
        unittest.mock.patch.object(
            split_compiler,
            "_submit_handshake",
            autospec=True,
            side_effect=lambda *_args: handshake_return[0],
        ),
        unittest.mock.patch.object(
            split_compiler._SplitCompiledExecutable,
            "__call__",
            autospec=True,
            side_effect=spy_split_call,
        ),
    ):
      compiled_fn = torch.compile(
          dynamo_shared_fn,
          backend="tpu",
          fullgraph=True,
          dynamic=False,
          options={
              "serializable": False,
              "debug_callback": debugs.append,
          },
      )
      out_c_cpu, out_stacked = compiled_fn(step0, x0, lim)
      utils.assert_close(out_c_cpu, exp_c_cpu)
      utils.assert_close(out_stacked.cpu(), exp_stacked)

      (orig_exe,) = debugs[0].compiled_executables
      self.assertIn("eager_tpu:", orig_exe.executable_unique_identifier())
      pickled_bytes = pickle.dumps(orig_exe)

      handshake_return[0] = False
      recompiled_c_cpu, recompiled_stacked = compiled_fn(step0, x0, lim)
      utils.assert_close(recompiled_c_cpu, exp_c_cpu)
      utils.assert_close(recompiled_stacked.cpu(), exp_stacked)
      self.assertIn("eager_tpu:", orig_exe.executable_unique_identifier())

      restored_exe = pickle.loads(pickled_bytes)
      pickled_c_cpu, pickled_stacked = restored_exe(*recorded_exe_args[0])
      utils.assert_close(pickled_c_cpu, exp_c_cpu)
      utils.assert_close(pickled_stacked.cpu(), exp_stacked)
      self.assertIn("eager_tpu:", restored_exe.executable_unique_identifier())

      # (b) Direct `get_attr` shared between a CPU copy and an EAGER_TPU
      # addition without `lift_fresh_copy`.
      bias_tpu = torch.tensor([1.0, 2.0], dtype=torch.float32, device="tpu")
      torch.accelerator.synchronize()

      def make_direct_cond():
        cg = torch.fx.Graph()
        cs, ca, cm, cb = (
            cg.placeholder("s"),
            cg.placeholder("a"),
            cg.placeholder("m"),
            cg.placeholder("b"),
        )
        del ca, cb
        cg.output(cg.call_function(torch.ops.aten.lt.Tensor, (cs, cm)))
        return torch.fx.GraphModule(torch.nn.Module(), cg)

      def make_direct_body():
        bg = torch.fx.Graph()
        bs, ba, bm, bb = (
            bg.placeholder("s"),
            bg.placeholder("a"),
            bg.placeholder("m"),
            bg.placeholder("b"),
        )
        del bm
        bg.output((
            bg.call_function(torch.ops.aten.add.Scalar, (bs, 1)),
            bg.call_function(torch.ops.aten.add.Tensor, (ba, bb)),
        ))
        return torch.fx.GraphModule(torch.nn.Module(), bg)

      root_mod = torch.nn.Module()
      root_mod.register_buffer("bias_const", bias_tpu)
      root_mod.add_module("cond_fn", make_direct_cond())
      root_mod.add_module("body_fn", make_direct_body())
      dg = torch.fx.Graph()
      ds0 = dg.placeholder("s0")
      dx0 = dg.placeholder("x0")
      dm = dg.placeholder("m")
      dbias = dg.get_attr("bias_const")
      dloop = dg.call_function(
          torch.ops.higher_order.while_loop_stack_output,
          (
              dg.get_attr("cond_fn"),
              dg.get_attr("body_fn"),
              (ds0, dx0),
              (dm, dbias),
          ),
      )
      dstacked = dg.call_function(operator.getitem, (dloop, 1))
      d_cpu = dg.call_function(
          torch.ops.aten._to_copy.default,
          (dbias,),
          {"device": torch.device("cpu")},
      )
      d_out = dg.call_function(torch.ops.aten.add.Tensor, (dstacked, dbias))
      dg.output((d_cpu, d_out))
      direct_gm = torch.fx.GraphModule(root_mod, dg)

      with torch._subclasses.fake_tensor.FakeTensorMode(
          shape_env=symbolic_shapes.ShapeEnv()
      ) as fake_mode:
        fake_step0 = fake_mode.from_tensor(step0, static_shapes=True)
        fake_x0 = fake_mode.from_tensor(x0, static_shapes=True)
        fake_lim = fake_mode.from_tensor(lim, static_shapes=True)
        fake_bias = fake_mode.from_tensor(bias_tpu, static_shapes=True)
        direct_gm.register_buffer("bias_const", fake_bias)
        fake_tensor_prop.FakeTensorProp(direct_gm, mode=fake_mode).propagate(
            fake_step0, fake_x0, fake_lim
        )
        direct_gm.register_buffer("bias_const", bias_tpu)
        direct_devices = split_compiler._assign_devices(direct_gm.graph)
        self.assertEqual(direct_devices[dbias], split_compiler._Device.CPU)
        self.assertEqual(
            direct_devices[d_out], split_compiler._Device.EAGER_TPU
        )
        handshake_return[0] = True
        direct_exe = split_compiler.SplitCompiler(compiler.StaticCompiler())(
            direct_gm, (fake_step0, fake_x0, fake_lim)
        )
      pickled_direct = pickle.dumps(direct_exe)
      handshake_return[0] = False
      direct_c_cpu, direct_stacked = direct_exe(step0, x0, lim)
      utils.assert_close(direct_c_cpu, exp_c_cpu)
      utils.assert_close(direct_stacked.cpu(), exp_stacked)

      restored_direct = pickle.loads(pickled_direct)
      restored_c_cpu, restored_stacked = restored_direct(step0, x0, lim)
      utils.assert_close(restored_c_cpu, exp_c_cpu)
      utils.assert_close(restored_stacked.cpu(), exp_stacked)

  def test_dispatch_stage_recompile_zero_tensor_inputs_eager_tpu(self):
    def fn():
      s0 = torch.tensor(0, dtype=torch.int32, device="tpu")
      x0 = torch.tensor([1.0, 2.0], dtype=torch.float32, device="tpu")
      _, stacked = torch.ops.higher_order.while_loop_stack_output(
          lambda s, a: s < 3,
          lambda s, a: (s + 1, a + 1.0),
          (s0, x0),
          (),
      )
      return stacked[0] + stacked[-1] + 1.0

    # Expected: iter 0 = [2, 3], iter 2 = [4, 5], + 1 = [7, 9].
    exp_out = torch.tensor([7.0, 9.0], dtype=torch.float32)
    handshake_return = [True]
    debugs: list[tpu_debug.TpuCompileDebug] = []
    with (
        unittest.mock.patch.object(
            tpu_torch_compile,
            "get_handshake_stage_env_var_once",
            autospec=True,
            return_value=tpu_torch_compile.HandshakeStage.DISPATCH_STAGE,
        ),
        unittest.mock.patch.object(
            handshake, "should_handshake", autospec=True, return_value=True
        ),
        unittest.mock.patch.object(
            split_compiler,
            "_submit_handshake",
            autospec=True,
            side_effect=lambda *_args: handshake_return[0],
        ),
    ):
      compiled_fn = torch.compile(
          fn,
          backend="tpu",
          fullgraph=True,
          dynamic=False,
          options={
              "serializable": False,
              "debug_callback": debugs.append,
          },
      )
      out = compiled_fn()
      utils.assert_close(out.cpu(), exp_out)

      (orig_exe,) = debugs[0].compiled_executables
      self.assertNotEmpty(orig_exe.compiled_executables)
      pickled_bytes = pickle.dumps(orig_exe)

      orig_fake_mode_init = fake_tensor_mod.FakeTensorMode.__init__
      orig_matches_fake_mode = split_compiler._matches_fake_mode  # pylint: disable=protected-access
      match_results: list[bool] = []

      def spy_matches_fake_mode(val, fake_mode):
        matched = orig_matches_fake_mode(val, fake_mode)
        match_results.append(matched)
        return matched

      handshake_return[0] = False
      with (
          unittest.mock.patch.object(
              fake_tensor_mod.FakeTensorMode,
              "__init__",
              autospec=True,
              side_effect=orig_fake_mode_init,
          ) as fake_mode_init_spy,
          unittest.mock.patch.object(
              split_compiler,
              "_matches_fake_mode",
              autospec=True,
              side_effect=spy_matches_fake_mode,
          ),
      ):
        (recompiled_out,) = orig_exe()
        utils.assert_close(recompiled_out.cpu(), exp_out)
        self.assertEqual(fake_mode_init_spy.call_count, 0)
        self.assertNotEmpty(match_results)
        self.assertTrue(all(match_results))

        match_results.clear()
        restored_exe = pickle.loads(pickled_bytes)
        fake_mode_init_spy.reset_mock()
        (pickled_out,) = restored_exe()
        utils.assert_close(pickled_out.cpu(), exp_out)
        # `_RecompileFn.__call__` allocates 1 `FakeTensorMode` for unpickling,
        # and `_compile_graph` reuses it without allocating a fallback mode.
        self.assertEqual(fake_mode_init_spy.call_count, 1)
        self.assertNotEmpty(match_results)
        self.assertTrue(all(match_results))

  def test_updates_default_generator_state_tracks_eager_tpu_rng(self):
    step0 = torch.tensor(0, dtype=torch.int32, device="tpu")
    x0 = torch.ones((2, 3), dtype=torch.float32, device="tpu")

    def rng_fn(s0, a0):
      return torch.ops.higher_order.while_loop_stack_output(
          lambda s, a: s < 2,
          lambda s, a: (s + 1, a + torch.rand_like(a)),
          (s0, a0),
          (),
      )

    def det_fn(s0, a0):
      return torch.ops.higher_order.while_loop_stack_output(
          lambda s, a: s < 2,
          lambda s, a: (s + 1, a + 1.0),
          (s0, a0),
          (),
      )

    rng_debugs: list[tpu_debug.TpuCompileDebug] = []
    det_debugs: list[tpu_debug.TpuCompileDebug] = []
    torch.compile(
        rng_fn,
        backend="tpu",
        fullgraph=True,
        dynamic=False,
        options={"serializable": False, "debug_callback": rng_debugs.append},
    )(step0, x0)
    torch.compile(
        det_fn,
        backend="tpu",
        fullgraph=True,
        dynamic=False,
        options={"serializable": False, "debug_callback": det_debugs.append},
    )(step0, x0)

    (rng_exe,) = rng_debugs[0].compiled_executables
    (det_exe,) = det_debugs[0].compiled_executables
    self.assertEmpty(rng_exe.compiled_executables)
    self.assertTrue(rng_exe.updates_default_generator_state())
    orig_pickle_split_gm = split_compiler._pickle_split_gm  # pylint: disable=protected-access
    with unittest.mock.patch.object(
        split_compiler,
        "_pickle_split_gm",
        autospec=True,
        side_effect=orig_pickle_split_gm,
    ) as pickle_spy:
      pickled_rng_bytes = pickle.dumps(rng_exe)
    pickle_spy.assert_called_once_with(rng_exe._split_gm)  # pylint: disable=protected-access
    restored_rng_exe = pickle.loads(pickled_rng_bytes)
    self.assertTrue(restored_rng_exe.updates_default_generator_state())
    self.assertFalse(det_exe.updates_default_generator_state())

  @utils.skip_if_torch_lt(
      (2, 11),
      require_attr="_functorch._activation_offloading.offload_ops",
  )
  def test_split_compiler_executes_offloaded_unbacked_placeholder_reload(self):
    shape_env = symbolic_shapes.ShapeEnv()
    with torch._subclasses.fake_tensor.FakeTensorMode(
        shape_env=shape_env
    ) as fake_mode:
      u0 = shape_env.create_unbacked_symint()
      cpu_offloaded = torch.empty((u0, 4), dtype=torch.float32, device="cpu")
      cpu_head = torch.empty((1, 4), dtype=torch.float32, device="cpu")
      cpu_view = torch.empty((4,), dtype=torch.float32, device="cpu")
      tpu_head = torch.empty((4,), dtype=torch.float32, device="tpu")
      tpu_full = torch.empty((u0, 4), dtype=torch.float32, device="tpu")

    g = torch.fx.Graph()
    p_offloaded = g.placeholder("offloaded")
    p_offloaded.meta["val"] = cpu_offloaded
    head = g.call_function(torch.ops.aten.slice.Tensor, (p_offloaded, 0, 0, 1))
    head.meta["val"] = cpu_head
    head_view = g.call_function(torch.ops.aten.view.default, (head, [4]))
    head_view.meta["val"] = cpu_view
    waited_head = g.call_function(
        torch.ops.ao.wait_tensor.default, (head_view,)
    )
    waited_head.meta["val"] = cpu_view
    reloaded_head = g.call_function(
        torch.ops.ao.reload.default, (waited_head, torch.device("tpu"))
    )
    reloaded_head.meta["val"] = tpu_head
    head_suffix = g.call_function(
        torch.ops.aten.add.Scalar, (reloaded_head, 1.0)
    )
    head_suffix.meta["val"] = tpu_head

    reloaded_full = g.call_function(
        torch.ops.ao.reload.default, (p_offloaded, torch.device("tpu"))
    )
    reloaded_full.meta["val"] = tpu_full
    full_plus = g.call_function(torch.ops.aten.add.Scalar, (reloaded_full, 2.0))
    full_plus.meta["val"] = tpu_full
    g.output((head_suffix, full_plus))
    gm = torch.fx.GraphModule(torch.nn.Module(), g)
    del fake_mode

    src = torch.arange(12, dtype=torch.float32).reshape(3, 4).to("tpu")
    offloaded = torch.ops.ao.offload(src)
    exe = split_compiler.SplitCompiler(compiler.StaticCompiler())(
        gm, (offloaded,)
    )
    self.assertLen(exe.compiled_executables, 1)
    out_head, out_full = exe(offloaded)
    utils.assert_close(out_head.cpu(), src[0].cpu() + 1.0)
    utils.assert_close(out_full.cpu(), src.cpu() + 2.0)

  def test_eager_tpu_fp4_views_into_compiled_partition(self):
    def fn_views(s0, x_small, x_3d):
      def cond_small(s, a):
        del a
        return s < 3

      def body_small(s, a):
        return s + 1, a.clone()

      _, stacked_small = torch.ops.higher_order.while_loop_stack_output(
          cond_small, body_small, (s0, x_small), ()
      )
      torch._check(stacked_small.shape[0] >= 2)
      # Shape (1, 4) with non-canonical size-1 stride (8, 1) and offset 8.
      sliced = stacked_small[:, 0, :][1:2]
      # 0-element (0, 4) with non-canonical stride (8, 1) and offset 8.
      empty_sliced = stacked_small[:, 0, :][1:1]

      def cond_3d(s, a):
        del a
        return s < 3

      def body_3d(s, a):
        return s + 1, a.clone()

      _, stacked_3d = torch.ops.higher_order.while_loop_stack_output(
          cond_3d, body_3d, (s0, x_3d), ()
      )
      torch._check(stacked_3d.shape[0] >= 2)
      # Shape (3, 2, 4) with transposed strides (4, 12, 1) and offset 24.
      transposed = stacked_3d.transpose(1, 2)[1]

      return (
          sliced.view(torch.uint8) + 1,
          empty_sliced.view(torch.uint8) + 1,
          transposed.view(torch.uint8) + 1,
      )

    raw_small = torch.arange(8, dtype=torch.uint8).reshape(2, 4)
    raw_3d = torch.arange(24, dtype=torch.uint8).reshape(2, 3, 4)
    x_small = raw_small.view(torch.float4_e2m1fn_x2).to("tpu")
    x_3d = raw_3d.view(torch.float4_e2m1fn_x2).to("tpu")
    s0 = torch.tensor(0, dtype=torch.int32, device="tpu")

    exp_sliced, exp_empty, exp_transposed = fn_views(s0, x_small, x_3d)
    debugs: list[tpu_debug.TpuCompileDebug] = []
    compiled_fn = torch.compile(
        fn_views,
        backend="tpu",
        fullgraph=True,
        dynamic=False,
        options={"serializable": False, "debug_callback": debugs.append},
    )
    out_sliced, out_empty, out_transposed = compiled_fn(s0, x_small, x_3d)
    self.assertEqual(out_sliced.shape, (1, 4))
    self.assertEqual(out_empty.shape, (0, 4))
    self.assertEqual(out_transposed.shape, (3, 2, 4))
    self.assertTrue(torch.equal(out_sliced.cpu(), exp_sliced.cpu()))
    self.assertTrue(torch.equal(out_empty.cpu(), exp_empty.cpu()))
    self.assertTrue(torch.equal(out_transposed.cpu(), exp_transposed.cpu()))
    (split_exe,) = debugs[0].compiled_executables
    self.assertNotEmpty(split_exe.compiled_executables)

    # Zero-offset size-1 stride mismatch keeps using `force_strides` alias path.
    base_u8 = torch.arange(4, dtype=torch.uint8).reshape(1, 4)
    fp4_tpu = base_u8.view(torch.float4_e2m1fn_x2).to("tpu")
    wrapper = split_compiler._WrapperModule(  # pylint: disable=protected-access
        lambda t: (t,),
        unwrap_singleton_tuple=True,
        eager_tpu_arg_layouts=[(0, (16, 1), None)],
    )
    orig_force_strides = tpu_torch_compile.force_strides
    with unittest.mock.patch.object(
        tpu_torch_compile,
        "force_strides",
        autospec=True,
        side_effect=orig_force_strides,
    ) as force_spy:
      out_alias = wrapper(fp4_tpu)
    force_spy.assert_called_once()
    self.assertEqual(out_alias.shape, (1, 4))
    self.assertEqual(out_alias.stride(), (16, 1))
    self.assertEqual(out_alias.storage_offset(), 0)
    self.assertTrue(torch.equal(out_alias.view(torch.uint8).cpu(), base_u8))

  @parameterized.named_parameters(
      dict(
          testcase_name="nonzero_offset_slice",
          # Align start and length to 1024 so TPU host-offload async slices
          # start on a lane/tile chunk boundary when materialized.
          numel=2048,
          make_view=lambda tensor: tensor[1024:2048],
          expected_stride=(1,),
          expect_pinned=True,
      ),
      dict(
          testcase_name="expanded_view",
          numel=4,
          make_view=lambda tensor: tensor.view(1, 4).expand(4, 4),
          expected_stride=(4, 1),
          expect_pinned=True,
      ),
      dict(
          testcase_name="transposed_view",
          numel=6,
          make_view=lambda tensor: tensor.view(2, 3).transpose(0, 1),
          expected_stride=(2, 1),
          expect_pinned=True,
      ),
      dict(
          testcase_name="non_contiguous_target",
          numel=6,
          make_view=lambda tensor: tensor.view(2, 3),
          expected_stride=(1, 2),
          expect_pinned=True,
      ),
      dict(
          testcase_name="zero_element_channels_last",
          numel=24,
          make_view=lambda tensor: tensor.as_strided(
              (1, 2, 0, 4), (24, 1, 8, 2), 0
          ),
          expected_stride=(8, 1, 8, 2),
          expect_pinned=True,
      ),
      dict(
          testcase_name="zero_element_nonzero_offset_slice",
          numel=6,
          make_view=lambda tensor: tensor[2:2],
          expected_stride=(1,),
          expect_pinned=False,
      ),
  )
  @utils.skip_if_torch_lt(
      (2, 11),
      require_attr="_functorch._activation_offloading.offload_ops",
  )
  def test_wrapper_module_coercion_pinned_host_on_tpu(
      self,
      numel: int,
      make_view: Callable[[torch.Tensor], torch.Tensor],
      expected_stride: tuple[int, ...],
      expect_pinned: bool,
  ):
    src_cpu = torch.arange(numel, dtype=torch.float32)
    offloaded = torch.ops.ao.offload(src_cpu.to("tpu"))
    view = make_view(offloaded)
    wrapper = split_compiler._WrapperModule(  # pylint: disable=protected-access
        lambda tensor: (tensor,),
        unwrap_singleton_tuple=True,
        eager_tpu_arg_layouts=[(0, expected_stride, None)],
    )
    out = wrapper(view)
    self.assertEqual(out.stride(), expected_stride)
    self.assertEqual(out.storage_offset(), 0)
    self.assertEqual(tpu_torch_compile.is_pinned_host(out), expect_pinned)
    utils.assert_close(out.cpu(), make_view(src_cpu))

  def test_split_graph_dynamic_transposed_output_fwd_bwd(self):
    def fn(
        x: torch.Tensor, weight: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
      y = torch.exp(x).permute(2, 1, 0)
      # `mul` splits the graph so `y` crosses a partition boundary as a
      # materialized contiguous `(2, 2, s0)` output; `y.permute(2, 1, 0)` then
      # has stride `(1, s0, 2*s0)`, so `.view(s0, 4)` requires rewriting to
      # `aten.reshape.default` (and avoids a `4*s0` backward shape symbol).
      scaled = y * weight
      merged = y.permute(2, 1, 0).view(x.shape[0], 4)
      return scaled, merged

    compiled_fn = torch.compile(fn, backend="tpu")
    col_w_cpu = torch.tensor([1.0, 2.0, 3.0, 4.0])
    col_w_tpu = col_w_cpu.to("tpu")
    with self._assert_splits_on_mul():
      for rows in (5, 6):
        x_cpu = torch.linspace(-0.5, 0.5, rows * 4).reshape(rows, 2, 2)
        x_cpu.requires_grad_(True)
        w_cpu = torch.tensor(
            [[[0.5], [-1.0]], [[1.5], [2.0]]], requires_grad=True
        )
        exp_scaled, exp_merged = fn(x_cpu, w_cpu)
        (exp_scaled.sum() + (exp_merged * col_w_cpu).sum()).backward()

        x_tpu = x_cpu.detach().to("tpu").requires_grad_(True)
        w_tpu = w_cpu.detach().to("tpu").requires_grad_(True)
        torch._dynamo.mark_dynamic(x_tpu, 0, min=2, max=8)
        out_scaled, out_merged = compiled_fn(x_tpu, w_tpu)
        (out_scaled.sum() + (out_merged * col_w_tpu).sum()).backward()

        utils.assert_close(
            out_scaled.detach().cpu(), exp_scaled.detach(), rtol=1e-5, atol=1e-5
        )
        utils.assert_close(
            out_merged.detach().cpu(), exp_merged.detach(), rtol=1e-5, atol=1e-5
        )
        self.assertIsNotNone(x_tpu.grad)
        self.assertIsNotNone(w_tpu.grad)
        utils.assert_close(x_tpu.grad.cpu(), x_cpu.grad, rtol=1e-5, atol=1e-5)
        utils.assert_close(w_tpu.grad.cpu(), w_cpu.grad, rtol=1e-5, atol=1e-5)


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

  def test_assign_devices_partitions_while_loop_stack_output_and_unbacked(self):
    fake_mode = torch._subclasses.fake_tensor.FakeTensorMode(
        shape_env=torch.fx.experimental.symbolic_shapes.ShapeEnv()
    )
    with fake_mode:
      u0 = fake_mode.shape_env.create_unbacked_symint()
      tpu_x = torch.empty((3, 3), device="tpu")
      tpu_step = torch.empty((), dtype=torch.int32, device="tpu")
      tpu_stacked = torch.empty((u0, 3, 3), device="tpu")
      tpu_static = torch.empty((3, 3), device="tpu")
      cpu_x = torch.empty((3, 3), device="cpu")
      cpu_scalar = torch.empty((), dtype=torch.int64, device="cpu")
      cpu_float_scalar = torch.empty((), dtype=torch.float32, device="cpu")
      cpu_bool_scalar = torch.empty((), dtype=torch.bool, device="cpu")
      cpu_stacked = torch.empty((u0, 3, 3), device="cpu")

    graph = torch.fx.Graph()
    p_tpu = graph.placeholder("x")
    p_tpu.meta["val"] = tpu_x
    p_cpu = graph.placeholder("c")
    p_cpu.meta["val"] = cpu_x
    cond = graph.get_attr("cond")
    body = graph.get_attr("body")

    prefix = graph.call_function(torch.ops.aten.add.Tensor, (p_tpu, 1.0))
    prefix.meta["val"] = tpu_x
    tpu_loop = graph.call_function(
        torch.ops.higher_order.while_loop_stack_output,
        (cond, body, (prefix,), ()),
    )
    tpu_loop.meta["val"] = (tpu_stacked,)
    tpu_item = graph.call_function(operator.getitem, (tpu_loop, 0))
    tpu_item.meta["val"] = tpu_stacked
    tpu_sel = graph.call_function(torch.ops.aten.select.int, (tpu_item, 0, -1))
    tpu_sel.meta["val"] = tpu_static
    tpu_sym = graph.call_function(torch.ops.aten.sym_size.int, (tpu_item, 0))
    tpu_sym.meta["val"] = u0
    tpu_to_cpu = graph.call_function(
        torch.ops.aten._to_copy.default,
        (tpu_item,),
        {"device": torch.device("cpu")},
    )
    tpu_to_cpu.meta["val"] = cpu_stacked
    suffix = graph.call_function(torch.ops.aten.mul.Tensor, (tpu_sel, 2.0))
    suffix.meta["val"] = tpu_static
    cpu_loop = graph.call_function(
        torch.ops.higher_order.while_loop_stack_output,
        (cond, body, (p_cpu,), ()),
    )
    cpu_loop.meta["val"] = (cpu_stacked,)
    outputs = [suffix, tpu_sym, tpu_to_cpu, cpu_loop]
    graph.output(tuple(outputs))

    devices = split_compiler._assign_devices(graph)
    self.assertEqual(devices[prefix], split_compiler._Device.TPU)
    self.assertEqual(devices[tpu_loop], split_compiler._Device.EAGER_TPU)
    self.assertEqual(devices[tpu_item], split_compiler._Device.EAGER_TPU)
    self.assertEqual(devices[tpu_sel], split_compiler._Device.EAGER_TPU)
    self.assertEqual(devices[tpu_sym], split_compiler._Device.EAGER_TPU)
    self.assertEqual(devices[tpu_to_cpu], split_compiler._Device.CPU)
    self.assertEqual(devices[suffix], split_compiler._Device.TPU)
    self.assertEqual(devices[cpu_loop], split_compiler._Device.CPU)

    # Placeholders seed `tpu_unbacked_symbols` for TPU tensors (even when the
    # same symbol also appears on a CPU tensor placeholder) and bare SymInts,
    # while excluding unbacked symbols originating solely from CPU placeholders.
    with fake_mode:
      u_tpu = fake_mode.shape_env.create_unbacked_symint()
      u_bare_tpu = fake_mode.shape_env.create_unbacked_symint()
      u_cpu = fake_mode.shape_env.create_unbacked_symint()
      u_shared = fake_mode.shape_env.create_unbacked_symint()
      tpu_unbacked_in = torch.empty((u_tpu, 3), device="tpu")
      tpu_unbacked_out = torch.empty((u_tpu, 3), device="tpu")
      cpu_unbacked_in = torch.empty((u_cpu, 3), device="cpu")
      tpu_shared_in = torch.empty((u_shared, 3), device="tpu")
      tpu_shared_out = torch.empty((u_shared, 3), device="tpu")
      cpu_shared_in = torch.empty((u_shared, 3), device="cpu")
      tpu_vec = torch.empty((2, 3), device="tpu")

    ph_graph = torch.fx.Graph()
    ph_tpu = ph_graph.placeholder("tpu_unbacked")
    ph_tpu.meta["val"] = tpu_unbacked_in
    ph_u_tpu = ph_graph.placeholder("u_tpu")
    ph_u_tpu.meta["val"] = u_bare_tpu
    ph_cpu = ph_graph.placeholder("cpu_unbacked")
    ph_cpu.meta["val"] = cpu_unbacked_in
    ph_u_cpu = ph_graph.placeholder("u_cpu")
    ph_u_cpu.meta["val"] = u_cpu
    ph_tpu_shared = ph_graph.placeholder("tpu_shared")
    ph_tpu_shared.meta["val"] = tpu_shared_in
    ph_cpu_shared = ph_graph.placeholder("cpu_shared")
    ph_cpu_shared.meta["val"] = cpu_shared_in
    ph_tpu_vec = ph_graph.placeholder("tpu_vec")
    ph_tpu_vec.meta["val"] = tpu_vec

    tpu_unbacked_op = ph_graph.call_function(
        torch.ops.aten.add.Tensor, (ph_tpu, 1.0)
    )
    tpu_unbacked_op.meta["val"] = tpu_unbacked_out
    shared_tpu_op = ph_graph.call_function(
        torch.ops.aten.add.Tensor, (ph_tpu_shared, 1.0)
    )
    shared_tpu_op.meta["val"] = tpu_shared_out
    bare_tpu_sym_op = ph_graph.call_function(
        torch.ops.aten.mul.Tensor, (ph_tpu_vec, ph_u_tpu)
    )
    bare_tpu_sym_op.meta["val"] = tpu_vec
    bare_cpu_sym_op = ph_graph.call_function(
        torch.ops.aten.mul.Tensor, (ph_tpu_vec, ph_u_cpu)
    )
    bare_cpu_sym_op.meta["val"] = tpu_vec
    pure_tpu_sym = ph_graph.call_function(operator.add, (ph_u_tpu, 1))
    pure_tpu_sym.meta["val"] = u_bare_tpu
    pure_cpu_sym = ph_graph.call_function(operator.add, (ph_u_cpu, 1))
    pure_cpu_sym.meta["val"] = u_cpu
    ph_graph.output((
        tpu_unbacked_op,
        shared_tpu_op,
        bare_tpu_sym_op,
        bare_cpu_sym_op,
        pure_tpu_sym,
        pure_cpu_sym,
    ))

    ph_devices = split_compiler._assign_devices(ph_graph)
    self.assertEqual(
        ph_devices[tpu_unbacked_op], split_compiler._Device.EAGER_TPU
    )
    self.assertEqual(
        ph_devices[shared_tpu_op], split_compiler._Device.EAGER_TPU
    )
    self.assertEqual(
        ph_devices[bare_tpu_sym_op], split_compiler._Device.EAGER_TPU
    )
    self.assertEqual(ph_devices[pure_tpu_sym], split_compiler._Device.EAGER_TPU)
    self.assertEqual(ph_devices[bare_cpu_sym_op], split_compiler._Device.TPU)
    self.assertIsNone(ph_devices[pure_cpu_sym])

    # Backward graph: TPU placeholder with an unbacked symbol propagates
    # EAGER_TPU to `while_loop` and its `getitem` unpacks, while static ops
    # stay on TPU and CPU scalar creation stays on CPU.
    bwd_graph = torch.fx.Graph()
    p_ckpt = bwd_graph.placeholder("ckpt")
    p_ckpt.meta["val"] = tpu_stacked
    p_grad = bwd_graph.placeholder("grad")
    p_grad.meta["val"] = tpu_static
    b_cond = bwd_graph.get_attr("bwd_cond")
    b_body = bwd_graph.get_attr("bwd_body")
    cpu_lifted = bwd_graph.get_attr("_lifted_cpu_const")
    cpu_lifted.meta["val"] = cpu_scalar
    cpu_zero = bwd_graph.call_function(
        torch.ops.aten.zeros.default,
        ([],),
        {"dtype": torch.int64, "device": torch.device("cpu")},
    )
    cpu_zero.meta["val"] = cpu_scalar
    bwd_loop = bwd_graph.call_function(
        torch.ops.higher_order.while_loop,
        (b_cond, b_body, (cpu_zero, p_grad), (p_ckpt,)),
    )
    bwd_loop.meta["val"] = (cpu_scalar, tpu_static)
    # Pure-TPU loop consuming the unbacked placeholder `p_ckpt` directly tests
    # placeholder unbacked-symbol propagation independently of CPU carries.
    pure_tpu_loop = bwd_graph.call_function(
        torch.ops.higher_order.while_loop,
        (b_cond, b_body, (p_grad,), (p_ckpt,)),
    )
    pure_tpu_loop.meta["val"] = (tpu_static,)
    bwd_grad = bwd_graph.call_function(operator.getitem, (bwd_loop, 1))
    bwd_grad.meta["val"] = tpu_static
    bwd_post = bwd_graph.call_function(torch.ops.aten.mul.Tensor, (bwd_grad, 2))
    bwd_post.meta["val"] = tpu_static
    # Mixed CPU+TPU `while_loop` without unbacked symbols also stays EAGER_TPU,
    # including when all outputs are CPU and a TPU tensor is in
    # `additional_inputs`.
    mixed_loop = bwd_graph.call_function(
        torch.ops.higher_order.while_loop,
        (b_cond, b_body, (cpu_lifted, bwd_post), ()),
    )
    mixed_loop.meta["val"] = (cpu_scalar, tpu_static)
    cpu_out_loop = bwd_graph.call_function(
        torch.ops.higher_order.while_loop,
        (b_cond, b_body, (cpu_zero,), (bwd_post,)),
    )
    cpu_out_loop.meta["val"] = (cpu_scalar,)
    # TPU carries + CPU float closure constant (read-only CPU `get_attr` in
    # subgraph, outputs all TPU) compiles purely onto TPU without EAGER_TPU.
    cpu_float = bwd_graph.get_attr("_lifted_cpu_float")
    cpu_float.meta["val"] = cpu_float_scalar
    tpu_only_cpu_const_loop = bwd_graph.call_function(
        torch.ops.higher_order.while_loop,
        (b_cond, b_body, (tpu_step, bwd_post), (cpu_float,)),
    )
    tpu_only_cpu_const_loop.meta["val"] = (tpu_step, tpu_static)
    cpu_out_stack_loop = bwd_graph.call_function(
        torch.ops.higher_order.while_loop_stack_output,
        (b_cond, b_body, (cpu_zero,), (bwd_post,)),
    )
    cpu_out_stack_loop.meta["val"] = (cpu_scalar,)
    eager_tpu_cpu_float = bwd_graph.get_attr("_lifted_eager_tpu_cpu_float")
    eager_tpu_cpu_float.meta["val"] = cpu_float_scalar
    cpu_int_add = bwd_graph.get_attr("_lifted_cpu_int_add")
    cpu_int_add.meta["val"] = cpu_scalar
    eager_tpu_cpu_float_loop = bwd_graph.call_function(
        torch.ops.higher_order.while_loop_stack_output,
        (
            b_cond,
            b_body,
            (cpu_zero, bwd_post),
            (eager_tpu_cpu_float, cpu_int_add),
        ),
    )
    eager_tpu_cpu_float_loop.meta["val"] = (cpu_scalar, tpu_static)
    cpu_int_idx = bwd_graph.get_attr("_lifted_cpu_int_idx")
    cpu_int_idx.meta["val"] = cpu_scalar.unsqueeze(0)
    eager_tpu_index_select = bwd_graph.call_function(
        torch.ops.aten.index_select.default, (p_ckpt, 0, cpu_int_idx)
    )
    eager_tpu_index_select.meta["val"] = tpu_stacked
    ga_float_carry = bwd_graph.get_attr("_lifted_cpu_float_carry")
    ga_float_carry.meta["val"] = cpu_float_scalar
    ga_bool_carry = bwd_graph.get_attr("_lifted_cpu_bool_carry")
    ga_bool_carry.meta["val"] = cpu_bool_scalar
    lifted_bool_carry = bwd_graph.call_function(
        torch.ops.aten.lift_fresh_copy.default, (ga_bool_carry,)
    )
    lifted_bool_carry.meta["val"] = cpu_bool_scalar
    const_carry_loop = bwd_graph.call_function(
        torch.ops.higher_order.while_loop,
        (b_cond, b_body, (ga_float_carry, lifted_bool_carry, bwd_post), ()),
    )
    const_carry_loop.meta["val"] = (
        cpu_float_scalar,
        cpu_bool_scalar,
        tpu_static,
    )
    bwd_graph.output((
        bwd_post,
        pure_tpu_loop,
        mixed_loop,
        cpu_out_loop,
        tpu_only_cpu_const_loop,
        cpu_out_stack_loop,
        eager_tpu_cpu_float_loop,
        const_carry_loop,
        eager_tpu_index_select,
    ))

    bwd_devices = split_compiler._assign_devices(bwd_graph)
    self.assertIsNone(bwd_devices[b_cond])
    self.assertEqual(bwd_devices[cpu_lifted], split_compiler._Device.CPU)
    self.assertIsNone(bwd_devices[cpu_int_add])
    self.assertIsNone(bwd_devices[cpu_int_idx])
    self.assertEqual(bwd_devices[cpu_zero], split_compiler._Device.CPU)
    self.assertIsNone(bwd_devices[cpu_float])
    self.assertIsNone(bwd_devices[eager_tpu_cpu_float])
    self.assertEqual(bwd_devices[ga_float_carry], split_compiler._Device.CPU)
    self.assertEqual(bwd_devices[ga_bool_carry], split_compiler._Device.CPU)
    self.assertEqual(bwd_devices[lifted_bool_carry], split_compiler._Device.CPU)
    self.assertEqual(bwd_devices[bwd_loop], split_compiler._Device.EAGER_TPU)
    self.assertEqual(
        bwd_devices[pure_tpu_loop], split_compiler._Device.EAGER_TPU
    )
    self.assertEqual(bwd_devices[bwd_grad], split_compiler._Device.EAGER_TPU)
    self.assertEqual(bwd_devices[bwd_post], split_compiler._Device.TPU)
    self.assertEqual(bwd_devices[mixed_loop], split_compiler._Device.EAGER_TPU)
    self.assertEqual(
        bwd_devices[cpu_out_loop], split_compiler._Device.EAGER_TPU
    )
    self.assertEqual(
        bwd_devices[tpu_only_cpu_const_loop], split_compiler._Device.TPU
    )
    self.assertEqual(
        bwd_devices[cpu_out_stack_loop], split_compiler._Device.EAGER_TPU
    )
    self.assertEqual(
        bwd_devices[eager_tpu_cpu_float_loop], split_compiler._Device.EAGER_TPU
    )
    self.assertEqual(
        bwd_devices[const_carry_loop], split_compiler._Device.EAGER_TPU
    )

  def test_submod_compiler_reuses_fake_meta_for_eager_tpu_submod(self):
    fake_mode = torch._subclasses.fake_tensor.FakeTensorMode()
    with fake_mode:
      expected_out = torch.empty((2, 3), device="tpu")

    child_graph = torch.fx.Graph()
    px = child_graph.placeholder("x")
    executed: list[bool] = []
    # Reusing `meta["val"]` skips re-running the eager-TPU submodule.
    bad = child_graph.call_function(
        lambda t: executed.append(True) or t,
        (px,),
    )
    bad.meta["val"] = expected_out
    child_graph.output(bad)
    child = torch.fx.GraphModule(torch.nn.Module(), child_graph)

    parent_graph = torch.fx.Graph()
    parent_x = parent_graph.placeholder("x")
    parent_out = parent_graph.call_module("submod_0", (parent_x,))
    parent_graph.output(parent_out)
    parent = torch.fx.GraphModule({"submod_0": child}, parent_graph)

    compiled_calls = []
    submod_compiler = split_compiler._SubmodCompiler(
        parent,
        lambda gm, args, module_name=None: compiled_calls.append(gm) or gm,
        fake_mode,
        eager_tpu_submods={"submod_0"},
    )
    out = submod_compiler.run(torch.ones((2, 3)))
    self.assertIs(out, expected_out)
    self.assertEmpty(executed)
    self.assertEmpty(compiled_calls)

  @utils.skip_if_torch_lt(
      (2, 11),
      require_attr="_functorch._activation_offloading.offload_ops",
  )
  def test_assign_devices_keeps_eager_tpu_pinned_host_and_reload_in_eager_tpu(
      self,
  ):
    shape_env = symbolic_shapes.ShapeEnv()
    with torch._subclasses.fake_tensor.FakeTensorMode(
        shape_env=shape_env
    ) as fake_mode:
      u0 = shape_env.create_unbacked_symint()
      tpu_step = torch.empty((), dtype=torch.int32, device="tpu")
      tpu_x = torch.empty((4,), dtype=torch.float32, device="tpu")
      tpu_stacked = torch.empty((u0, 4), dtype=torch.float32, device="tpu")
      cpu_offloaded = torch.empty((u0, 4), dtype=torch.float32, device="cpu")
      cpu_head = torch.empty((1, 4), dtype=torch.float32, device="cpu")
      cpu_view = torch.empty((4,), dtype=torch.float32, device="cpu")
      tpu_reloaded = torch.empty((4,), dtype=torch.float32, device="tpu")

    root = torch.nn.Module()
    cg = torch.fx.Graph()
    cs, ca = cg.placeholder("s"), cg.placeholder("a")
    del ca
    cp = cg.call_function(torch.ops.aten.lt.Scalar, (cs, 2))
    cg.output(cp)
    root.add_module("cond", torch.fx.GraphModule(torch.nn.Module(), cg))
    bg = torch.fx.Graph()
    bs, ba = bg.placeholder("s"), bg.placeholder("a")
    bg.output((
        bg.call_function(torch.ops.aten.add.Scalar, (bs, 1)),
        bg.call_function(torch.ops.aten.add.Scalar, (ba, 1.0)),
    ))
    root.add_module("body", torch.fx.GraphModule(torch.nn.Module(), bg))

    g = torch.fx.Graph()
    p_s = g.placeholder("s0")
    p_s.meta["val"] = tpu_step
    p_x = g.placeholder("x0")
    p_x.meta["val"] = tpu_x
    loop = g.call_function(
        torch.ops.higher_order.while_loop_stack_output,
        (g.get_attr("cond"), g.get_attr("body"), (p_s, p_x), ()),
    )
    loop.meta["val"] = (tpu_step, tpu_stacked)
    stacked = g.call_function(operator.getitem, (loop, 1))
    stacked.meta["val"] = tpu_stacked
    offloaded = g.call_function(torch.ops.ao.offload.default, (stacked,))
    offloaded.meta["val"] = cpu_offloaded
    # Static-shaped view drops `u0`; `eager_tpu_pinned_host` must still keep the
    # view, `wait_tensor`, and `reload` in `_Device.EAGER_TPU`.
    head = g.call_function(torch.ops.aten.slice.Tensor, (offloaded, 0, 0, 1))
    head.meta["val"] = cpu_head
    head_view = g.call_function(torch.ops.aten.view.default, (head, [4]))
    head_view.meta["val"] = cpu_view
    waited = g.call_function(
        torch.ops.ao.wait_tensor.default, (head_view, head_view, head_view)
    )
    waited.meta["val"] = cpu_view
    reloaded = g.call_function(
        torch.ops.ao.reload.default, (waited, torch.device("tpu"))
    )
    reloaded.meta["val"] = tpu_reloaded
    suffix = g.call_function(torch.ops.aten.add.Scalar, (reloaded, 1.0))
    suffix.meta["val"] = tpu_reloaded
    static_offload = g.call_function(torch.ops.ao.offload.default, (p_x,))
    static_offload.meta["val"] = cpu_view
    g.output((suffix, static_offload))
    gm = torch.fx.GraphModule(root, g)
    del fake_mode

    devices = split_compiler._assign_devices(gm.graph)
    self.assertEqual(devices[static_offload], split_compiler._Device.TPU)
    self.assertEqual(devices[offloaded], split_compiler._Device.EAGER_TPU)
    self.assertEqual(devices[head], split_compiler._Device.EAGER_TPU)
    self.assertEqual(devices[head_view], split_compiler._Device.EAGER_TPU)
    self.assertEqual(devices[waited], split_compiler._Device.EAGER_TPU)
    self.assertEqual(devices[reloaded], split_compiler._Device.EAGER_TPU)
    self.assertEqual(devices[suffix], split_compiler._Device.TPU)

  @utils.skip_if_torch_lt(
      (2, 11),
      require_attr="_functorch._activation_offloading.offload_ops",
  )
  def test_assign_devices_seeds_offloaded_unbacked_placeholder_for_reload(
      self,
  ):
    shape_env = symbolic_shapes.ShapeEnv()
    with torch._subclasses.fake_tensor.FakeTensorMode(
        shape_env=shape_env
    ) as fake_mode:
      u0 = shape_env.create_unbacked_symint()
      cpu_offloaded = torch.empty((u0, 4), dtype=torch.float32, device="cpu")
      cpu_head = torch.empty((1, 4), dtype=torch.float32, device="cpu")
      cpu_view = torch.empty((4,), dtype=torch.float32, device="cpu")
      tpu_head = torch.empty((4,), dtype=torch.float32, device="tpu")
      tpu_full = torch.empty((u0, 4), dtype=torch.float32, device="tpu")

    g = torch.fx.Graph()
    p_u0 = g.placeholder("u0")
    p_u0.meta["val"] = u0
    p_offloaded = g.placeholder("offloaded")
    p_offloaded.meta["val"] = cpu_offloaded

    head = g.call_function(torch.ops.aten.slice.Tensor, (p_offloaded, 0, 0, 1))
    head.meta["val"] = cpu_head
    head_view = g.call_function(torch.ops.aten.view.default, (head, [4]))
    head_view.meta["val"] = cpu_view
    waited_head = g.call_function(
        torch.ops.ao.wait_tensor.default, (head_view, head_view, head_view)
    )
    waited_head.meta["val"] = cpu_view
    reloaded_head = g.call_function(
        torch.ops.ao.reload.default, (waited_head, torch.device("tpu"))
    )
    reloaded_head.meta["val"] = tpu_head
    head_suffix = g.call_function(
        torch.ops.aten.add.Scalar, (reloaded_head, 1.0)
    )
    head_suffix.meta["val"] = tpu_head

    waited_full = g.call_function(
        torch.ops.ao.wait_tensor.default, (p_offloaded,)
    )
    waited_full.meta["val"] = cpu_offloaded
    reloaded_full = g.call_function(
        torch.ops.ao.reload.default, (waited_full, torch.device("tpu"))
    )
    reloaded_full.meta["val"] = tpu_full
    full_plus = g.call_function(torch.ops.aten.add.Scalar, (reloaded_full, 1.0))
    full_plus.meta["val"] = tpu_full

    g.output((head_suffix, full_plus))
    gm = torch.fx.GraphModule(torch.nn.Module(), g)
    del fake_mode

    devices = split_compiler._assign_devices(gm.graph)
    self.assertEqual(devices[head], split_compiler._Device.EAGER_TPU)
    self.assertEqual(devices[head_view], split_compiler._Device.EAGER_TPU)
    self.assertEqual(devices[waited_head], split_compiler._Device.EAGER_TPU)
    self.assertEqual(devices[reloaded_head], split_compiler._Device.EAGER_TPU)
    self.assertEqual(devices[head_suffix], split_compiler._Device.TPU)
    self.assertEqual(devices[waited_full], split_compiler._Device.EAGER_TPU)
    self.assertEqual(devices[reloaded_full], split_compiler._Device.EAGER_TPU)
    self.assertEqual(devices[full_plus], split_compiler._Device.EAGER_TPU)

    class _FakeBaseCompiler(compiler.Compiler):

      def __init__(self):
        super().__init__(compiler.CompilationContext())
        self.calls = []

      def __call__(
          self,
          graph_module,
          example_inputs,
          is_fwd=True,
          module_name=None,
      ):
        del is_fwd, module_name
        self.calls.append((graph_module, example_inputs))
        return graph_module

    fake_base = _FakeBaseCompiler()
    exe = split_compiler.SplitCompiler(fake_base)(gm, (u0, cpu_offloaded))
    self.assertLen(fake_base.calls, 1)
    self.assertIsInstance(exe, split_compiler._SplitCompiledExecutable)

    # Static offloaded placeholders stay in compiled TPU rather than EAGER_TPU.
    with torch._subclasses.fake_tensor.FakeTensorMode() as static_fake_mode:
      cpu_static = torch.empty((2, 4), dtype=torch.float32, device="cpu")
      tpu_static = torch.empty((2, 4), dtype=torch.float32, device="tpu")
    static_g = torch.fx.Graph()
    p_static = static_g.placeholder("offloaded_static")
    p_static.meta["val"] = cpu_static
    static_wait = static_g.call_function(
        torch.ops.ao.wait_tensor.default, (p_static,)
    )
    static_wait.meta["val"] = cpu_static
    static_reload = static_g.call_function(
        torch.ops.ao.reload.default, (static_wait, torch.device("tpu"))
    )
    static_reload.meta["val"] = tpu_static
    static_g.output(static_reload)
    del static_fake_mode
    static_devices = split_compiler._assign_devices(static_g)
    self.assertEqual(static_devices[static_wait], split_compiler._Device.TPU)
    self.assertEqual(static_devices[static_reload], split_compiler._Device.TPU)

  @utils.skip_if_torch_lt(
      (2, 11),
      require_attr="_functorch._activation_offloading.offload_ops",
  )
  def test_assign_devices_keeps_tpu_typed_pinned_host_and_reload_in_eager_tpu(
      self,
  ):
    shape_env = symbolic_shapes.ShapeEnv()
    with torch._subclasses.fake_tensor.FakeTensorMode(
        shape_env=shape_env
    ) as fake_mode:
      u0 = shape_env.create_unbacked_symint()
      tpu_offloaded = torch.empty((u0, 4), dtype=torch.float32, device="tpu")
      tpu_head = torch.empty((1, 4), dtype=torch.float32, device="tpu")
      tpu_view = torch.empty((4,), dtype=torch.float32, device="tpu")

    g = torch.fx.Graph()
    p_offloaded = g.placeholder("offloaded")
    p_offloaded.meta["val"] = tpu_offloaded
    head = g.call_function(torch.ops.aten.slice.Tensor, (p_offloaded, 0, 0, 1))
    head.meta["val"] = tpu_head
    head_view = g.call_function(torch.ops.aten.view.default, (head, [4]))
    head_view.meta["val"] = tpu_view
    waited = g.call_function(
        torch.ops.ao.wait_tensor.default, (head_view, head_view)
    )
    waited.meta["val"] = tpu_view
    reloaded = g.call_function(
        torch.ops.ao.reload.default, (waited, torch.device("tpu"))
    )
    reloaded.meta["val"] = tpu_view
    suffix = g.call_function(torch.ops.aten.add.Scalar, (reloaded, 1.0))
    suffix.meta["val"] = tpu_view
    g.output(suffix)
    del fake_mode

    devices = split_compiler._assign_devices(g)
    self.assertEqual(devices[head], split_compiler._Device.EAGER_TPU)
    self.assertEqual(devices[head_view], split_compiler._Device.EAGER_TPU)
    self.assertEqual(devices[waited], split_compiler._Device.EAGER_TPU)
    self.assertEqual(devices[reloaded], split_compiler._Device.EAGER_TPU)
    self.assertEqual(devices[suffix], split_compiler._Device.TPU)

  def test_submod_compiler_reuses_matching_or_reruns_mismatched_symint_shape_env(
      self,
  ):
    active_fake_mode = torch._subclasses.fake_tensor.FakeTensorMode(
        shape_env=symbolic_shapes.ShapeEnv()
    )
    stale_fake_mode = torch._subclasses.fake_tensor.FakeTensorMode(
        shape_env=symbolic_shapes.ShapeEnv()
    )
    stale_sym = stale_fake_mode.shape_env.create_unbacked_symint()
    fresh_sym = active_fake_mode.shape_env.create_unbacked_symint()
    executed: list[bool] = []

    def make_parent(meta_sym, fn):
      child_graph = torch.fx.Graph()
      px = child_graph.placeholder("x")
      call_node = child_graph.call_function(fn, (px,))
      call_node.meta["val"] = meta_sym
      child_graph.output(call_node)
      child = torch.fx.GraphModule(torch.nn.Module(), child_graph)

      parent_graph = torch.fx.Graph()
      parent_x = parent_graph.placeholder("x")
      parent_out = parent_graph.call_module("submod_0", (parent_x,))
      parent_graph.output(parent_out)
      return torch.fx.GraphModule({"submod_0": child}, parent_graph)

    stale_parent = make_parent(
        stale_sym, lambda _t: executed.append(True) or fresh_sym
    )
    submod_compiler = split_compiler._SubmodCompiler(
        stale_parent,
        lambda gm, args, module_name=None: gm,
        active_fake_mode,
        eager_tpu_submods={"submod_0"},
    )
    out = submod_compiler.run(torch.ones((2, 3)))
    self.assertEqual(executed, [True])
    self.assertIs(out, fresh_sym)

    matching_executed: list[bool] = []
    matching_parent = make_parent(
        fresh_sym,
        lambda _t: matching_executed.append(True) or fresh_sym,
    )
    submod_compiler_match = split_compiler._SubmodCompiler(
        matching_parent,
        lambda gm, args, module_name=None: gm,
        active_fake_mode,
        eager_tpu_submods={"submod_0"},
    )
    reused_out = submod_compiler_match.run(torch.ones((2, 3)))
    self.assertEmpty(matching_executed)
    self.assertIs(reused_out, fresh_sym)

  def test_pickle_split_gm_namedtuple_output(self):
    sub_graph = torch.fx.Graph()
    sx = sub_graph.placeholder("x")
    sy = sub_graph.placeholder("y")
    s_add = sub_graph.call_function(torch.ops.aten.add.Tensor, (sx, sy))
    s_sub = sub_graph.call_function(torch.ops.aten.sub.Tensor, (sx, sy))
    sub_graph.output((s_add, s_sub))
    submod = torch.fx.GraphModule(torch.nn.Module(), sub_graph)

    parent_graph = torch.fx.Graph()
    px = parent_graph.placeholder("x")
    py = parent_graph.placeholder("y")
    call = parent_graph.call_module("submod_0", (px, py))
    out_sum = parent_graph.call_function(operator.getitem, (call, 0))
    out_diff = parent_graph.call_function(operator.getitem, (call, 1))
    parent_graph.output(_PicklablePairOutput(out_sum, out_diff))
    gm = torch.fx.GraphModule({"submod_0": submod}, parent_graph)

    def fake_generate_output(_cg, output_args, *, descs=None):
      del _cg, descs
      return f"return {repr(output_args)}"

    x = torch.tensor([3.0, 5.0])
    y = torch.tensor([1.0, 2.0])
    # Simulate PyTorch 2.11's CodeGen.generate_output (b/576283069) so
    # `_pickle_split_gm` must serialize without mutating live modules or
    # recompiling while concurrent `forward` calls run (`async_compile=True`).
    with unittest.mock.patch.object(
        torch.fx.graph.CodeGen, "generate_output", new=fake_generate_output
    ):
      split_compiler._register_output_namedtuple_globals(gm)
      gm.recompile()
      # `_register_output_namedtuple_globals` must stay picklable by stdlib
      # `pickle` even outside `_pickle_split_gm`.
      pickle.loads(pickle.dumps(gm.graph._codegen))

      orig_additional_globals = gm.graph._codegen.__dict__["additional_globals"]
      orig_dumps = torch.fx._graph_pickler.GraphPickler.dumps
      orig_recompile = torch.fx.GraphModule.recompile
      mid_dump_outputs = []
      recompile_in_dumps: list[bool] = []
      seen_gm_globals: list[Any] = []
      inside_dumps = False

      def _tracked_recompile(mod):
        result = orig_recompile(mod)
        recompile_in_dumps.append(inside_dumps)
        if mod is gm:
          seen_gm_globals.append(
              mod.graph._codegen.__dict__.get("additional_globals")
          )
          # Run live `gm` right after `GraphPickler`'s internal `recompile()`
          # (under `fake_generate_output`) to verify `_pickle_split_gm` did not
          # strip `_NamedtupleAdditionalGlobals` across that window.
          mid_dump_outputs.append(mod(x, y))
        return result

      def _dumps_with_concurrent_forward(obj, options):
        nonlocal inside_dumps
        mid_dump_outputs.append(gm(x, y))
        inside_dumps = True
        try:
          return orig_dumps(obj, options)
        finally:
          inside_dumps = False

      with (
          unittest.mock.patch.object(
              torch.fx.GraphModule,
              "recompile",
              new=_tracked_recompile,
          ),
          unittest.mock.patch.object(
              torch.fx._graph_pickler.GraphPickler,
              "dumps",
              side_effect=_dumps_with_concurrent_forward,
          ),
      ):
        payload = split_compiler._pickle_split_gm(gm)

      self.assertTrue(all(recompile_in_dumps), recompile_in_dumps)
      self.assertNotEmpty(seen_gm_globals)
      for seen in seen_gm_globals:
        self.assertIs(seen, orig_additional_globals)
      self.assertIs(
          gm.graph._codegen.__dict__["additional_globals"],
          orig_additional_globals,
      )
      self.assertGreaterEqual(len(mid_dump_outputs), 2)
      for mid_out in mid_dump_outputs:
        self.assertIs(type(mid_out), _PicklablePairOutput)
        utils.assert_close(mid_out.sum, x + y)
        utils.assert_close(mid_out.diff, x - y)

      live_out = gm(x, y)
      self.assertIs(type(live_out), _PicklablePairOutput)
      utils.assert_close(live_out.sum, x + y)
      utils.assert_close(live_out.diff, x - y)

      restored = split_compiler._unpickle_split_gm(payload)
      out = restored(x, y)
      self.assertIs(type(out), _PicklablePairOutput)
      utils.assert_close(out.sum, x + y)
      utils.assert_close(out.diff, x - y)

      # Round-tripping again must not stack duplicate additional_globals
      # entries and must keep `restored` directly callable.
      restored_twice = split_compiler._unpickle_split_gm(
          split_compiler._pickle_split_gm(restored)
      )
      after_pickle_out = restored(x, y)
      self.assertIs(type(after_pickle_out), _PicklablePairOutput)
      extra_globals = restored_twice.graph._codegen.additional_globals()
      self.assertEqual(
          extra_globals.count(("_PicklablePairOutput", _PicklablePairOutput)),
          1,
      )
      out2 = restored_twice(x, y)
      self.assertIs(type(out2), _PicklablePairOutput)
      utils.assert_close(out2.sum, x + y)
      utils.assert_close(out2.diff, x - y)

  def test_eager_tpu_non_int_cpu_promotion_respects_carries_and_device(self):
    fake_mode = torch._subclasses.fake_tensor.FakeTensorMode(
        shape_env=symbolic_shapes.ShapeEnv()
    )
    with fake_mode:
      tpu1_tensor = torch.empty((2,), dtype=torch.float32, device="tpu:1")
      tpu0_tensor = torch.empty((2,), dtype=torch.float32, device="tpu:0")
      cpu_float = torch.empty((), dtype=torch.float32, device="cpu")
      cpu_bool = torch.empty((), dtype=torch.bool, device="cpu")
      cpu_int = torch.empty((), dtype=torch.int64, device="cpu")

    # 1. `_SubmodCompiler` propagates `extra_values` TPU device (e.g. `tpu:1`)
    # onto `get_attr` constants when `submod` lacks TPU `meta["val"]`, alongside
    # placeholder promotion onto `tpu:1`.
    no_val_ph_g = torch.fx.Graph()
    np_x = no_val_ph_g.placeholder("x")
    np_scale = no_val_ph_g.placeholder("scale_ph")
    np_scale.meta["val"] = cpu_float
    np_attr = no_val_ph_g.get_attr("cpu_scale")
    np_attr.meta["val"] = cpu_float
    no_val_ph_g.output(
        no_val_ph_g.call_function(
            torch.ops.aten.mul.Tensor,
            (
                no_val_ph_g.call_function(
                    torch.ops.aten.add.Tensor, (np_x, np_scale)
                ),
                np_attr,
            ),
        )
    )
    no_val_ph_submod = torch.fx.GraphModule(
        {"cpu_scale": torch.tensor(0.5, dtype=torch.float32)}, no_val_ph_g
    )
    parent_no_val2_g = torch.fx.Graph()
    p2_x = parent_no_val2_g.placeholder("x")
    p2_s = parent_no_val2_g.placeholder("s")
    p2_s.meta["val"] = cpu_float
    parent_no_val2_g.output(
        parent_no_val2_g.call_module("submod_0", (p2_x, p2_s))
    )
    parent_no_val2 = torch.fx.GraphModule(
        {"submod_0": no_val_ph_submod}, parent_no_val2_g
    )
    recorded_transfers: list[tuple[str, torch.device]] = []

    def fake_transfer(mod, target, tensor, dev):
      del mod, tensor
      recorded_transfers.append((target, dev))

    with (
        unittest.mock.patch.object(
            split_compiler,
            "_assign_transferred_tensor_attr",
            autospec=True,
            side_effect=fake_transfer,
        ),
        unittest.mock.patch.object(
            no_val_ph_submod,
            "forward",
            side_effect=lambda *_args: torch.empty(
                (2,), dtype=torch.float32, device="tpu:1"
            ),
        ),
    ):
      sub_compiler = split_compiler._SubmodCompiler(
          parent_no_val2,
          lambda gm, args, module_name=None: gm,
          fake_mode,
          eager_tpu_submods={"submod_0"},
      )
      sub_compiler.run(tpu1_tensor, torch.tensor(0.5, dtype=torch.float32))
      self.assertEqual(
          recorded_transfers, [("cpu_scale", torch.device("tpu:1"))]
      )
      self.assertIsInstance(
          parent_no_val2.submod_0, split_compiler._WrapperModule
      )
      self.assertEqual(
          parent_no_val2.submod_0.cpu_arg_devices,
          ((1, torch.device("tpu:1")),),
      )

    # 2. Carries and CPU-typed outputs are NOT promoted for placeholders or
    # `get_attr`s, while read-only `additional_inputs` ARE promoted even when
    # the loop produces a CPU output from an integer CPU carry.
    cond_g = torch.fx.Graph()
    cond_g.output(True)
    body_g = torch.fx.Graph()
    body_attr = body_g.get_attr("body_float")
    body_attr.meta["val"] = cpu_float
    body_tpu = body_g.placeholder("b_tpu")
    body_tpu.meta["val"] = tpu0_tensor
    body_out = body_g.call_function(
        torch.ops.aten.add.Tensor, (body_tpu, body_attr)
    )
    body_out.meta["val"] = tpu0_tensor
    body_g.output((body_out,))

    loop_g = torch.fx.Graph()
    ph_tpu = loop_g.placeholder("tpu_x")
    ph_tpu.meta["val"] = tpu0_tensor
    ph_float_carry = loop_g.placeholder("float_carry")
    ph_float_carry.meta["val"] = cpu_float
    ph_bool_carry = loop_g.placeholder("bool_carry")
    ph_bool_carry.meta["val"] = cpu_bool
    ph_int_carry = loop_g.placeholder("int_carry")
    ph_int_carry.meta["val"] = cpu_int
    ph_int_add = loop_g.placeholder("int_add")
    ph_int_add.meta["val"] = cpu_int
    ph_int_idx = loop_g.placeholder("int_idx")
    ph_int_idx.meta["val"] = cpu_int.unsqueeze(0)
    ph_float_add = loop_g.placeholder("float_add")
    ph_float_add.meta["val"] = cpu_float
    ph_cpu_out = loop_g.placeholder("cpu_out")
    ph_cpu_out.meta["val"] = cpu_float
    ph_pinned_add = loop_g.placeholder("pinned_add")
    ph_pinned_add.meta["val"] = cpu_float
    ga_float_carry = loop_g.get_attr("attr_float_carry")
    ga_float_carry.meta["val"] = cpu_float
    ga_float_add = loop_g.get_attr("attr_float_add")
    ga_float_add.meta["val"] = cpu_float
    ga_int_idx = loop_g.get_attr("attr_int_idx")
    ga_int_idx.meta["val"] = cpu_int.unsqueeze(0)
    ga_shared_blocked = loop_g.get_attr("attr_shared")
    ga_shared_blocked.meta["val"] = cpu_float
    ga_shared_add = loop_g.get_attr("attr_shared")
    ga_shared_add.meta["val"] = cpu_float
    ga_cond = loop_g.get_attr("cond_gm")
    ga_body = loop_g.get_attr("body_gm")
    view_bool = loop_g.call_function(
        torch.ops.aten.view.default, (ph_bool_carry, ())
    )
    view_bool.meta["val"] = cpu_bool
    loop_call = loop_g.call_function(
        torch.ops.higher_order.while_loop_stack_output,
        (
            ga_cond,
            ga_body,
            (
                ph_tpu,
                ph_float_carry,
                view_bool,
                ph_int_carry,
                ga_float_carry,
                ga_shared_blocked,
            ),
            (
                ph_int_add,
                ph_float_add,
                ga_float_add,
                ga_shared_add,
                ph_pinned_add,
            ),
        ),
    )
    loop_call.meta["val"] = (
        tpu0_tensor,
        cpu_float,
        cpu_bool,
        cpu_int,
        cpu_float,
        cpu_float,
    )
    out_tpu = loop_g.call_function(operator.getitem, (loop_call, 0))
    out_tpu.meta["val"] = tpu0_tensor
    indexed_attr = loop_g.call_function(
        torch.ops.aten.index_select.default, (out_tpu, 0, ga_int_idx)
    )
    indexed_attr.meta["val"] = tpu0_tensor
    indexed_ph = loop_g.call_function(
        torch.ops.aten.index_select.default, (indexed_attr, 0, ph_int_idx)
    )
    indexed_ph.meta["val"] = tpu0_tensor
    out_cpu_view = loop_g.call_function(
        torch.ops.aten.view.default, (ph_cpu_out, ())
    )
    out_cpu_view.meta["val"] = cpu_float
    loop_g.output((indexed_ph, out_cpu_view))

    class _LoopHolder(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.attr_float_carry = torch.tensor(1.0, dtype=torch.float32)
        self.attr_float_add = torch.tensor(2.0, dtype=torch.float32)
        self.attr_int_idx = torch.tensor([0], dtype=torch.int64)
        self.attr_shared = torch.tensor(3.0, dtype=torch.float32)
        self.cond_gm = torch.fx.GraphModule(torch.nn.Module(), cond_g)
        self.body_gm = torch.fx.GraphModule(
            {"body_float": torch.tensor(4.0, dtype=torch.float32)}, body_g
        )

    loop_submod = torch.fx.GraphModule(_LoopHolder(), loop_g)
    parent_loop_g = torch.fx.Graph()
    lp_args = []
    for name, val in (
        ("tpu_x", tpu0_tensor),
        ("float_carry", cpu_float),
        ("bool_carry", cpu_bool),
        ("int_carry", cpu_int),
        ("int_add", cpu_int),
        ("int_idx", cpu_int.unsqueeze(0)),
        ("float_add", cpu_float),
        ("cpu_out", cpu_float),
        ("pinned_add", cpu_float),
    ):
      p = parent_loop_g.placeholder(name)
      p.meta["val"] = val
      lp_args.append(p)
    p_call = parent_loop_g.call_module("submod_0", tuple(lp_args))
    p_call.meta["val"] = (tpu0_tensor, cpu_float)
    parent_loop_g.output(p_call)
    parent_loop = torch.fx.GraphModule({"submod_0": loop_submod}, parent_loop_g)

    with fake_mode:
      pinned_base = torch.empty((1,), dtype=torch.float32, device="cpu")
      pinned_base._is_pinned_host = True  # pylint: disable=protected-access
      pinned_fake_view = pinned_base.view(())

    attr_transfers: list[tuple[str, torch.device]] = []

    def record_attr_transfer(mod, target, tensor, dev):
      del mod, tensor
      attr_transfers.append((target, dev))

    with unittest.mock.patch.object(
        split_compiler,
        "_assign_transferred_tensor_attr",
        autospec=True,
        side_effect=record_attr_transfer,
    ):
      loop_compiler = split_compiler._SubmodCompiler(
          parent_loop,
          lambda gm, args, module_name=None: gm,
          fake_mode,
          eager_tpu_submods={"submod_0"},
      )
      loop_compiler.run(
          tpu0_tensor,
          torch.tensor(1.0, dtype=torch.float32),
          torch.tensor(False, dtype=torch.bool),
          torch.tensor(1, dtype=torch.int64),
          torch.tensor(2, dtype=torch.int64),
          torch.tensor([0], dtype=torch.int64),
          torch.tensor(3.0, dtype=torch.float32),
          torch.tensor(4.0, dtype=torch.float32),
          pinned_fake_view,
      )

    # Read-only `int_add` (arg 4), `int_idx` (arg 5), and `float_add` (arg 6)
    # are wrapped for TPU transfer, while carries (args 1, 2, 3), `cpu_out`
    # (arg 7), and `pinned_add` (arg 8) stay unpromoted.
    self.assertIsInstance(parent_loop.submod_0, split_compiler._WrapperModule)
    self.assertEqual(
        parent_loop.submod_0.cpu_arg_devices,
        (
            (4, torch.device("tpu:0")),
            (5, torch.device("tpu:0")),
            (6, torch.device("tpu:0")),
        ),
    )
    # `attr_float_add`, `attr_int_idx`, and nested `body_float` are promoted;
    # carry and shared carry/add attributes stay on CPU.
    self.assertCountEqual(
        attr_transfers,
        [
            ("attr_float_add", torch.device("tpu:0")),
            ("attr_int_idx", torch.device("tpu:0")),
            ("body_float", torch.device("tpu:0")),
        ],
    )

  def test_promote_autograd_while_loop_cpu_constants_pre_grad(self):
    fake_mode = torch._subclasses.fake_tensor.FakeTensorMode(
        shape_env=symbolic_shapes.ShapeEnv()
    )
    with fake_mode:
      cpu_ph_ro = torch.empty((), dtype=torch.float32, device="cpu")
      cpu_ph_grad = torch.empty(
          (), dtype=torch.float32, device="cpu", requires_grad=True
      )
      cpu_attr_ro = torch.empty((), dtype=torch.float32, device="cpu")
      cpu_carry_ro = torch.empty((), dtype=torch.float32, device="cpu")
      tpu_x = torch.empty(
          (2,), dtype=torch.float32, device="tpu:1", requires_grad=True
      )
      tpu_no_grad = torch.empty((2,), dtype=torch.float32, device="tpu:1")

    g = torch.fx.Graph()
    # Keep CPU placeholder BEFORE TPU placeholder to verify inserted `_to_copy`
    # nodes follow all placeholders and pass `graph.lint()`.
    p_cpu_ro = g.placeholder("cpu_ro")
    p_cpu_ro.meta["example_value"] = cpu_ph_ro
    p_cpu_grad = g.placeholder("cpu_grad")
    p_cpu_grad.meta["example_value"] = cpu_ph_grad
    p_cpu_carry = g.placeholder("cpu_carry")
    p_cpu_carry.meta["example_value"] = cpu_carry_ro
    p_tpu = g.placeholder("tpu_x")
    p_tpu.meta["example_value"] = tpu_x
    p_tpu_ng = g.placeholder("tpu_ng")
    p_tpu_ng.meta["example_value"] = tpu_no_grad
    a_cpu_ro = g.get_attr("cpu_attr")
    a_cpu_ro.meta["example_value"] = cpu_attr_ro
    c_fn = g.get_attr("cond_fn")
    b_fn = g.get_attr("body_fn")

    cpu_use = g.call_function(torch.ops.aten.add.Scalar, (p_cpu_ro, 1.0))
    grad_loop = g.call_function(
        torch.ops.higher_order.while_loop,
        (
            c_fn,
            b_fn,
            (p_tpu, p_cpu_carry),
            (p_cpu_ro, p_cpu_ro, a_cpu_ro, p_cpu_grad),
        ),
    )
    mut_cpu = g.call_function(torch.ops.aten.add_.Scalar, (p_cpu_ro, 2.0))
    mut_cpu.meta["example_value"] = cpu_ph_ro
    grad_loop_2 = g.call_function(
        torch.ops.higher_order.while_loop,
        (c_fn, b_fn, (p_tpu, p_cpu_carry), (p_cpu_ro,)),
    )
    no_grad_loop = g.call_function(
        torch.ops.higher_order.while_loop,
        (c_fn, b_fn, (p_tpu_ng,), (p_cpu_ro,)),
    )
    g.output((cpu_use, grad_loop, grad_loop_2, no_grad_loop))
    gm = torch.fx.GraphModule(
        {
            "cpu_attr": torch.tensor(0.5, dtype=torch.float32),
            "cond_fn": torch.fx.GraphModule(
                torch.nn.Module(), torch.fx.Graph()
            ),
            "body_fn": torch.fx.GraphModule(
                torch.nn.Module(), torch.fx.Graph()
            ),
        },
        g,
    )

    with torch.enable_grad():
      split_compiler._promote_autograd_while_loop_cpu_constants(gm)

    gm.graph.lint()
    self.assertIs(cpu_use.args[0], p_cpu_ro)
    self.assertIs(grad_loop.args[2][1], p_cpu_carry)
    staged_ro, staged_ro_dup, staged_attr, kept_grad = grad_loop.args[3]
    self.assertEqual(staged_ro.target, torch.ops.aten._to_copy.default)
    self.assertIs(staged_ro_dup, staged_ro)
    self.assertIs(staged_ro.args[0], p_cpu_ro)
    self.assertEqual(staged_ro.kwargs["device"], torch.device("tpu:1"))
    self.assertEqual(
        staged_ro.meta["example_value"].device, torch.device("tpu:1")
    )
    self.assertEqual(staged_attr.target, torch.ops.aten._to_copy.default)
    self.assertIs(staged_attr.args[0], a_cpu_ro)
    self.assertIs(kept_grad, p_cpu_grad)
    (staged_ro_2,) = grad_loop_2.args[3]
    self.assertEqual(staged_ro_2.target, torch.ops.aten._to_copy.default)
    self.assertIsNot(staged_ro_2, staged_ro)
    self.assertIs(staged_ro_2.args[0], p_cpu_ro)
    gm_nodes = list(gm.graph.nodes)
    self.assertLess(gm_nodes.index(staged_ro), gm_nodes.index(grad_loop))
    self.assertLess(gm_nodes.index(grad_loop), gm_nodes.index(mut_cpu))
    self.assertLess(gm_nodes.index(mut_cpu), gm_nodes.index(staged_ro_2))
    self.assertLess(gm_nodes.index(staged_ro_2), gm_nodes.index(grad_loop_2))
    self.assertIs(no_grad_loop.args[3][0], p_cpu_ro)

  def test_promote_autograd_while_loop_cpu_constants_grad_mode_transitions(
      self,
  ):
    fake_mode = torch._subclasses.fake_tensor.FakeTensorMode(
        shape_env=symbolic_shapes.ShapeEnv()
    )
    with fake_mode:
      cpu_ro = torch.empty((), dtype=torch.float32, device="cpu")
      tpu_x = torch.empty(
          (2,), dtype=torch.float32, device="tpu:0", requires_grad=True
      )

    def build_gm():
      g = torch.fx.Graph()
      p_cpu = g.placeholder("cpu_ro")
      p_cpu.meta["example_value"] = cpu_ro
      p_tpu = g.placeholder("tpu_x")
      p_tpu.meta["example_value"] = tpu_x
      c_fn = g.get_attr("cond_fn")
      b_fn = g.get_attr("body_fn")

      loop_initial = g.call_function(
          torch.ops.higher_order.while_loop,
          (c_fn, b_fn, (p_tpu,), (p_cpu,)),
      )
      g.call_function(torch._C._set_grad_enabled, (True,))
      loop_enabled = g.call_function(
          torch.ops.higher_order.while_loop,
          (c_fn, b_fn, (p_tpu,), (p_cpu,)),
      )
      g.call_function(torch._C._set_grad_enabled, (False,))
      loop_disabled = g.call_function(
          torch.ops.higher_order.while_loop,
          (c_fn, b_fn, (p_tpu,), (p_cpu,)),
      )
      inf_false = g.call_function(
          torch.autograd.grad_mode._enter_inference_mode, (False,)
      )
      loop_inf_false = g.call_function(
          torch.ops.higher_order.while_loop,
          (c_fn, b_fn, (p_tpu,), (p_cpu,)),
      )
      g.call_function(
          torch.autograd.grad_mode._exit_inference_mode, (inf_false,)
      )
      loop_after_inf_false = g.call_function(
          torch.ops.higher_order.while_loop,
          (c_fn, b_fn, (p_tpu,), (p_cpu,)),
      )
      inf_true = g.call_function(
          torch.autograd.grad_mode._enter_inference_mode, (True,)
      )
      # Inside inference_mode(True), `_set_grad_enabled(True)` alone does not
      # re-enable autograd until `_exit_inference_mode` restores state.
      g.call_function(torch._C._set_grad_enabled, (True,))
      loop_in_inf_true = g.call_function(
          torch.ops.higher_order.while_loop,
          (c_fn, b_fn, (p_tpu,), (p_cpu,)),
      )
      g.call_function(
          torch.autograd.grad_mode._exit_inference_mode, (inf_true,)
      )
      loop_after_inf_true = g.call_function(
          torch.ops.higher_order.while_loop,
          (c_fn, b_fn, (p_tpu,), (p_cpu,)),
      )
      g.output((
          loop_initial,
          loop_enabled,
          loop_disabled,
          loop_inf_false,
          loop_after_inf_false,
          loop_in_inf_true,
          loop_after_inf_true,
      ))
      gm = torch.fx.GraphModule(
          {
              "cond_fn": torch.fx.GraphModule(
                  torch.nn.Module(), torch.fx.Graph()
              ),
              "body_fn": torch.fx.GraphModule(
                  torch.nn.Module(), torch.fx.Graph()
              ),
          },
          g,
      )
      return (
          gm,
          p_cpu,
          (
              loop_initial,
              loop_enabled,
              loop_disabled,
              loop_inf_false,
              loop_after_inf_false,
              loop_in_inf_true,
              loop_after_inf_true,
          ),
      )

    # 1. Outer `torch.no_grad()`: only in-graph `enable_grad` /
    # `inference_mode(False)` windows promote CPU floats; exiting restores
    # `no_grad` (`loop_after_inf_false`, `loop_after_inf_true`).
    gm_no_grad, p_cpu_ng, loops_ng = build_gm()
    with torch.no_grad():
      split_compiler._promote_autograd_while_loop_cpu_constants(gm_no_grad)
    gm_no_grad.graph.lint()
    promoted_ng = [
        node.args[3][0].target == torch.ops.aten._to_copy.default
        and node.args[3][0].args[0] is p_cpu_ng
        for node in loops_ng
    ]
    self.assertEqual(
        promoted_ng, [False, True, False, True, False, False, False]
    )

    # 2. Outer `torch.enable_grad()`: `loop_initial` and exiting
    # `inference_mode(True)` promote, while `_set_grad_enabled(False)` and
    # `inference_mode(True)` suppress promotion.
    gm_grad, p_cpu_g, loops_g = build_gm()
    with torch.enable_grad():
      split_compiler._promote_autograd_while_loop_cpu_constants(gm_grad)
    gm_grad.graph.lint()
    promoted_g = [
        node.args[3][0].target == torch.ops.aten._to_copy.default
        and node.args[3][0].args[0] is p_cpu_g
        for node in loops_g
    ]
    self.assertEqual(promoted_g, [True, True, False, True, False, False, False])

    # Verify `_exit_inference_mode` restores `grad_enabled=True` when entering
    # `inference_mode(True)` directly from `enable_grad`.
    g_restore = torch.fx.Graph()
    pr_cpu = g_restore.placeholder("cpu_ro")
    pr_cpu.meta["example_value"] = cpu_ro
    pr_tpu = g_restore.placeholder("tpu_x")
    pr_tpu.meta["example_value"] = tpu_x
    rc = g_restore.get_attr("cond_fn")
    rb = g_restore.get_attr("body_fn")
    inf_ctx = g_restore.call_function(
        torch.autograd.grad_mode._enter_inference_mode, (True,)
    )
    loop_inside_inf = g_restore.call_function(
        torch.ops.higher_order.while_loop, (rc, rb, (pr_tpu,), (pr_cpu,))
    )
    g_restore.call_function(
        torch.autograd.grad_mode._exit_inference_mode, (inf_ctx,)
    )
    loop_restored = g_restore.call_function(
        torch.ops.higher_order.while_loop, (rc, rb, (pr_tpu,), (pr_cpu,))
    )
    g_restore.output((loop_inside_inf, loop_restored))
    gm_restore = torch.fx.GraphModule(
        {
            "cond_fn": torch.fx.GraphModule(
                torch.nn.Module(), torch.fx.Graph()
            ),
            "body_fn": torch.fx.GraphModule(
                torch.nn.Module(), torch.fx.Graph()
            ),
        },
        g_restore,
    )
    with torch.enable_grad():
      split_compiler._promote_autograd_while_loop_cpu_constants(gm_restore)
    gm_restore.graph.lint()
    self.assertIs(loop_inside_inf.args[3][0], pr_cpu)
    self.assertEqual(
        loop_restored.args[3][0].target, torch.ops.aten._to_copy.default
    )
    self.assertIs(loop_restored.args[3][0].args[0], pr_cpu)

  def test_extract_donatable_mutated_inputs_handles_subclasses_and_guards(self):
    def make_input_info(
        *,
        mutates_data: bool = True,
        mutates_metadata: bool = False,
        mutates_storage_metadata: bool = False,
    ) -> types.SimpleNamespace:
      return types.SimpleNamespace(
          mutates_data=mutates_data,
          mutates_metadata=mutates_metadata,
          mutates_storage_metadata=mutates_storage_metadata,
          mutation_inductor_storage_resize=False,
      )

    graph = torch.fx.Graph()
    specs = (
        (
            "plain",
            _aot_descriptors.PlainAOTInput(0),
            _aot_descriptors.InputMutationAOTOutput(
                _aot_descriptors.PlainAOTInput(0)
            ),
            make_input_info(),
        ),
        (
            "sub_local",
            _aot_descriptors.SubclassGetAttrAOTInput(
                _aot_descriptors.PlainAOTInput(1), "_local_tensor"
            ),
            _aot_descriptors.SubclassGetAttrAOTOutput(
                _aot_descriptors.InputMutationAOTOutput(
                    _aot_descriptors.PlainAOTInput(1)
                ),
                "_local_tensor",
            ),
            make_input_info(),
        ),
        (
            "returned",
            _aot_descriptors.PlainAOTInput(2),
            _aot_descriptors.InputMutationAOTOutput(
                _aot_descriptors.PlainAOTInput(2)
            ),
            make_input_info(),
        ),
        (
            "metadata_only",
            _aot_descriptors.PlainAOTInput(3),
            _aot_descriptors.InputMutationAOTOutput(
                _aot_descriptors.PlainAOTInput(3)
            ),
            make_input_info(mutates_data=False, mutates_metadata=True),
        ),
        (
            "storage_set",
            _aot_descriptors.PlainAOTInput(4),
            _aot_descriptors.InputMutationAOTOutput(
                _aot_descriptors.PlainAOTInput(4)
            ),
            make_input_info(
                mutates_data=True,
                mutates_metadata=True,
                mutates_storage_metadata=True,
            ),
        ),
        (
            "fp4_packed",
            _aot_descriptors.PlainAOTInput(5),
            _aot_descriptors.InputMutationAOTOutput(
                _aot_descriptors.PlainAOTInput(5)
            ),
            make_input_info(),
        ),
        (
            "pinned_host",
            _aot_descriptors.PlainAOTInput(6),
            _aot_descriptors.InputMutationAOTOutput(
                _aot_descriptors.PlainAOTInput(6)
            ),
            make_input_info(),
        ),
    )
    placeholders, outputs, output_descs, input_infos = [], [], [], []
    with fake_tensor_mod.FakeTensorMode() as fake_mode:
      example_inputs = []
      for name, _, _, _ in specs:
        dtype = (
            torch.float4_e2m1fn_x2 if name == "fp4_packed" else torch.float32
        )
        tensor = torch.empty((4,), dtype=dtype, device="tpu")
        if name == "pinned_host":
          tensor._is_pinned_host = True  # pylint: disable=protected-access
        example_inputs.append(tensor)
      for (name, ph_desc, out_desc, info), example_input in zip(
          specs, example_inputs, strict=True
      ):
        placeholder = graph.placeholder(name)
        placeholder.meta["desc"] = ph_desc
        out = graph.call_function(torch.ops.aten.add.Tensor, (placeholder, 1.0))
        out.meta["val"] = torch.empty_like(example_input)
        placeholders.append(placeholder)
        outputs.append(out)
        output_descs.append(out_desc)
        input_infos.append(info)
      output = graph.output((*outputs, placeholders[2]))
      output.meta["desc"] = [*output_descs, _aot_descriptors.PlainAOTOutput(0)]
      gm = torch.fx.GraphModule({}, graph)

      # Without TracingContext.fw_metadata, extraction safely returns empty.
      self.assertEmpty(
          split_compiler._extract_donatable_mutated_inputs(gm, example_inputs)
      )

      tracing_context = torch._guards.TracingContext(fake_mode)
      tracing_context.fw_metadata = types.SimpleNamespace(
          num_graphsafe_rng_states=0,
          input_info=input_infos,
      )
      with torch._guards.tracing(tracing_context):
        self.assertEqual(
            split_compiler._extract_donatable_mutated_inputs(
                gm, example_inputs
            ),
            {0, 1},
        )
        # Presence of a SyntheticBaseAOTInput disables donation for the graph.
        placeholders[0].meta["desc"] = _aot_descriptors.SyntheticBaseAOTInput(
            _aot_descriptors.PlainAOTInput(0)
        )
        self.assertEmpty(
            split_compiler._extract_donatable_mutated_inputs(gm, example_inputs)
        )

  @parameterized.named_parameters(
      dict(
          testcase_name="before_cpu",
          mutate_after_cpu=False,
          expect_donor=False,
      ),
      dict(
          testcase_name="after_cpu",
          mutate_after_cpu=True,
          expect_donor=True,
      ),
  )
  def test_split_graph_only_donates_mutated_input_in_last_submodule(
      self, mutate_after_cpu: bool, expect_donor: bool
  ):
    if mutate_after_cpu:

      def fn(state, scale_cpu):
        scale = (scale_cpu + 1.0).to(state.device)
        state.mul_(scale)
        return state.sum()

      arg_cpu = torch.tensor(2.0, device="cpu")
      arg_tpu = arg_cpu
    else:

      def fn(state, x):
        state.add_(x)
        return (state.sum() + 1).cpu()

      arg_cpu = torch.randn(4, 16)
      arg_tpu = arg_cpu.to("tpu")

    state_cpu = torch.randn(4, 16)
    state = state_cpu.to("tpu")
    debugs: list[tpu_debug.TpuCompileDebug] = []
    compiled = torch.compile(
        fn,
        backend="tpu",
        options={"serializable": False, "debug_callback": debugs.append},
    )
    with torch.no_grad():
      out = compiled(state, arg_tpu)
      expected = fn(state_cpu, arg_cpu)
    utils.assert_close(out.cpu(), expected)
    utils.assert_close(state.cpu(), state_cpu)
    self.assertLen(debugs, 1)
    mlir = "".join(debugs[0].stablehlo_forward_text)
    self.assertEqual("jax.buffer_donor = true" in mlir, expect_donor)


if __name__ == "__main__":
  absltest.main()
