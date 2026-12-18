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
from collections.abc import Callable, Iterator
import contextlib
import dataclasses
import importlib
import operator
import pickle
import types
from typing import Any
import unittest
from unittest import mock

from absl.testing import absltest
import torch
from torch import distributed as dist
from torch.distributed import _functional_collectives as funcol
from torch.fx.experimental import proxy_tensor
from torch_tpu._internal.compile import compiler
from torch_tpu._internal.compile import split_compiler
from torch_tpu._internal.compile import torch_tpu_compiled_executable
from torch_tpu._internal.compile.debug import TpuCompileDebug
from torch_tpu._internal.distributed import collective_ops
from torch_tpu._internal.distributed import spmd_util
from torch_tpu._internal.utils import test_utils as utils
from torch_tpu._internal.distributed import multiprocessing
from tests.distributed import continuous_test_utils
from tests.distributed import distributed_utils

CompiledArtifact = torch_tpu_compiled_executable.CompiledArtifact
_SplitCompiledExecutable = split_compiler._SplitCompiledExecutable
_COLLECTIVE_OPS = collective_ops.COLLECTIVE_OPS
SplitCompiler = split_compiler.SplitCompiler
TorchTpuCompiledExecutable = (
    torch_tpu_compiled_executable.TorchTpuCompiledExecutable
)


# pylint: disable=protected-access
def _has_dynamo_p2p_config() -> bool:
  try:
    return hasattr(torch._dynamo.config, "enable_p2p_compilation")
  except KeyError:
    return False


_HAS_P2P_COMPILE = _has_dynamo_p2p_config() and all(
    hasattr(torch.ops._c10d_functional, name) for name in ("isend", "irecv")
)
_HAS_P2P_EXPORT = (
    hasattr(funcol, "isend_inplace")
    and hasattr(funcol, "irecv_inplace")
    and all(
        hasattr(torch.ops._c10d_functional, name) for name in ("isend", "irecv")
    )
)
_HAS_LIST_P2P_OPS = all(
    hasattr(torch.ops._c10d_functional, name)
    for name in ("irecv", "batch_p2p_ops", "wait_tensors")
)


@dataclasses.dataclass(frozen=True)
class CollectiveOpSpec:
  op: torch._ops.OpOverloadPacket
  extra_args_fn: Callable[[int], tuple[Any, ...]]


@dataclasses.dataclass(frozen=True)
class OutCollectiveOpSpec:
  op: torch._ops.OpOverloadPacket
  extra_args_fn: Callable[[int], tuple[Any, ...]]
  input_shape_fn: Callable[[int], tuple[int, ...]]
  out_shape_fn: Callable[[int], tuple[int, ...]]


_SINGLE_TENSOR_COLLECTIVES = (
    CollectiveOpSpec(
        torch.ops._c10d_functional.all_reduce,
        extra_args_fn=lambda ws: ("sum",),
    ),
    CollectiveOpSpec(
        torch.ops._c10d_functional.all_reduce_,
        extra_args_fn=lambda ws: ("sum",),
    ),
    CollectiveOpSpec(
        torch.ops._c10d_functional.reduce_scatter_tensor,
        extra_args_fn=lambda ws: ("sum", ws),
    ),
    CollectiveOpSpec(
        torch.ops._c10d_functional.all_gather_into_tensor,
        extra_args_fn=lambda ws: (ws,),
    ),
    CollectiveOpSpec(
        torch.ops._c10d_functional.broadcast,
        extra_args_fn=lambda ws: (0,),
    ),
    CollectiveOpSpec(
        torch.ops._c10d_functional.broadcast_,
        extra_args_fn=lambda ws: (0,),
    ),
)
_COALESCED_COLLECTIVES = (
    CollectiveOpSpec(
        torch.ops._c10d_functional.all_reduce_coalesced,
        extra_args_fn=lambda ws: ("sum",),
    ),
    CollectiveOpSpec(
        torch.ops._c10d_functional.all_reduce_coalesced_,
        extra_args_fn=lambda ws: ("sum",),
    ),
    CollectiveOpSpec(
        torch.ops._c10d_functional.reduce_scatter_tensor_coalesced,
        extra_args_fn=lambda ws: ("sum", ws),
    ),
    CollectiveOpSpec(
        torch.ops._c10d_functional.all_gather_into_tensor_coalesced,
        extra_args_fn=lambda ws: (ws,),
    ),
)
_OUT_COLLECTIVES = (
    OutCollectiveOpSpec(
        torch.ops._c10d_functional.reduce_scatter_tensor_out,
        extra_args_fn=lambda ws: ("sum", ws),
        input_shape_fn=lambda ws: (ws * 2, 2),
        out_shape_fn=lambda ws: (2, 2),
    ),
    OutCollectiveOpSpec(
        torch.ops._c10d_functional.all_gather_into_tensor_out,
        extra_args_fn=lambda ws: (ws,),
        input_shape_fn=lambda ws: (2, 2),
        out_shape_fn=lambda ws: (ws * 2, 2),
    ),
)
_ALL_TO_ALL_COLLECTIVES = (torch.ops._c10d_functional.all_to_all_single,)
# pylint: enable=protected-access


def stablehlo_instructions_count(mlir: str) -> int:
  # Subtract occurrences of '#stablehlo.' (used for attributes like
  # '#stablehlo.channel_handle') to get the exact instruction count.
  return mlir.count("stablehlo.") - mlir.count("#stablehlo.")


def run_compile_all_reduce_and_serdes_test():
  debugs: list[TpuCompileDebug] = []
  world_size = dist.get_world_size()

  def f(x):
    y = x * 2
    y = y + 5
    dist.all_reduce(y)
    z = y + 3
    return z

  compiled_f = torch.compile(
      f,
      backend="tpu",
      options={"serializable": False, "debug_callback": debugs.append},
  )

  x = torch.ones((2, 2), device="tpu")
  res = compiled_f(x)

  # Expected: (1.0 * 2.0 + 5.0) * world_size + 3.0 = 7.0 * world_size + 3.0
  expected = torch.full((2, 2), 7.0 * world_size + 3.0, device="cpu")
  utils.assert_close(res.cpu(), expected)

  # Verify splitting in backend.
  assert len(debugs[0].compiled_executables) == 1, (
      "Expected 1 compiled executable, got"
      f" {len(debugs[0].compiled_executables)}"
  )

  wrapper = debugs[0].compiled_executables[0]
  assert isinstance(
      wrapper, _SplitCompiledExecutable
  ), f"Expected _SplitCompiledExecutable, got {type(wrapper)}"
  split_gm = wrapper._split_gm

  # The split module partitions the graph into 3 submodules:
  # 1. Compute before collective (x * 2) + 5
  # 2. Collective (all_reduce + wait_tensor)
  # 3. Compute after collective (y + 3)
  children = list(split_gm.children())
  assert (
      len(children) == 3
  ), f"Expected exactly 3 submodules, got {len(children)}"

  for i, child in enumerate(children):
    assert isinstance(child.submod, TorchTpuCompiledExecutable), (
        f"Expected submodule {i} to be TorchTpuCompiledExecutable, got"
        f" {type(child.submod)}"
    )

  all_reduce_graph = children[1]  # We expect the second child to be all_reduce

  assert "stablehlo.all_reduce" in all_reduce_graph.submod.mlir_text, (
      "Expected all_reduce submodule to contain stablehlo.all_reduce, got"
      f" {all_reduce_graph.submod.mlir_text}"
  )

  # We expect the all_reduce submodule to contain 3 StableHLO instructions:
  # 1. stablehlo.all_reduce
  # 2. stablehlo.add (reduction region)
  # 3. stablehlo.return (reduction region)
  assert stablehlo_instructions_count(all_reduce_graph.submod.mlir_text) == 3, (
      "Expected all_reduce submodule to contain 3 StableHLO instructions,"
      f" got {stablehlo_instructions_count(all_reduce_graph.submod.mlir_text)}"
  )

  # Test pickle/unpickle of the split executable.

  serialized_wrapper = pickle.dumps(wrapper)
  deserialized_wrapper = pickle.loads(serialized_wrapper)

  # Run the deserialized executable and verify correctness.
  res_deserialized = deserialized_wrapper(x)
  if isinstance(res_deserialized, (tuple, list)) and len(res_deserialized) == 1:
    res_deserialized = res_deserialized[0]
  utils.assert_close(res_deserialized.cpu(), expected)


def run_compile_no_splits_with_spmd_safe_test():
  debugs: list[TpuCompileDebug] = []
  world_size = dist.get_world_size()

  @torch.tpu.distributed.spmd_safe
  def f(x):
    y = x * 2
    y = y + 5
    dist.all_reduce(y)
    z = y + 3
    return z

  compiled_f = torch.compile(
      f,
      backend="tpu",
      options={"serializable": False, "debug_callback": debugs.append},
  )

  x = torch.ones((2, 2), device="tpu")
  res = compiled_f(x)

  # Expected: (1.0 * 2.0 + 5.0) * world_size + 3.0 = 7.0 * world_size + 3.0
  expected = torch.full((2, 2), 7.0 * world_size + 3.0, device="cpu")
  utils.assert_close(res.cpu(), expected)

  assert len(debugs[0].compiled_executables) == 1, (
      "Expected 1 compiled executable, got"
      f" {len(debugs[0].compiled_executables)}"
  )

  wrapper = debugs[0].compiled_executables[0]
  assert isinstance(
      wrapper, _SplitCompiledExecutable
  ), f"Expected _SplitCompiledExecutable, got {type(wrapper)}"
  assert len(wrapper.compiled_executables) == 1


def _assert_compile_raises_partially_spmd_safe(
    f: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor
) -> None:
  """Asserts that compiling `f` fails because it is partially `spmd_safe`."""
  compiled_f = torch.compile(f, backend="tpu", options={"serializable": False})
  try:
    compiled_f(x)
  except torch._dynamo.exc.BackendCompilerFailed as e:  # pylint: disable=protected-access
    assert "partially annotated with `spmd_safe`" in str(e), e
    assert "split_collective_ops_test.py:" in str(e), e
  else:
    raise AssertionError("Expected a partially spmd_safe graph to raise.")


def run_compile_partial_spmd_safe_test():
  """Tests that an spmd_safe region inside an outer graph raises."""

  @torch.tpu.distributed.spmd_safe
  def safe_fn(x):
    y = x * 2
    dist.all_reduce(y)
    return y + 3

  def outer(x):
    z = safe_fn(torch.neg(x))
    return torch.abs(z)

  _assert_compile_raises_partially_spmd_safe(
      outer, torch.ones((2, 2), device="tpu")
  )


def _compile_and_get_split_children(
    f: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor
) -> tuple[torch.Tensor, list[torch.nn.Module]]:
  """Compiles and runs `f(x)`, returning its result and split submodules."""
  debugs: list[TpuCompileDebug] = []
  compiled_f = torch.compile(
      f,
      backend="tpu",
      options={"serializable": False, "debug_callback": debugs.append},
  )
  result = compiled_f(x)
  assert len(debugs[0].compiled_executables) == 1
  wrapper = debugs[0].compiled_executables[0]
  assert isinstance(wrapper, _SplitCompiledExecutable)
  children = list(wrapper._split_gm.children())
  for child in children:
    assert isinstance(child.submod, TorchTpuCompiledExecutable)
  return result, children


def run_compile_chained_spmd_safe_test():
  """Tests that an spmd_safe region feeding another one stays one submodule."""
  world_size = dist.get_world_size()

  @torch.tpu.distributed.spmd_safe
  def scale_and_reduce(x):
    y = x * 2
    dist.all_reduce(y)
    return y

  @torch.tpu.distributed.spmd_safe
  def shift_and_reduce(x):
    y = x + 1
    dist.all_reduce(y)
    return y

  def f(x):
    return shift_and_reduce(scale_and_reduce(x))

  result, children = _compile_and_get_split_children(
      f, torch.ones((2, 2), device="tpu")
  )

  expected = torch.full(
      (2, 2), world_size * (2.0 * world_size + 1.0), device="cpu"
  )
  utils.assert_close(result.cpu(), expected)
  assert len(children) == 1, f"Expected 1 submodule, got {len(children)}"
  assert children[0].submod.mlir_text.count("stablehlo.all_reduce") == 2


@contextlib.contextmanager
def _record_split_submodule_ops() -> Iterator[list[list[list[str]]]]:
  """Records the ops of each submodule for every graph SplitCompiler splits.

  Yields:
    A list that gains one entry per split graph, in compilation order. Each
    entry lists the `call_function` op names of each submodule, in order.
  """
  recorded = []
  orig_split_module = split_compiler.split_module

  def split_module(*args, **kwargs):
    split_gm = orig_split_module(*args, **kwargs)
    recorded.append([
        [
            str(n.target)
            for n in getattr(split_gm, call.target).graph.nodes
            if n.op == "call_function"
        ]
        for call in split_gm.graph.find_nodes(op="call_module")
    ])
    return split_gm

  with mock.patch.object(split_compiler, "split_module", split_module):
    yield recorded


class _MutateInBackward(torch.autograd.Function):
  """Doubles `x` and increments `buf` in place during backward."""

  @staticmethod
  def forward(ctx, x, buf):
    ctx.save_for_backward(buf)
    return x * 2

  @staticmethod
  def backward(ctx, grad):
    (buf,) = ctx.saved_tensors
    buf.add_(1)
    return grad * 2, None


def run_compile_spmd_safe_backward_input_mutation_test():
  """Tests that a fully spmd_safe graph with a backward buffer mutation is not split."""

  class Module(torch.nn.Module):

    def __init__(self):
      super().__init__()
      self.register_buffer("amax", torch.zeros((2, 2)))

    def forward(self, x):
      y = _MutateInBackward.apply(x, self.amax)
      dist.all_reduce(y)
      return y

  model = Module().to("tpu")
  model.forward = torch.tpu.distributed.spmd_safe(model.forward)
  compiled = torch.compile(
      model, backend="tpu", options={"serializable": False}
  )
  x = torch.ones((2, 2), device="tpu", requires_grad=True)

  with _record_split_submodule_ops() as split_graphs:
    compiled(x).sum().backward()

  assert len(split_graphs) == 2, f"Expected fwd and bwd, got {split_graphs}"
  for graph in split_graphs:
    assert len(graph) == 1, f"Expected 1 submodule, got {graph}"


def run_compile_spmd_safe_cloned_buffer_test():
  """Tests that a fully spmd_safe graph with a cloned mutated buffer is not split."""

  class Module(torch.nn.Module):

    def __init__(self):
      super().__init__()
      self.register_buffer("scale", torch.ones(4))

    def forward(self, x):
      y = x * (self.scale + 1)
      dist.all_reduce(y)
      self.scale.add_(1)
      return y

  model = Module().to("tpu")
  model.forward = torch.tpu.distributed.spmd_safe(model.forward)
  compiled = torch.compile(
      model, backend="tpu", options={"serializable": False}
  )
  x = torch.ones((2, 4), device="tpu", requires_grad=True)

  with _record_split_submodule_ops() as split_graphs:
    compiled(x).sum().backward()

  assert len(split_graphs) == 2, f"Expected fwd and bwd, got {split_graphs}"
  forward = split_graphs[0]
  assert any("aten.clone.default" in ops for ops in forward), forward
  for graph in split_graphs:
    assert len(graph) == 1, f"Expected 1 submodule, got {graph}"


def run_compile_spmd_safe_residual_backward_test():
  """Tests that the backward of a fully spmd_safe graph is not split.

  The backward graph has nodes that AOTAutograd synthesizes without `spmd_safe`
  metadata, e.g. the gradient accumulations of the residual connections.
  """

  world_size = dist.get_world_size()

  class ResidualBlock(torch.nn.Module):

    def __init__(self, all_reduce):
      super().__init__()
      self.all_reduce = all_reduce
      self.w1 = torch.nn.Parameter(torch.full((2, 2), 2.0))
      self.w2 = torch.nn.Parameter(torch.full((2, 2), 3.0))

    def forward(self, x):
      x = x + self.all_reduce(x @ self.w1)
      return x + self.all_reduce(x @ self.w2)

  # All ranks have the same inputs, so all-reducing a value multiplies it by the
  # world size.
  ref_model = ResidualBlock(lambda t: t * world_size)
  ref_x = torch.ones((2, 2), requires_grad=True)
  ref_model(ref_x).sum().backward()

  model = ResidualBlock(
      lambda t: funcol.all_reduce(t, "sum", dist.group.WORLD)
  ).to("tpu")
  model.forward = torch.tpu.distributed.spmd_safe(model.forward)
  compiled = torch.compile(
      model, backend="tpu", options={"serializable": False}
  )
  x = torch.ones((2, 2), device="tpu", requires_grad=True)

  with _record_split_submodule_ops() as split_graphs:
    compiled(x).sum().backward()

  utils.assert_close(x.grad.cpu(), ref_x.grad)
  utils.assert_close(model.w1.grad.cpu(), ref_model.w1.grad)
  utils.assert_close(model.w2.grad.cpu(), ref_model.w2.grad)
  assert len(split_graphs) == 2, f"Expected fwd and bwd, got {split_graphs}"
  for graph in split_graphs:
    assert len(graph) == 1, f"Expected 1 submodule, got {graph}"


def run_compile_two_collectives_test():
  """Test that two collectives are compiled separately."""

  debugs: list[TpuCompileDebug] = []
  world_size = dist.get_world_size()

  def f(x, y):
    dist.all_reduce(x)
    dist.all_reduce(y)
    return x + y + 3

  compiled_f = torch.compile(
      f,
      backend="tpu",
      options={"serializable": False, "debug_callback": debugs.append},
  )

  x = torch.ones((2, 2), device="tpu")
  y = torch.ones((2, 2), device="tpu")
  res = compiled_f(x, y)

  # Expected: (1 * world_size) + (1 * world_size) + 3 = 2 * world_size + 3
  expected = torch.full((2, 2), 2.0 * world_size + 3.0, device="cpu")
  utils.assert_close(res.cpu(), expected)

  assert len(debugs[0].compiled_executables) == 1
  wrapper = debugs[0].compiled_executables[0]
  assert isinstance(wrapper, _SplitCompiledExecutable)

  split_gm = wrapper._split_gm

  all_reduce_submods_count = 0

  for child in split_gm.children():
    submod = child.submod
    assert isinstance(submod, TorchTpuCompiledExecutable)
    mlir = submod.mlir_text

    shlo_count = stablehlo_instructions_count(mlir)
    ar_count = mlir.count("stablehlo.all_reduce")

    assert (
        ar_count <= 1
    ), f"Expected at most 1 all_reduce in submod, got {ar_count}"

    if ar_count == 1:
      # We expect the all_reduce submodule to contain 3 StableHLO instructions:
      # 1. stablehlo.all_reduce
      # 2. stablehlo.add (reduction region)
      # 3. stablehlo.return (reduction region)
      assert shlo_count == 3, (
          "Expected exactly 3 StableHLO instructions for all_reduce submod, got"
          f" {shlo_count}"
      )
      assert mlir.count("stablehlo.add") == 1
      assert mlir.count("stablehlo.return") == 1
      all_reduce_submods_count += 1

  assert (
      all_reduce_submods_count == 2
  ), f"Expected exactly 2 all_reduce submods, got {all_reduce_submods_count}"


class CollectiveModule(torch.nn.Module):

  def __init__(self):
    super().__init__()
    self.parameter = torch.nn.Parameter(torch.ones(2, 2))

  def forward(self, x):
    y = x + self.parameter
    dist.all_reduce(y)
    z = y * 2
    return z


def run_torch_compile_fullgraph_no_break_test():
  debugs: list[TpuCompileDebug] = []
  world_size = dist.get_world_size()
  with torch.device("tpu"):
    model = CollectiveModule()
  compiled_model = torch.compile(
      model,
      backend="tpu",
      fullgraph=True,
      options={"serializable": False, "debug_callback": debugs.append},
  )

  x = torch.ones((2, 2), device="tpu")
  res = compiled_model(x)

  # Expected: ((1.0 + 1.0) * world_size) * 2.0 = 4.0 * world_size
  expected = torch.full((2, 2), 4.0 * world_size, device="cpu")
  utils.assert_close(res.cpu(), expected)

  # Verify splitting in backend.
  assert len(debugs[0].compiled_executables) == 1, (
      "Expected 1 compiled executable, got"
      f" {len(debugs[0].compiled_executables)}"
  )

  wrapper = debugs[0].compiled_executables[0]
  assert isinstance(
      wrapper, _SplitCompiledExecutable
  ), f"Expected _SplitCompiledExecutable, got {type(wrapper)}"
  split_gm = wrapper._split_gm

  # The split module partitions the graph into 3 submodules:
  # 1. Compute before collective (x + parameter)
  # 2. Collective (all_reduce + wait_tensor)
  # 3. Compute after collective (y * 2)
  children = list(split_gm.children())
  assert (
      len(children) == 3
  ), f"Expected exactly 3 submodules, got {len(children)}"


def _check_split_submod(wrapper, op):
  assert isinstance(
      wrapper, _SplitCompiledExecutable
  ), f"Expected _SplitCompiledExecutable, got {type(wrapper)}"
  split_gm = wrapper._split_gm
  children = list(split_gm.children())
  assert (
      len(children) == 3
  ), f"Expected exactly 3 submodules for {op}, got {len(children)}"
  collective_submod = children[1].submod
  assert isinstance(collective_submod, _DummyCompiledExecutable)
  node_ops = [
      getattr(n.target, "overloadpacket", n.target)
      for n in collective_submod.gm.graph.nodes
      if n.op == "call_function"
  ]
  assert (
      op in node_ops
  ), f"Expected {op} in collective submodule, got {node_ops}"
  assert (
      torch.ops._c10d_functional.wait_tensor in node_ops
  ), f"Expected wait_tensor in collective submodule, got {node_ops}"


def _check_single_tensor_op(spec: CollectiveOpSpec):
  world_size = dist.get_world_size()
  group_name = dist._get_process_group_name(dist.group.WORLD)
  extra_args = spec.extra_args_fn(world_size)

  def f(x):
    x = x * 2.0
    work = spec.op(x, *extra_args, group_name)
    return torch.ops._c10d_functional.wait_tensor(work) + 1.0

  x = torch.ones((world_size * 2, 2), device="tpu")
  graph_module = torch.fx.symbolic_trace(f)
  split_compiler_instance = SplitCompiler(DummyBaseCompiler())
  _check_split_submod(split_compiler_instance(graph_module, (x,)), spec.op)


def _check_coalesced_op(spec: CollectiveOpSpec):
  world_size = dist.get_world_size()
  group_name = dist._get_process_group_name(dist.group.WORLD)
  extra_args = spec.extra_args_fn(world_size)

  def f(x, y):
    x = x * 2.0
    y = y * 3.0
    coalesced = spec.op([x, y], *extra_args, group_name)
    x_out = torch.ops._c10d_functional.wait_tensor(coalesced[0])
    y_out = torch.ops._c10d_functional.wait_tensor(coalesced[1])
    return x_out + y_out + 1.0

  x = torch.ones((world_size * 2, 2), device="tpu")
  y = torch.ones((world_size * 2, 2), device="tpu")
  graph_module = torch.fx.symbolic_trace(f)
  split_compiler_instance = SplitCompiler(DummyBaseCompiler())
  _check_split_submod(split_compiler_instance(graph_module, (x, y)), spec.op)


def _check_out_op(spec: OutCollectiveOpSpec):
  world_size = dist.get_world_size()
  group_name = dist._get_process_group_name(dist.group.WORLD)
  extra_args = spec.extra_args_fn(world_size)

  def f(x, out):
    x = x * 2.0
    work = spec.op(x, *extra_args, group_name, out=out)
    return torch.ops._c10d_functional.wait_tensor(work) + 1.0

  x = torch.ones(spec.input_shape_fn(world_size), device="tpu")
  out = torch.empty(spec.out_shape_fn(world_size), device="tpu")
  graph_module = torch.fx.symbolic_trace(f)
  split_compiler_instance = SplitCompiler(DummyBaseCompiler())
  _check_split_submod(split_compiler_instance(graph_module, (x, out)), spec.op)


def _check_all_to_all_op(op: torch._ops.OpOverloadPacket):
  world_size = dist.get_world_size()
  group_name = dist._get_process_group_name(dist.group.WORLD)

  def f(x):
    x = x * 2.0
    splits = [1] * world_size
    work = op(x, splits, splits, group_name)
    return torch.ops._c10d_functional.wait_tensor(work) + 1.0

  x = torch.ones((world_size, 2), device="tpu")
  graph_module = torch.fx.symbolic_trace(f)
  split_compiler_instance = SplitCompiler(DummyBaseCompiler())
  _check_split_submod(split_compiler_instance(graph_module, (x,)), op)


def run_single_tensor_collectives_test():
  # We run a loop over _SINGLE_TENSOR_COLLECTIVES because parametrizing the test
  # fails dues to ops not being pickleable.
  for spec in _SINGLE_TENSOR_COLLECTIVES:
    _check_single_tensor_op(spec)


def run_coalesced_collectives_test():
  # See comment above for why we run a loop instead of parametrizing.
  for spec in _COALESCED_COLLECTIVES:
    _check_coalesced_op(spec)


def run_out_collectives_test():
  # See comment above for why we run a loop instead of parametrizing.
  for spec in _OUT_COLLECTIVES:
    _check_out_op(spec)


def run_all_to_all_collectives_test():
  # See comment above for why we run a loop instead of parametrizing.
  for op in _ALL_TO_ALL_COLLECTIVES:
    _check_all_to_all_op(op)


def run_rank_variable_dead_collective_test():
  debugs: list[TpuCompileDebug] = []
  rank = dist.get_rank()
  world_size = dist.get_world_size()

  def func(x):
    y = x.clone()
    dist.all_reduce(y, dist.ReduceOp.SUM)
    if rank == 0:
      return y
    return x

  x = torch.tensor([1.0], device="tpu")
  compiled_f = torch.compile(
      func,
      backend="tpu",
      options={"serializable": False, "debug_callback": debugs.append},
  )
  actual = compiled_f(x)
  expected = (
      torch.tensor([float(world_size)]) if rank == 0 else torch.tensor([1.0])
  )
  utils.assert_close(actual.cpu(), expected)

  # Verify splitting in backend.
  assert len(debugs[0].compiled_executables) == 1, (
      "Expected 1 compiled executable, got"
      f" {len(debugs[0].compiled_executables)}"
  )

  wrapper = debugs[0].compiled_executables[0]
  assert isinstance(
      wrapper, _SplitCompiledExecutable
  ), f"Expected _SplitCompiledExecutable, got {type(wrapper)}"
  split_gm = wrapper._split_gm

  children = list(split_gm.children())
  if rank == 0:
    # The non-dead rank should have 3 submodules:
    # 1. Clone before collective
    # 2. Collective (all_reduce + wait_tensor)
    # 3. Clone after collective
    assert (
        len(children) == 3
    ), f"Expected exactly 3 submodules for rank 0, got {len(children)}"
  else:
    # The dead ranks should have 2 submodules:
    # 1. Clone before collective
    # 2. Collective (all_reduce + wait_tensor)
    # without the third submodule (clone after collective) as it is dead.
    assert (
        len(children) == 2
    ), f"Expected exactly 2 submodules for rank {rank}, got {len(children)}"

  for i, child in enumerate(children):
    assert isinstance(child.submod, TorchTpuCompiledExecutable), (
        f"Expected submodule {i} to be TorchTpuCompiledExecutable, got"
        f" {type(child.submod)}"
    )

  all_reduce_graph = children[1]  # We expect the second child to be all_reduce

  assert "stablehlo.all_reduce" in all_reduce_graph.submod.mlir_text, (
      "Expected all_reduce submodule to contain stablehlo.all_reduce, got"
      f" {all_reduce_graph.submod.mlir_text}"
  )

  # We expect the all_reduce submodule to contain 3 StableHLO instructions:
  # 1. stablehlo.all_reduce
  # 2. stablehlo.add (reduction region)
  # 3. stablehlo.return (reduction region)
  assert stablehlo_instructions_count(all_reduce_graph.submod.mlir_text) == 3, (
      "Expected all_reduce submodule to contain 3 StableHLO instructions,"
      f" got {stablehlo_instructions_count(all_reduce_graph.submod.mlir_text)}"
  )


class _DummyCompiledExecutable(CompiledArtifact):

  def __init__(self, gm):
    self.gm = gm
    self._updates_default_generator_state = False

  def updates_default_generator_state(self) -> bool:
    return self._updates_default_generator_state

  def __reduce__(self):
    def _unpickle_dummy_compiled_executable(gm):
      return _DummyCompiledExecutable(gm)

    return (_unpickle_dummy_compiled_executable, (self.gm,))

  def __call__(self, *args, **kwargs):
    return self.gm(*args, **kwargs)


class DummyBaseCompiler(compiler.Compiler):

  def __init__(self):
    super().__init__()
    self.compiler_fn = lambda gm, args: gm

  def __call__(self, gm, args, is_fwd=True, module_name=None, **kwargs):
    return _DummyCompiledExecutable(gm)


@contextlib.contextmanager
def _p2p_compile_setup() -> Iterator[tuple[int, int, int, torch.Tensor] | None]:
  """Yields (rank, world_size, peer, x) with enable_p2p_compilation=True."""
  rank = dist.get_rank()
  world_size = dist.get_world_size()
  if world_size < 2 or world_size % 2 != 0:
    yield None
    return
  x = torch.full((2, 4), float(rank + 1), dtype=torch.float32, device="tpu")
  with torch._dynamo.config.patch(enable_p2p_compilation=True):  # pylint: disable=protected-access
    yield (rank, world_size, rank ^ 1, x)


def run_compile_p2p_pairwise_test() -> None:
  """Tests basic pairwise isend/irecv splitting under torch.compile."""
  with _p2p_compile_setup() as setup:
    if setup is None:
      return
    rank, _, peer, x = setup

    def pairwise_fn(inp: torch.Tensor) -> torch.Tensor:
      h = inp * 2.0 + float(rank + 1)
      if rank % 2 == 0:
        req = dist.isend(h, dst=peer, tag=2)
        aux = inp + 3.0
        req.wait()
        return aux
      buf = torch.zeros_like(inp)
      req = dist.irecv(buf, src=peer, tag=2)
      local = inp * 0.5
      recvd = req.wait()
      return recvd + local

    debugs: list[TpuCompileDebug] = []
    compiled_pairwise = torch.compile(
        pairwise_fn,
        backend="tpu",
        fullgraph=True,
        options={"serializable": False, "debug_callback": debugs.append},
    )
    out = compiled_pairwise(x)
    if rank % 2 == 0:
      expected = torch.full(
          (2, 4), float(rank + 1) + 3.0, dtype=torch.float32, device="cpu"
      )
    else:
      sender_h = float(peer + 1) * 2.0 + float(peer + 1)
      expected = torch.full(
          (2, 4),
          sender_h + float(rank + 1) * 0.5,
          dtype=torch.float32,
          device="cpu",
      )
    utils.assert_close(out.cpu(), expected)
    wrapper = debugs[0].compiled_executables[0]
    assert isinstance(wrapper, _SplitCompiledExecutable)
    assert any(
        isinstance(mod, torch.fx.GraphModule)
        for mod in wrapper._split_gm.children()  # pylint: disable=protected-access
    )


def run_compile_p2p_batch_ring_test() -> None:
  """Tests @spmd_safe batch_isend_irecv ring shift through torch.compile."""
  with _p2p_compile_setup() as setup:
    if setup is None:
      return
    rank, world_size, _, x = setup
    next_rank = (rank + 1) % world_size
    prev_rank = (rank - 1) % world_size

    @torch.tpu.distributed.spmd_safe
    def batch_ring_fn(inp: torch.Tensor) -> torch.Tensor:
      send_t = inp + float(rank + 1)
      recv_t = torch.empty_like(inp)
      works = dist.batch_isend_irecv([
          dist.P2POp(dist.isend, send_t, next_rank),
          dist.P2POp(dist.irecv, recv_t, prev_rank),
      ])
      for w in works:
        w.wait()
      return recv_t * 2.0 + 1.0

    compiled_ring = torch.compile(
        batch_ring_fn,
        backend="tpu",
        fullgraph=True,
        options={"serializable": False},
    )
    ring_out = compiled_ring(x)
    expected_ring = torch.full(
        (2, 4),
        (float(prev_rank + 1) * 2.0) * 2.0 + 1.0,
        dtype=torch.float32,
        device="cpu",
    )
    utils.assert_close(ring_out.cpu(), expected_ring)


def run_compile_p2p_const_buffer_module_test() -> None:
  """Tests P2P ops consuming a registered TPU constant buffer."""
  with _p2p_compile_setup() as setup:
    if setup is None:
      return
    rank, _, peer, x = setup

    class _ConstBufP2pMod(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.register_buffer(
            "const_buf",
            torch.full((2, 4), 7.5, dtype=torch.float32, device="tpu"),
        )

      def forward(self, inp: torch.Tensor) -> torch.Tensor:
        if rank % 2 == 0:
          req = dist.isend(self.const_buf, dst=peer, tag=3)
          req.wait()
          return inp + self.const_buf
        buf = torch.zeros_like(inp)
        req = dist.irecv(buf, src=peer, tag=3)
        return req.wait() + inp

    const_out = torch.compile(
        _ConstBufP2pMod().eval(),
        backend="tpu",
        fullgraph=True,
        options={"serializable": False},
    )(x)
    utils.assert_close(
        const_out.cpu(),
        torch.full((2, 4), float(rank + 1) + 7.5, dtype=torch.float32),
    )


def _collect_submod_get_attr_tensors(
    root_gm: torch.fx.GraphModule,
) -> list[torch.Tensor]:
  attrs: list[torch.Tensor] = []
  for sub in root_gm.modules():
    if sub is root_gm or not isinstance(sub, torch.fx.GraphModule):
      continue
    for node in sub.graph.nodes:
      if node.op == "get_attr":
        val = torch.fx.graph_module._get_attr(sub, str(node.target))
        if isinstance(val, torch.Tensor):
          attrs.append(val)
  return attrs


def run_compile_p2p_fx_get_attr_preserved_test() -> None:
  """Tests FX get_attr TPU constant preservation across snapshot offload."""
  with _p2p_compile_setup() as setup:
    if setup is None:
      return
    rank, _, peer, x = setup
    default_pg_name = dist.distributed_c10d._get_default_group().group_name  # pylint: disable=protected-access
    closed_tpu_const = torch.full(
        (2, 4), 7.5, dtype=torch.float32, device="tpu"
    )

    def _p2p_with_get_attr(inp: torch.Tensor) -> torch.Tensor:
      if rank % 2 == 0:
        w = torch.ops._c10d_functional.isend(
            closed_tpu_const, peer, 4, default_pg_name
        )
        torch.ops._c10d_functional.wait_tensor(w)
        return inp + closed_tpu_const
      buf = torch.zeros_like(inp)
      r = torch.ops._c10d_functional.irecv(buf, peer, 4, default_pg_name)
      return torch.ops._c10d_functional.wait_tensor(r) + inp

    traced_gm = proxy_tensor.make_fx(
        _p2p_with_get_attr,
        tracing_mode="fake",
        _allow_non_fake_inputs=True,
    )(x)
    if rank % 2 == 0:
      assert any(
          n.op == "get_attr" for n in traced_gm.graph.nodes
      ), f"Expected get_attr node in make_fx graph: {traced_gm.graph}"
    sc = SplitCompiler(compiler.StaticCompiler())
    split_exec = sc._compile_graph(
        split_compiler._clone_graph_module(traced_gm),
        [x],
        is_fwd=True,
        materialize_collectives=True,
    )

    if rank % 2 == 0:
      submod_tpu_attrs = _collect_submod_get_attr_tensors(split_exec._split_gm)  # pylint: disable=protected-access
      assert submod_tpu_attrs and all(
          t.device.type == "tpu" for t in submod_tpu_attrs
      ), (
          "Expected P2P submodule get_attr constant on TPU, got"
          f" {submod_tpu_attrs}"
      )
    direct_out = split_exec(x)
    utils.assert_close(
        direct_out.cpu(),
        torch.full((2, 4), float(rank + 1) + 7.5, dtype=torch.float32),
    )

    # Simulate DISPATCH_STAGE snapshot offload to CPU followed by `_RecompileFn`
    # restoring non-embedded P2P `get_attr` constants back to TPU.
    snapshot_gm = split_compiler._clone_graph_module(traced_gm)
    orig_attr_devices = split_compiler._move_constants_to_cpu(snapshot_gm)
    if rank % 2 == 0:
      assert orig_attr_devices, "Expected TPU get_attr constant to be offloaded"
    recompile_fn = split_compiler._RecompileFn(
        sc,
        split_compiler._SnapshotState(
            snapshot_gm,
            [x],
            is_fwd=True,
            module_name=None,
            original_attr_devices=orig_attr_devices,
        ),
    )
    recompiled_exec = recompile_fn()
    if rank % 2 == 0:
      recompiled_tpu_attrs = _collect_submod_get_attr_tensors(
          recompiled_exec._split_gm  # pylint: disable=protected-access
      )
      assert recompiled_tpu_attrs and all(
          t.device.type == "tpu" for t in recompiled_tpu_attrs
      ), (
          "Expected recompiled P2P submodule get_attr constant on TPU, got"
          f" {recompiled_tpu_attrs}"
      )
    recompiled_out = recompiled_exec(x)
    utils.assert_close(
        recompiled_out.cpu(),
        torch.full((2, 4), float(rank + 1) + 7.5, dtype=torch.float32),
    )


def run_compile_p2p_ordered_sends_test() -> None:
  """Tests consecutive P2P launches with the same (peer, tag) preserve order."""
  with _p2p_compile_setup() as setup:
    if setup is None:
      return
    rank, _, peer, x = setup
    y = torch.full((2, 4), float(rank + 101), dtype=torch.float32, device="tpu")

    def ordered_sends_fn(
        a_in: torch.Tensor, b_in: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
      if rank % 2 == 0:
        h = a_in * 2.0
        r1 = dist.isend(h, dst=peer, tag=10)
        r2 = dist.isend(b_in, dst=peer, tag=10)
        r1.wait()
        r2.wait()
        return h, b_in
      buf1 = torch.zeros_like(a_in)
      buf2 = torch.zeros_like(b_in)
      r1 = dist.irecv(buf1, src=peer, tag=10)
      r2 = dist.irecv(buf2, src=peer, tag=10)
      return r1.wait(), r2.wait()

    o1, o2 = torch.compile(
        ordered_sends_fn,
        backend="tpu",
        fullgraph=True,
        options={"serializable": False},
    )(x, y)
    if rank % 2 == 1:
      utils.assert_close(
          o1.cpu(),
          torch.full((2, 4), float(peer + 1) * 2.0, dtype=torch.float32),
      )
      utils.assert_close(
          o2.cpu(),
          torch.full((2, 4), float(peer + 101), dtype=torch.float32),
      )


def run_compile_p2p_after_spmd_safe_collective_test() -> None:
  """Tests placeholder-fed P2P does not hoist ahead of @spmd_safe collective."""
  with _p2p_compile_setup() as setup:
    if setup is None:
      return
    rank, world_size, peer, x = setup

    @torch.tpu.distributed.spmd_safe
    def spmd_then_p2p_fn(inp: torch.Tensor) -> torch.Tensor:
      c = inp + 1.0
      dist.all_reduce(c)
      if rank % 2 == 0:
        req = dist.isend(inp, dst=peer, tag=11)
        req.wait()
        return c
      buf = torch.zeros_like(inp)
      req = dist.irecv(buf, src=peer, tag=11)
      return c + req.wait()

    spmd_p2p_out = torch.compile(
        spmd_then_p2p_fn,
        backend="tpu",
        fullgraph=True,
        options={"serializable": False},
    )(x)
    reduced_val = sum(float(r + 2) for r in range(world_size))
    expected_spmd_p2p = (
        reduced_val if rank % 2 == 0 else reduced_val + float(peer + 1)
    )
    utils.assert_close(
        spmd_p2p_out.cpu(),
        torch.full((2, 4), expected_spmd_p2p, dtype=torch.float32),
    )


def run_compile_p2p_preposted_overlap_test() -> None:
  """Tests pre-posted irecv overlap does not hoist r1 wait ahead of s0."""
  with _p2p_compile_setup() as setup:
    if setup is None:
      return
    rank, _, peer, x = setup
    default_pg_name = dist.distributed_c10d._get_default_group().group_name  # pylint: disable=protected-access

    # Use functional irecv/wait_tensor directly so AOTAutograd does not eagerly
    # insert a wait right after irecv via AsyncCollectiveTensor.
    def preposted_overlap_fn(inp: torch.Tensor) -> torch.Tensor:
      if rank % 2 == 1:
        buf0 = torch.zeros_like(inp)
        buf1 = torch.zeros_like(inp)
        r0 = torch.ops._c10d_functional.irecv(buf0, peer, 20, default_pg_name)
        r1 = torch.ops._c10d_functional.irecv(buf1, peer, 21, default_pg_name)
        a = torch.ops._c10d_functional.wait_tensor(r0)
        s0 = dist.isend(a + 1.0, dst=peer, tag=22)
        s0.wait()
        b = torch.ops._c10d_functional.wait_tensor(r1)
        return a + b
      s_first = dist.isend(inp, dst=peer, tag=20)
      s_first.wait()
      ack_buf = torch.zeros_like(inp)
      r_ack = dist.irecv(ack_buf, src=peer, tag=22)
      ack = r_ack.wait()
      s_second = dist.isend(ack * 3.0, dst=peer, tag=21)
      s_second.wait()
      return ack

    overlap_out = torch.compile(
        preposted_overlap_fn,
        backend="tpu",
        fullgraph=True,
        options={"serializable": False},
    )(x)
    if rank % 2 == 1:
      p_val = float(peer + 1)
      utils.assert_close(
          overlap_out.cpu(),
          torch.full((2, 4), p_val + (p_val + 1.0) * 3.0, dtype=torch.float32),
      )
    else:
      utils.assert_close(
          overlap_out.cpu(),
          torch.full((2, 4), float(rank + 1) + 1.0, dtype=torch.float32),
      )


class SplitCollectiveOpsTest(continuous_test_utils.TpuMultiProcContinuousTest):
  world_size = distributed_utils.get_tpu_device_count()

  def test_compile_all_reduce_and_serdes(self):
    run_compile_all_reduce_and_serdes_test()

  def test_compile_no_splits_with_spmd_safe(self):
    run_compile_no_splits_with_spmd_safe_test()

  def test_compile_partial_spmd_safe(self):
    run_compile_partial_spmd_safe_test()

  def test_compile_chained_spmd_safe(self):
    run_compile_chained_spmd_safe_test()

  def test_compile_spmd_safe_backward_input_mutation(self):
    run_compile_spmd_safe_backward_input_mutation_test()

  def test_compile_spmd_safe_cloned_buffer(self):
    run_compile_spmd_safe_cloned_buffer_test()

  def test_compile_spmd_safe_residual_backward(self):
    run_compile_spmd_safe_residual_backward_test()

  def test_compile_two_collectives(self):
    run_compile_two_collectives_test()

  def test_torch_compile_fullgraph_no_break(self):
    run_torch_compile_fullgraph_no_break_test()

  def test_compile_single_tensor_collectives(self):
    run_single_tensor_collectives_test()

  def test_compile_coalesced_collectives(self):
    run_coalesced_collectives_test()

  def test_compile_out_collectives(self):
    run_out_collectives_test()

  def test_compile_all_to_all_collectives(self):
    run_all_to_all_collectives_test()

  def test_collective_ops_tuple_equality(self):
    all_grouped_ops = (
        tuple(spec.op for spec in _SINGLE_TENSOR_COLLECTIVES)
        + tuple(spec.op for spec in _COALESCED_COLLECTIVES)
        + tuple(spec.op for spec in _OUT_COLLECTIVES)
        + _ALL_TO_ALL_COLLECTIVES
    )
    self.assertEqual(set(all_grouped_ops), set(_COLLECTIVE_OPS))
    self.assertLen(all_grouped_ops, len(_COLLECTIVE_OPS))

  def test_rank_variable_dead_collective(self):
    run_rank_variable_dead_collective_test()

  @unittest.skipUnless(
      _HAS_P2P_COMPILE, "PyTorch P2P compilation support is unavailable"
  )
  def test_compile_p2p_pairwise(self):
    run_compile_p2p_pairwise_test()

  @unittest.skipUnless(
      _HAS_P2P_COMPILE, "PyTorch P2P compilation support is unavailable"
  )
  def test_compile_p2p_batch_ring(self):
    run_compile_p2p_batch_ring_test()

  @unittest.skipUnless(
      _HAS_P2P_COMPILE, "PyTorch P2P compilation support is unavailable"
  )
  def test_compile_p2p_const_buffer_module(self):
    run_compile_p2p_const_buffer_module_test()

  @unittest.skipUnless(
      _HAS_P2P_COMPILE, "PyTorch P2P compilation support is unavailable"
  )
  def test_compile_p2p_fx_get_attr_preserved(self):
    run_compile_p2p_fx_get_attr_preserved_test()

  @unittest.skipUnless(
      _HAS_P2P_COMPILE, "PyTorch P2P compilation support is unavailable"
  )
  def test_compile_p2p_ordered_sends(self):
    run_compile_p2p_ordered_sends_test()

  @unittest.skipUnless(
      _HAS_P2P_COMPILE, "PyTorch P2P compilation support is unavailable"
  )
  def test_compile_p2p_after_spmd_safe_collective(self):
    run_compile_p2p_after_spmd_safe_collective_test()

  @unittest.skipUnless(
      _HAS_P2P_COMPILE, "PyTorch P2P compilation support is unavailable"
  )
  def test_compile_p2p_preposted_overlap(self):
    run_compile_p2p_preposted_overlap_test()

  @unittest.skipUnless(
      _HAS_P2P_EXPORT, "PyTorch P2P functional export ops are unavailable"
  )
  def test_p2p_export_shim_idempotent_and_normalizes_none(self):
    # Calling install_p2p_export_shim() repeatedly must be idempotent.
    collective_ops.install_p2p_export_shim()
    isend_before = funcol.isend_inplace
    irecv_before = funcol.irecv_inplace
    collective_ops.install_p2p_export_shim()
    self.assertIs(funcol.isend_inplace, isend_before)
    self.assertIs(funcol.irecv_inplace, irecv_before)
    self.assertTrue(getattr(funcol.isend_inplace, "_tt_p2p_shim", False))
    self.assertTrue(getattr(funcol.irecv_inplace, "_tt_p2p_shim", False))

    # Non-strict torch.export.export of dist.isend / dist.irecv passes
    # group_dst=None / group_src=None; verify the shim normalizes them to -1.
    class _SendMod(torch.nn.Module):

      def forward(self, t: torch.Tensor) -> torch.Tensor:
        dist.isend(t, dst=1, tag=7)
        return t + 1.0

    class _RecvMod(torch.nn.Module):

      def forward(self, t: torch.Tensor) -> torch.Tensor:
        buf = torch.zeros_like(t)
        recvd = dist.irecv(buf, src=0, tag=7)
        return recvd + t

    sample = torch.ones((2, 4), dtype=torch.float32)
    ep_send = torch.export.export(_SendMod(), (sample,), strict=False)
    ep_recv = torch.export.export(_RecvMod(), (sample,), strict=False)
    send_nodes = [
        n
        for n in ep_send.graph.nodes
        if n.op == "call_function" and collective_ops.is_p2p_op(n.target)
    ]
    recv_nodes = [
        n
        for n in ep_recv.graph.nodes
        if n.op == "call_function" and collective_ops.is_p2p_op(n.target)
    ]
    self.assertLen(send_nodes, 1)
    self.assertLen(recv_nodes, 1)
    self.assertEqual(send_nodes[0].args[1], 1)
    self.assertEqual(send_nodes[0].args[2], 7)
    self.assertEqual(recv_nodes[0].args[1], 0)
    self.assertEqual(recv_nodes[0].args[2], 7)

  @unittest.skipUnless(
      _HAS_LIST_P2P_OPS, "PyTorch list P2P functional ops are unavailable"
  )
  def test_p2p_getitem_and_spmd_safe_narrowing(self):
    # Only list-returning P2P ops (`batch_p2p_ops` and P2P `wait_tensors`) with
    # an integer index count as P2P unpack getitems; tensor indexing on
    # single-tensor `isend`/`irecv`/`wait_tensor` must stay a compute op.
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    idx = graph.placeholder("idx")
    safe_meta = {"custom": {spmd_util.SPMD_SAFE_METADATA_KEY: True}}

    irecv = graph.call_function(
        torch.ops._c10d_functional.irecv.default, (x, 0, 1, "pg")
    )
    irecv.meta = dict(safe_meta)
    wait_single = graph.call_function(
        torch.ops._c10d_functional.wait_tensor.default, (irecv,)
    )
    # Explicit `wait_tensor` outside `@spmd_safe` must not be auto-marked safe.
    gi_irecv = graph.call_function(operator.getitem, (irecv, 0))
    gi_wait_single = graph.call_function(operator.getitem, (wait_single, 0))

    batch_safe = graph.call_function(
        torch.ops._c10d_functional.batch_p2p_ops.default,
        (["irecv"], [0], [1], [x], "pg"),
    )
    batch_safe.meta = dict(safe_meta)
    batch_unsafe = graph.call_function(
        torch.ops._c10d_functional.batch_p2p_ops.default,
        (["irecv"], [0], [2], [x], "pg"),
    )
    gi_batch_int = graph.call_function(operator.getitem, (batch_safe, 0))
    gi_batch_bool = graph.call_function(operator.getitem, (batch_safe, True))
    gi_batch_node = graph.call_function(operator.getitem, (batch_safe, idx))
    gi_batch_unsafe = graph.call_function(operator.getitem, (batch_unsafe, 0))

    wait_safe = graph.call_function(
        torch.ops._c10d_functional.wait_tensors.default, ([gi_batch_int],)
    )
    gi_wait_safe = graph.call_function(operator.getitem, (wait_safe, 0))
    wait_mixed_safe = graph.call_function(
        torch.ops._c10d_functional.wait_tensors.default,
        ([gi_batch_int, gi_batch_unsafe],),
    )
    graph.output((gi_wait_safe, gi_wait_single, gi_irecv, wait_mixed_safe))
    gm = torch.fx.GraphModule(torch.nn.Module(), graph)

    self.assertFalse(collective_ops.is_p2p_getitem_node(gi_irecv))
    self.assertFalse(collective_ops.is_p2p_getitem_node(gi_wait_single))
    self.assertFalse(collective_ops.is_p2p_getitem_node(gi_batch_bool))
    self.assertFalse(collective_ops.is_p2p_getitem_node(gi_batch_node))
    self.assertTrue(collective_ops.is_p2p_getitem_node(gi_batch_int))
    self.assertTrue(collective_ops.is_p2p_getitem_node(gi_wait_safe))

    safe_ops, unsafe_ops = spmd_util.collect_spmd_safe_ops(gm)
    self.assertIn(wait_safe, safe_ops)
    self.assertIn(gi_wait_safe, safe_ops)
    self.assertIn(wait_single, unsafe_ops)
    self.assertIn(gi_wait_single, unsafe_ops)
    self.assertIn(wait_mixed_safe, unsafe_ops)

  def test_collect_spmd_safe_ops_dotted_subgraph(self):
    safe_meta = {"custom": {spmd_util.SPMD_SAFE_METADATA_KEY: True}}

    def _make_branch(annotate_inner: bool):
      g = torch.fx.Graph()
      bx = g.placeholder("x")
      op = g.call_function(torch.ops.aten.add.Tensor, (bx, bx))
      if annotate_inner:
        op.meta = dict(safe_meta)
      g.output(op)
      return torch.fx.GraphModule(torch.nn.Module(), g), op

    def _build_outer(false_annotated: bool):
      true_gm, true_op = _make_branch(True)
      false_gm, false_op = _make_branch(false_annotated)
      branches = torch.nn.Module()
      branches.true_fn = true_gm
      branches.false_fn = false_gm
      root = torch.nn.Module()
      root.branches = branches

      outer_g = torch.fx.Graph()
      p_pred = outer_g.placeholder("pred")
      p_x = outer_g.placeholder("x")
      g_true = outer_g.get_attr("branches.true_fn")
      g_false = outer_g.get_attr("branches.false_fn")
      # Deliberately leave the higher-order `cond` wrapper unannotated.
      cond_out = outer_g.call_function(
          torch.ops.higher_order.cond, (p_pred, g_true, g_false, (p_x,))
      )
      outer_g.output(cond_out)
      return torch.fx.GraphModule(root, outer_g), true_op, false_op

    safe_gm, safe_true_op, safe_false_op = _build_outer(false_annotated=True)
    safe_ops, unsafe_ops = spmd_util.collect_spmd_safe_ops(safe_gm)
    self.assertCountEqual(safe_ops, [safe_true_op, safe_false_op])
    self.assertEmpty(unsafe_ops)

    mixed_gm, mixed_true_op, mixed_false_op = _build_outer(
        false_annotated=False
    )
    safe_ops, unsafe_ops = spmd_util.collect_spmd_safe_ops(mixed_gm)
    self.assertEqual(safe_ops, [mixed_true_op])
    self.assertEqual(unsafe_ops, [mixed_false_op])

  def test_collective_ops_import_without_optional_p2p_or_wait_tensors(self):
    minimal_c10d = types.SimpleNamespace(**{
        name: getattr(torch.ops._c10d_functional, name)
        for name in (
            "all_reduce",
            "all_reduce_",
            "all_reduce_coalesced",
            "all_reduce_coalesced_",
            "all_gather_into_tensor",
            "all_gather_into_tensor_out",
            "all_gather_into_tensor_coalesced",
            "reduce_scatter_tensor",
            "reduce_scatter_tensor_out",
            "reduce_scatter_tensor_coalesced",
            "all_to_all_single",
            "broadcast",
            "broadcast_",
            "wait_tensor",
        )
    })
    try:
      with mock.patch.object(torch.ops, "_c10d_functional", minimal_c10d):
        reloaded = importlib.reload(collective_ops)
        self.assertIsNone(reloaded._WAIT_TENSORS_OP)
        self.assertEqual(reloaded._P2P_OPS, ())
        self.assertEqual(reloaded._LIST_P2P_OPS, ())
        self.assertFalse(reloaded.is_wait_tensors_op(None))
        self.assertFalse(reloaded.is_wait_tensors_op(minimal_c10d.wait_tensor))
        self.assertTrue(reloaded.is_wait_tensor_op(minimal_c10d.wait_tensor))
        self.assertFalse(reloaded.is_p2p_op(minimal_c10d.wait_tensor))
        with mock.patch.object(reloaded, "fc", types.SimpleNamespace()):
          reloaded.install_p2p_export_shim()
    finally:
      importlib.reload(collective_ops)


if __name__ == "__main__":
  multiprocessing.handle_test_main(absltest.main)
