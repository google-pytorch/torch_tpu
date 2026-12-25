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

"""Compiler split functionality for TorchTPU.

This module contains the logic for splitting a GraphModule on collective
operations and device boundaries, compiling its TPU submodules, and running its
CPU submodules eagerly.
"""

from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, MutableMapping, Sequence, Set
import contextlib
import copy
import dataclasses
import enum
import functools
import operator
import pickle
import threading
from typing import Any, ClassVar

from absl import logging
import torch
from torch import _guards
from torch._dynamo.utils import detect_fake_mode
from torch._functorch._aot_autograd import descriptors as _aot_descriptors
from torch._inductor.utils import InputType
from torch._logging import LazyString
from torch._subclasses.fake_tensor import FakeTensor
from torch._subclasses.fake_tensor import FakeTensorMode
from torch._subclasses.fake_tensor import unset_fake_temporarily
import torch.distributed as dist
from torch.export.unflatten import _assign_attr
from torch.export.unflatten import _AttrKind
from torch.fx import _graph_pickler
from torch.fx.experimental import symbolic_shapes
from torch.fx.passes import graph_transform_observer
from torch.fx.passes import shape_prop
from torch.fx.passes.split_module import split_module
from torch.utils import _pytree as pytree
from torch_tpu._internal import env
from torch_tpu._internal import errors as tt_errors
from torch_tpu._internal.compile import compiler
from torch_tpu._internal.compile import torch_tpu_compiled_executable
from torch_tpu._internal.compile import tpu_torch_compile
from torch_tpu._internal.compile.dynamic import layout_utils
from torch_tpu._internal.compile.dynamic import view_decomposition
from torch_tpu._internal.compile.fx_passes import clone_mutated_returned_placeholders
from torch_tpu._internal.compile.fx_passes import force_collectives_output
from torch_tpu._internal.compile.fx_passes import mark_embedded_constants
from torch_tpu._internal.compile.fx_passes import propagate_symints
from torch_tpu._internal.compile.fx_passes import reorder_symints
from torch_tpu._internal.compile.fx_passes import rewrite_views_to_reshape
from torch_tpu._internal.compile.fx_passes import sink_get_attr_constants
from torch_tpu._internal.distributed import collective_ops
from torch_tpu._internal.distributed import handshake
from torch_tpu._internal.distributed import process_group_utils
from torch_tpu._internal.distributed import spmd_util
from torch_tpu._internal.utils import fx_utils

ProcessGroupId = handshake.ProcessGroupId
RankCollectiveCounts = handshake.RankCollectiveCounts
AsyncCompiledArtifact = torch_tpu_compiled_executable.AsyncCompiledArtifact
CollectiveHandshakeRequest = handshake.CollectiveHandshakeRequest
CompiledArtifact = torch_tpu_compiled_executable.CompiledArtifact
TorchTpuCompiledExecutable = (
    torch_tpu_compiled_executable.TorchTpuCompiledExecutable
)
Handshake = handshake.Handshake

# We define a per process global collective count to keep track of the
# collectives that have been submitted to the split compiler. This is used to
# determine if a handshake is needed and to submit the handshake message.
_RANK_COLLECTIVE_COUNTS: RankCollectiveCounts = RankCollectiveCounts()
_RANK_COLLECTIVE_COUNTS_LOCK = threading.Lock()
_WHILE_LOOP_TARGETS = (
    torch.ops.higher_order.while_loop,
    torch.ops.higher_order.while_loop_stack_output,
)


def _submit_handshake(
    executable_unique_identifier: str,
    pg_to_num_collectives: Mapping[ProcessGroupId, int],
    graph_module_str: str | None = None,
) -> bool:
  """Submits a handshake message across participating ranks.

  Args:
    executable_unique_identifier: The unique identifier of the executable.
    pg_to_num_collectives: The mapping of ProcessGroupId to collective counts.
    graph_module_str: The graph module string representation, for logging
      purposes.

  Returns True if all ranks match.
  """
  assert (
      dist.is_initialized()
  ), "Distributed backend must be initialized when submitting a handshake."

  with torch.profiler.record_function("split_compiler._submit_handshake"):
    with _RANK_COLLECTIVE_COUNTS_LOCK:
      _RANK_COLLECTIVE_COUNTS.increment_pg_collective_counts(
          pg_to_num_collectives
      )
      pg_collective_counts = _RANK_COLLECTIVE_COUNTS.snapshot()

    rank = dist.get_rank()

    msg = CollectiveHandshakeRequest(
        pg_collective_counts=pg_collective_counts,
        executable_unique_identifier=executable_unique_identifier,
        rank=rank,
    )
    result = Handshake().submit(msg)

    if result:
      logging.info(
          "Handshake succeeded for rank %d with executable unique identifier"
          " %s and pg_to_num_collectives %s",
          rank,
          executable_unique_identifier,
          pg_to_num_collectives,
      )
    else:
      logging.warning(
          "Handshake failed for rank %d with executable unique identifier %s"
          " and pg_to_num_collectives %s",
          rank,
          executable_unique_identifier,
          pg_to_num_collectives,
      )
      if graph_module_str:
        logging.warning(
            "Handshake failed on rank %d for graph module:\n"
            "--- [BEGIN GRAPH MODULE: %s] ---\n"
            "%s\n"
            "--- [END GRAPH MODULE: %s] ---",
            rank,
            executable_unique_identifier,
            graph_module_str,
            executable_unique_identifier,
        )

    return result


def _get_unique_wait_tensor_producer(
    node: torch.fx.Node,
) -> torch.fx.Node:
  """Returns the unique wait tensor producer node if it exists.

  If the wait_tensor consumer is separated from its collective producer by
  coalesced operations (operator.getitem) this function traverses up to return
  the collective node.

  Args:
    node: The wait_tensor node to find the producer for.

  Returns:
    The unique wait tensor producer node which HAS TO BE a collective node.
  Raises:
    ValueError: When:
    - the node is not a wait_tensor node
    - the node does not have exactly one argument
    - the argument is not a call_function node
    - the argument is not a collective node
  """

  if (
      getattr(node.target, "overloadpacket", node.target)
      != torch.ops._c10d_functional.wait_tensor  # pylint: disable=protected-access
  ):
    raise ValueError(f"Expected wait_tensor for node, got {node}")

  if len(node.args) != 1:
    raise ValueError(
        f"Expected exactly one argument for wait_tensor, got {len(node.args)}"
    )
  producer = node.args[0]
  # Move up the graph through getitem nodes.
  while (
      isinstance(producer, torch.fx.Node)
      and producer.op == "call_function"
      and (
          producer.target == operator.getitem
          or getattr(producer.target, "__name__", "") == "getitem"
      )
  ):
    if len(producer.args) == 0:
      break
    producer = producer.args[0]

  if not isinstance(producer, torch.fx.Node):
    raise ValueError(
        f"Expected node for wait_tensor producer, got {type(producer)}"
    )

  if producer.op != "call_function":
    raise ValueError(
        f"Expected call_function for wait_tensor producer, got {producer.op}"
    )
  if not collective_ops.is_collective_op(producer.target):
    raise ValueError(
        f"Expected collective for wait_tensor producer, got {producer.target}"
    )
  return producer


def _is_getitem_of_collective(node: torch.fx.Node) -> bool:
  """Checks whether node is a getitem extracting from a collective."""
  if node.op != "call_function" or not (
      node.target == operator.getitem
      or getattr(node.target, "__name__", "") == "getitem"
  ):
    return False
  if len(node.args) == 0 or not isinstance(node.args[0], torch.fx.Node):
    return False
  curr = node.args[0]
  while (
      isinstance(curr, torch.fx.Node)
      and curr.op == "call_function"
      and (
          curr.target == operator.getitem
          or getattr(curr.target, "__name__", "") == "getitem"
      )
  ):
    if len(curr.args) == 0:
      break
    curr = curr.args[0]
  if isinstance(curr, torch.fx.Node) and collective_ops.is_collective_op(
      curr.target
  ):
    return True
  return False


def _collect_namedtuple_types(
    arg: Any, seen: MutableMapping[type[tuple[Any, ...]], None]
) -> None:
  """Recursively collects namedtuple types from an FX node argument."""
  if isinstance(arg, tuple) and hasattr(arg, "_fields"):
    seen.setdefault(type(arg), None)
    for elem in arg:
      _collect_namedtuple_types(elem, seen)
  elif isinstance(arg, (tuple, list)):
    for elem in arg:
      _collect_namedtuple_types(elem, seen)
  elif isinstance(arg, dict):
    for elem in arg.values():
      _collect_namedtuple_types(elem, seen)


class _NamedtupleAdditionalGlobals:
  """Picklable `CodeGen.additional_globals` callable for namedtuple outputs."""

  def __init__(
      self,
      orig_fn: Callable[[], list[tuple[str, Any]]] | None,
      extra_globals: list[tuple[str, Any]],
  ):
    self.orig_fn = orig_fn
    self.extra_globals = extra_globals

  def __call__(self) -> list[tuple[str, Any]]:
    base = list(self.orig_fn()) if self.orig_fn is not None else []
    return base + self.extra_globals


# TODO: b/576283069 - Remove once minimum OSS PyTorch is >= 2.12.0.
def _register_output_namedtuple_globals(gm: torch.fx.GraphModule) -> None:
  """Registers namedtuple output types in the FX graph's codegen globals.

  In PyTorch < 2.12, `torch.fx.graph.CodeGen.generate_output` formats
  namedtuple outputs using `repr(output_args)` (e.g.
  `return Single(sum=submod_0)`) without registering the namedtuple class in
  `PythonCode.globals`, which raises a `NameError` at runtime when the
  namedtuple class is not in global scope.
  """
  namedtuple_types: dict[type[Any], None] = {}
  for node in gm.graph.find_nodes(op="output"):
    _collect_namedtuple_types(node.args, namedtuple_types)
  if not namedtuple_types:
    return

  codegen = gm.graph._codegen  # pylint: disable=protected-access
  orig_additional_globals = codegen.__dict__.get("additional_globals")
  if isinstance(orig_additional_globals, _NamedtupleAdditionalGlobals):
    orig_additional_globals = orig_additional_globals.orig_fn
  elif (
      orig_additional_globals is None
      and type(codegen).additional_globals
      is not torch.fx.graph.CodeGen.additional_globals
  ):
    orig_additional_globals = functools.partial(
        type(codegen).additional_globals, codegen
    )
  extra_globals = [(cls.__name__, cls) for cls in namedtuple_types]
  codegen.additional_globals = _NamedtupleAdditionalGlobals(
      orig_additional_globals, extra_globals
  )


class _Device(enum.StrEnum):
  """Execution domain for a partitioned FX node."""

  CPU = "cpu"
  TPU = "tpu"
  EAGER_TPU = "eager_tpu"


@functools.total_ordering
@dataclasses.dataclass(frozen=True)
class _Stage:
  """Execution domain of a partitioned submodule.

  Attributes:
    ORDER: The order in which stages repeat.
    device: Execution domain of the submodule (`CPU`, compiled `TPU`, or
      `EAGER_TPU`).
  """

  ORDER: ClassVar[tuple[_Device, ...]] = (
      _Device.CPU,
      _Device.TPU,
      _Device.EAGER_TPU,
  )

  device: _Device = _Device.CPU

  def __lt__(self, other: object) -> bool:
    if not isinstance(other, _Stage):
      return NotImplemented
    return self.ORDER.index(self.device) < self.ORDER.index(other.device)

  @property
  def is_cpu(self) -> bool:
    """Returns whether this stage runs eagerly on CPU."""
    return self.device == _Device.CPU

  @property
  def is_tpu(self) -> bool:
    """Returns whether this stage is compiled for TPU."""
    return self.device == _Device.TPU


@dataclasses.dataclass(frozen=True, order=True)
class _ScheduledStage:
  """A slot in the repeating sequence `CPU, TPU, EAGER_TPU, ...`.

  This is a helper class for deciding on the partitioning of nodes based on
  their device placement.

  Each node goes in the earliest slot of its kind that doesn't come before any
  of its inputs slots.
  For example, in:
  `x.neg() -> y.item() -> z.abs()`
  - `neg` goes in slot `(0, TPU)`
  - `item` in `(1, CPU)`
  - `abs` in `(1, TPU)`

  Attributes:
    generation: Monotonic pass counter through `_Stage.ORDER`.
    stage: The `_Stage` executed in this pass.
  """

  generation: int = 0
  stage: _Stage = dataclasses.field(default_factory=_Stage)

  @classmethod
  def after(
      cls, input_stages: Iterable["_ScheduledStage"]
  ) -> "_ScheduledStage":
    """Returns the latest scheduled stage among `input_stages`.

    Args:
      input_stages: Scheduled stages of a node's DAG inputs.

    Returns:
      The maximum `_ScheduledStage` in `input_stages`, or the initial
      `(generation=0, CPU)` stage when `input_stages` is empty.
    """
    return max(input_stages, default=cls())

  def advance_to(self, target: _Stage) -> "_ScheduledStage":
    """Advances to the earliest `_ScheduledStage` >= `self` matching `target`.

    For example, starting from `_ScheduledStage(0, _Stage(_Device.CPU))`:
      - `advance_to(_Stage(_Device.TPU))` -> `(generation=0, TPU)`
      - `advance_to(_Stage(_Device.CPU))` -> `(generation=1, CPU)`

    Args:
      target: Desired execution `_Stage` for the node.

    Returns:
      The earliest `_ScheduledStage` at or after `self` with `stage == target`.
    """
    if target == self.stage:
      return self
    # If we are staying in the same stage, we don't advance the generation.
    generation = self.generation + (1 if target < self.stage else 0)
    return _ScheduledStage(generation=generation, stage=target)

  @property
  def is_cpu(self) -> bool:
    """Returns whether this scheduled stage runs eagerly on CPU."""
    return self.stage.is_cpu

  @property
  def is_tpu(self) -> bool:
    """Returns whether this scheduled stage is compiled for TPU."""
    return self.stage.is_tpu


def _free_unbacked_symbols(val: Any) -> Set[Any]:
  """Returns the unbacked sympy symbols in `val`."""
  return symbolic_shapes.free_unbacked_symbols([
      x
      for x in pytree.tree_leaves(val)
      if isinstance(
          x, (torch.Tensor, torch.SymInt, torch.SymFloat, torch.SymBool)
      )
  ])


# Ops with these tags are never constant expressions, even if all their inputs
# are constants: tracing them into a TPU program would change their random
# stream or require concrete input values.
_NON_CONSTANT_OP_TAGS = frozenset({
    torch.Tag.nondeterministic_seeded,
    torch.Tag.data_dependent_output,
    torch.Tag.dynamic_output_shape,
})


@dataclasses.dataclass(frozen=True)
class _SubgraphOpInfo:
  """Aggregated operator tags and internal RNG devices for a subgraph."""

  tags: frozenset[Any]
  rng_devices: frozenset[str | None]


def _node_subgraph_op_info(
    module: torch.fx.GraphModule | None,
    node: torch.fx.Node,
    cache: MutableMapping[torch.fx.GraphModule, _SubgraphOpInfo],
) -> _SubgraphOpInfo:
  """Returns op tags and RNG devices across `node` and its nested subgraphs.

  Args:
    module: Owning `GraphModule` for resolving nested subgraphs, or `None` to
      inspect only `node` directly without descending into subgraphs.
    node: FX `Node` to inspect.
    cache: Per-traversal memoization map from `GraphModule` to subgraph info.

  Returns:
    Aggregated `_SubgraphOpInfo` covering `node` and any resolved subgraphs.
  """
  direct_tags = getattr(node.target, "tags", ())
  tags: set[Any] = set(direct_tags)
  rng_devices: set[str | None] = set()
  if torch.Tag.nondeterministic_seeded in direct_tags:
    rng_devices.update(_tensor_device_types(node) or (None,))
  for submod in fx_utils.get_subgraph_modules(module, node):
    cached = cache.get(submod)
    if cached is None:
      sub_tags: set[Any] = set()
      sub_rng_devices: set[str | None] = set()
      for sub_node in submod.graph.nodes:
        if sub_node.op in ("placeholder", "get_attr", "output"):
          continue
        info = _node_subgraph_op_info(submod, sub_node, cache)
        sub_tags.update(info.tags)
        sub_rng_devices.update(info.rng_devices)
      cached = _SubgraphOpInfo(frozenset(sub_tags), frozenset(sub_rng_devices))
      cache[submod] = cached
    tags.update(cached.tags)
    rng_devices.update(cached.rng_devices)
  return _SubgraphOpInfo(frozenset(tags), frozenset(rng_devices))


def _node_op_tags(
    module: torch.fx.GraphModule | None,
    node: torch.fx.Node,
    subgraph_cache: MutableMapping[torch.fx.GraphModule, _SubgraphOpInfo],
) -> Collection[Any]:
  """Returns op tags on `node` and recursively on any `GraphModule` subgraphs.

  Args:
    module: Owning `GraphModule` for resolving nested subgraphs, or `None` to
      inspect only `node` directly.
    node: FX `Node` to inspect.
    subgraph_cache: Memoization map reused across sibling nodes.

  Returns:
    Collection of operator tags found on `node` and its nested subgraphs.
  """
  return _node_subgraph_op_info(module, node, subgraph_cache).tags


def _node_rng_devices(
    module: torch.fx.GraphModule | None,
    node: torch.fx.Node,
    node_device: _Device | None,
    subgraph_cache: MutableMapping[torch.fx.GraphModule, _SubgraphOpInfo],
) -> tuple[str | None, ...]:
  """Returns RNG stream device(s) ordered by `node` and its nested subgraphs.

  Args:
    module: Owning `GraphModule` for resolving nested subgraphs, or `None` to
      inspect only `node` directly.
    node: FX `Node` to inspect.
    node_device: Fallback partition device assigned to `node`, or `None` to
      preserve `None` for internal seeded ops without inferred tensor devices.
    subgraph_cache: Memoization map reused across sibling nodes.

  Returns:
    Sorted tuple of normalized device strings (or `None`) whose RNG streams are
    affected by `node`.
  """
  info = _node_subgraph_op_info(module, node, subgraph_cache)
  if torch.Tag.nondeterministic_seeded not in info.tags:
    return ()
  # Compiled TPU (`TPU`) and eager TPU (`EAGER_TPU`) share the same physical
  # TPU RNG generator stream, so normalize `EAGER_TPU` onto `TPU`.
  normalized_node_device = (
      _Device.TPU if node_device == _Device.EAGER_TPU else node_device
  )
  resolved = {
      normalized_node_device
      if dev is None
      else (_Device.TPU if dev == _Device.EAGER_TPU else dev)
      for dev in info.rng_devices
  }
  return tuple(sorted(resolved, key=lambda d: "" if d is None else str(d)))


def _tensor_device_types(node: torch.fx.Node) -> Set[str]:
  """Returns the device types of the tensors in the value of `node`."""
  return {
      leaf.device.type
      for leaf in pytree.tree_leaves(node.meta.get("val"))
      if isinstance(leaf, torch.Tensor)
  }


def _extract_tensor_node(node: torch.fx.Node) -> torch.fx.Node | None:
  """Returns the primary tensor input node of `node`, if any."""
  if node.args:
    return node.args[0] if isinstance(node.args[0], torch.fx.Node) else None
  for key in ("tensor", "self", "input"):
    val = node.kwargs.get(key)
    if isinstance(val, torch.fx.Node):
      return val
  return None


def _is_pinned_host_passthrough_op(node: torch.fx.Node) -> bool:
  """Returns whether `node` keeps pinned-host storage without reloading."""
  if node.op != "call_function":
    return False
  op = getattr(node.target, "overloadpacket", node.target)
  reload_op = getattr(torch.ops.ao, "reload", None)
  if reload_op is not None and op == reload_op:
    return False
  wait_tensor_op = getattr(torch.ops.ao, "wait_tensor", None)
  unsafe_view_op = getattr(torch.ops.aten, "_unsafe_view", None)
  index_select_op = getattr(torch.ops.aten, "index_select", None)
  return (
      node.target is operator.getitem
      or getattr(node.target, "is_view", False)
      or (wait_tensor_op is not None and op == wait_tensor_op)
      or op == unsafe_view_op
      # `index_select` on an offloaded stack/buffer keeps storage on pinned
      # host until `reload` transfers the selected chunk to TPU.
      or op == index_select_op
  )


def _pinned_host_reload_placeholders(
    graph: torch.fx.Graph,
) -> set[torch.fx.Node]:
  """Finds placeholders feeding `torch.ops.ao.reload` across views/waits."""
  reload_op = getattr(torch.ops.ao, "reload", None)
  if reload_op is None:
    return set()

  placeholders: set[torch.fx.Node] = set()
  for node in graph.nodes:
    if node.op != "call_function":
      continue
    op = getattr(node.target, "overloadpacket", node.target)
    if op != reload_op:
      continue
    visited: set[torch.fx.Node] = set()
    cur = _extract_tensor_node(node)
    while cur is not None and cur not in visited:
      visited.add(cur)
      if cur.op == "placeholder":
        placeholders.add(cur)
        break
      if not _is_pinned_host_passthrough_op(cur):
        break
      cur = _extract_tensor_node(cur)
  return placeholders


def _is_eager_tpu_node(
    node: torch.fx.Node,
    inputs: Set[str],
    outputs: Set[str],
    devices: Mapping[torch.fx.Node, _Device | None],
    uses_tpu_unbacked: bool,
    uses_eager_tpu_pinned_host: bool,
) -> bool:
  """Returns whether `node` must run eagerly on TPU outside compiled regions.

  Routing invariant: `while_loop_stack_output` on TPU, mixed CPU/TPU-output
  `while_loop` ops, their tuple unpacks, non-CPU nodes consuming TPU-originated
  unbacked symbols or eager-TPU pinned-host buffers, and untyped nodes consuming
  eager-TPU outputs run in `_Device.EAGER_TPU` so static-shape compiled TPU
  partitions never see unbacked dynamism, host-driven chunk loops, or CPU
  counter carries, while pure CPU nodes (`outputs == {_Device.CPU}` without
  mixed TPU `while_loop` outputs) stay on CPU.
  """
  is_tpu_stack = (
      node.target is torch.ops.higher_order.while_loop_stack_output
      and (_Device.TPU in (outputs | inputs) or "val" not in node.meta)
  )
  is_mixed_cpu_tpu_while_loop = (
      node.target is torch.ops.higher_order.while_loop
      and _Device.CPU in outputs
      and _Device.TPU in (outputs | inputs)
  )
  is_eager_tpu_unpack = (
      node.target is operator.getitem
      and bool(node.args)
      and isinstance(node.args[0], torch.fx.Node)
      and devices.get(node.args[0]) == _Device.EAGER_TPU
  )
  consumes_eager_tpu_without_val = (
      "val" not in node.meta
      and outputs != {_Device.CPU}
      and any(
          devices.get(inp) == _Device.EAGER_TPU for inp in node.all_input_nodes
      )
  )
  return (
      is_eager_tpu_unpack
      or is_tpu_stack
      or is_mixed_cpu_tpu_while_loop
      or (
          outputs != {_Device.CPU}
          and (uses_tpu_unbacked or uses_eager_tpu_pinned_host)
      )
      or consumes_eager_tpu_without_val
  )


def _assign_devices(
    graph: torch.fx.Graph,
) -> dict[torch.fx.Node, _Device | None]:
  """Returns the device each node must run on, or None if any works.

  Nodes that produce CPU tensors run eagerly on CPU, as do nodes that produce no
  tensors from CPU tensors or values computed on CPU, e.g. `.item()` and
  arithmetic on its result, and non-constant ops that produce no tensors (such
  as scalar-only random or data-dependent higher-order ops). Other nodes that
  produce tensors, or that have no value metadata, run on TPU. Expressions
  computed only from `get_attr` constants are unconstrained since TPU programs
  embed constants, as are other nodes that touch no tensors, such as SymInt
  arithmetic. An unconstrained node runs on CPU if any of its users does.

  Tensors offloaded by `torch.ops.ao.offload` (or already-offloaded
  placeholders feeding `torch.ops.ao.reload`), and tensors computed from them,
  also run on TPU: fake tensors report them as CPU tensors, but TPU programs
  keep them in pinned host memory.

  TPU `while_loop_stack_output` nodes, their tuple `getitem` unpacks, and
  non-CPU nodes consuming TPU-originated unbacked symbols run eagerly on TPU
  (`_Device.EAGER_TPU`) because compiled TPU programs require static shapes.

  Args:
    graph: The graph to assign devices to.

  Returns:
    A mapping from each node other than placeholders and outputs to
    `_Device.CPU`, `_Device.TPU`, `_Device.EAGER_TPU`, or `None`.
  """
  # Registered when torch._functorch._activation_offloading is imported.
  offload = getattr(torch.ops.ao, "offload", None)
  constants = set()
  pinned_host = _pinned_host_reload_placeholders(graph)
  eager_tpu_pinned_host: set[torch.fx.Node] = set()
  tpu_tensor_unbacked_symbols: set[Any] = set()
  bare_placeholder_unbacked_symbols: set[Any] = set()
  cpu_placeholder_unbacked_symbols: set[Any] = set()
  for node in graph.nodes:
    if node.op != "placeholder":
      continue
    node_devices = _tensor_device_types(node)
    syms = _free_unbacked_symbols(node.meta.get("val"))
    if _Device.TPU in node_devices or node in pinned_host:
      tpu_tensor_unbacked_symbols.update(syms)
      if node in pinned_host and syms:
        eager_tpu_pinned_host.add(node)
    elif _Device.CPU in node_devices:
      cpu_placeholder_unbacked_symbols.update(syms)
    elif not node_devices:
      bare_placeholder_unbacked_symbols.update(syms)
  tpu_unbacked_symbols: set[Any] = tpu_tensor_unbacked_symbols | (
      bare_placeholder_unbacked_symbols - cpu_placeholder_unbacked_symbols
  )
  devices: dict[torch.fx.Node, _Device | None] = {}
  subgraph_op_info_cache: dict[torch.fx.GraphModule, _SubgraphOpInfo] = {}
  for node in graph.nodes:
    if node.op in ("placeholder", "output"):
      continue
    outputs = _tensor_device_types(node)
    op_tags = _node_op_tags(graph.owning_module, node, subgraph_op_info_cache)
    op = getattr(node.target, "overloadpacket", node.target)
    uses_tpu_unbacked = bool(tpu_unbacked_symbols) and not (
        tpu_unbacked_symbols.isdisjoint(
            _free_unbacked_symbols([
                node.meta.get("val"),
                *(n.meta.get("val") for n in node.all_input_nodes),
            ])
        )
    )
    uses_eager_tpu_pinned_host = not eager_tpu_pinned_host.isdisjoint(
        node.all_input_nodes
    )
    if (offload is not None and op is offload) or (
        (
            _Device.CPU in outputs
            and not pinned_host.isdisjoint(node.all_input_nodes)
        )
        or (
            _is_pinned_host_passthrough_op(node)
            and _extract_tensor_node(node) in pinned_host
        )
    ):
      pinned_host.add(node)
      if uses_tpu_unbacked or uses_eager_tpu_pinned_host:
        devices[node] = _Device.EAGER_TPU
        eager_tpu_pinned_host.add(node)
        tpu_unbacked_symbols.update(
            _free_unbacked_symbols(node.meta.get("val"))
        )
      else:
        devices[node] = _Device.TPU
      continue
    inputs = set().union(*(
        _tensor_device_types(n)
        for n in node.all_input_nodes
        if n not in pinned_host
    ))
    if _is_eager_tpu_node(
        node,
        inputs,
        outputs,
        devices,
        uses_tpu_unbacked,
        uses_eager_tpu_pinned_host,
    ):
      devices[node] = _Device.EAGER_TPU
      tpu_unbacked_symbols.update(_free_unbacked_symbols(node.meta.get("val")))
      continue
    if node.op == "get_attr" or (
        node.all_input_nodes
        and constants.issuperset(node.all_input_nodes)
        and len(inputs | outputs) <= 1
        and not _NON_CONSTANT_OP_TAGS.intersection(op_tags)
    ):
      constants.add(node)
      devices[node] = None
    elif _Device.CPU in outputs or (
        not outputs
        and (
            _Device.CPU in inputs
            or _Device.CPU in map(devices.get, node.all_input_nodes)
            or bool(_NON_CONSTANT_OP_TAGS.intersection(op_tags))
        )
    ):
      devices[node] = _Device.CPU
    else:
      devices[node] = _Device.TPU if outputs or "val" not in node.meta else None

  for node in reversed(devices):
    if devices[node] is None and any(
        devices.get(user) == _Device.CPU
        or (
            devices.get(user) == _Device.EAGER_TPU
            and _has_cpu_tensor(node)
            and _feeds_while_loop_carry_or_cpu_output(node)
        )
        or (user.op == "output" and _Device.CPU in _tensor_device_types(node))
        for user in node.users
    ):
      devices[node] = _Device.CPU
  return devices


def _has_cpu_tensor(node: torch.fx.Node) -> bool:
  """Returns whether `node` has a CPU tensor in its metadata value."""
  return any(
      isinstance(leaf, torch.Tensor) and leaf.device.type == _Device.CPU
      for leaf in pytree.tree_leaves(node.meta.get("val"))
  )


def _feeds_while_loop_carry_or_cpu_output(start_node: torch.fx.Node) -> bool:
  """Returns whether `start_node` reaches a while_loop carry or CPU output."""
  worklist = [start_node]
  visited = {start_node}
  while worklist:
    curr = worklist.pop()
    for user in curr.users:
      if user.op == "output":
        if _has_cpu_tensor(curr):
          return True
        continue
      if user.op == "call_function" and user.target in _WHILE_LOOP_TARGETS:
        carried_inputs = (
            user.args[2]
            if len(user.args) > 2
            else user.kwargs.get("carried_inputs", ())
        )
        if any(leaf is curr for leaf in pytree.tree_leaves(carried_inputs)):
          return True
        continue
      if ("val" not in user.meta or _has_cpu_tensor(user)) and (
          user not in visited
      ):
        visited.add(user)
        worklist.append(user)
  return False


def _call_partitions_in_order(split_gm: torch.fx.GraphModule) -> None:
  """Reorders the submodule calls of a split graph by partition id.

  split_module only orders partitions by their data dependencies, so e.g. CPU
  partitions could otherwise call random ops in a different order than eager.

  Args:
    split_gm: A graph split by `split_module` with partition ids that respect
      the dependencies between partitions.
  """
  calls = split_gm.graph.find_nodes(op="call_module")
  if not calls:
    return
  anchor = calls[0].prev
  for call in sorted(calls, key=lambda n: int(str(n.target).split("_")[-1])):
    unpacked = [u for u in call.users if u.target is operator.getitem]
    for node in (call, *unpacked):
      anchor.append(node)
      anchor = node


def _strides_from_dim_order(
    shape: Sequence[int], dim_order: Sequence[int]
) -> tuple[int, ...]:
  """Computes dense strides for `shape` ordered outermost-to-innermost."""
  strides = [0] * len(shape)
  running = 1
  for dim in reversed(dim_order):
    strides[dim] = running
    running *= max(shape[dim], 1)
  return tuple(strides)


def _is_physically_contiguous_layout(
    shape: Sequence[int], stride: Sequence[int]
) -> bool:
  """Returns whether `stride` is contiguous up to size-1 dims or empty."""
  if 0 in shape:
    return True
  expected = 1
  for size, s in zip(reversed(shape), reversed(stride)):
    if size > 1 and s != expected:
      return False
    expected *= max(size, 1)
  return True


def _preserves_buffer_on_coercion(
    arg: torch.Tensor, normalized_arg: torch.Tensor
) -> bool:
  """Returns True when offset-0 coercion is a no-op or shallow alias."""
  return layout_utils.has_same_static_strides_and_offset(
      arg, normalized_arg
  ) or (
      symbolic_shapes.statically_known_true(arg.storage_offset() == 0)
      and view_decomposition.has_contiguous_strides(arg.shape, arg.stride())
      and view_decomposition.has_contiguous_strides(
          normalized_arg.shape, normalized_arg.stride()
      )
  )


def _collect_reachable_output_flags(
    expr: Any,
    value: Any,
    reachable: Set[torch.fx.Node],
) -> Sequence[bool]:
  """Returns one reachability flag per leaf of `pytree.tree_leaves(value)`."""
  if isinstance(expr, torch.fx.Node):
    return [expr in reachable] * len(pytree.tree_leaves(value))
  if (
      isinstance(expr, (tuple, list))
      and not pytree.tree_structure(expr).is_leaf()
  ):
    # `torch.fx` stores list/dict literals as `immutable_list` and
    # `immutable_dict` (subclasses of `list`/`dict`), while executing the module
    # returns plain `list`/`dict`, so match via `isinstance`.
    flags: list[bool] = []
    for child_expr, child_val in zip(expr, value, strict=True):
      flags.extend(
          _collect_reachable_output_flags(child_expr, child_val, reachable)
      )
    return flags
  if isinstance(expr, dict) and not pytree.tree_structure(expr).is_leaf():
    flags = []
    for key, child_val in value.items():
      flags.extend(
          _collect_reachable_output_flags(expr[key], child_val, reachable)
      )
    return flags
  return [False] * len(pytree.tree_leaves(value))


def _reachable_output_leaf_mask(
    graph_module: torch.fx.GraphModule,
    seed_placeholders: Collection[torch.fx.Node],
    outputs: Any,
) -> Sequence[bool]:
  """Returns a per-output-leaf mask of outputs reachable from seeds."""
  if not seed_placeholders:
    return [False] * len(pytree.tree_leaves(outputs))
  reachable: set[torch.fx.Node] = set(seed_placeholders)
  for node in graph_module.graph.nodes:
    if node not in reachable and any(
        inp in reachable for inp in node.all_input_nodes
    ):
      reachable.add(node)
  return _collect_reachable_output_flags(
      graph_module.graph.output_node().args[0], outputs, reachable
  )


class _WrapperModule(torch.nn.Module):
  """Wrapper module for compiled submodules."""

  # `(index, device)` pairs for arguments arriving on CPU that must be
  # transferred to `device` before running the wrapped submodule.
  cpu_arg_devices: tuple[tuple[int, torch.device], ...] = ()
  # (index, concrete_stride_or_none, dim_order_or_none) entries for tensors
  # produced by eager TPU submodules, reachable unmasked strided outputs of
  # compiled TPU submodules (with a dynamic output mask), CPU submodule outputs
  # reachable from those or stride-changed eager-TPU inputs (transferred via
  # `cpu_arg_devices` before coercion), and stride-changed static-shaped inputs
  # carrying `SymInt` strides or storage offsets (coerced to contiguous offset
  # 0). Compiled executables compile against matching zero-offset layouts under
  # FakeTensorMode.
  eager_tpu_arg_layouts: tuple[
      tuple[int, tuple[int, ...] | None, tuple[int, ...] | None], ...
  ] = ()

  def __init__(
      self,
      submod: Callable[..., Any],
      unwrap_singleton_tuple: bool,
      cpu_arg_devices: (
          Mapping[int, torch.device] | Sequence[tuple[int, torch.device]]
      ) = (),
      eager_tpu_arg_layouts: Sequence[
          tuple[int, Sequence[int] | None, Sequence[int] | None]
      ] = (),
  ):
    super().__init__()
    self.submod = submod
    self.unwrap_singleton_tuple = unwrap_singleton_tuple
    self.cpu_arg_devices = (
        tuple(sorted(cpu_arg_devices.items()))
        if isinstance(cpu_arg_devices, Mapping)
        else tuple(cpu_arg_devices)
    )
    self.eager_tpu_arg_layouts = tuple(
        (
            i,
            tuple(stride) if stride is not None else None,
            tuple(dim_order) if dim_order is not None else None,
        )
        for i, stride, dim_order in eager_tpu_arg_layouts
    )

  def forward(self, *args: Any) -> Any:
    if self.cpu_arg_devices or self.eager_tpu_arg_layouts:
      cpu_device_by_index = dict(self.cpu_arg_devices)
      layout_by_index = {
          i: (stride, dim_order)
          for i, stride, dim_order in self.eager_tpu_arg_layouts
      }
      # `.to(device)` keeps the strides of dense tensors and makes the rest
      # contiguous, always with storage offset 0; zero-offset physically
      # contiguous layouts use `force_strides`'s shallow alias fast path,
      # canonical contiguous layouts clone cleanly, and remaining dense
      # non-overlapping layouts copy into `torch.empty_strided(...)` (avoiding
      # `force_strides` `ContiguousToView` bugs on packed `float4_e2m1fn_x2`).
      # `_SubmodCompiler.compile_submod` compiles against the same layout.
      normalized_args = []
      for i, arg in enumerate(args):
        target_device = cpu_device_by_index.get(i)
        if target_device is not None:
          arg = arg.to(target_device)
        layout = layout_by_index.get(i)
        if layout is not None and isinstance(arg, torch.Tensor):
          expected_stride, dim_order = layout
          if expected_stride is None:
            tt_errors.internal_check(
                dim_order is not None,
                "Expected dim_order to be set when stride is None",
            )
            assert dim_order is not None
            expected_stride = _strides_from_dim_order(arg.shape, dim_order)
          if arg.stride() != expected_stride or arg.storage_offset() != 0:
            if (
                arg.storage_offset() == 0
                and arg.is_contiguous()
                and _is_physically_contiguous_layout(arg.shape, expected_stride)
            ):
              arg = tpu_torch_compile.force_strides(
                  arg, list(expected_stride), 0
              )
            elif expected_stride == _strides_from_dim_order(
                arg.shape, range(arg.ndim)
            ):
              arg = arg.clone(memory_format=torch.contiguous_format)
            else:
              arg = torch.empty_strided(
                  arg.shape,
                  expected_stride,
                  dtype=arg.dtype,
                  device=arg.device,
              ).copy_(arg)
        normalized_args.append(arg)
      args = tuple(normalized_args)
    x = self.submod(*args)
    # AOT Autograd compiled submodules always wrap their output in a tuple.
    # If the original subgraph did not return a tuple, we unwrap the singleton
    # tuple here to match the parent graph's schema.
    if self.unwrap_singleton_tuple and isinstance(x, (tuple, list)):
      return x[0]
    return x


@contextlib.contextmanager
def _allow_non_fake_inputs(
    fake_mode: torch._subclasses.fake_tensor.FakeTensorMode,  # pylint: disable=protected-access
) -> Iterator[None]:
  """Temporarily lets `fake_mode` accept real tensors alongside fake ones.

  Submodules produced by `split_module` keep their constant weights as real
  `get_attr` tensors, so tracing them under a fake mode mixes real and fake
  operands. This relaxes the check for the duration of the block only,
  following the example of `ExternKernel._allow_non_fake_constant_args` in
  `torch._inductor.ir`.

  Args:
    fake_mode: The fake mode to relax.

  Yields:
    None.
  """
  previous = fake_mode.allow_non_fake_inputs
  fake_mode.allow_non_fake_inputs = True
  try:
    yield
  finally:
    fake_mode.allow_non_fake_inputs = previous


def _clone_graph_module(gm: torch.fx.GraphModule) -> torch.fx.GraphModule:
  """Clones `gm`'s graph, metadata dicts, and child GraphModules.

  Only the graph structure and top-level `meta` dicts are copied; tensor
  attributes are shared by reference so that large weights are not duplicated
  and constant tensors keep their underlying device buffers.
  """
  with unset_fake_temporarily():
    cloned = torch.fx.GraphModule(gm, copy.deepcopy(gm.graph))
  cloned.meta = copy.copy(gm.meta)
  for name, child in list(cloned.named_children()):
    if isinstance(child, torch.fx.GraphModule):
      setattr(cloned, name, _clone_graph_module(child))
  return cloned


def _assign_transferred_tensor_attr(
    gm: torch.fx.GraphModule,
    attr_target: str,
    target: torch.Tensor,
    target_device: torch.device | str,
) -> None:
  """Transfers `target` to `target_device` and rebinds `attr_target` on `gm`."""
  moved = target.to(target_device)
  if isinstance(target, torch.nn.Parameter):
    _assign_attr(
        torch.nn.Parameter(moved, requires_grad=target.requires_grad),
        gm,
        attr_target,
        _AttrKind.PARAMETER,
    )
  else:
    _assign_attr(moved, gm, attr_target, _AttrKind.CONSTANT)


def _move_constants_to_cpu(
    gm_or_graph: torch.fx.GraphModule | torch.fx.Graph,
) -> None:
  """Moves device tensor `get_attr` attributes in `gm_or_graph` to CPU."""
  # Disable FakeTensorMode so `.to("cpu")` copies real tensor data to host
  # memory instead of running under AOTAutograd's active fake mode.
  with unset_fake_temporarily():
    for gm, attr_target, target in fx_utils.iter_tensor_get_attrs(gm_or_graph):
      if target.device.type == "cpu":
        continue
      _assign_transferred_tensor_attr(gm, attr_target, target, "cpu")


def _infer_tpu_device(
    submod: torch.fx.GraphModule, extra_values: Sequence[Any] = ()
) -> torch.device | None:
  """Infers the target TPU device for `submod`, if any."""
  for val in extra_values:
    for leaf in pytree.tree_leaves(val):
      if isinstance(leaf, torch.Tensor) and leaf.device.type == _Device.TPU:
        return leaf.device
  for node in submod.graph.nodes:
    for leaf in pytree.tree_leaves(node.meta.get("val")):
      if isinstance(leaf, torch.Tensor) and leaf.device.type == _Device.TPU:
        return leaf.device
  if torch.accelerator.is_available():
    return torch.accelerator.current_accelerator()
  return None


def _restore_eager_tpu_constants(
    submod: torch.fx.GraphModule, extra_values: Sequence[Any] = ()
) -> None:
  """Restores CPU-moved TPU and read-only CPU `get_attr`s."""
  with unset_fake_temporarily():
    fallback_tpu_device = _infer_tpu_device(submod, extra_values)
    for mod in submod.modules():
      if not isinstance(mod, torch.fx.GraphModule):
        continue
      tpu_attr_devices: dict[str, torch.device] = {}
      blocked_cpu_attr_targets: set[str] = set()
      cpu_attr_targets: dict[str, torch.device] = {}
      for node in mod.graph.find_nodes(op="get_attr"):
        val = node.meta.get("val")
        if not isinstance(val, torch.Tensor):
          continue
        attr_target = str(node.target)
        if val.device.type == _Device.TPU:
          tpu_attr_devices.setdefault(attr_target, val.device)
        elif val.device.type == _Device.CPU and fallback_tpu_device is not None:
          if _feeds_while_loop_carry_or_cpu_output(node):
            blocked_cpu_attr_targets.add(attr_target)
          else:
            cpu_attr_targets.setdefault(attr_target, fallback_tpu_device)
      for attr_target, tpu_device in cpu_attr_targets.items():
        if attr_target not in blocked_cpu_attr_targets:
          tpu_attr_devices.setdefault(attr_target, tpu_device)
      for attr_target, tpu_device in tpu_attr_devices.items():
        # pylint: disable-next=protected-access
        target = torch.fx.graph_module._get_attr(mod, attr_target)
        if (
            isinstance(target, torch.Tensor)
            and target.device.type == _Device.CPU
        ):
          _assign_transferred_tensor_attr(mod, attr_target, target, tpu_device)


def _matches_fake_mode(val: Any, fake_mode: FakeTensorMode) -> bool:
  """Returns whether `val` belongs to `fake_mode` or needs no fake mode."""
  if isinstance(val, torch.Tensor):
    return isinstance(val, FakeTensor) and val.fake_mode is fake_mode
  if isinstance(val, (torch.SymInt, torch.SymFloat, torch.SymBool)):
    return (
        val.node.shape_env is None or val.node.shape_env is fake_mode.shape_env
    )
  return True


def _mutated_input_descriptor(desc: Any) -> _aot_descriptors.AOTInput | None:
  """Maps an input-mutation output descriptor to its plain input descriptor.

  Args:
    desc: An AOTAutograd output descriptor.

  Returns:
    The corresponding `PlainAOTInput` (or `SubclassGetAttrAOTInput` wrapping
    one), or `None` if `desc` is not a plain input mutation output.
  """
  if isinstance(desc, _aot_descriptors.InputMutationAOTOutput):
    if isinstance(desc.mutated_input, _aot_descriptors.PlainAOTInput):
      return desc.mutated_input
  elif isinstance(desc, _aot_descriptors.SubclassGetAttrAOTOutput):
    if (base := _mutated_input_descriptor(desc.base)) is not None:
      return _aot_descriptors.SubclassGetAttrAOTInput(base, desc.attr)
  return None


def _is_donatable_mutated_input(input_arg: Any) -> bool:
  """Returns whether `input_arg` is safe to donate for AOTAutograd's copy_.

  Mirrors `is_contiguous_overwrite` in `AssignBufferToAtTensor`
  (`csrc/eager/tensor_to_buffer.cc`), where `copy_` replaces the storage
  buffer without reading the old one, excludes packed `float4_e2m1fn_x2`
  (whose storage bytes are packed while XLA buffer bytes are unpacked), and
  excludes pinned-host buffers because PJRT cannot deny their donation at
  runtime.
  """
  return (
      compiler.is_full_storage_contiguous(input_arg)
      and input_arg.device.type == _Device.TPU
      and input_arg.nbytes > 0
      and input_arg.dtype != torch.float4_e2m1fn_x2
      and not input_arg.is_conj()
      and not compiler.is_pinned_host_tensor(input_arg)
  )


def _extract_donatable_mutated_inputs(
    graph_module: torch.fx.GraphModule,
    example_inputs: Sequence[Any],
) -> Set[int]:
  """Returns placeholder indices of mutated inputs eligible for donation."""
  tracing_context = torch._guards.TracingContext.try_get()  # pylint: disable=protected-access
  fw_metadata = getattr(tracing_context, "fw_metadata", None)
  if fw_metadata is None:
    return set()

  output_node = graph_module.graph.output_node()
  output_descs = output_node.meta.get("desc")
  if not isinstance(output_descs, (list, tuple)) or not output_node.args:
    return set()
  flat_outputs = pytree.tree_leaves(output_node.args[0])
  if len(flat_outputs) != len(output_descs):
    return set()

  placeholders = graph_module.graph.find_nodes(op="placeholder")
  expected_placeholders = len(fw_metadata.input_info) + getattr(
      fw_metadata, "num_graphsafe_rng_states", 0
  )
  if len(placeholders) != expected_placeholders:
    return set()

  returned_nodes = {
      node for node in flat_outputs if isinstance(node, torch.fx.Node)
  }
  desc_to_placeholder_idx: dict[Any, int] = {}
  for idx, placeholder in enumerate(placeholders):
    desc = placeholder.meta.get("desc")
    if isinstance(
        desc,
        (
            _aot_descriptors.SyntheticBaseAOTInput,
            _aot_descriptors.ViewBaseAOTInput,
        ),
    ):
      return set()
    if desc is not None and placeholder not in returned_nodes:
      desc_to_placeholder_idx[desc] = idx

  donatable_indices: set[int] = set()
  for out_node, output_desc in zip(flat_outputs, output_descs, strict=True):
    if not isinstance(out_node, torch.fx.Node):
      continue
    input_desc = _mutated_input_descriptor(output_desc)
    placeholder_idx = desc_to_placeholder_idx.get(input_desc)
    if placeholder_idx is None or placeholder_idx >= len(
        fw_metadata.input_info
    ):
      continue
    input_info = fw_metadata.input_info[placeholder_idx]
    if (
        not input_info.mutates_data
        or input_info.mutates_metadata
        or input_info.mutates_storage_metadata
        or input_info.mutation_inductor_storage_resize
    ):
      continue
    if _is_donatable_mutated_input(example_inputs[placeholder_idx]):
      donatable_indices.add(placeholder_idx)
  return donatable_indices


class _SubmodCompiler(torch.fx.interpreter.Interpreter):
  """Interpreter to propagate shape information and compile submodules.

  This class traverses the topologically-sorted split GraphModule sequentially,
  compiles all TPU submodules and propagates input/output shapes from one
  submodule to the next. CPU and eager-TPU submodules are left uncompiled to
  run eagerly.
  """

  def __init__(
      self,
      module: torch.fx.GraphModule,
      compiler_fn: Callable[..., CompiledArtifact],
      fake_mode: torch._subclasses.fake_tensor.FakeTensorMode,
      base_module_name: str | None = None,
      cpu_submods: Collection[str] = frozenset(),
      eager_tpu_submods: Collection[str] = frozenset(),
      donated_placeholders: Collection[torch.fx.Node] = frozenset(),
      stride_changed_tensors: Iterable[torch.Tensor] = (),
  ):
    super().__init__(module)
    self.compiler_fn = compiler_fn
    self.fake_mode = fake_mode
    self.base_module_name = base_module_name
    self.cpu_submods = cpu_submods
    self.eager_tpu_submods = eager_tpu_submods
    self.donated_placeholders = donated_placeholders
    self.eager_tpu_nodes: set[torch.fx.Node] = set()
    # Maps compiled-TPU (with `dynamic_output_mask`) and CPU submodule nodes
    # (and their `operator.getitem` unpacks) to a boolean pytree matching the
    # node's output structure, flagging only reachable unmasked strided leaves
    # that need runtime layout coercion so unrelated siblings stay untouched.
    self.coerced_output_masks: dict[torch.fx.Node, Any] = {}
    self.has_multiple_submods = (
        sum(1 for n in module.graph.nodes if n.op == "call_module") > 1
    )
    # Tracks dynamic-shaped FakeTensors emitted by compiled TPU submodules so
    # forward outputs can be recorded for backward saved-activation alignment
    # and skipped during downstream runtime layout coercion. Stored as
    # `id -> tensor` so values stay alive and Python cannot reuse ids
    # mid-traversal.
    self.dynamic_tpu_outputs: dict[int, torch.Tensor] = {}
    # Tracks all FakeTensors whose runtime strides or `storage_offset` may
    # differ from trace time (restrided saved backward inputs, dynamic TPU
    # outputs whose strides changed, and downstream submodule outputs reachable
    # from them) for view rewriting and placeholder metadata updates.
    self.stride_changed_tensors: dict[int, torch.Tensor] = {
        id(tensor): tensor for tensor in stride_changed_tensors
    }

  # This logic is copied from torch/_functorch/_aot_autograd/frontend_utils.py
  def _convert_to_fake_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
    symbolic_context = None
    source = None
    if tracing_context := torch._guards.TracingContext.try_get():
      if tensor in tracing_context.tensor_to_context:
        symbolic_context = tracing_context.tensor_to_context[tensor]
        source = symbolic_context.tensor_source

    # If there's no symbolic context from Dynamo, treat as static
    # weight/buffer/constant
    if not symbolic_context:
      return self.fake_mode.from_tensor(tensor, static_shapes=True)

    return self.fake_mode.from_tensor(
        tensor,
        static_shapes=False,
        symbolic_context=symbolic_context,
        source=source,
    )

  def _update_stride_changed_placeholder_meta(
      self,
      input_mod: torch.fx.GraphModule,
      args: Sequence[InputType],
      compile_args: Sequence[InputType],
  ) -> None:
    """Refreshes placeholder metadata for inputs whose strides changed.

    `split_module` copies pre-restride `val`/`tensor_meta` (stale strides
    or non-zero `storage_offset`) onto submodule placeholders. Updating those
    placeholders to match `compile_args` keeps downstream passes (e.g.
    `InputDynamicViewPass`) and lowering consistent with the actual runtime
    buffer strides. Membership is checked by `id()` on `args` because
    `compile_submod` replaces CPU inputs with `torch.empty_like` copies in
    `compile_args`.

    Args:
      input_mod: Submodule whose placeholder metadata is updated in place.
      args: Original submodule inputs checked by `id()` for membership in
        `self.stride_changed_tensors`.
      compile_args: Inputs passed to `compiler_fn` (aligned with `args`),
        providing the replacement tensor metadata.
    """
    if not self.stride_changed_tensors:
      return
    for placeholder, raw_arg, arg in zip(
        input_mod.graph.find_nodes(op="placeholder", sort=True),
        args,
        compile_args,
        strict=True,
    ):
      if (
          isinstance(arg, torch.Tensor)
          and id(raw_arg) in self.stride_changed_tensors
      ):
        layout_utils.update_placeholder_tensor_meta(placeholder, arg)

  def compile_submod(
      self,
      input_mod: torch.fx.GraphModule,
      args: Sequence[InputType],
      kwargs: Any,
      submod_name: str | None = None,
      eager_tpu_arg_layouts: Sequence[
          tuple[int, Sequence[int] | None, Sequence[int] | None]
      ] = (),
      donated_inputs: Sequence[int] = (),
  ) -> Any:
    """Compiles a single submodule into a PJRT executable wrapper."""
    if len(kwargs) != 0:
      raise AssertionError("We assume only args for these modules")

    # AOT Autograd requires all outputs to be wrapped in a tuple to preserve
    # target specifications. If a submodule's output is a single tensor, we
    # temporarily wrap it into a singleton tuple before compiling.
    unwrap_singleton_tuple = False
    for sn in input_mod.graph.nodes:
      if sn.op == "output":
        if not isinstance(sn.args[0], tuple):
          unwrap_singleton_tuple = True
          sn.args = (sn.args,)

    input_mod.recompile()
    full_submod_name = self.base_module_name
    if self.base_module_name and submod_name and self.has_multiple_submods:
      full_submod_name = f"{self.base_module_name}_{submod_name}"

    cpu_arg_indices = [
        i
        for i, arg in enumerate(args)
        if isinstance(arg, torch.Tensor) and arg.device.type == _Device.CPU
    ]
    if symbolic_shapes.has_free_unbacked_symbols(
        [args[i] for i in cpu_arg_indices]
    ):
      raise NotImplementedError(
          f"{submod_name} runs on TPU but takes CPU tensors with data-dependent"
          " shapes, e.g. from `torch.nonzero`, which TPU programs cannot be"
          " compiled for. Let TorchDynamo graph break on such ops instead by"
          " disabling `torch._dynamo.config.capture_dynamic_output_shape_ops`"
          " and `capture_scalar_outputs`."
      )

    # `_WrapperModule.forward` copies CPU arguments to the device with
    # `.to(device)`, which produces storage offset 0 and, for dense tensors,
    # the same strides. `torch.empty_like` with the default preserve_format
    # has the same layout rule. Compile against it: the CPU tensors here may be
    # views, e.g. `t[1]` of a CPU partition's output, and the executable would
    # otherwise be built for the view's base storage and read past the copied
    # buffer. Forcing contiguous_format instead would change the strides of
    # transposed or channels_last arguments that later views depend on.
    compile_args = [
        torch.empty_like(arg, requires_grad=arg.requires_grad)
        if i in cpu_arg_indices and isinstance(arg, torch.Tensor)
        else arg
        for i, arg in enumerate(args)
    ]
    cpu_arg_devices: dict[int, torch.device] = {}
    if cpu_arg_indices:
      target_device = (
          next(
              (
                  arg.device
                  for arg in args
                  if isinstance(arg, torch.Tensor)
                  and arg.device.type == _Device.TPU
              ),
              None,
          )
          or torch.accelerator.current_accelerator()
      )
      if target_device is not None:
        cpu_arg_devices = {i: target_device for i in cpu_arg_indices}
    compile_kwargs: dict[str, Any] = {"module_name": full_submod_name}
    if donated_inputs:
      compile_kwargs["donated_inputs"] = donated_inputs
    self._update_stride_changed_placeholder_meta(input_mod, args, compile_args)
    compiled_submod_real = self.compiler_fn(
        input_mod,
        compile_args,
        **compile_kwargs,
    )
    wrapper = _WrapperModule(
        compiled_submod_real,
        unwrap_singleton_tuple,
        cpu_arg_devices,
        eager_tpu_arg_layouts,
    )
    return wrapper

  def _is_unmasked_strided_tensor(self, value: object) -> bool:
    """Returns True for strided tensors outside `self.dynamic_tpu_outputs`."""
    return (
        isinstance(value, torch.Tensor)
        and value.layout == torch.strided
        and id(value) not in self.dynamic_tpu_outputs
    )

  def _is_stride_changed_static_symbolic_layout(self, arg: object) -> bool:
    """Returns True for stride-changed static-shape SymInt-layout tensors."""
    # Masked dynamic outputs are already contiguous at offset 0. Check
    # `isinstance(..., torch.SymInt)` rather than `has_free_symbols` so strides
    # or offsets concretized mid-traversal are still coerced.
    return (
        isinstance(arg, torch.Tensor)
        and id(arg) in self.stride_changed_tensors
        and self._is_unmasked_strided_tensor(arg)
        and not symbolic_shapes.has_free_symbols(arg.shape)
        and any(
            isinstance(value, torch.SymInt)
            for value in (*arg.stride(), arg.storage_offset())
        )
    )

  def _stride_changed_placeholders(
      self,
      graph_module: torch.fx.GraphModule,
      args: Sequence[Any],
  ) -> Sequence[torch.fx.Node]:
    """Returns placeholders whose argument contains a stride-changed tensor."""
    placeholders = graph_module.graph.find_nodes(op="placeholder", sort=True)
    matched: list[torch.fx.Node] = []
    for placeholder, arg in zip(placeholders, args, strict=True):
      if any(
          isinstance(leaf, torch.Tensor)
          and id(leaf) in self.stride_changed_tensors
          for leaf in pytree.tree_leaves(arg)
      ):
        matched.append(placeholder)
    return matched

  def _reachable_stride_changed_mask(
      self,
      graph_module: torch.fx.GraphModule,
      args: Sequence[Any],
      outputs: Any,
  ) -> Sequence[bool]:
    """Returns a mask of `outputs` leaves reachable from stride-changed args."""
    return _reachable_output_leaf_mask(
        graph_module,
        self._stride_changed_placeholders(graph_module, args),
        outputs,
    )

  def _mark_stride_changed_outputs(
      self, outputs: Any, reachable_mask: Sequence[bool]
  ) -> None:
    """Records reachable tensor leaves in `outputs` as stride-changed."""
    for leaf, is_reachable in zip(
        pytree.tree_leaves(outputs), reachable_mask, strict=True
    ):
      if is_reachable and isinstance(leaf, torch.Tensor):
        self.stride_changed_tensors[id(leaf)] = leaf

  def _record_coerced_output_mask(
      self,
      node: torch.fx.Node,
      outputs: Any,
      flags: Sequence[bool],
  ) -> None:
    """Records a per-leaf coercion mask for `node` if any flag is True."""
    if any(flags):
      _, out_spec = pytree.tree_flatten(outputs)
      self.coerced_output_masks[node] = pytree.tree_unflatten(flags, out_spec)

  def _record_eager_submod_outputs(
      self,
      node: torch.fx.Node,
      submod: torch.fx.GraphModule,
      args: Sequence[Any],
      eager_out: Any,
  ) -> None:
    """Propagates stride-changed and coercion tracking across `submod`."""
    stride_changed_phs = self._stride_changed_placeholders(submod, args)
    reachable_mask = _reachable_output_leaf_mask(
        submod, stride_changed_phs, eager_out
    )
    self._mark_stride_changed_outputs(eager_out, reachable_mask)
    if node.target not in self.cpu_submods:
      return
    # Propagate coercion through CPU submodules only to outputs reachable from a
    # stride-changed input whose producer may diverge from propagated metadata.
    stride_changed_set = set(stride_changed_phs)
    placeholders = submod.graph.find_nodes(op="placeholder", sort=True)
    diverged_phs: list[torch.fx.Node] = []
    for placeholder, arg_expr in zip(placeholders, node.args, strict=True):
      if placeholder not in stride_changed_set:
        continue
      if any(
          isinstance(leaf, torch.fx.Node)
          and (
              leaf in self.eager_tpu_nodes or leaf in self.coerced_output_masks
          )
          for leaf in pytree.tree_leaves(arg_expr)
      ):
        diverged_phs.append(placeholder)
    diverged_mask = _reachable_output_leaf_mask(submod, diverged_phs, eager_out)
    coerced_flags = [
        is_diverged and self._is_unmasked_strided_tensor(leaf)
        for leaf, is_diverged in zip(
            pytree.tree_leaves(eager_out), diverged_mask, strict=True
        )
    ]
    self._record_coerced_output_mask(node, eager_out, coerced_flags)

  def _coerce_submod_arg(
      self, arg: torch.Tensor, *, force_contiguous: bool
  ) -> torch.Tensor:
    """Returns a zero-offset FakeTensor matching runtime boundary coercion."""
    if force_contiguous:
      # Fold 0-free-symbol `SymInt` dims to plain `int` without guards so
      # downstream constant-`SymInt` folding does not rebuild the tensor and
      # drop `requires_grad` or `_is_pinned_host`.
      normalized_arg = arg.new_empty(
          tuple(int(dim) for dim in arg.shape),
          requires_grad=arg.requires_grad,
      )
    else:
      normalized_arg = torch.empty_like(arg, requires_grad=arg.requires_grad)
    # No-op and shallow-alias coercions keep the underlying buffer (both
    # `_tpu_device_layout` and `_is_pinned_host`). `clone()` and
    # `empty_strided().copy_()` drop `_tpu_device_layout`, while `CopyTpuToTpu`
    # still inherits `is_pinned_host` for non-empty, non-negated TPU tensors.
    if _preserves_buffer_on_coercion(arg, normalized_arg):
      compiler.copy_tpu_tensor_metadata(arg, normalized_arg)
    elif (
        not arg.is_neg()
        and all(
            symbolic_shapes.statically_known_true(dim > 0) for dim in arg.shape
        )
        and compiler.is_pinned_host_tensor(arg)
    ):
      setattr(normalized_arg, "_is_pinned_host", True)
    if id(arg) in self.stride_changed_tensors:
      self.stride_changed_tensors[id(normalized_arg)] = normalized_arg
    return normalized_arg

  def _restride_dynamic_tpu_outputs_to_contiguous(
      self,
      fake_out: Any,
      dynamic_output_mask: Sequence[bool],
      *,
      reachable_mask: Sequence[bool],
  ) -> Any:
    """Returns `fake_out` with masked TPU outputs rebuilt as contiguous.

    Records rebuilt outputs in `self.dynamic_tpu_outputs` and records outputs
    whose strides or offset changed (or that are flagged in `reachable_mask`) in
    `self.stride_changed_tensors`.

    Args:
      fake_out: Propagated fake output pytree of a compiled TPU submodule.
      dynamic_output_mask: Pre-dedup per-output mask aligned 1:1 with
        `pytree.tree_flatten(fake_out)`.
      reachable_mask: Per-output-leaf mask (aligned with `dynamic_output_mask`)
        indicating which outputs are reachable from a stride-changed input.

    Returns:
      A pytree matching `fake_out`'s structure with masked strided `FakeTensor`
      leaves rebuilt as contiguous at storage offset 0.
    """
    flat_out, out_spec = pytree.tree_flatten(fake_out)
    recorded_out = []
    for leaf, is_dynamic, is_reachable in zip(
        flat_out, dynamic_output_mask, reachable_mask, strict=True
    ):
      if is_dynamic:
        contiguous_leaf, rebuilt, stride_changed = (
            layout_utils.to_contiguous_fake_tensor(leaf)
        )
        if rebuilt:
          self.dynamic_tpu_outputs[id(contiguous_leaf)] = contiguous_leaf
      else:
        contiguous_leaf, stride_changed = leaf, False
      # Mark the output as stride-changed if rebuilding altered its
      # strides/offset, or if it is reachable from a stride-changed input.
      if isinstance(contiguous_leaf, torch.Tensor) and (
          stride_changed or is_reachable
      ):
        self.stride_changed_tensors[id(contiguous_leaf)] = contiguous_leaf
      recorded_out.append(contiguous_leaf)
    return pytree.tree_unflatten(recorded_out, out_spec)

  def _record_compiled_submod_outputs(
      self,
      node: torch.fx.Node,
      fake_out: Any,
      dynamic_output_mask: Sequence[bool] | None,
      reachable_mask: Sequence[bool] | None,
  ) -> Any:
    """Restrides masked TPU outputs and records reachable layout tracking.

    Args:
      node: Parent-graph `call_module` node for the compiled TPU submodule.
      fake_out: Propagated fake output pytree of the submodule.
      dynamic_output_mask: Pre-dedup per-output dynamic mask, or `None` when the
        compiled artifact does not expose one (e.g. `StaticCompiler`).
      reachable_mask: Per-output-leaf mask of outputs reachable from
        stride-changed inputs, or `None` when no input was stride-changed.

    Returns:
      `fake_out` with masked dynamic outputs rebuilt as contiguous offset-0
      `FakeTensor`s (unchanged when `dynamic_output_mask` is `None`).
    """
    if dynamic_output_mask is None:
      if reachable_mask is not None:
        self._mark_stride_changed_outputs(fake_out, reachable_mask)
      return fake_out
    effective_reachable = (
        reachable_mask
        if reachable_mask is not None
        else [False] * len(dynamic_output_mask)
    )
    # Compiled TPU submodules return PJRT buffers: outputs flagged in
    # `dynamic_output_mask` are always materialized as fresh contiguous
    # offset-0 tensors at runtime. Rebuild them as contiguous offset-0
    # FakeTensors here so downstream submodules match the runtime layout, and
    # record them for backward saved-activation alignment.
    fake_out = self._restride_dynamic_tpu_outputs_to_contiguous(
        fake_out,
        dynamic_output_mask,
        reachable_mask=effective_reachable,
    )
    if reachable_mask is not None:
      # Reachable unmasked static-shaped outputs can diverge in concrete stride
      # or offset from `real_mod` after dynamic-op lowering (e.g. slices lowered
      # to contiguous buffers); coerce only those slots at downstream TPU
      # boundaries so unrelated static siblings keep their layout.
      # TODO(b/582377587): Drop once lowered-layout inference lands.
      coerced_flags = [
          is_reachable
          and not is_dynamic
          and self._is_unmasked_strided_tensor(leaf)
          for leaf, is_dynamic, is_reachable in zip(
              pytree.tree_leaves(fake_out),
              dynamic_output_mask,
              reachable_mask,
              strict=True,
          )
      ]
      self._record_coerced_output_mask(node, fake_out, coerced_flags)
    return fake_out

  def run_node(self, n: torch.fx.Node) -> Any:
    """Intercepts submodule calls to compile them and propagate shapes."""
    args, kwargs = self.fetch_args_kwargs_from_env(n)
    new_args = []
    if not self.fake_mode:
      raise AssertionError("fake_mode must be set")

    # Use FakeTensors for tracing.
    for arg in args:
      if isinstance(arg, torch.Tensor) and not isinstance(arg, FakeTensor):
        new_args.append(self._convert_to_fake_tensor(arg))
      else:
        new_args.append(arg)

    has_stride_changed_inputs = False
    if n.op == "call_module":
      submod = self.fetch_attr(str(n.target))
      if isinstance(submod, torch.fx.GraphModule):
        # Extract stride-changed placeholders and rewrite any reachable view
        # ops to `aten.reshape.default` before running or compiling `submod`.
        has_stride_changed_inputs = rewrite_views_to_reshape.apply_for_args(
            submod, new_args, self.stride_changed_tensors.keys()
        )

    if n.op == "call_module" and (
        n.target in self.cpu_submods or n.target in self.eager_tpu_submods
    ):
      submod = self.fetch_attr(str(n.target))
      eager_arg_tpu_devices: dict[int, torch.device] = {}
      if n.target in self.eager_tpu_submods:
        self.eager_tpu_nodes.add(n)
        _restore_eager_tpu_constants(submod, extra_values=new_args)
        reload_phs = _pinned_host_reload_placeholders(submod.graph)
        fallback_tpu_device = _infer_tpu_device(submod, new_args)
        placeholders = [
            node for node in submod.graph.nodes if node.op == "placeholder"
        ]
        for i, (ph, arg) in enumerate(zip(placeholders, new_args)):
          if not (
              isinstance(arg, torch.Tensor)
              and arg.device.type == _Device.CPU
              and ph not in reload_phs
              and not compiler.has_is_pinned_host_attr(arg)
          ):
            continue
          ph_val = ph.meta.get("val")
          if (
              isinstance(ph_val, torch.Tensor)
              and ph_val.device.type == _Device.TPU
          ):
            eager_arg_tpu_devices[i] = ph_val.device
          elif (
              isinstance(ph_val, torch.Tensor)
              and ph_val.device.type == _Device.CPU
              and fallback_tpu_device is not None
              and not _feeds_while_loop_carry_or_cpu_output(ph)
          ):
            eager_arg_tpu_devices[i] = fallback_tpu_device
        if eager_arg_tpu_devices:
          tt_errors.internal_check(
              not kwargs,
              "Expected only positional args for eager-TPU modules",
          )
          # CPU-moved constants from CPU partitions arrive on CPU at runtime;
          # wrap the eager-TPU submodule to move them back to TPU.
          self.module.delete_submodule(str(n.target))
          self.module.add_submodule(
              str(n.target),
              _WrapperModule(
                  submod,
                  unwrap_singleton_tuple=False,
                  cpu_arg_devices=eager_arg_tpu_devices,
              ),
          )
        # Reuse existing AOTAutograd FakeTensor metadata so ops like
        # `while_loop_stack_output` are not re-traced with fresh unconstrained
        # unbacked symbols (which would fail bounds checks on downstream
        # `select`/`slice` and leak symbols into `shape_env`).
        leaves, spec = pytree.tree_flatten(submod.graph.output_node().args[0])
        if all(
            not isinstance(x, torch.fx.Node) or "val" in x.meta for x in leaves
        ):
          vals = [
              x.meta["val"] if isinstance(x, torch.fx.Node) else x
              for x in leaves
          ]
          if all(
              _matches_fake_mode(v, self.fake_mode)
              for v in pytree.tree_leaves(vals)
          ):
            cached_out = pytree.tree_unflatten(vals, spec)
            if has_stride_changed_inputs:
              # `cached_out` retains pre-restride strides to avoid re-tracing
              # unbacked symbols; downstream compiled TPU submodules rely on
              # `eager_tpu_arg_layouts` to coerce runtime buffers to match.
              self._mark_stride_changed_outputs(
                  cached_out,
                  self._reachable_stride_changed_mask(
                      submod, new_args, cached_out
                  ),
              )
            return cached_out
      eager_new_args = new_args
      if eager_arg_tpu_devices:
        with self.fake_mode:
          eager_new_args = [
              arg.to(eager_arg_tpu_devices[i])
              if i in eager_arg_tpu_devices
              else arg
              for i, arg in enumerate(new_args)
          ]
      # Eager submodules are not compiled, so only their output shapes are
      # propagated.
      with self.fake_mode, _allow_non_fake_inputs(self.fake_mode):
        eager_out = submod(*eager_new_args, **kwargs)
      if has_stride_changed_inputs:
        self._record_eager_submod_outputs(n, submod, new_args, eager_out)
      return eager_out

    if (
        n.op == "call_function"
        and n.target is operator.getitem
        and n.args
        and isinstance(n.args[0], torch.fx.Node)
        and (
            n.args[0] in self.eager_tpu_nodes
            or n.args[0] in self.coerced_output_masks
        )
    ):
      item = self.call_function(n.target, tuple(new_args), kwargs)
      if n.args[0] in self.eager_tpu_nodes:
        # Skip masked dynamic siblings (already contiguous at offset 0) so
        # downstream CPU and TPU submodules consuming only them stay untainted.
        if any(
            self._is_unmasked_strided_tensor(leaf)
            for leaf in pytree.tree_leaves(item)
        ):
          self.eager_tpu_nodes.add(n)
      else:
        sub_mask = operator.getitem(
            self.coerced_output_masks[n.args[0]], new_args[1]
        )
        if any(pytree.tree_leaves(sub_mask)):
          self.coerced_output_masks[n] = sub_mask
      return item

    if n.op == "call_module":
      real_mod = self.fetch_attr(str(n.target))

      eager_tpu_arg_indices = {
          i
          for i, arg_node in enumerate(n.args)
          if isinstance(arg_node, torch.fx.Node)
          and (
              arg_node in self.eager_tpu_nodes
              or self.coerced_output_masks.get(arg_node) is True
          )
          and self._is_unmasked_strided_tensor(new_args[i])
      }
      # Static-shaped outputs downstream of a restrided dynamic tensor can carry
      # un-lowered `SymInt` strides or storage offsets from `real_mod` (e.g.
      # `y[:, 2:6]` or `y[1, :4]`, including ones concretized mid-traversal)
      # after `propagate_symints` has already run, whereas lowered runtime
      # buffers carry concrete strides and offsets. Rebuild them as contiguous
      # offset-0 FakeTensors without emitting guards and coerce at runtime via
      # `eager_tpu_arg_layouts` (a no-op when already contiguous at offset 0).
      # TODO(b/582377587): Infer lowered concrete layouts for static-shaped
      # outputs (including those with concrete strides).
      static_symbolic_layout_indices = {
          i
          for i, arg in enumerate(new_args)
          if self._is_stride_changed_static_symbolic_layout(arg)
      }
      coerced_arg_indices = (
          eager_tpu_arg_indices | static_symbolic_layout_indices
      )
      eager_tpu_arg_layouts: list[
          tuple[int, tuple[int, ...] | None, tuple[int, ...] | None]
      ] = []
      normalized_eager_tpu_args: dict[int, torch.Tensor] = {}
      if coerced_arg_indices:
        with self.fake_mode:
          submod_args = []
          for i, arg in enumerate(new_args):
            if i in coerced_arg_indices:
              normalized_arg = self._coerce_submod_arg(
                  arg, force_contiguous=i in static_symbolic_layout_indices
              )
              submod_args.append(normalized_arg)
              normalized_eager_tpu_args[i] = normalized_arg
              stride = normalized_arg.stride()
              if any(isinstance(s, torch.SymInt) for s in stride):
                eager_tpu_arg_layouts.append(
                    (i, None, tuple(normalized_arg.dim_order()))
                )
              else:
                eager_tpu_arg_layouts.append(
                    (i, tuple(int(s) for s in stride), None)
                )
            else:
              submod_args.append(arg)
      else:
        submod_args = new_args

      # Copy the submodule's graph before compiling to prevent compiler-time
      # metadata mutation and structural corruption of nodes/inputs.
      comp_mod = _clone_graph_module(real_mod)
      if normalized_eager_tpu_args:
        ph_nodes = [
            node for node in comp_mod.graph.nodes if node.op == "placeholder"
        ]
        for idx, normalized_arg in normalized_eager_tpu_args.items():
          # `compile_submod` refreshes `val`, `example_value`, and `tensor_meta`
          # via `layout_utils.update_placeholder_tensor_meta` for stride-changed
          # inputs without emitting `ShapeEnv` guards on backed `SymInt`s.
          if id(normalized_arg) in self.stride_changed_tensors:
            continue
          ph = ph_nodes[idx]
          ph.meta["val"] = normalized_arg
          if "example_value" in ph.meta:
            ph.meta["example_value"] = normalized_arg
          if "tensor_meta" in ph.meta:
            ph.meta["tensor_meta"] = shape_prop._extract_tensor_metadata(  # pylint: disable=protected-access
                normalized_arg
            )
      donated_inputs: list[int] = []
      if self.donated_placeholders:
        tensor_args = [
            node_arg
            for node_arg, arg in zip(n.args, submod_args, strict=True)
            if isinstance(arg, torch.Tensor)
        ]
        donated_inputs = [
            idx
            for idx, node_arg in enumerate(tensor_args)
            if isinstance(node_arg, torch.fx.Node)
            and node_arg in self.donated_placeholders
        ]
      compiled_submod_real = self.compile_submod(
          comp_mod,
          submod_args,
          kwargs,
          submod_name=str(n.target),
          eager_tpu_arg_layouts=eager_tpu_arg_layouts,
          donated_inputs=donated_inputs,
      )

      # Propagate fake output shapes to downstream submodules. The submodule's
      # sunk-in constants are real (not fake) tensors, so the fake mode is
      # relaxed to accept them.
      with self.fake_mode, _allow_non_fake_inputs(self.fake_mode):
        fake_out = real_mod(*submod_args, **kwargs)
      # `compile_submod` always returns `_WrapperModule`, whose `submod` is a
      # `CompiledArtifact` in production (some unit-test stubs return a raw
      # `GraphModule`).
      compiled_artifact = compiled_submod_real.submod
      dynamic_output_mask = (
          compiled_artifact.dynamic_output_mask
          if isinstance(compiled_artifact, CompiledArtifact)
          else None
      )
      if dynamic_output_mask is not None or has_stride_changed_inputs:
        reachable_mask = (
            self._reachable_stride_changed_mask(real_mod, submod_args, fake_out)
            if has_stride_changed_inputs
            else None
        )
        fake_out = self._record_compiled_submod_outputs(
            n, fake_out, dynamic_output_mask, reachable_mask
        )

      # Stitch the compiled submodule back into the parent GraphModule
      self.module.delete_submodule(n.target)
      n.target = "compiled_" + n.target  # pyrefly:ignore [unsupported-operation]
      self.module.add_submodule(n.target, compiled_submod_real)
      return fake_out
    else:
      return getattr(self, n.op)(n.target, new_args, kwargs)


class _SplitCompiledExecutable(CompiledArtifact):
  """A CompiledArtifact supporting split submodules."""

  def __init__(
      self,
      target: torch.fx.GraphModule,
      recompile_fn: Callable[[], "_SplitCompiledExecutable"] | None = None,
      pg_to_num_collectives: Mapping[ProcessGroupId, int] | None = None,
      graph_module_str: str | None = None,
      has_tpu_subgraph_rng: bool = False,
      eager_tpu_uids: Mapping[str, str] | None = None,
  ):
    """Initializes a _SplitCompiledExecutable.

    Args:
      target: The split GraphModule.
      recompile_fn: Optional callable for recompiling the graph.
      pg_to_num_collectives: Mapping of ProcessGroupId to collective counts for
        this executable.
      graph_module_str: The optional unpartitioned graph module string for
        logging.
      has_tpu_subgraph_rng: Whether any non-compiled CPU or eager-TPU partition
        updates TPU RNG (directly or inside a HOP subgraph).
      eager_tpu_uids: Optional mapping from `_Device.EAGER_TPU` submodule target
        name to its precomputed unique identifier. If `None`, defaults to an
        empty mapping.
    """
    super().__init__()
    self.recompile_fn = recompile_fn
    self.pg_to_num_collectives = (
        pg_to_num_collectives if pg_to_num_collectives else {}
    )
    self._graph_module_str = graph_module_str
    self._has_tpu_subgraph_rng = has_tpu_subgraph_rng
    self._eager_tpu_uids = dict(eager_tpu_uids) if eager_tpu_uids else {}

    self._split_gm = target

  def _maybe_handshake_and_recompile(self) -> None:
    """Verifies rank consensus on dispatch when running in DISPATCH_STAGE."""
    if self.recompile_fn is None:
      return

    self.resolve()
    executable_unique_identifier = self.executable_unique_identifier()
    assert (
        executable_unique_identifier
    ), "Executable unique identifier is empty."

    fingerprints_match = _submit_handshake(
        executable_unique_identifier,
        self.pg_to_num_collectives,
        self._graph_module_str,
    )

    if not fingerprints_match:
      new_exec = self.recompile_fn()
      new_exec.resolve()
      self.__dict__.clear()
      self.__dict__.update(new_exec.__dict__)

  def __call__(self, *args: Any, **kwargs: Any) -> Any:
    self._maybe_handshake_and_recompile()

    if len(args) == 1 and isinstance(args[0], (list, tuple)):
      args = args[0]  # pyrefly: ignore[bad-assignment]
    return self._split_gm(*args)

  def __reduce__(self) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    """Enables pickling of the _SplitCompiledExecutable.

    This method is part of Python's pickle protocol. It returns a tuple
    containing:
      1. A callable (_unpickle_split_compiled_executable) that can be called to
         recreate the object.
      2. A tuple of arguments containing target (a split `GraphModule` or
         `GraphPickler`-serialized `bytes`), recompile_fn,
         pg_to_num_collectives, graph_module_str, has_tpu_subgraph_rng, and
         eager_tpu_uids.

    Returns:
      A tuple (callable, args_tuple) used by the pickle module to
      serialize the object.
    """
    self.resolve()
    serialized_target: torch.fx.GraphModule | bytes = (
        _pickle_split_gm(self._split_gm)
        if _has_higher_order_op(self._split_gm)
        else self._split_gm
    )
    return (
        _unpickle_split_compiled_executable,
        (
            serialized_target,
            self.recompile_fn,
            self.pg_to_num_collectives,
            self._graph_module_str,
            self._has_tpu_subgraph_rng,
            self._eager_tpu_uids,
        ),
    )

  @property
  def compiled_executables(self) -> Sequence[CompiledArtifact]:
    """Returns the list of underlying compiled executables."""
    return [
        module.submod
        for module in self._split_gm.children()
        if isinstance(module, _WrapperModule)
        and isinstance(module.submod, CompiledArtifact)
    ]

  @property
  def graph_module_debug_strs(self) -> Sequence[str]:
    """List of string representations of the FX graph module's code for each submodule."""
    return [
        s
        for exe in self.compiled_executables
        for s in exe.graph_module_debug_strs
    ]

  @property
  def mlir_texts(self) -> Sequence[str]:
    """List of MLIR text representations of the compiled submodule's code."""
    return [
        text for exe in self.compiled_executables for text in exe.mlir_texts
    ]

  def updates_default_generator_state(self) -> bool:
    return self._has_tpu_subgraph_rng or any(
        exe.updates_default_generator_state()
        for exe in self.compiled_executables
    )

  def resolve(self) -> None:
    """Waits for any pending background compilation in submodules to complete."""
    for exe in self.compiled_executables:
      exe.resolve()

  def _resolve(self) -> None:
    self.resolve()

  @property
  def is_resolved(self) -> bool:
    """Returns True if all submodule compilations are resolved."""
    return all(exe.is_resolved for exe in self.compiled_executables)

  def executable_unique_identifier(self) -> str:
    values: list[str] = []
    for node in self._split_gm.graph.nodes:
      if node.op != "call_module":
        continue
      target = str(node.target)
      mod = self._split_gm.get_submodule(target)
      inner = mod.submod if isinstance(mod, _WrapperModule) else mod
      if isinstance(inner, CompiledArtifact):
        values.append(inner.executable_unique_identifier())
      elif target in self._eager_tpu_uids:
        values.append(self._eager_tpu_uids[target])
    return ":".join(value for value in values if value)


def _fingerprint_graph_module(gm: torch.fx.GraphModule) -> str:
  """Fingerprints `gm` and all nested `GraphModule`s by generated code."""
  parts = [
      f"{path}:{mod.code}"
      for path, mod in gm.named_modules()
      if isinstance(mod, torch.fx.GraphModule)
  ]
  return str(tpu_torch_compile.fingerprint64("\n".join(parts)))


def _has_higher_order_op(module: torch.nn.Module) -> bool:
  """Returns whether `module` or any nested `GraphModule` invokes a HOP."""
  for mod in module.modules():
    if isinstance(mod, torch.fx.GraphModule):
      if any(
          isinstance(node.target, torch._ops.HigherOrderOperator)  # pylint: disable=protected-access
          for node in mod.graph.nodes
      ):
        return True
  return False


def _pickle_split_gm(split_gm: torch.fx.GraphModule) -> bytes:
  """Pickles `split_gm` structurally via `GraphPickler` (no re-tracing)."""
  # TODO: b/576283069 - Remove GraphPickler serialization once minimum OSS
  # PyTorch handles `Proxy` inputs to HOPs in `GraphModule.__reduce__`.
  # Standard `GraphModule.__reduce__` reconstructs graphs by symbolically
  # re-tracing generated Python source with `torch.fx.Proxy` arguments, which
  # fails on PyTorch builds whose `validate_subgraph_args_types` rejects
  # `Proxy` inputs to higher-order ops (such as `torch.cond`).
  # Retain only `stack_trace` metadata (matching `GraphModule.__reduce__`).
  options = _graph_pickler.Options(
      ops_filter=None,
      node_metadata_key_filter=lambda k: k == "stack_trace",
  )
  return _graph_pickler.GraphPickler.dumps(split_gm, options)


def _unpickle_split_gm(data: bytes) -> torch.fx.GraphModule:
  """Restores a `GraphPickler`-serialized `split_gm` and recompiles it."""
  fake_mode = FakeTensorMode(shape_env=symbolic_shapes.ShapeEnv())
  split_gm = _graph_pickler.GraphPickler.loads(data, fake_mode)
  tt_errors.internal_check(
      isinstance(split_gm, torch.fx.GraphModule),
      f"expected GraphModule, got {type(split_gm).__name__}",
  )
  assert isinstance(split_gm, torch.fx.GraphModule)
  for mod in split_gm.modules():
    if isinstance(mod, torch.fx.GraphModule):
      _register_output_namedtuple_globals(mod)
      mod.recompile()
  return split_gm


def _unpickle_split_compiled_executable(
    target: torch.fx.GraphModule | bytes,
    recompile_fn: Callable[[], "_SplitCompiledExecutable"] | None = None,
    pg_to_num_collectives: Mapping[ProcessGroupId, int] | None = None,
    graph_module_str: str | None = None,
    has_tpu_subgraph_rng: bool = False,
    eager_tpu_uids: Mapping[str, str] | None = None,
) -> _SplitCompiledExecutable:
  """Reconstructs a _SplitCompiledExecutable from target.

  This function is used as the callable in the tuple returned by
  _SplitCompiledExecutable.__reduce__, enabling the object to be unpickled.

  Args:
    target: The split GraphModule, or `GraphPickler`-serialized bytes.
    recompile_fn: Callable for recompiling the graph.
    pg_to_num_collectives: The mapping of process groups to collective counts.
    graph_module_str: The optional unpartitioned graph module string.
    has_tpu_subgraph_rng: Whether any non-compiled CPU or eager-TPU partition
      updates TPU RNG (directly or inside a HOP subgraph).
    eager_tpu_uids: Optional mapping from `_Device.EAGER_TPU` submodule target
      name to its precomputed unique identifier. If `None`, defaults to an empty
      mapping.

  Returns:
    A deserialized _SplitCompiledExecutable instance.
  """
  if isinstance(target, bytes):
    target = _unpickle_split_gm(target)
  return _SplitCompiledExecutable(
      target=target,
      recompile_fn=recompile_fn,
      pg_to_num_collectives=pg_to_num_collectives,
      graph_module_str=graph_module_str,
      has_tpu_subgraph_rng=has_tpu_subgraph_rng,
      eager_tpu_uids=eager_tpu_uids,
  )


def _format_node(node: torch.fx.Node) -> str:
  """Formats `node` with its source `file:lineno` if available."""
  target = node._pretty_print_target(node.target)  # pylint: disable=protected-access
  if node.stack_trace:
    trace = torch.fx.graph._parse_stack_trace(node.stack_trace)  # pylint: disable=protected-access
    if trace and trace.file:
      return f"{node.name}: {target} ({trace.file}:{trace.lineno})"
  return f"{node.name}: {target}"


def _calls_subgraph(module: torch.fx.GraphModule, node: torch.fx.Node) -> bool:
  """Returns whether `node` of `module` is a higher-order op with a subgraph."""
  return any(fx_utils.get_subgraph_modules(module, node))


def _unpacks_container(node: torch.fx.Node) -> bool:
  """Returns whether `node` unpacks a non-tensor container."""
  if node.target is not operator.getitem or not node.args:
    return False
  source = node.args[0]
  if not isinstance(source, torch.fx.Node):
    return False
  val = source.meta.get("example_value", source.meta.get("val"))
  return isinstance(val, (tuple, list, dict))


def _is_fully_spmd_safe(graph_module: torch.fx.GraphModule) -> bool:
  """Returns whether all ops that Dynamo traced are annotated `spmd_safe`.

  Under `torch.compile`, `spmd_safe` must cover the whole compiled graph.

  Args:
    graph_module: The FX graph module that Dynamo traced.

  Returns:
    Whether the graph has ops and all of them are `spmd_safe`.

  Raises:
    ValueError: If only some of the ops are `spmd_safe`.
  """
  safe_ops = []
  unsafe_ops = []
  for module in graph_module.modules():
    if not isinstance(module, torch.fx.GraphModule):
      continue
    for node in module.graph.nodes:
      if node.op in ("placeholder", "get_attr", "output"):
        continue
      # A higher-order op that calls a subgraph, and container `getitem`
      # unpackers, only pass values through. The subgraph's ops are checked
      # instead.
      if _calls_subgraph(module, node) or _unpacks_container(node):
        continue
      if (node.meta.get("custom") or {}).get(
          spmd_util.SPMD_SAFE_METADATA_KEY, False
      ):
        safe_ops.append(node)
      else:
        unsafe_ops.append(node)
  if safe_ops and unsafe_ops:
    examples = [_format_node(n) for n in unsafe_ops[:3]]
    raise ValueError(
        f"The graph is partially annotated with `spmd_safe`: {len(unsafe_ops)}"
        f" of {len(safe_ops) + len(unsafe_ops)} ops are not `spmd_safe`, e.g."
        f" {examples}. Under `torch.compile`, `spmd_safe` must cover the whole"
        " compiled function: either compile the `spmd_safe` function directly,"
        " or decorate the whole compiled function with `spmd_safe`."
    )
  return bool(safe_ops)


def _is_picklable_node_meta(key: str) -> bool:
  """Returns whether `node.meta[key]` is safe for `GraphPickler` to pickle."""
  # `_node_metadata_key_filter_safe` drops `nn_module_stack`,
  # `source_fn_stack`, and `fwd_source_fn_stack` (which can hold local
  # classes or callables), but not `fwd_nn_module_stack`. AOTAutograd copies
  # `nn_module_stack` to `fwd_nn_module_stack` on backward nodes, so local
  # `nn.Module` classes fail to pickle unless we drop it too.
  return (
      _graph_pickler._node_metadata_key_filter_safe(key)  # pylint: disable=protected-access
      and key != "fwd_nn_module_stack"
  )


@dataclasses.dataclass(frozen=True)
class _SnapshotState:
  """Inputs captured to recompile a graph split on collectives."""

  graph_module: torch.fx.GraphModule
  example_inputs: Sequence[InputType]
  is_fwd: bool
  module_name: str | None
  stride_changed_input_indices: tuple[int, ...] = ()


def _pickle_graph(state: _SnapshotState) -> bytes:
  """Pickles `state` with `GraphPickler`."""
  for example_input in state.example_inputs:
    if isinstance(example_input, torch.Generator):
      # Export-mode TPU generators raise a RuntimeError when `get_state()` is
      # called.
      raise pickle.PicklingError("Cannot pickle a graph with generator inputs.")
    # TODO: b/590227168 - Support pinned-host and custom-layout inputs.
    # `GraphPickler` does not preserve custom attributes on `FakeTensor`s.
    if (
        compiler.is_pinned_host_tensor(example_input)
        or getattr(example_input, "_tpu_device_layout", None) is not None
    ):
      raise pickle.PicklingError(
          "Cannot pickle a graph with pinned-host or custom-layout inputs."
      )
  # Default `_ops_filter_safe` only allows `aten`/`fbgemm` and rejects
  # `_c10d_functional` and `tpu` collectives. `ops_filter=None` pickles any
  # `torch.ops.*` op by dotted name (must be registered before `loads`).
  options = _graph_pickler.Options(
      ops_filter=None,
      node_metadata_key_filter=_is_picklable_node_meta,
  )
  return _graph_pickler.GraphPickler.dumps(state, options)


@dataclasses.dataclass(frozen=True)
class _RecompileFn:
  """Picklable callback that recompiles a graph split on collectives."""

  _split_compiler: "SplitCompiler"
  _state: _SnapshotState | bytes

  def __call__(self) -> _SplitCompiledExecutable:
    if isinstance(self._state, bytes):
      fake_mode = FakeTensorMode(shape_env=symbolic_shapes.ShapeEnv())
      state = _graph_pickler.GraphPickler.loads(self._state, fake_mode)
      if not isinstance(state, _SnapshotState):
        raise pickle.UnpicklingError(
            f"Expected _SnapshotState, got {type(state).__name__}."
        )
      graph_module = state.graph_module
    else:
      state = self._state
      graph_module = _clone_graph_module(state.graph_module)
    return self._split_compiler._compile_graph(  # pylint: disable=protected-access
        graph_module,
        state.example_inputs,
        state.is_fwd,
        materialize_collectives=True,
        module_name=state.module_name,
        stride_changed_input_indices=state.stride_changed_input_indices,
    )

  def __reduce__(self) -> tuple[Any, ...]:
    payload = (
        self._state
        if isinstance(self._state, bytes)
        else _pickle_graph(self._state)
    )
    return _RecompileFn, (self._split_compiler, payload)


def _node_meta_value(node: torch.fx.Node) -> Any:
  """Returns the traced example or fake value recorded on `node`."""
  val = node.meta.get("example_value")
  return node.meta.get("val") if val is None else val


def _copy_cpu_float_to_tpu(
    graph: torch.fx.Graph,
    item: Any,
    tpu_device: torch.device,
    insert_point: torch.fx.Node,
    transferred: MutableMapping[
        tuple[torch.fx.Node, torch.device], torch.fx.Node
    ],
) -> Any:
  """Copies a non-differentiable CPU float FX node to `tpu_device`."""
  if not isinstance(item, torch.fx.Node):
    return item
  val = _node_meta_value(item)
  if not (
      isinstance(val, torch.Tensor)
      and val.device.type == _Device.CPU
      and val.dtype.is_floating_point
      and not val.requires_grad
  ):
    return item
  cache_key = (item, tpu_device)
  if cache_key in transferred:
    return transferred[cache_key]
  with graph.inserting_before(insert_point):
    tpu_node = graph.call_function(
        torch.ops.aten._to_copy.default,  # pylint: disable=protected-access
        (item,),
        {"device": tpu_device},
    )
  if isinstance(val, FakeTensor):
    with val.fake_mode:
      moved_val = torch.ops.aten._to_copy.default(val, device=tpu_device)  # pylint: disable=protected-access
  else:
    moved_val = torch.ops.aten._to_copy.default(val, device=tpu_device)  # pylint: disable=protected-access
  if "val" in item.meta:
    tpu_node.meta["val"] = moved_val
  if "example_value" in item.meta or "val" not in item.meta:
    tpu_node.meta["example_value"] = moved_val
  if "tensor_meta" in item.meta:
    tpu_node.meta["tensor_meta"] = shape_prop._extract_tensor_metadata(  # pylint: disable=protected-access
        moved_val
    )
  transferred[cache_key] = tpu_node
  return tpu_node


def _advance_grad_mode_state(
    node: torch.fx.Node,
    grad_mode: bool,
    inference_mode: bool,
    inference_stack: MutableMapping[torch.fx.Node, tuple[bool, bool]],
) -> tuple[bool, bool, bool]:
  """Updates `(grad_mode, inference_mode)` for FX grad-mode transition ops."""
  if node.op != "call_function":
    return False, grad_mode, inference_mode
  if node.target is torch._C._set_grad_enabled:  # pylint: disable=protected-access
    enabled = node.args[0] if node.args else node.kwargs.get("mode", True)
    if not isinstance(enabled, torch.fx.Node):
      grad_mode = bool(enabled)
    return True, grad_mode, inference_mode
  if node.target is torch.autograd.grad_mode._enter_inference_mode:  # pylint: disable=protected-access
    inference_stack[node] = (grad_mode, inference_mode)
    mode = node.args[0] if node.args else node.kwargs.get("mode", True)
    if not isinstance(mode, torch.fx.Node):
      grad_mode = not bool(mode)
      inference_mode = bool(mode)
    return True, grad_mode, inference_mode
  if node.target is torch.autograd.grad_mode._exit_inference_mode:  # pylint: disable=protected-access
    if (
        node.args
        and isinstance(node.args[0], torch.fx.Node)
        and node.args[0] in inference_stack
    ):
      grad_mode, inference_mode = inference_stack.pop(node.args[0])
    return True, grad_mode, inference_mode
  return False, grad_mode, inference_mode


def _promote_while_loop_node_cpu_constants(
    graph: torch.fx.Graph,
    node: torch.fx.Node,
) -> bool:
  """Pre-stages read-only CPU float `additional_inputs` for one autograd loop."""
  carried_inputs = (
      node.args[2]
      if len(node.args) > 2
      else node.kwargs.get("carried_inputs", ())
  )
  additional_inputs = (
      node.args[3]
      if len(node.args) > 3
      else node.kwargs.get("additional_inputs", ())
  )
  input_leaves = pytree.tree_leaves((carried_inputs, additional_inputs))
  tpu_device = next(
      (
          leaf_val.device
          for leaf in input_leaves
          if isinstance(leaf, torch.fx.Node)
          and isinstance((leaf_val := _node_meta_value(leaf)), torch.Tensor)
          and leaf_val.device.type == _Device.TPU
      ),
      None,
  )
  if tpu_device is None:
    return False
  needs_grad = any(
      isinstance(leaf, torch.fx.Node)
      and isinstance((leaf_val := _node_meta_value(leaf)), torch.Tensor)
      and leaf_val.requires_grad
      for leaf in input_leaves
  )
  if not needs_grad:
    return False

  # Scope `transferred` per loop node so intervening CPU mutations are not
  # bypassed by stale cached copies.
  transferred: dict[tuple[torch.fx.Node, torch.device], torch.fx.Node] = {}
  new_additional = pytree.tree_map(
      lambda item: _copy_cpu_float_to_tpu(
          graph, item, tpu_device, node, transferred
      ),
      additional_inputs,
  )
  old_leaves = pytree.tree_leaves(additional_inputs)
  new_leaves = pytree.tree_leaves(new_additional)
  if all(new is old for new, old in zip(new_leaves, old_leaves, strict=True)):
    return False
  if len(node.args) > 3:
    node.update_arg(3, new_additional)
  else:
    node.update_kwarg("additional_inputs", new_additional)
  return True


def _promote_autograd_while_loop_cpu_constants(
    graph_module: torch.fx.GraphModule,
) -> None:
  """Stages read-only CPU float additional_inputs on TPU for autograd loops."""
  # TODO(b/597447470): Upstream `WhileLoopAutogradOp.backward` allocates CPU
  # float `init_grad_additional_inputs` carries for floating-point
  # `additional_inputs`. Pre-stage non-differentiable CPU float
  # `additional_inputs` on TPU before AOTAutograd so backward creates those
  # carries on TPU while `_SubmodCompiler` keeps invalid CPU carries
  # unpromoted.
  changed = False
  grad_mode = torch.is_grad_enabled()
  inference_mode = torch.is_inference_mode_enabled()
  inference_stack: dict[torch.fx.Node, tuple[bool, bool]] = {}

  for node in list(graph_module.graph.nodes):
    handled, grad_mode, inference_mode = _advance_grad_mode_state(
        node, grad_mode, inference_mode, inference_stack
    )
    if (
        not handled
        and grad_mode
        and not inference_mode
        and node.op == "call_function"
        and node.target is torch.ops.higher_order.while_loop
    ):
      changed |= _promote_while_loop_node_cpu_constants(
          graph_module.graph, node
      )

  if changed:
    graph_module.graph.lint()
    graph_module.recompile()


class SplitCompiler(compiler.Compiler):
  """Compiler that splits the graph on collectives and compiles submodules."""

  def __init__(self, base_compiler: compiler.Compiler):
    """Initializes the SplitCompiler.

    Args:
      base_compiler: The compiler for the submodules.
    """
    super().__init__(
        base_compiler.compilation_context, debug=base_compiler._debug
    )
    self.base_compiler = base_compiler
    # Set by `execute_pre_grad_passes`, which sees the graph before AOTAutograd.
    self._fully_spmd_safe = False

  def execute_pre_grad_passes(
      self,
      graph_module: torch.fx.GraphModule,
  ) -> None:
    # If the code that Dynamo traced is fully `spmd_safe`, we assume its
    # forward and backward pass are fully `spmd_safe` as well.
    self._fully_spmd_safe = _is_fully_spmd_safe(graph_module)
    _promote_autograd_while_loop_cpu_constants(graph_module)
    self.base_compiler.execute_pre_grad_passes(graph_module)

  def _compile_graph(
      self,
      graph_module: torch.fx.GraphModule,
      example_inputs: Sequence[InputType],
      is_fwd: bool = True,
      materialize_collectives: bool = True,
      module_name: str | None = None,
      stride_changed_input_indices: Iterable[int] = (),
      **kwargs,
  ) -> _SplitCompiledExecutable:
    """Splits the graph on collectives and devices and compiles the submodules.

    Args:
      graph_module: The FX GraphModule to partition and compile.
      example_inputs: Example inputs for tracing and compiling submodules.
      is_fwd: Whether this graph is a forward pass.
      materialize_collectives: Whether to split the graph at collective ops.
      module_name: Optional debug/profiling name prefix for submodules, or
        `None` to omit a prefix.
      stride_changed_input_indices: Indices into `example_inputs` whose runtime
        strides or `storage_offset` differ from the original trace after
        restriding saved dynamic TPU activations to contiguous. Empty for
        forward graphs and for backward graphs whose saved dynamic TPU outputs
        were already contiguous at offset 0.
      **kwargs: Additional keyword arguments forwarded to `base_compiler`.

    Returns:
      The compiled `_SplitCompiledExecutable`.
    """
    donatable_input_indices = (
        _extract_donatable_mutated_inputs(graph_module, example_inputs)
        if is_fwd and isinstance(self.base_compiler, compiler.StaticCompiler)
        else set()
    )
    graph_transform_observer.GraphTransformObserver(
        graph_module, "clone_mutated_returned_placeholders"
    ).apply_graph_pass(clone_mutated_returned_placeholders.apply)
    devices = _assign_devices(graph_module.graph)
    # Constants used on CPU stay CPU tensors. Compiled TPU partitions still
    # embed them when the base compiler marks its own copy of the graph, while
    # eager-TPU partitions restore skipped TPU-typed constants and transfer
    # CPU-moved constant inputs back to TPU in `_SubmodCompiler`.
    graph_transform_observer.GraphTransformObserver(
        graph_module, "mark_embedded_constants"
    ).apply_graph_pass(
        functools.partial(
            mark_embedded_constants.apply,
            skip_targets={
                str(node.target)
                for node, device in devices.items()
                if node.op == "get_attr" and device == _Device.CPU
            },
        )
    )
    graph_module.graph.lint()
    _register_output_namedtuple_globals(graph_module)
    graph_module.recompile()

    # A fully `spmd_safe` graph runs identically on all ranks, so its
    # collectives can be fused with the surrounding ops.
    split_collectives = materialize_collectives and not self._fully_spmd_safe

    partition_id = 0
    partition_map = {}
    # Each node runs in the earliest `_ScheduledStage` matching its `_Stage`
    # after its DAG inputs.
    stages: dict[torch.fx.Node, _ScheduledStage] = {}
    last_random_ops = {}
    subgraph_op_info_cache: dict[torch.fx.GraphModule, _SubgraphOpInfo] = {}
    has_tpu_subgraph_rng = False
    # Maps device-agnostic nodes to the partition id at their position.
    deferred = {}
    for node in graph_module.graph.nodes:
      # split_module does not partition these.
      if node.op in ("placeholder", "get_attr", "output"):
        continue

      device = devices[node]
      inputs = list(node.all_input_nodes)
      rng_devs = _node_rng_devices(
          graph_module, node, device, subgraph_op_info_cache
      )
      if device in (_Device.CPU, _Device.EAGER_TPU) and _Device.TPU in rng_devs:
        has_tpu_subgraph_rng = True
      for rng_dev in rng_devs:
        # Random ops on each physical device keep their order across CPU,
        # compiled-TPU, and eager-TPU partitions.
        inputs.append(last_random_ops.get(rng_dev))
        last_random_ops[rng_dev] = node
      stage = _ScheduledStage.after(stages[n] for n in inputs if n in stages)
      # `device` is None for unconstrained constants / SymInt ops (`deferred`).
      if device is not None:
        stage = stage.advance_to(_Stage(device))
      stages[node] = stage

      maybe_collective = getattr(node.target, "overloadpacket", node.target)
      is_collective = (
          node.op == "call_function"
          and collective_ops.is_collective_op(maybe_collective)
      )

      # `wait_tensor`` is a special case. It is a collective-related op, but it
      # should not be used to split the graph.
      # While tracing the graph in `fx_to_mlir` tracing a non-wait_tensor
      # collective will populate a global registry with TpuWork objects with the
      # key being the tensor Storage ptr.
      #
      # If we were to separate the corresponding wait_tensor as its own
      # submodule we would leak the inserted TpuWork objects.
      #
      # This is because the role of wait_tensor in PyTorch is to "pop" TpuWork
      # from the global registry.
      # Tracing wait_tensor separately means that it would receive a different
      # Storage ptr than the one used by the original collective so we would
      # never pop the TpuWork object from the global registry.
      if maybe_collective == torch.ops._c10d_functional.wait_tensor:  # pylint: disable=protected-access
        producer = _get_unique_wait_tensor_producer(node)
        if producer not in partition_map:
          raise ValueError("wait_tensor producer not found in partition map.")
        partition_map[node] = partition_map[producer]
        stages[node] = stages[producer]
      elif _is_getitem_of_collective(node):
        if node.args[0] not in partition_map:
          raise ValueError(
              "getitem of a collective producer not found in partition map."
          )
        partition_map[node] = partition_map[node.args[0]]
        stages[node] = stages[node.args[0]]
      elif is_collective and split_collectives:
        # Make sure the collective doesn't end up in the previous partition.
        partition_id += 1
        partition_map[node] = partition_id
        # Make sure the next node doesn't end up in a partition with the
        # collective.
        partition_id += 1
      elif device is None:
        deferred[node] = partition_id
      else:
        partition_map[node] = partition_id

    # Device-agnostic nodes, e.g. constant expressions that TPU programs can
    # embed, run in the partition of their first user. Those without users in
    # partitions, e.g. returned SymInts, default to TPU. TPU programs cannot
    # return values other than tensors, such as SymInts, so those are recomputed
    # in every partition that uses them.
    keys = {node: (partition_map[node], stages[node]) for node in partition_map}
    for node in reversed(deferred):
      user_keys = sorted({keys[user] for user in node.users if user in keys})
      if user_keys:
        keys[node] = user_keys[0]
      else:
        keys[node] = (
            deferred[node],
            stages[node].advance_to(_Stage(_Device.TPU)),
        )
      if _tensor_device_types(node):
        continue
      for key in user_keys[1:]:
        with graph_module.graph.inserting_after(node):
          duplicate = graph_module.graph.node_copy(node)
        node.replace_all_uses_with(
            duplicate,
            delete_user_cb=lambda user, key=key: keys.get(user) == key,
        )
        keys[duplicate] = key
    # Sorting the keys numbers partitions in an order that respects their
    # dependencies.
    partition_ids = {key: i for i, key in enumerate(sorted(set(keys.values())))}
    cpu_submods = {
        f"submod_{i}" for (_, stage), i in partition_ids.items() if stage.is_cpu
    }
    eager_tpu_submods = {
        f"submod_{i}"
        for (_, stage), i in partition_ids.items()
        if stage.stage.device == _Device.EAGER_TPU
    }
    # Warn when falling back to uncompiled eager TPU partitions so users know
    # part of the compiled function runs op-by-op on TPU.
    log_fn = logging.warning if eager_tpu_submods else logging.info
    log_fn(
        "Split graph into %d partitions, %d of which run on CPU and %d eagerly"
        " on TPU",
        len(partition_ids),
        len(cpu_submods),
        len(eager_tpu_submods),
    )

    # WARNING: agents tend to fix regressions by falling back to the base_compiler
    # if the number of partitions is 1.
    # This is because the split_module pass will sometimes do things that are
    # incompatible with the downstream torch_tpu stack so short circuiting masks
    # these issues.
    # The proper fix isn't to avoid splitting onto a single partition but
    # rather investigating what the incompatibility with the torch_tpu stack
    # is, and addressing that issue by altering or adding a consolidating fx pass.
    # The reason we ALWAYS want to go down the split_module path is that if we
    # skip it we are potentially going to hit the exact same issue once we have
    # to do actual splits. This will result in us solving the exact same
    # problem, just at a later, more convoluted stage.

    split_gm = split_module(
        graph_module,
        None,  # type: ignore[arg-type]
        lambda node: partition_ids[keys[node]],
    )
    _call_partitions_in_order(split_gm)
    _register_output_namedtuple_globals(split_gm)
    graph_transform_observer.GraphTransformObserver(
        split_gm, "sink_get_attr_constants"
    ).apply_gm_pass(sink_get_attr_constants.apply)
    graph_transform_observer.GraphTransformObserver(
        split_gm, "force_collectives_output"
    ).apply_gm_pass(force_collectives_output.apply)
    graph_transform_observer.GraphTransformObserver(
        split_gm, "propagate_symints"
    ).apply_gm_pass(propagate_symints.apply)
    graph_transform_observer.GraphTransformObserver(
        split_gm, "reorder_symints"
    ).apply_gm_pass(reorder_symints.apply)

    logging.debug("Split graph\n%s", LazyString(split_gm.print_readable))

    fake_mode = detect_fake_mode(example_inputs)
    if fake_mode is None:
      fake_mode = detect_fake_mode([
          node.meta["val"]
          for node in graph_module.graph.nodes
          if "val" in node.meta
      ])
    if fake_mode is None:
      fake_mode = torch._subclasses.fake_tensor.FakeTensorMode(  # pylint: disable=protected-access
          shape_env=symbolic_shapes.ShapeEnv(),
          static_shapes=True,
      )

    donated_placeholders: set[torch.fx.Node] = set()
    if donatable_input_indices:
      split_placeholders = split_gm.graph.find_nodes(op="placeholder")
      last_call_module = next(
          (
              node
              for node in reversed(split_gm.graph.nodes)
              if node.op == "call_module"
          ),
          None,
      )
      for idx in donatable_input_indices:
        placeholder = split_placeholders[idx]
        if list(placeholder.users) == [last_call_module]:
          donated_placeholders.add(placeholder)

    compiler_fn = functools.partial(
        self.base_compiler.__call__, is_fwd=is_fwd, **kwargs
    )
    stride_changed_tensors = [
        arg
        for idx in stride_changed_input_indices
        if isinstance(arg := example_inputs[idx], torch.Tensor)
    ]
    submod_compiler = _SubmodCompiler(
        split_gm,
        compiler_fn,
        fake_mode,
        base_module_name=module_name,
        cpu_submods=cpu_submods,
        eager_tpu_submods=eager_tpu_submods,
        donated_placeholders=donated_placeholders,
        stride_changed_tensors=stride_changed_tensors,
    )

    # See NOTE: [Deferring tensor pack/unpack hooks until runtime]
    with torch._dynamo.utils._disable_saved_tensors_hooks_during_tracing():  # pylint: disable=protected-access
      fw_or_bw_outputs = submod_compiler.run(*example_inputs)
    if is_fwd:
      # Only direct dynamic outputs of compiled TPU submodules are guaranteed
      # contiguous at offset 0 at runtime. Static-shaped stride-changed outputs
      # of compiled TPU submodules (e.g. `y[:, 2:6]`) and stride-changed outputs
      # of CPU or eager-TPU submodules (e.g. `y.to("cpu").t()`) are not marked
      # here because they may remain non-contiguous at runtime.
      # TODO(b/582377587): Propagate their layouts across the
      # forward-to-backward boundary.
      self.compilation_context.fw_output_is_dynamic_tpu = [
          isinstance(out, torch.Tensor)
          and id(out) in submod_compiler.dynamic_tpu_outputs
          for out in pytree.tree_leaves(fw_or_bw_outputs)
      ]
    split_gm.recompile()
    eager_tpu_uids: dict[str, str] = {}
    for name in eager_tpu_submods:
      submod = getattr(split_gm, name, None)
      if isinstance(submod, _WrapperModule):
        submod = submod.submod
      if isinstance(submod, torch.fx.GraphModule):
        eager_tpu_uids[name] = f"eager_tpu:{_fingerprint_graph_module(submod)}"
    return _SplitCompiledExecutable(
        target=split_gm,
        graph_module_str=graph_module.print_readable(print_output=False),
        has_tpu_subgraph_rng=has_tpu_subgraph_rng,
        eager_tpu_uids=eager_tpu_uids,
    )

  def __call__(
      self,
      graph_module: torch.fx.GraphModule,
      example_inputs: Sequence[InputType],
      is_fwd: bool = True,
      module_name: str | None = None,
  ) -> _SplitCompiledExecutable:
    """Splits the graph on collectives and compiles the submodules."""
    # Resolve `TracingContext` here rather than inside `_RecompileFn`, because
    # `_RecompileFn` executes later outside `TracingContext` where `fw_metadata`
    # (needed to map forward saved outputs to backward placeholders) is no
    # longer active.
    stride_changed_input_indices: tuple[int, ...] = ()
    fw_output_is_dynamic_tpu = self.compilation_context.fw_output_is_dynamic_tpu
    if (
        not is_fwd
        and fw_output_is_dynamic_tpu
        and any(fw_output_is_dynamic_tpu)
    ):
      tracing_ctx = _guards.TracingContext.try_get()
      example_inputs, stride_changed_input_indices = (
          layout_utils.restride_bw_dynamic_inputs_to_contiguous(
              graph_module,
              example_inputs,
              fw_output_is_dynamic_tpu,
              tracing_ctx,
              num_lifted_tokens=self.compilation_context.fw_num_lifted_tokens,
          )
      )

    handshake_stage = tpu_torch_compile.get_handshake_stage_env_var_once()
    materialize_collectives = env.get_bool_env_once(
        "TORCH_TPU_INTERNAL_MATERIALIZE_COLLECTIVE_TENSORS", default_value=True
    )

    should_handshake = False
    pg_to_num_collectives: Mapping[ProcessGroupId, int] = {}
    if handshake_stage != tpu_torch_compile.HandshakeStage.OFF:
      pg_to_num_collectives = process_group_utils.get_num_collectives_per_pg(
          graph_module
      )
      should_handshake = handshake.should_handshake(pg_to_num_collectives)
      if not materialize_collectives:
        should_handshake = False
        logging.warning(
            "Materialize collectives is set to False. Handshake will be "
            "skipped."
        )

    recompile_fn = None

    if (
        handshake_stage == tpu_torch_compile.HandshakeStage.COMPILE_STAGE
        and should_handshake
    ):
      fingerprint = tpu_torch_compile.fingerprint64(graph_module.code)
      fingerprints_match = _submit_handshake(
          str(fingerprint),
          pg_to_num_collectives,
          graph_module.print_readable(print_output=False),
      )
      materialize_collectives = not fingerprints_match
    elif (
        handshake_stage == tpu_torch_compile.HandshakeStage.DISPATCH_STAGE
        and should_handshake
    ):
      materialize_collectives = (
          False  # We set this so the first compilation doesn't split the graph
      )
      snapshot = _clone_graph_module(graph_module)
      _move_constants_to_cpu(snapshot)
      recompile_fn = _RecompileFn(
          self,
          _SnapshotState(
              snapshot,
              example_inputs,
              is_fwd,
              module_name,
              stride_changed_input_indices=stride_changed_input_indices,
          ),
      )

    executable = self._compile_graph(
        graph_module,
        example_inputs,
        is_fwd,
        materialize_collectives=materialize_collectives,
        module_name=module_name,
        stride_changed_input_indices=stride_changed_input_indices,
    )
    if is_fwd:
      # Capture the lifted-token count here (not in `_compile_graph`) while
      # `TracingContext` and forward-time `unlift_effect_tokens` are active, so
      # a later `_RecompileFn` call does not overwrite it.
      fw_mask = self.compilation_context.fw_output_is_dynamic_tpu
      if fw_mask and any(fw_mask):
        tracing_ctx = _guards.TracingContext.try_get()
        self.compilation_context.fw_num_lifted_tokens = (
            layout_utils.count_lifted_effect_tokens(tracing_ctx)
        )
      else:
        self.compilation_context.fw_num_lifted_tokens = 0

    executable.recompile_fn = recompile_fn
    executable.pg_to_num_collectives = pg_to_num_collectives

    return executable
