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
from torch._dynamo.utils import detect_fake_mode
from torch._inductor.utils import InputType
from torch._logging import LazyString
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
from torch_tpu._internal.compile import compiler
from torch_tpu._internal.compile import torch_tpu_compiled_executable
from torch_tpu._internal.compile import tpu_torch_compile
from torch_tpu._internal.compile.fx_passes import clone_mutated_returned_placeholders
from torch_tpu._internal.compile.fx_passes import force_collectives_output
from torch_tpu._internal.compile.fx_passes import mark_embedded_constants
from torch_tpu._internal.compile.fx_passes import propagate_symints
from torch_tpu._internal.compile.fx_passes import reorder_symints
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
      pg_collective_counts = copy.deepcopy(_RANK_COLLECTIVE_COUNTS)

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
  orig_additional_globals = codegen.additional_globals
  extra_globals = [(cls.__name__, cls) for cls in namedtuple_types]
  codegen.additional_globals = (
      lambda: list(orig_additional_globals()) + extra_globals
  )


class _Device(enum.StrEnum):
  """Execution device for a partitioned FX node."""

  CPU = "cpu"
  TPU = "tpu"


@functools.total_ordering
@dataclasses.dataclass(frozen=True)
class _Stage:
  """Execution domain of a partitioned submodule.

  Attributes:
    ORDER: The order in which stages repeat.
    device: Device on which the submodule runs (`_Device.CPU` or `_Device.TPU`).
  """

  ORDER: ClassVar[tuple[_Device, ...]] = (_Device.CPU, _Device.TPU)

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
  """A slot in the repeating sequence `CPU, TPU, CPU, TPU, ...`.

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


# Ops with these tags are never constant expressions, even if all their inputs
# are constants: tracing them into a TPU program would change their random
# stream or require concrete input values.
_NON_CONSTANT_OP_TAGS = frozenset({
    torch.Tag.nondeterministic_seeded,
    torch.Tag.data_dependent_output,
    torch.Tag.dynamic_output_shape,
})


def _tensor_device_types(node: torch.fx.Node) -> Set[str]:
  """Returns the device types of the tensors in the value of `node`."""
  return {
      leaf.device.type
      for leaf in pytree.tree_leaves(node.meta.get("val"))
      if isinstance(leaf, torch.Tensor)
  }


def _assign_devices(
    graph: torch.fx.Graph,
) -> dict[torch.fx.Node, _Device | None]:
  """Returns the device each node must run on, or None if any works.

  Nodes that produce CPU tensors run eagerly on CPU, as do nodes that produce no
  tensors from CPU tensors or values computed on CPU, e.g. `.item()` and
  arithmetic on its result. Other nodes that produce tensors, or that have no
  value metadata, run on TPU. Expressions computed only from `get_attr`
  constants are unconstrained since TPU programs embed constants, as are other
  nodes that touch no tensors, such as SymInt arithmetic. An unconstrained node
  runs on CPU if any of its users does.

  Tensors offloaded by `torch.ops.ao.offload`, and tensors computed from them,
  also run on TPU: fake tensors report them as CPU tensors, but TPU programs
  keep them in pinned host memory.

  Args:
    graph: The graph to assign devices to.

  Returns:
    A mapping from each node other than placeholders and outputs to
    `_Device.CPU`, `_Device.TPU`, or `None`.
  """
  # Registered when torch._functorch._activation_offloading is imported.
  offload = getattr(torch.ops.ao, "offload", None)
  constants = set()
  pinned_host = set()
  devices: dict[torch.fx.Node, _Device | None] = {}
  for node in graph.nodes:
    if node.op in ("placeholder", "output"):
      continue
    outputs = _tensor_device_types(node)
    op = getattr(node.target, "overloadpacket", node.target)
    if (offload is not None and op is offload) or (
        _Device.CPU in outputs
        and not pinned_host.isdisjoint(node.all_input_nodes)
    ):
      pinned_host.add(node)
      devices[node] = _Device.TPU
      continue
    inputs = set().union(*(
        _tensor_device_types(n)
        for n in node.all_input_nodes
        if n not in pinned_host
    ))
    if node.op == "get_attr" or (
        node.all_input_nodes
        and constants.issuperset(node.all_input_nodes)
        and len(inputs | outputs) <= 1
        and not _NON_CONSTANT_OP_TAGS.intersection(
            getattr(node.target, "tags", ())
        )
    ):
      constants.add(node)
      devices[node] = None
    elif _Device.CPU in outputs or (
        not outputs
        and (
            _Device.CPU in inputs
            or _Device.CPU in map(devices.get, node.all_input_nodes)
        )
    ):
      devices[node] = _Device.CPU
    else:
      devices[node] = _Device.TPU if outputs or "val" not in node.meta else None

  for node in reversed(devices):
    if devices[node] is None and any(
        devices.get(user) == _Device.CPU
        or (user.op == "output" and _Device.CPU in _tensor_device_types(node))
        for user in node.users
    ):
      devices[node] = _Device.CPU
  return devices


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


class _WrapperModule(torch.nn.Module):
  """Wrapper module for compiled submodules."""

  # Positions of arguments that are CPU tensors, e.g. outputs of CPU partitions.
  # TPU executables only accept TPU tensors, so these are transferred first.
  cpu_arg_indices: tuple[int, ...] = ()

  def __init__(
      self,
      submod: Callable[..., Any],
      unwrap_singleton_tuple: bool,
      cpu_arg_indices: Sequence[int] = (),
  ):
    super().__init__()
    self.submod = submod
    self.unwrap_singleton_tuple = unwrap_singleton_tuple
    self.cpu_arg_indices = tuple(cpu_arg_indices)

  def forward(self, *args: Any) -> Any:
    if self.cpu_arg_indices:
      device = torch.accelerator.current_accelerator()
      # `.to(device)` keeps the strides of dense tensors and makes the rest
      # contiguous, always with storage offset 0. `_SubmodCompiler.compile_submod`
      # compiles against the same layout.
      args = tuple(
          arg.to(device) if i in self.cpu_arg_indices else arg
          for i, arg in enumerate(args)
      )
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


def _normalize_materialized_tpu_fake_tensor(
    tensor: torch.Tensor,
    metadata_source: Any = None,
) -> torch.Tensor:
  """Returns a zero-offset FakeTensor copy matching PJRT outputs.

  Dynamic-shaped TPU outputs arrive contiguous at `storage_offset=0` because
  `FxOutputReconstructor` skips `ForceStrides` on dynamic shapes. Static-shaped
  outputs with concrete strides and symbolic offsets arrive at
  `storage_offset=0` with their exact strides preserved via `ForceStrides` and
  `ContiguousToView`, while static-shaped outputs with symbolic strides arrive
  with dense zero-offset strides preserving their stride order.
  """
  if not isinstance(
      tensor, torch._subclasses.FakeTensor  # pylint: disable=protected-access
  ):
    return tensor
  has_dyn_shape = any(
      isinstance(dim, torch.SymInt) and bool(dim.node.expr.free_symbols)
      for dim in tensor.shape
  )
  has_sym_stride = any(
      isinstance(st, torch.SymInt) and bool(st.node.expr.free_symbols)
      for st in tensor.stride()
  )
  if has_dyn_shape:
    normalized = tensor.new_empty(tuple(tensor.shape))
  elif not has_sym_stride:
    shape = tuple(int(dim) for dim in tensor.shape)
    concrete_strides = tuple(int(st) for st in tensor.stride())
    if 0 in shape or any(st < 0 for st in concrete_strides):
      normalized = tensor.new_empty(shape)
    else:
      span = 1 + sum(
          (size - 1) * stride
          for size, stride in zip(shape, concrete_strides, strict=True)
      )
      normalized = tensor.new_empty((span,)).as_strided(
          shape, concrete_strides, 0
      )
  elif tensor.ndim <= 1:
    normalized = tensor.new_empty(tuple(tensor.shape))
  else:
    concrete_stride_hints: list[int] = []
    for stride in tensor.stride():
      hint = (
          stride.node.hint if isinstance(stride, torch.SymInt) else int(stride)
      )
      if not isinstance(hint, int) or isinstance(hint, bool) or hint <= 0:
        concrete_stride_hints = []
        break
      concrete_stride_hints.append(hint)
    if concrete_stride_hints:
      order = sorted(
          range(tensor.ndim),
          key=lambda dim: (-concrete_stride_hints[dim], dim),
      )
      if order == list(range(tensor.ndim)):
        normalized = tensor.new_empty(tuple(tensor.shape))
      else:
        inv_order = [0] * tensor.ndim
        for pos, dim in enumerate(order):
          inv_order[dim] = pos
        base_shape = tuple(tensor.shape[dim] for dim in order)
        normalized = tensor.new_empty(base_shape).permute(*inv_order)
    else:
      normalized = tensor.new_empty(tuple(tensor.shape))
  if tensor.requires_grad:
    normalized.requires_grad_(True)
  for src in (tensor, metadata_source):
    if src is None:
      continue
    if hasattr(src, "_tpu_device_layout") and not hasattr(
        normalized, "_tpu_device_layout"
    ):
      normalized._tpu_device_layout = (  # pylint: disable=protected-access
          src._tpu_device_layout  # pylint: disable=protected-access
      )
    if hasattr(src, "_is_pinned_host") and not hasattr(
        normalized, "_is_pinned_host"
    ):
      normalized._is_pinned_host = (  # pylint: disable=protected-access
          src._is_pinned_host  # pylint: disable=protected-access
      )
  return normalized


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
      cpu_target = target.to("cpu")
      if isinstance(target, torch.nn.Parameter):
        _assign_attr(
            torch.nn.Parameter(cpu_target, requires_grad=target.requires_grad),
            gm,
            attr_target,
            _AttrKind.PARAMETER,
        )
      else:
        _assign_attr(cpu_target, gm, attr_target, _AttrKind.CONSTANT)


class _SubmodCompiler(torch.fx.interpreter.Interpreter):
  """Interpreter to propagate shape information and compile submodules.

  This class traverses the topologically-sorted split GraphModule sequentially,
  compiles all TPU submodules and propagates input/output shapes from one
  submodule to the next. CPU submodules are left uncompiled to run eagerly.
  """

  def __init__(
      self,
      module: torch.fx.GraphModule,
      compiler_fn: Callable[..., CompiledArtifact],
      fake_mode: torch._subclasses.fake_tensor.FakeTensorMode,
      base_module_name: str | None = None,
      cpu_submods: Collection[str] = frozenset(),
  ):
    super().__init__(module)
    self.compiler_fn = compiler_fn
    self.fake_mode = fake_mode
    self.base_module_name = base_module_name
    self.cpu_submods = cpu_submods
    self.has_multiple_submods = (
        sum(1 for n in module.graph.nodes if n.op == "call_module") > 1
    )
    # Tracks FakeTensors returned by compiled TPU submodules whose executables
    # materialize fresh zero-offset PJRT buffers at runtime.
    self.tpu_materialized_tensor_ids: set[int] = set()
    self._tpu_materialized_refs: list[torch.Tensor] = []

  def _record_tpu_materialized_fake_tensor(
      self, value: Any, artifact: CompiledArtifact
  ) -> Any:
    """Normalizes and records a FakeTensor output materialized on TPU."""
    if not isinstance(
        value, torch._subclasses.FakeTensor  # pylint: disable=protected-access
    ) or not artifact.materializes_fresh_output(value):
      return value
    materialized_tensor = _normalize_materialized_tpu_fake_tensor(value)
    self.tpu_materialized_tensor_ids.add(id(materialized_tensor))
    self._tpu_materialized_refs.append(materialized_tensor)
    return materialized_tensor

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

  def compile_submod(
      self,
      input_mod: torch.fx.GraphModule,
      args: Sequence[InputType],
      kwargs: Any,
      submod_name: str | None = None,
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
        torch.empty_like(arg) if i in cpu_arg_indices else arg
        for i, arg in enumerate(args)
    ]
    if self.tpu_materialized_tensor_ids:
      for placeholder, arg in zip(
          input_mod.graph.find_nodes(op="placeholder", sort=True),
          compile_args,
      ):
        if (
            isinstance(arg, torch.Tensor)
            and id(arg) in self.tpu_materialized_tensor_ids
        ):
          placeholder.meta["val"] = arg
          if "tensor_meta" in placeholder.meta:
            # pylint: disable=protected-access
            placeholder.meta["tensor_meta"] = (
                shape_prop._extract_tensor_metadata(arg)
            )
            # pylint: enable=protected-access
    compiled_submod_real = self.compiler_fn(
        input_mod, compile_args, module_name=full_submod_name
    )
    wrapper = _WrapperModule(
        compiled_submod_real, unwrap_singleton_tuple, cpu_arg_indices
    )
    return wrapper

  def run_node(self, n: torch.fx.Node) -> Any:
    """Intercepts submodule calls to compile them and propagate shapes."""
    args, kwargs = self.fetch_args_kwargs_from_env(n)
    new_args = []
    if not self.fake_mode:
      raise AssertionError("fake_mode must be set")

    # Use FakeTensors for tracing.
    for arg in args:
      if isinstance(arg, torch.Tensor) and not isinstance(
          arg, torch._subclasses.FakeTensor  # pylint: disable=protected-access
      ):
        new_args.append(self._convert_to_fake_tensor(arg))
      else:
        new_args.append(arg)

    if n.op == "call_module" and n.target in self.cpu_submods:
      # CPU submodules run eagerly, so only their output shapes are propagated.
      with self.fake_mode, _allow_non_fake_inputs(self.fake_mode):
        return self.fetch_attr(str(n.target))(*new_args, **kwargs)

    if n.op == "call_module":
      real_mod = self.fetch_attr(str(n.target))

      # Copy the submodule's graph before compiling to prevent compiler-time
      # metadata mutation and structural corruption of nodes/inputs.
      comp_mod = _clone_graph_module(real_mod)
      compiled_submod_real = self.compile_submod(
          comp_mod, new_args, kwargs, submod_name=str(n.target)
      )

      # Propagate fake output shapes to downstream submodules. The submodule's
      # sunk-in constants are real (not fake) tensors, so the fake mode is
      # relaxed to accept them.
      with self.fake_mode, _allow_non_fake_inputs(self.fake_mode):
        fake_out = real_mod(*new_args, **kwargs)
        if isinstance(compiled_submod_real, _WrapperModule) and isinstance(
            compiled_submod_real.submod, CompiledArtifact
        ):
          submod_artifact = compiled_submod_real.submod
          fake_out = pytree.tree_map(
              lambda val: self._record_tpu_materialized_fake_tensor(
                  val, submod_artifact
              ),
              fake_out,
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
  ):
    """Initializes a _SplitCompiledExecutable.

    Args:
      target: The split GraphModule.
      recompile_fn: Optional callable for recompiling the graph.
      pg_to_num_collectives: Mapping of ProcessGroupId to collective counts for
        this executable.
      graph_module_str: The optional unpartitioned graph module string for
        logging.
    """
    super().__init__()
    self.recompile_fn = recompile_fn
    self.pg_to_num_collectives = (
        pg_to_num_collectives if pg_to_num_collectives else {}
    )
    self._graph_module_str = graph_module_str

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
      2. A tuple of arguments containing target, recompile_fn,
         pg_to_num_collectives, and graph_module_str.

    Returns:
      A tuple (callable, args_tuple) used by the pickle module to
      serialize the object.
    """
    self.resolve()
    return (
        _unpickle_split_compiled_executable,
        (
            self._split_gm,
            self.recompile_fn,
            self.pg_to_num_collectives,
            self._graph_module_str,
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
    return any(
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
    values = [
        executable.executable_unique_identifier()
        for executable in self.compiled_executables
    ]
    return ":".join(value for value in values if value)


def _unpickle_split_compiled_executable(
    target: torch.fx.GraphModule,
    recompile_fn: Callable[[], "_SplitCompiledExecutable"] | None = None,
    pg_to_num_collectives: Mapping[ProcessGroupId, int] | None = None,
    graph_module_str: str | None = None,
) -> _SplitCompiledExecutable:
  """Reconstructs a _SplitCompiledExecutable from target.

  This function is used as the callable in the tuple returned by
  _SplitCompiledExecutable.__reduce__, enabling the object to be unpickled.

  Args:
    target: The split GraphModule.
    recompile_fn: Callable for recompiling the graph.
    pg_to_num_collectives: The mapping of process groups to collective counts.
    graph_module_str: The optional unpartitioned graph module string.

  Returns:
    A deserialized _SplitCompiledExecutable instance.
  """
  return _SplitCompiledExecutable(
      target=target,
      recompile_fn=recompile_fn,
      pg_to_num_collectives=pg_to_num_collectives,
      graph_module_str=graph_module_str,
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
  if not isinstance(node.target, torch._ops.HigherOrderOperator):  # pylint: disable=protected-access
    return False
  return any(
      arg.op == "get_attr"
      and isinstance(
          getattr(module, str(arg.target), None), torch.fx.GraphModule
      )
      for arg in node.all_input_nodes
  )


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


def _pickle_graph(state: _SnapshotState) -> bytes:
  """Pickles `state` with `GraphPickler`."""
  for example_input in state.example_inputs:
    if isinstance(example_input, torch.Generator):
      # Export-mode TPU generators abort in C++ when `get_state()` is called.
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
    )

  def __reduce__(self) -> tuple[Any, ...]:
    payload = (
        self._state
        if isinstance(self._state, bytes)
        else _pickle_graph(self._state)
    )
    return _RecompileFn, (self._split_compiler, payload)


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
    # Set during forward compilation so backward compilation knows which saved
    # tensors come from PJRT-materialized TPU forward outputs vs untouched
    # inputs.
    self._fw_output_is_tpu_materialized: list[bool] | None = None

  def execute_pre_grad_passes(
      self,
      graph_module: torch.fx.GraphModule,
  ) -> None:
    # If the code that Dynamo traced is fully `spmd_safe`, we assume its
    # forward and backward pass are fully `spmd_safe` as well.
    self._fully_spmd_safe = _is_fully_spmd_safe(graph_module)
    self.base_compiler.execute_pre_grad_passes(graph_module)

  def _normalize_saved_tpu_bw_inputs(
      self,
      graph_module: torch.fx.GraphModule,
      example_inputs: Sequence[InputType],
      fake_mode: FakeTensorMode,
      tracing_ctx: torch._guards.TracingContext | None,
      is_fwd: bool,
  ) -> list[InputType]:
    """Normalizes saved TPU forward activations in backward graphs.

    When a forward TPU submodule outputs a view tensor (e.g., `y = x[3:]` or
    `x[-2:].t()`), PJRT materializes a fresh zero-offset buffer. AOTAutograd
    only checks output strides when compiling the backward graph, leaving
    saved-tensor FakeTensors with stale `storage_offset` and larger storage.
    Rebuilding those saved-activation FakeTensors with `storage_offset=0`
    aligns backward compilation with the runtime buffers.

    Args:
      graph_module: The FX GraphModule being compiled.
      example_inputs: Original fake example inputs for `graph_module`.
      fake_mode: Active FakeTensorMode for creating replacement FakeTensors.
      tracing_ctx: Current TorchDynamo TracingContext, if any.
      is_fwd: Whether compiling the forward graph.

    Returns:
      A list of example inputs with saved TPU activation FakeTensors replaced
      by zero-offset copies when compiling backward.
    """
    normalized_example_inputs = list(example_inputs)
    fw_metadata = (
        getattr(tracing_ctx, "fw_metadata", None)
        if tracing_ctx is not None
        else None
    )
    if (
        is_fwd
        or self._fw_output_is_tpu_materialized is None
        or fw_metadata is None
        or fw_metadata.num_symints_saved_for_bw is None
        or fw_metadata.num_tensors_saved_with_no_vc_check is None
    ):
      return normalized_example_inputs

    saved_mask = self._fw_output_is_tpu_materialized[
        fw_metadata.tensors_saved_for_backwards_slice
    ]
    bw_placeholders = list(
        graph_module.graph.find_nodes(op="placeholder", sort=True)
    )
    bw_offset = fw_metadata.num_symints_saved_for_bw
    for saved_idx, is_tpu_materialized in enumerate(saved_mask):
      if not is_tpu_materialized:
        continue
      input_idx = bw_offset + saved_idx
      if input_idx >= len(bw_placeholders) or input_idx >= len(
          normalized_example_inputs
      ):
        continue
      placeholder = bw_placeholders[input_idx]
      val = placeholder.meta.get("val")
      if not isinstance(val, torch.Tensor):
        continue
      with getattr(val, "fake_mode", None) or fake_mode:
        new_val = _normalize_materialized_tpu_fake_tensor(
            val, metadata_source=normalized_example_inputs[input_idx]
        )
        placeholder.meta["val"] = new_val
        if "tensor_meta" in placeholder.meta:
          # pylint: disable=protected-access
          placeholder.meta["tensor_meta"] = shape_prop._extract_tensor_metadata(
              new_val
          )
          # pylint: enable=protected-access
        normalized_example_inputs[input_idx] = new_val
    return normalized_example_inputs

  def _compile_graph(
      self,
      graph_module: torch.fx.GraphModule,
      example_inputs: Sequence[InputType],
      is_fwd: bool = True,
      materialize_collectives: bool = True,
      module_name: str | None = None,
      **kwargs,
  ) -> _SplitCompiledExecutable:
    """Splits the graph on collectives and devices and compiles the submodules."""
    fake_mode = detect_fake_mode(example_inputs)
    if fake_mode is None:
      fake_mode = FakeTensorMode()
    tracing_ctx = torch._guards.TracingContext.try_get()
    normalized_example_inputs = self._normalize_saved_tpu_bw_inputs(
        graph_module, example_inputs, fake_mode, tracing_ctx, is_fwd
    )

    graph_transform_observer.GraphTransformObserver(
        graph_module, "clone_mutated_returned_placeholders"
    ).apply_graph_pass(clone_mutated_returned_placeholders.apply)
    devices = _assign_devices(graph_module.graph)
    # Constants used on CPU must stay CPU tensors. TPU partitions using them
    # still embed them when the base compiler marks its own copy of the graph.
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
    # Maps device-agnostic nodes to the partition id at their position.
    deferred = {}
    for node in graph_module.graph.nodes:
      # split_module does not partition these.
      if node.op in ("placeholder", "get_attr", "output"):
        continue

      device = devices[node]
      inputs = list(node.all_input_nodes)
      if torch.Tag.nondeterministic_seeded in getattr(node.target, "tags", ()):
        # Random ops on each device keep their order to draw the same values.
        inputs.append(last_random_ops.get(device))
        last_random_ops[device] = node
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
    logging.info(
        "Split graph into %d partitions, %d of which run on CPU",
        len(partition_ids),
        len(cpu_submods),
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

    compiler_fn = functools.partial(
        self.base_compiler.__call__, is_fwd=is_fwd, **kwargs
    )
    submod_compiler = _SubmodCompiler(
        split_gm,
        compiler_fn,
        fake_mode,
        base_module_name=module_name,
        cpu_submods=cpu_submods,
    )

    # See NOTE: [Deferring tensor pack/unpack hooks until runtime]
    with torch._dynamo.utils._disable_saved_tensors_hooks_during_tracing():  # pylint: disable=protected-access
      fw_or_bw_outputs = submod_compiler.run(*normalized_example_inputs)

    if is_fwd:
      flat_fw_outputs, _ = pytree.tree_flatten(fw_or_bw_outputs)
      self._fw_output_is_tpu_materialized = [
          isinstance(out, torch.Tensor)
          and id(out) in submod_compiler.tpu_materialized_tensor_ids
          for out in flat_fw_outputs
      ]

    split_gm.recompile()
    return _SplitCompiledExecutable(
        target=split_gm,
        graph_module_str=graph_module.print_readable(print_output=False),
    )

  def __call__(
      self,
      graph_module: torch.fx.GraphModule,
      example_inputs: Sequence[InputType],
      is_fwd: bool = True,
      module_name: str | None = None,
  ) -> _SplitCompiledExecutable:
    """Splits the graph on collectives and compiles the submodules."""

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
          _SnapshotState(snapshot, example_inputs, is_fwd, module_name),
      )

    executable = self._compile_graph(
        graph_module,
        example_inputs,
        is_fwd,
        materialize_collectives=materialize_collectives,
        module_name=module_name,
    )

    executable.recompile_fn = recompile_fn
    executable.pg_to_num_collectives = pg_to_num_collectives

    return executable
