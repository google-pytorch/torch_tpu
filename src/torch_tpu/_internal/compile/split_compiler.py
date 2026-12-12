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
from torch._functorch import config as functorch_config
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
from torch_tpu._internal.compile import compiler
from torch_tpu._internal.compile import torch_tpu_compiled_executable
from torch_tpu._internal.compile import tpu_torch_compile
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


def _is_statically_contiguous(tensor: torch.Tensor) -> bool:
  """Returns True if `tensor` is statically known row-major contiguous.

  Intentionally omits `storage_offset == 0` to match
  `shape_prop.TensorMetadata.memory_format` (`torch.contiguous_format` checks
  strides only, independent of `storage_offset`).
  """
  shape = tensor.shape
  strides = tensor.stride()
  if any(symbolic_shapes.statically_known_true(d == 0) for d in shape):
    return True
  expected_st = 1
  expected_clamped_st = 1
  for dim, st in zip(reversed(shape), reversed(strides), strict=True):
    if symbolic_shapes.statically_known_true(dim == 1):
      continue
    if not (
        symbolic_shapes.statically_known_true(st == expected_clamped_st)
        or symbolic_shapes.statically_known_true(st == expected_st)
    ):
      return False
    expected_st = expected_st * dim
    clamped_dim = (
        torch.sym_max(1, dim) if isinstance(dim, torch.SymInt) else max(1, dim)
    )
    expected_clamped_st = expected_clamped_st * clamped_dim
  return True


def _has_same_static_strides_and_offset(
    first: torch.Tensor, second: torch.Tensor
) -> bool:
  """Returns True if `first` and `second` statically share offset and strides."""
  return symbolic_shapes.statically_known_true(
      first.storage_offset() == second.storage_offset()
  ) and all(
      symbolic_shapes.statically_known_true(s1 == s2)
      for s1, s2 in zip(first.stride(), second.stride(), strict=True)
  )


def _update_placeholder_tensor_meta(
    placeholder: torch.fx.Node, tensor: torch.Tensor
) -> None:
  """Updates a placeholder's `val` and optional `tensor_meta` to `tensor`."""
  placeholder.meta["val"] = tensor
  existing_meta = placeholder.meta.get("tensor_meta")
  if isinstance(existing_meta, shape_prop.TensorMetadata):
    placeholder.meta["tensor_meta"] = shape_prop.TensorMetadata(
        shape=tensor.shape,
        dtype=tensor.dtype,
        requires_grad=tensor.requires_grad,
        stride=tensor.stride(),
        memory_format=(
            torch.contiguous_format
            if _is_statically_contiguous(tensor)
            else None
        ),
        is_quantized=existing_meta.is_quantized,
        qparams=existing_meta.qparams,
    )


@dataclasses.dataclass(frozen=True)
class _MaterializedOutputLayout:
  """Runtime stride/offset of a compiled TPU output needing metadata alignment.

  When `stride` is `None`, the output has a dynamic shape and PJRT materializes
  it as a fresh contiguous offset-0 buffer (`FxOutputReconstructor` skips
  `ForceStrides`). When `stride` is a concrete tuple of ints, the output has a
  static shape and `(stride, storage_offset)` records the concrete runtime
  layout produced by the lowered bucket graph (`ForceStrides`) or propagated
  from stride-changed inputs.

  Attributes:
    stride: Concrete runtime strides for static-shaped outputs, or `None` for
      dynamic-shaped outputs materialized as contiguous offset-0 buffers.
    storage_offset: Concrete element storage offset for static-shaped outputs.
  """

  stride: tuple[int, ...] | None = None
  storage_offset: int = 0


_UNANNOTATED_VIEW_OPS = frozenset({
    torch.ops.aten._unsafe_view.default,  # pylint: disable=protected-access
    torch.ops.aten.unsafe_chunk.default,
    torch.ops.aten.unsafe_split.Tensor,
    torch.ops.aten.unsafe_split_with_sizes.default,
})
_STRIDE_PRESERVING_OPS = frozenset({
    torch.ops.aten.clone.default,
    torch.ops.aten._to_copy.default,  # pylint: disable=protected-access
})
_METADATA_MUTATING_INPLACE_SCHEMAS = frozenset({
    "aten::resize_",
    "aten::resize_as_",
    "aten::set_",
})


def _get_bucket_specs(compiled_submod: CompiledArtifact) -> Sequence[Any]:
  """Returns dynamic bucket specs without resolving `AsyncCompiledArtifact`."""
  if isinstance(compiled_submod, AsyncCompiledArtifact):
    return ()
  return getattr(compiled_submod, "_bucket_specs", ())


def _make_strided_tensor(
    shape: tuple[int, ...],
    stride: tuple[int, ...],
    storage_offset: int,
    dtype: torch.dtype,
    template: torch.Tensor | None = None,
) -> torch.Tensor:
  """Creates a tensor with exact concrete `(shape, stride, storage_offset)`.

  Args:
    shape: Concrete output dimensions.
    stride: Concrete output strides.
    storage_offset: Concrete element offset into the backing buffer.
    dtype: Element dtype when allocating without `template`.
    template: Optional tensor whose `new_empty` allocates the backing buffer on
      the same device/dtype/FakeTensorMode. When `None`, allocates a CPU tensor
      via `torch.empty(..., dtype=dtype, device="cpu")`.

  Returns:
    A tensor view with exact `(shape, stride, storage_offset)`.
  """
  if any(dim == 0 for dim in shape):
    base_numel = storage_offset
  else:
    base_numel = (
        storage_offset
        + sum((dim - 1) * st for dim, st in zip(shape, stride, strict=True))
        + 1
    )
  base_size = (max(base_numel, 0),)
  if template is not None:
    base = template.new_empty(base_size)
  else:
    base = torch.empty(base_size, dtype=dtype, device="cpu")
  return base.as_strided(shape, stride, storage_offset)


def _is_replayable_layout_op(target: Any) -> bool:
  """Returns True if `target` can be replayed to derive output stride/offset."""
  if target is operator.getitem or target in _STRIDE_PRESERVING_OPS:
    return True
  if not isinstance(
      target, torch._ops.OpOverload  # pylint: disable=protected-access
  ):
    return False
  return target in _UNANNOTATED_VIEW_OPS or any(
      ret.alias_info is not None
      for ret in target._schema.returns  # pylint: disable=protected-access
  )


def _is_metadata_mutating_inplace_op(target: Any) -> bool:
  """Returns True if an in-place op may change arg 0's strides or offset."""
  if not isinstance(
      target, torch._ops.OpOverload  # pylint: disable=protected-access
  ):
    return False
  tags = getattr(target, "tags", ())
  if torch.Tag.inplace_view in tags:
    return True
  return (
      target._schema.name  # pylint: disable=protected-access
      in _METADATA_MUTATING_INPLACE_SCHEMAS
  )


def _tpu_op_targets(op_name: str) -> tuple[Any, ...]:
  """Returns `(op_packet, op_packet.default)` for a custom TPU op if present."""
  op = getattr(torch.ops.tpu, op_name, None)
  return (op, op.default) if op is not None else ()


def _eval_bucket_placeholder(
    node: torch.fx.Node,
    placeholder_to_idx: Mapping[torch.fx.Node, int],
    bounded_inputs: Sequence[Any],
) -> Any:
  """Materializes a bucket placeholder mirroring `placeholder_like` + `clone`."""
  idx = placeholder_to_idx.get(node)
  if idx is None or idx >= len(bounded_inputs):
    return None
  inp = bounded_inputs[idx]
  if isinstance(inp, torch.Tensor) and inp.layout == torch.strided:
    if not symbolic_shapes.has_free_symbols(
        (inp.shape, inp.stride(), inp.storage_offset())
    ):
      # Match `PyMakePlaceholderLike` (`storage_offset=0`) + `fx_to_mlir`'s
      # `x.clone()` (`preserve_format`, densifying non-dense strides).
      return _make_strided_tensor(
          tuple(int(dim) for dim in inp.shape),
          tuple(int(st) for st in inp.stride()),
          0,
          inp.dtype,
      ).clone()
    if (
        not symbolic_shapes.has_free_symbols(inp.shape)
        and _is_statically_contiguous(inp)
        and symbolic_shapes.statically_known_true(inp.storage_offset() == 0)
    ):
      return torch.empty(
          tuple(int(dim) for dim in inp.shape), dtype=inp.dtype, device="cpu"
      )
  elif isinstance(inp, (int, float, bool)):
    return inp
  return None


def _eval_contiguous_tpu_shape_op(
    node: torch.fx.Node,
    shape_arg_idx: int,
    kwarg_name: str,
    fallback_dtype: torch.dtype,
) -> torch.Tensor | None:
  """Synthesizes a contiguous offset-0 FakeTensor for a shape-arg TPU op."""
  raw_sizes = (
      node.args[shape_arg_idx]
      if len(node.args) > shape_arg_idx
      else node.kwargs.get(kwarg_name)
  )
  if not isinstance(raw_sizes, (list, tuple)):
    return None
  concrete_sizes = tuple(
      dim
      for dim in raw_sizes
      if isinstance(dim, int) and not isinstance(dim, bool)
  )
  if len(concrete_sizes) != len(raw_sizes):
    return None
  meta_val = node.meta.get("val")
  inp_meta = (
      node.args[0].meta.get("val")
      if node.args and isinstance(node.args[0], torch.fx.Node)
      else None
  )
  if isinstance(meta_val, torch.Tensor):
    dtype = meta_val.dtype
  elif isinstance(inp_meta, torch.Tensor):
    dtype = inp_meta.dtype
  else:
    dtype = fallback_dtype
  return torch.empty(concrete_sizes, dtype=dtype, device="cpu")


def _infer_bucket_static_output_layout(
    bucket_spec: Any,
    flat_idx: int,
    expected_num_outputs: int,
    expected_shape: tuple[int, ...],
    fallback_dtype: torch.dtype,
) -> _MaterializedOutputLayout | None:
  """Replays a single bucket graph output to recover its concrete layout."""
  bucket_gm = bucket_spec.graph_module
  output_node = next(
      (n for n in reversed(bucket_gm.graph.nodes) if n.op == "output"), None
  )
  if output_node is None:
    return None
  out_leaves = pytree.tree_leaves(output_node.args[0])
  if (
      len(out_leaves) != expected_num_outputs
      or flat_idx >= len(out_leaves)
      or not isinstance(out_leaves[flat_idx], torch.fx.Node)
  ):
    return None

  placeholders = bucket_gm.graph.find_nodes(op="placeholder", sort=True)
  placeholder_to_idx = {ph: i for i, ph in enumerate(placeholders)}
  bounded_inputs = bucket_spec.bounded_model_inputs
  contiguous_shape_ops = (
      (_tpu_op_targets("_dynamic_slice"), 2, "slice_sizes"),
      (_tpu_op_targets("_pad_real_to_static"), 2, "static_shape"),
      (_tpu_op_targets("_dynamic_reshape"), 2, "static_shape"),
      (_tpu_op_targets("_dynamic_broadcast"), 3, "static_shape"),
  )
  set_logical_targets = _tpu_op_targets("_set_dimension_logical_size")

  with unset_fake_temporarily(), FakeTensorMode():
    memo: dict[torch.fx.Node, Any] = {}

    def _eval(node: torch.fx.Node) -> Any:
      if node in memo:
        return memo[node]
      result: Any = None
      if node.op == "placeholder":
        result = _eval_bucket_placeholder(
            node, placeholder_to_idx, bounded_inputs
        )
      elif node.op == "call_function":
        for targets, shape_arg_idx, kwarg_name in contiguous_shape_ops:
          if node.target in targets:
            result = _eval_contiguous_tpu_shape_op(
                node, shape_arg_idx, kwarg_name, fallback_dtype
            )
            memo[node] = result
            return result
        if node.target in set_logical_targets:
          # `SetDimensionLogicalSize` returns a fresh contiguous offset-0 buffer.
          arg0 = (
              _eval(node.args[0])
              if node.args and isinstance(node.args[0], torch.fx.Node)
              else None
          )
          if isinstance(arg0, torch.Tensor):
            result = torch.empty(
                tuple(int(dim) for dim in arg0.shape),
                dtype=arg0.dtype,
                device="cpu",
            )
          else:
            meta_val = node.meta.get("val")
            if isinstance(
                meta_val, torch.Tensor
            ) and not symbolic_shapes.has_free_symbols(meta_val.shape):
              result = torch.empty(
                  tuple(int(dim) for dim in meta_val.shape),
                  dtype=meta_val.dtype,
                  device="cpu",
              )
        elif _is_replayable_layout_op(node.target):
          target_args = (
              node.target._schema.arguments  # pylint: disable=protected-access
              if isinstance(
                  node.target,
                  torch._ops.OpOverload,  # pylint: disable=protected-access
              )
              else ()
          )
          is_inplace_self = bool(
              target_args
              and target_args[0].alias_info is not None
              and target_args[0].alias_info.is_write
          )
          has_other_write = any(
              arg.alias_info is not None and arg.alias_info.is_write
              for arg in target_args[1:]
          )
          if is_inplace_self and not has_other_write:
            # Data-only in-place ops preserve arg 0's strides and offset;
            # metadata-mutating in-place ops (e.g. `transpose_`) do not.
            if (
                not _is_metadata_mutating_inplace_op(node.target)
                and node.args
                and isinstance(node.args[0], torch.fx.Node)
            ):
              result = _eval(node.args[0])
          elif not has_other_write:
            missing = False

            def _resolve(item: Any) -> Any:
              nonlocal missing
              if isinstance(item, torch.fx.Node):
                val = _eval(item)
                if val is None:
                  missing = True
                return val
              return item

            eval_args = pytree.tree_map(_resolve, node.args)
            eval_kwargs = pytree.tree_map(_resolve, node.kwargs)
            if (
                node.target
                is torch.ops.aten._to_copy.default  # pylint: disable=protected-access
            ):
              eval_kwargs = {
                  key: value
                  for key, value in eval_kwargs.items()
                  if key not in ("device", "pin_memory")
              }
            if not missing and callable(node.target):
              try:
                result = node.target(*eval_args, **eval_kwargs)
              except (RuntimeError, TypeError, ValueError, IndexError):
                result = None
        else:
          # Only synthesize a contiguous tensor for non-view ops whose static
          # metadata is already contiguous at offset 0 (preserving concrete
          # non-contiguous layouts from factories like `aten.empty_strided`).
          meta_val = node.meta.get("val")
          if (
              isinstance(meta_val, torch.Tensor)
              and meta_val.layout == torch.strided
              and not symbolic_shapes.has_free_symbols(meta_val.shape)
              and _is_statically_contiguous(meta_val)
              and symbolic_shapes.statically_known_true(
                  meta_val.storage_offset() == 0
              )
          ):
            result = torch.empty(
                tuple(int(dim) for dim in meta_val.shape),
                dtype=meta_val.dtype,
                device="cpu",
            )
      memo[node] = result
      return result

    eval_out = _eval(out_leaves[flat_idx])
    if (
        isinstance(eval_out, torch.Tensor)
        and eval_out.layout == torch.strided
        and not symbolic_shapes.has_free_symbols(
            (eval_out.shape, eval_out.stride(), eval_out.storage_offset())
        )
        and tuple(int(dim) for dim in eval_out.shape) == expected_shape
    ):
      return _MaterializedOutputLayout(
          stride=tuple(int(st) for st in eval_out.stride()),
          storage_offset=int(eval_out.storage_offset()),
      )
  return None


def _infer_lowered_static_output_layout(
    compiled_submod: CompiledArtifact,
    flat_idx: int,
    expected_num_outputs: int,
    template: FakeTensor,
) -> _MaterializedOutputLayout | None:
  """Infers the lowered concrete `(stride, storage_offset)` for a static output.

  When a dynamic TPU submodule returns a static-shaped view/slice of a dynamic
  tensor (e.g. `act[-2:, 1:4]`, `act[-2:].split(2, dim=1)[1]`, `act[-2:].T`,
  `act[1:3]`, or `aten.select(y, 1, 0)`), dynamic lowering replaces dynamic
  slice/reshape ops with fresh contiguous offset-0 buffers while keeping any
  trailing static view ops untouched, and `FxOutputReconstructor` enforces that
  lowered static layout via `ForceStrides`. Replaying every bucket graph in an
  isolated `FakeTensorMode` recovers the exact concrete `(stride,
  storage_offset)` when all buckets agree.

  Args:
    compiled_submod: Compiled TPU submodule artifact.
    flat_idx: Flat output index into the submodule's return pytree.
    expected_num_outputs: Total number of flat outputs returned by the
      submodule.
    template: Static-shaped FakeTensor output providing expected shape/dtype.

  Returns:
    The common `_MaterializedOutputLayout` across all dynamic buckets, or `None`
    if `_bucket_specs` is absent, replay fails, or buckets disagree on layout.
  """
  bucket_specs = _get_bucket_specs(compiled_submod)
  if not bucket_specs:
    return None
  expected_shape = tuple(int(dim) for dim in template.shape)
  common_layout: _MaterializedOutputLayout | None = None
  for bucket_spec in bucket_specs:
    bucket_layout = _infer_bucket_static_output_layout(
        bucket_spec,
        flat_idx,
        expected_num_outputs,
        expected_shape,
        template.dtype,
    )
    if bucket_layout is None:
      return None
    if common_layout is None:
      common_layout = bucket_layout
    elif bucket_layout != common_layout:
      return None
  return common_layout


def _normalize_materialized_dynamic_tpu_tensor(
    tensor: Any,
    layout: _MaterializedOutputLayout | None = None,
    metadata_source: object = None,
) -> tuple[Any, bool, bool]:
  """Normalizes a dynamic TPU FakeTensor to match its runtime layout.

  Dynamic-shaped TPU outputs (`layout.stride is None`) are materialized by PJRT
  as fresh contiguous offset-0 buffers (`FxOutputReconstructor` skips
  `ForceStrides`). Static-shaped outputs with a concrete `layout.stride` are
  rebuilt with the `(stride, storage_offset)` produced by the lowered bucket
  graph (`ForceStrides`) or propagated from stride-changed inputs.

  Args:
    tensor: Candidate output or saved-activation value.
    layout: Target `_MaterializedOutputLayout`. When `None`, defaults to
      contiguous offset-0 for dynamic-shaped FakeTensors and skips static-shaped
      FakeTensors.
    metadata_source: Optional source object to copy TorchTPU attributes from;
      when `None`, only attributes present on `tensor` are copied.

  Returns:
    `(normalized_tensor, is_normalized, stride_changed)` where `is_normalized`
    is True when `tensor` was rebuilt, and `stride_changed` is True when
    `tensor`'s strides or `storage_offset` are not statically known equal to
    `normalized_tensor`.
  """
  if not isinstance(tensor, FakeTensor) or tensor.layout != torch.strided:
    return tensor, False, False
  if layout is None:
    if not symbolic_shapes.has_free_symbols(tensor.shape):
      return tensor, False, False
    layout = _MaterializedOutputLayout()
  if layout.stride is None or symbolic_shapes.has_free_symbols(tensor.shape):
    normalized = tensor.new_empty(tuple(tensor.shape))
  else:
    normalized = _make_strided_tensor(
        tuple(int(d) for d in tensor.shape),
        layout.stride,
        layout.storage_offset,
        tensor.dtype,
        template=tensor,
    )
  if tensor.requires_grad:
    normalized.requires_grad_(True)
  for src in (tensor, metadata_source):
    if src is not None:
      compiler.copy_tpu_tensor_metadata(src, normalized)
  stride_changed = not _has_same_static_strides_and_offset(tensor, normalized)
  return normalized, True, stride_changed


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
      stride_changed_tensors: Sequence[torch.Tensor] = (),
  ):
    super().__init__(module)
    self.compiler_fn = compiler_fn
    self.fake_mode = fake_mode
    self.base_module_name = base_module_name
    self.cpu_submods = cpu_submods
    self.has_multiple_submods = (
        sum(1 for n in module.graph.nodes if n.op == "call_module") > 1
    )
    # Tracks compiled TPU outputs whose runtime layout needs alignment (either
    # dynamic-shaped outputs materialized as contiguous offset-0 buffers, or
    # static-shaped outputs with lowered concrete `(stride, storage_offset)`).
    # Keeping strong refs by `id()` prevents Python from recycling temp ids.
    self.dynamic_tpu_outputs: dict[
        int, tuple[torch.Tensor, _MaterializedOutputLayout]
    ] = {}
    # Tracks all FakeTensors whose runtime strides or `storage_offset` may
    # differ from trace time (normalized saved backward inputs, dynamic TPU
    # outputs whose strides changed, and downstream submodule outputs consuming
    # them) for view rewriting and placeholder metadata updates.
    self.stride_changed_tensors: dict[int, torch.Tensor] = {
        id(t): t for t in stride_changed_tensors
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

    `split_module` copies pre-normalization `val`/`tensor_meta` (stale strides
    or non-zero `storage_offset`) onto submodule placeholders. Updating those
    placeholders to match `compile_args` keeps downstream passes (e.g.
    `InputDynamicViewPass`) and lowering consistent with the actual runtime
    buffer strides.
    """
    if not self.stride_changed_tensors:
      return
    for placeholder, raw_arg, arg in zip(
        input_mod.graph.find_nodes(op="placeholder", sort=True),
        args,
        compile_args,
        strict=True,
    ):
      if isinstance(arg, torch.Tensor) and any(
          id(leaf) in self.stride_changed_tensors
          for leaf in pytree.tree_leaves(raw_arg)
      ):
        _update_placeholder_tensor_meta(placeholder, arg)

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
    self._update_stride_changed_placeholder_meta(input_mod, args, compile_args)
    compiled_submod_real = self.compiler_fn(
        input_mod, compile_args, module_name=full_submod_name
    )
    wrapper = _WrapperModule(
        compiled_submod_real, unwrap_singleton_tuple, cpu_arg_indices
    )
    return wrapper

  def _normalize_compiled_tpu_outputs(
      self,
      compiled_submod: CompiledArtifact,
      fake_out: Any,
      has_stride_changed_inputs: bool,
  ) -> Any:
    """Normalizes compiled TPU submodule FakeTensor outputs to runtime layouts."""
    flat_out, out_spec = pytree.tree_flatten(fake_out)
    has_buckets = bool(_get_bucket_specs(compiled_submod))
    recorded_out = []
    for flat_idx, val in enumerate(flat_out):
      target_layout: _MaterializedOutputLayout | None = None
      has_dynamic_shape = False
      if isinstance(val, FakeTensor) and val.layout == torch.strided:
        has_dynamic_shape = symbolic_shapes.has_free_symbols(val.shape)
        if has_dynamic_shape:
          target_layout = _MaterializedOutputLayout()
        else:
          has_symbolic_stride_or_offset = symbolic_shapes.has_free_symbols(
              val.stride()
          ) or symbolic_shapes.has_free_symbols(val.storage_offset())
          is_bucketed_non_contiguous = has_buckets and (
              not _is_statically_contiguous(val)
              or not symbolic_shapes.statically_known_true(
                  val.storage_offset() == 0
              )
          )
          if has_symbolic_stride_or_offset or is_bucketed_non_contiguous:
            target_layout = _infer_lowered_static_output_layout(
                compiled_submod, flat_idx, len(flat_out), val
            )
      if target_layout is not None:
        norm_val, is_normalized, stride_changed = (
            _normalize_materialized_dynamic_tpu_tensor(
                val, layout=target_layout
            )
        )
        if not has_dynamic_shape and not stride_changed:
          norm_val = val
          if has_stride_changed_inputs:
            self.dynamic_tpu_outputs[id(norm_val)] = (norm_val, target_layout)
        elif is_normalized:
          self.dynamic_tpu_outputs[id(norm_val)] = (norm_val, target_layout)
      else:
        norm_val, stride_changed = val, False
        # Downstream static submodules consuming stride-changed inputs may
        # propagate updated concrete strides to outputs saved for backward.
        if (
            has_stride_changed_inputs
            and isinstance(val, FakeTensor)
            and val.layout == torch.strided
            and not symbolic_shapes.has_free_symbols(
                (val.shape, val.stride(), val.storage_offset())
            )
        ):
          self.dynamic_tpu_outputs[id(val)] = (
              val,
              _MaterializedOutputLayout(
                  stride=tuple(int(s) for s in val.stride()),
                  storage_offset=int(val.storage_offset()),
              ),
          )
      # Mark the output as stride-changed if normalization altered its
      # strides/offset, or conservatively if this submodule consumed any
      # stride-changed input (propagating through view/transpose ops).
      if isinstance(norm_val, torch.Tensor) and (
          stride_changed or has_stride_changed_inputs
      ):
        self.stride_changed_tensors[id(norm_val)] = norm_val
      recorded_out.append(norm_val)
    return pytree.tree_unflatten(recorded_out, out_spec)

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

    has_stride_changed_inputs = False
    if n.op == "call_module":
      submod = self.fetch_attr(str(n.target))
      if isinstance(submod, torch.fx.GraphModule):
        # Extract stride-changed placeholders and rewrite any reachable view
        # ops to `aten.reshape.default` before running or compiling `submod`.
        has_stride_changed_inputs = rewrite_views_to_reshape.apply_for_args(
            submod, new_args, self.stride_changed_tensors
        )

    if n.op == "call_module" and n.target in self.cpu_submods:
      # CPU submodules run eagerly, so only their output shapes are propagated.
      with self.fake_mode, _allow_non_fake_inputs(self.fake_mode):
        cpu_out = self.fetch_attr(str(n.target))(*new_args, **kwargs)
      if has_stride_changed_inputs:
        # Conservatively mark every CPU submodule output tensor as
        # stride-changed rather than doing fine-grained per-op taint analysis
        # over eager CPU ops. Downstream this only refreshes placeholder
        # metadata to the propagated FakeTensor and rewrites reachable views to
        # `aten.reshape.default`, both of which are safe no-ops when strides did
        # not actually change.
        for leaf in pytree.tree_leaves(cpu_out):
          if isinstance(leaf, torch.Tensor):
            self.stride_changed_tensors[id(leaf)] = leaf
      return cpu_out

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
          # Compiled TPU submodules return PJRT buffers: dynamic-shaped outputs
          # are always materialized as fresh contiguous offset-0 tensors, while
          # static-shaped slices/views of dynamic tensors receive the lowered
          # bucket graph's concrete `(stride, offset)` via `ForceStrides`.
          # Normalize each such output here so downstream submodules see the
          # true runtime layout, and record it for backward alignment.
          fake_out = self._normalize_compiled_tpu_outputs(
              compiled_submod_real.submod,
              fake_out,
              has_stride_changed_inputs,
          )
        elif has_stride_changed_inputs:
          # Non-compiled submodules consuming stride-changed inputs may return
          # tensors with updated strides; conservatively mark all outputs.
          for leaf in pytree.tree_leaves(fake_out):
            if isinstance(leaf, torch.Tensor):
              self.stride_changed_tensors[id(leaf)] = leaf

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
    # Tracks the runtime layout of forward TPU outputs that require backward
    # saved-activation alignment (contiguous offset-0 for dynamic-shaped
    # outputs, or the concrete `(stride, storage_offset)` for static-shaped
    # outputs from lowered bucket graphs or stride-changed inputs).
    self._fw_output_layouts: list[_MaterializedOutputLayout | None] | None = (
        None
    )

  def _normalize_saved_tpu_bw_inputs(
      self,
      graph_module: torch.fx.GraphModule,
      example_inputs: Sequence[InputType],
      tracing_ctx: torch._guards.TracingContext | None,
  ) -> tuple[Sequence[InputType], tuple[int, ...]]:
    """Normalizes dynamic TPU saved activations in backward graphs.

    Mutates matching placeholder metadata in `graph_module` in place. Returns
    `(normalized_example_inputs, stride_changed_input_indices)`, or
    `(example_inputs, ())` when `tracing_ctx` or forward metadata is absent.
    """
    fw_metadata = tracing_ctx.fw_metadata if tracing_ctx is not None else None
    if (
        self._fw_output_layouts is None
        or fw_metadata is None
        or fw_metadata.num_symints_saved_for_bw is None
        # `tensors_saved_for_backwards_slice` asserts this field is not None.
        or getattr(fw_metadata, "num_tensors_saved_with_no_vc_check", 0) is None
        # Multi-inner-tensor subclasses expand forward outputs relative to
        # outer `fw_metadata` indices; skip alignment if any are present.
        or any(
            getattr(meta, "arg_count", 1) != 1
            for meta in (
                getattr(fw_metadata, "subclass_fw_graph_out_meta", None) or ()
            )
        )
    ):
      return example_inputs, ()
    saved_slice = fw_metadata.tensors_saved_for_backwards_slice
    if saved_slice is None:
      return example_inputs, ()

    # Forward graph outputs start with any lifted effect tokens before
    # AOTAutograd's standard output layout, so skip them before applying
    # `tensors_saved_for_backwards_slice` to locate saved activation layouts.
    num_tokens = (
        0 if functorch_config.unlift_effect_tokens else len(fw_metadata.tokens)
    )
    saved_layouts = self._fw_output_layouts[num_tokens:][saved_slice]
    if not any(saved_layouts):
      return example_inputs, ()

    normalized_example_inputs = list(example_inputs)
    bw_placeholders = list(
        graph_module.graph.find_nodes(op="placeholder", sort=True)
    )
    # AOTAutograd places saved SymInt inputs before saved activation tensors at
    # the start of the backward graph's placeholder list.
    bw_offset = fw_metadata.num_symints_saved_for_bw
    restrided_placeholders: list[torch.fx.Node] = []
    stride_changed_indices: list[int] = []
    for saved_idx, output_layout in enumerate(saved_layouts):
      if output_layout is None:
        continue
      input_idx = bw_offset + saved_idx
      if input_idx >= len(bw_placeholders) or input_idx >= len(
          normalized_example_inputs
      ):
        continue
      placeholder = bw_placeholders[input_idx]
      val = placeholder.meta.get("val")
      if not isinstance(val, FakeTensor) or (
          output_layout.stride is not None
          and len(output_layout.stride) != val.ndim
      ):
        continue
      # Rebuild the saved activation with the exact runtime layout returned by
      # forward (contiguous offset-0 for dynamic-shaped outputs, or the lowered
      # concrete `(stride, storage_offset)` for static-shaped views), then
      # refresh both the placeholder metadata and `example_inputs`.
      with val.fake_mode:
        new_val, is_normalized, stride_changed = (
            _normalize_materialized_dynamic_tpu_tensor(
                val,
                layout=output_layout,
                metadata_source=normalized_example_inputs[input_idx],
            )
        )
        if not is_normalized:
          continue
        _update_placeholder_tensor_meta(placeholder, new_val)
        normalized_example_inputs[input_idx] = new_val
        if stride_changed:
          restrided_placeholders.append(placeholder)
          stride_changed_indices.append(input_idx)
    # Rewrite view ops reachable from restrided saved activations so backward
    # tracing/lowering does not fail on stale trace-time strides.
    rewrite_views_to_reshape.apply(graph_module, restrided_placeholders)
    return normalized_example_inputs, tuple(stride_changed_indices)

  def execute_pre_grad_passes(
      self,
      graph_module: torch.fx.GraphModule,
  ) -> None:
    # If the code that Dynamo traced is fully `spmd_safe`, we assume its
    # forward and backward pass are fully `spmd_safe` as well.
    self._fully_spmd_safe = _is_fully_spmd_safe(graph_module)
    self.base_compiler.execute_pre_grad_passes(graph_module)

  def _compile_graph(
      self,
      graph_module: torch.fx.GraphModule,
      example_inputs: Sequence[InputType],
      is_fwd: bool = True,
      materialize_collectives: bool = True,
      module_name: str | None = None,
      stride_changed_input_indices: Sequence[int] = (),
      **kwargs,
  ) -> _SplitCompiledExecutable:
    """Splits the graph on collectives and devices and compiles the submodules.

    Args:
      graph_module: The FX GraphModule to partition and compile.
      example_inputs: Example inputs for tracing and compiling submodules.
      is_fwd: Whether this graph is a forward pass.
      materialize_collectives: Whether to split the graph at collective ops.
      module_name: Optional debug/profiling name prefix for submodules.
      stride_changed_input_indices: Indices into `example_inputs` whose runtime
        strides or `storage_offset` differ from the original trace after
        normalizing saved dynamic TPU activations. Empty for forward graphs and
        for backward graphs whose saved dynamic TPU outputs were already
        contiguous at offset 0.
      **kwargs: Additional keyword arguments forwarded to `base_compiler`.

    Returns:
      The compiled `_SplitCompiledExecutable`.
    """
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

    fake_mode = detect_fake_mode(example_inputs)
    if fake_mode is None:
      fake_mode = torch._subclasses.fake_tensor.FakeTensorMode()  # pylint: disable=protected-access

    compiler_fn = functools.partial(
        self.base_compiler.__call__, is_fwd=is_fwd, **kwargs
    )
    stride_changed_tensors = [
        example_inputs[idx]
        for idx in stride_changed_input_indices
        if 0 <= idx < len(example_inputs)
        and isinstance(example_inputs[idx], torch.Tensor)
    ]
    submod_compiler = _SubmodCompiler(
        split_gm,
        compiler_fn,
        fake_mode,
        base_module_name=module_name,
        cpu_submods=cpu_submods,
        stride_changed_tensors=stride_changed_tensors,
    )

    # See NOTE: [Deferring tensor pack/unpack hooks until runtime]
    with torch._dynamo.utils._disable_saved_tensors_hooks_during_tracing():  # pylint: disable=protected-access
      fw_or_bw_outputs = submod_compiler.run(*example_inputs)
    if is_fwd:
      flat_fw_outputs, _ = pytree.tree_flatten(fw_or_bw_outputs)
      self._fw_output_layouts = [
          submod_compiler.dynamic_tpu_outputs.get(id(out), (None, None))[1]
          if isinstance(out, torch.Tensor)
          else None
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
    # Normalize saved dynamic TPU backward activations before snapshotting for
    # DISPATCH_STAGE recompilation so `_RecompileFn` (which runs outside
    # TracingContext) inherits the normalized graph and example inputs.
    stride_changed_input_indices: tuple[int, ...] = ()
    if not is_fwd and self._fw_output_layouts is not None:
      tracing_ctx = torch._guards.TracingContext.try_get()
      example_inputs, stride_changed_input_indices = (
          self._normalize_saved_tpu_bw_inputs(
              graph_module, example_inputs, tracing_ctx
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

    executable.recompile_fn = recompile_fn
    executable.pg_to_num_collectives = pg_to_num_collectives

    return executable
