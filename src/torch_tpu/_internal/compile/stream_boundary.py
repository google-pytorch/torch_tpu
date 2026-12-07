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

"""Stream and event boundary handling for `torch.compile` on TPU."""

from collections.abc import Callable, Mapping, Set
import copy
import dataclasses
import functools
import operator
from typing import Any, TypeAlias

import torch
from torch._dynamo import exc as dynamo_exc
from torch._dynamo import graph_bytecode_inputs
from torch._subclasses.fake_tensor import unset_fake_temporarily
from torch.utils import _pytree as pytree
from torch_tpu._internal import warnings as warning_categories
from torch_tpu._internal.utils import tt_warnings
from torch_tpu._internal.utils import utils

# PyTorch snapshots forward stream objects onto autograd ctx from 2.14 on.
BACKWARD_SEES_FORWARD_STREAMS = utils.get_torch_version() >= (2, 14)

# A record or synchronize of a compiled graph, as (kind, arguments):
#   ("record", (event_index, stream_index))
#   ("synchronize", (stream_or_event_index,))
#   ("synchronize_device", arguments of `torch.accelerator.synchronize`)
_StreamEffect: TypeAlias = tuple[str, tuple[Any, ...]]

_warned_pinned_stream_in_compile: bool = False


def get_stream_object(index: int) -> Any:
  """Returns the stream or event of the current call at graph `index`."""
  return graph_bytecode_inputs.get_external_object_by_index(index)


def is_pinned_stream(stream: Any) -> bool:
  """Returns whether `stream` has TPU core pinning enabled."""
  name = getattr(getattr(stream, "_pinned", None), "name", None)
  return name not in (None, "UNPINNED")


def warn_pinned_stream_once(stream: Any) -> None:
  """Warns once per process when a pinned TPU stream is used in compile."""
  global _warned_pinned_stream_in_compile
  if _warned_pinned_stream_in_compile or not is_pinned_stream(stream):
    return
  if tt_warnings.warn(
      "Core pinning on a TPU stream is not applied inside a torch.compile()"
      " function; the compiled program uses default compiler placement.",
      warning_categories.TORCH_TPU,
  ):
    _warned_pinned_stream_in_compile = True


def _apply_stream_effect(
    effect: _StreamEffect, objects: Mapping[int, Any]
) -> None:
  """Executes one recorded stream or event boundary effect."""
  kind, args = effect
  if kind == "record":
    event = objects[args[0]]
    stream = objects[args[1]]
    if event is not None and stream is not None:
      event.record(stream)
  elif kind == "synchronize":
    obj = objects[args[0]]
    if obj is not None:
      obj.synchronize()
  else:
    torch.accelerator.synchronize(*args)


@dataclasses.dataclass(frozen=True)
class StreamBoundary:
  """Stream and event effects of a compiled graph observable outside it.

  A compiled TPU graph runs as a single ordered device program, so internal
  stream switches and waits fold away. Effects visible outside the program are
  applied around launch on the streams and events of each call: effects before
  the graph's first compute op run before launch, and all others run after.

  Attributes:
    awaited_events: Graph indices of outside events to wait for before launch.
    awaited_streams: Graph indices of streams to wait for before launch.
    streams: Graph indices of streams touched by the graph; tied to launch.
    before: Records and synchronizes before the graph's first compute op.
    after: Remaining records (last per event) and synchronizes, in order.
    resolve: Maps a graph external-object index to this call's stream or event.
  """

  awaited_events: tuple[int, ...] = ()
  awaited_streams: tuple[int, ...] = ()
  streams: tuple[int, ...] = ()
  before: tuple[_StreamEffect, ...] = ()
  after: tuple[_StreamEffect, ...] = ()
  resolve: Callable[[int], Any] = get_stream_object

  @functools.cached_property
  def _indices(self) -> tuple[int, ...]:
    """Graph indices of every stream and event touched by this boundary."""
    indices = [*self.awaited_events, *self.awaited_streams, *self.streams]
    for kind, args in (*self.before, *self.after):
      if kind != "synchronize_device":
        indices.extend(args)
    return tuple(dict.fromkeys(indices))

  @functools.cached_property
  def _entry_streams(self) -> tuple[int, ...]:
    """Deduplicated streams whose prior work must precede program launch."""
    return tuple(dict.fromkeys((*self.awaited_streams, *self.streams)))

  def run(self, program: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Runs `program` with this boundary's stream and event effects applied."""
    # Resolve this call's streams and events once before launching anything.
    objects = {index: self.resolve(index) for index in self._indices}
    launch = torch.accelerator.current_stream()
    for index in self.streams:
      warn_pinned_stream_once(objects[index])

    for index in self.awaited_events:
      if (event := objects[index]) is not None:
        launch.wait_event(event)
    for index in self._entry_streams:
      if (stream := objects[index]) is not None and stream != launch:
        launch.wait_stream(stream)
    for effect in self.before:
      _apply_stream_effect(effect, objects)

    outputs = program(*args, **kwargs)

    others = [
        stream
        for index in self.streams
        if (stream := objects[index]) is not None and stream != launch
    ]
    if others:
      done = launch.record_event()
      for stream in others:
        stream.wait_event(done)
    for effect in self.after:
      _apply_stream_effect(effect, objects)
    return outputs


def _streams_op_name(target: Any) -> str | None:
  """Returns the op name if `target` is in the `streams::` namespace."""
  if isinstance(target, torch._ops.OpOverloadPacket):  # pylint: disable=protected-access
    qualified = target._qualified_op_name  # pylint: disable=protected-access
  elif isinstance(target, torch._ops.OpOverload):  # pylint: disable=protected-access
    qualified = target.name()
  else:
    return None
  namespace, _, name = qualified.partition("::")
  return name if namespace == "streams" else None


def _is_streams_op(target: Any) -> bool:
  """Returns whether `target` is an op in the `streams::` namespace."""
  return _streams_op_name(target) is not None


def _graph_object_index(node: Any) -> int | None:
  """Returns the external-object graph index of a stream or event FX node."""
  if not isinstance(node, torch.fx.Node):
    return None
  if (
      node.op == "call_function"
      and node.target is graph_bytecode_inputs.get_external_object_by_index
      and len(node.args) >= 1
      and isinstance(node.args[0], int)
  ):
    return node.args[0]
  # PyTorch < 2.12: `ev2 = stream.record_event(ev)` returns `ev`.
  if (
      node.op == "call_method"
      and node.target == "record_event"
      and len(node.args) > 1
  ):
    return _graph_object_index(node.args[1])
  return None


def _is_legacy_stream_call(node: torch.fx.Node) -> bool:
  """Returns whether `node` is a PyTorch < 2.12 host-executed stream call."""
  if node.op == "call_function":
    return node.target is torch.accelerator.synchronize
  if node.op != "call_method" or not node.args:
    return False
  if _graph_object_index(node.args[0]) is None:
    return False
  return node.target in (
      "wait_stream",
      "wait_event",
      "record_event",
      "synchronize",
  )


def _stream_call(node: torch.fx.Node) -> tuple[str, tuple[Any, ...]] | None:
  """Returns `(kind, arguments)` if `node` is a traced stream or event call.

  Args:
    node: FX node to inspect.

  Returns:
    `(kind, arguments)` where `kind` is one of `"record"` `(event, stream)`,
    `"wait_event"` `(event, stream)`, `"wait_stream"` `(waiting, awaited)`,
    `"synchronize"` `(stream_or_event,)`, or `"synchronize_device"` (arguments
    for `torch.accelerator.synchronize`), or None if `node` is not a stream
    call.
  """
  target = node.target
  if node.op == "call_function":
    if target is torch.accelerator.synchronize:
      # PyTorch < 2.12 traces `torch.accelerator.synchronize` directly.
      device = node.kwargs.get("device", node.args[0] if node.args else None)
      return "synchronize_device", () if device is None else (device,)
    name = _streams_op_name(target)
    if name is None:
      return None
    args = node.args
    if name == "record_event":
      return "record", (args[0], args[1])
    if name in ("wait_event", "wait_stream"):
      return name, (args[0], args[1])
    if name in ("synchronize_event", "synchronize_stream"):
      return "synchronize", (args[0],)
    if name == "synchronize_device":
      device_type, device_index = args
      if device_index is None:
        return "synchronize_device", (torch.device(device_type),)
      return "synchronize_device", (torch.device(device_type, device_index),)
    return None

  if node.op != "call_method" or not node.args:
    return None
  # PyTorch < 2.12 traces stream methods as method calls on indexed objects.
  receiver = _graph_object_index(node.args[0])
  if receiver is None:
    return None
  other = _graph_object_index(node.args[1]) if len(node.args) > 1 else None
  if target == "wait_stream" and other is not None:
    return "wait_stream", (receiver, other)
  if target == "wait_event" and other is not None:
    return "wait_event", (other, receiver)
  if target == "record_event":
    if other is None:
      # Without an event arg on < 2.12 there is no per-call external object.
      raise dynamo_exc.SkipFrame(
          "Stream.record_event() without an event argument is traced only by"
          " PyTorch >= 2.12"
      )
    return "record", (other, receiver)
  if target == "synchronize":
    return "synchronize", (receiver,)
  return None


def collect_stream_boundary(graph: torch.fx.Graph) -> StreamBoundary | None:
  """Collects observable stream and event effects from a Dynamo FX graph.

  Args:
    graph: Dynamo FX graph to inspect.

  Returns:
    A `StreamBoundary` describing the graph's observable stream and event
    effects, or `None` if no stream switches, waits, records, or synchronizes
    occur in `graph`.
  """
  streams: dict[int, None] = {}
  awaited_events: dict[int, None] = {}
  awaited_streams: dict[int, None] = {}
  # Event -> stream of its latest record in this graph.
  recorded_on: dict[int, int] = {}
  # Event -> latest pending record, flushed early if synchronized.
  pending_records: dict[int, tuple[int, bool, _StreamEffect]] = {}
  # (position, before_first_op, effect)
  effects: list[tuple[int, bool, _StreamEffect]] = []
  at_head = True
  for position, node in enumerate(graph.nodes):
    custom = node.meta.get("custom") or {}
    stream = custom.get("stream")
    if stream is not None:
      streams[stream] = None
    call = _stream_call(node)
    if call is None:
      if (
          node.op.startswith("call_")
          and _graph_object_index(node) is None
          and not _is_streams_op(node.target)
      ):
        at_head = False
      continue
    kind, args = call
    if kind == "record":
      event, stream = args
      streams[stream] = None
      recorded_on[event] = stream
      pending_records[event] = (position, at_head, call)
    elif kind == "wait_event":
      event, stream = args
      streams[stream] = None
      if event in recorded_on:
        awaited_streams[recorded_on[event]] = None
      else:
        awaited_events[event] = None
    elif kind == "wait_stream":
      waiting, awaited = args
      streams[waiting] = None
      awaited_streams[awaited] = None
    else:
      if kind == "synchronize" and args[0] in pending_records:
        effects.append(pending_records.pop(args[0]))
      effects.append((position, at_head, call))
  effects.extend(pending_records.values())
  if not (streams or awaited_events or awaited_streams or effects):
    return None
  effects.sort(key=lambda item: item[0])
  return StreamBoundary(
      awaited_events=tuple(awaited_events),
      awaited_streams=tuple(awaited_streams),
      streams=tuple(streams),
      before=tuple(effect for _, head, effect in effects if head),
      after=tuple(effect for _, head, effect in effects if not head),
  )


def strip_legacy_stream_calls(
    graph_module: torch.fx.GraphModule,
) -> torch.fx.GraphModule:
  """Strips PyTorch < 2.12 host-executed stream calls on a shallow clone.

  PyTorch < 2.12 traces stream calls as live method/function calls that
  AOTAutograd would execute during tracing against live TPU streams. Returning
  a cleaned shallow clone keeps the original `graph_module` intact for callers
  such as layout-triggered recompilation.

  Args:
    graph_module: Dynamo FX graph module to inspect.

  Returns:
    `graph_module` unchanged if no legacy calls exist, otherwise a shallow
    clone with legacy stream calls removed.
  """
  if not any(_is_legacy_stream_call(node) for node in graph_module.graph.nodes):
    return graph_module

  with unset_fake_temporarily():
    cloned = torch.fx.GraphModule(
        graph_module, copy.deepcopy(graph_module.graph)
    )
  cloned.meta = copy.copy(graph_module.meta)

  graph = cloned.graph
  for node in list(graph.nodes):
    if not _is_legacy_stream_call(node):
      continue
    if (
        node.op == "call_method"
        and node.target == "record_event"
        and len(node.args) > 1
        and isinstance(node.args[1], torch.fx.Node)
    ):
      node.replace_all_uses_with(node.args[1])
    if not node.users:
      graph.erase_node(node)

  # Drop now-unused `get_external_object_by_index` lookups.
  for node in reversed(list(graph.nodes)):
    if (
        node.op == "call_function"
        and node.target is graph_bytecode_inputs.get_external_object_by_index
        and not node.users
    ):
      graph.erase_node(node)

  graph.lint()
  cloned.recompile()
  return cloned


def _node_has_cpu_tensor(node: torch.fx.Node) -> bool:
  """Returns whether `node`'s metadata value contains any CPU tensor."""
  return any(
      isinstance(leaf, torch.Tensor) and leaf.device.type == "cpu"
      for leaf in pytree.tree_leaves(node.meta.get("val"))
  )


def _is_control_deps_node(node: torch.fx.Node) -> bool:
  return (
      node.op == "call_function"
      and isinstance(node.target, torch._ops.HigherOrderOperator)  # pylint: disable=protected-access
      and node.target.name() == "control_deps"
  )


def _stream_control_deps_passthrough_map(
    graph_module: torch.fx.GraphModule, node: torch.fx.Node
) -> dict[int, torch.fx.Node] | None:
  """Maps output tuple index -> parent passthrough node if `node` wraps streams.

  Args:
    graph_module: Owning FX graph module containing the `control_deps` subgraph.
    node: Candidate `control_deps` FX node.

  Returns:
    Mapping from `getitem` index to parent passthrough node, or None if `node`
    is not a stream-only `control_deps` call or cannot be safely unwrapped.
  """
  if not _is_control_deps_node(node) or len(node.args) < 2:
    return None
  sg_node = node.args[1]
  if not (
      isinstance(sg_node, torch.fx.Node)
      and sg_node.op == "get_attr"
      and isinstance(sg_node.target, str)
  ):
    return None
  sg_mod = getattr(graph_module, sg_node.target, None)
  if not isinstance(sg_mod, torch.fx.GraphModule):
    return None

  sg_placeholders: list[torch.fx.Node] = []
  has_streams_op = False
  for sg_n in sg_mod.graph.nodes:
    if sg_n.op == "placeholder":
      sg_placeholders.append(sg_n)
    elif sg_n.op == "output":
      continue
    elif sg_n.op == "call_function" and _is_streams_op(sg_n.target):
      has_streams_op = True
    else:
      return None

  if not has_streams_op:
    return None
  parent_args = node.args[2:]
  if len(sg_placeholders) != len(parent_args):
    return None

  ph_to_parent: dict[torch.fx.Node, torch.fx.Node] = {}
  for ph, parent in zip(sg_placeholders, parent_args, strict=True):
    if not isinstance(parent, torch.fx.Node):
      return None
    ph_to_parent[ph] = parent

  out_node = sg_mod.graph.output_node()
  out_arg = out_node.args[0] if out_node.args else None
  index_to_parent: dict[int, torch.fx.Node] = {}
  if isinstance(out_arg, tuple):
    for idx, item in enumerate(out_arg):
      if isinstance(item, torch.fx.Node) and item in ph_to_parent:
        index_to_parent[idx] = ph_to_parent[item]
  return index_to_parent


def _drop_from_control_deps_additional_deps(
    cd_node: torch.fx.Node, dropped: torch.fx.Node
) -> None:
  """Removes `dropped` from `cd_node`'s `additional_deps` tuple."""
  additional_deps = cd_node.args[0]
  if not isinstance(additional_deps, (tuple, list)):
    return
  filtered = tuple(d for d in additional_deps if d is not dropped)
  cd_node.args = (filtered, *cd_node.args[1:])


def _can_drop_node_from_users(
    node: torch.fx.Node, index_to_parent: Mapping[int, torch.fx.Node]
) -> bool:
  """Returns whether every user of `node` can be safely rewired or detached."""
  for user in node.users:
    if (
        user.op == "call_function"
        and user.target is operator.getitem
        and len(user.args) == 2
        and user.args[0] is node
        and isinstance(user.args[1], int)
    ):
      if user.args[1] in index_to_parent or not user.users:
        continue
      return False
    if (
        _is_control_deps_node(user)
        and isinstance(user.args[0], (tuple, list))
        and node in user.args[0]
        and all(arg is not node for arg in user.args[1:])
    ):
      continue
    return False
  return True


def _touches_kept_cpu_sync(
    node: torch.fx.Node, kept_cpu_syncs: Set[torch.fx.Node]
) -> bool:
  """Returns whether `node` touches CPU tensors or depends on a kept CPU sync."""
  return _node_has_cpu_tensor(node) or any(
      inp in kept_cpu_syncs or _node_has_cpu_tensor(inp)
      for inp in node.all_input_nodes
  )


def unwrap_stream_control_deps(
    graph_module: torch.fx.GraphModule, *, keep_cpu: bool = False
) -> None:
  """Unwraps stream-only `control_deps` wrappers and erases bare stream ops.

  Inside a compiled TPU program, `torch.ops.streams.*` ops and their
  `control_deps` wrappers are no-ops whose artificial ordering edges distort
  min-cut partitioning, backward reordering (breaking per-layer activation
  checkpoint barriers), and FX pattern-matching passes.

  Args:
    graph_module: The FX GraphModule to clean in-place.
    keep_cpu: When True, preserves stream syncs that touch CPU tensors (or
      depend on kept CPU syncs) so `SplitCompiler` CPU partitions keep them.
  """
  graph = graph_module.graph
  kept_cpu_syncs: set[torch.fx.Node] = set()
  removed_sg_nodes: list[torch.fx.Node] = []
  modified = False

  for node in list(graph.nodes):
    if _is_control_deps_node(node):
      index_to_parent = _stream_control_deps_passthrough_map(graph_module, node)
      if index_to_parent is None:
        continue
      if keep_cpu and _touches_kept_cpu_sync(node, kept_cpu_syncs):
        kept_cpu_syncs.add(node)
        for user in node.users:
          if user.op == "call_function" and user.target is operator.getitem:
            kept_cpu_syncs.add(user)
        continue
      if not _can_drop_node_from_users(node, index_to_parent):
        continue

      sg_node = node.args[1]
      for user in list(node.users):
        if user.op == "call_function" and user.target is operator.getitem:
          idx = user.args[1]
          if idx in index_to_parent:
            user.replace_all_uses_with(index_to_parent[idx])
          graph.erase_node(user)
        elif _is_control_deps_node(user):
          _drop_from_control_deps_additional_deps(user, node)

      graph.erase_node(node)
      if isinstance(sg_node, torch.fx.Node):
        removed_sg_nodes.append(sg_node)
      modified = True
    elif node.op == "call_function" and _is_streams_op(node.target):
      if keep_cpu and _touches_kept_cpu_sync(node, kept_cpu_syncs):
        kept_cpu_syncs.add(node)
        continue
      if not _can_drop_node_from_users(node, {}):
        continue
      for user in list(node.users):
        if _is_control_deps_node(user):
          _drop_from_control_deps_additional_deps(user, node)
      graph.erase_node(node)
      modified = True

  if not modified:
    return

  for sg_node in removed_sg_nodes:
    if not getattr(sg_node, "_erased", False) and not sg_node.users:
      attr_name = sg_node.target
      graph.erase_node(sg_node)
      if (
          isinstance(attr_name, str)
          and hasattr(graph_module, attr_name)
          and not any(
              n.op == "get_attr" and n.target == attr_name for n in graph.nodes
          )
      ):
        delattr(graph_module, attr_name)

  graph.lint()
  graph_module.recompile()


def wrap_backward_stream_boundary(
    graph_module: torch.fx.GraphModule,
    executable: Callable[..., Any],
    resolve_stream: Callable[[int], Any] = get_stream_object,
) -> Callable[..., Any]:
  """Wraps a compiled backward executable to tie its touched streams."""
  backward_streams = tuple(
      dict.fromkeys(
          stream
          for node in graph_module.graph.nodes
          if (stream := (node.meta.get("custom") or {}).get("stream"))
          is not None
      )
  )
  if not backward_streams:
    return executable

  boundary = StreamBoundary(streams=backward_streams, resolve=resolve_stream)

  def backward_with_boundary(*args: Any, **kwargs: Any) -> Any:
    return boundary.run(executable, *args, **kwargs)

  setattr(backward_with_boundary, "_boxed_call", True)
  return backward_with_boundary
