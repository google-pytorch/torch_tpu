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

"""Stream and event calls inside functions compiled for TPU.

A compiled function runs as one program on the stream that is current at the
call, so its stream and event calls are applied around the program.
"""

from collections.abc import Callable, Iterator, Mapping, Sequence
import dataclasses
import functools
from typing import Any, TypeAlias, cast

from absl import logging
import torch
from torch._dynamo import exc as dynamo_exc
from torch._dynamo import graph_bytecode_inputs
from torch_tpu._internal.compile import split_compiler
from torch_tpu._internal.stream import streams as tpu_streams
from torch_tpu._internal.utils import fx_utils
from torch_tpu._internal.utils import utils

# PyTorch 2.14 and later give a backward program the streams of its forward.
BACKWARD_SEES_FORWARD_STREAMS = utils.get_torch_version() >= (2, 14)

# Looks up a stream or an event of the current call by its index in the graph.
_get_object = graph_bytecode_inputs.get_external_object_by_index

# Replaces the metadata key "stream", which makes AOTAutograd plan GPU streams.
_STREAM_KEY = "_tpu_stream"

# A method and the index of its event or stream, None to synchronize the device.
_Call: TypeAlias = tuple[str, int | None]

_Compiler: TypeAlias = Callable[
    [torch.fx.GraphModule, Sequence[torch.Tensor]], Callable[..., Any]
]


@dataclasses.dataclass(frozen=True)
class StreamBoundary:
  """The stream and event calls to apply around a compiled program.

  Attributes:
    streams: The streams whose earlier work the program waits for, and whether
      their later work waits for the program.
    before: The calls to apply before the program.
    after: The calls to apply after the program.
    get_object: Looks up a stream or an event of the current call by its index.
    latest_streams: The streams of the latest call, for its backward on PyTorch
      < 2.14.
  """

  streams: Mapping[int, bool]
  before: Sequence[_Call] = ()
  after: Sequence[_Call] = ()
  get_object: Callable[[int], Any] = _get_object
  latest_streams: dict[int, torch.Stream] = dataclasses.field(
      default_factory=dict
  )

  def run(self, program: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Runs `program` on the current stream with the calls around it."""
    launch = torch.accelerator.current_stream()
    # Look everything up first: the next compiled call replaces the objects.
    streams = {index: self.get_object(index) for index in self.streams}
    before = [self._bind(call, launch) for call in self.before]
    after = [self._bind(call, launch) for call in self.after]
    self.latest_streams.update(streams)

    for stream in streams.values():
      if stream != launch:
        launch.wait_stream(stream)
    for call in before:
      call()
    outputs = program(*args, **kwargs)
    waiting = [
        stream
        for index, stream in streams.items()
        if self.streams[index] and stream != launch
    ]
    if waiting:
      done = launch.record_event()
      for stream in waiting:
        stream.wait_event(done)
    for call in after:
      call()
    return outputs

  def _bind(self, call: _Call, launch: torch.Stream) -> Callable[[], Any]:
    """Returns `call` on its current stream or event, moved to `launch`."""
    method, index = call
    if index is None:
      return torch.accelerator.synchronize
    bound = getattr(self.get_object(index), method)
    return (
        bound if method == "synchronize" else functools.partial(bound, launch)
    )

  def wrap_bw_compiler(self, bw_compiler: _Compiler) -> _Compiler:
    """Joins the programs of `bw_compiler` to the streams of their ops."""

    def compile_joined(
        graph_module: torch.fx.GraphModule,
        example_inputs: Sequence[torch.Tensor],
    ) -> Callable[..., Any]:
      streams = {
          node.meta["custom"][_STREAM_KEY]: True
          for node in _nodes_in_order(graph_module)
          if _STREAM_KEY in (node.meta.get("custom") or {})
      }
      program = bw_compiler(graph_module, example_inputs)
      if not streams:
        return program
      boundary = StreamBoundary(
          streams,
          get_object=(
              self.get_object
              if BACKWARD_SEES_FORWARD_STREAMS
              else self.latest_streams.__getitem__
          ),
      )
      joined = functools.partial(boundary.run, program)
      # AOTAutograd passes the arguments of `program` as one list.
      setattr(joined, "_boxed_call", True)
      return joined

    return compile_joined


def _nodes_in_order(
    graph_module: torch.fx.GraphModule,
) -> Iterator[torch.fx.Node]:
  """Yields the nodes of a graph, those of a subgraph before its call."""
  for node in graph_module.graph.nodes:
    for subgraph in fx_utils.get_subgraph_modules(graph_module, node):
      yield from _nodes_in_order(subgraph)
    yield node


def _object_indices(graph_module: torch.fx.GraphModule) -> Mapping[int, int]:
  """Maps the ids of the traced streams and events to their table indices."""
  return {
      id(node.meta.get("example_value")): cast(int, node.args[0])
      for node in _nodes_in_order(graph_module)
      if node.target is _get_object
  }


def _stream_call(
    node: torch.fx.Node, indices: Mapping[int, int]
) -> tuple[str, Sequence[Any]] | None:
  """Returns the name and arguments of a stream or event call, else None.

  Args:
    node: A node of a Dynamo graph.
    indices: The result of `_object_indices` for the graph.
  """
  if node.op == "call_method":
    # PyTorch < 2.12 traces most of these calls as methods.
    name = str(node.target)
    args = [
        indices.get(id(arg.meta.get("example_value")))
        for arg in (*node.args, *node.kwargs.values())
        if isinstance(arg, torch.fx.Node)
    ]
    if args[0] is None:
      return None
    if name in ("record_event", "wait_event"):
      args.reverse()  # The ops take the event first.
  elif node.target is torch.accelerator.synchronize:
    return "synchronize_device", ()
  else:
    op = getattr(node.target, "overloadpacket", node.target)
    namespace, _, name = getattr(op, "_qualified_op_name", "").partition("::")
    if namespace != "streams":
      return None
    args = node.args
  if name in ("record_event", "wait_event") and (
      len(args) == 1 or args[0] is None
  ):
    raise dynamo_exc.SkipFrame(  # RAW_RAISE_OK=Dynamo control flow
        "PyTorch < 2.12 cannot trace the event that record_event() returns"
    )  # ERROR_COV_INFEASIBLE=PyTorch < 2.12
  return name, args


def lift_stream_calls(
    graph_module: torch.fx.GraphModule,
) -> tuple[StreamBoundary | None, torch.fx.GraphModule]:
  """Moves the stream and event calls of a Dynamo graph to its boundary.

  Args:
    graph_module: The graph that Dynamo traced; it is not modified.

  Returns:
    The boundary, or None if the graph has no such calls, and the graph to give
    to AOTAutograd.

  Raises:
    SkipFrame: If this PyTorch version cannot compile a call in the graph.
  """
  streams: dict[int, bool] = {}
  before: list[_Call] = []
  after: list[_Call] = []
  # Synchronizes after an op; the ops that follow wait for the same work.
  synchronized: list[_Call] = []
  recorded = set()
  calls = before
  indices = _object_indices(graph_module)
  for node in _nodes_in_order(graph_module):
    stream = (node.meta.get("custom") or {}).get("stream")
    if stream is not None:
      streams[stream] = True
    stream_call = _stream_call(node, indices)
    if stream_call is None:
      # An op works on a value; a switch of the grad or autocast mode does not.
      if (
          node.op.startswith("call_")
          and node.target is not _get_object
          and any(
              "example_value" in n.meta for n in (node, *node.all_input_nodes)
          )
      ):
        before.extend(synchronized)
        synchronized.clear()
        calls = after
      continue
    name, args = stream_call
    if name == "record_event":
      event, stream = args
      streams[stream] = True
      recorded.add(event)
      calls.append(("record", event))
    elif name == "wait_event":
      event, stream = args
      streams[stream] = True
      # The program already covers the events that it records.
      if event not in recorded:
        before.append(("wait", event))
    elif name == "wait_stream":
      stream, awaited = args
      streams.setdefault(awaited, False)
      streams[stream] = True
    elif name.startswith("synchronize"):
      target = None if name == "synchronize_device" else args[0]
      calls.append(("synchronize", target))
      if calls is after and target not in recorded and target not in streams:
        synchronized.append(("synchronize", target))
  if not (streams or before or after):
    return None, graph_module

  traced = (
      node.meta.get("example_value")
      for node in _nodes_in_order(graph_module)
      if node.target is _get_object and streams.get(cast(int, node.args[0]))
  )
  if any(
      isinstance(stream, tpu_streams.TpuStream)
      and (stream.is_sparse or stream.is_dense)
      for stream in traced
  ):
    logging.warning(
        "torch.compile ignores the core pinning of the streams in the function."
    )
  boundary = StreamBoundary(streams, before, after)
  return boundary, _strip_stream_calls(graph_module, indices)


def _strip_stream_calls(
    graph_module: torch.fx.GraphModule, indices: Mapping[int, int]
) -> torch.fx.GraphModule:
  """Copies the graph without stream calls; CPU ops keep their synchronizes."""
  # CPU ops run between programs and may read what a copy to the host wrote, so
  # they still need the synchronizes before them.
  has_cpu_ops = any(
      map(split_compiler.has_cpu_tensor, _nodes_in_order(graph_module))
  )
  graph_module = split_compiler.clone_graph_module(graph_module)
  for module in graph_module.modules():
    if not isinstance(module, torch.fx.GraphModule):
      continue
    # In reverse, so that the users of a node are gone before the node.
    for node in reversed(module.graph.nodes):
      custom = node.meta.get("custom") or {}
      if "stream" in custom:
        custom = dict(custom)
        custom[_STREAM_KEY] = custom.pop("stream")
        node.meta["custom"] = custom
      stream_call = _stream_call(node, indices)
      if stream_call is None:
        continue
      if has_cpu_ops and stream_call[0].startswith("synchronize"):
        if utils.get_torch_version() < (2, 15):
          raise dynamo_exc.SkipFrame(  # RAW_RAISE_OK=Dynamo control flow
              "PyTorch < 2.15 cannot keep a synchronize between CPU ops"
          )  # ERROR_COV_INFEASIBLE=PyTorch < 2.15
        # The copy ran on the stream of the program, not on the one that the
        # call or its event names, so wait for all streams.
        node.target = torch.ops.streams.synchronize_device
        node.args = ("tpu", None)
      else:
        module.graph.erase_node(node)
    module.recompile()
  return graph_module
