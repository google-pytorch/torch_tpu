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
"""Utilities for SPMD execution in torch_tpu."""

from collections.abc import Callable
import functools
import operator
from typing import Any, TypeVar

import torch
from torch.fx.experimental import proxy_tensor
from torch.utils import _pytree
from torch_tpu._internal.distributed import collective_ops
from torch_tpu._internal.distributed import tpu_distributed
from torch_tpu._internal.sync import sync
from torch_tpu._internal.utils import annotations

_F = TypeVar("_F", bound=Callable[..., Any])

SPMD_SAFE_METADATA_KEY = "spmd_safe"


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


def _is_spmd_safe_p2p_wait_or_unpack(node: torch.fx.Node) -> bool:
  """Returns whether synthetic P2P `wait_tensors`/`getitem` nodes derive from `spmd_safe` ops.

  Dynamo's `_fuse_batch_p2p_waits` graph finalizer runs after bytecode tracing
  and inserts `wait_tensors` + `operator.getitem` without propagating
  `spmd_safe` metadata onto those synthetic nodes.
  """
  is_synthetic_p2p_wait = collective_ops.is_wait_tensors_op(
      node.target
  ) and collective_ops.is_p2p_wait_node(node)
  if not (is_synthetic_p2p_wait or collective_ops.is_p2p_getitem_node(node)):
    return False
  inputs = node.all_input_nodes
  if not inputs:
    return False
  return all(
      (inp.meta.get("custom") or {}).get(SPMD_SAFE_METADATA_KEY, False)
      or _is_spmd_safe_p2p_wait_or_unpack(inp)
      for inp in inputs
  )


def collect_spmd_safe_ops(
    graph_module: torch.fx.GraphModule,
) -> tuple[list[torch.fx.Node], list[torch.fx.Node]]:
  """Partitions ops in `graph_module` into `(safe_ops, unsafe_ops)`."""
  safe_ops: list[torch.fx.Node] = []
  unsafe_ops: list[torch.fx.Node] = []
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
          SPMD_SAFE_METADATA_KEY, False
      ) or _is_spmd_safe_p2p_wait_or_unpack(node):
        safe_ops.append(node)
      else:
        unsafe_ops.append(node)
  return safe_ops, unsafe_ops


def _synchronize_tensors(args, kwargs):
  flat_args, _ = _pytree.tree_flatten((args, kwargs))
  tensors = [
      t
      for t in flat_args
      if isinstance(t, torch.Tensor) and t.device.type != "cpu"
  ]
  if tensors:
    sync.synchronize(tensors, wait=False)


@annotations.experimental(
    "torch.tpu.distributed.spmd_safe is experimental and subject to change."
)
def spmd_safe(func: _F) -> _F:
  """Marks a function as SPMD-safe, i.e. run identically on every rank.

  By default, TorchTPU runs each eager collective, such as
  `torch.distributed.all_reduce`, in an execution graph of its own, separate
  from the surrounding operations, so that ranks that fuse different operations
  around a collective cannot deadlock. In a function decorated with
  `spmd_safe`, collectives are instead fused with the surrounding operations
  into the same graphs, which is more efficient. Only decorate functions that
  issue the same TPU operations, including collectives, in the same order and
  with the same shapes on all ranks; code with rank-dependent control flow must
  not be decorated.

  The decorated function also synchronizes its input and output TPU tensors
  without waiting, so that no operations from outside the function are fused
  into the graphs it produces.

  Under `torch.compile`, the decorator annotates the traced graph nodes
  instead, and it must cover the whole compiled function: compiling a function
  in which only some of the operations are `spmd_safe` raises a `ValueError`.
  On PyTorch < 2.16, TorchDynamo cannot resume `torch.fx.traceback.annotate`
  after a graph break and falls back to running the wrapper frame eagerly,
  dropping `spmd_safe` on the traced subgraphs; pass `fullgraph=True` when the
  compiled function is expected to have no graph breaks.

  Args:
    func: The function to decorate.

  Returns:
    A wrapper of `func` with the same signature and return value.

  Example:

    @torch.tpu.distributed.spmd_safe
    def scaled_all_reduce(x: torch.Tensor) -> torch.Tensor:
      y = x * 5
      torch.distributed.all_reduce(y)
      return y
  """

  @functools.wraps(func)
  def wrapper(*args: Any, **kwargs: Any) -> Any:
    # make_fx tracing (e.g. SingleTraceTrainer) runs on fake tensors, which
    # cannot be synchronized, and records a graph like torch.compile does.
    is_compiling = (
        torch.compiler.is_compiling()
        or proxy_tensor.get_proxy_mode() is not None
    )

    if not is_compiling:
      _synchronize_tensors(args, kwargs)

      tpu_distributed.enter_spmd_safe_region()
      try:
        result = func(*args, **kwargs)
      finally:
        tpu_distributed.exit_spmd_safe_region()

      _synchronize_tensors(result, {})
      return result

    # In compile mode, annotate the FX tracing context with spmd_safe metadata.
    with torch.fx.traceback.annotate({SPMD_SAFE_METADATA_KEY: True}):
      return func(*args, **kwargs)

  return wrapper  # pyrefly: ignore[bad-return]
