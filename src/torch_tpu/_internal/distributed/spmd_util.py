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

from collections.abc import Callable, Sequence
import functools
import inspect
import operator
import threading
from typing import Any, TypeVar

import torch
from torch import distributed as dist
from torch.distributed import _functional_collectives
from torch.distributed import distributed_c10d
from torch.fx.experimental import proxy_tensor
from torch.utils import _pytree
from torch_tpu._internal import errors as tt_errors
from torch_tpu._internal.distributed import collective_ops
from torch_tpu._internal.distributed import tpu_distributed
from torch_tpu._internal.sync import sync
from torch_tpu._internal.utils import annotations
from torch_tpu._internal.utils import fx_utils

_F = TypeVar("_F", bound=Callable[..., Any])

SPMD_SAFE_METADATA_KEY = "spmd_safe"
_ORIG_DIST_BROADCAST = dist.broadcast
_BROADCAST_SIGNATURE = inspect.signature(_ORIG_DIST_BROADCAST)
_BROADCAST_SHIM_LOCK = threading.Lock()
_BROADCAST_SHIM_CHECKED = False


def _broadcast_has_torch_function_dispatch(fn: Callable[..., Any]) -> bool:
  if getattr(fn, "_tt_broadcast_shim", False):
    return True
  try:
    source = inspect.getsource(inspect.unwrap(fn))
  except (OSError, TypeError):
    return False
  return "has_torch_function" in source and "handle_torch_function" in source


def _ensure_broadcast_torch_function_dispatch() -> None:
  """Adds __torch_function__ dispatch to dist.broadcast on older PyTorch."""
  global _BROADCAST_SHIM_CHECKED
  if _BROADCAST_SHIM_CHECKED:
    return
  with _BROADCAST_SHIM_LOCK:
    if _BROADCAST_SHIM_CHECKED:
      return
    orig = distributed_c10d.broadcast
    if not _broadcast_has_torch_function_dispatch(orig):

      @functools.wraps(orig)
      def _broadcast_with_torch_function(*args: Any, **kwargs: Any) -> Any:
        relevant_args = args[:1] or (
            (kwargs["tensor"],) if "tensor" in kwargs else ()
        )
        if relevant_args and torch.overrides.has_torch_function(relevant_args):
          return torch.overrides.handle_torch_function(
              _broadcast_with_torch_function,
              relevant_args,
              *args,
              **kwargs,
          )
        return orig(*args, **kwargs)

      setattr(_broadcast_with_torch_function, "_tt_broadcast_shim", True)
      distributed_c10d.broadcast = _broadcast_with_torch_function
      if dist.broadcast is orig:
        dist.broadcast = _broadcast_with_torch_function
    _BROADCAST_SHIM_CHECKED = True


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
) -> tuple[Sequence[torch.fx.Node], Sequence[torch.fx.Node]]:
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


class _BroadcastRemapMode(torch.overrides.TorchFunctionMode):
  """Remaps legacy `dist.broadcast` to functional broadcast during proxy tracing.

  Used only outside TorchDynamo (non-strict `torch.export` and `make_fx`);
  under `torch.compile(..., fullgraph=True)`, upstream `dist.broadcast` cannot
  be traced through `BroadcastOptions()` and callers should use functional
  broadcast ops directly.
  """

  def __torch_function__(
      self,
      func: Callable[..., Any],
      types: tuple[type, ...],
      args: tuple[Any, ...] = (),
      kwargs: dict[str, Any] | None = None,
  ) -> Any:
    if func in (
        dist.broadcast,
        distributed_c10d.broadcast,
        _ORIG_DIST_BROADCAST,
    ):
      bound = dict(_BROADCAST_SIGNATURE.bind(*args, **(kwargs or {})).arguments)
      unsupported_kwarg = None
      if bound.get("async_op", False):
        unsupported_kwarg = "async_op=True"
      elif bound.get("config") is not None:
        unsupported_kwarg = "config=..."
      if unsupported_kwarg is not None:
        raise tt_errors.tt_error(
            ValueError,
            f"tracing dist.broadcast(..., {unsupported_kwarg}) is not"
            " supported",
            api_name="spmd_safe",
        )
      tensor = bound["tensor"]
      # pylint: disable=protected-access
      group = distributed_c10d._group_or_default_group(bound.get("group"))
      group_src = distributed_c10d._canonicalize_group_rank(
          group,
          bound.get("src"),
          bound.get("group_src"),
          return_global=False,
      )
      group_name = _functional_collectives._resolve_group_name(group)
      # pylint: enable=protected-access
      out = torch.ops._c10d_functional.broadcast(  # pylint: disable=protected-access
          tensor, group_src, group_name
      )
      tensor.copy_(_functional_collectives.wait_tensor(out))
      return None
    return func(*args, **(kwargs or {}))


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
  During proxy-mode tracing only (such as non-strict `torch.export` and
  `make_fx`, where TorchDynamo is not active), the decorator additionally
  remaps `torch.distributed.broadcast` to functional broadcast and preserves
  node metadata across decompositions; under `torch.compile(...,
  fullgraph=True)`,
  use functional broadcast ops directly because upstream `dist.broadcast`
  breaks graphs on `BroadcastOptions()`.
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
    if torch.compiler.is_dynamo_compiling():
      with torch.fx.traceback.annotate({SPMD_SAFE_METADATA_KEY: True}):
        return func(*args, **kwargs)

    # Non-strict `torch.export` and `make_fx` trace on fake tensors with a
    # proxy mode outside TorchDynamo (`is_dynamo_compiling() == False`). Remap
    # legacy `dist.broadcast` and preserve node metadata across decompositions
    # without mutating Dynamo's TorchFunctionMode stack inside higher-order ops
    # such as `torch.utils.checkpoint.checkpoint`.
    if (
        torch.compiler.is_compiling()
        or proxy_tensor.get_proxy_mode() is not None
    ):
      _ensure_broadcast_torch_function_dispatch()
      with (
          torch.fx.traceback.annotate({SPMD_SAFE_METADATA_KEY: True}),
          torch.fx.traceback.preserve_node_meta(),
          _BroadcastRemapMode(),
      ):
        return func(*args, **kwargs)

    _synchronize_tensors(args, kwargs)

    tpu_distributed.enter_spmd_safe_region()
    try:
      result = func(*args, **kwargs)
    finally:
      tpu_distributed.exit_spmd_safe_region()

    _synchronize_tensors(result, {})
    return result

  return wrapper  # pyrefly: ignore[bad-return]
