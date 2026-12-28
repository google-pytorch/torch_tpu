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

"""Rewrites view ops reachable from restrided placeholders to reshape."""

from collections.abc import Collection, MutableSet, Sequence, Set
from typing import Any

import torch
from torch.utils import _pytree as pytree
from torch_tpu._internal.utils import fx_utils

# Canonical upstream ATen op names; no non-underscore aliases exist.
_COPY_VIEW_TARGETS = frozenset({
    torch.ops.aten.view_copy.default,
    torch.ops.aten._reshape_alias_copy.default,
})
_REWRITABLE_VIEW_TARGETS = _COPY_VIEW_TARGETS | frozenset({
    torch.ops.aten.view.default,
    torch.ops.aten._unsafe_view.default,
    torch.ops.aten._reshape_alias.default,
})


def _is_rewritable_view_node(node: torch.fx.Node) -> bool:
  """Returns True if `node` calls a view op eligible for reshape rewriting."""
  return node.op == "call_function" and node.target in _REWRITABLE_VIEW_TARGETS


def _rewrite_reshape_args(node: torch.fx.Node) -> None:
  """Rewrites `node` args/kwargs to positional `(self, shape)` for reshape."""
  if len(node.args) == 2 and not node.kwargs:
    return
  self_arg = node.args[0] if node.args else node.kwargs["self"]
  shape_arg = node.args[1] if len(node.args) > 1 else node.kwargs["size"]
  node.args = (self_arg, shape_arg)
  if node.kwargs:
    node.kwargs = {}


def _insert_contiguous_clone(
    graph: torch.fx.Graph, node: torch.fx.Node
) -> torch.fx.Node:
  """Inserts and returns a contiguous clone after `node`, rewiring uses."""
  with graph.inserting_after(node):
    clone_node = graph.call_function(
        torch.ops.aten.clone.default,
        (node,),
        {"memory_format": torch.contiguous_format},
    )
  clone_node.meta = node.meta.copy()
  node.replace_all_uses_with(
      clone_node,
      delete_user_cb=lambda user: user is not clone_node,
  )
  return clone_node


def _rewrite_view_node(
    graph: torch.fx.Graph, node: torch.fx.Node
) -> torch.fx.Node | None:
  """Rewrites a view node to `aten.reshape.default`.

  Args:
    graph: The owning FX graph.
    node: A rewritable view node whose target and arguments are updated.

  Returns:
    The inserted contiguous `aten.clone.default` node for `aten.view_copy` and
    `aten._reshape_alias_copy`, or `None` for non-copy view ops.
  """
  is_copy = node.target in _COPY_VIEW_TARGETS
  _rewrite_reshape_args(node)
  node.target = torch.ops.aten.reshape.default
  if is_copy:
    return _insert_contiguous_clone(graph, node)
  return None


def _apply_with_visited(
    graph_module: torch.fx.GraphModule,
    restrided_placeholders: Collection[torch.fx.Node],
    visited_subgraphs: MutableSet[torch.fx.GraphModule],
) -> None:
  """Rewrites reachable view ops in `graph_module` and reachable HOP bodies."""
  if not restrided_placeholders:
    return
  reachable: set[torch.fx.Node] = set(restrided_placeholders)
  changed = False
  for node in list(graph_module.graph.nodes):
    if node in reachable or not any(
        inp in reachable for inp in node.all_input_nodes
    ):
      continue
    reachable.add(node)
    for submod in fx_utils.get_subgraph_modules(graph_module, node):
      if submod in visited_subgraphs:
        continue
      visited_subgraphs.add(submod)
      # Higher-order ops pass operands in op-specific slots, so conservatively
      # seed every placeholder of a reachable subgraph.
      _apply_with_visited(
          submod,
          submod.graph.find_nodes(op="placeholder", sort=False),
          visited_subgraphs,
      )
    if not _is_rewritable_view_node(node):
      continue
    clone_node = _rewrite_view_node(graph_module.graph, node)
    if clone_node is not None:
      reachable.add(clone_node)
    changed = True
  if changed:
    graph_module.graph.lint()
    graph_module.recompile()


def apply(
    graph_module: torch.fx.GraphModule,
    restrided_placeholders: Collection[torch.fx.Node],
) -> None:
  """Rewrites view ops reachable from `restrided_placeholders` to reshape.

  Restriding a non-contiguous dynamic TPU output to a contiguous offset-0
  `FakeTensor` can make downstream inputs to `aten.view`, `aten._unsafe_view`,
  or `aten.view_copy` non-contiguous, and can leave `aten._reshape_alias` or
  `aten._reshape_alias_copy` with stale trace-time stride arguments. Rewriting
  these ops to `aten.reshape.default` (plus a contiguous `aten.clone.default`
  for `aten.view_copy` and `aten._reshape_alias_copy`) preserves reshape
  semantics regardless of contiguity during both fake propagation and lowering.

  Because `aten.reshape` may return a copy instead of an alias on non-contiguous
  inputs, this pass assumes functionalized graphs without in-place mutations
  relying on view aliasing. It also recurses into `GraphModule` subgraphs
  referenced by reachable higher-order ops (conservatively seeding all child
  placeholders), while leaving `call_module` targets to the caller.
  `aten.as_strided` is intentionally not rewritten because it indexes raw
  storage with explicit `(size, stride, storage_offset)` and does not share
  reshape semantics.

  Args:
    graph_module: The FX GraphModule to rewrite in place.
    restrided_placeholders: Placeholder nodes whose runtime tensor strides or
      `storage_offset` may differ from the original trace.
  """
  _apply_with_visited(graph_module, restrided_placeholders, {graph_module})


def apply_for_args(
    graph_module: torch.fx.GraphModule,
    args: Sequence[Any],
    stride_changed_tensor_ids: Set[int],
) -> bool:
  """Rewrites views reachable from placeholders whose `args` changed strides.

  Extracts every placeholder of `graph_module` whose corresponding entry in
  `args` contains a tensor object tracked in `stride_changed_tensor_ids`, then
  rewrites view ops reachable from those placeholders via `apply`.

  Args:
    graph_module: The submodule FX GraphModule to inspect and rewrite in place.
    args: Positional runtime/fake arguments passed to `graph_module`.
    stride_changed_tensor_ids: Object ids (`id(tensor)`) of tensors whose
      runtime strides or `storage_offset` may differ from trace time. Callers
      must keep the tracked tensors alive so `id()` values are not reused.

  Returns:
    True if at least one placeholder matched `stride_changed_tensor_ids`, even
    when no view op is rewritten.

  Raises:
    ValueError: If `stride_changed_tensor_ids` is non-empty and `len(args)`
      differs from the number of placeholders in `graph_module`.
  """
  if not stride_changed_tensor_ids:
    return False
  placeholders = graph_module.graph.find_nodes(op="placeholder", sort=True)
  restrided_placeholders: list[torch.fx.Node] = []
  for placeholder, arg in zip(placeholders, args, strict=True):
    if any(
        isinstance(leaf, torch.Tensor) and id(leaf) in stride_changed_tensor_ids
        for leaf in pytree.tree_leaves(arg)
    ):
      restrided_placeholders.append(placeholder)
  apply(graph_module, restrided_placeholders)
  return bool(restrided_placeholders)
