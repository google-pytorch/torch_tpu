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

from collections.abc import Collection, Sequence
import copy
from typing import Any

import torch
from torch.utils import _pytree as pytree

_VIEW_TARGETS = frozenset({
    torch.ops.aten.view.default,
    torch.ops.aten._unsafe_view.default,  # pylint: disable=protected-access
    torch.ops.aten.view_copy.default,
})
_RESHAPE_ALIAS_TARGETS = frozenset({
    torch.ops.aten._reshape_alias.default,  # pylint: disable=protected-access
    torch.ops.aten._reshape_alias_copy.default,  # pylint: disable=protected-access
})
_COPY_VIEW_TARGETS = frozenset({
    torch.ops.aten.view_copy.default,
    torch.ops.aten._reshape_alias_copy.default,  # pylint: disable=protected-access
})


def apply(
    graph_module: torch.fx.GraphModule,
    restrided_placeholders: Sequence[torch.fx.Node],
) -> None:
  """Rewrites view ops reachable from `restrided_placeholders` to reshape.

  Normalizing a non-contiguous dynamic TPU output to a contiguous `FakeTensor`
  can make downstream transposed inputs to `aten.view`, `aten._unsafe_view`,
  `aten.view_copy`, or `aten._reshape_alias(_copy)` non-contiguous or carry
  stale trace-time stride arguments. Rewriting these ops to
  `aten.reshape.default` (plus `aten.clone.default` for `*_copy` variants)
  preserves reshape semantics regardless of contiguity during both fake
  propagation and lowering.

  `aten.as_strided` is intentionally not rewritten because it indexes raw
  storage with explicit `(size, stride, storage_offset)` and does not share
  reshape semantics.

  Args:
    graph_module: The FX GraphModule to rewrite in place.
    restrided_placeholders: Placeholder nodes whose runtime tensor strides or
      `storage_offset` may differ from the original trace.
  """
  if not restrided_placeholders:
    return
  reachable: set[torch.fx.Node] = set(restrided_placeholders)
  changed = False
  for node in list(graph_module.graph.nodes):
    if node in reachable:
      continue
    if any(inp in reachable for inp in node.all_input_nodes):
      reachable.add(node)
      if node.op == "call_function" and (
          node.target in _VIEW_TARGETS or node.target in _RESHAPE_ALIAS_TARGETS
      ):
        is_reshape_alias = node.target in _RESHAPE_ALIAS_TARGETS
        is_copy = node.target in _COPY_VIEW_TARGETS
        node.target = torch.ops.aten.reshape.default
        if is_reshape_alias and len(node.args) > 2:
          node.args = node.args[:2]
        if "size" in node.kwargs or (
            is_reshape_alias and "stride" in node.kwargs
        ):
          new_kwargs = dict(node.kwargs)
          if "size" in new_kwargs:
            shape_arg = new_kwargs.pop("size")
            if len(node.args) == 1:
              node.args = (node.args[0], shape_arg)
            else:
              new_kwargs["shape"] = shape_arg
          if is_reshape_alias:
            new_kwargs.pop("stride", None)
          node.kwargs = new_kwargs
        if is_copy:
          with graph_module.graph.inserting_after(node):
            clone_node = graph_module.graph.call_function(
                torch.ops.aten.clone.default,
                (node,),
                {"memory_format": torch.contiguous_format},
            )
          clone_node.meta = copy.copy(node.meta)
          node.replace_all_uses_with(
              clone_node,
              delete_user_cb=lambda user, clone=clone_node: user is not clone,
          )
          reachable.add(clone_node)
        changed = True
  if changed:
    graph_module.recompile()


def apply_for_args(
    graph_module: torch.fx.GraphModule,
    args: Sequence[Any],
    stride_changed_tensor_ids: Collection[int],
) -> bool:
  """Rewrites views reachable from placeholders whose `args` changed strides.

  Extracts every placeholder of `graph_module` whose corresponding entry in
  `args` contains a tensor object tracked in `stride_changed_tensor_ids`, then
  rewrites view ops reachable from those placeholders via `apply`.

  Args:
    graph_module: The submodule FX GraphModule to inspect and rewrite in place.
    args: Positional runtime/fake arguments passed to `graph_module`.
    stride_changed_tensor_ids: Object ids (`id(tensor)`) of tensors whose
      runtime strides or `storage_offset` may differ from trace time.

  Returns:
    True if at least one placeholder matched `stride_changed_tensor_ids`.
  """
  if not stride_changed_tensor_ids:
    return False
  placeholders = graph_module.graph.find_nodes(op="placeholder", sort=True)
  restrided_placeholders = [
      placeholder
      for placeholder, arg in zip(placeholders, args, strict=True)
      if any(
          id(leaf) in stride_changed_tensor_ids
          for leaf in pytree.tree_leaves(arg)
      )
  ]
  apply(graph_module, restrided_placeholders)
  return bool(restrided_placeholders)
