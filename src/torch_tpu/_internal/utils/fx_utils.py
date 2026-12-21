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

"""Utility helpers for inspecting PyTorch FX graphs and GraphModules."""

from collections.abc import Collection, Iterator, Set

import torch

_INTEGER_DTYPES: frozenset[torch.dtype] = frozenset({
    torch.uint8,
    torch.uint16,
    torch.uint32,
    torch.uint64,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
})


def is_integer_dtype(dtype: torch.dtype) -> bool:
  """Returns whether `dtype` is a signed or unsigned integer dtype."""
  return dtype in _INTEGER_DTYPES


def get_subgraph_modules(
    module: torch.fx.GraphModule | None, node: torch.fx.Node
) -> Iterator[torch.fx.GraphModule]:
  """Yields `GraphModule` subgraphs referenced by a higher-order op `node`.

  Args:
    module: Owning `GraphModule` used to resolve `get_attr` subgraph targets, or
      `None`, in which case no subgraphs are yielded.
    node: FX `Node` whose higher-order op inputs are inspected.

  Yields:
    Each resolved `GraphModule` referenced by `node`.
  """
  if module is None or not isinstance(
      node.target, torch._ops.HigherOrderOperator  # pylint: disable=protected-access
  ):
    return
  for arg in node.all_input_nodes:
    if arg.op != "get_attr" or not arg.target:
      continue
    try:
      submod = module.get_submodule(str(arg.target))
    except AttributeError:
      continue
    if isinstance(submod, torch.fx.GraphModule):
      yield submod


def _has_skipped_prefix(path: str, skip_targets: Set[str]) -> bool:
  """Returns whether `path` or any dotted ancestor prefix is skipped."""
  while path:
    if path in skip_targets:
      return True
    path, _, _ = path.rpartition(".")
  return False


def iter_tensor_get_attrs(
    gm_or_graph: torch.fx.GraphModule | torch.fx.Graph,
    skip_targets: Collection[str] = (),
) -> Iterator[tuple[torch.fx.GraphModule, str, torch.Tensor]]:
  """Yields `(gm, attr_target, tensor)` for unique tensor `get_attr` targets.

  Traverses `gm_or_graph` (or its owning `GraphModule`) and any nested
  `GraphModule`s, yielding each unique `get_attr` target in graph order whose
  resolved attribute is a `torch.Tensor`.

  Args:
    gm_or_graph: The root FX `GraphModule` or `Graph` to inspect.
    skip_targets: Module-qualified `get_attr` target paths or nested module
      paths to skip (bare `attr_target` on root, `f"{mod_path}.{attr_target}"`
      on nested modules; skipping a nested module path skips all attributes
      under that module and its descendants).

  Yields:
    Tuples of `(gm, attr_target, target_tensor)`.
  """
  if isinstance(gm_or_graph, torch.fx.GraphModule):
    root = gm_or_graph
  elif isinstance(gm_or_graph.owning_module, torch.fx.GraphModule):
    root = gm_or_graph.owning_module
  else:
    return

  skip_target_set = frozenset(skip_targets)
  for mod_path, gm in root.named_modules():
    if not isinstance(gm, torch.fx.GraphModule):
      continue
    if mod_path and _has_skipped_prefix(mod_path, skip_target_set):
      continue
    unique_attr_targets = dict.fromkeys(
        str(node.target) for node in gm.graph.find_nodes(op="get_attr")
    )
    for attr_target in unique_attr_targets:
      qualified_target = (
          f"{mod_path}.{attr_target}" if mod_path else attr_target
      )
      if _has_skipped_prefix(qualified_target, skip_target_set):
        continue
      # pylint: disable-next=protected-access
      target = torch.fx.graph_module._get_attr(gm, attr_target)
      if isinstance(target, torch.Tensor):
        yield gm, attr_target, target
