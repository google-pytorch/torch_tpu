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

"""In-graph invoke_subgraph lowering for nested_compile_region."""

from collections.abc import Callable, Sequence
import dataclasses
import hashlib
from typing import Any
import torch
import torch.utils._pytree as pytree
from torch_tpu._internal import errors as tt_errors
from torch_tpu._internal import execution_mode
from torch_tpu._internal.compile import compiler
from torch_tpu._internal.compile import tpu_torch_compile
from torch_tpu._internal.compile.fx_passes import mark_embedded_constants
from torch_tpu._internal.export import export


@dataclasses.dataclass(frozen=True)
class _CachedNestedRegion:
  """Cached MLIR module and output reconstructor for a nested region."""

  module: tpu_torch_compile.ContextedModule | None
  reconstruct_fn: Callable[[Sequence[Any], Sequence[torch.Tensor]], Any]
  updates_default_generator_state: bool = False


_NESTED_REGION_COMPILE_CACHE: dict[str, _CachedNestedRegion] = {}

__all__ = [
    "clear_cache",
    "handle_invoke_subgraph",
]


def clear_cache() -> None:
  """Clears the nested compile region cache."""
  _NESTED_REGION_COMPILE_CACHE.clear()


def _hash_length_prefixed_str(hasher: Any, value: str) -> None:
  """Appends a UTF-8 string preceded by its byte length (`<len>:<bytes>`).

  Length-prefixing prevents collisions across adjacent variable-length fields
  (e.g. `("ab", "c")` vs. `("a", "bc")`).
  """
  encoded = value.encode("utf-8")
  hasher.update(f"{len(encoded)}:".encode("utf-8"))
  hasher.update(encoded)


def _get_target_attr(module: torch.nn.Module, target: str) -> Any:
  """Retrieves a potentially nested attribute target from an FX module."""
  try:
    return torch.fx.graph_module._get_attr(module, target)
  except (AttributeError, AssertionError):
    return None


def _hash_module_tensor(
    hasher: Any, kind: str, name: str, tensor: torch.Tensor
) -> None:
  """Hashes a module tensor attribute into `hasher`.

  Constant TPU tensors (created by `mark_embedded_constants`) are hashed by
  their content fingerprint so identical embedded constants share cache entries.
  Other tensors (such as parameters and mutable buffers) are hashed by buffer
  identity (`data_ptr`), device, shape, dtype, and pinned-host status.
  """
  constant_fingerprint = tpu_torch_compile.constant_tensor_fingerprint(tensor)
  if constant_fingerprint is not None:
    _hash_length_prefixed_str(
        hasher,
        f"{kind}:{name}:const:{constant_fingerprint}:"
        f"{tuple(tensor.shape)}:{tensor.dtype}",
    )
    return
  is_pinned = compiler.is_pinned_host_tensor(tensor)
  _hash_length_prefixed_str(
      hasher,
      f"{kind}:{name}:dev:{tensor.device}:{tensor.data_ptr()}:"
      f"{tuple(tensor.shape)}:{tensor.dtype}:{tensor.requires_grad}:"
      f"{is_pinned}",
  )


def _get_default_generator() -> tuple[torch.Generator, int]:
  """Returns the active accelerator's default generator and device index.

  When called during `export.fx_to_mlir`, `default_generators` returns the
  export-mode override generator installed for the device.
  """
  device = torch.accelerator.current_accelerator()
  # pyrefly: ignore[missing-attribute]
  device_module = getattr(torch, device.type)
  # pyrefly: ignore[missing-attribute]
  default_device_index = device.index or 0
  return (
      device_module.default_generators[default_device_index],
      default_device_index,
  )


def _hash_subgraph_module(hasher: Any, subgraph: torch.fx.GraphModule) -> None:
  """Hashes a GraphModule's code, tensor attributes, and nested submodules."""
  _hash_length_prefixed_str(hasher, subgraph.code)

  for name, param in subgraph.named_parameters():
    _hash_module_tensor(hasher, "param", name, param)
  for name, buf in subgraph.named_buffers():
    _hash_module_tensor(hasher, "buf", name, buf)
  for node in subgraph.graph.nodes:
    if node.op == "get_attr":
      target_name = str(node.target)
      attr = _get_target_attr(subgraph, target_name)
      if isinstance(attr, torch.Tensor):
        _hash_module_tensor(hasher, "attr", target_name, attr)
      elif isinstance(attr, torch.fx.GraphModule):
        _hash_length_prefixed_str(hasher, f"submod:{target_name}")
        _hash_subgraph_module(hasher, attr)
      elif attr is not None and not isinstance(attr, torch.nn.Module):
        _hash_length_prefixed_str(
            hasher,
            f"attr_prim:{target_name}:{type(attr).__qualname__}:{attr!r}",
        )


def _compute_cache_key(
    subgraph: torch.fx.GraphModule,
    identifier: str,
    flat_bound: Sequence[Any],
    spec: pytree.TreeSpec,
) -> str:
  """Computes a cache key over subgraph code, attributes, and bound operands."""
  # Ensure any lifted constants in the subgraph are converted to constant ops
  # BEFORE computing the cache key so the graph is in its canonical state.
  mark_embedded_constants.apply(subgraph)
  hasher = hashlib.blake2b(digest_size=16)
  _hash_length_prefixed_str(hasher, identifier)
  _hash_subgraph_module(hasher, subgraph)

  _hash_length_prefixed_str(hasher, f"spec:{spec!r}")
  # Include active TPU autocast state because subgraph tracing dispatches
  # through AutocastPrivateUse1.
  autocast_enabled = torch.is_autocast_enabled("tpu")
  autocast_dtype = torch.get_autocast_dtype("tpu") if autocast_enabled else None
  _hash_length_prefixed_str(
      hasher, f"autocast:{autocast_enabled}:{autocast_dtype}"
  )

  default_gen: torch.Generator | None = None
  seen_generators: dict[int, int] = {}
  for item in flat_bound:
    if isinstance(item, torch.Tensor):
      is_pinned = compiler.is_pinned_host_tensor(item)
      traced_strides = export.effective_traced_strides(item)
      _hash_length_prefixed_str(
          hasher,
          f"tensor:{item.device}:{tuple(item.shape)}:{item.dtype}:"
          f"{traced_strides}:{item.requires_grad}:{is_pinned}",
      )
    elif isinstance(item, torch.Generator):
      if default_gen is None and torch.accelerator.is_available():
        default_gen, _ = _get_default_generator()
      first_pos = seen_generators.setdefault(id(item), len(seen_generators))
      _hash_length_prefixed_str(
          hasher, f"gen:{item.device}:{item is default_gen}:{first_pos}"
      )
    else:
      _hash_length_prefixed_str(
          hasher, f"prim:{type(item).__qualname__}:{item!r}"
      )

  return hasher.hexdigest()


def _to_placeholder(op: Any) -> Any:
  """Returns `op` as a like-shaped placeholder if it is a tensor."""
  if not isinstance(op, torch.Tensor):
    return op
  return tpu_torch_compile.placeholder(
      list(op.shape),
      op.dtype,
      op.requires_grad,
      is_pinned_host=compiler.is_pinned_host_tensor(op),
  )


def _export_and_cache_nested_region(
    subgraph: torch.fx.GraphModule,
    bound_operands: Sequence[Any],
    cache_key: str,
) -> _CachedNestedRegion:
  """Exports `subgraph` to MLIR and stores the result in the region cache."""
  subgraph_sample_args = [_to_placeholder(op) for op in bound_operands]

  # TODO: b/584354834 - Restore the export-mode default generator inside
  # fx_to_mlir so nested exports (including scan) do not need this workaround.
  in_export_mode = (
      execution_mode.eager_mode
      # pylint: disable-next=protected-access
      == execution_mode.EagerMode._INTERNAL_COMPILE_FX_GRAPH
  )
  saved_default_gen = (
      _get_default_generator()
      if in_export_mode and torch.accelerator.is_available()
      else None
  )
  try:
    subgraph_exported_mlir = export.fx_to_mlir(
        subgraph,
        args=subgraph_sample_args,
        arg_strides=[
            export.effective_traced_strides(op)
            if isinstance(op, torch.Tensor)
            else None
            for op in bound_operands
        ],
    )
  finally:
    if saved_default_gen is not None:
      tpu_torch_compile.set_export_mode_default_device_generator(
          *saved_default_gen
      )

  cached = _CachedNestedRegion(
      module=subgraph_exported_mlir.module,
      reconstruct_fn=subgraph_exported_mlir.reconstruct_fx_outputs_fn,
      updates_default_generator_state=(
          subgraph_exported_mlir.updates_default_generator_state
      ),
  )
  _NESTED_REGION_COMPILE_CACHE[cache_key] = cached
  return cached


def _invoke_cached_subgraph(
    cached: _CachedNestedRegion,
    identifier: str,
    bound_operands: Sequence[Any],
    tensor_operands: Sequence[torch.Tensor],
    explicit_generators: Sequence[torch.Generator],
) -> Any:
  """Dispatches `create_invoke_subgraph_op` and threads RNG generator state."""
  if cached.module is None:
    return cached.reconstruct_fn(bound_operands, [])

  generators = list(explicit_generators)
  if cached.updates_default_generator_state:
    default_gen, _ = _get_default_generator()
    generators.append(default_gen)

  # export.fx_to_mlir keeps duplicate argument_generators; TraverseAndCompile
  # deduplicates RNG inputs while outputs keep all entries.
  rng_inputs = [
      tpu_torch_compile.get_device_state_tensor(g)
      for g in dict.fromkeys(generators)
  ]
  results = tpu_torch_compile.create_invoke_subgraph_op(
      inputs=list(tensor_operands) + rng_inputs,
      subgraph_module=cached.module,
      identifier=identifier,
  )
  if generators:
    num_gens = len(generators)
    updated_rng_states = results[-num_gens:]
    results = results[:-num_gens]
    for gen, state in zip(generators, updated_rng_states, strict=True):
      tpu_torch_compile.set_device_state_tensor(gen, state)

  return cached.reconstruct_fn(bound_operands, results)


def handle_invoke_subgraph(
    subgraph: Any,
    identifier: str | None,
    *operands: Any,
    **kwargs: Any,
) -> Any:
  """Lowers `torch.ops.higher_order.invoke_subgraph` to MLIR.

  Args:
    subgraph: The `torch.fx.GraphModule` representing the nested region.
    identifier: Optional region identifier used in the cache key and function
      symbol name. Defaults to `"subgraph"` when `None`.
    *operands: Positional arguments bound to `subgraph` placeholders.
    **kwargs: Keyword arguments bound to `subgraph` placeholders.

  Returns:
    The reconstructed output structure produced by `subgraph`.

  Raises:
    TypeError: If `subgraph` is not a `GraphModule` or required arguments are
      missing.
    NotImplementedError: If any tensor operand has a dynamic shape.
  """
  if not isinstance(subgraph, torch.fx.GraphModule):
    raise TypeError(f"Expected GraphModule, got {type(subgraph)}")

  identifier = identifier or "subgraph"

  # Bind operands and kwargs to placeholder arguments.
  placeholders = [n for n in subgraph.graph.nodes if n.op == "placeholder"]
  bound_operands = list(operands)
  for p in placeholders[len(bound_operands) :]:
    if p.target in kwargs:
      bound_operands.append(kwargs[p.target])
    elif len(p.args) > 0:
      bound_operands.append(p.args[0])
    else:
      raise TypeError(f"Missing required argument: {p.target}")

  tensor_operands = [x for x in bound_operands if isinstance(x, torch.Tensor)]
  # TODO: b/556849778 - Support bounded-dynamic operands in
  # nested_compile_region by propagating dynamic dimension bounds into
  # placeholders, fx_to_mlir (use_stablehlo_bounds=True), and the cache key.
  for i, op in enumerate(tensor_operands):
    if op.device.type == "tpu" and tpu_torch_compile.has_dynamic_shape(op):
      raise tt_errors.tt_error(
          NotImplementedError,
          "dynamic-shaped tensor inputs are not yet supported"
          f" (got dynamic shape at tensor operand {i})",
          api_name="nested_compile_region",
      )

  explicit_generators = [
      x for x in bound_operands if isinstance(x, torch.Generator)
  ]

  flat_bound, spec = pytree.tree_flatten(bound_operands)
  cache_key = _compute_cache_key(subgraph, identifier, flat_bound, spec)
  cached = _NESTED_REGION_COMPILE_CACHE.get(cache_key)
  if cached is None:
    cached = _export_and_cache_nested_region(
        subgraph, bound_operands, cache_key
    )

  return _invoke_cached_subgraph(
      cached, identifier, bound_operands, tensor_operands, explicit_generators
  )


for _key in (
    torch._C.DispatchKey.XLA,
    torch._C.DispatchKey.PrivateUse1,
):
  torch.ops.higher_order.invoke_subgraph.py_impl(_key)(handle_invoke_subgraph)
torch.ops.higher_order.invoke_subgraph.fallthrough(
    torch.DispatchKey.AutocastPrivateUse1
)
