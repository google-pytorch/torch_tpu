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

"""Utilities to align dynamic TPU FakeTensor layouts with runtime buffers."""

from collections.abc import Sequence
from typing import Any

import torch
from torch import _guards
from torch._functorch import config as functorch_config
from torch._functorch._aot_autograd import descriptors as aot_descriptors
from torch._functorch._aot_autograd import schemas as aot_schemas
from torch._inductor import utils as inductor_utils
from torch._subclasses import fake_tensor
from torch.fx.experimental import symbolic_shapes
from torch.fx.passes import shape_prop
from torch_tpu._internal.compile import compiler
from torch_tpu._internal.compile.dynamic import view_decomposition
from torch_tpu._internal.compile.fx_passes import rewrite_views_to_reshape

_POST_SAVED_AOT_INPUT_TYPES = (
    aot_descriptors.BackwardTokenAOTInput,
    aot_descriptors.PhiloxBackwardSeedAOTInput,
    aot_descriptors.PhiloxBackwardBaseOffsetAOTInput,
)


def has_same_static_strides_and_offset(
    first: torch.Tensor, second: torch.Tensor
) -> bool:
  """Returns True if both tensors have statically equal offset and strides.

  Both tensors must be strided. Does not emit `ShapeEnv` guards.
  """
  return (
      first.ndim == second.ndim
      and symbolic_shapes.statically_known_true(
          first.storage_offset() == second.storage_offset()
      )
      and all(
          symbolic_shapes.statically_known_true(s1 == s2)
          for s1, s2 in zip(first.stride(), second.stride(), strict=True)
      )
  )


def update_placeholder_tensor_meta(
    placeholder: torch.fx.Node, tensor: torch.Tensor
) -> None:
  """Updates `placeholder.meta` tensor entries in place to match `tensor`.

  Always sets `val` and refreshes `example_value` if present. Rebuilds
  `tensor_meta` only when it is already a `shape_prop.TensorMetadata`,
  preserving `is_quantized` and `qparams`. For strided tensors, sets
  `memory_format` without `ShapeEnv` guards (`torch.contiguous_format` when
  statically row-major contiguous, else `None`, including `channels_last`); for
  non-strided tensors, writes `stride=()` and `memory_format=None`.

  Args:
    placeholder: FX placeholder node whose `meta` dict is updated in place.
    tensor: Replacement tensor whose metadata is recorded.
  """
  placeholder.meta["val"] = tensor
  if "example_value" in placeholder.meta:
    placeholder.meta["example_value"] = tensor
  existing_meta = placeholder.meta.get("tensor_meta")
  if not isinstance(existing_meta, shape_prop.TensorMetadata):
    return
  if tensor.layout == torch.strided:
    # Avoid `shape_prop._extract_tensor_metadata`, which can emit `ShapeEnv`
    # guards on backed `SymInt`s.
    stride = tensor.stride()
    is_contiguous = view_decomposition.has_contiguous_strides(
        tensor.shape, stride
    )
    memory_format = torch.contiguous_format if is_contiguous else None
  else:
    # Match `shape_prop._extract_tensor_metadata` for non-strided layouts.
    stride = ()
    memory_format = None
  placeholder.meta["tensor_meta"] = shape_prop.TensorMetadata(
      shape=tensor.shape,
      dtype=tensor.dtype,
      requires_grad=tensor.requires_grad,
      stride=stride,
      memory_format=memory_format,
      is_quantized=existing_meta.is_quantized,
      qparams=existing_meta.qparams,
  )


def to_contiguous_fake_tensor(
    tensor: Any,
    metadata_source: object = None,
) -> tuple[Any, bool, bool]:
  """Rebuilds a strided `FakeTensor` as contiguous at storage offset 0.

  PJRT materializes dynamic-shaped TPU outputs as fresh contiguous offset-0
  buffers at runtime. Shape dynamism is intentionally unchecked so callers gate
  on the compiled artifact's dynamic output mask or `fw_output_is_dynamic_tpu`,
  keeping `SymInt` dimensions concretized in `ShapeEnv` aligned. `tensor.device`
  is also unchecked because compiled TPU submodules can emit CPU-device
  `FakeTensor`s via `torch.ops.ao.offload`.

  Args:
    tensor: Candidate output or saved-activation value from a TPU submodule.
    metadata_source: Optional fallback source for unset TorchTPU attributes;
      attributes already set on `tensor` take precedence. When `None`, only
      attributes present on `tensor` are copied.

  Returns:
    `(result, rebuilt, stride_changed)`. When `tensor` is a strided `FakeTensor`
    with an associated fake mode, `result` is the fresh contiguous offset-0
    `FakeTensor`, `rebuilt` is True, and `stride_changed` is True when
    `tensor`'s strides or `storage_offset` are not statically known equal to
    `result`. Otherwise returns `(tensor, False, False)` unchanged.
  """
  if (
      not isinstance(tensor, fake_tensor.FakeTensor)
      or tensor.layout != torch.strided
  ):
    return tensor, False, False
  fake_mode = fake_tensor.maybe_get_fake_mode(tensor)
  if fake_mode is None:
    return tensor, False, False
  with fake_mode:
    contiguous = tensor.new_empty(tuple(tensor.shape))
  if tensor.requires_grad:
    contiguous.requires_grad_(True)
  for src in (tensor, metadata_source):
    if src is not None:
      compiler.copy_tpu_tensor_metadata(src, contiguous)
  stride_changed = not has_same_static_strides_and_offset(tensor, contiguous)
  return contiguous, True, stride_changed


def count_lifted_effect_tokens(
    tracing_ctx: _guards.TracingContext | None,
) -> int:
  """Returns the number of leading lifted effect-token forward outputs.

  AOTAutograd decides whether to unlift effect tokens during forward
  partitioning, and `unlift_tokens` clears only the outer `fw_metadata.tokens`
  (leaving `inner_meta.tokens` populated for tensor subclasses). Callers must
  capture this count at forward compile time so lazy backward compilation cannot
  observe a changed `functorch_config.unlift_effect_tokens` setting.

  Args:
    tracing_ctx: Active forward `TracingContext`, or `None` when unavailable.

  Returns:
    The number of leading lifted effect-token outputs, or 0 when `tracing_ctx`
    or `tracing_ctx.fw_metadata` is `None`, or when
    `functorch_config.unlift_effect_tokens` is True.
  """
  if functorch_config.unlift_effect_tokens or tracing_ctx is None:
    return 0
  fw_metadata = tracing_ctx.fw_metadata
  if fw_metadata is None:
    return 0
  return len(fw_metadata.tokens)


def _can_map_saved_bw_inputs(
    fw_metadata: aot_schemas.ViewAndMutationMeta,
    bw_offset: int,
    num_lifted_tokens: int,
) -> bool:
  """Returns True if `fw_metadata` and counts can map saved forward outputs."""
  num_opaque = fw_metadata.num_opaque_objects_saved_for_bw or 0
  # `tensors_saved_for_backwards_slice` asserts this field is not None.
  return (
      fw_metadata.num_tensors_saved_with_no_vc_check is not None
      and bw_offset >= 0
      and num_opaque >= 0
      and num_lifted_tokens >= 0
  )


def _is_post_saved_bw_placeholder(placeholder: torch.fx.Node) -> bool:
  """Returns True if `placeholder` follows saved activations in backward."""
  desc = placeholder.meta.get("desc")
  if not isinstance(desc, aot_descriptors.AOTInput):
    return False
  return desc.is_tangent() or isinstance(desc, _POST_SAVED_AOT_INPUT_TYPES)


def _map_dynamic_fwd_outputs_to_bw_input_indices(
    fw_output_is_dynamic_tpu: Sequence[bool],
    fw_metadata: aot_schemas.ViewAndMutationMeta,
    bw_placeholders: Sequence[torch.fx.Node],
    bw_offset: int,
    num_lifted_tokens: int,
) -> Sequence[int]:
  """Maps saved dynamic-TPU forward output flags to backward input indices."""
  # Skip leading lifted effect tokens captured at forward compile time before
  # applying `tensors_saved_for_backwards_slice`.
  saved_mask = fw_output_is_dynamic_tpu[num_lifted_tokens:][
      fw_metadata.tensors_saved_for_backwards_slice
  ]
  num_opaque = fw_metadata.num_opaque_objects_saved_for_bw or 0
  # Mutated subclass inputs (multi-slot or dynamic-shaped with `SymInt` slots)
  # can make `inner_meta.num_forward` start earlier than the partitioned saved
  # outputs. Cross-check against `saved_tensor_is_graph_input` when present
  # (PyTorch >= 2.14) and against the first post-saved backward descriptor to
  # bind `fw_metadata` to `bw_placeholders`; bail out on any mismatch.
  # TODO: b/582377587 - Read `fw_metadata.saved_tensor_is_graph_input` directly
  # once minimum OSS PyTorch is >= 2.14.0.
  expected_saved = getattr(fw_metadata, "saved_tensor_is_graph_input", None)
  if expected_saved is not None and len(saved_mask) != len(expected_saved):
    return ()
  first_post_saved = next(
      (
          idx
          for idx, placeholder in enumerate(bw_placeholders)
          if _is_post_saved_bw_placeholder(placeholder)
      ),
      None,
  )
  if (
      first_post_saved is not None
      and len(saved_mask) != first_post_saved - bw_offset - num_opaque
  ):
    return ()
  if bw_offset + len(saved_mask) + num_opaque > len(bw_placeholders):
    return ()
  return [
      bw_offset + saved_idx
      for saved_idx, is_dynamic_tpu in enumerate(saved_mask)
      if is_dynamic_tpu
  ]


def _restride_bw_placeholder(
    placeholder: torch.fx.Node,
    example_input: object,
) -> tuple[fake_tensor.FakeTensor | None, bool]:
  """Rebuilds a marked backward placeholder's `FakeTensor` as contiguous.

  Args:
    placeholder: Backward placeholder node whose metadata is updated in place.
    example_input: Corresponding example input used as a fallback metadata
      source.

  Returns:
    `(new_val, stride_changed)` when `placeholder.meta.get("val")` is a strided
    `FakeTensor` that was rebuilt, or `(None, False)` otherwise.
  """
  new_val, rebuilt, stride_changed = to_contiguous_fake_tensor(
      placeholder.meta.get("val"), metadata_source=example_input
  )
  if not rebuilt:
    return None, False
  update_placeholder_tensor_meta(placeholder, new_val)
  return new_val, stride_changed


def restride_bw_dynamic_inputs_to_contiguous(
    graph_module: torch.fx.GraphModule,
    example_inputs: Sequence[inductor_utils.InputType],
    fw_output_is_dynamic_tpu: Sequence[bool] | None,
    tracing_ctx: _guards.TracingContext | None,
    *,
    num_lifted_tokens: int = 0,
) -> tuple[Sequence[inductor_utils.InputType], tuple[int, ...]]:
  """Restrides saved dynamic TPU backward inputs to contiguous offset 0.

  Mutates matching placeholder metadata in `graph_module` in place and rewrites
  view ops reachable from restrided placeholders to `aten.reshape.default`.

  Args:
    graph_module: Backward FX GraphModule to update in place.
    example_inputs: Backward example inputs aligned with graph placeholders.
    fw_output_is_dynamic_tpu: Per-forward-output mask indicating which forward
      outputs are dynamic-shaped tensors from compiled TPU submodules, or `None`
      when unavailable.
    tracing_ctx: Active `TracingContext` carrying `fw_metadata`, or `None` when
      unavailable.
    num_lifted_tokens: Number of leading lifted effect-token entries in
      `fw_output_is_dynamic_tpu`, captured at forward compile time via
      `count_lifted_effect_tokens`.

  Returns:
    `(restrided_example_inputs, restrided_indices)` where every marked strided
    saved `FakeTensor` is replaced by a fresh contiguous offset-0 `FakeTensor`,
    and `restrided_indices` contains only the indices whose strides or
    `storage_offset` changed. Returns `(example_inputs, ())` when no entry is
    marked, `fw_metadata` is absent or misaligned, any saved-input or token
    count is negative, or `example_inputs` length differs from the placeholder
    count.
  """
  if not fw_output_is_dynamic_tpu or not any(fw_output_is_dynamic_tpu):
    return example_inputs, ()
  fw_metadata = tracing_ctx.fw_metadata if tracing_ctx is not None else None
  # AOTAutograd places saved SymInt inputs before saved activation tensors at
  # the start of the backward graph's placeholder list.
  bw_offset = (
      fw_metadata.num_symints_saved_for_bw if fw_metadata is not None else None
  )
  if (
      fw_metadata is None
      or bw_offset is None
      or not _can_map_saved_bw_inputs(fw_metadata, bw_offset, num_lifted_tokens)
  ):
    return example_inputs, ()

  bw_placeholders = graph_module.graph.find_nodes(op="placeholder", sort=True)
  if len(bw_placeholders) != len(example_inputs):
    return example_inputs, ()
  bw_input_indices = _map_dynamic_fwd_outputs_to_bw_input_indices(
      fw_output_is_dynamic_tpu,
      fw_metadata,
      bw_placeholders=bw_placeholders,
      bw_offset=bw_offset,
      num_lifted_tokens=num_lifted_tokens,
  )
  if not bw_input_indices:
    return example_inputs, ()

  restrided_example_inputs = list(example_inputs)
  restrided_placeholders: list[torch.fx.Node] = []
  restrided_indices: list[int] = []
  for input_idx in bw_input_indices:
    placeholder = bw_placeholders[input_idx]
    new_val, stride_changed = _restride_bw_placeholder(
        placeholder, restrided_example_inputs[input_idx]
    )
    if new_val is None:
      continue
    restrided_example_inputs[input_idx] = new_val
    if stride_changed:
      restrided_placeholders.append(placeholder)
      restrided_indices.append(input_idx)
  rewrite_views_to_reshape.apply(graph_module, restrided_placeholders)
  return restrided_example_inputs, tuple(restrided_indices)
