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

"""Runs PyTorch flex_attention on TPU tensors.

Upstream flex_attention rejects TPU tensors and has no TPU kernel for its
higher-order op. `patch()` lets TPU tensors through and redirects the common
case (no score_mod, no LSE requested) to scaled_dot_product_attention with an
additive bias built from the BlockMask, which TorchTPU lowers to its flash
attention kernel. Everything else falls back to upstream's eager math path.
"""

# pylint: disable=protected-access

import inspect
import types
from typing import Any
import weakref

import torch
from torch._higher_order_ops.flex_attention import flex_attention_backward
from torch.nn.attention import flex_attention
import torch.nn.functional as F

_LEAF_TYPES = frozenset((
    int,
    float,
    bool,
    str,
    bytes,
    complex,
    type(None),
    range,
    types.EllipsisType,
    torch.dtype,
    torch.device,
    torch.layout,
    torch.memory_format,
))
_VersionTag = tuple[Any, ...]
_TensorRefs = tuple[weakref.ref[torch.Tensor], ...]


def _is_causal_2d(mask: torch.Tensor) -> torch.Tensor:
  return (mask == torch.ones_like(mask).tril_()).all()


def equal_square_tile_size(mask: torch.Tensor) -> int | None:
  """Returns d if `mask` is T // d identical d x d tiles along its diagonal.

  Such a [T, T] bool mask is T // d equal-length documents that share one
  within-document mask and never see each other.
  """
  if mask.shape[0] <= 1:
    return None
  num_docs, _ = _classify_mask_2d(mask, check_doc_len=True)
  return mask.shape[0] // num_docs if num_docs > 1 else None


def _classify_mask_2d(
    mask: torch.Tensor, check_doc_len: bool
) -> tuple[int, bool]:
  """Returns `(num_docs, is_causal)` for a non-empty square `[T, T]` mask."""
  size = mask.shape[0]
  if not check_doc_len or size <= 1:
    return 1, bool(_is_causal_2d(mask).item())

  # Entry i of the sub-diagonal is mask[i + 1, i]: False starts a new document.
  # A causal mask is True on the entire sub-diagonal, so batching the break
  # search with the full-mask causal check resolves single-document masks in a
  # single host sync.
  subdiag_false = ~mask.diagonal(offset=-1)
  first_break = torch.where(
      subdiag_false.any(), subdiag_false.int().argmax().int(), size
  )
  first_break, full_causal = torch.stack(
      [first_break, _is_causal_2d(mask).int()]
  ).tolist()
  if first_break >= size:
    return 1, bool(full_causal)
  doc_len = first_break + 1
  if size % doc_len:
    return 1, False
  num_docs = size // doc_len
  diag = torch.eye(num_docs, dtype=torch.bool, device=mask.device)
  expected = diag[:, None, :, None] & mask[None, :doc_len, None, :doc_len]
  is_tiled, doc_causal = torch.stack([
      (mask.reshape(num_docs, doc_len, num_docs, doc_len) == expected).all(),
      _is_causal_2d(mask[:doc_len, :doc_len]),
  ]).tolist()
  return (num_docs, doc_causal) if is_tiled else (1, False)


def _code_names(code: types.CodeType) -> list[str]:
  names: set[str] = set()
  stack = [code]
  while stack:
    cur = stack.pop()
    names.update(cur.co_names)
    stack.extend(
        const for const in cur.co_consts if isinstance(const, types.CodeType)
    )
  return sorted(names)


def _mask_mod_version(
    mask_mod: Any, *, compiling: bool
) -> tuple[_VersionTag, _TensorRefs] | None:
  """Returns `(version_tag, tensor_refs)` for `mask_mod`, or None if unsafe.

  Only traverses plain functions (closures, defaults, referenced globals) and
  immutable `tuple`/`frozenset` containers, recording leaf values, code objects,
  and tensor versions in eager mode. Fails closed on mutable containers (`list`,
  `set`, `Mapping`), function attributes, unbound closure cells, inference
  tensors, non-`torch` modules, and unsupported or opaque objects. Under
  `torch.compile`,
  `assume_constant_result` cannot guard on tensor contents or external mutable
  state, so any `mask_mod` with closures, defaults, or referenced globals other
  than `torch` returns None.
  """
  tensors: list[torch.Tensor] = []
  tag: list[Any] = []
  seen: set[int] = set()
  stack: list[Any] = [mask_mod]
  while stack:
    obj = stack.pop()
    obj_type = type(obj)
    if obj_type in _LEAF_TYPES:
      tag.append(("leaf", obj_type, obj))
      continue
    obj_id = id(obj)
    if obj_id in seen:
      tag.append(("seen", obj_id))
      continue
    seen.add(obj_id)
    if isinstance(obj, torch.Tensor):
      if compiling:
        return None
      try:
        tag.append(("tensor", obj_id, obj._version))
      except RuntimeError:
        return None
      tensors.append(obj)
    elif inspect.isfunction(obj):
      if obj.__dict__:
        return None
      if compiling and (
          obj.__closure__ or obj.__defaults__ or obj.__kwdefaults__
      ):
        return None
      tag.append(("fn", obj_id, obj.__code__))
      try:
        closure_vals = tuple(
            cell.cell_contents for cell in obj.__closure__ or ()
        )
      except ValueError:
        return None
      tag.append(("closure", len(closure_vals)))
      stack.extend(closure_vals)
      defaults = obj.__defaults__ or ()
      tag.append(("defaults", len(defaults)))
      stack.extend(defaults)
      kwdefaults = obj.__kwdefaults__ or {}
      tag.append(("kwdefaults", len(kwdefaults)))
      for key, value in kwdefaults.items():
        stack.append(value)
        stack.append(key)
      for name in _code_names(obj.__code__):
        if name in obj.__globals__:
          value = obj.__globals__[name]
          if compiling and value is not torch:
            return None
          stack.append(value)
        else:
          tag.append(("missing", name))
    elif obj_type in (tuple, frozenset):
      tag.append(("seq", obj_type, len(obj)))
      stack.extend(obj)
    elif inspect.isbuiltin(obj) or obj is torch:
      # PyTorch's `noop_mask`/`and_masks`/`or_masks` reference `torch.bool`;
      # other modules may hold mutable tensors or helpers, so fail closed.
      tag.append(("const", obj_id))
    else:
      return None
  if compiling:
    return (), ()
  try:
    return tuple(tag), tuple(weakref.ref(t) for t in tensors)
  except TypeError:
    return None


def _cache_entry_valid(
    entry: tuple[Any, ...] | None, mask_mod: Any, version_tag: _VersionTag
) -> bool:
  return (
      entry is not None
      and entry[0] is mask_mod
      and entry[1] == version_tag
      and (not entry[2] or all(ref() is not None for ref in entry[2]))
  )


def patch() -> None:
  """Patches PyTorch flex_attention to support TPU tensors."""
  original_validate = flex_attention._validate_device

  def _validate_device(query, key, value):
    if query.device.type != "tpu":
      original_validate(query, key, value)

  flex_attention._validate_device = _validate_device

  dispatch_key = torch._C.DispatchKey.CompositeExplicitAutograd
  original_bwd = flex_attention_backward.py_kernels.pop(dispatch_key)

  @flex_attention_backward.py_impl(dispatch_key)
  def _sdpa_dense_backward(query, key, value, *args, **kwargs):
    with query.device:
      return original_bwd(query, key, value, *args, **kwargs)

  flex_attention.flex_attention = _wrap_flex_attention(
      flex_attention.flex_attention
  )


def _wrap_flex_attention(original_flex_attention):
  """Wraps `original_flex_attention` with the TPU SDPA redirect."""
  mask_info_cache = weakref.WeakKeyDictionary()
  sliced_mask_mod_error = getattr(
      flex_attention, "_sliced_mask_mod_error", object()
  )

  @torch.compiler.assume_constant_result
  def _classify_block_mask(
      block_mask: flex_attention.BlockMask,
      q_len: int,
      kv_len: int,
      check_doc_len: bool,
      device: torch.device,
      *,
      compiling: bool,
  ) -> tuple[int, bool, _VersionTag | None, _TensorRefs, torch.Tensor | None]:
    """Returns `(num_docs, is_causal, version_tag, refs, doc_bool_mask)`.

    Materializes at most one `[1, 1, q_len, kv_len]` bool mask. On eager
    non-causal misses for square broadcastable non-noop masks, returns the
    per-document bool slice so `_get_sdpa_attn_bias` reuses it instead of
    calling `create_mask` again; otherwise `doc_bool_mask` is None (and
    `compiling=True` returns only Python constants).
    """
    mask_mod = block_mask.mask_mod
    version_info = _mask_mod_version(mask_mod, compiling=compiling)
    if version_info is None:
      if compiling:
        return 1, False, None, (), None
      version_tag, refs = None, ()
    else:
      version_tag, refs = version_info

    b_mask, h_mask = block_mask.kv_num_blocks.shape[:2]
    if not (q_len > 0 and q_len == kv_len and b_mask == 1 and h_mask == 1):
      return 1, False, version_tag, refs, None

    if mask_mod is flex_attention.noop_mask:
      return 1, q_len == 1, version_tag, refs, None

    cache = None
    key = (q_len, kv_len, check_doc_len)
    if version_tag is not None:
      cache = mask_info_cache.setdefault(block_mask, {})
      entry = cache.get(key)
      if _cache_entry_valid(entry, mask_mod, version_tag):
        return entry[3], entry[4], version_tag, refs, None

    with torch.no_grad():
      bool_mask = flex_attention.create_mask(
          mask_mod, 1, 1, q_len, kv_len, device=device
      )
      num_docs, is_causal = _classify_mask_2d(bool_mask[0, 0], check_doc_len)
    if cache is not None:
      cache[key] = (mask_mod, version_tag, refs, num_docs, is_causal)

    if is_causal or compiling:
      return num_docs, is_causal, version_tag, refs, None
    doc_len = q_len // num_docs
    return (
        num_docs,
        False,
        version_tag,
        refs,
        bool_mask[:, :, :doc_len, :doc_len],
    )

  def _get_sdpa_attn_bias(
      block_mask: flex_attention.BlockMask,
      q_len: int,
      kv_len: int,
      dtype: torch.dtype,
      device: torch.device,
      version_tag: _VersionTag | None,
      refs: _TensorRefs,
      bool_mask: torch.Tensor | None = None,
  ) -> torch.Tensor:
    """Returns additive SDPA bias, bypassing cache when `version_tag` is None."""
    mask_mod = block_mask.mask_mod
    cache = None
    key = (q_len, kv_len, dtype, device)
    if version_tag is not None:
      # Cached on the BlockMask. Under torch.compile Dynamo records the cache
      # write as a side effect, so the bias is built in-graph once and later
      # graphs read it as an input.
      cache = block_mask.__dict__.setdefault("_tpu_sdpa_mask_cache", {})
      entry = cache.get(key)
      if _cache_entry_valid(entry, mask_mod, version_tag):
        return entry[3]

    with torch.no_grad():
      if bool_mask is None:
        b_mask, h_mask = block_mask.kv_num_blocks.shape[:2]
        bool_mask = flex_attention.create_mask(
            mask_mod, b_mask, h_mask, q_len, kv_len, device=device
        )
      attn_bias = torch.zeros(
          bool_mask.shape, dtype=dtype, device=device
      ).masked_fill_(~bool_mask, float("-inf"))
    if cache is not None:
      cache[key] = (mask_mod, version_tag, refs, attn_bias)
    return attn_bias

  def _flex_attention_tpu(
      query: torch.Tensor,
      key: torch.Tensor,
      value: torch.Tensor,
      score_mod=None,
      block_mask=None,
      scale=None,
      enable_gqa: bool = False,
      return_lse: bool = False,
      kernel_options=None,
      *,
      return_aux=None,
      out_dtype: torch.dtype | None = None,
  ):
    need_aux = return_lse or (
        return_aux is not None
        and (
            getattr(return_aux, "lse", False)
            or getattr(return_aux, "max_scores", False)
        )
    )
    if (
        query.device.type == "tpu"
        and score_mod is None
        and not need_aux
        and query.dtype in (torch.bfloat16, torch.float32)
        and out_dtype is None
        # Forward sliced BlockMasks to upstream so it raises without probing.
        and getattr(block_mask, "mask_mod", None) is not sliced_mask_mod_error
    ):
      q_len = query.shape[-2]
      kv_len = key.shape[-2]
      if block_mask is not None:
        compiling = torch.compiler.is_compiling()
        if compiling:
          # `assume_constant_result` guards only `block_mask`, and
          # `CLOSURE_MATCH` guards only `__code__`; `id()` installs `ID_MATCH`
          # so swapping `mask_mod` invalidates cached classification and bias.
          _ = id(block_mask.mask_mod)
        # Equal-length packed documents (a block-diagonal mask with identical
        # tiles) attend per document, with the documents folded into the batch.
        num_docs, is_causal, version_tag, refs, bool_mask = (
            _classify_block_mask(
                block_mask,
                q_len,
                kv_len,
                query.shape[0] == 1,
                query.device,
                compiling=compiling,
            )
        )
        doc_q_len = q_len // num_docs
        doc_kv_len = kv_len // num_docs
        if is_causal:
          attn_bias = None
        else:
          attn_bias = _get_sdpa_attn_bias(
              block_mask,
              doc_q_len,
              doc_kv_len,
              query.dtype,
              query.device,
              version_tag,
              refs,
              bool_mask=bool_mask,
          )
        bool_mask = None
      else:
        num_docs = 1
        is_causal = False
        doc_q_len = q_len
        attn_bias = None

      if num_docs > 1:

        def fold(
            tensor: torch.Tensor,
        ) -> torch.Tensor:  # [1,H,T,D] -> [N,H,T/N,D]
          return tensor.reshape(
              tensor.shape[1], num_docs, doc_q_len, -1
          ).transpose(0, 1)

        query, key, value = fold(query), fold(key), fold(value)

      out = F.scaled_dot_product_attention(
          query,
          key,
          value,
          attn_mask=attn_bias,
          dropout_p=0.0,
          is_causal=is_causal,
          scale=scale,
          enable_gqa=enable_gqa,
      )

      if num_docs > 1:
        out = out.transpose(0, 1).reshape(1, -1, q_len, out.shape[-1])

      if return_aux is not None:
        return out, flex_attention.AuxOutput()
      return out

    # Only forward out_dtype when provided so older PyTorch versions whose
    # flex_attention lacks out_dtype keep working when out_dtype is omitted.
    extra_kwargs = {"out_dtype": out_dtype} if out_dtype is not None else {}
    return original_flex_attention(
        query,
        key,
        value,
        score_mod=score_mod,
        block_mask=block_mask,
        scale=scale,
        enable_gqa=enable_gqa,
        return_lse=return_lse,
        kernel_options=kernel_options,
        return_aux=return_aux,
        **extra_kwargs,
    )

  return _flex_attention_tpu
