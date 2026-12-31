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

from collections.abc import MutableSequence, Sequence
import contextlib
import dis
import functools
import inspect
import operator
import types
from typing import Any, NamedTuple
import weakref

import torch
from torch._higher_order_ops.flex_attention import flex_attention as flex_attention_hop
from torch._higher_order_ops.flex_attention import flex_attention_backward
from torch.nn.attention import flex_attention
import torch.nn.functional as F
from torch_tpu._internal import execution_mode
from torch_tpu._internal.compile import while_loop
from torch_tpu._internal.utils import annotations


def _maybe_lift_fresh_constants(device: torch.device):
  """Lifts inline TPU tensor literals to constants during FX compilation."""
  if device.type != "tpu":
    return contextlib.nullcontext()

  if (
      execution_mode.eager_mode
      != execution_mode.EagerMode._INTERNAL_COMPILE_FX_GRAPH
  ):
    return contextlib.nullcontext()

  return while_loop.LiftFreshConstantMode(device)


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
_MISSING = object()
_DYNAMIC_LOOKUP_BUILTIN_FNS = frozenset((
    globals,
    vars,
    eval,
    exec,
    __import__,
    open,
))
_DYNAMIC_LOOKUP_BUILTINS = frozenset(
    fn.__name__ for fn in _DYNAMIC_LOOKUP_BUILTIN_FNS
)
_ASSUME_CONSTANT_SUPPORTS_OBJECTS = annotations.get_torch_version() >= (2, 12)
_SLICED_MASK_MOD_ERROR = getattr(
    flex_attention, "_sliced_mask_mod_error", object()
)


def _is_causal_2d(mask: torch.Tensor) -> torch.Tensor:
  return (mask == torch.ones_like(mask).tril_()).all()


def _has_valid_block_grid(
    block_mask: flex_attention.BlockMask, q_len: int, kv_len: int
) -> bool:
  """Returns True if `block_mask` matches `(q_len, kv_len)` for redirect."""
  q_block, kv_block = block_mask.BLOCK_SIZE
  if q_block <= 0 or kv_block <= 0:
    return False
  sentinel = getattr(flex_attention, "_LARGE_SPARSE_BLOCK_SIZE", None)
  if block_mask.BLOCK_SIZE != (sentinel, sentinel) and block_mask.shape[
      -2:
  ] != (q_len, kv_len):
    return False
  num_q_blocks = (q_len + q_block - 1) // q_block
  if block_mask.kv_indices.shape[-2] < num_q_blocks:
    return False
  return (
      block_mask.full_kv_indices is None
      or block_mask.full_kv_indices.shape[-2] >= num_q_blocks
  )


def _materialize_bool_mask(
    block_mask: flex_attention.BlockMask,
    q_len: int,
    kv_len: int,
    device: torch.device,
) -> torch.Tensor:
  """Returns the [B, H, q_len, kv_len] bool mask for `block_mask`."""
  q_block, kv_block = block_mask.BLOCK_SIZE
  num_kv_blocks = (kv_len + kv_block - 1) // kv_block
  # Index by block coordinate instead of repeating by BLOCK_SIZE so sentinel
  # block sizes (e.g. _LARGE_SPARSE_BLOCK_SIZE) never allocate huge tensors.
  q_block_idx = torch.arange(q_len, device=device) // q_block
  kv_block_idx = torch.arange(kv_len, device=device) // kv_block

  # Avoid flex_attention._ordered_to_dense: PyTorch <2.13 lacks num_cols
  # (truncating to indices.shape[-1]), and on 2.13+ it omits bounds checks on
  # active indices and wraps in-place int32 indexing in torch.vmap.
  def _expand(num_blocks: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    valid = torch.arange(indices.shape[-1], device=device) < (
        num_blocks.unsqueeze(-1)
    )
    # Route inactive or out-of-range entries into a trailing sentinel column.
    safe_indices = torch.where(
        valid & (indices >= 0) & (indices < num_kv_blocks),
        indices.to(torch.int64),
        num_kv_blocks,
    )
    dense = torch.zeros(
        (*indices.shape[:-1], num_kv_blocks + 1),
        dtype=torch.bool,
        device=device,
    ).scatter(-1, safe_indices, True)
    return dense.index_select(-2, q_block_idx).index_select(-1, kv_block_idx)

  mask = _expand(block_mask.kv_num_blocks, block_mask.kv_indices)
  if block_mask.mask_mod is not flex_attention.noop_mask:
    b_mask, h_mask = block_mask.kv_num_blocks.shape[:2]
    mask = mask & flex_attention.create_mask(
        block_mask.mask_mod, b_mask, h_mask, q_len, kv_len, device=device
    )
  if (
      block_mask.full_kv_num_blocks is not None
      and block_mask.full_kv_indices is not None
  ):
    mask = mask | _expand(
        block_mask.full_kv_num_blocks, block_mask.full_kv_indices
    )
  return mask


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


@functools.lru_cache(maxsize=256)
def _code_names(code: types.CodeType) -> Sequence[str] | None:
  """Returns sorted `co_names` across `code` and nested code objects.

  Returns None if any `IMPORT_NAME` opcode is present so callers fail closed.
  """
  names: set[str] = set()
  stack = [code]
  while stack:
    cur = stack.pop()
    if any(
        instr.opname == "IMPORT_NAME" for instr in dis.get_instructions(cur)
    ):
      return None
    names.update(cur.co_names)
    stack.extend(
        const for const in cur.co_consts if isinstance(const, types.CodeType)
    )
  return tuple(sorted(names))


def _tensor_version_tag(
    tensor: torch.Tensor, *, compiling: bool
) -> _VersionTag | None:
  """Returns a version tag for a plain tensor, or None if unsafe."""
  if compiling or tensor.__dict__:
    return None
  try:
    return (
        "tensor",
        id(tensor),
        tensor._version,
        tensor.data_ptr(),
        tuple(tensor.shape),
        tensor.stride(),
        tensor.storage_offset(),
        str(tensor.dtype),
        str(tensor.device),
    )
  except RuntimeError:
    return None


def _push_function_version(
    fn: types.FunctionType,
    *,
    compiling: bool,
    tag: MutableSequence[Any],
    stack: MutableSequence[Any],
) -> bool:
  """Appends `fn` metadata to `tag` and children to `stack`; False if unsafe."""
  if fn.__dict__:
    return False
  if compiling and (fn.__closure__ or fn.__defaults__ or fn.__kwdefaults__):
    return False
  tag.append(("fn", id(fn), fn.__code__))
  try:
    closure_vals = tuple(cell.cell_contents for cell in fn.__closure__ or ())
  except ValueError:
    return False
  tag.append(("closure", len(closure_vals)))
  stack.extend(closure_vals)
  defaults = fn.__defaults__ or ()
  tag.append(("defaults", len(defaults)))
  stack.extend(defaults)
  kwdefaults = fn.__kwdefaults__ or {}
  tag.append(("kwdefaults", len(kwdefaults)))
  for key, value in kwdefaults.items():
    stack.append(value)
    stack.append(key)
  code_names = _code_names(fn.__code__)
  if code_names is None:
    return False
  for name in code_names:
    value = fn.__globals__.get(name, _MISSING)
    if value is _MISSING:
      if name in _DYNAMIC_LOOKUP_BUILTINS:
        return False
      tag.append(("missing", name))
    else:
      if compiling and value is not torch:
        return False
      stack.append(value)
  return True


def _is_safe_builtin(obj: Any) -> bool:
  """Returns True if builtin `obj` is safe to treat as a constant."""
  if obj in _DYNAMIC_LOOKUP_BUILTIN_FNS:
    return False
  bound_self = getattr(obj, "__self__", None)
  # `BuiltinMethodType` aliases `BuiltinFunctionType`, so reject bound C
  # methods on mutable receivers such as tensors or containers.
  return bound_self is None or isinstance(bound_self, types.ModuleType)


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
      tag.append(("leaf", id(obj_type), obj))
      continue
    obj_id = id(obj)
    if obj_id in seen:
      tag.append(("seen", obj_id))
      continue
    seen.add(obj_id)
    if obj_type is torch.Tensor:
      tensor_tag = _tensor_version_tag(obj, compiling=compiling)
      if tensor_tag is None:
        return None
      tag.append(tensor_tag)
      tensors.append(obj)
    elif inspect.isfunction(obj):
      if not _push_function_version(
          obj, compiling=compiling, tag=tag, stack=stack
      ):
        return None
    elif obj_type in (tuple, frozenset):
      tag.append(("seq", id(obj_type), len(obj)))
      stack.extend(obj)
    elif obj is torch:
      # PyTorch's `noop_mask`/`and_masks`/`or_masks` reference `torch.bool`;
      # other modules may hold mutable tensors or helpers, so fail closed.
      tag.append(("const", obj_id))
    elif inspect.isbuiltin(obj) and _is_safe_builtin(obj):
      tag.append(("const", obj_id))
    else:
      return None
  try:
    return tuple(tag), tuple(weakref.ref(tensor) for tensor in tensors)
  except TypeError:
    return None


def _block_mask_version(
    block_mask: flex_attention.BlockMask, *, compiling: bool
) -> tuple[_VersionTag, _TensorRefs] | None:
  """Returns `(version_tag, tensor_refs)` for `block_mask`, or None if unsafe.

  Includes `block_mask.mask_mod` plus `BLOCK_SIZE` and the four block-table
  tensors so eager and compiled calls share compatible version tags and
  in-place mutations or reassignments invalidate cached entries. Returns empty
  `tensor_refs` when `compiling=True` so Dynamo does not trace weakrefs.
  """
  mask_mod_info = _mask_mod_version(block_mask.mask_mod, compiling=compiling)
  if mask_mod_info is None:
    return None
  tables_info = _mask_mod_version(
      (
          block_mask.BLOCK_SIZE,
          block_mask.kv_num_blocks,
          block_mask.kv_indices,
          block_mask.full_kv_num_blocks,
          block_mask.full_kv_indices,
      ),
      compiling=False,
  )
  if tables_info is None:
    return None
  version_tag = mask_mod_info[0] + tables_info[0]
  refs: _TensorRefs = () if compiling else mask_mod_info[1] + tables_info[1]
  return version_tag, refs


class _BlockMaskMetadata(NamedTuple):
  mask_mod_code: types.CodeType
  block_size: tuple[int, int]


@torch.compiler.assume_constant_result
def _real_block_mask_tensor(
    block_mask: flex_attention.BlockMask, attr: str
) -> torch.Tensor | None:
  """Returns the pre-mutation tensor attribute on `block_mask`, or None.

  Returning a single `torch.Tensor` directly (not inside a tuple) lets Dynamo
  install a `CleanupHook` instead of pinning the tensor in module globals.
  """
  value = getattr(block_mask, attr, None)
  return value if isinstance(value, torch.Tensor) else None


class _CacheEntry(NamedTuple):
  mask_mod: Any
  version_tag: _VersionTag
  refs: _TensorRefs
  value: Any


def _cache_entry_valid(
    entry: _CacheEntry | None, mask_mod: Any, version_tag: _VersionTag
) -> bool:
  """Returns True if `entry` matches `mask_mod` and live tensor versions.

  An `entry` of None represents a cache miss and returns False. Skips weakref
  liveness checks under `torch.compile` where entries may have been populated
  by an earlier eager call.
  """
  return (
      entry is not None
      and entry.mask_mod is mask_mod
      and entry.version_tag == version_tag
      and (
          torch.compiler.is_compiling()
          or not entry.refs
          or all(ref() is not None for ref in entry.refs)
      )
  )


@torch.compiler.assume_constant_result
def _classify_compiled_block_mask(
    block_mask: flex_attention.BlockMask,
    q_len: int,
    kv_len: int,
    check_doc_len: bool,
    device_type: str,
    device_index: int | None,
) -> tuple[int, bool, _VersionTag | None, _BlockMaskMetadata | None]:
  """Returns `(num_docs, is_causal, version_tag, metadata)` for compile.

  `version_tag` and `metadata` are None when `_block_mask_version` fails closed
  (or the pre-mutation `block_mask` is an uninitialized shell, sliced mask,
  mismatched grid/device, or non-function `mask_mod`) and caching must be
  bypassed. If `device_index` is None, constructs `torch.device(device_type)`
  without an explicit index. Only called under Dynamo on PyTorch >= 2.12 where
  `assume_constant_result` accepts `UserDefinedObjectVariable` (`BlockMask`).
  """
  if not (
      hasattr(block_mask, "mask_mod")
      and hasattr(block_mask, "kv_num_blocks")
      and hasattr(block_mask, "kv_indices")
      and hasattr(block_mask, "BLOCK_SIZE")
  ):
    return 1, False, None, None
  mask_mod = block_mask.mask_mod
  if (
      not isinstance(mask_mod, types.FunctionType)
      or mask_mod is _SLICED_MASK_MOD_ERROR
      or not _has_valid_block_grid(block_mask, q_len, kv_len)
  ):
    return 1, False, None, None
  device = (
      torch.device(device_type)
      if device_index is None
      else torch.device(device_type, device_index)
  )
  tables = (
      block_mask.kv_num_blocks,
      block_mask.kv_indices,
      block_mask.full_kv_num_blocks,
      block_mask.full_kv_indices,
  )
  if any(table is not None and table.device != device for table in tables):
    return 1, False, None, None
  version_info = _block_mask_version(block_mask, compiling=True)
  if version_info is None:
    return 1, False, None, None
  version_tag = version_info[0]
  metadata = _BlockMaskMetadata(mask_mod.__code__, block_mask.BLOCK_SIZE)
  b_mask, h_mask = block_mask.kv_num_blocks.shape[:2]
  if not (q_len > 0 and q_len == kv_len and b_mask == 1 and h_mask == 1):
    return 1, False, version_tag, metadata
  with torch.no_grad():
    bool_mask = _materialize_bool_mask(block_mask, q_len, kv_len, device)
    num_docs, is_causal = _classify_mask_2d(bool_mask[0, 0], check_doc_len)
  return num_docs, is_causal, version_tag, metadata


def _classify_for_compile(
    block_mask: flex_attention.BlockMask,
    query: torch.Tensor,
    q_len: int,
    kv_len: int,
) -> tuple[int, bool, _VersionTag | None]:
  """Returns `(num_docs, is_causal, version_tag)` under `torch.compile`.

  `version_tag` is None (and `(num_docs, is_causal)` falls back to `(1, False)`)
  when PyTorch < 2.12, not Dynamo-compiling, `mask_mod` has unsafe state, or
  traced `block_mask` attributes differ from the eagerly classified ones.
  """
  mask_mod = block_mask.mask_mod
  # Check `co_freevars` instead of `__closure__` because reading
  # `UserFunctionVariable.__closure__` in Dynamo corrupts cell tracking
  # (`Expected CellVariable, got UserDefinedObjectVariable`).
  if not (
      _ASSUME_CONSTANT_SUPPORTS_OBJECTS
      and torch.compiler.is_dynamo_compiling()
      and isinstance(mask_mod, types.FunctionType)
      and not (
          mask_mod.__code__.co_freevars
          or mask_mod.__defaults__
          or mask_mod.__kwdefaults__
          or mask_mod.__dict__
      )
  ):
    return 1, False, None
  traced_block_size = block_mask.BLOCK_SIZE
  traced_tables = (
      ("kv_num_blocks", block_mask.kv_num_blocks),
      ("kv_indices", block_mask.kv_indices),
      ("full_kv_num_blocks", block_mask.full_kv_num_blocks),
      ("full_kv_indices", block_mask.full_kv_indices),
  )
  q_len = operator.index(q_len)
  kv_len = operator.index(kv_len)
  # Materialize concrete bool via branching (not `bool(...)`) so a dynamic
  # `SymBool` shape does not fail `as_python_constant()`.
  check_doc_len = True if query.shape[0] == 1 else False
  num_docs, is_causal, version_tag, classified_meta = (
      _classify_compiled_block_mask(
          block_mask,
          q_len,
          kv_len,
          check_doc_len,
          query.device.type,
          query.device.index,
      )
  )
  if version_tag is None or classified_meta is None:
    return 1, False, None
  # Realize traced attributes and install `ID_MATCH` guards before calling
  # `_real_block_mask_tensor` so their `AttrSource` is preserved (calling
  # `id(...)` without comparing its result is safe even on sourceless in-graph
  # objects). Then compare each single-tensor attribute with `is` so in-graph
  # replacements fail closed without hitting `FakeIdVariable` graph breaks or
  # leaking tensors in module globals.
  if (
      traced_block_size != classified_meta.block_size
      or mask_mod.__code__ is not classified_meta.mask_mod_code
  ):
    return 1, False, None
  _ = (id(mask_mod), *(id(tensor) for _, tensor in traced_tables))
  for attr, traced_tensor in traced_tables:
    if traced_tensor is not _real_block_mask_tensor(block_mask, attr):
      return 1, False, None
  return num_docs, is_causal, version_tag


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
  """Returns additive SDPA bias, bypassing cache when `version_tag` is None.

  When `bool_mask` is None, materializes the mask via `_materialize_bool_mask`
  instead of reusing a precomputed mask.
  """
  mask_mod = block_mask.mask_mod
  cache = None
  key = None
  if version_tag is not None:
    key = (q_len, kv_len, dtype, device)
    # Cached on the BlockMask. Under torch.compile Dynamo records the cache
    # write as a side effect, so the bias is built in-graph once and later
    # graphs read it as an input.
    cache = block_mask.__dict__.setdefault("_tpu_sdpa_mask_cache", {})
    entry = cache.get(key)
    if _cache_entry_valid(entry, mask_mod, version_tag):
      return entry.value

  with torch.no_grad():
    if bool_mask is None:
      bool_mask = _materialize_bool_mask(block_mask, q_len, kv_len, device)
    attn_bias = torch.zeros(
        bool_mask.shape, dtype=dtype, device=device
    ).masked_fill_(~bool_mask, float("-inf"))
  if cache is not None and key is not None and version_tag is not None:
    cache[key] = _CacheEntry(mask_mod, version_tag, refs, attn_bias)
  return attn_bias


def patch() -> None:
  """Patches PyTorch flex_attention to support TPU tensors."""
  original_validate = flex_attention._validate_device

  def _validate_device(query, key, value):
    if query.device.type != "tpu":
      original_validate(query, key, value)

  flex_attention._validate_device = _validate_device

  dispatch_key = torch._C.DispatchKey.CompositeExplicitAutograd
  original_fwd = flex_attention_hop.py_kernels.pop(dispatch_key)

  @flex_attention_hop.py_impl(dispatch_key)
  def _sdpa_dense_forward(query, key, value, *args, **kwargs):
    with _maybe_lift_fresh_constants(query.device):
      return original_fwd(query, key, value, *args, **kwargs)

  original_bwd = flex_attention_backward.py_kernels.pop(dispatch_key)

  @flex_attention_backward.py_impl(dispatch_key)
  def _sdpa_dense_backward(query, key, value, *args, **kwargs):
    with query.device, _maybe_lift_fresh_constants(query.device):
      return original_bwd(query, key, value, *args, **kwargs)

  flex_attention.flex_attention = _wrap_flex_attention(
      flex_attention.flex_attention
  )


def _wrap_flex_attention(original_flex_attention):
  """Wraps `original_flex_attention` with the TPU SDPA redirect."""
  mask_info_cache = weakref.WeakKeyDictionary()

  def _classify_block_mask(
      block_mask: flex_attention.BlockMask,
      q_len: int,
      kv_len: int,
      check_doc_len: bool,
      device: torch.device,
  ) -> tuple[int, bool, _VersionTag | None, _TensorRefs, torch.Tensor | None]:
    """Returns `(num_docs, is_causal, version_tag, refs, doc_bool_mask)`.

    `version_tag` is None when `_block_mask_version` fails closed and caching
    must be bypassed. Materializes at most one `[1, 1, q_len, kv_len]` bool
    mask. On eager non-causal misses for square broadcastable masks, returns the
    per-document bool slice so `_get_sdpa_attn_bias` reuses it instead of
    materializing the mask again; otherwise `doc_bool_mask` is None.
    """
    mask_mod = block_mask.mask_mod
    version_info = _block_mask_version(block_mask, compiling=False)
    if version_info is None:
      version_tag, refs = None, ()
    else:
      version_tag, refs = version_info

    b_mask, h_mask = block_mask.kv_num_blocks.shape[:2]
    if not (q_len > 0 and q_len == kv_len and b_mask == 1 and h_mask == 1):
      return 1, False, version_tag, refs, None

    cache = None
    key = (q_len, kv_len, check_doc_len)
    if version_tag is not None:
      cache = mask_info_cache.setdefault(block_mask, {})
      entry = cache.get(key)
      if _cache_entry_valid(entry, mask_mod, version_tag):
        num_docs, is_causal = entry.value
        return num_docs, is_causal, version_tag, refs, None

    with torch.no_grad():
      bool_mask = _materialize_bool_mask(block_mask, q_len, kv_len, device)
      num_docs, is_causal = _classify_mask_2d(bool_mask[0, 0], check_doc_len)
    if cache is not None and version_tag is not None:
      cache[key] = _CacheEntry(
          mask_mod, version_tag, refs, (num_docs, is_causal)
      )

    if is_causal:
      return num_docs, True, version_tag, refs, None
    doc_len = q_len // num_docs
    return (
        num_docs,
        False,
        version_tag,
        refs,
        bool_mask[:, :, :doc_len, :doc_len],
    )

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
        # Forward sliced BlockMasks and mismatched grids to upstream without
        # probing.
        and (
            block_mask is None
            or (
                block_mask.mask_mod is not _SLICED_MASK_MOD_ERROR
                and _has_valid_block_grid(
                    block_mask, query.shape[-2], key.shape[-2]
                )
            )
        )
    ):
      q_len = query.shape[-2]
      kv_len = key.shape[-2]
      if block_mask is not None:
        if torch.compiler.is_compiling():
          num_docs, is_causal, version_tag = _classify_for_compile(
              block_mask, query, q_len, kv_len
          )
          refs: _TensorRefs = ()
          bool_mask = None
        else:
          # Equal-length packed documents (a block-diagonal mask with identical
          # tiles) attend per document, with the documents folded into the
          # batch.
          num_docs, is_causal, version_tag, refs, bool_mask = (
              _classify_block_mask(
                  block_mask,
                  q_len,
                  kv_len,
                  query.shape[0] == 1,
                  query.device,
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
