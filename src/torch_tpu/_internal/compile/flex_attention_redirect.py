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

import weakref

import torch
from torch._higher_order_ops.flex_attention import flex_attention_backward
from torch.nn.attention import flex_attention
import torch.nn.functional as F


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
  size = mask.shape[0]
  # Entry i of the sub-diagonal is mask[i + 1, i]: False where token i + 1
  # can't see token i, i.e. where a new document starts.
  doc_starts = (~mask.diagonal(offset=-1)).nonzero()
  if doc_starts.numel() == 0:
    return None
  doc_len = int(doc_starts[0]) + 1
  if size % doc_len:
    return None
  # Accept only if the first document's mask, repeated along the diagonal,
  # reproduces the whole mask.
  first_doc = mask[:doc_len, :doc_len]
  num_docs = size // doc_len
  tiled = torch.block_diag(*[first_doc] * num_docs)
  return doc_len if torch.equal(tiled, mask) else None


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
  _doc_len_cache = weakref.WeakKeyDictionary()

  @torch.compiler.assume_constant_result
  def _get_doc_len(
      block_mask: flex_attention.BlockMask,
      q_len: int,
      kv_len: int,
      device: torch.device,
  ) -> int | None:
    """Returns the document length if `block_mask` is equal-length documents."""
    cache = _doc_len_cache.setdefault(block_mask, {})
    key = (q_len, kv_len)
    if key in cache:
      return cache[key]

    b_mask, h_mask = block_mask.kv_num_blocks.shape[:2]
    doc_len = None
    if (
        q_len == kv_len
        and b_mask == 1
        and h_mask == 1
        # Sliced BlockMasks carry an error-raising mask_mod stub.
        and block_mask.mask_mod is not getattr(
            flex_attention, "_sliced_mask_mod_error", None
        )
    ):
      with torch.no_grad():
        mask = _materialize_bool_mask(block_mask, q_len, kv_len, device)
      doc_len = equal_square_tile_size(mask[0, 0])
    return cache.setdefault(key, doc_len)

  _causal_mask_cache = weakref.WeakKeyDictionary()

  @torch.compiler.assume_constant_result
  def _is_causal_block_mask(
      block_mask: flex_attention.BlockMask,
      q_len: int,
      kv_len: int,
      device: torch.device,
  ) -> bool:
    """Returns True if `block_mask` is a lower-triangular causal mask."""
    cache = _causal_mask_cache.setdefault(block_mask, {})
    key = (q_len, kv_len)
    if key in cache:
      return cache[key]

    b_mask, h_mask = block_mask.kv_num_blocks.shape[:2]
    is_square = q_len > 0 and q_len == kv_len
    is_broadcastable = b_mask == 1 and h_mask == 1
    if not (is_square and is_broadcastable):
      return cache.setdefault(key, False)

    bool_mask = _materialize_bool_mask(block_mask, q_len, kv_len, device)
    expected = torch.ones(
        (q_len, kv_len), dtype=torch.bool, device=device
    ).tril_()

    is_causal = torch.equal(bool_mask[0, 0], expected)
    return cache.setdefault(key, is_causal)

  def _get_sdpa_attn_bias(
      block_mask: flex_attention.BlockMask,
      q_len: int,
      kv_len: int,
      dtype: torch.dtype,
      device: torch.device,
  ) -> torch.Tensor:
    # Cached on the BlockMask. Under torch.compile Dynamo records the cache
    # write as a side effect, so the bias is built in-graph once and later
    # graphs read it as an input.
    cache = block_mask.__dict__.setdefault("_tpu_sdpa_mask_cache", {})
    key = (q_len, kv_len, dtype, device)
    if key not in cache:
      with torch.no_grad():
        bool_mask = _materialize_bool_mask(block_mask, q_len, kv_len, device)
        attn_bias = torch.zeros(
            bool_mask.shape, dtype=dtype, device=device
        ).masked_fill_(~bool_mask, float("-inf"))
      cache[key] = attn_bias
    return cache[key]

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
        and (
            block_mask is None
            or _has_valid_block_grid(block_mask, query.shape[-2], key.shape[-2])
        )
    ):
      q_len = query.shape[-2]
      kv_len = key.shape[-2]
      # Equal-length packed documents (a block-diagonal mask with identical
      # tiles) attend per document, with the documents folded into the batch.
      num_docs = 1
      if block_mask is not None and query.shape[0] == 1:
        doc_len = _get_doc_len(block_mask, q_len, kv_len, query.device)
        if doc_len:
          num_docs = q_len // doc_len

      doc_q_len = q_len // num_docs
      doc_kv_len = kv_len // num_docs
      is_causal = (
          _is_causal_block_mask(block_mask, doc_q_len, doc_kv_len, query.device)
          if block_mask is not None
          else False
      )
      attn_bias = (
          _get_sdpa_attn_bias(
              block_mask,
              doc_q_len,
              doc_kv_len,
              query.dtype,
              query.device,
          )
          if block_mask is not None and not is_causal
          else None
      )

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
