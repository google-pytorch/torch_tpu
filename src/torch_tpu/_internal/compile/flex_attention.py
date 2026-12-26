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

"""flex_attention forward on TPU."""

from collections.abc import Callable
import math

import torch
from torch.nn.attention import flex_attention as fa
from torch_tpu._internal import execution_mode
from torch_tpu._internal.compile import tpu_torch_compile
from torch_tpu._internal.device import _device_ops_backend


def mod_to_mlir(
    mod: Callable[..., torch.Tensor],
    *,
    q_block: int,
    kv_block: int,
    has_score: bool,
    has_grad: bool = False,
) -> str:
  """Lowers a `score_mod` / `mask_mod` to the StableHLO the kernel splices.

  The function records `mod` once, without running it, on TPU placeholders.
  Each placeholder has the shape of one [q_block, kv_block] tile. The inputs
  are the score (f32, if `has_score`), then b, h, q_idx and kv_idx (int32),
  then a gradient (f32, if `has_grad`, as `score_mod_vjp` takes). The result is
  the module `@main(score?, b, h, q_idx, kv_idx, grad?)`.
  """
  shape = [q_block, kv_block]
  dtypes = (
      ([torch.float32] if has_score else [])
      + [torch.int32] * 4
      + ([torch.float32] if has_grad else [])
  )
  args = [tpu_torch_compile.placeholder(shape, dt, False) for dt in dtypes]
  with execution_mode.set_eager_mode(
      execution_mode.EagerMode._INTERNAL_COMPILE_FX_GRAPH  # pylint: disable=protected-access
  ):
    # Clone so an in-place op in `mod` cannot overwrite a placeholder.
    out = mod(*[a.clone() for a in args])
    name = "score_mod" if has_score else "mask_mod"
    expected = torch.float32 if has_score else torch.bool
    if out.dtype != expected:
      raise TypeError(f"expected {name} to return {expected}, got {out.dtype}")
    if list(out.shape) != shape:
      raise ValueError(
          f"expected {name} to return shape {shape}, got {list(out.shape)}"
      )
    module = tpu_torch_compile.build_mlir(
        result_tensors=[out], argument_tensors=args, use_stablehlo_bounds=False
    )
  return tpu_torch_compile.serialize_mlir_text(module)


def score_mod_vjp(
    score_mod: Callable[..., torch.Tensor],
) -> Callable[..., torch.Tensor]:
  """Returns `(score, b, h, q_idx, kv_idx, grad) -> grad * d score_mod / d score`.

  This is the vector-Jacobian product (VJP) of the score_mod: the gradient of
  the modded scores, multiplied by the derivative of the score_mod. Each modded
  score depends only on its own raw score, so the product is elementwise. The
  function does not compute gradients for tensors that the score_mod captures.
  """

  def vjp(score, b, h, q_idx, kv_idx, grad):
    score = score.detach().requires_grad_(True)
    with torch.enable_grad():
      # Clone so an in-place op in score_mod does not modify the leaf.
      out = score_mod(score.clone(), b, h, q_idx, kv_idx)
    if not out.requires_grad:  # The score_mod ignores the score.
      return torch.zeros_like(grad)
    return torch.autograd.grad(out, score, grad)[0]

  return vjp


def _round_up(n: int, multiple: int) -> int:
  """Returns the smallest multiple of `multiple` that is >= `n`."""
  return (n + multiple - 1) // multiple * multiple


def _flash_tile(
    q_len: int, kv_len: int, head_dim: int, is_f32: bool, backward: bool
) -> tuple[int, int]:
  """Returns the largest (q, kv) tile that fits in VMEM.

  Port of CreateTiling (flash_attention_kernel_builder.cc), without a mask or
  dropout.
  """
  elem = 4 if is_f32 else 2

  def initial_tile(n):  # GetInitialTileSize
    return 128 if n <= 128 else 256 if n <= 256 else _round_up(n, 256)

  def vmem_bytes(qt, kt):  # EstimateTileVmemBytes
    linear = 2 * (qt * head_dim * (3 * elem + 4) + kt * head_dim * 2 * elem)
    total = linear + 2 * qt * 1024 + 2 * 4 * qt * kt
    return 2 * total if backward else total

  def halve(n):
    return max(256, _round_up(n // 2, 256))

  def kv_compute_tile(kt):  # GetKvComputeTileSize
    if kt < 1024:
      return kt
    for kc in (1024, 768, 512, 256):
      if kt % kc == 0:
        return kc
    return 128

  # Same limit as the kernel (flex_attention_aten_kernels.cc).
  limit = _device_ops_backend._get_vmem_capacity_bytes() // 2  # pylint: disable=protected-access
  qt, kt = initial_tile(q_len), initial_tile(kv_len)
  while vmem_bytes(qt, kt) > limit and (qt > 256 or kt > 256):
    if qt > kt and qt > 256:
      qt = halve(qt)
    elif kt > 256:
      kt = halve(kt)
    else:
      qt = halve(qt)
  return qt, kv_compute_tile(kt)


def _fit(tile: int, block: int, length: int) -> int:
  """Returns the largest multiple of `block` <= `tile` dividing `length`.

  Uses the same heuristic as F.sdpa, but can be improved in the future.
  """
  if length % block:
    return block
  tile = max(block, tile // block * block)
  while length % tile:
    tile -= block
  return tile


def _merge_blocks(
    block_mask: fa.BlockMask,
    has_mask_mod: bool,
    tile: tuple[int, int],
) -> tuple[torch.Tensor, tuple[int, int]]:
  """Merges the mask's blocks into `tile` blocks for the kernel to visit.

  Returns the merged int32 [B, H, NQ, NKV] block mask (1: visit) and the tile.
  Without a mask_mod, keeps the mask's block size if a merged block would mix
  listed and unlisted blocks.
  """
  dense = block_mask.to_dense()
  q_block, kv_block = block_mask.BLOCK_SIZE
  rq, rk = tile[0] // q_block, tile[1] // kv_block
  b, h, nq, nkv = dense.shape
  dense = dense.to(torch.int32)
  groups = dense.reshape(b, h, nq // rq, rq, nkv // rk, rk)
  merged = groups.amax(dim=(3, 5))
  if not has_mask_mod and not torch.equal(merged, groups.amin(dim=(3, 5))):
    merged, tile = dense, (q_block, kv_block)
  return merged, tile


def _block_tables(
    merged: torch.Tensor, by_kv: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
  """Returns (num_blocks, indices) of a `_merge_blocks` mask.

  These list the KV blocks each query block visits (kv_num_blocks, kv_indices),
  or with `by_kv` the query blocks of each KV block (q_num_blocks, q_indices).
  """
  if by_kv:
    merged = merged.transpose(-2, -1)
  return merged.sum(-1), merged.argsort(dim=-1, descending=True, stable=True)


def _tile_and_mask_mod(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_mask: fa.BlockMask,
    backward: bool,
    kv_len: int | None,
) -> tuple[tuple[int, int], Callable[..., torch.Tensor] | None]:
  """Returns the kernel tile and the mask_mod to splice (or None).

  Keys from `kv_len` on are padding (None: no padding).
  """
  q_len, padded_kv_len = query.shape[-2], key.shape[-2]
  mask_q_block, mask_kv_block = block_mask.BLOCK_SIZE
  qt, kc = _flash_tile(
      q_len,
      padded_kv_len,
      max(query.shape[-1], value.shape[-1]),
      query.dtype == torch.float32,
      backward,
  )
  tile = (
      _fit(qt, mask_q_block, q_len),
      _fit(kc, mask_kv_block, padded_kv_len),
  )
  # A noop mask_mod masks nothing; skip it.
  mask_mod = block_mask.mask_mod
  if mask_mod is fa.noop_mask:
    mask_mod = None
  if kv_len is not None and kv_len < padded_kv_len:
    user_mask_mod = mask_mod

    def mask_padded_keys(b, h, q_idx, kv_idx):
      keep = kv_idx < kv_len
      if user_mask_mod is None:
        return keep
      return keep & user_mask_mod(b, h, q_idx, kv_idx)

    mask_mod = mask_padded_keys
  return tile, mask_mod


def _flat_tables(
    num_blocks: torch.Tensor, indices: torch.Tensor, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
  return (
      num_blocks.reshape(-1).to(device=device, dtype=torch.int32),
      indices.reshape(-1).to(device=device, dtype=torch.int32),
  )


def kernel_args(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_mask: fa.BlockMask,
    *,
    scale: float | None = None,
    score_mod: Callable[..., torch.Tensor] | None = None,
    kv_len: int | None = None,
) -> tuple[object, ...]:
  """Returns the arguments of `_flex_attention_fwd` after query, key, value.

  Keys from `kv_len` on are padding (None: no padding).
  """
  if scale is None:
    scale = 1.0 / math.sqrt(query.shape[-1])
  tile, mask_mod = _tile_and_mask_mod(
      query, key, value, block_mask, backward=False, kv_len=kv_len
  )
  # Merge by the user's mask_mod, not the padding mask.
  merged, (q_block, kv_block) = _merge_blocks(
      block_mask, block_mask.mask_mod is not fa.noop_mask, tile
  )
  kv_num_blocks, kv_indices = _block_tables(merged)
  mask_batch, mask_heads, _ = kv_num_blocks.shape

  def mlir(mod, has_score):
    if mod is None:
      return ""
    return mod_to_mlir(
        mod, q_block=q_block, kv_block=kv_block, has_score=has_score
    )

  return (
      *_flat_tables(kv_num_blocks, kv_indices, query.device),
      mask_batch,
      mask_heads,
      q_block,
      kv_block,
      float(scale),
      mlir(score_mod, has_score=True),
      mlir(mask_mod, has_score=False),
  )


def _is_dense(
    block_mask: fa.BlockMask,
    score_mod: Callable[..., torch.Tensor] | None,
    kv_len: int,
) -> bool:
  """True if no score is masked or modified, from the block tables alone."""
  if score_mod is not None or block_mask.mask_mod is not fa.noop_mask:
    return False
  num_blocks = block_mask.kv_num_blocks
  if block_mask.full_kv_num_blocks is not None:
    num_blocks = num_blocks + block_mask.full_kv_num_blocks
  # Count a partial last block.
  kv_block = block_mask.BLOCK_SIZE[1]
  return bool(torch.all(num_blocks.eq((kv_len + kv_block - 1) // kv_block)))


def _pad_to_blocks(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_mask: fa.BlockMask,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Pads T and S to multiples of the block sizes.

  The caller masks the padded keys and drops the padded queries.
  """
  q_block, kv_block = block_mask.BLOCK_SIZE
  q_pad = -query.shape[-2] % q_block
  kv_pad = -key.shape[-2] % kv_block
  if q_pad:
    query = torch.nn.functional.pad(query, (0, 0, 0, q_pad))
  if kv_pad:
    key = torch.nn.functional.pad(key, (0, 0, 0, kv_pad))
    value = torch.nn.functional.pad(value, (0, 0, 0, kv_pad))
  return query, key, value


def flex_attention_fwd(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_mask: fa.BlockMask,
    *,
    scale: float | None = None,
    score_mod: Callable[..., torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Attends over the KV blocks listed in `block_mask`, applying the mods.

  Args:
    query: [B, Hq, T, D] bf16 or f32 TPU tensor.
    key: [B, Hkv, S, D], with Hkv dividing Hq.
    value: [B, Hkv, S, Dv].
    block_mask: BlockMask for T and S. Its mask_mod is applied to every listed
      block, as in flex_attention.
    scale: Softmax scale; defaults to 1 / sqrt(D).
    score_mod: `(score, b, h, q_idx, kv_idx) -> score`, as in flex_attention.

  Returns:
    `(out, lse)`: out is [B, Hq, T, Dv] in query's dtype; lse is f32
    [B, Hq, T] in log2 units, matching the flex_attention HOP contract.
  """
  if _is_dense(block_mask, score_mod, key.shape[-2]):
    # Flash attention is faster here; its lse is also in log2 units.
    out, lse = torch.ops.aten._scaled_dot_product_cudnn_attention(
        query, key, value, None, True, scale=scale
    )[:2]
    return out, lse.reshape(query.shape[:3])
  q_len, kv_len = query.shape[-2], key.shape[-2]
  query, key, value = _pad_to_blocks(query, key, value, block_mask)
  out, lse = torch.ops.tpu._flex_attention_fwd(
      query,
      key,
      value,
      *kernel_args(
          query,
          key,
          value,
          block_mask,
          scale=scale,
          score_mod=score_mod,
          kv_len=kv_len,
      ),
  )
  return out[:, :, :q_len], lse.reshape(query.shape[:3])[:, :, :q_len]


def _bwd_kernel_args(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_mask: fa.BlockMask,
    *,
    scale: float | None = None,
    score_mod: Callable[..., torch.Tensor] | None = None,
    kv_len: int | None = None,
) -> tuple[tuple[object, ...], tuple[object, ...]]:
  """Returns the arguments after di of `_flex_attention_bwd_dq` and `_dkv`.

  Both kernels use the same tile and the same MLIR for the mods. dQ walks the
  KV blocks of each query block, which are the tables of the forward. dK / dV
  walk the query blocks of each KV block, which are the transposed tables.

  Keys from `kv_len` on are padding (None: no padding).
  """
  if scale is None:
    scale = 1.0 / math.sqrt(query.shape[-1])
  tile, mask_mod = _tile_and_mask_mod(
      query, key, value, block_mask, backward=True, kv_len=kv_len
  )
  # As in kernel_args.
  merged, (q_block, kv_block) = _merge_blocks(
      block_mask, block_mask.mask_mod is not fa.noop_mask, tile
  )
  mask_mlir = score_mlir = score_vjp_mlir = ""
  if mask_mod is not None:
    mask_mlir = mod_to_mlir(
        mask_mod, q_block=q_block, kv_block=kv_block, has_score=False
    )
  if score_mod is not None:
    score_mlir = mod_to_mlir(
        score_mod, q_block=q_block, kv_block=kv_block, has_score=True
    )
    score_vjp_mlir = mod_to_mlir(
        score_mod_vjp(score_mod),
        q_block=q_block,
        kv_block=kv_block,
        has_score=True,
        has_grad=True,
    )

  def args(num_blocks, indices):
    mask_batch, mask_heads, _ = num_blocks.shape
    return (
        *_flat_tables(num_blocks, indices, query.device),
        mask_batch,
        mask_heads,
        q_block,
        kv_block,
        float(scale),
        score_mlir,
        mask_mlir,
        score_vjp_mlir,
    )

  return args(*_block_tables(merged)), args(*_block_tables(merged, by_kv=True))


def flex_attention_bwd(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    grad_out: torch.Tensor,
    block_mask: fa.BlockMask,
    *,
    scale: float | None = None,
    score_mod: Callable[..., torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Returns (dq, dk, dv) of `flex_attention_fwd` for the gradient `grad_out`.

  Args: query, key, value, block_mask, scale, score_mod: As in
    `flex_attention_fwd`.
    out: The forward's output, [B, Hq, T, Dv].
    lse: The forward's lse, f32 [B, Hq, T] in log2 units.
    grad_out: Gradient of the loss with respect to `out`, like `out`.

  Returns:
    `(dq, dk, dv)`: [B, Hq, T, D], [B, Hkv, S, D] and [B, Hkv, S, Dv] in
    query's dtype.
  """
  q_len, kv_len = query.shape[-2], key.shape[-2]
  rows = (*query.shape[:2], 1, q_len)
  lse = lse.reshape(rows)
  # di = rowsum(dO * O), the softmax backward's per-row term.
  di = (grad_out.float() * out.float()).sum(-1).reshape(rows)
  query, key, value = _pad_to_blocks(query, key, value, block_mask)
  q_pad = query.shape[-2] - q_len
  if q_pad:
    # Padded queries: lse = -inf gives P = 0, and dO = 0 gives dS = 0.
    grad_out = torch.nn.functional.pad(grad_out, (0, 0, 0, q_pad))
    lse = torch.nn.functional.pad(lse, (0, q_pad), value=-math.inf)
    di = torch.nn.functional.pad(di, (0, q_pad))
  inputs = (query, key, value, grad_out, lse, di)
  dq_args, dkv_args = _bwd_kernel_args(
      query,
      key,
      value,
      block_mask,
      scale=scale,
      score_mod=score_mod,
      kv_len=kv_len,
  )
  dq = torch.ops.tpu._flex_attention_bwd_dq(*inputs, *dq_args)
  dk, dv = torch.ops.tpu._flex_attention_bwd_dkv(*inputs, *dkv_args)
  return dq[:, :, :q_len], dk[:, :, :kv_len], dv[:, :, :kv_len]
