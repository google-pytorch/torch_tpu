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

"""Numerical tests for the flex_attention forward kernel on TPU.

The oracle is PyTorch's dense reference for the flex_attention HOP
(`math_attention`) on CPU; like the kernel it returns `lse` in log2 units.
"""

# pylint: disable=protected-access

from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch._higher_order_ops.flex_attention import math_attention
from torch.nn.attention import flex_attention as fa
from torch_tpu._internal.compile import flex_attention
from torch_tpu._internal.utils import test_utils
from tests import seed_test_utils

_BLOCK = 512
# VMEM bytes of the forward's 512x512 tile for bf16 and head_dim 128.
_TILE_512_BYTES = 4980736
_TOLERANCES = {
    torch.float32: dict(atol=2e-4, rtol=2e-4),
    torch.bfloat16: dict(atol=2e-2, rtol=2e-2),
}
_LSE_TOLERANCES = {
    torch.float32: dict(atol=1e-4, rtol=1e-4),
    torch.bfloat16: dict(atol=1e-2, rtol=1e-2),
}


def _identity(score, b, h, q_idx, kv_idx):
  del b, h, q_idx, kv_idx
  return score


# Block-aligned masks: no partially visible block.
def _block_causal(b, h, q_idx, kv_idx):
  del b, h
  return q_idx // _BLOCK >= kv_idx // _BLOCK


def _block_causal_empty_first_row(b, h, q_idx, kv_idx):
  return (q_idx >= _BLOCK) & _block_causal(b, h, q_idx, kv_idx)


# Element-level masks: partially visible blocks.
def _causal(b, h, q_idx, kv_idx):
  del b, h
  return q_idx >= kv_idx


def _no_keys(b, h, q_idx, kv_idx):
  del b, h, q_idx
  return kv_idx < 0


def _causal_without_row_0(b, h, q_idx, kv_idx):
  del b, h
  return (q_idx >= kv_idx) & (q_idx > 0)


def _sliding_window(b, h, q_idx, kv_idx):
  del b, h
  return (q_idx >= kv_idx) & (q_idx - kv_idx < 700)


def _documents(b, h, q_idx, kv_idx):
  del b, h
  return (q_idx // 768 == kv_idx // 768) & (q_idx >= kv_idx)


def _window_per_batch(b, h, q_idx, kv_idx):
  del h
  return (q_idx >= kv_idx) & (q_idx - kv_idx < 640 + 384 * b)


def _first_block_or_batch_1(b, h, q_idx, kv_idx):
  # Batch 0 sees only the first KV block; batch 1 sees every block.
  del h, q_idx
  return (b == 1) | (kv_idx < _BLOCK)


def _prefix_lm(b, h, q_idx, kv_idx):
  # The first 640 tokens attend bidirectionally; the rest causally.
  del b, h
  return (kv_idx < 640) | (q_idx >= kv_idx)


def _causal_offset(b, h, q_idx, kv_idx):
  # Queries are the last T of S keys (prefill after a cache of S - T).
  del b, h
  return q_idx + 1024 >= kv_idx


def _alibi(score, b, h, q_idx, kv_idx):
  del b
  return score - 0.1 * (h + 1) * (q_idx - kv_idx).abs()


def _rel_pos(score, b, h, q_idx, kv_idx):
  del b, h
  return score + (q_idx - kv_idx).to(torch.float32) * 0.01


def _softcap(score, b, h, q_idx, kv_idx):
  del b, h, q_idx, kv_idx
  return 2 * torch.tanh(score / 2)


def _ignores_score(score, b, h, q_idx, kv_idx):
  del score, b, h
  return (q_idx - kv_idx).to(torch.float32) * 0.01


def _scaled_by_index(score, b, h, q_idx, kv_idx):
  # Its derivative uses b, h, q_idx and kv_idx.
  return score * (1 + 0.1 * h + 0.2 * b + 0.0001 * (q_idx - kv_idx))


def _clone(score, b, h, q_idx, kv_idx):
  del b, h, q_idx, kv_idx
  return score.clone()


def _infinite_slope_where_not_causal(score, b, h, q_idx, kv_idx):
  # Equal to score where _causal keeps the score.
  del b, h
  return score * torch.where(q_idx >= kv_idx, 1.0, torch.inf)


# (q_len, kv_len, mask_mod, score_mod, tables_only). tables_only uses a noop
# mask_mod.
_UNALIGNED_LENGTHS = (
    (1000, 1000, _causal, None, False),
    (64, 64, _causal, _softcap, False),
    (1, 2048, _prefix_lm, None, False),
    (2000, 3000, fa.noop_mask, _rel_pos, False),
    (1000, 1024, fa.noop_mask, _alibi, False),
    (4000, 4000, _block_causal, None, True),
    (64, 64, _no_keys, None, True),
)


def _block_mask(mask_mod, batch, seq, kv_seq=None):
  return fa.create_block_mask(
      mask_mod, batch, 1, seq, kv_seq or seq, device="cpu", BLOCK_SIZE=_BLOCK
  )


def _reference(q, k, v, block_mask, scale, score_mod):
  q, k, v = (t.detach().cpu().float() for t in (q, k, v))
  out, lse, _ = math_attention(
      q, k, v, score_mod, block_mask.as_tuple(), scale, {}
  )
  return out, lse


def _reference_grads(q, k, v, grad_out, block_mask, scale, score_mod):
  """dQ, dK and dV on CPU in f32: autograd through PyTorch's math_attention."""
  q, k, v, grad_out = (t.detach().cpu().float() for t in (q, k, v, grad_out))
  for t in (q, k, v):
    t.requires_grad_(True)
  out, _, _ = math_attention(
      q, k, v, score_mod, block_mask.as_tuple(), scale, {}
  )
  out.backward(grad_out)
  # q.grad and k.grad are None if the score_mod ignores the score.
  return [torch.zeros_like(t) if t.grad is None else t.grad for t in (q, k, v)]


class FlexAttentionKilnTest(seed_test_utils.RepeatableTest):

  def _inputs(self, batch, q_heads, kv_heads, seq, dim, dtype):
    torch.manual_seed(0)
    device = torch.device("tpu")
    q = torch.randn(batch, q_heads, seq, dim, dtype=dtype, device=device)
    k = torch.randn(batch, kv_heads, seq, dim, dtype=dtype, device=device)
    v = torch.randn(batch, kv_heads, seq, dim, dtype=dtype, device=device)
    return q, k, v

  def _check(
      self,
      q,
      k,
      v,
      mask_mod,
      *,
      score_mod=None,
      mask_batch=1,
      rows=slice(None),
      block_mask=None,
      kiln=False,
  ):
    """Runs the kernel and compares (out, lse) with the CPU reference.

    The reference uses `mask_mod`, the kernel `block_mask` if set. `kiln` skips
    flash attention.
    """
    scale = q.shape[-1] ** -0.5
    reference_mask = _block_mask(mask_mod, mask_batch, q.shape[-2], k.shape[-2])
    if block_mask is None:
      block_mask = reference_mask
    if kiln:
      out, lse = torch.ops.tpu._flex_attention_fwd(
          q,
          k,
          v,
          *flex_attention.kernel_args(
              q, k, v, block_mask, scale=scale, score_mod=score_mod
          ),
      )
      lse = lse.reshape(q.shape[:3])
    else:
      out, lse = flex_attention.flex_attention_fwd(
          q,
          k,
          v,
          block_mask,
          scale=scale,
          score_mod=score_mod,
      )
    self.assertEqual(out.dtype, q.dtype)
    self.assertEqual(lse.dtype, torch.float32)
    ref_out, ref_lse = _reference(
        q, k, v, reference_mask, scale, score_mod or _identity
    )
    out, lse = out.cpu().float(), lse.cpu()
    test_utils.assert_close(
        out[:, :, rows], ref_out[:, :, rows], **_TOLERANCES[q.dtype]
    )
    test_utils.assert_close(
        lse[:, :, rows], ref_lse[:, :, rows], **_LSE_TOLERANCES[q.dtype]
    )
    return out, lse

  @parameterized.product(
      dtype=[torch.float32, torch.bfloat16],
      mask_mod=[fa.noop_mask, _block_causal],
  )
  def test_matches_reference(self, dtype, mask_mod):
    q, k, v = self._inputs(1, 2, 2, 2048, 128, dtype)
    self._check(q, k, v, mask_mod, kiln=True)

  def test_single_tile(self):
    # The first and last KV step of a row are the same grid step.
    q, k, v = self._inputs(1, 2, 2, _BLOCK, 128, torch.float32)
    self._check(q, k, v, fa.noop_mask, kiln=True)

  def test_batched_gqa(self):
    # The block mask is shared across the batch (mask_batch=1).
    q, k, v = self._inputs(2, 8, 2, 1024, 128, torch.float32)
    self._check(q, k, v, _block_causal)

  def test_fully_masked_rows_give_zero_and_neg_inf_lse(self):
    q, k, v = self._inputs(1, 1, 1, 1024, 128, torch.float32)
    # Query block 0 lists no KV block; the other rows must be unaffected.
    out, lse = self._check(
        q, k, v, _block_causal_empty_first_row, rows=slice(_BLOCK, None)
    )
    self.assertTrue((out[:, :, :_BLOCK] == 0).all())
    self.assertTrue((lse[:, :, :_BLOCK] == -torch.inf).all())

  @parameterized.parameters(_sliding_window, _documents, _prefix_lm)
  def test_mask_mod(self, mask_mod):
    q, k, v = self._inputs(1, 2, 2, 2048, 128, torch.float32)
    self._check(q, k, v, mask_mod)

  def test_mask_mod_uses_batch_with_gqa(self):
    q, k, v = self._inputs(2, 4, 2, 2048, 128, torch.float32)
    self._check(q, k, v, _window_per_batch, mask_batch=2)

  def test_mask_mod_applies_to_a_single_block_list(self):
    # Full and partial blocks in one list (separate_full_blocks=False).
    seq = 2048
    dense = _block_mask(_causal, 1, seq).to_dense()
    block_mask = fa.BlockMask.from_kv_blocks(
        dense.sum(-1).to(torch.int32),
        dense.argsort(dim=-1, descending=True, stable=True).to(torch.int32),
        BLOCK_SIZE=_BLOCK,
        mask_mod=_causal,
        seq_lengths=(seq, seq),
    )
    self.assertIsNone(block_mask.full_kv_num_blocks)
    q, k, v = self._inputs(1, 2, 2, seq, 128, torch.float32)
    self._check(q, k, v, _causal, block_mask=block_mask)

  @parameterized.parameters(torch.float32, torch.bfloat16)
  def test_score_mod(self, dtype):
    q, k, v = self._inputs(1, 2, 2, 1024, 128, dtype)
    self._check(q, k, v, _causal, score_mod=_alibi)

  @parameterized.parameters(torch.float32, torch.bfloat16)
  def test_softcap_score_mod(self, dtype):
    # TorchTPU builds tanh from expm1 and sign. SpliceStablehlo rewrites both
    # for Mosaic.
    q, k, v = self._inputs(1, 2, 2, 1024, 128, dtype)
    self._check(q, k, v, _causal, score_mod=_softcap)

  def test_merges_mask_blocks_into_the_tile_with_a_mask_mod(self):
    block_mask = _block_mask(_causal, 1, 4 * _BLOCK)
    merged, tile = flex_attention._merge_blocks(
        block_mask, True, (2 * _BLOCK, 2 * _BLOCK)
    )
    num_blocks, indices = flex_attention._block_tables(merged)
    self.assertEqual(tile, (2 * _BLOCK, 2 * _BLOCK))
    self.assertEqual(num_blocks.tolist(), [[[1, 2]]])
    self.assertEqual(indices.tolist(), [[[[0, 1], [0, 1]]]])

  def test_merges_uniform_mask_blocks_without_a_mask_mod(self):
    block_mask = _block_mask(fa.noop_mask, 1, 4 * _BLOCK)
    merged, tile = flex_attention._merge_blocks(
        block_mask, False, (2 * _BLOCK, 2 * _BLOCK)
    )
    num_blocks, _ = flex_attention._block_tables(merged)
    self.assertEqual(tile, (2 * _BLOCK, 2 * _BLOCK))
    self.assertEqual(num_blocks.tolist(), [[[2, 2]]])

  def test_keeps_mixed_mask_blocks_without_a_mask_mod(self):
    block_mask = _block_mask(_block_causal, 1, 4 * _BLOCK)
    merged, tile = flex_attention._merge_blocks(
        block_mask, False, (2 * _BLOCK, 2 * _BLOCK)
    )
    num_blocks, _ = flex_attention._block_tables(merged)
    self.assertEqual(tile, (_BLOCK, _BLOCK))
    self.assertEqual(num_blocks.tolist(), [[[1, 2, 3, 4]]])

  def test_tables_by_kv_list_the_query_blocks_of_each_kv_block(self):
    block_mask = _block_mask(_causal, 1, 4 * _BLOCK)
    merged, tile = flex_attention._merge_blocks(
        block_mask, True, (2 * _BLOCK, 2 * _BLOCK)
    )
    num_blocks, indices = flex_attention._block_tables(merged, by_kv=True)
    self.assertEqual(tile, (2 * _BLOCK, 2 * _BLOCK))
    # KV tile 0 is seen by both query tiles, KV tile 1 by query tile 1 only.
    self.assertEqual(num_blocks.tolist(), [[[2, 1]]])
    self.assertEqual(indices.tolist(), [[[[0, 1], [1, 0]]]])

  @parameterized.parameters(
      # (backward, VMEM limit, expected tile); the limit is half the capacity.
      (False, _TILE_512_BYTES, (512, 512)),
      (False, _TILE_512_BYTES - 1, (512, 256)),
      # The backward needs twice the forward's VMEM.
      (True, 2 * _TILE_512_BYTES, (512, 512)),
      (True, 2 * _TILE_512_BYTES - 1, (512, 256)),
      (True, _TILE_512_BYTES, (256, 256)),
  )
  def test_kernel_tile_fits_vmem(self, backward, limit, tile):
    q = torch.zeros(1, 1, 512, 128, dtype=torch.bfloat16)
    block_mask = fa.create_block_mask(
        fa.noop_mask, 1, 1, 512, 512, device="cpu", BLOCK_SIZE=128
    )
    args_fn = (
        flex_attention._bwd_kernel_args  # (dq args, dkv args)
        if backward
        else lambda *a: (flex_attention.kernel_args(*a),)
    )
    with mock.patch.object(
        flex_attention._device_ops_backend,
        "_get_vmem_capacity_bytes",
        return_value=2 * limit,
    ):
      all_args = args_fn(q, q, q, block_mask)
    for args in all_args:
      self.assertEqual(tuple(args[4:6]), tile)
      self.assertAlmostEqual(args[6], 128**-0.5)  # The default scale.

  def _check_grads(
      self,
      q,
      k,
      v,
      mask_mod,
      *,
      mask_batch=1,
      score_mod=None,
      reference_score_mod=None,
      block_mask=None,
  ):
    """Compares dq, dk and dv of the kernels with a CPU reference.

    The reference uses `reference_score_mod` if it is set, else `score_mod`.
    It masks with `mask_mod`, the kernels with `block_mask` if set.
    """
    scale = q.shape[-1] ** -0.5
    reference_mask = _block_mask(mask_mod, mask_batch, q.shape[-2], k.shape[-2])
    if block_mask is None:
      block_mask = reference_mask
    out, lse = flex_attention.flex_attention_fwd(
        q, k, v, block_mask, scale=scale, score_mod=score_mod
    )
    grad_out = torch.randn_like(out)
    # PyTorch runs backward functions under no_grad, so the test does too.
    with torch.no_grad():
      grads = flex_attention.flex_attention_bwd(
          q,
          k,
          v,
          out,
          lse,
          grad_out,
          block_mask,
          scale=scale,
          score_mod=score_mod,
      )
    refs = _reference_grads(
        q,
        k,
        v,
        grad_out,
        reference_mask,
        scale,
        reference_score_mod or score_mod or _identity,
    )
    # Measured worst abs error: f32 dQ 2.5e-4, dK 1.7e-4, dV 1.5e-4; bf16
    # 1.8e-2.
    # TODO(b/576669251): Tighten f32 once the forward lse is refined.
    f32_tols = {"dq": 5e-4, "dk": 2e-4, "dv": 2e-4}
    for name, grad, ref in zip(("dq", "dk", "dv"), grads, refs, strict=True):
      with self.subTest(name):
        self.assertEqual(grad.dtype, q.dtype)
        tol = f32_tols[name] if q.dtype == torch.float32 else 2e-2
        test_utils.assert_close(grad.cpu().float(), ref, atol=tol, rtol=tol)
    return grads

  @parameterized.product(
      dtype=[torch.float32, torch.bfloat16],
      mask_mod=[fa.noop_mask, _causal],
  )
  def test_grads_match_reference(self, dtype, mask_mod):
    # Causal: each query tile lists only the KV tiles up to the diagonal.
    q, k, v = self._inputs(1, 2, 2, 2048, 128, dtype)
    self._check_grads(q, k, v, mask_mod)

  @parameterized.parameters(_sliding_window, _documents, _prefix_lm)
  def test_grads_mask_mod(self, mask_mod):
    # The mask_mod is spliced into both backward kernels. At 4096 (2048x1024
    # f32 tiles), query tile 1 skips KV tile 0 (sliding window, documents).
    q, k, v = self._inputs(1, 2, 2, 4096, 128, torch.float32)
    self._check_grads(q, k, v, mask_mod)

  def test_grads_batched_gqa(self):
    # dK / dV sum over the query heads of each KV head, dQ reads its query
    # head's KV head, and each batch uses its own block tables.
    q, k, v = self._inputs(2, 4, 2, 4096, 128, torch.float32)
    self._check_grads(q, k, v, _first_block_or_batch_1, mask_batch=2)

  def test_grads_single_tile(self):
    # The first and last KV step of a row are the same grid step.
    q, k, v = self._inputs(1, 2, 2, _BLOCK, 128, torch.float32)
    self._check_grads(q, k, v, _causal)

  def test_fully_masked_row_in_a_visited_tile(self):
    # Row 0 has lse = -inf in a tile the kernels visit: its P must be 0, not
    # 2^(-inf - -inf) = NaN.
    q, k, v = self._inputs(1, 2, 2, 1024, 128, torch.float32)
    out, _ = self._check(q, k, v, _causal_without_row_0)
    self.assertTrue((out[:, :, 0] == 0).all())
    self._check_grads(q, k, v, _causal_without_row_0)

  def test_grads_with_fully_masked_rows(self):
    # 32 MiB of VMEM gives 512x512 f32 backward tiles, so query tile 0 lists
    # no KV tile: its dQ must be 0.
    q, k, v = self._inputs(1, 1, 1, 1024, 128, torch.float32)
    with mock.patch.object(
        flex_attention._device_ops_backend,
        "_get_vmem_capacity_bytes",
        return_value=32 << 20,
    ):
      dq, _, _ = self._check_grads(q, k, v, _block_causal_empty_first_row)
    self.assertTrue((dq[:, :, :_BLOCK] == 0).all())

  @parameterized.parameters(_identity, _clone)
  def test_identity_score_mod(self, score_mod):
    # The traced module only returns its input.
    q, k, v = self._inputs(1, 2, 2, 1024, 128, torch.float32)
    self._check(q, k, v, _causal, score_mod=score_mod)

  @parameterized.product(
      dtype=[torch.float32, torch.bfloat16], score_mod=[_alibi, _softcap]
  )
  def test_grads_score_mod(self, dtype, score_mod):
    # The derivative of _alibi is 1. The derivative of _softcap is 1 - tanh^2.
    q, k, v = self._inputs(1, 2, 2, 2048, 128, dtype)
    self._check_grads(q, k, v, _causal, score_mod=score_mod)

  def test_grads_score_mod_batched_gqa(self):
    # Each kernel must pass the correct b, h, q_idx and kv_idx to the
    # derivative.
    q, k, v = self._inputs(2, 4, 2, 4096, 128, torch.float32)
    self._check_grads(
        q,
        k,
        v,
        _first_block_or_batch_1,
        mask_batch=2,
        score_mod=_scaled_by_index,
    )

  def test_grads_score_mod_ignoring_score(self):
    # The derivative is 0, so dq and dk are 0.
    q, k, v = self._inputs(1, 2, 2, 2048, 128, torch.float32)
    self._check_grads(q, k, v, _causal, score_mod=_ignores_score)

  def test_grads_score_mod_with_infinite_slope_where_masked(self):
    # The derivative is inf where _causal masks the score. The kernels must give
    # 0 there. PyTorch gives NaN, so the reference uses _identity.
    q, k, v = self._inputs(1, 2, 2, 2048, 128, torch.float32)
    self._check_grads(
        q,
        k,
        v,
        _causal,
        score_mod=_infinite_slope_where_not_causal,
        reference_score_mod=_identity,
    )

  def test_rel_pos_score_mod(self):
    q, k, v = self._inputs(1, 2, 2, 1024, 128, torch.float32)
    self._check(q, k, v, _causal, score_mod=_rel_pos)

  @parameterized.parameters(*_UNALIGNED_LENGTHS)
  def test_unaligned_lengths(
      self, q_len, kv_len, mask_mod, score_mod, tables_only
  ):
    q, _, _ = self._inputs(1, 2, 2, q_len, 128, torch.float32)
    _, k, v = self._inputs(1, 2, 2, kv_len, 128, torch.float32)
    block_mask = _block_mask(mask_mod, 1, q_len, kv_len)
    if tables_only:
      block_mask.mask_mod = fa.noop_mask
    self._check(q, k, v, mask_mod, score_mod=score_mod, block_mask=block_mask)
    self._check_grads(
        q, k, v, mask_mod, score_mod=score_mod, block_mask=block_mask
    )

  def test_rectangular(self):
    q, _, _ = self._inputs(1, 2, 2, 3072, 128, torch.float32)
    _, k, v = self._inputs(1, 2, 2, 4096, 128, torch.float32)
    self._check(q, k, v, _causal_offset)

  def test_grads_rectangular(self):
    # dQ: query tile 0 skips the last KV tile; dK/dV: KV tile 3 skips query
    # tile 0.
    q, _, _ = self._inputs(1, 2, 2, 3072, 128, torch.float32)
    _, k, v = self._inputs(1, 2, 2, 4096, 128, torch.float32)
    self._check_grads(q, k, v, _causal_offset)

  def test_dense_uses_flash_attention(self):
    q, k, v = self._inputs(1, 2, 2, 2048, 128, torch.bfloat16)
    out, _ = self._check(q, k, v, fa.noop_mask)
    # Bit-exact with F.sdpa: dense attention ran flash attention.
    expected = torch.nn.functional.scaled_dot_product_attention(
        q, k, v, scale=q.shape[-1] ** -0.5
    )
    test_utils.assert_close(out, expected.cpu().float(), atol=0, rtol=0)
    # A score_mod keeps dense attention on the Kiln kernel.
    self._check(q, k, v, fa.noop_mask, score_mod=_alibi)


if __name__ == "__main__":
  absltest.main()
