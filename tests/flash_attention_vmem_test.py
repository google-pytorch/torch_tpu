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

"""Scoped VMEM tests for FlashAttention tiling heuristics.

A tiling regression that underestimates scoped VMEM manifests as
`torch.OutOfMemoryError` (`CompileTimeScopedVmemOom`) raised during
`torch.accelerator.synchronize()`.

The boundary shapes below are derived from `CreateTiling` in
`flash_attention_kernel_builder.cc` and the 32 MiB (TPU v7) / 64 MiB (TPU v5e)
scoped VMEM limits. Re-derive them whenever the tiling heuristic or VMEM limits
change.
"""

from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch.nn import attention
import torch_tpu  # pylint: disable=unused-import  # ruff: ignore[unused-import]
from tests import seed_test_utils

_NUM_HEADS = 2


def _make_sdpa_inputs(
    q_len: int,
    kv_len: int,
    head_dim: int,
    *,
    dtype: torch.dtype,
    has_mask: bool,
    mask_q_broadcast: bool,
    requires_grad: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
  shape_q = (1, _NUM_HEADS, q_len, head_dim)
  shape_kv = (1, _NUM_HEADS, kv_len, head_dim)
  q = torch.randn(
      shape_q, dtype=dtype, device="tpu", requires_grad=requires_grad
  )
  k = torch.randn(
      shape_kv, dtype=dtype, device="tpu", requires_grad=requires_grad
  )
  v = torch.randn(
      shape_kv, dtype=dtype, device="tpu", requires_grad=requires_grad
  )
  if has_mask:
    mask_q_len = 1 if mask_q_broadcast else q_len
    attn_mask = torch.zeros(
        (1, 1, mask_q_len, kv_len),
        dtype=dtype,
        device="tpu",
    )
  else:
    attn_mask = None
  return q, k, v, attn_mask


class FlashAttentionVmemTest(seed_test_utils.RepeatableTest):

  @parameterized.named_parameters(
      # Multi-pass f32 (HIGH/HIGHEST), DEFAULT f32, and bf16 across sub-block
      # counts, head dims, masks, causal, and dropout.
      # TODO(b/594837161): Trim overlapping d=64/d=128 HIGHEST and DEFAULT/bf16
      # cases to keep TPU presubmit time lean.
      dict(
          testcase_name="f32_highest_2048",
          q_len=2048,
          kv_len=2048,
          head_dim=64,
          precision=torch.tpu.Precision.HIGHEST,
      ),
      dict(
          testcase_name="f32_default_2048",
          q_len=2048,
          kv_len=2048,
          head_dim=64,
          precision=torch.tpu.Precision.DEFAULT,
      ),
      dict(
          testcase_name="bf16_highest_2305",
          q_len=2305,
          kv_len=2305,
          head_dim=64,
          precision=torch.tpu.Precision.HIGHEST,
          dtype=torch.bfloat16,
      ),
      dict(
          testcase_name="f32_highest_2305",
          q_len=2305,
          kv_len=2305,
          head_dim=64,
          precision=torch.tpu.Precision.HIGHEST,
      ),
      dict(
          testcase_name="f32_high_2305",
          q_len=2305,
          kv_len=2305,
          head_dim=64,
          precision=torch.tpu.Precision.HIGH,
      ),
      dict(
          testcase_name="f32_highest_3081_mask",
          q_len=3081,
          kv_len=3081,
          head_dim=64,
          precision=torch.tpu.Precision.HIGHEST,
          has_mask=True,
      ),
      dict(
          testcase_name="f32_highest_3081_causal",
          q_len=3081,
          kv_len=3081,
          head_dim=64,
          precision=torch.tpu.Precision.HIGHEST,
          is_causal=True,
      ),
      dict(
          testcase_name="f32_highest_3081_dropout",
          q_len=3081,
          kv_len=3081,
          head_dim=64,
          precision=torch.tpu.Precision.HIGHEST,
          dropout_p=0.1,
      ),
      dict(
          testcase_name="f32_highest_4251",
          q_len=4251,
          kv_len=4251,
          head_dim=64,
          precision=torch.tpu.Precision.HIGHEST,
      ),
      dict(
          testcase_name="f32_highest_4096_d128",
          q_len=4096,
          kv_len=4096,
          head_dim=128,
          precision=torch.tpu.Precision.HIGHEST,
      ),
      dict(
          testcase_name="f32_highest_4096_d256",
          q_len=4096,
          kv_len=4096,
          head_dim=256,
          precision=torch.tpu.Precision.HIGHEST,
      ),
      # Boundary shapes near the scoped VMEM estimate ceiling under multi-pass
      # f32 across 64 MiB and 128 MiB VMEM devices.
      dict(
          testcase_name="f32_highest_2560x4096_d128",
          q_len=2560,
          kv_len=4096,
          head_dim=128,
          precision=torch.tpu.Precision.HIGHEST,
      ),
      dict(
          testcase_name="f32_highest_2560_d256_bcast_mask",
          q_len=2560,
          kv_len=2560,
          head_dim=256,
          precision=torch.tpu.Precision.HIGHEST,
          has_mask=True,
          mask_q_broadcast=True,
      ),
      dict(
          testcase_name="f32_highest_3072x2560_d512_bcast_mask",
          q_len=3072,
          kv_len=2560,
          head_dim=512,
          precision=torch.tpu.Precision.HIGHEST,
          has_mask=True,
          mask_q_broadcast=True,
      ),
  )
  def test_forward_fits_scoped_vmem(
      self,
      q_len: int,
      kv_len: int,
      head_dim: int,
      precision: torch.tpu.Precision,
      dtype: torch.dtype = torch.float32,
      has_mask: bool = False,
      mask_q_broadcast: bool = False,
      is_causal: bool = False,
      dropout_p: float = 0.0,
  ):
    q, k, v, attn_mask = _make_sdpa_inputs(
        q_len,
        kv_len,
        head_dim,
        dtype=dtype,
        has_mask=has_mask,
        mask_q_broadcast=mask_q_broadcast,
        requires_grad=False,
    )
    with (
        torch.tpu.precision(precision),
        attention.sdpa_kernel(attention.SDPBackend.FLASH_ATTENTION),
    ):
      out = torch.nn.functional.scaled_dot_product_attention(
          q,
          k,
          v,
          attn_mask=attn_mask,
          dropout_p=dropout_p,
          is_causal=is_causal,
      )
      torch.accelerator.synchronize()
    self.assertEqual(out.shape, (1, _NUM_HEADS, q_len, head_dim))

  @parameterized.named_parameters(
      # Backward with multi-head, multi-block grids to exercise full
      # double-buffering of pipelined operands.
      dict(
          testcase_name="f32_highest_2560",
          q_len=2560,
          kv_len=2560,
          head_dim=64,
          precision=torch.tpu.Precision.HIGHEST,
      ),
      dict(
          testcase_name="f32_high_2560",
          q_len=2560,
          kv_len=2560,
          head_dim=64,
          precision=torch.tpu.Precision.HIGH,
      ),
      dict(
          testcase_name="f32_default_2560",
          q_len=2560,
          kv_len=2560,
          head_dim=64,
          precision=torch.tpu.Precision.DEFAULT,
      ),
      dict(
          testcase_name="bf16_highest_2305",
          q_len=2305,
          kv_len=2305,
          head_dim=64,
          precision=torch.tpu.Precision.HIGHEST,
          dtype=torch.bfloat16,
      ),
      dict(
          testcase_name="f32_highest_2560_causal",
          q_len=2560,
          kv_len=2560,
          head_dim=64,
          precision=torch.tpu.Precision.HIGHEST,
          is_causal=True,
      ),
      dict(
          testcase_name="f32_highest_2560_dropout",
          q_len=2560,
          kv_len=2560,
          head_dim=64,
          precision=torch.tpu.Precision.HIGHEST,
          dropout_p=0.1,
      ),
      dict(
          testcase_name="f32_highest_3137_mask",
          q_len=3137,
          kv_len=3137,
          head_dim=64,
          precision=torch.tpu.Precision.HIGHEST,
          has_mask=True,
      ),
      dict(
          testcase_name="f32_highest_4096_d128_mask",
          q_len=4096,
          kv_len=4096,
          head_dim=128,
          precision=torch.tpu.Precision.HIGHEST,
          has_mask=True,
      ),
      dict(
          testcase_name="f32_highest_4096_d256",
          q_len=4096,
          kv_len=4096,
          head_dim=256,
          precision=torch.tpu.Precision.HIGHEST,
      ),
      dict(
          testcase_name="f32_highest_2048x1536_d256_bcast_mask",
          q_len=2048,
          kv_len=1536,
          head_dim=256,
          precision=torch.tpu.Precision.HIGHEST,
          has_mask=True,
          mask_q_broadcast=True,
      ),
      dict(
          testcase_name="f32_highest_2048x2560_d256_mask",
          q_len=2048,
          kv_len=2560,
          head_dim=256,
          precision=torch.tpu.Precision.HIGHEST,
          has_mask=True,
      ),
  )
  def test_backward_fits_scoped_vmem(
      self,
      q_len: int,
      kv_len: int,
      head_dim: int,
      precision: torch.tpu.Precision,
      dtype: torch.dtype = torch.float32,
      has_mask: bool = False,
      mask_q_broadcast: bool = False,
      is_causal: bool = False,
      dropout_p: float = 0.0,
  ):
    q, k, v, attn_mask = _make_sdpa_inputs(
        q_len,
        kv_len,
        head_dim,
        dtype=dtype,
        has_mask=has_mask,
        mask_q_broadcast=mask_q_broadcast,
        requires_grad=True,
    )
    with (
        torch.tpu.precision(precision),
        attention.sdpa_kernel(attention.SDPBackend.FLASH_ATTENTION),
    ):
      out = torch.nn.functional.scaled_dot_product_attention(
          q,
          k,
          v,
          attn_mask=attn_mask,
          dropout_p=dropout_p,
          is_causal=is_causal,
      )
      out.sum().backward()
      torch.accelerator.synchronize()
    self.assertEqual(out.shape, (1, _NUM_HEADS, q_len, head_dim))
    self.assertIsNotNone(q.grad)
    self.assertIsNotNone(k.grad)
    self.assertIsNotNone(v.grad)


if __name__ == "__main__":
  absltest.main()
