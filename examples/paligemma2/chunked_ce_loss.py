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
"""Sequence-chunked LMHead + Gemma 2 softcap + CrossEntropy loss for TPU HBM."""

import torch
from torch.nn import functional as F
from torch.utils import checkpoint as checkpoint_utils


def _chunk_linear_softcap_ce_sum(
    hidden_chunk: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels_chunk: torch.Tensor,
    final_logit_softcapping: float | None,
    ignore_index: int,
) -> torch.Tensor:
  """Computes summed FP32 cross-entropy loss for one `[chunk_tokens, D]` slice.

  Uses `reduction="sum"` rather than `"mean"` so chunks composed entirely of
  masked vision/prompt prefix tokens (`labels == -100`) evaluate to `0.0`
  instead of `NaN` and preserve exact global token-weighted normalization.

  Args:
    hidden_chunk: `[chunk_tokens, hidden_size]` hidden states.
    lm_head_weight: `[vocab_size, hidden_size]` unsharded LM head weight matrix.
    labels_chunk: `[chunk_tokens]` shifted integer token targets.
    final_logit_softcapping: Optional Gemma 2 `tanh(x / cap) * cap` scalar. If
      `None`, raw linear logits are used.
    ignore_index: Label ID excluded from the loss sum (typically `-100`).

  Returns:
    A 0-D `float32` tensor holding the sum of token losses in this chunk.
  """
  logits = F.linear(hidden_chunk, lm_head_weight)
  if final_logit_softcapping is not None and final_logit_softcapping > 0.0:
    logits = logits / final_logit_softcapping
    logits = torch.tanh(logits)
    logits = logits * final_logit_softcapping
  return F.cross_entropy(
      logits.float(),
      labels_chunk,
      ignore_index=ignore_index,
      reduction="sum",
  )


def chunked_lm_head_cross_entropy(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels: torch.Tensor,
    *,
    chunk_size: int = 256,
    final_logit_softcapping: float | None = None,
    ignore_index: int = -100,
    use_checkpoint: bool = True,
) -> torch.Tensor:
  """Computes causal LM loss without materializing `[B, S, Vocab]` in HBM.

  For PaliGemma 2 (`vocab_size = 257,216`), materializing dense FP32 logits and
  their gradients at `[MBS=4, S=1024, V=257216]` consumes ~8.4 GB of HBM per
  TensorCore (~21 GB at 448px `MBS=8`). Evaluating `F.linear + softcap + CE`
  over checkpointed chunks of `chunk_size` tokens bounds transient logit memory
  to `[chunk_size, 257216]` (~263 MB at `chunk_size=256`) while remaining 100%
  traceable under `torch.compile(backend="tpu", dynamic=False)`.

  Args:
    hidden_states: `[batch_size, seq_len, hidden_size]` decoder outputs.
    lm_head_weight: `[vocab_size, hidden_size]` projection matrix (for
      SimpleFSDP, pass `model.lm_head.weight` once so the all-gather occurs once
      outside the chunk loop).
    labels: `[batch_size, seq_len]` unshifted token IDs with `ignore_index` on
      vision and prompt prefix positions.
    chunk_size: Number of flattened tokens processed per chunk (`> 0`).
    final_logit_softcapping: Optional Gemma 2 softcap (`30.0`). Pass `None` to
      disable softcapping and match raw `PaliGemmaForConditionalGeneration`.
    ignore_index: Masked target token index (`-100`).
    use_checkpoint: Whether to wrap each chunk in `use_reentrant=False`
      activation checkpointing so transient chunk logits are freed immediately.

  Returns:
    Scalar `float32` mean cross-entropy loss over all non-masked shifted tokens.

  Raises:
    ValueError: If `chunk_size <= 0`.
  """
  if chunk_size <= 0:
    raise ValueError(f"chunk_size must be positive, got {chunk_size}.")

  hidden_dim = hidden_states.shape[-1]
  # Pad right by 1 with `ignore_index` and slice `[..., 1:]` (matching Hugging
  # Face `ForCausalLMLoss`) so flattened token count remains `B * S`, keeping
  # power-of-two sequence lengths evenly divisible by `chunk_size`.
  padded_labels = F.pad(labels, (0, 1), value=ignore_index)
  shift_labels = padded_labels[..., 1:].contiguous().view(-1)
  flat_hidden = hidden_states.contiguous().view(-1, hidden_dim)

  num_tokens = flat_hidden.shape[0]
  total_loss = torch.zeros((), device=hidden_states.device, dtype=torch.float32)

  use_chunk_ckpt = (
      use_checkpoint and torch.is_grad_enabled() and num_tokens > chunk_size
  )
  for start_idx in range(0, num_tokens, chunk_size):
    end_idx = min(start_idx + chunk_size, num_tokens)
    h_chunk = flat_hidden[start_idx:end_idx]
    y_chunk = shift_labels[start_idx:end_idx]
    if use_chunk_ckpt:
      chunk_sum = checkpoint_utils.checkpoint(
          _chunk_linear_softcap_ce_sum,
          h_chunk,
          lm_head_weight,
          y_chunk,
          final_logit_softcapping,
          ignore_index,
          use_reentrant=False,
          preserve_rng_state=False,
      )
    else:
      chunk_sum = _chunk_linear_softcap_ce_sum(
          h_chunk,
          lm_head_weight,
          y_chunk,
          final_logit_softcapping,
          ignore_index,
      )
    total_loss = total_loss + chunk_sum

  valid_tokens = (shift_labels != ignore_index).sum().clamp(min=1)
  return total_loss / valid_tokens.to(torch.float32)
