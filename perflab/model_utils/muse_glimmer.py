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

"""A vanilla PyTorch implementation of Muse Glimmer 30B for perflab.

The model is plain `torch.nn` (no torchtitan), so its benchmarks run wherever
perflab runs, including on GPUs and in OSS. It follows the standalone Muse
Glimmer 30B implementation of the TorchTPU examples
(`examples/muse_glimmer_30b`):

*   Grouped-query attention with 32 query heads and 2 KV heads, QK RMSNorm
    without learned scales, a sigmoid output gate, and sliding-window attention
    (SWA) with RoPE in three of every four layers. Every fourth layer uses full
    causal attention without positional encoding (NoPE).
*   A SwiGLU feed-forward network.
*   Pre- and post-norms around attention and the feed-forward network, in
    float32.
*   For training, an LM head with a tanh logit softcap and a next-token
    cross-entropy loss.
"""

import dataclasses

import torch
from torch import nn
import torch.nn.functional as F


@dataclasses.dataclass(frozen=True)
class Config:
  """The configuration of Muse Glimmer 30B.

  Attributes:
    vocab_size: The vocabulary size.
    num_layers: The number of decoder layers (52 in the full model).
    dmodel: The model (hidden) dimension.
    dff: The feed-forward hidden dimension.
    dhead: The dimension of each attention head.
    num_q_heads: The number of query heads.
    num_kv_heads: The number of key and value heads.
    swa_size: The window of the sliding-window attention layers, in tokens.
    rope_freq_base: The RoPE base frequency.
    rmsnorm_eps: The epsilon of the RMSNorms, except the post-norms.
    post_norm_eps: The epsilon of the post-attention and post-feed-forward
      RMSNorms.
    qk_scale_factor: The factor that the normalized queries are scaled by.
    final_logit_softcapping: The tanh softcap of the logits.
    output_multiplier: The factor that the logits are scaled by before the
      softcap.
    seq_len: The sequence length that the RoPE tables and SWA masks are built
      for. Inputs must have exactly this length.
  """

  vocab_size: int = 202048
  num_layers: int = 52
  dmodel: int = 6656
  dff: int = 19968
  dhead: int = 128
  num_q_heads: int = 32
  num_kv_heads: int = 2
  swa_size: int = 2048
  rope_freq_base: float = 500000.0
  rmsnorm_eps: float = 1e-5
  post_norm_eps: float = 1e-8
  qk_scale_factor: float = 3.87
  final_logit_softcapping: float = 20.0
  output_multiplier: float = 0.19611613513818404
  seq_len: int = 5120


def is_swa_layer(layer_idx: int) -> bool:
  """Returns whether layer `layer_idx` uses sliding-window attention.

  Every fourth layer uses full attention, the others use SWA.

  Args:
    layer_idx: The index of the decoder layer.
  """
  return (layer_idx % 4) != 3


def precompute_rope_sin_cos(
    seq_len: int, dim_head: int, rope_theta: float
) -> tuple[torch.Tensor, torch.Tensor]:
  """Returns the RoPE sin and cos tables, each `[1, 1, seq_len, dim_head]`.

  Args:
    seq_len: The number of positions.
    dim_head: The dimension of each attention head.
    rope_theta: The RoPE base frequency.
  """
  inv_freq = 1.0 / (
      rope_theta
      ** (torch.arange(0, dim_head, 2, dtype=torch.float32) / dim_head)
  )
  inv_freq = inv_freq.repeat(2).view(1, 1, 1, dim_head)
  pos_idx = torch.arange(0, seq_len, dtype=torch.float32).view(1, 1, seq_len, 1)
  return torch.sin(pos_idx * inv_freq), torch.cos(pos_idx * inv_freq)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
  """Rotates half the hidden dims of `x`."""
  dh = x.shape[-1]
  return torch.cat([-x[..., dh // 2 :], x[..., : dh // 2]], dim=-1)


def apply_rope(
    x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor
) -> torch.Tensor:
  """Applies RoPE to `x`, shaped `[batch, heads, seq_len, dhead]`, in float32.

  Args:
    x: The queries or keys to rotate.
    sin: The RoPE sin table.
    cos: The RoPE cos table.
  """
  dtype = x.dtype
  x = x.to(dtype=torch.float32)
  return ((x * cos) + (_rotate_half(x) * sin)).to(dtype=dtype)


def swa_mask(seq_len: int, swa_size: int) -> torch.Tensor:
  """Returns the additive `[1, 1, seq_len, seq_len]` sliding-window mask.

  A query attends to itself and the `swa_size - 1` keys before it: the other
  entries are -inf. The mask has the default dtype.

  Args:
    seq_len: The sequence length.
    swa_size: The window size, in tokens.
  """
  mask = torch.ones(1, 1, seq_len, seq_len)
  mask = mask.tril()  # Remove future tokens.
  mask = mask.triu(-swa_size + 1)  # Remove tokens outside of the window.
  return torch.where(mask == 1, 0.0, float("-inf"))


class Attention(nn.Module):
  """Gated grouped-query attention, with SWA and RoPE or full and NoPE."""

  def __init__(self, config: Config, is_swa: bool):
    super().__init__()
    self.config = config
    self.is_swa = is_swa

    dm, dh = config.dmodel, config.dhead
    self.q_proj = nn.Linear(dm, config.num_q_heads * dh, bias=False)
    self.k_proj = nn.Linear(dm, config.num_kv_heads * dh, bias=False)
    self.v_proj = nn.Linear(dm, config.num_kv_heads * dh, bias=False)
    self.gate_proj = nn.Linear(dm, config.num_q_heads * dh, bias=False)
    self.o_proj = nn.Linear(config.num_q_heads * dh, dm, bias=False)

    # Muse Glimmer has QK RMSNorm without learned scales.
    self.qk_norm = nn.RMSNorm(
        normalized_shape=(dh,),
        eps=config.rmsnorm_eps,
        dtype=torch.float32,
        elementwise_affine=False,
    )

    if is_swa:
      self.attn_mask = nn.Buffer(
          swa_mask(config.seq_len, config.swa_size), persistent=False
      )

  def forward(
      self, h: torch.Tensor, rope_sin_cos: tuple[torch.Tensor, torch.Tensor]
  ) -> torch.Tensor:
    batch_size, seq_len, _ = h.shape
    dh = self.config.dhead
    num_q_heads = self.config.num_q_heads
    num_kv_heads = self.config.num_kv_heads

    q = self.q_proj(h).view(batch_size, seq_len, num_q_heads, dh)
    k = self.k_proj(h).view(batch_size, seq_len, num_kv_heads, dh)
    v = self.v_proj(h).view(batch_size, seq_len, num_kv_heads, dh)

    q = (
        self.qk_norm(q.transpose(1, 2).contiguous())
        * self.config.qk_scale_factor
    )
    k = self.qk_norm(k.transpose(1, 2).contiguous())
    v = v.transpose(1, 2).contiguous()

    if self.is_swa:
      # Muse Glimmer 30B applies RoPE in the SWA layers only.
      sin, cos = rope_sin_cos
      q = apply_rope(q, sin, cos)
      k = apply_rope(k, sin, cos)
      attn_out = F.scaled_dot_product_attention(
          q, k, v, attn_mask=self.attn_mask, enable_gqa=True
      )
    else:
      # The full attention layers use NoPE.
      attn_out = F.scaled_dot_product_attention(
          q, k, v, is_causal=True, enable_gqa=True
      )
    attn_out = attn_out.transpose(1, 2).reshape(
        batch_size, seq_len, num_q_heads * dh
    )
    gate = F.sigmoid(self.gate_proj(h))
    return self.o_proj(attn_out * gate)


class FeedForwardSwiGLU(nn.Module):
  """A feed-forward network with SwiGLU activation."""

  def __init__(self, config: Config):
    super().__init__()
    dm, df = config.dmodel, config.dff
    self.up_proj = nn.Linear(dm, df, bias=False)
    self.gate_proj = nn.Linear(dm, df, bias=False)
    self.down_proj = nn.Linear(df, dm, bias=False)

  def forward(self, h: torch.Tensor) -> torch.Tensor:
    return self.down_proj(self.up_proj(h) * F.silu(self.gate_proj(h)))


class DecoderBlock(nn.Module):
  """A decoder layer: attention and a SwiGLU FFN, each with pre/post-norms."""

  def __init__(self, config: Config, layer_idx: int):
    super().__init__()
    self.self_attn = Attention(config, is_swa=is_swa_layer(layer_idx))
    self.mlp = FeedForwardSwiGLU(config)

    dm = config.dmodel
    f32 = torch.float32
    eps_pre, eps_post = config.rmsnorm_eps, config.post_norm_eps
    self.input_layernorm = nn.RMSNorm((dm,), eps=eps_pre, dtype=f32)
    self.post_attention_layernorm = nn.RMSNorm((dm,), eps=eps_post, dtype=f32)
    self.pre_feedforward_layernorm = nn.RMSNorm((dm,), eps=eps_pre, dtype=f32)
    self.post_feedforward_layernorm = nn.RMSNorm((dm,), eps=eps_post, dtype=f32)

  def forward(
      self, h: torch.Tensor, rope_sin_cos: tuple[torch.Tensor, torch.Tensor]
  ) -> torch.Tensor:
    h = h + self.post_attention_layernorm(
        self.self_attn(self.input_layernorm(h), rope_sin_cos)
    )
    return h + self.post_feedforward_layernorm(
        self.mlp(self.pre_feedforward_layernorm(h))
    )


class MuseGlimmer30B(nn.Module):
  """The Muse Glimmer 30B decoder, without an LM head.

  `forward` maps `[batch, seq_len]` tokens to the `[batch, seq_len, dmodel]`
  final hidden states: a prefill-like forward does not need the LM head.
  """

  def __init__(self, config: Config):
    super().__init__()
    self.config = config
    self.embed_tokens = nn.Embedding(config.vocab_size, config.dmodel)
    self.embed_norm = nn.RMSNorm(
        (config.dmodel,), eps=config.rmsnorm_eps, elementwise_affine=False
    )
    self.layers = nn.ModuleList(
        DecoderBlock(config, layer_idx=i) for i in range(config.num_layers)
    )
    self.norm = nn.RMSNorm((config.dmodel,), eps=config.rmsnorm_eps)

    rope_sin, rope_cos = precompute_rope_sin_cos(
        seq_len=config.seq_len,
        dim_head=config.dhead,
        rope_theta=config.rope_freq_base,
    )
    self.rope_sin = nn.Buffer(rope_sin, persistent=False)
    self.rope_cos = nn.Buffer(rope_cos, persistent=False)

  def forward(self, tokens: torch.Tensor) -> torch.Tensor:
    h = self.embed_norm(self.embed_tokens(tokens))
    for layer in self.layers:
      h = layer(h, (self.rope_sin, self.rope_cos))
    return self.norm(h)


class MuseGlimmer30BForCausalLM(nn.Module):
  """Muse Glimmer 30B with its softcapped LM head and next-token loss.

  `forward(tokens)` returns the `[batch, seq_len, vocab_size]` logits;
  `forward(tokens, labels=labels)` returns `{"loss": loss}`, the mean
  cross-entropy of the logits (in float32) against `labels`, which the default
  perflab training loss (`loss.real_loss`) reads.
  """

  def __init__(self, config: Config):
    super().__init__()
    self.config = config
    self.model = MuseGlimmer30B(config)
    self.lm_head = nn.Linear(config.dmodel, config.vocab_size, bias=False)

  def forward(
      self, tokens: torch.Tensor, labels: torch.Tensor | None = None
  ) -> torch.Tensor | dict[str, torch.Tensor]:
    h = self.model(tokens)
    alpha = self.config.output_multiplier
    cap = self.config.final_logit_softcapping
    logits = F.tanh(self.lm_head(h) * (alpha / cap)) * cap
    if labels is None:
      return logits
    loss = F.cross_entropy(
        logits.float().view(-1, self.config.vocab_size), labels.reshape(-1)
    )
    return {"loss": loss}


@torch.no_grad()
def init_weights(module: nn.Module, std: float = 0.05) -> None:
  """Initializes every parameter of `module` from N(0, std^2).

  Args:
    module: The module to initialize.
    std: The standard deviation of the parameters.
  """
  for p in module.parameters():
    p.copy_(torch.randn_like(p) * std)


def build(
    config: Config,
    device: str,
    dtype: torch.dtype,
    *,
    with_lm_head: bool = False,
    seed: int = 12345,
) -> nn.Module:
  """Builds and initializes a Muse Glimmer 30B model on `device`.

  The parameters and buffers are created in `dtype`, except the decoder
  layers' RMSNorm weights, which stay float32 as in the reference model.

  Args:
    config: The model configuration.
    device: The device to build the model on, e.g. "tpu", "cuda" or "cpu".
    dtype: The dtype of the parameters and buffers.
    with_lm_head: Whether to build `MuseGlimmer30BForCausalLM` (for training)
      rather than the `MuseGlimmer30B` decoder.
    seed: The seed of the random parameters.

  Returns:
    The initialized model.
  """
  prev_dtype = torch.get_default_dtype()
  torch.set_default_dtype(dtype)
  try:
    torch.manual_seed(seed)
    with torch.device(device):
      model_cls = MuseGlimmer30BForCausalLM if with_lm_head else MuseGlimmer30B
      model = model_cls(config)
      init_weights(model)
  finally:
    torch.set_default_dtype(prev_dtype)
  return model
