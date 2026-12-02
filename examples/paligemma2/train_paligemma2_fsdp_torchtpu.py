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
"""PaliGemma 2 (10B / 3B / 28B) SimpleFSDP post-training script for TorchTPU.

Implements compile-first post-training and roofline benchmarking for Hugging
Face `PaliGemmaForConditionalGeneration` (`google/paligemma2-10b-pt-224` default
preset) on Cloud TPU v7x (`2x2x1` 8 TensorCores or `2x2x4` 32 TensorCores):
  - 1D `fully_shard` or topology-aware 2D `hybrid_shard` via `SimpleFSDP`.
  - Per-layer non-reentrant activation checkpointing across SigLIP + Gemma 2.
  - Static-prefix multimodal fusion (`torch.cat`) eliminating `masked_scatter`
    and data-dependent boolean indexing (`aten.nonzero`) under `torch.compile`.
  - Sequence-chunked `LMHead + Gemma 2 softcap + FP32 CrossEntropy` avoiding the
    `[B, S, 257216]` logit HBM spike (~8.4 GB -> ~263 MB transient).
  - Optional parameter-efficient LoRA adapters and vision-tower freezing.
  - `multiprocessing_context="spawn"` DataLoader and optional XProf capture.
"""

from collections.abc import Iterator, Mapping, Sequence
import contextlib
import dataclasses
import functools
import json
import math
import sys
import time
from typing import Any, cast

from absl import app
from absl import flags
from absl import logging
import torch
from torch import distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.utils import checkpoint as checkpoint_utils
from torch.utils import data as torch_data
import simple_fsdp  # from fsdp
import chunked_ce_loss  # from paligemma2
import torchtpu_utils  # from paligemma2
import transformers

_MODEL_PRESET = flags.DEFINE_enum(
    "model_preset",
    "paligemma2_10b_224",
    [
        "paligemma2_10b_224",
        "paligemma2_10b_448",
        "paligemma2_3b_224",
        "paligemma2_3b_448",
        "paligemma2_28b_224",
        "tiny_test",
    ],
    "Architectural preset used when --synthetic_init=True.",
)
_MODEL_ID = flags.DEFINE_string(
    "model_id",
    "google/paligemma2-10b-pt-224",
    "Hugging Face repo ID or local checkpoint path when"
    " --synthetic_init=False.",
)
_SYNTHETIC_INIT = flags.DEFINE_bool(
    "synthetic_init",
    True,
    "Initialize weights from preset config in memory without HF download.",
)
_DEVICE = flags.DEFINE_enum(
    "device",
    "auto",
    ["auto", "tpu", "cuda", "cpu"],
    "Target accelerator ('auto' prefers TPU, then CUDA, then CPU).",
)
_FSDP_MODE = flags.DEFINE_enum(
    "fsdp_mode",
    "fully_shard",
    ["fully_shard", "hybrid_shard", "replicate"],
    "SimpleFSDP sharding strategy ('fully_shard' 1D or 'hybrid_shard' 2D).",
)
_INTRA_HOST_SIZE = flags.DEFINE_integer(
    "intra_host_size",
    8,
    "Ranks per host for 2D hybrid_shard (8 TensorCores = 4 TPU v7x chips).",
)
_ATTN_IMPLEMENTATION = flags.DEFINE_enum(
    "attn_implementation",
    "eager",
    ["eager", "sdpa"],
    "Gemma 2 attention backend ('eager' preserves attn_logit_softcapping=50).",
)
_MICRO_BATCH_SIZE = flags.DEFINE_integer(
    "micro_batch_size",
    2,
    "Per-rank (per-TensorCore) micro-batch size.",
)
_GRAD_ACCUM_STEPS = flags.DEFINE_integer(
    "grad_accum_steps",
    2,
    "Gradient accumulation micro-steps per optimizer step.",
)
_MAX_SEQ_LEN = flags.DEFINE_integer(
    "max_seq_len",
    1024,
    "Fixed padded multimodal sequence length (must exceed num_image_tokens).",
)
_PROMPT_TEXT_LEN = flags.DEFINE_integer(
    "prompt_text_len",
    64,
    "Number of non-image text prompt tokens masked from loss (token_type=0).",
)
_WARMUP_STEPS = flags.DEFINE_integer(
    "warmup_steps",
    5,
    "Number of initial compilation/warmup steps excluded from MFU.",
)
_BENCHMARK_STEPS = flags.DEFINE_integer(
    "benchmark_steps",
    25,
    "Number of measured steady-state post-training steps.",
)
_LEARNING_RATE = flags.DEFINE_float(
    "learning_rate",
    2e-5,
    "Peak AdamW learning rate.",
)
_WEIGHT_DECAY = flags.DEFINE_float(
    "weight_decay",
    0.01,
    "AdamW decoupled weight decay.",
)
_ACTIVATION_CHECKPOINTING = flags.DEFINE_bool(
    "activation_checkpointing",
    True,
    "Apply non-reentrant activation checkpointing to SigLIP and Gemma 2"
    " layers.",
)
_USE_COMPILE = flags.DEFINE_bool(
    "use_compile",
    True,
    "Compile the training step with torch.compile(dynamic=False).",
)
_LOSS_CHUNK_SIZE = flags.DEFINE_integer(
    "loss_chunk_size",
    256,
    "Token chunk size for fused LMHead + softcap + FP32 cross-entropy.",
)
_APPLY_FINAL_LOGIT_SOFTCAP = flags.DEFINE_bool(
    "apply_final_logit_softcap",
    True,
    "Apply Gemma 2 final_logit_softcapping (30.0) inside chunked CE loss.",
)
_FREEZE_VISION_TOWER = flags.DEFINE_bool(
    "freeze_vision_tower",
    False,
    "Freeze SigLIP vision encoder parameters during post-training.",
)
_USE_LORA = flags.DEFINE_bool(
    "use_lora",
    False,
    "Freeze base weights and train low-rank LoRA adapters on Gemma 2 linears.",
)
_LORA_RANK = flags.DEFINE_integer(
    "lora_rank",
    16,
    "Low-rank adapter dimension r when --use_lora=True.",
)
_LORA_ALPHA = flags.DEFINE_float(
    "lora_alpha",
    32.0,
    "LoRA scaling numerator alpha when --use_lora=True.",
)
_NUM_WORKERS = flags.DEFINE_integer(
    "num_workers",
    0,
    "DataLoader worker processes (uses multiprocessing_context='spawn' > 0).",
)
_DATASET_JSONL = flags.DEFINE_string(
    "dataset_jsonl",
    "",
    "Optional path to pre-tokenized JSONL records; empty uses synthetic data.",
)
_PROFILE_DIR = flags.DEFINE_string(
    "profile_dir",
    "",
    "Optional directory for torch.profiler / XProf trace capture.",
)
_PROFILE_STEP_START = flags.DEFINE_integer(
    "profile_step_start",
    6,
    "1-indexed step at which optional profiler trace capture begins.",
)
_PROFILE_NUM_STEPS = flags.DEFINE_integer(
    "profile_num_steps",
    3,
    "Number of consecutive steps captured when --profile_dir is set.",
)

_LORA_TARGET_SUFFIXES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


@dataclasses.dataclass(frozen=True)
class PresetSpec:
  """Architectural hyperparameters for a PaliGemma 2 model variant."""

  image_size: int
  patch_size: int
  vision_hidden: int
  vision_intermediate: int
  vision_layers: int
  vision_heads: int
  text_hidden: int
  text_intermediate: int
  text_layers: int
  text_heads: int
  text_kv_heads: int
  text_head_dim: int
  query_pre_attn_scalar: int
  vocab_size: int = 257216
  image_token_index: int = 257152
  sliding_window: int = 4096
  final_logit_softcapping: float = 30.0
  attn_logit_softcapping: float = 50.0


MODEL_PRESETS: Mapping[str, PresetSpec] = {
    "paligemma2_3b_224": PresetSpec(
        image_size=224,
        patch_size=14,
        vision_hidden=1152,
        vision_intermediate=4304,
        vision_layers=27,
        vision_heads=16,
        text_hidden=2304,
        text_intermediate=9216,
        text_layers=26,
        text_heads=8,
        text_kv_heads=4,
        text_head_dim=256,
        query_pre_attn_scalar=256,
    ),
    "paligemma2_3b_448": PresetSpec(
        image_size=448,
        patch_size=14,
        vision_hidden=1152,
        vision_intermediate=4304,
        vision_layers=27,
        vision_heads=16,
        text_hidden=2304,
        text_intermediate=9216,
        text_layers=26,
        text_heads=8,
        text_kv_heads=4,
        text_head_dim=256,
        query_pre_attn_scalar=256,
    ),
    "paligemma2_10b_224": PresetSpec(
        image_size=224,
        patch_size=14,
        vision_hidden=1152,
        vision_intermediate=4304,
        vision_layers=27,
        vision_heads=16,
        text_hidden=3584,
        text_intermediate=14336,
        text_layers=42,
        text_heads=16,
        text_kv_heads=8,
        text_head_dim=256,
        query_pre_attn_scalar=256,
    ),
    "paligemma2_10b_448": PresetSpec(
        image_size=448,
        patch_size=14,
        vision_hidden=1152,
        vision_intermediate=4304,
        vision_layers=27,
        vision_heads=16,
        text_hidden=3584,
        text_intermediate=14336,
        text_layers=42,
        text_heads=16,
        text_kv_heads=8,
        text_head_dim=256,
        query_pre_attn_scalar=256,
    ),
    "paligemma2_28b_224": PresetSpec(
        image_size=224,
        patch_size=14,
        vision_hidden=1152,
        vision_intermediate=4304,
        vision_layers=27,
        vision_heads=16,
        text_hidden=4608,
        text_intermediate=36864,
        text_layers=46,
        text_heads=32,
        text_kv_heads=16,
        text_head_dim=128,
        query_pre_attn_scalar=144,
    ),
    "tiny_test": PresetSpec(
        image_size=56,
        patch_size=14,
        vision_hidden=128,
        vision_intermediate=256,
        vision_layers=2,
        vision_heads=4,
        text_hidden=128,
        text_intermediate=256,
        text_layers=2,
        text_heads=4,
        text_kv_heads=2,
        text_head_dim=32,
        query_pre_attn_scalar=32,
        vocab_size=512,
        image_token_index=510,
        sliding_window=64,
    ),
}


@dataclasses.dataclass(frozen=True)
class PostTrainConfig:
  """Complete configuration for PaliGemma 2 SimpleFSDP post-training."""

  model_preset: str = "paligemma2_10b_224"
  model_id: str = "google/paligemma2-10b-pt-224"
  synthetic_init: bool = True
  device: str = "auto"
  fsdp_mode: str = "fully_shard"
  intra_host_size: int = 8
  attn_implementation: str = "sdpa"
  micro_batch_size: int = 2
  grad_accum_steps: int = 2
  max_seq_len: int = 1024
  prompt_text_len: int = 64
  warmup_steps: int = 5
  benchmark_steps: int = 25
  learning_rate: float = 2e-5
  weight_decay: float = 0.01
  activation_checkpointing: bool = True
  use_compile: bool = True
  loss_chunk_size: int = 256
  apply_final_logit_softcap: bool = True
  freeze_vision_tower: bool = False
  use_lora: bool = False
  lora_rank: int = 16
  lora_alpha: float = 32.0
  num_workers: int = 0
  dataset_jsonl: str = ""
  profile_dir: str = ""
  profile_step_start: int = 6
  profile_num_steps: int = 3


@dataclasses.dataclass(frozen=True)
class PostTrainMetrics:
  """Summary performance and loss metrics from PaliGemma 2 post-training."""

  total_params: int
  trainable_params: int
  flops_per_step: int
  compile_step_ms: float
  mean_step_ms: float
  p50_step_ms: float
  p90_step_ms: float
  p99_step_ms: float
  images_per_sec_per_chip: float
  tokens_per_sec_cluster: float
  tflops_per_chip: float
  mfu_percent: float
  final_loss: float


class LoRALinear(nn.Module):
  """Compile-friendly low-rank linear adapter compatible with `SimpleFSDP`."""

  def __init__(
      self,
      base_linear: nn.Linear,
      rank: int = 16,
      alpha: float = 32.0,
  ):
    """Initializes frozen base linear weights and trainable LoRA A/B matrices."""
    super().__init__()
    self.in_features = base_linear.in_features
    self.out_features = base_linear.out_features
    self.scaling = alpha / max(rank, 1)

    self.base_linear = base_linear
    self.base_linear.weight.requires_grad_(False)
    if self.base_linear.bias is not None:
      self.base_linear.bias.requires_grad_(False)

    dev = base_linear.weight.device
    dt_type = base_linear.weight.dtype
    self.lora_a = nn.Linear(
        self.in_features, rank, bias=False, device=dev, dtype=dt_type
    )
    self.lora_b = nn.Linear(
        rank, self.out_features, bias=False, device=dev, dtype=dt_type
    )
    nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
    nn.init.zeros_(self.lora_b.weight)

  def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """Computes `base(x) + (alpha / r) * lora_b(lora_a(x))`."""
    base_out = self.base_linear(hidden_states)
    adapter_out = self.lora_b(self.lora_a(hidden_states)) * self.scaling
    return base_out + adapter_out


class SyntheticPaliGemma2Dataset(torch_data.Dataset[dict[str, torch.Tensor]]):
  """Deterministic static-shape multimodal dataset for PaliGemma 2 training."""

  def __init__(
      self,
      num_samples: int,
      *,
      image_size: int,
      num_image_tokens: int,
      max_seq_len: int,
      prompt_text_len: int,
      vocab_size: int,
      image_token_index: int,
      pixel_dtype: torch.dtype = torch.bfloat16,
  ):
    """Initializes dataset geometry and validates static sequence bounds."""
    if max_seq_len <= num_image_tokens + prompt_text_len:
      raise ValueError(
          f"max_seq_len ({max_seq_len}) must exceed num_image_tokens "
          f"({num_image_tokens}) + prompt_text_len ({prompt_text_len})."
      )
    self.num_samples = num_samples
    self.image_size = image_size
    self.num_image_tokens = num_image_tokens
    self.max_seq_len = max_seq_len
    self.prompt_text_len = prompt_text_len
    self.vocab_size = min(vocab_size, image_token_index)
    self.image_token_index = image_token_index
    self.pixel_dtype = pixel_dtype

  def __len__(self) -> int:
    """Returns total synthetic sample count."""
    return self.num_samples

  def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
    """Builds one fixed-shape multimodal prefix-LM training sample."""
    gen = torch.Generator().manual_seed(1000 + index)
    input_ids = torch.randint(
        1,
        self.vocab_size,
        (self.max_seq_len,),
        generator=gen,
        dtype=torch.long,
    )
    input_ids[: self.num_image_tokens] = self.image_token_index

    prefix_end = self.num_image_tokens + self.prompt_text_len
    token_type_ids = torch.ones(self.max_seq_len, dtype=torch.long)
    token_type_ids[:prefix_end] = 0

    labels = input_ids.clone()
    labels[:prefix_end] = -100

    pixel_values = torch.randn(
        3,
        self.image_size,
        self.image_size,
        generator=gen,
        dtype=self.pixel_dtype,
    )
    attention_mask = torch.ones(self.max_seq_len, dtype=torch.long)
    return {
        "pixel_values": pixel_values,
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "token_type_ids": token_type_ids,
        "labels": labels,
    }


class JsonlTokenizedDataset(torch_data.Dataset[dict[str, torch.Tensor]]):
  """Loads pre-tokenized JSONL multimodal records padded to `max_seq_len`."""

  def __init__(
      self,
      jsonl_path: str,
      *,
      image_size: int,
      num_image_tokens: int,
      max_seq_len: int,
      image_token_index: int,
      pixel_dtype: torch.dtype = torch.bfloat16,
  ):
    """Reads JSONL records containing `prompt_ids` and `answer_ids`."""
    self.image_size = image_size
    self.num_image_tokens = num_image_tokens
    self.max_seq_len = max_seq_len
    self.image_token_index = image_token_index
    self.pixel_dtype = pixel_dtype
    with open(jsonl_path, "r", encoding="utf-8") as handle:
      self.records = [json.loads(line) for line in handle if line.strip()]
    if not self.records:
      raise ValueError(f"Dataset file {jsonl_path!r} contained zero records.")

  def __len__(self) -> int:
    """Returns number of loaded JSONL samples."""
    return len(self.records)

  def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
    """Formats one JSONL record to static `max_seq_len` tensors."""
    rec = self.records[index]
    prompt_ids: list[int] = [int(tok) for tok in rec["prompt_ids"]]
    answer_ids: list[int] = [int(tok) for tok in rec["answer_ids"]]

    text_budget = self.max_seq_len - self.num_image_tokens
    combined = (prompt_ids + answer_ids)[:text_budget]
    valid_len = self.num_image_tokens + len(combined)
    prefix_end = min(self.num_image_tokens + len(prompt_ids), self.max_seq_len)

    input_ids = torch.zeros(self.max_seq_len, dtype=torch.long)
    input_ids[: self.num_image_tokens] = self.image_token_index
    if combined:
      input_ids[self.num_image_tokens : valid_len] = torch.tensor(
          combined, dtype=torch.long
      )

    attention_mask = torch.zeros(self.max_seq_len, dtype=torch.long)
    attention_mask[:valid_len] = 1

    token_type_ids = torch.ones(self.max_seq_len, dtype=torch.long)
    token_type_ids[:prefix_end] = 0

    labels = input_ids.clone()
    labels[:prefix_end] = -100
    labels[valid_len:] = -100

    gen = torch.Generator().manual_seed(int(rec.get("image_seed", index)))
    pixel_values = torch.randn(
        3,
        self.image_size,
        self.image_size,
        generator=gen,
        dtype=self.pixel_dtype,
    )
    return {
        "pixel_values": pixel_values,
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "token_type_ids": token_type_ids,
        "labels": labels,
    }


def create_paligemma2_config(
    preset_name: str,
    attn_implementation: str = "sdpa",
) -> transformers.PaliGemmaConfig:
  """Builds a Hugging Face `PaliGemmaConfig` for `preset_name`.

  Args:
    preset_name: Key in `MODEL_PRESETS` (e.g. `"paligemma2_10b_224"`).
    attn_implementation: Attention implementation (`"sdpa"` or `"eager"`).

  Returns:
    Configured `transformers.PaliGemmaConfig` instance.

  Raises:
    ValueError: If `preset_name` is unknown.
  """
  spec = MODEL_PRESETS.get(preset_name)
  if spec is None:
    raise ValueError(
        f"Unknown preset_name={preset_name!r}; expected one of "
        f"{sorted(MODEL_PRESETS)}."
    )
  cfg = transformers.PaliGemmaConfig(
      vision_config={
          "model_type": "siglip_vision_model",
          "hidden_size": spec.vision_hidden,
          "intermediate_size": spec.vision_intermediate,
          "num_hidden_layers": spec.vision_layers,
          "num_attention_heads": spec.vision_heads,
          "image_size": spec.image_size,
          "patch_size": spec.patch_size,
          "hidden_act": "gelu_pytorch_tanh",
          "vision_use_head": False,
          "_attn_implementation": "sdpa",
      },
      text_config={
          "model_type": "gemma2",
          "hidden_size": spec.text_hidden,
          "intermediate_size": spec.text_intermediate,
          "num_hidden_layers": spec.text_layers,
          "num_attention_heads": spec.text_heads,
          "num_key_value_heads": spec.text_kv_heads,
          "head_dim": spec.text_head_dim,
          "query_pre_attn_scalar": spec.query_pre_attn_scalar,
          "vocab_size": spec.vocab_size,
          "hidden_activation": "gelu_pytorch_tanh",
          "sliding_window": spec.sliding_window,
          "final_logit_softcapping": spec.final_logit_softcapping,
          "attn_logit_softcapping": spec.attn_logit_softcapping,
          "_attn_implementation": attn_implementation,
      },
      vocab_size=spec.vocab_size,
      image_token_index=spec.image_token_index,
      projection_dim=spec.text_hidden,
      hidden_size=spec.text_hidden,
  )
  cfg.pad_token_id = 0
  cfg.bos_token_id = 2
  cfg.eos_token_id = 1
  vis_cfg: Any = cfg.vision_config
  text_cfg: Any = cfg.text_config
  if vis_cfg is None or text_cfg is None:
    raise RuntimeError("PaliGemmaConfig failed to initialize sub-configs.")
  vis_cfg._attn_implementation = "sdpa"  # pylint: disable=protected-access
  text_cfg._attn_implementation = attn_implementation  # pylint: disable=protected-access
  return cfg


def apply_lora_to_language_model(
    model: transformers.PaliGemmaForConditionalGeneration,
    *,
    rank: int,
    alpha: float,
    freeze_vision_tower: bool,
) -> None:
  """Freezes base language weights and injects `LoRALinear` on Gemma 2 linears.

  Args:
    model: Hugging Face `PaliGemmaForConditionalGeneration` before FSDP wrap.
    rank: LoRA adapter rank `r`.
    alpha: LoRA scaling factor `alpha`.
    freeze_vision_tower: Whether to also freeze `vision_tower` parameters.
  """
  if freeze_vision_tower:
    for param in model.model.vision_tower.parameters():
      param.requires_grad_(False)

  lang_model = model.model.language_model
  for param in lang_model.parameters():
    param.requires_grad_(False)
  model.lm_head.weight.requires_grad_(False)

  decoder_layers = getattr(lang_model, "layers", None)
  if decoder_layers is None:
    decoder_layers = lang_model.model.layers

  for block in decoder_layers:
    for parent_attr in ("self_attn", "mlp"):
      submodule = getattr(block, parent_attr)
      for proj_name in _LORA_TARGET_SUFFIXES:
        target = getattr(submodule, proj_name, None)
        if isinstance(target, nn.Linear):
          setattr(
              submodule,
              proj_name,
              LoRALinear(target, rank=rank, alpha=alpha),
          )


def apply_paligemma2_activation_checkpointing(
    model: transformers.PaliGemmaForConditionalGeneration,
) -> None:
  """Applies `use_reentrant=False` checkpointing to SigLIP & Gemma 2 blocks.

  Must be called BEFORE `simple_fsdp.data_parallel` so unsharded weights
  gathered inside each block are freed immediately after its forward pass and
  re-gathered on demand during backward recomputation.

  Args:
    model: Unsharded `PaliGemmaForConditionalGeneration` instance.
  """
  vision_tower = model.model.vision_tower
  vision_backbone = getattr(vision_tower, "vision_model", vision_tower)
  vision_layers = vision_backbone.encoder.layers
  for layer in vision_layers:
    layer.forward = functools.partial(
        checkpoint_utils.checkpoint,
        layer.forward,
        use_reentrant=False,
        preserve_rng_state=False,
    )

  lang_model = model.model.language_model
  decoder_layers = getattr(lang_model, "layers", None)
  if decoder_layers is None:
    decoder_layers = lang_model.model.layers
  for layer in decoder_layers:
    layer.forward = functools.partial(
        checkpoint_utils.checkpoint,
        layer.forward,
        use_reentrant=False,
        preserve_rng_state=False,
    )


def build_static_prefix_attention_mask(
    attention_mask: torch.Tensor,
    token_type_ids: torch.Tensor,
    *,
    dtype: torch.dtype,
    sliding_window: int | None,
    return_mapping: bool,
) -> torch.Tensor | dict[str, torch.Tensor]:
  """Constructs XLA-friendly 4D additive prefix-LM masks without graph breaks.

  PaliGemma 2 uses bidirectional attention across prefix tokens
  (`token_type_ids == 0`: visual patches + text prompt) and causal attention on
  target tokens (`token_type_ids == 1`), masked by 2D `attention_mask`.

  Args:
    attention_mask: `[B, S]` binary mask (`1` = valid token, `0` = padding).
    token_type_ids: `[B, S]` token type mask (`0` = prefix, `1` = target).
    dtype: Floating-point dtype for additive `-inf` (`finfo.min`) mask values.
    sliding_window: Optional Gemma 2 sliding window length (`4096`). If `None`,
      the full mask is reused for sliding layers.
    return_mapping: If True, returns `{"full_attention": ...,
      "sliding_attention": ...}` expected by modern `Gemma2Model.forward`.

  Returns:
    Either a `[B, 1, S, S]` additive mask tensor or a dict of 4D masks.
  """
  seq_len = attention_mask.shape[1]
  dev = attention_mask.device
  q_idx = torch.arange(seq_len, device=dev)[:, None]
  kv_idx = torch.arange(seq_len, device=dev)[None, :]

  causal_allow = (kv_idx <= q_idx)[None, None, :, :]
  prefix_allow = token_type_ids[:, None, None, :] == 0
  pad_allow = attention_mask[:, None, None, :] != 0
  full_allow = (causal_allow | prefix_allow) & pad_allow

  zero_val = torch.zeros((), dtype=dtype, device=dev)
  neg_inf = torch.full((), torch.finfo(dtype).min, dtype=dtype, device=dev)
  full_mask = torch.where(full_allow, zero_val, neg_inf)

  if not return_mapping:
    return full_mask

  if sliding_window is None or seq_len <= sliding_window:
    sliding_mask = full_mask
  else:
    in_causal_win = (q_idx - kv_idx) < sliding_window
    in_prefix_win = (kv_idx - q_idx) < sliding_window
    win_allow = (in_causal_win & in_prefix_win)[None, None, :, :]
    sliding_mask = torch.where(full_allow & win_allow, zero_val, neg_inf)

  return {
      "full_attention": full_mask,
      "sliding_attention": sliding_mask,
  }


def forward_paligemma2_chunked_loss(
    model: transformers.PaliGemmaForConditionalGeneration,
    *,
    pixel_values: torch.Tensor,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    token_type_ids: torch.Tensor,
    labels: torch.Tensor,
    num_image_tokens: int,
    loss_chunk_size: int = 256,
    apply_final_logit_softcap: bool = True,
) -> torch.Tensor:
  """Runs static-prefix multimodal forward + sequence-chunked CE loss.

  Avoids two major XLA compilation and HBM pitfalls in upstream
  `PaliGemmaForConditionalGeneration.forward`:
    1. Replaces `inputs_embeds[special_image_mask]` (`aten.nonzero`) and
       `masked_scatter` with static prefix slicing + `torch.cat`.
    2. Replaces dense `self.lm_head(hidden_states)` (`[B, S, 257216]`) with
       checkpointed `chunked_lm_head_cross_entropy`.

  Args:
    model: `PaliGemmaForConditionalGeneration` (raw or `SimpleFSDP`-wrapped).
    pixel_values: `[B, 3, H, W]` image batch.
    input_ids: `[B, S]` token IDs with `image_token_index` in `[:, :N_img]`.
    attention_mask: `[B, S]` binary padding mask.
    token_type_ids: `[B, S]` prefix (`0`) vs. target (`1`) indicator.
    labels: `[B, S]` target token IDs (`-100` on prefix and pad positions).
    num_image_tokens: Static count of visual patch tokens (`(H // P) ** 2`).
    loss_chunk_size: Flattened token chunk size for LM head + CE evaluation.
    apply_final_logit_softcap: Whether to apply Gemma 2
      `config.text_config.final_logit_softcapping` (`30.0`) inside chunked CE.

  Returns:
    Scalar `float32` cross-entropy loss over non-masked shifted target tokens.
  """
  base_model = model.model
  text_cfg = model.config.text_config

  raw_img_features = base_model.get_image_features(pixel_values)
  image_features = (
      raw_img_features
      if isinstance(raw_img_features, torch.Tensor)
      else raw_img_features.pooler_output
  )

  text_suffix_ids = input_ids[:, num_image_tokens:]
  text_suffix_embeds = base_model.get_input_embeddings()(text_suffix_ids)
  inputs_embeds = torch.cat(
      [image_features.to(text_suffix_embeds.dtype), text_suffix_embeds], dim=1
  )

  batch_size, seq_len, _ = inputs_embeds.shape
  cache_position = torch.arange(seq_len, device=inputs_embeds.device)
  # PaliGemma uses 1-indexed RoPE positions (`modeling_paligemma.py`).
  position_ids = (cache_position + 1).unsqueeze(0).expand(batch_size, -1)

  uses_mask_dict = hasattr(text_cfg, "layer_types")
  sliding_win = getattr(text_cfg, "sliding_window", None)
  attn_mask_arg = build_static_prefix_attention_mask(
      attention_mask,
      token_type_ids,
      dtype=inputs_embeds.dtype,
      sliding_window=sliding_win,
      return_mapping=uses_mask_dict,
  )

  lm_outputs = base_model.language_model(
      attention_mask=attn_mask_arg,
      position_ids=position_ids,
      inputs_embeds=inputs_embeds,
      use_cache=False,
      cache_position=cache_position,
  )
  hidden_states = lm_outputs[0]

  softcap: float | None = None
  if apply_final_logit_softcap:
    softcap = getattr(text_cfg, "final_logit_softcapping", None)

  # Image prefix tokens (`[:, :num_image_tokens]`) are always masked (`-100`),
  # so shifted targets before `num_image_tokens - 1` contribute zero loss/grad.
  lm_start = max(num_image_tokens - 1, 0)
  lm_hidden = hidden_states[:, lm_start:, :]
  lm_labels = labels[:, lm_start:]

  # Access `model.lm_head.weight` once before chunk loop so SimpleFSDP performs
  # a single forward all-gather and backward reduce-scatter for the vocab head.
  lm_head_weight = model.lm_head.weight
  return chunked_ce_loss.chunked_lm_head_cross_entropy(
      lm_hidden,
      lm_head_weight,
      lm_labels,
      chunk_size=loss_chunk_size,
      final_logit_softcapping=softcap,
      use_checkpoint=True,
  )


def calculate_paligemma2_flops_per_step(
    model: transformers.PaliGemmaForConditionalGeneration,
    global_batch_size: int,
    num_image_tokens: int,
    max_seq_len: int,
    freeze_vision_tower: bool = False,
) -> int:
  """Computes 6ND (or 2ND for frozen vision) FLOPs per global optimizer step.

  Args:
    model: Unwrapped or `SimpleFSDP`-wrapped `PaliGemmaForConditionalGeneration`
      (parameter counts are computed from global `numel()`, not local shards).
    global_batch_size: Effective global batch size (`MBS * accum * world_size`).
    num_image_tokens: Visual patch tokens per image (`256` at 224px, `1024` at
      448px).
    max_seq_len: Total padded multimodal sequence length.
    freeze_vision_tower: If True, counts `2 * N * tokens` (forward only) for the
      frozen SigLIP vision encoder instead of `6 * N * tokens`.

  Returns:
    Theoretical floating-point operations per global optimizer step.
  """
  with simple_fsdp.disable_active_parametrization():
    vision_params = sum(
        p.numel() for p in model.model.vision_tower.parameters()
    )
    proj_params = sum(
        p.numel() for p in model.model.multi_modal_projector.parameters()
    )
    # Count unique parameters across language_model + lm_head (tied weights).
    seen_ids: set[int] = set()
    llm_params = 0
    for param in model.model.language_model.parameters():
      if id(param) not in seen_ids:
        seen_ids.add(id(param))
        llm_params += param.numel()
    if id(model.lm_head.weight) not in seen_ids:
      llm_params += model.lm_head.weight.numel()

  vision_mult = 2 if freeze_vision_tower else 6
  vision_flops = (
      vision_mult * vision_params * num_image_tokens * global_batch_size
  )
  proj_flops = 6 * proj_params * num_image_tokens * global_batch_size
  llm_flops = 6 * llm_params * max_seq_len * global_batch_size
  return vision_flops + proj_flops + llm_flops


def build_paligemma2_model(
    config: PostTrainConfig,
    rt_ctx: torchtpu_utils.RuntimeContext,
) -> tuple[
    transformers.PaliGemmaForConditionalGeneration, int, int, int, float
]:
  """Instantiates, checkpoints, and `SimpleFSDP`-shards PaliGemma 2.

  Args:
    config: Post-training configuration.
    rt_ctx: Initialized runtime context.

  Returns:
    Tuple `(model, total_params, trainable_params, num_image_tokens,
    dp_grad_scale)`.
  """
  if config.synthetic_init:
    hf_cfg = create_paligemma2_config(
        config.model_preset, attn_implementation=config.attn_implementation
    )
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(rt_ctx.dtype)
    try:
      model = transformers.PaliGemmaForConditionalGeneration(hf_cfg)
    finally:
      torch.set_default_dtype(prev_dtype)
    nn.Module.to(model, device=rt_ctx.device, dtype=rt_ctx.dtype)
  else:
    model = transformers.PaliGemmaForConditionalGeneration.from_pretrained(
        config.model_id,
        torch_dtype=rt_ctx.dtype,
        low_cpu_mem_usage=True,
        attn_implementation=config.attn_implementation,
    )
    nn.Module.to(model, device=rt_ctx.device)

  # Restore tied weights (`lm_head.weight` <-> `embed_tokens.weight`) that
  # `nn.Module.to(..., device=tpu)` clones into separate Parameter objects.
  model.tie_weights()
  model.config.use_cache = False

  if config.use_lora:
    apply_lora_to_language_model(
        model,
        rank=config.lora_rank,
        alpha=config.lora_alpha,
        freeze_vision_tower=config.freeze_vision_tower,
    )
  elif config.freeze_vision_tower:
    for param in model.model.vision_tower.parameters():
      param.requires_grad_(False)

  total_params = int(sum(p.numel() for p in model.parameters()))
  trainable_params = int(
      sum(p.numel() for p in model.parameters() if p.requires_grad)
  )
  vis_cfg: Any = model.config.vision_config
  if vis_cfg is None:
    raise RuntimeError("Expected non-None vision_config on PaliGemmaConfig.")
  num_image_tokens = int((vis_cfg.image_size // vis_cfg.patch_size) ** 2)

  if config.activation_checkpointing:
    apply_paligemma2_activation_checkpointing(model)

  if not dist.is_initialized() and rt_ctx.world_size == 1:
    return model, total_params, trainable_params, num_image_tokens, 1.0

  mesh = torchtpu_utils.build_device_mesh(
      device_type=rt_ctx.device_type,
      world_size=rt_ctx.world_size,
      fsdp_mode=config.fsdp_mode,
      intra_host_size=config.intra_host_size,
  )
  mp_policy = simple_fsdp.MixedPrecisionPolicy(
      param_dtype=rt_ctx.dtype,
      reduce_dtype=rt_ctx.dtype,
  )
  sharded_model = cast(
      transformers.PaliGemmaForConditionalGeneration,
      simple_fsdp.data_parallel(
          model,
          device_mesh=mesh,
          mode=config.fsdp_mode,
          mp_policy=mp_policy,
      ),
  )
  return (
      sharded_model,
      total_params,
      trainable_params,
      num_image_tokens,
      float(rt_ctx.world_size),
  )


def _build_dataloader(
    config: PostTrainConfig,
    model_cfg: transformers.PaliGemmaConfig,
    rt_ctx: torchtpu_utils.RuntimeContext,
    total_micro_batches: int,
) -> Iterator[dict[str, torch.Tensor]]:
  """Creates an infinite iterator over static-shape multimodal batches."""
  vis_cfg: Any = model_cfg.vision_config
  text_cfg: Any = model_cfg.text_config
  if vis_cfg is None or text_cfg is None:
    raise RuntimeError("Expected non-None vision_config and text_config.")
  num_img_tokens = int((vis_cfg.image_size // vis_cfg.patch_size) ** 2)
  sample_count = max(
      total_micro_batches * config.micro_batch_size * rt_ctx.world_size, 64
  )

  if config.dataset_jsonl:
    dataset: torch_data.Dataset[dict[str, torch.Tensor]] = (
        JsonlTokenizedDataset(
            config.dataset_jsonl,
            image_size=vis_cfg.image_size,
            num_image_tokens=num_img_tokens,
            max_seq_len=config.max_seq_len,
            image_token_index=model_cfg.image_token_index,
            pixel_dtype=rt_ctx.dtype,
        )
    )
  else:
    dataset = SyntheticPaliGemma2Dataset(
        sample_count,
        image_size=vis_cfg.image_size,
        num_image_tokens=num_img_tokens,
        max_seq_len=config.max_seq_len,
        prompt_text_len=config.prompt_text_len,
        vocab_size=text_cfg.vocab_size,
        image_token_index=model_cfg.image_token_index,
        pixel_dtype=rt_ctx.dtype,
    )

  sampler: torch_data.Sampler[int] | None = None
  if dist.is_initialized() and rt_ctx.world_size > 1:
    sampler = torch_data.DistributedSampler(
        dataset,
        num_replicas=rt_ctx.world_size,
        rank=rt_ctx.rank,
        shuffle=False,
        drop_last=True,
    )

  # CRITICAL on TPU: `fork` inherits libtpu's `/tmp/libtpu_lockfile` descriptor
  # and deadlocks PjRt; always enforce `"spawn"` when `num_workers > 0`.
  mp_ctx = "spawn" if config.num_workers > 0 else None
  loader = torch_data.DataLoader(
      dataset,
      batch_size=config.micro_batch_size,
      sampler=sampler,
      shuffle=False,
      drop_last=True,
      num_workers=config.num_workers,
      multiprocessing_context=mp_ctx,
  )

  while True:
    for batch in loader:
      yield batch


@contextlib.contextmanager
def _maybe_create_profiler(
    config: PostTrainConfig, device_type: str, rank: int
) -> Iterator[torch.profiler.profile | None]:
  """Creates an optional `torch.profiler.profile` context for XProf traces."""
  if not config.profile_dir or rank != 0:
    yield None
    return

  wait_steps = max(config.profile_step_start - 2, 0)
  warmup = 1 if config.profile_step_start >= 2 else 0
  schedule = torch.profiler.schedule(
      wait=wait_steps,
      warmup=warmup,
      active=config.profile_num_steps,
      repeat=1,
  )
  exp_cfg = None
  tpu_mod = getattr(torch, "tpu", None)
  tpu_prof = getattr(tpu_mod, "profiler", None)
  tpu_cfg_cls = getattr(tpu_prof, "TpuProfilerConfig", None)
  if device_type == "tpu" and tpu_cfg_cls is not None:
    exp_cfg = tpu_cfg_cls(run_dir=config.profile_dir)

  logging.info(
      "Enabling profiler output_dir=%s start_step=%d active_steps=%d",
      config.profile_dir,
      config.profile_step_start,
      config.profile_num_steps,
  )
  with torch.profiler.profile(
      schedule=schedule,
      on_trace_ready=torch.profiler.tensorboard_trace_handler(
          config.profile_dir
      ),
      record_shapes=True,
      with_stack=False,
      experimental_config=exp_cfg,
  ) as prof:
    yield prof


def run_post_training(config: PostTrainConfig) -> PostTrainMetrics:
  """Runs the Phase 1 PaliGemma 2 `SimpleFSDP` post-training loop.

  Args:
    config: Complete `PostTrainConfig`.

  Returns:
    `PostTrainMetrics` containing latency percentiles, throughput, and MFU.
  """
  rt_ctx = torchtpu_utils.setup_distributed(config.device)
  torch.manual_seed(42)

  total_steps = config.warmup_steps + config.benchmark_steps
  global_batch_size = (
      config.micro_batch_size * config.grad_accum_steps * rt_ctx.world_size
  )

  model, total_params, trainable_params, num_img_tokens, dp_grad_scale = (
      build_paligemma2_model(config, rt_ctx)
  )
  model.train()

  trainable_param_list = [p for p in model.parameters() if p.requires_grad]
  optimizer = torch.optim.AdamW(
      trainable_param_list,
      lr=config.learning_rate,
      betas=(0.9, 0.95),
      eps=1e-8,
      weight_decay=config.weight_decay,
      fused=(rt_ctx.device_type in ("tpu", "cuda")),
      capturable=(rt_ctx.device_type in ("tpu", "cuda")),
  )

  flops_per_step = calculate_paligemma2_flops_per_step(
      model,
      global_batch_size=global_batch_size,
      num_image_tokens=num_img_tokens,
      max_seq_len=config.max_seq_len,
      freeze_vision_tower=config.freeze_vision_tower,
  )
  cluster_peak_tflops = rt_ctx.peak_tflops_per_device * rt_ctx.world_size

  batch_iter = _build_dataloader(
      config,
      model.config,
      rt_ctx,
      total_micro_batches=total_steps * config.grad_accum_steps + 2,
  )

  model_label = (
      config.model_preset if config.synthetic_init else config.model_id
  )
  if rt_ctx.rank == 0:
    print("=" * 98)
    print(
        f" [PaliGemma 2 SimpleFSDP Post-Training ({model_label}) on"
        f" {rt_ctx.hardware_name}]"
    )
    print("=" * 98)
    print(
        f" Topology                    : {rt_ctx.world_size} workers /"
        f" {rt_ctx.num_chips:g} chips | fsdp_mode={config.fsdp_mode}"
    )
    print(
        f" Parameters                  : {total_params / 1e9:.3f} B total |"
        f" {trainable_params / 1e9:.3f} B trainable"
        f" (lora={config.use_lora}, freeze_vis={config.freeze_vision_tower})"
    )
    print(
        f" Batch & Sequence            : MBS={config.micro_batch_size}/worker,"
        f" accum={config.grad_accum_steps}, GBS={global_batch_size},"
        f" seq={config.max_seq_len} ({num_img_tokens} img tokens)"
    )
    print(
        f" Compilation & Loss          : compile={config.use_compile},"
        f" act_ckpt={config.activation_checkpointing},"
        f" chunk_ce={config.loss_chunk_size},"
        f" softcap={config.apply_final_logit_softcap}"
    )
    print("=" * 98)
    print(
        f"{'Step':>12} | {'Loss':>8} | {'Latency':>11} | {'Img/s/Chip':>10} |"
        f" {'Tok/s Cluster':>13} | {'TFLOPS/Chip':>11} | {'MFU (%)':>8}"
    )
    print("-" * 98)
    sys.stdout.flush()

  loss_divisor = dp_grad_scale * config.grad_accum_steps
  use_autocast = rt_ctx.device_type in ("tpu", "cuda")

  def _forward_loss_only(
      pixel_values: torch.Tensor,
      input_ids: torch.Tensor,
      attention_mask: torch.Tensor,
      token_type_ids: torch.Tensor,
      labels: torch.Tensor,
  ) -> torch.Tensor:
    autocast_ctx = (
        torch.amp.autocast(rt_ctx.device_type, dtype=torch.bfloat16)
        if use_autocast
        else contextlib.nullcontext()
    )
    with autocast_ctx:
      return forward_paligemma2_chunked_loss(
          model,
          pixel_values=pixel_values,
          input_ids=input_ids,
          attention_mask=attention_mask,
          token_type_ids=token_type_ids,
          labels=labels,
          num_image_tokens=num_img_tokens,
          loss_chunk_size=config.loss_chunk_size,
          apply_final_logit_softcap=config.apply_final_logit_softcap,
      )

  fwd_loss_fn: Any = torchtpu_utils.apply_spmd_safe(
      _forward_loss_only, rt_ctx.device_type
  )

  @torch.no_grad()
  def _optimizer_step() -> None:
    optimizer.step()

  opt_step_fn: Any = _optimizer_step
  if config.use_compile and rt_ctx.device_type in ("tpu", "cuda"):
    compile_backend = "tpu" if rt_ctx.device_type == "tpu" else "inductor"
    fwd_loss_fn = torch.compile(
        fwd_loss_fn, backend=compile_backend, dynamic=False
    )
    opt_step_fn = torch.compile(
        opt_step_fn, backend=compile_backend, dynamic=False
    )

  def _compiled_micro_step(
      pixel_values: torch.Tensor,
      input_ids: torch.Tensor,
      attention_mask: torch.Tensor,
      token_type_ids: torch.Tensor,
      labels: torch.Tensor,
  ) -> torch.Tensor:
    raw_loss = fwd_loss_fn(
        pixel_values,
        input_ids,
        attention_mask,
        token_type_ids,
        labels,
    )
    (raw_loss / loss_divisor).backward()
    return raw_loss.detach()

  step_fn = _compiled_micro_step

  if dist.is_initialized():
    dist.barrier()

  compile_step_ms = 0.0
  measured_step_ms: list[float] = []
  final_loss = 0.0

  with _maybe_create_profiler(
      config, rt_ctx.device_type, rt_ctx.rank
  ) as profiler:
    for step in range(1, total_steps + 1):
      micro_batches = []
      for _ in range(config.grad_accum_steps):
        host_batch = next(batch_iter)
        micro_batches.append({
            key: tensor.to(rt_ctx.device, non_blocking=True)
            for key, tensor in host_batch.items()
        })

      torchtpu_utils.synchronize_device(rt_ctx.device_type)
      start_t = time.perf_counter()

      optimizer.zero_grad(set_to_none=True)
      accum_loss = torch.zeros((), device=rt_ctx.device, dtype=torch.float32)

      for mb in micro_batches:
        micro_loss = step_fn(
            mb["pixel_values"],
            mb["input_ids"],
            mb["attention_mask"],
            mb["token_type_ids"],
            mb["labels"],
        )
        accum_loss = accum_loss + micro_loss / config.grad_accum_steps

      opt_step_fn()

      torchtpu_utils.synchronize_device(rt_ctx.device_type)
      step_sec = max(time.perf_counter() - start_t, 1e-6)
      step_ms = step_sec * 1000.0

      if profiler is not None:
        profiler.step()

      if dist.is_initialized():
        dist.all_reduce(accum_loss, op=dist.ReduceOp.AVG)
      final_loss = float(accum_loss.item())

      if step == 1:
        compile_step_ms = step_ms
      if step > config.warmup_steps:
        measured_step_ms.append(step_ms)

      cluster_tflops = (flops_per_step / step_sec) / 1e12
      tflops_chip = cluster_tflops / max(rt_ctx.num_chips, 1e-6)
      mfu_pct = (cluster_tflops / max(cluster_peak_tflops, 1e-6)) * 100.0
      imgs_sec_chip = (global_batch_size / step_sec) / max(
          rt_ctx.num_chips, 1e-6
      )
      toks_sec_cluster = (global_batch_size * config.max_seq_len) / step_sec

      if rt_ctx.rank == 0 and (
          step <= 3 or step % 5 == 0 or step == total_steps
      ):
        tag = " (warmup)" if step <= config.warmup_steps else ""
        label = f"{step}{tag}"
        print(
            f"{label:>12} | {final_loss:>8.4f} | {step_ms:>8.1f} ms |"
            f" {imgs_sec_chip:>10.2f} | {toks_sec_cluster:>13,.1f} |"
            f" {tflops_chip:>11.1f} | {mfu_pct:>7.2f}%"
        )
        sys.stdout.flush()

  if dist.is_initialized():
    dist.barrier()

  latency_stats = torchtpu_utils.summarize_step_latencies(measured_step_ms)
  steady_sec = max(latency_stats.mean_ms / 1000.0, 1e-6)
  steady_cluster_tflops = (flops_per_step / steady_sec) / 1e12
  steady_tflops_chip = steady_cluster_tflops / max(rt_ctx.num_chips, 1e-6)
  steady_mfu = (steady_cluster_tflops / max(cluster_peak_tflops, 1e-6)) * 100.0
  steady_imgs_chip = (global_batch_size / steady_sec) / max(
      rt_ctx.num_chips, 1e-6
  )
  steady_toks_cluster = (global_batch_size * config.max_seq_len) / steady_sec

  if rt_ctx.rank == 0:
    print("\n" + "=" * 98)
    print(f" [PaliGemma 2 SimpleFSDP Summary ({model_label})]")
    print("=" * 98)
    print(f" Step 1 Compile + Execute     : {compile_step_ms:.2f} ms")
    print(
        f" Steady-State Step Latency    : {latency_stats.mean_ms:.2f} ms"
        f" (P50: {latency_stats.p50_ms:.2f} ms,"
        f" P90: {latency_stats.p90_ms:.2f} ms,"
        f" P99: {latency_stats.p99_ms:.2f} ms)"
    )
    print(f" Throughput per Physical Chip : {steady_imgs_chip:.2f} images/s")
    print(
        f" Cluster Token Throughput     : {steady_toks_cluster:,.1f} tokens/s"
    )
    print(
        f" Sustained Compute per Chip   : {steady_tflops_chip:.2f} TFLOPS/chip"
        f" ({steady_cluster_tflops / 1e3:.3f} PFLOPS cluster)"
    )
    print(f" Model FLOPs Utilization (MFU): {steady_mfu:.2f}%")
    print("=" * 98)
    sys.stdout.flush()

  return PostTrainMetrics(
      total_params=total_params,
      trainable_params=trainable_params,
      flops_per_step=flops_per_step,
      compile_step_ms=compile_step_ms,
      mean_step_ms=latency_stats.mean_ms,
      p50_step_ms=latency_stats.p50_ms,
      p90_step_ms=latency_stats.p90_ms,
      p99_step_ms=latency_stats.p99_ms,
      images_per_sec_per_chip=steady_imgs_chip,
      tokens_per_sec_cluster=steady_toks_cluster,
      tflops_per_chip=steady_tflops_chip,
      mfu_percent=steady_mfu,
      final_loss=final_loss,
  )


def _build_config_from_flags() -> PostTrainConfig:
  """Reads module-level `absl.flags` into an immutable `PostTrainConfig`."""
  return PostTrainConfig(
      model_preset=_MODEL_PRESET.value,
      model_id=_MODEL_ID.value,
      synthetic_init=_SYNTHETIC_INIT.value,
      device=_DEVICE.value,
      fsdp_mode=_FSDP_MODE.value,
      intra_host_size=_INTRA_HOST_SIZE.value,
      attn_implementation=_ATTN_IMPLEMENTATION.value,
      micro_batch_size=_MICRO_BATCH_SIZE.value,
      grad_accum_steps=_GRAD_ACCUM_STEPS.value,
      max_seq_len=_MAX_SEQ_LEN.value,
      prompt_text_len=_PROMPT_TEXT_LEN.value,
      warmup_steps=_WARMUP_STEPS.value,
      benchmark_steps=_BENCHMARK_STEPS.value,
      learning_rate=_LEARNING_RATE.value,
      weight_decay=_WEIGHT_DECAY.value,
      activation_checkpointing=_ACTIVATION_CHECKPOINTING.value,
      use_compile=_USE_COMPILE.value,
      loss_chunk_size=_LOSS_CHUNK_SIZE.value,
      apply_final_logit_softcap=_APPLY_FINAL_LOGIT_SOFTCAP.value,
      freeze_vision_tower=_FREEZE_VISION_TOWER.value,
      use_lora=_USE_LORA.value,
      lora_rank=_LORA_RANK.value,
      lora_alpha=_LORA_ALPHA.value,
      num_workers=_NUM_WORKERS.value,
      dataset_jsonl=_DATASET_JSONL.value,
      profile_dir=_PROFILE_DIR.value,
      profile_step_start=_PROFILE_STEP_START.value,
      profile_num_steps=_PROFILE_NUM_STEPS.value,
  )


def main(argv: Sequence[str]) -> None:
  """CLI entry point for PaliGemma 2 SimpleFSDP post-training on TorchTPU."""
  if len(argv) > 1:
    raise app.UsageError(f"Unexpected positional arguments: {argv[1:]}")
  try:
    run_post_training(_build_config_from_flags())
  finally:
    if dist.is_initialized():
      dist.destroy_process_group()


if __name__ == "__main__":
  app.run(main)
