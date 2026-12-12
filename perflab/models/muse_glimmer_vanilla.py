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

"""Muse Glimmer 30B benchmarks on the vanilla PyTorch implementation.

Unlike the torchtitan Muse Glimmer benchmarks (`muse_glimmer.py`, internal
only), these use the plain `torch.nn` model of `model_utils/muse_glimmer.py`,
so they run on every platform, including GPUs and in OSS. They measure the
30B architecture with 4 layers at the workload of the torchtitan benchmarks,
so the two implementations can be compared.
"""

import dataclasses

import torch
from perflab import context as context_lib
from perflab import model_helpers
from perflab import registry as registry_lib
from perflab import step_lib
from perflab import torch_device_ops
from perflab import workload as workload_lib
from perflab.model_utils import muse_glimmer as muse_glimmer_lib

# The number of decoder layers of the benchmarks (of 52 in the full model), and
# of their presubmit CPU smoke.
_NUM_LAYERS = 4
_SMOKE_NUM_LAYERS = 2

_WORKLOAD = registry_lib.scoped_workload(
    full=workload_lib.Workload(1, 2048),
    presubmit=workload_lib.Workload(
        model_helpers.SMOKE_BATCH_SIZE, model_helpers.SMOKE_SEQ_LEN
    ),
)

_PRESUBMIT_REASON = "30B model uses too much memory"


def _build(
    ctx: context_lib.Context, *, with_lm_head: bool
) -> tuple[torch.nn.Module, muse_glimmer_lib.Config, int, int]:
  """Builds the model of a benchmark.

  Args:
    ctx: The benchmark context, with its resolved workload.
    with_lm_head: Whether to build the model with its LM head and loss.

  Returns:
    The model, its configuration, and the batch size and sequence length of the
    workload.
  """
  workload = ctx.require_workload()
  seq_len = workload.require_seq_len()
  num_layers = (
      _SMOKE_NUM_LAYERS
      if model_helpers.is_presubmit_smoke(ctx)
      else _NUM_LAYERS
  )
  config = dataclasses.replace(
      muse_glimmer_lib.Config(), num_layers=num_layers, seq_len=seq_len
  )
  model = muse_glimmer_lib.build(
      config,
      ctx.device_kind.value,
      torch_device_ops.get_torch_dtype(ctx.dtype),
      with_lm_head=with_lm_head,
  )
  return model, config, workload.batch_size, seq_len


def _random_tokens(
    vocab_size: int, batch_size: int, seq_len: int, device: str, seed: int
) -> torch.Tensor:
  """Returns `[batch_size, seq_len]` random token ids on `device`."""
  return torch.randint(
      0,
      vocab_size,
      (batch_size, seq_len),
      dtype=torch.long,
      generator=torch.Generator().manual_seed(seed),
  ).to(device)


@registry_lib.register_benchmark(
    stepper=step_lib.StepperType.FORWARD,
    presubmit=registry_lib.PresubmitPolicy.CPU_SMOKE_ONLY,
    presubmit_reason=_PRESUBMIT_REASON,
    workload=_WORKLOAD,
)
def muse_glimmer_30b_vanilla_4_layers_forward(ctx: context_lib.Context):
  """Benchmark factory for vanilla Muse Glimmer (30B arch, 4 layers) forward."""
  model, config, batch_size, seq_len = _build(ctx, with_lm_head=False)
  model.eval()
  tokens = _random_tokens(
      config.vocab_size, batch_size, seq_len, ctx.device_kind.value, seed=1234
  )
  return model, (tokens,), {}


@registry_lib.register_benchmark(
    stepper=step_lib.StepperType.TRAINING,
    presubmit=registry_lib.PresubmitPolicy.CPU_SMOKE_ONLY,
    presubmit_reason=_PRESUBMIT_REASON,
    workload=_WORKLOAD,
)
def muse_glimmer_30b_vanilla_4_layers_training(ctx: context_lib.Context):
  """Benchmark factory for vanilla Muse Glimmer (30B arch, 4 layers) training.

  One step is the forward pass with the softcapped LM head, the next-token
  cross-entropy loss, the backward pass, and an AdamW step.

  Args:
    ctx: The benchmark context.
  """
  model, config, batch_size, seq_len = _build(ctx, with_lm_head=True)
  model.train()
  device = ctx.device_kind.value
  # Next-token prediction: the labels are the tokens shifted by one.
  sequence = _random_tokens(
      config.vocab_size, batch_size, seq_len + 1, device, seed=1234
  )
  tokens = sequence[:, :-1].contiguous()
  labels = sequence[:, 1:].contiguous()
  opt = torch.optim.AdamW(
      model.parameters(),
      lr=1e-4,
      capturable=True,
      fused=True,
  )
  return model, (tokens,), {"labels": labels}, opt
