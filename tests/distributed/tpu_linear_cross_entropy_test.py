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

"""Distributed tests for torch.tpu.ops.linear_cross_entropy."""

import copy

from absl.testing import absltest
import torch
from torch import distributed as dist
from torch import nn
from torch import optim
from torch.distributed import fsdp
import torch.distributed.tensor as dt
from torch_tpu._internal.utils import test_utils as utils
from examples.fsdp import simple_fsdp
from torch_tpu._internal.distributed import multiprocessing
from tests.distributed import continuous_test_utils

BATCH_SIZE = 4
SEQ_LEN = 8
DIM = 32
VOCAB_SIZE = 64
LR = 0.05
NUM_STEPS = 2
RANDOM_SEED = 42


class ToyLMHeadModel(nn.Module):
  """Two-layer trunk plus LM head calling torch.tpu.ops.linear_cross_entropy."""

  def __init__(self, dim: int, vocab_size: int):
    super().__init__()
    self.trunk = nn.Linear(dim, dim, bias=False)
    self.lm_head = nn.Linear(dim, vocab_size)

  def forward(self, x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    loss, entropy, lse = torch.tpu.ops.linear_cross_entropy(
        torch.relu(self.trunk(x)),
        self.lm_head.weight,
        target,
        bias=self.lm_head.bias,
        temperature=0.7,
        logit_softcap=30.0,
        return_entropy=True,
        return_lse=True,
        chunk_size=8,
    )
    return loss.mean() - 0.01 * entropy.mean() + 1e-4 * lse.square().mean()


class DistributedTpuLinearCrossEntropyTest(
    continuous_test_utils.TpuMultiProcContinuousTest
):

  @property
  def world_size(self) -> int:
    return 8

  def test_simple_fsdp_vs_fsdp2_vs_unsharded_parity(self) -> None:
    """Verifies compiled SimpleFSDP, FSDP2, and unsharded training parity."""
    mesh = dt.init_device_mesh(
        "tpu", (self.world_size,), mesh_dim_names=("fsdp",)
    )
    torch.manual_seed(RANDOM_SEED)
    base_model = ToyLMHeadModel(DIM, VOCAB_SIZE).to("tpu")
    x_all = torch.randn(self.world_size, BATCH_SIZE, SEQ_LEN, DIM) * 0.25
    t_all = torch.randint(
        0, VOCAB_SIZE, (self.world_size, BATCH_SIZE, SEQ_LEN), dtype=torch.int64
    )
    x_rank = x_all[self.rank].to("tpu")
    t_rank = t_all[self.rank].to("tpu")

    # 1. Unsharded data-parallel reference (explicit gradient all-reduce avg).
    ref_model = copy.deepcopy(base_model)
    ref_opt = optim.SGD(ref_model.parameters(), lr=LR)

    # 2. FSDPv2 (`fully_shard`) reference.
    fsdp2_model = copy.deepcopy(base_model)
    fsdp.fully_shard(fsdp2_model.trunk, mesh=mesh)
    fsdp.fully_shard(fsdp2_model, mesh=mesh)
    fsdp2_opt = optim.SGD(fsdp2_model.parameters(), lr=LR)

    # 3. Compiled SimpleFSDP (`full_dtensor=False`, `to_local`).
    simple_model = simple_fsdp.data_parallel(
        copy.deepcopy(base_model),
        device_mesh=mesh,
        mode="fully_shard",
    )
    simple_opt = optim.SGD(simple_model.parameters(), lr=LR)
    compiled_simple = torch.compile(simple_model, backend="tpu", fullgraph=True)

    for _ in range(NUM_STEPS):
      ref_opt.zero_grad()
      ref_loss = ref_model(x_rank, t_rank)
      ref_loss.backward()
      for param in ref_model.parameters():
        dist.all_reduce(param.grad, op=dist.ReduceOp.AVG)
      ref_opt.step()

      fsdp2_opt.zero_grad()
      fsdp2_loss = fsdp2_model(x_rank, t_rank)
      fsdp2_loss.backward()
      fsdp2_opt.step()

      simple_opt.zero_grad()
      simple_loss = compiled_simple(x_rank, t_rank)
      (simple_loss / self.world_size).backward()
      simple_opt.step()

      ref_cpu = ref_loss.detach().cpu()
      for loss in (fsdp2_loss, simple_loss):
        utils.assert_close(loss.detach().cpu(), ref_cpu, rtol=2e-2, atol=2e-2)

  def test_spmd_safe_compiled_all_reduce(self) -> None:
    """Verifies @torch.tpu.distributed.spmd_safe with fullgraph compile."""
    torch.manual_seed(RANDOM_SEED + 1)
    x_all = torch.randn(self.world_size, BATCH_SIZE, DIM) * 0.25
    w_rank = (
        (torch.randn(VOCAB_SIZE, DIM) * 0.25).to("tpu").requires_grad_(True)
    )
    t_all = torch.randint(0, VOCAB_SIZE, (self.world_size, BATCH_SIZE))

    @torch.tpu.distributed.spmd_safe
    def step_fn(x_in, w_in, t_in):
      ce, ent, _ = torch.tpu.ops.linear_cross_entropy(
          x_in,
          w_in,
          t_in,
          temperature=0.8,
          return_entropy=True,
          chunk_size=2,
      )
      local_loss = ce.mean() - 0.05 * ent.mean()
      dist.all_reduce(local_loss, op=dist.ReduceOp.AVG)
      return local_loss

    compiled = torch.compile(step_fn, backend="tpu", fullgraph=True)
    x_rank = x_all[self.rank].to("tpu").requires_grad_(True)
    t_rank = t_all[self.rank].to("tpu")

    loss = compiled(x_rank, w_rank, t_rank)
    loss.backward()

    # Every rank must see identical all-reduced loss and finite grads.
    gathered = [torch.empty_like(loss) for _ in range(self.world_size)]
    dist.all_gather(gathered, loss.detach())
    for rank_loss in gathered:
      utils.assert_close(
          rank_loss.cpu(), loss.detach().cpu(), rtol=1e-4, atol=1e-4
      )
    self.assertTrue(torch.isfinite(x_rank.grad.cpu()).all())
    self.assertTrue(torch.isfinite(w_rank.grad.cpu()).all())


if __name__ == "__main__":
  multiprocessing.handle_test_main(absltest.main)
