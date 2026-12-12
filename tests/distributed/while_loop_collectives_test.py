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

"""Tests collectives and Pallas kernels inside torch.while_loop.

Verifies that torch.while_loop resolves and forwards DeviceAssignment across
cond_fn and body_fn so world collectives, subgroup collectives, distributed EOS
conditions, and permuted-mesh Pallas kernels run with accurate device ordering
on multi-core-per-chip TPU v7x topologies.
"""

from collections.abc import Sequence

from absl.testing import absltest
import jax
from jax import numpy as jnp
from jax.experimental import pallas as pl
import torch
from torch import distributed as dist
from torch.distributed import _functional_collectives as funcol
from torch_tpu._internal import execution_mode
from torch_tpu._internal import pallas
from torch_tpu._internal.utils import test_utils as utils
from torch_tpu._internal.distributed import multiprocessing
from tests.distributed import continuous_test_utils

P = jax.sharding.PartitionSpec

# Each column holds one core of each two-core chip, so on v7x the group rank
# order differs from the hardware device order.
_COLUMNS = ((0, 2, 4, 6), (1, 3, 5, 7))

_ROWS = 8
_COLS = 128


def _build_axis_index_add_pallas_op(mesh: jax.sharding.Mesh, op_name: str):
  """Builds a Pallas shard_map kernel that adds `lax.axis_index('ep')`."""

  def body(x_ref, o_ref):
    axis_idx = jax.lax.axis_index("ep").astype(jnp.int32)
    o_ref[0] = x_ref[0] + axis_idx

  kernel = pl.pallas_call(
      body,
      out_shape=jax.ShapeDtypeStruct((1, _ROWS, _COLS), jnp.int32),
  )

  def fn(x: jax.Array) -> jax.Array:
    return jax.shard_map(
        kernel,
        mesh=mesh,
        in_specs=(P("ep"),),
        out_specs=P("ep"),
        check_vma=False,
    )(x)

  return pallas.jax_op(
      op_name,
      fn,
      mesh=mesh,
      input_partition_specs=[P("ep")],
      output_partition_specs=[P("ep")],
  )


class WhileLoopCollectivesTest(
    continuous_test_utils.TpuMultiProcContinuousTest
):

  world_size = 8

  def _assert_while_loop_all_gather(
      self,
      group: dist.ProcessGroup,
      expected_ranks: Sequence[int],
      *,
      compiled: bool = True,
  ) -> None:
    """Asserts while_loop all-gathers over `group` follow `expected_ranks`."""
    steps = 3

    def run(init_i: torch.Tensor, init_acc: torch.Tensor, val: torch.Tensor):
      def cond_fn(i: torch.Tensor, acc: torch.Tensor):
        del acc
        return i < steps

      def body_fn(i: torch.Tensor, acc: torch.Tensor):
        gathered = funcol.all_gather_tensor(val, 0, group)
        return i + 1, acc + gathered

      return torch.while_loop(cond_fn, body_fn, (init_i, init_acc))

    init_i = torch.tensor(0, dtype=torch.int32, device="tpu")
    init_acc = torch.zeros((len(expected_ranks),), device="tpu")
    val = torch.full((1,), float(self.rank), device="tpu")

    if compiled:
      debugs = []
      compiled_fn = torch.compile(
          run,
          backend="tpu",
          fullgraph=True,
          dynamic=False,
          options={"serializable": False, "debug_callback": debugs.append},
      )
      out_i, out_acc = compiled_fn(init_i, init_acc, val)
      mlir = "\n".join(
          "\n".join(debug.stablehlo_forward_text) for debug in debugs
      )
      self.assertIn("stablehlo.while", mlir)
    else:
      with execution_mode.set_eager_mode(execution_mode.EagerMode.DEFER_NEVER):
        out_i, out_acc = run(init_i, init_acc, val)

    expected = steps * torch.tensor(expected_ranks, dtype=torch.float32)
    utils.assert_close(out_i.cpu(), torch.tensor(steps, dtype=torch.int32))
    utils.assert_close(out_acc.cpu(), expected)

  def test_while_loop_gathers_in_world_rank_order(self) -> None:
    """World all-gather inside while_loop gathers blocks in world rank order."""
    for compiled in (False, True):
      self._assert_while_loop_all_gather(
          dist.group.WORLD, list(range(self.world_size)), compiled=compiled
      )

  def test_while_loop_gathers_in_group_rank_order(self) -> None:
    """Subgroup all-gather inside while_loop gathers in group rank order."""
    groups = [dist.new_group(ranks=list(ranks)) for ranks in _COLUMNS]
    my_ranks = next(ranks for ranks in _COLUMNS if self.rank in ranks)
    col_group = groups[_COLUMNS.index(my_ranks)]
    self._assert_while_loop_all_gather(col_group, my_ranks, compiled=False)
    self._assert_while_loop_all_gather(col_group, my_ranks, compiled=True)

  def test_while_loop_eos_cond_anchors_subgroup_body(self) -> None:
    """World EOS cond_fn resolves and tiles a subgroup all_gather in body_fn."""
    groups = [dist.new_group(ranks=list(ranks)) for ranks in _COLUMNS]
    my_ranks = next(ranks for ranks in _COLUMNS if self.rank in ranks)
    col_group = groups[_COLUMNS.index(my_ranks)]
    # Even column [0, 2, 4, 6] has max target 3 while odd column [1, 3, 5, 7]
    # has max target 4, so WORLD reduction in cond_fn yields 4 steps across all
    # ranks (distinguishing WORLD reduction from column-local reduction).
    local_target = 1 + (self.rank % 4)
    expected_steps = 4

    @torch.tpu.distributed.spmd_safe
    def run(
        init_step: torch.Tensor,
        init_col_acc: torch.Tensor,
        target: torch.Tensor,
        rank_val: torch.Tensor,
    ):
      def cond_fn(step: torch.Tensor, col_acc: torch.Tensor):
        del col_acc
        local_active = (step < target).to(torch.int32)
        any_active = funcol.all_reduce(local_active, "max", dist.group.WORLD)
        return any_active > 0

      def body_fn(step: torch.Tensor, col_acc: torch.Tensor):
        col_g = funcol.all_gather_tensor(rank_val, 0, col_group)
        return step + 1, col_acc + col_g

      return torch.while_loop(cond_fn, body_fn, (init_step, init_col_acc))

    init_step = torch.tensor(0, dtype=torch.int32, device="tpu")
    init_col_acc = torch.zeros((len(my_ranks),), device="tpu")
    target = torch.tensor(local_target, dtype=torch.int32, device="tpu")
    rank_val = torch.full((1,), float(self.rank), device="tpu")
    expected_col = expected_steps * torch.tensor(my_ranks, dtype=torch.float32)

    with execution_mode.set_eager_mode(execution_mode.EagerMode.DEFER_NEVER):
      e_step, e_col = run(init_step, init_col_acc, target, rank_val)
    utils.assert_close(
        e_step.cpu(), torch.tensor(expected_steps, dtype=torch.int32)
    )
    utils.assert_close(e_col.cpu(), expected_col)

    debugs = []
    compiled = torch.compile(
        run,
        backend="tpu",
        fullgraph=True,
        dynamic=False,
        options={"serializable": False, "debug_callback": debugs.append},
    )
    c_step, c_col = compiled(init_step, init_col_acc, target, rank_val)
    mlir = "\n".join(
        "\n".join(debug.stablehlo_forward_text) for debug in debugs
    )
    self.assertIn("stablehlo.while", mlir)
    utils.assert_close(
        c_step.cpu(), torch.tensor(expected_steps, dtype=torch.int32)
    )
    utils.assert_close(c_col.cpu(), expected_col)

  def test_while_loop_distributed_eos_early_exit(self) -> None:
    """All ranks synchronize loop exit via all_reduce(MAX) in cond_fn."""
    local_target = 1 + (self.rank % 4)
    expected_steps = 4
    world_sum_per_step = float(sum(range(self.world_size)))

    @torch.tpu.distributed.spmd_safe
    def run(
        init_step: torch.Tensor,
        init_acc: torch.Tensor,
        target: torch.Tensor,
        rank_val: torch.Tensor,
    ):
      def cond_fn(step: torch.Tensor, acc: torch.Tensor):
        del acc
        local_active = (step < target).to(torch.int32)
        any_active = funcol.all_reduce(local_active, "max", dist.group.WORLD)
        return any_active > 0

      def body_fn(step: torch.Tensor, acc: torch.Tensor):
        reduced = funcol.all_reduce(rank_val, "sum", dist.group.WORLD)
        return step + 1, acc + reduced

      return torch.while_loop(cond_fn, body_fn, (init_step, init_acc))

    init_step = torch.tensor(0, dtype=torch.int32, device="tpu")
    init_acc = torch.zeros((4,), dtype=torch.float32, device="tpu")
    target = torch.tensor(local_target, dtype=torch.int32, device="tpu")
    rank_val = torch.full((4,), float(self.rank), device="tpu")

    # Strict eager mode.
    with execution_mode.set_eager_mode(execution_mode.EagerMode.DEFER_NEVER):
      eager_step, eager_acc = run(init_step, init_acc, target, rank_val)
    utils.assert_close(
        eager_step.cpu(), torch.tensor(expected_steps, dtype=torch.int32)
    )
    utils.assert_close(
        eager_acc.cpu(),
        torch.full((4,), expected_steps * world_sum_per_step),
    )

    # Compiled mode with single fused stablehlo.while.
    debugs = []
    compiled = torch.compile(
        run,
        backend="tpu",
        fullgraph=True,
        dynamic=False,
        options={"serializable": False, "debug_callback": debugs.append},
    )
    comp_step, comp_acc = compiled(init_step, init_acc, target, rank_val)
    mlir = "\n".join(
        "\n".join(debug.stablehlo_forward_text) for debug in debugs
    )
    self.assertIn("stablehlo.while", mlir)
    utils.assert_close(
        comp_step.cpu(), torch.tensor(expected_steps, dtype=torch.int32)
    )
    utils.assert_close(
        comp_acc.cpu(),
        torch.full((4,), expected_steps * world_sum_per_step),
    )

  def test_while_loop_permuted_pallas_mesh_with_cond_and_body_collectives(
      self,
  ) -> None:
    """Permuted Pallas mesh in body_fn anchors order-sensitive cond & body ops."""
    base_mesh = torch.tpu.pallas.get_pallas_mesh(axis_names=("ep",))
    # Reversing device order ensures a permuted DeviceAssignment relative to
    # PyTorch world rank order, so rank r sits at EP axis_index (world-1-r).
    permuted_mesh = jax.sharding.Mesh(
        base_mesh.devices[::-1], axis_names=("ep",)
    )
    pallas_add_axis = _build_axis_index_add_pallas_op(
        permuted_mesh, "while_loop_dist::permuted_ep_add"
    )

    local_target = 1 + (self.rank % 3)
    expected_steps = 3
    expected_ep_index = self.world_size - 1 - self.rank

    @torch.tpu.distributed.spmd_safe
    def run(
        init_step: torch.Tensor,
        init_tile: torch.Tensor,
        init_gathered: torch.Tensor,
        target: torch.Tensor,
        rank_val: torch.Tensor,
    ):
      def cond_fn(
          step: torch.Tensor, tile: torch.Tensor, gathered: torch.Tensor
      ):
        del tile, gathered
        local_active = (step < target).to(torch.int32)
        any_active = funcol.all_reduce(local_active, "max", dist.group.WORLD)
        # Order-sensitive collective in cond_fn: if BuildWhileLoop failed to
        # rewrite cond_fn's WORLD collective to the Pallas anchor, the gathered
        # ranks would arrive reversed ([7..0] != [0..7]) and exit at 0 steps.
        cond_gathered = funcol.all_gather_tensor(rank_val, 0, dist.group.WORLD)
        order_matches = torch.all(cond_gathered == expected_world)
        return (any_active > 0) & order_matches

      def body_fn(
          step: torch.Tensor, tile: torch.Tensor, gathered: torch.Tensor
      ):
        next_tile = pallas_add_axis(tile)
        # World all_gather must still follow PyTorch world rank order [0..7]
        # even though the module's DeviceAssignment is anchored by the
        # reversed Pallas EP mesh.
        step_gathered = funcol.all_gather_tensor(rank_val, 0, dist.group.WORLD)
        return step + 1, next_tile, gathered + step_gathered

      return torch.while_loop(
          cond_fn, body_fn, (init_step, init_tile, init_gathered)
      )

    init_step = torch.tensor(0, dtype=torch.int32, device="tpu")
    init_tile = torch.full(
        (1, _ROWS, _COLS), self.rank * 10, dtype=torch.int32, device="tpu"
    )
    init_gathered = torch.zeros(
        (self.world_size,), dtype=torch.float32, device="tpu"
    )
    target = torch.tensor(local_target, dtype=torch.int32, device="tpu")
    rank_val = torch.full((1,), float(self.rank), device="tpu")
    expected_world = torch.arange(
        self.world_size, dtype=torch.float32, device="tpu"
    )
    expected_tile = torch.full(
        (1, _ROWS, _COLS),
        self.rank * 10 + expected_steps * expected_ep_index,
        dtype=torch.int32,
    )
    expected_gathered = expected_steps * torch.arange(
        self.world_size, dtype=torch.float32
    )

    # Strict eager mode.
    with execution_mode.set_eager_mode(execution_mode.EagerMode.DEFER_NEVER):
      e_step, e_tile, e_gathered = run(
          init_step, init_tile, init_gathered, target, rank_val
      )
    utils.assert_close(
        e_step.cpu(), torch.tensor(expected_steps, dtype=torch.int32)
    )
    utils.assert_close(e_tile.cpu(), expected_tile)
    utils.assert_close(e_gathered.cpu(), expected_gathered)

    # Compiled mode.
    debugs = []
    compiled = torch.compile(
        run,
        backend="tpu",
        fullgraph=True,
        dynamic=False,
        options={"serializable": False, "debug_callback": debugs.append},
    )
    out_step, out_tile, out_gathered = compiled(
        init_step, init_tile, init_gathered, target, rank_val
    )

    mlir = "\n".join(
        "\n".join(debug.stablehlo_forward_text) for debug in debugs
    )
    self.assertIn("stablehlo.while", mlir)

    utils.assert_close(
        out_step.cpu(), torch.tensor(expected_steps, dtype=torch.int32)
    )
    utils.assert_close(out_tile.cpu(), expected_tile)
    utils.assert_close(out_gathered.cpu(), expected_gathered)

  def test_while_loop_nested_mixed_subgroup_and_world_collectives(self) -> None:
    """Nested while_loop reconciles subgroup outer and world inner groups."""
    groups = [dist.new_group(ranks=list(ranks)) for ranks in _COLUMNS]
    my_ranks = next(ranks for ranks in _COLUMNS if self.rank in ranks)
    col_group = groups[_COLUMNS.index(my_ranks)]

    outer_steps = 2
    inner_steps = 2

    @torch.tpu.distributed.spmd_safe
    def run(
        init_i: torch.Tensor,
        init_col_acc: torch.Tensor,
        init_world_acc: torch.Tensor,
        rank_val: torch.Tensor,
    ):
      def outer_cond(
          i: torch.Tensor, col_acc: torch.Tensor, world_acc: torch.Tensor
      ):
        del col_acc, world_acc
        return i < outer_steps

      def outer_body(
          i: torch.Tensor, col_acc: torch.Tensor, world_acc: torch.Tensor
      ):
        col_g = funcol.all_gather_tensor(rank_val, 0, col_group)

        def inner_cond(j: torch.Tensor, acc: torch.Tensor):
          del acc
          return j < inner_steps

        def inner_body(j: torch.Tensor, acc: torch.Tensor):
          world_g = funcol.all_gather_tensor(rank_val, 0, dist.group.WORLD)
          return j + 1, acc + world_g

        init_j = torch.zeros((), dtype=torch.int32, device=i.device)
        _, next_world_acc = torch.while_loop(
            inner_cond, inner_body, (init_j, world_acc)
        )
        return i + 1, col_acc + col_g, next_world_acc

      return torch.while_loop(
          outer_cond, outer_body, (init_i, init_col_acc, init_world_acc)
      )

    init_i = torch.tensor(0, dtype=torch.int32, device="tpu")
    init_col_acc = torch.zeros((len(my_ranks),), device="tpu")
    init_world_acc = torch.zeros((self.world_size,), device="tpu")
    rank_val = torch.full((1,), float(self.rank), device="tpu")
    expected_col = outer_steps * torch.tensor(my_ranks, dtype=torch.float32)
    expected_world = (outer_steps * inner_steps) * torch.arange(
        self.world_size, dtype=torch.float32
    )

    with execution_mode.set_eager_mode(execution_mode.EagerMode.DEFER_NEVER):
      e_i, e_col_acc, e_world_acc = run(
          init_i, init_col_acc, init_world_acc, rank_val
      )
    utils.assert_close(e_i.cpu(), torch.tensor(outer_steps, dtype=torch.int32))
    utils.assert_close(e_col_acc.cpu(), expected_col)
    utils.assert_close(e_world_acc.cpu(), expected_world)

    debugs = []
    compiled = torch.compile(
        run,
        backend="tpu",
        fullgraph=True,
        dynamic=False,
        options={"serializable": False, "debug_callback": debugs.append},
    )
    out_i, out_col_acc, out_world_acc = compiled(
        init_i, init_col_acc, init_world_acc, rank_val
    )
    mlir = "\n".join(
        "\n".join(debug.stablehlo_forward_text) for debug in debugs
    )
    self.assertGreaterEqual(mlir.count("stablehlo.while"), 2)

    utils.assert_close(
        out_i.cpu(), torch.tensor(outer_steps, dtype=torch.int32)
    )
    utils.assert_close(out_col_acc.cpu(), expected_col)
    utils.assert_close(out_world_acc.cpu(), expected_world)


if __name__ == "__main__":
  multiprocessing.handle_test_main(absltest.main)
