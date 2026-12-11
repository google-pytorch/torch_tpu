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

"""Tests for the unique identifier of executables."""

from collections.abc import Callable, Sequence
import pickle
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch import distributed as dist
from torch_tpu._internal.compile import torch_tpu_compiled_executable
from torch_tpu._internal.utils import test_utils as utils
from torch_tpu._internal.distributed import multiprocessing
from tests import oss_utils
from tests.distributed import continuous_test_utils

# A layout splits the world into groups of ranks.
_Layout = Sequence[Sequence[int]]


def _neighbor_pairs(world_size: int) -> _Layout:
  """Returns (0, 1), (2, 3), ..."""
  return [(rank, rank + 1) for rank in range(0, world_size, 2)]


def _straight_pairs(world_size: int) -> _Layout:
  """Returns (0, 2), (1, 3), (4, 6), (5, 7), ..."""
  return [(rank, rank + 2) for rank in range(world_size) if rank % 4 < 2]


def _my_group(layout: _Layout) -> dist.ProcessGroup:
  """Creates every group of `layout` and returns the one holding this rank."""
  mine = None
  for ranks in layout:
    group = dist.new_group(ranks=list(ranks))
    if dist.get_rank() in ranks:
      mine = group
  return mine


def _run_compiled(
    fn: Callable[..., Any], *inputs: torch.Tensor
) -> tuple[Any, torch_tpu_compiled_executable.CompiledArtifact]:
  """Compiles and runs `fn`, and returns its results and its executable."""
  debugs = []
  compiled = torch.compile(
      fn,
      backend="tpu",
      fullgraph=True,
      # Do not read the executable from a cache.
      options={"serializable": False, "debug_callback": debugs.append},
  )
  results = compiled(*inputs)
  (debug,) = debugs
  (executable,) = debug.compiled_executables
  return results, executable


def _all_reduce(values: Sequence[float], layout: _Layout) -> list[float]:
  """Returns the `values` of the ranks after an all_reduce over `layout`."""
  sums = list(values)
  for group in layout:
    group_sum = sum(values[rank] for rank in group)
    for rank in group:
      sums[rank] = group_sum
  return sums


def _compile_and_run(
    layouts: Sequence[_Layout],
) -> torch_tpu_compiled_executable.CompiledArtifact:
  """Runs one all_reduce per layout and returns the executable."""
  rank = dist.get_rank()
  groups = [_my_group(layout) for layout in layouts]

  @torch.tpu.distributed.spmd_safe
  def forward(x: torch.Tensor) -> torch.Tensor:
    for group in groups:
      dist.all_reduce(x, group=group)
    return x

  res, executable = _run_compiled(
      forward, torch.full((4,), rank + 1.0, device="tpu")
  )

  values = [r + 1.0 for r in range(dist.get_world_size())]
  for layout in layouts:
    values = _all_reduce(values, layout)
  utils.assert_close(res.cpu(), torch.full((4,), values[rank]))
  return executable


def _identifier_of_every_rank(key: str, identifier: str) -> list[str]:
  """Returns the `identifier` that each rank passes, indexed by rank."""
  store = dist.distributed_c10d._get_default_store()
  store.set(f"{key}/{dist.get_rank()}", identifier)
  return [
      store.get(f"{key}/{rank}").decode()
      for rank in range(dist.get_world_size())
  ]


def run_ranks_of_one_group_have_the_same_identifier(
    make_layout: Callable[[int], _Layout],
) -> None:
  layout = make_layout(dist.get_world_size())
  executable = _compile_and_run([layout])
  identifiers = _identifier_of_every_rank(
      f"one_group/{make_layout.__name__}",
      executable.executable_unique_identifier(),
  )
  for group in layout:
    assert len({identifiers[rank] for rank in group}) == 1, identifiers


def run_ranks_of_a_tp_and_dp_program_have_the_same_identifier() -> None:
  rank = dist.get_rank()
  world_size = dist.get_world_size()
  tp_layout = _neighbor_pairs(world_size)
  # One rank of each pair.
  dp_layout = (range(0, world_size, 2), range(1, world_size, 2))
  tp_group = _my_group(tp_layout)
  dp_group = _my_group(dp_layout)

  @torch.tpu.distributed.spmd_safe
  def step(
      activations: torch.Tensor, gradients: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    dist.all_reduce(activations, group=tp_group)
    dist.all_reduce(gradients, group=dp_group)
    return activations, gradients

  (activations, gradients), executable = _run_compiled(
      step,
      torch.full((4,), rank + 1.0, device="tpu"),
      torch.full((4,), rank + 1.0, device="tpu"),
  )
  values = [r + 1.0 for r in range(world_size)]
  for result, layout in ((activations, tp_layout), (gradients, dp_layout)):
    utils.assert_close(
        result.cpu(), torch.full((4,), _all_reduce(values, layout)[rank])
    )

  identifiers = _identifier_of_every_rank(
      "tp_and_dp", executable.executable_unique_identifier()
  )
  assert len(set(identifiers)) == 1, identifiers


def run_order_of_layouts_changes_the_identifier() -> None:
  world_size = dist.get_world_size()
  straight_pairs = _straight_pairs(world_size)
  # (0, 3), (1, 2), (4, 7), (5, 6), ...
  crossed_pairs = []
  for first in range(0, world_size, 4):
    crossed_pairs += [(first, first + 3), (first + 1, first + 2)]
  straight_first = _compile_and_run([straight_pairs, crossed_pairs])
  crossed_first = _compile_and_run([crossed_pairs, straight_pairs])
  # The LLO fingerprints can be the same. The device assignments are not.
  assert (
      straight_first.executable_unique_identifier()
      != crossed_first.executable_unique_identifier()
  )


def run_layout_of_a_group_changes_the_identifier() -> None:
  world_size = dist.get_world_size()
  neighbor_pairs = _neighbor_pairs(world_size)
  # Two layouts that have the pair (0, 1).
  other_pairs = [(0, 1), (2, 4), (3, 6), (5, 7), *neighbor_pairs[4:]]
  world = (range(world_size),)
  of_neighbor_pairs = _compile_and_run([neighbor_pairs, world])
  of_other_pairs = _compile_and_run([other_pairs, world])
  assert (
      of_neighbor_pairs.executable_unique_identifier()
      != of_other_pairs.executable_unique_identifier()
  )


def run_reloaded_executable_has_the_same_identifier() -> None:
  layout = _neighbor_pairs(dist.get_world_size())
  (executable,) = _compile_and_run([layout]).compiled_executables
  reloaded = pickle.loads(pickle.dumps(executable))
  assert (
      reloaded.executable_unique_identifier()
      == executable.executable_unique_identifier()
  )


class ExecutableUniqueIdentifierTest(
    continuous_test_utils.TpuMultiProcContinuousTest
):

  @parameterized.named_parameters(
      ("neighbor_pairs", _neighbor_pairs),
      ("straight_pairs", _straight_pairs),
  )
  def test_ranks_of_one_group_have_the_same_identifier(
      self, make_layout: Callable[[int], _Layout]
  ) -> None:
    # TODO(b/593428437): Remove the skip when the minimum libtpu is >= 0.0.53.
    if (
        make_layout is _straight_pairs
        and oss_utils.is_oss()
        and (version := utils.libtpu_version()) is not None
        and version < (0, 0, 53)
    ):
      self.skipTest(
          "Requires libtpu >= 0.0.53. Older libtpu crashes when it loads a"
          " subslice executable from the tier-2 compilation cache, or rejects"
          " the multi-chip subslice of these pairs at compile time."
      )
    run_ranks_of_one_group_have_the_same_identifier(make_layout)

  def test_ranks_of_a_tp_and_dp_program_have_the_same_identifier(self) -> None:
    run_ranks_of_a_tp_and_dp_program_have_the_same_identifier()

  def test_order_of_layouts_changes_the_identifier(self) -> None:
    run_order_of_layouts_changes_the_identifier()

  def test_layout_of_a_group_changes_the_identifier(self) -> None:
    if self.world_size < 8:
      self.skipTest("Two layouts that share a pair need 8 ranks.")
    run_layout_of_a_group_changes_the_identifier()

  def test_reloaded_executable_has_the_same_identifier(self) -> None:
    run_reloaded_executable_has_the_same_identifier()


if __name__ == "__main__":
  multiprocessing.handle_test_main(absltest.main)
