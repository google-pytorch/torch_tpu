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

"""Public-API-only multi-chip SPMD UX test: 1 CPU compile -> N TPU C++ serve."""

import math
import pathlib
import tempfile

from absl.testing import absltest
import torch
from torch import distributed as dist
from torch import nn
import torch_tpu  # noqa: F401
from tests.aot import aot_test_utils


class _TensorParallelMlp(nn.Module):
  """Minimal SPMD model compiled once offline with `meta` tensors."""

  def __init__(self, features: int = 8):
    super().__init__()
    self.fc1 = nn.Linear(features, features, bias=False)
    self.fc2 = nn.Linear(features, features, bias=False)

  @torch.tpu.distributed.spmd_safe
  def forward(self, x: torch.Tensor) -> torch.Tensor:
    out = self.fc2(torch.relu(self.fc1(x)))
    dist.all_reduce(out)
    return out


class AotSpmdDevicelessUxTest(
    absltest.TestCase  # ABSLTEST_OK=Public-API-only UX showcase test with deterministic inputs.
):
  """Demonstrates single-process offline SPMD compilation -> multi-chip C++ serving."""

  def test_deviceless_spmd_compile_and_serve_in_cpp(self) -> None:
    demo_bin = aot_test_utils.get_demo_binary_path()
    self.assertTrue(demo_bin.exists(), f"Missing C++ binary: {demo_bin}")

    self.assertFalse(torch.tpu.is_initialized())
    props = torch.tpu.get_device_properties()
    topo_dims = props.topology()
    world_size = math.prod(topo_dims)
    self.assertGreaterEqual(world_size, 2)
    dims = "x".join(map(str, topo_dims))
    target_topology = f"{props.name}:{dims}"
    self.assertFalse(torch.tpu.is_initialized())

    with tempfile.TemporaryDirectory() as tmpdir:
      work_dir = pathlib.Path(tmpdir)
      pkg_dir = work_dir / "spmd_deviceless_pkg"

      # Step 1: Compile ONCE on CPU in this parent process using zero-RAM
      # `meta` tensors and a fake process group (zero TPU initialization).
      dist.init_process_group(
          backend="fake",
          store=dist.HashStore(),
          rank=0,
          world_size=world_size,
      )
      try:
        with torch.device("meta"):
          meta_model = _TensorParallelMlp().eval()
          meta_x = torch.empty(4, 8)
          exported = torch.export.export(meta_model, (meta_x,))

        torch.tpu.compiler.aot_compile_and_package(
            exported,
            package_path=pkg_dir,
            options={
                "target_topology": target_topology,
                "weights_mode": "external",
                "compat_policy": "fail_closed",
                "unpacked": True,
            },
        )
      finally:
        dist.destroy_process_group()
      self.assertFalse(torch.tpu.is_initialized())

      # Generate per-rank CPU inputs, weights, and exact reduced reference.
      per_rank_partials: list[torch.Tensor] = []
      for rank in range(world_size):
        torch.default_generator.manual_seed(200 + rank)
        cpu_model = _TensorParallelMlp().eval()
        cpu_x = torch.randn(4, 8)
        with torch.no_grad():
          partial = cpu_model.fc2(torch.relu(cpu_model.fc1(cpu_x)))
        per_rank_partials.append(partial)
        aot_test_utils.write_float32_bin(
            cpu_x, work_dir / f"input_rank{rank}.bin"
        )
        aot_test_utils.write_float32_bin(
            cpu_model.fc1.weight, work_dir / f"fc1_rank{rank}.bin"
        )
        aot_test_utils.write_float32_bin(
            cpu_model.fc2.weight, work_dir / f"fc2_rank{rank}.bin"
        )

      expected_reduced = torch.stack(per_rank_partials, dim=0).sum(dim=0)
      for rank in range(world_size):
        aot_test_utils.write_float32_bin(
            expected_reduced, work_dir / f"expected_rank{rank}.bin"
        )

      # Step 2: Configure multi-chip TPU launch env and verify all `world_size`
      # Python-free C++ workers serve the deviceless package fail-closed with
      # per-rank external weights when unpacked directory loading is supported.
      if not aot_test_utils.supports_aot_dir_load():
        return
      torch.tpu.distributed.set_tpu_launch_env()
      self.assertFalse(torch.tpu.is_initialized())

      cpp_rcs = aot_test_utils.spawn_rank_processes(
          lambda rank: [
              str(demo_bin),
              "spmd",
              str(pkg_dir),
              "4",
              "8",
              str(work_dir / f"input_rank{rank}.bin"),
              str(work_dir / f"expected_rank{rank}.bin"),
              "fc1.weight",
              "8",
              "8",
              str(work_dir / f"fc1_rank{rank}.bin"),
              "fc2.weight",
              "8",
              "8",
              str(work_dir / f"fc2_rank{rank}.bin"),
          ],
          world_size=world_size,
      )
      self.assertLen(cpp_rcs, world_size)
      for rank, rc in enumerate(cpp_rcs):
        self.assertEqual(rc, 0, f"C++ SPMD worker rank={rank} exited with {rc}")


if __name__ == "__main__":
  absltest.main()
