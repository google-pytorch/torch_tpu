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

"""Public-API-only multi-chip SPMD UX test: Python compile -> Python & C++ serve."""

import os
import pathlib
import tempfile

from absl import app
from absl.testing import absltest
import torch
from torch import distributed as dist
from torch import nn
import torch_tpu  # noqa: F401
from tests.aot import aot_test_utils


class _TensorParallelMlp(nn.Module):
  """Minimal SPMD model using `@torch.tpu.distributed.spmd_safe`."""

  def __init__(self, features: int = 8):
    super().__init__()
    self.fc1 = nn.Linear(features, features, bias=False)
    self.fc2 = nn.Linear(features, features, bias=False)

  @torch.tpu.distributed.spmd_safe
  def forward(self, x: torch.Tensor) -> torch.Tensor:
    out = self.fc2(torch.relu(self.fc1(x)))
    dist.all_reduce(out)
    return out


def spmd_compile_and_verify_worker(work_dir: str) -> None:
  """Compiles a shared SPMD package with sharded weights and verifies Python load."""
  dist.init_process_group(backend="tpu_dist")
  try:
    rank = dist.get_rank()
    torch.manual_seed(100 + rank)
    model = _TensorParallelMlp().to("tpu:0").eval()
    x = torch.randn(4, 8, device="tpu:0")

    with torch.no_grad():
      expected = model(x)

    out_dir = pathlib.Path(work_dir)
    aot_test_utils.write_float32_bin(x, out_dir / f"input_rank{rank}.bin")
    aot_test_utils.write_float32_bin(
        expected, out_dir / f"expected_rank{rank}.bin"
    )

    exported = torch.export.export(model, (x,))
    pkg_dir = out_dir / "spmd_pkg"
    torch.tpu.compiler.aot_compile_and_package(
        exported,
        package_path=pkg_dir,
        options={"unpacked": True, "weights_mode": "sharded"},
    )

    if aot_test_utils.supports_aot_dir_load():
      compiled = torch._inductor.aoti_load_package(str(pkg_dir))
      actual = compiled(x)
      torch.testing.assert_close(  # TORCH_ASSERT_CLOSE_OK=Public-API-only UX showcase test.
          actual.cpu(), expected.cpu()
      )
  finally:
    dist.destroy_process_group()


class AotSpmdExampleTest(
    absltest.TestCase  # ABSLTEST_OK=Public-API-only example test with deterministic inputs.
):
  """Demonstrates multi-chip SPMD AOT compilation and C++ serving UX."""

  def test_spmd_compile_and_serve_in_python_and_cpp(self) -> None:
    demo_bin = aot_test_utils.get_demo_binary_path()
    self.assertTrue(demo_bin.exists(), f"Missing C++ binary: {demo_bin}")

    torch.tpu.distributed.set_tpu_launch_env()
    world_size = torch.accelerator.device_count()
    self.assertGreaterEqual(
        world_size,
        2,
        f"Expected multi-chip TPU with >= 2 devices, got {world_size}",
    )
    py_cmd = aot_test_utils.python_self_cmd()

    with tempfile.TemporaryDirectory() as tmpdir:
      work_dir = pathlib.Path(tmpdir)

      # Stage 1: SPMD AOT compilation + Python `aoti_load_package` verification.
      py_rcs = aot_test_utils.spawn_rank_processes(
          lambda _rank: py_cmd,
          world_size=world_size,
          extra_env={"_AOT_SPMD_UX_WORK_DIR": str(work_dir)},
      )
      self.assertLen(py_rcs, world_size)
      for rank, rc in enumerate(py_rcs):
        self.assertEqual(
            rc, 0, f"Python SPMD worker rank={rank} exited with {rc}"
        )

      # Stage 2: Launch `world_size` Python-free C++ serving processes on the
      # compiled shared SPMD package (`spmd_pkg` + per-rank weight shards).
      # Unpacked directory serving requires PyTorch >= 2.13.
      pkg_dir = work_dir / "spmd_pkg"
      self.assertTrue(
          (
              pkg_dir / "data" / "aotinductor" / "model" / "tpu_manifest.json"
          ).is_file()
      )
      if aot_test_utils.supports_aot_dir_load():
        cpp_rcs = aot_test_utils.spawn_rank_processes(
            lambda rank: [
                str(demo_bin),
                "spmd",
                str(pkg_dir),
                "4",
                "8",
                str(work_dir / f"input_rank{rank}.bin"),
                str(work_dir / f"expected_rank{rank}.bin"),
            ],
            world_size=world_size,
        )
        self.assertLen(cpp_rcs, world_size)
        for rank, rc in enumerate(cpp_rcs):
          self.assertEqual(
              rc, 0, f"C++ SPMD worker rank={rank} exited with {rc}"
          )


if __name__ == "__main__":
  if worker_dir := os.environ.get("_AOT_SPMD_UX_WORK_DIR"):
    app.run(lambda _: spmd_compile_and_verify_worker(worker_dir))
  else:
    absltest.main()
