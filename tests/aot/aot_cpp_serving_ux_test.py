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

"""Public-API-only UX test: Python AOT compile -> Python-free C++ TPU serving."""

import os
import pathlib
import subprocess
import tempfile

from absl import app
from absl.testing import absltest
import torch
from torch import nn
import torch_tpu  # noqa: F401
from tests.aot import aot_test_utils


class _TwoLayerMlp(nn.Module):
  """Two-layer feed-forward network exported to `.pt2` for C++ serving."""

  def __init__(self, features: int = 8, hidden: int = 16):
    super().__init__()
    self.fc1 = nn.Linear(features, hidden)
    self.fc2 = nn.Linear(hidden, features)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.fc2(torch.nn.functional.gelu(self.fc1(x)))


def _run_compile_worker(work_dir: pathlib.Path) -> None:
  """Exports, compiles, and packages `mlp.pt2` in a dedicated Python job."""
  torch.manual_seed(0)
  model = _TwoLayerMlp().to("tpu:0").eval()
  x = torch.randn(4, 8, device="tpu:0")

  with torch.no_grad():
    expected = model(x)

  exported = torch.export.export(model, (x,))
  torch.tpu.compiler.aot_compile_and_package(
      exported, package_path=work_dir / "mlp.pt2"
  )

  new_fc2_weight = torch.randn_like(model.fc2.weight)
  with torch.no_grad():
    model.fc2.weight.copy_(new_fc2_weight)
    expected_updated = model(x)

  aot_test_utils.write_float32_bin(x, work_dir / "input.bin")
  aot_test_utils.write_float32_bin(expected, work_dir / "expected.bin")
  aot_test_utils.write_float32_bin(
      new_fc2_weight, work_dir / "new_fc2_weight.bin"
  )
  aot_test_utils.write_float32_bin(
      expected_updated, work_dir / "expected_updated.bin"
  )


class AotCppServingUxTest(
    absltest.TestCase  # ABSLTEST_OK=Public-API-only UX showcase test with deterministic inputs.
):
  """Verifies Python packaging handing off to a standalone C++ serving binary."""

  def test_python_package_served_by_cpp_binary(self) -> None:
    demo_bin = aot_test_utils.get_demo_binary_path()
    self.assertTrue(demo_bin.exists(), f"Missing C++ binary: {demo_bin}")

    with tempfile.TemporaryDirectory() as tmpdir:
      work_dir = pathlib.Path(tmpdir)

      # Step 1: Compile and package in a child Python process so this
      # orchestrator never acquires the TPU device.
      compile_env = os.environ.copy()
      compile_env["_AOT_UX_COMPILE_DIR"] = str(work_dir)
      subprocess.run(
          aot_test_utils.python_self_cmd(),
          env=compile_env,
          check=True,
          timeout=300,
      )

      # Step 2: Load and execute `mlp.pt2` + weight hot-swap in pure C++
      # (custom TPU AOT runner factory requires PyTorch >= 2.12).
      self.assertTrue((work_dir / "mlp.pt2").is_file())
      if aot_test_utils.supports_aot_zip_load():
        subprocess.run(
            [
                str(demo_bin),
                "single",
                str(work_dir / "mlp.pt2"),
                "4",
                "8",
                str(work_dir / "input.bin"),
                str(work_dir / "expected.bin"),
                "fc2.weight",
                "8",
                "16",
                str(work_dir / "new_fc2_weight.bin"),
                str(work_dir / "expected_updated.bin"),
            ],
            check=True,
            timeout=300,
        )


if __name__ == "__main__":
  if compile_dir := os.environ.get("_AOT_UX_COMPILE_DIR"):
    app.run(lambda _: _run_compile_worker(pathlib.Path(compile_dir)))
  else:
    absltest.main()
