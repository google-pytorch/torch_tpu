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

"""Public-API-only 1-chip UX test: deviceless CPU compile -> live TPU serve."""

import array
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
  """Feed-forward network compiled offline on CPU and served on TPU."""

  def __init__(self, features: int = 8, hidden: int = 16):
    super().__init__()
    self.fc1 = nn.Linear(features, hidden)
    self.fc2 = nn.Linear(hidden, features)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.fc2(torch.nn.functional.gelu(self.fc1(x)))


class _WhileLoopFactoryModel(nn.Module):
  """While-loop model with CPU factory ops inside body."""

  def forward(self, step: torch.Tensor, acc: torch.Tensor) -> torch.Tensor:
    def cond_fn(i: torch.Tensor, _state: torch.Tensor) -> torch.Tensor:
      return i < 4

    def body_fn(
        i: torch.Tensor, state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
      delta = torch.ones(state.shape, dtype=state.dtype, device=state.device)
      return i + 1, state + delta

    _, final_acc = torch.ops.higher_order.while_loop(
        cond_fn, body_fn, (step, acc), ()
    )
    return final_acc


def _read_float32_bin(
    path: pathlib.Path, shape: tuple[int, ...]
) -> torch.Tensor:
  vals = array.array("f")
  vals.frombytes(path.read_bytes())
  return torch.tensor(list(vals), dtype=torch.float32).reshape(shape)


_DEVICELESS_COMPILE_DIR_ENV = "TORCH_TPU_DEVICELESS_UX_COMPILE_DIR"


def _single_device_target_topology() -> str:
  props = torch.tpu.get_device_properties()
  dims = "1x1x1x1" if props.devices_per_chip > 1 else "1x1"
  return f"{props.name}:{dims}"


def _run_deviceless_compile_worker(work_dir: pathlib.Path) -> None:
  """Exports on CPU and compiles offline without initializing TPU hardware."""
  if torch.tpu.is_initialized():
    raise RuntimeError("expected TPU runtime to remain uninitialized")
  target_topology = _single_device_target_topology()
  if torch.tpu.is_initialized():
    raise RuntimeError("expected TPU runtime to remain uninitialized")

  torch.default_generator.manual_seed(0)
  model = _TwoLayerMlp().eval()
  x = torch.randn(4, 8)
  with torch.no_grad():
    expected = model(x)

  exported = torch.export.export(model, (x,))
  torch.tpu.compiler.aot_compile_and_package(
      exported,
      package_path=work_dir / "mlp_deviceless.pt2",
      options={
          "target_topology": target_topology,
          "compat_policy": "fail_closed",
      },
  )
  if torch.tpu.is_initialized():
    raise RuntimeError("expected TPU runtime to remain uninitialized")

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


class AotDevicelessTpuUxTest(
    absltest.TestCase  # ABSLTEST_OK=Public-API-only UX showcase test with deterministic inputs.
):
  """Demonstrates deviceless CPU compilation served fail-closed on live TPU."""

  def test_deviceless_package_served_in_cpp_and_python(self) -> None:
    demo_bin = aot_test_utils.get_demo_binary_path()
    self.assertTrue(demo_bin.exists(), f"Missing C++ binary: {demo_bin}")

    with tempfile.TemporaryDirectory() as tmpdir:
      work_dir = pathlib.Path(tmpdir)

      # Step 1: Compile completely offline in a clean CPU-only subprocess
      # (zero TPU init; also keeps parent process's libtpu flags untouched in
      # OSS builds before Step 3 initializes the live TPU).
      self.assertFalse(torch.tpu.is_initialized())
      worker_env = os.environ.copy()
      worker_env[_DEVICELESS_COMPILE_DIR_ENV] = str(work_dir)
      subprocess.run(
          aot_test_utils.python_self_cmd(),
          env=worker_env,
          check=True,
          timeout=300,
      )
      self.assertFalse(torch.tpu.is_initialized())

      # Step 2: Serve the deviceless `.pt2` + hot-swap in Python-free C++
      # BEFORE the parent Python process touches TPU hardware lock.
      pt2_path = work_dir / "mlp_deviceless.pt2"
      self.assertTrue(pt2_path.is_file())
      if aot_test_utils.supports_aot_zip_load():
        subprocess.run(
            [
                str(demo_bin),
                "single",
                str(pt2_path),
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

        # Step 3: Serve the exact same deviceless `.pt2` under `fail_closed`
        # in Python on live TPU.
        x_tpu = _read_float32_bin(work_dir / "input.bin", (4, 8)).to("tpu:0")
        expected = _read_float32_bin(work_dir / "expected.bin", (4, 8))
        compiled = torch._inductor.aoti_load_package(str(pt2_path))
        actual = compiled(x_tpu)
        torch.testing.assert_close(  # TORCH_ASSERT_CLOSE_OK=Public-API-only UX showcase test.
            actual.cpu(), expected, rtol=1e-2, atol=1e-2
        )
        self.assertTrue(torch.tpu.is_initialized())

      # Step 4: Deviceless compilation of a CPU-exported `while_loop`
      # containing factory ops succeeds (even after TPU init when load ran)
      # and runs fail-closed on live TPU when `.pt2` loading is supported.
      wl_ep = torch.export.export(
          _WhileLoopFactoryModel().eval(),
          (
              torch.tensor(0, dtype=torch.int64),
              torch.ones(2, 4, dtype=torch.float32),
          ),
      )
      wl_pt2 = work_dir / "while_loop_after_init.pt2"
      torch.tpu.compiler.aot_compile_and_package(
          wl_ep,
          package_path=wl_pt2,
          options={
              "target_topology": _single_device_target_topology(),
              "compat_policy": "fail_closed",
          },
      )
      self.assertTrue(wl_pt2.is_file())
      if aot_test_utils.supports_aot_zip_load():
        wl_loaded = torch._inductor.aoti_load_package(str(wl_pt2))
        wl_out = wl_loaded(
            torch.tensor(0, dtype=torch.int64, device="tpu:0"),
            torch.ones(2, 4, dtype=torch.float32, device="tpu:0"),
        )
        torch.testing.assert_close(  # TORCH_ASSERT_CLOSE_OK=Public-API-only UX showcase test.
            wl_out.cpu(), torch.full((2, 4), 5.0, dtype=torch.float32)
        )


if __name__ == "__main__":
  compile_dir = os.environ.get(_DEVICELESS_COMPILE_DIR_ENV)
  if compile_dir:
    app.run(
        lambda _argv: _run_deviceless_compile_worker(pathlib.Path(compile_dir))
    )
  else:
    absltest.main()
