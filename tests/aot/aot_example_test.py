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

"""Public-API-only single-chip AOT export, packaging, and serving UX tests."""

import pathlib
import tempfile

from absl.testing import absltest
import torch
from torch import nn
import torch_tpu  # noqa: F401
from tests.aot import aot_test_utils


class _TwoLayerMlp(nn.Module):
  """Minimal feed-forward network matching standard PyTorch authoring."""

  def __init__(self, features: int = 8, hidden: int = 16):
    super().__init__()
    self.fc1 = nn.Linear(features, hidden)
    self.fc2 = nn.Linear(hidden, features)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.fc2(torch.nn.functional.gelu(self.fc1(x)))


class _StatefulStepCounter(nn.Module):
  """Stateful model mutating an internal TPU buffer across calls."""

  def __init__(self, features: int = 4):
    super().__init__()
    self.register_buffer("step_offset", torch.zeros(features))
    self.scale = nn.Parameter(torch.full((features,), 2.0))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    self.step_offset.add_(1.0)
    return x * self.scale + self.step_offset


class AotExampleTest(
    absltest.TestCase  # ABSLTEST_OK=Public-API-only showcase test with deterministic inputs.
):
  """Demonstrates the end-to-end single-chip AOT user workflow in Python."""

  def test_export_package_and_run_in_python(self) -> None:
    torch.manual_seed(0)
    model = _TwoLayerMlp().to("tpu:0").eval()
    x = torch.randn(4, 8, device="tpu:0")

    with torch.no_grad():
      expected = model(x)

    exported = torch.export.export(model, (x,))
    with tempfile.TemporaryDirectory() as tmpdir:
      pt2_path = pathlib.Path(tmpdir) / "mlp.pt2"
      torch.tpu.compiler.aot_compile_and_package(
          exported, package_path=pt2_path
      )
      self.assertTrue(pt2_path.is_file())

      if aot_test_utils.supports_aot_zip_load():
        compiled = torch._inductor.aoti_load_package(str(pt2_path))
        actual = compiled(x)
        torch.testing.assert_close(  # TORCH_ASSERT_CLOSE_OK=Public-API-only showcase test.
            actual.cpu(), expected.cpu()
        )

  def test_stateful_buffer_inference(self) -> None:
    torch.manual_seed(0)
    ref_model = _StatefulStepCounter().to("tpu:0").eval()
    aot_model = _StatefulStepCounter().to("tpu:0").eval()
    aot_model.load_state_dict(ref_model.state_dict())
    x = torch.randn(2, 4, device="tpu:0")

    exported = torch.export.export(aot_model, (x,))
    with tempfile.TemporaryDirectory() as tmpdir:
      pt2_path = pathlib.Path(tmpdir) / "stateful.pt2"
      torch.tpu.compiler.aot_compile_and_package(
          exported, package_path=pt2_path
      )
      self.assertTrue(pt2_path.is_file())
      if aot_test_utils.supports_aot_zip_load():
        compiled = torch._inductor.aoti_load_package(str(pt2_path))

        for _ in range(3):
          with torch.no_grad():
            expected = ref_model(x)
          actual = compiled(x)
          torch.testing.assert_close(  # TORCH_ASSERT_CLOSE_OK=Public-API-only showcase test.
              actual.cpu(), expected.cpu()
          )

  def test_external_weights_and_hot_swap(self) -> None:
    torch.manual_seed(0)
    model = _TwoLayerMlp().to("tpu:0").eval()
    x = torch.randn(4, 8, device="tpu:0")

    with torch.no_grad():
      initial_expected = model(x)

    exported = torch.export.export(model, (x,))
    with tempfile.TemporaryDirectory() as tmpdir:
      pt2_path = pathlib.Path(tmpdir) / "mlp_external.pt2"
      torch.tpu.compiler.aot_compile_and_package(
          exported,
          package_path=pt2_path,
          options={"weights_mode": "external"},
      )
      self.assertTrue(pt2_path.is_file())

      if aot_test_utils.supports_aot_zip_load():
        compiled = torch._inductor.aoti_load_package(str(pt2_path))
        initial_weights = {
            name: tensor.detach() for name, tensor in model.state_dict().items()
        }
        compiled.load_constants(
            initial_weights,
            check_full_update=True,
        )
        torch.testing.assert_close(  # TORCH_ASSERT_CLOSE_OK=Public-API-only UX showcase test.
            compiled(x).cpu(), initial_expected.cpu()
        )

        new_fc2_weight = torch.randn_like(model.fc2.weight)
        with torch.no_grad():
          model.fc2.weight.copy_(new_fc2_weight)
          updated_expected = model(x)

        compiled.load_constants(
            {"fc2.weight": new_fc2_weight},
            check_full_update=False,
        )
        torch.testing.assert_close(  # TORCH_ASSERT_CLOSE_OK=Public-API-only UX showcase test.
            compiled(x).cpu(), updated_expected.cpu()
        )

  def test_multi_bucket_dynamic_shapes_serving(self) -> None:
    torch.manual_seed(0)
    model = _TwoLayerMlp().to("tpu:0").eval()
    sample_x = torch.randn(2, 8, device="tpu:0")
    batch = torch.export.Dim("batch", min=1, max=8)
    exported = torch.export.export(
        model, (sample_x,), dynamic_shapes={"x": {0: batch}}
    )

    bucket_shapes = [(1, 8), (4, 8)]
    with tempfile.TemporaryDirectory() as tmpdir:
      pt2_path = pathlib.Path(tmpdir) / "mlp_buckets.pt2"
      torch.tpu.compiler.aot_compile_and_package(
          exported,
          package_path=pt2_path,
          options={"shape_buckets": bucket_shapes},
      )

      self.assertTrue(pt2_path.is_file())
      if not aot_test_utils.supports_aot_zip_load():
        return
      compiled = torch._inductor.aoti_load_package(str(pt2_path))
      for shape in bucket_shapes:
        inp = torch.randn(*shape, device="tpu:0")
        with torch.no_grad():
          expected = model(inp)
        torch.testing.assert_close(  # TORCH_ASSERT_CLOSE_OK=Public-API-only showcase test.
            compiled(inp).cpu(), expected.cpu()
        )


if __name__ == "__main__":
  absltest.main()
