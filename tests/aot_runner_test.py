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

"""Tests the TPU AOTInductor runner behind PyTorch's stock package loader."""

import json
import pathlib

from absl.testing import absltest
import torch
import torch.export
import torch.utils._pytree as pytree
import torch_tpu  # noqa: F401
from torch_tpu._internal.compile import tpu_torch_compile
from torch_tpu._internal.export import export as torch_tpu_export
from torch_tpu._internal.utils import test_utils
from tests import seed_test_utils


class _AddAndMul(torch.nn.Module):

  def forward(self, x, y):
    return {"sum": x + y, "product": x * y}


@absltest.skipIf(
    test_utils.get_torch_version() < (2, 12),
    "Custom AOTInductor runners require PyTorch >= 2.12.",
)
class AotRunnerTest(seed_test_utils.RepeatableTest):

  def test_runs_packaged_executable(self):
    x = torch.tensor([1.0, 2.0, 3.0], device="tpu")
    y = torch.tensor([4.0, 5.0, 6.0], device="tpu")
    exported = torch.export.export(_AddAndMul(), (x,), {"y": y})
    exported_mlir = torch_tpu_export.exported_to_mlir(exported)
    package_dir = pathlib.Path(self.create_tempdir().full_path)
    model_dir = package_dir / "data" / "aotinductor" / "model"
    model_dir.mkdir(parents=True)
    # The loader finds a model by its `.wrapper.so` library, and picks the
    # runner from the device key in the metadata next to it.
    (model_dir / "model.wrapper.so").write_bytes(b"")
    (model_dir / "model.wrapper_metadata.json").write_text(
        '{"AOTI_DEVICE_KEY": "tpu"}'
    )
    (model_dir / "model.pjrt").write_bytes(
        tpu_torch_compile.serialize_executable(exported_mlir.executable)
    )
    (model_dir / "tpu_manifest.json").write_text(
        json.dumps({
            "schema_version": tpu_torch_compile.AOT_MANIFEST_SCHEMA_VERSION,
            "model_name": "model",
            "executable_file": "model.pjrt",
            "runtime_info": dict(tpu_torch_compile.get_runtime_info()),
            "in_spec": pytree.treespec_dumps(exported.call_spec.in_spec),
            "out_spec": pytree.treespec_dumps(exported.call_spec.out_spec),
        })
    )
    compiled = torch._inductor.aoti_load_package(str(package_dir))

    outputs = compiled(x, y=y)

    self.assertEqual(outputs["sum"].tolist(), [5.0, 7.0, 9.0])
    self.assertEqual(outputs["product"].tolist(), [4.0, 10.0, 18.0])
    # A method that the runner does not implement yet fails instead of
    # crashing.
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=PyTorch's message, not ours.
        RuntimeError, "API call failed"
    ):
      compiled.loader.update_constant_buffer({}, False, False)


if __name__ == "__main__":
  absltest.main()
