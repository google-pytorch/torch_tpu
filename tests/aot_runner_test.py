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

import os

from absl.testing import absltest
import torch
from torch._inductor.package import package as inductor_package
import torch.export
import torch_tpu  # noqa: F401
from torch_tpu._internal.aot import package
from torch_tpu._internal.utils import test_utils
from tests import seed_test_utils


class _AddAndMul(torch.nn.Module):

  def forward(self, x, y):
    return {"sum": x + y, "product": x * y}


class _Row(torch.nn.Module):

  def forward(self, x):
    return x[1]


@absltest.skipIf(
    test_utils.get_torch_version() < (2, 12),
    "Custom AOTInductor runners require PyTorch >= 2.12.",
)
class AotRunnerTest(seed_test_utils.RepeatableTest):

  def test_runs_packaged_program(self):
    x = torch.tensor([1.0, 2.0, 3.0], device="tpu")
    y = torch.tensor([4.0, 5.0, 6.0], device="tpu")
    package_path = os.path.join(self.create_tempdir().full_path, "model.pt2")
    package.aot_compile_and_package(
        torch.export.export(_AddAndMul(), (x,), {"y": y}),
        package_path=package_path,
    )

    compiled = torch._inductor.aoti_load_package(package_path)
    outputs = compiled(x, y=y)

    self.assertEqual(outputs["sum"].tolist(), [5.0, 7.0, 9.0])
    self.assertEqual(outputs["product"].tolist(), [4.0, 10.0, 18.0])
    # A column of a matrix isn't contiguous, and a lazy negative view stands
    # for the opposite of the values that it stores.
    matrix = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], device="tpu")
    views = compiled(matrix[:, 1], y=torch._neg_view(y))
    self.assertEqual(views["sum"].tolist(), [-2.0, -1.0, 0.0])
    # A method that the runner does not implement yet fails instead of
    # crashing.
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=PyTorch's message, not ours.
        RuntimeError, "API call failed"
    ):
      compiled.loader.update_constant_buffer({}, False, False)

  def test_returned_view_of_input_is_not_the_input(self):
    x = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], device="tpu")
    package_path = os.path.join(self.create_tempdir().full_path, "model.pt2")
    package.aot_compile_and_package(
        torch.export.export(_Row(), (x,)),
        package_path=package_path,
        model_name="row",
    )
    compiled = inductor_package.load_package(package_path, "row")

    row = compiled(x)
    row.zero_()

    self.assertEqual(row.tolist(), [0.0, 0.0, 0.0])
    self.assertEqual(x.tolist(), [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])


if __name__ == "__main__":
  absltest.main()
