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


class _ScaleAndShift(torch.nn.Module):

  def __init__(self):
    super().__init__()
    self.scale = torch.nn.Parameter(torch.tensor([1.0, 2.0, 3.0]))
    self.register_buffer("shift", torch.tensor([10, 20, 30]))

  def forward(self, x):
    return x * self.scale + self.shift


class _AddEmptySum(torch.nn.Module):

  def __init__(self):
    super().__init__()
    self.register_buffer("empty", torch.zeros(100, 0))

  def forward(self, x):
    return x + self.empty.sum()


class _AddBuffers(torch.nn.Module):

  def __init__(
      self, first: torch.Tensor, second: torch.Tensor, third: torch.Tensor
  ):
    super().__init__()
    self.register_buffer("first", first)
    self.register_buffer("second", second)
    # A tensor that is neither a parameter nor a buffer is a constant of the
    # program.
    self.third = third

  def forward(self, x):
    return x + self.first, x + self.second, x + self.third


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

  def test_runs_packaged_module_with_parameter_and_buffer(self):
    module = _ScaleAndShift().to("tpu")
    x = torch.tensor([1.0, 2.0, 3.0], device="tpu")
    package_path = os.path.join(self.create_tempdir().full_path, "model.pt2")
    package.aot_compile_and_package(
        torch.export.export(module, (x,)),
        package_path=package_path,
        model_name="scale_and_shift",
    )

    compiled = inductor_package.load_package(package_path, "scale_and_shift")

    self.assertEqual(compiled(x).tolist(), [11.0, 24.0, 39.0])
    # A lazy negative view stands for the opposite of the values that it
    # stores.
    self.assertEqual(compiled(torch._neg_view(x)).tolist(), [9.0, 16.0, 21.0])
    self.assertCountEqual(compiled.get_constant_fqns(), ["scale", "shift"])
    matrix = torch.tensor(
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], device="tpu"
    )
    # A row of a matrix starts at an offset in its buffer, and a column is not
    # contiguous.
    self.assertEqual(compiled(matrix[1]).tolist(), [14.0, 30.0, 48.0])
    self.assertEqual(compiled(matrix[:, 1]).tolist(), [12.0, 30.0, 54.0])

  def test_runs_packaged_module_whose_buffer_has_no_data(self):
    x = torch.tensor([1.0, 2.0, 3.0], device="tpu")
    package_path = os.path.join(self.create_tempdir().full_path, "model.pt2")
    package.aot_compile_and_package(
        torch.export.export(_AddEmptySum().to("tpu"), (x,)),
        package_path=package_path,
    )
    compiled = torch._inductor.aoti_load_package(package_path)

    self.assertEqual(compiled(x).tolist(), [1.0, 2.0, 3.0])
    self.assertEqual(compiled.get_constant_fqns(), ["empty"])

  def test_runs_packaged_module_with_buffers_that_are_views(self):
    x = torch.tensor([1.0, 2.0, 3.0], device="tpu")
    # A transposed matrix and every other element of a vector aren't
    # contiguous. A lazy negative view stores the opposite of its values, and
    # a lazy conjugate view their conjugates.
    module = _AddBuffers(
        torch.arange(9.0, device="tpu").reshape(3, 3).t(),
        torch._neg_view(torch.arange(6.0, device="tpu")[::2]),
        torch.tensor([1j, 2j, 3j], device="tpu").conj(),
    )
    package_path = os.path.join(self.create_tempdir().full_path, "model.pt2")
    package.aot_compile_and_package(
        torch.export.export(module, (x,)), package_path=package_path
    )
    compiled = torch._inductor.aoti_load_package(package_path)

    first, second, third = compiled(x)

    self.assertEqual(
        first.tolist(), [[1.0, 5.0, 9.0], [2.0, 6.0, 10.0], [3.0, 7.0, 11.0]]
    )
    self.assertEqual(second.tolist(), [1.0, 0.0, -1.0])
    self.assertEqual(third.tolist(), [1 - 1j, 2 - 2j, 3 - 3j])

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
