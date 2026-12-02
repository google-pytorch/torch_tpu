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

"""Unit tests for TPU LinearCrossEntropyOptions auto acc_dtype patching."""

from absl.testing import absltest
from absl.testing import parameterized
import torch
import torch_tpu  # pylint: disable=unused-import  # ruff: ignore[unused-import]
from torch_tpu import _loader
from tests import seed_test_utils


@absltest.skipUnless(
    hasattr(torch.nn, "LinearCrossEntropyOptions"),
    "torch.nn.LinearCrossEntropyOptions requires PyTorch >= 2.12.",
)
class LinearCrossEntropyPatchTest(seed_test_utils.RepeatableTest):

  def setUp(self):
    super().setUp()
    _loader._init_device("tpu")  # INIT_DEVICE_OK=CPU runner

  @parameterized.named_parameters(
      ("tpu_float16", torch.float16, "tpu", torch.float32),
      ("tpu_bfloat16", torch.bfloat16, "tpu", torch.float32),
      ("tpu_indexed_bfloat16", torch.bfloat16, "tpu:0", torch.float32),
      ("tpu_float32", torch.float32, "tpu", None),
      ("tpu_float64", torch.float64, "tpu", None),
  )
  def test_resolve_auto_acc_dtype_tpu(
      self,
      dtype: torch.dtype,
      device_str: str,
      expected: torch.dtype | None,
  ):
    actual = torch.nn.LinearCrossEntropyOptions._resolve_auto_acc_dtype(  # pylint: disable=protected-access
        dtype, torch.device(device_str)
    )
    self.assertEqual(actual, expected)

  @parameterized.named_parameters(
      ("cpu_float16", torch.float16, torch.device("cpu"), torch.float32),
      ("cpu_bfloat16", torch.bfloat16, torch.device("cpu"), torch.float32),
      ("cpu_float32", torch.float32, torch.device("cpu"), None),
      ("cpu_float64", torch.float64, torch.device("cpu"), None),
      ("none_device_bfloat16", torch.bfloat16, None, None),
      ("meta_bfloat16", torch.bfloat16, torch.device("meta"), None),
  )
  def test_resolve_auto_acc_dtype_non_tpu_preserved(
      self,
      dtype: torch.dtype,
      device: torch.device | None,
      expected: torch.dtype | None,
  ):
    actual = torch.nn.LinearCrossEntropyOptions._resolve_auto_acc_dtype(  # pylint: disable=protected-access
        dtype, device
    )
    self.assertEqual(actual, expected)

  @parameterized.named_parameters(
      ("tpu_float16", torch.float16, torch.float32),
      ("tpu_bfloat16", torch.bfloat16, torch.float32),
      ("tpu_float32", torch.float32, torch.float32),
      ("tpu_float64", torch.float64, torch.float64),
  )
  def test_adjust_auto_policy_resolves_acc_dtype_on_tpu(
      self, dtype: torch.dtype, expected_acc_dtype: torch.dtype
  ):
    options = torch.nn.LinearCrossEntropyOptions(acc_policy="auto")
    adjusted = options._adjust(  # pylint: disable=protected-access
        num_batches=8,
        in_features=16,
        num_classes=32,
        dtype=dtype,
        device=torch.device("tpu"),
    )
    self.assertEqual(adjusted.acc_dtype, expected_acc_dtype)
    self.assertEqual(adjusted.acc_policy, "compact")

  @parameterized.named_parameters(
      ("cpu_float16", torch.float16, torch.float32, "accurate"),
      ("cpu_bfloat16", torch.bfloat16, torch.float32, "accurate"),
      ("cpu_float32", torch.float32, torch.float32, "compact"),
      ("cpu_float64", torch.float64, torch.float64, "compact"),
  )
  def test_adjust_auto_policy_preserves_cpu_behavior(
      self,
      dtype: torch.dtype,
      expected_acc_dtype: torch.dtype,
      expected_acc_policy: str,
  ):
    options = torch.nn.LinearCrossEntropyOptions(acc_policy="auto")
    adjusted = options._adjust(  # pylint: disable=protected-access
        num_batches=8,
        in_features=16,
        num_classes=32,
        dtype=dtype,
        device=torch.device("cpu"),
    )
    self.assertEqual(adjusted.acc_dtype, expected_acc_dtype)
    self.assertEqual(adjusted.acc_policy, expected_acc_policy)

  @parameterized.named_parameters(
      ("explicit_compact_none_acc", "compact", None, torch.bfloat16),
      ("explicit_accurate_none_acc", "accurate", None, torch.bfloat16),
      ("explicit_acc_dtype_bf16", "auto", torch.bfloat16, torch.bfloat16),
  )
  def test_adjust_explicit_options_not_overridden_on_tpu(
      self,
      acc_policy: str,
      acc_dtype: torch.dtype | None,
      expected_acc_dtype: torch.dtype,
  ):
    options = torch.nn.LinearCrossEntropyOptions(
        acc_policy=acc_policy, acc_dtype=acc_dtype
    )
    adjusted = options._adjust(  # pylint: disable=protected-access
        num_batches=8,
        in_features=16,
        num_classes=32,
        dtype=torch.bfloat16,
        device=torch.device("tpu"),
    )
    self.assertEqual(adjusted.acc_dtype, expected_acc_dtype)


class LinearCrossEntropyPatchInitTest(seed_test_utils.RepeatableTest):

  def test_init_device_patches_safely(self):
    # Must succeed both when LinearCrossEntropyOptions exists (PyTorch >= 2.12)
    # and as a no-op when it does not (e.g., PyTorch 2.11 in OSS CI).
    _loader._init_device("tpu")  # INIT_DEVICE_OK=CPU runner


if __name__ == "__main__":
  absltest.main()
