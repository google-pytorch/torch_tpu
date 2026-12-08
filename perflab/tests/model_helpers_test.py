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

"""Tests for perflab/model_helpers.py."""

import sys
import types
from unittest import mock

from absl.testing import absltest
import torch
from perflab import model_helpers
from perflab.core import context as context_lib
from perflab.core import target as target_lib
from tests import seed_test_utils


def _context(
    run_scope: context_lib.RunScope, *, fake_tensor_smoke: bool = False
) -> context_lib.Context:
  return context_lib.Context(
      target=target_lib.make_target(target_lib.Platform.CPU),
      run_scope=run_scope,
      fake_tensor_smoke=fake_tensor_smoke,
  )


class IsPresubmitSmokeTest(seed_test_utils.RepeatableTest):

  def test_presubmit_with_fake_tensor_smoke(self):
    self.assertTrue(
        model_helpers.is_presubmit_smoke(
            _context(context_lib.RunScope.PRESUBMIT, fake_tensor_smoke=True)
        )
    )

  def test_presubmit_without_fake_tensor_smoke(self):
    self.assertFalse(
        model_helpers.is_presubmit_smoke(
            _context(context_lib.RunScope.PRESUBMIT, fake_tensor_smoke=False)
        )
    )

  def test_full_scope(self):
    for fake_tensor_smoke in (False, True):
      with self.subTest(fake_tensor_smoke=fake_tensor_smoke):
        self.assertFalse(
            model_helpers.is_presubmit_smoke(
                _context(
                    context_lib.RunScope.FULL,
                    fake_tensor_smoke=fake_tensor_smoke,
                )
            )
        )


class GetModuleRegistryCacheTest(seed_test_utils.RepeatableTest):

  def setUp(self):
    super().setUp()
    model_helpers.get_module_registry.cache_clear()
    self.addCleanup(model_helpers.get_module_registry.cache_clear)

  def test_cache_is_isolated_by_use_weights_cache(self):
    created = []

    class _FakeModuleRegistry:

      def __init__(self, base_path: str | None = None):
        self.base_path = base_path
        created.append(self)

    fake_mod = types.ModuleType("torch_tpu.tests.module_registry")
    setattr(fake_mod, "ModuleRegistry", _FakeModuleRegistry)
    with mock.patch.dict(
        sys.modules, {"torch_tpu.tests.module_registry": fake_mod}
    ):
      cached_reg = model_helpers.get_module_registry(use_weights_cache=True)
      uncached_reg = model_helpers.get_module_registry(use_weights_cache=False)
      self.assertIs(
          model_helpers.get_module_registry(use_weights_cache=True), cached_reg
      )
      self.assertIs(
          model_helpers.get_module_registry(use_weights_cache=False),
          uncached_reg,
      )

    self.assertIsNot(cached_reg, uncached_reg)
    self.assertLen(created, 2)
    self.assertIsNone(getattr(cached_reg, "base_path"))
    self.assertEqual(getattr(uncached_reg, "base_path"), "")


class _FakeModuleSpec:
  """Fake transformers module spec of a small model."""

  def __init__(self):
    self.factory_dtypes = []

  def module_factory(self, dtype: torch.dtype | None = None) -> torch.nn.Module:
    self.factory_dtypes.append(dtype)
    return torch.nn.Linear(4, 4, dtype=dtype)

  def sample_inputs_factory(self, shape, device_str):
    del device_str  # Unused.
    return None, {"input_ids": torch.zeros(shape, dtype=torch.long)}


class LoadHfLlmTest(seed_test_utils.RepeatableTest):

  def test_constructs_model_in_benchmark_dtype(self):
    # The registry constructs the model in the benchmark dtype. Constructing it
    # in float32 and casting it afterwards needs twice the device memory of
    # the model.
    module_spec = _FakeModuleSpec()
    registry = mock.Mock()
    registry.get_module_spec.return_value = module_spec

    with mock.patch.object(
        model_helpers, "get_module_registry", return_value=registry
    ):
      model, _ = model_helpers.load_hf_llm(
          "fake/model", dtype=torch.bfloat16, device_str="cpu", seq_len=8
      )

    self.assertEqual(module_spec.factory_dtypes, [torch.bfloat16])
    self.assertEqual(model.weight.dtype, torch.bfloat16)


if __name__ == "__main__":
  absltest.main()
