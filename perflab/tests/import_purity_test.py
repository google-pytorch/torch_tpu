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

"""Import purity test for perflab core and benchmark suite modules.

Built with `autoload = False` (`TORCH_DEVICE_BACKEND_AUTOLOAD=0`) so importing
`torch_tpu.perflab.*` tests that neither core modules nor loading all benchmark
suites initializes CUDA/TPU runtimes, imports heavy optional packages, or
mutates process globals.
"""

import importlib
import os
import sys

from absl import flags
from absl.testing import absltest

_FORBIDDEN_MODULE_PREFIXES = (
    "torchtitan",
    "fairscale",
    "llama_models",
    "torch_tpu.tests.module_registry",
    "torch_tpu._internal.tracing",
    "jax",
)

_CORE_MODULES = (
    "torch_tpu.perflab.descriptors",
    "torch_tpu.perflab.compile",
    "torch_tpu.perflab.config",
    "torch_tpu.perflab.context",
    "torch_tpu.perflab.device_ops",
    "torch_tpu.perflab.loader",
    "torch_tpu.perflab.metrics",
    "torch_tpu.perflab.registry",
    "torch_tpu.perflab.result",
    "torch_tpu.perflab.run_mode",
    "torch_tpu.perflab.step_lib",
    "torch_tpu.perflab.target",
    "torch_tpu.perflab.workload",
    "torch_tpu.perflab.steps.resolve",
)


def _loaded_with_prefix(prefix: str) -> list[str]:
  return sorted(
      name
      for name in sys.modules
      if name == prefix or name.startswith(f"{prefix}.")
  )


class ImportPurityTest(
    absltest.TestCase,  # ABSLTEST_OK=avoid torch_tpu autoload
):

  def test_core_and_suite_imports_are_pure(self):
    self.assertEqual(
        os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD"),  # PY_ENVIRON_OK=test
        "0",
    )
    # Import the parent `torch_tpu` package first (with autoload disabled) so
    # its own package-init env bookkeeping (e.g. TORCH_TPU_INTERNAL_TOPMOST_PID)
    # is separated from `torch_tpu.perflab.*` imports.
    importlib.import_module("torch_tpu")
    env_before = dict(os.environ)  # PY_ENVIRON_OK=test
    seed_flag_before = flags.FLAGS.test_randomize_ordering_seed

    for mod_name in _CORE_MODULES:
      importlib.import_module(mod_name)

    # `steps.resolve` imports concrete steppers lazily inside each match arm.
    for step_mod in (
        "torch_tpu.perflab.steps.forward",
        "torch_tpu.perflab.steps.train",
        "torch_tpu.perflab.steps.decode",
        "torch_tpu.perflab.steps.standard_train",
    ):
      self.assertNotIn(step_mod, sys.modules)

    loader = importlib.import_module("torch_tpu.perflab.loader")
    models_pkg = importlib.import_module("torch_tpu.perflab.models")
    dist_pkg = importlib.import_module("torch_tpu.perflab.distributed_models")
    layers_pkg = importlib.import_module("torch_tpu.perflab.layers")

    models_reg, models_failures = loader.load_registry(models_pkg)
    dist_reg, dist_failures = loader.load_registry(dist_pkg)
    layers_reg, layers_failures = loader.load_registry(layers_pkg)

    self.assertEqual(models_failures, ())
    self.assertEqual(dist_failures, ())
    self.assertEqual(layers_failures, ())

    # Verify torchtitan-backed and procedural suites were genuinely imported.
    for expected_mod in (
        "torch_tpu.perflab.models.gen_benchmarks",
        "torch_tpu.perflab.models.synthetic",
        "torch_tpu.perflab.models.qwen3_8",
        "torch_tpu.perflab.models.muse_glimmer",
        "torch_tpu.perflab.distributed_models.llama",
        "torch_tpu.perflab.distributed_models.qwen",
        "torch_tpu.perflab.distributed_models.qwen3_8",
        "torch_tpu.perflab.distributed_models.muse_glimmer",
        "torch_tpu.perflab.distributed_models.synthetic",
        "torch_tpu.perflab.layers.attention",
        "torch_tpu.perflab.layers.linear",
        "torch_tpu.perflab.layers.normalization",
    ):
      self.assertIn(expected_mod, sys.modules)

    # No CUDA or TPU runtime initialization.
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
      self.assertFalse(torch_mod.cuda.is_initialized())
    tpu_loader = sys.modules.get("torch_tpu._loader")
    if tpu_loader is not None:
      self.assertFalse(tpu_loader._LOADED)  # pylint: disable=protected-access
      self.assertFalse(tpu_loader._DEVICE_INITIALIZED)  # pylint: disable=protected-access

    # Heavy optional dependencies stay lazy until factory execution.
    for prefix in _FORBIDDEN_MODULE_PREFIXES:
      self.assertEmpty(
          _loaded_with_prefix(prefix),
          f"Expected {prefix!r} to remain lazy at import time",
      )

    # Zero global env/flag mutations during perflab core or suite imports.
    env_after = dict(os.environ)  # PY_ENVIRON_OK=test
    env_diff = {
        k: (env_before.get(k), env_after.get(k))
        for k in set(env_before) | set(env_after)
        if env_before.get(k) != env_after.get(k)
    }
    self.assertEmpty(
        env_diff, f"perflab imports mutated os.environ: {env_diff}"
    )
    self.assertEqual(flags.FLAGS.test_randomize_ordering_seed, seed_flag_before)

    registry_mod = sys.modules["torch_tpu.perflab.registry"]
    for removed in ("REGISTRY", "register_benchmark", "add_benchmark"):
      self.assertFalse(hasattr(registry_mod, removed), removed)
    step_lib_mod = sys.modules["torch_tpu.perflab.step_lib"]
    for removed in (
        "STEPPERS",
        "StepperType",
        "register_stepper",
        "resolve_stepper",
    ):
      self.assertFalse(hasattr(step_lib_mod, removed), removed)

    base_test_mod = importlib.import_module("torch_tpu.perflab.base_test")
    for removed in (
        "_out_of_memory_batch_sizes",
        "_failed_batch_sizes",
        "_throughputs",
        "_stopped_batch_sizes",
    ):
      self.assertFalse(hasattr(base_test_mod, removed), removed)
    mode_mod = importlib.import_module("torch_tpu.perflab.mode")
    self.assertFalse(hasattr(mode_mod, "allow_data_dependent_fake_outputs"))

    # Repeated collection is pure and deterministic.
    models_reg_2, _ = loader.load_registry(models_pkg)
    dist_reg_2, _ = loader.load_registry(dist_pkg)
    layers_reg_2, _ = loader.load_registry(layers_pkg)
    self.assertEqual(set(models_reg), set(models_reg_2))
    self.assertEqual(set(dist_reg), set(dist_reg_2))
    self.assertEqual(set(layers_reg), set(layers_reg_2))


if __name__ == "__main__":
  absltest.main()
