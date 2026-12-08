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

"""Import purity test for perflab core, measure, and benchmark suite modules.

Built with `autoload = False` (`TORCH_DEVICE_BACKEND_AUTOLOAD=0`) so importing
perflab modules verifies that neither core/measure packages nor loading all
benchmark suites initializes CUDA/TPU runtimes, imports heavy optional packages,
or mutates process globals.
"""

import ast
import importlib
from importlib import abc as importlib_abc
from importlib import util as importlib_util
import os
import pkgutil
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

_CORE_SUBMODULES = (
    "core.descriptors",
    "core.compile",
    "core.config",
    "core.context",
    "core.device_ops",
    "core.discovery",
    "core.framework",
    "core.metrics",
    "core.mode",
    "core.registry",
    "core.result",
    "core.step_lib",
    "core.target",
    "core.workload",
    "measure.measure",
    "runner.loader",
    "frameworks.torch.steps.resolve",
)

# `core.common` still holds `seed_rngs`, `prepare_inputs`, and
# `is_out_of_memory`, which import `torch`; kept allowlisted pending a dedicated
# follow-up split of those three helpers out of `core`.
_CORE_TORCH_ALLOWLIST = frozenset({"common"})

_FORBIDDEN_CORE_AND_MEASURE_IMPORTS = frozenset({
    "torch",
    "jax",
    "xprof_adapter",
})

_PURE_RUNNER_SUBMODULES = (
    "runner.export",
    "runner.flags",
    "runner.loader",
    "runner.planner",
    "runner.reporter",
    "runner.sharding",
    "runner.sweep",
    "runner.executors.protocol",
)


def _loaded_with_prefix(prefix: str) -> list[str]:
  return sorted(
      name
      for name in sys.modules
      if name == prefix or name.startswith(f"{prefix}.")
  )


def _find_forbidden_ast_imports(
    source: str,
    forbidden: frozenset[str] = _FORBIDDEN_CORE_AND_MEASURE_IMPORTS,
) -> list[str]:
  """Returns sorted forbidden runtime/profiler imports found in `source`."""

  def _matches(name: str) -> bool:
    parts = name.split(".")
    for f in forbidden:
      if name == f or name.startswith(f"{f}."):
        return True
      if "." not in f and f in parts:
        return True
    return False

  tree = ast.parse(source)
  found: set[str] = set()
  for node in ast.walk(tree):
    if isinstance(node, ast.Import):
      for alias in node.names:
        if _matches(alias.name):
          found.add(alias.name)
    elif isinstance(node, ast.ImportFrom):
      module = node.module or ""
      if module and _matches(module):
        found.add(module)
      for alias in node.names:
        full = f"{module}.{alias.name}" if module else alias.name
        if _matches(full) or _matches(alias.name):
          found.add(full)
  return sorted(found)


def _find_upward_ast_imports(
    source: str, perflab_pkg: str, *, module_name: str
) -> list[str]:
  """Returns sorted imports from upper perflab layers found in `source`."""
  upper_prefixes = tuple(
      f"{perflab_pkg}.{layer}"
      for layer in ("frameworks", "measure", "symbolic", "runner")
  )

  def _is_upper(target: str) -> bool:
    return any(
        target == p or target.startswith(f"{p}.") for p in upper_prefixes
    )

  tree = ast.parse(source)
  found: set[str] = set()
  module_parts = module_name.split(".")
  for node in ast.walk(tree):
    if isinstance(node, ast.Import):
      for alias in node.names:
        if _is_upper(alias.name):
          found.add(alias.name)
    elif isinstance(node, ast.ImportFrom):
      if node.level > 0:
        if node.level >= len(module_parts):
          found.add(f"{'.' * node.level}{node.module or ''}")
          continue
        base_parts = module_parts[: -node.level]
        if node.module:
          base_parts.extend(node.module.split("."))
        base = ".".join(base_parts)
      else:
        base = node.module or ""
      if base and _is_upper(base):
        found.add(base)
        continue
      for alias in node.names:
        if alias.name == "*" and base == perflab_pkg:
          found.add(f"{base}.*")
          continue
        candidate = f"{base}.{alias.name}" if base else alias.name
        if _is_upper(candidate):
          found.add(candidate)
  return sorted(found)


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
    # is separated from benchmark harness imports.
    importlib.import_module("torch_tpu")
    env_before = dict(os.environ)  # PY_ENVIRON_OK=test
    seed_flag_before = flags.FLAGS.test_randomize_ordering_seed

    # Derived from a rewritten import so dynamic `importlib` calls resolve
    # cleanly under both `torch_tpu.perflab` and top-level `perflab`.
    from perflab.core import descriptors as descriptors_mod  # pylint: disable=g-import-not-at-top

    perflab_pkg = descriptors_mod.__name__.rsplit(".", 2)[0]

    for submod in _CORE_SUBMODULES:
      importlib.import_module(f"{perflab_pkg}.{submod}")

    # `frameworks.torch.steps.resolve` imports concrete steppers lazily inside
    # each match arm.
    for step_mod in (
        "frameworks.torch.steps.forward",
        "frameworks.torch.steps.train",
        "frameworks.torch.steps.decode",
        "frameworks.torch.steps.standard_train",
    ):
      self.assertNotIn(f"{perflab_pkg}.{step_mod}", sys.modules)

    loader = importlib.import_module(f"{perflab_pkg}.runner.loader")
    models_pkg = importlib.import_module(f"{perflab_pkg}.models")
    dist_pkg = importlib.import_module(f"{perflab_pkg}.distributed_models")
    layers_pkg = importlib.import_module(f"{perflab_pkg}.layers")

    models_reg, models_failures = loader.load_registry(models_pkg)
    dist_reg, dist_failures = loader.load_registry(dist_pkg)
    layers_reg, layers_failures = loader.load_registry(layers_pkg)

    self.assertEqual(models_failures, ())
    self.assertEqual(dist_failures, ())
    self.assertEqual(layers_failures, ())

    # Verify torchtitan-backed and procedural suites were genuinely imported.
    for expected_submod in (
        "models.gen_benchmarks",
        "models.synthetic",
        "models.qwen3_8",
        "models.muse_glimmer",
        "distributed_models.llama",
        "distributed_models.qwen",
        "distributed_models.qwen3_8",
        "distributed_models.muse_glimmer",
        "distributed_models.synthetic",
        "layers.attention",
        "layers.linear",
        "layers.normalization",
    ):
      self.assertIn(f"{perflab_pkg}.{expected_submod}", sys.modules)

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

    registry_mod = sys.modules[f"{perflab_pkg}.core.registry"]
    for removed in ("REGISTRY", "register_benchmark", "add_benchmark"):
      self.assertFalse(hasattr(registry_mod, removed), removed)
    step_lib_mod = sys.modules[f"{perflab_pkg}.core.step_lib"]
    for removed in (
        "STEPPERS",
        "StepperType",
        "register_stepper",
        "resolve_stepper",
    ):
      self.assertFalse(hasattr(step_lib_mod, removed), removed)

    # Repeated collection is pure and deterministic.
    models_reg_2, _ = loader.load_registry(models_pkg)
    dist_reg_2, _ = loader.load_registry(dist_pkg)
    layers_reg_2, _ = loader.load_registry(layers_pkg)
    self.assertEqual(set(models_reg), set(models_reg_2))
    self.assertEqual(set(dist_reg), set(dist_reg_2))
    self.assertEqual(set(layers_reg), set(layers_reg_2))

  def test_core_and_measure_forbid_framework_and_xprof_imports(self):
    from perflab import core as core_pkg  # pylint: disable=g-import-not-at-top
    from perflab import measure as measure_pkg  # pylint: disable=g-import-not-at-top

    perflab_pkg = core_pkg.__name__.rsplit(".", 1)[0]
    checked = 0
    for pkg, allowlist in (
        (core_pkg, _CORE_TORCH_ALLOWLIST),
        (measure_pkg, frozenset()),
    ):
      for info in pkgutil.iter_modules(pkg.__path__):
        fullname = f"{pkg.__name__}.{info.name}"
        spec = importlib_util.find_spec(fullname)
        self.assertIsNotNone(spec, fullname)
        loader = spec.loader
        self.assertIsInstance(loader, importlib_abc.InspectLoader, fullname)
        source = loader.get_source(fullname)
        self.assertIsNotNone(source, fullname)
        if pkg is core_pkg:
          upward = _find_upward_ast_imports(
              source, perflab_pkg, module_name=fullname
          )
          self.assertEmpty(
              upward,
              f"{fullname} must not import from upper perflab layers,"
              f" found: {upward}",
          )
          flag_imports = _find_forbidden_ast_imports(
              source, frozenset({"absl.flags"})
          )
          self.assertEmpty(
              flag_imports,
              f"{fullname} must not import absl.flags, found: {flag_imports}",
          )
        forbidden = _find_forbidden_ast_imports(source)
        checked += 1
        if info.name in allowlist:
          continue
        self.assertEmpty(
            forbidden,
            f"{fullname} must not import torch, jax, or xprof_adapter,"
            f" found: {forbidden}",
        )
    self.assertGreaterEqual(checked, 15)

    for submod in _PURE_RUNNER_SUBMODULES:
      fullname = f"{perflab_pkg}.{submod}"
      spec = importlib_util.find_spec(fullname)
      self.assertIsNotNone(spec, fullname)
      loader = spec.loader
      self.assertIsInstance(loader, importlib_abc.InspectLoader, fullname)
      source = loader.get_source(fullname)
      self.assertIsNotNone(source, fullname)
      forbidden = _find_forbidden_ast_imports(source)
      self.assertEmpty(
          forbidden,
          f"{fullname} must not import torch, jax, or xprof_adapter,"
          f" found: {forbidden}",
      )

  def test_find_forbidden_ast_imports_catches_qualified_xprof_adapter(self):
    self.assertEqual(
        _find_forbidden_ast_imports(
            "import torch_tpu.google._internal.benchmarks.xprof_adapter\n"
        ),
        ["torch_tpu.google._internal.benchmarks.xprof_adapter"],
    )
    self.assertEqual(
        _find_forbidden_ast_imports(
            "from torch_tpu.google._internal.benchmarks.xprof_adapter"
            " import XprofSession\n"
        ),
        [
            "torch_tpu.google._internal.benchmarks.xprof_adapter",
            "torch_tpu.google._internal.benchmarks.xprof_adapter.XprofSession",
        ],
    )


if __name__ == "__main__":
  absltest.main()
