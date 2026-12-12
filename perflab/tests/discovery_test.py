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

"""Tests for perflab/discovery.py and perflab/loader.py."""

from collections.abc import Mapping
import importlib
import pathlib
import sys
import tempfile
import textwrap

from absl.testing import absltest
from perflab.core import discovery as discovery_lib
from perflab.core import registry as registry_lib
from perflab.runner import loader as loader_lib
from tests import seed_test_utils


class DiscoveryTest(seed_test_utils.RepeatableTest):

  def _make_pkg(self, modules: Mapping[str, str]):
    """Makes a throwaway python package for testing import side-effects."""
    tmp = tempfile.mkdtemp()
    pkg_name = f"fake_models_{pathlib.Path(tmp).name}"
    pkg_dir = pathlib.Path(tmp) / pkg_name
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("")
    for mod_name, body in modules.items():
      (pkg_dir / f"{mod_name}.py").write_text(textwrap.dedent(body))
    sys.path.insert(0, tmp)
    self.addCleanup(lambda: sys.path.remove(tmp))

    pkg = importlib.import_module(pkg_name)
    self.addCleanup(
        lambda: [
            sys.modules.pop(m, None)
            for m in list(sys.modules)
            if m.startswith(pkg_name)
        ]
    )
    return pkg

  def test_imports_all_submodules(self):
    pkg = self._make_pkg({"a": "LOADED='a'", "b": "LOADED='b'"})
    self.assertEqual(discovery_lib.import_submodules(pkg), [])
    self.assertIn(f"{pkg.__name__}.a", sys.modules)
    self.assertIn(f"{pkg.__name__}.b", sys.modules)

  def test_broken_module_surfaced_not_swallowed(self):
    pkg = self._make_pkg(
        {"good": "LOADED=True", "broken": "raise RuntimeError('boom')"}
    )
    failures = discovery_lib.import_submodules(pkg)
    self.assertLen(failures, 1)
    self.assertIsInstance(failures[0], discovery_lib.ImportFailure)
    self.assertIn("broken", failures[0].module)
    self.assertIn("boom", str(failures[0]))

  def test_one_broken_module_does_not_block_others(self):
    pkg = self._make_pkg(
        {"broken": "raise RuntimeError('boom')", "good": "LOADED=True"}
    )
    discovery_lib.import_submodules(pkg)
    self.assertIn(f"{pkg.__name__}.good", sys.modules)

  def test_load_registry_collects_decorated_and_procedural_specs(self):
    pkg = self._make_pkg({
        "decorated": (
            """
            from perflab.core import descriptors
            from perflab.core import registry as registry_lib

            @registry_lib.benchmark(
                step=descriptors.Forward(),
                presubmit=registry_lib.PresubmitPolicy.RUN,
                workload=None,
            )
            def discovered_probe():
              return descriptors.ModelInputs(model="m")

            ALIAS = discovered_probe
            """
        ),
        "procedural": (
            """
            from perflab.core import descriptors
            from perflab.core import registry as registry_lib

            SPECS = (
                registry_lib.make_spec(
                    factory=lambda: descriptors.ModelInputs(model="p"),
                    step=descriptors.Forward(),
                    name="proc_probe",
                    presubmit=registry_lib.PresubmitPolicy.RUN,
                    workload=None,
                ),
            )
            """
        ),
        "reexporter": (
            """
            import importlib

            discovered_probe = importlib.import_module(
                f"{__package__}.decorated"
            ).discovered_probe
            SPECS = importlib.import_module(f"{__package__}.procedural").SPECS
            """
        ),
    })
    registry, failures = loader_lib.load_registry(pkg)
    self.assertIsInstance(registry, registry_lib.Registry)
    self.assertEqual(failures, ())
    self.assertEqual(set(registry), {"discovered_probe", "proc_probe"})

  def test_load_registry_keeps_helper_built_specs(self):
    helper_pkg = self._make_pkg({
        "helper": (
            """
            from perflab.core import descriptors
            from perflab.core import registry as registry_lib

            def build(name):
              def factory():
                return descriptors.ModelInputs(model=name)
              return (
                  registry_lib.make_spec(
                      factory=factory,
                      step=descriptors.Forward(),
                      name=name,
                      presubmit=registry_lib.PresubmitPolicy.RUN,
                      workload=None,
                  ),
              )
            """
        ),
    })
    suite_pkg = self._make_pkg({
        "suite": (
            f"""
            from {helper_pkg.__name__} import helper

            SPECS = helper.build("helper_probe")
            """
        ),
    })
    registry, failures = loader_lib.load_registry(suite_pkg)
    self.assertEqual(failures, ())
    self.assertEqual(set(registry), {"helper_probe"})

  def test_load_registry_rejects_duplicate_names_and_surfaces_import_errors(
      self,
  ):
    dup_pkg = self._make_pkg({
        "a": (
            """
            from perflab.core import descriptors
            from perflab.core import registry as registry_lib

            @registry_lib.benchmark(
                step=descriptors.Forward(),
                presubmit=registry_lib.PresubmitPolicy.RUN,
                workload=None,
            )
            def shared_name():
              return descriptors.ModelInputs(model="a")
            """
        ),
        "b": (
            """
            from perflab.core import descriptors
            from perflab.core import registry as registry_lib

            @registry_lib.benchmark(
                step=descriptors.Forward(),
                presubmit=registry_lib.PresubmitPolicy.RUN,
                workload=None,
            )
            def shared_name():
              return descriptors.ModelInputs(model="b")
            """
        ),
    })
    with self.assertRaisesRegex(ValueError, "duplicate benchmark name"):
      loader_lib.load_registry(dup_pkg)

    partial_pkg = self._make_pkg({
        "broken": "raise RuntimeError('kaboom')",
        "healthy": (
            """
            from perflab.core import descriptors
            from perflab.core import registry as registry_lib

            @registry_lib.benchmark(
                step=descriptors.Forward(),
                presubmit=registry_lib.PresubmitPolicy.RUN,
                workload=None,
            )
            def ok_probe():
              return descriptors.ModelInputs(model="ok")
            """
        ),
    })
    registry, failures = loader_lib.load_registry(partial_pkg)
    self.assertEqual(set(registry), {"ok_probe"})
    self.assertLen(failures, 1)
    self.assertIn("kaboom", str(failures[0]))


if __name__ == "__main__":
  absltest.main()
