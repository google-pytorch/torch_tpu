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

"""Loads declarative `BenchmarkSpec` data from benchmark suite packages."""

import importlib
import pkgutil
import sys
import types

from perflab.core import discovery as discovery_lib
from perflab.core import registry as registry_lib


def _iter_module_spec_values(module: types.ModuleType):
  """Yields candidate `BenchmarkSpec` objects attached to `module`."""
  for value in vars(module).values():
    if isinstance(value, registry_lib.BenchmarkSpec):
      yield value
    elif (
        isinstance(value, (tuple, list))
        and value
        and all(isinstance(item, registry_lib.BenchmarkSpec) for item in value)
    ):
      yield from value


def _is_exported_by_module(
    spec: registry_lib.BenchmarkSpec, module_name: str
) -> bool:
  """Returns whether `module_name` exports this exact `spec` instance."""
  other = sys.modules.get(module_name)
  if other is None:
    return False
  return any(candidate is spec for candidate in _iter_module_spec_values(other))


def _is_owned_by_module(
    spec: registry_lib.BenchmarkSpec, module: types.ModuleType
) -> bool:
  """Returns whether `spec` is defined by `module` rather than imported."""
  factory_module = getattr(spec.factory, "__module__", None)
  if factory_module == module.__name__:
    return True
  # Procedural builders defined in helper modules (e.g.
  # `layer_utils.registration.layer_sweep_specs`) construct closures whose
  # `__module__` is the helper module rather than the suite module holding
  # `SPECS`. Ignore `spec` only when its factory's module exports it itself.
  return factory_module is None or not _is_exported_by_module(
      spec, factory_module
  )


def collect_module_specs(
    module: types.ModuleType,
) -> tuple[registry_lib.BenchmarkSpec, ...]:
  """Returns module-owned `BenchmarkSpec` objects exported by `module`.

  Collects both top-level `BenchmarkSpec` attributes (e.g. `@benchmark`
  definitions) and `tuple`/`list` attributes of `BenchmarkSpec` (e.g. `SPECS`),
  ignoring imported aliases from other modules and deduplicating aliases to the
  same `BenchmarkSpec` object within `module`. Distinct `BenchmarkSpec` objects
  sharing a name are kept so `Registry.from_specs` rejects the duplicate.

  Args:
    module: Imported suite module to inspect.
  """
  specs: list[registry_lib.BenchmarkSpec] = []
  seen_ids: set[int] = set()
  for spec in _iter_module_spec_values(module):
    if id(spec) in seen_ids:
      continue
    if not _is_owned_by_module(spec, module):
      continue
    seen_ids.add(id(spec))
    specs.append(spec)
  return tuple(specs)


def load_registry(
    package: types.ModuleType,
) -> tuple[registry_lib.Registry, tuple[discovery_lib.ImportFailure, ...]]:
  """Imports immediate submodules of `package` and collects their specs.

  Import errors from individual submodules are recorded and returned rather than
  aborting discovery. Duplicate benchmark names across distinct `BenchmarkSpec`
  objects always raise `ValueError`.

  Args:
    package: Python package whose immediate submodules contain benchmark specs.

  Returns:
    A `(registry, import_failures)` pair.
  """
  modules: list[types.ModuleType] = []
  failures: list[discovery_lib.ImportFailure] = []
  for info in sorted(
      pkgutil.iter_modules(package.__path__), key=lambda i: i.name
  ):
    full = f"{package.__name__}.{info.name}"
    try:
      modules.append(importlib.import_module(full))
    except Exception as exc:  # pylint: disable=broad-exception-caught,broad-except
      failures.append(discovery_lib.ImportFailure(module=full, error=exc))

  specs: list[registry_lib.BenchmarkSpec] = []
  seen_ids: set[int] = set()
  for module in modules:
    for spec in collect_module_specs(module):
      # Ignore the exact same `BenchmarkSpec` instance if re-exported by a
      # sibling module (e.g. `from other_suite import SPECS` when `SPECS` was
      # built via a helper module). Distinct objects with the same name still
      # fail inside `Registry.from_specs`.
      if id(spec) in seen_ids:
        continue
      seen_ids.add(id(spec))
      specs.append(spec)

  return registry_lib.Registry.from_specs(specs), tuple(failures)
