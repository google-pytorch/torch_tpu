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

"""Executor protocol for running single or distributed benchmark cases.

Kept free of `torch`, `jax`, and `xprof_adapter` imports so CLI orchestration
loads without initializing accelerator runtimes.
"""

from typing import Any, Protocol

from perflab.core import result as result_lib
from perflab.runner import run_case as run_case_lib


class Executor(Protocol):
  """Context-managed strategy for executing planned benchmark cases."""

  def __enter__(self) -> "Executor":
    """Prepares worker processes or runtime state for case execution."""
    ...

  def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
    """Tears down worker processes or runtime state."""
    ...

  def run(self, case: run_case_lib.CaseRef) -> result_lib.CaseResult:
    """Executes `case` and returns its picklable domain outcome."""
    ...
