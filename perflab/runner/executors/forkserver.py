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

"""Forkserver subprocess executor isolating each single-device benchmark case."""

from collections.abc import Iterator, Mapping, Sequence
import contextlib
import importlib
from multiprocessing import connection as mp_connection
import os
import sys
import traceback
from typing import Any

from absl import flags
from absl import logging
from torch_tpu._internal.distributed import multiprocessing
from perflab.core import config as config_lib
from perflab.core import device_ops as device_ops_lib
from perflab.core import result as result_lib
from perflab.runner import export as export_lib
from perflab.runner import loader
from perflab.runner import run_case as run_case_lib

SUBPROCESS_TIMEOUT_SECONDS = 900.0
EXIT_GRACE_SECONDS = 60.0

# Derived from the rewritten `config` import so preload/dynamic import paths
# resolve cleanly under both `torch_tpu.perflab` and top-level `perflab`.
_PERFLAB_PKG = config_lib.__name__.rsplit(".", 2)[0]

# Safe modules to preload into the forkserver process. Heavy or runtime-init
# modules (`torchtitan`, `torch_tpu.tests.module_registry`, `torch_xla2`, `jax`)
# are deliberately excluded so forked workers never inherit poisoned CUDA state
# or prematurely active TorchAx dispatch modes.
BASE_PRELOAD_MODULES: tuple[str, ...] = (
    "absl.flags",
    "absl.logging",
    f"{_PERFLAB_PKG}.core.config",
    f"{_PERFLAB_PKG}.core.metrics",
    f"{_PERFLAB_PKG}.core.result",
)


def preload_modules_for(framework_name: str) -> tuple[str, ...]:
  """Returns the safe forkserver preload list for `framework_name`."""
  if framework_name == "torch":
    return (
        *BASE_PRELOAD_MODULES,
        "torch",
        f"{_PERFLAB_PKG}.runner.run_case",
    )
  return BASE_PRELOAD_MODULES


def _load_worker_runtime(
    suite_module_name: str, framework_name: str
) -> tuple[Any, Any]:
  """Lazily imports the requested framework adapter and benchmark registry."""

  def _load_suite():
    suite_pkg = importlib.import_module(suite_module_name)
    registry, _ = loader.load_registry(suite_pkg)
    return registry

  if framework_name == "torchax":
    os.environ.setdefault(  # PY_ENVIRON_OK=benchmark
        "TORCH_DEVICE_BACKEND_AUTOLOAD", "0"
    )
    tax_mod = importlib.import_module(
        f"{_PERFLAB_PKG}.frameworks.torchax.framework"
    )
    registry = tax_mod.initialize_runtime(_load_suite)
    return tax_mod.TorchaxFramework(), registry
  if framework_name == "torch":
    torch_mod = importlib.import_module(
        f"{_PERFLAB_PKG}.frameworks.torch.torch_framework"
    )
    return torch_mod.TorchFramework(), _load_suite()
  raise ValueError(  # RAW_RAISE_OK=benchmark
      f"Unsupported framework: {framework_name!r}"
  )


@contextlib.contextmanager
def _temporary_env(overrides: Mapping[str, str]) -> Iterator[None]:
  """Temporarily applies `overrides` to `os.environ` and restores on exit."""
  if not overrides:
    yield
    return
  env = os.environ  # PY_ENVIRON_OK=benchmark
  previous = {k: env.get(k) for k in overrides}
  env.update(overrides)
  try:
    yield
  finally:
    for key, old_value in previous.items():
      if old_value is None:
        env.pop(key, None)
      else:
        env[key] = old_value


def _run_in_child(
    suite_module_name: str,
    framework_name: str,
    case: run_case_lib.CaseRef,
    config: config_lib.RunConfig,
    argv: Sequence[str],
    conn: mp_connection.Connection,
) -> None:
  """Child worker entry point running one `CaseRef` and returning `CaseResult`."""
  try:
    flags.FLAGS.set_default("alsologtostderr", True)
    flags.FLAGS(list(argv), known_only=True)
    logging.use_absl_handler()
    log_counter = getattr(logging, "_log_counter_per_token", None)
    if log_counter is not None:
      log_counter.clear()

    framework, registry = _load_worker_runtime(
        suite_module_name, framework_name
    )
    res = run_case_lib.run_case(
        case,
        framework,
        registry,
        config,
        device_ops_lib.SingleProcessCoordinator(),
    )
    conn.send(res)
  except Exception as exc:  # pylint: disable=broad-exception-caught
    logging.error(
        "Unhandled forkserver child error:\n%s", traceback.format_exc()
    )
    conn.send(
        result_lib.Failed(
            reason=export_lib.describe_failure(exc),
            is_infrastructure_error=True,
        )
    )
  finally:
    conn.close()
    logging.flush()
    sys.stdout.flush()
    sys.stderr.flush()


def _kill(process: Any) -> None:
  if process.is_alive():
    process.kill()
  process.join()


class ForkserverExecutor:
  """Runs each single-device benchmark case in an isolated forkserver child."""

  def __init__(
      self,
      *,
      suite_module_name: str,
      framework_name: str,
      config: config_lib.RunConfig,
      argv: Sequence[str] | None = None,
      timeout_seconds: float | None = SUBPROCESS_TIMEOUT_SECONDS,
      exit_grace_seconds: float = EXIT_GRACE_SECONDS,
  ) -> None:
    self._suite_module_name = suite_module_name
    self._framework_name = framework_name
    self._config = config
    self._argv = tuple(sys.argv if argv is None else argv)
    self._timeout_seconds = timeout_seconds
    self._exit_grace_seconds = exit_grace_seconds
    self._preload_modules = preload_modules_for(framework_name)
    self._ctx: Any = None

  def _spawn_env(self) -> dict[str, str]:
    if self._framework_name == "torchax":
      return {"TORCH_DEVICE_BACKEND_AUTOLOAD": "0"}
    return {}

  def __enter__(self) -> "ForkserverExecutor":
    ctx = multiprocessing.get_context("forkserver")
    set_preload = getattr(ctx, "set_forkserver_preload", None)
    if set_preload is not None and self._preload_modules:
      set_preload(list(self._preload_modules))
    self._ctx = ctx
    return self

  def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
    self._ctx = None

  def run(self, case: run_case_lib.CaseRef) -> result_lib.CaseResult:
    """Executes `case` in a fresh forkserver child process."""
    if self._ctx is None:
      raise RuntimeError(  # RAW_RAISE_OK=benchmark
          "ForkserverExecutor must be entered before run()."
      )
    parent_conn, child_conn = self._ctx.Pipe(duplex=False)
    process = self._ctx.Process(
        target=_run_in_child,
        args=(
            self._suite_module_name,
            self._framework_name,
            case,
            self._config,
            self._argv,
            child_conn,
        ),
    )
    with _temporary_env(self._spawn_env()):
      process.start()
    child_conn.close()

    try:
      if not parent_conn.poll(self._timeout_seconds):
        _kill(process)
        return result_lib.Failed(
            reason=(
                f"{case.test_name} reported no result within"
                f" {self._timeout_seconds} s; the child process was killed."
            ),
            is_infrastructure_error=True,
        )
      try:
        res = parent_conn.recv()
      except EOFError:
        process.join(self._exit_grace_seconds)
        _kill(process)
        return result_lib.Failed(
            reason=(
                f"{case.test_name} child process exited with code"
                f" {process.exitcode} before reporting a result."
            ),
            is_infrastructure_error=True,
        )
    finally:
      parent_conn.close()

    process.join(self._exit_grace_seconds)
    _kill(process)
    return res
