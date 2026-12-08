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

"""Unified CLI entry point for single-device and distributed perflab runs.

Shared across narrow-dependency Blaze targets via `main = "run.py"`. Inspects
`--framework=torchax` on `sys.argv` before importing `torch` or `torch_tpu` so
TorchTPU backend autoload stays disabled when TorchAx registers its own backend.
"""

from collections.abc import Sequence
import importlib
import os
import sys
from typing import Any

_SUITE_SUBPACKAGES = {
    "models": "models",
    "distributed_models": "distributed_models",
    "layers": "layers",
}


def _flag_value_from_argv(argv: Sequence[str], flag_name: str) -> str | None:
  """Returns the last value supplied for `--<flag_name>` in `argv`, if any."""
  prefix = f"--{flag_name}="
  exact = f"--{flag_name}"
  value: str | None = None
  idx = 1
  while idx < len(argv):
    arg = argv[idx]
    if arg == "--":
      break
    if arg.startswith(prefix):
      value = arg[len(prefix) :]
    elif arg == exact and idx + 1 < len(argv):
      value = argv[idx + 1]
      idx += 1
    idx += 1
  return value


def _infer_defaults_from_argv0(argv0: str) -> tuple[str, ...]:
  """Infers default runner flags from the packaged binary name when omitted.

  External launchers invoke packaged MPM binaries directly without Blaze's rule
  `args`, so matching the binary name preserves their expected suite, framework,
  and executor until callers pass those flags explicitly.
  """
  basename = os.path.basename(argv0)
  if basename.startswith("distributed_"):
    return (
        "--suite=distributed_models",
        "--framework=torch",
        "--executor=distributed",
    )
  if basename.startswith("torchax_"):
    return (
        "--suite=models",
        "--framework=torchax",
        "--executor=forkserver",
    )
  if basename.startswith("torch_layer_benchmark"):
    return (
        "--suite=layers",
        "--framework=torch",
        "--executor=forkserver",
    )
  return (
      "--suite=models",
      "--framework=torch",
      "--executor=forkserver",
  )


def inject_defaults(argv: Sequence[str], defaults: Sequence[str]) -> list[str]:
  """Returns `argv` with each `--name=value` in `defaults` inserted if absent."""
  if not argv:
    return ["run.py", *defaults]
  missing = []
  for item in defaults:
    flag_name = item.lstrip("-").split("=", 1)[0]
    if _flag_value_from_argv(argv, flag_name) is None:
      missing.append(item)
  return [argv[0], *missing, *argv[1:]]


def _configure_pre_import_env(argv: Sequence[str]) -> None:
  """Disables TorchTPU privateuse1 autoload before importing `torch` for TorchAx."""
  framework = _flag_value_from_argv(argv, "framework")
  if framework == "torchax" or (
      framework is None
      and argv
      and os.path.basename(argv[0]).startswith("torchax_")
  ):
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"  # PY_ENVIRON_OK=benchmark


def _resolve_and_run(resolved_argv: Sequence[str]) -> int:
  """Lazily imports the selected suite, policy tables, framework, and executor."""
  from perflab import batch_sweep_benchmarks  # pylint: disable=g-import-not-at-top
  from perflab import known_failures  # pylint: disable=g-import-not-at-top
  from perflab.runner import loader  # pylint: disable=g-import-not-at-top
  from perflab.core import target as target_lib  # pylint: disable=g-import-not-at-top
  from perflab.runner import cli  # pylint: disable=g-import-not-at-top
  from perflab.runner import sharding  # pylint: disable=g-import-not-at-top

  # Derived from the rewritten `batch_sweep_benchmarks` import so dynamic
  # `importlib` calls resolve cleanly under both `torch_tpu.perflab` and
  # top-level `perflab`.
  perflab_pkg = batch_sweep_benchmarks.__name__.rsplit(".", 1)[0]
  suite_name = cli.SUITE.value
  framework_name = cli.FRAMEWORK.value
  executor_name = cli.EXECUTOR.value
  if executor_name == "distributed" and framework_name != "torch":
    raise ValueError(  # RAW_RAISE_OK=benchmark
        "--executor=distributed is only supported with --framework=torch;"
        f" got --framework={framework_name!r}."
    )
  suite_module_name = f"{perflab_pkg}.{_SUITE_SUBPACKAGES[suite_name]}"

  try:
    platform = target_lib.platform_from_env()
  except ValueError as exc:
    raise ValueError(  # RAW_RAISE_OK=benchmark
        f"Unsupported platform: {exc}"
    ) from exc

  base_target = target_lib.make_target(platform)

  def _load_suite():
    suite_pkg = importlib.import_module(suite_module_name)
    return loader.load_registry(suite_pkg)

  tax_mod: Any = None
  if framework_name == "torchax":
    tax_mod = importlib.import_module(
        f"{perflab_pkg}.frameworks.torchax.framework"
    )
    framework: Any = tax_mod.TorchaxFramework()
  else:
    torch_mod = importlib.import_module(
        f"{perflab_pkg}.frameworks.torch.torch_framework"
    )
    framework = torch_mod.TorchFramework(
        prepare_inputs=(executor_name != "distributed")
    )

  config = cli.build_run_config(
      platform,
      uses_xprof_device_time=framework.uses_xprof_device_time(base_target),
  )

  effective_executor = (
      "inproc"
      if executor_name == "forkserver" and not config.run_in_subprocess
      else executor_name
  )

  if (
      framework_name == "torchax"
      and effective_executor == "inproc"
      and not config.dry_run
  ):
    # In-process TorchAx executes in this process, so pre-import
    # `module_registry`, load suite modules, and then enable TorchAx globally.
    registry, import_failures = tax_mod.initialize_runtime(_load_suite)
  else:
    registry, import_failures = _load_suite()

  strategy = (
      sharding.ShardingStrategy.ROUND_ROBIN_POST_SKIP
      if effective_executor == "distributed"
      else sharding.ShardingStrategy.HASH_PRE_SKIP
  )

  def _make_executor() -> Any:
    if effective_executor == "inproc":
      inproc_mod = importlib.import_module(
          f"{perflab_pkg}.runner.executors.inproc"
      )
      return inproc_mod.InProcessExecutor(
          framework=framework,
          registry=registry,
          config=config,
      )
    if effective_executor == "forkserver":
      fork_mod = importlib.import_module(
          f"{perflab_pkg}.runner.executors.forkserver"
      )
      return fork_mod.ForkserverExecutor(
          suite_module_name=suite_module_name,
          framework_name=framework_name,
          config=config,
          argv=resolved_argv,
      )
    dist_mod = importlib.import_module(
        f"{perflab_pkg}.runner.executors.distributed"
    )
    return dist_mod.DistributedSpawnExecutor(
        suite_module_name=suite_module_name,
        config=config,
        timeout_seconds=config.distributed_target_timeout_seconds or None,
    )

  return cli.execute_run(
      suite_name=suite_name,
      framework=framework.framework,
      framework_supports=framework.supports,
      registry=registry,
      import_failures=import_failures,
      config=config,
      sharding_strategy=strategy,
      executor_factory=_make_executor,
      test_filter=cli.TEST_FILTER.value,
      flag_randomize_seed=cli.get_flag_randomize_seed(),
      batch_sweep_opt_ins=(
          batch_sweep_benchmarks.BATCH_SWEEP_BENCHMARKS
          if suite_name == "models"
          else {}
      ),
      known_failure_lookup=known_failures.get_known_failure_reason,
  )


def main(argv: Sequence[str] | None = None) -> None:
  """Main entry point shared by `perflab/run.py` and forwarding shims."""
  raw_argv = list(sys.argv if argv is None else argv)
  resolved_argv = inject_defaults(
      raw_argv, _infer_defaults_from_argv0(raw_argv[0] if raw_argv else "")
  )
  _configure_pre_import_env(resolved_argv)
  if _flag_value_from_argv(resolved_argv, "executor") == "distributed":
    import torch.multiprocessing as mp  # pylint: disable=g-import-not-at-top

    if mp.get_start_method(allow_none=True) is None:  # pyrefly: ignore[missing-attribute]
      mp.set_start_method("spawn")  # pyrefly: ignore[missing-attribute]

  from perflab.runner import cli  # pylint: disable=g-import-not-at-top

  cli.launch(lambda: _resolve_and_run(resolved_argv), argv=resolved_argv)


if __name__ == "__main__":
  main()
