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

"""Command-line flag parsing and unified benchmark execution loop."""

from collections.abc import Callable, Mapping, Sequence
import os
import sys
import time
from typing import cast

from absl import app
from absl import flags
from absl import logging
from torch_tpu._internal.distributed import multiprocessing
from perflab import batch_sweep_benchmarks
from perflab.core import config as config_lib
from perflab.core import descriptors
from perflab.core import discovery as discovery_lib
from perflab.core import mode as run_mode_lib
from perflab.core import registry as registry_lib
from perflab.core import result as result_lib
from perflab.core import target as target_lib
from perflab.runner import flags as flags_lib
from perflab.runner import planner
from perflab.runner import reporter as reporter_lib
from perflab.runner import sharding
from perflab.runner import sweep as sweep_lib
from perflab.runner.executors import protocol as executor_protocol

_DRY_RUN_OUTPUT_FILE = "test_targets.txt"

SUITE = flags.DEFINE_enum(  # PYTHON_FLAG_OK=benchmark
    "suite",
    "models",
    ["models", "distributed_models", "layers"],
    "Benchmark suite package to load.",
)
FRAMEWORK = flags.DEFINE_enum(  # PYTHON_FLAG_OK=benchmark
    "framework",
    "torch",
    ["torch", "torchax"],
    "Execution framework adapter to use.",
)
EXECUTOR = flags.DEFINE_enum(  # PYTHON_FLAG_OK=benchmark
    "executor",
    "forkserver",
    ["inproc", "forkserver", "distributed"],
    "Case isolation and process execution strategy.",
)
TEST_FILTER = flags.DEFINE_string(  # PYTHON_FLAG_OK=benchmark
    "test_filter",
    None,
    "Optional space-delimited filter over benchmark cases (falls back to"
    " TESTBRIDGE_TEST_ONLY). Supports wildcards, -pattern exclusions, and"
    " optional <Class>. / *. / test_benchmark_ prefixes.",
)


def build_run_config(
    platform: target_lib.Platform,
    *,
    uses_xprof_device_time: bool,
) -> config_lib.RunConfig:
  """Constructs a frozen `RunConfig` from parsed absl flags."""
  target = target_lib.make_target(platform)
  measure_cfg = flags_lib.measure_config_from_flags(
      uses_xprof_device_time=uses_xprof_device_time
  )
  profiling_cfg = config_lib.ProfilingConfig(
      enable_xprof=flags_lib.ENABLE_XPROF.value,
      capture_xprof=True,
  )
  sweep_cfg = config_lib.SweepConfig(
      enabled=flags_lib.BATCH_SWEEP.value,
      batch_sizes=flags_lib.parse_batch_sizes(
          flags_lib.BATCH_SWEEP_SIZES.value
      ),
      run_modes=flags_lib.parse_run_modes(
          flags_lib.BATCH_SWEEP_RUN_MODES.value
      ),
      only=flags_lib.BATCH_SWEEP_ONLY.value,
      min_improvement=flags_lib.BATCH_SWEEP_MIN_IMPROVEMENT.value,
      patience=flags_lib.BATCH_SWEEP_PATIENCE.value,
      patience_min_batch_size=flags_lib.BATCH_SWEEP_PATIENCE_MIN_BS.value,
  )
  return config_lib.RunConfig(
      target=target,
      run_scope=flags_lib.RUN_SCOPE.value,
      measure=measure_cfg,
      profiling=profiling_cfg,
      sweep=sweep_cfg,
      skip_behavior=cast(
          config_lib.SkipBehavior, flags_lib.SKIP_BEHAVIOR.value
      ),
      dry_run=flags_lib.DRY_RUN.value,
      run_in_subprocess=flags_lib.RUN_IN_SUBPROCESS.value,
      distributed_target_timeout_seconds=(
          flags_lib.DISTRIBUTED_TARGET_TIMEOUT_SECONDS.value
      ),
      fake_tensor_smoke=flags_lib.FAKE_TENSOR_MODE.value,
      count_flops=flags_lib.COUNT_FLOPS.value,
  )


def _write_dry_run_targets(
    cases_to_run: Sequence[planner.PlannedCase],
    *,
    env: Mapping[str, str],
) -> None:
  """Logs and writes runnable case names to `TEST_UNDECLARED_OUTPUTS_DIR`."""
  runnable = [c for c in cases_to_run if c.skip_reason is None]
  if not runnable:
    return
  output_dir = env.get("TEST_UNDECLARED_OUTPUTS_DIR")
  if not output_dir:
    raise RuntimeError(  # RAW_RAISE_OK=benchmark
        "Output directory not set using environment variable"
        " TEST_UNDECLARED_OUTPUTS_DIR"
    )
  txt_path = os.path.join(output_dir, _DRY_RUN_OUTPUT_FILE)
  os.makedirs(output_dir, exist_ok=True)
  with open(txt_path, mode="a", encoding="utf-8") as f:
    for case in runnable:
      logging.info(
          "[DRY RUN]: Would have run benchmark test method name %s",
          case.test_name,
      )
      f.write(case.test_name + "\n")


def get_flag_randomize_seed() -> str:
  """Returns `--test_randomize_ordering_seed` if explicitly passed on the CLI."""
  if (
      flags.FLAGS.is_parsed()
      and "test_randomize_ordering_seed" in flags.FLAGS
      and flags.FLAGS["test_randomize_ordering_seed"].present
  ):
    return str(flags.FLAGS.test_randomize_ordering_seed).strip()
  return ""


def execute_run(
    *,
    suite_name: str,
    framework: run_mode_lib.Framework,
    framework_supports: Callable[[descriptors.StepKind], bool],
    registry: Mapping[str, registry_lib.BenchmarkSpec],
    import_failures: Sequence[discovery_lib.ImportFailure],
    config: config_lib.RunConfig,
    sharding_strategy: sharding.ShardingStrategy,
    executor_factory: Callable[[], executor_protocol.Executor],
    test_filter: str | None = None,
    env: Mapping[str, str] | None = None,
    flag_randomize_seed: str = "",
    batch_sweep_opt_ins: (
        Mapping[str, batch_sweep_benchmarks.BatchSweepOptIn] | None
    ) = None,
    known_failure_lookup: planner.KnownFailureLookup | None = None,
) -> int:
  """Plans, optionally dry-runs, executes, reports, and returns an exit code."""
  active_env = os.environ if env is None else env  # PY_ENVIRON_OK=benchmark
  sharding.touch_shard_status_file(active_env)
  shard_index, total_shards = sharding.read_shard_env(active_env)
  node_rank = int(active_env.get("NODE_RANK", "0"))
  xml_output_file = active_env.get("XML_OUTPUT_FILE") or None
  resolved_filter = (
      test_filter
      if test_filter is not None
      else active_env.get("TESTBRIDGE_TEST_ONLY")
  )
  order_seed = sharding.resolve_order_seed(active_env)
  randomize_seed = sharding.resolve_randomize_seed(
      active_env, flag_seed=flag_randomize_seed
  )

  plan = planner.plan_cases(
      registry,
      framework=framework,
      framework_supports=framework_supports,
      config=config,
      sharding_strategy=sharding_strategy,
      test_filter=resolved_filter,
      order_seed=order_seed,
      randomize_seed=randomize_seed,
      shard_index=shard_index,
      total_shards=total_shards,
      batch_sweep_opt_ins=batch_sweep_opt_ins,
      known_failure_lookup=known_failure_lookup,
  )

  # Handle --dry_run before constructing an executor or reporter.
  if config.dry_run:
    if import_failures:
      reason = "benchmark module(s) failed to import:\n  " + "\n  ".join(
          str(f) for f in import_failures
      )
      logging.error("%s", reason)
      if xml_output_file:
        records = (
            [
                reporter_lib.CaseRecord(
                    test_name="test_benchmark_imports",
                    status=reporter_lib.XmlStatus.FAILED,
                    reason=reason,
                )
            ]
            if shard_index == 0
            else []
        )
        reporter_lib.write_junit_xml(
            xml_output_file,
            suite_name=suite_name,
            classname=f"perflab.{suite_name}.{config.target.platform.value}",
            records=records,
        )
      return 1
    if plan.total_matched == 0:
      logging.error(
          "No matching benchmark targets found for platform %s with filter %r.",
          config.target.platform.value,
          resolved_filter,
      )
      if xml_output_file:
        reporter_lib.write_junit_xml(
            xml_output_file,
            suite_name=suite_name,
            classname=f"perflab.{suite_name}.{config.target.platform.value}",
            records=[],
        )
      return 1
    _write_dry_run_targets(plan.shard_cases, env=active_env)
    if xml_output_file:
      reporter_lib.write_junit_xml(
          xml_output_file,
          suite_name=suite_name,
          classname=f"perflab.{suite_name}.{config.target.platform.value}",
          records=[],
      )
    return 0

  reporter = reporter_lib.Reporter(
      platform=config.target.platform,
      framework=framework,
      suite_name=suite_name,
      node_rank=node_rank,
      shard_index=shard_index,
      xml_output_file=xml_output_file,
  )
  reporter.emit_import_failures(import_failures)

  if plan.total_matched == 0:
    if not import_failures:
      logging.error(
          "No matching benchmark targets found for platform %s with filter %r.",
          config.target.platform.value,
          resolved_filter,
      )
      reporter.finish()
      return 1
    return reporter.finish()

  for skipped_case in plan.shared_skips:
    export_mode = "known_failure" if skipped_case.is_known_failure else "none"
    reporter.record(
        skipped_case,
        result_lib.Skipped(
            reason=skipped_case.skip_reason or "",
            export_mode=export_mode,
        ),
        shared=True,
    )

  if not plan.shard_cases:
    logging.info(
        "Shard %d/%d has 0 assigned benchmark case(s) (%d matched globally).",
        shard_index,
        total_shards,
        plan.total_matched,
    )
    return reporter.finish()

  sweep_controller = sweep_lib.SweepController(config.sweep)
  runnable_on_shard = [c for c in plan.shard_cases if c.skip_reason is None]
  if not runnable_on_shard:
    for case in plan.shard_cases:
      export_mode = "known_failure" if case.is_known_failure else "none"
      reporter.record(
          case,
          result_lib.Skipped(
              reason=case.skip_reason or "",
              export_mode=export_mode,
          ),
      )
    return reporter.finish()

  logging.info(
      "Running %d benchmark case(s) (%d runnable) on shard %d/%d for %s.",
      len(plan.shard_cases),
      len(runnable_on_shard),
      shard_index,
      total_shards,
      config.target.platform.value,
  )
  with executor_factory() as executor:
    for case in plan.shard_cases:
      if case.skip_reason is not None:
        export_mode = "known_failure" if case.is_known_failure else "none"
        reporter.record(
            case,
            result_lib.Skipped(
                reason=case.skip_reason,
                export_mode=export_mode,
            ),
        )
        continue
      if case.ref.batch_size is not None:
        stop_reason = sweep_controller.get_stop_reason(
            case.spec.name, case.ref.run_mode, case.ref.batch_size
        )
        if stop_reason is not None:
          reporter.record(
              case,
              result_lib.Skipped(reason=stop_reason, export_mode="batch_sweep"),
          )
          continue

      start = time.monotonic()
      res = executor.run(case.ref)
      duration = time.monotonic() - start

      if case.expect_failure:
        if isinstance(res, result_lib.OutOfMemory) or (
            isinstance(res, result_lib.Failed)
            and not res.is_infrastructure_error
        ):
          reporter.record_expected_failure(case, duration_seconds=duration)
        elif isinstance(res, result_lib.Failed):
          reporter.record_unexported_failure(
              case,
              reason=res.reason,
              duration_seconds=duration,
          )
        elif isinstance(res, result_lib.Skipped):
          reporter.record(case, res, duration_seconds=duration)
        else:
          reporter.record_unexported_failure(
              case,
              reason=(
                  f"Expected {case.name} to fail under"
                  " skip_behavior=assert_raise, but it succeeded."
              ),
              duration_seconds=duration,
          )
        continue

      reporter.record(
          case,
          res,
          duration_seconds=duration,
      )
      sweep_controller.note_result(
          case.spec.name, case.ref.run_mode, case.ref.batch_size, res
      )

  return reporter.finish()


def launch(
    resolve_and_run: Callable[[], int],
    *,
    argv: Sequence[str] | None = None,
) -> None:
  """Enters `absl.app` through `multiprocessing.handle_test_main` with stderr logs."""

  def _main(parsed_argv: Sequence[str]) -> None:
    if len(parsed_argv) > 1:
      raise app.UsageError(  # RAW_RAISE_OK=benchmark
          f"Unexpected positional arguments: {list(parsed_argv[1:])}"
      )
    exit_code = resolve_and_run()
    if exit_code:
      sys.exit(exit_code)

  flags.FLAGS.set_default("alsologtostderr", True)
  parsed_input = None if argv is None else list(argv)
  # Use `handle_test_main` rather than forwarding `argv` to `handle_main` so
  # spawned forkserver processes keep empty `app.run` kwargs instead of caching
  # their raw `-c <cmd>` bootstrap argv for later child processes.
  multiprocessing.handle_test_main(lambda: app.run(_main, argv=parsed_input))
