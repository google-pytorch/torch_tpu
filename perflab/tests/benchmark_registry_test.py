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

"""Tests that the BAP benchmark registry matches the benchmark harness.

BAP runs the benchmarks of perflab/benchmark_registry.pbtxt on GCP and ingests
only the TensorBoard scalars that match a metric pattern of the benchmark, so a
metric that no pattern matches never reaches the benchmark dashboards.
"""

from collections.abc import Set
import contextlib
import dataclasses
import os
import re

from absl.testing import absltest
from perflab import batch_sweep_benchmarks
from perflab import config as config_lib
from perflab import device_ops as device_ops_lib
from perflab import export as export_lib
from perflab import flags as flags_lib
from perflab import measure as measure_lib
from perflab import mode as mode_lib
from perflab import target as target_lib
from perflab import workload as workload_lib
from tests import repo_paths
from tests import seed_test_utils

_REGISTRY_PATH = "perflab/benchmark_registry.pbtxt"
_TORCH_BENCHMARK_SCRIPT = "perflab/torch_benchmark_test.py"
_LAYER_BENCHMARK_SCRIPT = "perflab/torch_layer_benchmark_test.py"
_DISTRIBUTED_RUNNER_SCRIPT = "perflab/distributed_runner.py"

# The scripts that run every case on a single device.
_SINGLE_DEVICE_SCRIPTS = (_TORCH_BENCHMARK_SCRIPT, _LAYER_BENCHMARK_SCRIPT)

# The sharded suites, and the script that each runs. A shard of a suite is named
# `<suite>_shard_<index>_of_<number of shards>`. Only the regular model shards
# are named `torch_*`: the OSS MLCompass config (oss.pbtxt), which tracks
# regressions and sends alerts, selects benchmarks by that prefix. The layer
# shards stay out of it, and so does the batch sweep, which
# oss_batch_sweep_config.pbtxt tracks as data only.
_TORCH_BENCHMARKS_SUITE = "torch_benchmarks"
_LAYER_BENCHMARKS_SUITE = "layer_benchmarks"
_BATCH_SWEEP_SUITE = "batch_sweep"
_SHARDED_SUITE_SCRIPTS = {
    _TORCH_BENCHMARKS_SUITE: _TORCH_BENCHMARK_SCRIPT,
    _LAYER_BENCHMARKS_SUITE: _LAYER_BENCHMARK_SCRIPT,
    _BATCH_SWEEP_SUITE: _TORCH_BENCHMARK_SCRIPT,
}

# The name of a shard, whose groups are its suite, its index and the number of
# shards of the suite.
_SHARD_NAME_RE = re.compile(r"^(\w+?)_shard_(\d+)_of_(\d+)$")

# The only environment of the batch sweep: nightly_benchmarks.yml runs the
# sweep in its own daily GPU run, and the TPU curves come from the internal TPU
# sweep.
_BATCH_SWEEP_ENVIRONMENT = "gpu-b200"

# The batch sweep flags of torch_benchmark_test.
_BATCH_SWEEP_FLAG = "--batch_sweep"
_BATCH_SWEEP_ONLY_FLAG = "--batch_sweep_only"
_BATCH_SWEEP_RUN_MODES_FLAG = f"--{flags_lib.BATCH_SWEEP_RUN_MODES.name}"

# With CUDA graphs, perflab under-reports the peak device memory of a case,
# which the batch sweep compares across platforms.
_CUDA_GRAPHS_ENV_VAR = "TORCHINDUCTOR_CUDAGRAPHS"

# The OSS export adapter writes these next to the metrics of a benchmark case,
# and a batch sweep case that runs out of memory exports `out_of_memory`.
_STATUS_METRICS = (
    "wall_time",
    "succeeded",
    "skipped",
    export_lib.OUT_OF_MEMORY_METRIC,
)

# An example test name, under which the OSS export adapter writes the metrics
# of a case: torch_tpu/<platform>/<benchmark>/<run mode>/<framework>.
_TEST_NAME = "torch_tpu/v7_1x1x1/model_forward/compiled/torch"

# The torch_benchmark_test flag that makes it count the model FLOPs of each case
# and export the FLOPs metrics.
_COUNT_FLOPS_FLAG = "--count_flops"

_NAME_RE = re.compile(r'^  name: "([^"]+)"$')
_PATTERN_RE = re.compile(r'^  metrics \{ pattern: "([^"]+)"')
_ACTION_INPUT_RE = re.compile(
    r'^\s+(?:workload_)?action_inputs \{ key: "(\w+)" value: "([^"]*)" \}$'
)
_ENVIRONMENT_RE = re.compile(r'^    id: "([^"]+)"$')
_CONTAINER_IMAGE_RE = re.compile(r'^    container_image: "([^"]+)"$')


@dataclasses.dataclass
class _Benchmark:
  """The parts of a registry `benchmarks` entry that the tests check."""

  name: str = ""
  script: str = ""
  runtime_flags: list[str] = dataclasses.field(default_factory=list)
  env_vars: dict[str, str] = dataclasses.field(default_factory=dict)
  # Environment id -> hardware-specific environment variables.
  env_vars_hw: dict[str, dict[str, str]] = dataclasses.field(
      default_factory=dict
  )
  metric_patterns: list[str] = dataclasses.field(default_factory=list)
  # Environment id -> the lines of its `environment_configs` (runner, container,
  # torch version, ...).
  environments: dict[str, list[str]] = dataclasses.field(default_factory=dict)


def _parse_env_vars(value: str) -> dict[str, str]:
  return dict(pair.split("=", 1) for pair in value.split(",") if pair)


def _suite(benchmark: _Benchmark) -> str | None:
  """Returns the sharded suite of `benchmark`, or None if it is not a shard."""
  match = _SHARD_NAME_RE.match(benchmark.name)
  return match.group(1) if match else None


def _batch_sweep_run_modes(benchmark: _Benchmark) -> frozenset[str]:
  """Returns the run modes that a batch sweep shard sweeps.

  Those of its `--batch_sweep_run_modes`, or else the default of the flag.

  Args:
    benchmark: A batch sweep shard.
  """
  prefix = f"{_BATCH_SWEEP_RUN_MODES_FLAG}="
  values = [
      flag.removeprefix(prefix)
      for flag in benchmark.runtime_flags
      if flag.startswith(prefix)
  ]
  if not values:
    return frozenset(flags_lib.BATCH_SWEEP_RUN_MODES.default)
  return frozenset(values[-1].split(","))


def _parse_registry(text: str) -> list[_Benchmark]:
  """Parses the registry, whose entries keep one field per line."""
  benchmarks = []
  environment = None
  in_environment = False
  for line in text.splitlines():
    if line == "benchmarks {":
      benchmarks.append(_Benchmark())
      continue
    if not benchmarks:
      continue
    benchmark = benchmarks[-1]
    if line == "  environment_configs {":
      in_environment = True
      environment = None
    elif in_environment and line == "  }":
      in_environment = False
    if match := _NAME_RE.match(line):
      benchmark.name = match.group(1)
    elif match := _PATTERN_RE.match(line):
      benchmark.metric_patterns.append(match.group(1))
    elif match := _ENVIRONMENT_RE.match(line):
      environment = match.group(1)
      benchmark.environments[environment] = []
    elif match := _ACTION_INPUT_RE.match(line):
      key, value = match.groups()
      if key == "script":
        benchmark.script = value
      elif key == "runtime_flags":
        benchmark.runtime_flags = value.split()
      elif key == "env_vars":
        benchmark.env_vars = _parse_env_vars(value)
      elif key == "env_vars_hw":
        benchmark.env_vars_hw[environment] = _parse_env_vars(value)
    if in_environment and environment in benchmark.environments:
      benchmark.environments[environment].append(line)
  return benchmarks


class _Step:
  """Step whose execution is a no-op."""

  supports_pipelining = False

  def prepare(self):
    pass

  def materialize(self):
    pass

  def run(self):
    return None

  def reset(self):
    pass


class _BackendOps:
  """Minimal capability bundle reporting peak memory and synthetic event time."""

  can_reset_peak = True

  def await_result(self, out):
    del out

  def launch_result(self, out):
    del out

  def check_result(self, out):
    del out

  def is_out_of_memory(self, exc):
    del exc
    return False

  def reset_peak(self):
    pass

  def release_cached(self):
    pass

  def all_max(self, value):
    return value

  def host_barrier(self) -> None:
    pass

  def peak_mb(self):
    return 1.0

  def allocated_mb(self):
    return 1.0

  def count(self):
    return 0


class _ConstantDeviceTimeSession:

  def step(self, step_index):
    del step_index
    return contextlib.nullcontext()

  def result(self):
    return device_ops_lib.DeviceTimeResult(average_seconds=0.5)


class _ConstantDeviceTimeProbe:

  @contextlib.contextmanager
  def session(self, num_steps, *, clock):
    del num_steps, clock
    yield _ConstantDeviceTimeSession()


def _exported_metrics(count_flops: bool = False) -> Set[str]:
  """Returns the metrics that a successful GCP benchmark case exports.

  Args:
    count_flops: Whether the case is run with `--count_flops`, which also
      exports the FLOPs metrics of the case.
  """
  ops = _BackendOps()
  backend = device_ops_lib.Backend(
      sync=ops,
      coordinator=ops,
      memory=ops,
      compile_counter=ops,
      device_time=_ConstantDeviceTimeProbe(),
  )
  config = config_lib.MeasureConfig(
      min_warmup_steps=2,
      max_warmup_steps=2,
      post_warmup_steps=1,
  )
  metrics = measure_lib.measure(_Step(), backend, config, name="registry_test")
  # As the benchmark binaries set it for a case whose workload is known.
  metrics = dataclasses.replace(
      metrics,
      step_work=workload_lib.StepWork(
          workload=workload_lib.Workload(batch_size=2, seq_len=8),
          samples_per_step=2,
          tokens_per_step=16,
      ),
  )
  if count_flops:
    # As torch_benchmark_test sets them for a counted case on a device whose
    # peak FLOP/s are known.
    metrics = dataclasses.replace(
        metrics,
        model_flops_per_step=1e12,
        peak_flops_per_second=1e15,
    )
  return set(metrics.metric_map()) | set(_STATUS_METRICS)


class BenchmarkRegistryTest(seed_test_utils.RepeatableTest):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    path = os.path.join(repo_paths.get_repo_root_in_runfiles(), _REGISTRY_PATH)
    with open(path, encoding="utf-8") as f:
      cls.benchmarks = _parse_registry(f.read())

  def test_registry_is_parsed(self):
    self.assertNotEmpty(self.benchmarks)
    for benchmark in self.benchmarks:
      with self.subTest(benchmark=benchmark.name):
        self.assertTrue(benchmark.name)
        self.assertIn(
            benchmark.script,
            (
                _TORCH_BENCHMARK_SCRIPT,
                _LAYER_BENCHMARK_SCRIPT,
                _DISTRIBUTED_RUNNER_SCRIPT,
            ),
        )
        self.assertNotEmpty(benchmark.env_vars_hw)
        self.assertNotEmpty(benchmark.metric_patterns)

  def test_every_exported_metric_is_ingested(self):
    exported_metrics = _exported_metrics()
    for benchmark in self.benchmarks:
      for metric in sorted(exported_metrics):
        with self.subTest(benchmark=benchmark.name, metric=metric):
          tag = f"{_TEST_NAME}/{metric}"
          self.assertTrue(
              any(re.match(p, tag) for p in benchmark.metric_patterns),
              msg=f"no metric pattern of {benchmark.name} matches {tag}",
          )

  def test_every_flops_metric_is_ingested(self):
    flops_metrics = _exported_metrics(count_flops=True) - _exported_metrics()
    self.assertNotEmpty(flops_metrics)
    counted = [
        b for b in self.benchmarks if _COUNT_FLOPS_FLAG in b.runtime_flags
    ]
    self.assertNotEmpty(counted)
    for benchmark in counted:
      with self.subTest(benchmark=benchmark.name):
        # Only torch_benchmark_test counts FLOPs.
        self.assertEqual(benchmark.script, _TORCH_BENCHMARK_SCRIPT)
      for metric in sorted(flops_metrics):
        with self.subTest(benchmark=benchmark.name, metric=metric):
          tag = f"{_TEST_NAME}/{metric}"
          self.assertTrue(
              any(re.match(p, tag) for p in benchmark.metric_patterns),
              msg=f"no metric pattern of {benchmark.name} matches {tag}",
          )

  def test_flops_metrics_are_ingested_only_when_counted(self):
    flops_metrics = _exported_metrics(count_flops=True) - _exported_metrics()
    for benchmark in self.benchmarks:
      if _COUNT_FLOPS_FLAG in benchmark.runtime_flags:
        continue
      for metric in sorted(flops_metrics):
        with self.subTest(benchmark=benchmark.name, metric=metric):
          tag = f"{_TEST_NAME}/{metric}"
          self.assertFalse(
              any(re.match(p, tag) for p in benchmark.metric_patterns),
              msg=f"{benchmark.name} does not count FLOPs but ingests {tag}",
          )

  def test_single_device_benchmarks_are_shards_of_their_script_suites(self):
    for benchmark in self.benchmarks:
      if benchmark.script not in _SINGLE_DEVICE_SCRIPTS:
        continue
      with self.subTest(benchmark=benchmark.name):
        suite = _suite(benchmark)
        self.assertIn(suite, _SHARDED_SUITE_SCRIPTS)
        self.assertEqual(benchmark.script, _SHARDED_SUITE_SCRIPTS[suite])

  def _assert_shards_cover_every_index_once(self, suite: str):
    """Checks that the shards of `suite` run each of its cases exactly once."""
    shards = [b for b in self.benchmarks if _suite(b) == suite]
    self.assertNotEmpty(shards)
    total_shards = {int(b.env_vars["TEST_TOTAL_SHARDS"]) for b in shards}
    self.assertLen(total_shards, 1)
    (total,) = total_shards
    self.assertCountEqual(
        [int(b.env_vars["TEST_SHARD_INDEX"]) for b in shards], range(total)
    )
    for benchmark in shards:
      with self.subTest(benchmark=benchmark.name):
        match = _SHARD_NAME_RE.match(benchmark.name)
        self.assertEqual(
            (int(match.group(2)), int(match.group(3))),
            (int(benchmark.env_vars["TEST_SHARD_INDEX"]), total),
        )

  def test_torch_benchmark_shards_cover_every_index_once(self):
    self._assert_shards_cover_every_index_once(_TORCH_BENCHMARKS_SUITE)

  def test_layer_benchmark_shards_cover_every_index_once(self):
    self._assert_shards_cover_every_index_once(_LAYER_BENCHMARKS_SUITE)

  def test_batch_sweep_shards_cover_every_index_once(self):
    self._assert_shards_cover_every_index_once(_BATCH_SWEEP_SUITE)

  def test_batch_sweep_sweeps_every_cuda_run_mode(self):
    # The TPU-vs-GPU comparison pairs the curves of each run mode that both
    # platforms run, so the B200 sweep sweeps every run mode of CUDA.
    cuda_run_modes = {
        mode.value
        for mode in mode_lib.modes_for(
            mode_lib.Framework.TORCH, target_lib.DeviceKind.CUDA
        )
    }
    shards = [b for b in self.benchmarks if _suite(b) == _BATCH_SWEEP_SUITE]
    self.assertNotEmpty(shards)
    for benchmark in shards:
      with self.subTest(benchmark=benchmark.name):
        self.assertSetEqual(_batch_sweep_run_modes(benchmark), cuda_run_modes)

  def test_batch_sweep_has_one_shard_per_curve(self):
    # perflab deals the sweep curves (one per swept benchmark and run mode)
    # round-robin over the shards, so with one shard per curve, each shard runs
    # exactly one curve.
    shards = [b for b in self.benchmarks if _suite(b) == _BATCH_SWEEP_SUITE]
    self.assertNotEmpty(shards)
    run_modes = {_batch_sweep_run_modes(b) for b in shards}
    self.assertLen(run_modes, 1)
    (run_modes,) = run_modes
    self.assertLen(
        shards,
        len(batch_sweep_benchmarks.BATCH_SWEEP_BENCHMARKS) * len(run_modes),
    )

  def test_only_the_batch_sweep_runs_the_batch_sweep(self):
    for benchmark in self.benchmarks:
      with self.subTest(benchmark=benchmark.name):
        is_batch_sweep = _suite(benchmark) == _BATCH_SWEEP_SUITE
        self.assertEqual(
            _BATCH_SWEEP_FLAG in benchmark.runtime_flags, is_batch_sweep
        )
        if is_batch_sweep:
          # Only the sweep cases, so that the sweep does not duplicate the
          # regular shards' results.
          self.assertIn(_BATCH_SWEEP_ONLY_FLAG, benchmark.runtime_flags)

  def test_batch_sweep_runs_on_b200_without_cuda_graphs(self):
    for benchmark in self.benchmarks:
      if _suite(benchmark) != _BATCH_SWEEP_SUITE:
        continue
      with self.subTest(benchmark=benchmark.name):
        self.assertEqual(
            list(benchmark.env_vars_hw),
            [_BATCH_SWEEP_ENVIRONMENT],
            msg=(
                "nightly_benchmarks.yml runs the batch sweep only on"
                f" {_BATCH_SWEEP_ENVIRONMENT}"
            ),
        )
        for env_vars in (benchmark.env_vars, *benchmark.env_vars_hw.values()):
          self.assertNotIn(_CUDA_GRAPHS_ENV_VAR, env_vars)

  def test_batch_sweep_runs_in_the_environment_of_the_b200_benchmarks(self):
    # The comparison takes each benchmark's best B200 throughput from the
    # sweep, so the sweep must run on the runner, container and torch version
    # of the regular B200 benchmarks: bump both together.
    (reference,) = [
        b.environments[_BATCH_SWEEP_ENVIRONMENT]
        for b in self.benchmarks
        if _suite(b) == _TORCH_BENCHMARKS_SUITE
        and b.env_vars.get("TEST_SHARD_INDEX") == "0"
    ]
    self.assertNotEmpty(reference)
    for benchmark in self.benchmarks:
      if _suite(benchmark) not in (_TORCH_BENCHMARKS_SUITE, _BATCH_SWEEP_SUITE):
        continue
      with self.subTest(benchmark=benchmark.name):
        self.assertSequenceEqual(
            benchmark.environments[_BATCH_SWEEP_ENVIRONMENT], reference
        )

  def test_every_batch_sweep_metric_is_ingested(self):
    # A batch sweep case exports its metrics under its batch size.
    exported_metrics = _exported_metrics(count_flops=True)
    batch_sweep_test_name = f"{_TEST_NAME}/{export_lib.batch_size_key(16)}"
    for benchmark in self.benchmarks:
      if _suite(benchmark) != _BATCH_SWEEP_SUITE:
        continue
      self.assertIn(_COUNT_FLOPS_FLAG, benchmark.runtime_flags)
      for metric in sorted(exported_metrics):
        with self.subTest(benchmark=benchmark.name, metric=metric):
          tag = f"{batch_sweep_test_name}/{metric}"
          self.assertTrue(
              any(re.match(p, tag) for p in benchmark.metric_patterns),
              msg=f"no metric pattern of {benchmark.name} matches {tag}",
          )

  def test_platforms_match_the_script(self):
    for benchmark in self.benchmarks:
      for environment, env_vars in benchmark.env_vars_hw.items():
        with self.subTest(benchmark=benchmark.name, environment=environment):
          platform = target_lib.Platform(env_vars["BENCHMARK_PLATFORM"])
          topology = target_lib.make_target(platform).platform_spec.topology
          num_devices = topology.nnodes * topology.nprocs_per_node
          if benchmark.script in _SINGLE_DEVICE_SCRIPTS:
            # torch_benchmark_test and torch_layer_benchmark_test run every
            # case on a single device.
            self.assertEqual(num_devices, 1)
          else:
            # distributed_runner, the only other script that
            # test_registry_is_parsed allows, runs on several devices.
            self.assertGreater(num_devices, 1)

  def test_container_images_are_pinned_by_digest(self):
    for benchmark in self.benchmarks:
      for environment, lines in benchmark.environments.items():
        with self.subTest(benchmark=benchmark.name, environment=environment):
          images = [
              match.group(1)
              for line in lines
              if (match := _CONTAINER_IMAGE_RE.match(line))
          ]
          self.assertLen(images, 1)
          self.assertRegex(images[0], r"@sha256:[0-9a-f]{64}$")


if __name__ == "__main__":
  absltest.main()
