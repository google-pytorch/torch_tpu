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

"""Provides logic to resolve benchmark cases."""

import collections
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
import hashlib
import os
import random
from typing import Any
import unittest

from absl import flags
from absl import logging
from absl.testing import absltest
from perflab import batch_sweep_benchmarks
from perflab import context as context_lib
from perflab import descriptors
from perflab import flags as flags_lib
from perflab import known_failures
from perflab import mode as mode_lib
from perflab import registry as registry_lib
from perflab import run_mode as run_mode_lib
from perflab import target as target_lib

# The benchmark and run mode of a case, and the batch size of a batch sweep
# case.
CaseParams = (
    tuple[registry_lib.BenchmarkSpec, run_mode_lib.RunMode]
    | tuple[registry_lib.BenchmarkSpec, run_mode_lib.RunMode, int]
)
# A case as `get_cases` and `get_batch_sweep_cases` yield it: its name, then its
# `CaseParams`.
Case = (
    tuple[str, registry_lib.BenchmarkSpec, run_mode_lib.RunMode]
    | tuple[str, registry_lib.BenchmarkSpec, run_mode_lib.RunMode, int]
)

_MAX_ABSLTEST_SEED = 4294967295


def _case_order_key(name: str, seed: str) -> str:
  """Returns a deterministic hash key for ordering benchmark cases."""
  payload = f"{seed}:{name}" if seed else name
  return hashlib.sha256(payload.encode("utf-8")).hexdigest()


case_order_key = _case_order_key


def _stable_shard_hash(name: str) -> int:
  """Returns a hash of `name` that never changes across commits or processes."""
  digest = hashlib.sha256(name.encode("utf-8")).digest()
  return int.from_bytes(digest[:8], "big")


stable_shard_hash = _stable_shard_hash


def _get_order_seed(env: Mapping[str, str] | None = None) -> str:
  """Resolves the benchmark ordering seed from environment variables."""
  if env is None:
    env = os.environ  # PY_ENVIRON_OK=benchmark
  seed = env.get("TORCH_TPU_BENCHMARK_ORDER_SEED", "").strip()
  if seed:
    return seed
  fallback = env.get("TEST_RANDOMIZE_ORDERING_SEED", "").strip()
  if fallback and fallback not in ("0", "random"):
    return fallback
  return ""


def seed_to_int(seed: str) -> int:
  """Converts an arbitrary seed string into a valid positive absltest seed."""
  cleaned = seed.strip()
  if not cleaned or cleaned == "0":
    return 0
  if cleaned.isascii() and cleaned.isdigit():
    value = int(cleaned)
    if 1 <= value <= _MAX_ABSLTEST_SEED:
      return value
  digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()
  return 1 + (int(digest, 16) % _MAX_ABSLTEST_SEED)


def case_params(
    cases_iter: Iterable[Case],
    method_name: str = "test_benchmark",
) -> Mapping[str, CaseParams]:
  """Maps the names parameterized.named_parameters generates to CaseParams."""
  return {f"{method_name}_{case[0]}": tuple(case[1:]) for case in cases_iter}


def unpack_case_params(
    params: CaseParams,
) -> tuple[registry_lib.BenchmarkSpec, run_mode_lib.RunMode, int | None]:
  """Returns the benchmark, run mode and batch sweep batch size of a case."""
  spec, mode, *rest = params
  return spec, mode, (rest[0] if rest else None)


def batch_sweep_case_name(
    spec_name: str, batch_size: int, mode: run_mode_lib.RunMode
) -> str:
  """Returns the name of a batch sweep case, e.g. `gemma_2_2b_forward_bs16_compiled`.

  The run mode stays the suffix of the name, as in every other case name, so
  that filters such as `*_compiled` select the cases of a run mode in both
  default and batch sweep runs.

  Args:
    spec_name: The name of the benchmark.
    batch_size: The batch size of the case.
    mode: The run mode of the case.
  """
  return f"{spec_name}_bs{batch_size}_{mode.value}"


def _batch_sweep_group(params: CaseParams) -> tuple[str, int] | None:
  """Returns the (benchmark and run mode, batch size) of a batch sweep case.

  Args:
    params: The parameters of a case.

  Returns:
    A key shared by the batch sweep cases of one benchmark in one run mode, and
    the batch size of the case, or None if it is not a batch sweep case.
  """
  spec, mode, batch_size = unpack_case_params(params)
  if batch_size is None:
    return None
  return f"{spec.name}_{mode.value}", batch_size


def order_batch_sweep_cases(
    names: Sequence[str], params_by_name: Mapping[str, CaseParams]
) -> list[str]:
  """Orders the batch sweep cases of each benchmark and run mode by batch size.

  The other names, and the positions of the batch sweep cases of each benchmark
  and run mode, are kept, so a shuffled order stays shuffled across them.

  Args:
    names: The names of test methods, in order.
    params_by_name: The parameters of the cases behind the names.

  Returns:
    The names, with the batch sweep cases of each benchmark and run mode in
    ascending batch size order.
  """
  positions: dict[str, list[int]] = collections.defaultdict(list)
  batch_sizes: dict[str, int] = {}
  for i, name in enumerate(names):
    params = params_by_name.get(name)
    group = None if params is None else _batch_sweep_group(params)
    if group is not None:
      positions[group[0]].append(i)
      batch_sizes[name] = group[1]
  ordered = list(names)
  for indices in positions.values():
    group_names = sorted(
        (names[i] for i in indices), key=batch_sizes.__getitem__
    )
    for i, name in zip(indices, group_names):
      ordered[i] = name
  return ordered


def normalize_randomize_ordering_seed(
    env: Mapping[str, str] | None = None,
) -> int:
  """Resolves test ordering seed flags/env vars into a valid integer seed.

  Converts any non-empty string seed in `TEST_RANDOMIZE_ORDERING_SEED` (falling
  back to `TORCH_TPU_BENCHMARK_ORDER_SEED`, then
  `--test_randomize_ordering_seed`
  when `env` is None) into a deterministic positive 32-bit integer without
  mutating `env` or `flags.FLAGS`.

  Args:
    env: Environment mapping to read; defaults to `os.environ`.

  Returns:
    The normalized integer seed (0 if randomization is disabled or 'random').
  """
  flag_seed = ""
  if env is None:
    env = os.environ  # PY_ENVIRON_OK=benchmark
    if (
        flags.FLAGS.is_parsed()
        and "test_randomize_ordering_seed" in flags.FLAGS
        and flags.FLAGS["test_randomize_ordering_seed"].present
    ):
      flag_seed = str(flags.FLAGS.test_randomize_ordering_seed).strip()
  raw_seed = env.get("TEST_RANDOMIZE_ORDERING_SEED", "").strip()
  if not raw_seed:
    raw_seed = env.get("TORCH_TPU_BENCHMARK_ORDER_SEED", "").strip()
  if not raw_seed and flag_seed:
    raw_seed = flag_seed
  if not raw_seed or raw_seed in ("0", "random"):
    return 0
  return seed_to_int(raw_seed)


class BenchmarkTestLoader(absltest.TestLoader):
  """TestLoader with deterministic hash ordering and stable name-hash sharding."""

  def __init__(self, *args: Any, **kwargs: Any):
    # The sweep group (benchmark and run mode) of each batch sweep case, by test
    # method name, which assigns the case to a shard; see `shardTestCaseNames`.
    self._shard_keys: dict[str, str] = {}
    self._seed_initialized: bool = False
    self._randomize_ordering_seed: int | None = None
    self._random: random.Random | None = None
    # Skip absltest.TestLoader.__init__, which parses
    # TEST_RANDOMIZE_ORDERING_SEED directly and rejects non-decimal strings
    # such as commit SHAs; `_ensure_randomize_ordering_seed` resolves our seed
    # without mutating `os.environ` or `flags.FLAGS`.
    unittest.TestLoader.__init__(self, *args, **kwargs)
    self._ensure_randomize_ordering_seed()

  def _ensure_randomize_ordering_seed(self) -> None:
    """Lazily resolves and normalizes randomize ordering seed after flag parsing."""
    if self._seed_initialized and (
        not flags.FLAGS.is_parsed()
        or not flags.FLAGS["test_randomize_ordering_seed"].present
    ):
      return
    raw_test_seed = os.environ.get(  # PY_ENVIRON_OK=benchmark
        "TEST_RANDOMIZE_ORDERING_SEED", ""
    ).strip()
    raw_bench_seed = os.environ.get(  # PY_ENVIRON_OK=benchmark
        "TORCH_TPU_BENCHMARK_ORDER_SEED", ""
    ).strip()
    flag_seed = ""
    if (
        flags.FLAGS.is_parsed()
        and "test_randomize_ordering_seed" in flags.FLAGS
        and flags.FLAGS["test_randomize_ordering_seed"].present
    ):
      flag_seed = str(flags.FLAGS.test_randomize_ordering_seed).strip()
    normalized = normalize_randomize_ordering_seed()
    if raw_test_seed == "0" or (
        flag_seed == "0" and not raw_test_seed and not raw_bench_seed
    ):
      self._randomize_ordering_seed = None
      self._random = None
    elif normalized > 0 and (raw_test_seed or raw_bench_seed or flag_seed):
      self._randomize_ordering_seed = normalized
      self._random = random.Random(normalized)
    else:
      self._randomize_ordering_seed = None
      self._random = None
    if flags.FLAGS.is_parsed():
      self._seed_initialized = True

  def getTestCaseNames(  # pylint: disable=invalid-name
      self,
      testCaseClass: type[unittest.TestCase],  # UNITTEST_OK=type annotation
  ) -> list[str]:
    """Returns test case names ordered by `case_params` before optional shuffle."""
    self._ensure_randomize_ordering_seed()
    names = list(super().getTestCaseNames(testCaseClass))
    class_case_params: Mapping[str, CaseParams] = getattr(
        testCaseClass, "case_params", {}
    )
    if class_case_params:
      if self._randomize_ordering_seed is None:
        case_rank = {
            name: idx for idx, name in enumerate(class_case_params.keys())
        }
        names.sort(
            key=lambda name: (1, case_rank[name])
            if name in case_rank
            else (0, name)
        )
      else:
        names.sort(key=lambda name: 1 if name in class_case_params else 0)
    for name, params in class_case_params.items():
      group = _batch_sweep_group(params)
      if group is not None:
        self._shard_keys[name] = group[0]
    return order_batch_sweep_cases(names, class_case_params)

  def shardTestCaseNames(  # pylint: disable=invalid-name
      self,
      iterator: Iterator[int],
      ordered_names: Sequence[str],
      shard_index: int,
  ) -> Sequence[str]:
    """Partitions `ordered_names` across shards.

    Auto-bisect reruns a single shard (e.g.
    `torch_benchmarks_shard_05_of_16_tpu-v7`) at each candidate commit, so a
    default case must stay in the same shard across commits. A default case's
    shard therefore depends only on its own name and the shard count, through a
    stable hash, not on the ordering seed (the commit SHA in CI), estimated
    costs, known failures, the order of the names, or which other cases exist.

    The batch sweep cases of a benchmark in a run mode (a sweep group, recorded
    by `getTestCaseNames`) share a shard, so the shard can skip the batch sizes
    past which the sweep stops. Sweep groups are dealt round-robin over the
    shards in the sorted order of their names instead of by hash, so that a
    sweep with at least as many shards as groups runs each group on its own
    shard: hashing put 2 of the 9 groups of the daily sweep on the same one of
    its 12 shards, which then never got to the second group within its time
    budget, and left 4 shards idle. A group's shard therefore depends on which
    sweep groups the run has, which is fine since sweep results are not
    bisected by shard (autobisect reruns a single test on one shard).

    Args:
      iterator: absltest's cyclic iterator over the shard indices.
      ordered_names: Test case names, in the order they should run.
      shard_index: The index of the current shard.

    Returns:
      The names in `ordered_names` assigned to `shard_index`, in order.
    """
    if not ordered_names:
      return []

    # TODO: b/578163611 - Balance shards by runtime without breaking bisect
    # stability, either with a checked-in shard map (falling back to the name
    # hash) or, once MLCompass can bisect a single test, by rebalancing on
    # every run. cl/998158472 has the previous cost-balanced loader.

    # absltest shares one `itertools.cycle(range(total_shards))` across all
    # test classes, so it may be mid-cycle; read one full cycle and sort it.
    seen_buckets: set[int] = set()
    for bucket in iterator:
      if bucket in seen_buckets:
        break
      seen_buckets.add(bucket)
    if shard_index not in seen_buckets:
      return []
    buckets = sorted(seen_buckets)

    # Every shard sees the same names (absltest filters them before sharding),
    # so all shards agree on the sorted sweep groups.
    sweep_groups = sorted({
        self._shard_keys[name]
        for name in ordered_names
        if name in self._shard_keys
    })
    group_buckets = {
        group: buckets[i % len(buckets)] for i, group in enumerate(sweep_groups)
    }

    def bucket_of(name: str) -> int:
      group = self._shard_keys.get(name)
      if group is not None:
        return group_buckets[group]
      return buckets[_stable_shard_hash(name) % len(buckets)]

    return [name for name in ordered_names if bucket_of(name) == shard_index]


def get_cases(
    platform: target_lib.Platform,
    framework: mode_lib.Framework,
    *,
    registry: Mapping[str, registry_lib.BenchmarkSpec],
    order_seed: str | None = None,
    run_scope: context_lib.RunScope | None = None,
    fake_tensor_mode: bool | None = None,
) -> Iterator[tuple[str, registry_lib.BenchmarkSpec, run_mode_lib.RunMode]]:
  """One case per (benchmark, applicable mode).

  The mode matrix is resolved here, at collection, so generated cases match the
  cell exactly: a CPU run never emits an eager_optimized case just to skip it.
  Ordering uses a deterministic hash (seeded by TORCH_TPU_BENCHMARK_ORDER_SEED
  when set) so all shards agree on the partition without alphabetical tail bias.

  Likewise, in presubmit scope (`--run_scope=presubmit`), benchmarks whose
  `PresubmitPolicy` keeps them out of this run emit no cases at all (see
  `get_presubmit_skip_reason`), rather than cases that `get_skip_reason` skips.
  Under `--fake_tensor_mode`, benchmarks whose `fake_tensor_smoke_skip_reason`
  returns a reason are also omitted in any run scope (e.g. generated benchmarks
  whose config is not in-tree). When `run_scope` or `fake_tensor_mode` is None,
  collection falls back to `flags_lib.collection_flag_values()`. The benchmarks
  left out, and why, are logged once per call.

  With `--batch_sweep_only`, there are no default cases: `get_batch_sweep_cases`
  then has a case at the default batch size of each benchmark that it sweeps.

  Args:
    platform: Target hardware platform on which the benchmarks will run.
    framework: Execution framework (e.g. TORCH or TORCHAX) filtering modes.
    registry: Mapping from benchmark name to `BenchmarkSpec` to plan over.
    order_seed: Seed string used for deterministic benchmark ordering; falls
      back to the TORCH_TPU_BENCHMARK_ORDER_SEED environment variable if None.
    run_scope: Optional run scope override; defaults to collection flags.
    fake_tensor_mode: Optional FakeTensorMode override; defaults to collection
      flags.

  Yields:
    Tuples of (case_name, spec, run_mode) in deterministic hashed order.
  """
  if flags_lib.batch_sweep_flag_values().only:
    logging.info(
        "Running no default cases: --%s", flags_lib.BATCH_SWEEP_ONLY.name
    )
    return
  if order_seed is None:
    order_seed = _get_order_seed()
  if run_scope is None or fake_tensor_mode is None:
    flag_run_scope, flag_fake_tensor_mode = flags_lib.collection_flag_values()
    if run_scope is None:
      run_scope = flag_run_scope
    if fake_tensor_mode is None:
      fake_tensor_mode = flag_fake_tensor_mode
  target_kind = target_lib.make_target(platform).device_kind
  ordered_names = sorted(
      registry,
      key=lambda name: _case_order_key(name, order_seed),
  )
  # The names of the benchmarks left out, by policy and reason.
  excluded: dict[tuple[str, str | None], list[str]] = collections.defaultdict(
      list
  )
  for name in ordered_names:
    spec = registry[name]
    if fake_tensor_mode and spec.fake_tensor_smoke_skip_reason is not None:
      smoke_reason = spec.fake_tensor_smoke_skip_reason()
      if smoke_reason is not None:
        excluded[("FAKE_TENSOR_MODE", smoke_reason)].append(spec.name)
        continue
    if (
        run_scope is context_lib.RunScope.PRESUBMIT
        and get_presubmit_skip_reason(spec, fake_tensor_mode=fake_tensor_mode)
        is not None
    ):
      excluded[(spec.presubmit.name, spec.presubmit_reason)].append(spec.name)
      continue
    for mode in mode_lib.modes_for(framework, target_kind):
      yield f"{spec.name}_{mode.value}", spec, mode
  if excluded:
    logging.info(
        "Left %d benchmarks out of this %s-scope run"
        " (--fake_tensor_mode=%s):\n%s",
        sum(len(names) for names in excluded.values()),
        run_scope.value,
        fake_tensor_mode,
        "\n".join(
            f"  {policy} ({reason}): {', '.join(sorted(names))}"
            for (policy, reason), names in sorted(excluded.items())
        ),
    )


def get_batch_sweep_skip_reason(
    spec: registry_lib.BenchmarkSpec,
) -> str | None:
  """Returns why the batch sweep does not measure `spec`, or None.

  The batch sweep only measures the benchmarks that opt in to it
  (`batch_sweep_benchmarks.BATCH_SWEEP_BENCHMARKS`), and of those, the ones
  that declare a workload, do not disable it (`BatchSweep.disabled`) and do not
  decode.

  Args:
    spec: Benchmark specification.
  """
  if spec.name not in batch_sweep_benchmarks.BATCH_SWEEP_BENCHMARKS:
    return (
        f"Benchmark {spec.name} is not batch swept: it is not opted in to the"
        " batch sweep (see BATCH_SWEEP_BENCHMARKS)"
    )
  if spec.workload is None:
    return f"Benchmark {spec.name} is not batch swept: it declares no workload"
  if not spec.batch_sweep.enabled:
    return (
        f"Benchmark {spec.name} is not batch swept: {spec.batch_sweep.reason}"
    )
  if isinstance(spec.step, descriptors.Decode):
    return f"Benchmark {spec.name} is not batch swept: decode is not swept yet"
  return None


def _capped_batch_sizes(
    spec_name: str,
    batch_sizes: Iterable[int],
    opt_in: batch_sweep_benchmarks.BatchSweepOptIn,
    *,
    default_batch_size: int,
) -> set[int]:
  """Returns the batch sizes to sweep a benchmark at, up to its cap.

  Logs the cap of the benchmark, if it has one, and why.

  Args:
    spec_name: The name of the benchmark.
    batch_sizes: The batch sizes to sweep the benchmark at, before its cap.
    opt_in: How the benchmark opts in to the batch sweep.
    default_batch_size: The batch size of the default workload of the benchmark,
      which is measured whatever its cap.
  """
  batch_sizes = set(batch_sizes)
  if opt_in.max_batch_size is None:
    return batch_sizes
  capped = {b for b in batch_sizes if b <= opt_in.max_batch_size}
  dropped = sorted(batch_sizes - capped - {default_batch_size})
  default_note = (
      f" (its default batch size {default_batch_size} is still measured)"
      if default_batch_size > opt_in.max_batch_size
      else ""
  )
  logging.info(
      "%s: batch sweep capped at %d%s, dropping batch sizes %s: %s",
      spec_name,
      opt_in.max_batch_size,
      default_note,
      ", ".join(str(b) for b in dropped) or "none",
      opt_in.max_batch_size_reason,
  )
  return capped


capped_batch_sizes = _capped_batch_sizes


def get_batch_sweep_cases(
    platform: target_lib.Platform,
    framework: mode_lib.Framework,
    *,
    registry: Mapping[str, registry_lib.BenchmarkSpec],
    batch_sizes: Sequence[int] | None = None,
    run_modes: Collection[run_mode_lib.RunMode] | None = None,
    order_seed: str | None = None,
) -> Iterator[
    tuple[str, registry_lib.BenchmarkSpec, run_mode_lib.RunMode, int]
]:
  """The cases that `--batch_sweep` adds to those of `get_cases`.

  One case per benchmark that the sweep measures (see
  `get_batch_sweep_skip_reason`), run mode (those of `run_modes` that
  `get_cases` has on the platform) and batch size other than that of the
  benchmark's default workload, whose case `get_cases` already has. The batch
  sizes of a benchmark are those of its `BatchSweep.batch_sizes`, or else
  `batch_sizes`, up to the `BatchSweepOptIn.max_batch_size` of the benchmark
  (whose reason is logged). With `--batch_sweep_only`, `get_cases` has no
  cases, so there is a case at the default batch size too, even above the cap,
  and the whole sweep of each benchmark and run mode runs in one process, where
  it can stop once the throughput stops improving.
  The cases of a benchmark and run mode are consecutive and in ascending batch
  size order, so that a runner can skip the batch sizes larger than one that
  ran out of memory. Benchmarks are in the same deterministic hashed order as
  in `get_cases`.

  Args:
    platform: Target hardware platform on which the benchmarks will run.
    framework: Execution framework (e.g. TORCH or TORCHAX) filtering modes.
    batch_sizes: The batch sizes to measure benchmarks that do not set their own
      at; defaults to those of `--batch_sweep_sizes`.
    run_modes: The run modes to measure benchmarks in, of those of the platform;
      defaults to those of `--batch_sweep_run_modes`.
    order_seed: Seed string used for deterministic benchmark ordering; falls
      back to the TORCH_TPU_BENCHMARK_ORDER_SEED environment variable if None.

  Yields:
    Tuples of (case_name, spec, run_mode, batch_size).
  """
  sweep_flags = flags_lib.batch_sweep_flag_values()
  if batch_sizes is None:
    batch_sizes = sweep_flags.batch_sizes
  if run_modes is None:
    run_modes = sweep_flags.run_modes
  if order_seed is None:
    order_seed = _get_order_seed()
  run_scope, _ = flags_lib.collection_flag_values()
  target_kind = target_lib.make_target(platform).device_kind
  modes = [
      mode
      for mode in mode_lib.modes_for(framework, target_kind)
      if mode in run_modes
  ]
  ordered_names = sorted(
      registry,
      key=lambda name: _case_order_key(name, order_seed),
  )
  not_opted_in = 0
  excluded = []
  for name in ordered_names:
    spec = registry[name]
    if spec.name not in batch_sweep_benchmarks.BATCH_SWEEP_BENCHMARKS:
      not_opted_in += 1
      continue
    skip_reason = get_batch_sweep_skip_reason(spec)
    if skip_reason is not None:
      excluded.append(skip_reason)
      continue
    default_workload = registry_lib.resolve_workload(
        spec,
        context_lib.Context(
            target=target_lib.make_target(platform, dtype=spec.dtype),
            run_scope=run_scope,
        ),
    )
    if default_workload is None:  # Excluded above; narrows the type.
      continue
    spec_batch_sizes = _capped_batch_sizes(
        spec.name,
        spec.batch_sweep.batch_sizes or batch_sizes,
        batch_sweep_benchmarks.BATCH_SWEEP_BENCHMARKS[spec.name],
        default_batch_size=default_workload.batch_size,
    )
    if sweep_flags.only:
      spec_batch_sizes.add(default_workload.batch_size)
    else:
      spec_batch_sizes.discard(default_workload.batch_size)
    for mode in modes:
      for batch_size in sorted(spec_batch_sizes):
        yield (
            batch_sweep_case_name(spec.name, batch_size, mode),
            spec,
            mode,
            batch_size,
        )
  logging.info(
      "Left %d benchmarks that are not opted in to the batch sweep"
      " (BATCH_SWEEP_BENCHMARKS) out of it, and %d that are:%s",
      not_opted_in,
      len(excluded),
      "".join(f"\n  {reason}" for reason in sorted(excluded)),
  )


def get_presubmit_skip_reason(
    spec: registry_lib.BenchmarkSpec, *, fake_tensor_mode: bool
) -> str | None:
  """Returns why `spec` does not run in this presubmit-scope run, or None.

  Args:
    spec: Benchmark specification.
    fake_tensor_mode: Whether this run is the FakeTensorMode CPU smoke.
  """
  if spec.presubmit is registry_lib.PresubmitPolicy.SKIP:
    return (
        f"Benchmark {spec.name} does not run in presubmit scope:"
        f" {spec.presubmit_reason}"
    )
  if (
      spec.presubmit is registry_lib.PresubmitPolicy.CPU_SMOKE_ONLY
      and not fake_tensor_mode
  ):
    return (
        f"Benchmark {spec.name} runs in presubmit scope only in the"
        " FakeTensorMode CPU smoke (--fake_tensor_mode):"
        f" {spec.presubmit_reason}"
    )
  return None


def get_skip_reason(
    spec: registry_lib.BenchmarkSpec,
    mode: run_mode_lib.RunMode,
    *,
    framework: mode_lib.Framework,
    device_kind: target_lib.DeviceKind,
    run_scope: context_lib.RunScope | None = None,
    fake_tensor_mode: bool | None = None,
) -> str | None:
  """Returns why a case should be skipped, or None if it should run.

  A case is skipped if it matches a known failure in
  `known_failures.KNOWN_FAILURES` or `known_failures.LAYER_KNOWN_FAILURES`, if
  `spec.skipped_run_modes` (adjusted by `mode.smoke_skipped_run_modes` under
  `--fake_tensor_mode`) lists `mode`, if `fake_tensor_smoke_skip_reason`
  excludes it under `--fake_tensor_mode`, or if, in presubmit scope, the
  benchmark's `PresubmitPolicy` keeps it out of this run.
  """
  failure_reason = known_failures.get_known_failure_reason(
      spec.name, framework=framework, device_kind=device_kind, run_mode=mode
  )
  if failure_reason is not None:
    return f"Benchmark {spec.name} is known to fail: {failure_reason}"
  if run_scope is None or fake_tensor_mode is None:
    flag_run_scope, flag_fake_tensor_mode = flags_lib.collection_flag_values()
    if run_scope is None:
      run_scope = flag_run_scope
    if fake_tensor_mode is None:
      fake_tensor_mode = flag_fake_tensor_mode
  effective_skipped = mode_lib.smoke_skipped_run_modes(
      spec.skipped_run_modes, fake_tensor_mode=fake_tensor_mode
  )
  if mode.value in effective_skipped:
    return f"Benchmark {spec.name} explicitly skips run mode {mode.value}"
  if fake_tensor_mode and spec.fake_tensor_smoke_skip_reason is not None:
    smoke_reason = spec.fake_tensor_smoke_skip_reason()
    if smoke_reason is not None:
      return (
          f"Benchmark {spec.name} is skipped in FakeTensorMode smoke:"
          f" {smoke_reason}"
      )
  if run_scope is context_lib.RunScope.PRESUBMIT:
    return get_presubmit_skip_reason(spec, fake_tensor_mode=fake_tensor_mode)
  return None
