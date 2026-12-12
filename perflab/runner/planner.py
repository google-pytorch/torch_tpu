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

"""Case expansion, filter parsing, skip evaluation, and shard planning."""

import collections
from collections.abc import Callable, Iterable, Mapping, Sequence
import dataclasses
import fnmatch
import hashlib
import random

from absl import logging
from perflab import batch_sweep_benchmarks
from perflab.core import config as config_lib
from perflab.core import context as context_lib
from perflab.core import descriptors
from perflab.core import mode as mode_lib
from perflab.core import registry as registry_lib
from perflab.core import target as target_lib
from perflab.runner import run_case as run_case_lib
from perflab.runner import sharding

_TEST_METHOD_PREFIX = "test_benchmark_"

KnownFailureLookup = Callable[..., str | None]


@dataclasses.dataclass(frozen=True)
class PlannedCase:
  """A single expanded benchmark case with resolved skip policy."""

  ref: run_case_lib.CaseRef
  spec: registry_lib.BenchmarkSpec
  skip_reason: str | None = None
  is_known_failure: bool = False
  expect_failure: bool = False

  @property
  def name(self) -> str:
    return self.ref.name

  @property
  def test_name(self) -> str:
    return self.ref.test_name

  @property
  def sweep_group(self) -> str | None:
    if self.ref.batch_size is None:
      return None
    return f"{self.ref.spec_name}_{self.ref.run_mode.value}"


@dataclasses.dataclass(frozen=True)
class Plan:
  """Complete shard plan returned by `plan_cases()`."""

  shard_cases: tuple[PlannedCase, ...]
  shared_skips: tuple[PlannedCase, ...]
  total_matched: int
  total_runnable: int


def _normalize_filter_token(token: str) -> str:
  """Strips optional `<Class>.` / `*.` and `test_benchmark_` prefixes."""
  if "." in token:
    token = token.rsplit(".", 1)[1]
  if token.startswith(_TEST_METHOD_PREFIX):
    token = token[len(_TEST_METHOD_PREFIX) :]
  return token


def parse_filter(
    raw: str | None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
  """Parses a space-delimited filter into `(includes, excludes)` fnmatch patterns.

  Supports exact names, wildcards, space-separated multi-token lists, `-pattern`
  exclusions, and optional `<Class>.`, `*.`, and `test_benchmark_` prefixes.
  """
  if not raw or not raw.strip():
    return (), ()
  includes: list[str] = []
  excludes: list[str] = []
  for token in raw.split():
    if token.startswith("-"):
      normalized = _normalize_filter_token(token[1:])
      if normalized:
        excludes.append(normalized)
    else:
      normalized = _normalize_filter_token(token)
      if normalized:
        includes.append(normalized)
  return tuple(includes), tuple(excludes)


def _matches_any(candidates: Sequence[str], patterns: Sequence[str]) -> bool:
  for pat in patterns:
    for candidate in candidates:
      if fnmatch.fnmatchcase(candidate, pat):
        return True
  return False


def matches_filter(
    case_name: str,
    includes: Sequence[str],
    excludes: Sequence[str],
) -> bool:
  """Returns whether `case_name` matches `(includes, excludes)`."""
  candidates = (case_name, f"{_TEST_METHOD_PREFIX}{case_name}")
  if includes and not _matches_any(candidates, includes):
    return False
  return not _matches_any(candidates, excludes)


def _order_batch_sweep_refs(
    refs: Sequence[run_case_lib.CaseRef],
) -> list[run_case_lib.CaseRef]:
  """Orders each batch-sweep group's cases ascending by batch size in place."""
  positions: dict[str, list[int]] = collections.defaultdict(list)
  for idx, ref in enumerate(refs):
    if ref.batch_size is not None:
      positions[f"{ref.spec_name}_{ref.run_mode.value}"].append(idx)
  ordered = list(refs)
  for indices in positions.values():
    group_refs = sorted(
        (refs[idx] for idx in indices),
        key=lambda ref: (ref.batch_size if ref.batch_size is not None else -1),
    )
    for idx, ref in zip(indices, group_refs):
      ordered[idx] = ref
  return ordered


def case_order_key(name: str, seed: str) -> str:
  """Returns a deterministic hash key for ordering benchmark cases."""
  payload = f"{seed}:{name}" if seed else name
  return hashlib.sha256(payload.encode("utf-8")).hexdigest()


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


def get_batch_sweep_skip_reason(
    spec: registry_lib.BenchmarkSpec,
    *,
    batch_sweep_opt_ins: (
        Mapping[str, batch_sweep_benchmarks.BatchSweepOptIn] | None
    ) = None,
) -> str | None:
  """Returns why the batch sweep does not measure `spec`, or None.

  The batch sweep only measures the benchmarks that opt in to it
  (`batch_sweep_benchmarks.BATCH_SWEEP_BENCHMARKS`), and of those, the ones
  that declare a workload, do not disable it (`BatchSweep.disabled`) and do not
  decode.

  Args:
    spec: Benchmark specification.
    batch_sweep_opt_ins: Mapping of opted-in benchmark names to opt-in settings.
      Defaults to `batch_sweep_benchmarks.BATCH_SWEEP_BENCHMARKS`.
  """
  opt_ins = (
      batch_sweep_benchmarks.BATCH_SWEEP_BENCHMARKS
      if batch_sweep_opt_ins is None
      else batch_sweep_opt_ins
  )
  if spec.name not in opt_ins:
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


def capped_batch_sizes(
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


def _expand_single_device_refs(
    registry: Mapping[str, registry_lib.BenchmarkSpec],
    *,
    modes: Sequence[mode_lib.RunMode],
    config: config_lib.RunConfig,
    order_seed: str,
    batch_sweep_opt_ins: Mapping[str, batch_sweep_benchmarks.BatchSweepOptIn],
) -> list[run_case_lib.CaseRef]:
  """Expands default and optional batch-sweep `CaseRef`s in hash order."""
  ordered_names = sorted(
      registry,
      key=lambda name: case_order_key(name, order_seed),
  )
  refs: list[run_case_lib.CaseRef] = []
  excluded: dict[tuple[str, str | None], list[str]] = collections.defaultdict(
      list
  )

  if config.sweep.only:
    logging.info("Running no default cases: --batch_sweep_only")
  else:
    for name in ordered_names:
      spec = registry[name]
      if (
          config.fake_tensor_smoke
          and spec.fake_tensor_smoke_skip_reason is not None
      ):
        smoke_reason = spec.fake_tensor_smoke_skip_reason()
        if smoke_reason is not None:
          excluded[("FAKE_TENSOR_MODE", smoke_reason)].append(spec.name)
          continue
      if (
          config.run_scope is context_lib.RunScope.PRESUBMIT
          and get_presubmit_skip_reason(
              spec, fake_tensor_mode=config.fake_tensor_smoke
          )
          is not None
      ):
        excluded[(spec.presubmit.name, spec.presubmit_reason)].append(spec.name)
        continue
      for mode in modes:
        refs.append(run_case_lib.CaseRef(spec.name, mode))

    if excluded:
      logging.info(
          "Left %d benchmarks out of this %s-scope run"
          " (--fake_tensor_mode=%s):\n%s",
          sum(len(names) for names in excluded.values()),
          config.run_scope.value,
          config.fake_tensor_smoke,
          "\n".join(
              f"  {policy} ({reason}): {', '.join(sorted(names))}"
              for (policy, reason), names in sorted(excluded.items())
          ),
      )

  if config.sweep.enabled:
    sweep_modes = [m for m in modes if m in config.sweep.run_modes]
    not_opted_in = 0
    sweep_excluded: list[str] = []
    for name in ordered_names:
      spec = registry[name]
      opt_in = batch_sweep_opt_ins.get(spec.name)
      if opt_in is None:
        not_opted_in += 1
        continue
      skip_reason = get_batch_sweep_skip_reason(
          spec, batch_sweep_opt_ins=batch_sweep_opt_ins
      )
      if skip_reason is not None:
        sweep_excluded.append(skip_reason)
        continue
      default_workload = registry_lib.resolve_workload(
          spec,
          context_lib.Context(
              target=target_lib.make_target(
                  config.target.platform, dtype=spec.dtype
              ),
              run_scope=config.run_scope,
              fake_tensor_smoke=config.fake_tensor_smoke,
          ),
      )
      if default_workload is None:
        continue
      spec_batch_sizes = capped_batch_sizes(
          spec.name,
          spec.batch_sweep.batch_sizes or config.sweep.batch_sizes,
          opt_in,
          default_batch_size=default_workload.batch_size,
      )
      if config.sweep.only:
        spec_batch_sizes.add(default_workload.batch_size)
      else:
        spec_batch_sizes.discard(default_workload.batch_size)
      for mode in sweep_modes:
        for batch_size in sorted(spec_batch_sizes):
          refs.append(run_case_lib.CaseRef(spec.name, mode, batch_size))
    logging.info(
        "Left %d benchmarks that are not opted in to the batch sweep"
        " (BATCH_SWEEP_BENCHMARKS) out of it, and %d that are:%s",
        not_opted_in,
        len(sweep_excluded),
        "".join(f"\n  {reason}" for reason in sorted(sweep_excluded)),
    )

  return refs


def _annotate_case(
    ref: run_case_lib.CaseRef,
    spec: registry_lib.BenchmarkSpec,
    *,
    framework_enum: mode_lib.Framework,
    framework_supports: Callable[[descriptors.StepKind], bool],
    config: config_lib.RunConfig,
    known_failure_lookup: KnownFailureLookup | None,
) -> PlannedCase:
  """Evaluates framework support, known failures, smoke skips, and skip policy."""
  if not framework_supports(spec.step):
    return PlannedCase(
        ref=ref,
        spec=spec,
        skip_reason=(
            f"{framework_enum.value} benchmark does not support step"
            f" {spec.step}"
        ),
        is_known_failure=False,
    )

  skip_reason: str | None = None
  is_known_failure = False
  if known_failure_lookup is not None:
    kf_reason = known_failure_lookup(
        spec.name,
        framework=framework_enum,
        device_kind=config.target.device_kind,
        run_mode=ref.run_mode,
    )
    if kf_reason is not None:
      skip_reason = f"Benchmark {spec.name} is known to fail: {kf_reason}"
      is_known_failure = True

  if skip_reason is None:
    effective_skipped = mode_lib.smoke_skipped_run_modes(
        spec.skipped_run_modes, fake_tensor_mode=config.fake_tensor_smoke
    )
    if ref.run_mode.value in effective_skipped:
      skip_reason = (
          f"Benchmark {spec.name} explicitly skips run mode"
          f" {ref.run_mode.value}"
      )

  if (
      skip_reason is None
      and config.fake_tensor_smoke
      and spec.fake_tensor_smoke_skip_reason is not None
  ):
    smoke_reason = spec.fake_tensor_smoke_skip_reason()
    if smoke_reason is not None:
      skip_reason = (
          f"Benchmark {spec.name} is skipped in FakeTensorMode smoke:"
          f" {smoke_reason}"
      )

  if skip_reason is None and config.run_scope is context_lib.RunScope.PRESUBMIT:
    skip_reason = get_presubmit_skip_reason(
        spec, fake_tensor_mode=config.fake_tensor_smoke
    )

  if config.skip_behavior == "skip":
    return PlannedCase(
        ref=ref,
        spec=spec,
        skip_reason=skip_reason,
        is_known_failure=is_known_failure,
    )
  if config.skip_behavior == "ignore":
    return PlannedCase(ref=ref, spec=spec)
  if config.skip_behavior == "assert_raise":
    return PlannedCase(
        ref=ref,
        spec=spec,
        expect_failure=skip_reason is not None,
    )
  if config.skip_behavior == "run_skipped":
    if skip_reason is None:
      return PlannedCase(
          ref=ref,
          spec=spec,
          skip_reason=(
              f"Benchmark {spec.name} is not skipped for run mode"
              f" {ref.run_mode.value}, skipping due to"
              " skip_behavior=run_skipped"
          ),
          is_known_failure=False,
      )
    return PlannedCase(ref=ref, spec=spec)
  raise ValueError(  # RAW_RAISE_OK=benchmark
      f"Unsupported skip_behavior: {config.skip_behavior!r}"
  )


def plan_cases(
    registry: Mapping[str, registry_lib.BenchmarkSpec],
    *,
    framework: mode_lib.Framework,
    framework_supports: Callable[[descriptors.StepKind], bool],
    config: config_lib.RunConfig,
    sharding_strategy: sharding.ShardingStrategy,
    test_filter: str | None = None,
    order_seed: str = "",
    randomize_seed: int = 0,
    shard_index: int = 0,
    total_shards: int = 1,
    batch_sweep_opt_ins: (
        Mapping[str, batch_sweep_benchmarks.BatchSweepOptIn] | None
    ) = None,
    known_failure_lookup: KnownFailureLookup | None = None,
) -> Plan:
  """Expands, filters, annotates, and shards benchmark cases for this shard."""
  modes = mode_lib.modes_for(framework, config.target.device_kind)
  opt_ins = {} if batch_sweep_opt_ins is None else batch_sweep_opt_ins

  if sharding_strategy is sharding.ShardingStrategy.HASH_PRE_SKIP:
    refs = _expand_single_device_refs(
        registry,
        modes=modes,
        config=config,
        order_seed=order_seed,
        batch_sweep_opt_ins=opt_ins,
    )
    if randomize_seed > 0:
      refs = list(refs)
      random.Random(randomize_seed).shuffle(refs)
      refs = _order_batch_sweep_refs(refs)
  else:
    refs = []
    for name in sorted(registry):
      for mode in modes:
        refs.append(run_case_lib.CaseRef(name, mode))

  includes, excludes = parse_filter(test_filter)
  filtered_refs = [
      ref for ref in refs if matches_filter(ref.name, includes, excludes)
  ]
  annotated = [
      _annotate_case(
          ref,
          registry[ref.spec_name],
          framework_enum=framework,
          framework_supports=framework_supports,
          config=config,
          known_failure_lookup=known_failure_lookup,
      )
      for ref in filtered_refs
  ]
  total_matched = len(annotated)
  total_runnable = sum(1 for c in annotated if c.skip_reason is None)

  if sharding_strategy is sharding.ShardingStrategy.ROUND_ROBIN_POST_SKIP:
    runnable = [c for c in annotated if c.skip_reason is None]
    shared_skips = tuple(c for c in annotated if c.skip_reason is not None)
    shard_cases = tuple(
        sharding.shard_items(
            runnable,
            shard_index=shard_index,
            total_shards=total_shards,
            strategy=sharding_strategy,
            test_name_fn=lambda c: c.test_name,
            sweep_group_fn=lambda c: c.sweep_group,
        )
    )
    return Plan(
        shard_cases=shard_cases,
        shared_skips=shared_skips,
        total_matched=total_matched,
        total_runnable=total_runnable,
    )

  shard_cases = tuple(
      sharding.shard_items(
          annotated,
          shard_index=shard_index,
          total_shards=total_shards,
          strategy=sharding_strategy,
          test_name_fn=lambda c: c.test_name,
          sweep_group_fn=lambda c: c.sweep_group,
      )
  )
  return Plan(
      shard_cases=shard_cases,
      shared_skips=(),
      total_matched=total_matched,
      total_runnable=total_runnable,
  )
