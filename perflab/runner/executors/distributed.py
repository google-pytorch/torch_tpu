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

"""Distributed multi-process spawn executor built on `dist_run`."""

from collections.abc import Callable, Iterator, Mapping
import contextlib
import dataclasses
import enum
import gc
import importlib
import json
import os
import shutil
import tempfile
import types
from typing import Any
import uuid

from absl import logging
import torch
from torch_tpu._internal.distributed import multiprocessing
from perflab.core import config as config_lib
from perflab.core import metrics as metrics_lib
from perflab.core import result as result_lib
from perflab.core import target as target_lib
from perflab.core import workload as workload_lib
from perflab.frameworks.torch import torch_device_ops
from perflab.frameworks.torch import torch_framework
from perflab.runner import export as export_lib
from perflab.runner import loader
from perflab.runner import run_case as run_case_lib
from tests.distributed import distributed_utils
from tests.distributed import worker_supervisor

_DEFAULT_MAX_RETRIES = 3
_INDUCTOR_CACHE_ENV = "TORCHINDUCTOR_CACHE_DIR"
# Keep in sync with `kTier2CacheRootDir` and `GetTier2CacheName()` in
# csrc/common/tier2_compilation_cache.cc.
_TIER2_CACHE_ENV = "TORCH_TPU_TIER2_COMPILATION_CACHE"
_TIER2_CACHE_DISABLED = "disabled"
_TIER2_CACHE_ROOT = "/dev/shm/torch_tpu_cache"
_TIER3_CACHE_ROOT_ENV = "TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT"

BACKEND_BY_DEVICE_KIND: Mapping[target_lib.DeviceKind, str] = (
    types.MappingProxyType({
        target_lib.DeviceKind.CPU: "gloo",
        target_lib.DeviceKind.CUDA: "nccl",
        target_lib.DeviceKind.TPU: "tpu_dist",
    })
)


class BarrierPolicy(enum.Enum):
  """Whether to run a collective barrier before destroying the process group."""

  SYNCHRONIZE = "synchronize"
  SKIP = "skip"


def _encode_case_result(payload: result_lib.CaseResult) -> dict[str, Any]:
  """Serializes a `CaseResult` into a plain JSON-compatible dictionary."""
  match payload:
    case result_lib.Measured(metrics=metrics, teardown_error=teardown_error):
      return {
          "kind": "measured",
          "metrics": dataclasses.asdict(metrics),
          "teardown_error": teardown_error,
      }
    case result_lib.CompletedRemotely():
      return {"kind": "completed_remotely"}
    case result_lib.Failed(
        reason=reason, is_infrastructure_error=is_infrastructure_error
    ):
      return {
          "kind": "failed",
          "reason": reason,
          "is_infrastructure_error": is_infrastructure_error,
      }
    case result_lib.OutOfMemory():
      return {"kind": "oom"}
    case result_lib.Skipped(reason=reason, export_mode=export_mode):
      return {
          "kind": "skipped",
          "reason": reason,
          "export_mode": export_mode,
      }
    case _:
      raise ValueError(  # RAW_RAISE_OK=benchmark
          f"Unsupported CaseResult payload: {payload!r}"
      )


def _decode_case_result(data: Mapping[str, Any]) -> result_lib.CaseResult:
  """Deserializes a JSON dictionary written by `_encode_case_result`."""
  kind = data.get("kind")
  if kind == "measured":
    metrics_dict = dict(data["metrics"])
    if metrics_dict.get("step_work") is not None:
      step_work_dict = dict(metrics_dict["step_work"])
      step_work_dict["workload"] = workload_lib.Workload(
          **step_work_dict["workload"]
      )
      metrics_dict["step_work"] = workload_lib.StepWork(**step_work_dict)
    return result_lib.Measured(
        metrics=metrics_lib.PerformanceMetrics(**metrics_dict),
        teardown_error=data.get("teardown_error"),
    )
  if kind == "completed_remotely":
    return result_lib.CompletedRemotely()
  if kind == "failed":
    return result_lib.Failed(
        reason=data["reason"],
        is_infrastructure_error=bool(
            data.get("is_infrastructure_error", False)
        ),
    )
  if kind == "oom":
    return result_lib.OutOfMemory()
  if kind == "skipped":
    return result_lib.Skipped(
        reason=data["reason"],
        export_mode=data["export_mode"],
    )
  raise ValueError(  # RAW_RAISE_OK=benchmark
      f"Unsupported serialized CaseResult kind: {kind!r}"
  )


def write_result_json_atomic(path: str, payload: result_lib.CaseResult) -> None:
  """Atomically writes a JSON-serialized `CaseResult` to `path`."""
  tmp_path = f"{path}.tmp"
  with open(tmp_path, "w", encoding="utf-8") as f:
    json.dump(_encode_case_result(payload), f)
  os.replace(tmp_path, path)


def read_result_json_if_exists(path: str) -> result_lib.CaseResult | None:
  """Returns the deserialized `CaseResult` stored at `path`, or `None`."""
  if not os.path.exists(path):
    return None
  with open(path, encoding="utf-8") as f:
    return _decode_case_result(json.load(f))


@contextlib.contextmanager
def _scoped_env(updates: Mapping[str, str]) -> Iterator[None]:
  saved = {
      name: os.environ.get(name) for name in updates  # PY_ENVIRON_OK=benchmark
  }
  os.environ.update(updates)  # PY_ENVIRON_OK=benchmark
  try:
    yield
  finally:
    for name, value in saved.items():
      if value is None:
        os.environ.pop(name, None)  # PY_ENVIRON_OK=benchmark
      else:
        os.environ[name] = value  # PY_ENVIRON_OK=benchmark


@contextlib.contextmanager
def owned_compilation_caches(
    nproc_per_node: int, *, tier2_cache_root: str | None = None
) -> Iterator[None]:
  """Points workers at fresh Inductor and Tier-2 compilation caches per target."""
  with tempfile.TemporaryDirectory(
      prefix="perflab_inductor_", ignore_cleanup_errors=True
  ) as inductor_cache_dir:
    owned_env = {_INDUCTOR_CACHE_ENV: inductor_cache_dir}
    world_size = int(
        os.environ.get("WORLD_SIZE", nproc_per_node)  # PY_ENVIRON_OK=benchmark
    )
    user_tier2_cache = os.environ.get(  # PY_ENVIRON_OK=benchmark
        _TIER2_CACHE_ENV
    )
    if user_tier2_cache:
      uses_tier2_cache = user_tier2_cache != _TIER2_CACHE_DISABLED
    else:
      uses_tier2_cache = world_size > 1 or bool(
          os.environ.get(_TIER3_CACHE_ROOT_ENV)  # PY_ENVIRON_OK=benchmark
      )
    tier2_cache_dir = None
    if uses_tier2_cache:
      tier2_cache_name = f"perflab_{uuid.uuid4().hex}"
      owned_env[_TIER2_CACHE_ENV] = tier2_cache_name
      tier2_cache_dir = os.path.join(
          tier2_cache_root or _TIER2_CACHE_ROOT, tier2_cache_name
      )
    try:
      with _scoped_env(owned_env):
        yield
    finally:
      if tier2_cache_dir is not None:
        shutil.rmtree(tier2_cache_dir, ignore_errors=True)


def cleanup_distributed_worker_state(
    rank: int,
    target: target_lib.Target | None = None,
    barrier_policy: BarrierPolicy = BarrierPolicy.SYNCHRONIZE,
) -> None:
  """Tears down model-parallel state, process group, and allocator caches."""
  logging.info("Rank %s starting inter-test state cleanup...", rank)
  try:
    from fairscale.nn.model_parallel import initialize as fairscale_init  # pylint: disable=g-import-not-at-top

    if fairscale_init.model_parallel_is_initialized():
      fairscale_init.destroy_model_parallel()
  except (RuntimeError, AttributeError) as exc:
    logging.debug("Fairscale cleanup skipped on rank %s: %s", rank, exc)

  if torch.distributed.is_initialized():
    if barrier_policy is BarrierPolicy.SYNCHRONIZE:
      try:
        torch.distributed.barrier()
      except (RuntimeError, torch.distributed.DistError) as exc:
        logging.warning(
            "Barrier failed during cleanup on rank %s: %s", rank, exc
        )
    torch.distributed.destroy_process_group()
    logging.info("Rank %s process group destroyed.", rank)

  if target is not None and target.device_kind is target_lib.DeviceKind.TPU:
    # Imported lazily so CUDA and CPU runs never load TPU testing hooks.
    from torch_tpu._internal import testing as tt_testing  # pylint: disable=g-import-not-at-top

    tt_testing.reset_eager_state()
  torch.compiler.reset()

  # Collect Python cycles before emptying device caches so released tensors
  # return to the caching allocator first.
  gc.collect()
  if target is not None:
    if target.device_kind is target_lib.DeviceKind.TPU and hasattr(
        torch, "tpu"
    ):
      getattr(torch, "tpu")._clear_cache()  # pylint: disable=protected-access
    elif (
        target.device_kind is target_lib.DeviceKind.CUDA
        and torch.cuda.is_available()
    ):
      torch.cuda.empty_cache()

  logging.info("Rank %s inter-test state cleanup completed.", rank)


def _distributed_worker_task(
    case: run_case_lib.CaseRef,
    suite_module_name: str,
    config: config_lib.RunConfig,
    result_file: str,
) -> None:
  """Runs one distributed benchmark `CaseRef` on a single spawned worker rank."""
  multiprocessing.parse_absl_flags()
  rank = int(os.environ.get("RANK", "0"))  # PY_ENVIRON_OK=benchmark
  # Clear any stale IPC artifact left by an earlier `dist_run` retry attempt.
  if rank == 0:
    try:
      os.remove(result_file)
    except FileNotFoundError:
      pass
  exception_raised = False

  suite_pkg = importlib.import_module(suite_module_name)
  registry, _ = loader.load_registry(suite_pkg)
  spec = registry[case.spec_name]
  target = target_lib.make_target(config.target.platform, dtype=spec.dtype)
  dist_backend = BACKEND_BY_DEVICE_KIND[target.device_kind]
  if target.device_kind is target_lib.DeviceKind.CUDA:
    torch.cuda.set_device(
        int(os.environ.get("LOCAL_RANK", "0"))  # PY_ENVIRON_OK=benchmark
    )

  try:
    torch.distributed.init_process_group(backend=dist_backend)
    torch.distributed.barrier()

    coordinator = torch_device_ops.DistributedCoordinator(
        torch.device(target.device_kind.value)
    )
    # Non-rank-0 workers drop tracer and device_time probes (capture_xprof=False)
    # while keeping the identical `MeasureConfig.device_time_steps` so all ranks
    # execute the same collective sequence in lockstep. Force `count_flops=False`
    # because rank-0-only FLOPs counting invokes `spec.factory()` on CPU while
    # peers wait at the post-measurement barrier, which would deadlock.
    worker_config = dataclasses.replace(
        config,
        count_flops=False,
        profiling=dataclasses.replace(
            config.profiling, capture_xprof=(rank == 0)
        ),
    )
    framework = torch_framework.TorchFramework(prepare_inputs=False)
    res = run_case_lib.run_case(
        case,
        framework,
        registry,
        worker_config,
        coordinator,
        world_size=torch.distributed.get_world_size(),
        rank=rank,
        reset_before_measure=False,
    )
    match res:
      case result_lib.Skipped(reason=reason):
        if rank == 0:
          write_result_json_atomic(
              result_file,
              result_lib.Skipped(reason=reason, export_mode="known_failure"),
          )
      case result_lib.Failed(reason=reason):
        if rank == 0:
          write_result_json_atomic(result_file, res)
        raise RuntimeError(reason)  # RAW_RAISE_OK=benchmark
      case result_lib.OutOfMemory():
        oom_reason = f"{case.name}: out of device memory"
        if rank == 0:
          write_result_json_atomic(
              result_file,
              result_lib.Failed(
                  reason=oom_reason, is_infrastructure_error=False
              ),
          )
        raise RuntimeError(oom_reason)  # RAW_RAISE_OK=benchmark
      case result_lib.Measured(metrics=metrics, teardown_error=teardown_error):
        # Write metrics only after every rank has completed measurement.
        torch.distributed.barrier()
        if rank == 0:
          write_result_json_atomic(
              result_file, result_lib.Measured(metrics=metrics)
          )
        if teardown_error is not None:
          raise RuntimeError(teardown_error)  # RAW_RAISE_OK=benchmark
  except Exception as exc:
    exception_raised = True
    logging.error(
        "FATAL DISTRIBUTED WORKER ERROR: %s: %s", type(exc).__name__, exc
    )
    raise
  finally:
    policy = (
        BarrierPolicy.SKIP if exception_raised else BarrierPolicy.SYNCHRONIZE
    )
    cleanup_distributed_worker_state(rank, target=target, barrier_policy=policy)


class DistributedSpawnExecutor:
  """Spawns per-case multi-process workers via `distributed_utils.dist_run`."""

  def __init__(
      self,
      *,
      suite_module_name: str,
      config: config_lib.RunConfig,
      timeout_seconds: float | None = None,
      dist_run_fn: Callable[..., None] = distributed_utils.dist_run,
  ) -> None:
    self._suite_module_name = suite_module_name
    self._config = config
    self._local_nproc = config.target.platform_spec.topology.nprocs_per_node
    self._timeout_seconds = timeout_seconds
    self._dist_run_fn = dist_run_fn

  def __enter__(self) -> "DistributedSpawnExecutor":
    return self

  def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
    return None

  def run(self, case: run_case_lib.CaseRef) -> result_lib.CaseResult:
    """Runs `case` across spawned workers and collects the IPC result."""
    with tempfile.TemporaryDirectory(
        prefix="perflab_dist_ipc_", ignore_cleanup_errors=True
    ) as ipc_dir:
      result_file = os.path.join(ipc_dir, "result.json")
      try:
        with owned_compilation_caches(self._local_nproc):
          self._dist_run_fn(
              self._local_nproc,
              _distributed_worker_task,
              case,
              self._suite_module_name,
              self._config,
              result_file,
              max_retries=_DEFAULT_MAX_RETRIES,
              timeout_seconds=self._timeout_seconds,
          )
      except Exception as exc:  # pylint: disable=broad-exception-caught
        if isinstance(exc, worker_supervisor.WorkerTimeoutError):
          timeout_desc = (
              f"{self._timeout_seconds:.0f}"
              if self._timeout_seconds is not None
              else "configured"
          )
          reason = f"Did not finish within {timeout_desc} s."
          logging.error("Benchmark target %s TIMED_OUT: %s", case.name, reason)
        else:
          reason = export_lib.describe_failure(exc)
          logging.exception("Benchmark target %s FAILED.", case.name)
        existing = read_result_json_if_exists(result_file)
        if isinstance(existing, result_lib.Measured):
          return result_lib.Measured(
              metrics=existing.metrics, teardown_error=reason
          )
        if isinstance(exc, worker_supervisor.WorkerTimeoutError):
          return result_lib.Failed(reason=reason, is_infrastructure_error=True)
        if isinstance(existing, result_lib.Failed):
          return existing
        return result_lib.Failed(reason=reason, is_infrastructure_error=True)

      existing = read_result_json_if_exists(result_file)
      if existing is None:
        # On multi-host runs, global rank 0 lives on node 0, so worker nodes
        # have no local IPC file after a clean exit.
        return result_lib.CompletedRemotely()
      return existing
