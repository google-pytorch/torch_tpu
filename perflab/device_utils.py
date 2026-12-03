# Copyright 2025 Google LLC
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

"""Utilities for device operations in TorchBench."""

from collections.abc import Callable, Mapping, Sequence
import json
import os
from typing import Any, Final

from absl import logging
import psutil
import torch
from torch.utils._pytree import tree_flatten
from torch_tpu._internal.benchmarks import xprof_adapter

_BYTES_IN_MB = 1024 * 1024


def _get_peak_hbm_memory_mb(
    session_id: str | None = None,
    client: xprof_adapter.XprofAnalysisClient | None = None,
) -> float:
  """Get peak HBM usage in MB from Xprof memory profile.

  If session_id or client is not provided, returns -1.0. This happens when
  Xprof is not enabled.

  Args:
    session_id: The session ID to get the memory profile for.
    client: The xprof client to use for profiling.

  Returns:
    The peak HBM usage in MB.
  """

  if not session_id:
    return -1.0

  if not client:
    return -1.0
  # The get_profile_data method returns a tuple of (content_type, data).
  _, data = client.get_profile_data('memory_profile.json', session_id)

  if not data:
    logging.warning(
        'No memory_profile.json data found for session_id: %s', session_id
    )
    return -1.0

  try:
    profile = json.loads(data.decode('utf-8'))
    # See
    # https://github.com/openxla/xprof/blob/master/plugin/xprof/protobuf/memory_profile.proto
    # for the output schema.
    # The key '0' corresponds to the allocator for device 0.
    allocator_mem_profiles = profile.get('memoryProfilePerAllocator', {})
    if '0' in allocator_mem_profiles:
      allocator_stats = allocator_mem_profiles['0']
    elif allocator_mem_profiles:
      # If '0' is not present, try the first available allocator
      first_key = list(allocator_mem_profiles.keys())[0]
      logging.warning(
          "Allocator '0' not found, using '%s'. Available allocators: %s",
          first_key,
          list(allocator_mem_profiles.keys()),
      )
      allocator_stats = allocator_mem_profiles[first_key]
    else:
      logging.warning('No allocators found in memory profile')
      return -1.0

    peak_bytes = allocator_stats['profileSummary']['peakStats'][
        'peakBytesInUse'
    ]
    return float(peak_bytes) / _BYTES_IN_MB
  except (KeyError, json.JSONDecodeError, ValueError):
    logging.warning(
        'Failed to parse memory profile for session_id %s',
        session_id,
        exc_info=True,
    )
    return -1.0


_POST_WARMUP_STEP_TRACE_PREFIX: Final[str] = 'post_warmup_step'


def _extract_step_windows_ps(xspace: Any) -> Sequence[tuple[int, int]]:
  """Extracts host (start_ps, end_ps) windows for post_warmup_step TraceMes."""
  windows: list[tuple[int, int]] = []
  for plane in getattr(xspace, 'planes', []):
    plane_name = getattr(plane, 'name', '')
    if not isinstance(plane_name, str) or plane_name.startswith('/device:'):
      continue
    event_metadata = getattr(plane, 'event_metadata', None)
    if not isinstance(event_metadata, Mapping):
      continue
    matching_meta_ids: set[Any] = set()
    for meta_id, meta in event_metadata.items():
      name = getattr(meta, 'name', '') or getattr(meta, 'display_name', '')
      if isinstance(name, str) and name.startswith(
          _POST_WARMUP_STEP_TRACE_PREFIX
      ):
        matching_meta_ids.add(meta_id)
    if not matching_meta_ids:
      continue
    for line in getattr(plane, 'lines', []):
      ts_ns = getattr(line, 'timestamp_ns', 0)
      line_start_ps = (ts_ns if isinstance(ts_ns, int) else 0) * 1000
      for event in getattr(line, 'events', []):
        if getattr(event, 'metadata_id', None) not in matching_meta_ids:
          continue
        offset_ps = getattr(event, 'offset_ps', 0)
        duration_ps = getattr(event, 'duration_ps', 0)
        if (
            isinstance(offset_ps, int)
            and isinstance(duration_ps, int)
            and duration_ps > 0
        ):
          start_ps = line_start_ps + offset_ps
          windows.append((start_ps, start_ps + duration_ps))
  return windows


def _event_overlaps_windows(
    start_ps: int,
    end_ps: int,
    windows_ps: Sequence[tuple[int, int]],
) -> bool:
  """Returns whether an event window overlaps any step window."""
  for win_start_ps, win_end_ps in windows_ps:
    if start_ps < win_end_ps and end_ps > win_start_ps:
      return True
  return False


def _sum_xla_module_time_s(
    plane: Any,
    step_windows_ps: Sequence[tuple[int, int]] = (),
) -> tuple[float, int]:
  """Sums 'XLA Modules' event durations on a single device plane.

  Every step event is summed. A single step commonly executes several XLA
  modules (e.g. forward, backward and optimizer modules, or a graph split
  across several executables), so the event count is not the step count and
  the events must not be truncated to a step count. When `step_windows_ps` is
  non-empty, only XLA module events overlapping a `post_warmup_step` host
  TraceMe window are summed, excluding interstep hook overhead such as KV cache
  resets.

  Args:
    plane: An XPlane whose name identifies a single device.
    step_windows_ps: Optional `(start_ps, end_ps)` host windows for measured
      steps.

  Returns:
    A tuple of (total seconds, number of events summed).
  """
  all_time_ps = 0
  all_count = 0
  filtered_time_ps = 0
  filtered_count = 0
  for line in plane.lines:
    if not line.name.startswith('XLA Modules'):
      continue
    ts_ns = getattr(line, 'timestamp_ns', 0)
    line_start_ps = (ts_ns if isinstance(ts_ns, int) else 0) * 1000
    for e in line.events:
      all_time_ps += e.duration_ps
      all_count += 1
      if step_windows_ps:
        offset_ps = getattr(e, 'offset_ps', 0)
        if isinstance(offset_ps, int):
          ev_start_ps = line_start_ps + offset_ps
          ev_end_ps = ev_start_ps + e.duration_ps
          if _event_overlaps_windows(ev_start_ps, ev_end_ps, step_windows_ps):
            filtered_time_ps += e.duration_ps
            filtered_count += 1
  if step_windows_ps:
    return filtered_time_ps / 1e12, filtered_count
  return all_time_ps / 1e12, all_count


def get_total_device_time_from_xspace(
    xspace: Any,
    expected_steps: int | None = None,
) -> float:
  """Gets the max total device time from an in-process XSpace.

  Prefer this over `get_max_total_device_time`. The XSpace produced by the
  local `XprofSession` covers only this process's own capture window, so it
  cannot pick up traces belonging to other benchmarks. Re-fetching by uploaded
  session id is unsafe: xprof may assign one session id to several benchmark
  processes, in which case each process appears as a separate "host" and the
  max-across-hosts in `get_max_total_device_time` returns whichever benchmark
  was slowest.

  Args:
    xspace: The XSpace returned by `XprofSession.end_session_and_get_xspace*`.
    expected_steps: Optional step count, used only to sanity check the trace.
      Event durations are never truncated to this, because a step can execute
      more than one XLA module.

  Returns:
    The total device active time in seconds, or -1.0 if not available.
  """
  if xspace is None:
    logging.warning('get_total_device_time_from_xspace: xspace is None')
    return -1.0

  try:
    max_device_time_s = 0.0
    has_any_device = False
    step_windows_ps = _extract_step_windows_ps(xspace)

    for plane in xspace.planes:
      if not plane.name.startswith('/device:'):
        continue
      device_time_s, event_count = _sum_xla_module_time_s(
          plane, step_windows_ps=step_windows_ps
      )
      if event_count == 0:
        continue
      if expected_steps and event_count % expected_steps:
        # Each step should contribute the same set of modules. A mismatch
        # means the capture window does not line up with the measured steps.
        logging.warning(
            'Device %s: %d XLA module events is not a multiple of %d profiled'
            ' steps; device time may be inaccurate.',
            plane.name,
            event_count,
            expected_steps,
        )
      logging.info(
          'Device %s time: %.6f seconds (events=%d)',
          plane.name,
          device_time_s,
          event_count,
      )
      has_any_device = True
      max_device_time_s = max(max_device_time_s, device_time_s)

    if not has_any_device:
      logging.warning('No XLA Modules execution events found in XSpace')
      return -1.0

    logging.info('Calculated max_device_time_s: %s', max_device_time_s)
    return max_device_time_s

  except Exception:  # pylint: disable=broad-except
    logging.exception('Failed to parse device time from in-process XSpace')
    return -1.0


def get_max_total_device_time(
    session_id: str | None = None,
    client: xprof_adapter.XprofAnalysisClient | None = None,
) -> float:
  """Gets the max total device time across all devices running the model.

  WARNING: prefer `get_total_device_time_from_xspace` when the profiling
  session is owned by the caller. xprof may assign one session id to several
  benchmark processes; each then appears as a separate host here, and the
  max-across-hosts below can return another benchmark's device time. This
  remains correct for a genuinely distributed, single-workload session.

  Args:
    session_id: The session ID to get the profile for.
    client: The xprof client to use.

  Returns:
    The total device active time in seconds, or -1.0 if failed or not available.
  """
  logging.info(
      'get_total_device_time called with session_id=%s, client=%s',
      session_id,
      client,
  )
  if not session_id or not client:
    logging.warning('get_total_device_time: session_id or client is None')
    return -1.0

  try:
    logging.info('Fetching hosts for session_id=%s', session_id)
    hosts = client.get_hosts(session_id)
    if not hosts:
      logging.warning('No hosts found for session_id: %s', session_id)
      return -1.0

    max_device_time_s = 0.0
    has_any_device = False

    for host in hosts:
      logging.info(
          'Fetching XSpace for session_id=%s, host=%s', session_id, host
      )
      xspace = client.get_xspace(session_id, host=host)
      if xspace is None:
        logging.warning('get_xspace returned None for host: %s', host)
        continue

      for plane in xspace.planes:
        if plane.name.startswith('/device:'):
          logging.info('Analyzing plane: %s on host: %s', plane.name, host)
          device_time_s, event_count = _sum_xla_module_time_s(plane)

          if event_count > 0:
            logging.info(
                'Device %s on host %s time: %.6f seconds (events=%d)',
                plane.name,
                host,
                device_time_s,
                event_count,
            )
            if device_time_s > max_device_time_s:
              max_device_time_s = device_time_s
              has_any_device = True

    if not has_any_device:
      logging.warning('No XLA Modules execution events found in any XSpace')
      return -1.0

    logging.info(
        'Calculated max_device_time_s across all hosts: %s',
        max_device_time_s,
    )
    return max_device_time_s

  except Exception:  # pylint: disable=broad-except
    logging.exception(
        'Failed to parse device time from XSpace for session_id %s',
        session_id,
    )
    return -1.0


def _jax_memory_stats() -> Mapping[str, Any] | None:
  """Returns `memory_stats()` for the first local JAX device, or None."""
  try:
    import jax  # pylint: disable=g-import-not-at-top

    devices = jax.local_devices()
    if not devices or not hasattr(devices[0], 'memory_stats'):
      return None
    stats = devices[0].memory_stats()
    return stats if isinstance(stats, Mapping) else None
  except Exception:  # pylint: disable=broad-except
    return None


def get_jax_peak_memory_mb() -> float | None:
  """Returns peak HBM usage in MB from JAX device stats, or None if unavailable.

  On PJRT TPU (`BestFitAllocator`), total HBM allocation is the sum of heap
  buffer allocations (`peak_bytes_in_use` / `bytes_in_use`) and compiled XLA
  executable stack reservations (`peak_bytes_reserved` / `bytes_reserved`),
  matching `torch.accelerator.max_memory_allocated()` (`peak_allocated_bytes`)
  and XProf's `MemoryProfileSummary.peak_bytes_in_use`.
  """
  stats = _jax_memory_stats()
  if not stats:
    return None
  peak_allocated = stats.get('peak_allocated_bytes')
  if peak_allocated is not None and peak_allocated >= 0:
    return float(peak_allocated) / _BYTES_IN_MB
  peak_in_use = stats.get('peak_bytes_in_use')
  in_use_bytes = (
      peak_in_use
      if (peak_in_use is not None and peak_in_use >= 0)
      else stats.get('bytes_in_use')
  )
  if in_use_bytes is not None and in_use_bytes >= 0:
    peak_reserved = stats.get('peak_bytes_reserved')
    reserved_bytes = (
        peak_reserved
        if (peak_reserved is not None and peak_reserved >= 0)
        else stats.get('bytes_reserved')
    )
    if reserved_bytes is None or reserved_bytes < 0:
      reserved_bytes = 0
    return float(in_use_bytes + reserved_bytes) / _BYTES_IN_MB
  return None


def get_jax_allocated_memory_mb() -> float | None:
  """Returns current HBM allocation in MB from JAX device stats.

  Returns:
    Current allocated HBM in MB (including compiled executable stack
    reservations), or None if JAX devices or memory stats are unavailable or
    report negative sentinel values.
  """
  stats = _jax_memory_stats()
  if not stats:
    return None
  in_use_bytes = stats.get('bytes_in_use')
  if in_use_bytes is not None and in_use_bytes >= 0:
    reserved_bytes = stats.get('bytes_reserved')
    if reserved_bytes is None or reserved_bytes < 0:
      reserved_bytes = 0
    return float(in_use_bytes + reserved_bytes) / _BYTES_IN_MB
  return None


def get_peak_memory_hbm(
    device,
    session_id: str | None = None,
    xprof_client: xprof_adapter.XprofAnalysisClient | None = None,
) -> float:
  """Get peak memory usage for the specified device.

  Args:
    device: The device type ('cuda', 'cpu', 'tpu', 'jax').
    session_id: Optional Xprof session ID to retrieve TPU/JAX peak memory from.
      This is a no-op for CPU and CUDA.
    xprof_client: Optional Xprof analysis client to use for retrieving memory
      profile data.

  Returns:
    The peak memory usage in MB.
  """
  if device == 'cuda':
    peak_memory_usage_mb = (
        torch.cuda.memory.max_memory_allocated() / _BYTES_IN_MB
    )
  elif device == 'cpu':
    total = psutil.virtual_memory().total
    percentage = psutil.Process(os.getpid()).memory_percent()
    peak_memory_usage_mb = percentage / 100.0 * total / _BYTES_IN_MB
  elif device == 'tpu':
    if hasattr(torch, 'accelerator') and hasattr(
        torch.accelerator, 'max_memory_allocated'
    ):
      try:
        peak_memory_bytes = torch.accelerator.max_memory_allocated()
        if peak_memory_bytes >= 0:
          return peak_memory_bytes / _BYTES_IN_MB
      except Exception:  # Fallback to XProf if accelerator query fails
        pass
    peak_memory_usage_mb = _get_peak_hbm_memory_mb(session_id, xprof_client)
  elif device == 'jax':
    jax_peak_mb = get_jax_peak_memory_mb()
    if jax_peak_mb is not None:
      return jax_peak_mb
    peak_memory_usage_mb = _get_peak_hbm_memory_mb(session_id, xprof_client)
  else:
    raise ValueError(f'Unsupported device: {device}')
  return peak_memory_usage_mb


def reset_peak_memory_stats(device):
  if device == 'cuda':
    torch.cuda.memory.reset_max_memory_allocated()
  elif device == 'tpu':
    if hasattr(torch, 'accelerator'):
      if hasattr(torch.accelerator, 'synchronize'):
        torch.accelerator.synchronize()
      if hasattr(torch.accelerator, 'reset_peak_memory_stats'):
        torch.accelerator.reset_peak_memory_stats()
  elif device == 'jax':
    try:
      import jax  # pylint: disable=g-import-not-at-top

      for dev in jax.local_devices():
        if hasattr(dev, 'reset_memory_stats'):
          dev.reset_memory_stats()
    except Exception:  # pylint: disable=broad-except
      pass
  elif device == 'cpu':
    pass
  else:
    raise ValueError(f'Unsupported device: {device}')


def _collect_tensors(tensors: Any) -> Sequence[torch.Tensor]:
  leaves, _ = tree_flatten(tensors)
  collected = []
  for l in leaves:
    if isinstance(l, torch.Tensor):
      if l.is_sparse:
        # pylint: disable=protected-access
        collected.extend([l._indices(), l._values()])
      else:
        collected.append(l)
  return collected


def collect_tensors_on(
    device_type: str, tensors: Any
) -> Sequence[torch.Tensor]:
  """Returns the tensors on `device_type` reachable from `tensors`.

  Args:
    device_type: The torch device type to keep, e.g. "tpu".
    tensors: A tensor or a pytree containing tensors; other leaves are ignored.
  """
  return [t for t in _collect_tensors(tensors) if t.device.type == device_type]


def synchronize(
    device,
    tensor_to_sync: (
        torch.Tensor
        | Mapping[str, torch.Tensor]
        | Sequence[torch.Tensor]
        | None
    ) = None,
):
  """Synchronizes the device with the given tensor(s).

  Args:
    device: The device type ("cuda", "tpu").
    tensor_to_sync: The tensor(s) to synchronize.
  """
  if device == 'cuda':
    torch.cuda.synchronize()
  elif device == 'cpu':
    pass
  elif device == 'tpu':
    if tensor_to_sync is None:
      torch.accelerator.synchronize()
    else:
      from torch_tpu._internal import sync as tpu_sync  # pylint: disable=g-import-not-at-top

      # TODO(b/507181043): Investigate why sync(None, wait=True) doesn't work.
      tensors = _collect_tensors(tensor_to_sync)
      # TODO(lukeboyer): Flip to global sync after cl/964180694.
      tpu_sync.synchronize(tensors, wait=True)
  else:
    raise ValueError(f'Unsupported device: {device}')


def launch_tpu() -> None:
  """Starts pending deferred TPU work without waiting for it to finish."""
  from torch_tpu._internal import sync as tpu_sync  # pylint: disable=g-import-not-at-top

  # Materializes every live deferred tensor on the device, such as the
  # parameters that a training step's optimizer updated, not only the step's
  # output. Without waiting, this only waits until the work has started.
  tpu_sync.synchronize(None, wait=False)


def cache_miss_count(device: str) -> int:
  """Get cache miss count for the specified device. Always returns 0 for CUDA.

  Args:
    device: The device type ('cuda', 'tpu').

  Returns:
    The cache miss count.
  """
  if device in ('cuda', 'cpu'):
    return 0
  elif device == 'tpu':
    # pylint: disable=protected-access
    return getattr(torch, device)._get_cache_misses()
  else:
    raise ValueError(f'Unsupported device: {device}')


def get_peak_host_compilation_memory_mb(device: str) -> float | None:
  """Get peak host compilation memory for the specified device.

  This value represents the entire process. Technical limitations of the
  underlying infrastructure prevents resetting of this value during eviction.

  Args:
    device: The device type ('cuda', 'tpu').

  Returns:
    The peak host compilation memory in MB. None if not supported by the
    backend, or not available.
  """
  if device != 'tpu':
    return None
  # pylint: disable=protected-access
  perf_stats = getattr(torch, 'tpu')._get_cache_stats()
  if perf_stats.peak_compilation_host_memory_bytes is None:
    return None
  return perf_stats.peak_compilation_host_memory_bytes / _BYTES_IN_MB


def configure_inductor_for_benchmarks(max_autotune: bool = False) -> None:
  """Configures PyTorch Inductor and Triton overrides for benchmark compilation.

  Args:
    max_autotune: Whether to also turn on Inductor's max-autotune, for CUDA
      compiles only (perflab turns it on in CUDA batch sweep runs). If False, it
      is left as it is, e.g. as TORCHINDUCTOR_MAX_AUTOTUNE sets it.
  """
  # Spawning multiple worker processes for Inductor compilation
  # takes several seconds per subprocess and can leave worker processes
  # initializing during benchmark timing steps.
  torch._inductor.config.compile_threads = 1
  if max_autotune:
    # Benchmarks candidate kernels (e.g. GEMM templates) for each matmul at
    # compile time and keeps the fastest. With one compile thread, the first
    # step of a case takes 4-5x longer on B200 (e.g. ~20 s -> ~90-100 s for
    # gpt_oss_120b_4_layers_forward). CUDA graphs (`triton.cudagraphs`) stay
    # off: with them, the measured peak device memory is badly under-reported.
    torch._inductor.config.max_autotune = True
  if getattr(torch._inductor.config.cpp, 'cxx', (None,))[0] is None:
    found_cxx = False
    for cxx_candidate in ('/usr/bin/clang++', '/usr/bin/g++'):
      if os.path.exists(cxx_candidate):
        setattr(torch._inductor.config.cpp, 'cxx', (None, cxx_candidate))
        found_cxx = True
        break
    if not found_cxx:
      setattr(torch._inductor.config.cpp, 'vec_isa_ok', False)
  try:
    from torch._inductor.codegen.triton import TritonOverrides  # pylint: disable=g-import-not-at-top

    TritonOverrides.isinf = staticmethod(
        lambda x: (
            f'libdevice.isinf(({x}).to(tl.float32) if ({x}).dtype !='
            f' tl.float64 else ({x})).to(tl.int1)'
        )
    )
    TritonOverrides.isnan = staticmethod(
        lambda x: (
            f'libdevice.isnan(({x}).to(tl.float32) if ({x}).dtype !='
            f' tl.float64 else ({x})).to(tl.int1)'
        )
    )
  except ImportError:
    pass
  try:
    import importlib  # pylint: disable=g-import-not-at-top

    masking_utils = importlib.import_module('transformers.masking_utils')
    setattr(
        masking_utils,
        'is_tracing',
        lambda tensor=None: (
            torch.compiler.is_exporting() or torch.jit.is_tracing()
        ),
    )
  except ImportError:
    pass


def torch_compile(
    func: Callable[..., Any],
    device: str,
    dynamic: bool = False,
    fullgraph: bool = False,
) -> Callable[..., Any]:
  """Wraps a callable with `torch.compile` based on the specified device.

  Args:
    func: The callable to be compiled.
    device: The device type ('cuda', 'tpu').
    dynamic: Whether to use dynamic shapes in compilation.
    fullgraph: Whether to require compiling the full graph without breaks.

  Returns:
    The compiled callable.

  Raises:
    ValueError: If the device is not supported.
  """
  if device in ('cuda', 'cpu'):
    configure_inductor_for_benchmarks()
    func = torch.compile(func, backend='inductor', fullgraph=fullgraph)
  elif device == 'tpu':
    if dynamic:
      func = torch.compile(
          func,
          # We want to start with static shapes and auto-detect dynamism, so
          # we use dynamic=None instead of dynamic=True, which starts with as
          # much dynamism as possible.
          dynamic=None,
          backend='tpu',
          options={'bounded_dynamism': True},
          fullgraph=fullgraph,
      )
    else:
      func = torch.compile(
          func,
          dynamic=False,
          backend='tpu',
          fullgraph=fullgraph,
      )
  else:
    raise ValueError(f'Unsupported device: {device}')
  return func


def clear_cache(device: str) -> None:
  """Clears the compilation cache for the specified device. No-op for CUDA.

  Args:
    device: The device type ('cuda', 'tpu').

  Raises:
    ValueError: If the device is not supported.
  """
  if device in ('cuda', 'cpu'):
    pass
  elif device == 'tpu':
    # pylint: disable=protected-access
    getattr(torch, device)._clear_cache()
  else:
    raise ValueError(f'Unsupported device: {device}')
