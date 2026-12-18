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

"""Python interface for streams and events on TPU."""

from typing import Self, TypeAlias

import torch
from torch_tpu._internal import errors as tt_errors
from torch_tpu._internal.device import _device_ops_backend
from torch_tpu._internal.utils import annotations

experimental = annotations.experimental

_NOT_IMPLEMENTED_STREAMS_MSG = (
    'Streams and Events are not fully implemented in TorchTPU. Please file a'
    ' feature request describing your use case.'
)


def _get_device_index(device=None) -> int:
  """Returns the device index of the given, or current device."""
  if device is None:
    # pylint: disable=protected-access
    return _device_ops_backend._get_current_device_id()

  if isinstance(device, int):
    return device

  tpu_device = None
  if isinstance(device, str):
    tpu_device = torch.device(device)
  elif isinstance(device, torch.device):
    tpu_device = device

  maybe_index = getattr(tpu_device, 'index', None)
  if maybe_index is not None:
    # A parsed string of "tpu" will not have an index, but a string like
    # "tpu:0" will.
    return maybe_index

  # pylint: disable=protected-access
  return _device_ops_backend._get_current_device_id()


CorePinningMode: TypeAlias = _device_ops_backend.CorePinningMode


def _parse_core_ids(ids_str: str, pinned: str) -> tuple[int, ...]:
  """Validates and normalizes comma-separated SparseCore IDs."""
  if not ids_str.strip():
    raise tt_errors.tt_error(
        ValueError, f'expected non-empty core IDs, got pinned={pinned!r}'
    )
  seen: set[int] = set()
  normalized: list[int] = []
  for raw_part in ids_str.split(','):
    part = raw_part.strip()
    if not part:
      raise tt_errors.tt_error(
          ValueError, f'empty core ID in pinned={pinned!r}'
      )
    try:
      core_id = int(part)
    except ValueError as err:
      raise tt_errors.tt_error(
          ValueError, f'invalid core ID {part!r} in pinned={pinned!r}'
      ) from err
    if core_id < 0:
      raise tt_errors.tt_error(
          ValueError,
          f'expected core IDs >= 0 in pinned={pinned!r}, got {core_id}',
      )
    if core_id in seen:
      raise tt_errors.tt_error(
          ValueError, f'duplicate SparseCore ID {core_id} in pinned={pinned!r}'
      )
    seen.add(core_id)
    normalized.append(core_id)
  return tuple(sorted(normalized))


def _parse_pinned(
    pinned: CorePinningMode | str | None,
) -> tuple[CorePinningMode, tuple[int, ...] | None]:
  """Parses the "pinned" keyword argument into (mode, sorted core IDs)."""
  if pinned is None:
    return CorePinningMode.UNPINNED, None
  if isinstance(pinned, CorePinningMode):
    return pinned, None

  if isinstance(pinned, str):
    mode_str, sep, ids_str = pinned.lower().partition(':')
    if mode_str == 'none' or mode_str == 'unpinned':
      mode = CorePinningMode.UNPINNED
    elif mode_str in ('tensorcore', 'tensor_core', 'tc', 'tensor', 'dense'):
      mode = CorePinningMode.TENSOR_CORE
    elif mode_str in (
        'sparse',
        'sparse_core',
        'sparsecore',
        'sc',
        'sparseoffload',
    ):
      mode = CorePinningMode.SPARSE_CORE
    else:
      raise tt_errors.tt_error(
          ValueError, f'unknown device pinning mode: {pinned!r}'
      )
    if not sep:
      return mode, None
    if mode != CorePinningMode.SPARSE_CORE:
      raise tt_errors.tt_error(
          ValueError,
          f'expected sparse pinning when specifying core IDs, got {pinned!r}',
      )
    return mode, _parse_core_ids(ids_str, pinned)
  raise ValueError(
      f'pinned must be a CorePinningMode or a string, got {type(pinned)}'
  )


@experimental(
    'Stream() is experimental and may change or be removed without notice.'
)
class TpuStream(torch.Stream):
  """A stream of operations on a TPU device.

  Streams are a CUDA concept with no clear analog in XLA.
  They refer to a linear sequence of executions on a specific device.
  Along with events they can be used to schedule and synchronize parallel work
  streams. For example, one stream might write to a buffer and record an event
  while a second stream waits for that event before reading from the buffer.
  Because XLA is functional it can schedule operations based on data
  dependencies and does not need streams, at least for the use cases we have
  considered so far around distributed algorithms.

  This class implements dummy methods that are needed to enable
  PyTorch's Fully Sharded Data Parallel. Other methods are left unimplemented
  to help identify new use cases. The CUDA Stream class on which this is
  based can be found in torch/cuda/streams.py.

  TpuStream subclasses torch.Stream so that it can be passed to device-generic
  APIs such as torch.accelerator.set_stream().

  TODO: b/452051142 - Explore if and how to make better use of streams.
  """

  def __new__(
      cls,
      device=None,
      priority: int = 0,
      stream_id: int | None = None,
      *,
      pinned: CorePinningMode | str | None = None,
      **kwargs,
  ):
    # pylint: disable=unused-argument
    # Validate pinning arguments before allocating a stream_id.
    _parse_pinned(pinned)
    # stream_id, device_index and device_type are read-only members of
    # torch.Stream, so they must be set here rather than in __init__.
    device_index = _get_device_index(device)
    if stream_id is None:
      # pylint: disable=protected-access
      stream_id = _device_ops_backend._get_next_stream_id(device_index)
    return super().__new__(
        cls,
        stream_id=stream_id,
        device_index=device_index,
        # pylint: disable=protected-access
        device_type=_device_ops_backend._get_device_type(),
        priority=priority,
    )

  def __init__(
      self,
      device=None,
      priority: int = 0,
      stream_id: int | None = None,
      *,
      pinned: CorePinningMode | str | None = None,
      **kwargs,
  ):
    """Initializes a TPU stream.

    Args:
      device: Target TPU device or device index. Defaults to the current device.
      priority: Stream priority (accepted for torch.Stream compatibility).
      stream_id: Optional explicit stream ID. If `None`, allocates a new stream
        ID.
      pinned: Optional core pinning mode (`CorePinningMode` or string such as
        `'dense'`, `'sparse'`, or `'sparse:<id>,...'` to pin to a comma-
        separated subset of device-local SparseCore IDs, e.g. `'sparse:0,1'`).
        If `None`, leaves the stream unpinned.
      **kwargs: Additional keyword arguments accepted for compatibility.
    """
    # pylint: disable=unused-argument
    self._pinned: CorePinningMode
    self._core_ids: tuple[int, ...] | None
    self._pinned, self._core_ids = _parse_pinned(pinned)

    if self._pinned != CorePinningMode.UNPINNED:
      # pylint: disable=protected-access
      _device_ops_backend._set_core_pinning_mode(
          self.device_index,
          self.stream_id,
          self._pinned,
          list(self._core_ids) if self._core_ids is not None else [],
      )

  @experimental(
      'wait_event() is experimental and may change or be removed without'
      ' notice.'
  )
  def wait_event(self, event: 'TpuEvent') -> None:
    """Makes all future work submitted to the stream wait for an event."""
    event.wait(self)

  @experimental(
      'wait_stream() is experimental and may change or be removed without'
      ' notice.'
  )
  def wait_stream(self, stream: Self) -> None:  # pylint: disable=unused-argument
    """Makes all future work submitted to the stream wait for another stream."""
    self.wait_event(stream.record_event())

  @experimental(
      'record_event() is experimental and may change or be removed without'
      ' notice.'
  )
  def record_event(self, event: 'TpuEvent | None' = None) -> 'TpuEvent':
    """Records an event on this stream."""
    if event is None:
      event = TpuEvent()
    event.record(self)
    return event

  @experimental(
      'query() is experimental and may change or be removed without notice.'
  )
  def query(self) -> bool:
    """Checks if all work submitted on this stream has been completed."""
    return super().query()

  @experimental(
      'synchronize() is experimental and may change or be removed without'
      ' notice.'
  )
  def synchronize(self) -> None:
    """Waits for all work submitted on this stream to complete."""
    # pylint: disable=protected-access
    _device_ops_backend._synchronize_stream(self.stream_id, self.device_index)

  @experimental(
      'priority_range() is experimental and may change or be removed without'
      ' notice.'
  )
  def priority_range(self):
    """Returns the priority range for streams."""
    raise NotImplementedError(_NOT_IMPLEMENTED_STREAMS_MSG)

  def __repr__(self) -> str:
    return f'<torch.tpu.Stream device={self.device} stream_id={self.stream_id}>'

  @property
  @experimental(
      'is_sparse is experimental and may change or be removed without notice.'
  )
  def is_sparse(self) -> bool:
    return self._pinned == CorePinningMode.SPARSE_CORE

  @property
  @experimental(
      'is_dense is experimental and may change or be removed without notice.'
  )
  def is_dense(self) -> bool:
    return self._pinned == CorePinningMode.TENSOR_CORE


@experimental(
    'Event() is experimental and may change or be removed without notice.'
)
class TpuEvent(torch.Event):
  """Scoped completion marker for async TPU operations.

  Implements the ``torch.tpu.Event`` interface for TPU. Because torch_tpu has
  a single implicit stream per device, events function as point-in-time
  snapshots of pending async futures rather than positional markers in a stream
  timeline.

  TpuEvent subclasses torch.Event so that it can be passed to device-generic
  APIs and conforms to PyTorch's event specification.

  Supported operations:
    - ``record()`` snapshots pending async D2H copy futures.
    - ``synchronize()`` blocks until the snapshotted futures complete.
    - ``query()`` checks whether the snapshotted futures have completed.
    - ``elapsed_time()`` measures the time between two events completing.
    - ``wait(stream)`` causes `stream` to wait for this event before continuing.

  Not yet implemented:
    - ``ipc_handle()`` / ``from_ipc_handle()`` require IPC event support.

  TODO: b/452051142 - Explore if and how to make better use of streams.
  """

  def __new__(
      cls,
      enable_timing: bool = False,
      blocking: bool = False,
      interprocess: bool = False,
      external: bool = False,
      device=None,
  ):
    # pylint: disable=unused-argument
    # external is accepted for CUDA API compatibility; torch.Event does not
    # accept it.
    if device is None:
      device = torch.device('tpu')
    return super().__new__(
        cls,
        device=device,
        enable_timing=enable_timing,
        blocking=blocking,
        interprocess=interprocess,
    )

  def __init__(
      self,
      enable_timing: bool = False,
      blocking: bool = False,
      interprocess: bool = False,
      external: bool = False,
      device=None,
  ):
    del enable_timing, blocking, interprocess, external, device

  @experimental(
      'record() is experimental and may change or be removed without notice.'
  )
  def record(self, stream: torch.Stream | None = None) -> Self:
    """Snapshot all pending async futures on the current device."""
    if stream is None:
      stream = torch.accelerator.current_stream()
    elif not isinstance(stream, torch.Stream):
      raise TypeError(f'expected torch.Stream, but got {type(stream).__name__}')
    super().record(stream)
    return self

  @experimental(
      'wait() is experimental and may change or be removed without notice.'
  )
  def wait(self, stream: torch.Stream | None = None) -> None:
    """Inserts a cross-stream ordering dependency on stream to this event.

    Future work on ``stream`` will wait for this event without blocking the CPU.

    Args:
      stream: the stream that should wait for this event.
    """
    return super().wait(stream)

  @experimental(
      'query() is experimental and may change or be removed without notice.'
  )
  def query(self) -> bool:
    """Checks if all work currently captured by this event has completed."""
    return super().query()

  @experimental(
      'elapsed_time() is experimental and may change or be removed without'
      ' notice.'
  )
  def elapsed_time(self, end_event: torch.Event) -> float:
    """Returns the milliseconds between this event and ``end_event`` completing.

    An event completes when all work captured by :meth:`record` has finished.
    The result is measured on the host, not on the device: it is the interval
    between the moments the host is notified that the work of each event has
    completed, so it can include gaps for dispatch and compilation and the
    delay in delivering those notifications. Both events must be created with
    ``enable_timing=True``, recorded and completed, for example by calling
    :meth:`synchronize` on ``end_event``.

    Args:
      end_event: The event recorded after this one.
    """
    # torch.Event.elapsed_time() only accepts an end event of the exact type
    # torch.Event, so the backend reads the timing of the two events.
    # pylint: disable=protected-access
    return _device_ops_backend._event_elapsed_time(self, end_event)

  @experimental(
      'synchronize() is experimental and may change or be removed without'
      ' notice.'
  )
  def synchronize(self) -> None:
    """Block until all snapshotted futures complete.

    Unlike ``torch.accelerator.synchronize()``, which waits for all pending D2H
    copies on the device, this only waits for futures that were pending when
    :meth:`record` was called. If ``record()`` was never called, this returns
    immediately.
    """
    super().synchronize()

  @classmethod
  @experimental(
      'from_ipc_handle() is experimental and may change or be removed without'
      ' notice.'
  )
  def from_ipc_handle(cls, device, handle):
    """Reconstructs an event from an IPC handle on the given device."""
    raise NotImplementedError(_NOT_IMPLEMENTED_STREAMS_MSG)

  @experimental(
      'ipc_handle() is experimental and may change or be removed without'
      ' notice.'
  )
  def ipc_handle(self):
    """Returns an IPC handle of this event."""
    raise NotImplementedError(_NOT_IMPLEMENTED_STREAMS_MSG)

  def __repr__(self) -> str:
    return f'<torch.tpu.Event device={self.device}>'


def synchronize(device: torch.device | str | int | None = None) -> None:
  """Waits for all pending d2h copies on a TPU device to complete.

  This function implements `torch.tpu.synchronize()`.

  Args:
    device (torch.device | str | int | None): device for which to wait. Uses the
      current device if device is None (default).
  """
  device_idx = _get_device_index(device)
  _device_ops_backend._synchronize_device(device_idx, wait=True)  # pylint: disable=protected-access
