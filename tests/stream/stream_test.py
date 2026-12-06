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

import concurrent.futures
import functools
import math
import operator
import time
from unittest import mock

from absl import logging
from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch._dynamo import exc as dynamo_exc
from torch._dynamo import graph_bytecode_inputs
from torch._dynamo import testing as dynamo_testing
from torch._functorch._aot_autograd import streams as aot_streams
from torch.utils import checkpoint
from torch_tpu._internal import compile as tpu_compile
from torch_tpu._internal import dynamism
from torch_tpu._internal import execution_mode
from torch_tpu._internal import sync
from torch_tpu._internal.compile import _backend as tpu_backend
from torch_tpu._internal.compile import stream_boundary
from torch_tpu._internal.export import export as export_lib
from torch_tpu._internal.utils import annotations
from torch_tpu._internal.utils import test_utils as utils
from tests import oss_utils
from tests import seed_test_utils


# int64 values at the 32 bit carry and sign boundaries.
_INT64_BOUNDARY_VALUES = torch.tensor(
    [0, -1, 2**31 - 1, 2**32 - 1, -(2**63), 2**63 - 1], dtype=torch.int64
)


def _int64_boundary_tensor(shape):
  """Tiles the int64 boundary values over a CPU tensor of `shape`."""
  numel = math.prod(shape)
  repeats = math.ceil(numel / _INT64_BOUNDARY_VALUES.numel())
  return _INT64_BOUNDARY_VALUES.repeat(repeats)[:numel].reshape(shape)


def _wait_until_materializing(
    test_class: seed_test_utils.RepeatableTest,
    tensor: torch.Tensor,
    timeout_sec: float = 30.0,
    poll_interval_sec: float = 0.1,
):
  """Waits for a tensor to start materializing, with a polled timeout."""
  time_slept = 0.0
  while time_slept < timeout_sec and not sync.is_materializing(tensor):
    time.sleep(poll_interval_sec)
    time_slept += poll_interval_sec
  test_class.assertLess(
      time_slept,
      timeout_sec,
      f'tensor did not start materializing within {timeout_sec} seconds',
  )


class TpuStreamsTest(seed_test_utils.RepeatableTest):
  """Tests for torch.tpu.Stream and torch.tpu.Event.

  This is the TPU-specific class implementation, which may have additional
  functionality beyond the torch.Stream and torch.Event specification.
  """

  def test_tpu_stream_inherits_from_torch_stream(self):
    """TpuStream can be used wherever a torch.Stream is expected."""
    default_acc_stream = torch.accelerator.current_stream()
    new_stream = torch.tpu.Stream()

    self.assertIsInstance(new_stream, torch.Stream)
    self.assertIsInstance(torch.accelerator.current_stream(), torch.Stream)
    self.assertIsInstance(torch.tpu.default_stream(), torch.Stream)
    self.assertEqual(new_stream.device_type, default_acc_stream.device_type)
    self.assertEqual(new_stream.device, torch.device('tpu', 0))

    torch.accelerator.set_stream(new_stream)
    try:
      self.assertEqual(torch.accelerator.current_stream(), new_stream)
    finally:
      torch.accelerator.set_stream(default_acc_stream)
    self.assertEqual(torch.accelerator.current_stream(), default_acc_stream)

  def test_stream_repr_identifies_the_stream(self):
    """Distinct streams have distinct reprs that identify the stream."""
    new_stream = torch.tpu.Stream()

    self.assertEqual(
        repr(new_stream),
        f'<torch.tpu.Stream device=tpu:0 stream_id={new_stream.stream_id}>',
    )
    self.assertNotEqual(repr(new_stream), repr(torch.tpu.default_stream()))

  def test_event_repr_uses_public_name(self):
    """The event repr names the public class and the device."""
    event = torch.tpu.Event()

    self.assertEqual(repr(event), f'<torch.tpu.Event device={event.device}>')
    self.assertEqual(event.device.type, 'tpu')

  def test_stream(self):
    """Tests basic usage of streams and events.

    Stream routing is still lightweight, but event recording should be usable.
    """

    default_stream = torch.tpu.default_stream()
    new_stream = torch.tpu.Stream(priority=-1)

    default_acc_stream = torch.accelerator.current_stream()
    torch.accelerator.set_stream(new_stream)
    x = torch.ones((8, 8), device='tpu')
    event = new_stream.record_event()
    torch.accelerator.set_stream(default_acc_stream)

    with torch.tpu.stream(new_stream):
      y = x + x

    default_stream.wait_event(event)
    default_stream.wait_stream(new_stream)
    z = y + y
    z.to('cpu')

  def test_stream_context_manager_and_set_stream(self):
    """Verifies stream context manager and set_stream behavior."""
    default_stream = torch.tpu.default_stream()
    new_stream = torch.tpu.Stream()

    # Initial state: default stream is active
    default_acc_stream = torch.accelerator.current_stream()
    self.assertEqual(default_acc_stream.stream_id, default_stream.stream_id)

    # 1. set_stream updates current_stream
    torch.accelerator.set_stream(new_stream)
    self.assertEqual(
        torch.accelerator.current_stream().stream_id, new_stream.stream_id
    )

    torch.accelerator.set_stream(default_acc_stream)
    self.assertEqual(
        torch.accelerator.current_stream().stream_id, default_stream.stream_id
    )

    # 2. with stream(s): changes current_stream and restores it upon exit
    with torch.tpu.stream(new_stream):
      self.assertEqual(
          torch.accelerator.current_stream().stream_id, new_stream.stream_id
      )
    self.assertEqual(
        torch.accelerator.current_stream().stream_id, default_stream.stream_id
    )

    # 3. with stream(None): is a no-op
    with torch.tpu.stream(None):
      self.assertEqual(
          torch.accelerator.current_stream().stream_id, default_stream.stream_id
      )
    self.assertEqual(
        torch.accelerator.current_stream().stream_id, default_stream.stream_id
    )

  def test_stream_partially_implemented_method(self):
    """Tests that unimplemented stream methods raise NotImplementedError."""

    s = torch.tpu.Stream()
    expected_msg = (
        'Streams and Events are not fully implemented in TorchTPU. Please file'
        ' a feature request describing your use case.'
    )
    with self.assertRaisesWithLiteralMatch(NotImplementedError, expected_msg):
      s.priority_range()

  def test_synchronize_default(self):
    """Tests that synchronize() correctly waits for async ops."""

    # Create a large tensor to make the transfer non-instantaneous
    size = 1024 * 1024
    t_tpu = torch.ones(size, device='tpu', dtype=torch.float32)
    t_cpu = torch.empty(size, device='cpu', pin_memory=True)

    # Start a non-blocking copy
    t_cpu.copy_(t_tpu, non_blocking=True)

    # Calling synchronize without arguments should sync the current device
    torch.accelerator.synchronize()

    # Verify data integrity
    utils.assert_close(t_cpu, torch.ones(size, dtype=torch.float32))

  def test_synchronize_from_multiple_threads(self):

    # Create a large tensor that will take a while to copy
    size = 8192 * 8192
    t_tpu = torch.ones(size, device='tpu', dtype=torch.float32)
    t_cpu = torch.empty(size, device='cpu', pin_memory=True)

    # Start a non-blocking copy
    t_cpu.copy_(t_tpu, non_blocking=True)

    def sync_and_check():
      torch.accelerator.synchronize()
      # Verify data integrity
      utils.assert_close(t_cpu, torch.ones(size, dtype=torch.float32))

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
      futures = [
          executor.submit(sync_and_check),
          executor.submit(sync_and_check),
      ]
      # Wait for all futures to complete. Exceptions will be re-raised.
      for future in concurrent.futures.as_completed(futures):
        future.result()

  def test_tpu_event_inherits_from_torch_event(self):
    """TpuEvent can be used wherever a torch.Event is expected."""
    event = torch.tpu.Event()

    self.assertIsInstance(event, torch.Event)
    self.assertEqual(event.device, torch.device('tpu'))
    # An unrecorded event should return True for query and no-op on synchronize.
    self.assertTrue(event.query())
    event.synchronize()

    # Verify CUDA-compatible external keyword argument is accepted.
    event_with_external = torch.tpu.Event(
        enable_timing=False, blocking=False, interprocess=False, external=False
    )
    self.assertIsInstance(event_with_external, torch.Event)

    # Record on specific stream and default accelerator stream.
    s = torch.tpu.Stream()
    recorded_event = event.record(s)
    self.assertIs(recorded_event, event)  # verify chaining: returns self
    s.wait_event(event)
    event.wait(s)
    event.synchronize()
    self.assertTrue(event.query())

    # Verify stream.record_event() returns a torch.Event.
    stream_event = s.record_event()
    self.assertIsInstance(stream_event, torch.Event)
    stream_event.synchronize()
    self.assertTrue(stream_event.query())

    # Verify TypeError is raised when a non-Stream object is passed to record.
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Python argument type check
        TypeError, 'expected torch.Stream, but got str'
    ):
      event.record('invalid')

    # Verify integer device index like 0 is correctly handled.
    event_device_idx = torch.tpu.Event(device=0)
    self.assertIsInstance(event_device_idx, torch.Event)
    self.assertEqual(event_device_idx.device, torch.device('tpu'))

  def test_event_partially_implemented(self):
    """Tests that ipc event methods remain unimplemented."""

    e = torch.tpu.Event()
    expected_msg = (
        'Streams and Events are not fully implemented in TorchTPU. Please file'
        ' a feature request describing your use case.'
    )
    with self.assertRaisesWithLiteralMatch(NotImplementedError, expected_msg):
      e.ipc_handle()

  def test_event_records_nonblocking_copy(self):

    size = 1024 * 1024
    t_tpu = torch.ones(size, device='tpu', dtype=torch.float32)
    t_cpu = torch.empty(size, device='cpu', pin_memory=True)

    t_cpu.copy_(t_tpu, non_blocking=True)
    event = torch.tpu.Event()
    event.record()
    event.synchronize()

    self.assertTrue(event.query())
    utils.assert_close(t_cpu, torch.ones(size, dtype=torch.float32))

  def test_event_snapshot_can_be_released_and_reused(self):

    size = 1024 * 1024
    first_t_tpu = torch.ones(size, device='tpu', dtype=torch.float32)
    first_t_cpu = torch.empty(size, device='cpu', pin_memory=True)
    second_t_tpu = torch.full((size,), 2.0, device='tpu', dtype=torch.float32)
    second_t_cpu = torch.empty(size, device='cpu', pin_memory=True)

    event = torch.tpu.Event()

    first_t_cpu.copy_(first_t_tpu, non_blocking=True)
    event.record()
    event.synchronize()
    utils.assert_close(first_t_cpu, torch.ones(size, dtype=torch.float32))

    second_t_cpu.copy_(second_t_tpu, non_blocking=True)
    event.record()
    event.synchronize()
    utils.assert_close(
        second_t_cpu, torch.full((size,), 2.0, dtype=torch.float32)
    )

  def test_async_transfer_on_separate_stream(self):
    """Tests async transfers on a separate stream."""
    size = 1024 * 1024
    t_tpu = torch.ones(size, device='tpu', dtype=torch.float32)
    t_cpu = torch.empty(size, device='cpu', pin_memory=True)

    default_stream = torch.accelerator.current_stream()
    transfer_stream = torch.tpu.Stream()

    # Start a non-blocking copy on the transfer stream
    with torch.tpu.stream(transfer_stream):
      current_stream = torch.accelerator.current_stream()
      self.assertEqual(current_stream.stream_id, transfer_stream.stream_id)
      t_cpu.copy_(t_tpu, non_blocking=True)
      transfer_event = torch.tpu.Event()
      transfer_event.record()

    self.assertEqual(
        torch.accelerator.current_stream().stream_id, default_stream.stream_id
    )

    # We should be able to synchronize on the event recorded on the
    # transfer stream.
    transfer_event.synchronize()

    self.assertTrue(transfer_event.query())
    utils.assert_close(t_cpu, torch.ones(size, dtype=torch.float32))

  def test_wait_event_waits_on_the_stream_it_is_called_on(self):
    """b.wait_event(ev) holds b, not the stream that is current at the call."""
    a = torch.tpu.Stream()
    b = torch.tpu.Stream()
    x = torch.full((8192, 8192), 1 / 8192, device='tpu')
    ones = torch.ones(1024, device='tpu')
    held = torch.zeros(1024, pin_memory=True)
    (x @ x).to('cpu')

    # Keep a busy for a while, so that ev stays pending below.
    with torch.tpu.stream(a):
      y = x
      for _ in range(100):
        y = y @ x
      ev = a.record_event()
    # The default stream is current: a wait that landed there would hold it.
    b.wait_event(ev)
    with torch.tpu.stream(b):
      held.copy_(ones, non_blocking=True)
      ev_b = b.record_event()

    # The default stream is not held: its copy completes while a is still busy.
    free = ones.to('cpu')
    self.assertFalse(ev.query())
    # b is held: its copy, and the event after it, complete only once ev has.
    self.assertFalse(ev_b.query())
    ev_b.synchronize()
    self.assertTrue(ev.query())
    # utils.assert_close() synchronizes the device, so it only runs from here.
    utils.assert_close(free, torch.ones(1024))
    utils.assert_close(held, torch.ones(1024))
    utils.assert_close(y[0, :2].to('cpu'), torch.full((2,), 1 / 8192))

  def test_record_stream_is_accepted_as_a_no_op(self):
    """record_stream() is accepted on a TPU tensor and leaves it untouched."""
    side = torch.tpu.Stream()
    x = torch.arange(16, dtype=torch.float32, device='tpu')

    self.assertIsNone(x.record_stream(side))
    with torch.tpu.stream(side):
      y = x * 2
      self.assertIsNone(y.record_stream(torch.tpu.default_stream()))
    self.assertIsNone(x.record_stream(torch.accelerator.current_stream()))

    utils.assert_close(x.to('cpu'), torch.arange(16, dtype=torch.float32))
    utils.assert_close(y.to('cpu'), torch.arange(16, dtype=torch.float32) * 2)

  def test_materialize_on_stream_switch(self):
    """Tests that a stream begins executing when leaving its context."""
    new_stream = torch.tpu.Stream()

    # Use DEFER_AND_FUSE to avoid automatic materialization.
    with execution_mode.set_eager_mode(execution_mode.EagerMode.DEFER_AND_FUSE):
      # Do some work on the default stream.
      x = torch.ones(1, device='tpu')
      self.assertFalse(sync.is_materializing(x))

      # Switch to the new stream.
      with torch.tpu.stream(new_stream):
        # Leaving the default stream should materialize x in the background.
        _wait_until_materializing(self, x)

  def test_stream_materialize_on_event(self):
    """Tests that streams materialize on event recording."""
    new_stream = torch.tpu.Stream()
    # Use DEFER_AND_FUSE to avoid automatic materialization.
    with execution_mode.set_eager_mode(execution_mode.EagerMode.DEFER_AND_FUSE):
      # Do some work on the new stream.
      with torch.tpu.stream(new_stream):
        x = torch.zeros(1, device='tpu')
        # Since we are in DEFER_AND_FUSE, it should not be materializing.
        self.assertFalse(sync.is_materializing(x))

        # Record an event on the stream. This should trigger materialization.
        event = torch.tpu.Event()
        event.record()

        # Verify that the tensor will start materializing.
        _wait_until_materializing(self, x)

    # Wait for the event to complete.
    event.synchronize()

    # Verify that the tensor is now materialized.
    self.assertTrue(sync.is_materialized(x))

  def test_stream_unpinned(self):
    """Tests that streams are unpinned by default."""
    new_stream = torch.tpu.Stream()
    self.assertFalse(new_stream.is_sparse)
    self.assertFalse(new_stream.is_dense)

  @oss_utils.skip_in_oss(
      'OSS libtpu version not high enough to support pinning'
  )
  def test_stream_pinned_to_sparse_core(self):
    """Tests that a stream can be pinned to a sparse core."""
    new_stream = torch.tpu.Stream(pinned='sparse')
    self.assertTrue(new_stream.is_sparse)
    self.assertFalse(new_stream.is_dense)

    x = torch.ones(1, device='cpu').to('tpu')
    y = torch.ones(1, device='cpu').to('tpu')
    with torch.tpu.stream(new_stream):
      z = x + y
      event = new_stream.record_event()
    event.synchronize()
    self.assertTrue(event.query())
    self.assertEqual(z.item(), 2)

  def test_stream_pinned_to_tensor_core(self):
    """Tests that a stream can be pinned to a dense core."""
    new_stream = torch.tpu.Stream(pinned='dense')
    self.assertTrue(new_stream.is_dense)
    self.assertFalse(new_stream.is_sparse)

    x = torch.ones(1, device='cpu').to('tpu')
    y = torch.ones(1, device='cpu').to('tpu')

    with torch.tpu.stream(new_stream):
      actual = (x + y).item()

    self.assertEqual(actual, 2)

  @oss_utils.skip_in_oss(
      'OSS libtpu version not high enough to support pinning'
  )
  def test_int64_add_dense_vs_sparse_bitwise(self):
    """Tests static int64 add parity between dense and sparse streams."""
    dense_stream = torch.tpu.Stream(pinned='dense')
    sparse_stream = torch.tpu.Stream(pinned='sparse')
    for shape in [(1,), (2,), (3,), (5,), (6,), (7,), (3, 5)]:
      cpu_x = _int64_boundary_tensor(shape)
      x = cpu_x.to('tpu')
      with torch.tpu.stream(dense_stream):
        dense = (x + 1).cpu()
      with torch.tpu.stream(sparse_stream):
        sparse = (x + 1).cpu()
      self.assertTrue(torch.equal(dense, sparse), msg=f'shape={shape}')
      self.assertTrue(torch.equal(sparse, cpu_x + 1), msg=f'shape={shape}')

  @parameterized.named_parameters(
      ('add', operator.add),
      ('sub', operator.sub),
  )
  @oss_utils.skip_in_oss(
      'OSS libtpu version not high enough to support pinning'
  )
  def test_int64_binary_dense_vs_sparse_bitwise(self, op):
    """Tests int64 tensor op tensor parity between dense and sparse streams."""
    dense_stream = torch.tpu.Stream(pinned='dense')
    sparse_stream = torch.tpu.Stream(pinned='sparse')
    for shape in [(1,), (2,), (3,), (5,), (6,), (7,), (3, 5)]:
      cpu_x = _int64_boundary_tensor(shape)
      # Shifting by one pairs each boundary value with the next one, so the
      # pairs carry and borrow across the 32 bit words and wrap at the sign bit.
      numel = cpu_x.numel()
      cpu_y = _int64_boundary_tensor((numel + 1,))[1:].reshape(shape)
      expected = op(cpu_x, cpu_y)
      x = cpu_x.to('tpu')
      y = cpu_y.to('tpu')
      with torch.tpu.stream(dense_stream):
        dense = op(x, y).cpu()
      with torch.tpu.stream(sparse_stream):
        sparse = op(x, y).cpu()
      self.assertTrue(torch.equal(dense, sparse), msg=f'shape={shape}')
      self.assertTrue(torch.equal(sparse, expected), msg=f'shape={shape}')

  @oss_utils.skip_in_oss(
      'OSS libtpu version not high enough to support pinning'
  )
  def test_int64_fill_from_scalar_dense_vs_sparse_bitwise(self):
    """Tests int64 fill from a rank 0 tensor on dense vs sparse streams."""
    dense_stream = torch.tpu.Stream(pinned='dense')
    sparse_stream = torch.tpu.Stream(pinned='sparse')
    for value in [0, 1, -1, (1 << 32) - 1, (1 << 40) + 7, -(2**63), 2**63 - 1]:
      tpu_scalar = torch.tensor(value, dtype=torch.int64).to('tpu')
      with torch.tpu.stream(dense_stream):
        dense_buf = torch.zeros(1, dtype=torch.int64, device='tpu')
        dense_buf.fill_(tpu_scalar)
        dense = dense_buf.cpu()
      with torch.tpu.stream(sparse_stream):
        sparse_buf = torch.zeros(1, dtype=torch.int64, device='tpu')
        sparse_buf.fill_(tpu_scalar)
        sparse = sparse_buf.cpu()
      expected = torch.tensor([value], dtype=torch.int64)
      self.assertTrue(torch.equal(dense, sparse), msg=f'value={value}')
      self.assertTrue(torch.equal(sparse, expected), msg=f'value={value}')

  @oss_utils.skip_in_oss(
      'OSS libtpu version not high enough to support pinning'
  )
  def test_int64_add_bounded_dynamic_3d_dense_vs_sparse_bitwise(self):
    """Tests 3D foldable bounded dynamic int64 add parity on dense vs sparse."""
    dense_stream = torch.tpu.Stream(pinned='dense')
    sparse_stream = torch.tpu.Stream(pinned='sparse')
    cpu_x = _int64_boundary_tensor((3, 8, 128))
    with execution_mode.set_eager_mode(execution_mode.EagerMode.DEFER_AND_FUSE):
      x_dense = cpu_x.to('tpu')
      dynamism.mark_dynamic(x_dense, 0, 2, 4)
      with torch.tpu.stream(dense_stream):
        dense = (x_dense + 1).cpu()

      x_sparse = cpu_x.to('tpu')
      dynamism.mark_dynamic(x_sparse, 0, 2, 4)
      with torch.tpu.stream(sparse_stream):
        sparse = (x_sparse + 1).cpu()

    self.assertTrue(torch.equal(dense, sparse))
    self.assertTrue(torch.equal(sparse, cpu_x + 1))

  @oss_utils.skip_in_oss(
      'OSS libtpu version not high enough to support pinning'
  )
  def test_int64_add_bounded_dynamic_1d_dense_vs_sparse_bitwise(self):
    """Tests rank 1 bounded dynamic int64 add parity on dense vs sparse."""
    # `dynamism.mark_dynamic` requires `lower_bound >= 2` because 0 and 1
    # sized dimensions carry PyTorch broadcast semantics; test the smallest
    # unaligned runtime sizes (2, 3, 5, 7).
    dense_stream = torch.tpu.Stream(pinned='dense')
    sparse_stream = torch.tpu.Stream(pinned='sparse')
    for runtime_size in [2, 3, 5, 7]:
      cpu_x = _int64_boundary_tensor((runtime_size,))
      with execution_mode.set_eager_mode(
          execution_mode.EagerMode.DEFER_AND_FUSE
      ):
        x_dense = cpu_x.to('tpu')
        dynamism.mark_dynamic(x_dense, 0, 2, 16)
        with torch.tpu.stream(dense_stream):
          dense = (x_dense + 1).cpu()

        x_sparse = cpu_x.to('tpu')
        dynamism.mark_dynamic(x_sparse, 0, 2, 16)
        with torch.tpu.stream(sparse_stream):
          sparse = (x_sparse + 1).cpu()

      self.assertTrue(
          torch.equal(dense, sparse), msg=f'runtime_size={runtime_size}'
      )
      self.assertTrue(
          torch.equal(sparse, cpu_x + 1), msg=f'runtime_size={runtime_size}'
      )


class TorchStreamsTest(seed_test_utils.RepeatableTest):
  """Tests for torch.Stream and torch.Event.

  This is the PyTorch device-agnostic interface which lacks any TPU-specific
  behavior.
  """

  def test_stream(self):
    """Tests basic usage of streams and events."""
    # PyTorch bug: torch.Stream(device='tpu') raises UnicodeDecodeError
    # "'utf-8' codec can't decode byte 0xff in position 28: invalid start byte"
    dummy = torch.empty(1, device='tpu')
    new_stream = torch.Stream(device=dummy.device)
    del dummy

    with new_stream:
      x = torch.ones((8, 8), device='tpu')
      event = new_stream.record_event()

    # Exit and re-enter the stream context.
    with new_stream:
      y = x + x

    event.wait()

    new_stream.synchronize()

    z = y + y
    z.to('cpu')

  def test_event_records_nonblocking_copy(self):

    size = 1024 * 1024
    t_tpu = torch.ones(size, device='tpu', dtype=torch.float32)
    t_cpu = torch.empty(size, device='cpu', pin_memory=True)

    t_cpu.copy_(t_tpu, non_blocking=True)
    event = torch.Event(device='tpu')
    event.record()
    event.synchronize()

    self.assertTrue(event.query())
    utils.assert_close(t_cpu, torch.ones(size, dtype=torch.float32))

  def test_event_snapshot_can_be_released_and_reused(self):

    size = 1024 * 1024
    first_t_tpu = torch.ones(size, device='tpu', dtype=torch.float32)
    first_t_cpu = torch.empty(size, device='cpu', pin_memory=True)
    second_t_tpu = torch.full((size,), 2.0, device='tpu', dtype=torch.float32)
    second_t_cpu = torch.empty(size, device='cpu', pin_memory=True)

    event = torch.Event(device='tpu')
    first_t_cpu.copy_(first_t_tpu, non_blocking=True)
    event.record()
    event.synchronize()
    utils.assert_close(first_t_cpu, torch.ones(size, dtype=torch.float32))

    second_t_cpu.copy_(second_t_tpu, non_blocking=True)
    event.record()
    event.synchronize()
    utils.assert_close(
        second_t_cpu, torch.full((size,), 2.0, dtype=torch.float32)
    )

  def test_async_transfer_on_separate_stream(self):
    """Tests async transfers on a separate stream."""
    size = 1024 * 1024
    t_tpu = torch.ones(size, device='tpu', dtype=torch.float32)
    t_cpu = torch.empty(size, device='cpu', pin_memory=True)

    # PyTorch bug: torch.Stream(device='tpu') raises UnicodeDecodeError
    # "'utf-8' codec can't decode byte 0xff in position 28: invalid start byte"
    transfer_stream = torch.Stream(device=t_tpu.device)

    # Start a non-blocking copy on the transfer stream
    with transfer_stream:
      t_cpu.copy_(t_tpu, non_blocking=True)
      transfer_event = transfer_stream.record_event()

    # We should be able to synchronize on the event recorded on the
    # transfer stream.
    transfer_event.synchronize()

    self.assertTrue(transfer_event.query())
    utils.assert_close(t_cpu, torch.ones(size, dtype=torch.float32))

  def test_materialize_on_stream_switch(self):
    """Tests that a stream begins executing when leaving its context."""
    # PyTorch bug: torch.Stream(device='tpu') raises UnicodeDecodeError
    # "'utf-8' codec can't decode byte 0xff in position 28: invalid start byte"
    dummy = torch.empty(1, device='tpu')
    new_stream = torch.Stream(device=dummy.device)
    del dummy

    with execution_mode.set_eager_mode(execution_mode.EagerMode.DEFER_AND_FUSE):
      # Do some work on the default stream.
      x = torch.ones(1, device='tpu')
      self.assertFalse(sync.is_materializing(x))

      # Switch to the new stream.
      with new_stream:
        # Leaving the default stream should materialize x in the background.
        _wait_until_materializing(self, x)

  def test_stream_materialize_on_event(self):
    """Tests that streams materialize on event recording."""
    # PyTorch bug: torch.Stream(device='tpu') raises UnicodeDecodeError
    # "'utf-8' codec can't decode byte 0xff in position 28: invalid start byte"
    dummy = torch.empty(1, device='tpu')
    new_stream = torch.Stream(device=dummy.device)
    del dummy

    # Use DEFER_AND_FUSE to avoid automatic materialization.
    with execution_mode.set_eager_mode(execution_mode.EagerMode.DEFER_AND_FUSE):
      # Do some work on the new stream.
      with new_stream:
        x = torch.zeros(1, device='tpu')
        # Since we are in DEFER_AND_FUSE, it should not be materializing.
        self.assertFalse(sync.is_materializing(x))

        # Record an event on the stream. This should trigger materialization
        # in the background.
        event = new_stream.record_event()
        _wait_until_materializing(self, x)

    # Wait for the event to complete.
    event.synchronize()

    # Verify that the tensor is now materialized.
    self.assertTrue(sync.is_materialized(x))

  @absltest.skipIf(
      utils.get_torch_version() < (2, 12),
      'torch.Stream.is_capturing() requires PyTorch >= 2.12.',
  )
  def test_streams_are_not_capturing_without_graph_capture(self):
    """No stream reports that it is capturing a graph outside of capture."""
    device = torch.device('tpu', torch.accelerator.current_device_index())
    new_stream = torch.Stream(device=device)

    self.assertFalse(new_stream.is_capturing())
    self.assertFalse(torch.tpu.Stream().is_capturing())
    self.assertFalse(torch.accelerator.current_stream().is_capturing())
    with new_stream:
      self.assertFalse(torch.accelerator.current_stream().is_capturing())

  def test_elapsed_time_reflects_host_time(self):
    # Record two events with host delay but no device-side work between them.
    start = torch.tpu.Event(enable_timing=True)
    end = torch.tpu.Event(enable_timing=True)
    start.record()
    time.sleep(1)
    end.record()
    end.synchronize()

    # The elapsed time should reflect the delay inserted by the host.
    device_time_ms = start.elapsed_time(end)
    self.assertGreater(device_time_ms, 990)  # 1% tolerance

  def test_errors_preserved_after_stream_exit(self):
    new_stream = torch.tpu.Stream()
    with torch.tpu.stream(new_stream):
      # This will fail to compile due to a compile-time OOM (it would require
      # 4 petabytes of HBM).
      x = torch.ones((1024, 1024, 1024, 1024, 1024), device='tpu')

    # Exit the stream, and wait on host. Errors will not be raised here.
    time.sleep(1)

    # The next sync will pick up the error.
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=tests error timing
        RuntimeError, 'out of memory'
    ):
      torch.accelerator.synchronize()

    # Attempting to use the value will also propagate the error.
    y = (x + 1)[0, 0, 0, 0, 0]
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=tests error timing
        RuntimeError, 'out of memory'
    ):
      y.item()

  def test_query_stream(self):
    current_stream = torch.accelerator.current_stream()
    x = torch.zeros(1024, device='tpu')
    current_stream.synchronize()
    # Query() should return true after synchronization.
    self.assertTrue(current_stream.query())

    # Do some work to make the stream busy.
    for _ in range(100):
      x.add_(1)
    # The stream is busy doing the work.
    self.assertFalse(current_stream.query())

    # Busy-wait will eventually complete and return true.
    seconds_waited = 0.0
    while not current_stream.query() and seconds_waited < 30.0:
      time.sleep(0.1)
      seconds_waited += 0.1
    self.assertLess(seconds_waited, 30.0)

  def test_query_stream_deferred_busy_wait(self):
    current_stream = torch.accelerator.current_stream()
    x = torch.zeros(1024, device='tpu')
    current_stream.synchronize()
    # Query() should return true after synchronization.
    self.assertTrue(current_stream.query())

    # Schedule some work and make sure it's left deferred.
    with execution_mode.set_eager_mode(execution_mode.EagerMode.DEFER_AND_FUSE):
      # Don't execute anything in a loop as this would trigger materialization.
      x.add_(1)
      x.mul_(2)
      x.pow_(3)
      # The stream is busy doing the work.
      self.assertFalse(current_stream.query())

      # Busy-wait will eventually complete and return true.
      seconds_waited = 0.0
      while not current_stream.query() and seconds_waited < 30.0:
        time.sleep(0.1)
        seconds_waited += 0.1
      self.assertLess(seconds_waited, 30.0)

  def test_query_stream_returns_true_after_error(self):
    current_stream = torch.accelerator.current_stream()

    # This will fail to compile due to a compile-time OOM (it would require
    # 4 petabytes of HBM).
    x = torch.ones((1024, 1024, 1024, 1024, 1024), device='tpu')

    # query() may initially return a non-error `false` while trying to compile,
    # but will eventually return `true` without raising an exception.
    seconds_waited = 0.0
    while not current_stream.query() and seconds_waited < 30.0:
      time.sleep(0.1)
      seconds_waited += 0.1
    self.assertLess(seconds_waited, 30.0)

    # The next sync point will raise the error.
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=tests presence of error
        RuntimeError, 'out of memory'
    ):
      x[0, 0, 0, 0, 0].item()

    # Subsequent sync points will not re-raise the error.
    current_stream.synchronize()
    torch.accelerator.synchronize()


# The two public constructors of a TPU event.
_EVENT_CONSTRUCTORS = (
    ('tpu_event', torch.tpu.Event),
    ('torch_event', functools.partial(torch.Event, device='tpu')),
)


class EventElapsedTimeTest(seed_test_utils.RepeatableTest):
  """Tests for elapsed_time() of torch.tpu.Event and torch.Event.

  The parameterized tests run with both constructors, since torch.tpu.Event
  overrides the event methods of torch.Event.
  """

  @parameterized.named_parameters(*_EVENT_CONSTRUCTORS)
  def test_event_elapsed_time(self, make_event):
    """Tests that elapsed_time() lies within the host-observed interval."""
    x = torch.full((2048, 2048), 1 / 2048, device='tpu')
    (x @ x).to('cpu')

    start = make_event(enable_timing=True)
    end = make_event(enable_timing=True)
    host_start = time.perf_counter()
    start.record()
    y = x
    for _ in range(10):
      y = y @ x
    end.record()
    end.synchronize()
    elapsed_ms = start.elapsed_time(end)
    host_elapsed_ms = (time.perf_counter() - host_start) * 1000

    self.assertGreater(elapsed_ms, 0.0)
    self.assertLessEqual(elapsed_ms, host_elapsed_ms)
    self.assertEqual(end.elapsed_time(start), -elapsed_ms)
    self.assertEqual(end.elapsed_time(end), 0.0)

  @parameterized.named_parameters(*_EVENT_CONSTRUCTORS)
  def test_event_elapsed_time_ends_when_work_completes(self, make_event):
    """Tests that the end time is taken when the work completes.

    The host waits until the end event has completed, then sleeps before it
    synchronizes, which must not count.
    """
    x = torch.ones((8, 8), device='tpu')
    start = make_event(enable_timing=True)
    end = make_event(enable_timing=True)
    host_start = time.perf_counter()
    start.record()
    y = x + x
    end.record()
    while not end.query():
      time.sleep(0.001)
    host_completed = time.perf_counter()
    time.sleep(0.1)
    end.synchronize()

    self.assertLessEqual(
        start.elapsed_time(end), (host_completed - host_start) * 1000
    )
    utils.assert_close(y.to('cpu'), torch.full((8, 8), 2.0))

  @parameterized.named_parameters(*_EVENT_CONSTRUCTORS)
  def test_event_elapsed_time_chained_pending_events(self, make_event):
    """Tests events recorded back to back while earlier work is pending.

    The end event completes right after the start event does, so the start
    event must be stamped before the end event is released.
    """
    size = 8192 * 8192
    t_tpu = torch.ones(size, device='tpu', dtype=torch.float32)
    t_cpu = torch.empty(size, device='cpu', pin_memory=True)

    for _ in range(20):
      t_cpu.copy_(t_tpu, non_blocking=True)
      start = make_event(enable_timing=True)
      end = make_event(enable_timing=True)
      start.record()
      end.record()
      end.synchronize()
      self.assertGreaterEqual(start.elapsed_time(end), 0.0)

  @parameterized.named_parameters(*_EVENT_CONSTRUCTORS)
  def test_event_elapsed_time_start_during_pending_copy(self, make_event):
    """Tests a start event recorded while a large copy is in flight.

    The start event completes when the copy does, and the elapsed time lies
    within the interval the host observes around the copy and the timed work.
    """
    size = 8192 * 8192
    t_tpu = torch.ones(size, device='tpu', dtype=torch.float32)
    t_cpu = torch.empty(size, device='cpu', pin_memory=True)
    x = torch.ones((8, 8), device='tpu')
    (x + x).to('cpu')

    host_start = time.perf_counter()
    t_cpu.copy_(t_tpu, non_blocking=True)
    start = make_event(enable_timing=True)
    end = make_event(enable_timing=True)
    start.record()
    y = x + x
    end.record()
    torch.accelerator.synchronize()
    host_elapsed_ms = (time.perf_counter() - host_start) * 1000
    elapsed_ms = start.elapsed_time(end)

    self.assertGreaterEqual(elapsed_ms, 0.0)
    self.assertLessEqual(elapsed_ms, host_elapsed_ms)
    utils.assert_close(y.to('cpu'), torch.full((8, 8), 2.0))

  @parameterized.named_parameters(*_EVENT_CONSTRUCTORS)
  def test_event_elapsed_time_uses_latest_record(self, make_event):
    """Tests that elapsed_time() uses the times of the latest record() calls."""
    x = torch.ones((8, 8), device='tpu')
    start = make_event(enable_timing=True)
    end = make_event(enable_timing=True)
    host_start = time.perf_counter()
    start.record()
    end.record()
    end.synchronize()
    first_ms = start.elapsed_time(end)
    host_first_end = time.perf_counter()

    # The end event recorded again completes after host_rerecord, while its
    # first completion preceded host_first_end.
    time.sleep(0.01)
    host_rerecord = time.perf_counter()
    y = x + x
    end.record()
    end.synchronize()
    second_ms = start.elapsed_time(end)
    self.assertGreaterEqual(
        second_ms - first_ms, (host_rerecord - host_first_end) * 1000
    )
    self.assertLessEqual(second_ms, (time.perf_counter() - host_start) * 1000)

    # Both events recorded again complete within the latest host interval.
    host_third_start = time.perf_counter()
    start.record()
    y = y + x
    end.record()
    end.synchronize()
    third_ms = start.elapsed_time(end)
    self.assertBetween(
        third_ms, 0.0, (time.perf_counter() - host_third_start) * 1000
    )
    utils.assert_close(y.to('cpu'), torch.full((8, 8), 3.0))

  def test_event_elapsed_time_to_torch_event(self):
    """Tests a torch.tpu.Event timed against a torch.Event end event."""
    x = torch.ones((8, 8), device='tpu')
    start = torch.tpu.Event(enable_timing=True)
    end = torch.Event(device='tpu', enable_timing=True)
    host_start = time.perf_counter()
    start.record()
    y = x + x
    end.record()
    end.synchronize()
    elapsed_ms = start.elapsed_time(end)

    self.assertBetween(
        elapsed_ms, 0.0, (time.perf_counter() - host_start) * 1000
    )
    utils.assert_close(y.to('cpu'), torch.full((8, 8), 2.0))


class TorchCompileStreamsTest(seed_test_utils.RepeatableTest):
  """Stream switches, waits, events, and synchronizes inside torch.compile."""

  def setUp(self):
    super().setUp()
    torch._dynamo.reset()

  def _compile(self, fn, debugs=None):
    options = {} if debugs is None else {'debug_callback': debugs.append}
    return torch.compile(fn, backend='tpu', fullgraph=True, options=options)

  def _big(self) -> torch.Tensor:
    """Returns a matrix that equals each of its powers."""
    return torch.full((8192, 8192), 1 / 8192, device='tpu')

  def _chain(self, t: torch.Tensor, iters: int = 20) -> torch.Tensor:
    y = t
    for _ in range(iters):
      y = y @ t
    return y

  @parameterized.named_parameters(
      ('wait_stream', 'wait_stream'),
      ('record_and_wait_event', 'record_and_wait_event'),
  )
  def test_internal_stream_ops_fuse_into_one_program(self, kind: str):
    first, second = torch.tpu.Stream(), torch.tpu.Stream()
    ambient = torch.accelerator.current_stream()
    # Argless `stream.record_event()` is traced only by PyTorch >= 2.12.
    ev = torch.tpu.Event() if utils.get_torch_version() < (2, 12) else None

    def step(x: torch.Tensor) -> torch.Tensor:
      if kind == 'wait_stream':
        first.wait_stream(torch.accelerator.current_stream())
        with torch.tpu.stream(first):
          y = x + 1.0
        torch.accelerator.current_stream().wait_stream(first)
        return y * 2.0
      with torch.tpu.stream(first):
        y = x + 1.0
        produced = (
            first.record_event() if ev is None else first.record_event(ev)
        )
      second.wait_event(produced)
      with torch.tpu.stream(second):
        z = y * 2.0
      torch.accelerator.current_stream().wait_stream(second)
      return z

    debugs = []
    x = torch.arange(32, dtype=torch.float32, device='tpu')
    out = self._compile(step, debugs)(x)

    utils.assert_close(out.cpu(), (x.cpu() + 1.0) * 2.0)
    self.assertEqual(torch.accelerator.current_stream(), ambient)
    self.assertLen(debugs, 1)
    (split_exec,) = debugs[0].compiled_executables
    self.assertLen(split_exec.compiled_executables, 1)

  def test_stream_none_current_stream_and_synchronize_inside_compile(self):
    def step(x: torch.Tensor) -> torch.Tensor:
      cur = torch.tpu.current_stream()
      cur0 = torch.tpu.current_stream(torch.device('tpu', 0))
      with torch.tpu.stream(None):
        y = x + 1.0
      cur.wait_stream(cur0)
      torch.tpu.synchronize(0)
      return y * 2.0

    x = torch.arange(16, dtype=torch.float32, device='tpu')
    with mock.patch.object(
        annotations, '_internal_apis_allowed_for_testing', True
    ):
      out = self._compile(step)(x)

    self.assertTrue(sync.is_materialized(out))
    utils.assert_close(out.cpu(), (x.cpu() + 1.0) * 2.0)

  def _slow_copy(self) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns the target and source of a copy that outlasts small programs.

    Compute cannot show that a program waits: programs run in issue order.
    """
    src = torch.ones((128, 1024, 1024), device='tpu')
    return torch.empty(src.shape, pin_memory=True), src

  @parameterized.named_parameters(
      ('event_wait', 'event_wait'),
      ('wait_stream', 'wait_stream'),
      ('stream_switch', 'stream_switch'),
      ('on_side_stream', 'on_side_stream'),
  )
  def test_program_waits_for_earlier_work(self, mode: str):
    producer = torch.tpu.Stream()
    ready = torch.tpu.Event()
    dst, src = self._slow_copy()
    x = torch.arange(16, dtype=torch.float32, device='tpu')

    def step(t: torch.Tensor) -> torch.Tensor:
      if mode == 'stream_switch':
        with torch.tpu.stream(producer):
          return t * 2.0
      if mode == 'wait_stream':
        torch.accelerator.current_stream().wait_stream(producer)
      else:
        ready.wait()
      return t * 2.0

    launch = (
        torch.tpu.Stream()
        if mode == 'on_side_stream'
        else torch.accelerator.current_stream()
    )
    debugs = []
    compiled = self._compile(step, debugs)
    with torch.tpu.stream(launch):
      compiled(x)  # `ready` is not recorded yet, so it holds nothing.
    torch.accelerator.synchronize()

    with torch.tpu.stream(producer):
      dst.copy_(src, non_blocking=True)
      ready.record()
    with torch.tpu.stream(launch):
      out = compiled(x)
    done = launch.record_event()
    copy_pending = not ready.query()
    done.synchronize()
    self.assertTrue(copy_pending)
    self.assertTrue(ready.query())
    utils.assert_close(out.cpu(), x.cpu() * 2.0)
    self.assertLen(debugs, 1)

  def test_events_recorded_inside_compile_awaited_in_eager(self):
    side, waiter = torch.tpu.Stream(), torch.tpu.Stream()
    recorded = torch.tpu.Event()
    x = self._big()

    def existing_event(t: torch.Tensor):
      with torch.tpu.stream(side):
        y = self._chain(t)
        recorded.record(side)
      return y, recorded

    def returned_event(t: torch.Tensor):
      with torch.tpu.stream(side):
        y = self._chain(t)
      return y, side.record_event()

    cases = [existing_event]
    if utils.get_torch_version() >= (2, 12):
      cases.append(returned_event)
    for fn in cases:
      with self.subTest(fn=fn.__name__):
        torch._dynamo.reset()
        compiled = self._compile(fn)
        compiled(x)
        torch.accelerator.synchronize()
        out, ev = compiled(x)
        if fn is existing_event:
          self.assertFalse(ev.query())
        waiter.wait_event(ev)
        waiter.synchronize()
        self.assertTrue(sync.is_materialized(out))

  def test_event_awaited_and_recorded_again_inside_compile(self):
    producer = torch.tpu.Stream()
    ev = torch.tpu.Event()
    dst, src = self._slow_copy()
    x = torch.ones(8, device='tpu')

    def step(t: torch.Tensor) -> torch.Tensor:
      ev.wait()
      y = t + 1.0
      ev.record()
      return y

    compiled = self._compile(step)
    compiled(x)
    torch.accelerator.synchronize()

    with torch.tpu.stream(producer):
      dst.copy_(src, non_blocking=True)
      ev.record()
    copied = producer.record_event()
    out = compiled(x)
    pending = not ev.query()
    ev.synchronize()
    self.assertTrue(pending)
    self.assertTrue(copied.query())
    self.assertTrue(sync.is_materialized(out))

  def test_program_does_not_wait_for_an_event_it_records(self):
    copy_stream = torch.tpu.Stream()
    ev = torch.tpu.Event()
    dst, src = self._slow_copy()

    def step(t: torch.Tensor) -> torch.Tensor:
      y = t + 1.0
      ev.record()
      ev.wait()
      return y * 2.0

    compiled = self._compile(step)
    x = torch.ones(8, device='tpu')
    compiled(x)
    torch.accelerator.synchronize()

    with torch.tpu.stream(copy_stream):
      dst.copy_(src, non_blocking=True)
      ev.record()
    copied = copy_stream.record_event()
    compiled(x)
    ev.synchronize()
    copy_pending = not copied.query()
    copied.synchronize()
    self.assertTrue(copy_pending)

  def test_reused_streams_and_events_do_not_recompile_or_capture_stale_event(
      self,
  ):
    debugs = []

    def step(x, transfer, ready, done):
      main = torch.accelerator.current_stream()
      ready.record(main)
      with torch.tpu.stream(transfer):
        ready.wait(transfer)
        y = self._chain(x, 8)
        done.record(transfer)
      done.wait(main)
      main.wait_stream(transfer)
      return y

    compiled = self._compile(step, debugs)
    x = self._big()
    compiled(x, torch.tpu.Stream(), torch.tpu.Event(), torch.tpu.Event())
    torch.accelerator.synchronize()

    for _ in range(3):
      transfer = torch.tpu.Stream()
      ready, done = torch.tpu.Event(), torch.tpu.Event()
      ready.record()
      out = compiled(x, transfer, ready, done)
      done.synchronize()
      self.assertTrue(done.query())
      self.assertTrue(sync.is_materialized(out))

    self.assertLen(debugs, 1)

  def test_stream_used_inside_is_busy_until_program_is_done(self):
    side = torch.tpu.Stream()
    x = self._big()

    def step(t: torch.Tensor) -> torch.Tensor:
      with torch.tpu.stream(side):
        return self._chain(t)

    compiled = self._compile(step)
    compiled(x)
    torch.accelerator.synchronize()

    out = compiled(x)
    busy = not side.record_event().query()
    side.synchronize()

    self.assertTrue(busy)
    self.assertTrue(sync.is_materialized(out))

  @parameterized.named_parameters(
      ('pytorch_passes_streams', True),
      ('fallback_latest_streams', False),
  )
  def test_backward_of_ops_on_side_stream_keeps_stream_busy(
      self, backward_sees_forward_streams: bool
  ):
    if (
        backward_sees_forward_streams
        and not stream_boundary.BACKWARD_SEES_FORWARD_STREAMS
    ):
      self.skipTest('Requires PyTorch >= 2.14 external object snapshot')
    side = torch.tpu.Stream()
    x = self._big()

    def step(w: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
      with torch.tpu.stream(side):
        h = self._chain(w * t, 8)
      return h.sum()

    w = torch.ones_like(x, requires_grad=True)
    with mock.patch.object(
        stream_boundary,
        'BACKWARD_SEES_FORWARD_STREAMS',
        backward_sees_forward_streams,
    ):
      loss = self._compile(step)(w, x)
      torch.accelerator.synchronize()
      # Another compiled call runs between forward and backward.
      self._compile(lambda t: t + 1.0)(torch.ones(4, device='tpu'))

      loss.backward()
      busy = not side.record_event().query()
      side.synchronize()

    self.assertTrue(busy)
    self.assertTrue(sync.is_materialized(w.grad))

  def test_ops_on_side_stream_compile_without_triton(self):
    side = torch.tpu.Stream()
    w_eager = torch.ones((16, 16), device='tpu', requires_grad=True)
    x = torch.arange(256, dtype=torch.float32, device='tpu').reshape(16, 16)

    def side_bwd(w: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
      with torch.tpu.stream(side):
        h = (w * t) @ t
      return h.sum()

    def ckpt_layer(w: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
      with torch.tpu.stream(side):
        h = t @ w
      return torch.relu(h)

    def side_ckpt(w: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
      return checkpoint.checkpoint(ckpt_layer, w, t, use_reentrant=False).sum()

    def side_mutate(t: torch.Tensor) -> torch.Tensor:
      with torch.tpu.stream(side):
        t.add_(1.0)
      return t * 2.0

    side_bwd(w_eager, x).backward()
    w_ckpt_eager = w_eager.detach().clone().requires_grad_(True)
    side_ckpt(w_ckpt_eager, x).backward()

    # PyTorch 2.11-2.14 import triton here if AOTAutograd sees GPU streams.
    with mock.patch.object(
        aot_streams,
        'get_transfer_time',
        side_effect=ModuleNotFoundError('triton'),
    ):
      w_comp = w_eager.detach().clone().requires_grad_(True)
      self._compile(side_bwd)(w_comp, x).backward()
      utils.assert_close(w_comp.grad.cpu(), w_eager.grad.cpu())

      torch._dynamo.reset()
      w_ckpt = w_eager.detach().clone().requires_grad_(True)
      self._compile(side_ckpt)(w_ckpt, x).backward()
      utils.assert_close(w_ckpt.grad.cpu(), w_ckpt_eager.grad.cpu())

      torch._dynamo.reset()
      buf = torch.ones(8, device='tpu')
      out = self._compile(side_mutate)(buf)
      utils.assert_close(buf.cpu(), torch.full((8,), 2.0))
      utils.assert_close(out.cpu(), torch.full((8,), 4.0))

  def test_checkpointed_ops_on_side_stream_keep_it_busy(self):
    side = torch.tpu.Stream()
    x = self._big()
    w = torch.ones_like(x, requires_grad=True)

    def layer(w: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
      with torch.tpu.stream(side):
        return self._chain(w * t, 8)

    def step(w: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
      return checkpoint.checkpoint(layer, w, t, use_reentrant=False).sum()

    compiled = self._compile(step)
    compiled(w, x).backward()
    w.grad = None
    torch.accelerator.synchronize()

    loss = compiled(w, x)
    forward_busy = not side.record_event().query()
    side.synchronize()
    loss.backward()
    backward_busy = not side.record_event().query()
    side.synchronize()
    self.assertTrue(forward_busy)
    self.assertTrue(backward_busy)
    self.assertTrue(sync.is_materialized(w.grad))

  def test_synchronize_inside_waits_for_earlier_and_own_work(self):
    size = 4096 * 4096
    src = torch.full((size,), 5.0, device='tpu', dtype=torch.float32)
    dst = torch.zeros(size, device='cpu', pin_memory=True)

    def step(x: torch.Tensor) -> torch.Tensor:
      y = x + 1.0
      torch.accelerator.synchronize()
      return y * 2.0

    debugs = []
    compiled = self._compile(step, debugs)
    x = torch.ones(16, device='tpu')
    compiled(x)
    torch.accelerator.synchronize()

    dst.copy_(src, non_blocking=True)
    out = compiled(x)

    self.assertEqual(dst[-1].item(), 5.0)
    self.assertTrue(sync.is_materialized(out))
    (split_exec,) = debugs[0].compiled_executables
    self.assertLen(split_exec.compiled_executables, 1)

  def test_stream_and_event_synchronize_inside_cover_program(self):
    side = torch.tpu.Stream()
    done = torch.tpu.Event()
    x = self._big()

    def stream_sync(t: torch.Tensor) -> torch.Tensor:
      with torch.tpu.stream(side):
        y = self._chain(t)
      side.synchronize()
      return y

    def event_sync(t: torch.Tensor) -> torch.Tensor:
      with torch.tpu.stream(side):
        y = t @ t
        done.synchronize()  # Waits for the record of the previous call.
        y = self._chain(y)
        done.record(side)
      done.synchronize()
      return y

    for step in (stream_sync, event_sync):
      with self.subTest(step=step.__name__):
        torch._dynamo.reset()
        compiled = self._compile(step)
        compiled(x)
        torch.accelerator.synchronize()

        out = compiled(x)
        idle = torch.accelerator.current_stream().record_event().query()

        self.assertTrue(idle)
        self.assertTrue(sync.is_materialized(out))

  def test_timing_events_bracket_compiled_program(self):
    copy_stream = torch.tpu.Stream()
    copied = torch.tpu.Event()
    start = torch.tpu.Event(enable_timing=True)
    end = torch.tpu.Event(enable_timing=True)
    dst, src = self._slow_copy()

    def step(t: torch.Tensor) -> torch.Tensor:
      with torch.no_grad():  # Traced as a call, but `start` still comes first.
        start.record()
        copied.wait()
        y = t + 1.0
        end.record()
      return y

    compiled = self._compile(step)
    x = torch.ones(8, device='tpu')
    compiled(x)
    torch.accelerator.synchronize()

    with torch.tpu.stream(copy_stream):
      dst.copy_(src, non_blocking=True)
      copied.record()
    out = compiled(x)
    start.synchronize()
    copy_pending = not copied.query()
    end.synchronize()
    self.assertTrue(copy_pending)
    self.assertTrue(copied.query())
    self.assertTrue(sync.is_materialized(out))
    self.assertGreater(start.elapsed_time(end), 0.0)

  def test_program_waits_for_what_a_synchronize_between_ops_waits_for(self):
    copy_stream = torch.tpu.Stream()
    copied = torch.tpu.Event(enable_timing=True)
    end = torch.tpu.Event(enable_timing=True)
    dst, src = self._slow_copy()

    def step(t: torch.Tensor) -> torch.Tensor:
      y = t + 1.0
      end.record()  # Completes with the program.
      copy_stream.synchronize()
      return y * 2.0

    compiled = self._compile(step)
    x = torch.ones(8, device='tpu')
    compiled(x)
    torch.accelerator.synchronize()

    with torch.tpu.stream(copy_stream):
      dst.copy_(src, non_blocking=True)
      copied.record()
    compiled(x)
    end.synchronize()
    self.assertGreater(copied.elapsed_time(end), 0.0)

  def test_async_compile_exports_after_another_frame_is_traced(self):
    side = torch.tpu.Stream()
    done = torch.tpu.Event()

    def step(x: torch.Tensor) -> torch.Tensor:
      with torch.tpu.stream(side):
        y = x + 1.0
        done.record()
      torch.accelerator.current_stream().wait_stream(side)
      return y * 2.0

    x = torch.arange(8, dtype=torch.float32, device='tpu')
    compiled = torch.compile(
        step, backend='tpu', fullgraph=True, options={'async_compile': True}
    )
    other = torch.compile(lambda t: t * 3.0, backend='eager')
    # Hold the export lock: the worker exports only after `other` is traced.
    with export_lib._fx_to_mlir_lock:
      with self.assertRaises(  # ASSERT_RAISES_OK=async compile warm-up signal
          tpu_compile.AsyncCompilationSubmitted
      ) as submitted:
        compiled(x)
      other(x)
    # The first call launched nothing, so it recorded nothing.
    self.assertEqual(done.event_id, 0)
    tpu_compile.resolve_compilations([submitted.exception])

    utils.assert_close(compiled(x).cpu(), (x.cpu() + 1.0) * 2.0)
    self.assertNotEqual(done.event_id, 0)

  def test_calls_in_a_function_that_is_not_compiled_run_eagerly(self):
    side, other = torch.tpu.Stream(), torch.tpu.Stream()
    start = torch.tpu.Event(enable_timing=True)
    end = torch.tpu.Event(enable_timing=True)
    counter = dynamo_testing.CompileCounterWithBackend('tpu')

    def step() -> tuple[bool, bool]:
      torch._dynamo.skip_frame()  # Dynamo still meets the calls below.
      start.record(side)
      side.record_event(end)
      end.wait(other)
      other.wait_event(start)
      other.wait_stream(side)
      end.synchronize()
      other.synchronize()
      start.elapsed_time(end)
      return end.query(), other.query()

    self.assertEqual(torch.compile(step, backend=counter)(), (True, True))
    self.assertEqual(counter.frame_count, 0)

  def test_dynamic_shapes_share_one_program(self):
    side = torch.tpu.Stream()
    ev = torch.tpu.Event()
    lift_stream_calls = stream_boundary.lift_stream_calls
    new_guards = []

    def count_guards(graph_module: torch.fx.GraphModule):
      shape_env = torch._guards.TracingContext.get().fake_mode.shape_env
      guards = len(shape_env.guards)
      result = lift_stream_calls(graph_module)
      new_guards.append(len(shape_env.guards) - guards)
      return result

    def step(x: torch.Tensor) -> torch.Tensor:
      ev.wait()
      with torch.tpu.stream(side):
        y = x * 2.0 + 1.0
        ev.record(side)
      return y

    debugs = []
    compiled = self._compile(step, debugs)
    x1 = torch.arange(16, dtype=torch.float32, device='tpu').reshape(4, 4)
    x2 = torch.arange(32, dtype=torch.float32, device='tpu').reshape(8, 4)
    torch._dynamo.mark_dynamic(x1, 0, min=2, max=16)
    with mock.patch.object(stream_boundary, 'lift_stream_calls', count_guards):
      out1 = compiled(x1)
      out2 = compiled(x2)

    ev.synchronize()
    utils.assert_close(out1.cpu(), x1.cpu() * 2.0 + 1.0)
    utils.assert_close(out2.cpu(), x2.cpu() * 2.0 + 1.0)
    self.assertLen(debugs, 1)
    self.assertEqual(new_guards, [0])

  @oss_utils.skip_in_oss(
      'OSS libtpu version not high enough to support pinning'
  )
  def test_pinned_stream_compiles_with_a_warning(self):
    pinned = torch.tpu.Stream(pinned='sparse')

    def step(x: torch.Tensor) -> torch.Tensor:
      with torch.tpu.stream(pinned):
        return x + 1.0

    x = torch.arange(16, dtype=torch.float32, device='tpu')
    with self.assertLogs(logging.get_absl_logger(), level='WARNING') as logs:
      out = self._compile(step)(x)

    utils.assert_close(out.cpu(), x.cpu() + 1.0)
    self.assertTrue(any('core pinning' in line for line in logs.output))

  def test_event_and_stream_cover_write_back_of_mutated_input(self):
    side, reader = torch.tpu.Stream(), torch.tpu.Stream()
    done = torch.tpu.Event()
    big = self._big()

    def step(x: torch.Tensor, t: torch.Tensor) -> None:
      x.add_(self._chain(t))
      # Dynamo rejects a record on the stream that wrote the input.
      side.wait_stream(torch.accelerator.current_stream())
      done.record(side)

    compiled = self._compile(step)
    x = torch.zeros_like(big)
    compiled(x, big)
    torch.accelerator.synchronize()

    compiled(x, big)
    pending = not done.query()
    reader.wait_event(done)
    with torch.tpu.stream(reader):
      seen = x * 1.0
    done.synchronize()
    self.assertTrue(pending)
    self.assertTrue(sync.is_materialized(x))
    utils.assert_close(seen[0, :8].cpu(), torch.full((8,), 2 / 8192))

    compiled(x, big)
    side.synchronize()
    self.assertTrue(sync.is_materialized(x))

  def test_inputs_that_overlap_in_a_later_call_compile_again(self):
    if utils.get_torch_version() < (2, 17):
      self.skipTest('PyTorch < 2.17 does not guard the overlap of the inputs')
    side = torch.tpu.Stream()

    def step(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
      with torch.tpu.stream(side):
        x.mul_(2.0)
      return x + y

    compiled = self._compile(step)
    out = compiled(torch.ones(4, device='tpu'), torch.ones(4, device='tpu'))
    utils.assert_close(out.cpu(), torch.full((4,), 3.0))
    base = torch.ones(4, device='tpu')
    out = compiled(base[:], base[:])
    utils.assert_close(out.cpu(), torch.full((4,), 4.0))

  def test_cpu_op_after_synchronize_reads_copied_tensor(self):
    side = torch.tpu.Stream()
    done = torch.tpu.Event()
    big = self._big()

    def event_sync(t: torch.Tensor) -> torch.Tensor:
      y = self._chain(t)[0, :8]
      with torch.tpu.stream(side):
        host = y.to('cpu', non_blocking=True)
        done.record()
      done.synchronize()
      return host + 1.0

    def stream_sync(t: torch.Tensor) -> torch.Tensor:
      y = self._chain(t)[0, :8] + 1.0  # Not the values left in host memory.
      with torch.tpu.stream(side):
        host = y.to('cpu', non_blocking=True)
      side.synchronize()
      return host * 1.0

    for step in (event_sync, stream_sync):
      with self.subTest(step=step.__name__):
        torch._dynamo.reset()
        # PyTorch < 2.15 runs this function eagerly.
        compiled = torch.compile(
            step, backend='tpu', fullgraph=utils.get_torch_version() >= (2, 15)
        )
        utils.assert_close(compiled(big), torch.full((8,), 1 / 8192 + 1.0))

  def test_recompile_for_new_layout_keeps_stream_calls(self):
    copy_stream = torch.tpu.Stream()
    copied, done = torch.tpu.Event(), torch.tpu.Event()
    dst, src = self._slow_copy()

    def step(t: torch.Tensor) -> torch.Tensor:
      copied.wait()
      y = t + 1.0
      done.record()
      return y

    debugs = []
    compiled = self._compile(step, debugs)
    host = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    with torch.tpu.LayoutContext(torch.tpu.TpuLayout(minor_to_major=[0, 1])):
      x = host.to('tpu')
    compiled(x)
    # This copy gives `x` the default layout, so the next call compiles again.
    x.copy_(host.to('tpu'))
    compiled(x)
    self.assertLen(debugs, 2)
    torch.accelerator.synchronize()

    with torch.tpu.stream(copy_stream):
      dst.copy_(src, non_blocking=True)
      copied.record()
    out = compiled(x)
    copy_pending = not copied.query()
    done.synchronize()
    self.assertTrue(copy_pending)
    self.assertTrue(copied.query())
    self.assertTrue(sync.is_materialized(out))
    self.assertLen(debugs, 2)

  def test_method_calls_of_pytorch_before_2_12(self):
    # PyTorch < 2.12 traces the methods of streams as method calls.
    side, other = torch.tpu.Stream(), torch.tpu.Stream()
    outside, inside = torch.tpu.Event(), torch.tpu.Event()
    objects = (side, other, outside, inside)
    big = self._big()

    def new_graph() -> (
        tuple[torch.fx.Graph, torch.fx.Node, list[torch.fx.Node]]
    ):
      graph = torch.fx.Graph()
      x = graph.placeholder('x')
      x.meta['example_value'] = big
      nodes = []
      for i, value in enumerate(objects):
        node = graph.call_function(
            graph_bytecode_inputs.get_external_object_by_index, (i,)
        )
        node.meta['example_value'] = value
        nodes.append(node)
      return graph, x, nodes

    def compile_graph(graph: torch.fx.Graph, y: torch.fx.Node):
      y.meta['custom'] = {'stream': 0}
      graph.output((y,))
      return tpu_backend.TpuBackend()(
          torch.fx.GraphModule(torch.nn.Module(), graph), [big]
      )

    graph_bytecode_inputs.store_user_object_weakrefs(*objects)
    graph, x, (side_node, other_node, outside_node, inside_node) = new_graph()
    graph.call_method('wait_event', (side_node, outside_node))
    graph.call_method('wait_stream', (side_node, other_node))
    y = self._chain(torch.fx.Proxy(x)).node
    recorded = graph.call_method('record_event', (side_node, inside_node))
    recorded.meta['example_value'] = inside
    graph.call_method('wait_event', (other_node, recorded))
    compiled = compile_graph(graph, y)
    compiled(big)
    torch.accelerator.synchronize()

    with torch.tpu.stream(other):
      pending = self._chain(big)
      outside.record()
    (out,) = compiled(big)
    was_pending = not outside.query() and not inside.query()
    inside.synchronize()
    self.assertTrue(was_pending)
    self.assertTrue(outside.query())
    self.assertTrue(sync.is_materialized(pending))
    self.assertTrue(sync.is_materialized(out))

    for index in (0, 3):  # `side` and `inside`
      with self.subTest(index=index):
        graph, x, nodes = new_graph()
        y = self._chain(torch.fx.Proxy(x)).node
        graph.call_method('record_event', (nodes[0], nodes[3]))
        graph.call_method('synchronize', (nodes[index],))
        (out,) = compile_graph(graph, y)(big)
        self.assertTrue(sync.is_materialized(out))

    graph, x, nodes = new_graph()
    graph.call_method('record_event', (nodes[0],))
    with self.assertRaises(dynamo_exc.SkipFrame):  # ASSERT_RAISES_OK=type only
      compile_graph(graph, x)


class DeferAndFuseTorchCompileStreamsTest(TorchCompileStreamsTest):
  """The same tests in the eager mode that defers and fuses ops."""

  def setUp(self):
    super().setUp()
    self.enterContext(
        execution_mode.set_eager_mode(execution_mode.EagerMode.DEFER_AND_FUSE)
    )


if __name__ == '__main__':
  absltest.main()
