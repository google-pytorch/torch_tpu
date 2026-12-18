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

"""Stream integration tests: common stream usage patterns as users write them.

The same tests run on CUDA and on TPU; an expectedFailure marks a TPU gap.
Multi-rank patterns live in stream_collectives_test.py.
"""

from collections.abc import Callable
import concurrent.futures
import functools
import gc
import itertools
import threading
import time
from typing import Any

from absl.testing import absltest
import torch
from torch_tpu._internal import execution_mode
from torch_tpu._internal import sync
from torch_tpu._internal.utils import test_utils as utils
from tests import seed_test_utils

_DEVICE = torch.accelerator.current_accelerator()
_IS_TPU = _DEVICE.type == 'tpu'
_BACKEND = getattr(torch, _DEVICE.type)
_COMPILE_KWARGS = {'backend': 'tpu'} if _IS_TPU else {}

# 256 MiB of float32: a copy of this size stays in flight for tens of ms.
_LARGE_SHAPE = (8192, 8192)


def _pinned_like(tensor: torch.Tensor) -> torch.Tensor:
  return torch.empty(
      tensor.shape, dtype=tensor.dtype, device='cpu', pin_memory=True
  )


# 8192x8192 float32 matmuls, 5.5 ms each on v6e and 12.5 ms on v5e: an event
# recorded after the chain stays pending far longer than the tests' host calls.
_BUSY_CHAIN = 80


def _keep_busy(stream: torch.Stream) -> torch.Tensor:
  """Queues a long matmul chain on `stream`; `x @ x == x` so the result is `x`.

  The compile is warmed on the current stream so only device time is pending.
  """
  x = torch.full((8192, 8192), 1 / 8192, device=_DEVICE)
  (x @ x).to('cpu')
  y = x
  with _BACKEND.stream(stream):
    for _ in range(_BUSY_CHAIN):
      y = y @ x
  return y


# 1 GiB of float32: a pinned copy of this size stays in flight for tens of ms,
# far longer than a test's host calls, and keeps the device free to compute.
_GIB_SHAPE = (16384, 16384)


@functools.cache
def _pinned_gib() -> torch.Tensor:
  return torch.ones(_GIB_SHAPE, pin_memory=True)


def _start_slow_copy(
    stream: torch.Stream, copies: int = 1
) -> tuple[torch.Tensor, torch.Event]:
  """Starts `copies` 1 GiB copies on `stream`; returns last batch and event."""
  with _BACKEND.stream(stream):
    batch = _pinned_gib().to(_DEVICE, non_blocking=True)
    for _ in range(copies - 1):
      del batch  # Reuse the stream's cached block without a second alloc.
      batch = _pinned_gib().to(_DEVICE, non_blocking=True)
    return batch, stream.record_event()


# 64 MiB of float32: large next to what the allocator rounds a buffer up to.
_MEDIUM_SHAPE = (4096, 4096)

# Ops queued on a stream that waits: more than a device takes in at once.
_QUEUED_OPS = 256

# Results of 64 MiB queued on a stream that waits: 8 GiB if taken all at once.
_QUEUED_RESULTS = 128

# 256 MiB of float32 in one dimension: stays under the premapped pool and goes
# to the device as one copy command; four back to back widen the timing margin.
_FLAT_ELEMENTS = 64 * 1024 * 1024
_FLAT_COPIES = 4

# Each use takes a new size, so its ops have shapes this process has not seen.
_fresh_dims = itertools.count(701, 31)
_FRESH_OPS = 16


class _ClearCache:
  """Releases cached device blocks so small GPU slices avoid OOM syncs."""

  def tearDown(self):
    super().tearDown()
    gc.collect()
    torch.accelerator.empty_cache()


class StreamIntegrationTest(_ClearCache, seed_test_utils.RepeatableTest):

  def test_non_blocking_h2d_sources_can_be_dropped(self):
    """Pinned and pageable sources are safe to drop; dtype casts on device."""
    n = 1024 * 1024

    def stage(
        make_source: Callable[[], torch.Tensor], **to_kwargs: Any
    ) -> torch.Tensor:
      # The CPU tensor goes out of scope right after the call, as in a loader.
      return make_source().to(_DEVICE, non_blocking=True, **to_kwargs)

    batch = {
        'pinned': stage(
            lambda: torch.arange(n, dtype=torch.float32).pin_memory()
        ),
        'pageable': stage(lambda: torch.arange(n, dtype=torch.float32)),
        'cast': stage(
            lambda: torch.arange(n, dtype=torch.float32) / 3,
            dtype=torch.bfloat16,
        ),
    }
    loss = sum(v.float().sum() for v in batch.values())

    expected = torch.arange(n, dtype=torch.float32)
    utils.assert_close(batch['pinned'].cpu(), expected)
    utils.assert_close(batch['pageable'].cpu(), expected)
    utils.assert_close(batch['cast'].cpu(), (expected / 3).to(torch.bfloat16))
    utils.assert_close(
        loss.cpu(),
        expected.sum() * 2 + (expected / 3).to(torch.bfloat16).float().sum(),
    )

  def test_side_stream_prefetch_with_record_stream(self):
    """record_stream() marks a cross-stream read of the prefetched batch."""
    copy_stream = _BACKEND.Stream()
    pinned_batch = torch.arange(1024 * 1024, dtype=torch.float32).pin_memory()

    with _BACKEND.stream(copy_stream):
      buf = pinned_batch.to(_DEVICE, non_blocking=True)
    torch.accelerator.current_stream().wait_stream(copy_stream)
    buf.record_stream(torch.accelerator.current_stream())
    out = buf * 2 + 1
    del buf

    utils.assert_close(out.cpu(), pinned_batch * 2 + 1)

  def test_side_stream_prefetch(self):
    """The prefetch on the copy stream is consumed after a wait_stream()."""
    copy_stream = _BACKEND.Stream()
    pinned_batch = torch.arange(1024 * 1024, dtype=torch.float32).pin_memory()

    with _BACKEND.stream(copy_stream):
      buf = pinned_batch.to(_DEVICE, non_blocking=True)
    torch.accelerator.current_stream().wait_stream(copy_stream)
    out = buf * 2 + 1
    del buf

    utils.assert_close(out.cpu(), pinned_batch * 2 + 1)

  def test_side_stream_offload_with_record_stream(self):
    """record_stream() guards the offloaded activation until the copy ends."""
    offload_stream = _BACKEND.Stream()
    act = torch.full(_LARGE_SHAPE, 1.5, device=_DEVICE) * 2
    pinned_cpu = _pinned_like(act)

    offload_stream.wait_stream(torch.accelerator.current_stream())
    act.record_stream(offload_stream)
    with _BACKEND.stream(offload_stream):
      pinned_cpu.copy_(act, non_blocking=True)
      done = offload_stream.record_event()
    act.untyped_storage().resize_(0)

    done.synchronize()
    utils.assert_close(pinned_cpu, torch.full(_LARGE_SHAPE, 3.0))

  def test_side_stream_offload_and_resize(self):
    """resize_(0) under an in-flight copy keeps the source alive."""
    offload_stream = _BACKEND.Stream()
    act = torch.full(_LARGE_SHAPE, 1.5, device=_DEVICE) * 2
    pinned_cpu = _pinned_like(act)

    offload_stream.wait_stream(torch.accelerator.current_stream())
    with _BACKEND.stream(offload_stream):
      pinned_cpu.copy_(act, non_blocking=True)
      done = offload_stream.record_event()
    act.untyped_storage().resize_(0)

    done.synchronize()
    self.assertEqual(act.untyped_storage().size(), 0)
    utils.assert_close(pinned_cpu, torch.full(_LARGE_SHAPE, 3.0))


  def test_wait_event_holds_the_called_stream(self):
    """wait_event() holds the stream it is called on, not the current one."""
    a, b = _BACKEND.Stream(), _BACKEND.Stream()
    y = _keep_busy(a)
    ev = a.record_event()

    # The default stream is current here: only `b` may be held behind `ev`.
    b.wait_event(ev)
    ev_b = b.record_event()
    ev_default = _BACKEND.default_stream().record_event()
    b_held = not ev_b.query()
    # Synchronizing the default stream doesn't sync `a`, so `ev` (on `a`) will
    # still be pending.
    ev_default.synchronize()
    self.assertFalse(ev.query())
    ev.synchronize()
    ev_b.synchronize()

    self.assertTrue(b_held, 'b.wait_event(ev) must hold later work on b')
    utils.assert_close(y[0, :2].to('cpu'), torch.full((2,), 1 / 8192))

  def test_non_blocking_d2h_into_pageable_memory_is_synchronous(self):
    """A non_blocking copy into pageable memory completes before returning."""
    src = torch.full((128, 1024, 1024), 3.0, device=_DEVICE)
    pageable = torch.zeros(src.shape)

    pageable.copy_(src, non_blocking=True)
    try:
      # The last element lands last; CUDA has it in place when copy_() returns.
      self.assertEqual(pageable[-1, -1, -1].item(), 3.0)
    finally:
      # An in-flight copy must land before `pageable` is freed.
      torch.accelerator.synchronize()
    utils.assert_close(pageable, torch.full(src.shape, 3.0))

  def test_event_polling_and_timing(self):
    """query() makes progress visible without a synchronize()."""
    x = torch.full((2048, 2048), 1 / 2048, device=_DEVICE)
    t0 = _BACKEND.Event(enable_timing=True)
    t1 = _BACKEND.Event(enable_timing=True)
    host_start = time.perf_counter()

    t0.record()
    out = x
    for _ in range(10):
      out = out @ x
    t1.record()
    polls = 0
    while not t1.query():
      polls += 1  # host bookkeeping
    elapsed_ms = t0.elapsed_time(t1)
    host_elapsed_ms = (time.perf_counter() - host_start) * 1000

    self.assertTrue(t1.query())
    self.assertBetween(elapsed_ms, 0.0, host_elapsed_ms)
    if _IS_TPU:
      self.assertTrue(sync.is_materialized(out))
    utils.assert_close(out.cpu(), torch.full((2048, 2048), 1 / 2048))

  def test_stream_query_reports_pending_work(self):
    """Stream.query() is False while work is pending and True afterwards."""
    s = _BACKEND.Stream()
    y = _keep_busy(s)
    busy = s.query()
    s.synchronize()

    self.assertFalse(busy, 'query() must report pending work on the stream')
    self.assertTrue(s.query())
    utils.assert_close(y[0, :2].to('cpu'), torch.full((2,), 1 / 8192))

  def test_elapsed_time_requires_enable_timing(self):
    """elapsed_time() enforces enable_timing=True, as on CUDA."""
    timed = _BACKEND.Event(enable_timing=True)
    untimed = _BACKEND.Event()
    timed.record()
    untimed.record()
    untimed.synchronize()

    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=tests the timing contract
        ValueError, 'enable_timing=True'
    ):
      timed.elapsed_time(untimed)

  def test_compiled_step_on_side_stream(self):
    """A compiled step launched on a side stream behind a prefetch wait."""
    copy_stream, side = _BACKEND.Stream(), _BACKEND.Stream()
    pinned_batch = torch.arange(1024 * 1024, dtype=torch.float32).pin_memory()
    step = torch.compile(lambda x: x * 2 + 1, fullgraph=True, **_COMPILE_KWARGS)

    with _BACKEND.stream(copy_stream):
      buf = pinned_batch.to(_DEVICE, non_blocking=True)
    side.wait_stream(copy_stream)
    with _BACKEND.stream(side):
      out = step(buf)
    torch.accelerator.current_stream().wait_stream(side)

    utils.assert_close(out.cpu(), pinned_batch * 2 + 1)

  @absltest.expectedFailureIf(
      _IS_TPU, 'Dynamo cannot trace a torch.tpu.stream() switch'
  )
  def test_stream_switch_inside_torch_compile(self):
    """A stream switch and waits inside a compiled function keep working."""
    side = _BACKEND.Stream()

    def step(x: torch.Tensor) -> torch.Tensor:
      side.wait_stream(torch.accelerator.current_stream())
      with _BACKEND.stream(side):
        y = x + 1
      torch.accelerator.current_stream().wait_stream(side)
      return y * 2

    x = torch.arange(1024, dtype=torch.float32, device=_DEVICE)
    eager = step(x)
    compiled = torch.compile(step, fullgraph=True, **_COMPILE_KWARGS)(x)

    utils.assert_close(compiled.cpu(), eager.cpu())
    utils.assert_close(compiled.cpu(), (x.cpu() + 1) * 2)

  def test_worker_thread_offload_on_shared_stream(self):
    """A worker thread waits for the producer's event, then offloads."""

    def dcp_worker(
        shard: torch.Tensor, ready_ev: torch.Event, shared_stream: torch.Stream
    ) -> torch.Tensor:
      shared_stream.wait_event(ready_ev)  # recorded on the producing stream
      with _BACKEND.stream(shared_stream):
        cpu_copy = torch.empty_like(shard, device='cpu', pin_memory=True)
        cpu_copy.copy_(shard, non_blocking=True)
      shared_stream.synchronize()
      return cpu_copy

    x = torch.full((2048, 2048), 1 / 2048, device=_DEVICE)
    shard = x @ x
    ready_ev = torch.accelerator.current_stream().record_event()
    shared_stream = _BACKEND.Stream()

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
      cpu_copy = executor.submit(
          dcp_worker, shard, ready_ev, shared_stream
      ).result()

    self.assertTrue(cpu_copy.is_pinned())
    utils.assert_close(cpu_copy, torch.full((2048, 2048), 1 / 2048))

  def test_autograd_on_side_stream(self):
    """Backward of an op issued on a side stream produces the right grads."""
    side = _BACKEND.Stream()
    # Small integers: exact in bfloat16 passes, so the matmul matches the CPU.
    x_cpu = (torch.arange(64 * 64, dtype=torch.float32) % 5 - 2).reshape(64, 64)
    w_cpu = (torch.arange(64 * 64, dtype=torch.float32) % 7 - 3).reshape(64, 64)
    x = x_cpu.to(_DEVICE).requires_grad_()
    w = w_cpu.to(_DEVICE)

    with _BACKEND.stream(side):
      loss = (x @ w).relu().sum()
    loss.backward()

    x_ref = x_cpu.clone().requires_grad_()
    (x_ref @ w_cpu).relu().sum().backward()
    utils.assert_close(loss.cpu(), (x_cpu @ w_cpu).relu().sum())
    utils.assert_close(x.grad.cpu(), x_ref.grad)

  def test_independent_streams_on_one_device(self):
    """Two models on two streams give the single-stream results."""
    ctx = torch.arange(256 * 256, dtype=torch.float32, device=_DEVICE)
    ctx = ctx.reshape(256, 256) / 65536
    w_draft = (torch.arange(256 * 256, device=_DEVICE) % 5 - 2).float()
    w_main = (torch.arange(256 * 256, device=_DEVICE) % 3 - 1).float()

    def draft_model(c: torch.Tensor) -> torch.Tensor:
      return torch.tanh(c @ w_draft.reshape(256, 256))

    def target_model(c: torch.Tensor) -> torch.Tensor:
      return torch.tanh(c @ w_main.reshape(256, 256)) * 2

    def verify(d: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
      return d.argmax(dim=-1) == m.argmax(dim=-1)

    s_draft, s_main = _BACKEND.Stream(), _BACKEND.Stream()
    with _BACKEND.stream(s_draft):
      draft_logits = draft_model(ctx)
    with _BACKEND.stream(s_main):
      main_logits = target_model(ctx)
    torch.accelerator.current_stream().wait_stream(s_draft)
    torch.accelerator.current_stream().wait_stream(s_main)
    accepted = verify(draft_logits, main_logits)

    # The same models on the default stream alone.
    single_draft, single_main = draft_model(ctx), target_model(ctx)
    utils.assert_close(draft_logits.cpu(), single_draft.cpu())
    utils.assert_close(main_logits.cpu(), single_main.cpu())
    utils.assert_close(accepted.cpu(), verify(single_draft, single_main).cpu())

  @absltest.skipUnless(_IS_TPU, 'encodes the TPU per-stream error contract')
  def test_first_sync_reports_and_clears_failure(self):
    """The first synchronize() reports the failure, the second is clean."""
    a = _BACKEND.Stream()
    with _BACKEND.stream(a):
      # Fails to compile (compile-time OOM: 4 PiB of HBM).
      x = torch.ones((1024, 1024, 1024, 1024, 1024), device=_DEVICE)

    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=tests error reporting
        RuntimeError, 'out of memory'
    ):
      a.synchronize()
    a.synchronize()

    # Using the failed tensor raises again.
    y = (x + 1)[0, 0, 0, 0, 0]
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=tests error reporting
        RuntimeError, 'out of memory'
    ):
      y.item()

  @absltest.skipUnless(_IS_TPU, 'encodes the TPU per-stream error contract')
  def test_waiting_stream_is_unaffected_by_failure(self):
    """A stream that waited on the failed stream runs and reports no error."""
    a, b = _BACKEND.Stream(), _BACKEND.Stream()
    # Deferred, so the event is recorded before the failure is known.
    with execution_mode.set_eager_mode(execution_mode.EagerMode.DEFER_AND_FUSE):
      with _BACKEND.stream(a):
        # Fails to compile (compile-time OOM: 4 PiB of HBM).
        x = torch.ones((1024, 1024, 1024, 1024, 1024), device=_DEVICE)
        failing = a.record_event()
    failing.wait(b)
    with _BACKEND.stream(b):
      y = torch.ones(8, device=_DEVICE) + 1

    b.synchronize()
    utils.assert_close(y.cpu(), torch.full((8,), 2.0))
    # The event recorded over the failing work is what reports the failure.
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=tests error reporting
        RuntimeError, 'out of memory'
    ):
      failing.synchronize()
    del x

  # Non-blocking contract: these calls return while the stream's work is still
  # running, which `ev.query()` on an event closing a long chain makes visible.

  def test_stream_switch_and_record_return_before_work_completes(self):
    """Leaving a stream context and record_event() do not wait for the work."""
    a = _BACKEND.Stream()
    with _BACKEND.stream(a):
      y = _keep_busy(a)
      ev = a.record_event()

    self.assertFalse(ev.query())
    ev.synchronize()
    self.assertTrue(ev.query())
    utils.assert_close(y[0, :2].to('cpu'), torch.full((2,), 1 / 8192))

  def test_wait_event_and_wait_stream_return_before_work_completes(self):
    """wait_event() and wait_stream() queue the dependency without blocking."""
    a, b, c = _BACKEND.Stream(), _BACKEND.Stream(), _BACKEND.Stream()
    y = _keep_busy(a)
    ev = a.record_event()

    b.wait_event(ev)
    self.assertFalse(ev.query())
    c.wait_stream(a)
    self.assertFalse(ev.query())

    ev.synchronize()
    b.synchronize()
    c.synchronize()
    utils.assert_close(y[0, :2].to('cpu'), torch.full((2,), 1 / 8192))

  def test_synchronize_blocks_until_work_completes(self):
    """Stream and event synchronize() return only once the work is done."""
    a = _BACKEND.Stream()
    y1 = _keep_busy(a)
    ev1 = a.record_event()
    self.assertFalse(ev1.query())
    a.synchronize()
    self.assertTrue(ev1.query())

    y2 = _keep_busy(a)
    ev2 = a.record_event()
    self.assertFalse(ev2.query())
    ev2.synchronize()
    self.assertTrue(ev2.query())
    utils.assert_close(y1[0, :2].to('cpu'), torch.full((2,), 1 / 8192))
    utils.assert_close(y2[0, :2].to('cpu'), torch.full((2,), 1 / 8192))

  def test_worker_thread_stream_switch_returns_before_main_work_completes(self):
    """A worker thread's stream switch does not wait for the main stream."""
    shared = _BACKEND.Stream()
    with _BACKEND.stream(shared):
      # Allocated up front: a first cudaMalloc on a busy device waits for it.
      z = torch.zeros(8, device=_DEVICE)
    y = _keep_busy(_BACKEND.default_stream())
    ev = _BACKEND.default_stream().record_event()

    def worker() -> bool:
      with _BACKEND.stream(shared):
        z.fill_(2.0)
      done_at_exit = ev.query()
      utils.assert_close(z.cpu(), torch.full((8,), 2.0))
      return done_at_exit

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
      done_at_exit = executor.submit(worker).result()

    self.assertFalse(done_at_exit)
    ev.synchronize()
    utils.assert_close(y[0, :2].to('cpu'), torch.full((2,), 1 / 8192))

  # A stream that waits does not hold the device: work on a ready stream runs
  # past it. `copied.query()` shows that the awaited copy is still in flight.

  def test_ready_stream_runs_past_a_stream_waiting_on_a_slow_copy(self):
    """Work on a ready stream finishes while another stream awaits a copy."""
    copy_stream, waiting, ready = (_BACKEND.Stream() for _ in range(3))
    x = torch.full((1024, 1024), 1 / 1024, device=_DEVICE)
    torch.accelerator.synchronize()  # Completes `x` before side-stream warmup.
    for stream in (waiting, ready):
      with _BACKEND.stream(stream):
        (x @ x).to('cpu')  # Warms kernel and each stream's allocator.

    batch, copied = _start_slow_copy(copy_stream)
    waiting.wait_event(copied)
    with _BACKEND.stream(waiting):
      held = x @ x
      held_done = waiting.record_event()
    with _BACKEND.stream(ready):
      free = x @ x
      free_done = ready.record_event()

    free_done.synchronize()
    copy_pending = not copied.query()
    waiting_held = not held_done.query()
    held_done.synchronize()

    self.assertTrue(copy_pending, 'the ready stream finished after the copy')
    self.assertTrue(waiting_held, 'wait_event() did not hold its stream')
    self.assertTrue(copied.query())
    utils.assert_close(free.cpu(), torch.full((1024, 1024), 1 / 1024))
    utils.assert_close(held.cpu(), torch.full((1024, 1024), 1 / 1024))
    utils.assert_close(batch[0, :2].to('cpu'), torch.ones(2))

  def _assert_ready_runs_past_consumer(
      self, *, copies: int, num_ops: int
  ) -> None:
    """Asserts a ready stream finishes while another consumes a slow copy."""
    copy_stream, consumer, ready = (_BACKEND.Stream() for _ in range(3))
    x = torch.full((1024, 1024), 1 / 1024, device=_DEVICE)
    torch.accelerator.synchronize()  # Completes `x` before side-stream warmup.
    with _BACKEND.stream(ready):
      (x @ x).to('cpu')  # Warms kernel and `ready`'s allocator.
    with _BACKEND.stream(copy_stream):
      warm = _pinned_gib().to(_DEVICE)
    consumer.wait_stream(copy_stream)
    with _BACKEND.stream(consumer):
      ((warm[0, :1024] + 1) + 1).to('cpu')
    del warm

    batch, copied = _start_slow_copy(copy_stream, copies=copies)
    consumer.wait_event(copied)
    with _BACKEND.stream(consumer):
      consumed = batch[0, :1024]
      for _ in range(num_ops):
        consumed = consumed + 1
      consumed_done = consumer.record_event()
    with _BACKEND.stream(ready):
      free = x @ x
      free_done = ready.record_event()

    free_done.synchronize()
    copy_pending = not copied.query()
    consumer_held = not consumed_done.query()
    consumed_done.synchronize()

    self.assertTrue(copy_pending, 'the ready stream finished after the copy')
    self.assertTrue(consumer_held, 'the consumer ran before its input arrived')
    self.assertTrue(copied.query())
    utils.assert_close(free.cpu(), torch.full((1024, 1024), 1 / 1024))
    utils.assert_close(consumed.cpu(), torch.full((1024,), 1.0 + num_ops))

  def test_ready_stream_runs_past_the_consumer_of_a_slow_copy(self):
    """Work on a ready stream finishes while another stream consumes a copy."""
    self._assert_ready_runs_past_consumer(copies=1, num_ops=1)

  def test_ready_stream_runs_past_a_long_queue_behind_a_slow_copy(self):
    """A ready stream is not held by many ops queued behind a pending copy."""
    self._assert_ready_runs_past_consumer(copies=4, num_ops=_QUEUED_OPS)

  @absltest.skipUnless(_IS_TPU, 'CUDA needs a wait for a read across streams')
  @absltest.expectedFailureIf(
      _IS_TPU,
      'a read of a copy in flight holds every stream; passes once a launch'
      ' that waits lets ready launches go first',
  )
  def test_ready_stream_runs_past_a_reader_of_a_slow_copy_without_a_wait(self):
    """A ready stream is not held by an op that reads a copy still in flight."""
    copy_stream, reader, ready = (_BACKEND.Stream() for _ in range(3))
    x = torch.full((1024, 1024), 1 / 1024, device=_DEVICE)
    torch.accelerator.synchronize()  # Completes `x` before side-stream warmup.
    with _BACKEND.stream(ready):
      (x @ x).to('cpu')  # Warms kernel and `ready`'s allocator.
    (_pinned_gib().to(_DEVICE)[0, :1024] + 1).to('cpu')

    batch, copied = _start_slow_copy(copy_stream)
    with _BACKEND.stream(reader):
      read = batch[0, :1024] + 1
    with _BACKEND.stream(ready):
      free = x @ x
      free_done = ready.record_event()

    free_done.synchronize()
    copy_pending = not copied.query()
    copied.synchronize()

    utils.assert_close(free.cpu(), torch.full((1024, 1024), 1 / 1024))
    utils.assert_close(read.cpu(), torch.full((1024,), 2.0))
    self.assertTrue(copy_pending, 'the ready stream finished after the copy')

  @absltest.expectedFailureIf(
      _IS_TPU,
      'a launch waits for a one-command host copy; passes once ready launches'
      ' run while a flat host copy is in flight',
  )
  def test_ready_stream_runs_past_a_copy_from_flat_pinned_memory(self):
    """Work on a ready stream finishes while a flat pinned copy is in flight."""
    copy_stream, ready = _BACKEND.Stream(), _BACKEND.Stream()
    x = torch.full((1024, 1024), 1 / 1024, device=_DEVICE)
    torch.accelerator.synchronize()  # Completes `x` before side-stream warmup.
    with _BACKEND.stream(ready):
      (x @ x).to('cpu')  # Warms kernel and `ready`'s allocator.
    flat = torch.ones(_FLAT_ELEMENTS, pin_memory=True)
    with _BACKEND.stream(copy_stream):
      flat.to(_DEVICE, non_blocking=True)  # Warms the copy path.
    torch.accelerator.synchronize()

    with _BACKEND.stream(copy_stream):
      batch = flat.to(_DEVICE, non_blocking=True)
      for _ in range(_FLAT_COPIES - 1):
        del batch  # Reuse the stream's cached block without a second alloc.
        batch = flat.to(_DEVICE, non_blocking=True)
      copied = copy_stream.record_event()
    with _BACKEND.stream(ready):
      free = x @ x
      free_done = ready.record_event()
    free_done.synchronize()
    copy_pending = not copied.query()
    copied.synchronize()

    utils.assert_close(free.cpu(), torch.full((1024, 1024), 1 / 1024))
    utils.assert_close(batch[:2].to('cpu'), torch.ones(2))
    self.assertTrue(copy_pending, 'the ready stream finished after the copy')

  @absltest.skipUnless(_IS_TPU, 'eager CUDA has nothing to compile')
  @absltest.expectedFailureIf(
      _IS_TPU,
      'a compile on one stream holds every stream; passes once compiling on'
      ' one stream does not block other streams',
  )
  def test_ready_stream_runs_past_a_stream_that_compiles(self):
    """Work on a ready stream finishes while another stream's ops compile."""
    compiling, ready = _BACKEND.Stream(), _BACKEND.Stream()
    x = torch.full((1024, 1024), 1 / 1024, device=_DEVICE)
    torch.accelerator.synchronize()  # Completes `x` before side-stream warmup.
    with _BACKEND.stream(ready):
      (x @ x).to('cpu')  # Warms kernel and `ready`'s allocator.
    dim = next(_fresh_dims)
    fresh = torch.ones((dim, dim), device=_DEVICE)
    torch.accelerator.synchronize()

    with _BACKEND.stream(compiling):
      y = fresh
      for i in range(_FRESH_OPS):
        y = y[: dim - i - 1] * 2  # A new shape, so a new program, per op.
      compiled = compiling.record_event()
    with _BACKEND.stream(ready):
      free = x @ x
      free_done = ready.record_event()
    free_done.synchronize()
    still_compiling = not compiled.query()
    compiled.synchronize()

    utils.assert_close(free.cpu(), torch.full((1024, 1024), 1 / 1024))
    utils.assert_close(y[0, :2].to('cpu'), torch.full((2,), 2.0**_FRESH_OPS))
    self.assertTrue(still_compiling, 'the ready stream waited for the compiles')

  # Work that depends on a held stream stays behind it: through a wait, or on
  # TPU through the data alone.

  def test_stream_waiting_on_a_held_stream_runs_after_it(self):
    """A stream that waits on a stream held behind a copy runs after it."""
    copy_stream, consumer, dependent = (_BACKEND.Stream() for _ in range(3))
    # Warms kernels and each stream's allocator, so only device time is pending.
    with _BACKEND.stream(copy_stream):
      warm = _pinned_gib().to(_DEVICE)
    consumer.wait_stream(copy_stream)
    with _BACKEND.stream(consumer):
      warm_consumed = warm[0, :1024] + 1
    dependent.wait_stream(consumer)
    with _BACKEND.stream(dependent):
      (warm_consumed * 2).to('cpu')
    del warm, warm_consumed

    batch, copied = _start_slow_copy(copy_stream)
    consumer.wait_event(copied)
    with _BACKEND.stream(consumer):
      consumed = batch[0, :1024] + 1
      consumed_done = consumer.record_event()
    dependent.wait_event(consumed_done)
    with _BACKEND.stream(dependent):
      doubled = consumed * 2
      doubled_done = dependent.record_event()

    copy_pending = not copied.query()
    dependent_held = not doubled_done.query()
    doubled_done.synchronize()

    self.assertTrue(copy_pending, 'the copy ended before the streams were read')
    self.assertTrue(dependent_held, 'the dependent stream ran before its input')
    self.assertTrue(consumed_done.query())
    utils.assert_close(doubled.cpu(), torch.full((1024,), 4.0))

  @absltest.skipUnless(_IS_TPU, 'CUDA needs a wait for a read across streams')
  def test_reader_of_a_held_stream_runs_after_it_without_a_wait(self):
    """An op that reads the pending result of a held stream runs after it."""
    copy_stream, consumer, reader = (_BACKEND.Stream() for _ in range(3))
    # Warms the kernels with a different value, so only device time is pending.
    warm = torch.full(_GIB_SHAPE, 2.0, device=_DEVICE)
    torch.accelerator.synchronize()
    with _BACKEND.stream(consumer):
      warm_consumed = warm[-1, -1024:] + 1
    with _BACKEND.stream(reader):
      (warm_consumed * 2).to('cpu')
    del warm, warm_consumed

    batch, copied = _start_slow_copy(copy_stream)
    with _BACKEND.stream(consumer):
      consumed = batch[-1, -1024:] + 1
    with _BACKEND.stream(reader):
      doubled = consumed * 2
      reader_done = reader.record_event()

    copy_pending = not copied.query()
    reader_pending = not reader_done.query()
    result = doubled.cpu()
    copy_done = copied.query()

    self.assertTrue(copy_pending, 'the copy ended before the streams were read')
    self.assertTrue(reader_pending, 'the reader ran before the copy ended')
    self.assertTrue(copy_done, 'the reader finished before the copy')
    utils.assert_close(result, torch.full((1024,), 4.0))

  def test_stream_query_reports_a_pending_wait(self):
    """A stream that only waits on a pending event is busy until it fires."""
    copy_stream, waiting = _BACKEND.Stream(), _BACKEND.Stream()
    batch, copied = _start_slow_copy(copy_stream)

    waiting.wait_event(copied)
    busy = not waiting.query()
    copy_pending = not copied.query()
    waiting.synchronize()
    # query() may trail synchronize() while the host retires the wait.
    seconds_waited = 0.0
    while not waiting.query() and seconds_waited < 30.0:
      time.sleep(0.1)
      seconds_waited += 0.1

    self.assertTrue(copy_pending, 'the copy ended before the stream was read')
    self.assertTrue(busy, 'query() must report the pending wait')
    self.assertLess(seconds_waited, 30.0, 'the stream stayed busy')
    self.assertTrue(copied.query())
    utils.assert_close(batch[0, :2].to('cpu'), torch.ones(2))

  def test_waiting_on_an_unrecorded_event_is_a_no_op(self):
    """An event that was never recorded reads as complete and holds nothing."""
    stream = _BACKEND.Stream()
    unrecorded = _BACKEND.Event()

    self.assertTrue(unrecorded.query())
    stream.wait_event(unrecorded)
    with _BACKEND.stream(stream):
      y = torch.ones(8, device=_DEVICE) + 1
      done = stream.record_event()
    unrecorded.synchronize()
    done.synchronize()

    self.assertTrue(done.query())
    self.assertTrue(unrecorded.query())
    utils.assert_close(y.cpu(), torch.full((8,), 2.0))

  def test_rerecorded_event_tracks_its_latest_record(self):
    """record() on a recorded event replaces the work the event stands for."""
    copy_stream, idle = _BACKEND.Stream(), _BACKEND.Stream()
    ev = _BACKEND.Event()
    ev.record(idle)
    ev.synchronize()
    self.assertTrue(ev.query())

    batch, copied = _start_slow_copy(copy_stream)
    ev.record(copy_stream)
    follows_the_copy = not ev.query()
    ev.record(idle)
    ev.synchronize()
    copy_pending = not copied.query()
    copied.synchronize()

    self.assertTrue(follows_the_copy, 'the event kept its first record')
    self.assertTrue(copy_pending, 'the event still waited for an old record')
    utils.assert_close(batch[0, :2].to('cpu'), torch.ones(2))

  def test_wait_chain_across_many_streams(self):
    """40 chained streams, more than the 32 streams that CUDA pools, add up."""
    streams = [_BACKEND.Stream() for _ in range(40)]
    total = torch.zeros(1024, device=_DEVICE)

    previous = torch.accelerator.current_stream()
    for stream in streams:
      stream.wait_stream(previous)
      total.record_stream(stream)
      with _BACKEND.stream(stream):
        total = total + 1
      previous = stream
    torch.accelerator.current_stream().wait_stream(previous)

    utils.assert_close(total.cpu(), torch.full((1024,), 40.0))

  def test_one_op_consumes_many_non_blocking_copies(self):
    """One op reads forty copies that are still in flight when it is issued."""
    copy_stream = _BACKEND.Stream()
    pinned = [
        torch.full((2048, 4096), float(i)).pin_memory() for i in range(40)
    ]
    # Warms the kernels and the allocator of each stream, so that only device
    # time is pending below.
    with _BACKEND.stream(copy_stream):
      warm = [p.to(_DEVICE) for p in pinned]
    torch.stack(warm).sum(dim=0).to('cpu')
    del warm

    with _BACKEND.stream(copy_stream):
      parts = [p.to(_DEVICE, non_blocking=True) for p in pinned]
      copied = copy_stream.record_event()
    torch.accelerator.current_stream().wait_stream(copy_stream)
    total = torch.stack(parts).sum(dim=0)
    copies_pending = not copied.query()

    utils.assert_close(total.cpu(), torch.full((2048, 4096), 780.0))
    self.assertTrue(copies_pending, 'the copies ended before their consumer')

  def test_thousands_of_events_are_alive_at_once(self):
    """4096 recorded events stay usable while all of them are alive."""
    producer, consumer = _BACKEND.Stream(), _BACKEND.Stream()
    total = torch.zeros(8, device=_DEVICE)
    events: list[torch.Event] = []

    producer.wait_stream(torch.accelerator.current_stream())
    with _BACKEND.stream(producer):
      for _ in range(4096):
        total = total + 1
        events.append(producer.record_event())
    for ev in events[63::64]:
      consumer.wait_event(ev)
    with _BACKEND.stream(consumer):
      out = total * 2
      done = consumer.record_event()
    done.synchronize()

    self.assertTrue(all(ev.query() for ev in events))
    utils.assert_close(out.cpu(), torch.full((8,), 8192.0))

  def test_offload_copy_is_not_held_by_later_producer_work(self):
    """An offload copy waits for its producer's work, not for work after it."""
    offload = _BACKEND.Stream()
    x = torch.full(_LARGE_SHAPE, 1 / 8192, device=_DEVICE)
    (x @ x).to('cpu')  # Warms the kernel, so only device time is pending.
    pinned_cpu = _pinned_like(x)

    act = x
    for _ in range(_BUSY_CHAIN // 4):
      act = act @ x
    offload.wait_stream(torch.accelerator.current_stream())
    with _BACKEND.stream(offload):
      pinned_cpu.copy_(act, non_blocking=True)
      copied = offload.record_event()
    later = act
    for _ in range(_BUSY_CHAIN):
      later = later @ x
    later_done = torch.accelerator.current_stream().record_event()

    copied.synchronize()
    self.assertFalse(later_done.query(), 'the copy waited for later work')
    later_done.synchronize()
    utils.assert_close(pinned_cpu, torch.full(_LARGE_SHAPE, 1 / 8192))
    utils.assert_close(later[0, :2].to('cpu'), torch.full((2,), 1 / 8192))

  @absltest.expectedFailureIf(
      _IS_TPU,
      'an event wait has no effect inside a compiled function; passes once'
      ' compiled graphs wait on recorded events',
  )
  def test_event_wait_inside_torch_compile(self):
    """An event wait in a compiled function holds the work that follows it."""
    copy_stream = _BACKEND.Stream()
    gate = _BACKEND.Event()
    x = torch.arange(1024, dtype=torch.float32, device=_DEVICE)

    def step(x: torch.Tensor) -> torch.Tensor:
      gate.wait()  # The current stream waits for the gate.
      return x * 2 + 1

    compiled = torch.compile(step, fullgraph=True, **_COMPILE_KWARGS)
    # Compiles; the gate is not recorded yet, so it holds nothing.
    compiled(x).to('cpu')
    batch, _ = _start_slow_copy(copy_stream, copies=3)
    gate.record(copy_stream)
    y = compiled(x)
    done = torch.accelerator.current_stream().record_event()
    gate_pending = not gate.query()
    done.synchronize()
    waited = gate.query()

    self.assertTrue(gate_pending, 'the copy ended before the compiled call')
    utils.assert_close(y.cpu(), x.cpu() * 2 + 1)
    utils.assert_close(batch[0, :2].to('cpu'), torch.ones(2))
    self.assertTrue(waited, 'the compiled work did not wait for the gate')

  @absltest.expectedFailureIf(
      _IS_TPU,
      'the TPU compile backend cannot trace wait_stream(); passes once'
      ' wait_stream() traces and holds compiled work',
  )
  def test_wait_stream_inside_torch_compile(self):
    """wait_stream() in a compiled function holds the work that follows it."""
    copy_stream = _BACKEND.Stream()
    x = torch.arange(1024, dtype=torch.float32, device=_DEVICE)

    def step(x: torch.Tensor) -> torch.Tensor:
      torch.accelerator.current_stream().wait_stream(copy_stream)
      return x * 2 + 1

    compiled = torch.compile(step, fullgraph=True, **_COMPILE_KWARGS)
    # Compiles; the copy stream is idle, so it holds nothing.
    compiled(x).to('cpu')
    batch, copied = _start_slow_copy(copy_stream)
    y = compiled(x)
    done = torch.accelerator.current_stream().record_event()
    copy_pending = not copied.query()
    done.synchronize()
    waited = copied.query()

    self.assertTrue(copy_pending, 'the copy ended before the compiled call')
    utils.assert_close(y.cpu(), x.cpu() * 2 + 1)
    utils.assert_close(batch[0, :2].to('cpu'), torch.ones(2))
    self.assertTrue(waited, 'the compiled work did not wait for the copy')

  @absltest.expectedFailureIf(
      _IS_TPU,
      'Dynamo cannot trace a torch.tpu.stream() switch or its event calls;'
      ' passes once compiled graphs trace stream switches and event waits',
  )
  def test_event_recorded_and_awaited_inside_torch_compile(self):
    """A compiled function can wait for an event that it records itself."""
    first, second = _BACKEND.Stream(), _BACKEND.Stream()
    x = torch.arange(1024, dtype=torch.float32, device=_DEVICE)
    torch.accelerator.synchronize()

    def step(x: torch.Tensor) -> torch.Tensor:
      with _BACKEND.stream(first):
        y = x + 1
        produced = first.record_event()
      second.wait_event(produced)
      with _BACKEND.stream(second):
        z = y * 2
      torch.accelerator.current_stream().wait_stream(second)
      return z

    eager = step(x)
    compiled = torch.compile(step, fullgraph=True, **_COMPILE_KWARGS)(x)

    utils.assert_close(compiled.cpu(), eager.cpu())
    utils.assert_close(compiled.cpu(), (x.cpu() + 1) * 2)

  def test_compiled_call_returns_before_its_work_completes(self):
    """A compiled call on a side stream is asynchronous, like eager ops."""
    side, consumer = _BACKEND.Stream(), _BACKEND.Stream()
    x = torch.full(_LARGE_SHAPE, 1 / 8192, device=_DEVICE)

    @torch.compile(fullgraph=True, **_COMPILE_KWARGS)
    def chain(x: torch.Tensor) -> torch.Tensor:
      y = x
      for _ in range(_BUSY_CHAIN):
        y = y @ x
      return y

    # Compiles both kernels and warms each stream's allocator up front.
    torch.accelerator.synchronize()
    with _BACKEND.stream(side):
      warm = chain(x)
    consumer.wait_stream(side)
    with _BACKEND.stream(consumer):
      (warm[0, :2] * 2).to('cpu')
    del warm
    with _BACKEND.stream(side):
      y = chain(x)
      ev = side.record_event()
    consumer.wait_event(ev)
    with _BACKEND.stream(consumer):
      head = y[0, :2] * 2
      consumed = consumer.record_event()

    self.assertFalse(ev.query(), 'the compiled call waited for its work')
    self.assertFalse(consumed.query())
    consumed.synchronize()
    self.assertTrue(ev.query())
    utils.assert_close(head.to('cpu'), torch.full((2,), 2 / 8192))

  @absltest.skipUnless(_IS_TPU, 'CUDA needs a wait for a read across streams')
  def test_threads_chain_ops_across_streams_without_waits(self):
    """Two threads build one chain of ops that alternates between streams."""
    stream_a, stream_b = _BACKEND.Stream(), _BACKEND.Stream()
    x = torch.arange(8, dtype=torch.float32, device=_DEVICE)
    turn = [threading.Event() for _ in range(2)]
    values: dict[str, torch.Tensor] = {}

    def first() -> torch.Tensor:
      with _BACKEND.stream(stream_a):
        values['u'] = x + 1
        turn[0].set()
        if not turn[1].wait(timeout=60):
          raise TimeoutError('the other thread did not hand over')
        return (values['v'] + values['u']).cpu()

    def second() -> None:
      with _BACKEND.stream(stream_b):
        if not turn[0].wait(timeout=60):
          raise TimeoutError('the other thread did not hand over')
        values['v'] = values['u'] * 2
        turn[1].set()

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
      futures = [executor.submit(first), executor.submit(second)]
      result = futures[0].result(timeout=120)
      futures[1].result(timeout=120)

    utils.assert_close(result, (x.cpu() + 1) * 3)


class _DeferAndFuse:
  """Runs the mixed-in test class with ops deferred and fused on all threads."""

  def setUp(self):
    super().setUp()
    previous = execution_mode.eager_mode
    execution_mode.eager_mode = execution_mode.EagerMode.DEFER_AND_FUSE
    self.addCleanup(setattr, execution_mode, 'eager_mode', previous)


@absltest.skipUnless(_IS_TPU, 'DEFER_AND_FUSE is an eager mode of TorchTPU')
class DeferAndFuseStreamIntegrationTest(_DeferAndFuse, StreamIntegrationTest):
  """The same patterns with ops deferred and fused until the stream flushes."""

  @absltest.skip(
      'deadlocks under DEFER_AND_FUSE because a later cross-stream read holds'
      ' earlier deferred ops on the same stream; re-enable once cross-stream'
      ' dependencies split deferred graphs'
  )
  def test_threads_chain_ops_across_streams_without_waits(self):
    super().test_threads_chain_ops_across_streams_without_waits()


@absltest.skipUnless(
    _IS_TPU, 'an unsynchronized write across streams is a race on CUDA'
)
class UnsynchronizedWriteTest(seed_test_utils.RepeatableTest):
  """An in-place write while another stream has yet to read the tensor."""

  @absltest.expectedFailureIf(
      _IS_TPU,
      'an in-place write frees a buffer a queued op still reads; passes once'
      ' queued readers keep their input buffer alive',
  )
  def test_op_queued_behind_an_event_reads_a_tensor_written_in_place(self):
    """A queued reader op and a later in-place write both complete."""
    copy_stream, side = _BACKEND.Stream(), _BACKEND.Stream()
    x, warm = (torch.ones(1024, device=_DEVICE) for _ in range(2))
    # Warms the kernels, so only device time is pending below.
    (warm + 1).to('cpu')
    warm.add_(1)
    torch.accelerator.synchronize()

    batch, copied = _start_slow_copy(copy_stream)
    side.wait_event(copied)
    with _BACKEND.stream(side):
      read_out = x + 1
    x.add_(1)
    reader_was_queued = not copied.query()
    torch.accelerator.synchronize()

    self.assertTrue(reader_was_queued, 'the copy ended before the write')
    utils.assert_close(x.cpu(), torch.full((1024,), 2.0))
    # TPU reads the value at the time of the call, before the later write.
    utils.assert_close(read_out.cpu(), torch.full((1024,), 2.0))
    utils.assert_close(batch[0, :2].to('cpu'), torch.ones(2))

  @absltest.expectedFailureIf(
      _IS_TPU,
      'an in-place write frees a buffer a queued copy still reads; passes once'
      ' queued copies keep their source buffer alive',
  )
  def test_copy_queued_behind_an_event_reads_a_tensor_written_in_place(self):
    """A queued copy to the host and a later in-place write both complete."""
    copy_stream, side = _BACKEND.Stream(), _BACKEND.Stream()
    x, warm = (torch.ones(1024, device=_DEVICE) for _ in range(2))
    out = torch.zeros(1024, pin_memory=True)
    torch.accelerator.synchronize()
    warm.add_(1)  # Warms the kernel, so only device time is pending below.
    torch.accelerator.synchronize()

    batch, copied = _start_slow_copy(copy_stream)
    side.wait_event(copied)
    with _BACKEND.stream(side):
      out.copy_(x, non_blocking=True)
    x.add_(1)
    copy_was_queued = not copied.query()
    torch.accelerator.synchronize()

    self.assertTrue(copy_was_queued, 'the copy ended before the write')
    utils.assert_close(x.cpu(), torch.full((1024,), 2.0))
    # TPU reads the value at the time of the call, before the later write.
    utils.assert_close(out, torch.full((1024,), 1.0))
    utils.assert_close(batch[0, :2].to('cpu'), torch.ones(2))


@absltest.skipUnless(_IS_TPU, 'DEFER_AND_FUSE is an eager mode of TorchTPU')
class DeferAndFuseUnsynchronizedWriteTest(
    _DeferAndFuse, UnsynchronizedWriteTest
):
  """The same races with the reader deferred until its stream flushes."""


class InPlaceWriteMemoryTest(_ClearCache, seed_test_utils.RepeatableTest):
  """In-place writes that wait for the copy of their tensor keep its buffer."""

  def _write_to_an_in_flight_batch(
      self, write: Callable[[torch.Tensor], object]
  ) -> tuple[torch.Tensor, int]:
    """Writes three times to a 1 GiB batch; returns it and the memory added."""
    warm = torch.ones(_GIB_SHAPE, device=_DEVICE)
    write(warm)  # Warms the kernel, so that compiling it is not measured.
    torch.accelerator.synchronize()
    del warm
    gc.collect()

    copy_stream = _BACKEND.Stream()
    batch, copied = _start_slow_copy(copy_stream)
    torch.accelerator.current_stream().wait_stream(copy_stream)
    torch.accelerator.reset_peak_memory_stats()
    before = torch.accelerator.memory_allocated()
    for _ in range(3):
      write(batch)
    copy_pending = not copied.query()
    torch.accelerator.synchronize()
    added = torch.accelerator.max_memory_allocated() - before

    # The pending copy keeps the batch's buffer in use while the writes queue.
    self.assertTrue(
        copy_pending, 'the copy ended before the writes were issued'
    )
    return batch, added

  def test_add_in_place_keeps_one_buffer(self):
    batch, added = self._write_to_an_in_flight_batch(lambda t: t.add_(1))

    utils.assert_close(batch[0, :2].to('cpu'), torch.full((2,), 4.0))
    self.assertLess(added, batch.nbytes // 2)

  @absltest.expectedFailureIf(
      _IS_TPU,
      'fill_() takes a new buffer per write; passes once fill_() reuses the'
      ' tensor buffer in place',
  )
  def test_fill_in_place_keeps_one_buffer(self):
    batch, added = self._write_to_an_in_flight_batch(lambda t: t.fill_(3.0))

    utils.assert_close(batch[0, :2].to('cpu'), torch.full((2,), 3.0))
    self.assertLess(added, batch.nbytes // 2)

  @absltest.expectedFailureIf(
      _IS_TPU and utils.get_torch_version() >= (2, 15),
      'a scalar write to a slice dispatches fill_() on PyTorch >= 2.15 and'
      ' takes a new buffer per write; passes once fill_() donates the base'
      ' buffer',
  )
  def test_slice_write_keeps_one_buffer(self):
    def write(t: torch.Tensor) -> None:
      t[:8] = 5.0

    batch, added = self._write_to_an_in_flight_batch(write)

    utils.assert_close(batch[7:9, 0].to('cpu'), torch.tensor([5.0, 1.0]))
    self.assertLess(added, batch.nbytes // 2)

  @absltest.expectedFailureIf(
      _IS_TPU,
      'a compiled function that mutates its input takes a new buffer; passes'
      ' once compiled graphs donate mutated inputs',
  )
  def test_compiled_input_mutation_keeps_one_buffer(self):
    bump = torch.compile(lambda t: t.add_(1), fullgraph=True, **_COMPILE_KWARGS)

    batch, added = self._write_to_an_in_flight_batch(bump)

    utils.assert_close(batch[0, :2].to('cpu'), torch.full((2,), 4.0))
    self.assertLess(added, batch.nbytes // 2)

  def test_clone_survives_an_in_place_write_to_its_source(self):
    """The clone keeps its values; the pair takes one buffer more, not two.

    Grouped here as a buffer-donation baseline for both eager modes.
    """
    numel = _MEDIUM_SHAPE[0] * _MEDIUM_SHAPE[1]
    x = torch.arange(numel, dtype=torch.float32, device=_DEVICE)
    torch.accelerator.synchronize()
    gc.collect()
    torch.accelerator.reset_peak_memory_stats()
    before = torch.accelerator.memory_allocated()

    snap = x.clone()
    x.zero_()
    torch.accelerator.synchronize()
    extra = torch.accelerator.max_memory_allocated() - before

    utils.assert_close(snap.cpu(), torch.arange(numel, dtype=torch.float32))
    utils.assert_close(x.cpu(), torch.zeros(numel))
    self.assertLess(extra, x.nbytes * 3 // 2)


@absltest.skipUnless(_IS_TPU, 'DEFER_AND_FUSE is an eager mode of TorchTPU')
class DeferAndFuseInPlaceWriteMemoryTest(_DeferAndFuse, InPlaceWriteMemoryTest):
  """The same writes when they are deferred and fused."""

  # Overrides parent to drop its expectedFailureIf marker.
  # pylint: disable=useless-parent-delegation
  def test_fill_in_place_keeps_one_buffer(self):
    """Deferred, one fill_() is left, and it runs when the copy is over."""
    super().test_fill_in_place_keeps_one_buffer()

  # pylint: enable=useless-parent-delegation


class QueuedWorkMemoryTest(_ClearCache, seed_test_utils.RepeatableTest):
  """Ops queued behind a pending copy do not take all their memory at once."""

  def test_ops_queued_behind_a_pending_copy_do_not_hold_all_their_results(
      self,
  ):
    copy_stream, consumer = _BACKEND.Stream(), _BACKEND.Stream()
    dim = _MEDIUM_SHAPE[0]
    # Warms kernels and each stream's allocator, so only device time is pending.
    with _BACKEND.stream(copy_stream):
      warm = _pinned_gib().to(_DEVICE)[:dim, :dim]
    consumer.wait_stream(copy_stream)
    with _BACKEND.stream(consumer):
      ((warm + 1) + 1).to('cpu')
    del warm
    gc.collect()
    torch.accelerator.synchronize()  # The warm-up buffers are free from here.
    torch.accelerator.reset_peak_memory_stats()
    before = torch.accelerator.memory_allocated()

    batch, copied = _start_slow_copy(copy_stream)
    consumer.wait_event(copied)
    with _BACKEND.stream(consumer):
      acc = batch[:dim, :dim]
      for _ in range(_QUEUED_RESULTS):
        acc = acc + 1
      done = consumer.record_event()
    copy_pending = not copied.query()
    done.synchronize()
    added = torch.accelerator.max_memory_allocated() - before

    self.assertTrue(copy_pending, 'the copy ended before the ops were queued')
    # The batch, and at most three quarters of the queued results at a time.
    self.assertLess(added, batch.nbytes + _QUEUED_RESULTS * 3 // 4 * acc.nbytes)
    utils.assert_close(
        acc[0, :2].to('cpu'), torch.full((2,), 1.0 + _QUEUED_RESULTS)
    )


@absltest.skipUnless(_IS_TPU, 'DEFER_AND_FUSE is an eager mode of TorchTPU')
class DeferAndFuseQueuedWorkMemoryTest(_DeferAndFuse, QueuedWorkMemoryTest):
  """The same queue when its ops are deferred and fused."""


if __name__ == '__main__':
  absltest.main()
