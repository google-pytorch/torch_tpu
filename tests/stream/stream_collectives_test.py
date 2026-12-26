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

"""Stream integration tests that need a process group: collectives and P2P.

One class per expected-failure test: a failing rank poisons its whole class, and
the variants after the first failure are skipped.
"""

from collections.abc import Callable
import functools
import gc
import itertools
import os
import signal
import threading
import time

from absl.testing import absltest
from absl.testing import parameterized
import jax
import torch
from torch import distributed as dist
from torch._higher_order_ops import scan
from torch.distributed import _functional_collectives as funcol
import torch.multiprocessing as mp
from torch_tpu._internal import execution_mode
from torch_tpu._internal.utils import test_utils as utils
from torch_tpu._internal.distributed import multiprocessing
from tests.distributed import continuous_test_utils
from tests.distributed import distributed_utils

# Whether leaving a stream blocks Python until the stream's work has started.
_BLOCKS_ON_STREAM_EXIT = (
    os.environ.get('TORCH_TPU_INTERNAL_BLOCK_ON_STREAM_EXIT') != '0'
)
_IS_LAUNCH_BLOCKING = (
    execution_mode.eager_mode
    == execution_mode.EagerMode.DEFER_NEVER_AND_LAUNCH_BLOCKING
)
_SKIP_LAUNCH_BLOCKING_REASON = (
    'Launch-blocking mode synchronizes at each op dispatch, so async Work is'
    ' already completed on return.'
)
_SKIP_P2P_ON_TPU_V7_REASON = (
    'P2P send/recv aborts in libtpu on TPU v7 (b/540414751).'
)
try:
  _IS_TPU_V7 = torch.tpu.get_device_properties().name == 'TPU v7'
except RuntimeError:  # No TPU generation that TorchTPU supports is attached.
  _IS_TPU_V7 = False

# float32 elements per peer in the all_to_all: 4 MiB each, so it is in flight.
_ALL_TO_ALL_CHUNK = 1024 * 1024


def _all_to_all_inputs(
    rank: int, world_size: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Returns (input, output buffer, expected output) of an all_to_all_single."""
  # Chunk j of rank r carries r * world_size + j, so output chunk i on rank r
  # must hold i * world_size + r.
  moe_in = torch.arange(world_size, dtype=torch.float32) + rank * world_size
  moe_in = moe_in.repeat_interleave(_ALL_TO_ALL_CHUNK).to('tpu')
  moe_out = torch.empty_like(moe_in)
  expected = torch.arange(world_size, dtype=torch.float32) * world_size + rank
  return moe_in, moe_out, expected.repeat_interleave(_ALL_TO_ALL_CHUNK)


class StreamCollectivesTest(continuous_test_utils.TpuMultiProcContinuousTest):
  world_size = distributed_utils.get_tpu_device_count()

  def test_collectives_on_side_stream_and_async_op(self) -> None:
    """Collectives on a side stream and async_op, same order on every rank."""
    rank, w = self.rank, self.world_size
    ag_stream = torch.tpu.Stream()
    shard_next = torch.full((256, 256), float(rank), device='tpu')
    out_next = torch.empty((w * 256, 256), device='tpu')
    moe_in, moe_out, expected_moe = _all_to_all_inputs(rank, w)
    x = torch.full((256, 256), 1 / 256, device='tpu')

    ag_stream.wait_stream(torch.accelerator.current_stream())
    with torch.tpu.stream(ag_stream):
      dist.all_gather_into_tensor(out_next, shard_next, group=None)
    work = dist.all_to_all_single(moe_out, moe_in, group=None, async_op=True)
    y = x @ x  # shared_expert(x)
    work.wait()
    torch.accelerator.current_stream().wait_stream(ag_stream)

    expected_gather = torch.arange(w, dtype=torch.float32).repeat_interleave(
        256
    )
    utils.assert_close(out_next.cpu(), expected_gather[:, None].expand(-1, 256))
    utils.assert_close(moe_out.cpu(), expected_moe)
    utils.assert_close(y.cpu(), torch.full((256, 256), 1 / 256))


class AsyncCollectiveWorkTest(continuous_test_utils.TpuMultiProcContinuousTest):
  world_size = distributed_utils.get_tpu_device_count()

  @absltest.skipIf(_IS_LAUNCH_BLOCKING, _SKIP_LAUNCH_BLOCKING_REASON)
  def test_async_op_work_tracks_completion(self) -> None:
    """The Work of an async_op collective reports its completion."""
    moe_in, moe_out, expected = _all_to_all_inputs(self.rank, self.world_size)

    work = dist.all_to_all_single(moe_out, moe_in, group=None, async_op=True)
    completed_at_issue = work.is_completed()
    work.wait()
    deadline = time.monotonic() + 60
    while not work.is_completed() and time.monotonic() < deadline:
      time.sleep(0.001)

    self.assertFalse(
        completed_at_issue, 'is_completed() was True right after issue'
    )
    self.assertTrue(
        work.is_completed(), 'is_completed() stayed False after wait()'
    )
    utils.assert_close(moe_out.cpu(), expected)


class PipelineP2PTest(continuous_test_utils.TpuMultiProcContinuousTest):
  world_size = distributed_utils.get_tpu_device_count()

  @absltest.skipIf(_IS_TPU_V7, _SKIP_P2P_ON_TPU_V7_REASON)
  def test_send_first_pipeline_ring(self) -> None:
    rank, w = self.rank, self.world_size
    nxt, prv = (rank + 1) % w, (rank - 1) % w
    act = torch.full((1024, 1024), float(rank), device='tpu')
    buf = torch.empty_like(act)
    torch.accelerator.synchronize()

    # Rank 0 receives first so the ring can unwind; the others delay theirs.
    peer_delay_s = 3.0
    recv_work = dist.irecv(buf, src=prv, tag=0) if rank == 0 else None
    send_work, send_elapsed_s = [], []

    def send() -> None:
      start = time.perf_counter()
      send_work.append(dist.isend(act, dst=nxt, tag=0))
      send_elapsed_s.append(time.perf_counter() - start)

    sender = threading.Thread(target=send)
    sender.start()
    if recv_work is None:
      time.sleep(peer_delay_s)
      recv_work = dist.irecv(buf, src=prv, tag=0)
    sender.join()
    send_work[0].wait()
    recv_work.wait()
    utils.assert_close(buf.cpu(), torch.full((1024, 1024), float(prv)))

    # Every rank must take the same branch, so decide on the slowest send.
    all_elapsed = torch.empty(w, device='tpu')
    dist.all_gather_into_tensor(
        all_elapsed, torch.tensor(send_elapsed_s, device='tpu')
    )
    self.assertLess(
        all_elapsed.max().item(),
        0.5,
        'isend blocked until the peer posted its receive',
    )

    # The batch as written for CUDA: sends listed first on every rank.
    buf2 = torch.empty_like(act)
    reqs = dist.batch_isend_irecv([
        dist.P2POp(dist.isend, act * 2, nxt),
        dist.P2POp(dist.irecv, buf2, prv),
    ])
    stage_out = act @ torch.eye(1024, device='tpu')  # microbatch_compute(cur)
    for r in reqs:
      r.wait()
    utils.assert_close(buf2.cpu(), torch.full((1024, 1024), 2.0 * prv))
    utils.assert_close(stage_out.cpu(), torch.full((1024, 1024), float(rank)))


# The eager modes of TorchTPU: an op starts when it is called, or is deferred
# and fused with its neighbors until its stream is flushed.
_EAGER_MODES = (
    ('defer_never', execution_mode.EagerMode.DEFER_NEVER),
    ('defer_and_fuse', execution_mode.EagerMode.DEFER_AND_FUSE),
)

# Matmuls behind the slow event: it stays pending while two warm collectives
# are issued.
_SLOW_EVENT_MATMULS = 100
# A rank that waits this long for the collective of a peer is stuck.
_HANG_TIMEOUT_S = 120


def _record_slow_event(stream: torch.Stream) -> torch.Event:
  """Returns an event that `stream` reaches only after a long device run."""
  x = torch.full((8192, 8192), 1 / 8192, device='tpu')
  (x @ x).cpu()  # Warms the kernel, so only device time is pending.
  y = x
  with torch.tpu.stream(stream):
    for _ in range(_SLOW_EVENT_MATMULS):
      y = y @ x
    return stream.record_event()


def _all_reduce_full(
    shape: tuple[int, ...],
    value: float,
    group: dist.ProcessGroup | None = None,
) -> torch.Tensor:
  """All-reduces a new tensor filled with `value` over `group`."""
  t = torch.full(shape, value, device='tpu')
  dist.all_reduce(t, group=group)
  return t


@torch.tpu.distributed.spmd_safe
def _scale_and_reduce(t: torch.Tensor) -> torch.Tensor:
  y = t * 3
  dist.all_reduce(y)
  return y


@functools.cache
def _sum_over_ranks_kernel() -> Callable[[torch.Tensor], torch.Tensor]:
  """Returns a kernel that sums its input over the ranks of the world."""
  mesh = torch.tpu.pallas.get_pallas_mesh(axis_names=('ranks',))
  spec = jax.sharding.PartitionSpec('ranks')

  def sum_over_ranks(x: jax.Array) -> jax.Array:
    return jax.shard_map(
        lambda block: jax.lax.psum(block, 'ranks'),
        mesh=mesh,
        in_specs=(spec,),
        out_specs=spec,
        check_vma=False,
    )(x)

  return torch.tpu.pallas.jax_op(
      'stream_collectives::sum_over_ranks',
      sum_over_ranks,
      mesh=mesh,
      input_partition_specs=[spec],
      output_partition_specs=[spec],
  )


def _run_on_two_streams(
    test: continuous_test_utils.TpuMultiProcContinuousTest,
    first_fn: Callable[[], torch.Tensor],
    second_fn: Callable[[], torch.Tensor],
    eager_mode: execution_mode.EagerMode,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Issues two collectives on two streams, holding one per rank parity."""
  # Warms both kernels on one stream; below, only the streams set the order.
  for fn in (first_fn, second_fn):
    fn().cpu()
  first, second, busy = (torch.tpu.Stream() for _ in range(3))
  signal.alarm(_HANG_TIMEOUT_S)  # A hang is the failure mode under test.
  try:
    with execution_mode.set_eager_mode(eager_mode):
      slow = _record_slow_event(busy)
      (first if test.rank % 2 else second).wait_event(slow)
      with torch.tpu.stream(first):
        first_out = first_fn()
        # Read here: leaving a stream that waits may hold Python for the event.
        held_while_issued = not slow.query()
      with torch.tpu.stream(second):
        second_out = second_fn()
      first_out, second_out = first_out.cpu(), second_out.cpu()
  finally:
    signal.alarm(0)
  # Checked after the collectives, so that no rank stops between them.
  test.assertTrue(held_while_issued, 'the slow event ended too early')
  return first_out, second_out


class CollectiveOrderAcrossStreamsTest(
    continuous_test_utils.TpuMultiProcContinuousTest
):
  """Two collectives on two streams keep the order they were issued in."""

  world_size = distributed_utils.get_tpu_device_count()

  @parameterized.named_parameters(*_EAGER_MODES)
  def test_two_all_reduces(self, eager_mode: execution_mode.EagerMode) -> None:
    w = self.world_size

    first_out, second_out = _run_on_two_streams(
        self,
        lambda: _all_reduce_full((3, 7), 3.0),
        lambda: _all_reduce_full((5,), 5.0),
        eager_mode,
    )

    utils.assert_close(first_out, torch.full((3, 7), 3.0 * w))
    utils.assert_close(second_out, torch.full((5,), 5.0 * w))

  @parameterized.named_parameters(*_EAGER_MODES)
  @absltest.skipIf(
      not _BLOCKS_ON_STREAM_EXIT,
      'Hangs: collectives in a compiled program have no order across streams'
      ' (b/588534313).',
  )
  def test_scan_of_collectives_then_eager_collective(
      self, eager_mode: execution_mode.EagerMode
  ) -> None:
    rank, w = self.rank, self.world_size
    steps = 2
    xs = torch.full((steps, 1), float(rank), device='tpu')
    init = torch.zeros((w,), device='tpu')
    compiled_scan = torch.compile(scan, backend='tpu', dynamic=False)

    def gather_step(
        carry: torch.Tensor, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
      total = carry + funcol.all_gather_tensor(x, 0, dist.group.WORLD)
      return total, total.clone()

    first_out, second_out = _run_on_two_streams(
        self,
        lambda: compiled_scan(gather_step, init, xs, dim=0)[0],
        lambda: _all_reduce_full((5,), 5.0),
        eager_mode,
    )

    utils.assert_close(first_out, steps * torch.arange(w, dtype=torch.float32))
    utils.assert_close(second_out, torch.full((5,), 5.0 * w))

  @parameterized.named_parameters(*_EAGER_MODES)
  def test_collectives_of_two_process_groups(
      self, eager_mode: execution_mode.EagerMode
  ) -> None:
    w = self.world_size
    # Every rank creates the group, in the same order.
    second_group = dist.new_group(ranks=list(range(w)))

    first_out, second_out = _run_on_two_streams(
        self,
        lambda: _all_reduce_full((3, 7), 3.0),
        lambda: _all_reduce_full((5,), 5.0, group=second_group),
        eager_mode,
    )

    utils.assert_close(first_out, torch.full((3, 7), 3.0 * w))
    utils.assert_close(second_out, torch.full((5,), 5.0 * w))

  @parameterized.named_parameters(*_EAGER_MODES)
  def test_async_op_collective_then_side_stream_collective(
      self, eager_mode: execution_mode.EagerMode
  ) -> None:
    """The side stream issues its collective, then waits for the async one."""
    rank, w = self.rank, self.world_size
    side, busy = torch.tpu.Stream(), torch.tpu.Stream()
    shard = torch.full((256, 256), float(rank), device='tpu')
    gathered = torch.empty((w * 256, 256), device='tpu')
    moe_in, moe_out, expected_moe = _all_to_all_inputs(rank, w)
    # Warms both kernels on one stream; below, only the streams set the order.
    dist.all_to_all_single(moe_out, moe_in)
    dist.all_gather_into_tensor(gathered, shard)
    moe_out.zero_()
    gathered.zero_()
    torch.accelerator.synchronize()

    signal.alarm(_HANG_TIMEOUT_S)  # A hang is the failure mode under test.
    try:
      with execution_mode.set_eager_mode(eager_mode):
        slow = _record_slow_event(busy)
        held = side if rank % 2 else torch.accelerator.current_stream()
        held.wait_event(slow)
        work = dist.all_to_all_single(moe_out, moe_in, async_op=True)
        # Read here: leaving a stream that waits may hold Python for the event.
        held_while_issued = not slow.query()
        with torch.tpu.stream(side):
          dist.all_gather_into_tensor(gathered, shard)
          work.wait()
          doubled = moe_out * 2
        torch.accelerator.current_stream().wait_stream(side)
        gathered, moe_out, doubled = (
            gathered.cpu(),
            moe_out.cpu(),
            doubled.cpu(),
        )
    finally:
      signal.alarm(0)

    expected_gather = torch.arange(w, dtype=torch.float32).repeat_interleave(
        256
    )
    utils.assert_close(gathered, expected_gather[:, None].expand(-1, 256))
    utils.assert_close(moe_out, expected_moe)
    utils.assert_close(doubled, expected_moe * 2)
    deadline = time.monotonic() + 60
    while not work.is_completed() and time.monotonic() < deadline:
      time.sleep(0.001)
    self.assertTrue(work.is_completed())
    # Checked after the collectives, so that no rank stops between them.
    self.assertTrue(held_while_issued, 'the slow event ended too early')

  @absltest.skipIf(
      not _BLOCKS_ON_STREAM_EXIT,
      'Hangs: the op name of ragged_all_to_all is missing in IsDistributedOp,'
      ' so it has no order across streams.',
  )
  def test_ragged_all_to_all_read_on_one_rank_then_all_reduce(self) -> None:
    """A collective whose output only some ranks read still runs everywhere."""
    rank, w = self.rank, self.world_size
    # Every rank sends its element j to rank j, which stores it at the sender's
    # index.
    ones = torch.ones(w, dtype=torch.int32, device='tpu')
    offsets = torch.arange(w, dtype=torch.int32, device='tpu')
    slots = torch.full((w,), rank, dtype=torch.int32, device='tpu')
    operand = offsets + rank * w
    blank = torch.zeros(w, dtype=torch.int32, device='tpu')

    def exchange() -> torch.Tensor:
      out = torch.tpu.ops.ragged_all_to_all(
          operand,
          blank,
          offsets,
          ones,
          slots,
          ones,
          dist.group.WORLD.group_name,
      )
      # Rank 0 reads its output; the other ranks drop theirs at once.
      return out if rank == 0 else blank

    # Not deferred: a rank that drops the output would never issue the
    # collective.
    first_out, second_out = _run_on_two_streams(
        self,
        exchange,
        lambda: _all_reduce_full((5,), 5.0),
        execution_mode.EagerMode.DEFER_NEVER,
    )

    if rank == 0:
      utils.assert_close(first_out, torch.arange(w, dtype=torch.int32) * w)
    utils.assert_close(second_out, torch.full((5,), 5.0 * w))


class CompiledCollectiveOrderTest(
    continuous_test_utils.TpuMultiProcContinuousTest
):
  world_size = distributed_utils.get_tpu_device_count()

  @parameterized.named_parameters(
      (f'{order}_{mode_name}', compiled_first, mode)
      for (order, compiled_first), (mode_name, mode) in itertools.product(
          (('compiled_then_eager', True), ('eager_then_compiled', False)),
          _EAGER_MODES,
      )
  )
  @absltest.expectedFailureIf(
      not _BLOCKS_ON_STREAM_EXIT,
      'collectives in a compiled program have no order across streams; passes'
      ' once the runtime orders them (b/588534313)',
  )
  def test_compiled_and_eager_collective(
      self, compiled_first: bool, eager_mode: execution_mode.EagerMode
  ) -> None:
    w = self.world_size
    x = torch.ones((3, 7), device='tpu')
    compiled = torch.compile(_scale_and_reduce, backend='tpu')
    ops = [
        (lambda: compiled(x), torch.full((3, 7), 3.0 * w)),
        (lambda: _all_reduce_full((5,), 5.0), torch.full((5,), 5.0 * w)),
    ]
    if not compiled_first:
      ops.reverse()

    first_out, second_out = _run_on_two_streams(
        self, ops[0][0], ops[1][0], eager_mode
    )

    utils.assert_close(first_out, ops[0][1])
    utils.assert_close(second_out, ops[1][1])


class KernelCollectiveOrderTest(
    continuous_test_utils.TpuMultiProcContinuousTest
):
  world_size = distributed_utils.get_tpu_device_count()

  @parameterized.named_parameters(*_EAGER_MODES)
  @absltest.expectedFailureIf(
      not _BLOCKS_ON_STREAM_EXIT,
      'a collective in a kernel has no order across streams; passes once the'
      ' runtime orders it',
  )
  def test_kernel_with_collective_then_eager_collective(
      self, eager_mode: execution_mode.EagerMode
  ) -> None:
    rank, w = self.rank, self.world_size
    kernel = _sum_over_ranks_kernel()
    x = torch.full((1, 8, 128), float(rank + 1), device='tpu')

    first_out, second_out = _run_on_two_streams(
        self,
        lambda: kernel(x),
        lambda: _all_reduce_full((5,), 5.0),
        eager_mode,
    )

    utils.assert_close(first_out, torch.full((1, 8, 128), w * (w + 1) / 2))
    utils.assert_close(second_out, torch.full((5,), 5.0 * w))


class InPlaceCollectiveMemoryTest(
    continuous_test_utils.TpuMultiProcContinuousTest
):
  world_size = distributed_utils.get_tpu_device_count()

  # An in-place all_reduce takes a second buffer; passes once in-place
  # collectives donate their input buffer.
  @absltest.expectedFailure
  def test_all_reduce_in_place_keeps_one_buffer(self) -> None:
    """An in-place all_reduce writes into its tensor's buffer."""
    w = self.world_size
    x = torch.ones((4096, 4096), device='tpu')  # 64 MiB of float32.
    dist.all_reduce(x)  # Warms the kernel, so that compiling is not measured.
    torch.accelerator.synchronize()
    gc.collect()
    torch.accelerator.reset_peak_memory_stats()
    before = torch.accelerator.memory_allocated()

    for _ in range(3):
      dist.all_reduce(x)
      torch.accelerator.synchronize()
    extra = torch.accelerator.max_memory_allocated() - before

    utils.assert_close(x[0, :2].cpu(), torch.full((2,), float(w**4)))
    # Checked after the collectives, so that no rank stops between them.
    self.assertLess(extra, x.nbytes // 2)


if __name__ == '__main__':  # We are in the parent process.
  mp.set_start_method('spawn')
  multiprocessing.handle_test_main(absltest.main)
