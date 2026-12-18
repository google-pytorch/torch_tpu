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

"""Tests PyTorch distributed collectives on multiple TPUs.

- For each test case, the main process creates a spec of the world (common
  information all workers need to agree on) and N worker processes (one
  per TPU) based on the same world spec.
- Each worker process is started with a different rank. It initializes
  its environment and runs the test logic for its rank.
- The test logic is expressed as a (rank, world_spec) -> None function. It runs
  PyTorch distributed collectives and checks that they behave as expected.

This isn't quite how this will be used in open source, so we should revisit this
before the open source release.
"""

import datetime
import inspect
import json
import os
import pathlib
import re
import time
from typing import Any, Final
import unittest

from absl.testing import absltest
import jax
from jax.sharding import PartitionSpec as P
import torch
from torch import distributed as dist
import torch.multiprocessing as mp
from torch_tpu._internal import dynamism
from torch_tpu._internal import execution_mode
from torch_tpu._internal import pallas
from torch_tpu._internal import testing as tt_testing
from torch_tpu._internal.distributed import tpu_distributed
from torch_tpu._internal.utils import test_utils as utils
from torch_tpu._internal.distributed import multiprocessing
from tests import error_testing as et
from tests.distributed import continuous_test_utils
from tests.distributed import distributed_utils

# torch < 2.13 cannot return Work.exception() to Python.
_WORK_EXCEPTION_IS_BOUND = utils.parse_version(torch.__version__) >= (2, 13, 0)

_IS_LAUNCH_BLOCKING = (
    execution_mode.eager_mode
    == execution_mode.EagerMode.DEFER_NEVER_AND_LAUNCH_BLOCKING
)
_SKIP_LAUNCH_BLOCKING_REASON = (
    "Launch-blocking mode synchronizes at each op dispatch, preventing async"
    " stream gating and deferred error propagation."
)

_UNSUPPORTED_64BIT_REDUCE_OPS = (
    (
        torch.int64,
        (
            dist.ReduceOp.PRODUCT,
            dist.ReduceOp.MIN,
            dist.ReduceOp.MAX,
            dist.ReduceOp.BAND,
            dist.ReduceOp.BOR,
            dist.ReduceOp.BXOR,
        ),
    ),
    (
        torch.float64,
        (
            dist.ReduceOp.PRODUCT,
            dist.ReduceOp.MIN,
            dist.ReduceOp.MAX,
        ),
    ),
)


def run_all_reduce_error() -> None:
  """Tests all-reduce error."""
  x = torch.tensor([0.0, 1.0, 2.0, 3.0], dtype=torch.float32, device="tpu")
  expected_msg = (
      "distributed.all_reduce(): expected the tensors dtype to be integer on"
      " bitwise reduction ops (BAND, BOR, BXOR), got float32"
  )
  # BAND is only supported for integer tensors. This should raise RuntimeError.
  with et.assert_raises_message(RuntimeError, tpu=expected_msg):
    handle = torch.distributed.all_reduce(
        x, op=torch.distributed.ReduceOp.BAND, async_op=True
    )
    handle.wait()

  for dtype, ops in _UNSUPPORTED_64BIT_REDUCE_OPS:
    t = torch.ones(4, dtype=dtype, device="tpu")
    dtype_name = str(dtype).removeprefix("torch.")
    for reduce_op in ops:
      op_name = reduce_op.name.lower()
      expected_64bit_msg = (
          f"distributed.all_reduce(): reduce op {op_name} is not supported for"
          f" {dtype_name} tensors; only sum and avg are supported for 64-bit"
          " dtypes"
      )
      with et.assert_raises_message(
          NotImplementedError, tpu=expected_64bit_msg
      ):
        dist.all_reduce(t, op=reduce_op)

  with et.assert_raises_message(
      RuntimeError,
      tpu="""distributed.all_reduce(): reduce option not supported: premul_sum""",
  ):
    dist.all_reduce(x, op=dist._make_nccl_premul_sum(2.0))


def run_all_gather_tensor_wrong_number_output_dimensions() -> None:
  """Tests incorrect output dimensionality."""
  world_size = dist.get_world_size()
  x = torch.ones((2, 2), device="tpu", dtype=torch.float32)
  output = torch.empty((world_size, 2, 2, 1), device="tpu", dtype=torch.float32)
  expected_msg = (
      "distributed.all_gather_into_tensor(): expected number of output"
      " dimensions to be equal the number of input dimensions (concatenation)"
      " or input dimensions + 1 (stacking), got output shape"
      f" [{world_size}, 2, 2, 1] and input shape [2, 2]"
  )
  with et.assert_raises_message(RuntimeError, tpu=expected_msg):
    torch.distributed.all_gather_into_tensor(output, x)


def run_all_gather_tensor_wrong_concat_dimension() -> None:
  """Tests incorrect size along concatenation dimension."""
  world_size = dist.get_world_size()
  x = torch.ones((2, 2), device="tpu", dtype=torch.float32)
  output = torch.empty(
      (2 * world_size - 1, 2), device="tpu", dtype=torch.float32
  )
  expected_msg = (
      "distributed.all_gather_into_tensor(): expected output for concatenation"
      " to be a tensor with size equal to world size * input size at"
      " dimension 0, got output shape"
      f" [{2 * world_size - 1}, 2], input shape [2, 2], and world size"
      f" {world_size}"
  )
  with et.assert_raises_message(RuntimeError, tpu=expected_msg):
    torch.distributed.all_gather_into_tensor(output, x)


def run_all_gather_tensor_wrong_stack_dimension() -> None:
  """Tests incorrect size along stacking dimension."""
  world_size = dist.get_world_size()
  x = torch.ones((2, 2), device="tpu", dtype=torch.float32)
  output = torch.empty(
      (world_size - 1, 2, 2), device="tpu", dtype=torch.float32
  )
  expected_msg = (
      "distributed.all_gather_into_tensor(): expected output for stacking to be"
      " a tensor with size equal to the world size at dimension 0, got output"
      f" shape [{world_size - 1}, 2, 2], input shape [2, 2], and world size"
      f" {world_size}"
  )
  with et.assert_raises_message(RuntimeError, tpu=expected_msg):
    torch.distributed.all_gather_into_tensor(output, x)


def run_all_gather_tensor_stack_mismatched_dim() -> None:
  """Tests incorrect size along a non-stacking dimension."""
  world_size = dist.get_world_size()
  x = torch.ones((2, 2), device="tpu", dtype=torch.float32)
  output = torch.empty((world_size, 3, 2), device="tpu", dtype=torch.float32)
  expected_msg = (
      "distributed.all_gather_into_tensor(): expected output for stacking to"
      " match the input tensor shape along all other dimensions, got output"
      f" shape [{world_size}, 3, 2] and input shape [2, 2]"
  )
  with et.assert_raises_message(RuntimeError, tpu=expected_msg):
    torch.distributed.all_gather_into_tensor(output, x)


def run_all_gather_tensor_concat_mismatched_dim() -> None:
  """Tests incorrect size along a non-concatenation dimension."""
  world_size = dist.get_world_size()
  x = torch.ones((2, 2), device="tpu", dtype=torch.float32)
  output = torch.empty((world_size * 2, 3), device="tpu", dtype=torch.float32)
  expected_msg = (
      "distributed.all_gather_into_tensor(): expected output for concatenation"
      " to match the input tensor shape along all other dimensions, got output"
      f" shape [{world_size * 2}, 3] and input shape [2, 2]"
  )
  with et.assert_raises_message(RuntimeError, tpu=expected_msg):
    torch.distributed.all_gather_into_tensor(output, x)


def run_all_gather_tensor_wrong_scalar_dimension() -> None:
  """Tests incorrect size when gathering scalars."""
  world_size = dist.get_world_size()
  x = torch.tensor(1.0, device="tpu", dtype=torch.float32)
  output = torch.empty(
      (world_size, world_size), device="tpu", dtype=torch.float32
  )
  expected_msg = (
      "distributed.all_gather_into_tensor(): expected output for scalar inputs"
      " to be a 1D tensor with size equal to the world size, got output shape"
      f" [{world_size}, {world_size}] and world size {world_size}"
  )
  with et.assert_raises_message(RuntimeError, tpu=expected_msg):
    torch.distributed.all_gather_into_tensor(output, x)


def run_all_gather_uneven_output_sizes() -> None:
  rank = dist.get_rank()
  world_size = dist.get_world_size()
  x = torch.full(
      (rank + 1,), fill_value=rank, device="tpu", dtype=torch.float32
  )
  outputs = [
      torch.empty(i + 1, device="tpu", dtype=torch.float32)
      for i in range(world_size)
  ]
  with et.assert_raises_message(
      RuntimeError,
      tpu="""distributed.all_gather(): failed to validate output tensors: expected all tensors to have the same shape, got [1] at index 0 and [2] at index 1""",
  ):
    torch.distributed.all_gather(outputs, x)
    [o.to("cpu") for o in outputs]  # pylint: disable=expression-not-assigned


def run_all_gather_mismatch_input_size() -> None:
  world_size = dist.get_world_size()
  x = torch.ones((2, 2), device="tpu", dtype=torch.float32)
  outputs = [
      torch.empty((3, 2), device="tpu", dtype=torch.float32)
      for _ in range(world_size)
  ]
  expected_msg = (
      "distributed.all_gather(): input tensor shape [2, 2] must match output"
      " tensor shape [3, 2]"
  )
  with et.assert_raises_message(RuntimeError, tpu=expected_msg):
    torch.distributed.all_gather(outputs, x)
    [o.to("cpu") for o in outputs]  # pylint: disable=expression-not-assigned


def run_all_gather_mismatch_dtype() -> None:
  world_size = dist.get_world_size()
  x = torch.ones((3, 2), device="tpu", dtype=torch.int32)
  outputs = [
      torch.empty((3, 2), device="tpu", dtype=torch.float32)
      for _ in range(world_size)
  ]
  # This message comes from native PyTorch.
  expected_msg = (
      "Invalid usage of tensors with different dtypesFound torch.float32 and "
      " torch.int32"
  )
  with et.assert_raises_message(ValueError, tpu=expected_msg):
    torch.distributed.all_gather(outputs, x)
    [o.to("cpu") for o in outputs]  # pylint: disable=expression-not-assigned


def run_reduce_scatter_errors() -> None:
  """Tests reduce-scatter functionality with invalid inputs."""
  world_size = dist.get_world_size()

  # Helps the test look nicer.
  def new_inputs():
    return [
        torch.zeros((2, 3), device="tpu", dtype=torch.float32)
        for _ in range(world_size)
    ]

  # Length of input tensors list must match world size.
  inputs = new_inputs()[0 : (world_size - 1)]  # Short by one.
  output = torch.zeros((2, 3), device="tpu")
  expected_msg = (
      "distributed.reduce_scatter(): expected 1 input tensor for each process,"
      f" got {world_size-1} input tensors and {world_size} processes"
  )
  with et.assert_raises_message(RuntimeError, tpu=expected_msg):
    torch.distributed.reduce_scatter(output, inputs)

  # Dtypes must match. This is validated in PyTorch layer.
  inputs = new_inputs()
  output = torch.zeros((2, 3), device="tpu", dtype=torch.bfloat16)
  expected_msg = (
      "Invalid usage of tensors with different dtypesFound torch.bfloat16 and "
      " torch.float32"
  )
  with et.assert_raises_message(ValueError, tpu=expected_msg):
    torch.distributed.reduce_scatter(output, inputs)

  # Output shape must match the input shape:
  inputs = new_inputs()
  output = torch.zeros((3, 3), device="tpu")  # Wrong shape.
  expected_msg = (
      "distributed.reduce_scatter(): output tensor shape [3, 3] must match"
      " input tensor shape [2, 3]"
  )
  with et.assert_raises_message(RuntimeError, tpu=expected_msg):
    torch.distributed.reduce_scatter(output, inputs)

  # Input tensors must have the same shape (torch_tpu-specific limitation):
  inputs = new_inputs()
  diff_idx = world_size - 1
  inputs[diff_idx] = torch.zeros(
      (3, 3), device="tpu"
  )  # One shape is different.
  output = torch.zeros((2, 3), device="tpu")
  with et.assert_raises_message(
      RuntimeError,
      tpu=f"""distributed.reduce_scatter(): failed to validate input tensors: expected all tensors to have the same shape, got [2, 3] at index 0 and [3, 3] at index {diff_idx}""",
  ):
    torch.distributed.reduce_scatter(output, inputs)

  # 64-bit dtypes only support sum and avg reduction ops:
  for dtype, ops in _UNSUPPORTED_64BIT_REDUCE_OPS:
    inputs = [
        torch.zeros((2, 3), device="tpu", dtype=dtype)
        for _ in range(world_size)
    ]
    output = torch.zeros((2, 3), device="tpu", dtype=dtype)
    dtype_name = str(dtype).removeprefix("torch.")
    for reduce_op in ops:
      op_name = reduce_op.name.lower()
      expected_64bit_msg = (
          f"distributed.reduce_scatter(): reduce op {op_name} is not supported"
          f" for {dtype_name} tensors; only sum and avg are supported for"
          " 64-bit dtypes"
      )
      with et.assert_raises_message(
          NotImplementedError, tpu=expected_64bit_msg
      ):
        torch.distributed.reduce_scatter(output, inputs, op=reduce_op)


def run_reduce_scatter_tensor_errors() -> None:
  """Tests reduce_scatter_tensor with invalid inputs."""
  world_size = dist.get_world_size()

  output = torch.zeros((3, 4, 5), device="tpu")
  input_invalid = torch.zeros((10, 4, 5), device="tpu")

  expected_msg = (
      "distributed.reduce_scatter_tensor(): expected the input tensor to be"
      f" either of shape [{world_size*3}, 4, 5] or of shape [{world_size}, 3,"
      " 4, 5], got [10, 4, 5]"
  )
  with et.assert_raises_message(RuntimeError, tpu=expected_msg):
    torch.distributed.reduce_scatter_tensor(output, input_invalid)

  for dtype, ops in _UNSUPPORTED_64BIT_REDUCE_OPS:
    output = torch.zeros((3, 4), device="tpu", dtype=dtype)
    input_tensor = torch.zeros((world_size * 3, 4), device="tpu", dtype=dtype)
    dtype_name = str(dtype).removeprefix("torch.")
    for reduce_op in ops:
      op_name = reduce_op.name.lower()
      expected_64bit_msg = (
          f"distributed.reduce_scatter_tensor(): reduce op {op_name} is not"
          f" supported for {dtype_name} tensors; only sum and avg are supported"
          " for 64-bit dtypes"
      )
      with et.assert_raises_message(
          NotImplementedError, tpu=expected_64bit_msg
      ):
        torch.distributed.reduce_scatter_tensor(
            output, input_tensor, op=reduce_op
        )


def run_gather_wrong_input_size() -> None:
  """Tests gather failure when input_tensors.size() != 1."""
  dst = 0
  pg = dist.group.WORLD
  opts = dist.GatherOptions()
  opts.rootRank = dst
  tensor = torch.zeros(2, device="tpu")
  expected_msg = "distributed.gather(): expected a single input tensor, got 2"
  with et.assert_raises_message(RuntimeError, tpu=expected_msg):
    pg.gather([[]], [tensor, tensor], opts)


def run_gather_wrong_output_list_size() -> None:
  """Tests gather failure when output_tensors.size() != 1 on root."""
  rank = dist.get_rank()
  dst = 0
  pg = dist.group.WORLD
  opts = dist.GatherOptions()
  opts.rootRank = dst
  tensor = torch.zeros(2, device="tpu")
  if rank == dst:
    expected_msg = (
        "distributed.gather(): expected a single list of output tensors on the"
        " root rank, got 0"
    )
    with et.assert_raises_message(RuntimeError, tpu=expected_msg):
      pg.gather([], [tensor], opts)
  # Intentionally do NOT call gather on non-dst ranks.
  # The rank-specific error will prevent the gather() from actually starting;
  # trying to gather() on non-dst ranks would deadlock.


def run_gather_wrong_output_tensor_count() -> None:
  """Tests gather failure when output_tensor_list.size() != world_size."""
  rank = dist.get_rank()
  world_size = dist.get_world_size()
  dst = 0
  tensor = torch.zeros(2, device="tpu")
  if rank == dst:
    gather_list = [torch.zeros(2, device="tpu") for _ in range(world_size - 1)]
    expected_msg = (
        "distributed.gather(): expected the number of output tensors on the"
        f" root rank to be equal to the group size, got {world_size - 1}"
        f" tensors and {world_size} processes"
    )
    with et.assert_raises_message(RuntimeError, tpu=expected_msg):
      torch.distributed.gather(tensor, gather_list=gather_list, dst=dst)
  # Intentionally do NOT call gather on non-dst ranks.
  # The rank-specific error will prevent the gather() from actually starting;
  # trying to gather() on non-dst ranks would deadlock.


def run_gather_mismatch_input_size() -> None:
  """Tests gather failure when input shape != output shape."""
  rank = dist.get_rank()
  world_size = dist.get_world_size()
  dst = 0
  tensor = torch.zeros(2, device="tpu")
  if rank == dst:
    gather_list = [torch.zeros(3, device="tpu") for _ in range(world_size)]
    expected_msg = (
        "distributed.gather(): input tensor shape must match output tensor"
        " shape"
    )
    with et.assert_raises_message(RuntimeError, tpu=expected_msg):
      torch.distributed.gather(tensor, gather_list=gather_list, dst=dst)
  # Intentionally do NOT call gather on non-dst ranks.
  # The rank-specific error will prevent the gather() from actually starting;
  # trying to gather() on non-dst ranks would deadlock.


def run_gather_non_uniform_output_shapes() -> None:
  """Tests gather failure when output tensors have different shapes."""
  rank = dist.get_rank()
  world_size = dist.get_world_size()
  dst = 0
  tensor = torch.zeros(2, device="tpu")
  if rank == dst:
    gather_list = [torch.zeros(2, device="tpu") for _ in range(world_size)]
    gather_list[1] = torch.zeros(3, device="tpu")
    with et.assert_raises_message(
        RuntimeError,
        tpu="""distributed.gather(): failed to validate output tensors on root rank: expected all tensors to have the same shape, got [2] at index 0 and [3] at index 1""",
    ):
      torch.distributed.gather(tensor, gather_list=gather_list, dst=dst)
  # Intentionally do NOT call gather on non-dst ranks.
  # The rank-specific error will prevent the gather() from actually starting;
  # trying to gather() on non-dst ranks would deadlock.


def run_gather_output_on_non_root() -> None:
  """Tests gather failure when output list is provided on non-root."""
  rank = dist.get_rank()
  world_size = dist.get_world_size()
  dst = 0
  pg = dist.group.WORLD
  opts = dist.GatherOptions()
  opts.rootRank = dst
  tensor = torch.zeros(2, device="tpu")
  if rank == dst:
    # Multiple output lists to fail on root as well.
    expected_msg = (
        "distributed.gather(): expected a single list of output tensors on the"
        " root rank, got 2"
    )
    gather_list = [torch.zeros(2, device="tpu") for _ in range(world_size)]
    with et.assert_raises_message(RuntimeError, tpu=expected_msg):
      pg.gather([gather_list, gather_list], [tensor], opts)
  else:
    expected_msg = (
        f"distributed.gather(): on non-root rank {rank} the list of output"
        " tensors must be empty"
    )
    gather_list = [torch.zeros(2, device="tpu") for _ in range(world_size)]
    with et.assert_raises_message(RuntimeError, tpu=expected_msg):
      pg.gather([gather_list], [tensor], opts)


def run_all_gather_wrong_num_tensors() -> None:
  world_size = dist.get_world_size()
  input_tensor = torch.ones((1, 2), dtype=torch.float32, device="tpu")
  output_tensors = [torch.empty((1, 2), dtype=torch.float32, device="tpu")]
  # This message comes from native PyTorch.
  expected_msg = re.compile(
      rf"distributed\.all_gather\(\): expected output tensor list to have one"
      rf" tensor per process, got 1 tensor and {world_size} processes.*"
  )
  with et.assert_raises_message(RuntimeError, tpu=expected_msg):
    dist.all_gather(output_tensors, input_tensor)


def run_all_gather_dispatch_failure() -> None:
  world_size = dist.get_world_size()
  input_tensor = torch.ones((1, 2), dtype=torch.float32, device="tpu")
  output_tensors = [
      torch.empty((1, 2), dtype=torch.float32, device="tpu")
      for _ in range(world_size)
  ]
  tt_testing.set_op_dispatch_failure(
      "distributed.all_gather", "forced dispatch failure"
  )
  try:
    expected_msg = re.compile(
        r"distributed\.all_gather\(\): forced dispatch failure.*"
    )
    with et.assert_raises_message(RuntimeError, tpu=expected_msg):
      dist.all_gather(output_tensors, input_tensor)
  finally:
    tt_testing.set_op_dispatch_failure("", "")


def run_scatter_wrong_number_inputs() -> None:
  """Runs scatter with number of inputs not equal to process group size."""
  rank = dist.get_rank()
  world_size = dist.get_world_size()
  num_inputs = world_size + 1
  assert num_inputs != world_size
  src_rank = 0
  size = 5
  output = torch.empty(size, device="tpu", dtype=torch.float32)
  if rank == src_rank:
    inputs = [
        torch.zeros(size, device="tpu", dtype=torch.float32)
        for _ in range(num_inputs)
    ]
    expected_msg = (
        "distributed.scatter(): expected the number of input tensors on the"
        f" root rank to be equal to the group size, got {num_inputs} tensors"
        f" and {world_size} processes"
    )
    with et.assert_raises_message(RuntimeError, tpu=expected_msg):
      dist.scatter(output, inputs, src=src_rank)
  # Intentionally do NOT call scatter on non-root ranks.
  # The root-rank validation error prevents scatter() from starting; calling
  # scatter() on non-root ranks would block waiting for the root rank.


def run_scatter_wrong_shape_output() -> None:
  """Runs scatter with differently-shaped input and output tensors."""
  input_shape = [2, 3]
  output_shape = [3, 3]
  rank = dist.get_rank()
  world_size = dist.get_world_size()
  assert input_shape != output_shape
  src_rank = 0
  output = torch.empty(output_shape, device="tpu", dtype=torch.float32)
  if rank == src_rank:
    inputs = [
        torch.zeros(input_shape, device="tpu", dtype=torch.float32)
        for _ in range(world_size)
    ]
    expected_msg = (
        "distributed.scatter(): expected output tensor shape to match input"
        f" tensor shape, got {output_shape} and {input_shape}"
    )
    with et.assert_raises_message(RuntimeError, tpu=expected_msg):
      dist.scatter(output, inputs, src=src_rank)
  # Intentionally do NOT call scatter on non-root ranks.


def run_scatter_mismatch_input_shapes() -> None:
  """Runs scatter with one input having a different shape than the others."""
  shape = [6, 2]
  mismatch_shape = [8, 6, 2]
  rank = dist.get_rank()
  world_size = dist.get_world_size()
  assert shape != mismatch_shape
  src_rank = 0
  output = torch.empty(shape, device="tpu", dtype=torch.float32)
  if rank == src_rank:
    inputs = [
        torch.zeros(shape, device="tpu", dtype=torch.float32)
        for _ in range(world_size)
    ]
    inputs[0] = torch.zeros(mismatch_shape, device="tpu", dtype=torch.float32)
    expected_msg = (
        "distributed.scatter(): failed to validate input tensors on root rank:"
        f" expected all tensors to have the same shape, got {mismatch_shape}"
        f" at index 0 and {shape} at index 1"
    )
    with et.assert_raises_message(RuntimeError, tpu=expected_msg):
      dist.scatter(output, inputs, src=src_rank)
  # Intentionally do NOT call scatter on non-root ranks.


def run_async_work_wait_timeout() -> None:
  """Tests that Work.wait(timeout) raises when the collective times out."""
  rank = dist.get_rank()
  store = dist.distributed_c10d._get_default_store()
  gate_key = "async_work_wait_timeout_rank0_checked"
  x = torch.ones((4,), dtype=torch.float32, device="tpu")
  dist.all_reduce(x, op=dist.ReduceOp.SUM, async_op=True).wait()
  torch.accelerator.synchronize()
  dist.barrier()

  if rank == 0:
    work = dist.all_reduce(x, op=dist.ReduceOp.SUM, async_op=True)
    try:
      with et.assert_raises_message(
          RuntimeError,
          tpu="""wait(): timed out waiting for collective after 10 ms""",
      ):
        work.wait(datetime.timedelta(milliseconds=10))
    finally:
      store.set(gate_key, "1")
  else:
    store.wait([gate_key])
    work = dist.all_reduce(x, op=dist.ReduceOp.SUM, async_op=True)

  work.wait()
  torch.accelerator.synchronize()
  # The collective has completed, so every rank has passed the gate.
  if rank == 0:
    store.delete_key(gate_key)


def run_async_work_tracks_collective_with_overwritten_result(
    spmd_safe: bool,
) -> None:
  """Tests that overwriting its result does not retarget a deferred Work."""
  rank = dist.get_rank()
  store = dist.distributed_c10d._get_default_store()
  gate_key = f"async_work_overwritten_result_rank0_checked:{spmd_safe}"

  def issue_and_overwrite(t: torch.Tensor) -> dist.Work:
    work = dist.all_reduce(t, op=dist.ReduceOp.SUM, async_op=True)
    t.copy_(torch.zeros((4,)), non_blocking=True)
    return work

  if spmd_safe:
    issue_and_overwrite = torch.tpu.distributed.spmd_safe(issue_and_overwrite)
  x = torch.full((4,), float(rank), device="tpu")
  with execution_mode.set_eager_mode(execution_mode.EagerMode.DEFER_AND_FUSE):
    # Ranks > 0 hold off issuing, so the collective cannot complete on rank 0.
    if rank != 0:
      store.wait([gate_key])
    work = issue_and_overwrite(x)
    if rank == 0:
      try:
        with et.assert_raises_message(
            RuntimeError,
            tpu="""wait(): timed out waiting for collective after 10 ms""",
        ):
          work.wait(datetime.timedelta(milliseconds=10))
        completed_before_peers = work.is_completed()
      finally:
        store.set(gate_key, "1")
      assert not completed_before_peers, "is_completed() was True too early"
    assert work.wait(datetime.timedelta(seconds=60))
  # The collective has completed, so every rank has passed the gate.
  if rank == 0:
    store.delete_key(gate_key)
  utils.assert_close(x.cpu(), torch.zeros((4,)))


def run_async_work_reports_failure() -> None:
  """Tests that the Work of a collective over a failed input reports it."""
  err_stream = torch.tpu.Stream()
  with torch.tpu.stream(err_stream):
    # Fails to compile (compile-time OOM: 4 PiB of HBM).
    bad = torch.ones((1024,) * 5, device="tpu")
    with et.assert_raises_message(
        torch.OutOfMemoryError,
        tpu="""the TPU ran out of memory while allocating tensor float32[1024, 1024, 1024, 1024, 1024]""",
    ):
      err_stream.synchronize()
    x = bad[0, 0, 0, 0, :4] + 1.0
    work = dist.all_reduce(x, op=dist.ReduceOp.SUM, async_op=True)
    stream_failure = err_stream.record_event()
    deadline = time.monotonic() + 60
    while not work.is_completed() and time.monotonic() < deadline:
      time.sleep(0.001)
    assert work.is_completed(), "failed Work did not report is_completed()"
    assert not work.is_success(), "failed Work reported is_success()"
    if _WORK_EXCEPTION_IS_BOUND:
      exc = work.exception()
      assert isinstance(exc, torch.OutOfMemoryError), type(exc)
      assert (
          "the TPU ran out of memory while allocating tensor float32[4]" in str(
              exc
          )
      ), str(
          exc
      )
    with et.assert_raises_message(
        torch.OutOfMemoryError,
        tpu="""the TPU ran out of memory while allocating tensor float32[4]""",
    ):
      work.wait()
  with et.assert_raises_message(
      torch.OutOfMemoryError,
      tpu="""the TPU ran out of memory while allocating tensor float32[4]""",
  ):
    work.wait()
  # The event took the failure of the stream, which is clean afterwards.
  with et.assert_raises_message(
      RuntimeError,
      tpu="""the TPU ran out of memory while allocating tensor float32[4]""",
  ):
    stream_failure.synchronize()
  err_stream.synchronize()


def run_async_work_queried_during_fx_trace() -> None:
  """Tests querying the Work of a fused collective during an FX trace."""
  world_size = dist.get_world_size()
  rank = dist.get_rank()

  @torch.tpu.distributed.spmd_safe
  def _issue_spmd_safe_async(t: torch.Tensor) -> dist.Work:
    return dist.all_reduce(t, op=dist.ReduceOp.SUM, async_op=True)

  with execution_mode.set_eager_mode(execution_mode.EagerMode.DEFER_AND_FUSE):
    s = torch.full((4,), float(rank), device="tpu")
    work = _issue_spmd_safe_async(s)
    # Nothing can be materialized here, so the collective cannot start.
    with execution_mode.set_eager_mode(
        execution_mode.EagerMode._INTERNAL_COMPILE_FX_GRAPH
    ):
      completed_in_trace = work.is_completed()
      with et.assert_raises_message(
          RuntimeError,
          tpu="""wait(): cannot materialize tensors during an FX trace.
Data-dependent ops must have graph breaks inserted in the FX graph before tracing""",
      ):
        work.wait(datetime.timedelta(seconds=1))
    assert not completed_in_trace, "is_completed() was True during the trace"
    assert work.wait(datetime.timedelta(seconds=60))
    assert work.is_completed() and work.is_success()
  utils.assert_close(s.cpu(), torch.full((4,), float(sum(range(world_size)))))


def run_async_work_reports_failure_of_its_stream() -> None:
  """Tests a deferred Work that tracks its stream, which has a failed op."""
  world_size = dist.get_world_size()
  rank = dist.get_rank()
  err_stream = torch.tpu.Stream()
  with torch.tpu.stream(err_stream):
    # Fails to compile (compile-time OOM: 4 PiB of HBM); start it on its own.
    with execution_mode.set_eager_mode(execution_mode.EagerMode.DEFER_NEVER):
      bad = torch.ones((1024,) * 5, device="tpu")
    with execution_mode.set_eager_mode(execution_mode.EagerMode.DEFER_AND_FUSE):
      t = torch.full((4,), float(rank), device="tpu")
      work = dist.all_reduce(t, op=dist.ReduceOp.SUM, async_op=True)
      # No tensor holds the collective's result now: the Work tracks the stream.
      t.add_(1.0)
      with et.assert_raises_message(
          torch.OutOfMemoryError,
          tpu="""the TPU ran out of memory while allocating tensor float32[1024, 1024, 1024, 1024, 1024]""",
      ):
        work.wait(datetime.timedelta(seconds=60))
      assert work.is_completed(), "failed Work did not report is_completed()"
      assert not work.is_success(), "failed Work reported is_success()"
      if _WORK_EXCEPTION_IS_BOUND:
        exc = work.exception()
        assert isinstance(exc, torch.OutOfMemoryError), type(exc)
        assert (
            "the TPU ran out of memory while allocating tensor"
            " float32[1024, 1024, 1024, 1024, 1024]"
            in str(exc)
        ), str(exc)
      barrier_work = dist.barrier(async_op=True)
      barrier_work.result()[0].zero_()
      with et.assert_raises_message(
          torch.OutOfMemoryError,
          tpu="""the TPU ran out of memory while allocating tensor float32[1024, 1024, 1024, 1024, 1024]""",
      ):
        barrier_work.wait()
    # The stream still reports the failure that its Work reported.
    with et.assert_raises_message(
        RuntimeError,
        tpu="""the TPU ran out of memory while allocating tensor float32[1024, 1024, 1024, 1024, 1024]""",
    ):
      torch.accelerator.synchronize()
    torch.accelerator.synchronize()
  del bad
  utils.assert_close(
      t.cpu(), torch.full((4,), float(sum(range(world_size))) + 1.0)
  )


def run_collective_validation_errors() -> None:
  """Runs synchronous collective input validation error checks."""
  run_all_reduce_error()
  run_all_gather_tensor_wrong_number_output_dimensions()
  run_all_gather_tensor_wrong_concat_dimension()
  run_all_gather_tensor_wrong_stack_dimension()
  run_all_gather_tensor_stack_mismatched_dim()
  run_all_gather_tensor_concat_mismatched_dim()
  run_all_gather_tensor_wrong_scalar_dimension()
  run_all_gather_uneven_output_sizes()
  run_all_gather_mismatch_input_size()
  run_all_gather_mismatch_dtype()
  run_all_gather_wrong_num_tensors()
  run_all_gather_dispatch_failure()
  run_reduce_scatter_errors()
  run_reduce_scatter_tensor_errors()
  run_gather_wrong_input_size()
  run_gather_wrong_output_list_size()
  run_gather_wrong_output_tensor_count()
  run_gather_mismatch_input_size()
  run_gather_non_uniform_output_shapes()
  run_gather_output_on_non_root()
  run_scatter_wrong_number_inputs()
  run_scatter_wrong_shape_output()
  run_scatter_mismatch_input_shapes()
  run_process_group_validation_errors()


def run_process_group_validation_errors() -> None:
  """Tests ProcessGroupTpu input validation errors across collectives."""
  rank = dist.get_rank()
  world_size = dist.get_world_size()
  pg = dist.group.WORLD
  x = torch.ones(2, device="tpu", dtype=torch.float32)

  with et.assert_raises_message(
      NotImplementedError,
      tpu="""distributed.all_reduce(): expected a single tensor, got 2""",
  ):
    pg.allreduce([x, x], dist.AllreduceOptions())

  with et.assert_raises_message(
      RuntimeError,
      tpu="""distributed.broadcast(): expected a single tensor, got 2""",
  ):
    pg.broadcast([x, x], dist.BroadcastOptions())

  bad_bcast_opts = dist.BroadcastOptions()
  bad_bcast_opts.rootRank = world_size
  with et.assert_raises_message(
      RuntimeError,
      tpu=f"""distributed.broadcast(): expected root rank in [0, {world_size}), got {world_size}""",
  ):
    pg.broadcast([x], bad_bcast_opts)

  @torch.tpu.distributed.spmd_safe
  def _spmd_broadcast_dynamic(dim: int) -> None:
    with execution_mode.set_eager_mode(execution_mode.EagerMode.DEFER_AND_FUSE):
      dyn_x = torch.ones((2, 4), dtype=torch.float32, device="tpu")
      dynamism.mark_dynamic(dyn_x, dim, 2, 8)
      dist.broadcast(dyn_x, src=0)
      dyn_x.cpu()

  for dyn_dim in (0, 1):
    with et.assert_raises_message(
        RuntimeError,
        tpu="""distributed.broadcast(): expected static tensor shape for broadcast, got dynamic shape""",
    ):
      _spmd_broadcast_dynamic(dyn_dim)

  fp4_0d = (
      torch.tensor([0x11], dtype=torch.uint8)
      .view(torch.float4_e2m1fn_x2)
      .to("tpu")
      .squeeze(0)
  )

  @torch.tpu.distributed.spmd_safe
  def _spmd_broadcast_tensor(t: torch.Tensor) -> None:
    dist.broadcast(t, src=0)

  with et.assert_raises_message(
      RuntimeError,
      tpu="""distributed.broadcast(): expected float4_e2m1fn_x2 tensors to be at least 1D, got 0D""",
  ):
    _spmd_broadcast_tensor(fp4_0d)

  with et.assert_raises_message(
      RuntimeError,
      tpu="""distributed.all_gather_into_tensor(): expected inputs and outputs to have the same size, got 2 vs 1""",
  ):
    pg.allgather_into_tensor_coalesced([x], [x, x])

  scatter_opts = dist.ScatterOptions()
  scatter_opts.rootRank = 0
  with et.assert_raises_message(
      RuntimeError,
      tpu="""distributed.scatter(): expected a single output tensor, got 2""",
  ):
    pg.scatter([x, x], [[]], scatter_opts)

  if rank == 0:
    with et.assert_raises_message(
        RuntimeError,
        tpu="""distributed.scatter(): expected a single list of input tensors on the root rank, got 0""",
    ):
      pg.scatter([x], [], scatter_opts)
  else:
    with et.assert_raises_message(
        RuntimeError,
        tpu=f"""distributed.scatter(): on non-root rank {rank} the list of input tensors must be empty""",
    ):
      pg.scatter([x], [[x] * world_size], scatter_opts)

  with et.assert_raises_message(
      NotImplementedError,
      tpu="""distributed.reduce_scatter(): expected a single input tensor list, got 0""",
  ):
    pg.reduce_scatter([x], [], dist.ReduceScatterOptions())

  with et.assert_raises_message(
      NotImplementedError,
      tpu="""distributed.reduce_scatter(): expected a single output tensor list, got 2""",
  ):
    pg.reduce_scatter([x, x], [[x] * world_size], dist.ReduceScatterOptions())

  with et.assert_raises_message(
      RuntimeError,
      tpu="""distributed.reduce_scatter_tensor_coalesced(): expected inputs and outputs to have the same size, got 2 vs 1""",
  ):
    pg.reduce_scatter_tensor_coalesced([x], [x, x], dist.ReduceScatterOptions())

  barrier_device_ids_opts = dist.BarrierOptions()
  barrier_device_ids_opts.device_ids = [1]
  backend = (
      dist.get_backend_impl(device=torch.device("tpu:0"))
      if hasattr(dist, "get_backend_impl")
      else pg._get_backend(torch.device("tpu:0"))  # pylint: disable=protected-access
  )
  with et.assert_raises_message(
      NotImplementedError,
      tpu="""distributed.barrier(): expected device_ids in barrier options to be empty or [0], got [1]""",
  ):
    backend.barrier(barrier_device_ids_opts)

  barrier_timeout_opts = dist.BarrierOptions()
  barrier_timeout_opts.timeout = datetime.timedelta(seconds=1)
  with et.assert_raises_message(
      NotImplementedError,
      tpu="""distributed.barrier(): expected timeout in barrier options to be unset, got 1000 ms""",
  ):
    backend.barrier(barrier_timeout_opts)

  barrier_device_opts = dist.BarrierOptions()
  barrier_device_opts.device = torch.device("tpu:0")
  with et.assert_raises_message(
      NotImplementedError,
      tpu="""distributed.barrier(): expected device in barrier options to be unset, got 'tpu:0'""",
  ):
    backend.barrier(barrier_device_opts)

  fp4_0d = (
      torch.tensor([0x11], dtype=torch.uint8)
      .view(torch.float4_e2m1fn_x2)
      .to("tpu")
      .squeeze(0)
  )
  with et.assert_raises_message(
      RuntimeError,
      tpu="""recv(): expected float4_e2m1fn_x2 tensors to be at least 1D, got 0D""",
  ):
    dist.recv(fp4_0d, src=(rank + 1) % world_size)

  fp4_strided = torch.zeros((4,), dtype=torch.uint8, device="tpu").view(
      torch.float4_e2m1fn_x2
  )[::2]
  with et.assert_raises_message(
      RuntimeError,
      tpu="""recv(): expected packed dimension to be contiguous (stride 1) for float4_e2m1fn_x2 view, got strides [2]""",
  ):
    dist.recv(fp4_strided, src=(rank + 1) % world_size)


def run_conflicting_device_assignments_error() -> None:
  """Tests that compatible tiled subgroups fuse cleanly while conflicting device assignments fail."""
  rank = dist.get_rank()
  world_size = dist.get_world_size()
  half = world_size // 2

  low = dist.new_group(ranks=list(range(half)))
  high = dist.new_group(ranks=list(range(half, world_size)))
  subgroup = low if rank < half else high

  @torch.compile(backend="tpu", fullgraph=True)
  @torch.tpu.distributed.spmd_safe
  def compatible_tiled_fn(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    dist.all_reduce(a)
    dist.all_reduce(b, group=subgroup)
    return a + b

  x = torch.ones(4, device="tpu")
  y = torch.ones(4, device="tpu")
  res = compatible_tiled_fn(x, y).cpu()
  expected = torch.full((4,), float(world_size + half), dtype=torch.float32)
  utils.assert_close(res, expected)

  mesh1 = torch.tpu.pallas.get_pallas_mesh(axis_names=("x",))
  mesh2 = jax.sharding.Mesh(mesh1.devices[::-1], axis_names=mesh1.axis_names)

  def add_one(x: jax.Array) -> jax.Array:
    return x + 1.0

  kernel1 = pallas.jax_op(
      "custom::k1",
      add_one,
      mesh=mesh1,
      input_partition_specs=[P("x")],
      output_partition_specs=[P("x")],
  )
  kernel2 = pallas.jax_op(
      "custom::k2",
      add_one,
      mesh=mesh2,
      input_partition_specs=[P("x")],
      output_partition_specs=[P("x")],
  )

  @torch.compile(backend="tpu", fullgraph=True)
  @torch.tpu.distributed.spmd_safe
  def conflicting_fn(a: torch.Tensor) -> torch.Tensor:
    dist.all_reduce(a)
    return kernel2(kernel1(a))

  expected_msg = re.compile(
      r".*expected Pallas kernels and scans in the same program to have the"
      r" same device assignment, got .*",
      re.DOTALL,
  )
  with et.assert_raises_message(RuntimeError, tpu=expected_msg):
    _ = conflicting_fn(x).cpu()

  # Mirror conflicting Pallas meshes across while_loop cond_fn and body_fn.
  while_k1 = pallas.jax_op(
      "custom::while_k1",
      add_one,
      mesh=mesh1,
      input_partition_specs=[P()],
      output_partition_specs=[P()],
  )
  while_k2 = pallas.jax_op(
      "custom::while_k2",
      add_one,
      mesh=mesh2,
      input_partition_specs=[P()],
      output_partition_specs=[P()],
  )

  @torch.tpu.distributed.spmd_safe
  def while_loop_conflict_fn(step0: torch.Tensor, a: torch.Tensor):
    return torch.while_loop(
        lambda s, v: torch.all(while_k1(v) > 0.0) & (s < 1),
        lambda s, v: (s + 1, while_k2(v)),
        (step0, a),
    )

  while_conflict_msg = re.compile(
      r".*failed to reconcile cond_fn device assignment \[.*\] with"
      r" body_fn device assignment \[.*\]: .*expected Pallas kernels and"
      r" scans in the same program to have the same device assignment.*",
      re.DOTALL,
  )
  step0 = torch.tensor(0, dtype=torch.int32, device="tpu")
  with execution_mode.set_eager_mode(execution_mode.EagerMode.DEFER_NEVER):
    with et.assert_raises_message(RuntimeError, tpu=while_conflict_msg):
      _ = while_loop_conflict_fn(step0, x)

  compiled_while_conflict = torch.compile(
      while_loop_conflict_fn, backend="tpu", fullgraph=True, dynamic=False
  )
  with et.assert_raises_message(RuntimeError, tpu=while_conflict_msg):
    _ = compiled_while_conflict(step0, x)

def run_all_to_all_single_dtype_error() -> None:
  input_tensor = torch.ones((1, 2), dtype=torch.float64, device="tpu")
  output_tensor = torch.empty((1, 2), dtype=torch.int64, device="tpu")
  # This message comes from native PyTorch.
  expected_msg = re.compile("Invalid usage of tensors with different dtypes.*")
  with et.assert_raises_message(ValueError, tpu=expected_msg):
    torch.distributed.all_to_all_single(output_tensor, input_tensor)


def run_all_to_all_single_invalid_tensor_size_error() -> None:
  world_size = dist.get_world_size()
  input_tensor = torch.ones((1, 2), dtype=torch.int64, device="tpu")
  output_tensor = torch.empty((1, 2), dtype=torch.int64, device="tpu")
  expected_msg = (
      "distributed.all_to_all_single(): expected tensor first dimension to be "
      f"divisible by process group size, got 1 is not divisible by {world_size}"
  )
  with et.assert_raises_message(RuntimeError, tpu=expected_msg):
    torch.distributed.all_to_all_single(output_tensor, input_tensor)


def run_all_to_all_single_invalid_split_sizes_size_error() -> None:
  world_size = dist.get_world_size()
  input_tensor = torch.ones((world_size, 2), dtype=torch.int64, device="tpu")
  output_tensor = torch.empty((world_size, 2), dtype=torch.int64, device="tpu")
  input_split_sizes = [2] * (world_size + 1)
  output_split_sizes = [1] * world_size
  expected_msg = (
      "distributed.all_to_all_single(): expected split sizes to have the same "
      f"size as process group size, got {world_size + 1} for split sizes and"
      f" {world_size} for process group size"
  )
  with et.assert_raises_message(RuntimeError, tpu=expected_msg):
    torch.distributed.all_to_all_single(
        output_tensor, input_tensor, output_split_sizes, input_split_sizes
    )


def run_all_to_all_single_invalid_split_sizes_sum_error() -> None:
  world_size = dist.get_world_size()
  input_tensor = torch.ones((world_size, 2), dtype=torch.int64, device="tpu")
  output_tensor = torch.empty((world_size, 2), dtype=torch.int64, device="tpu")
  input_split_sizes = [1, 3] + [1] * (world_size - 2)
  output_split_sizes = [1] * world_size
  expected_msg = (
      "distributed.all_to_all_single(): expected split sizes sum to be equal to"
      f" tensor first dimension, got {world_size + 2} for split sizes sum and"
      f" {world_size} for tensor shape [{world_size}, 2] dim 0"
  )
  with et.assert_raises_message(RuntimeError, tpu=expected_msg):
    torch.distributed.all_to_all_single(
        output_tensor, input_tensor, output_split_sizes, input_split_sizes
    )


def run_all_to_all_single_uneven_trailing_dims_mismatch_error() -> None:
  world_size = dist.get_world_size()
  total_rows = world_size + 2
  input_tensor = torch.ones((total_rows, 4), dtype=torch.float32, device="tpu")
  output_tensor = torch.empty(
      (total_rows, 8), dtype=torch.float32, device="tpu"
  )
  input_split_sizes = [2] + [1] * (world_size - 2) + [2]
  output_split_sizes = [1, 2] + [1] * (world_size - 4) + [2, 1]
  expected_msg = (
      "distributed.all_to_all_single(): expected trailing dimensions of input"
      f" and output to match, got [{total_rows}, 4] and [{total_rows}, 8]"
  )
  with et.assert_raises_message(RuntimeError, tpu=expected_msg):
    torch.distributed.all_to_all_single(
        output_tensor, input_tensor, output_split_sizes, input_split_sizes
    )


def run_all_to_all_single_uneven_dim_count_mismatch_error() -> None:
  world_size = dist.get_world_size()
  total_rows = world_size + 2
  input_tensor = torch.ones((total_rows, 4), dtype=torch.float32, device="tpu")
  output_tensor = torch.empty(total_rows, dtype=torch.float32, device="tpu")
  input_split_sizes = [2] + [1] * (world_size - 2) + [2]
  output_split_sizes = [1, 2] + [1] * (world_size - 4) + [2, 1]
  expected_msg = (
      "distributed.all_to_all_single(): expected input and output tensors to"
      " have the same number of dimensions, got 2 and 1"
  )
  with et.assert_raises_message(RuntimeError, tpu=expected_msg):
    torch.distributed.all_to_all_single(
        output_tensor, input_tensor, output_split_sizes, input_split_sizes
    )


def run_all_to_all_single_negative_split_size_error() -> None:
  world_size = dist.get_world_size()
  input_tensor = torch.ones((world_size, 2), dtype=torch.float32, device="tpu")
  output_tensor = torch.empty(
      (world_size, 2), dtype=torch.float32, device="tpu"
  )
  input_split_sizes = [-1, 3] + [1] * (world_size - 2)
  output_split_sizes = [1] * world_size
  expected_msg = (
      "distributed.all_to_all_single(): expected split sizes to be >= 0, got -1"
  )
  with et.assert_raises_message(RuntimeError, tpu=expected_msg):
    torch.distributed.all_to_all_single(
        output_tensor, input_tensor, output_split_sizes, input_split_sizes
    )


def run_all_to_all_single_send_recv_mismatch_error() -> None:
  world_size = dist.get_world_size()
  input_tensor = torch.ones(
      (world_size + 1, 2), dtype=torch.float32, device="tpu"
  )
  output_tensor = torch.empty(
      (world_size + 2, 2), dtype=torch.float32, device="tpu"
  )
  input_split_sizes = [2] + [1] * (world_size - 1)
  output_split_sizes = [2, 2] + [1] * (world_size - 2)
  expected_msg = re.compile(
      ".*send and recv slice size mismatch between rank.*"
  )
  with et.assert_raises_message(RuntimeError, tpu=expected_msg):
    torch.distributed.all_to_all_single(
        output_tensor, input_tensor, output_split_sizes, input_split_sizes
    )


def run_all_to_all_single_asymmetric_cross_rank_buffer_error() -> None:
  rank = dist.get_rank()
  world_size = dist.get_world_size()
  if rank == 0:
    local_size = world_size + 1
    input_split_sizes = [2] + [1] * (world_size - 1)
    output_split_sizes = [2] + [1] * (world_size - 1)
  else:
    local_size = world_size + 2
    input_split_sizes = [2, 2] + [1] * (world_size - 2)
    output_split_sizes = [2, 2] + [1] * (world_size - 2)
  input_tensor = torch.ones((local_size, 2), dtype=torch.float32, device="tpu")
  output_tensor = torch.empty(
      (local_size, 2), dtype=torch.float32, device="tpu"
  )
  expected_msg = re.compile(
      ".*asymmetric .*buffer sizes across ranks are not supported on TPU.*"
  )
  with et.assert_raises_message(RuntimeError, tpu=expected_msg):
    torch.distributed.all_to_all_single(
        output_tensor, input_tensor, output_split_sizes, input_split_sizes
    )


def run_all_to_all_single_asymmetric_cross_rank_output_buffer_error() -> None:
  """Keeps input buffers symmetric so the output buffer check is reached."""
  rank = dist.get_rank()
  world_size = dist.get_world_size()
  # Every rank allocates the same input capacity (world_size + 1), so the input
  # buffer check passes and validation proceeds to the output buffer check.
  input_split_sizes = [2] + [1] * (world_size - 1)
  if rank == 0:
    output_split_sizes = [2] + [1] * (world_size - 1)
  else:
    output_split_sizes = [3] + [1] * (world_size - 1)
  input_tensor = torch.ones(
      (sum(input_split_sizes), 2), dtype=torch.float32, device="tpu"
  )
  output_tensor = torch.empty(
      (sum(output_split_sizes), 2), dtype=torch.float32, device="tpu"
  )
  expected_msg = re.compile(
      ".*asymmetric output buffer sizes across ranks are not supported on TPU.*"
  )
  with et.assert_raises_message(RuntimeError, tpu=expected_msg):
    torch.distributed.all_to_all_single(
        output_tensor, input_tensor, output_split_sizes, input_split_sizes
    )


def run_all_to_all_single_errors() -> None:
  run_all_to_all_single_send_recv_mismatch_error()
  run_all_to_all_single_asymmetric_cross_rank_buffer_error()
  run_all_to_all_single_asymmetric_cross_rank_output_buffer_error()
  run_all_to_all_single_negative_split_size_error()
  run_all_to_all_single_dtype_error()
  run_all_to_all_single_invalid_tensor_size_error()
  run_all_to_all_single_invalid_split_sizes_size_error()
  run_all_to_all_single_invalid_split_sizes_sum_error()
  run_all_to_all_single_uneven_trailing_dims_mismatch_error()
  run_all_to_all_single_uneven_dim_count_mismatch_error()
  run_all_to_all_single_equal_splits_shape_mismatch_error()


def run_all_to_all_single_equal_splits_shape_mismatch_error() -> None:
  world_size = dist.get_world_size()
  input_tensor = torch.ones(world_size, dtype=torch.float32, device="tpu")
  output_tensor = torch.empty(world_size * 2, dtype=torch.float32, device="tpu")
  expected_msg = (
      "distributed.all_to_all_single(): expected shape of input and output to"
      f" be the same for equal splits, got [{world_size}] vs"
      f" [{world_size * 2}]"
  )
  with et.assert_raises_message(RuntimeError, tpu=expected_msg):
    torch.distributed.all_to_all_single(output_tensor, input_tensor)


def run_all_to_all_unequal_tensor_list_size_error() -> None:
  world_size = dist.get_world_size()
  device = "tpu"
  input_tensors = [
      torch.ones(1, device=device, dtype=torch.int64) for _ in range(world_size)
  ]
  output_tensors = [
      torch.ones(1, device=device, dtype=torch.int64)
      for _ in range(world_size + 1)
  ]
  expected_msg = (
      "distributed.all_to_all(): expected output and input tensors to have the"
      f" same number of tensors, got {world_size + 1} for output and"
      f" {world_size} for input"
  )
  with et.assert_raises_message(RuntimeError, tpu=expected_msg):
    torch.distributed.all_to_all(output_tensors, input_tensors)


def run_all_to_all_wrong_num_input_tensors_error() -> None:
  world_size = dist.get_world_size()
  device = "tpu"
  input_tensors = [
      torch.ones(1, device=device, dtype=torch.int64)
      for _ in range(world_size + 1)
  ]
  output_tensors = [
      torch.ones(1, device=device, dtype=torch.int64)
      for _ in range(world_size + 1)
  ]
  expected_msg = (
      "distributed.all_to_all(): expected input tensors to have the same"
      f" number of tensors as the process group size, got {world_size + 1} for"
      f" input and {world_size} for process group size"
  )
  with et.assert_raises_message(RuntimeError, tpu=expected_msg):
    torch.distributed.all_to_all(output_tensors, input_tensors)


def run_all_to_all_unequal_input_tensor_trailing_dims_error() -> None:
  world_size = dist.get_world_size()
  device = "tpu"
  input_tensors = [
      torch.ones((1, 2), device=device, dtype=torch.int64)
      for _ in range(world_size)
  ]
  input_tensors[1] = torch.ones((1, 4), device=device, dtype=torch.int64)
  output_tensors = [
      torch.ones((1, 2), device=device, dtype=torch.int64)
      for _ in range(world_size)
  ]
  expected_msg = (
      "distributed.all_to_all(): expected trailing dimensions of input tensors"
      " to match, got [1, 4] and [1, 2]"
  )
  with et.assert_raises_message(RuntimeError, tpu=expected_msg):
    torch.distributed.all_to_all(output_tensors, input_tensors)


def run_all_to_all_unequal_output_tensor_trailing_dims_error() -> None:
  world_size = dist.get_world_size()
  device = "tpu"
  input_tensors = [
      torch.ones((1, 2), device=device, dtype=torch.int64)
      for _ in range(world_size)
  ]
  output_tensors = [
      torch.ones((1, 2), device=device, dtype=torch.int64)
      for _ in range(world_size)
  ]
  output_tensors[0] = torch.ones((1, 4), device=device, dtype=torch.int64)
  expected_msg = (
      "distributed.all_to_all(): expected trailing dimensions of output"
      " tensors to match, got [1, 4] and [1, 2]"
  )
  with et.assert_raises_message(RuntimeError, tpu=expected_msg):
    torch.distributed.all_to_all(output_tensors, input_tensors)


def run_all_to_all_dim_count_mismatch_error() -> None:
  world_size = dist.get_world_size()
  device = "tpu"
  input_tensors = [
      torch.ones(1, device=device, dtype=torch.int64) for _ in range(world_size)
  ]
  input_tensors[1] = torch.ones((1, 2), device=device, dtype=torch.int64)
  output_tensors = [
      torch.ones(1, device=device, dtype=torch.int64) for _ in range(world_size)
  ]
  expected_msg = (
      "distributed.all_to_all(): expected all input tensors to have the same"
      " number of dimensions, got 2 vs 1"
  )
  with et.assert_raises_message(RuntimeError, tpu=expected_msg):
    torch.distributed.all_to_all(output_tensors, input_tensors)


def run_all_to_all_dtype_mismatch_error() -> None:
  world_size = dist.get_world_size()
  device = "tpu"
  input_tensors = [
      torch.ones(1, device=device, dtype=torch.int64) for _ in range(world_size)
  ]
  input_tensors[1] = torch.ones(1, device=device, dtype=torch.float32)
  output_tensors = [
      torch.ones(1, device=device, dtype=torch.int64) for _ in range(world_size)
  ]
  expected_msg = re.compile("Invalid usage of tensors with different dtypes.*")
  with et.assert_raises_message(ValueError, tpu=expected_msg):
    torch.distributed.all_to_all(output_tensors, input_tensors)


def run_all_to_all_errors() -> None:
  run_all_to_all_unequal_tensor_list_size_error()
  run_all_to_all_wrong_num_input_tensors_error()
  run_all_to_all_unequal_input_tensor_trailing_dims_error()
  run_all_to_all_unequal_output_tensor_trailing_dims_error()
  run_all_to_all_dim_count_mismatch_error()
  run_all_to_all_dtype_mismatch_error()
  run_all_to_all_pg_dtype_and_output_dim_errors()


def run_all_to_all_pg_dtype_and_output_dim_errors() -> None:
  world_size = dist.get_world_size()
  pg = dist.group.WORLD
  device = "tpu"

  input_tensors = [
      torch.ones(1, device=device, dtype=torch.int64) for _ in range(world_size)
  ]
  input_tensors[1] = torch.ones(1, device=device, dtype=torch.float32)
  output_tensors = [
      torch.ones(1, device=device, dtype=torch.int64) for _ in range(world_size)
  ]
  with et.assert_raises_message(
      RuntimeError,
      tpu="""distributed.all_to_all(): expected all input tensors to have the same dtype, got float32 vs int64""",
  ):
    pg.alltoall(output_tensors, input_tensors, dist.AllToAllOptions())

  input_tensors = [
      torch.ones(1, device=device, dtype=torch.int64) for _ in range(world_size)
  ]
  output_tensors = [
      torch.ones(1, device=device, dtype=torch.float32)
      for _ in range(world_size)
  ]
  with et.assert_raises_message(
      RuntimeError,
      tpu="""distributed.all_to_all(): expected all output tensors to have the same dtype, got float32 vs int64""",
  ):
    pg.alltoall(output_tensors, input_tensors, dist.AllToAllOptions())

  output_tensors = [
      torch.ones(1, device=device, dtype=torch.int64) for _ in range(world_size)
  ]
  output_tensors[0] = torch.ones((1, 2), device=device, dtype=torch.int64)
  with et.assert_raises_message(
      RuntimeError,
      tpu="""distributed.all_to_all(): expected all output tensors to have the same number of dimensions, got 2 vs 1""",
  ):
    torch.distributed.all_to_all(output_tensors, input_tensors)


def _make_ragged_all_to_all_metadata(
    world_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
  """Builds valid uniform offsets and slice sizes for ragged_all_to_all."""
  offsets = torch.arange(world_size, dtype=torch.int32).tpu()
  sizes = torch.ones(world_size, dtype=torch.int32).tpu()
  return offsets, sizes, offsets, sizes


def run_ragged_all_to_all_dim_count_mismatch_error() -> None:
  world_size = dist.get_world_size()
  input_offsets, send_sizes, output_offsets, recv_sizes = (
      _make_ragged_all_to_all_metadata(world_size)
  )
  operand = torch.ones(world_size, dtype=torch.float32, device="tpu")
  output = torch.zeros((world_size, 2), dtype=torch.float32, device="tpu")
  expected_msg = re.compile(
      ".*expected operand and output to have the same number of dimensions.*"
  )
  with et.assert_raises_message(RuntimeError, tpu=expected_msg):
    torch.tpu.ops.ragged_all_to_all(
        operand,
        output,
        input_offsets,
        send_sizes,
        output_offsets,
        recv_sizes,
        dist.group.WORLD.group_name,
    )


def run_ragged_all_to_all_trailing_dims_mismatch_error() -> None:
  world_size = dist.get_world_size()
  input_offsets, send_sizes, output_offsets, recv_sizes = (
      _make_ragged_all_to_all_metadata(world_size)
  )
  operand = torch.ones((world_size, 2), dtype=torch.float32, device="tpu")
  output = torch.zeros((world_size, 3), dtype=torch.float32, device="tpu")
  expected_msg = re.compile(
      ".*expected trailing dimensions of operand and output to match.*"
  )
  with et.assert_raises_message(RuntimeError, tpu=expected_msg):
    torch.tpu.ops.ragged_all_to_all(
        operand,
        output,
        input_offsets,
        send_sizes,
        output_offsets,
        recv_sizes,
        dist.group.WORLD.group_name,
    )


def run_ragged_all_to_all_dtype_mismatch_error() -> None:
  world_size = dist.get_world_size()
  input_offsets, send_sizes, output_offsets, recv_sizes = (
      _make_ragged_all_to_all_metadata(world_size)
  )
  operand = torch.ones((world_size, 2), dtype=torch.float32, device="tpu")
  output = torch.zeros((world_size, 2), dtype=torch.bfloat16, device="tpu")
  expected_msg = re.compile(
      ".*expected operand and output to have the same dtype.*"
  )
  with et.assert_raises_message(RuntimeError, tpu=expected_msg):
    torch.tpu.ops.ragged_all_to_all(
        operand,
        output,
        input_offsets,
        send_sizes,
        output_offsets,
        recv_sizes,
        dist.group.WORLD.group_name,
    )


def run_ragged_all_to_all_offsets_errors() -> None:
  world_size = dist.get_world_size()
  _, send_sizes, output_offsets, recv_sizes = _make_ragged_all_to_all_metadata(
      world_size
  )
  operand = torch.ones(
      world_size, dtype=torch.float32, device="tpu", requires_grad=True
  )
  output = torch.zeros(world_size, dtype=torch.float32, device="tpu")
  for bad_shape, pattern in (
      ((world_size, 1), ".*expected 1D offsets, got 2D.*"),
      (
          (world_size + 1,),
          ".*expected the size of offsets to be divisible by process group.*",
      ),
  ):
    input_offsets = torch.zeros(bad_shape, dtype=torch.int32, device="tpu")
    with et.assert_raises_message(
        RuntimeError, tpu=re.compile(pattern, re.DOTALL)
    ):
      torch.tpu.ops.ragged_all_to_all(
          operand,
          output,
          input_offsets,
          send_sizes,
          output_offsets,
          recv_sizes,
          dist.group.WORLD.group_name,
      )


def run_ragged_all_to_all_errors() -> None:
  run_ragged_all_to_all_dim_count_mismatch_error()
  run_ragged_all_to_all_trailing_dims_mismatch_error()
  run_ragged_all_to_all_dtype_mismatch_error()
  run_ragged_all_to_all_offsets_errors()


def run_all_to_all_collective_errors() -> None:
  run_all_to_all_single_errors()
  run_all_to_all_errors()
  run_ragged_all_to_all_errors()


# Constants and helpers for ProcessGroupTpuErrorsTest.
_PG_WORLD_SIZE: Final[int] = distributed_utils.get_tpu_device_count()

# In the missing-rank test, this rank never creates the process group.
_ABSENT_RANK = _PG_WORLD_SIZE - 1
# In the missing-rank test, this rank times out waiting for the gathered table
# before the collector (rank 0) gives up and publishes its error.
_EARLY_TIMEOUT_RANK = _PG_WORLD_SIZE - 2

# Store timeouts. The collector must time out well after
# `_EARLY_TIMEOUT_RANK` and well before the other ranks.
_EARLY_TIMEOUT = datetime.timedelta(seconds=1)
_COLLECTOR_TIMEOUT = datetime.timedelta(seconds=3)
_LONG_TIMEOUT = datetime.timedelta(seconds=180)
# Arbitrary short timeout used by CollectiveErrorsTest.test_p2p_send_timeout
# to trigger a store timeout quickly.
_P2P_SEND_TIMEOUT = datetime.timedelta(milliseconds=200)

# Root op name that may prefix errors raised from the backend factory (also
# used by CollectiveErrorsTest).
_API_PREFIX = r"(?:create_process_group\(\): )?"

# Error that the collector (rank 0) reports when `_ABSENT_RANK` never joins.
_COLLECTOR_ERROR: Final[str] = (
    r"collector \(node holding world_topo:0\): failed after \d+ms with"
    rf" {_PG_WORLD_SIZE - 1}/{_PG_WORLD_SIZE} peer keys filled from"
    rf" {_PG_WORLD_SIZE - 1} arrived nodes; missing keys"
    rf" \[world_topo:{_ABSENT_RANK}\]: world_store wait"
    rf" nlag:world_topo:0:{_PG_WORLD_SIZE}:node:{_ABSENT_RANK}: store call"
    r" failed \(timeout\) -- PyTorch failed with: wait timeout after \d+ms,"
    r" keys: \S+"
)


def _init_tpu() -> None:
  """Brings up this rank's TPU before any process group is created."""
  torch.zeros(1, device="tpu").cpu()


def _barrier(store: dist.Store, name: str) -> None:
  """Blocks until all `_PG_WORLD_SIZE` ranks reach the barrier `name`."""
  if store.add(f"{name}:count", 1) == _PG_WORLD_SIZE:
    store.set(f"{name}:done", "1")
  store.wait([f"{name}:done"])


def run_initial_pg_size_mismatch_and_missing_rank_errors() -> None:
  """Tests initial PG size mismatch, missing-rank timeouts, and LOCAL_RANK."""
  rank = int(os.environ["RANK"])
  store = dist.TCPStore(
      os.environ["MASTER_ADDR"],
      int(os.environ["MASTER_PORT"]),
      _PG_WORLD_SIZE,
      is_master=rank == 0,
      timeout=_LONG_TIMEOUT,
  )
  _init_tpu()
  _barrier(store, "ready")

  if rank == _ABSENT_RANK:
    # TorchTPU caches LOCAL_RANK before this function runs, but on a single host
    # first reads TORCH_TPU_DEVICES_PER_HOST when the process group is created,
    # so shrink the latter on `_ABSENT_RANK` to put it out of range. It fails
    # before touching the store, leaving `_ABSENT_RANK`'s `world_topo` key
    # missing for the remaining ranks.
    local_world_size = _PG_WORLD_SIZE // 2
    os.environ["TORCH_TPU_DEVICES_PER_HOST"] = str(local_world_size)
    expected_msg = re.compile(
        _API_PREFIX + r"expected environment variable LOCAL_RANK to be in"
        rf" \[0, {local_world_size}\)"
        rf" \(TORCH_TPU_DEVICES_PER_HOST\), got {rank} \(local_rank={rank}"
        rf" devices_per_host={local_world_size}"
        rf" world_size={_PG_WORLD_SIZE}\).*",
        re.DOTALL,
    )
    with et.assert_raises_message(RuntimeError, tpu=expected_msg):
      dist.init_process_group(
          backend="tpu_dist",
          store=store,
          rank=rank,
          world_size=_PG_WORLD_SIZE,
          timeout=_LONG_TIMEOUT,
      )
  else:
    # With one rank per host, every rank publishes to the world store directly,
    # so rank 0, which holds the first key, is the collector.
    os.environ["TORCH_TPU_DEVICES_PER_HOST"] = "1"
    if rank == 0:
      timeout = _COLLECTOR_TIMEOUT
      expected_pattern = _COLLECTOR_ERROR
    elif rank == _EARLY_TIMEOUT_RANK:
      timeout = _EARLY_TIMEOUT
      expected_pattern = (
          rf"world_store get nlag:world_topo:0:{_PG_WORLD_SIZE}:table: store"
          r" call failed \(timeout\) -- PyTorch failed with: wait timeout"
          r" after \d+ms, keys: \S+"
      )
    else:
      timeout = _LONG_TIMEOUT
      expected_pattern = (
          r"failed to all-gather via the node-local store: node leader"
          r" \(my_key=world_topo:0\): " + _COLLECTOR_ERROR
      )
    store.set_timeout(timeout)
    expected_msg = re.compile(_API_PREFIX + expected_pattern + ".*", re.DOTALL)
    with et.assert_raises_message(RuntimeError, tpu=expected_msg):
      dist.init_process_group(
          backend="tpu_dist",
          store=store,
          rank=rank,
          world_size=_PG_WORLD_SIZE,
          timeout=timeout,
      )
    store.set_timeout(_LONG_TIMEOUT)

  _barrier(store, "missing_rank_done")

  # Run after the missing-rank check so rank 0's failed init_process_group()
  # does not advance PyTorch's per-process PrefixStore group counter ahead of
  # the other ranks while they still share `store`.
  if rank == 0:
    with et.assert_raises_message(
        RuntimeError,
        tpu=f"""create_process_group(): expected the first initialized TPU process group to have size {_PG_WORLD_SIZE} (world size), got 1""",
    ):
      dist.init_process_group(
          backend="tpu_dist",
          store=dist.HashStore(),
          rank=0,
          world_size=1,
      )

  # Keep every rank (and rank 0's store server) alive until all are done.
  _barrier(store, "finished")


def _remove_node_local_store_file() -> None:
  """Removes the node-local store file of workers spawned by this process."""
  # Workers name the file after their parent's pid, which is this process.
  try:
    os.remove(f"/dev/shm/torch_tpu_pg_store_{os.getpid()}")
  except FileNotFoundError:
    pass


class CollectiveErrorsTest(
    continuous_test_utils.TpuMultiProcContinuousTest,
    et.TpuOnlyDistributedErrorTestBase,
):

  def test_collective_validation_errors(self):
    run_collective_validation_errors()

  @absltest.skipIf(_IS_LAUNCH_BLOCKING, _SKIP_LAUNCH_BLOCKING_REASON)
  def test_async_work_wait_timeout(self):
    run_async_work_wait_timeout()

  def test_async_work_tracks_collective_with_overwritten_result(self):
    run_async_work_tracks_collective_with_overwritten_result(spmd_safe=False)

  def test_async_work_tracks_fused_collective_with_overwritten_result(self):
    run_async_work_tracks_collective_with_overwritten_result(spmd_safe=True)

  @absltest.skipIf(_IS_LAUNCH_BLOCKING, _SKIP_LAUNCH_BLOCKING_REASON)
  def test_async_work_reports_failure(self):
    run_async_work_reports_failure()

  def test_async_work_queried_during_fx_trace(self):
    run_async_work_queried_during_fx_trace()

  def test_async_work_reports_failure_of_its_stream(self):
    run_async_work_reports_failure_of_its_stream()

  def test_conflicting_device_assignments_error(self):
    run_conflicting_device_assignments_error()

  def test_all_to_all_collective_errors(self):
    run_all_to_all_collective_errors()

  @absltest.skipIf(
      utils.get_torch_version() < (2, 12),
      "torch.accelerator.Graph requires PyTorch >= 2.12.",
  )
  def test_async_work_wait_during_graph_capture(self):
    stream_a = torch.tpu.Stream()
    stream_b = torch.tpu.Stream()
    with torch.tpu.stream(stream_a):
      t = torch.ones((4,), dtype=torch.float32, device="tpu")
      work = dist.all_reduce(t, op=dist.ReduceOp.SUM, async_op=True)

    # Synchronizing the capturing stream with a collective issued on another
    # stream invalidates the capture.
    for call_name, work_call, expected_msg in (
        (
            "wait",
            work.wait,
            (
                "wait(): cannot synchronize a stream with work from another"
                " stream while capturing a graph on the stream"
            ),
        ),
        (
            "synchronize",
            work.synchronize,
            (
                "synchronize(): cannot synchronize a stream with work from"
                " another stream while capturing a graph on the stream"
            ),
        ),
    ):
      with self.subTest(call=call_name):
        g = torch.accelerator.Graph()
        with torch.tpu.stream(stream_b):
          g.capture_begin()
          try:
            with et.assert_raises_message(RuntimeError, tpu=expected_msg):
              work_call()
            with et.assert_raises_message(
                RuntimeError,
                tpu="""graph capture failed because of an earlier error during capture: cannot synchronize a stream with work from another stream while capturing a graph on the stream""",
            ):
              g.capture_end()
          finally:
            g.reset()

    # Host-blocking synchronizations (`work.wait(timeout=...)`,
    # `barrier_work.wait()`, and P2P `isend`/`irecv` `work.wait()`) also
    # invalidate capture.
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    p2p_send_buf = torch.ones((4,), dtype=torch.float32, device="tpu")
    p2p_recv_buf = torch.zeros((4,), dtype=torch.float32, device="tpu")
    if rank % 2 == 0:
      p2p_work = dist.isend(p2p_send_buf, dst=(rank + 1) % world_size, tag=0)
    else:
      p2p_work = dist.irecv(p2p_recv_buf, src=(rank - 1) % world_size, tag=0)

    with torch.tpu.stream(stream_a):
      barrier_work = dist.barrier(async_op=True)
      for call_name, blocking_call in (
          (
              "wait_timeout",
              lambda: work.wait(timeout=datetime.timedelta(seconds=1)),
          ),
          ("barrier_wait", barrier_work.wait),
          ("p2p_wait", p2p_work.wait),
      ):
        with self.subTest(call=call_name):
          g_blocking = torch.accelerator.Graph()
          g_blocking.capture_begin()
          try:
            with et.assert_raises_message(
                RuntimeError,
                tpu="""wait(): cannot materialize tensors or synchronize streams while capturing a graph""",
            ):
              blocking_call()
            with et.assert_raises_message(
                RuntimeError,
                tpu="""graph capture failed because of an earlier error during capture: cannot materialize tensors or synchronize streams while capturing a graph""",
            ):
              g_blocking.capture_end()
          finally:
            g_blocking.reset()

    p2p_work.wait()
    stream_a.synchronize()

  def test_p2p_send_timeout(self):
    # Create a fresh process group so its P2pSendQueue lazily clones the store
    # with `_P2P_SEND_TIMEOUT` regardless of test execution order, without
    # inheriting or modifying the default group's cached peer channels.
    pg = dist.new_group()
    try:
      if dist.get_rank() == 0:
        store = dist.distributed_c10d._get_default_store()
        store.set_timeout(_P2P_SEND_TIMEOUT)
        try:
          t = torch.ones((4,), dtype=torch.float32, device="tpu")
          work = dist.isend(t, dst=1, group=pg, tag=0)
          expected_msg = re.compile(
              r"failed to get p2p send descriptors from store \(timeout\) --"
              r" PyTorch failed with: .*",
              re.DOTALL,
          )
          with et.assert_raises_message(RuntimeError, tpu=expected_msg):
            work.wait()
        finally:
          store.set_timeout(self.timeout)
    finally:
      dist.destroy_process_group(pg)

  def test_p2p_rank_out_of_bounds_errors(self):
    world_size = dist.get_world_size()
    if dist.get_rank() == 0:
      t = torch.ones((4,), dtype=torch.float32, device="tpu")
      for bad_rank in (-1, world_size):
        with self.subTest(bad_rank=bad_rank):
          with et.assert_raises_message(
              RuntimeError,
              tpu=f"""send(): expected dst rank in [0, {world_size}), got {bad_rank}""",
          ):
            dist.send(t, group_dst=bad_rank)
          with et.assert_raises_message(
              RuntimeError,
              tpu=f"""recv(): expected src rank in [0, {world_size}), got {bad_rank}""",
          ):
            dist.recv(t, group_src=bad_rank)

    if world_size >= 2:
      half = world_size // 2
      low = dist.new_group(ranks=list(range(half)))
      high = dist.new_group(ranks=list(range(half, world_size)))
      try:
        if dist.get_rank() == 0:
          t = torch.ones((4,), dtype=torch.float32, device="tpu")
          for bad_rank in (-1, half):
            with self.subTest(subgroup_bad_rank=bad_rank):
              with et.assert_raises_message(
                  RuntimeError,
                  tpu=f"""send(): expected dst rank in [0, {half}), got {bad_rank}""",
              ):
                dist.send(t, group_dst=bad_rank, group=low)
              with et.assert_raises_message(
                  RuntimeError,
                  tpu=f"""recv(): expected src rank in [0, {half}), got {bad_rank}""",
              ):
                dist.recv(t, group_src=bad_rank, group=low)
      finally:
        dist.destroy_process_group(low)
        dist.destroy_process_group(high)

  def test_p2p_wait_timeout(self):
    rank = dist.get_rank()
    store = dist.distributed_c10d._get_default_store()  # pylint: disable=protected-access
    pg = dist.new_group()
    store_keys = (
        "p2p_wait_timeout_threw",
        "p2p_wait_timeout_drained",
        "p2p_send_timeout_threw",
        "p2p_send_timeout_drained",
    )
    try:
      x = torch.arange(4, dtype=torch.float32, device="tpu")
      if rank == 1:
        buf = torch.zeros_like(x)
        work = dist.irecv(buf, src=0, group=pg, tag=79)
        try:
          with et.assert_raises_message(
              RuntimeError,
              tpu="""wait(): timed out waiting for p2p operation after 150 ms""",
          ):
            work.wait(datetime.timedelta(milliseconds=150))
          store.set("p2p_wait_timeout_threw", "OK")
        # Catch all exceptions so rank 1 always notifies the store and rank 0
        # never hangs waiting on `store.get("p2p_wait_timeout_threw")`.
        except Exception as exc:  # pylint: disable=broad-except
          store.set("p2p_wait_timeout_threw", f"ERR:{exc!r}")
          raise
        finally:
          store.wait(["p2p_wait_timeout_drained"])
        work.wait()
        self.assertTrue(work.wait(datetime.timedelta(seconds=5)))
        utils.assert_close(buf.cpu(), x.cpu())
      elif rank == 0:
        try:
          status = store.get("p2p_wait_timeout_threw").decode("utf-8")
          if status == "OK":
            dist.send(x, dst=1, group=pg, tag=79)
        finally:
          store.set("p2p_wait_timeout_drained", "1")

      x_send = x + 10.0
      if rank == 0:
        send_work = dist.isend(x_send, dst=1, group=pg, tag=80)
        try:
          with et.assert_raises_message(
              RuntimeError,
              tpu="""wait(): timed out waiting for p2p operation after 150 ms""",
          ):
            send_work.wait(datetime.timedelta(milliseconds=150))
          store.set("p2p_send_timeout_threw", "OK")
        # Catch all exceptions so rank 0 always notifies the store and rank 1
        # never hangs waiting on `store.get("p2p_send_timeout_threw")`.
        except Exception as exc:  # pylint: disable=broad-except
          store.set("p2p_send_timeout_threw", f"ERR:{exc!r}")
          raise
        finally:
          store.wait(["p2p_send_timeout_drained"])
        send_work.wait()
        self.assertTrue(send_work.wait(datetime.timedelta(seconds=5)))
      elif rank == 1:
        recv_buf = torch.zeros_like(x_send)
        try:
          status = store.get("p2p_send_timeout_threw").decode("utf-8")
          if status == "OK":
            dist.recv(recv_buf, src=0, group=pg, tag=80)
        finally:
          store.set("p2p_send_timeout_drained", "1")
        utils.assert_close(recv_buf.cpu(), x_send.cpu())

      dist.barrier(group=pg)
      if rank == 0:
        for key in store_keys:
          store.delete_key(key)
    finally:
      dist.destroy_process_group(pg)

  def test_p2p_recv_validation_error_preserves_seq(self):
    if dist.get_world_size() < 2:
      return
    rank = dist.get_rank()
    pg = dist.new_group()
    try:
      valid = torch.arange(4, dtype=torch.float32, device="tpu")
      if rank == 1:
        first = torch.zeros_like(valid)
        fp4_strided = torch.zeros((4,), dtype=torch.uint8, device="tpu").view(
            torch.float4_e2m1fn_x2
        )[::2]
        with et.assert_raises_message(
            RuntimeError,
            tpu="""recv(): expected packed dimension to be contiguous (stride 1) for float4_e2m1fn_x2 view, got strides [2]""",
        ):
          pg.recv([first, fp4_strided], 0, 23)
        cpu_tensor = torch.zeros((4,), dtype=torch.float32)
        with et.assert_raises_message(
            RuntimeError,
            tpu="""recv(): expected tensor to be on tpu, got cpu""",
        ):
          pg.recv([first, cpu_tensor], 0, 23)
        overlapping = torch.zeros(
            (1, 4), dtype=torch.float32, device="tpu"
        ).expand(2, 4)
        with et.assert_raises_message(
            RuntimeError,
            tpu="""recv(): inplace writes to overlapping views are undefined behavior and are not supported""",
        ):
          pg.recv([first, overlapping], 0, 23)
        utils.assert_close(first.cpu(), torch.zeros_like(valid.cpu()))
        out = torch.zeros_like(valid)
        dist.recv(out, src=0, group=pg, tag=23)
        utils.assert_close(out.cpu(), valid.cpu())
      elif rank == 0:
        dist.send(valid, dst=1, group=pg, tag=23)
    finally:
      dist.destroy_process_group(pg)

  def test_non_divisible_group_error(self):
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    if rank < 3:
      group_err = re.compile(
          _API_PREFIX
          + rf"expected TPU slice size \({world_size}\) to be divisible by"
          r" process group size, got 3.*",
          re.DOTALL,
      )
      with et.assert_raises_message(RuntimeError, tpu=group_err):
        dist.new_group(ranks=[0, 1, 2])
    else:
      dist.new_group(ranks=[0, 1, 2])

  @unittest.skipIf(
      not hasattr(dist, "_supports_window"),
      "PyTorch distributed window API is not available.",
  )
  def test_window_errors(self):
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    peer_rank = (rank + 1) % world_size

    non_contig_tpu = torch.ones((4, 4), dtype=torch.float32, device="tpu").t()
    with et.assert_raises_message(
        RuntimeError,
        tpu="""tensor_register(): expected window tensor to be contiguous, got non-contiguous tensor with shape [4, 4] and strides [1, 4]""",
    ):
      dist._new_window(non_contig_tpu)

    host_pool = torch.zeros(
        (16,), dtype=torch.float32, device="cpu"
    ).pin_memory()
    win_host = dist._new_window(host_pool)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""put(): expected source TPU tensor to be contiguous for zero-copy DMA, got non-contiguous tensor with shape [4, 4] and strides [1, 4]""",
    ):
      win_host.put(
          non_contig_tpu,
          dst_rank=rank,
          target_offset_nelems=0,
          async_op=False,
      )

    tpu_src = torch.ones((8,), dtype=torch.float32, device="tpu")
    with et.assert_raises_message(
        RuntimeError,
        tpu="""put(): expected target offset (64 bytes) + size (32 bytes) to be <= registered window buffer size (64 bytes), got 96 bytes""",
    ):
      win_host.put(
          tpu_src, dst_rank=rank, target_offset_nelems=16, async_op=False
      )

    with et.assert_raises_message(
        RuntimeError,
        tpu="""put(): expected target offset to be >= 0, got -1""",
    ):
      win_host.put(
          tpu_src, dst_rank=rank, target_offset_nelems=-1, async_op=False
      )

    with et.assert_raises_message(
        RuntimeError,
        tpu=re.compile(
            r"""put\(\): target byte offset overflowed for offset 4611686018427387904 elements and element size 4 bytes: .*"""
        ),
    ):
      win_host.put(
          tpu_src,
          dst_rank=rank,
          target_offset_nelems=(1 << 62),
          async_op=False,
      )

    with et.assert_raises_message(
        RuntimeError,
        tpu=re.compile(
            r"""put\(\): target end byte offset overflowed for offset 9223372036854775804 bytes and size 32 bytes: .*"""
        ),
    ):
      win_host.put(
          tpu_src,
          dst_rank=rank,
          target_offset_nelems=(1 << 61) - 1,
          async_op=False,
      )

    tpu_pool = torch.zeros((16,), dtype=torch.float32, device="tpu")
    win_tpu = dist._new_window(tpu_pool)
    non_contig_cpu = torch.ones((4, 4), dtype=torch.float32, device="cpu").t()
    with et.assert_raises_message(
        RuntimeError,
        tpu="""put(): expected source CPU tensor to be contiguous for zero-copy DMA, got non-contiguous tensor with shape [4, 4] and strides [1, 4]""",
    ):
      win_tpu.put(
          non_contig_cpu,
          dst_rank=rank,
          target_offset_nelems=0,
          async_op=False,
      )

    cpu_src = torch.ones((8,), dtype=torch.float32, device="cpu")
    with et.assert_raises_message(
        RuntimeError,
        tpu="""put(): expected target offset (64 bytes) + size (32 bytes) to be <= registered window buffer size (64 bytes), got 96 bytes""",
    ):
      win_tpu.put(
          cpu_src, dst_rank=rank, target_offset_nelems=16, async_op=False
      )

    with et.assert_raises_message(
        RuntimeError,
        tpu="""put(): expected target_offset_nelems to be 0 for remote peer P2P transfers, got 1""",
    ):
      win_tpu.put(
          tpu_src, dst_rank=peer_rank, target_offset_nelems=1, async_op=False
      )

    win_tpu.tensor_deregister()
    with et.assert_raises_message(
        RuntimeError,
        tpu="""put(): expected a registered window tensor before calling put(), got unregistered window""",
    ):
      win_tpu.put(
          tpu_src, dst_rank=peer_rank, target_offset_nelems=0, async_op=False
      )

    with et.assert_raises_message(
        RuntimeError,
        tpu="""signal(): expected a registered window tensor before calling signal(), got unregistered window""",
    ):
      win_tpu.signal(peer_rank=peer_rank, async_op=False)

    with et.assert_raises_message(
        RuntimeError,
        tpu="""wait_signal(): expected a registered window tensor before calling wait_signal(), got unregistered window""",
    ):
      win_tpu.wait_signal(peer_rank=peer_rank, async_op=False)

    with et.assert_raises_message(
        RuntimeError,
        tpu="""map_remote_tensor(): expected a registered window tensor, got unregistered window""",
    ):
      win_tpu.map_remote_tensor(rank)

  def _aot_shared_dir(self, name: str) -> pathlib.Path:
    store = dist.distributed_c10d._get_default_store()  # pylint: disable=protected-access
    key = f"aot_spmd_err_shared_dir:{name}"
    if dist.get_rank() == 0:
      path = self.create_tempdir(name=f"aot_spmd_err_{name}").full_path
      store.set(key, path)
    else:
      path = store.get(key).decode("utf-8")
    return pathlib.Path(path)

  def test_aot_spmd_symmetry_errors(self):
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    shared_dir = self._aot_shared_dir("symmetry")
    x = torch.ones((4,), dtype=torch.float32, device="tpu")

    # 1. Group size symmetry mismatch.
    attrs = tpu_distributed.global_device_attributes()
    coords_by_rank = [tuple(a.coords) for a in attrs]
    by_y: dict[tuple[int, int], list[int]] = {}
    for r, (cx, cy, cz) in enumerate(coords_by_rank):
      by_y.setdefault((cy, cz), []).append(r)
    x_pairs = [sorted(rs) for rs in by_y.values()]
    created_pgs: list[Any] = []
    try:
      tp_group = None
      for ranks in x_pairs:
        g = dist.new_group(ranks=ranks)
        if rank in ranks:
          tp_group = g
          created_pgs.append(g)
      self.assertIsNotNone(tp_group)

      class _GroupAllReduceModel(torch.nn.Module):

        def __init__(self, group: dist.ProcessGroup | None):
          super().__init__()
          self._group = group

        @torch.tpu.distributed.spmd_safe
        def forward(self, inp: torch.Tensor) -> torch.Tensor:
          y = inp + 1.0
          dist.all_reduce(y, group=self._group)
          return y

      ep_gs = torch.export.export(
          _GroupAllReduceModel(None if rank == 0 else tp_group).eval(), (x,)
      )
      with et.assert_raises_message(
          ValueError,
          tpu=f"""aot_compile_and_package(): symmetry mismatch for group_sizes on ranks {list(range(1, world_size))} compared to rank 0 ([{world_size}])""",
      ):
        torch.tpu.compiler.aot_compile_and_package(
            ep_gs, package_path=shared_dir / f"sym_gs_{rank}.pt2"
        )

      # 2. Overlapping subgroup partition mismatch (same group_size, different
      # contiguous subgroup memberships along x-axis vs y-axis).
      by_x_half_y: dict[tuple[int, int, int], list[int]] = {}
      for r, (cx, cy, cz) in enumerate(coords_by_rank):
        by_x_half_y.setdefault((cx, cy // 2, cz), []).append(r)
      y_pairs = [sorted(rs) for rs in by_x_half_y.values()]
      alt_group = None
      for ranks in y_pairs:
        g = dist.new_group(ranks=ranks)
        if rank in ranks:
          alt_group = g
          created_pgs.append(g)
      self.assertIsNotNone(alt_group)

      ep_sub = torch.export.export(
          _GroupAllReduceModel(tp_group if rank == 0 else alt_group).eval(),
          (x,),
      )
      with et.assert_raises_message(
          ValueError,
          tpu=re.compile(
              r"aot_compile_and_package\(\): symmetry mismatch for process"
              r" group"
              r" 0 subgroups across ranks: got \[.*\]"
          ),
      ):
        torch.tpu.compiler.aot_compile_and_package(
            ep_sub, package_path=shared_dir / f"sym_sub_{rank}.pt2"
        )
    finally:
      for pg in created_pgs:
        dist.destroy_process_group(pg)

    # 3. Executable symmetry check failure.
    class _Rank0ExecModel(torch.nn.Module):

      @torch.tpu.distributed.spmd_safe
      def forward(self, inp: torch.Tensor) -> torch.Tensor:
        y = inp * 2.0
        dist.all_reduce(y)
        return y

    class _PeerExecModel(torch.nn.Module):

      @torch.tpu.distributed.spmd_safe
      def forward(self, inp: torch.Tensor) -> torch.Tensor:
        y = inp + 2.0
        dist.all_reduce(y)
        return y

    diff_model = (_Rank0ExecModel() if rank == 0 else _PeerExecModel()).eval()
    ep_diff = torch.export.export(diff_model, (x,))
    with et.assert_raises_message(
        RuntimeError,
        tpu=re.compile(
            r"aot_compile_and_package\(\): executable symmetry check failed:"
            rf" ranks {re.escape(str(list(range(1, world_size))))} compiled"
            r" a different PJRT executable than rank 0"
            r" \(unique_identifier=.*\)"
        ),
    ):
      torch.tpu.compiler.aot_compile_and_package(
          ep_diff, package_path=shared_dir / f"sym_uid_{rank}.pt2"
      )

    # 4. Metadata symmetry mismatch with identical compiled executable.
    class _ParamNamedA(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.w_a = torch.nn.Parameter(torch.ones(4, device="tpu"))

      @torch.tpu.distributed.spmd_safe
      def forward(self, inp: torch.Tensor) -> torch.Tensor:
        y = inp + self.w_a
        dist.all_reduce(y)
        return y

    class _ParamNamedB(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.w_b = torch.nn.Parameter(torch.ones(4, device="tpu"))

      @torch.tpu.distributed.spmd_safe
      def forward(self, inp: torch.Tensor) -> torch.Tensor:
        y = inp + self.w_b
        dist.all_reduce(y)
        return y

    schema_model = (_ParamNamedA() if rank == 0 else _ParamNamedB()).eval()
    ep_schema = torch.export.export(schema_model, (x,))
    with et.assert_raises_message(
        ValueError,
        tpu=f"""aot_compile_and_package(): symmetry mismatch for constants_schema on ranks {list(range(1, world_size))} compared to rank 0 (w_a (float32 [4]))""",
    ):
      torch.tpu.compiler.aot_compile_and_package(
          ep_schema, package_path=shared_dir / f"sym_schema_{rank}.pt2"
      )

    # 5. Host contract mismatch with identical executable: differing output
    # dictionary keys must be rejected across all ranks before publication.
    class _DictKeyAModel(torch.nn.Module):

      @torch.tpu.distributed.spmd_safe
      def forward(self, inp: torch.Tensor) -> dict[str, torch.Tensor]:
        y = inp + 1.0
        dist.all_reduce(y)
        return {"a": y}

    class _DictKeyBModel(torch.nn.Module):

      @torch.tpu.distributed.spmd_safe
      def forward(self, inp: torch.Tensor) -> dict[str, torch.Tensor]:
        y = inp + 1.0
        dist.all_reduce(y)
        return {"b": y}

    dict_model = (_DictKeyAModel() if rank == 0 else _DictKeyBModel()).eval()
    ep_dict = torch.export.export(dict_model, (x,))
    dict_out_path = shared_dir / "sym_dict_keys.pt2"
    with et.assert_raises_message(
        ValueError,
        tpu=f"""aot_compile_and_package(): symmetry mismatch for host contract field 'out_spec' on ranks {list(range(1, world_size))} compared to rank 0""",
    ):
      torch.tpu.compiler.aot_compile_and_package(
          ep_dict,
          package_path=dict_out_path,
          options={"weights_mode": "external"},
      )
    self.assertFalse(dict_out_path.exists())

    # 6. Host contract mismatch with identical flat tensor computation:
    # differing user-input mutation target must be rejected before publication.
    class _MutateFirstModel(torch.nn.Module):

      @torch.tpu.distributed.spmd_safe
      def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        y = a + b
        dist.all_reduce(y)
        a.copy_(y)
        return y

    class _MutateSecondModel(torch.nn.Module):

      @torch.tpu.distributed.spmd_safe
      def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        y = a + b
        dist.all_reduce(y)
        b.copy_(y)
        return y

    mut_model = (
        _MutateFirstModel() if rank == 0 else _MutateSecondModel()
    ).eval()
    ep_mut = torch.export.export(mut_model, (x.clone(), x.clone()))
    mut_out_path = shared_dir / "sym_mut_target.pt2"
    with et.assert_raises_message(
        ValueError,
        tpu=f"""aot_compile_and_package(): symmetry mismatch for host contract field 'user_input_mutations' on ranks {list(range(1, world_size))} compared to rank 0""",
    ):
      torch.tpu.compiler.aot_compile_and_package(
          ep_mut,
          package_path=mut_out_path,
          options={"weights_mode": "external"},
      )
    self.assertFalse(mut_out_path.exists())

    # 7. Asymmetric local plan failure on rank 1 reports promptly to peers
    # without hanging or desynchronizing a subsequent valid call.
    ep_valid = torch.export.export(_DictKeyAModel().eval(), (x,))
    if rank == 1:
      with et.assert_raises_message(
          ValueError,
          tpu="""aot_compile_and_package(): expected weights_mode to be 'embedded', 'external', or 'sharded', got 'bogus'""",
      ):
        torch.tpu.compiler.aot_compile_and_package(
            ep_valid,
            package_path=shared_dir / "asym_fail.pt2",
            options={"weights_mode": "bogus"},
        )
    else:
      with et.assert_raises_message(
          RuntimeError,
          tpu=re.compile(
              r"aot_compile_and_package\(\): peer rank 1 failed during AOT"
              r" packaging phase 'plan' \(ValueError\):.*weights_mode.*"
          ),
      ):
        torch.tpu.compiler.aot_compile_and_package(
            ep_valid,
            package_path=shared_dir / "asym_fail.pt2",
            options={"weights_mode": "external"},
        )
    recovery_pt2 = shared_dir / "asym_recover.pt2"
    torch.tpu.compiler.aot_compile_and_package(
        ep_valid,
        package_path=recovery_pt2,
        options={"weights_mode": "external"},
    )
    self.assertTrue(recovery_pt2.exists())

    # 8. Shape bucket count/order mismatch across ranks fails closed on plan
    #    exchange before ranks diverge on compilation.
    class _DynAllReduceModel(torch.nn.Module):

      @torch.tpu.distributed.spmd_safe
      def forward(self, inp: torch.Tensor) -> torch.Tensor:
        y = inp + 1.0
        dist.all_reduce(y)
        return y

    batch = torch.export.Dim("batch", min=1, max=8)
    dyn_x = torch.ones((2, 4), dtype=torch.float32, device="tpu")
    ep_dyn = torch.export.export(
        _DynAllReduceModel().eval(),
        (dyn_x,),
        dynamic_shapes={"inp": {0: batch}},
    )
    rank_buckets = [(1, 4), (4, 4)] if rank == 0 else [(1, 4)]
    with et.assert_raises_message(
        ValueError,
        tpu=f"""aot_compile_and_package(): symmetry mismatch for shape_buckets on ranks {list(range(1, world_size))} compared to rank 0 ([[[1, 4]], [[4, 4]]])""",
    ):
      torch.tpu.compiler.aot_compile_and_package(
          ep_dyn,
          package_path=shared_dir / f"sym_buckets_{rank}.pt2",
          options={"shape_buckets": rank_buckets},
      )
    dist.barrier()

  def test_aot_spmd_path_and_weights_errors(self):
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    shared_dir = self._aot_shared_dir("paths")
    x = torch.ones((4,), dtype=torch.float32, device="tpu")

    class _SymWeightModel(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(4, device="tpu"))

      @torch.tpu.distributed.spmd_safe
      def forward(self, inp: torch.Tensor) -> torch.Tensor:
        y = inp + self.weight
        dist.all_reduce(y)
        return y

    ep_sym = torch.export.export(_SymWeightModel().eval(), (x,))

    # 1. Partial package_path overlap across ranks.
    partial_path = (
        shared_dir / "overlap_pair.pt2"
        if rank < 2
        else shared_dir / f"overlap_rank_{rank}.pt2"
    )
    with et.assert_raises_message(
        ValueError,
        tpu=f"""aot_compile_and_package(): expected ranks to pass either one shared package_path or distinct per-rank package_path values, got {world_size - 1} unique paths across {world_size} ranks""",
    ):
      torch.tpu.compiler.aot_compile_and_package(
          ep_sym, package_path=partial_path
      )

    # 2. Colliding external weights_path across ranks (missing {rank}).
    with et.assert_raises_message(
        ValueError,
        tpu=f"""aot_compile_and_package(): expected distinct external weights_path per rank, got colliding paths across {world_size} ranks; include '{{rank}}' in weights_path""",
    ):
      torch.tpu.compiler.aot_compile_and_package(
          ep_sym,
          package_path=shared_dir / "ext_collide.pt2",
          options={
              "weights_mode": "external",
              "weights_path": shared_dir / "shared_weights.bin",
          },
      )

    # 3. Sharded weights require shared package_path.
    with et.assert_raises_message(
        ValueError,
        tpu=re.compile(
            r"aot_compile_and_package\(\): expected all ranks to pass the"
            r" same shared package_path for weights_mode 'sharded', got \[.*\]"
        ),
    ):
      torch.tpu.compiler.aot_compile_and_package(
          ep_sym,
          package_path=shared_dir / f"sharded_diff_{rank}",
          options={"unpacked": True, "weights_mode": "sharded"},
      )

    # 4. Embedded weights forbid shared package_path (both with and without
    # collectives).
    with et.assert_raises_message(
        ValueError,
        tpu="""aot_compile_and_package(): all ranks passed the same package_path with weights_mode='embedded', which cannot hold per-rank weights without overwriting; use weights_mode='sharded' with unpacked=True, weights_mode='external', or a per-rank package_path""",
    ):
      torch.tpu.compiler.aot_compile_and_package(
          ep_sym, package_path=shared_dir / "same_embedded.pt2"
      )

    class _CollectiveFreeModel(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(4, device="tpu"))

      def forward(self, inp: torch.Tensor) -> torch.Tensor:
        return inp + self.weight

    ep_local = torch.export.export(_CollectiveFreeModel().eval(), (x,))
    with et.assert_raises_message(
        ValueError,
        tpu="""aot_compile_and_package(): all ranks passed the same package_path with weights_mode='embedded', which cannot hold per-rank weights without overwriting; use weights_mode='sharded' with unpacked=True, weights_mode='external', or a per-rank package_path""",
    ):
      torch.tpu.compiler.aot_compile_and_package(
          ep_local, package_path=shared_dir / "same_embedded_local.pt2"
      )

    # 5. Mismatched weights_mode across ranks on shared package_path fails
    # closed.
    with et.assert_raises_message(
        ValueError,
        tpu=f"""aot_compile_and_package(): symmetry mismatch for weights_mode on ranks {list(range(1, world_size))} compared to rank 0 (sharded)""",
    ):
      torch.tpu.compiler.aot_compile_and_package(
          ep_sym,
          package_path=shared_dir / "mismatched_weights_mode",
          options={
              "unpacked": True,
              "weights_mode": "sharded" if rank == 0 else "external",
          },
      )

    # 6. Mismatched unpacked flag across ranks on shared .pt2 path fails closed.
    with et.assert_raises_message(
        ValueError,
        tpu=f"""aot_compile_and_package(): symmetry mismatch for unpacked on ranks {list(range(1, world_size))} compared to rank 0 (True)""",
    ):
      torch.tpu.compiler.aot_compile_and_package(
          ep_sym,
          package_path=shared_dir / "mismatched_unpacked.pt2",
          options={
              "unpacked": rank == 0,
              "weights_mode": "external",
          },
      )

    # 7. Peer output conflict: rank 0's external weights_path equals rank 1's
    # package_path -> rejected before writing any file.
    peer_pkg = shared_dir / f"peer_pkg_{rank}.pt2"
    peer_weights = (
        shared_dir / "peer_pkg_1.pt2"
        if rank == 0
        else shared_dir / f"peer_weights_{rank}.bin"
    )
    with et.assert_raises_message(
        ValueError,
        tpu=re.compile(
            r"aot_compile_and_package\(\): external weights_path"
            r" '.*peer_pkg_1\.pt2' on rank 0 collides with package_path"
            r" '.*peer_pkg_1\.pt2' on rank 1; choose separate destinations"
        ),
    ):
      torch.tpu.compiler.aot_compile_and_package(
          ep_sym,
          package_path=peer_pkg,
          options={
              "weights_mode": "external",
              "weights_path": peer_weights,
          },
      )
    self.assertFalse(peer_pkg.exists())
    dist.barrier()

  def test_aot_spmd_submesh_and_load_errors(self):
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    shared_dir = self._aot_shared_dir("submesh")
    x = torch.ones((4,), dtype=torch.float32, device="tpu")

    attrs = tpu_distributed.global_device_attributes()
    coords_by_rank = [tuple(a.coords) for a in attrs]
    group_even = [r for r, c in enumerate(coords_by_rank) if sum(c) % 2 == 0]
    group_odd = [r for r, c in enumerate(coords_by_rank) if sum(c) % 2 == 1]
    created_pgs: list[Any] = []
    try:
      non_contig_group = None
      for ranks in (group_even, group_odd):
        g = dist.new_group(ranks=ranks)
        if rank in ranks:
          non_contig_group = g
          created_pgs.append(g)
      self.assertIsNotNone(non_contig_group)

      class _SubmeshModel(torch.nn.Module):

        def __init__(self, group: dist.ProcessGroup):
          super().__init__()
          self._group = group

        @torch.tpu.distributed.spmd_safe
        def forward(self, inp: torch.Tensor) -> torch.Tensor:
          y = inp + 1.0
          dist.all_reduce(y, group=self._group)
          return y

      # 1. Non-contiguous sub-mesh packaging rejected fail-closed.
      ep_nc = torch.export.export(_SubmeshModel(non_contig_group).eval(), (x,))
      with et.assert_raises_message(
          ValueError,
          tpu=f"""aot_compile_and_package(): sub-mesh AOT packaging requires a contiguous axis-aligned TPU subslice for {len(group_even)} partitions on {world_size} devices""",
      ):
        torch.tpu.compiler.aot_compile_and_package(
            ep_nc, package_path=shared_dir / f"non_contig_{rank}.pt2"
        )

      # Package a valid contiguous sub-mesh for load-time tamper tests.
      max_y = max(c[1] for c in coords_by_rank)
      if max_y >= 3:
        box0 = [r for r, c in enumerate(coords_by_rank) if c[1] < 2]
        box1 = [r for r, c in enumerate(coords_by_rank) if c[1] >= 2]
      else:
        split_axis = max(
            range(3), key=lambda d: max(c[d] for c in coords_by_rank)
        )
        half = (max(c[split_axis] for c in coords_by_rank) + 1) // 2
        box0 = [r for r, c in enumerate(coords_by_rank) if c[split_axis] < half]
        box1 = [
            r for r, c in enumerate(coords_by_rank) if c[split_axis] >= half
        ]
      has_sort_ranks = (
          "sort_ranks" in inspect.signature(dist.new_group).parameters
      )
      if has_sort_ranks:
        box0 = sorted(box0, key=lambda r: (coords_by_rank[r], r))
        box1 = sorted(box1, key=lambda r: (coords_by_rank[r], r))
      contig_group = None
      for ranks in (box0, box1):
        g = dist.new_group(
            ranks=ranks,
            **({"sort_ranks": False} if has_sort_ranks else {}),
        )
        if rank in ranks:
          contig_group = g
          created_pgs.append(g)
      self.assertIsNotNone(contig_group)

      ep_contig = torch.export.export(_SubmeshModel(contig_group).eval(), (x,))
      base_pkg = shared_dir / "contig_submesh"
      torch.tpu.compiler.aot_compile_and_package(
          ep_contig,
          package_path=base_pkg,
          options={
              "unpacked": True,
              "weights_mode": "external",
              "compat_policy": "recompile_from_stablehlo",
          },
      )
      manifest_path = (
          base_pkg / "data" / "aotinductor" / "model" / "tpu_manifest.json"
      )
      base_manifest = json.loads(manifest_path.read_text())

      def _write_manifest(mutated: dict[str, Any]) -> None:
        dist.barrier()
        if rank == 0:
          manifest_path.write_text(json.dumps(mutated))
        dist.barrier()

      # 2-7b, 9 require unpacked directory loading (PyTorch >= 2.13).
      if utils.get_torch_version() >= (2, 13):
        # 2. Subgroup partition mismatch at load time (no live PG matches).
        bad_subgroups = json.loads(json.dumps(base_manifest))
        bad_subgroups["spmd"]["process_groups"][0]["subgroups"] = [
            list(reversed(g))
            for g in bad_subgroups["spmd"]["process_groups"][0]["subgroups"]
        ]
        _write_manifest(bad_subgroups)
        with et.assert_raises_message(
            RuntimeError,
            tpu=re.compile(
                r"no live TPU process group matches compiled subgroup partition"
                rf" for group '.*' \(size {world_size // 2}\)"
            ),
        ):
          torch._inductor.aoti_load_package(str(base_pkg))

        # 3. Subslice bounds mismatch at load time (valid product dividing
        # num_partitions, distinct from compiled bounds).
        bad_bounds = json.loads(json.dumps(base_manifest))
        bad_bounds["compat_policy"] = "fail_closed"
        orig_bounds = list(bad_bounds["spmd"]["subslice_bounds"])
        if orig_bounds[0] != orig_bounds[1]:
          mismatched_bounds = [orig_bounds[1], orig_bounds[0], orig_bounds[2]]
        else:
          mismatched_bounds = [orig_bounds[2], orig_bounds[1], orig_bounds[0]]
        bad_bounds["spmd"]["subslice_bounds"] = mismatched_bounds
        _write_manifest(bad_bounds)
        with et.assert_raises_message(
            RuntimeError,
            tpu=re.compile(
                r"cannot load sub-mesh AOT package due to subslice_bounds"
                r" mismatch: compiled=\[.*\] runtime=\[.*\]"
            ),
        ):
          torch._inductor.aoti_load_package(str(base_pkg))

        # 4. Subslice-relative device_assignment mismatch at load time.
        bad_da = json.loads(json.dumps(base_manifest))
        bad_da["compat_policy"] = "fail_closed"
        bad_da["spmd"]["device_assignment"] = list(
            reversed(bad_da["spmd"]["device_assignment"])
        )
        _write_manifest(bad_da)
        with et.assert_raises_message(
            RuntimeError,
            tpu=re.compile(
                r"cannot load sub-mesh AOT package due to device_assignment"
                r" mismatch: compiled=\[.*\] runtime=\[.*\]"
            ),
        ):
          torch._inductor.aoti_load_package(str(base_pkg))

        # 5. Live non-contiguous PG rejected on load (fail_closed).
        nc_subgroups = sorted([group_even, group_odd], key=lambda g: g[0])
        nc_fail_closed = json.loads(json.dumps(base_manifest))
        nc_fail_closed["compat_policy"] = "fail_closed"
        nc_fail_closed["spmd"].pop("component_partition_world_ranks", None)
        nc_fail_closed["spmd"]["process_groups"][0]["subgroups"] = nc_subgroups
        _write_manifest(nc_fail_closed)
        with et.assert_raises_message(
            RuntimeError,
            tpu="""cannot load sub-mesh AOT package: live process group device assignment does not form a valid contiguous TPU subslice""",
        ):
          torch._inductor.aoti_load_package(str(base_pkg))

        # 6. Live non-contiguous PG rejected on recompile_from_stablehlo.
        nc_recompile = json.loads(json.dumps(base_manifest))
        nc_recompile["compat_policy"] = "recompile_from_stablehlo"
        nc_recompile["spmd"].pop("component_partition_world_ranks", None)
        nc_recompile["spmd"]["process_groups"][0]["subgroups"] = nc_subgroups
        _write_manifest(nc_recompile)
        with et.assert_raises_message(
            RuntimeError,
            tpu="""cannot recompile sub-mesh AOT package: live process group device assignment does not form a valid contiguous TPU subslice""",
        ):
          torch._inductor.aoti_load_package(str(base_pkg))

        # 7. Partition replica group order mismatch rejected fail-closed.
        self.assertIn("component_partition_world_ranks", base_manifest["spmd"])
        self.assertIn(
            "partition_replica_groups",
            base_manifest["spmd"]["process_groups"][0],
        )
        bad_prg = json.loads(json.dumps(base_manifest))
        bad_prg["spmd"]["process_groups"][0]["partition_replica_groups"] = [
            list(reversed(g))
            for g in bad_prg["spmd"]["process_groups"][0][
                "partition_replica_groups"
            ]
        ]
        _write_manifest(bad_prg)
        with et.assert_raises_message(
            RuntimeError,
            tpu=re.compile(
                r"compiled partition replica groups for SPMD group '.*' do not"
                r" match live process group topology"
            ),
        ):
          torch._inductor.aoti_load_package(str(base_pkg))

        # 7b. Ambiguous cross-slice sub-mesh match (two live PGs of matching
        # size with live_num_devices > num_partitions) fails closed.
        ambig_cross = json.loads(json.dumps(base_manifest))
        ambig_cross["compat_policy"] = "recompile_from_stablehlo"
        ambig_cross["compatibility"]["num_devices"] = 2 * world_size
        ambig_cross["spmd"]["world_size"] = 2 * world_size
        ambig_cross["spmd"]["num_partitions"] = world_size // 2
        ambig_cross["spmd"].pop("component_partition_world_ranks", None)
        ambig_cross["spmd"]["process_groups"][0]["subgroups"] = [
            list(range(i * (world_size // 2), (i + 1) * (world_size // 2)))
            for i in range(4)
        ]
        _write_manifest(ambig_cross)
        with et.assert_raises_message(
            RuntimeError,
            tpu=re.compile(
                r"ambiguous cross-slice sub-mesh match for group '.*'"
                rf" \(size {world_size // 2}\): found \d+ live TPU process"
                r" groups of matching size"
            ),
        ):
          torch._inductor.aoti_load_package(str(base_pkg))

        # 9. Ambiguous live TPU process groups rejected for deviceless
        # single-group subslice fallback (both `contig_group` and
        # `non_contig_group` have size `world_size // 2` and neither matches
        # `unmatched_subgroups`).
        ambig_manifest = json.loads(json.dumps(base_manifest))
        ambig_manifest["compat_policy"] = "fail_closed"
        ambig_manifest["deviceless"] = True
        ambig_manifest["spmd"]["deviceless"] = True
        unmatched0 = list(box0)
        unmatched1 = list(box1)
        # Pick a partition distinct from both `[box0, box1]` and
        # `[group_even, group_odd]`.
        unmatched_subgroups = sorted(
            [unmatched0, unmatched1], key=lambda g: g[0]
        )
        for i in range(len(unmatched0)):
          cand0 = list(box0)
          cand1 = list(box1)
          cand0[i], cand1[0] = cand1[0], cand0[i]
          cand = sorted([sorted(cand0), sorted(cand1)], key=lambda g: g[0])
          if cand != sorted(
              [sorted(box0), sorted(box1)], key=lambda g: g[0]
          ) and cand != sorted(
              [sorted(group_even), sorted(group_odd)], key=lambda g: g[0]
          ):
            unmatched_subgroups = cand
            break
        ambig_manifest["spmd"]["process_groups"][0][
            "subgroups"
        ] = unmatched_subgroups
        _write_manifest(ambig_manifest)
        with et.assert_raises_message(
            RuntimeError,
            tpu=re.compile(
                r"ambiguous live TPU process group for SPMD group '.*' of size"
                r" \d+: found \d+ matching live groups"
            ),
        ):
          torch._inductor.aoti_load_package(str(base_pkg))

      # 8. Size-1 process group collective on multi-chip host rejected
      # fail-closed.
      size1_group = None
      for r in range(world_size):
        g = dist.new_group(ranks=[r])
        if r == rank:
          size1_group = g
          created_pgs.append(g)
      self.assertIsNotNone(size1_group)
      ep_size1 = torch.export.export(_SubmeshModel(size1_group).eval(), (x,))
      with et.assert_raises_message(
          ValueError,
          tpu=f"""aot_compile_and_package(): sub-mesh AOT packaging requires a contiguous axis-aligned TPU subslice for 1 partitions on {world_size} devices""",
      ):
        torch.tpu.compiler.aot_compile_and_package(
            ep_size1, package_path=shared_dir / f"size1_{rank}.pt2"
        )
      dist.barrier()
    finally:
      for pg in created_pgs:
        dist.destroy_process_group(pg)


class ProcessGroupTpuErrorsTest(et.TpuOnlyDistributedErrorTestBase):

  def setUp(self):
    super().setUp()
    # Keys left over from a previous case would be reused, since scope keys
    # repeat across cases.
    _remove_node_local_store_file()

  def tearDown(self):
    _remove_node_local_store_file()
    super().tearDown()

  def test_initial_pg_size_mismatch_and_missing_rank_errors(self):
    distributed_utils.dist_run(
        nproc_per_node=_PG_WORLD_SIZE,
        fn=run_initial_pg_size_mismatch_and_missing_rank_errors,
    )


if __name__ == "__main__":
  mp.set_start_method("spawn")
  multiprocessing.handle_test_main(absltest.main)
