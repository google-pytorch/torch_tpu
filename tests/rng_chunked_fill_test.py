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

"""Tests that large random fills generate their random bits in chunks.

rng_chunked_fill_test runs these tests with the default behavior, and
rng_chunked_fill_disabled_test runs them with
TORCH_TPU_INTERNAL_DISABLE_CHUNKED_RNG_FILL set, which the runtime reads once
per process.
"""

import math
import os

from absl.testing import absltest
from absl.testing import parameterized
import torch
from tests import seed_test_utils

_MIB = 2**20
# Mirror kMaxRngFillChunkBytes in csrc/ops/uniform/uniform.h and
# kMaxRngFillChunks in csrc/ops/uniform/uniform.cc.
_MAX_CHUNK_BYTES = 64 * _MIB
_MAX_CHUNKS = 1024
_CHUNKED = os.environ.get("TORCH_TPU_INTERNAL_DISABLE_CHUNKED_RNG_FILL") != "1"


def _get_chunking(
    shape: tuple[int, ...], dtype: torch.dtype
) -> tuple[int, int, tuple[int, ...]]:
  """Returns how a fill is split into chunks, like GetRngFillChunking().

  Args:
    shape: The shape of the fill.
    dtype: The dtype of the fill.

  Returns:
    The split dimension, the number of chunks along it, and the chunk shape.
  """
  num_bytes = math.prod(shape) * dtype.itemsize
  assert num_bytes > _MAX_CHUNK_BYTES, f"{shape} is not chunked"
  min_num_chunks = -(-num_bytes // _MAX_CHUNK_BYTES)
  num_outer_indices = 1
  for split_dim, dim in enumerate(shape):
    for chunks_per_split_dim in range(1, dim + 1):
      num_chunks = num_outer_indices * chunks_per_split_dim
      if num_chunks > _MAX_CHUNKS:
        break
      if num_chunks >= min_num_chunks and dim % chunks_per_split_dim == 0:
        chunk_shape = (
            (1,) * split_dim
            + (dim // chunks_per_split_dim,)
            + tuple(shape[split_dim + 1 :])
        )
        return split_dim, chunks_per_split_dim, chunk_shape
    num_outer_indices *= dim
  raise AssertionError(f"{shape} is not chunked")


def _assemble_chunks(
    shape: tuple[int, ...], dtype: torch.dtype, chunks: list[torch.Tensor]
) -> torch.Tensor:
  """Assembles CPU chunks in the order in which chunked fills generate them."""
  split_dim, chunks_per_split_dim, chunk_shape = _get_chunking(shape, dtype)
  chunk_size = chunk_shape[split_dim]
  result = torch.empty(shape, dtype=dtype)
  for chunk_index, chunk in enumerate(chunks):
    outer_index, index_in_split_dim = divmod(chunk_index, chunks_per_split_dim)
    outer_indices = []
    for dim in reversed(shape[:split_dim]):
      outer_index, index = divmod(outer_index, dim)
      outer_indices.insert(0, index)
    start = index_in_split_dim * chunk_size
    result[(*outer_indices, slice(start, start + chunk_size))] = chunk.reshape(
        chunk_shape[split_dim:]
    )
  return result


def _fill(
    t: torch.Tensor,
    op: str,
    a: float,
    b: float,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
  """Fills `t` in place with `normal_(a, b)` or `uniform_(a, b)`."""
  if op == "normal_":
    return t.normal_(a, b, generator=generator)
  return t.uniform_(a, b, generator=generator)


def _reserved_bytes() -> int:
  """Returns the device memory the runtime reserves, e.g. for program stacks."""
  torch.accelerator.synchronize()
  stats = torch.accelerator.memory_stats()
  return (
      stats["allocated_bytes.all.current"] - stats["active_bytes.all.current"]
  )


class RngChunkedFillTest(seed_test_utils.RepeatableTest):

  @parameterized.product(
      op=["normal_", "uniform_"],
      shape_and_dtype=[
          ((8192, 8192), torch.bfloat16),
          ((4096, 8192), torch.float32),
          # Dimension 0 is too small to split, so this splits dimension 1.
          ((2, 8192, 4096), torch.float32),
      ],
  )
  def test_large_fill_matches_distribution_of_small_fill(
      self, op, shape_and_dtype
  ):
    shape, dtype = shape_and_dtype
    # Bounds that bfloat16 represents exactly.
    a, b = (0.5, 0.02) if op == "normal_" else (-0.125, 0.375)
    scale = b if op == "normal_" else b - a
    large = _fill(torch.empty(shape, dtype=dtype, device="tpu"), op, a, b)
    large = large.cpu().double()
    # Small fills are never chunked.
    small = _fill(torch.empty(2048, 4096, dtype=dtype, device="tpu"), op, a, b)
    small = small.cpu().double()

    self.assertTrue(torch.isfinite(large).all())
    self.assertAlmostEqual(
        large.mean().item(), small.mean().item(), delta=0.01 * scale
    )
    self.assertAlmostEqual(
        large.std().item(), small.std().item(), delta=0.01 * small.std().item()
    )
    if op == "normal_":
      self.assertAlmostEqual(large.mean().item(), a, delta=0.1 * b)
      self.assertAlmostEqual(large.std().item(), b, delta=0.1 * b)
      self.assertLess((large - a).abs().max().item(), 7 * b)
      self.assertGreater((large - a).abs().max().item(), 2 * b)
    else:
      self.assertGreaterEqual(large.min().item(), a)
      self.assertLessEqual(large.max().item(), b)
      self.assertAlmostEqual(large.min().item(), a, delta=0.02 * scale)
      self.assertAlmostEqual(large.max().item(), b, delta=0.02 * scale)

  @parameterized.product(
      op=["normal_", "uniform_"],
      shape_and_dtype=[
          ((8192, 8192), torch.bfloat16),
          ((4096, 8192), torch.float32),
          ((2, 8192, 4096), torch.float32),
      ],
  )
  def test_large_fill_matches_consecutive_chunk_fills(
      self, op, shape_and_dtype
  ):
    shape, dtype = shape_and_dtype
    _, _, chunk_shape = _get_chunking(shape, dtype)
    num_chunks = math.prod(shape) // math.prod(chunk_shape)
    generator = torch.Generator(device="tpu")

    generator.manual_seed(7)
    large = _fill(
        torch.empty(shape, dtype=dtype, device="tpu"), op, 0.0, 1.0, generator
    ).cpu()
    offset_after_large = generator.get_offset()
    generator.manual_seed(7)
    chunks = [
        _fill(
            torch.empty(chunk_shape, dtype=dtype, device="tpu"),
            op,
            0.0,
            1.0,
            generator,
        ).cpu()
        for _ in range(num_chunks)
    ]
    self.assertEqual(offset_after_large, generator.get_offset())

    expected = _assemble_chunks(shape, dtype, chunks)
    # Each chunk uses its own part of the random stream.
    self.assertFalse(torch.equal(chunks[0], chunks[1]))
    if _CHUNKED:
      self.assertTrue(torch.equal(large, expected))
    else:
      self.assertFalse(torch.equal(large, expected))

  @parameterized.parameters("normal_", "uniform_")
  def test_large_fill_program_stack(self, op):
    # Random bits take 512 MiB, i.e. 8 chunks.
    t = torch.empty(16384, 16384, dtype=torch.bfloat16, device="tpu")
    _fill(t, op, 0.0, 0.02)
    reserved = _reserved_bytes()
    if _CHUNKED:
      self.assertLess(reserved, 256 * _MIB)
    else:
      self.assertGreaterEqual(reserved, 512 * _MIB)

  def test_unaligned_chunk_falls_back_without_rng_overlap(self):
    # 64 MiB + 4 B: splitting dim 0 into 2 chunks gives chunks whose bit count
    # is not a multiple of 128 bits (one Philox step), so GetRngFillChunking
    # falls back to the unchunked lowering rather than consuming more Philox
    # steps than the generator advances.
    shape = (2, 16777217)
    dtype = torch.bfloat16
    generator = torch.Generator(device="tpu")
    generator.manual_seed(7)
    large = torch.empty(shape, dtype=dtype, device="tpu").uniform_(
        0.0, 1.0, generator=generator
    )
    offset_after_large = generator.get_offset()
    expected_steps = -(-(math.prod(shape) * dtype.itemsize) // 16)
    self.assertEqual(offset_after_large, expected_steps)
    generator.manual_seed(7)
    _ = torch.empty((1, 16777217), dtype=dtype, device="tpu").uniform_(
        0.0, 1.0, generator=generator
    )
    chunk1 = torch.empty((1, 16777217), dtype=dtype, device="tpu").uniform_(
        0.0, 1.0, generator=generator
    )
    # Chunked execution would have started chunk 1 at the rounded-up offset
    # matching two consecutive chunk fills; falling back avoids that mismatch.
    self.assertFalse(torch.equal(large[1].cpu(), chunk1[0].cpu()))

  def test_compiled_large_normal(self):
    compiled = torch.compile(
        lambda t: t.normal_(0.0, 2.0), backend="tpu", fullgraph=True
    )
    t = compiled(torch.empty(4096, 8192, dtype=torch.float32, device="tpu"))
    vals = t.cpu().double()
    self.assertAlmostEqual(vals.mean().item(), 0.0, delta=0.01)
    self.assertAlmostEqual(vals.std().item(), 2.0, delta=0.01)


if __name__ == "__main__":
  absltest.main()
