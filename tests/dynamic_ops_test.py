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

"""Tests ops served by precompiled unbounded dynamic kernels."""

from collections.abc import Callable
import functools
import math
import types
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch_tpu._internal.compile import tpu_torch_compile
from torch_tpu._internal.utils import utils
from tests import op_testing
from tests import oss_utils


def _to_cpu(result: Any) -> Any:
  """Moves a tensor, or each tensor of a tuple of tensors, to the CPU."""
  if isinstance(result, tuple):
    return tuple(t.cpu() for t in result)
  return result.cpu()


class UnboundedDynamicKernelTestBase(op_testing.TorchTpuVsCpuTestBase):
  """Base class for tests of ops served by unbounded dynamic kernels."""

  def run_and_check_cache(
      self,
      op: Callable[..., Any],
      *inputs: torch.Tensor,
      served: bool,
      static_compilations: int = 1,
      expected: Any = None,
      dynamic_hits: int = 1,
  ) -> tuple[list[torch.Tensor], Any]:
    """Checks `op(*inputs)` on TPU vs CPU, input preservation, and cache stats.

    Expects `dynamic_hits` unbounded dynamic hits and 0 compilations if
    `served`, else 0 dynamic hits and `static_compilations` cache misses and
    compilations.
    """
    tpu_inputs = [x.to("tpu") for x in inputs]
    torch.accelerator.synchronize()

    before = torch.tpu._get_cache_stats()  # pylint: disable=protected-access
    result = op(*tpu_inputs)
    torch.accelerator.synchronize()
    after = torch.tpu._get_cache_stats()  # pylint: disable=protected-access

    self.assert_close(
        golden_result=op(*inputs) if expected is None else expected,
        torch_tpu_result=_to_cpu(result),
    )

    # Check input has not been modified
    for x, x_tpu in zip(inputs, tpu_inputs):
      self.assertTrue(
          torch.equal(
              x_tpu.cpu().flatten().view(torch.uint8),
              x.flatten().view(torch.uint8),
          ),
          "The op modified its input.",
      )

    hits = after.num_unbounded_dynamic_hits - before.num_unbounded_dynamic_hits
    compilations = after.num_compilations - before.num_compilations
    misses = (after.num_cache_reqs - after.num_cache_hits) - (
        before.num_cache_reqs - before.num_cache_hits
    )
    expected_compilations = 0 if served else static_compilations
    self.assertEqual(
        hits, dynamic_hits if served else 0, "unbounded dynamic hits"
    )
    self.assertEqual(compilations, expected_compilations, "compilations")
    self.assertEqual(misses, expected_compilations, "cache misses")
    return tpu_inputs, result


_ALL_NONZERO = -1

# Integer dtypes, and the signed dtype of the same width to build values in.
_NONZERO_SIGNED_VIEWS = types.MappingProxyType({
    torch.int32: torch.int32,
    torch.uint32: torch.int32,
    torch.int16: torch.int16,
    torch.uint16: torch.int16,
    torch.int8: torch.int8,
})

# Dtypes that the Mosaic nonzero kernels read as they are. The kernels of the
# other dtypes need an unbounded dynamic HLO bitcast, which libtpu supports
# from 0.0.54.
_NONZERO_KERNEL_DTYPES = frozenset(
    {torch.float32, torch.int32, torch.uint16, torch.uint8}
)

# Dtypes that the Mosaic unique kernels can't read, so their kernels need an
# unbounded dynamic HLO bitcast, to int16 and uint8; see `KernelInputType`.
_UNIQUE_BITCAST_DTYPES = frozenset({torch.float16, torch.bool})


def _bitcast_kernels_disabled() -> bool:
  """Returns whether this libtpu lacks unbounded dynamic HLO bitcasts."""
  return (
      oss_utils.is_oss()
      and (ver := utils.libtpu_version()) is not None
      and ver < (0, 0, 54)
  )


def _nonzero_kernels_disabled(dtype: torch.dtype) -> bool:
  """Returns whether this libtpu is too old for the `dtype` nonzero kernels."""
  return dtype not in _NONZERO_KERNEL_DTYPES and _bitcast_kernels_disabled()


def _unique_kernels_disabled(dtype: torch.dtype) -> bool:
  """Returns whether this libtpu is too old for the `dtype` unique kernels."""
  return dtype in _UNIQUE_BITCAST_DTYPES and _bitcast_kernels_disabled()


def _nonzero_case(
    shape: tuple[int, ...], k: int, dtype: torch.dtype = torch.float32
) -> tuple[str, torch.Tensor]:
  """Returns a (name, input) case with `k` (or `_ALL_NONZERO`) nonzeros."""
  size = math.prod(shape)
  suffix = "all_nonzero" if k == _ALL_NONZERO else f"k{k}"
  name = f"{'x'.join(map(str, shape)) or 'scalar'}_{suffix}"
  k = size if k == _ALL_NONZERO else k
  i = torch.arange(size)
  selected = (i + 1) * k // size != i * k // size
  if dtype.is_floating_point:
    # Spread inf/-2/subnormal/NaN nonzeros across +0.0 and -0.0 zeros.
    info = torch.finfo(dtype)
    subnormal = info.smallest_normal / 2
    if dtype == torch.bfloat16:
      # TPU flushes bfloat16 subnormals to zero.
      subnormal = info.smallest_normal
    x = torch.where(
        selected,
        torch.tensor([math.inf, -2.0, subnormal])[i % 3],
        torch.tensor([0.0, -0.0])[i % 2],
    ).to(dtype)
    if k:
      x[-1] = math.nan
  elif (signed := _NONZERO_SIGNED_VIEWS.get(dtype)) is not None:
    # Nonzeros with the sign (or high) bit, or only that bit, set.
    info = torch.iinfo(signed)
    values = torch.tensor([-1, info.min, info.max, 1], dtype=signed)
    x = torch.where(selected, values[i % 4], torch.zeros((), dtype=signed))
    x = x.view(dtype)
  else:
    x = selected.to(dtype)
  if dtype != torch.float32:
    name += "_" + str(dtype).removeprefix("torch.")
  return name, x.reshape(shape)


def _nonzero_golden(x: torch.Tensor) -> torch.Tensor:
  """Returns `torch.nonzero(x)` for dtypes that CPU torch doesn't support."""
  if x.dtype in (torch.uint16, torch.uint32):
    return torch.nonzero(x.view(_NONZERO_SIGNED_VIEWS[x.dtype]))
  return torch.nonzero(x)


_NONZERO_SERVED_CASES = (
    # Partial row block narrower than a 128-lane tile.
    _nonzero_case((5, 5), 3),
    _nonzero_case((5, 5), _ALL_NONZERO),
    # Several 1024-column tiles per row, the last one masked.
    _nonzero_case((9, 1100), 3),
    _nonzero_case((9, 1100), _ALL_NONZERO),
    # Rows wider than the kernel's 16384-column scratch window.
    _nonzero_case((5, 16385), 3),
    _nonzero_case((5, 16385), _ALL_NONZERO),
    # Around the kernel's 128-pair storage rows and 1024-pair flushes.
    _nonzero_case((9, 129), 127),
    _nonzero_case((9, 129), 128),
    _nonzero_case((9, 129), 129),
    _nonzero_case((9, 129), 1023),
    _nonzero_case((9, 129), 1024),
    _nonzero_case((9, 129), 1025),
    # 1-D at the edges of each default tile, T(128) to T(1024).
    _nonzero_case((2,), 2),
    _nonzero_case((16,), 5),
    _nonzero_case((128,), _ALL_NONZERO),
    _nonzero_case((129,), 2),
    _nonzero_case((256,), _ALL_NONZERO),
    _nonzero_case((257,), 3),
    _nonzero_case((512,), _ALL_NONZERO),
    _nonzero_case((513,), _ALL_NONZERO),
    # 1-D: single tile, masked last tile, and multiple 16384-element windows.
    _nonzero_case((1024,), 2),
    _nonzero_case((1024,), _ALL_NONZERO),
    _nonzero_case((3000,), 127),
    _nonzero_case((3000,), 128),
    _nonzero_case((3000,), 129),
    _nonzero_case((3000,), 1023),
    _nonzero_case((3000,), 1024),
    _nonzero_case((3000,), 1025),
    _nonzero_case((16385,), 2),
    _nonzero_case((40000,), 777),
    _nonzero_case((40000,), _ALL_NONZERO),
    # 3-D to 8-D: several row blocks with flushes spanning slices, wide rows,
    # then one case per rank. M is a multiple of 8 so that XLA, which picks the
    # input layout that pads least, defaults to row-major T(8,128).
    _nonzero_case((3, 16, 129), 1025),
    _nonzero_case((2, 8, 16385), 5),
    _nonzero_case((2, 3, 8, 129), _ALL_NONZERO),
    _nonzero_case((2, 1, 3, 8, 129), 777),
    _nonzero_case((1, 2, 1, 2, 8, 129), _ALL_NONZERO),
    _nonzero_case((2, 1, 2, 1, 2, 8, 129), 99),
    _nonzero_case((1, 2, 1, 2, 1, 2, 8, 129), _ALL_NONZERO),
    # U8, packed four rows (of 128 for 1-D) to a word: row counts that aren't a
    # multiple of four, several tiles per row, wide rows, flushes, the default
    # 1-D tiles T(512) and T(1024) around their boundary, then one case per
    # rank above two.
    _nonzero_case((5, 5), 3, torch.uint8),
    _nonzero_case((9, 1100), _ALL_NONZERO, torch.uint8),
    _nonzero_case((5, 16385), 3, torch.uint8),
    _nonzero_case((9, 129), 1025, torch.uint8),
    _nonzero_case((2,), 2, torch.uint8),
    _nonzero_case((129,), 2, torch.uint8),
    _nonzero_case((512,), _ALL_NONZERO, torch.uint8),
    _nonzero_case((513,), _ALL_NONZERO, torch.uint8),
    _nonzero_case((3000,), 1025, torch.uint8),
    _nonzero_case((40000,), 777, torch.uint8),
    _nonzero_case((3, 16, 129), 1025, torch.uint8),
    _nonzero_case((2, 8, 16385), 5, torch.uint8),
    _nonzero_case((2, 3, 8, 129), _ALL_NONZERO, torch.uint8),
    _nonzero_case((2, 1, 3, 8, 129), 777, torch.uint8),
    _nonzero_case((1, 2, 1, 2, 8, 129), _ALL_NONZERO, torch.uint8),
    _nonzero_case((2, 1, 2, 1, 2, 8, 129), 99, torch.uint8),
    _nonzero_case((1, 2, 1, 2, 1, 2, 8, 129), _ALL_NONZERO, torch.uint8),
    # S32 uses native S32 kernels; U32 reuses them, and S8 and bool the U8
    # kernels, via an HLO bitcast and a per-dtype mask: all bits of an integer,
    # all but the sign of a float.
    _nonzero_case((9, 1100), 1025, torch.int32),
    _nonzero_case((3000,), 1025, torch.int32),
    _nonzero_case((128,), _ALL_NONZERO, torch.int32),
    _nonzero_case((2, 3, 8, 129), 777, torch.int32),
    _nonzero_case((9, 129), 1025, torch.uint32),
    _nonzero_case((513,), 7, torch.uint32),
    _nonzero_case((5, 5), 3, torch.int8),
    _nonzero_case((513,), 7, torch.int8),
    _nonzero_case((2, 8, 129), 1025, torch.int8),
    _nonzero_case((129,), 5, torch.bool),
    _nonzero_case((513,), 7, torch.bool),
    _nonzero_case((9, 129), 10, torch.bool),
    _nonzero_case((2, 8, 129), 10, torch.bool),
    # 16-bit dtypes share U16 kernels, which pack two rows (of 128 for 1-D) to
    # a word: odd row counts, several tiles per row, wide rows, flushes, each
    # default 1-D tile from T(256) to T(1024), then N-D.
    _nonzero_case((17, 257), 5, torch.bfloat16),
    _nonzero_case((9, 1100), _ALL_NONZERO, torch.bfloat16),
    _nonzero_case((5, 16385), 1025, torch.bfloat16),
    _nonzero_case((16,), 5, torch.bfloat16),
    _nonzero_case((257,), 3, torch.bfloat16),
    _nonzero_case((513,), _ALL_NONZERO, torch.bfloat16),
    _nonzero_case((3000,), 1025, torch.bfloat16),
    _nonzero_case((40000,), 777, torch.bfloat16),
    _nonzero_case((2, 3, 8, 129), 777, torch.bfloat16),
    _nonzero_case((1, 2, 1, 2, 1, 2, 8, 129), _ALL_NONZERO, torch.bfloat16),
    _nonzero_case((9, 129), 1025, torch.float16),
    _nonzero_case((300,), 7, torch.float16),
    _nonzero_case((9, 129), 1025, torch.int16),
    _nonzero_case((40000,), 777, torch.int16),
    _nonzero_case((5, 5), 3, torch.uint16),
    _nonzero_case((2, 8, 129), 99, torch.uint16),
    # K <= rank rounded up to a power of two P: XLA's default S64[K,rank]
    # layout is row-major {1,0:T(B,128)}, B = K rounded up to a power of two,
    # rather than {0,1:T(P,128)}. Cover each B, and K = P at ranks 1 to 8.
    _nonzero_case((16,), 1),
    _nonzero_case((3000,), 1),
    _nonzero_case((17, 257), 1),
    _nonzero_case((17, 257), 2),
    _nonzero_case((2, 8, 129), 1),
    _nonzero_case((2, 8, 129), 3),
    _nonzero_case((2, 8, 129), 4),
    _nonzero_case((2, 2, 8, 129), 4),
    _nonzero_case((2, 1, 3, 8, 129), 5),
    _nonzero_case((1, 2, 1, 2, 8, 129), 8),
    _nonzero_case((2, 1, 2, 1, 2, 8, 129), 6),
    _nonzero_case((1, 2, 1, 2, 1, 2, 8, 129), 8),
    _nonzero_case((2, 8, 129), 2, torch.uint8),
    _nonzero_case((9, 129), 2, torch.bfloat16),
)

_NONZERO_NOT_SERVED_CASES = (
    # Default input layout isn't row-major with T(8,128) tiles.
    _nonzero_case((3, 7), 5),
    _nonzero_case((5, 1), 5),
    _nonzero_case((5, 3), 5),
    _nonzero_case((2, 4, 4), 5),
    # Nor is it T(8,128)(4,1) for 8-bit dtypes, e.g. T(32,128)(4,1) when M is
    # a multiple of 32, or T(8,128)(2,1) for 16-bit dtypes.
    _nonzero_case((3, 7), 5, torch.uint8),
    _nonzero_case((32, 129), 5, torch.uint8),
    _nonzero_case((32, 129), 5, torch.bool),
    _nonzero_case((3, 7), 5, torch.bfloat16),
    # K = 0, or a 0-d input, whose (K, 0) result holds no indices, skips the
    # index graph.
    _nonzero_case((17, 257), 0),
    _nonzero_case((3000,), 0),
    _nonzero_case((), 0),
    _nonzero_case((), 1),
    # 64-bit dtype, or rank above 8.
    _nonzero_case((17, 257), 5, torch.int64),
    _nonzero_case((1,) * 7 + (5, 5), 10),
)


def _sort_case(n: int, repeated: bool) -> torch.Tensor:
  """Returns `n` int32 keys, distinct unless `repeated`, with the extremes."""
  generator = torch.Generator().manual_seed(n)
  if repeated:
    x = torch.randint(-8, 9, (n,), generator=generator, dtype=torch.int32)
  else:
    x = (torch.randperm(n, generator=generator) - n // 2).to(torch.int32)
  x[1] = torch.iinfo(torch.int32).min
  x[n // 2] = torch.iinfo(torch.int32).max
  return x


# The opt-in sort kernel serves ascending sorts of 1024 int32 elements along
# dim -1. It is stable, so unstable sorts get distinct keys, whose sorted
# indices are unique.
_SORT_SERVED_CASES = (
    ("default", _sort_case(1024, repeated=False), {}),
    ("stable", _sort_case(1024, repeated=True), {"stable": True}),
)

_SORT_NOT_SERVED_CASES = (
    ("descending", _sort_case(1024, repeated=False), {"descending": True}),
    ("dim_0", _sort_case(1024, repeated=False), {"dim": 0}),
    ("n_1023", _sort_case(1023, repeated=False), {}),
    ("n_2048", _sort_case(2048, repeated=False), {}),
    ("rank_2", _sort_case(1024, repeated=False).reshape(8, 128), {}),
    ("float32", _sort_case(1024, repeated=False).float(), {}),
)


def _mm_case(
    m: int, k: int, n: int, dtype: torch.dtype = torch.float32
) -> tuple[str, torch.Tensor, torch.Tensor]:
  """Returns a (name, a, b) case for an [m, k] @ [k, n] product.

  The operands hold small integers, so that the result is exact at any matmul
  precision.
  """
  generator = torch.Generator().manual_seed(m + k + n)
  a = torch.randint(-4, 5, (m, k), generator=generator).to(dtype)
  b = torch.randint(-4, 5, (k, n), generator=generator).to(dtype)
  name = f"{m}x{k}x{n}_" + str(dtype).removeprefix("torch.")
  return name, a, b


# The opt-in matmul kernel serves 2-D float32 and bfloat16 products whose
# operands and result all have the row-major T(8,128) layout. XLA defaults to
# the layout that pads least, e.g. a column-major one for a (600, 700) matrix.
# The kernel computes 512x512 output blocks in 512-deep contraction steps.
_MM_SERVED_CASES = (
    # One block, full or partial.
    _mm_case(512, 512, 512),
    _mm_case(5, 5, 5),
    # Partial edge blocks along M, N and K.
    _mm_case(600, 768, 640),
    _mm_case(300, 300, 1300),
    _mm_case(16, 1100, 1280),
    # bfloat16 rows are padded to 8 in HBM, but to 16 in VMEM.
    _mm_case(512, 512, 512, torch.bfloat16),
    _mm_case(1000, 640, 512, torch.bfloat16),
    _mm_case(24, 256, 128, torch.bfloat16),
    # Mid-lane-tile and mid-row-tile K tail in bfloat16, 3 blocks per program.
    _mm_case(600, 1100, 1280, torch.bfloat16),
)

_MM_NOT_SERVED_CASES = (
    # Default layout of an operand isn't row-major T(8,128).
    _mm_case(3, 128, 128),
    _mm_case(1000, 48, 256),
    # Empty product.
    _mm_case(16, 0, 128),
    # Not float32 or bfloat16.
    _mm_case(16, 128, 128, torch.float64),
)


def _unique_case(
    n: int, u: int, dtype: torch.dtype = torch.int32
) -> tuple[str, torch.Tensor]:
  """Returns a (name, input) case of `n` shuffled elements with `u` uniques."""
  name = f"n{n}_u{u}_{str(dtype).removeprefix('torch.')}"
  generator = torch.Generator().manual_seed(n + u)
  values = torch.arange(u) - u // 2
  x = values[torch.arange(n) % u][torch.randperm(n, generator=generator)]
  return name, x.to(dtype)


def _unique_runs_case(lengths: tuple[int, ...]) -> tuple[str, torch.Tensor]:
  """Returns a (name, input) case of shuffled int32 runs of `lengths`."""
  name = "runs_" + "_".join(map(str, lengths))
  generator = torch.Generator().manual_seed(len(lengths))
  x = torch.repeat_interleave(torch.arange(len(lengths)), torch.tensor(lengths))
  return name, x[torch.randperm(len(x), generator=generator)].to(torch.int32)


# The kernels serve the values and counts graphs of int32, float32, bfloat16,
# float16, int16, int8, uint8 and bool inputs of any rank (`UniqueSortAndCount`
# flattens to a 1-D sorted tensor), one kernel per graph, dtype and XLA default
# 1-D input tile (N rounded up to a power of two in [128, 1024], or in
# [128 * P, 1024] for dtypes that pack P = 2 or 4 128-element rows to a word).
_UNIQUE_SERVED_CASES = (
    # All four input tiles T(128..1024) and all four output tiles T(128..1024).
    _unique_case(1, 1),
    _unique_case(129, 2),
    _unique_case(257, 200),
    _unique_case(512, 300),
    _unique_case(1025, 1025),
    # Multi-window input with staging flushes and a partial tail.
    _unique_case(40000, 1025),
    # Many unique values, where the XLA path is slowest.
    _unique_case(262144, 262144),
    # All-equal input spanning two tiles: no tile has a run start after
    # element 0, so the only count is the last run's.
    _unique_case(2048, 1),
    # Runs spanning many tiles and windows that have no run start.
    _unique_case(40000, 3),
    # Unequal run lengths, so that a count written for the wrong run differs.
    _unique_runs_case((1, 1500, 3, 700, 1, 2049, 5, 1024, 2)),
    # Higher-rank input flattened by UniqueSortAndCount.
    (
        "shape_32x128_u300_int32",
        _unique_case(32 * 128, 300)[1].reshape(32, 128),
    ),
    # float32: all four input and output tiles, and multiple windows.
    _unique_case(1, 1, torch.float32),
    _unique_case(129, 2, torch.float32),
    _unique_case(257, 200, torch.float32),
    _unique_case(512, 300, torch.float32),
    _unique_case(40000, 1025, torch.float32),
    # -0.0 and +0.0 are one run, and a NaN after a number starts a run. With
    # more NaNs, their inverse indices would depend on the sort order.
    (
        "special_float32",
        torch.tensor(
            [0.0, -0.0, 1.5, float("-inf")] * 50
            + [float("nan"), float("inf"), -1.5, 0.0]
        ),
    ),
    # 16-bit dtypes: all three input and output tiles T(256..1024), packed
    # output rows with an odd number of 128-value rows, and multiple windows.
    # bfloat16 represents the integers in [-256, 256] exactly.
    _unique_case(1, 1, torch.bfloat16),
    _unique_case(300, 129, torch.bfloat16),
    _unique_case(40000, 257, torch.bfloat16),
    _unique_case(257, 200, torch.float16),
    _unique_case(1025, 1025, torch.float16),
    _unique_case(40000, 3000, torch.float16),
    _unique_case(129, 2, torch.int16),
    _unique_case(512, 300, torch.int16),
    _unique_case(40000, 1025, torch.int16),
    # Packed values end to end: U > 1024 values flush the staged output twice,
    # U % 256 != 0 leaves a partial last row of word pairs, and negative values
    # check that each value's high bits are masked off its packed neighbor.
    _unique_case(5000, 2500, torch.int16),
    # Negative values, whose high bits must not spill into the packed
    # neighbor, ±0 and a NaN.
    (
        "special_bfloat16",
        torch.tensor(
            [0.0, -0.0, -1.5, float("-inf")] * 50
            + [float("nan"), float("inf"), -2.0, 0.0],
            dtype=torch.bfloat16,
        ),
    ),
    # float16 subnormals widen to normal float32s, so they aren't flushed.
    (
        "special_float16",
        torch.tensor(
            [0.0, -0.0, -1.5, float("-inf"), 1e-5, -1e-5] * 50
            + [float("nan"), float("inf"), -2.0, 0.0, 2e-5],
            dtype=torch.float16,
        ),
    ),
    # 8-bit dtypes: both input tiles T(512) and T(1024), outputs with one to
    # four 128-value rows packed into a word, and multiple windows.
    _unique_case(1, 1, torch.int8),
    _unique_case(513, 129, torch.int8),
    _unique_case(40000, 256, torch.int8),
    # Packed values end to end: int8 has at most 256 values, so U < 1024 and
    # nothing is flushed before `Finish`, which writes a partial last row of
    # word quadruples (U % 512 != 0). Negative values check that each value's
    # high bits are masked off its packed neighbors.
    _unique_case(1000, 200, torch.int8),
    _unique_case(300, 200, torch.uint8),
    _unique_case(40000, 3, torch.uint8),
    _unique_case(1, 1, torch.bool),
    _unique_case(2048, 1, torch.bool),
    _unique_case(40000, 2, torch.bool),
)

_UNIQUE_NOT_SERVED_CASES = (
    # Not int32, float32, bfloat16, float16, int16, int8, uint8 or bool.
    _unique_case(3000, 777, torch.int64),
)


class DynamicOpsTest(UnboundedDynamicKernelTestBase):

  @parameterized.named_parameters(*_NONZERO_SERVED_CASES)
  # TODO(suzukiryo): Re-enable after nonzero migrates to op-name registry.
  @absltest.skip("Unbounded dynamic nonzero kernel not yet migrated.")
  def test_nonzero_served(self, x: torch.Tensor):
    if _nonzero_kernels_disabled(x.dtype):
      torch.tpu._clear_cache()  # pylint: disable=protected-access
      torch.nonzero(torch.zeros_like(x).to("tpu"))  # Warm up the count graph.
      self.run_and_check_cache(
          torch.nonzero, x, served=False, expected=_nonzero_golden(x)
      )
      return

    # Warm up the dynamic index kernel and this shape's static count graph
    # (a CPU-to-TPU copy avoids fusing constant ops into either graph).
    torch.nonzero(torch.ones_like(x).to("tpu"))

    (x_tpu,), result = self.run_and_check_cache(
        torch.nonzero, x, served=True, expected=_nonzero_golden(x)
    )

    # XLA's default 1-D tile: N rounded up to a power of two in
    # [128 * per_word, 1024]. Narrower dtypes pack `per_word` rows (of 128 for
    # 1-D) to a word.
    per_word = 4 // x.element_size()
    tile_1d = min(max(128 * per_word, 1 << (x.numel() - 1).bit_length()), 1024)
    if per_word == 1:
      tiles_1d = [[tile_1d]]
      tiles = [[8, 128]]
    else:
      tiles_1d = [[tile_1d], [128], [per_word, 1]]
      tiles = [[8, 128], [per_word, 1]]
    # (minor_to_major, tiles, element_size_in_bits); see nonzero_indices.h.
    self.assertEqual(
        torch.tpu.get_device_layout_if_materialized(x_tpu),
        ([0], tiles_1d, 0)
        if x.ndim == 1
        else (list(range(x.ndim))[::-1], tiles, 0),
    )
    # XLA's default S64[K,rank] layout; see nonzero_indices.h.
    k = result.shape[0]
    p = 1 << (x.ndim - 1).bit_length()
    self.assertEqual(
        torch.tpu.get_device_layout_if_materialized(result),
        ([0, 1], [[p, 128]], 0)
        if k > p
        else ([1, 0], [[1 << (k - 1).bit_length(), 128]], 0),
    )

  @parameterized.named_parameters(("1d", (3000,)), ("2d", (9, 129)))
  # TODO(suzukiryo): Re-enable after nonzero migrates to op-name registry.
  @absltest.skip("Unbounded dynamic nonzero kernel not yet migrated.")
  def test_nonzero_bfloat16_subnormals_are_zero(self, shape: tuple[int, ...]):
    if _nonzero_kernels_disabled(torch.bfloat16):
      self.skipTest("libtpu is too old for the bfloat16 nonzero kernels.")
    # TPU computations flush bfloat16 subnormals to zero as they read them, so
    # the count graph doesn't count them, unlike CPU torch.nonzero, and the
    # index kernel must not find them either: it only looks at the exponent.
    # The smallest, the largest and a negative subnormal, the smallest normal,
    # 1.0, 0.0 and -0.0.
    bits = torch.tensor(
        [0x0001, 0x007F, 0x0040 - 0x8000, 0x0080, 0x3F80, 0x0000, -0x8000],
        dtype=torch.int16,
    )
    is_nonzero = torch.tensor([False, False, False, True, True, False, False])
    i = torch.arange(math.prod(shape)) % len(bits)
    x = bits[i].view(torch.bfloat16).reshape(shape)
    # Warm up the dynamic index kernel and this shape's static count graph.
    torch.nonzero(torch.ones_like(x).to("tpu"))

    self.run_and_check_cache(
        torch.nonzero,
        x,
        served=True,
        expected=torch.nonzero(is_nonzero[i].reshape(shape)),
    )

  # TODO(suzukiryo): Re-enable after nonzero migrates to op-name registry.
  @absltest.skip("Unbounded dynamic nonzero kernel not yet migrated.")
  def test_nonzero_bfloat16_deferred_subnormals_are_zero(self):
    # Deferred constant-foldable bfloat16 subnormals must fold to zero in
    # GetNonzeroMask so host HloConstantFolding agrees with TPU and the
    # precompiled kernel's exponent-only mask (0x7f80).
    x_all_subnormal = torch.flip(
        torch.ones((9, 128), dtype=torch.int16, device="tpu").view(
            torch.bfloat16
        ),
        [0],
    )
    self.assert_close(
        golden_result=torch.empty((0, 2), dtype=torch.int64),
        torch_tpu_result=torch.nonzero(x_all_subnormal).cpu(),
    )

    expected_hits = 0 if _nonzero_kernels_disabled(torch.bfloat16) else 1
    # Warm up the 2-D bfloat16 index kernel so the mixed deferred input below
    # exercises it directly when supported by this libtpu.
    torch.tpu._clear_cache()  # pylint: disable=protected-access
    before_warmup = torch.tpu._get_cache_stats()  # pylint: disable=protected-access
    torch.nonzero(torch.ones((9, 128), dtype=torch.bfloat16).to("tpu"))
    torch.accelerator.synchronize()
    after_warmup = torch.tpu._get_cache_stats()  # pylint: disable=protected-access
    self.assertEqual(
        after_warmup.num_unbounded_dynamic_hits
        - before_warmup.num_unbounded_dynamic_hits,
        expected_hits,
    )

    before = torch.tpu._get_cache_stats()  # pylint: disable=protected-access
    x_mixed = torch.cat(
        [
            torch.ones((8, 128), dtype=torch.int16, device="tpu").view(
                torch.bfloat16
            ),
            torch.ones((1, 128), dtype=torch.bfloat16, device="tpu"),
        ],
        dim=0,
    )
    result = torch.nonzero(x_mixed)
    torch.accelerator.synchronize()
    after = torch.tpu._get_cache_stats()  # pylint: disable=protected-access

    expected = torch.stack(
        [torch.full((128,), 8, dtype=torch.int64), torch.arange(128)], dim=1
    )
    self.assert_close(golden_result=expected, torch_tpu_result=result.cpu())
    self.assertEqual(
        after.num_unbounded_dynamic_hits - before.num_unbounded_dynamic_hits,
        expected_hits,
    )

  @parameterized.named_parameters(*_NONZERO_NOT_SERVED_CASES)
  def test_nonzero_not_served(self, x: torch.Tensor):
    torch.tpu._clear_cache()  # pylint: disable=protected-access
    torch.nonzero(torch.zeros_like(x).to("tpu"))  # Warm up the count graph.

    self.run_and_check_cache(
        torch.nonzero,
        x,
        served=False,
        static_compilations=1 if x.count_nonzero() and x.ndim else 0,
    )

  # TODO(suzukiryo): Re-enable after nonzero migrates to op-name registry.
  @absltest.skip("Unbounded dynamic nonzero kernel not yet migrated.")
  def test_nonzero_bounded_dynamic_input_not_served(self):
    # Bounded-dynamic on-device buffers carry padded upper-bound extents (rows
    # [9, 16) in the second 8-row tile hold nonzero padding from `x + 1.0`, and
    # rows [16, 64) hold unwritten HBM contents). CompilationCache must skip
    # unbounded dynamic kernels for them so torch.nonzero falls back to XLA
    # instead of scanning past the logical rows.
    self.addCleanup(torch._dynamo.reset)  # pylint: disable=protected-access
    torch.tpu._clear_cache()  # pylint: disable=protected-access

    x_cpu = torch.full((9, 129), -1.0)
    x_cpu[0, :10] = 1.0

    # Warm up the 2-D F32 unbounded dynamic kernel and (9, 129) count graph
    # via a CPU-to-TPU copy so `ones` does not fuse into `nonzero`.
    before_warmup = torch.tpu._get_cache_stats()  # pylint: disable=protected-access
    torch.nonzero(torch.ones_like(x_cpu).to("tpu"))
    torch.accelerator.synchronize()
    after_warmup = torch.tpu._get_cache_stats()  # pylint: disable=protected-access
    self.assertEqual(
        after_warmup.num_unbounded_dynamic_hits
        - before_warmup.num_unbounded_dynamic_hits,
        1,
    )

    compiled_fn = torch.compile(lambda t: t + 1.0, backend="tpu")
    x_tpu = x_cpu.to("tpu")
    torch._dynamo.mark_dynamic(x_tpu, 0, min=2, max=64)  # pylint: disable=protected-access
    y_tpu = compiled_fn(x_tpu)
    torch.accelerator.synchronize()
    self.assertTrue(tpu_torch_compile.is_device_shape_dynamic(y_tpu))

    before = torch.tpu._get_cache_stats()  # pylint: disable=protected-access
    result = torch.nonzero(y_tpu)
    torch.accelerator.synchronize()
    after = torch.tpu._get_cache_stats()  # pylint: disable=protected-access

    self.assert_close(
        golden_result=torch.nonzero(x_cpu + 1.0),
        torch_tpu_result=result.cpu(),
    )
    self.assertEqual(
        after.num_unbounded_dynamic_hits - before.num_unbounded_dynamic_hits,
        0,
    )
    self.assertEqual(after.num_compilations - before.num_compilations, 1)

  @parameterized.named_parameters(*_SORT_SERVED_CASES)
  # TODO(suzukiryo): Re-enable after sort migrates to op-name registry.
  @absltest.skip("Unbounded dynamic sort kernel not yet migrated.")
  def test_sort_served(self, x: torch.Tensor, kwargs: dict[str, Any]):
    sort = functools.partial(torch.sort, **kwargs)
    sort(torch.zeros_like(x).to("tpu"))  # Warm up the opt-in kernel.

    self.run_and_check_cache(sort, x, served=True)

  # TODO(suzukiryo): Re-enable after sort migrates to op-name registry.
  @absltest.skip("Unbounded dynamic sort kernel not yet migrated.")
  def test_sort_shares_the_stable_kernel(self):
    # Unstable sorts are served by the stable sort's kernel, so once a stable
    # sort has loaded it, an unstable sort compiles nothing.
    torch.tpu._clear_cache()  # pylint: disable=protected-access
    x = _sort_case(1024, repeated=False)
    torch.sort(torch.zeros_like(x).to("tpu"), stable=True)

    self.run_and_check_cache(torch.sort, x, served=True)

  @parameterized.named_parameters(*_SORT_NOT_SERVED_CASES)
  def test_sort_not_served(self, x: torch.Tensor, kwargs: dict[str, Any]):
    torch.tpu._clear_cache()  # pylint: disable=protected-access

    self.run_and_check_cache(
        functools.partial(torch.sort, **kwargs), x, served=False
    )

  @parameterized.named_parameters(*_MM_SERVED_CASES)
  # TODO(suzukiryo): Re-enable after matmul migrates to op-name registry.
  @absltest.skip("Unbounded dynamic matmul kernel not yet migrated.")
  def test_mm_served(self, a: torch.Tensor, b: torch.Tensor):
    # Warm up the opt-in kernel on a different shape so the call below proves
    # one executable serves any shape without recompiling.
    torch.mm(
        torch.zeros(16, 128, dtype=a.dtype).to("tpu"),
        torch.zeros(128, 128, dtype=b.dtype).to("tpu"),
    )

    tpu_inputs, result = self.run_and_check_cache(torch.mm, a, b, served=True)

    # (minor_to_major, tiles, element_size_in_bits); see matmul.h.
    tiles = [[8, 128], [2, 1]] if a.dtype == torch.bfloat16 else [[8, 128]]
    for x in (*tpu_inputs, result):
      self.assertEqual(
          torch.tpu.get_device_layout_if_materialized(x), ([1, 0], tiles, 0)
      )

  @parameterized.named_parameters(*_MM_NOT_SERVED_CASES)
  def test_mm_not_served(self, a: torch.Tensor, b: torch.Tensor):
    torch.tpu._clear_cache()  # pylint: disable=protected-access

    self.run_and_check_cache(torch.mm, a, b, served=False)

  @parameterized.named_parameters(
      ("default", torch.tpu.Precision.DEFAULT, 0.0),
      ("high", torch.tpu.Precision.HIGH, None),
      ("highest", torch.tpu.Precision.HIGHEST, None),
  )
  # TODO(suzukiryo): Re-enable after matmul migrates to op-name registry.
  @absltest.skip("Unbounded dynamic matmul kernel not yet migrated.")
  def test_mm_served_at_precision(
      self, precision: torch.tpu.Precision, expected_value: float | None
  ):
    # Each pair of products cancels down to 2**-8, which the single bfloat16
    # pass of the default precision rounds away (giving 0 instead of 1).
    a = torch.tensor([1 + 2**-8, -1.0]).repeat(16, 256)
    b = torch.ones(512, 128)
    expected = (
        None
        if expected_value is None
        else torch.full((16, 128), expected_value)
    )

    with torch.tpu.precision(precision):
      # Warm up the opt-in kernel on a different shape.
      torch.mm(
          torch.zeros(16, 128).to("tpu"),
          torch.zeros(128, 128).to("tpu"),
      )

      self.run_and_check_cache(torch.mm, a, b, served=True, expected=expected)

  # TODO(suzukiryo): Re-enable after matmul migrates to op-name registry.
  @absltest.skip("Unbounded dynamic matmul kernel not yet migrated.")
  def test_mm_bfloat16_shares_the_default_precision_kernel(self):
    # bfloat16 products are served by one kernel at every precision, so once
    # the default precision has loaded it, another precision compiles nothing.
    torch.tpu._clear_cache()  # pylint: disable=protected-access
    _, a, b = _mm_case(24, 256, 128, torch.bfloat16)
    torch.mm(torch.zeros_like(a).to("tpu"), torch.zeros_like(b).to("tpu"))

    with torch.tpu.precision(torch.tpu.Precision.HIGHEST):
      self.run_and_check_cache(torch.mm, a, b, served=True)

  # TODO(suzukiryo): Re-enable after matmul migrates to op-name registry.
  @absltest.skip("Unbounded dynamic matmul kernel not yet migrated.")
  def test_mm_served_back_to_back(self):
    # Launches overlap on the device, so a copy running past the end of its
    # buffer corrupts the next launch. 1000 bfloat16 rows end mid VMEM tile.
    _, a, b = _mm_case(1000, 640, 512, torch.bfloat16)
    a_tpu, b_tpu = a.to("tpu"), b.to("tpu")
    before = torch.tpu._get_cache_stats()  # pylint: disable=protected-access

    results = [torch.mm(a_tpu, b_tpu) for _ in range(8)]
    torch.accelerator.synchronize()

    after = torch.tpu._get_cache_stats()  # pylint: disable=protected-access
    self.assertEqual(
        after.num_unbounded_dynamic_hits - before.num_unbounded_dynamic_hits, 8
    )
    for result in results:
      self.assert_close(
          golden_result=torch.mm(a, b), torch_tpu_result=result.cpu()
      )

  @parameterized.named_parameters(
      (
          f"{name}_inverse{return_inverse}_counts{return_counts}",
          x,
          return_inverse,
          return_counts,
      )
      for name, x in _UNIQUE_SERVED_CASES
      for return_inverse in (False, True)
      for return_counts in (False, True)
  )
  # TODO(suzukiryo): Re-enable after unique migrates to op-name registry.
  @absltest.skip("Unbounded dynamic unique kernel not yet migrated.")
  def test_unique_served(
      self, x: torch.Tensor, return_inverse: bool, return_counts: bool
  ):
    unique = functools.partial(
        torch.unique, return_inverse=return_inverse, return_counts=return_counts
    )
    # Warm up this size's sort graph, and the kernels, with one unique value.
    unique(torch.zeros_like(x).to("tpu"))

    if _unique_kernels_disabled(x.dtype):
      # The values graph, and the counts graph if requested, compile
      # statically, unless the warm-up already compiled them for U = 1.
      one_value = torch.unique(x).numel() == 1
      self.run_and_check_cache(
          unique,
          x,
          served=False,
          static_compilations=0 if one_value else 1 + return_counts,
      )
      return

    _, result = self.run_and_check_cache(
        unique, x, served=True, dynamic_hits=2 if return_counts else 1
    )
    outputs = result if isinstance(result, tuple) else (result,)
    served_outputs = [outputs[0]] + ([outputs[-1]] if return_counts else [])
    for output in served_outputs:
      # (minor_to_major, tiles, element_size_in_bits); see unique.h.
      packing = 4 // output.element_size() if output.element_size() < 4 else 1
      tile = 1 << (output.numel() - 1).bit_length()
      tile = min(max(128 * packing, tile), 1024)
      tiles = [[tile]] + ([[128], [packing, 1]] if packing > 1 else [])
      self.assertEqual(
          torch.tpu.get_device_layout_if_materialized(output), ([0], tiles, 0)
      )

  @parameterized.named_parameters(
      (f"{name}_counts{return_counts}", x, return_counts)
      for name, x in _UNIQUE_NOT_SERVED_CASES
      for return_counts in (False, True)
  )
  def test_unique_not_served(self, x: torch.Tensor, return_counts: bool):
    unique = functools.partial(torch.unique, return_counts=return_counts)
    torch.tpu._clear_cache()  # pylint: disable=protected-access
    unique(torch.zeros_like(x).to("tpu"))  # Warm up the sort graph.

    # The values graph, and the counts graph if requested, compile statically.
    self.run_and_check_cache(
        unique,
        x,
        served=False,
        static_compilations=2 if return_counts else 1,
    )

  @parameterized.named_parameters(
      ("float32", torch.float32, 1e-40), ("bfloat16", torch.bfloat16, 1e-39)
  )
  # TODO(suzukiryo): Re-enable after unique migrates to op-name registry.
  @absltest.skip("Unbounded dynamic unique kernel not yet migrated.")
  def test_unique_served_flushes_subnormals(
      self, dtype: torch.dtype, subnormal: float
  ):
    # Like TPU float comparisons, and unlike PyTorch on CPU, the static
    # UniqueSortAndCount graph that computes the number of unique values treats
    # float32 and bfloat16 subnormals as zero. The kernels must agree with it,
    # so compare with the CPU result for the input with its subnormals flushed.
    x = torch.tensor(
        [0.0, subnormal, -subnormal, 2 * subnormal, -0.0, 1.5] * 100
        + [float("nan"), float("inf")],
        dtype=dtype,
    )
    flushed = torch.where(
        x.abs() < torch.finfo(dtype).tiny, torch.zeros_like(x), x
    )
    unique = functools.partial(torch.unique, return_counts=True)
    unique(torch.zeros_like(x).to("tpu"))  # Warm up the sort graph.

    self.run_and_check_cache(
        unique, x, served=True, dynamic_hits=2, expected=unique(flushed)
    )

  @parameterized.product(
      dtype=(torch.float32, torch.bfloat16, torch.float16),
      return_counts=(False, True),
  )
  # TODO(suzukiryo): Re-enable after unique migrates to op-name registry.
  @absltest.skip("Unbounded dynamic unique kernel not yet migrated.")
  def test_unique_served_adjacent_nans(
      self, dtype: torch.dtype, return_counts: bool
  ):
    # NaNs with the same bits sort next to each other, and each is its own
    # unique value. Without `return_inverse`, since the inverse indices of
    # several NaNs would depend on the sort order.
    x = torch.tensor(
        [1.5, float("nan"), -2.0, float("nan"), 0.0] * 60
        + [float("nan"), float("inf")],
        dtype=dtype,
    )
    unique = functools.partial(torch.unique, return_counts=return_counts)
    unique(torch.zeros_like(x).to("tpu"))  # Warm up the sort graph.

    if _unique_kernels_disabled(dtype):
      self.run_and_check_cache(
          unique, x, served=False, static_compilations=1 + return_counts
      )
      return
    self.run_and_check_cache(
        unique, x, served=True, dynamic_hits=2 if return_counts else 1
    )


if __name__ == "__main__":
  absltest.main()
