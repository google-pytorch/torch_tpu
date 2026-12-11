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

"""32-bit plane bound helpers for wide (64/128-bit) dynamic TPU tensors."""

from __future__ import annotations

from collections.abc import Sequence
import itertools
import math
from typing import Any

import torch
from torch_tpu._internal.compile import tpu_torch_compile

_PLANE_ELEMENT_BYTES = 4
_WIDE_DYNAMIC_PLANE_LIMIT_BYTES = 1 << 31
_SUBLANE_COUNT = 8
_LANE_COUNT = 128
_CHUNK_ELEMENTS = _SUBLANE_COUNT * _LANE_COUNT


def _round_up(value: int, alignment: int) -> int:
  """Rounds `value` up to the next multiple of `alignment`."""
  return ((value + alignment - 1) // alignment) * alignment


def _pad_second_minor_compact(size: int) -> int:
  """Matches XLA Pad2ndMinorCompact for 32-bit planes."""
  if size < _SUBLANE_COUNT:
    return 1 << (size - 1).bit_length()
  return _round_up(size, _SUBLANE_COUNT)


def _extract_layout(
    layout: Any,
    rank: int,
) -> tuple[tuple[int, ...], tuple[int, ...] | None] | None:
  """Extracts `(minor_to_major, top_tile)` from a PyLayout tuple or axis list.

  Args:
    layout: A PyLayout tuple `(minor_to_major, tiles, ...)`, an axis list, or
      `None`.
    rank: Expected tensor rank.

  Returns:
    A `(minor_to_major, top_tile)` pair, or `None` if `layout` has an
    unsupported type, its rank does not match `rank`, or `minor_to_major` is
    not a valid permutation of `range(rank)`. `top_tile` is `None` when
    `layout` is an axis list or does not include a valid non-empty positive
    outermost tile of length `<= rank`.
  """
  if isinstance(layout, tuple) and layout and not isinstance(layout[0], int):
    minor_to_major = layout[0]
    tiles = layout[1] if len(layout) >= 2 else None
  elif isinstance(layout, (list, tuple)):
    minor_to_major = layout
    tiles = None
  else:
    return None
  if (
      not isinstance(minor_to_major, (list, tuple))
      or not minor_to_major
      or len(minor_to_major) != rank
      or set(minor_to_major) != set(range(rank))
  ):
    return None
  # XLA layouts store nested tiles outer-to-inner (e.g. [(8, 128), (2, 1)]).
  # Only the outermost tile (`tiles[0]`) pads logical dimensions and sets the
  # allocated 32-bit plane byte size; inner tiles subdivide outer tiles.
  top_tile = None
  if (
      isinstance(tiles, (list, tuple))
      and tiles
      and isinstance(tiles[0], (list, tuple))
      and tiles[0]
      and len(tiles[0]) <= rank
      and all(
          isinstance(tile_dim, int) and tile_dim > 0 for tile_dim in tiles[0]
      )
  ):
    top_tile = tuple(tiles[0])
  return tuple(minor_to_major), top_tile


def _plane_bytes_for_layout(
    bounded_shape: Sequence[int],
    minor_to_major: Sequence[int],
    top_tile: Sequence[int] | None = None,
) -> int:
  """Returns one 32-bit plane's tiled byte size for a given layout.

  Args:
    bounded_shape: Upper-bound static shape of the tensor.
    minor_to_major: Physical dimension order from minor to major.
    top_tile: Optional outermost tile shape. When `None`, computes compact TPU
      tiling from `bounded_shape` and `minor_to_major`.
  """
  if top_tile is None:
    if len(bounded_shape) == 1:
      top_tile = (_CHUNK_ELEMENTS,)
    else:
      top_tile = (
          _pad_second_minor_compact(bounded_shape[minor_to_major[1]]),
          _LANE_COUNT,
      )
  physical_dims = [bounded_shape[axis] for axis in reversed(minor_to_major)]
  tile_rank = len(top_tile)
  padded_tail = math.prod(
      _round_up(dim, tile_dim)
      for dim, tile_dim in zip(
          physical_dims[-tile_rank:], top_tile, strict=True
      )
  )
  return (
      math.prod(physical_dims[:-tile_rank]) * padded_tail * _PLANE_ELEMENT_BYTES
  )


def _default_minor_to_major(shape: Sequence[int]) -> tuple[int, ...]:
  """Mirrors XLA ChooseCompactLayoutForEntryComputationShape axis order."""
  rank = len(shape)
  if rank == 1:
    return (0,)
  total_elements = math.prod(shape)
  lane, sublane = min(
      itertools.permutations(range(rank - 1, -1, -1), 2),
      key=lambda pair: (
          (total_elements // (shape[pair[0]] * shape[pair[1]]))
          * _pad_second_minor_compact(shape[pair[1]])
          * _round_up(shape[pair[0]], _LANE_COUNT)
      ),
  )
  return (
      lane,
      sublane,
      *(
          axis
          for axis in range(rank - 1, -1, -1)
          if axis not in (lane, sublane)
      ),
  )


def _plane_bytes_for_default_layout(
    bounded_shape: Sequence[int],
    dtype: torch.dtype,
    layout_shape: Sequence[int],
) -> int:
  """Returns `bounded_shape` plane bytes for `layout_shape`'s default layout."""
  rank = len(bounded_shape)
  resolved = _extract_layout(
      tpu_torch_compile.get_default_layout(dtype, list(layout_shape)), rank
  )
  if resolved is not None:
    minor_to_major, top_tile = resolved
    # Only reuse PJRT's top_tile when computed for bounded_shape itself;
    # runtime inputs drop tiles and PJRT recomputes compact tiling.
    effective_tile = (
        top_tile if tuple(layout_shape) == tuple(bounded_shape) else None
    )
    return _plane_bytes_for_layout(
        bounded_shape, minor_to_major, effective_tile
    )
  return _plane_bytes_for_layout(
      bounded_shape, _default_minor_to_major(layout_shape)
  )


def max_padded_plane_bytes(
    bounded_shape: Sequence[int],
    dtype: torch.dtype,
    device_layout: Any = None,
    trace_shape: Sequence[int] | None = None,
) -> int:
  """Returns the worst-case tiled byte bound of one 32-bit plane on TPU.

  Args:
    bounded_shape: Upper-bound static shape of the tensor.
    dtype: Tensor element dtype.
    device_layout: Optional non-default TPU device layout captured during
      tracing or runtime dispatch. When valid, its axis order is used with
      compact tiling recomputed at `bounded_shape`.
    trace_shape: Optional traced input shape whose default TPU layout is also
      checked against `bounded_shape` when `device_layout` is unset or invalid.
  """
  if 0 in bounded_shape:
    return 0
  rank = len(bounded_shape)
  resolved = _extract_layout(device_layout, rank)
  if resolved is not None:
    minor_to_major, _ = resolved
    return _plane_bytes_for_layout(bounded_shape, minor_to_major)
  bound_bytes = _plane_bytes_for_default_layout(
      bounded_shape, dtype, bounded_shape
  )
  if (
      trace_shape is not None
      and len(trace_shape) == rank
      and tuple(trace_shape) != tuple(bounded_shape)
      and all(dim > 0 for dim in trace_shape)
  ):
    # trace_shape can select a different default minor-to-major axis order that
    # pads bounded_shape larger than bound_bytes (e.g. (4, 897) picks [1, 0]
    # while (524400, 897) picks [0, 1]).
    return max(
        bound_bytes,
        _plane_bytes_for_default_layout(bounded_shape, dtype, trace_shape),
    )
  return bound_bytes


def wide_plane_overflow_error(
    role: str,
    dtype: torch.dtype,
    bounded_shape: Sequence[int],
    plane_bytes: int,
) -> str | None:
  """Returns an error message if a 32-bit plane bound hits 2 GiB, else None."""
  if plane_bytes < _WIDE_DYNAMIC_PLANE_LIMIT_BYTES:
    return None
  return (
      f"Dynamic {role} tensor with dtype {dtype} and padded upper"
      f" bound shape {list(bounded_shape)} requires {plane_bytes} bytes per"
      " 32-bit plane, exceeding the 2 GiB signed 32-bit TPU plane offset"
      " limit. Please reduce torch._dynamo.mark_dynamic(..., max=...) below"
      " 2 GiB per 32-bit plane or set torch.compile(..., dynamic=False, ...)."
  )


def check_wide_plane_bytes(
    role: str,
    dtype: torch.dtype,
    bounded_shape: Sequence[int],
    plane_bytes: int,
) -> None:
  """Raises NotImplementedError if a 32-bit plane bound reaches 2 GiB."""
  if (
      error := wide_plane_overflow_error(
          role, dtype, bounded_shape, plane_bytes
      )
  ) is not None:
    raise NotImplementedError(error)
