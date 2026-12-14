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

"""View decomposition for dynamic placeholders in PyTorch FX."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import contextvars
import functools
import math
from typing import Any, TypeVar

from absl import logging
import sympy
import torch
from torch.fx.experimental import symbolic_shapes

_T = TypeVar("_T")
_IN_DEFERRED_GUARD_PROBE: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "_IN_DEFERRED_GUARD_PROBE", default=False
)


def _find_shape_env(*values: Any) -> Any:
  """Returns first ShapeEnv attached to any SymInt in `values`, or None."""
  for val in values:
    items = (
        val
        if isinstance(val, Sequence) and not isinstance(val, (str, bytes))
        else (val,)
    )
    for item in items:
      if isinstance(item, torch.SymInt):
        shape_env = getattr(item.node, "shape_env", None)
        if shape_env is not None:
          return shape_env
  return None


def _try_with_deferred_guards(
    shape_env: Any,
    candidate_fn: Callable[[], _T | None],
) -> _T | None:
  """Probes `candidate_fn` with guards suppressed, then commits on success.

  Returns:
    The committed result of `candidate_fn()`, or `None` if `candidate_fn()`
    returned `None` during the guard-suppressed probe.
  """
  if shape_env is None or _IN_DEFERRED_GUARD_PROBE.get():
    return candidate_fn()
  with shape_env.suppress_guards():
    token = _IN_DEFERRED_GUARD_PROBE.set(True)
    try:
      probe_result = candidate_fn()
    finally:
      _IN_DEFERRED_GUARD_PROBE.reset(token)
  if probe_result is None:
    return None
  return candidate_fn()


def _fmt_sym(val: Any) -> str:
  """Formats a numeric value for debug logging."""
  if isinstance(val, torch.SymInt):
    expr = getattr(val.node, "expr", str(val)) if hasattr(val, "node") else val
    return f"SymInt({expr})"
  return f"{val}"


def _to_expr(val: Any) -> Any:
  """Extracts or converts a PyTorch value to a SymPy expression.

  Bridges PyTorch into the SymPy algebra engine:
  - For torch.SymInt, extracts the underlying SymPy AST node (val.node.expr).
  - For concrete integers, converts to sympy.Integer.
  - Passes through existing SymPy objects (sympy.Basic).

  Args:
    val: A torch.SymInt, Python int, or sympy.Basic expression.

  Returns:
    A SymPy expression suitable for algebraic manipulation (e.g. sympy.div).
  """
  if isinstance(val, torch.SymInt):
    return val.node.expr
  if isinstance(val, sympy.Basic):
    return val
  return sympy.Integer(int(val))


def _to_sym(expr: Any, shape_env: Any) -> Any:
  """Converts a SymPy expression back to a PyTorch representation (int or SymInt).

  Bridges the SymPy algebra engine back to PyTorch:
  - Constant integer expressions (sympy.Integer) are converted to native Python
    ints to avoid unnecessary symbolic node overhead in the FX graph.
  - Dynamic symbolic expressions are wrapped into a torch.SymInt via the
    provided ShapeEnv so downstream ATen operations (e.g. aten.slice) can accept
    them as valid tensor dimension/offset arguments.

  Args:
    expr: SymPy expression (e.g. sympy.Integer, sympy.Symbol, or composite AST).
    shape_env: Optional ShapeEnv used to construct torch.SymInt nodes.

  Returns:
    A Python int, torch.SymInt, or raw expression if shape_env is None.
  """
  if hasattr(expr, "is_Integer") and expr.is_Integer:
    return int(expr)
  if shape_env is not None:
    return shape_env.create_symintnode(expr, hint=None)
  return expr


def _div_expr(curr_expr: Any, st_expr: Any) -> tuple[Any, Any]:
  """Performs algebraic polynomial division on SymPy expressions.

  Raises:
    NotImplementedError: If curr_expr cannot be algebraically divided by
    st_expr.
  """
  gens = sorted(curr_expr.free_symbols | st_expr.free_symbols, key=str)
  if not gens:
    return curr_expr // st_expr, curr_expr % st_expr

  try:
    q_expr, r_expr = sympy.div(curr_expr, st_expr, *gens, domain=sympy.ZZ)
  except Exception as e:
    raise NotImplementedError(
        "Unsupported view decomposition: cannot algebraically divide storage"
        f" offset {_fmt_sym(curr_expr)} by stride {_fmt_sym(st_expr)}: {e}"
    ) from e

  if isinstance(st_expr, sympy.Integer) and st_expr > 0:
    const_term, non_const = r_expr.as_coeff_Add()
    if (
        non_const == 0
        and isinstance(const_term, sympy.Integer)
        and (const_term < 0 or const_term >= st_expr)
    ):
      extra_q, rem = divmod(int(const_term), int(st_expr))
      q_expr = q_expr + extra_q
      r_expr = sympy.Integer(rem)
  return q_expr, r_expr


def _is_unit_dim(size: Any) -> bool:
  """Returns whether a dimension is statically known to have size 1.

  Size-1 dimensions never advance through storage, so their strides carry no
  layout information (e.g. `torch.zeros_like` may copy an arbitrary stride for
  them). The check is guard-free: backed dynamic dimensions are specialized
  away from 0/1 and are never treated as unit dimensions.

  Args:
    size: Dimension size as a Python int or torch.SymInt.
  """
  return symbolic_shapes.statically_known_true(size == 1)


def _is_contiguous_tensor(val: Any) -> bool:
  """Checks if a tensor or FakeTensor metadata represents a standard contiguous layout.

  Mirrors c10 `_compute_contiguous`: empty tensors are contiguous and strides of
  size-1 dimensions are ignored. Additionally requires a zero storage offset.
  """
  assert (
      val is not None and hasattr(val, "shape") and hasattr(val, "stride")
  ), f"Expected tensor or FakeTensor with shape and stride, got {type(val)}"

  shape = list(val.shape)
  strides = list(val.stride())
  storage_offset = val.storage_offset()

  if any(symbolic_shapes.statically_known_true(d == 0) for d in shape):
    return True

  # Non-zero or potentially non-zero symbolic storage offset is not contiguous.
  if not symbolic_shapes.statically_known_true(storage_offset == 0):
    return False

  # Check if standard contiguous row-major strides match current strides.
  # FakeTensor factory ops (e.g. `new_empty`) clamp empty/symbolic strides with
  # `sym_max(1, dim)`; check against that clamped form statically first so
  # `backed_size_oblivious` dims that may be zero do not emit `dim >= 1` guards.
  expected_st = 1
  expected_clamped_st = 1
  for dim, st in zip(reversed(shape), reversed(strides), strict=True):
    if _is_unit_dim(dim):
      continue
    if not (
        symbolic_shapes.statically_known_true(st == expected_clamped_st)
        or symbolic_shapes.statically_known_true(st == expected_st)
    ):
      return False
    expected_st = expected_st * dim
    clamped_dim = (
        torch.sym_max(1, dim) if isinstance(dim, torch.SymInt) else max(1, dim)
    )
    expected_clamped_st = expected_clamped_st * clamped_dim

  return True


def needs_view_decomposition(
    node_or_tensor: torch.fx.Node | torch.Tensor,
) -> bool:
  """Checks if an FX node or runtime tensor requires view decomposition."""
  if isinstance(node_or_tensor, torch.fx.Node):
    val = node_or_tensor.meta.get("val")
  else:
    val = node_or_tensor

  if not isinstance(val, torch.Tensor) or not hasattr(val, "stride"):
    return False
  return not _is_contiguous_tensor(val)


def _build_tail(
    shape: Sequence[Any], strides: Sequence[Any]
) -> tuple[list[Any], list[Any], list[int] | None]:
  """Sorts dimensions into descending physical stride order and computes permutation.

  Tensors may have dimensions permuted (e.g. via transpose/permute). This
  function sorts dimensions by descending stride to recover the physical memory
  layout (row-major order). If permuted, it returns the permutation list mapping
  physical dimension order back to logical order.

  Args:
    shape: Sequence of dimension sizes in logical order.
    strides: Sequence of dimension strides in logical order.

  Returns:
    A tuple of:
      - phys_shape: Dimension sizes sorted in descending physical stride order.
      - phys_strides: Strides sorted in descending physical stride order.
      - perm_list: Permutation index list to restore logical order, or None if
        already in descending physical order.
  """
  num_dims = len(shape)

  def _cmp_strides(a_idx: int, b_idx: int) -> int:
    st_a = strides[a_idx]
    st_b = strides[b_idx]
    if st_a > st_b:
      return -1
    elif st_a < st_b:
      return 1
    # Relies on sort stability to preserve original dimension order on ties.
    return 0

  sorted_dims = sorted(range(num_dims), key=functools.cmp_to_key(_cmp_strides))
  is_permuted = sorted_dims != list(range(num_dims))

  if is_permuted:
    phys_shape = [shape[i] for i in sorted_dims]
    phys_strides = [strides[i] for i in sorted_dims]
    perm_list = [sorted_dims.index(i) for i in range(num_dims)]
  else:
    phys_shape = list(shape)
    phys_strides = list(strides)
    perm_list = None

  logging.debug(
      "_build_tail: shape=%s, strides=%s -> phys_shape=%s, phys_strides=%s,"
      " perm_list=%s",
      shape,
      strides,
      phys_shape,
      phys_strides,
      perm_list,
  )
  return phys_shape, phys_strides, perm_list


def _build_unit_free_tail(
    shape: Sequence[Any], strides: Sequence[Any]
) -> tuple[list[Any], list[Any], list[int] | None]:
  """Like `_build_tail`, but orders size-1 dims innermost with stride 1."""
  is_unit = [_is_unit_dim(d) for d in shape]
  # Stride 0 sorts size-1 dims last (stably); they then get the stride 1.
  phys_shape, phys_strides, perm_list = _build_tail(
      shape, [0 if unit else st for unit, st in zip(is_unit, strides)]
  )
  phys_strides = [
      1 if _is_unit_dim(d) else st for d, st in zip(phys_shape, phys_strides)
  ]
  return phys_shape, phys_strides, perm_list


def _delinearize_storage_offset(
    storage_offset: Any,
    base_strides: Sequence[Any],
    allow_speculative_mod: bool = True,
) -> list[Any]:
  """Converts a 1D linear storage offset into per-dimension coordinate offsets.

  Given a linear storage offset into a contiguous base buffer and its row-major
  strides (where storage_offset = sum(dim_offsets[i] * base_strides[i])), this
  decomposes the scalar offset into multi-dimensional index offsets [d_0, d_1,
  ..., d_{n-1}] corresponding to the slice start positions along each dimension.

  Example:
    base_strides = (9, 3, 1)
    storage_offset = 10
    dim_offsets = [1, 0, 1]  # 1 * 9 + 0 * 3 + 1 * 1 == 10

    base_strides imply a contiguous base shape of (m, 3, 3) for m > 1.
    Slicing the contiguous base buffer with [1:, 0:, 1:] yields a tensor with
    shape (m - 1, 3, 2) and the desired storage offset of 10.

  Args:
    storage_offset: 1D linear integer or SymInt offset into the storage buffer.
    base_strides: Sequence of contiguous base strides in descending physical
      order.
    allow_speculative_mod: Whether to allow trace-time hint modulo and
      inequality guards for opaque automatic-dynamic offset symbols.

  Returns:
    A list of coordinate offsets for each dimension in physical order.
  """
  num_dims = len(base_strides)
  if symbolic_shapes.statically_known_true(storage_offset == 0):
    return [0] * num_dims

  if num_dims == 0:
    # A non-zero offset can't be distributed over zero dimensions.
    raise NotImplementedError(
        "Unsupported view decomposition: cannot delinearize storage"
        f" offset {_fmt_sym(storage_offset)} over a 0-d base."
    )

  # Fast path when all values are concrete integers
  if isinstance(storage_offset, int) and all(
      isinstance(s, int) for s in base_strides
  ):
    curr = storage_offset
    dim_offsets = [0] * num_dims
    for i in range(num_dims - 1):
      dim_offsets[i] = curr // base_strides[i]
      curr %= base_strides[i]
    dim_offsets[-1] = curr
    return dim_offsets

  shape_env = _find_shape_env(storage_offset, base_strides)

  curr_sym = storage_offset
  curr_expr = _to_expr(storage_offset)
  dim_offsets: list[Any] = [0] * num_dims

  for i in range(num_dims - 1):
    st = base_strides[i]
    if symbolic_shapes.statically_known_true(curr_sym == 0):
      dim_offsets[i] = 0
      continue

    # If the remaining offset is statically less than this stride, offset along
    # this dim is 0 without installing guards on fallback candidates.
    if symbolic_shapes.statically_known_true(
        st > 0
    ) and symbolic_shapes.statically_known_true(curr_sym < st):
      dim_offsets[i] = 0
      continue

    div_err: NotImplementedError | None = None
    try:
      q_expr, r_expr = _div_expr(curr_expr, _to_expr(st))
    except NotImplementedError as e:
      q_expr, r_expr = None, None
      div_err = e

    if (
        q_expr is not None
        and q_expr != 0
        and isinstance(r_expr, sympy.Integer)
        and r_expr < 0
        and not isinstance(_to_expr(st), sympy.Integer)
    ):
      q_sym = _to_sym(q_expr, shape_env)
      shifted_sym = st + int(r_expr)
      can_shift_statically = symbolic_shapes.statically_known_true(
          q_sym >= 1
      ) and symbolic_shapes.statically_known_true(shifted_sym >= 0)
      can_shift_speculatively = False
      if not can_shift_statically and allow_speculative_mod:
        q_hint = _optional_hint(q_sym)
        shifted_hint = _optional_hint(shifted_sym)
        can_shift_speculatively = (
            q_hint is not None
            and q_hint >= 1
            and shifted_hint is not None
            and shifted_hint >= 0
            and bool(q_sym >= 1)
            and bool(shifted_sym >= 0)
        )
      if can_shift_statically or can_shift_speculatively:
        q_expr = q_expr - 1
        r_expr = _to_expr(st) + r_expr
    elif q_expr is None or q_expr == 0:
      hint_curr = _optional_hint(curr_sym)
      hint_st = _optional_hint(st)
      is_symbolic_curr = isinstance(curr_sym, torch.SymInt) and bool(
          curr_sym.node.expr.free_symbols
      )
      if (
          allow_speculative_mod
          and is_symbolic_curr
          and hint_curr is not None
          and hint_st is not None
          and hint_st > 0
          and hint_curr >= hint_st
          and st > 0
      ):
        # Algebraic division can return 0 (or fail on FloorDiv) when an opaque
        # automatic-dynamic symbol (e.g. s23) represents a multiple of stride.
        dim_offsets[i] = curr_sym // st
        if hint_curr % hint_st == 0 and bool((curr_sym % st) == 0):
          curr_sym = 0
          curr_expr = sympy.Integer(0)
        else:
          curr_sym = curr_sym % st
          curr_expr = _to_expr(curr_sym)
        continue
      if (
          allow_speculative_mod
          and hint_curr is not None
          and hint_st is not None
          and hint_st > 0
          and hint_curr < hint_st
      ):
        if st > 0 and curr_sym < st:
          dim_offsets[i] = 0
          continue
      if div_err is not None:
        raise div_err  # RAW_RAISE_OK=internal control flow. ERROR_COV_INFEASIBLE=re-raises div_err created in _div_expr.
      raise NotImplementedError(  # RAW_RAISE_OK=internal probe. ERROR_COV_INFEASIBLE=internal probe caught by _decompose_layout.
          "Unsupported view decomposition: cannot delinearize storage"
          f" offset {_fmt_sym(curr_sym)} by stride {_fmt_sym(st)}."
      )

    curr_expr = r_expr
    dim_offsets[i] = _to_sym(q_expr, shape_env)
    curr_sym = _to_sym(r_expr, shape_env)

  dim_offsets[-1] = _to_sym(curr_expr, shape_env)
  return dim_offsets


def _optional_hint(val: Any) -> int | None:
  """Returns int value or backed SymInt hint, or None if unbacked/non-int."""
  if isinstance(val, bool):
    return None
  if isinstance(val, (int, sympy.Integer)):
    return int(val)
  if isinstance(val, torch.SymInt):
    hint = val.node.hint
    return None if hint is None else int(hint)
  return None


def _compute_base_strides_and_shapes(
    phys_shape: Sequence[Any],
    phys_strides: Sequence[Any],
) -> tuple[list[Any], list[Any]]:
  """Computes contiguous base strides and shapes assuming slice step=1.

  Traverses dimensions backwards (innermost to outermost) to compute expected
  contiguous row-major strides (base_strides) and infer un-sliced base buffer
  shapes. If any stride does not match the expected contiguous stride, raises
  NotImplementedError (indicating non-unit slice step or unsupported layout).

  Args:
    phys_shape: Sequence of dimension sizes in physical stride order.
    phys_strides: Sequence of dimension strides in physical stride order.

  Returns:
    A tuple of (base_shape, base_strides).

  Raises:
    NotImplementedError: If any stride does not match expected contiguous
      stride (non-unit slice step or unsupported layout).
  """
  num_dims = len(phys_shape)
  base_shape = list(phys_shape)
  base_strides = [1] * num_dims

  # Traverse from innermost (stride 1) to outermost dimension.
  for dim_idx in reversed(range(num_dims)):
    size = phys_shape[dim_idx]
    stride = phys_strides[dim_idx]
    if dim_idx < num_dims - 1:
      base_strides[dim_idx] = (
          base_shape[dim_idx + 1] * base_strides[dim_idx + 1]
      )

    # Verify that the stride matches contiguous base stride (step == 1).
    if base_strides[dim_idx] > 0 and stride != base_strides[dim_idx]:
      raise NotImplementedError(  # RAW_RAISE_OK=internal decomposition error.
          f"Unsupported view decomposition: stride {_fmt_sym(stride)} at"
          f" dim_idx={dim_idx} does not match expected contiguous base stride"
          f" {_fmt_sym(base_strides[dim_idx])} (non-unit slice step or"
          " unsupported layout)."
      )

    # Check if this dimension was sliced or reshaped from an outer stride jump.
    if dim_idx > 0:
      prev_stride = phys_strides[dim_idx - 1]
      base_dim_size = (
          prev_stride // base_strides[dim_idx]
          if base_strides[dim_idx] > 0
          else size
      )
      is_reshaped_dim = bool((prev_stride % base_strides[dim_idx]) != 0)
      is_sliced_dim = not is_reshaped_dim and bool(size < base_dim_size)
      if is_reshaped_dim or is_sliced_dim:
        base_shape[dim_idx] = base_dim_size
  return base_shape, base_strides


def _validate_dimension_slice(
    dim_idx: int,
    size: Any,
    stride: Any,
    prev_stride: Any,
    dim_offset: Any,
    base_size: Any,
    is_reshaped_dim: bool,
) -> bool:
  """Validates that slice fits within base bounds and enforces divisibility guards.

  Performs three validation checks:
  1. Lower bound check: Ensures dim_offset >= 0 (slice start does not precede
  0).
  2. Upper bound check: Ensures the sliced window (dim_offset + size) does not
     exceed the reconstructed base dimension size.
  3. Divisibility check: For reshaped dimensions, ensures prev_stride is evenly
     divisible by stride.

  Args:
    dim_idx: Index of the dimension being validated.
    size: Sliced size of the dimension.
    stride: Physical stride of the dimension.
    prev_stride: Stride of the preceding outer dimension (dim_idx - 1).
    dim_offset: Starting coordinate offset along this dimension.
    base_size: Reconstructed base buffer size for this dimension.
    is_reshaped_dim: Whether this dimension was created by a reshape.

  Returns:
    True if the dimension slice is valid, False otherwise.
  """
  # Check that the slice start offset does not precede the start of the buffer.
  if dim_offset < 0:
    logging.debug(
        "_build_body [dim_idx=%d]: return False (negative slice offset: %s <"
        " 0)",
        dim_idx,
        _fmt_sym(dim_offset),
    )
    return False

  required_end = dim_offset + size
  # Check that the sliced window does not exceed the base buffer dimension.
  if base_size < required_end:
    logging.debug(
        "_build_body [dim_idx=%d]: return False (overlapping view: base_size"
        " %s < required end %s)",
        dim_idx,
        _fmt_sym(base_size),
        _fmt_sym(required_end),
    )
    return False

  # Enforce divisibility guard for reshaped dimensions.
  if dim_idx > 0 and is_reshaped_dim:
    if (prev_stride % stride) != 0:
      logging.debug(
          "_build_body [dim_idx=%d]: return False (divisibility failed %s %%"
          " %s != 0)",
          dim_idx,
          _fmt_sym(prev_stride),
          _fmt_sym(stride),
      )
      return False

  return True


def _assemble_slice_ops(
    phys_shape: Sequence[Any],
    phys_strides: Sequence[Any],
    dim_offsets: Sequence[Any],
    base_shape: list[Any],
    base_strides: Sequence[Any],
    compute_slice_ops: bool = True,
) -> list[tuple[int, Any, Any, Any]]:
  """Generates canonical slice operations after verifying dimension bounds and divisibility.

  Iterates backwards through dimensions to identify sliced or offset dimensions,
  updates the contiguous base shape accordingly, validates the slice bounds and
  divisibility constraints, and collects slice tuples (dim_idx, start, end,
  step).

  Args:
    phys_shape: Sequence of dimension sizes in descending physical stride order.
    phys_strides: Sequence of strides in descending physical stride order.
    dim_offsets: List of per-dimension start offsets from storage_offset.
    base_shape: Pre-initialized base shape list (modified in place).
    base_strides: Sequence of expected contiguous base strides.
    compute_slice_ops: Whether to construct and return the slice_ops list.

  Returns:
    List of slice operation tuples (dim_idx, start, end, step) in forward
    dimension order.

  Raises:
    NotImplementedError: If slice bounds exceed base buffer or divisibility
    check
      fails.
  """
  num_dims = len(phys_shape)
  slice_ops: list[tuple[int, Any, Any, Any]] = []

  # Iterate backwards (innermost to outermost) to determine slice bounds.
  for dim_idx in reversed(range(num_dims)):
    size = phys_shape[dim_idx]
    stride = phys_strides[dim_idx]
    dim_offset = dim_offsets[dim_idx]
    has_offset = not symbolic_shapes.statically_known_true(dim_offset == 0)
    is_reshaped_dim = False
    is_sliced_dim = False

    logging.debug(
        "_build_body [dim_idx=%d]: size=%s, stride=%s, dim_offset=%s,"
        " base_strides[%d]=%s",
        dim_idx,
        _fmt_sym(size),
        _fmt_sym(stride),
        _fmt_sym(dim_offset),
        dim_idx,
        _fmt_sym(base_strides[dim_idx]),
    )

    if dim_idx > 0:
      prev_stride = phys_strides[dim_idx - 1]
      base_dim_size = (
          prev_stride // base_strides[dim_idx]
          if base_strides[dim_idx] > 0
          else size
      )
      is_reshaped_dim = bool((prev_stride % base_strides[dim_idx]) != 0)
      is_sliced_dim = not is_reshaped_dim and bool(size < base_dim_size)
      logging.debug(
          "_build_body [dim_idx=%d]: prev_stride=%s, base_dim_size=%s ->"
          " is_reshaped_dim=%s, is_sliced_dim=%s",
          dim_idx,
          _fmt_sym(prev_stride),
          _fmt_sym(base_dim_size),
          is_reshaped_dim,
          is_sliced_dim,
      )
      if has_offset or is_reshaped_dim or is_sliced_dim:
        base_shape[dim_idx] = base_dim_size
        logging.debug(
            "_build_body [dim_idx=%d]: updated base_shape[%d]=%s",
            dim_idx,
            dim_idx,
            _fmt_sym(base_shape[dim_idx]),
        )
        # Validate slice window bounds and divisibility guards.
        if not _validate_dimension_slice(
            dim_idx,
            size,
            stride,
            prev_stride,
            dim_offset,
            base_shape[dim_idx],
            is_reshaped_dim,
        ):
          raise NotImplementedError(
              f"Unsupported view decomposition at dim_idx={dim_idx}: slice"
              f" bounds [offset={_fmt_sym(dim_offset)},"
              f" end={_fmt_sym(dim_offset + size)}] exceed base dimension size"
              f" {_fmt_sym(base_shape[dim_idx])} or indivisible stride jump"
              f" ({_fmt_sym(prev_stride)} % {_fmt_sym(stride)} != 0)."
          )
    elif has_offset:
      if dim_offset < 0:
        raise NotImplementedError(
            "Unsupported view decomposition at dim_idx=0: negative offset"
            f" {_fmt_sym(dim_offset)}."
        )
      base_shape[0] = dim_offset + size
      logging.debug(
          "_build_body [dim_idx=0]: updated base_shape[0]=%s",
          _fmt_sym(base_shape[0]),
      )

    # Append slice op if dimension has non-zero offset or is sliced/reshaped.
    if compute_slice_ops and (
        has_offset or (dim_idx > 0 and (is_reshaped_dim or is_sliced_dim))
    ):
      logging.debug(
          "_build_body [dim_idx=%d]: appended slice_op=(%d, start=%s, end=%s,"
          " step=1)",
          dim_idx,
          dim_idx,
          _fmt_sym(dim_offset),
          _fmt_sym(dim_offset + size),
      )
      slice_ops.append((dim_idx, dim_offset, dim_offset + size, 1))

  if compute_slice_ops:
    # Reverse so that slice operations apply in forward dimension order (0..n-1).
    slice_ops.reverse()
  return slice_ops


def _build_body_and_numel(
    phys_shape: Sequence[Any],
    phys_strides: Sequence[Any],
    storage_offset: Any,
    compute_slice_ops: bool = True,
    allow_speculative_mod: bool = True,
) -> tuple[list[Any], list[tuple[int, Any, Any, Any]], Any]:
  """Computes contiguous base shape, slice ops, and simplified base numel."""
  num_dims = len(phys_shape)
  for dim_idx in range(1, num_dims):
    if symbolic_shapes.statically_known_true(phys_strides[dim_idx] == 0):
      raise NotImplementedError(
          "Unsupported view decomposition: unexpected stride == 0 at"
          f" dim_idx={dim_idx}."
      )

  base_shape, base_strides = _compute_base_strides_and_shapes(
      phys_shape, phys_strides
  )
  dim_offsets = _delinearize_storage_offset(
      storage_offset,
      base_strides,
      allow_speculative_mod=allow_speculative_mod,
  )
  slice_ops = _assemble_slice_ops(
      phys_shape,
      phys_strides,
      dim_offsets,
      base_shape,
      base_strides,
      compute_slice_ops=compute_slice_ops,
  )
  base_numel = base_shape[0] * base_strides[0] if base_shape else 1
  return base_shape, slice_ops, base_numel


def _assemble_canonical_view_ops(
    slice_ops: Sequence[tuple[int, Any, Any, Any]],
    perm_list: Sequence[int] | None,
) -> list[tuple[str, tuple[Any, ...]]]:
  """Assembles canonical FX view operations (slice, permute)."""
  view_ops: list[tuple[str, tuple[Any, ...]]] = []
  for dim_idx, start, end, step in slice_ops:
    view_ops.append(("slice", (dim_idx, start, end, step)))

  if perm_list is not None:
    view_ops.append(("permute", (perm_list,)))
  return view_ops


def _product(dims: Sequence[Any]) -> Any:
  """Multiplies concrete/symbolic dimension sizes without dropping SymInts."""
  acc: Any = 1
  for dim in dims:
    acc = acc * dim
  return acc


def _view_span(
    shape: Sequence[Any],
    strides: Sequence[Any],
    storage_offset: Any,
) -> Any:
  """Returns the minimum storage numel implied by a non-empty view."""
  if not shape:
    return storage_offset + 1
  span: Any = storage_offset + 1
  for size, stride in zip(shape, strides, strict=True):
    if symbolic_shapes.statically_known_true(size == 0):
      return 0
    span = span + (size - 1) * stride
  return span


def _fits_storage_numel(
    base_shape: Sequence[Any],
    storage_numel: Any,
    view_span: Any,
    base_numel: Any = None,
) -> bool:
  """Checks `prod(base_shape) <= storage_numel` without spurious guards."""
  if base_numel is None:
    base_numel = _product(base_shape)
  # PyTorch guarantees every runtime tensor satisfies
  # `storage_numel >= view_span`. When `base_numel <= view_span` holds
  # algebraically (e.g. transposed inputs or unaligned 1-D slices), the base is
  # sound for all runtime sizes without guarding against trace-time concrete
  # storage sizes.
  if symbolic_shapes.statically_known_true(base_numel <= view_span):
    return True
  base_hints = [_optional_hint(dim) for dim in base_shape]
  storage_hint = _optional_hint(storage_numel)
  if storage_hint is None or any(hint is None for hint in base_hints):
    return False
  if math.prod(hint for hint in base_hints if hint is not None) > storage_hint:
    return False
  if symbolic_shapes.statically_known_true(base_numel <= storage_numel):
    return True
  base_is_sym = isinstance(base_numel, torch.SymInt) and bool(
      base_numel.node.expr.free_symbols
  )
  storage_is_sym = isinstance(storage_numel, torch.SymInt) and bool(
      storage_numel.node.expr.free_symbols
  )
  # Dynamo does not guard `untyped_storage().nbytes()`, and `get_base_tensor`
  # pads tight runtime storage when `required_numel > storage_numel`. Avoid
  # installing trace-time concrete upper-bound guards on symbolic `base_numel`.
  if base_is_sym and not storage_is_sym:
    return True
  return bool(base_numel <= storage_numel)


def _finalize_layout_result(
    base_shape: list[Any],
    slice_ops: Sequence[tuple[int, Any, Any, Any]],
    perm_list: Sequence[int] | None,
    compute_slice_ops: bool,
) -> tuple[list[Any], list[tuple[str, tuple[Any, ...]]]]:
  """Packages `base_shape` and canonical FX view ops if requested."""
  view_ops = (
      _assemble_canonical_view_ops(slice_ops, perm_list)
      if compute_slice_ops
      else []
  )
  return base_shape, view_ops


def _decompose_non_broadcast_layout(
    shape: Sequence[Any],
    strides: Sequence[Any],
    storage_offset: Any,
    storage_numel: Any,
    compute_slice_ops: bool = True,
    allow_speculative_mod: bool = True,
) -> tuple[list[Any], list[tuple[str, tuple[Any, ...]]]]:
  """Decomposes a view after broadcast dims have been collapsed to size 1."""
  shape_env = _find_shape_env(shape, strides, storage_offset, storage_numel)
  view_span = _view_span(shape, strides, storage_offset)

  def _probe_stride_sorted_body() -> (
      tuple[list[Any], list[tuple[str, tuple[Any, ...]]]] | None
  ):
    try:
      phys_shape, phys_strides, perm_list = _build_tail(shape, strides)
      base_shape, slice_ops, base_numel = _build_body_and_numel(
          phys_shape,
          phys_strides,
          storage_offset,
          compute_slice_ops,
          allow_speculative_mod=allow_speculative_mod,
      )
    except NotImplementedError:
      logging.debug(
          "_decompose_non_broadcast_layout: stride-sorted layout failed for"
          " shape=%s strides=%s, falling back",
          shape,
          strides,
      )
      return None
    if not _fits_storage_numel(
        base_shape, storage_numel, view_span, base_numel=base_numel
    ):
      logging.debug(
          "_decompose_non_broadcast_layout: base_shape=%s rejected for storage"
          " numel %s",
          base_shape,
          storage_numel,
      )
      return None
    return _finalize_layout_result(
        base_shape, slice_ops, perm_list, compute_slice_ops
    )

  stride_sorted = _try_with_deferred_guards(
      shape_env, _probe_stride_sorted_body
  )
  if stride_sorted is not None:
    return stride_sorted

  phys_shape, phys_strides, perm_list = _build_unit_free_tail(shape, strides)
  base_shape, slice_ops, base_numel = _build_body_and_numel(
      phys_shape,
      phys_strides,
      storage_offset,
      compute_slice_ops,
      allow_speculative_mod=allow_speculative_mod,
  )
  if not _fits_storage_numel(
      base_shape, storage_numel, view_span, base_numel=base_numel
  ):
    raise NotImplementedError(  # RAW_RAISE_OK=internal error.
        "Unsupported view decomposition: inferred base shape"
        f" {[_fmt_sym(dim) for dim in base_shape]} requires"
        f" {_fmt_sym(base_numel)} elements, which exceeds the view's storage"
        f" size of {_fmt_sym(storage_numel)} elements."
    )
  return _finalize_layout_result(
      base_shape, slice_ops, perm_list, compute_slice_ops
  )


def _decompose_layout(
    val: torch.Tensor, compute_slice_ops: bool = True
) -> tuple[list[Any], list[tuple[str, tuple[Any, ...]]]]:
  """Computes the contiguous base shape and canonical view op sequence.

  Handles:
  - 0-d views at non-zero storage offsets via a 1-d base `[offset + 1]` and
    `("select", (0, offset))`.
  - Broadcast dims (`stride == 0` with non-unit size) by reducing them to size
    1 prior to stride sorting and appending `("expand", (orig_shape,))`.
  - Size-1 stray strides by falling back from stride sorting to unit-free
    layout.
  - Unaligned non-zero storage offsets (e.g. `flat[4103:].view(out, in)`) by
    decomposing at offset 0 over a 1-d `[storage_offset + local_numel]` base
    followed by 1-d `slice` + `view` + inner ops.

  Args:
    val: Non-contiguous tensor or FakeTensor metadata to decompose.
    compute_slice_ops: Whether to construct canonical FX view op tuples.

  Returns:
    A tuple `(base_shape, view_ops)` describing the contiguous base buffer and
    canonical view sequence (empty when `compute_slice_ops` is False).

  Raises:
    NotImplementedError: If the tensor layout cannot be decomposed within its
      underlying storage bounds.
  """
  shape = list(val.shape)
  strides = list(val.stride())
  storage_offset = val.storage_offset()
  storage_numel = val.untyped_storage().nbytes() // val.element_size()

  if not shape:
    offset_hint = _optional_hint(storage_offset)
    numel_hint = _optional_hint(storage_numel)
    if (
        offset_hint is None
        or numel_hint is None
        or offset_hint < 0
        or offset_hint + 1 > numel_hint
    ):
      raise NotImplementedError(  # RAW_RAISE_OK=internal error. ERROR_COV_INFEASIBLE=PyTorch prevents out-of-range 0-D views via public APIs.
          "Unsupported view decomposition: 0-d storage offset"
          f" {_fmt_sym(storage_offset)} out of range for storage size"
          f" {_fmt_sym(storage_numel)}."
      )
    view_ops = [("select", (0, storage_offset))] if compute_slice_ops else []
    return [storage_offset + 1], view_ops

  is_bcast = [
      not _is_unit_dim(sz) and symbolic_shapes.statically_known_true(st == 0)
      for sz, st in zip(shape, strides, strict=True)
  ]
  pre_expand_shape = [
      1 if broadcast else size
      for size, broadcast in zip(shape, is_bcast, strict=True)
  ]
  expand_shape = shape if any(is_bcast) else None
  shape_env = _find_shape_env(
      pre_expand_shape, strides, storage_offset, storage_numel
  )

  if symbolic_shapes.statically_known_true(storage_offset == 0):
    base_shape, view_ops = _decompose_non_broadcast_layout(
        pre_expand_shape,
        strides,
        storage_offset,
        storage_numel,
        compute_slice_ops,
    )
    if expand_shape is not None and compute_slice_ops:
      view_ops.append(("expand", (expand_shape,)))
    return base_shape, view_ops

  first_err: NotImplementedError | None = None

  def _try_nd_with_offset(
      allow_speculative_mod: bool,
  ) -> tuple[list[Any], list[tuple[str, tuple[Any, ...]]]] | None:
    def _probe() -> tuple[list[Any], list[tuple[str, tuple[Any, ...]]]] | None:
      nonlocal first_err
      try:
        return _decompose_non_broadcast_layout(
            pre_expand_shape,
            strides,
            storage_offset,
            storage_numel,
            compute_slice_ops,
            allow_speculative_mod=allow_speculative_mod,
        )
      except NotImplementedError as err:
        if first_err is None:
          first_err = err
        return None

    return _try_with_deferred_guards(shape_env, _probe)

  def _try_unaligned_1d_fallback(
      require_no_slices: bool = False,
  ) -> tuple[list[Any], list[tuple[str, tuple[Any, ...]]]] | None:
    offset_hint = _optional_hint(storage_offset)
    numel_hint = _optional_hint(storage_numel)
    if (
        offset_hint is None
        or numel_hint is None
        or offset_hint < 0
        or offset_hint > numel_hint
    ):
      return None
    storage_is_sym = isinstance(storage_numel, torch.SymInt) and bool(
        storage_numel.node.expr.free_symbols
    )
    local_storage_numel = (
        storage_numel - storage_offset
        if storage_is_sym
        else numel_hint - offset_hint
    )
    try:
      local_base_shape, local_view_ops = _decompose_non_broadcast_layout(
          pre_expand_shape,
          strides,
          0,
          local_storage_numel,
          compute_slice_ops or require_no_slices,
          allow_speculative_mod=not require_no_slices,
      )
    except NotImplementedError:
      return None
    if require_no_slices and any(op == "slice" for op, _ in local_view_ops):
      return None
    local_numel = _product(local_base_shape)
    local_numel_hint = _optional_hint(local_numel)
    if local_numel_hint is None or offset_hint + local_numel_hint > numel_hint:
      return None
    fallback_base = [storage_offset + local_numel]
    fallback_ops: list[tuple[str, tuple[Any, ...]]] = []
    if compute_slice_ops:
      fallback_ops.append(
          ("slice", (0, storage_offset, storage_offset + local_numel, 1))
      )
      fallback_ops.append(("view", (list(local_base_shape),)))
      fallback_ops.extend(local_view_ops)
      if expand_shape is not None:
        fallback_ops.append(("expand", (expand_shape,)))
    return fallback_base, fallback_ops

  # Prefer guard-free algebraic N-D delinearization, then guard-free pure 1-D
  # unaligned decomposition (preventing spurious Mod guards on mark_dynamic
  # offsets), then speculative modulo N-D delinearization for opaque
  # automatic-dynamic offsets (e.g., QKV splits), and finally general 1-D.
  nd_exact = _try_nd_with_offset(allow_speculative_mod=False)
  if nd_exact is not None:
    base_shape, view_ops = nd_exact
    if expand_shape is not None and compute_slice_ops:
      view_ops.append(("expand", (expand_shape,)))
    return base_shape, view_ops

  pure_unaligned_1d = _try_with_deferred_guards(
      shape_env, lambda: _try_unaligned_1d_fallback(require_no_slices=True)
  )
  if pure_unaligned_1d is not None:
    return pure_unaligned_1d

  nd_speculative = _try_nd_with_offset(allow_speculative_mod=True)
  if nd_speculative is not None:
    base_shape, view_ops = nd_speculative
    if expand_shape is not None and compute_slice_ops:
      view_ops.append(("expand", (expand_shape,)))
    return base_shape, view_ops

  unaligned_1d = _try_with_deferred_guards(
      shape_env, lambda: _try_unaligned_1d_fallback(require_no_slices=False)
  )
  if unaligned_1d is not None:
    return unaligned_1d

  if first_err is not None:
    raise first_err from None  # RAW_RAISE_OK=re-raise failure. ERROR_COV_INFEASIBLE=re-raises internal candidate probe failure.
  raise NotImplementedError(  # RAW_RAISE_OK=internal error. ERROR_COV_INFEASIBLE=defensive fallback unreachable when first_err is set.
      f"Unsupported view decomposition for shape={shape}, strides={strides},"
      f" storage_offset={_fmt_sym(storage_offset)}."
  )


def decompose_into_view_sequence(
    node_or_val: torch.fx.Node | torch.Tensor,
) -> tuple[list[Any], list[tuple[str, tuple[Any, ...]]]] | None:
  """Decomposes a non-contiguous view tensor or placeholder into:

  1. `base_shape`: The contiguous dynamic base buffer shape.
  2. `view_ops`: Sequence of canonical FX view operation specs:
     - ("slice", (dim_idx, start, end, step))
     - ("select", (dim_idx, index))
     - ("view", (target_shape,))
     - ("permute", (perm_list,))
     - ("expand", (target_shape,))

  Returns None if layout is already contiguous.
  """
  if isinstance(node_or_val, torch.fx.Node):
    val = node_or_val.meta.get("val")
  else:
    val = node_or_val

  assert (
      val is not None and hasattr(val, "shape") and hasattr(val, "stride")
  ), f"Expected tensor or tensor-typed fx.Node, got {type(node_or_val)}"

  if _is_contiguous_tensor(val):
    return None

  shape = list(val.shape)
  strides = list(val.stride())
  storage_offset = val.storage_offset()

  logging.debug(
      "decompose_into_view_sequence: shape=[%s], strides=[%s],"
      " storage_offset=%s",
      ", ".join(_fmt_sym(d) for d in shape),
      ", ".join(_fmt_sym(s) for s in strides),
      _fmt_sym(storage_offset),
  )

  base_shape, view_ops = _decompose_layout(val)

  logging.debug(
      "decompose_into_view_sequence: SUCCESS base_shape=[%s], view_ops=%s",
      ", ".join(_fmt_sym(d) for d in base_shape),
      view_ops,
  )
  return base_shape, view_ops


def materialize_base_tensor(
    tensor: torch.Tensor,
    base_shape: Sequence[int],
) -> torch.Tensor:
  """Materializes a contiguous base tensor with `base_shape` from `tensor`.

  Constructs a `torch.as_strided(..., storage_offset=0)` view with `base_shape`
  when `tensor`'s storage is large enough, or copies the live storage prefix
  into a fresh padded contiguous tensor reshaped to `base_shape` when
  `required_numel` exceeds `tensor`'s storage.

  Args:
    tensor: Runtime tensor whose underlying contiguous storage to expose.
    base_shape: Concrete shape for the contiguous base view.

  Returns:
    A contiguous `torch.Tensor` aliasing `tensor`'s storage from offset 0, or a
    fresh padded contiguous copy when `required_numel` exceeds `tensor`'s
    storage.
  """
  assert isinstance(
      tensor, torch.Tensor
  ), f"Expected torch.Tensor, got {type(tensor)}"
  required_numel = math.prod(base_shape)
  storage_numel = tensor.untyped_storage().nbytes() // tensor.element_size()
  if required_numel > storage_numel:
    # Dynamo does not guard `untyped_storage().nbytes()`, so a valid runtime
    # tensor whose tight storage satisfies `view_span <= storage_numel` may
    # still be smaller than a compile-time `base_shape` that pads trailing
    # unreferenced elements (e.g. dynamic inner-stride `select` lifting). Copy
    # the live storage prefix into a padded contiguous base so view replay
    # reads exact elements without raising an out-of-bounds `as_strided` error.
    padded = tensor.new_empty((required_numel,))
    if storage_numel > 0:
      with torch.no_grad():
        padded[:storage_numel].copy_(
            torch.as_strided(tensor.detach(), (storage_numel,), (1,), 0)
        )
    return padded.view(tuple(base_shape))
  base_strides = [1] * len(base_shape)
  for i in reversed(range(len(base_shape) - 1)):
    base_strides[i] = base_strides[i + 1] * base_shape[i + 1]
  return torch.as_strided(
      tensor,
      size=tuple(base_shape),
      stride=tuple(base_strides),
      storage_offset=0,
  )


def get_base_tensor(tensor: torch.Tensor) -> torch.Tensor:
  """Infers and materializes the contiguous base tensor view for `tensor`."""
  assert isinstance(
      tensor, torch.Tensor
  ), f"Expected torch.Tensor, got {type(tensor)}"
  if _is_contiguous_tensor(tensor):
    return tensor

  base_shape, _ = _decompose_layout(tensor, compute_slice_ops=False)
  return materialize_base_tensor(tensor, base_shape)
