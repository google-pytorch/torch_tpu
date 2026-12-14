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


def _extract_dim_step(
    dim_idx: int,
    stride: Any,
    base_stride: Any,
    allow_speculative_step: bool = True,
) -> int:
  """Extracts positive constant integer slice step `stride / base_stride`."""
  if symbolic_shapes.statically_known_true(
      base_stride <= 0
  ) or symbolic_shapes.statically_known_true(stride == base_stride):
    return 1
  try:
    q_expr, r_expr = _div_expr(_to_expr(stride), _to_expr(base_stride))
    if r_expr == 0 and hasattr(q_expr, "is_Integer") and q_expr.is_Integer:
      step = int(q_expr)
      if step >= 1:
        return step
  except NotImplementedError:
    # Algebraic division failed; fall through to hint-based step recovery.
    pass

  # If Dynamo symbolized a non-contiguous stride into an unrelated symbol
  # (e.g. automatic dynamic creating s89 = 2 for stride()[1]), specialize the
  # constant slice step with a Dynamo guard so later calls with the same step
  # reuse the compiled graph.
  hint_stride = _optional_hint(stride)
  hint_base = _optional_hint(base_stride)
  is_symbolic_stride = isinstance(stride, torch.SymInt) and bool(
      stride.node.expr.free_symbols
  )
  if (
      allow_speculative_step
      and is_symbolic_stride
      and hint_stride is not None
      and hint_base is not None
      and hint_base > 0
      and hint_stride >= hint_base
      and hint_stride % hint_base == 0
  ):
    hint_step = hint_stride // hint_base
    if bool(stride == hint_step * base_stride):
      return hint_step

  raise NotImplementedError(  # RAW_RAISE_OK=internal decomposition probe.
      f"Unsupported view decomposition: stride {_fmt_sym(stride)} at"
      f" dim_idx={dim_idx} does not match expected contiguous base stride"
      f" {_fmt_sym(base_stride)} (non-integer slice step or unsupported"
      " layout)."
  )


def _effective_prev_stride(
    dim_idx: int,
    span: Any,
    base_stride: Any,
    phys_strides: Sequence[Any],
    absorb_dim0_stride: bool = True,
    outer_dim_size: Any = None,
    allow_hint_gcd: bool = False,
) -> Any:
  """Returns the stride limit for `dim_idx`, respecting outer step jumps.

  When `dim_idx - 1` has a non-unit step `k > 1`, `phys_strides[dim_idx - 1]`
  equals `k * block_stride` while `phys_strides[dim_idx - 2]` is a multiple of
  `block_stride` rather than `k * block_stride`. Absorbing `k` into
  `base_shape[dim_idx]` would make `phys_strides[dim_idx - 2]` indivisible at
  `dim_idx - 1`, so we recover the shared block stride via algebraic GCD
  before falling back to `span * base_stride`. Concrete hint GCD is only used
  when `allow_hint_gcd=True` (as a secondary fallback when Dynamo symbolizes an
  outer stride as an opaque symbol and `min_stride` cannot satisfy inner-slice
  divisibility or offset bounds).
  """
  prev_stride = phys_strides[dim_idx - 1]
  if symbolic_shapes.statically_known_true(base_stride <= 0):
    return prev_stride
  if dim_idx == 1:
    return prev_stride if absorb_dim0_stride else span * base_stride

  outer_stride = phys_strides[dim_idx - 2]
  if symbolic_shapes.statically_known_true((outer_stride % prev_stride) == 0):
    return prev_stride

  shape_env = _find_shape_env(outer_stride, prev_stride, span, base_stride)
  try:
    gcd_sym = _to_sym(
        sympy.gcd(_to_expr(outer_stride), _to_expr(prev_stride)), shape_env
    )
  except sympy.PolynomialError:
    gcd_sym = None
  min_stride = span * base_stride
  gcd_hint = _optional_hint(gcd_sym)
  min_hint = _optional_hint(min_stride)
  base_hint = _optional_hint(base_stride)
  both_concrete = not isinstance(outer_stride, torch.SymInt) and not isinstance(
      prev_stride, torch.SymInt
  )
  shares_shape_sym = outer_dim_size is not None and bool(
      _to_expr(outer_stride).free_symbols
      & _to_expr(outer_dim_size).free_symbols
  )
  if (
      gcd_sym is not None
      and gcd_hint is not None
      and min_hint is not None
      and base_hint is not None
      and (gcd_hint > 1 or both_concrete or shares_shape_sym)
      and gcd_hint >= min_hint
      and base_hint > 0
      and symbolic_shapes.statically_known_true((gcd_sym % base_stride) == 0)
      and symbolic_shapes.statically_known_true((prev_stride % gcd_sym) == 0)
  ):
    return gcd_sym

  if not allow_hint_gcd:
    return min_stride

  outer_hint = _optional_hint(outer_stride)
  prev_hint = _optional_hint(prev_stride)
  if (
      outer_hint is not None
      and prev_hint is not None
      and outer_hint > 0
      and prev_hint > 0
      and min_hint is not None
      and base_hint is not None
      and base_hint > 0
  ):
    hint_gcd = math.gcd(outer_hint, prev_hint)
    if hint_gcd == prev_hint:
      return prev_stride
    if hint_gcd >= min_hint and hint_gcd % base_hint == 0:
      step_guess = prev_hint // hint_gcd
      if bool((prev_stride % step_guess) == 0):
        return prev_stride // step_guess

  return min_stride


def _resolve_dim_base_info(
    dim_idx: int,
    size: Any,
    span: Any,
    step: int,
    phys_strides: Sequence[Any],
    base_stride: Any,
    absorb_dim0_stride: bool = True,
    outer_dim_size: Any = None,
    allow_hint_gcd: bool = False,
) -> tuple[Any, Any, bool, bool]:
  """Resolves (prev_stride, base_dim_size, is_reshaped_dim, is_sliced_dim)."""
  prev_stride = _effective_prev_stride(
      dim_idx,
      span,
      base_stride,
      phys_strides,
      absorb_dim0_stride=absorb_dim0_stride,
      outer_dim_size=outer_dim_size,
      allow_hint_gcd=allow_hint_gcd,
  )
  has_pos_base_stride = not symbolic_shapes.statically_known_true(
      base_stride <= 0
  )
  base_dim_size = prev_stride // base_stride if has_pos_base_stride else size
  is_reshaped_dim = has_pos_base_stride and bool(
      (prev_stride % base_stride) != 0
  )
  is_sliced_dim = not is_reshaped_dim and (
      step > 1
      or not symbolic_shapes.statically_known_true(span == base_dim_size)
  )
  return prev_stride, base_dim_size, is_reshaped_dim, is_sliced_dim


def _is_symbolic_unit_dim(size: Any, stride: Any) -> bool:
  """Returns whether `size` is 1 and `stride` is a non-constant SymInt."""
  return (
      _is_unit_dim(size)
      and isinstance(stride, torch.SymInt)
      and bool(stride.node.expr.free_symbols)
  )


def _strided_span(size: Any, step: int) -> Any:
  """Returns the element span of `size` elements spaced by `step >= 1`."""
  if step == 1:
    return size
  span = (size - 1) * step + 1
  if not symbolic_shapes.statically_known_true(size >= 1):
    return (
        torch.sym_max(0, span)
        if isinstance(span, torch.SymInt)
        else max(0, span)
    )
  return span


def _extract_dim_step_and_span(
    dim_idx: int,
    size: Any,
    stride: Any,
    base_stride: Any,
    allow_speculative_step: bool = True,
) -> tuple[int, Any]:
  """Extracts `(step, span)` for one physical dimension."""
  if _is_symbolic_unit_dim(size, stride):
    step = 1
  else:
    step = _extract_dim_step(
        dim_idx,
        stride,
        base_stride,
        allow_speculative_step=allow_speculative_step,
    )
  return step, _strided_span(size, step)


def _compute_base_strides_and_shapes(
    phys_shape: Sequence[Any],
    phys_strides: Sequence[Any],
    absorb_dim0_stride: bool = True,
    allow_hint_gcd: bool = False,
    allow_speculative_step: bool = True,
) -> tuple[list[Any], list[Any]]:
  """Computes contiguous base strides and shapes supporting slice step >= 1.

  Traverses dimensions backwards (innermost to outermost) to compute expected
  contiguous row-major strides (base_strides) and infer un-sliced base buffer
  shapes. Each stride must be a positive constant integer multiple `step >= 1`
  of the expected contiguous stride; otherwise raises NotImplementedError.

  Args:
    phys_shape: Sequence of dimension sizes in physical stride order.
    phys_strides: Sequence of dimension strides in physical stride order.
    absorb_dim0_stride: Whether `dim 1` may absorb `phys_strides[0]`. Setting
      this to False preserves `dim 1`'s span as its base size so `dim 0` takes
      the strided slice step instead.
    allow_hint_gcd: Whether `_effective_prev_stride` may fall back to concrete
      trace-time hint GCD for opaque symbolic outer strides.
    allow_speculative_step: Whether `_extract_dim_step` may specialize a
      symbolic stride to its concrete trace-time hint step via a Dynamo guard.

  Returns:
    A tuple of (base_shape, base_strides).

  Raises:
    NotImplementedError: If any stride is not a positive integer multiple of
      expected contiguous stride.
  """
  num_dims = len(phys_shape)
  base_shape = list(phys_shape)
  base_strides = [1] * num_dims
  exact_parent_stride: Any = None

  # Traverse from innermost (stride 1) to outermost dimension.
  for dim_idx in reversed(range(num_dims)):
    size = phys_shape[dim_idx]
    stride = phys_strides[dim_idx]
    if dim_idx < num_dims - 1:
      base_strides[dim_idx] = (
          exact_parent_stride
          if exact_parent_stride is not None
          else base_shape[dim_idx + 1] * base_strides[dim_idx + 1]
      )
      exact_parent_stride = None

    step, span = _extract_dim_step_and_span(
        dim_idx,
        size,
        stride,
        base_strides[dim_idx],
        allow_speculative_step=allow_speculative_step,
    )

    # Check if this dimension was sliced or reshaped from an outer stride jump.
    if dim_idx > 0:
      prev_stride, base_dim_size, is_reshaped_dim, is_sliced_dim = (
          _resolve_dim_base_info(
              dim_idx,
              size,
              span,
              step,
              phys_strides,
              base_strides[dim_idx],
              absorb_dim0_stride=absorb_dim0_stride,
              outer_dim_size=phys_shape[dim_idx - 1],
              allow_hint_gcd=allow_hint_gcd,
          )
      )
      if is_reshaped_dim or is_sliced_dim:
        base_shape[dim_idx] = base_dim_size
        # When prev_stride is divisible by base_strides[dim_idx], their product
        # equals prev_stride without retaining an unsimplified FloorDiv node.
        if not is_reshaped_dim and symbolic_shapes.statically_known_true(
            base_strides[dim_idx] > 0
        ):
          exact_parent_stride = prev_stride
    elif step > 1:
      base_shape[0] = span
  return base_shape, base_strides


def _expr_has_floordiv(expr: sympy.Basic) -> bool:
  """Returns whether `expr` contains any FloorDiv or CleanDiv sub-expression."""
  return any(
      sub.func.__name__ in ("FloorDiv", "CleanDiv")
      for sub in sympy.preorder_traversal(expr)
  )


def _has_floordiv(val: Any) -> bool:
  """Returns whether `val` is a SymInt containing FloorDiv or CleanDiv."""
  return isinstance(val, torch.SymInt) and _expr_has_floordiv(val.node.expr)


def _bound_floordiv_expr(expr: sympy.Expr, maximize: bool) -> sympy.Expr | None:
  """Computes a sound linear upper/lower bound by relaxing positive FloorDivs.

  Uses `(num - (d - 1)) / d <= FloorDiv(num, d) <= num / d` for concrete
  positive integer divisors `d > 0`, and exact `CleanDiv(num, d) == num / d`.
  Returns `None` if `expr` contains a non-linear or unsupported FloorDiv form.
  """
  if not _expr_has_floordiv(expr):
    return expr
  if expr.is_Add:
    bounded_terms: list[sympy.Expr] = []
    for arg in expr.args:
      if not isinstance(arg, sympy.Expr):
        return None
      bounded = _bound_floordiv_expr(arg, maximize)
      if bounded is None:
        return None
      bounded_terms.append(bounded)
    return sympy.Add(*bounded_terms)
  if expr.is_Mul:
    coeff, rest = expr.as_coeff_Mul()
    if coeff == 0:
      return sympy.Integer(0)
    if not (coeff.is_number and coeff.is_real) or coeff == 1 or rest == expr:
      return None
    bounded_rest = _bound_floordiv_expr(
        rest, maximize if coeff > 0 else not maximize
    )
    return None if bounded_rest is None else coeff * bounded_rest
  func_name = expr.func.__name__
  if func_name in ("FloorDiv", "CleanDiv") and len(expr.args) == 2:
    num, denom = expr.args
    if not (
        isinstance(num, sympy.Expr)
        and isinstance(denom, sympy.Integer)
        and int(denom) > 0
    ):
      return None
    bounded_num = _bound_floordiv_expr(num, maximize)
    if bounded_num is None:
      return None
    if func_name == "CleanDiv" or maximize:
      return bounded_num / denom
    return (bounded_num - (int(denom) - 1)) / denom
  return None


def _is_provably_non_negative_floordiv(
    expr: sympy.Expr, shape_env: Any
) -> bool:
  """Returns True when a sound FloorDiv relaxation proves `expr >= 0`."""
  lower = _bound_floordiv_expr(expr, maximize=False)
  if lower is None:
    return False
  lower = sympy.expand(lower)
  if lower.is_number:
    return bool(lower >= 0)
  if shape_env is None:
    return False
  numer, denom = sympy.fraction(sympy.together(lower))
  if not (denom.is_Integer and int(denom) > 0):
    return False
  int_lower = sympy.expand(numer)
  return symbolic_shapes.statically_known_true(
      _to_sym(int_lower, shape_env) >= 0
  )


def _is_non_negative_offset(dim_offset: Any) -> bool:
  """Returns whether `dim_offset >= 0`, using sound FloorDiv bounds."""
  if symbolic_shapes.statically_known_true(dim_offset >= 0):
    return True
  if _has_floordiv(dim_offset):
    shape_env = _find_shape_env(dim_offset)
    if _is_provably_non_negative_floordiv(_to_expr(dim_offset), shape_env):
      return True
  return not bool(dim_offset < 0)


def _fits_base_size(base_size: Any, required_end: Any) -> bool:
  """Returns whether `required_end <= base_size`, avoiding FloorDiv guards."""
  if symbolic_shapes.statically_known_true(base_size >= required_end):
    return True
  if _has_floordiv(base_size) or _has_floordiv(required_end):
    shape_env = _find_shape_env(base_size, required_end)
    if _is_provably_non_negative_floordiv(
        _to_expr(base_size) - _to_expr(required_end), shape_env
    ):
      return True
  return not bool(base_size < required_end)


def _validate_dimension_slice(
    dim_idx: int,
    size: Any,
    stride: Any,
    prev_stride: Any,
    dim_offset: Any,
    base_size: Any,
    is_reshaped_dim: bool,
    step: int = 1,
    base_stride: Any = None,
) -> bool:
  """Validates that slice fits within base bounds and enforces divisibility guards.

  Performs three validation checks:
  1. Lower bound check: Ensures dim_offset >= 0 (slice start does not precede
  0).
  2. Upper bound check: Ensures the sliced window (dim_offset + span, where
     span = (size - 1) * step + 1) does not exceed the reconstructed base
     dimension size.
  3. Divisibility check: For reshaped dimensions, ensures prev_stride is evenly
     divisible by base_stride.

  Args:
    dim_idx: Index of the dimension being validated.
    size: Sliced size of the dimension.
    stride: Physical stride of the dimension.
    prev_stride: Stride of the preceding outer dimension (dim_idx - 1).
    dim_offset: Starting coordinate offset along this dimension.
    base_size: Reconstructed base buffer size for this dimension.
    is_reshaped_dim: Whether this dimension was created by a reshape.
    step: Slice step along this dimension (defaults to 1).
    base_stride: Expected contiguous stride for this dimension; defaults to
      `stride` when omitted.

  Returns:
    True if the dimension slice is valid, False otherwise.
  """
  if base_stride is None:
    base_stride = stride

  # Check that the slice start offset does not precede the start of the buffer.
  if not _is_non_negative_offset(dim_offset):
    logging.debug(
        "_build_body [dim_idx=%d]: return False (negative slice offset: %s <"
        " 0)",
        dim_idx,
        _fmt_sym(dim_offset),
    )
    return False

  span = _strided_span(size, step)
  required_end = dim_offset + span
  # Check that the sliced window does not exceed the base buffer dimension,
  # using sound FloorDiv linear relaxation when applicable to avoid emitting
  # nonlinear FloorDiv guards.
  if not _fits_base_size(base_size, required_end):
    logging.debug(
        "_build_body [dim_idx=%d]: return False (overlapping view: base_size"
        " %s < required end %s)",
        dim_idx,
        _fmt_sym(base_size),
        _fmt_sym(required_end),
    )
    return False

  # Enforce divisibility guard for reshaped dimensions.
  if (
      dim_idx > 0
      and is_reshaped_dim
      and not symbolic_shapes.statically_known_true(base_stride <= 0)
  ):
    if (prev_stride % base_stride) != 0:
      logging.debug(
          "_build_body [dim_idx=%d]: return False (divisibility failed %s %%"
          " %s != 0)",
          dim_idx,
          _fmt_sym(prev_stride),
          _fmt_sym(base_stride),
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
    absorb_dim0_stride: bool = True,
    allow_hint_gcd: bool = False,
    allow_speculative_step: bool = True,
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
    absorb_dim0_stride: Whether `dim 1` may absorb `phys_strides[0]`.
    allow_hint_gcd: Whether `_effective_prev_stride` may fall back to concrete
      trace-time hint GCD for opaque symbolic outer strides.
    allow_speculative_step: Whether `_extract_dim_step` may specialize a
      symbolic stride to its concrete trace-time hint step via a Dynamo guard.

  Returns:
    List of slice operation tuples (dim_idx, start, end, step) in forward
    dimension order.

  Raises:
    NotImplementedError: If slice bounds exceed base buffer or divisibility
      check fails.
  """
  num_dims = len(phys_shape)
  slice_ops: list[tuple[int, Any, Any, Any]] = []

  # Iterate backwards (innermost to outermost) to determine slice bounds.
  for dim_idx in reversed(range(num_dims)):
    size = phys_shape[dim_idx]
    stride = phys_strides[dim_idx]
    step, span = _extract_dim_step_and_span(
        dim_idx,
        size,
        stride,
        base_strides[dim_idx],
        allow_speculative_step=allow_speculative_step,
    )
    dim_offset = dim_offsets[dim_idx]
    has_offset = not symbolic_shapes.statically_known_true(dim_offset == 0)
    is_reshaped_dim = False
    is_sliced_dim = False

    logging.debug(
        "_build_body [dim_idx=%d]: size=%s, stride=%s, step=%d,"
        " dim_offset=%s, base_strides[%d]=%s",
        dim_idx,
        _fmt_sym(size),
        _fmt_sym(stride),
        step,
        _fmt_sym(dim_offset),
        dim_idx,
        _fmt_sym(base_strides[dim_idx]),
    )

    emitted_step = 1 if _is_unit_dim(size) else step
    if dim_idx > 0:
      prev_stride, base_dim_size, is_reshaped_dim, is_sliced_dim = (
          _resolve_dim_base_info(
              dim_idx,
              size,
              span,
              step,
              phys_strides,
              base_strides[dim_idx],
              absorb_dim0_stride=absorb_dim0_stride,
              outer_dim_size=phys_shape[dim_idx - 1],
              allow_hint_gcd=allow_hint_gcd,
          )
      )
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
            step=step,
            base_stride=base_strides[dim_idx],
        ):
          raise NotImplementedError(
              f"Unsupported view decomposition at dim_idx={dim_idx}: slice"
              f" bounds [offset={_fmt_sym(dim_offset)},"
              f" end={_fmt_sym(dim_offset + span)}, step={step}] exceed base"
              f" dimension size {_fmt_sym(base_shape[dim_idx])} or indivisible"
              f" stride jump ({_fmt_sym(prev_stride)} %"
              f" {_fmt_sym(base_strides[dim_idx])} != 0)."
          )
    elif has_offset or emitted_step > 1:
      if not _is_non_negative_offset(dim_offset):
        raise NotImplementedError(
            "Unsupported view decomposition at dim_idx=0: negative offset"
            f" {_fmt_sym(dim_offset)}."
        )
      base_shape[0] = dim_offset + span
      logging.debug(
          "_build_body [dim_idx=0]: updated base_shape[0]=%s",
          _fmt_sym(base_shape[0]),
      )

    # Append slice op if dim has non-zero offset, step > 1, or is
    # sliced/reshaped.
    if compute_slice_ops and (
        has_offset
        or emitted_step > 1
        or (dim_idx > 0 and (is_reshaped_dim or is_sliced_dim))
    ):
      required_end = dim_offset + span
      logging.debug(
          "_build_body [dim_idx=%d]: appended slice_op=(%d, start=%s, end=%s,"
          " step=%d)",
          dim_idx,
          dim_idx,
          _fmt_sym(dim_offset),
          _fmt_sym(required_end),
          emitted_step,
      )
      slice_ops.append((dim_idx, dim_offset, required_end, emitted_step))

  if compute_slice_ops:
    # Reverse so that slice operations apply in forward dimension order (0..n-1).
    slice_ops.reverse()
  return slice_ops


def _build_body_and_numel(
    phys_shape: Sequence[Any],
    phys_strides: Sequence[Any],
    storage_offset: Any,
    compute_slice_ops: bool = True,
    absorb_dim0_stride: bool = True,
    allow_hint_gcd: bool = False,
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
      phys_shape,
      phys_strides,
      absorb_dim0_stride=absorb_dim0_stride,
      allow_hint_gcd=allow_hint_gcd,
      allow_speculative_step=allow_speculative_mod,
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
      absorb_dim0_stride=absorb_dim0_stride,
      allow_hint_gcd=allow_hint_gcd,
      allow_speculative_step=allow_speculative_mod,
  )
  # Use `base_shape[0] * base_strides[0]` so exact divisibility cancellations
  # folded via `exact_parent_stride` do not retain redundant `FloorDiv` nodes.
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
  if _has_floordiv(base_numel) or _has_floordiv(view_span):
    span_shape_env = _find_shape_env(base_numel, view_span)
    if _is_provably_non_negative_floordiv(
        _to_expr(view_span) - _to_expr(base_numel), span_shape_env
    ):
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
  if _has_floordiv(base_numel) or _has_floordiv(storage_numel):
    shape_env = _find_shape_env(base_numel, storage_numel)
    if _is_provably_non_negative_floordiv(
        _to_expr(storage_numel) - _to_expr(base_numel), shape_env
    ):
      return True
  return bool(base_numel <= storage_numel)


def _try_decompose_dynamic_inner_stride_select(
    phys_shape: Sequence[Any],
    phys_strides: Sequence[Any],
    perm_list: Sequence[int] | None,
    storage_offset: Any,
    storage_numel: Any,
    view_span: Any,
    compute_slice_ops: bool = True,
    allow_speculative_mod: bool = True,
) -> tuple[list[Any], list[tuple[str, tuple[Any, ...]]]] | None:
  """Lifts an innermost dynamic symbolic stride into `(..., s) + select`.

  For views such as `M[:, j]` with shape `(..., k)` and symbolic stride
  `(..., s)`, appending a synthetic unit inner column `(1, 1)` reconstructs
  base shape `(..., k, s)` and a unit-step `select` instead of specializing `s`.

  Args:
    phys_shape: Dimension sizes in physical stride order.
    phys_strides: Dimension strides in physical stride order.
    perm_list: Optional final permutation to append after `select`, or `None`
      when the physical order already matches logical order.
    storage_offset: View storage offset in elements.
    storage_numel: Underlying storage size in elements.
    view_span: Precomputed view span in elements.
    compute_slice_ops: Whether to construct canonical FX view op tuples.
    allow_speculative_mod: Whether speculative modulo/hint-GCD guards may be
      installed during probing.

  Returns:
    A tuple `(base_shape, view_ops)` when lifted within `storage_numel`, or
    `None` if the physical innermost dim is unit/non-symbolic, body building
    fails, or the reconstructed base would exceed `storage_numel`.
  """
  if not phys_shape or _is_unit_dim(phys_shape[-1]):
    return None
  inner_stride = phys_strides[-1]
  if not (
      isinstance(inner_stride, torch.SymInt)
      and inner_stride.node.expr.free_symbols
  ):
    return None

  inner_hint = _optional_hint(inner_stride)
  if inner_hint is None or inner_hint <= 0:
    return None

  synth_dim = len(phys_shape)
  aug_shape = [*phys_shape, 1]
  aug_strides = [*phys_strides, 1]
  shape_env = _find_shape_env(
      phys_shape, phys_strides, storage_offset, storage_numel
  )
  hint_gcd_modes = (False, True) if allow_speculative_mod else (False,)

  def _probe_lift(
      allow_hint_gcd: bool,
  ) -> tuple[list[Any], list[tuple[str, tuple[Any, ...]]]] | None:
    try:
      base_shape, slice_ops, base_numel = _build_body_and_numel(
          aug_shape,
          aug_strides,
          storage_offset,
          compute_slice_ops,
          allow_hint_gcd=allow_hint_gcd,
          allow_speculative_mod=allow_speculative_mod,
      )
    except NotImplementedError:
      return None
    # Reject candidates where the synthetic inner dim collapsed to a concrete
    # integer (e.g. 1 or a concrete GCD like 2) instead of remaining symbolic
    # and absorbing the dynamic inner stride.
    if not (
        isinstance(base_shape[synth_dim], torch.SymInt)
        and base_shape[synth_dim].node.expr.free_symbols
    ):
      return None
    if not _fits_storage_numel(
        base_shape, storage_numel, view_span, base_numel=base_numel
    ):
      return None
    if not compute_slice_ops:
      return base_shape, []

    select_index: Any = 0
    kept_slices: list[tuple[int, Any, Any, Any]] = []
    for dim_idx, start, end, step in slice_ops:
      if dim_idx == synth_dim:
        if step != 1:
          return None
        select_index = start
      else:
        kept_slices.append((dim_idx, start, end, step))

    view_ops = _assemble_canonical_view_ops(kept_slices, None)
    view_ops.append(("select", (synth_dim, select_index)))
    if perm_list is not None:
      view_ops.append(("permute", (perm_list,)))
    return base_shape, view_ops

  for allow_hint_gcd in hint_gcd_modes:
    result = _try_with_deferred_guards(
        shape_env, functools.partial(_probe_lift, allow_hint_gcd)
    )
    if result is not None:
      return result
  return None


def _try_build_unabsorbed_dim0_body(
    phys_shape: Sequence[Any],
    phys_strides: Sequence[Any],
    storage_offset: Any,
    storage_numel: Any,
    view_span: Any,
    compute_slice_ops: bool,
    allow_speculative_mod: bool = True,
) -> tuple[list[Any], list[tuple[int, Any, Any, Any]]] | None:
  """Retries `_build_body_and_numel` with `absorb_dim0_stride=False` when safe.

  Skips unit-sized outer/inner dims so trailing/stray unit-dim layouts still
  preserve their expected unit-free layout fallback or error behavior.

  Returns:
    `(base_shape, slice_ops)` when `dim 0` takes the strided slice step and
    fits within `storage_numel`, or `None` otherwise.
  """
  if (
      len(phys_shape) < 2
      or _is_unit_dim(phys_shape[0])
      or _is_unit_dim(phys_shape[1])
  ):
    return None
  try:
    alt_base, alt_slices, alt_numel = _build_body_and_numel(
        phys_shape,
        phys_strides,
        storage_offset,
        compute_slice_ops,
        absorb_dim0_stride=False,
        allow_speculative_mod=allow_speculative_mod,
    )
  except NotImplementedError:
    return None
  if _fits_storage_numel(
      alt_base, storage_numel, view_span, base_numel=alt_numel
  ):
    return alt_base, alt_slices
  return None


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

  if any(
      isinstance(st, torch.SymInt) and st.node.expr.free_symbols
      for st in strides
  ):

    def _probe_inner_stride_select() -> (
        tuple[list[Any], list[tuple[str, tuple[Any, ...]]]] | None
    ):
      try:
        phys_shape, phys_strides, perm_list = _build_tail(shape, strides)
        return _try_decompose_dynamic_inner_stride_select(
            phys_shape,
            phys_strides,
            perm_list,
            storage_offset,
            storage_numel,
            view_span,
            compute_slice_ops=compute_slice_ops,
            allow_speculative_mod=allow_speculative_mod,
        )
      except NotImplementedError:
        return None

    lifted = _try_with_deferred_guards(shape_env, _probe_inner_stride_select)
    if lifted is not None:
      return lifted

  storage_is_sym = isinstance(storage_numel, torch.SymInt) and bool(
      storage_numel.node.expr.free_symbols
  )

  def _probe_absorbed_body(
      allow_hint_gcd: bool,
  ) -> tuple[list[Any], list[tuple[str, tuple[Any, ...]]]] | None:
    try:
      phys_shape, phys_strides, perm_list = _build_tail(shape, strides)
      base_shape, slice_ops, base_numel = _build_body_and_numel(
          phys_shape,
          phys_strides,
          storage_offset,
          compute_slice_ops,
          allow_hint_gcd=allow_hint_gcd,
          allow_speculative_mod=allow_speculative_mod,
      )
    except NotImplementedError:
      logging.debug(
          "_decompose_non_broadcast_layout: stride-sorted layout failed for"
          " shape=%s strides=%s (allow_hint_gcd=%s), falling back",
          shape,
          strides,
          allow_hint_gcd,
      )
      return None
    # Gate on symbolic storage so unit-step column slices on dynamic-row graph
    # inputs (concrete storage) keep their absorbed unit-step layout, while
    # symbolic-storage dim-0 strided slices fall through to unabsorbed dim 0.
    requires_extra_storage = (
        storage_is_sym
        and len(base_shape) >= 2
        and isinstance(base_shape[0], torch.SymInt)
        and bool(base_shape[0].node.expr.free_symbols)
        and not symbolic_shapes.statically_known_true(base_numel <= view_span)
        and not symbolic_shapes.statically_known_true(
            base_numel <= storage_numel
        )
    )
    if requires_extra_storage or not _fits_storage_numel(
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

  hint_gcd_modes = (False, True) if allow_speculative_mod else (False,)
  for allow_hint_gcd in hint_gcd_modes:
    absorbed = _try_with_deferred_guards(
        shape_env, functools.partial(_probe_absorbed_body, allow_hint_gcd)
    )
    if absorbed is not None:
      return absorbed

  def _probe_unabsorbed_dim0_body() -> (
      tuple[list[Any], list[tuple[str, tuple[Any, ...]]]] | None
  ):
    phys_shape, phys_strides, perm_list = _build_tail(shape, strides)
    unabsorbed = _try_build_unabsorbed_dim0_body(
        phys_shape,
        phys_strides,
        storage_offset,
        storage_numel,
        view_span,
        compute_slice_ops,
        allow_speculative_mod=allow_speculative_mod,
    )
    if unabsorbed is None:
      return None
    return _finalize_layout_result(
        unabsorbed[0], unabsorbed[1], perm_list, compute_slice_ops
    )

  unabsorbed_result = _try_with_deferred_guards(
      shape_env, _probe_unabsorbed_dim0_body
  )
  if unabsorbed_result is not None:
    return unabsorbed_result

  phys_shape, phys_strides, perm_list = _build_unit_free_tail(shape, strides)

  def _probe_unit_free_no_hint_gcd() -> (
      tuple[list[Any], list[tuple[str, tuple[Any, ...]]]] | None
  ):
    try:
      base_shape, slice_ops, base_numel = _build_body_and_numel(
          phys_shape,
          phys_strides,
          storage_offset,
          compute_slice_ops,
          allow_hint_gcd=False,
          allow_speculative_mod=allow_speculative_mod,
      )
    except NotImplementedError:
      return None
    if not _fits_storage_numel(
        base_shape, storage_numel, view_span, base_numel=base_numel
    ):
      return None
    return _finalize_layout_result(
        base_shape, slice_ops, perm_list, compute_slice_ops
    )

  if allow_speculative_mod:
    unit_free_result = _try_with_deferred_guards(
        shape_env, _probe_unit_free_no_hint_gcd
    )
    if unit_free_result is not None:
      return unit_free_result

  base_shape, slice_ops, base_numel = _build_body_and_numel(
      phys_shape,
      phys_strides,
      storage_offset,
      compute_slice_ops,
      allow_hint_gcd=allow_speculative_mod,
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
  - Innermost dynamic symbolic strides via `(..., s) + select` lifting when
    the inferred base fits within `storage_numel`.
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

    def _probe_zero_offset_guard_free() -> (
        tuple[list[Any], list[tuple[str, tuple[Any, ...]]]] | None
    ):
      try:
        return _decompose_non_broadcast_layout(
            pre_expand_shape,
            strides,
            storage_offset,
            storage_numel,
            compute_slice_ops,
            allow_speculative_mod=False,
        )
      except NotImplementedError:
        return None

    zero_offset_result = _try_with_deferred_guards(
        shape_env, _probe_zero_offset_guard_free
    )
    if zero_offset_result is not None:
      base_shape, view_ops = zero_offset_result
    else:
      base_shape, view_ops = _decompose_non_broadcast_layout(
          pre_expand_shape,
          strides,
          storage_offset,
          storage_numel,
          compute_slice_ops,
          allow_speculative_mod=True,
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
