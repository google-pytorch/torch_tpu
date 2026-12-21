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

"""Overrides for upstream PyTorch Meta kernel registrations on TPU."""

from collections.abc import Callable, Sequence
import functools
import importlib
import inspect
import math
from typing import Any

import torch
from torch import _decomp
from torch import _meta_registrations
from torch._decomp import decompositions
from torch._subclasses import fake_tensor
from torch.utils import _pytree
from torch_tpu._internal import warnings
from torch_tpu._internal.utils import tt_warnings

_registered = False
_meta_libs: dict[str, torch.library.Library] = {}


def _get_meta_lib(namespace: str) -> torch.library.Library:
  lib = _meta_libs.get(namespace)
  if lib is None:
    lib = torch.library.Library(namespace, "IMPL", "Meta")
    _meta_libs[namespace] = lib
  return lib


def register_meta_override(
    op_name: str,
    fn: Callable[..., Any],
    *,
    overload: str = "default",
    namespace: str = "aten",
    tpu_only: bool = False,
) -> bool:
  """Registers a Meta kernel override for `<namespace>::<op_name>.<overload>`.

  Safely returns False without modifying `torch.ops` when the op or overload
  does not exist in the active PyTorch version.

  When `tpu_only=True`, wraps `fn` so TPU tensors run `fn` while non-TPU
  tensors delegate to the active upstream Python Meta kernel
  (`op.py_kernels[Meta]`, falling back to `_decomp.meta_table` when no
  non-Python Meta/composite kernel is registered). Warns and returns False
  without overwriting if the op is a view op, has a `CompositeImplicitAutograd`
  kernel, has a decomposition in `_decomp.decomposition_table` /
  `_decomp.pre_autograd_decomposition_table` without a `_decomp.meta_table`
  entry, or has no `op.py_kernels[Meta]` kernel and instead has a non-Python
  `Meta`, `CompositeExplicitAutograd`, or
  `CompositeExplicitAutogradNonFunctional` kernel.

  Args:
    op_name: Operator name within `namespace` (e.g. `"_grouped_mm"`).
    fn: Meta kernel callable to register.
    overload: Overload name on the op packet; `"default"` and `""` both map to
      the unnamed default overload (`packet.default`).
    namespace: PyTorch operator namespace (defaults to `"aten"`).
    tpu_only: If True, dispatch only TPU tensors to `fn` and delegate non-TPU
      tensors to the upstream Python Meta kernel.

  Returns:
    True if the override was registered, False if the op/overload is absent or
    if a `tpu_only=True` registration was skipped to avoid clobbering an
    upstream decomposition or non-Python Meta/composite kernel.
  """
  # pylint: disable=protected-access
  qualname = f"{namespace}::{op_name}"
  overload = overload or "default"
  use_overload = "" if overload == "default" else overload
  try:
    if torch._C._get_operation_overload(qualname, use_overload) is None:
      return False
  except RuntimeError:
    return False
  packet = getattr(getattr(torch.ops, namespace), op_name)
  op = getattr(packet, overload, None)
  if op is None:
    return False

  meta_key = torch._C.DispatchKey.Meta
  impl_fn: Callable[..., Any] = fn
  if tpu_only:
    py_meta = op.py_kernels.get(meta_key)
    non_python_meta_keys = (
        meta_key,
        torch._C.DispatchKey.CompositeExplicitAutograd,
        torch._C.DispatchKey.CompositeExplicitAutogradNonFunctional,
    )
    # `activate_meta()` populates `op.py_kernels[Meta]` for decompositions,
    # `CompositeImplicitAutograd` ops, and views at import time, so check those
    # unconditionally instead of gating on `py_meta is None`. Conversely, ops in
    # `cpp_meta_supports_symint_ops` keep `op.py_kernels[Meta]` unset even when
    # `_decomp.meta_table` has an entry, so gate `non_python_meta_keys` on
    # `py_meta is None`.
    has_unwrappable_upstream = (
        op.has_kernel_for_dispatch_key(
            torch._C.DispatchKey.CompositeImplicitAutograd
        )
        or op.is_view
        or (
            op not in _decomp.meta_table
            and (
                op in _decomp.decomposition_table
                or op in _decomp.pre_autograd_decomposition_table
            )
        )
        or (
            py_meta is None
            and any(
                op.has_kernel_for_dispatch_key(key)
                for key in non_python_meta_keys
            )
        )
    )
    if has_unwrappable_upstream:
      tt_warnings.warn(
          f"torch {torch.__version__} has a view, decomposition, or non-Python"
          f" Meta / composite kernel for {op}; TPU-only meta override not"
          " installed to avoid clobbering non-TPU tensors.",
          warnings.TORCH_TPU,
      )
      return False

    upstream_meta = py_meta or _decomp.meta_table.get(op)

    def _tpu_only_wrapper(*args: Any, **kwargs: Any) -> Any:
      if any(
          isinstance(arg, torch.Tensor)
          and _meta_registrations.device_hint(arg) == "tpu"
          for arg in _pytree.tree_iter((args, kwargs))
      ):
        return fn(*args, **kwargs)
      if upstream_meta is not None:
        return upstream_meta(*args, **kwargs)
      raise NotImplementedError(  # RAW_RAISE_OK=PyTorch Meta dispatcher protocol
          f"No upstream Meta implementation for {op} on non-TPU tensors"
      )  # ERROR_COV_INFEASIBLE=Only reachable if tpu_only wraps an op with no upstream Meta.

    impl_fn = _tpu_only_wrapper

  _get_meta_lib(namespace).impl(op, impl_fn, allow_override=True)
  if hasattr(torch._C, "_fake_dispatch_register_meta"):
    schema = op._schema
    torch._C._fake_dispatch_register_meta(schema.name, schema.overload_name)
  _decomp.meta_table[op] = impl_fn
  op.py_kernels.pop(meta_key, None)
  op.py_impl(meta_key)(impl_fn)
  # pylint: enable=protected-access
  return True

_LOW_PRECISION_FLOATS: frozenset[torch.dtype] = frozenset(
    d
    for name in (
        "float8_e4m3fn",
        "float8_e4m3fnuz",
        "float8_e5m2",
        "float8_e5m2fnuz",
        "float8_e8m0fnu",
        "float4_e2m1fn_x2",
    )
    if (d := getattr(torch, name, None)) is not None
)


def _format_dtype(dtype: torch.dtype) -> str:
  return str(dtype).removeprefix("torch.")


def _effective_device(tensor: torch.Tensor) -> torch.device:
  maybe_get_fake_device = getattr(fake_tensor, "maybe_get_fake_device", None)
  if maybe_get_fake_device is not None:
    fake_device = maybe_get_fake_device(tensor)
    if fake_device is not None:
      return fake_device
  elif isinstance(tensor, fake_tensor.FakeTensor):
    return tensor.fake_device
  return tensor.device


@decompositions.out_wrapper(exact_dtype=True)
def _addmm_dtype_meta(
    self: torch.Tensor,
    mat1: torch.Tensor,
    mat2: torch.Tensor,
    out_dtype: torch.dtype,
    beta: Any = 1,
    alpha: Any = 1,
):
  if not self.is_floating_point() and not self.is_complex():
    beta = int(beta)
    alpha = int(alpha)
  out = alpha * torch.mm(mat1, mat2, out_dtype=out_dtype)
  if beta == 0:
    return out
  return out + beta * self.to(out_dtype).expand_as(out)


# Expose the replacement decomposition on `torch._decomp.decompositions` so
# `FakeTensorMode` (`torch_decomp_decompositions`) recognizes it on both
# static and symbolic shape paths.
_addmm_dtype_meta.__module__ = decompositions.__name__
setattr(decompositions, _addmm_dtype_meta.__name__, _addmm_dtype_meta)


# TODO: Remove once minimum supported PyTorch includes
# https://github.com/pytorch/pytorch/pull/179634 and
# https://github.com/pytorch/pytorch/pull/195594 (PyTorch 2.12+).
def _patch_addmm_dtype_meta(meta_lib: torch.library.Library) -> None:
  """Patches `aten.addmm.dtype` and `aten.addmm.dtype_out` Meta/decompositions."""
  # pylint: disable=protected-access
  meta_key = torch._C.DispatchKey.Meta
  op_to_fn: tuple[tuple[Any, Callable[..., Any]], ...] = (
      (torch.ops.aten.addmm.dtype, _addmm_dtype_meta),
      (torch.ops.aten.addmm.dtype_out, _addmm_dtype_meta),
  )
  patched = False
  for op, fn in op_to_fn:
    existing = _decomp.decomposition_table.get(op)
    if (
        existing is not None
        and "out_dtype" in inspect.signature(existing).parameters
    ):
      continue
    _decomp.decomposition_table[op] = fn
    if op in _decomp.pre_autograd_decomposition_table:
      _decomp.pre_autograd_decomposition_table[op] = fn
    op.py_kernels.pop(meta_key, None)
    meta_lib.impl(op, fn, allow_override=True)
    op.py_impl(meta_key)(fn)
    patched = True
  if patched:
    fake_tensor.torch_decomp_decompositions.cache_clear()
  # pylint: enable=protected-access


@decompositions.out_wrapper(exact_dtype=True)
def _bmm_dtype_meta(
    self: torch.Tensor,
    mat2: torch.Tensor,
    out_dtype: torch.dtype,
):
  return _meta_registrations.common_meta_baddbmm_bmm(
      self, mat2, True, out_dtype=out_dtype
  )


# TODO: b/576283069 - Remove once minimum supported PyTorch includes
# https://github.com/pytorch/pytorch/pull/175619 (PyTorch 2.12+).
def _patch_bmm_dtype_meta() -> None:
  """Patches `aten.bmm.dtype` and `aten.bmm.dtype_out` Meta kernels."""
  # pylint: disable=protected-access
  meta_key = torch._C.DispatchKey.Meta
  for overload in ("dtype", "dtype_out"):
    op = getattr(torch.ops.aten.bmm, overload, None)
    if op is None:
      continue
    existing = op.py_kernels.get(meta_key)
    if (
        existing is not None and "out" in inspect.signature(existing).parameters
    ) or (
        existing is None
        and torch._C._dispatch_has_kernel_for_dispatch_key(op.name(), meta_key)
    ):
      continue
    register_meta_override("bmm", _bmm_dtype_meta, overload=overload)
  # pylint: enable=protected-access


# TODO: Remove once PyTorch includes https://github.com/pytorch/pytorch/pull/194271
# and https://github.com/pytorch/pytorch/pull/198303 (PyTorch 2.15+).
def _is_non_overlapping_and_dense(
    sizes: tuple[Any, ...], strides: tuple[Any, ...]
) -> bool:
  """Mirrors `TensorImpl::is_non_overlapping_and_dense` (works with SymInt)."""
  if any(s == 0 for s in sizes):
    return True
  ndim = len(sizes)
  if ndim == 0:
    return True
  if ndim == 1:
    return bool(sizes[0] < 2 or strides[0] == 1)
  non_trivial = [i for i in range(ndim) if not (sizes[i] < 2)]
  non_trivial.sort(key=lambda i: strides[i])
  require_stride: Any = 1
  for i in non_trivial:
    if strides[i] != require_stride:
      return False
    require_stride *= sizes[i]
  return True


def _infer_dense_strides(
    sizes: tuple[Any, ...], strides: tuple[Any, ...]
) -> list[Any]:
  """Mirrors `at::infer_dense_strides` (for symbolic and concrete shapes)."""
  ndim = len(sizes)
  if ndim == 0:
    return []
  if ndim == 1:
    return [1]
  perm = list(range(ndim - 1, -1, -1))
  for i in range(1, ndim):
    dim1 = i
    for j in range(1, i + 1):
      dim0 = i - j
      s0 = strides[perm[dim0]]
      s1 = strides[perm[dim1]]
      if s0 == 0 or s1 == 0:
        comp = 0
      elif s0 < s1:
        comp = -1
      elif s0 > s1:
        comp = 1
      elif sizes[perm[dim0]] > sizes[perm[dim1]]:
        comp = 1
      else:
        comp = 0
      if comp > 0:
        perm[dim0], perm[dim1] = perm[dim1], perm[dim0]
        dim1 = dim0
      elif comp < 0:
        break
  out_strides: list[Any] = [0] * ndim
  curr_stride: Any = 1
  for idx in perm:
    out_strides[idx] = curr_stride
    if sizes[idx] > 1:
      curr_stride *= sizes[idx]
  return out_strides


def _patch_sdpa_meta(meta_lib: torch.library.Library) -> None:
  """Patches `aten._scaled_dot_product_fused_attention_overrideable` Meta kernel."""
  # pylint: disable=protected-access
  op = torch.ops.aten._scaled_dot_product_fused_attention_overrideable.default
  meta_key = torch._C.DispatchKey.Meta
  upstream_meta = op.py_kernels.pop(meta_key, None)
  if upstream_meta is None:
    return

  def _sdpa_overrideable_meta(
      query: torch.Tensor,
      key: torch.Tensor,
      value: torch.Tensor,
      attn_bias: torch.Tensor | None = None,
      dropout_p: float = 0.0,
      is_causal: bool = False,
      return_debug_mask: bool = False,
      scale: float | None = None,
  ):
    if _meta_registrations.device_hint(query) == "tpu" and query.dim() in (
        3,
        4,
    ):
      s_kv = key.size(-2)
      torch._check(
          s_kv == value.size(-2),
          lambda: (
              f"key sequence length ({s_kv}) must match "
              f"value sequence length ({value.size(-2)})"
          ),
      )
      if attn_bias is not None:
        bias_s_kv = attn_bias.size(-1)
        if bias_s_kv != 1:
          torch._check(
              bias_s_kv == s_kv,
              lambda: (
                  f"attn_bias last dimension must match S_KV ({s_kv}) "
                  f"or be 1 for broadcasting, but got {bias_s_kv}"
              ),
          )
      if key.dim() in (3, 4) and value.dim() in (3, 4):
        batch_shape = torch.broadcast_shapes(
            query.shape[:-3], key.shape[:-3], value.shape[:-3]
        )
        out_shape = (*batch_shape, *query.shape[-3:-1], value.size(-1))
        if (
            len(batch_shape) == query.dim() - 3
            and batch_shape == query.shape[:-3]
        ):
          res = _meta_registrations.alloc_with_matching_layout(query, out_shape)
        else:
          # Match `MatchingLayoutStrides(b_query, out_dims)` in C++ without
          # calling `query.expand(...)` (which fails on SymInt under Meta
          # dispatch) and while handling 3D inputs on PyTorch < 2.12.
          q_strides = query.stride()
          if len(out_shape) > query.dim():
            prepended_stride = (
                query.size(0) * q_strides[0] if batch_shape[0] == 1 else 0
            )
            padded_strides = (prepended_stride, *q_strides)
          else:
            padded_strides = tuple(
                0
                if i < query.dim() - 3 and query.shape[i] != batch_shape[i]
                else s
                for i, s in enumerate(q_strides)
            )
          if query.size(-1) == value.size(-1):
            if _is_non_overlapping_and_dense(out_shape, padded_strides):
              strides = list(padded_strides)
            else:
              strides = _infer_dense_strides(out_shape, padded_strides)
          else:
            fill_order = sorted(
                range(len(out_shape)),
                key=lambda idx: (
                    padded_strides[idx] if padded_strides[idx] else math.inf
                ),
            )
            strides = [0] * len(fill_order)
            stride = 1
            for idx in fill_order:
              strides[idx] = stride
              stride *= out_shape[idx]
          res = torch.empty_strided(
              out_shape, strides, dtype=query.dtype, device=query.device
          )
        lse_shape = (*batch_shape, *query.shape[-3:-1])
        logsum_exp = torch.empty(
            lse_shape, dtype=torch.float, device=query.device
        )
        seed = torch.empty((), dtype=torch.long, device="meta")
        offset = torch.empty((), dtype=torch.long, device="meta")
        return (
            res,
            logsum_exp,
            None,
            None,
            query.size(-2),
            s_kv,
            seed,
            offset,
            None,
        )
    return upstream_meta(
        query,
        key,
        value,
        attn_bias,
        dropout_p,
        is_causal,
        return_debug_mask,
        scale,
    )

  meta_lib.impl(op, _sdpa_overrideable_meta, allow_override=True)
  op.py_impl(meta_key)(_sdpa_overrideable_meta)

  # PyTorch < 2.15 lacks a Meta registration for the backward op, causing
  # FakeTensorMode / symbolic-shape tracing with requires_grad=True to raise
  # UnsupportedOperatorException on 3D/4D TPU SDPA.
  bwd_op = (
      torch.ops.aten._scaled_dot_product_fused_attention_overrideable_backward.default
  )
  if meta_key not in bwd_op.py_kernels:

    def _sdpa_overrideable_backward_meta(
        grad_out: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_bias: torch.Tensor | None,
        grad_input_mask: list[bool],
        out: torch.Tensor,
        logsumexp: torch.Tensor,
        cum_seq_q: torch.Tensor | None,
        cum_seq_k: torch.Tensor | None,
        max_q: int,
        max_k: int,
        dropout_p: float,
        is_causal: bool,
        philox_seed: torch.Tensor,
        philox_offset: torch.Tensor,
        *,
        scale: float | None = None,
    ):
      del grad_out, grad_input_mask, out, logsumexp
      del cum_seq_q, cum_seq_k, max_q, max_k
      del dropout_p, is_causal, philox_seed, philox_offset, scale
      return (
          torch.empty_like(query),
          torch.empty_like(key),
          torch.empty_like(value),
          torch.empty_like(attn_bias) if attn_bias is not None else None,
      )

    meta_lib.impl(bwd_op, _sdpa_overrideable_backward_meta, allow_override=True)
    bwd_op.py_impl(meta_key)(_sdpa_overrideable_backward_meta)
  # pylint: enable=protected-access


# Upstream PyTorch's `_fused_dropout` decomposition does not accept a
# `generator` argument, rejects `complex64`, and on older PyTorch versions
# returns a non-`uint8` mask. Override Meta on TPU to match `AtenFusedDropout`.
def _patch_fused_dropout_meta() -> None:
  """Patches `aten._fused_dropout` default and out Meta kernels."""
  # pylint: disable=protected-access
  default_op = torch.ops.aten._fused_dropout.default
  meta_key = torch._C.DispatchKey.Meta
  upstream_decomp = _decomp.decomposition_table.get(default_op)
  upstream_meta = default_op.py_kernels.get(meta_key)
  unsupported_float_or_complex = frozenset(
      d
      for name in (
          "float8_e4m3fn",
          "float8_e4m3fnuz",
          "float8_e5m2",
          "float8_e5m2fnuz",
          "float8_e8m0fnu",
          "float4_e2m1fn_x2",
          "complex32",
      )
      if (d := getattr(torch, name, None)) is not None
  )

  @decompositions.out_wrapper("out0", "out1")
  def _fused_dropout_meta(
      self: torch.Tensor,
      p: float,
      generator: torch.Generator | None = None,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    if _meta_registrations.device_hint(self) == "tpu":
      torch._check(
          p >= 0.0,
          lambda: (
              f"fused_dropout(): expected p to be in the range [0, 1], got {p}"
          ),
      )
      torch._check(
          p <= 1.0,
          lambda: (
              f"fused_dropout(): expected p to be in the range [0, 1], got {p}"
          ),
      )
      dtype_str = str(self.dtype).removeprefix("torch.")
      torch._check(
          (self.is_floating_point() or self.is_complex())
          and self.dtype not in unsupported_float_or_complex,
          lambda: (
              "fused_dropout(): expected input to be floating point or"
              f" complex, got {dtype_str}"
          ),
      )
      return (
          torch.empty_like(self, memory_format=torch.contiguous_format),
          torch.empty_like(
              self, dtype=torch.uint8, memory_format=torch.contiguous_format
          ),
      )
    if upstream_meta is not None:
      return upstream_meta(self, p, generator=generator)
    if upstream_decomp is not None:
      return upstream_decomp(self, p, generator=generator)
    raise NotImplementedError(
        f"No upstream implementation for _fused_dropout on device {self.device}"
    )

  wrapped_fn = _decomp._convert_out_params(_fused_dropout_meta)
  for overload in ("default", "out"):
    register_meta_override("_fused_dropout", wrapped_fn, overload=overload)
  # pylint: enable=protected-access


@decompositions.out_wrapper("P", "L", "U")
def _lu_unpack_meta(
    lu_data: torch.Tensor,
    lu_pivots: torch.Tensor,
    unpack_data: bool = True,
    unpack_pivots: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Meta kernel for `aten.lu_unpack` that also validates `LU_pivots` shape.

  Applied across all devices (not just TPU) because the `LU_pivots` shape check
  matches upstream C++ `TORCH_META_FUNC(lu_unpack)` semantics and `FakeTensor`
  dimension-coupling discovery runs on CPU tensors.
  """
  # pylint: disable=protected-access
  torch._check(
      lu_data.ndim >= 2,
      lambda: (
          "torch.lu_unpack: Expected tensor with 2 or more dimensions. Got"
          f" size: {lu_data.shape} instead"
      ),
  )
  if unpack_pivots:
    torch._check(
        lu_pivots.dtype == torch.int32,
        lambda: (
            "torch.lu_unpack: LU_pivots is expected to be a contiguous"
            " tensor of torch.int32 dtype.\nNote: this function is intended"
            " to be used with the output produced by torch.linalg.lu_factor"
        ),
    )
  sizes = list(lu_data.shape)
  m = sizes[-2]
  n = sizes[-1]
  k = torch.sym_min(m, n)
  if unpack_pivots:
    expected_pivots_shape = (*sizes[:-2], k)
    msg = lambda: (
        f"Expected LU_pivots to have shape {list(expected_pivots_shape)} but"
        f" got {list(lu_pivots.shape)} instead."
    )
    torch._check_value(lu_pivots.ndim == len(expected_pivots_shape), msg)
    for actual_dim, expected_dim in zip(lu_pivots.shape, expected_pivots_shape):
      torch._check_value(actual_dim == expected_dim, msg)
    # Prefer a static `lu_pivots.shape[-1]` over symbolic `Min(m, n)` so `L`/`U`
    # keep static dims when only one matrix dimension is dynamic.
    if isinstance(lu_pivots.shape[-1], int):
      k = lu_pivots.shape[-1]
  sizes[-1] = m
  if unpack_pivots:
    p_out = lu_data.new_empty(sizes)
  else:
    p_out = lu_data.new_empty([0])
  if unpack_data:
    sizes[-1] = k
    l_out = lu_data.new_empty(sizes)
    sizes[-2] = k
    sizes[-1] = n
    u_out = lu_data.new_empty(sizes)
  else:
    l_out = lu_data.new_empty([0])
    u_out = lu_data.new_empty([0])
  # pylint: enable=protected-access
  return p_out, l_out, u_out


# TODO: b/592644524 - Remove once minimum supported PyTorch includes the
# upstream `lu_unpack_meta` shape check for `LU_pivots`.
def _patch_lu_unpack_meta() -> None:
  """Patches `aten.lu_unpack` default and out Meta kernels."""
  # pylint: disable=protected-access
  wrapped_fn = _decomp._convert_out_params(_lu_unpack_meta)
  for overload in ("default", "out"):
    register_meta_override("lu_unpack", wrapped_fn, overload=overload)
  # pylint: enable=protected-access


@decompositions.out_wrapper("Q", "R")
def _linalg_qr_meta(
    A: torch.Tensor,  # pylint: disable=invalid-name
    mode: str = "reduced",
) -> tuple[torch.Tensor, torch.Tensor]:
  """Meta kernel for `aten.linalg_qr` preserving symbolic `sym_min(m, n)`."""
  # pylint: disable=protected-access
  _meta_registrations.checkIsMatrix(A, "linalg.qr")
  _meta_registrations.checkFloatingOrComplex(A, "linalg.qr")
  compute_q, reduced_mode = _meta_registrations._parse_qr_mode(mode)
  # pylint: enable=protected-access

  m = A.shape[-2]
  n = A.shape[-1]
  # PyTorch 2.11 uses Python built-in `min(m, n)`, which adds an ordering guard
  # (m < n or n <= m) and triggers ConstraintViolationError when both matrix dims
  # are marked dynamic with overlapping bounds.
  k = torch.sym_min(m, n)

  if compute_q:
    q_shape = list(A.shape)
    q_shape[-1] = k if reduced_mode else m
    q = A.new_empty(q_shape)
    q.as_strided_(
        q_shape,
        _meta_registrations.make_contiguous_strides_for(
            q_shape, row_major=False
        ),
    )
  else:
    q = A.new_empty([0])

  r_shape = list(A.shape)
  r_shape[-2] = k if reduced_mode or not compute_q else m
  r = A.new_empty(r_shape)
  r.as_strided_(
      r_shape,
      _meta_registrations.make_contiguous_strides_for(r_shape, row_major=False),
  )
  return q, r


# TODO: b/576283069 - Remove once minimum supported PyTorch uses `torch.sym_min`
# in `linalg_qr_meta` (PyTorch 2.12+).
def _patch_linalg_qr_meta() -> None:
  """Patches `aten.linalg_qr` default and out Meta kernels on PyTorch < 2.12."""
  upstream = getattr(_meta_registrations, "linalg_qr_meta", None)
  if upstream is None:
    return
  code = getattr(inspect.unwrap(upstream), "__code__", None)
  if code is None or "sym_min" in code.co_names or "min" not in code.co_names:
    return
  # pylint: disable=protected-access
  wrapped_fn = _decomp._convert_out_params(_linalg_qr_meta)
  for overload in ("default", "out"):
    register_meta_override("linalg_qr", wrapped_fn, overload=overload)
  # pylint: enable=protected-access


@decompositions.out_wrapper()
def _tpu_fft_c2c_meta(
    self: torch.Tensor,
    dim: Sequence[int | torch.SymInt],
    normalization: int,
    forward: bool,
) -> torch.Tensor:
  """TPU Meta kernel for `_fft_c2c` avoiding stride sorting."""
  del dim, normalization, forward
  torch._check(self.dtype.is_complex)  # pylint: disable=protected-access
  return self.new_empty(self.size())


@decompositions.out_wrapper()
def _tpu_fft_r2c_meta(
    self: torch.Tensor,
    dim: Sequence[int],
    normalization: int,
    onesided: bool,
) -> torch.Tensor:
  """TPU Meta kernel for `_fft_r2c` computing symbolic output shape."""
  del normalization
  # pylint: disable=protected-access
  torch._check(self.dtype.is_floating_point)
  torch._check(
      len(dim) > 0,
      lambda: "expected at least 1 transform dimension, got 0",
  )
  # pylint: enable=protected-access
  out_sizes = list(self.size())
  if onesided:
    out_sizes[dim[-1]] = out_sizes[dim[-1]] // 2 + 1
  output_dtype = torch.float32 if self.dtype == torch.bfloat16 else self.dtype
  return self.new_empty(
      out_sizes,
      dtype=_meta_registrations.utils.corresponding_complex_dtype(output_dtype),
  )


@decompositions.out_wrapper()
def _tpu_fft_c2r_meta(
    self: torch.Tensor,
    dim: Sequence[int],
    normalization: int,
    lastdim: int | torch.SymInt,
) -> torch.Tensor:
  """TPU Meta kernel for `_fft_c2r` setting symbolic `lastdim` size."""
  del normalization
  # pylint: disable=protected-access
  torch._check(self.dtype.is_complex)
  torch._check(
      len(dim) > 0,
      lambda: "expected at least 1 transform dimension, got 0",
  )
  # pylint: enable=protected-access
  out_sizes = list(self.size())
  out_sizes[dim[-1]] = lastdim
  return self.new_empty(
      out_sizes, dtype=_meta_registrations.toRealValueType(self.dtype)
  )


def _patch_fft_meta(meta_lib: torch.library.Library) -> None:
  """Overrides FFT Meta kernels to preserve symbolic shapes on TPU.

  Upstream FFT Meta kernels already early-return `new_empty` for some native
  devices (e.g., MPS and CPU without MKL) just as `_tpu_fft_*_meta` does.
  Otherwise, devices including TPU fall through to `_exec_fft`, which calls
  `permute()`; because `aten.permute` has no `SymInt` kernel, it specializes
  all `SymInt`s of the input tensor.

  This function replaces both `.default` and `.out` Meta dispatch entries for
  `aten._fft_c2c`, `aten._fft_r2c`, and `aten._fft_c2r`. Each wrapper routes
  tensors hinting at `"tpu"` to its module-level `_tpu_fft_*_meta` kernel and
  delegates all other devices to the saved upstream Meta kernel.
  """
  # pylint: disable=protected-access
  meta_key = torch._C.DispatchKey.Meta

  def _install_fft_override(
      op: torch._ops.OpOverload,
      tpu_impl: Callable[..., torch.Tensor],
  ) -> None:
    upstream_impl = op.py_kernels.pop(meta_key, None)
    assert upstream_impl is not None, f"Missing upstream Meta kernel for {op}"

    def _meta_wrapper(
        self: torch.Tensor, *args: Any, **kwargs: Any
    ) -> torch.Tensor:
      if _meta_registrations.device_hint(self) == "tpu":
        return tpu_impl(self, *args, **kwargs)
      return upstream_impl(self, *args, **kwargs)

    _decomp.meta_table[op] = _meta_wrapper
    meta_lib.impl(op, _meta_wrapper, allow_override=True)
    op.py_impl(meta_key)(_meta_wrapper)

  for op_packet, tpu_impl in (
      (torch.ops.aten._fft_c2c, _tpu_fft_c2c_meta),
      (torch.ops.aten._fft_r2c, _tpu_fft_r2c_meta),
      (torch.ops.aten._fft_c2r, _tpu_fft_c2r_meta),
  ):
    for op in (op_packet.default, op_packet.out):
      _install_fft_override(op, tpu_impl)
  # pylint: enable=protected-access


def _tpu_quantize_meta(
    input_tensor: torch.Tensor,
    dim: list[int],
    scaling_type: int,
    qdata_dtype: torch.dtype,
    scaling_algorithm: int,
    swizzle_type: int,
    scaling_type_use_square_block_size: bool = False,
    *,
    qval: Any,
    dual: bool,
) -> list[torch.Tensor]:
  """Meta implementation for TPU `_quantize_tensor` / `_quantize_tensor_dual`."""
  # pylint: disable=protected-access
  is_swizzled = (
      swizzle_type == torch.nn.functional.SwizzleType.SWIZZLE_32_4_4.value
  )
  op_label = "quantize_tensor_dual" if dual else "quantize_tensor"
  torch._check_value(
      input_tensor.dtype in (torch.float16, torch.bfloat16, torch.float32),
      lambda: f"{op_label} supports only fp16, bf16, and fp32 input",
  )
  quant_format = qval._get_quant_format(
      qdata_dtype, scaling_algorithm, scaling_type
  )
  validate_fn = (
      qval._quantize_tensor_dual_validate_inputs
      if dual
      else qval._quantize_tensor_validate_inputs
  )
  d0, d1 = validate_fn(
      quant_format,
      input_tensor,
      dim,
      swizzle_type,
      scaling_type_use_square_block_size,
  )
  if not dual:
    torch._check_value(
        not scaling_type_use_square_block_size or is_swizzled,
        lambda: "compact scales do not support square scaling",
    )

  m_dim = input_tensor.shape[d0]
  k_dim = input_tensor.shape[d1]
  torch._check_value(
      k_dim % 32 == 0,
      lambda: f"expected quantized dim size divisible by 32, got {k_dim}",
  )
  if scaling_type_use_square_block_size or dual:
    torch._check_value(
        m_dim % 32 == 0,
        lambda: f"expected matrix dim size divisible by 32, got {m_dim}",
    )
  # pylint: enable=protected-access

  ndim = input_tensor.ndim
  raw_batch_axes = tuple(axis for axis in range(ndim) if axis not in (d0, d1))
  batch_axes = (
      raw_batch_axes
      if len(raw_batch_axes) <= 1
      else tuple(
          sorted(raw_batch_axes, key=lambda axis: -input_tensor.stride(axis))
      )
  )
  batch_shape = tuple(input_tensor.shape[axis] for axis in batch_axes)

  def _make_pair(
      row_ax: int, quant_ax: int
  ) -> tuple[torch.Tensor, torch.Tensor]:
    outer = input_tensor.shape[row_ax]
    inner = input_tensor.shape[quant_ax]
    perm = (*batch_axes, row_ax, quant_ax)
    inv_perm = tuple(perm.index(i) for i in range(ndim))
    if is_swizzled:
      # Pure-SymInt ceil_div avoids SymInt + SymBool Dynamo guards.
      s_outer, s_inner = (
          1,
          ((outer + 127) // 128) * ((inner // 32 + 3) // 4) * 512,
      )
    else:
      s_outer, s_inner = outer, inner // 32
    q = torch.empty(
        (*batch_shape, outer, inner),
        dtype=qdata_dtype,
        device=input_tensor.device,
    ).permute(inv_perm)
    s = torch.empty(
        (*batch_shape, s_outer, s_inner),
        dtype=torch.float8_e8m0fnu,
        device=input_tensor.device,
    ).permute(inv_perm)
    return q, s

  out = list(_make_pair(d0, d1))
  if dual:
    out.extend(_make_pair(d1, d0))
  return out


def _patch_quantize_tensor_meta() -> None:
  """Registers TPU Meta overrides for `_quantize_tensor` and `_quantize_tensor_dual`.

  Upstream `meta_quantize_tensor[_dual]` rejects non-CUDA devices and calls
  `infer_blockscaled_tma_outputs`, which evaluates `M // 128 + (M % 128 != 0)`
  (emitting a `SymInt + SymBool` guard even for `NO_SWIZZLE`) and `fast % 16`.
  This override delegates non-TPU devices unchanged and allocates exact-stride
  fake outputs for TPU using pure-`SymInt` arithmetic.
  """
  if not hasattr(torch.nn.functional, "quantize_tensor"):
    return
  # Fail loudly on PyTorch 2.16+ if upstream moves or renames this module.
  qval = importlib.import_module("torch.utils._quantize_tensor_validation")
  register_meta_override(
      "_quantize_tensor",
      functools.partial(_tpu_quantize_meta, qval=qval, dual=False),
      tpu_only=True,
  )
  register_meta_override(
      "_quantize_tensor_dual",
      functools.partial(_tpu_quantize_meta, qval=qval, dual=True),
      tpu_only=True,
  )


def _scaled_addmm_inplace_meta(
    self: torch.Tensor, *args: Any, **kwargs: Any
) -> torch.Tensor:
  """Meta kernel for `aten._scaled_addmm_.default`."""
  # pylint: disable=protected-access
  _meta_registrations.meta_scaled_addmm(self, *args, **kwargs)
  # pylint: enable=protected-access
  return self


def _patch_scaled_addmm_meta() -> None:
  """Registers Meta kernels for `_scaled_addmm_` and `_scaled_addmm.out`.

  Upstream PyTorch registers Python `meta_scaled_addmm` only on
  `aten._scaled_addmm.default`, leaving `_scaled_addmm_` and `_scaled_addmm.out`
  on C++ `TORCH_META_FUNC(_scaled_addmm)`, whose `unswizzled` check hardcodes
  `is_xpu() || is_mps()` and rejects TPU-native `NO_SWIZZLE` blockwise scales
  during `torch.compile` and `FakeTensorMode` tracing.

  TODO(adivinpatel): Remove once upstream PyTorch registers Python meta kernels
  for `aten._scaled_addmm_.default` and `aten._scaled_addmm.out` (or relaxes the
  C++ `TORCH_META_FUNC(_scaled_addmm)` unswizzled check for `PrivateUse1`).
  """
  # pylint: disable=protected-access
  if not hasattr(_meta_registrations, "meta_scaled_addmm"):
    return
  out_meta = decompositions.out_wrapper(exact_dtype=True)(
      _meta_registrations.meta_scaled_addmm
  )
  for op_name, overload, fn in (
      ("_scaled_addmm_", "default", _scaled_addmm_inplace_meta),
      ("_scaled_addmm", "out", out_meta),
  ):
    op = getattr(getattr(torch.ops.aten, op_name, None), overload, None)
    if op is not None and op in _decomp.meta_table:
      continue
    register_meta_override(op_name, fn, overload=overload)
  # pylint: enable=protected-access


def _validate_tpu_tensor_devices(
    op_name: str,
    named_tensors: Sequence[tuple[str, torch.Tensor | None]],
) -> None:
  """Validates that all defined tensor arguments are on TPU."""
  # pylint: disable=protected-access
  for name, tensor in named_tensors:
    if tensor is not None:
      dev = _effective_device(tensor)
      torch._check(
          dev.type == "tpu",
          lambda name=name, dev=dev: (
              f"{op_name}(): expected {name} to be on tpu, got {dev}"
          ),
      )
  # pylint: enable=protected-access


# Upstream PyTorch's `torch._refs.native_group_norm` Meta kernel casts `mean`
# and `rstd` to `input.dtype`, crashes on `N == 0` integral inputs and 1D
# inputs, and returns non-contiguous `channels_last` strides, whereas
# `AtenNativeGroupNorm` returns contiguous outputs with `mean`/`rstd` in the
# resolved stat dtype. Override Meta on TPU to match `AtenNativeGroupNorm`.
def _native_group_norm_tpu_meta(
    input: torch.Tensor,  # pylint: disable=redefined-builtin
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    N: int,
    C: int,
    HxW: int,
    group: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """TPU Meta implementation matching `AtenNativeGroupNorm`."""
  # pylint: disable=protected-access
  _validate_tpu_tensor_devices(
      "native_group_norm",
      (("input", input), ("weight", weight), ("bias", bias)),
  )
  for tensor in (input, weight, bias):
    if tensor is not None:
      dtype_str = _format_dtype(tensor.dtype)
      torch._check(
          tensor.dtype not in _LOW_PRECISION_FLOATS,
          lambda dtype_str=dtype_str: (
              f"native_group_norm(): not implemented for {dtype_str}"
          ),
      )
  torch._check(
      N >= 0,
      lambda: f"native_group_norm(): expected batch size to be >= 0, got {N}",
  )
  if not input.is_floating_point():
    input_dtype_str = _format_dtype(input.dtype)
    torch._check(
        N == 0,
        lambda: (
            "native_group_norm(): expected input dtype to be floating point,"
            f" got {input_dtype_str}"
        ),
    )
  torch._check(
      C > 0,
      lambda: (
          "native_group_norm(): expected number of channels to be greater than"
          f" 0, got {C}"
      ),
  )
  torch._check(
      HxW > 0,
      lambda: (
          f"native_group_norm(): expected HxW to be greater than 0, got {HxW}"
      ),
  )
  torch._check(
      group > 0,
      lambda: (
          "native_group_norm(): expected num groups to be greater than 0,"
          f" got {group}"
      ),
  )
  torch._check(
      C % group == 0,
      lambda: (
          "native_group_norm(): expected number of channels to be divisible by"
          f" num_groups ({group}), got {C}"
      ),
  )
  torch._check(
      input.numel() == N * C * HxW,
      lambda: (
          f"native_group_norm(): expected input to have {N * C * HxW} elements,"
          f" got {input.numel()}"
      ),
  )
  if weight is not None:
    torch._check(
        weight.ndim == 1 and weight.numel() == C,
        lambda: (
            "native_group_norm(): expected weight to be a 1D tensor of size"
            f" {C}, got {list(weight.shape)}"
        ),
    )
  if bias is not None:
    torch._check(
        bias.ndim == 1 and bias.numel() == C,
        lambda: (
            f"native_group_norm(): expected bias to be a 1D tensor of size {C},"
            f" got {list(bias.shape)}"
        ),
    )
  has_mixed = (weight is not None and weight.dtype != input.dtype) or (
      bias is not None and bias.dtype != input.dtype
  )
  if has_mixed:
    input_dtype_str = _format_dtype(input.dtype)
    torch._check(
        input.dtype in (torch.float16, torch.bfloat16),
        lambda: (
            "native_group_norm(): expected float16 or bfloat16 input for"
            f" mixed-dtype group_norm, got {input_dtype_str}"
        ),
    )
    if weight is not None:
      weight_dtype_str = _format_dtype(weight.dtype)
      torch._check(
          weight.dtype == torch.float32,
          lambda: (
              "native_group_norm(): expected weight dtype to be float32 for"
              f" mixed-dtype group_norm, got {weight_dtype_str}"
          ),
      )
    if bias is not None:
      bias_dtype_str = _format_dtype(bias.dtype)
      torch._check(
          bias.dtype == torch.float32,
          lambda: (
              "native_group_norm(): expected bias dtype to be float32 for"
              f" mixed-dtype group_norm, got {bias_dtype_str}"
          ),
      )
  stat_dtype = input.dtype
  if weight is not None and weight.dtype != input.dtype:
    stat_dtype = weight.dtype
  elif bias is not None and bias.dtype != input.dtype:
    stat_dtype = bias.dtype
  # pylint: enable=protected-access
  return (
      torch.empty_like(input, memory_format=torch.contiguous_format),
      input.new_empty((N, group), dtype=stat_dtype),
      input.new_empty((N, group), dtype=stat_dtype),
  )


def _patch_native_group_norm_meta() -> None:
  """Patches `aten.native_group_norm` default and out Meta kernels."""
  # pylint: disable=protected-access
  default_op = torch.ops.aten.native_group_norm.default
  out_op = torch.ops.aten.native_group_norm.out
  meta_key = torch._C.DispatchKey.Meta
  upstream_decomp = _decomp.decomposition_table.get(default_op)
  upstream_meta = default_op.py_kernels.get(meta_key)
  upstream_out_decomp = _decomp.decomposition_table.get(out_op)
  upstream_out_meta = out_op.py_kernels.get(meta_key)

  def _native_group_norm_meta(
      input: torch.Tensor,  # pylint: disable=redefined-builtin
      weight: torch.Tensor | None,
      bias: torch.Tensor | None,
      N: int,
      C: int,
      HxW: int,
      group: int,
      eps: float,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if any(
        _meta_registrations.device_hint(t) == "tpu"
        for t in (input, weight, bias)
        if t is not None
    ):
      return _native_group_norm_tpu_meta(input, weight, bias, N, C, HxW, group)
    if upstream_meta is not None:
      return upstream_meta(input, weight, bias, N, C, HxW, group, eps)
    if upstream_decomp is not None:
      return upstream_decomp(input, weight, bias, N, C, HxW, group, eps)
    raise NotImplementedError(  # RAW_RAISE_OK=PyTorch Meta dispatcher protocol
        "No upstream implementation for native_group_norm on device"
        f" {input.device}"
    )  # ERROR_COV_INFEASIBLE=Only reachable if upstream Meta and decomposition entries are absent.

  def _native_group_norm_out_meta(
      input: torch.Tensor,  # pylint: disable=redefined-builtin
      weight: torch.Tensor | None,
      bias: torch.Tensor | None,
      N: int,
      C: int,
      HxW: int,
      group: int,
      eps: float,
      *,
      out0: torch.Tensor,
      out1: torch.Tensor,
      out2: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if any(
        _meta_registrations.device_hint(t) == "tpu"
        for t in (input, weight, bias, out0, out1, out2)
        if t is not None
    ):
      out0_device = _effective_device(out0)
      out1_device = _effective_device(out1)
      out2_device = _effective_device(out2)
      torch._check(
          out0_device.type == "tpu"
          and out1_device.type == "tpu"
          and out2_device.type == "tpu",
          lambda: (
              "native_group_norm(): expected all output tensors to be on tpu,"
              f" got {out0_device}, {out1_device}, and {out2_device}"
          ),
      )
      y, mean, rstd = _native_group_norm_tpu_meta(
          input, weight, bias, N, C, HxW, group
      )
      out_pairs = ((out0, y), (out1, mean), (out2, rstd))
      for out_tensor, expected in out_pairs:
        exp_str = _format_dtype(expected.dtype)
        got_str = _format_dtype(out_tensor.dtype)
        torch._check(
            out_tensor.dtype == expected.dtype,
            lambda exp_str=exp_str, got_str=got_str: (
                "native_group_norm(): expected the output dtype to be"
                f" {exp_str}, got {got_str}"
            ),
        )
      for out_tensor, expected in out_pairs:
        out_tensor.resize_(expected.shape)
      return (out0, out1, out2)
    if upstream_out_meta is not None:
      return upstream_out_meta(
          input,
          weight,
          bias,
          N,
          C,
          HxW,
          group,
          eps,
          out0=out0,
          out1=out1,
          out2=out2,
      )
    if upstream_out_decomp is not None:
      return upstream_out_decomp(
          input,
          weight,
          bias,
          N,
          C,
          HxW,
          group,
          eps,
          out0=out0,
          out1=out1,
          out2=out2,
      )
    y, mean, rstd = _native_group_norm_meta(
        input, weight, bias, N, C, HxW, group, eps
    )
    for out_tensor, result in ((out0, y), (out1, mean), (out2, rstd)):
      out_tensor.resize_(result.shape)
      out_tensor.copy_(result)
    return (out0, out1, out2)

  register_meta_override("native_group_norm", _native_group_norm_meta)
  register_meta_override(
      "native_group_norm", _native_group_norm_out_meta, overload="out"
  )
  # pylint: enable=protected-access


# Upstream PyTorch's `native_group_norm_backward` decomposition is decorated
# with `@pw_cast_for_opmath`, which promotes all returned outputs (including
# `d_input`) to `float32` whenever `mean`/`rstd` or `weight` are `float32`,
# whereas `AtenNativeGroupNormBackward` returns `d_input` in `input.dtype` and
# `d_weight`/`d_bias` in `weight.dtype` if `weight` is provided else
# `mean.dtype`. Override Meta on TPU so `aot_autograd` FakeTensors match the
# compiled TPU backward output dtypes.
def _native_group_norm_backward_tpu_meta(
    grad_out: torch.Tensor,
    input: torch.Tensor,  # pylint: disable=redefined-builtin
    mean: torch.Tensor,
    rstd: torch.Tensor,
    weight: torch.Tensor | None,
    N: int,
    C: int,
    HxW: int,
    group: int,
    output_mask: Sequence[bool],
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
  """TPU Meta implementation matching `AtenNativeGroupNormBackward`."""
  # pylint: disable=protected-access
  _validate_tpu_tensor_devices(
      "native_group_norm_backward",
      (
          ("grad_out", grad_out),
          ("input", input),
          ("mean", mean),
          ("rstd", rstd),
          ("weight", weight),
      ),
  )
  for tensor in (grad_out, input, mean, rstd, weight):
    if tensor is not None:
      dtype_str = _format_dtype(tensor.dtype)
      torch._check(
          tensor.dtype not in _LOW_PRECISION_FLOATS,
          lambda dtype_str=dtype_str: (
              f"native_group_norm_backward(): not implemented for {dtype_str}"
          ),
      )
  grad_out_dtype_str = _format_dtype(grad_out.dtype)
  input_dtype_str = _format_dtype(input.dtype)
  torch._check(
      grad_out.dtype == input.dtype,
      lambda: (
          "native_group_norm_backward(): expected grad_out and input to have"
          f" the same dtype, got {grad_out_dtype_str} and {input_dtype_str}"
      ),
  )
  torch._check(
      N >= 0,
      lambda: (
          "native_group_norm_backward(): expected batch size to be >= 0,"
          f" got {N}"
      ),
  )
  if not input.is_floating_point():
    torch._check(
        N == 0,
        lambda: (
            "native_group_norm_backward(): expected input dtype to be floating"
            f" point, got {input_dtype_str}"
        ),
    )
  has_mixed = (
      mean.dtype != input.dtype
      or rstd.dtype != input.dtype
      or (weight is not None and weight.dtype != input.dtype)
  )
  if has_mixed:
    torch._check(
        input.dtype in (torch.float16, torch.bfloat16),
        lambda: (
            "native_group_norm_backward(): expected float16 or bfloat16 input"
            f" for mixed-dtype group_norm, got {input_dtype_str}"
        ),
    )
    mean_dtype_str = _format_dtype(mean.dtype)
    torch._check(
        mean.dtype == torch.float32,
        lambda: (
            "native_group_norm_backward(): expected mean dtype to be float32"
            f" for mixed-dtype group_norm, got {mean_dtype_str}"
        ),
    )
    rstd_dtype_str = _format_dtype(rstd.dtype)
    torch._check(
        rstd.dtype == torch.float32,
        lambda: (
            "native_group_norm_backward(): expected rstd dtype to be float32"
            f" for mixed-dtype group_norm, got {rstd_dtype_str}"
        ),
    )
    if weight is not None:
      weight_dtype_str = _format_dtype(weight.dtype)
      torch._check(
          weight.dtype == torch.float32,
          lambda: (
              "native_group_norm_backward(): expected weight dtype to be"
              f" float32 for mixed-dtype group_norm, got {weight_dtype_str}"
          ),
      )
  torch._check(
      C >= 0,
      lambda: (
          "native_group_norm_backward(): expected number of channels to be"
          f" >= 0, got {C}"
      ),
  )
  torch._check(
      HxW >= 0,
      lambda: (
          f"native_group_norm_backward(): expected HxW to be >= 0, got {HxW}"
      ),
  )
  torch._check(
      grad_out.numel() == N * C * HxW,
      lambda: (
          "native_group_norm_backward(): expected grad_out to have"
          f" {N * C * HxW} elements, got {grad_out.numel()}"
      ),
  )
  torch._check(
      input.numel() == N * C * HxW,
      lambda: (
          "native_group_norm_backward(): expected input to have"
          f" {N * C * HxW} elements, got {input.numel()}"
      ),
  )
  torch._check(
      grad_out.shape == input.shape,
      lambda: (
          "native_group_norm_backward(): expected grad_out and input to have"
          f" the same dimensions, got grad_out size {list(grad_out.shape)},"
          f" input size {list(input.shape)}"
      ),
  )
  torch._check(
      mean.shape == (N, group),
      lambda: (
          "native_group_norm_backward(): expected mean to have shape"
          f" [{N}, {group}], got {list(mean.shape)}"
      ),
  )
  torch._check(
      mean.shape == rstd.shape,
      lambda: (
          "native_group_norm_backward(): expected mean and rstd to have the"
          f" same shape, got mean size {list(mean.shape)} and rstd size"
          f" {list(rstd.shape)}"
      ),
  )
  torch._check(
      group > 0,
      lambda: (
          "native_group_norm_backward(): expected num groups to be greater than"
          f" 0, got {group}"
      ),
  )
  torch._check(
      C % group == 0,
      lambda: (
          "native_group_norm_backward(): expected number of channels to be"
          f" divisible by num_groups ({group}), got {C}"
      ),
  )
  if weight is not None:
    torch._check(
        weight.numel() == C,
        lambda: (
            f"native_group_norm_backward(): expected weight to have {C}"
            f" elements, got {weight.numel()}"
        ),
    )
  # pylint: enable=protected-access
  dparam_dtype = weight.dtype if weight is not None else mean.dtype
  d_input = (
      torch.empty_like(input, memory_format=torch.contiguous_format)
      if output_mask[0]
      else None
  )
  d_weight = (
      input.new_empty((C,), dtype=dparam_dtype) if output_mask[1] else None
  )
  d_bias = input.new_empty((C,), dtype=dparam_dtype) if output_mask[2] else None
  return (d_input, d_weight, d_bias)


def _patch_native_group_norm_backward_meta() -> None:
  """Patches `aten.native_group_norm_backward` default Meta kernel."""
  # pylint: disable=protected-access
  default_op = torch.ops.aten.native_group_norm_backward.default
  meta_key = torch._C.DispatchKey.Meta
  upstream_decomp = _decomp.decomposition_table.get(default_op)
  upstream_meta = default_op.py_kernels.get(meta_key)

  def _native_group_norm_backward_meta(
      grad_out: torch.Tensor,
      input: torch.Tensor,  # pylint: disable=redefined-builtin
      mean: torch.Tensor,
      rstd: torch.Tensor,
      weight: torch.Tensor | None,
      N: int,
      C: int,
      HxW: int,
      group: int,
      output_mask: Sequence[bool],
  ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    if any(
        _meta_registrations.device_hint(t) == "tpu"
        for t in (grad_out, input, mean, rstd, weight)
        if t is not None
    ):
      return _native_group_norm_backward_tpu_meta(
          grad_out, input, mean, rstd, weight, N, C, HxW, group, output_mask
      )
    if upstream_meta is not None:
      return upstream_meta(
          grad_out, input, mean, rstd, weight, N, C, HxW, group, output_mask
      )
    if upstream_decomp is not None:
      return upstream_decomp(
          grad_out, input, mean, rstd, weight, N, C, HxW, group, output_mask
      )
    raise NotImplementedError(  # RAW_RAISE_OK=PyTorch Meta dispatcher protocol
        "No upstream implementation for native_group_norm_backward on device"
        f" {input.device}"
    )  # ERROR_COV_INFEASIBLE=Only reachable if upstream Meta and decomposition entries are absent.

  register_meta_override(
      "native_group_norm_backward", _native_group_norm_backward_meta
  )
  # pylint: enable=protected-access


def register() -> None:
  """Registers TPU Meta kernel overrides."""
  global _registered
  if _registered:
    return
  _registered = True
  meta_lib = _get_meta_lib("aten")
  _patch_sdpa_meta(meta_lib)
  _patch_addmm_dtype_meta(meta_lib)
  _patch_bmm_dtype_meta()
  _patch_fused_dropout_meta()
  _patch_lu_unpack_meta()
  _patch_linalg_qr_meta()
  _patch_fft_meta(meta_lib)
  _patch_quantize_tensor_meta()
  _patch_scaled_addmm_meta()
  _patch_native_group_norm_meta()
  _patch_native_group_norm_backward_meta()
