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
import inspect
from typing import Any

import torch
from torch import _decomp
from torch import _meta_registrations
from torch._decomp import decompositions
from torch._subclasses import fake_tensor

_meta_lib: torch.library.Library | None = None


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
def _patch_bmm_dtype_meta(meta_lib: torch.library.Library) -> None:
  """Patches `aten.bmm.dtype` and `aten.bmm.dtype_out` Meta kernels."""
  # pylint: disable=protected-access
  meta_key = torch._C.DispatchKey.Meta
  for op in (torch.ops.aten.bmm.dtype, torch.ops.aten.bmm.dtype_out):
    existing = op.py_kernels.get(meta_key)
    if (
        existing is not None and "out" in inspect.signature(existing).parameters
    ) or (
        existing is None
        and torch._C._dispatch_has_kernel_for_dispatch_key(op.name(), meta_key)
    ):
      continue
    if op not in _decomp.meta_table and hasattr(
        torch._C, "_fake_dispatch_register_meta"
    ):
      torch._C._fake_dispatch_register_meta(
          op._schema.name, op._schema.overload_name
      )
    _decomp.meta_table[op] = _bmm_dtype_meta
    op.py_kernels.pop(meta_key, None)
    meta_lib.impl(op, _bmm_dtype_meta, allow_override=True)
    op.py_impl(meta_key)(_bmm_dtype_meta)
  # pylint: enable=protected-access


# TODO: Remove once PyTorch includes https://github.com/pytorch/pytorch/pull/194271
# and https://github.com/pytorch/pytorch/pull/198303 (PyTorch 2.15+).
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
  # pylint: enable=protected-access


# Upstream PyTorch's `_fused_dropout` decomposition does not accept a
# `generator` argument, rejects `complex64`, and on older PyTorch versions
# returns a non-`uint8` mask. Override Meta on TPU to match `AtenFusedDropout`.
def _patch_fused_dropout_meta(meta_lib: torch.library.Library) -> None:
  """Patches `aten._fused_dropout` default and out Meta kernels."""
  # pylint: disable=protected-access
  default_op = torch.ops.aten._fused_dropout.default
  out_op = torch.ops.aten._fused_dropout.out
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
  for op in (default_op, out_op):
    _decomp.meta_table[op] = wrapped_fn
    if hasattr(torch._C, "_fake_dispatch_register_meta"):
      schema = op._schema
      torch._C._fake_dispatch_register_meta(schema.name, schema.overload_name)
    op.py_kernels.pop(meta_key, None)
    meta_lib.impl(op, wrapped_fn, allow_override=True)
    op.py_impl(meta_key)(wrapped_fn)
  # pylint: enable=protected-access


@decompositions.out_wrapper()
def _tpu_fft_c2c_meta(
    self: torch.Tensor,
    dim: Sequence[int | torch.SymInt],
    normalization: int,
    forward: bool,
) -> torch.Tensor:
  """TPU Meta kernel for `_fft_c2c` avoiding stride sorting."""
  del normalization, forward
  torch._check(self.dtype.is_complex)  # pylint: disable=protected-access
  if not dim:
    return self.clone()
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
  torch._check(self.dtype.is_floating_point)  # pylint: disable=protected-access
  out_sizes = list(self.size())
  if onesided and dim:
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
  torch._check(self.dtype.is_complex)  # pylint: disable=protected-access
  out_sizes = list(self.size())
  if dim:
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
    upstream_impl = op.py_kernels.get(meta_key) or _decomp.meta_table.get(op)
    assert upstream_impl is not None, f"Missing upstream Meta kernel for {op}"

    def _meta_wrapper(
        self: torch.Tensor, *args: Any, **kwargs: Any
    ) -> torch.Tensor:
      if _meta_registrations.device_hint(self) == "tpu":
        return tpu_impl(self, *args, **kwargs)
      return upstream_impl(self, *args, **kwargs)

    op.py_kernels.pop(meta_key, None)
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


def register() -> None:
  """Registers TPU Meta kernel overrides."""
  global _meta_lib
  if _meta_lib is not None:
    return
  _meta_lib = torch.library.Library("aten", "IMPL", "Meta")
  _patch_sdpa_meta(_meta_lib)
  _patch_addmm_dtype_meta(_meta_lib)
  _patch_bmm_dtype_meta(_meta_lib)
  _patch_fused_dropout_meta(_meta_lib)
  _patch_fft_meta(_meta_lib)
