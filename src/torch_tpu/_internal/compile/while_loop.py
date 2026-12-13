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

"""TPU implementation for torch.ops.higher_order.while_loop."""

from collections.abc import Callable, Sequence
from typing import Any

import torch
import torch.export
from torch.utils import _python_dispatch
import torch.utils._pytree as pytree
from torch_tpu._internal import errors as tt_errors
from torch_tpu._internal import execution_mode
from torch_tpu._internal.compile import tpu_torch_compile
from torch_tpu._internal.device import _device_ops_backend
from torch_tpu._internal.export import export
from torch_tpu._internal.sync import sync

_API_NAME = "torch.while_loop"


def _has_dense_non_overlapping_strides(
    sizes: Sequence[int], strides: Sequence[int]
) -> bool:
  """Returns whether `strides` permute a contiguous layout for `sizes`.

  Such layouts (e.g. transposes or `channels_last`) span exactly `numel`
  elements, unlike overlapping, broadcast, or gapped strides.
  """
  active = sorted(
      (stride, size)
      for size, stride in zip(sizes, strides, strict=True)
      if size > 1
  )
  span = 1
  for stride, size in active:
    if stride != span:
      return False
    span += (size - 1) * stride
  return True


def _validate_inputs(
    carried_inputs: Sequence[Any],
    additional_inputs: Sequence[Any],
    mutated_arg_indices: str,
) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.device, int]:
  """Validates `while_loop` inputs and returns tensors, device, and index."""
  if mutated_arg_indices:
    raise tt_errors.tt_error(
        NotImplementedError,
        "in-place mutation of captured tensors or buffers inside"
        " cond_fn/body_fn is not supported on TPU",
        api_name=_API_NAME,
    )

  carried_list = list(pytree.tree_leaves(carried_inputs))
  additional_list = list(pytree.tree_leaves(additional_inputs))
  if not carried_list:
    raise tt_errors.tt_error(
        ValueError,
        "expected at least 1 carry tensor, got 0",
        api_name=_API_NAME,
    )

  carried_tensors: list[torch.Tensor] = []
  additional_tensors: list[torch.Tensor] = []
  first_device: torch.device | None = None
  for group_name, items, out_tensors in (
      ("carried_inputs", carried_list, carried_tensors),
      ("additional_inputs", additional_list, additional_tensors),
  ):
    for i, item in enumerate(items):
      if not isinstance(item, torch.Tensor):
        raise tt_errors.tt_error(
            NotImplementedError,
            f"expected {group_name} leaf {i} to be a tensor, got "
            f"{tt_errors.to_string(type(item))}",
            api_name=_API_NAME,
        )
      if item.device.type != "tpu":
        raise tt_errors.tt_error(
            ValueError,
            f"expected {group_name} leaf {i} to be on tpu, got {item.device}",
            api_name=_API_NAME,
        )
      if first_device is None:
        first_device = item.device
      elif item.device != first_device:
        raise tt_errors.tt_error(
            # ERROR_COV_INFEASIBLE=single-process tests expose one TPU device
            ValueError,
            "expected all inputs to be on the same device, got "
            f"{first_device} and {item.device}",
            api_name=_API_NAME,
        )
      if any(
          isinstance(dim, torch.SymInt) for dim in item.shape
      ) or tpu_torch_compile.has_dynamic_shape(item):
        raise tt_errors.tt_error(
            NotImplementedError,
            f"dynamic shapes are not supported for {group_name} leaf {i}",
            api_name=_API_NAME,
        )
      if tpu_torch_compile.is_pinned_host(item):
        raise tt_errors.tt_error(
            NotImplementedError,
            f"pinned host tensors are not supported for {group_name} leaf {i}",
            api_name=_API_NAME,
        )
      if item.dtype == torch.float4_e2m1fn_x2 and not item.is_contiguous():
        raise tt_errors.tt_error(
            NotImplementedError,
            f"non-contiguous {tt_errors.to_string(item.dtype)} tensors are not"
            f" supported for {group_name} leaf {i}",
            api_name=_API_NAME,
        )
      out_tensors.append(item)

  device = carried_tensors[0].device
  tt_errors.internal_check(
      device.index is not None,
      "Expected validated TPU while_loop inputs to have a concrete device"
      " index.",
  )
  return carried_tensors, additional_tensors, device, device.index


def _make_traced_placeholders(
    tensors: Sequence[torch.Tensor],
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
  """Creates base placeholders and stride-matched tracing inputs."""
  base_placeholders = [
      tpu_torch_compile.placeholder(list(t.shape), t.dtype, t.requires_grad)
      for t in tensors
  ]
  traced_inputs: list[torch.Tensor] = []
  for orig, placeholder in zip(tensors, base_placeholders, strict=True):
    if orig.is_contiguous() or not _has_dense_non_overlapping_strides(
        orig.shape, orig.stride()
    ):
      # Clone shares the placeholder's DeviceBufferRef (preserving
      # jax.buffer_donor) while isolating it from in-place ops inside the traced
      # subgraph. Broadcast, overlapping, and gapped views also fall back to
      # clone because `force_strides` (`ContiguousToView`) collapses stride-0
      # axes, overwrites overlapping windows, and allocates the full strided
      # span of gapped views.
      traced_inputs.append(placeholder.clone())
    else:
      traced_inputs.append(
          tpu_torch_compile.force_strides(placeholder, list(orig.stride()), 0)
      )
  return base_placeholders, traced_inputs


def _run_subgraph(
    fn: Callable[..., Any],
    args: Sequence[torch.Tensor],
) -> Any:
  """Executes a `while_loop` subgraph (`Callable` or `ExportedProgram`)."""
  if isinstance(fn, torch.export.ExportedProgram):
    sig = fn.graph_signature
    if (
        sig.parameters
        or sig.buffers
        or getattr(sig, "lifted_tensor_constants", ())
    ):
      raise tt_errors.tt_error(
          NotImplementedError,
          "stateful ExportedProgram subgraphs (with parameters or buffers) are"
          " not supported on TPU",
          api_name=_API_NAME,
      )
    fn = fn.module()
  if isinstance(fn, torch.fx.GraphModule):
    return export.EagerLikeFxInterpreter(fn).run(*args)
  return fn(*args)


def _build_subgraph_mlir(
    fn_label: str,
    result_tensors: Sequence[torch.Tensor],
    argument_tensors: Sequence[torch.Tensor],
) -> tpu_torch_compile.ContextedModule:
  """Builds MLIR for a `while_loop` subgraph, mapping capture errors."""
  try:
    return tpu_torch_compile.build_mlir(
        result_tensors=list(result_tensors),
        argument_tensors=list(argument_tensors),
        use_stablehlo_bounds=False,
    )
  except RuntimeError as exc:
    # Captured external tensors reach `build_mlir` either as unprovided
    # arguments of deferred results or as already-materialized results.
    message = str(exc)
    if (
        "identified an argument that was not provided" in message
        or "result tensor is already materializing" in message
    ):
      raise tt_errors.tt_error(
          RuntimeError,
          f"{fn_label} captured an external tensor; pass captured tensors via"
          " additional_inputs",
          api_name=_API_NAME,
      ) from exc
    raise


def _dedupe_result_tensors(
    raw_out: Any,
    expected_carries: Sequence[torch.Tensor],
    device: torch.device,
) -> list[torch.Tensor]:
  """Flattens, validates, and deduplicates `body_fn` outputs."""
  flat_out = pytree.tree_leaves(raw_out)
  if len(flat_out) != len(expected_carries):
    raise tt_errors.tt_error(
        RuntimeError,
        f"expected body_fn to return {len(expected_carries)} outputs, got "
        f"{len(flat_out)}",
        api_name=_API_NAME,
    )
  result_tensors: list[torch.Tensor] = []
  seen_ptrs: set[int] = set()
  for i, (out, carry) in enumerate(
      zip(flat_out, expected_carries, strict=True)
  ):
    if not isinstance(out, torch.Tensor):
      raise tt_errors.tt_error(
          RuntimeError,
          f"expected body_fn output {i} to be a tensor, got "
          f"{tt_errors.to_string(type(out))}",
          api_name=_API_NAME,
      )
    if out.device != device:
      raise tt_errors.tt_error(
          RuntimeError,
          f"expected body_fn output {i} to be on {device}, got {out.device}",
          api_name=_API_NAME,
      )
    if tpu_torch_compile.is_pinned_host(out):
      raise tt_errors.tt_error(
          NotImplementedError,
          f"pinned host tensors are not supported for body_fn output {i}",
          api_name=_API_NAME,
      )
    if out.dtype == torch.float4_e2m1fn_x2 and not out.is_contiguous():
      raise tt_errors.tt_error(
          NotImplementedError,
          f"non-contiguous {tt_errors.to_string(out.dtype)} tensors are not"
          f" supported for body_fn output {i}",
          api_name=_API_NAME,
      )
    if out.shape != carry.shape or out.dtype != carry.dtype:
      raise tt_errors.tt_error(
          RuntimeError,
          f"expected body_fn output {i} to have shape "
          f"{tt_errors.to_string(carry.shape)} and dtype "
          f"{tt_errors.to_string(carry.dtype)}, got shape "
          f"{tt_errors.to_string(out.shape)} and dtype "
          f"{tt_errors.to_string(out.dtype)}",
          api_name=_API_NAME,
      )
    # Each `@main` result gets its own tensor wrapper so repeated outputs such
    # as `return i + 1, x, x` stay distinct.
    if out.data_ptr() in seen_ptrs:
      out = out.clone()
    seen_ptrs.add(out.data_ptr())
    result_tensors.append(out)
  return result_tensors


def _normalize_cond_output(cond_out: Any, device: torch.device) -> torch.Tensor:
  """Validates and converts `cond_fn`'s return value to a 0D bool TPU tensor."""
  if isinstance(cond_out, bool):
    return torch.full((), cond_out, dtype=torch.bool, device=device)
  if isinstance(cond_out, torch.Tensor):
    if tpu_torch_compile.is_pinned_host(cond_out):
      raise tt_errors.tt_error(
          NotImplementedError,
          "pinned host tensors are not supported for cond_fn output",
          api_name=_API_NAME,
      )
    if (
        cond_out.ndim == 0
        and cond_out.dtype == torch.bool
        and cond_out.device == device
    ):
      return cond_out
    got_desc = (
        f"{cond_out.ndim}D {tt_errors.to_string(cond_out.dtype)} tensor on "
        f"{cond_out.device}"
    )
  else:
    got_desc = tt_errors.to_string(type(cond_out))
  raise tt_errors.tt_error(
      RuntimeError,
      f"expected cond_fn to return a 0D bool tensor on {device} or a bool, got "
      f"{got_desc}",
      api_name=_API_NAME,
  )


def _get_active_export_generator(device_index: int) -> torch.Generator | None:
  """Returns the active export-mode generator override on `device_index`.

  Returns `None` when no export-mode generator override is installed for
  `device_index`.
  """
  try:
    return _device_ops_backend.get_default_generator(device_index)
  except RuntimeError:
    return None


class _LiftFreshConstantMode(_python_dispatch.TorchDispatchMode):
  """Lifts inline `torch.tensor(..., device=...)` literals into constants."""

  # PyTorch pops this mode around `__torch_dispatch__`, so returning
  # `func(*args, **kwargs)` forwards nested higher-order ops cleanly.
  supports_higher_order_operators = True

  def __init__(self, device: torch.device):
    super().__init__()
    self._device = device

  def __torch_dispatch__(self, func, types, args=(), kwargs=None):
    del types
    kwargs = kwargs or {}
    if (
        func is torch.ops.aten.lift_fresh.default  # pylint: disable=protected-access
        and len(args) == 1
        and isinstance(args[0], torch.Tensor)
        and args[0].device == self._device
        and not tpu_torch_compile.is_constant_tensor(args[0])
        and sync.is_materializing(args[0])
    ):
      return tpu_torch_compile.make_constant_tensor(args[0].to("cpu"))
    return func(*args, **kwargs)


def _trace_subgraph(
    fn: Callable[..., Any],
    all_inputs: Sequence[torch.Tensor],
    device_index: int,
) -> tuple[list[torch.Tensor], Any, torch.Tensor, torch.Tensor]:
  """Traces a `while_loop` subgraph with an isolated RNG generator."""
  # Clear overrides on all other devices so RNG ops targeting another TPU
  # cannot mutate an outer trace's export generator in place.
  tpu_torch_compile.clear_export_mode_default_device_generators()
  rng_gen = _device_ops_backend.make_export_mode_placeholder_generator(
      device_index
  )
  rng_begin = tpu_torch_compile.get_device_state_tensor(rng_gen)
  tpu_torch_compile.set_export_mode_default_device_generator(
      rng_gen, device_index
  )
  placeholders, traced_args = _make_traced_placeholders(all_inputs)
  prev_isolated_gen = tpu_torch_compile.swap_isolated_export_mode_generator(
      rng_gen
  )
  try:
    with _LiftFreshConstantMode(torch.device("tpu", device_index)):
      raw_out = _run_subgraph(fn, traced_args)
  finally:
    tpu_torch_compile.swap_isolated_export_mode_generator(prev_isolated_gen)
  rng_end = tpu_torch_compile.get_device_state_tensor(rng_gen)
  return placeholders, raw_out, rng_begin, rng_end


def _build_while_loop_modules_with_rng(
    cond_fn: Callable[..., Any],
    body_fn: Callable[..., Any],
    carried_list: Sequence[torch.Tensor],
    all_inputs: Sequence[torch.Tensor],
    device: torch.device,
    device_index: int,
    prev_export_gens: Sequence[torch.Generator | None],
) -> tuple[
    tpu_torch_compile.ContextedModule,
    tpu_torch_compile.ContextedModule,
    bool,
]:
  """Builds `cond_fn` and `body_fn` MLIR modules with isolated RNG tracing."""
  num_carries = len(carried_list)
  try:
    # 1. Trace `body_fn` under an isolated placeholder RNG generator to detect
    # whether the loop body consumes randomness.
    body_placeholders, raw_body_out, body_rng_begin, body_rng_end = (
        _trace_subgraph(body_fn, all_inputs, device_index)
    )
    body_results = _dedupe_result_tensors(raw_body_out, carried_list, device)
    body_updates_rng = (
        body_rng_end.data_ptr() != body_rng_begin.data_ptr()
        or tpu_torch_compile.uses_placeholder(body_results, body_rng_begin)
    )
    if body_updates_rng:
      body_placeholders = (
          body_placeholders[:num_carries]
          + [body_rng_begin]
          + body_placeholders[num_carries:]
      )
      body_results.append(body_rng_end)

    body_module = _build_subgraph_mlir(
        "body_fn", body_results, body_placeholders
    )

    # 2. Trace `cond_fn` under a second isolated generator; reject RNG inside
    # `cond_fn`. If `body_fn` updates RNG, insert a matching unused RNG state
    # placeholder at carry index `num_carries` so both modules share identical
    # signatures.
    cond_placeholders, raw_cond_out, cond_rng_begin, cond_rng_end = (
        _trace_subgraph(cond_fn, all_inputs, device_index)
    )
    cond_rng_error = (
        "random number generation inside cond_fn is not supported on TPU"
    )
    if cond_rng_end.data_ptr() != cond_rng_begin.data_ptr():
      raise tt_errors.tt_error(RuntimeError, cond_rng_error, api_name=_API_NAME)
    cond_tensor = _normalize_cond_output(raw_cond_out, device)
    if tpu_torch_compile.uses_placeholder([cond_tensor], cond_rng_begin):
      raise tt_errors.tt_error(RuntimeError, cond_rng_error, api_name=_API_NAME)

    if body_updates_rng:
      cond_rng_placeholder = tpu_torch_compile.placeholder(
          list(body_rng_begin.shape), body_rng_begin.dtype
      )
      cond_placeholders = (
          cond_placeholders[:num_carries]
          + [cond_rng_placeholder]
          + cond_placeholders[num_carries:]
      )

    cond_module = _build_subgraph_mlir(
        "cond_fn", [cond_tensor], cond_placeholders
    )
    return cond_module, body_module, body_updates_rng
  finally:
    for idx, prev_gen in enumerate(prev_export_gens):
      tpu_torch_compile.set_export_mode_default_device_generator(prev_gen, idx)


@tt_errors.api_name(_API_NAME)
def _handle_while_loop_impl(
    cond_fn: Callable[..., Any],
    body_fn: Callable[..., Any],
    carried_inputs: Sequence[Any],
    additional_inputs: Sequence[Any],
    mutated_arg_indices: str = "",
) -> tuple[torch.Tensor, ...]:
  """TPU implementation for `torch.ops.higher_order.while_loop`.

  Note on buffer donation: if `body_fn` donates a carry (for example via
  `pallas.jax_op(..., donate_argnums=...)`), treat the tensor passed as that
  carry, and any views of it, as consumed -- even when the loop runs zero
  iterations -- and use the returned carry instead. `PyCreateWhileLoopOp` in
  `csrc/internal/compile/dispatch_while_loop.h` documents exactly when
  donation applies.
  """
  carried_list, additional_list, device, device_index = _validate_inputs(
      carried_inputs, additional_inputs, mutated_arg_indices
  )
  all_inputs = carried_list + additional_list
  orig_strides = [t.stride() for t in carried_list]
  orig_is_contiguous = [t.is_contiguous() for t in carried_list]

  in_compile_fx_graph = (
      execution_mode.eager_mode
      == execution_mode.EagerMode._INTERNAL_COMPILE_FX_GRAPH
  )
  device_count = _device_ops_backend.get_addressable_device_count()
  prev_export_gens = (
      [_get_active_export_generator(i) for i in range(device_count)]
      if in_compile_fx_graph
      else [None] * device_count
  )
  prev_export_gen = prev_export_gens[device_index]

  with torch.accelerator.device_index(device_index):
    with execution_mode.set_eager_mode(
        execution_mode.EagerMode._INTERNAL_COMPILE_FX_GRAPH
    ):
      cond_module, body_module, body_updates_rng = (
          _build_while_loop_modules_with_rng(
              cond_fn,
              body_fn,
              carried_list,
              all_inputs,
              device,
              device_index,
              prev_export_gens,
          )
      )

    if body_updates_rng:
      if in_compile_fx_graph and prev_export_gen is None:
        raise tt_errors.tt_error(
            RuntimeError,
            "random number generation inside a nested trace without an active"
            " export generator is not supported on TPU",
            api_name=_API_NAME,
        )
      outer_gen = (
          prev_export_gen
          if prev_export_gen is not None
          else _device_ops_backend.get_default_generator(device_index)
      )
      with tpu_torch_compile.MultiGeneratorLocker([outer_gen]):
        outer_rng_state = tpu_torch_compile.get_device_state_tensor(outer_gen)
        raw_results = tpu_torch_compile.create_while_loop_op(
            carried_list + [outer_rng_state],
            additional_list,
            cond_module,
            body_module,
        )
        tpu_torch_compile.set_device_state_tensor(outer_gen, raw_results[-1])
      user_results = raw_results[:-1]
    else:
      user_results = tpu_torch_compile.create_while_loop_op(
          carried_list, additional_list, cond_module, body_module
      )

    restored_results: list[torch.Tensor] = []
    for res, stride, was_contiguous in zip(
        user_results, orig_strides, orig_is_contiguous, strict=True
    ):
      if (
          not was_contiguous
          and res.stride() != stride
          and _has_dense_non_overlapping_strides(res.shape, stride)
      ):
        res = tpu_torch_compile.force_strides(res, list(stride), 0)
      restored_results.append(res)
    return tuple(restored_results)


@tt_errors.api_name(_API_NAME)
def _handle_while_loop_stack_output_impl(
    cond_fn: Callable[..., Any],
    body_fn: Callable[..., Any],
    carried_inputs: Sequence[Any],
    additional_inputs: Sequence[Any],
) -> tuple[torch.Tensor, ...]:
  """Rejects `while_loop_stack_output` (used by autograd) on TPU."""
  del cond_fn, body_fn, carried_inputs, additional_inputs
  raise tt_errors.tt_error(
      NotImplementedError,
      "autograd (inputs with requires_grad=True) and stack_output=True are not"
      " supported on TPU",
      api_name=_API_NAME,
  )


def _register_while_loop_impls() -> None:
  """Registers TPU dispatch keys for `while_loop` higher-order ops."""
  ops_to_register: list[tuple[Any, Callable[..., Any]]] = [
      (
          getattr(torch.ops.higher_order, "while_loop", None),
          _handle_while_loop_impl,
      ),
      (
          getattr(torch.ops.higher_order, "while_loop_stack_output", None),
          _handle_while_loop_stack_output_impl,
      ),
  ]
  for key_name in ("PrivateUse1", "XLA"):
    key = getattr(torch._C.DispatchKey, key_name, None)  # pylint: disable=protected-access
    if key is None:
      continue
    for op, impl in ops_to_register:
      if op is None:
        continue
      try:
        op.py_impl(key)(impl)
      except (AttributeError, RuntimeError):
        # Safe to ignore if the environment lacks this key or the
        # implementation is already registered.
        pass


_register_while_loop_impls()
