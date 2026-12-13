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

from collections.abc import Callable, Iterator, Sequence, Set
import contextlib
from typing import Any

import torch
import torch.export
from torch.utils import _python_dispatch
import torch.utils._pytree as pytree
from torch_tpu._internal import errors as tt_errors
from torch_tpu._internal import execution_mode
from torch_tpu._internal.compile import tpu_torch_compile
from torch_tpu._internal.compile.fx_passes import mark_embedded_constants
from torch_tpu._internal.device import _device_ops_backend
from torch_tpu._internal.export import export
from torch_tpu._internal.sync import sync
from torch_tpu._internal.utils import fx_utils

_API_NAME = "torch.while_loop"

# Adaptive chunking defaults for `while_loop_stack_output`. Each chunk executes
# a bounded `stablehlo.while` of at most `chunk_steps` iterations and doubles on
# continuation, capped by `_MAX_STACK_CHUNK_BYTES` per chunk and
# `_MAX_STACK_CHUNK_STEPS` to keep per-chunk HBM bounded while maximizing XLA
# cache hits across variable trip counts.
#
# Known limit: cache sharing does not currently extend to `WhileLoopAutogradOp`
# backward. Upstream autograd builds `(N, ...)` checkpoints directly from exact
# stacked forward outputs and reads `N` via `fw_carries[0].size(0)` (and `slice`
# / `torch.cat` to exact `N` before that), so the traced backward loop compiles
# once per distinct trip count `N`. A follow-up could pad checkpoints to chunk
# sizes and pass `N` as a runtime scalar (b/597447470).
_INITIAL_STACK_CHUNK_STEPS = 16
_MAX_STACK_CHUNK_BYTES = 256 * 1024 * 1024
_MAX_STACK_CHUNK_STEPS = 1 << 20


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


def _check_no_dynamic_shape(
    item: torch.Tensor,
    group_name: str,
    index: int,
    *,
    check_deferred: bool,
) -> None:
  """Raises `NotImplementedError` if `item` has symbolic or deferred dynamism."""
  if any(isinstance(dim, torch.SymInt) for dim in item.shape) or (
      check_deferred and tpu_torch_compile.has_dynamic_shape(item)
  ):
    raise tt_errors.tt_error(
        NotImplementedError,
        f"dynamic shapes are not supported for {group_name} leaf {index}",
        api_name=_API_NAME,
    )


def _is_tpu_device(device: torch.device) -> bool:
  """Returns whether `device` refers to the TorchTPU device backend."""
  return device.type in (
      "tpu",
      torch._C._get_privateuse1_backend_name(),  # pylint: disable=protected-access
  )


def _validate_inputs(
    carried_inputs: Sequence[Any],
    additional_inputs: Sequence[Any],
    mutated_arg_indices: str,
) -> tuple[
    list[torch.Tensor], list[torch.Tensor | int], torch.device, int, Set[int]
]:
  """Validates `while_loop` inputs and returns tensors, device, and CPU indices.

  Outside compiled-region tracing, 0D integer or `bool` CPU carries (returned
  on CPU) and read-only integer or `bool` CPU `additional_inputs` are promoted
  to `first_device`; all other CPU tensors are rejected.
  """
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

  # TODO(b/597447470): Outside compiled-region tracing, integer or bool CPU
  # tensors are copied to the loop's TPU device: 0D carries (such as the CPU
  # `body_ran` bool marker in upstream `WhileLoopAutogradOp.forward` and the CPU
  # `init_idx` counter in `WhileLoopAutogradOp.backward`, which return on CPU)
  # and read-only additional inputs of any shape. Drop once upstream creates
  # forward/backward loop state tensors on the carry device.
  allow_cpu_promotion = (
      execution_mode.eager_mode
      != execution_mode.EagerMode._INTERNAL_COMPILE_FX_GRAPH
  )
  first_device = next(
      (
          tensor.device
          for tensor in (*carried_list, *additional_list)
          if isinstance(tensor, torch.Tensor) and _is_tpu_device(tensor.device)
      ),
      None,
  )
  carried_tensors: list[torch.Tensor] = []
  additional_args: list[torch.Tensor | int] = []
  cpu_carry_indices: set[int] = set()
  for group_name, items in (
      ("carried_inputs", carried_list),
      ("additional_inputs", additional_list),
  ):
    for i, item in enumerate(items):
      if not isinstance(item, torch.Tensor):
        if group_name == "additional_inputs" and isinstance(item, int):
          additional_args.append(item)
          continue
        expected_type = (
            "a tensor, int, or bool"
            if group_name == "additional_inputs"
            else "a tensor"
        )
        raise tt_errors.tt_error(
            NotImplementedError,
            f"expected {group_name} leaf {i} to be {expected_type}, got "
            f"{tt_errors.to_string(type(item))}",
            api_name=_API_NAME,
        )
      if not _is_tpu_device(item.device):
        if (
            allow_cpu_promotion
            and first_device is not None
            and item.device.type == "cpu"
            and (
                fx_utils.is_integer_dtype(item.dtype)
                or item.dtype == torch.bool
            )
            and (group_name == "additional_inputs" or item.ndim == 0)
        ):
          _check_no_dynamic_shape(item, group_name, i, check_deferred=False)
          if group_name == "carried_inputs":
            cpu_carry_indices.add(i)
            carried_tensors.append(item.to(first_device))
          else:
            additional_args.append(item.to(first_device))
          continue
        raise tt_errors.tt_error(
            ValueError,
            f"expected {group_name} leaf {i} to be on tpu, got {item.device}",
            api_name=_API_NAME,
        )
      if item.device != first_device:
        raise tt_errors.tt_error(
            # ERROR_COV_INFEASIBLE=single-process tests expose one TPU device
            ValueError,
            "expected all inputs to be on the same device, got "
            f"{first_device} and {item.device}",
            api_name=_API_NAME,
        )
      _check_no_dynamic_shape(item, group_name, i, check_deferred=True)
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
      if group_name == "carried_inputs":
        carried_tensors.append(item)
      else:
        additional_args.append(item)

  device = carried_tensors[0].device
  tt_errors.internal_check(
      device.index is not None,
      "Expected validated TPU while_loop inputs to have a concrete device"
      " index",
  )
  return (
      carried_tensors,
      additional_args,
      device,
      device.index,
      cpu_carry_indices,
  )


def _make_traced_placeholders(
    inputs: Sequence[torch.Tensor | int],
) -> tuple[list[torch.Tensor], list[torch.Tensor | int]]:
  """Creates base placeholders and stride-matched tracing inputs."""
  base_placeholders: list[torch.Tensor] = []
  traced_inputs: list[torch.Tensor | int] = []
  for orig in inputs:
    if not isinstance(orig, torch.Tensor):
      traced_inputs.append(orig)
      continue
    placeholder = tpu_torch_compile.placeholder(
        list(orig.shape), orig.dtype, orig.requires_grad
    )
    base_placeholders.append(placeholder)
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


class _WhileLoopFxInterpreter(export.EagerLikeFxInterpreter):
  """FX interpreter lowering `_local_scalar_dense` -> `select.int` on TPU."""

  def run_node(self, node: torch.fx.Node) -> Any:
    # TODO(b/597447470): Remove once upstream `WhileLoopAutogradOp.backward`
    # avoids `.item()` reverse-checkpoint indexing. Empty `node.users` is
    # allowed: `WhileLoopAutogradOp` leaves duplicate zero-user
    # `_local_scalar_dense` nodes due to FakeTensor item memoization.
    if node.target in (
        torch.ops.aten._local_scalar_dense.default,  # pylint: disable=protected-access
        torch.ops.aten.item.default,
    ) and all(
        user.target is torch.ops.aten.select.int
        and len(user.args) == 3
        and not user.kwargs
        and user.args[0] is not node
        and isinstance(user.args[1], int)
        and user.args[2] is node
        for user in node.users
    ):
      args, _ = self.fetch_args_kwargs_from_env(node)
      if (
          len(args) == 1
          and isinstance(args[0], torch.Tensor)
          and _is_tpu_device(args[0].device)
      ):
        return args[0]
    return super().run_node(node)

  def call_function(
      self, target: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
  ) -> Any:
    if (
        target is torch.ops.aten.select.int
        and len(args) == 3
        and not kwargs
        and isinstance(args[0], torch.Tensor)
        and _is_tpu_device(args[0].device)
        and isinstance(args[1], int)
        and isinstance(args[2], torch.Tensor)
        and _is_tpu_device(args[2].device)
    ):
      src, dim, idx = args
      dim = dim + src.ndim if dim < 0 else dim
      idx = idx.reshape(())
      is_signed = idx.dtype.is_signed
      if idx.dtype in (torch.uint32, torch.uint64):
        idx = idx.to(torch.int64)
      elif idx.dtype not in (torch.int32, torch.int64):
        idx = idx.to(torch.int32)
      wrapped = (
          torch.where(idx < 0, idx + src.size(dim), idx) if is_signed else idx
      )
      # Lower via `tpu._dynamic_slice` (emits `stablehlo.dynamic_slice`, whose
      # start indices clamp deterministically to `[0, size - 1]`). Keep zero
      # scalars in `wrapped.dtype` per `DynamicSlice`'s uniform start-index rule.
      zero = src.new_zeros((), dtype=wrapped.dtype)
      start_indices = [wrapped if d == dim else zero for d in range(src.ndim)]
      slice_sizes = [1 if d == dim else src.size(d) for d in range(src.ndim)]
      return torch.ops.tpu._dynamic_slice(  # pylint: disable=protected-access
          src, start_indices, slice_sizes
      ).squeeze(dim)
    return super().call_function(target, args, kwargs)


def _run_subgraph(
    fn: Callable[..., Any],
    args: Sequence[torch.Tensor | int],
    device: torch.device,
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
    # During deviceless offline compilation, exported subgraphs may still embed
    # `"cpu"` or `"meta"` device kwargs on factory ops.
    return _WhileLoopFxInterpreter(
        fn,
        remap_device=device if export.is_deviceless_tracing() else None,
    ).run(*args)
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


@contextlib.contextmanager
def _isolated_export_generators(
    device_index: int,
    deviceless: bool = False,
) -> Iterator[torch.Generator | None]:
  """Saves and restores active export-mode RNG generators around tracing."""
  in_compile_fx_graph = (
      execution_mode.eager_mode
      == execution_mode.EagerMode._INTERNAL_COMPILE_FX_GRAPH
  )
  # Skip querying PJRT device count during deviceless offline tracing, which
  # traces a single virtual device without acquiring TPU hardware.
  if deviceless:
    prev_export_gens = {
        device_index: _get_active_export_generator(device_index)
    }
  else:
    device_count = _device_ops_backend.get_addressable_device_count()
    prev_export_gens = (
        {i: _get_active_export_generator(i) for i in range(device_count)}
        if in_compile_fx_graph
        else {i: None for i in range(device_count)}
    )
  try:
    yield prev_export_gens.get(device_index)
  finally:
    for idx, prev_gen in prev_export_gens.items():
      tpu_torch_compile.set_export_mode_default_device_generator(prev_gen, idx)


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
    all_inputs: Sequence[torch.Tensor | int],
    device: torch.device,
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
    with _LiftFreshConstantMode(device):
      raw_out = _run_subgraph(fn, traced_args, device)
  finally:
    tpu_torch_compile.swap_isolated_export_mode_generator(prev_isolated_gen)
  rng_end = tpu_torch_compile.get_device_state_tensor(rng_gen)
  return placeholders, raw_out, rng_begin, rng_end


_FX_LIFTED_CONSTANT_PREFIXES = (
    "_tensor_constant",
    "_lifted_tensor_constant",
    "lifted_tensor_",
)


def _skip_non_constant_attrs(root: torch.fx.GraphModule) -> set[str]:
  """Returns qualified tensor `get_attr` targets that are not FX constants."""
  mod_to_path: dict[torch.nn.Module, str] = {}
  processed: set[str] = set()
  for mod_path, mod in root.named_modules():
    mod_to_path[mod] = mod_path
    for attr in getattr(mod, "_processed_constant_attrs", ()):
      processed.add(f"{mod_path}.{attr}" if mod_path else attr)

  non_constants: set[str] = set()
  for gm, attr_target, _ in fx_utils.iter_tensor_get_attrs(root):
    mod_path = mod_to_path.get(gm, "")
    qualified = f"{mod_path}.{attr_target}" if mod_path else attr_target
    leaf = attr_target.rsplit(".", 1)[-1]
    if qualified not in processed and not leaf.startswith(
        _FX_LIFTED_CONSTANT_PREFIXES
    ):
      non_constants.add(qualified)
  return non_constants


def _trace_while_loop_subgraphs(
    cond_fn: Callable[..., Any],
    body_fn: Callable[..., Any],
    carried_list: Sequence[torch.Tensor],
    additional_list: Sequence[torch.Tensor | int],
    device: torch.device,
    device_index: int,
) -> tuple[
    tpu_torch_compile.ContextedModule,
    tpu_torch_compile.ContextedModule,
    bool,
]:
  """Traces `body_fn` and `cond_fn` into MLIR modules and detects body RNG.

  Mutates `GraphModule` `get_attr` targets in place when marking embedded
  constants to avoid cloning subgraphs and re-copying constants D2H per call;
  `_skip_non_constant_attrs` tracks processed attrs so re-calls stay idempotent.
  """

  def mark_subgraph_constants() -> None:
    for subgraph in (body_fn, cond_fn):
      if isinstance(subgraph, torch.fx.GraphModule):
        mark_embedded_constants.apply(
            subgraph, skip_targets=_skip_non_constant_attrs(subgraph)
        )

  capturing = tpu_torch_compile.is_graph_capture_active()
  if not capturing:
    mark_subgraph_constants()
  num_carries = len(carried_list)
  all_inputs: list[torch.Tensor | int] = [*carried_list, *additional_list]
  with execution_mode.set_eager_mode(
      execution_mode.EagerMode._INTERNAL_COMPILE_FX_GRAPH
  ):
    # Defer marking during graph capture so constant creation and isolated
    # copies do not record capture storages or hit capture copy restrictions.
    if capturing:
      mark_subgraph_constants()
    # 1. Trace `body_fn` under an isolated placeholder RNG generator to
    # detect whether the loop body consumes randomness.
    body_placeholders, raw_body_out, body_rng_begin, body_rng_end = (
        _trace_subgraph(body_fn, all_inputs, device, device_index)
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
        _trace_subgraph(cond_fn, all_inputs, device, device_index)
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
  carried_list, additional_list, device, device_index, cpu_carry_indices = (
      _validate_inputs(carried_inputs, additional_inputs, mutated_arg_indices)
  )
  orig_strides = [t.stride() for t in carried_list]
  orig_is_contiguous = [t.is_contiguous() for t in carried_list]

  in_compile_fx_graph = (
      execution_mode.eager_mode
      == execution_mode.EagerMode._INTERNAL_COMPILE_FX_GRAPH
  )
  deviceless = in_compile_fx_graph and export.is_deviceless_tracing()
  device_guard_cm = (
      contextlib.nullcontext()
      if deviceless
      else torch.accelerator.device_index(device_index)
  )
  # Subgraphs are re-traced on each call so captured constants and outer
  # generator bindings match the active invocation context.
  with device_guard_cm:
    with _isolated_export_generators(
        device_index, deviceless=deviceless
    ) as prev_export_gen:
      cond_module, body_module, body_updates_rng = _trace_while_loop_subgraphs(
          cond_fn,
          body_fn,
          carried_list,
          additional_list,
          device,
          device_index,
      )

    additional_tensors = [
        x for x in additional_list if isinstance(x, torch.Tensor)
    ]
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
            additional_tensors,
            cond_module,
            body_module,
        )
        tpu_torch_compile.set_device_state_tensor(outer_gen, raw_results[-1])
      user_results = raw_results[:-1]
    else:
      user_results = tpu_torch_compile.create_while_loop_op(
          carried_list, additional_tensors, cond_module, body_module
      )

    restored_results: list[torch.Tensor] = []
    for i, (res, stride, was_contiguous) in enumerate(
        zip(user_results, orig_strides, orig_is_contiguous, strict=True)
    ):
      if (
          not was_contiguous
          and res.stride() != stride
          and _has_dense_non_overlapping_strides(res.shape, stride)
      ):
        res = tpu_torch_compile.force_strides(res, list(stride), 0)
      if i in cpu_carry_indices:
        res = res.to("cpu")
      restored_results.append(res)
    return tuple(restored_results)


def _cat_stack_chunks(parts: list[torch.Tensor]) -> torch.Tensor:
  """Concatenates stacked chunk buffers along the leading step dimension.

  Note: allocating the concatenated output temporarily requires ~2x stacked HBM
  until `parts` is released by callers.
  """
  if parts[0].dtype == torch.float4_e2m1fn_x2:
    # TODO(b/595652716): Remove the uint8 view workaround once `AtenCatOut`
    # supports packed `float4_e2m1fn_x2` directly; dim 0 is always the
    # prepended step axis (never the packed last dim).
    return torch.cat([p.view(torch.uint8) for p in parts], dim=0).view(
        torch.float4_e2m1fn_x2
    )
  return torch.cat(parts, dim=0)


@tt_errors.api_name(_API_NAME)
def _handle_while_loop_stack_output_impl(
    cond_fn: Callable[..., Any],
    body_fn: Callable[..., Any],
    carried_inputs: Sequence[Any],
    additional_inputs: Sequence[Any],
) -> tuple[torch.Tensor, ...]:
  """TPU implementation for `torch.ops.higher_order.while_loop_stack_output`.

  Runs bounded `stablehlo.while` chunks on TPU with power-of-2 doubling
  chunk sizes until `cond_fn` terminates, then concatenates the per-chunk
  stacked carry outputs along dim 0. Matches PyTorch's semantics: returns
  `tuple(c.unsqueeze(0).clone() ...)` for 0 trips and `(N, *carry.shape)` for
  `N >= 1` trips. Each chunk incurs one host sync (`executed_steps`, `has_more`)
  to bound total step allocation without knowing trip count statically, and
  multi-chunk concatenation holds up to ~2x stacked HBM transiently.
  """
  if (
      execution_mode.eager_mode
      == execution_mode.EagerMode._INTERNAL_COMPILE_FX_GRAPH
  ):
    raise tt_errors.tt_error(
        NotImplementedError,
        "while_loop_stack_output and nested while_loop autograd cannot run"
        " inside a compiled TPU region",
        api_name=_API_NAME,
    )

  carried_list, additional_list, device, device_index, cpu_carry_indices = (
      _validate_inputs(
          carried_inputs, additional_inputs, mutated_arg_indices=""
      )
  )
  num_carries = len(carried_list)
  step_bytes = max(1, sum(t.nbytes for t in carried_list))
  max_chunk_steps = max(
      1, min(_MAX_STACK_CHUNK_STEPS, _MAX_STACK_CHUNK_BYTES // step_bytes)
  )

  # Subgraphs are re-traced per call so captured constants stay current.
  with torch.accelerator.device_index(device_index):
    with _isolated_export_generators(device_index):
      cond_module, body_module, body_updates_rng = _trace_while_loop_subgraphs(
          cond_fn,
          body_fn,
          carried_list,
          additional_list,
          device,
          device_index,
      )

    outer_gen = (
        _device_ops_backend.get_default_generator(device_index)
        if body_updates_rng
        else None
    )

    chunk_stacks: list[list[torch.Tensor]] = [[] for _ in range(num_carries)]
    chunk_steps = min(_INITIAL_STACK_CHUNK_STEPS, max_chunk_steps)

    with tpu_torch_compile.MultiGeneratorLocker(
        [outer_gen] if outer_gen is not None else []
    ):
      current_carries = list(carried_list)
      if outer_gen is not None:
        current_carries.append(
            tpu_torch_compile.get_device_state_tensor(outer_gen)
        )

      additional_tensors = [
          x for x in additional_list if isinstance(x, torch.Tensor)
      ]
      while True:
        raw_out = tpu_torch_compile.create_while_loop_stack_chunk_op(
            current_carries,
            additional_tensors,
            cond_module,
            body_module,
            chunk_steps,
            num_carries,
        )
        executed_steps = int(raw_out[0].item())
        current_carries = list(raw_out[2:-num_carries])
        stacked = raw_out[-num_carries:]
        if executed_steps > 0:
          for k, buf in enumerate(stacked):
            chunk_stacks[k].append(
                buf if executed_steps == chunk_steps else buf[:executed_steps]
            )
        # `executed_steps < chunk_steps` means `cond_fn` became False before
        # hitting the chunk limit, so `has_more` is guaranteed False without a
        # second host sync.
        if executed_steps < chunk_steps or not bool(raw_out[1].item()):
          break
        chunk_steps = min(chunk_steps * 2, max_chunk_steps)

      if outer_gen is not None:
        tpu_torch_compile.set_device_state_tensor(
            outer_gen, current_carries[-1]
        )

    if not chunk_stacks[0]:
      outputs = tuple(
          c.unsqueeze(0).clone(memory_format=torch.contiguous_format)
          for c in carried_list
      )
    elif len(chunk_stacks[0]) == 1:
      # Detach from the larger chunk buffer when only a prefix was filled so
      # the unused tail HBM can be released immediately.
      outputs = tuple(
          parts[0] if executed_steps == chunk_steps else parts[0].clone()
          for parts in chunk_stacks
      )
    else:
      outputs = tuple(_cat_stack_chunks(parts) for parts in chunk_stacks)
    return tuple(
        out.to("cpu") if i in cpu_carry_indices else out
        for i, out in enumerate(outputs)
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
