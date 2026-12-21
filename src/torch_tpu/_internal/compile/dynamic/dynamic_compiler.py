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

"""Compiler for handling dynamic shape in torch.compile()."""

from __future__ import annotations

from collections.abc import Sequence
import copy
from typing import Any

from absl import logging
import torch
from torch._inductor.utils import InputType
from torch._logging import LazyString
from torch.fx.passes.graph_transform_observer import GraphTransformObserver
from torch_tpu._internal.compile import compiler
from torch_tpu._internal.compile import tpu_torch_compile
from torch_tpu._internal.compile.dynamic import dynamic_executable
from torch_tpu._internal.compile.dynamic import output_sym_shape
from torch_tpu._internal.compile.dynamic import sym_utils
from torch_tpu._internal.compile.dynamic import view_ops_passes
from torch_tpu._internal.compile.dynamic import wide_plane_bounds
from torch_tpu._internal.compile.dynamic.dynamic_executable import BucketCompilationSpec
from torch_tpu._internal.compile.dynamic.dynamic_executable import DynamicTpuCompiledExecutable
from torch_tpu._internal.compile.dynamic.graph_transformations import apply_dynamism_transformations
from torch_tpu._internal.compile.dynamic.graph_transformations import apply_pre_dynamism_transformations
from torch_tpu._internal.compile.dynamic.sym_bounds_manager import SymBoundsManager
from torch_tpu._internal.compile.dynamic.symbol_bounds import SymbolBounds
from torch_tpu._internal.utils import utils

_MIN_WIDE_PAD_LIBTPU_RELEASE = (0, 0, 54)


def _create_bounded_model_inputs(
    example_inputs: Sequence[InputType],
    bounds: SymbolBounds,
) -> tuple[
    Sequence[torch.Tensor | int],
    Sequence[tpu_torch_compile.TensorBounds | None],
]:
  """Specializes dynamic inputs to their static upper bounds and constructs TensorBounds.

  Args:
    example_inputs: Sequence of original example inputs (tensors, SymInts,
      scalars).
    bounds: The SymbolBounds object providing upper bounds for symbolic
      expressions.

  Returns:
    A tuple containing:
      - A list of bounded model inputs with SymInts replaced by their upper
        bounds, and new runtime size placeholders added.
      - A list of TensorBounds (or None) aligned with the bounded model
        inputs.
  """
  bounded_model_inputs = []
  model_input_bounds = []
  for arg in example_inputs:
    if isinstance(arg, torch.Tensor):
      dynamic_dims = [
          dim for dim, d in enumerate(arg.shape) if sym_utils.is_symint(d)
      ]
      if not dynamic_dims:
        bounded_model_inputs.append(arg)
        model_input_bounds.append(None)
        continue
      bounded_shape = [bounds.get_upper_bound(d) for d in arg.shape]
      bounded_model_inputs.append(
          torch.zeros(
              bounded_shape,
              dtype=arg.dtype,
              requires_grad=arg.requires_grad,
          )
      )
      upper_bounds = [bounded_shape[dim] for dim in dynamic_dims]
      bounds_obj = tpu_torch_compile.TensorBounds((dynamic_dims, upper_bounds))
      model_input_bounds.append(bounds_obj)

    elif isinstance(arg, torch.SymInt):
      upper = bounds.get_upper_bound(arg)
      bounded_model_inputs.append(upper)
      model_input_bounds.append(None)
      # Add an input for the runtime size placeholder for the symint.
      bounded_model_inputs.append(torch.tensor(upper, dtype=torch.int32))
      model_input_bounds.append(None)
    else:
      bounded_model_inputs.append(arg)
      model_input_bounds.append(None)

  return bounded_model_inputs, model_input_bounds


# TODO: Remove this gate and the legacy _use_pad_subgraph fallback once OSS
# requires libtpu >= 0.0.54.
def supports_wide_pad_real_to_static() -> bool:
  """Returns whether XLA/PJRT supports 64-bit and 128-bit PadRealToStatic."""
  return (
      ver := utils.libtpu_version()
  ) is None or ver >= _MIN_WIDE_PAD_LIBTPU_RELEASE


def _trace_input_shape(
    tensor: torch.Tensor,
    symbol_bounds: SymbolBounds,
) -> tuple[int, ...] | None:
  """Returns clamped traced shape, or None if any dim lacks a positive hint."""
  shape: list[int] = []
  for dim in tensor.shape:
    if sym_utils.is_symint(dim):
      hint = sym_utils.get_symint_hint(dim)
      if hint is None or hint <= 0:
        return None
      shape.append(min(symbol_bounds.get_upper_bound(dim), hint))
    else:
      size = int(dim)
      if size <= 0:
        return None
      shape.append(size)
  return tuple(shape)


def _check_wide_tensor_plane_bound(
    tensor: Any,
    role: str,
    symbol_bounds: SymbolBounds,
) -> None:
  """Raises if a 64/128-bit dynamic tensor's 32-bit plane bound hits 2 GiB."""
  if not (
      isinstance(tensor, torch.Tensor)
      and sym_utils.has_dynamic_shape(tensor)
      and tensor.dtype.itemsize in (8, 16)
  ):
    return
  bounded_shape = [symbol_bounds.get_upper_bound(dim) for dim in tensor.shape]
  if 0 in bounded_shape:
    return
  device_layout = getattr(tensor, "_tpu_device_layout", None)
  trace_shape = (
      _trace_input_shape(tensor, symbol_bounds) if role == "input" else None
  )
  plane_bytes = wide_plane_bounds.max_padded_plane_bytes(
      bounded_shape,
      tensor.dtype,
      device_layout,
      trace_shape,
  )
  wide_plane_bounds.check_wide_plane_bytes(
      role, tensor.dtype, bounded_shape, plane_bytes
  )


def _validate_wide_dynamic_plane_bounds(
    example_inputs: Sequence[Any],
    graph_module: torch.fx.GraphModule,
    symbol_bounds: SymbolBounds,
) -> None:
  """Rejects wide dynamic inputs or outputs whose plane bound hits 2 GiB."""
  for arg in example_inputs:
    _check_wide_tensor_plane_bound(arg, "input", symbol_bounds)
  for meta_val in output_sym_shape.get_output_node_meta_val(graph_module):
    _check_wide_tensor_plane_bound(meta_val, "output", symbol_bounds)


def _can_use_pad_real_to_static(
    example_inputs: Sequence[Any],
) -> bool:
  """Returns True if dynamic input tensors can be lowered to pad_real_to_static."""
  if supports_wide_pad_real_to_static():
    return True
  for arg in example_inputs:
    # dtype.itemsize is the element size in bytes (8 bytes = 64-bit,
    # 16 bytes = 128-bit).
    if (
        isinstance(arg, torch.Tensor)
        and sym_utils.has_dynamic_shape(arg)
        and arg.dtype.itemsize in (8, 16)
    ):
      return False
  return True


class DynamicCompiler(compiler.Compiler):
  """Compiler for handling dynamic shapes in torch.compile()."""

  def __init__(
      self,
      compilation_context: compiler.CompilationContext | None = None,
      *,
      debug: bool | compiler.TpuCompileDebug | None = None,
      num_buckets: int = 1,
      num_lookahead_buckets: int | None = None,
      bucket_size: int = 128,
  ):
    """Initializes the DynamicCompiler instance.

    Args:
      compilation_context: A `compiler.CompilationContext` instance used for
        maintaining compilation state.
      debug: Optional TpuCompileDebug container or bool for recording
        compilation debug artifacts. Note: Passing a bool is deprecated; pass a
        TpuCompileDebug container instead.
      num_buckets: Number of `bucket_size`-aligned dynamic shape buckets to
        generate.
      num_lookahead_buckets: Number of subsequent buckets to asynchronously
        pre-compile ahead of the current bucket. Defaults to `num_buckets`.
      bucket_size: Step size for dynamic shape buckets. Defaults to 128.
    """
    if compilation_context is None:
      compilation_context = compiler.CompilationContext()
    super().__init__(compilation_context, debug=debug)
    self._num_buckets = num_buckets
    # Default lookahead to `num_buckets` so all configured buckets are
    # pre-compiled during warmup (on StaticCompiler's bounded thread pool),
    # avoiding lookahead compilation overhead during steady-state execution.
    # TODO: Expose configurable lookahead once steady-state lookahead
    # overhead is resolved.
    self._num_lookahead_buckets = (
        num_buckets if num_lookahead_buckets is None else num_lookahead_buckets
    )
    self._bucket_size = bucket_size
    # Always enable async_compile on the underlying StaticCompiler so bucket
    # compilations happen asynchronously.
    self.static_compiler = compiler.StaticCompiler(
        compilation_context,
        async_compile=True,
        debug=debug,
        use_stablehlo_bounds=True,
        write_back_mutated_inputs=False,
    )

  def execute_pre_grad_passes(
      self,
      graph_module: torch.fx.GraphModule,
  ) -> None:
    self.static_compiler.execute_pre_grad_passes(graph_module)

    GraphTransformObserver(
        graph_module, "replace_dynamic_output_broadcast_ops_pre_grad"
    ).apply_gm_pass(
        view_ops_passes.ReplaceDynamicOutputBroadcastOpsPreGradPass()
    )

  def _prepare_bucket_spec(
      self,
      graph_module: torch.fx.GraphModule,
      example_inputs: Sequence[InputType],
      symbol_bounds: SymbolBounds,
      use_pad_real_to_static: bool,
  ) -> BucketCompilationSpec:
    """Transforms a cloned FX graph and creates bounded inputs for `symbol_bounds`."""
    cloned_graph_module = torch.fx.GraphModule(
        graph_module, copy.deepcopy(graph_module.graph)
    )
    cloned_graph_module.meta = copy.copy(graph_module.meta)

    apply_dynamism_transformations(
        cloned_graph_module,
        example_inputs,
        symbol_bounds,
        use_pad_real_to_static=use_pad_real_to_static,
    )

    # TODO: Prevent truncation of log lines.
    logging.debug(
        "[DynamicTpuBackend] Transformed FX Graph for bounds %s: %s",
        symbol_bounds,
        LazyString(cloned_graph_module.print_readable),
    )

    bounded_model_inputs, model_input_bounds = _create_bounded_model_inputs(
        example_inputs, symbol_bounds
    )

    logging.debug(
        "[DynamicTpuBackend] Bounded model inputs: %s, model input bounds: %s",
        bounded_model_inputs,
        model_input_bounds,
    )

    return BucketCompilationSpec(
        symbol_bounds=symbol_bounds,
        graph_module=cloned_graph_module,
        bounded_model_inputs=bounded_model_inputs,
        model_input_bounds=model_input_bounds,
    )

  def __call__(
      self,
      graph_module: torch.fx.GraphModule,
      example_inputs: Sequence[InputType],
      is_fwd: bool = True,
      module_name: str | None = None,
  ) -> DynamicTpuCompiledExecutable:
    """Called by AOT Autograd to compile the graph.

    Args:
      graph_module: The FX graph module to be compiled.
      example_inputs: A list of example inputs for the graph module.
      is_fwd: Indicates whether the forward or backward pass is being compiled.
      module_name: The name for the compiled MLIR module.

    Returns:
      A callable `DynamicTpuCompiledExecutable` that wraps the compiled model
      and handles dynamic shapes at runtime.
    """
    # TODO: Prevent truncation of log lines.
    logging.debug(
        "[DynamicTpuBackend] Compile FX Graph: %s",
        LazyString(graph_module.print_readable),
    )

    logging.debug(
        "[DynamicTpuBackend] Example inputs: %s",
        example_inputs,
    )

    # Pre-pass on FX graph and example inputs.
    # Handles view decomposition and constant SymInt conversion.
    input_device_layouts = [
        getattr(arg, "_tpu_device_layout", None) for arg in example_inputs
    ]
    view_arg_indices, example_inputs = apply_pre_dynamism_transformations(
        graph_module, example_inputs
    )
    for idx, layout in enumerate(input_device_layouts):
      if (
          layout is None
          or idx in view_arg_indices
          or idx >= len(example_inputs)
      ):
        continue
      arg = example_inputs[idx]
      if (
          isinstance(arg, torch.Tensor)
          and getattr(arg, "_tpu_device_layout", None) is None
      ):
        # Preserve device layouts across constant-SymInt tensor replacements.
        arg._tpu_device_layout = layout  # pylint: disable=protected-access

    logging.debug(
        "[DynamicTpuBackend] After pre-dynamism transformations, FX Graph: %s",
        LazyString(graph_module.print_readable),
    )

    logging.debug(
        "[DynamicTpuBackend] After pre-dynamism transformations, example"
        " inputs: %s",
        example_inputs,
    )

    # Check and raise on unsupported dynamic inputs (such as zero-element
    # tensors) before SymBoundsManager installs guards.
    dynamic_executable.validate_dynamic_example_inputs(example_inputs)

    # Create a SymInt bounds manager.
    sym_bounds_manager = SymBoundsManager(example_inputs)

    output_sym_shapes = output_sym_shape.create_output_sym_shapes(
        graph_module, example_inputs
    )
    # Create symbol bound buckets at consecutive multiples of `self._bucket_size`
    # (adjusted for constant output offsets).
    bucketed_symbol_bounds = sym_bounds_manager.get_bucketed_symbol_bounds(
        output_sym_shapes,
        num_buckets=self._num_buckets,
        bucket_step=self._bucket_size,
    )
    if not bucketed_symbol_bounds:
      # If bucketed bounds violate shape guards (e.g. divisibility constraints),
      # fall back to a single bound using 2x lower-bound sizing.
      bucketed_symbol_bounds = [sym_bounds_manager.get_fallback_symbol_bounds()]

    merged_symbol_bounds = SymbolBounds.merge_bounds(bucketed_symbol_bounds)

    logging.debug(
        "[DynamicTpuBackend] Merged SymbolBounds: %s\nBucketed"
        " SymbolBounds:\n%s",
        merged_symbol_bounds,
        LazyString(
            lambda: "\n".join(
                f"  Bucket {i}: {bounds}"
                for i, bounds in enumerate(bucketed_symbol_bounds)
            )
        ),
    )

    _validate_wide_dynamic_plane_bounds(
        example_inputs, graph_module, merged_symbol_bounds
    )

    # Add bound checks on symints. This forces dynamo to trigger a recompilation
    # if the bound constraint isn't satisfied.
    sym_bounds_manager.add_bound_checks(merged_symbol_bounds)

    use_pad_real_to_static = _can_use_pad_real_to_static(example_inputs)

    bucket_specs = [
        self._prepare_bucket_spec(
            graph_module=graph_module,
            example_inputs=example_inputs,
            symbol_bounds=symbol_bounds,
            use_pad_real_to_static=use_pad_real_to_static,
        )
        for symbol_bounds in bucketed_symbol_bounds
    ]

    # Snapshot C++ thread-local TorchTPU context states (e.g. `spmd_safe`,
    # custom compiler options, precision) so lazy bucket compilation in
    # `DynamicTpuCompiledExecutable._compile_bucket` sees the same state as
    # `StaticCompiler.__call__`.
    context_state = tpu_torch_compile.capture_context_state()

    return DynamicTpuCompiledExecutable(
        static_compiler=self.static_compiler,
        example_inputs=example_inputs,
        bucket_specs=bucket_specs,
        output_sym_shapes=output_sym_shapes,
        is_fwd=is_fwd,
        view_arg_indices=view_arg_indices,
        use_pad_real_to_static=use_pad_real_to_static,
        module_name=module_name,
        num_lookahead_buckets=self._num_lookahead_buckets,
        context_state=context_state,
    )
