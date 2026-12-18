# Copyright 2025 Google LLC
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

"""TorchTPU support for torch.export to MLIR."""

import collections.abc
from collections.abc import Callable, Mapping, Sequence
import contextlib
import contextvars
import copy
import dataclasses
import re
import threading
from typing import Any, TypeAlias

from absl import logging
import torch
import torch.export
import torch.utils._pytree as pytree
from torch_tpu._internal import execution_mode
from torch_tpu._internal.compile import tpu_torch_compile
from torch_tpu._internal.distributed import process_group_utils
from torch_tpu._internal.profiler import named_scope
from torch_tpu._internal.utils import annotations
from torch_tpu._internal.benchmarks import xprof_adapter

EagerMode: TypeAlias = execution_mode.EagerMode
_fx_to_mlir_lock = threading.RLock()
_deviceless_tracing: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "torch_tpu_deviceless_tracing", default=False
)

__all__ = [
    "AotOutputPlan",
    "ExportedMlir",
    "deviceless_tracing",
    "effective_traced_strides",
    "exported_to_mlir",
    "fx_to_mlir",
    "fx_to_mlir_deviceless",
    "has_dense_non_overlapping_strides",
    "is_deviceless_tracing",
    "trace_fx_to_mlir",
]


def is_deviceless_tracing() -> bool:
  """Returns whether the current context is tracing for deviceless compile."""
  return _deviceless_tracing.get()


@contextlib.contextmanager
def deviceless_tracing() -> collections.abc.Iterator[None]:
  """Enables offline deviceless FX tracing in both Python and C++ hooks."""
  token = _deviceless_tracing.set(True)
  prev_cpp = tpu_torch_compile.set_deviceless_tracing(True)
  try:
    yield
  finally:
    tpu_torch_compile.set_deviceless_tracing(prev_cpp)
    _deviceless_tracing.reset(token)


def _extract_states_from_exported_program(exported_model):
  """Return a list of parameters that were lifted during export."""

  # NOTE call convention: (parameters, buffers, user_inputs)
  param_and_buffer_keys = list(
      exported_model.graph_signature.parameters
  ) + list(exported_model.graph_signature.buffers)
  state_dict = copy.copy(exported_model.state_dict)
  if (constants := getattr(exported_model, "constants", None)) is not None:
    state_dict.update(constants)
  param_buffer_values = [state_dict[key] for key in param_and_buffer_keys]

  if hasattr(exported_model.graph_signature, "lifted_tensor_constants"):
    for name in exported_model.graph_signature.lifted_tensor_constants:
      param_buffer_values.append(exported_model.tensor_constants[name])

  return param_and_buffer_keys, param_buffer_values


def _extract_sample_arguments(exported: torch.export.ExportedProgram):
  """Return a list of sample arguments for the given exported program."""

  def _to_aval(arg_meta):
    """Convert from torch type to TPU meta buffer for tracing."""
    val = arg_meta["val"]
    is_scalar = not isinstance(val, torch.Tensor)
    if is_scalar:
      return tpu_torch_compile.placeholder([], type(arg_meta["val"]), False)

    tensor_meta = arg_meta["tensor_meta"]
    # tensor_meta is a torch.TensorMetadata, which is a NamedTuple and not
    # and actual tensor.
    # See torch/fx/passes/shape_prop.py
    return tpu_torch_compile.placeholder(
        list(tensor_meta.shape),
        tensor_meta.dtype,
        tensor_meta.requires_grad,
    )

  def _get_inputs(exported):
    """Return placeholders with input metadata."""
    placeholders = [p for p in exported.graph.nodes if p.op == "placeholder"]
    input_placeholders = [
        p
        for p, s in zip(placeholders, exported.graph_signature.input_specs)
        if s.kind == torch.export.graph_signature.InputKind.USER_INPUT
    ]
    return input_placeholders

  args = _get_inputs(exported)
  return [_to_aval(arg.meta) for arg in args]


@dataclasses.dataclass(frozen=True)
class AotOutputPlan:
  """Flat FX-to-MLIR output index, layout, and alias mapping for AOT packaging.

  Attributes:
    output_indices: Parallel to flattened FX outputs; each entry is the
      deduplicated MLIR output index (`int`), or `None` for `None` or
      passthrough outputs.
    expected_layouts: `(shape, stride, storage_offset)` layout metadata for each
      deduplicated MLIR output tensor in `result_tensors`.
    output_layouts: Per-FX-output `(shape, stride, storage_offset)` preserving
      shared-storage view shapes/strides when `preserve_output_aliases=True`, or
      `None` to fall back to `expected_layouts`.
    output_dtypes: Per-FX-output `torch.dtype` overrides when
      `preserve_output_aliases=True`, or `None`.
    output_is_shared_base_view: Per-FX-output flags indicating whether the
      output is a view over a shared MLIR output base buffer.
    output_input_alias: Per-FX-output index into `mapped_args` when the output
      aliases a user input storage buffer directly, or `None`.
    output_alias_errors: Per-FX-output error strings explaining unsupported
      alias configurations (e.g., cross-dtype or lazy conj/neg shared views).
  """

  output_indices: tuple[int | None, ...]
  expected_layouts: tuple[tuple[tuple[int, ...], tuple[int, ...], int], ...]
  output_layouts: tuple[
      tuple[tuple[int, ...], tuple[int, ...], int] | None, ...
  ] = ()
  output_dtypes: tuple[torch.dtype | None, ...] = ()
  output_is_shared_base_view: tuple[bool, ...] = ()
  output_input_alias: tuple[int | None, ...] = ()
  output_alias_errors: tuple[str | None, ...] = ()


@dataclasses.dataclass(frozen=True)
class ExportedMlir:
  """The MLIR representation and compiled executable of an FX graph module.

  Attributes:
    module: The ContextedModule instance, or `None` when `is_noop` is `True` or
      if not built.
    executable: The loaded PJRT executable for live compilations, or `None` when
      `is_noop` is `True`, when returned by `trace_fx_to_mlir()`, or for offline
      deviceless compilations.
    mlir_result_tensors: A flattened list of tensors that the MLIR graph will
      actually produce as outputs.
    reconstruct_fx_outputs_fn: A function that takes the flattened MLIR outputs
      and reconstructs the original FX graph's output structure (e.g., restoring
      `None` values or nested tuples).
    updates_default_generator_state: Whether the MLIR module updates the default
      generator state. If so, one additional input tensor as the last argument
      is expected for the generator state tensor, and the one additional tensor
      as the last output is expected for the updated generator state tensor.
    is_noop: Whether the FX graph is a no-op (i.e. has no output tensors).
    dynamic_outputs: A sequence of booleans indicating whether each output
      tensor is dynamic.
    unique_output_indices: A sequence of original output indices corresponding
      to the deduplicated outputs.
    aot_output_plan: Flat FX-to-MLIR output index and layout plan for AOT
      packaging.
    serialized_executable: Serialized PJRT executable bytes for offline
      deviceless compilations, or None for live compilations.
    device_assignment: Flattened compiled device assignment for deviceless
      compilations, or None for live compilations.
    partition_world_ranks: Virtual world rank per partition for deviceless SPMD
      compilations (including the compiled component's virtual world ranks for
      subslices), or None otherwise.
    subslice_bounds: Compiled TPU subslice chip bounds `(x, y, z)` for
      deviceless subslice compilations, or None otherwise.
    compatibility: Compatibility metadata dictionary collected from the target
      topology for deviceless compilations, or None for live compilations.
    device_assignment_permutation_invariant: Whether the deviceless compiled
      module produces identical per-rank semantics under any bijection of
      partition indices.
  """

  module: tpu_torch_compile.ContextedModule | None
  executable: tpu_torch_compile.LoadedExecutableWithMetadata | None
  mlir_result_tensors: list[torch.Tensor]
  reconstruct_fx_outputs_fn: Callable[
      [Sequence[Any], Sequence[torch.Tensor]], Any
  ]
  updates_default_generator_state: bool
  is_noop: bool = False
  dynamic_outputs: Sequence[bool] | None = None
  unique_output_indices: Sequence[int] | None = None
  aot_output_plan: AotOutputPlan | None = None
  serialized_executable: bytes | None = None
  device_assignment: Sequence[int] | None = None
  partition_world_ranks: Sequence[int] | None = None
  subslice_bounds: Sequence[int] | None = None
  compatibility: Mapping[str, Any] | None = None
  device_assignment_permutation_invariant: bool = False

  def serialize_text(self, enable_debug_info: bool = False) -> str:
    """Returns the MLIR representation of the graph as text."""
    return tpu_torch_compile.serialize_mlir_text(
        self.module, enable_debug_info=enable_debug_info
    )

  def serialize_bytecode(self) -> bytes:
    """Returns the MLIR representation of the graph as bytecode."""
    return tpu_torch_compile.serialize_mlir_bytecode(self.module)

  def serialize_portable_artifact(self) -> bytes:
    """Returns the MLIR representation of the graph as a versioned portable artifact."""
    return tpu_torch_compile.serialize_mlir_portable_artifact(self.module)


# Dynamo roots module FQNs at the frame local or global that holds the module,
# e.g. `L['self']` or `G['model']`. Un-inlined container indexing in Dynamo uses
# bracket syntax (e.g. `layers[0]` or `submodules['block']`).
_DYNAMO_SELF_ROOT_RE = re.compile(r"^[LG]\[['\"]self['\"]\]\.?")
_DYNAMO_ROOT_RE = re.compile(r"^[LG]\[['\"]([^'\"]+)['\"]\]")
_SUBSCRIPT_RE = re.compile(r"\[['\"]?([^'\"\]]+)['\"]?\]")


def _module_scope_entries(node: torch.fx.Node) -> Sequence[tuple[str, str]]:
  """Returns the `nn_module_stack` keys and name scopes of a node's modules.

  Args:
    node: The FX node.

  Returns:
    A `(key, scope)` pair per enclosing module from outer to inner, where
    `scope` is formatted as described in `_extract_node_name_scopes`, and `key`
    identifies the module call (e.g. Dynamo suffixes the keys of repeated calls
    of a module with `@<n>`).
  """
  nn_stack = node.meta.get("nn_module_stack") or node.meta.get(
      "fwd_nn_module_stack"
  )
  if not isinstance(nn_stack, Mapping):
    return []

  entries: list[tuple[str, str]] = []
  prev_path = ""
  for key, value in nn_stack.items():
    if not isinstance(value, tuple) or len(value) < 2:
      continue
    fqn, mod_cls = value[0], value[1]
    # Make Dynamo FQNs relative to the compiled module like torch.export FQNs,
    # e.g. `L['self'].layers.0` to `layers.0` when compiling the module, and
    # `L['model'].layers.0` to `model.layers.0` when compiling a function that
    # takes the module as its `model` argument.
    path = _DYNAMO_SELF_ROOT_RE.sub("", str(fqn))
    path = _DYNAMO_ROOT_RE.sub(r"\1", path)
    path = _SUBSCRIPT_RE.sub(r".\1", path).lstrip(".")
    # Skip the root module (`""` in torch.export or `L['self']` in Dynamo) and
    # duplicate entries for the same module instance (e.g. `@1` stack keys).
    if not path or path == prev_path:
      continue
    rel_path = path.removeprefix(prev_path + ".") if prev_path else path
    prev_path = path

    cls_name = (
        mod_cls
        if isinstance(mod_cls, str)
        else getattr(mod_cls, "__name__", str(mod_cls))
    )
    cls_name = cls_name.rsplit(".", 1)[-1]
    clean_name = rel_path.replace("/", "_")
    entries.append((str(key), f"{clean_name}[{cls_name}]"))
  return entries


def _extract_node_name_scopes(node: torch.fx.Node) -> Sequence[str]:
  """Extracts hierarchical module name scopes from FX node metadata.

  Args:
    node: The FX node, whose `nn_module_stack` (or `fwd_nn_module_stack` for
      backward nodes) metadata lists its enclosing modules.

  Returns:
    One scope per enclosing module from outer to inner, each formatted as the
    module path relative to its parent module followed by the module class
    name, e.g. `["layers.0[TransformerBlock]", "attn[Attention]"]`. The root
    module is omitted so that ops directly in it stay unscoped.
  """
  return [scope for _, scope in _module_scope_entries(node)]


class EagerLikeFxInterpreter(torch.fx.Interpreter):
  """Interpreter for TorchTPU.

  Interprets each node in the FX graph using the eager plugin with some
  additional setup so that torch.compile and torch.export produce similar MLIR
  to torch eager.
  """

  def __init__(
      self,
      module: torch.fx.GraphModule,
      *,
      remap_device: torch.device | None = None,
  ):
    """Initializes the interpreter for `module`.

    Args:
      module: The `torch.fx.GraphModule` to interpret.
      remap_device: Optional target device used to rewrite `"cpu"` and `"meta"`
        `torch.device` arguments (and force `pin_memory=False`) on
        `call_function` nodes during deviceless FX tracing. When `None`, node
        device arguments are left unchanged.
    """
    super().__init__(module)
    self.state_dict = module.state_dict()
    self._remap_device = remap_device
    self._name_scopes = named_scope.compute_graph_name_scopes(
        module.graph, _module_scope_entries
    )

  def _remap_device_arg(self, val: Any) -> Any:
    if isinstance(val, torch.device) and val.type in ("cpu", "meta"):
      return self._remap_device
    return val

  def fetch_args_kwargs_from_env(
      self, n: torch.fx.Node
  ) -> tuple[tuple[Any, ...], dict[str, Any]]:
    args, kwargs = super().fetch_args_kwargs_from_env(n)
    if self._remap_device is not None and n.op == "call_function":
      args = pytree.tree_map(self._remap_device_arg, args)
      kwargs = pytree.tree_map(self._remap_device_arg, kwargs)
      if kwargs.get("pin_memory") is True:
        kwargs = {**kwargs, "pin_memory": False}
    return args, kwargs

  def _set_func_code_to_node_source_locations(self, func, node):
    """Update the function's code locations to the node's source locations.

    Overwrite the function's code locations to the node's source locations
    so that this node original source info appears on the python stack,
    making compiled/exported source locations resemble eager's source locations.
    """
    if not node.stack_trace:
      return

    # Note: This uses internal APIs and may break in the future.
    try:
      pt_trace = torch.fx.graph._parse_stack_trace(node.stack_trace)
      if pt_trace is None:
        # We will catch if something changes and this fails with unittests
        return

      # Overwrite function with node's source location info.
      # This is fairly unsafe, but it will set the python __code__ object that
      # is used in the captured stack trace to the node's source location, so it
      # will appear more like we were eagerly evaluating the function.
      func.__code__ = func.__code__.replace(
          co_filename=pt_trace.file,
          co_firstlineno=int(pt_trace.lineno),
          co_name=pt_trace.name,
      )
    except Exception as e:
      logging.warning("Failed to set func code to node source locations: %s", e)
    return

  @contextlib.contextmanager
  def _set_current_node(self, node: torch.fx.Node):
    """No-op override to prevent mutating process-global FX metadata.

    The base interpreter sets `torch.fx.traceback.current_meta`, which is a
    process-global dictionary. Overriding this prevents background compilation
    workers from corrupting autograd traceback state on the main thread.
    """
    yield

  def run_node(self, node) -> Any:
    """(Override) Run a single node in the FX graph, adding source locations."""

    def dispatch_fx_node(node):
      return super(EagerLikeFxInterpreter, self).run_node(node)

    self._set_func_code_to_node_source_locations(dispatch_fx_node, node)
    # Prefix the names of the node's ops with its module and named scopes.
    tpu_torch_compile.push_name_scopes(list(self._name_scopes.get(node, ())))
    try:
      return dispatch_fx_node(node)
    finally:
      tpu_torch_compile.pop_name_scopes()


def exported_to_mlir(
    exported: torch.export.ExportedProgram,
) -> ExportedMlir:
  """Converts a `torch.export.ExportedProgram` into its MLIR representation.

  This function serves as a high-level wrapper around `fx_to_mlir` for exported
  models. It extracts the FX graph, sample arguments, and lifted states
  (parameters, buffers, and constants) from the `ExportedProgram`, moves them
  to an available XLA device, and then generates the corresponding MLIR.

  An XLA device must be initialized before calling this function.

  Args:
    exported: The `torch.export.ExportedProgram` to convert.

  Returns:
    An `ExportedMlir` object containing the MLIR representation of the graph and
    FX output reconstruction information.
  """

  sample_args = _extract_sample_arguments(exported)
  _, state = _extract_states_from_exported_program(exported)

  args = state + sample_args
  args = [tpu_torch_compile.placeholder_like(arg) for arg in args]

  device = torch.accelerator.current_accelerator()
  to_xla = lambda x: x.to(device)
  args = pytree.tree_map_only(torch.Tensor, to_xla, args)
  module = exported.graph_module.to(device)

  return fx_to_mlir(module, args=args)


@dataclasses.dataclass(frozen=True)
class _DedupedTensorOutput:
  tensor_idx: int


@dataclasses.dataclass(frozen=True)
class _NonTensorPassthrough:
  input_idx: int


@dataclasses.dataclass(frozen=True)
class _TensorLayout:
  dtype: torch.dtype
  shape: torch.Size
  stride: tuple[int, ...]
  storage_offset: int


def _map_unused_fake_inputs_to_outputs(
    gm: torch.fx.GraphModule,
) -> Mapping[int, int]:
  """Maps indices of fake inputs that are directly passed through to outputs.

  This function inspects the given `GraphModule` to find "placeholder" nodes
  (inputs) that are also present in the output tuple. Specifically, it looks
  for `FakeScriptObject` instances that are passed from input to output without
  any intervening operations. This is useful for identifying outputs that don't
  correspond to actual computation results but are just forwarded inputs.

  Args:
    gm: The `torch.fx.GraphModule` to analyze.

  Returns:
    A dictionary mapping the index of an output in the flattened output tuple
    to the index of the corresponding input placeholder.
  """
  placeholders = list(enumerate(gm.graph.find_nodes(op="placeholder")))
  (graph_output_node,) = gm.graph.find_nodes(op="output")

  flattened_output_args, _ = pytree.tree_flatten(graph_output_node.args[0])
  output_nodes = list(enumerate(flattened_output_args))
  output_to_input_map = dict()

  for input_idx, input_node in placeholders:
    # TODO(aarfaian): Consider handling things beyond FakeScriptObject.
    if not isinstance(
        input_node.meta.get("val"),
        # pylint: disable-next=protected-access
        torch._library.fake_class_registry.FakeScriptObject,
    ):
      continue

    for output_idx, output_node in output_nodes:
      if input_node != output_node:
        continue

      output_to_input_map[output_idx] = input_idx

  return output_to_input_map


@dataclasses.dataclass(frozen=True)
class _TensorDedupeKey:
  """A key for deduplicating tensors based on their data and view layout.

  Two tensors are considered equivalent if and only if they are the same view of
  the same underlying buffer. The data_ptr encodes the buffer (and the storage
  offset, redundantly), and the layout encodes the view's interpretation of the
  buffer.
  """

  data_ptr: int
  layout: _TensorLayout

  @classmethod
  def from_tensor(cls, tensor: torch.Tensor) -> "_TensorDedupeKey":
    return cls(
        data_ptr=tensor.data_ptr(),
        layout=_TensorLayout(
            dtype=tensor.dtype,
            shape=tensor.shape,
            stride=tensor.stride(),
            storage_offset=tensor.storage_offset(),
        ),
    )


def _process_fx_outputs(
    gm: torch.fx.GraphModule,
    outputs: Any,
    dynamic_outputs: Sequence[bool] | None = None,
    *,
    mapped_args: Sequence[Any] | None = None,
    preserve_output_aliases: bool = False,
) -> tuple[
    list[torch.Tensor],
    tpu_torch_compile.FxOutputReconstructor,
    list[bool],
    list[int],
    AotOutputPlan,
]:
  """Removes Nones, maps passthrough values, and dedups outputs.

  This is necessary because MLIR graphs do not support `None` values in the
  graph outputs, and we don't want to produce duplicate outputs for tensors that
  are the same.  Additionally, in some cases (e.g. DTensor) we will see some
  non-Tensor inputs that are passed through to the output tuple as well. This
  function filters `None` values, maps passthrough values, and reduces to unique
  tensors. It returns a tuple containing a list of result tensors and a function
  to reconstruct the original FX output structure.

  Args:
    gm: The original torch.fx.GraphModule instance.
    outputs: The outputs of the graph.
    dynamic_outputs: Optional sequence of booleans indicating dynamic outputs.
    mapped_args: Optional traced input arguments used to identify outputs that
      alias input storages when `preserve_output_aliases` is True.
    preserve_output_aliases: When True (used by AOT packaging), outputs that
      share an underlying base storage across distinct view layouts or alias an
      input storage emit the shared base buffer once and record view/alias
      provenance in `AotOutputPlan`.

  Returns:
    A 5-tuple `(result_tensors, reconstruct_fx_outputs_fn, dynamic_outputs,
    unique_output_indices, aot_output_plan)` containing the deduplicated MLIR
    output tensors, output reconstruction callable, per-output dynamism flags,
    unique output indices, and `AotOutputPlan` metadata.

  Raises:
    TypeError: If an element in the flattened outputs is not a `torch.Tensor`
      or `None`.
  """
  output_to_input_map = _map_unused_fake_inputs_to_outputs(gm)
  flat_outputs, spec = pytree.tree_flatten(outputs)
  deduped_outputs: list[torch.Tensor] = []
  expected_layouts: list[_TensorLayout] = []
  deduped_dynamic_outputs: list[bool] = []
  unique_output_indices: list[int] = []
  output_map: list[_DedupedTensorOutput | _NonTensorPassthrough | None] = []
  index_by_dedupe_key: dict[_TensorDedupeKey, int] = {}

  # Track shared-storage alias groups for AOT packaging.
  input_buf_to_arg_info: dict[Any, tuple[int, torch.dtype]] = {}
  shared_base_tensor_by_buf: dict[Any, torch.Tensor] = {}
  shared_base_mlir_idx_by_buf: dict[Any, int] = {}
  alias_error_by_buf: dict[Any, str] = {}
  if preserve_output_aliases:
    if mapped_args is not None:
      for arg_idx, arg in enumerate(mapped_args):
        if isinstance(arg, torch.Tensor):
          arg_buf = tpu_torch_compile.base_buffer(arg)
          if arg_buf is not None and arg_buf not in input_buf_to_arg_info:
            input_buf_to_arg_info[arg_buf] = (arg_idx, arg.dtype)

    indices_by_buf: dict[Any, list[int]] = {}
    for idx, item in enumerate(flat_outputs):
      if isinstance(item, torch.Tensor):
        buf = tpu_torch_compile.base_buffer(item)
        if buf is not None:
          indices_by_buf.setdefault(buf, []).append(idx)

    for buf, idxs in indices_by_buf.items():
      distinct_views = {
          (
              flat_outputs[i].dtype,
              tuple(flat_outputs[i].shape),
              tuple(flat_outputs[i].stride()),
              flat_outputs[i].storage_offset(),
              flat_outputs[i].is_conj(),
              flat_outputs[i].is_neg(),
          )
          for i in idxs
      }
      aliases_input = buf in input_buf_to_arg_info
      if len(distinct_views) <= 1 and not aliases_input:
        continue
      base_t = tpu_torch_compile.base_tensor(flat_outputs[idxs[0]])
      if base_t is None:
        alias_error_by_buf[buf] = (
            "unable to resolve base storage for shared-storage output alias"
        )
        continue
      err_msg: str | None = None
      for i in idxs:
        it = flat_outputs[i]
        if it.is_conj() or it.is_neg():
          err_msg = (
              "shared-storage output alias with lazy conjugate or negative"
              " view bit is not supported for AOT packaging"
          )
          break
        if it.dtype != base_t.dtype or (
            aliases_input and it.dtype != input_buf_to_arg_info[buf][1]
        ):
          err_msg = (
              "cross-dtype shared-storage output alias is not supported for"
              " AOT packaging"
          )
          break
        if (
            base_t.dtype == torch.float4_e2m1fn_x2
            and not tpu_torch_compile.can_restride_contiguous_metadata_only(
                it.dtype, list(it.shape), list(it.stride()), it.storage_offset()
            )
        ):
          err_msg = (
              "non-contiguous or offset float4_e2m1fn_x2 user output layout is"
              " not supported for AOT packaging"
          )
          break
      if err_msg is not None:
        alias_error_by_buf[buf] = err_msg
      else:
        shared_base_tensor_by_buf[buf] = base_t

  output_layouts: list[tuple[tuple[int, ...], tuple[int, ...], int] | None] = []
  output_dtypes: list[torch.dtype | None] = []
  output_is_shared_base_view: list[bool] = []
  output_input_alias: list[int | None] = []
  output_alias_errors: list[str | None] = []

  for idx, item in enumerate(flat_outputs):
    if item is None:
      output_map.append(None)
      output_layouts.append(None)
      output_dtypes.append(None)
      output_is_shared_base_view.append(False)
      output_input_alias.append(None)
      output_alias_errors.append(None)
    elif isinstance(item, torch.Tensor):
      buf = (
          tpu_torch_compile.base_buffer(item)
          if preserve_output_aliases
          else None
      )
      output_layouts.append(
          (tuple(item.shape), tuple(item.stride()), item.storage_offset())
      )
      output_dtypes.append(item.dtype)
      output_input_alias.append(
          input_buf_to_arg_info[buf][0]
          if buf is not None and buf in input_buf_to_arg_info
          else None
      )
      output_alias_errors.append(
          alias_error_by_buf.get(buf) if buf is not None else None
      )
      if buf is not None and buf in shared_base_tensor_by_buf:
        if buf not in shared_base_mlir_idx_by_buf:
          base_t = shared_base_tensor_by_buf[buf]
          base_layout = _TensorLayout(
              dtype=base_t.dtype,
              shape=base_t.shape,
              stride=base_t.stride(),
              storage_offset=base_t.storage_offset(),
          )
          shared_base_mlir_idx_by_buf[buf] = len(deduped_outputs)
          deduped_outputs.append(base_t)
          expected_layouts.append(base_layout)
          unique_output_indices.append(idx)
          is_dyn = (
              dynamic_outputs[idx]
              if dynamic_outputs is not None and idx < len(dynamic_outputs)
              else False
          )
          deduped_dynamic_outputs.append(is_dyn)
        output_map.append(
            _DedupedTensorOutput(shared_base_mlir_idx_by_buf[buf])
        )
        output_is_shared_base_view.append(True)
      else:
        key = _TensorDedupeKey.from_tensor(item)
        if key not in index_by_dedupe_key:
          index_by_dedupe_key[key] = len(deduped_outputs)
          deduped_outputs.append(item)
          expected_layouts.append(key.layout)
          unique_output_indices.append(idx)
          is_dyn = (
              dynamic_outputs[idx]
              if dynamic_outputs is not None and idx < len(dynamic_outputs)
              else False
          )
          deduped_dynamic_outputs.append(is_dyn)
        output_map.append(_DedupedTensorOutput(index_by_dedupe_key[key]))
        output_is_shared_base_view.append(False)
    elif idx in output_to_input_map:
      output_map.append(_NonTensorPassthrough(output_to_input_map[idx]))
      output_layouts.append(None)
      output_dtypes.append(None)
      output_is_shared_base_view.append(False)
      output_input_alias.append(None)
      output_alias_errors.append(None)
    else:
      raise TypeError(
          "Expected FX graph output to be a Tensor, None, or FakeScriptObject"
          f" but got {item}"
      )

  aot_output_plan = AotOutputPlan(
      output_indices=tuple(
          entry.tensor_idx if isinstance(entry, _DedupedTensorOutput) else None
          for entry in output_map
      ),
      expected_layouts=tuple(
          (tuple(layout.shape), tuple(layout.stride), layout.storage_offset)
          for layout in expected_layouts
      ),
      output_layouts=tuple(output_layouts),
      output_dtypes=tuple(output_dtypes),
      output_is_shared_base_view=tuple(output_is_shared_base_view),
      output_input_alias=tuple(output_input_alias),
      output_alias_errors=tuple(output_alias_errors),
  )
  return (
      deduped_outputs,
      tpu_torch_compile.FxOutputReconstructor(
          output_map,
          expected_layouts,
          spec,
          deduped_dynamic_outputs,
      ),
      deduped_dynamic_outputs,
      unique_output_indices,
      aot_output_plan,
  )


@annotations.forbid_in_torch_compile(
    "A compiled graph already has MLIR debug locations for each op from the FX "
    "graph."
)
@contextlib.contextmanager
def enable_tracebacks(value: bool | None = True):
  """A context manager that overrides whether enabling MLIR tracebacks."""

  # Push the new state.
  tpu_torch_compile.push_enable_tracebacks(value)
  try:
    yield
  finally:
    # Guarantee the state is restored even if Python code raises an exception.
    tpu_torch_compile.pop_enable_tracebacks()


@contextlib.contextmanager
def _isolated_fx_name_scopes():
  """Isolates fx_to_mlir from ambient eager name scopes on the caller thread."""
  tpu_torch_compile.push_name_scopes([])
  try:
    yield
  finally:
    tpu_torch_compile.pop_name_scopes()


def _snapshot_tensor_input(
    x: Any,
) -> tuple[Any, torch.Size, tuple[int, ...], int] | None:
  if not isinstance(x, torch.Tensor):
    return None
  return (
      tpu_torch_compile.base_buffer(x),
      x.shape,
      x.stride(),
      x.storage_offset(),
  )


def _covers_full_tensor(returned: torch.Tensor, target: torch.Tensor) -> bool:
  """Returns True if `returned` aliases and covers all bytes of `target`."""
  if (
      returned.untyped_storage() != target.untyped_storage()
      or tpu_torch_compile.base_buffer(returned)
      != tpu_torch_compile.base_buffer(target)
      or returned.storage_offset() != target.storage_offset()
      or returned.nbytes != target.nbytes
  ):
    return False
  if returned.shape == target.shape and returned.stride() == target.stride():
    return True
  return returned.is_contiguous() and target.is_contiguous()


def _append_mutated_input_write_backs(
    mapped_args: Sequence[Any],
    inputs_before: Sequence[
        tuple[Any, torch.Size, tuple[int, ...], int] | None
    ],
    result_tensors: list[torch.Tensor],
    reconstruct_fx_outputs_fn: Any,
    *,
    donated_inputs: Sequence[int] | None,
    has_dynamic_shapes: bool,
) -> Any:
  """Appends mutated input values to `result_tensors` and wires write-back."""
  donated_set = set(donated_inputs) if donated_inputs else set()
  mutated_inputs, new_values = [], []
  tensor_idx = 0
  for i, (x, before) in enumerate(zip(mapped_args, inputs_before, strict=True)):
    if before is None:
      continue
    current_tensor_idx = tensor_idx
    tensor_idx += 1
    if _snapshot_tensor_input(x) == before:
      continue
    if current_tensor_idx in donated_set and any(
        _covers_full_tensor(t, x) for t in result_tensors
    ):
      # Donated inputs already returned in full by the graph (e.g.
      # SingleTraceTrainer) transfer ownership to the returned output;
      # appending a second output would double HBM.
      continue
    shape = before[1]
    if x.shape != shape:
      if [d for d in x.shape if d != 1] != [d for d in shape if d != 1]:
        logging.warning(
            "In-place write to graph input %d is dropped: it changed"
            " the input's shape from %s to %s, which write-back cannot"
            " copy.",
            i,
            list(shape),
            list(x.shape),
        )
        continue
      x = x.reshape(shape)
    mutated_inputs.append(i)
    new_values.append(x)
  if mutated_inputs and has_dynamic_shapes:
    logging.warning(
        "In-place writes to graph inputs %s are dropped: write-back"
        " is not supported with dynamic shapes.",
        mutated_inputs,
    )
    return reconstruct_fx_outputs_fn
  if not mutated_inputs:
    return reconstruct_fx_outputs_fn
  output_start = len(result_tensors)
  result_tensors.extend(new_values)
  write_back_pairs = [
      (input_idx, output_start + offset)
      for offset, input_idx in enumerate(mutated_inputs)
  ]
  return reconstruct_fx_outputs_fn.with_write_back_inputs(write_back_pairs)


def has_dense_non_overlapping_strides(
    sizes: Sequence[int], strides: Sequence[int]
) -> bool:
  """Returns whether `strides` permute a contiguous layout for `sizes`.

  Returns `False` when `sizes` and `strides` differ in length, any dimension
  has `size <= 0`, or any stride is negative. Size-1 dimensions with
  non-negative strides are ignored.
  """
  if len(sizes) != len(strides):
    return False
  active = []
  for size, stride in zip(sizes, strides, strict=True):
    if size <= 0 or stride < 0:
      return False
    if size > 1:
      active.append((stride, size))
  active.sort()
  span = 1
  for stride, size in active:
    if stride != span:
      return False
    span *= size
  return True


def _can_restore_strides(tensor: torch.Tensor, strides: Sequence[int]) -> bool:
  """Returns whether `force_strides` can safely restore `strides`."""
  return (
      tensor.numel() > 0
      and tensor.dtype != torch.float4_e2m1fn_x2
      and has_dense_non_overlapping_strides(tensor.shape, strides)
  )


def effective_traced_strides(tensor: torch.Tensor) -> tuple[int, ...] | None:
  """Returns dense non-overlapping strides to restore during tracing.

  Args:
    tensor: Operand tensor whose strides are inspected.

  Returns:
    The tensor's strides when it is non-empty, non-contiguous, not packed
    `torch.float4_e2m1fn_x2`, and has dense non-overlapping strides; otherwise
    `None` so the traced placeholder stays contiguous.
  """
  strides = tensor.stride()
  if tensor.is_contiguous() or not _can_restore_strides(tensor, strides):
    return None
  return strides


def _apply_arg_strides(
    mapped_args: Sequence[Any],
    arg_strides: Sequence[Sequence[int] | None],
) -> Sequence[Any]:
  """Restores dense non-overlapping strides on cloned tracing tensor inputs."""
  strided_args = []
  for arg, strides in zip(mapped_args, arg_strides, strict=True):
    if (
        isinstance(arg, torch.Tensor)
        and strides is not None
        and tuple(strides) != arg.stride()
        and _can_restore_strides(arg, strides)
    ):
      strided = tpu_torch_compile.force_strides(arg, list(strides), 0)
      if arg.requires_grad and not strided.requires_grad:
        strided.requires_grad_(True)
        if torch.is_grad_enabled():
          # Preserve dense strides while restoring a non-leaf grad_fn so
          # in-place ops during FX tracing do not reject leaf writes.
          strided = strided.clone()
      arg = strided
    strided_args.append(arg)
  return strided_args


@dataclasses.dataclass(frozen=True)
class _TracedFxGraph:
  """Traced FX graph inputs, outputs, and reconstruction metadata."""

  argument_tensors: list[torch.Tensor]
  result_tensors: list[torch.Tensor]
  internal_layouts: list[Any]
  reconstruct_fx_outputs_fn: Callable[
      [Sequence[Any], Sequence[torch.Tensor]], Any
  ]
  updates_default_generator_state: bool
  is_noop: bool
  dynamic_outputs: Sequence[bool] | None
  unique_output_indices: Sequence[int] | None
  aot_output_plan: AotOutputPlan | None = None


def _trace_fx_graph(
    module: torch.fx.GraphModule,
    args: Sequence[Any],
    *,
    deviceless: bool = False,
    argument_layouts: (
        Sequence[
            tuple[Sequence[int], Sequence[Sequence[int]], int] | Sequence[int]
        ]
        | None
    ) = None,
    dynamic_outputs: Sequence[bool] | None = None,
    donated_inputs: Sequence[int] | None = None,
    write_back_mutated_inputs: bool = False,
    use_stablehlo_bounds: bool = False,
    arg_strides: Sequence[Sequence[int] | None] | None = None,
    preserve_output_aliases: bool = False,
) -> _TracedFxGraph:
  """Traces `module` under `_fx_to_mlir_lock` and returns deferred tensors.

  Args:
    module: The `torch.fx.GraphModule` to trace.
    args: Flattened positional arguments (tensors, generators, and scalars)
      passed to the interpreter.
    deviceless: Whether to trace inside `deviceless_tracing()` with a
      placeholder default RNG generator instead of querying a live TPU runtime.
    argument_layouts: Optional sequence of forced per-tensor input layouts
      matching the tensor arguments in `args`. When `None`, no custom input
      layouts are applied.
    dynamic_outputs: Optional sequence of per-output booleans marking which
      outputs have dynamic shapes. When `None`, outputs default to static
      (`False`) unless inferred otherwise via `use_stablehlo_bounds`.
    donated_inputs: Optional sequence of input tensor indices eligible for
      buffer donation when tracking mutated inputs. When `None`, no input
      buffers are donated.
    write_back_mutated_inputs: Whether in-place mutations to inputs are appended
      to `result_tensors` and restored by `reconstruct_fx_outputs_fn`.
    use_stablehlo_bounds: Whether dynamic shape bounds are enabled for the
      traced region.
    arg_strides: Optional per-arg strides applied to cloned tensor inputs
      (offset 0) while keeping MLIR `@main` args contiguous; `None` entries,
      empty tensors, packed `float4_e2m1fn_x2` tensors, and non-dense or
      overlapping strides leave the corresponding argument unchanged.
    preserve_output_aliases: When True, preserves shared-storage output alias
      and view metadata in `aot_output_plan` instead of folding all views.

  Returns:
    A `_TracedFxGraph` containing traced input/output tensors, normalized
    layouts, output reconstruction state, `aot_output_plan`, and RNG update
    metadata.
  """
  argument_tensors = [a for a in args if isinstance(a, torch.Tensor)]
  if argument_layouts is not None:
    assert len(argument_layouts) == len(argument_tensors), (
        f"argument_layouts size mismatch: expected {len(argument_tensors)},"
        f" got {len(argument_layouts)}"
    )
    internal_layouts = list(argument_layouts)
  else:
    internal_layouts = []

  with contextlib.ExitStack() as stack:
    stack.enter_context(_fx_to_mlir_lock)
    stack.enter_context(_isolated_fx_name_scopes())
    stack.enter_context(tpu_torch_compile.ExportModeGeneratorScope())
    if deviceless:
      stack.enter_context(
          execution_mode.set_eager_mode(EagerMode._INTERNAL_COMPILE_FX_GRAPH)
      )
      stack.enter_context(deviceless_tracing())

    argument_generators = [
        arg for arg in args if isinstance(arg, torch.Generator)
    ]
    if deviceless:
      default_export_gen = (
          tpu_torch_compile.make_export_mode_placeholder_generator(-1)
      )
      default_device_index = default_export_gen.device.index
      if default_device_index is None:
        default_device_index = 0
      export_mode_generators = {
          gen: tpu_torch_compile.make_export_mode_device_generator(gen)
          for gen in argument_generators
      }
      has_implicit_default_generator = True
      remap_device: torch.device | None = default_export_gen.device
      default_generator_key: Any = None
      export_mode_generators[default_generator_key] = default_export_gen
      traced_generators: list[Any] = [
          *argument_generators,
          default_generator_key,
      ]
    else:
      device = torch.accelerator.current_accelerator()
      device_module = getattr(torch, device.type)  # pyrefly: ignore[missing-attribute]
      default_device_index = device.index or 0  # pyrefly: ignore[missing-attribute]
      default_generator = device_module.default_generators[default_device_index]
      has_implicit_default_generator = (
          default_generator not in argument_generators
      )
      traced_generators = list(argument_generators)
      if has_implicit_default_generator:
        traced_generators.append(default_generator)
      export_mode_generators = {
          gen: tpu_torch_compile.make_export_mode_device_generator(gen)
          for gen in traced_generators
      }
      default_export_gen = export_mode_generators[default_generator]
      remap_device = None

    # Set export-mode override for the default generator.
    # `ExportModeGeneratorScope` on `stack` restores the prior overrides
    # (or clears them at top level) on normal return or exception.
    tpu_torch_compile.set_export_mode_default_device_generator(
        default_export_gen, default_device_index
    )

    # Include the state tensors from the export-mode generators in the
    # arguments for graph traversal, as these represent mutable RNG states
    # within the graph.
    for gen in traced_generators:
      argument_tensors.append(
          tpu_torch_compile.get_device_state_tensor(export_mode_generators[gen])
      )
      if internal_layouts:
        internal_layouts.append([])

    # We clone the args so that inplace updates do not overwrite the
    # placeholder args. These copies will be removed in the compiled code so
    # there is no performance impact.
    # Remove once b/491716758 is implemented.
    mapped_args: Sequence[Any] = [
        export_mode_generators[x]
        if isinstance(x, torch.Generator)
        else (x.clone() if isinstance(x, torch.Tensor) else x)
        for x in args
    ]
    if arg_strides is not None:
      mapped_args = _apply_arg_strides(mapped_args, arg_strides)
    inputs_before = (
        [_snapshot_tensor_input(x) for x in mapped_args]
        if write_back_mutated_inputs
        else []
    )
    with xprof_adapter.TraceMe("EagerLikeFxInterpreter.run"):
      fx_outputs = EagerLikeFxInterpreter(
          module, remap_device=remap_device
      ).run(*mapped_args)

    (
        result_tensors,
        reconstruct_fx_outputs_fn,
        deduped_dynamic_outputs,
        unique_output_indices,
        aot_output_plan,
    ) = _process_fx_outputs(
        module,
        fx_outputs,
        dynamic_outputs=dynamic_outputs,
        mapped_args=mapped_args,
        preserve_output_aliases=preserve_output_aliases,
    )

    if write_back_mutated_inputs:
      reconstruct_fx_outputs_fn = _append_mutated_input_write_backs(
          mapped_args,
          inputs_before,
          result_tensors,
          reconstruct_fx_outputs_fn,
          donated_inputs=donated_inputs,
          has_dynamic_shapes=(
              use_stablehlo_bounds or any(deduped_dynamic_outputs)
          ),
      )

    # Plumb the final state tensor as the last output of the graph so
    # that the updated RNG state can be returned from the executable and
    # persisted.
    result_tensors.extend(
        tpu_torch_compile.get_device_state_tensor(export_mode_generators[gen])
        for gen in traced_generators
    )

    # Check if the module updates the default generator state.
    if has_implicit_default_generator:
      begin_default_state_tensor = argument_tensors[-1]
      end_default_state_tensor = result_tensors[-1]
      updates_default_generator_state = (
          begin_default_state_tensor.data_ptr()
          != end_default_state_tensor.data_ptr()
      )
      if not updates_default_generator_state:
        if len(result_tensors) > 1:
          # Remove the default generator state tensor from the arguments
          # and outputs since it is not used.
          argument_tensors.pop()
          result_tensors.pop()
          if internal_layouts:
            internal_layouts.pop()
        else:
          # No RNG update and nothing to compute: this graph is a no-op.
          return _TracedFxGraph(
              argument_tensors=[],
              result_tensors=[],
              internal_layouts=[],
              reconstruct_fx_outputs_fn=reconstruct_fx_outputs_fn,
              updates_default_generator_state=False,
              is_noop=True,
              dynamic_outputs=[],
              unique_output_indices=[],
          )
    else:
      updates_default_generator_state = False

  return _TracedFxGraph(
      argument_tensors=argument_tensors,
      result_tensors=result_tensors,
      internal_layouts=internal_layouts,
      reconstruct_fx_outputs_fn=reconstruct_fx_outputs_fn,
      updates_default_generator_state=updates_default_generator_state,
      is_noop=False,
      dynamic_outputs=deduped_dynamic_outputs,
      unique_output_indices=unique_output_indices,
      aot_output_plan=aot_output_plan,
  )


# TODO(cnchan): change build_mlir_module default to False after migrating all
# test usages with the new traverse_and_compile API.
def fx_to_mlir(
    module: torch.fx.GraphModule,
    args: Sequence[Any],
    build_mlir_module: bool = True,
    use_stablehlo_bounds: bool = False,
    argument_layouts: (
        Sequence[
            tuple[Sequence[int], Sequence[Sequence[int]], int] | Sequence[int]
        ]
        | None
    ) = None,
    dynamic_outputs: Sequence[bool] | None = None,
    donated_inputs: Sequence[int] | None = None,
    module_name: str | None = None,
    write_back_mutated_inputs: bool = False,
    arg_strides: Sequence[Sequence[int] | None] | None = None,
    preserve_output_aliases: bool = False,
) -> ExportedMlir:
  """Converts an FX graph module to MLIR using TorchTPU's FX-tracing mode.

  This function traces the given FX graph module by running it with an
  EagerLikeFxInterpreter in compilation mode.
  (`EagerMode._INTERNAL_COMPILE_FX_GRAPH`).
  The resulting deferred graph is then converted to MLIR bytes.

  Args:
    module: The `torch.fx.GraphModule` to be converted to MLIR.
    args: A list of input arguments to trace the module. These will be run
      through an FX graph interpreter to identify the graph's output tensors.
    build_mlir_module: Whether to build and return the MLIR module in the
      result.
    use_stablehlo_bounds: Whether to use StableHLO bounds.
    argument_layouts: A list of forced layouts for input arguments.
    dynamic_outputs: A list of booleans indicating whether the corresponding
      output is dynamic.
    donated_inputs: A list of argument indices to donate.
    module_name: Optional custom identifier for the compiled region.
    write_back_mutated_inputs: Whether in-place writes to `args` become extra
      outputs that the returned reconstruct function copies back into the
      inputs. Otherwise, a write that no output reads is dropped.
    arg_strides: Optional per-arg strides applied to cloned tensor inputs
      (offset 0) while keeping MLIR `@main` args contiguous; `None` entries,
      empty tensors, packed `float4_e2m1fn_x2` tensors, and non-dense or
      overlapping strides leave the corresponding argument unchanged (contiguous
      for placeholder inputs).
    preserve_output_aliases: When True, records shared-storage output view and
      input-alias metadata in `ExportedMlir.aot_output_plan`.

  Returns:
    An `ExportedMlir` object containing the MLIR representation of the graph and
    FX output reconstruction information.
  """
  with (
      xprof_adapter.TraceMe("export.fx_to_mlir"),
      execution_mode.set_eager_mode(EagerMode._INTERNAL_COMPILE_FX_GRAPH),
  ):
    traced = _trace_fx_graph(
        module,
        args,
        deviceless=False,
        argument_layouts=argument_layouts,
        dynamic_outputs=dynamic_outputs,
        donated_inputs=donated_inputs,
        write_back_mutated_inputs=write_back_mutated_inputs,
        use_stablehlo_bounds=use_stablehlo_bounds,
        arg_strides=arg_strides,
        preserve_output_aliases=preserve_output_aliases,
    )
    if traced.is_noop:
      return ExportedMlir(
          module=None,
          executable=None,
          mlir_result_tensors=[],
          reconstruct_fx_outputs_fn=traced.reconstruct_fx_outputs_fn,
          updates_default_generator_state=False,
          is_noop=True,
          dynamic_outputs=[],
          unique_output_indices=[],
      )

    compile_result = tpu_torch_compile.traverse_and_compile(
        result_tensors=traced.result_tensors,
        argument_tensors=traced.argument_tensors,
        build_mlir_module=build_mlir_module,
        use_stablehlo_bounds=use_stablehlo_bounds,
        argument_layouts=traced.internal_layouts,
        donated_inputs=list(donated_inputs)
        if donated_inputs is not None
        else [],
        module_name=module_name,
    )

    return ExportedMlir(
        module=compile_result.module,
        executable=compile_result.executable,
        mlir_result_tensors=traced.result_tensors,
        reconstruct_fx_outputs_fn=traced.reconstruct_fx_outputs_fn,
        updates_default_generator_state=traced.updates_default_generator_state,
        dynamic_outputs=traced.dynamic_outputs,
        unique_output_indices=traced.unique_output_indices,
        aot_output_plan=traced.aot_output_plan,
    )


def trace_fx_to_mlir(
    module: torch.fx.GraphModule,
    args: Sequence[Any],
    use_stablehlo_bounds: bool = False,
    dynamic_outputs: Sequence[bool] | None = None,
    write_back_mutated_inputs: bool = False,
    arg_strides: Sequence[Sequence[int] | None] | None = None,
) -> ExportedMlir:
  """Traces an FX graph module into a StableHLO MLIR module without compiling.

  Unlike `fx_to_mlir`, this helper does not invoke PJRT compilation and inherits
  the active `deviceless_tracing()` context so nested higher-order subgraphs
  (such as `scan` and `invoke_subgraph`) can lower cleanly during offline
  traces without initializing TPU runtime state.

  Args:
    module: The `torch.fx.GraphModule` to trace and lower to MLIR.
    args: Input arguments (tensors, generators, and scalars) used to trace the
      module.
    use_stablehlo_bounds: Whether to emit StableHLO bounded dynamism attributes.
    dynamic_outputs: Optional per-output flags indicating dynamic output shapes;
      when `None`, all outputs are treated as static.
    write_back_mutated_inputs: Whether in-place writes to `args` become extra
      outputs that the returned reconstruct function copies back into the
      inputs. Otherwise, a write that no output reads is dropped.
    arg_strides: Optional per-arg strides applied to cloned tensor inputs
      (offset 0) while keeping MLIR `@main` args contiguous; when `None`, no
      custom input strides are forced. Within the sequence, `None` entries,
      empty tensors, packed `float4_e2m1fn_x2` tensors, and non-dense or
      overlapping strides leave the corresponding argument unchanged (contiguous
      for placeholder inputs).

  Returns:
    An `ExportedMlir` object containing the lowered StableHLO MLIR `module`
    (`None` when the graph is a no-op), `executable=None`, traced result
    tensors, `reconstruct_fx_outputs_fn`, and output metadata.
  """
  with (
      xprof_adapter.TraceMe("export.trace_fx_to_mlir"),
      execution_mode.set_eager_mode(EagerMode._INTERNAL_COMPILE_FX_GRAPH),
  ):
    traced = _trace_fx_graph(
        module,
        args,
        deviceless=is_deviceless_tracing(),
        dynamic_outputs=dynamic_outputs,
        write_back_mutated_inputs=write_back_mutated_inputs,
        use_stablehlo_bounds=use_stablehlo_bounds,
        arg_strides=arg_strides,
    )
    if traced.is_noop:
      return ExportedMlir(
          module=None,
          executable=None,
          mlir_result_tensors=[],
          reconstruct_fx_outputs_fn=traced.reconstruct_fx_outputs_fn,
          updates_default_generator_state=False,
          is_noop=True,
          dynamic_outputs=[],
          unique_output_indices=[],
      )
    mlir_module = tpu_torch_compile.build_mlir(
        result_tensors=traced.result_tensors,
        argument_tensors=traced.argument_tensors,
        use_stablehlo_bounds=use_stablehlo_bounds,
    )
    return ExportedMlir(
        module=mlir_module,
        executable=None,
        mlir_result_tensors=traced.result_tensors,
        reconstruct_fx_outputs_fn=traced.reconstruct_fx_outputs_fn,
        updates_default_generator_state=traced.updates_default_generator_state,
        dynamic_outputs=traced.dynamic_outputs,
        unique_output_indices=traced.unique_output_indices,
    )


def _remap_collective_group_arg(
    node: torch.fx.Node,
    public_to_private: Mapping[str, str],
) -> tuple[tuple[Any, ...], dict[str, Any]]:
  """Rewrites a collective node's group name to its trace-private alias."""
  args = node.args
  kwargs = dict(node.kwargs)
  located = process_group_utils.find_collective_group_arg(node)
  if located is None:
    return args, kwargs
  location, raw_group = located
  if not isinstance(raw_group, (str, int)):
    return args, kwargs
  private_name = public_to_private.get(str(raw_group))
  if private_name is None:
    return args, kwargs
  if isinstance(location, str):
    kwargs[location] = private_name
    return args, kwargs
  new_args = list(args)
  new_args[location] = private_name
  return tuple(new_args), kwargs


def _clone_module_tree_with_remapped_groups(
    module: torch.fx.GraphModule,
    public_to_private: Mapping[str, str],
) -> torch.fx.GraphModule:
  """Clones a GraphModule tree, rewriting collective nodes to private group names.

  Preserves `node.meta` (including `spmd_safe` annotations), tensors, buffers,
  and nested `GraphModule`s without deep-copying tensors or mutating `module`.
  """
  mod_memo: dict[int, torch.nn.Module] = {}
  gm_memo: dict[int, torch.fx.GraphModule] = {}

  def _clone_children(mod: torch.nn.Module) -> torch.nn.Module:
    shallow_root = copy.copy(mod)
    # pylint: disable=protected-access
    shallow_root._modules = {
        name: _clone_mod(child) if child is not None else None
        for name, child in mod._modules.items()
    }
    # pylint: enable=protected-access
    return shallow_root

  def _clone_graph_module(gm: torch.fx.GraphModule) -> torch.fx.GraphModule:
    mod_id = id(gm)
    if mod_id in gm_memo:
      return gm_memo[mod_id]
    shallow_root = _clone_children(gm)
    new_graph = torch.fx.Graph()
    new_graph._codegen = copy.copy(gm.graph._codegen)  # pylint: disable=protected-access
    value_remap: dict[torch.fx.Node, torch.fx.Node] = {}
    for node in gm.graph.nodes:
      new_node = new_graph.node_copy(node, lambda n: value_remap[n])
      value_remap[node] = new_node
      new_args, new_kwargs = _remap_collective_group_arg(
          new_node, public_to_private
      )
      if new_args != new_node.args or new_kwargs != new_node.kwargs:
        new_node.args = new_args
        new_node.kwargs = new_kwargs

    cloned_gm = torch.fx.GraphModule(shallow_root, new_graph)
    cloned_gm.meta = copy.copy(gm.meta)
    gm_memo[mod_id] = cloned_gm
    return cloned_gm

  def _clone_mod(mod: torch.nn.Module) -> torch.nn.Module:
    if isinstance(mod, torch.fx.GraphModule):
      return _clone_graph_module(mod)
    mod_id = id(mod)
    if mod_id in mod_memo:
      return mod_memo[mod_id]
    shallow_root = _clone_children(mod)
    mod_memo[mod_id] = shallow_root
    return shallow_root

  return _clone_graph_module(module)


def fx_to_mlir_deviceless(
    module: torch.fx.GraphModule,
    args: Sequence[Any],
    *,
    target_topology: str,
    build_mlir_module: bool = False,
    module_name: str | None = None,
    preserve_output_aliases: bool = False,
    deviceless_pg_specs: Sequence[
        tuple[str, Sequence[int], Sequence[Sequence[int]]]
    ] = (),
) -> ExportedMlir:
  """Traces `module` on TPU placeholders and compiles offline for `target_topology`.

  Args:
    module: The `torch.fx.GraphModule` to trace and compile offline.
    args: Input placeholder tensors and generators for tracing.
    target_topology: Target TPU topology string (e.g. `"TPU v5 lite:2x4"`).
    build_mlir_module: Whether to retain the built `ContextedModule` on the
      returned `ExportedMlir`.
    module_name: Optional custom identifier for the compiled MLIR module.
    preserve_output_aliases: Whether to preserve shared-storage output aliasing
      metadata on `ExportedMlir.aot_output_plan`.
    deviceless_pg_specs: Optional sequence of `(group_name, member_world_ranks,
      subgroup_partition)` tuples installed as trace-private process groups via
      `ScopedDevicelessProcessGroups` under `_fx_to_mlir_lock` during tracing.
      Collective nodes on a cloned FX copy are rewritten to those private names
      so public `c10d` process-group registrations and `module` remain
      untouched.

  Returns:
    An `ExportedMlir` containing the serialized PJRT executable, compatibility
    metadata, and FX output reconstruction information.
  """
  with (
      xprof_adapter.TraceMe("export.fx_to_mlir_deviceless"),
      execution_mode.set_eager_mode(EagerMode._INTERNAL_COMPILE_FX_GRAPH),
  ):
    with contextlib.ExitStack() as trace_stack:
      trace_stack.enter_context(_fx_to_mlir_lock)
      module_to_trace = module
      if deviceless_pg_specs:
        public_to_private = trace_stack.enter_context(
            tpu_torch_compile.ScopedDevicelessProcessGroups(
                target_topology, list(deviceless_pg_specs)
            )
        )
        if public_to_private:
          module_to_trace = _clone_module_tree_with_remapped_groups(
              module, public_to_private
          )
      traced = _trace_fx_graph(
          module_to_trace,
          args,
          deviceless=True,
          preserve_output_aliases=preserve_output_aliases,
      )
    if traced.is_noop:
      return ExportedMlir(
          module=None,
          executable=None,
          mlir_result_tensors=[],
          reconstruct_fx_outputs_fn=traced.reconstruct_fx_outputs_fn,
          updates_default_generator_state=False,
          is_noop=True,
          dynamic_outputs=[],
          unique_output_indices=[],
          serialized_executable=b"",
          device_assignment=[],
          partition_world_ranks=[],
          subslice_bounds=None,
          compatibility={},
      )

    compile_result = tpu_torch_compile.traverse_and_compile_deviceless(
        result_tensors=traced.result_tensors,
        argument_tensors=traced.argument_tensors,
        target_topology=target_topology,
        build_mlir_module=build_mlir_module,
        module_name=module_name,
    )

    return ExportedMlir(
        module=compile_result.module,
        executable=None,
        mlir_result_tensors=traced.result_tensors,
        reconstruct_fx_outputs_fn=traced.reconstruct_fx_outputs_fn,
        updates_default_generator_state=traced.updates_default_generator_state,
        dynamic_outputs=traced.dynamic_outputs,
        unique_output_indices=traced.unique_output_indices,
        aot_output_plan=traced.aot_output_plan,
        serialized_executable=bytes(compile_result.serialized_executable),
        device_assignment=list(compile_result.device_assignment),
        partition_world_ranks=list(compile_result.partition_world_ranks),
        subslice_bounds=(
            list(compile_result.subslice_bounds)
            if compile_result.subslice_bounds is not None
            else None
        ),
        compatibility=dict(compile_result.compatibility),
        device_assignment_permutation_invariant=bool(
            compile_result.device_assignment_permutation_invariant
        ),
    )
