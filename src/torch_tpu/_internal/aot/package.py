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

"""AOTInductor API- and `.pt2`-compatible compiler and packager for TorchTPU."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence, Set as AbstractSet
import ctypes
import dataclasses
import itertools
import json
import math
import operator
import os
import pathlib
import re
import shutil
import tempfile
from typing import Any

import sympy
import torch
import torch.distributed as dist
import torch.export
from torch.export import graph_signature
from torch.export.pt2_archive import _package
from torch.export.pt2_archive import _package_weights
import torch.utils._pytree as pytree
from torch.utils._sympy import solve
from torch_tpu._internal import errors as tt_errors
from torch_tpu._internal.compile import tpu_torch_compile
from torch_tpu._internal.distributed import collective_ops
from torch_tpu._internal.distributed import process_group_utils
from torch_tpu._internal.distributed import spmd_util
from torch_tpu._internal.distributed import tpu_distributed
from torch_tpu._internal.export import export
from torch_tpu._internal.utils import annotations
from torch_tpu._internal.utils import fx_utils

_MANIFEST_SCHEMA_VERSION = 1
_BLOB_ALIGNMENT = 64
_SPMD_PACKAGE_SEQ = itertools.count()
_ALLOWED_OPTIONS = frozenset({
    "compat_policy",
    "embed_stablehlo",
    "metadata",
    "shape_buckets",
    "target_topology",
    "unpacked",
    "weights_mode",
    "weights_path",
})
_ALLOWED_COMPAT_POLICIES = frozenset({
    "fail_closed",
    "recompile_from_stablehlo",
})
_ALLOWED_WEIGHTS_MODES = frozenset({
    "embedded",
    "external",
    "sharded",
})
_SUPPORTED_DTYPE_NAMES = frozenset({
    "bool",
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "float16",
    "bfloat16",
    "float32",
    "float64",
    "complex64",
    "complex128",
    "float8_e4m3fn",
    "float8_e5m2",
    "float8_e4m3fnuz",
    "float8_e5m2fnuz",
    "float8_e8m0fnu",
    "float4_e2m1fn_x2",
})
_TARGET_TOPOLOGY_RE = re.compile(
    r"^([a-zA-Z0-9_ ]+)[=_:]([0-9]+x[0-9]+(?:x[0-9]+){0,2})"
    r"(_twisted|_untwisted)?$"
)


@dataclasses.dataclass(frozen=True)
class _ParsedOptions:
  """Validated packaging options for `aot_compile_and_package`."""

  compat_policy: str
  embed_stablehlo: bool
  unpacked: bool
  weights_mode: str
  weights_path: str | None
  target_topology: str | None
  metadata: dict[str, str]
  shape_buckets: tuple[Any, ...] | None = None


@dataclasses.dataclass
class _ConstantEntry:
  """Metadata and CPU source tensor for a lifted constant/parameter/buffer."""

  name: str
  original_fqn: str
  kind: str
  dtype_str: str
  shape: list[int]
  tensor: torch.Tensor
  blob_offset: int = 0
  blob_nbytes: int = 0


def _align_up(value: int, alignment: int) -> int:
  return ((value + alignment - 1) // alignment) * alignment


def _dtype_to_manifest_str(dtype: torch.dtype) -> str:
  name = str(dtype).removeprefix("torch.")
  if name not in _SUPPORTED_DTYPE_NAMES:
    raise tt_errors.tt_error(
        TypeError,
        f"unsupported tensor dtype {tt_errors.to_string(dtype)} for AOT"
        " packaging",
    )
  return name


def _validate_model_name(model_name: Any) -> str:
  if (
      not isinstance(model_name, str)
      or not model_name
      or model_name == "."
      or "\0" in model_name
      or "/" in model_name
      or "\\" in model_name
      or ".." in model_name
  ):
    raise tt_errors.tt_error(
        ValueError,
        "expected model_name to be a non-empty identifier without path"
        f" separators, got {model_name!r}",
        is_user_message=True,
    )
  return model_name


def _validate_package_path(
    package_path: str | os.PathLike[str], unpacked: bool
) -> pathlib.Path:
  if not isinstance(package_path, (str, os.PathLike)):
    raise tt_errors.tt_error(
        TypeError,
        "expected package_path to be a str or os.PathLike, got"
        f" {tt_errors.to_string(type(package_path))}",
    )
  path_str = os.fspath(package_path)
  if not path_str:
    raise tt_errors.tt_error(
        ValueError, "expected package_path to be non-empty, got ''"
    )
  if not unpacked and not path_str.endswith(".pt2"):
    raise tt_errors.tt_error(
        ValueError,
        "expected package_path to end with '.pt2' when unpacked is False, got"
        f" {path_str!r}",
        is_user_message=True,
    )
  return pathlib.Path(path_str)


def _parse_options(options: Mapping[str, Any] | None) -> _ParsedOptions:
  if options is None:
    return _ParsedOptions(
        compat_policy="fail_closed",
        embed_stablehlo=False,
        unpacked=False,
        weights_mode="embedded",
        weights_path=None,
        target_topology=None,
        metadata={},
    )
  if not isinstance(options, Mapping):
    raise tt_errors.tt_error(
        TypeError,
        "expected options to be a mapping or None, got"
        f" {tt_errors.to_string(type(options))}",
    )

  unknown_keys = set(options.keys()) - _ALLOWED_OPTIONS
  if unknown_keys:
    raise tt_errors.tt_error(
        ValueError,
        f"unsupported AOT packaging options: {', '.join(sorted(unknown_keys))}",
        is_user_message=True,
    )

  compat_policy = options.get("compat_policy", "fail_closed")
  if (
      not isinstance(compat_policy, str)
      or compat_policy not in _ALLOWED_COMPAT_POLICIES
  ):
    raise tt_errors.tt_error(
        ValueError,
        "expected compat_policy to be 'fail_closed' or"
        f" 'recompile_from_stablehlo', got {compat_policy!r}",
        is_user_message=True,
    )

  default_embed = compat_policy == "recompile_from_stablehlo"
  embed_stablehlo = options.get("embed_stablehlo", default_embed)
  if not isinstance(embed_stablehlo, bool):
    raise tt_errors.tt_error(
        TypeError,
        "expected embed_stablehlo to be a bool, got"
        f" {tt_errors.to_string(type(embed_stablehlo))}",
    )
  if compat_policy == "recompile_from_stablehlo" and not embed_stablehlo:
    raise tt_errors.tt_error(
        ValueError,
        "compat_policy 'recompile_from_stablehlo' requires embed_stablehlo to"
        " be True",
    )

  unpacked = options.get("unpacked", False)
  if not isinstance(unpacked, bool):
    raise tt_errors.tt_error(
        TypeError,
        "expected unpacked to be a bool, got"
        f" {tt_errors.to_string(type(unpacked))}",
    )
  weights_mode = options.get("weights_mode", "embedded")
  if (
      not isinstance(weights_mode, str)
      or weights_mode not in _ALLOWED_WEIGHTS_MODES
  ):
    raise tt_errors.tt_error(
        ValueError,
        "expected weights_mode to be 'embedded', 'external', or 'sharded',"
        f" got {weights_mode!r}",
        is_user_message=True,
    )
  if weights_mode == "sharded" and not unpacked:
    raise tt_errors.tt_error(
        ValueError,
        "weights_mode 'sharded' requires unpacked to be True",
    )

  raw_weights_path = options.get("weights_path")
  weights_path_str: str | None = None
  if raw_weights_path is not None:
    if weights_mode != "external":
      raise tt_errors.tt_error(
          ValueError,
          "expected weights_path only when weights_mode is 'external', got"
          f" {weights_mode!r}",
      )
    if not isinstance(raw_weights_path, (str, os.PathLike)):
      raise tt_errors.tt_error(
          TypeError,
          "expected weights_path to be a str or os.PathLike, got"
          f" {tt_errors.to_string(type(raw_weights_path))}",
      )
    weights_path_str = os.fspath(raw_weights_path)
    if not weights_path_str:
      raise tt_errors.tt_error(
          ValueError, "expected weights_path to be non-empty, got ''"
      )

  raw_target_topology = options.get("target_topology", None)
  target_topology: str | None = None
  if raw_target_topology is not None:
    if not isinstance(raw_target_topology, str):
      raise tt_errors.tt_error(
          TypeError,
          "expected target_topology to be a str or None, got"
          f" {tt_errors.to_string(type(raw_target_topology))}",
      )
    if not raw_target_topology:
      raise tt_errors.tt_error(
          ValueError, "expected target_topology to be non-empty, got ''"
      )
    topo_match = _TARGET_TOPOLOGY_RE.fullmatch(raw_target_topology)
    if topo_match is None or any(
        int(dim) <= 0 for dim in topo_match.group(2).split("x")
    ):
      raise tt_errors.tt_error(
          ValueError,
          "expected target_topology to match '<platform>:<dims>' (e.g."
          " 'TPU v5 lite:1x1' or 'TPU v5 lite:2x4') with positive dimensions,"
          f" got {raw_target_topology!r}",
          is_user_message=True,
      )
    target_topology = raw_target_topology
    if weights_mode == "sharded":
      raise tt_errors.tt_error(
          ValueError,
          "weights_mode 'sharded' is not supported with deviceless"
          " target_topology; use 'external' or 'embedded'",
      )

  raw_metadata = options.get("metadata")
  if raw_metadata is None:
    raw_metadata = {}
  if not isinstance(raw_metadata, Mapping) or not all(
      isinstance(k, str) and isinstance(v, str) for k, v in raw_metadata.items()
  ):
    raise tt_errors.tt_error(
        TypeError,
        "expected metadata to be a mapping of string keys and string values,"
        f" got {tt_errors.to_string(type(raw_metadata))}",
    )

  raw_shape_buckets = options.get("shape_buckets", None)
  shape_buckets: tuple[Any, ...] | None = None
  if raw_shape_buckets is not None:
    if not isinstance(raw_shape_buckets, Sequence) or isinstance(
        raw_shape_buckets, (str, bytes, bytearray)
    ):
      raise tt_errors.tt_error(
          TypeError,
          "expected shape_buckets to be a sequence of bucket shapes or None,"
          f" got {tt_errors.to_string(type(raw_shape_buckets))}",
      )
    if not raw_shape_buckets:
      raise tt_errors.tt_error(
          ValueError, "expected shape_buckets to be non-empty, got []"
      )
    shape_buckets = tuple(raw_shape_buckets)

  return _ParsedOptions(
      compat_policy=compat_policy,
      embed_stablehlo=embed_stablehlo,
      unpacked=unpacked,
      weights_mode=weights_mode,
      weights_path=weights_path_str,
      target_topology=target_topology,
      metadata=dict(raw_metadata),
      shape_buckets=shape_buckets,
  )


_STORAGE_SENSITIVE_OP_NAMES = frozenset({
    "aten.as_strided.default",
    "aten.as_strided_copy.default",
    "aten.as_strided_scatter.default",
    "aten.as_strided_.default",
    "aten.as_strided",
    "aten.as_strided_copy",
    "aten.as_strided_scatter",
    "aten.as_strided_",
})


def _get_op_qualified_name(target: Any) -> str:
  if hasattr(target, "name"):
    name_attr = target.name
    if callable(name_attr):
      return str(name_attr()).replace("::", ".")
  return str(target)


def _is_alias_or_view_op(target: Any) -> bool:
  schema = getattr(target, "_schema", None)
  if schema is None:
    return False
  return any(ret.alias_info is not None for ret in schema.returns)


def _is_tensor_contiguous_zero_offset(tensor: torch.Tensor) -> bool:
  try:
    is_contig = bool(tensor.is_contiguous())
  except Exception:  # pylint: disable=broad-exception-caught
    # Symbolic shapes may not resolve contiguity directly; check strides/offset.
    is_contig = False
  try:
    offset = tensor.storage_offset()
    offset_zero = isinstance(offset, int) and offset == 0
  # Symbolic shapes can fail storage_offset() extraction; treat as unsafe.
  except Exception:  # pylint: disable=broad-exception-caught
    offset_zero = False
  return is_contig and offset_zero


def _collect_original_input_layout_info(
    exported_program: torch.export.ExportedProgram,
) -> tuple[dict[str, str], dict[str, int]]:
  """Returns `(noncontiguous_or_offset_labels, numels)` keyed by placeholder name.

  Also keys lifted targets by `target` FQN so metadata survives placeholder
  renaming during `run_decompositions({})`.
  """
  placeholder_by_name = {
      n.name: n for n in exported_program.graph.nodes if n.op == "placeholder"
  }
  noncontig_labels: dict[str, str] = {}
  numels: dict[str, int] = {}

  for spec in exported_program.graph_signature.input_specs:
    if not isinstance(spec.arg, graph_signature.TensorArgument):
      continue
    name = spec.arg.name
    node = placeholder_by_name.get(name)
    val = node.meta.get("val") if node is not None else None
    tensor_meta = node.meta.get("tensor_meta") if node is not None else None

    if spec.kind in (
        graph_signature.InputKind.PARAMETER,
        graph_signature.InputKind.BUFFER,
        graph_signature.InputKind.CONSTANT_TENSOR,
    ):
      if spec.target is None:
        continue
      tensor = _resolve_constant_tensor(
          exported_program, spec.kind, spec.target
      )
      label = f"lifted {spec.kind.name.lower()} {spec.target!r}"
      if all(
          isinstance(d, int) and not isinstance(d, bool) for d in tensor.shape
      ):
        n = math.prod(int(d) for d in tensor.shape)
        numels[name] = n
        numels[spec.target] = n
      is_bad = not _is_tensor_contiguous_zero_offset(tensor)
      if not is_bad and isinstance(val, torch.Tensor):
        is_bad = not _is_tensor_contiguous_zero_offset(val)
      if is_bad:
        noncontig_labels[name] = label
        noncontig_labels[spec.target] = label
    elif spec.kind == graph_signature.InputKind.USER_INPUT:
      label = f"user input {name!r}"
      if isinstance(val, torch.Tensor):
        if all(
            isinstance(d, int) and not isinstance(d, bool) for d in val.shape
        ):
          numels[name] = math.prod(int(d) for d in val.shape)
        if not _is_tensor_contiguous_zero_offset(val):
          noncontig_labels[name] = label
      elif tensor_meta is not None:
        shape = tensor_meta.shape
        stride = getattr(tensor_meta, "stride", None)
        if all(isinstance(d, int) and not isinstance(d, bool) for d in shape):
          numels[name] = math.prod(int(d) for d in shape)
        if stride is not None:
          expected = 1
          is_contig = True
          for d, s in zip(reversed(shape), reversed(stride)):
            if d > 1 and s != expected:
              is_contig = False
              break
            expected *= max(d, 1)
          if not is_contig:
            noncontig_labels[name] = label
  return noncontig_labels, numels


def _extract_as_strided_required_elements(
    node: torch.fx.Node,
) -> int | None:
  """Returns minimum storage elements required by `as_strided*`, or None if dynamic."""
  op_name = _get_op_qualified_name(node.target)
  is_scatter = "as_strided_scatter" in op_name
  size_idx = 2 if is_scatter else 1
  stride_idx = 3 if is_scatter else 2
  offset_idx = 4 if is_scatter else 3

  size_arg = (
      node.args[size_idx]
      if len(node.args) > size_idx
      else node.kwargs.get("size")
  )
  stride_arg = (
      node.args[stride_idx]
      if len(node.args) > stride_idx
      else node.kwargs.get("stride")
  )
  offset_arg = (
      node.args[offset_idx]
      if len(node.args) > offset_idx
      else node.kwargs.get("storage_offset")
  )
  if not isinstance(size_arg, (list, tuple)) or not isinstance(
      stride_arg, (list, tuple)
  ):
    return None
  if len(size_arg) != len(stride_arg):
    return None
  dims: list[int] = []
  for d in size_arg:
    if not isinstance(d, int) or isinstance(d, bool) or d < 0:
      return None
    dims.append(d)
  strides: list[int] = []
  for s in stride_arg:
    if not isinstance(s, int) or isinstance(s, bool) or s < 0:
      return None
    strides.append(s)
  if offset_arg is None:
    offset = 0
  elif isinstance(offset_arg, int) and not isinstance(offset_arg, bool):
    if offset_arg < 0:
      return -1
    offset = offset_arg
  else:
    return None
  if any(d == 0 for d in dims):
    return offset
  max_idx = offset
  for d, s in zip(dims, strides, strict=True):
    max_idx += (d - 1) * s
  return max_idx + 1


def _extract_hop_operands_for_submod(
    graph_module: torch.fx.GraphModule,
    node: torch.fx.Node,
    num_placeholders: int,
) -> list[Any]:
  """Extracts outer FX operand values corresponding to `submod` placeholders."""
  sub_gm_nodes: set[torch.fx.Node] = set()
  for arg in node.all_input_nodes:
    if arg.op != "get_attr" or not arg.target:
      continue
    try:
      if isinstance(
          graph_module.get_submodule(str(arg.target)), torch.fx.GraphModule
      ):
        sub_gm_nodes.add(arg)
    except AttributeError:
      continue

  last_gm_pos = -1
  for idx, arg in enumerate(node.args):
    if isinstance(arg, torch.fx.Node) and arg in sub_gm_nodes:
      last_gm_pos = idx
  trailing = node.args[last_gm_pos + 1 :]
  flattened: list[Any] = []
  for item in trailing:
    if isinstance(item, (tuple, list)):
      flattened.extend(item)
    elif not isinstance(item, str):
      flattened.append(item)
  if len(flattened) == num_placeholders:
    return flattened
  for item in reversed(trailing):
    if isinstance(item, (tuple, list)) and len(item) == num_placeholders:
      return list(item)
  return flattened


def _validate_no_unsupported_storage_sensitive_ops(
    graph_module: torch.fx.GraphModule,
    noncontig_labels: Mapping[str, str],
    placeholder_numels: Mapping[str, int],
    placeholder_labels: Mapping[str, str],
    placeholder_origins: Mapping[torch.fx.Node, AbstractSet[str]] | None = None,
) -> None:
  """Rejects storage-order-sensitive ops whose input layout cannot be preserved."""
  storage_origins: dict[torch.fx.Node, set[str]] = {}
  for node in graph_module.graph.nodes:
    if node.op == "placeholder":
      if placeholder_origins is not None:
        storage_origins[node] = set(placeholder_origins.get(node, ()))
      else:
        storage_origins[node] = {node.name}
      continue
    if node.op != "call_function":
      continue
    op_name = _get_op_qualified_name(node.target)
    if node.target is operator.getitem:
      if node.args and isinstance(node.args[0], torch.fx.Node):
        storage_origins[node] = set(storage_origins.get(node.args[0], set()))
      continue

    if op_name in _STORAGE_SENSITIVE_OP_NAMES:
      src_node = node.args[0] if node.args else None
      src_origins = (
          storage_origins.get(src_node, set())
          if isinstance(src_node, torch.fx.Node)
          else set()
      )
      for origin in sorted(src_origins):
        if origin in noncontig_labels:
          raise tt_errors.tt_error(
              ValueError,
              f"storage-sensitive op {op_name} on non-contiguous or"
              f" nonzero-offset {noncontig_labels[origin]} is not supported"
              " for AOT packaging",
              is_user_message=True,
          )
        req_elems = _extract_as_strided_required_elements(node)
        origin_numel = placeholder_numels.get(origin)
        if req_elems is not None and origin_numel is not None:
          if req_elems < 0 or req_elems > origin_numel:
            label = placeholder_labels.get(origin, f"input {origin!r}")
            raise tt_errors.tt_error(
                ValueError,
                f"storage-sensitive op {op_name} accesses storage outside"
                f" logical bounds of {label}, which is not supported for AOT"
                " packaging",
                is_user_message=True,
            )

    if _is_alias_or_view_op(node.target):
      propagated: set[str] = set()
      if node.args and isinstance(node.args[0], torch.fx.Node):
        propagated.update(storage_origins.get(node.args[0], set()))
      if propagated:
        storage_origins[node] = propagated

    # Propagate outer tensor origins onto subgraph placeholders across HOPs.
    for submod in fx_utils.get_subgraph_modules(graph_module, node):
      submod_phs = [n for n in submod.graph.nodes if n.op == "placeholder"]
      hop_operands = _extract_hop_operands_for_submod(
          graph_module, node, len(submod_phs)
      )
      submod_origins: dict[torch.fx.Node, AbstractSet[str]] = {
          ph: (
              set(storage_origins.get(op_val, set()))
              if isinstance(op_val, torch.fx.Node)
              else set()
          )
          for ph, op_val in zip(submod_phs, hop_operands)
      }
      _validate_no_unsupported_storage_sensitive_ops(
          submod,
          noncontig_labels,
          placeholder_numels,
          placeholder_labels,
          placeholder_origins=submod_origins,
      )


def _is_graph_fully_spmd_safe(graph_module: torch.fx.GraphModule) -> bool:
  """Returns whether all ops in `graph_module` have `@spmd_safe` metadata."""
  safe_ops, unsafe_ops = spmd_util.collect_spmd_safe_ops(graph_module)
  if safe_ops and unsafe_ops:
    examples = [f"{n.name}: {n.target}" for n in unsafe_ops[:3]]
    raise tt_errors.tt_error(
        ValueError,
        "graph is partially annotated with spmd_safe:"
        f" {len(unsafe_ops)} of {len(safe_ops) + len(unsafe_ops)} ops are not"
        f" spmd_safe, e.g. {examples}; decorate the whole exported function or"
        " forward method with @torch.tpu.distributed.spmd_safe",
        is_user_message=True,
    )
  return bool(safe_ops)


def _resolve_collective_group_from_node(
    node: torch.fx.Node, collective_op: Any
) -> tuple[str, int, list[int]]:
  """Extracts `(group_name, group_size, member_ranks)` from a collective node."""
  group = process_group_utils.extract_collective_group_arg(node, collective_op)
  if isinstance(group, dist.ProcessGroup):
    return (
        group.group_name,
        group.size(),
        list(dist.get_process_group_ranks(group)),
    )
  if isinstance(group, (str, int)):
    pg = process_group_utils.resolve_process_group(group)
    return pg.group_name, pg.size(), list(dist.get_process_group_ranks(pg))
  raise tt_errors.tt_error(  # ERROR_COV_INFEASIBLE=Exported c10d collectives encode group_name as str.
      ValueError,
      f"unsupported process group argument {group!r} in collective node {node}",
  )


def _extract_collective_groups(
    graph_module: torch.fx.GraphModule,
) -> tuple[bool, list[tuple[str, int, list[int]]]]:
  """Returns `(has_collectives, [(group_name, group_size, member_ranks), ...])`."""
  has_collectives = False
  groups_in_order: dict[str, tuple[int, list[int]]] = {}
  visited_modules: set[int] = set()

  def _visit_module(module: torch.fx.GraphModule) -> None:
    nonlocal has_collectives
    mod_id = id(module)
    if mod_id in visited_modules:
      return
    visited_modules.add(mod_id)
    for node in module.graph.nodes:
      if node.op == "call_module" and isinstance(node.target, str):
        submod = module.get_submodule(node.target)
        if isinstance(submod, torch.fx.GraphModule):
          _visit_module(submod)
        continue
      if node.op != "call_function":
        continue
      # Descend into referenced `get_attr` subgraphs (e.g. `cond`/`while_loop`)
      # at their execution point so collective order matches runtime order.
      for submod in fx_utils.get_subgraph_modules(module, node):
        _visit_module(submod)
      target = getattr(node.target, "overloadpacket", node.target)
      if not collective_ops.is_collective_op(target):
        continue
      has_collectives = True
      if not dist.is_initialized():
        raise tt_errors.tt_error(
            RuntimeError,
            "distributed process group must be initialized before AOT"
            " packaging a graph containing collectives",
        )
      group_name, group_size, member_ranks = (
          _resolve_collective_group_from_node(node, target)
      )
      groups_in_order.setdefault(group_name, (group_size, member_ranks))

  _visit_module(graph_module)
  for module in graph_module.modules():
    if isinstance(module, torch.fx.GraphModule):
      _visit_module(module)
  return has_collectives, [
      (name, size, ranks) for name, (size, ranks) in groups_in_order.items()
  ]


def _resolve_constant_tensor(
    exported_program: torch.export.ExportedProgram,
    kind: graph_signature.InputKind,
    target: str,
) -> torch.Tensor:
  if kind == graph_signature.InputKind.CONSTANT_TENSOR:
    return exported_program.tensor_constants[target]
  if target in exported_program.state_dict:
    return exported_program.state_dict[target]
  if target in exported_program.constants:
    return exported_program.constants[target]
  raise tt_errors.tt_error(  # ERROR_COV_INFEASIBLE=State key verified by torch.export.
      KeyError,
      f"missing lifted state {target!r} for input kind {kind.name}",
      is_user_message=True,
  )


def _extract_static_shape(raw_shape: Sequence[Any], label: str) -> list[int]:
  dims: list[int] = []
  for dim in raw_shape:
    if not isinstance(dim, int) or isinstance(dim, bool):
      raise tt_errors.tt_error(
          ValueError,
          f"expected static integer dimensions for {label!r}, got"
          f" {list(raw_shape)}",
          is_user_message=True,
      )
    dims.append(dim)
  return dims


def _input_kind_to_manifest_str(kind: graph_signature.InputKind) -> str:
  if kind == graph_signature.InputKind.PARAMETER:
    return "parameter"
  if kind == graph_signature.InputKind.BUFFER:
    return "buffer"
  return "constant_tensor"


def _plan_weights_blob(constants: Sequence[_ConstantEntry]) -> int:
  """Assigns 64-byte-aligned blob offsets/sizes without copying tensor data."""
  offset = 0
  has_bytes = False
  for entry in constants:
    offset = _align_up(offset, _BLOB_ALIGNMENT)
    entry.blob_offset = offset
    nbytes = entry.tensor.numel() * entry.tensor.element_size()
    entry.blob_nbytes = nbytes
    if nbytes > 0:
      has_bytes = True
      offset += nbytes
  if not has_bytes:
    return 0
  return _align_up(offset, _BLOB_ALIGNMENT)


def _write_weights_blob_file(
    blob_path: pathlib.Path,
    constants: Sequence[_ConstantEntry],
    total_size: int,
) -> None:
  """Streams aligned constant bytes directly to `blob_path` without Python copies."""
  with blob_path.open("wb") as f:
    written = 0
    for entry in constants:
      nbytes = entry.blob_nbytes
      if nbytes == 0:
        continue
      if entry.blob_offset > written:
        f.write(b"\x00" * (entry.blob_offset - written))
        written = entry.blob_offset
      t_cpu = entry.tensor.detach().to("cpu").resolve_conj().resolve_neg()
      if not t_cpu.is_contiguous() or t_cpu.storage_offset() != 0:
        t_cpu = t_cpu.clone(memory_format=torch.contiguous_format)
      raw_view = (ctypes.c_char * nbytes).from_address(t_cpu.data_ptr())
      f.write(raw_view)
      written += nbytes
    if total_size > written:
      f.write(b"\x00" * (total_size - written))


def _is_safe_relative_artifact_path(rel_path: str) -> bool:
  """Returns whether `rel_path` is a safe relative path within model dir."""
  if not rel_path or "\x00" in rel_path or "\\" in rel_path:
    return False
  posix = pathlib.PurePosixPath(rel_path)
  if posix.is_absolute():
    return False
  parts = posix.parts
  if not parts or parts == (".",) or ".." in parts:
    return False
  return True


def _is_path_within(child: pathlib.Path, parent: pathlib.Path) -> bool:
  try:
    child.relative_to(parent)
    return True
  except ValueError:
    return False


_MAX_SPMD_WORLD_SIZE = 65536


def _build_deviceless_subgroup_partition(
    member_world_ranks: Sequence[int], world_size: int
) -> list[list[int]]:
  """Tiles `member_world_ranks` into disjoint equal-sized subgroups."""
  members = list(member_world_ranks)
  group_size = len(members)
  if (
      group_size <= 0
      or len(set(members)) != group_size
      or any(r < 0 or r >= world_size for r in members)
  ):
    raise tt_errors.tt_error(  # ERROR_COV_INFEASIBLE=c10d validates group rank membership.
        ValueError,
        f"invalid process group members {members} for world_size {world_size}",
    )
  if world_size % group_size != 0:
    raise tt_errors.tt_error(
        ValueError,
        f"expected process group size to divide world_size ({world_size}), got"
        f" {group_size}",
    )
  if group_size == world_size:
    return [members]

  base = min(members)
  offsets = [r - base for r in members]
  assigned = [False] * world_size
  subgroups: list[list[int]] = [members]
  for r in members:
    assigned[r] = True
  can_tile = True
  for start in range(world_size):
    if assigned[start]:
      continue
    group = [start + off for off in offsets]
    if any(r < 0 or r >= world_size or assigned[r] for r in group):
      can_tile = False
      break
    for r in group:
      assigned[r] = True
    subgroups.append(group)
  if can_tile and all(assigned):
    return subgroups

  if group_size * 2 == world_size:
    remaining = [r for r in range(world_size) if not assigned[r]]
    return [members, remaining]

  raise tt_errors.tt_error(
      ValueError,
      f"cannot tile process group members {members} into disjoint subgroups"
      f" covering world_size {world_size}",
  )


def _is_non_string_sequence(value: Any) -> bool:
  return isinstance(value, Sequence) and not isinstance(
      value, (str, bytes, bytearray)
  )


def _parse_single_bucket_shape(raw_shape: Any) -> list[int]:
  if not _is_non_string_sequence(raw_shape):
    raise tt_errors.tt_error(
        TypeError,
        "expected each shape in shape_buckets to be a sequence of integers,"
        f" got {tt_errors.to_string(type(raw_shape))}",
    )
  dims: list[int] = []
  for dim in raw_shape:
    if isinstance(dim, bool) or not isinstance(dim, int):
      raise tt_errors.tt_error(
          TypeError,
          "expected integer dimensions in shape_buckets, got"
          f" {tt_errors.to_string(type(dim))}",
      )
    if dim < 0:
      raise tt_errors.tt_error(
          ValueError,
          f"expected shape_buckets dimension to be >= 0, got {dim}",
      )
    dims.append(int(dim))
  return dims


def _validate_bucket_shapes_against_constraints(
    bucket_shapes: Sequence[Sequence[int]],
    user_input_names: Sequence[str],
    user_input_raw_shapes: Sequence[Sequence[Any]],
    range_constraints: Mapping[Any, Any],
) -> None:
  """Validates concrete bucket shapes against exported program constraints."""
  unification_map: dict[Any, int] = {}
  deferred_sym_dims: list[tuple[str, int, Any, int]] = []
  for name, actual_shape, expected_shape in zip(
      user_input_names, bucket_shapes, user_input_raw_shapes, strict=True
  ):
    if len(actual_shape) != len(expected_shape):
      raise tt_errors.tt_error(
          ValueError,
          f"expected shape bucket input {name!r} to be {len(expected_shape)}D,"
          f" got {len(actual_shape)}D",
      )
    for dim_idx, (actual_dim, exp_dim) in enumerate(
        zip(actual_shape, expected_shape, strict=True)
    ):
      if (
          isinstance(exp_dim, torch.SymInt)
          and len(exp_dim.node.expr.free_symbols) == 1
      ):
        expr = exp_dim.node.expr
        symbol = next(iter(expr.free_symbols))
        if symbol in unification_map:
          existing_dim = expr.subs(unification_map)
          if existing_dim != actual_dim:
            raise tt_errors.tt_error(
                ValueError,
                f"expected shape bucket input {name!r} dim {dim_idx} to match"
                f" symbolic dim {existing_dim}, got {actual_dim}",
            )
        elif isinstance(expr, sympy.Symbol):
          unification_map[symbol] = actual_dim
        else:
          unconstrained_sym = sympy.Symbol(str(symbol), integer=True)
          unconstrained_expr = expr.subs(symbol, unconstrained_sym)
          solution = solve.try_solve(
              sympy.Eq(unconstrained_expr, actual_dim), unconstrained_sym
          )
          solved_val: Any = solution[1] if solution is not None else None
          if solved_val is None and expr.subs(symbol, 0) == actual_dim:
            solved_val = sympy.Integer(0)
          if (
              solved_val is None
              or not solved_val.is_integer
              or int(solved_val) < 0
          ):
            raise tt_errors.tt_error(
                ValueError,
                f"expected shape bucket input {name!r} dim {dim_idx} to"
                f" satisfy symbolic expression {expr}, got {actual_dim}",
            )
          unification_map[symbol] = int(solved_val)

        range_checks = (
            ((expr, actual_dim),)
            if expr == symbol
            else ((expr, actual_dim), (symbol, unification_map[symbol]))
        )
        for target_expr, target_val in range_checks:
          if target_expr not in range_constraints:
            continue
          vr = range_constraints[target_expr]
          if (
              isinstance(vr.lower, sympy.Integer)
              and int(vr.lower) > 2
              and target_val < int(vr.lower)
          ):
            min_bound = (
                vr.lower if target_expr == expr else expr.subs(symbol, vr.lower)
            )
            min_dim = (
                int(min_bound)
                if isinstance(min_bound, sympy.Integer)
                else int(vr.lower)
            )
            raise tt_errors.tt_error(
                ValueError,
                f"expected shape bucket input {name!r} dim {dim_idx} to be"
                f" >= {min_dim}, got {actual_dim}",
            )
          if isinstance(vr.upper, sympy.Integer) and target_val > int(vr.upper):
            max_bound = (
                vr.upper if target_expr == expr else expr.subs(symbol, vr.upper)
            )
            max_dim = (
                int(max_bound)
                if isinstance(max_bound, sympy.Integer)
                else int(vr.upper)
            )
            raise tt_errors.tt_error(
                ValueError,
                f"expected shape bucket input {name!r} dim {dim_idx} to be"
                f" <= {max_dim}, got {actual_dim}",
            )
      elif (
          isinstance(exp_dim, torch.SymInt) and not exp_dim.node.expr.is_number
      ):
        deferred_sym_dims.append((name, dim_idx, exp_dim.node.expr, actual_dim))
      elif actual_dim != int(exp_dim):
        raise tt_errors.tt_error(
            ValueError,
            f"expected shape bucket input {name!r} dim {dim_idx} to be"
            f" {int(exp_dim)}, got {actual_dim}",
        )

  # Never silently skip multi-symbol or unresolved symbolic dimensions: verify
  # them once single-symbol bindings are populated, or reject fail-closed.
  for name, dim_idx, expr, actual_dim in deferred_sym_dims:
    substituted = expr.subs(unification_map)
    if not isinstance(substituted, sympy.Integer):
      raise tt_errors.tt_error(  # ERROR_COV_INFEASIBLE=torch.export input dims have at most one free symbol.
          ValueError,
          f"cannot verify shape bucket input {name!r} dim {dim_idx} against"
          f" unresolved symbolic expression {expr}",
          is_user_message=True,
      )
    if int(substituted) != actual_dim:
      raise tt_errors.tt_error(  # ERROR_COV_INFEASIBLE=torch.export input dims have at most one free symbol.
          ValueError,
          f"expected shape bucket input {name!r} dim {dim_idx} to match"
          f" symbolic dim {int(substituted)}, got {actual_dim}",
      )

  # Also check any multi-symbol expressions present in `range_constraints`.
  for rc_expr, vr in range_constraints.items():
    if not isinstance(rc_expr, sympy.Basic) or len(rc_expr.free_symbols) <= 1:
      continue
    substituted = rc_expr.subs(unification_map)
    if not isinstance(substituted, sympy.Integer):
      raise tt_errors.tt_error(  # ERROR_COV_INFEASIBLE=Defensive guard for multi-symbol range_constraints keys.
          ValueError,
          "cannot verify shape bucket against unresolved range constraint"
          f" {rc_expr}",
          is_user_message=True,
      )
    val = int(substituted)
    if (
        isinstance(vr.lower, sympy.Integer)
        and int(vr.lower) > 2
        and val < int(vr.lower)
    ):
      raise tt_errors.tt_error(  # ERROR_COV_INFEASIBLE=Defensive guard for multi-symbol range_constraints keys.
          ValueError,
          f"shape bucket violates symbolic range constraint {rc_expr} >="
          f" {int(vr.lower)}, got {val}",
          is_user_message=True,
      )
    if isinstance(vr.upper, sympy.Integer) and val > int(vr.upper):
      raise tt_errors.tt_error(  # ERROR_COV_INFEASIBLE=Defensive guard for multi-symbol range_constraints keys.
          ValueError,
          f"shape bucket violates symbolic range constraint {rc_expr} <="
          f" {int(vr.upper)}, got {val}",
          is_user_message=True,
      )


def _build_export_guard_validator(
    orig_ep: torch.export.ExportedProgram,
    expected_num_user_inputs: int,
) -> Any | None:
  """Extracts the upstream `_guards_fn` from `orig_ep` before decomposition.

  Fails closed if `orig_ep` carries residual tracer guards (`_guards_code`)
  that cannot be evaluated on this PyTorch version or without `example_inputs`.

  Returns:
    The callable guard validator from `orig_ep.module(check_guards=True)` if
    `orig_ep.example_inputs` is present and matches `expected_num_user_inputs`,
    or `None` when no residual guards or evaluator exist.
  """
  raw_guards_code = getattr(orig_ep, "_guards_code", None)
  has_residual_guards = bool(raw_guards_code)
  guards_fn: Any | None = None
  if orig_ep.example_inputs is not None:
    try:
      unlifted = orig_ep.module(check_guards=True)
    # `module(check_guards=True)` can raise arbitrary FX/torch.export guard or
    # internal errors on incompatible/corrupted programs; translate to
    # ValueError when residual guards exist and fall back cleanly otherwise.
    except Exception as exc:  # pylint: disable=broad-exception-caught
      if has_residual_guards:
        raise tt_errors.tt_error(  # ERROR_COV_INFEASIBLE=Valid ExportedProgram.module(check_guards=True) only fails on corrupted internal state.
            ValueError,
            "failed to construct export guard validator for shape_buckets:"
            f" {exc}",
            is_user_message=True,
        ) from exc
      return None
    placeholders = unlifted.graph.find_nodes(op="placeholder")
    candidate = getattr(unlifted, "_guards_fn", None)
    if candidate is not None and len(placeholders) == expected_num_user_inputs:
      guards_fn = candidate
  if guards_fn is None and has_residual_guards:
    raise tt_errors.tt_error(
        ValueError,
        "cannot validate shape_buckets against residual export guards because"
        " ExportedProgram has no guard evaluator (missing example_inputs or"
        " incompatible placeholder signature)",
    )
  return guards_fn


def _validate_bucket_shapes_against_export_guards(
    guards_fn: Any | None,
    orig_ep: torch.export.ExportedProgram,
    bucket_shapes: Sequence[Sequence[int]],
    user_input_dtypes: Sequence[torch.dtype],
) -> None:
  """Evaluates `orig_ep` tracer/input guards on zero-allocation meta tensors."""
  if guards_fn is None:
    return
  meta_inputs = [
      torch.empty(shape, dtype=dtype, device="meta")
      for shape, dtype in zip(bucket_shapes, user_input_dtypes, strict=True)
  ]
  if orig_ep.call_spec.in_spec is not None:
    # Verify inputs reconstruct into the original exported call structure.
    pytree.tree_unflatten(meta_inputs, orig_ep.call_spec.in_spec)
  try:
    guards_fn(*meta_inputs)
  except (AssertionError, RuntimeError, ValueError) as exc:
    raise tt_errors.tt_error(
        ValueError,
        f"shape bucket {[list(s) for s in bucket_shapes]} violates exported"
        f" program guard: {exc}",
        is_user_message=True,
    ) from exc


def _normalize_shape_buckets(
    raw_buckets: Sequence[Any],
    user_input_names: Sequence[str],
    user_input_dtypes: Sequence[torch.dtype],
    user_input_raw_shapes: Sequence[Sequence[Any]],
    orig_ep: torch.export.ExportedProgram,
    range_constraints: Mapping[Any, Any],
) -> list[list[list[int]]]:
  """Normalizes and validates `shape_buckets` against exported constraints."""
  num_inputs = len(user_input_names)
  if num_inputs == 0:
    raise tt_errors.tt_error(
        ValueError, "shape_buckets requires at least one user input tensor"
    )
  guards_fn = _build_export_guard_validator(orig_ep, num_inputs)
  normalized: list[list[list[int]]] = []
  seen_signatures: set[tuple[tuple[int, ...], ...]] = set()
  for entry in raw_buckets:
    if not _is_non_string_sequence(entry):
      raise tt_errors.tt_error(
          TypeError,
          "expected each entry in shape_buckets to be a shape or sequence of"
          f" shapes, got {tt_errors.to_string(type(entry))}",
      )
    shapes_in_entry = (
        (entry,)
        if num_inputs == 1 and not (entry and _is_non_string_sequence(entry[0]))
        else entry
    )
    if len(shapes_in_entry) != num_inputs:
      raise tt_errors.tt_error(
          ValueError,
          f"expected {num_inputs} shape{'s' if num_inputs != 1 else ''} per"
          f" bucket, got {len(shapes_in_entry)}",
      )
    bucket_shapes = [_parse_single_bucket_shape(s) for s in shapes_in_entry]

    sig = tuple(tuple(s) for s in bucket_shapes)
    if sig in seen_signatures:
      raise tt_errors.tt_error(
          ValueError, f"duplicate shape bucket {bucket_shapes}"
      )
    seen_signatures.add(sig)

    _validate_bucket_shapes_against_constraints(
        bucket_shapes,
        user_input_names,
        user_input_raw_shapes,
        range_constraints,
    )
    _validate_bucket_shapes_against_export_guards(
        guards_fn,
        orig_ep,
        bucket_shapes,
        user_input_dtypes,
    )
    normalized.append(bucket_shapes)
  return normalized


def _collect_manifest_owned_files(manifest: Mapping[str, Any]) -> set[str]:
  """Returns validated relative filenames inside model dir owned by `manifest`."""
  owned: set[str] = {"tpu_manifest.json"}
  model_name = manifest.get("model_name")
  if isinstance(model_name, str) and model_name:
    for suffix in (".wrapper.so", ".wrapper_metadata.json"):
      candidate = f"{model_name}{suffix}"
      if _is_safe_relative_artifact_path(candidate):
        owned.add(candidate)
  for key in ("executable_file", "stablehlo_file", "weights_blob_file"):
    val = manifest.get(key)
    if isinstance(val, str) and _is_safe_relative_artifact_path(val):
      owned.add(val)

  def _add_spmd_files(spmd: Any) -> None:
    if not isinstance(spmd, Mapping):
      return
    tmpl = spmd.get("rank_weights_file_template")
    ws = spmd.get("world_size")
    if (
        isinstance(tmpl, str)
        and tmpl
        and "{rank}" in tmpl
        and isinstance(ws, int)
        and not isinstance(ws, bool)
        and 0 < ws <= _MAX_SPMD_WORLD_SIZE
    ):
      for r in range(ws):
        candidate = tmpl.replace("{rank}", str(r))
        if _is_safe_relative_artifact_path(candidate):
          owned.add(candidate)

  _add_spmd_files(manifest.get("spmd"))
  buckets = manifest.get("buckets")
  if isinstance(buckets, Sequence) and not isinstance(
      buckets, (str, bytes, bytearray)
  ):
    for bucket in buckets:
      if not isinstance(bucket, Mapping):
        continue
      for key in ("executable_file", "stablehlo_file"):
        val = bucket.get(key)
        if isinstance(val, str) and _is_safe_relative_artifact_path(val):
          owned.add(val)
      _add_spmd_files(bucket.get("spmd"))
  return owned


def _read_manifest_owned_files(model_dir: pathlib.Path) -> set[str]:
  """Reads owned filenames from an existing `tpu_manifest.json`, if present."""
  prev_manifest_path = model_dir / "tpu_manifest.json"
  if not prev_manifest_path.is_file():
    return set()
  try:
    prev_manifest = json.loads(prev_manifest_path.read_text())
    if isinstance(prev_manifest, Mapping):
      return _collect_manifest_owned_files(prev_manifest)
  except (OSError, json.JSONDecodeError):
    return set()
  return set()


def _validate_single_rank_output_paths(
    resolved_pkg_path: str,
    unpacked: bool,
    resolved_ext_weights_path: str,
) -> None:
  """Rejects collisions between a package destination and external weights."""
  if not resolved_ext_weights_path:
    return
  pkg_p = pathlib.Path(resolved_pkg_path)
  ext_p = pathlib.Path(resolved_ext_weights_path)
  if ext_p == pkg_p or (
      unpacked
      and (_is_path_within(ext_p, pkg_p) or _is_path_within(pkg_p, ext_p))
  ):
    raise tt_errors.tt_error(
        ValueError,
        f"external weights_path {resolved_ext_weights_path!r} collides with"
        f" package_path {resolved_pkg_path!r}; choose separate destinations",
        is_user_message=True,
    )


def _stage_external_weights_file(
    weights_out_path: pathlib.Path,
    constants: Sequence[_ConstantEntry],
    weights_blob_size: int,
) -> pathlib.Path:
  """Writes external weights to a sibling temp file for atomic commit."""
  weights_out_path.parent.mkdir(parents=True, exist_ok=True)
  fd, tmp_str = tempfile.mkstemp(
      prefix=f".{weights_out_path.name}.",
      suffix=".tmp",
      dir=weights_out_path.parent,
  )
  os.close(fd)
  tmp_path = pathlib.Path(tmp_str)
  try:
    _write_weights_blob_file(tmp_path, constants, weights_blob_size)
  except Exception:
    tmp_path.unlink(missing_ok=True)
    raise
  return tmp_path


def _commit_staged_unpacked_dir(
    staging_dir: pathlib.Path,
    model_dir: pathlib.Path,
    prev_owned: set[str],
    manifest: Mapping[str, Any],
) -> None:
  """Atomically swaps staged model files into `model_dir` and cleans stale ones."""
  model_dir.mkdir(parents=True, exist_ok=True)
  staged_manifest: pathlib.Path | None = None
  for entry in sorted(staging_dir.iterdir(), key=lambda p: p.name):
    if entry.name == "tpu_manifest.json":
      staged_manifest = entry
      continue
    os.replace(entry, model_dir / entry.name)
  if staged_manifest is not None:
    os.replace(staged_manifest, model_dir / staged_manifest.name)

  new_owned = _collect_manifest_owned_files(manifest)
  resolved_model_dir = model_dir.resolve()
  for obsolete_rel in prev_owned - new_owned:
    if not _is_safe_relative_artifact_path(obsolete_rel):
      continue
    target = (model_dir / obsolete_rel).resolve()
    if _is_path_within(target, resolved_model_dir):
      target.unlink(missing_ok=True)
  # Remove the now-empty staging directory before returning so peer ranks
  # scanning `out_path` after a commit barrier never race with cleanup.
  shutil.rmtree(staging_dir, ignore_errors=True)


def _stage_pt2_archive(
    out_path: pathlib.Path,
    validated_model_name: str,
    extra_artifacts: Mapping[str, bytes],
    embedded_constants: Sequence[_ConstantEntry] | None,
    embedded_weights_blob_size: int,
    manifest: dict[str, Any],
    wrapper_metadata: dict[str, str],
) -> tuple[pathlib.Path, pathlib.Path]:
  """Builds a `.pt2` archive into a sibling temp dir preserving archive stem."""
  out_path.parent.mkdir(parents=True, exist_ok=True)
  with tempfile.TemporaryDirectory() as tmp_dir:
    artifact_paths = _write_artifacts_to_dir(
        pathlib.Path(tmp_dir),
        validated_model_name,
        embedded_constants,
        embedded_weights_blob_size,
        manifest,
        wrapper_metadata,
        extra_artifacts=extra_artifacts,
    )
    aoti_artifact_paths: list[str | _package_weights.Weights] = list(
        artifact_paths
    )
    # Place the staged archive under a sibling temporary directory using the
    # final filename so PyTorch's `package_pt2` derives the expected internal
    # zip root prefix (`out_path.stem`) while `os.replace` stays atomic.
    tmp_zip_dir = pathlib.Path(
        tempfile.mkdtemp(prefix=f".{out_path.stem}.", dir=out_path.parent)
    )
    tmp_zip = tmp_zip_dir / out_path.name
    try:
      _package.package_pt2(
          str(tmp_zip),
          aoti_files={validated_model_name: aoti_artifact_paths},
      )
    except Exception:
      shutil.rmtree(tmp_zip_dir, ignore_errors=True)
      raise
    return tmp_zip_dir, tmp_zip


def _write_artifacts_to_dir(
    out_dir: pathlib.Path,
    model_name: str,
    constants: Sequence[_ConstantEntry] | None,
    weights_blob_size: int,
    manifest: dict[str, Any],
    wrapper_metadata: dict[str, str],
    extra_artifacts: Mapping[str, bytes] | None = None,
) -> list[str]:
  out_dir.mkdir(parents=True, exist_ok=True)
  artifact_paths: list[str] = []

  wrapper_so_path = out_dir / f"{model_name}.wrapper.so"
  wrapper_so_path.write_bytes(b"")
  artifact_paths.append(str(wrapper_so_path))

  wrapper_meta_path = out_dir / f"{model_name}.wrapper_metadata.json"
  wrapper_meta_path.write_text(json.dumps(wrapper_metadata, indent=2))
  artifact_paths.append(str(wrapper_meta_path))

  if extra_artifacts:
    for rel_name, payload in extra_artifacts.items():
      extra_path = out_dir / rel_name
      extra_path.parent.mkdir(parents=True, exist_ok=True)
      extra_path.write_bytes(payload)
      artifact_paths.append(str(extra_path))

  if constants is not None and weights_blob_size > 0:
    blob_path = out_dir / f"{model_name}_weights.blob"
    _write_weights_blob_file(blob_path, constants, weights_blob_size)
    artifact_paths.append(str(blob_path))

  manifest_path = out_dir / "tpu_manifest.json"
  manifest_path.write_text(json.dumps(manifest, indent=2))
  artifact_paths.append(str(manifest_path))

  return artifact_paths


def _publish_unpacked_generation(
    model_dir: pathlib.Path,
    model_name: str,
    extra_artifacts: Mapping[str, bytes],
    constants: Sequence[_ConstantEntry] | None,
    weights_blob_size: int,
    manifest: dict[str, Any],
    wrapper_metadata: dict[str, str],
) -> None:
  """Stages a complete unpacked model generation and swaps it into `model_dir`."""
  prev_owned = _read_manifest_owned_files(model_dir)
  model_dir.parent.mkdir(parents=True, exist_ok=True)
  staging_dir = pathlib.Path(
      tempfile.mkdtemp(prefix=f".{model_name}.staging.", dir=model_dir.parent)
  )
  try:
    _write_artifacts_to_dir(
        staging_dir,
        model_name,
        constants,
        weights_blob_size,
        manifest,
        wrapper_metadata,
        extra_artifacts=extra_artifacts,
    )
    _commit_staged_unpacked_dir(staging_dir, model_dir, prev_owned, manifest)
  finally:
    shutil.rmtree(staging_dir, ignore_errors=True)


@dataclasses.dataclass(frozen=True)
class _ExtractedSignatureInputs:
  constants: list[_ConstantEntry]
  fqn_to_constant_idx: dict[str, int]
  user_inputs: list[dict[str, Any]]
  user_input_dtypes: list[torch.dtype]
  user_input_raw_shapes: list[Any]
  user_input_name_to_idx: dict[str, int]
  arg_idx_to_user_input: dict[int, int]
  pjrt_inputs: list[dict[str, Any]]
  merged_noncontig_labels: dict[str, str]
  merged_numels: dict[str, int]
  placeholder_labels: dict[str, str]


def _exchange_spmd_phase(
    attempt_id: int,
    phase: str,
    local_record: Mapping[str, Any],
) -> list[dict[str, Any]]:
  """Exchanges per-rank status/payload records for `(attempt_id, phase)`."""
  rank = dist.get_rank()
  world_size = dist.get_world_size()
  store = dist.distributed_c10d._get_default_store()  # pylint: disable=protected-access
  key_prefix = f"torchtpu_aot_pkg:{attempt_id}:{phase}:"
  store.set(f"{key_prefix}{rank}", json.dumps(local_record))
  keys = [f"{key_prefix}{r}" for r in range(world_size)]
  raw_entries = [store.get(k) for k in keys]
  return [json.loads(raw.decode("utf-8")) for raw in raw_entries]


def _make_phase_error_record(
    rank: int, phase: str, exc: BaseException
) -> dict[str, Any]:
  msg = str(exc)
  if len(msg) > 1024:
    msg = msg[:1021] + "..."
  return {
      "ok": False,
      "rank": rank,
      "phase": phase,
      "exc_type": type(exc).__name__,
      "message": msg,
  }


def _check_phase_records(
    records: Sequence[Mapping[str, Any]],
    phase: str,
    local_exc: BaseException | None,
) -> None:
  """Re-raises `local_exc` or raises a peer-failure error from `records`."""
  if local_exc is not None:
    raise local_exc  # RAW_RAISE_OK=Re-raises exception captured from local phase.  # ERROR_COV_INFEASIBLE=Re-raises exception already stamped at its originating raise site.
  for rec in records:
    if not rec.get("ok", False):
      failed_rank = rec.get("rank")
      exc_type = rec.get("exc_type", "RuntimeError")
      msg = rec.get("message", "")
      raise tt_errors.tt_error(
          RuntimeError,
          f"peer rank {failed_rank} failed during AOT packaging phase"
          f" {phase!r} ({exc_type}): {msg}",
          is_user_message=True,
      )


@dataclasses.dataclass(frozen=True)
class _SpmdPlanCoordinationResult:
  """Cross-rank planning outputs decided before compilation."""

  all_same_package_path: bool
  check_symmetry: bool
  all_subgroups: list[list[list[int]]]


def _validate_spmd_coordination_paths(
    all_payloads: Sequence[Mapping[str, Any]],
    world_size: int,
) -> bool:
  """Validates shared vs distinct package and external weights paths."""
  unique_paths = {p["package_path"] for p in all_payloads}
  all_same_package_path = len(unique_paths) == 1
  if len(unique_paths) not in (1, world_size):
    raise tt_errors.tt_error(
        ValueError,
        "expected ranks to pass either one shared package_path or distinct"
        f" per-rank package_path values, got {len(unique_paths)} unique paths"
        f" across {world_size} ranks",
    )

  ext_weight_paths = [
      p["external_weights_path"]
      for p in all_payloads
      if p["external_weights_path"]
  ]
  if len(set(ext_weight_paths)) != len(ext_weight_paths):
    raise tt_errors.tt_error(
        ValueError,
        "expected distinct external weights_path per rank, got colliding paths"
        f" across {world_size} ranks; include '{{rank}}' in weights_path",
    )

  for ext_payload in all_payloads:
    ext_str = ext_payload["external_weights_path"]
    if not ext_str:
      continue
    ext_p = pathlib.Path(ext_str)
    for pkg_payload in all_payloads:
      pkg_str = pkg_payload["package_path"]
      pkg_p = pathlib.Path(pkg_str)
      pkg_unpacked = bool(pkg_payload["unpacked"])
      if ext_p == pkg_p or (
          pkg_unpacked
          and (_is_path_within(ext_p, pkg_p) or _is_path_within(pkg_p, ext_p))
      ):
        raise tt_errors.tt_error(
            ValueError,
            f"external weights_path {ext_str!r} on rank {ext_payload['rank']}"
            f" collides with package_path {pkg_str!r} on rank"
            f" {pkg_payload['rank']}; choose separate destinations",
            is_user_message=True,
        )
  return all_same_package_path


def _validate_spmd_plan_coordination(
    plan_payloads: Sequence[Mapping[str, Any]],
    group_entries: Sequence[tuple[str, int, list[int]]],
    world_size: int,
    *,
    weights_mode: str,
    has_collectives: bool,
) -> _SpmdPlanCoordinationResult:
  """Validates cross-rank paths, options, and process-group partitions."""
  all_same_package_path = _validate_spmd_coordination_paths(
      plan_payloads, world_size
  )
  ref = plan_payloads[0]
  any_collectives = has_collectives or any(
      bool(p["has_collectives"]) or bool(p["group_sizes"])
      for p in plan_payloads
  )
  check_symmetry = (
      any_collectives
      or any(p["weights_mode"] == "sharded" for p in plan_payloads)
      or all_same_package_path
  )
  if check_symmetry:
    for opt_field in (
        "weights_mode",
        "compat_policy",
        "embed_stablehlo",
        "unpacked",
        "model_name",
    ):
      opt_mismatches = [
          p["rank"] for p in plan_payloads if p[opt_field] != ref[opt_field]
      ]
      if opt_mismatches:
        raise tt_errors.tt_error(
            ValueError,
            f"symmetry mismatch for {opt_field} on ranks {opt_mismatches}"
            f" compared to rank 0 ({ref[opt_field]})",
            is_user_message=True,
        )

  unique_paths = {p["package_path"] for p in plan_payloads}
  if weights_mode == "sharded" and not all_same_package_path:
    raise tt_errors.tt_error(
        ValueError,
        "expected all ranks to pass the same shared package_path for"
        f" weights_mode 'sharded', got {sorted(unique_paths)}",
        is_user_message=True,
    )
  if weights_mode == "embedded" and all_same_package_path:
    raise tt_errors.tt_error(
        ValueError,
        "all ranks passed the same package_path with weights_mode='embedded',"
        " which cannot hold per-rank weights without overwriting; use"
        " weights_mode='sharded' with unpacked=True, weights_mode='external',"
        " or a per-rank package_path",
    )

  if not check_symmetry:
    return _SpmdPlanCoordinationResult(
        all_same_package_path=all_same_package_path,
        check_symmetry=False,
        all_subgroups=[],
    )

  bucket_mismatches = [
      p["rank"]
      for p in plan_payloads
      if p["bucket_shapes"] != ref["bucket_shapes"]
      or p["use_buckets"] != ref["use_buckets"]
  ]
  if bucket_mismatches:
    raise tt_errors.tt_error(
        ValueError,
        f"symmetry mismatch for shape_buckets on ranks {bucket_mismatches}"
        f" compared to rank 0 ({ref['bucket_shapes']})",
        is_user_message=True,
    )

  group_size_mismatches = [
      p["rank"] for p in plan_payloads if p["group_sizes"] != ref["group_sizes"]
  ]
  if group_size_mismatches:
    raise tt_errors.tt_error(
        ValueError,
        f"symmetry mismatch for group_sizes on ranks {group_size_mismatches}"
        f" compared to rank 0 ({ref['group_sizes']})",
    )

  all_subgroups: list[list[list[int]]] = []
  for idx, (_, group_size, _) in enumerate(group_entries):
    seen_subgroups: dict[tuple[int, ...], list[int]] = {}
    for p in plan_payloads:
      member_ranks = tuple(p["group_member_ranks"][idx])
      seen_subgroups.setdefault(member_ranks, list(member_ranks))
    subgroups = sorted(seen_subgroups.values(), key=lambda g: g[0])
    flat_ranks = list(itertools.chain.from_iterable(subgroups))
    if (
        len(subgroups) * group_size != world_size
        or len(flat_ranks) != world_size
        or set(flat_ranks) != set(range(world_size))
    ):
      raise tt_errors.tt_error(
          ValueError,
          f"symmetry mismatch for process group {idx} subgroups across ranks:"
          f" got {subgroups}",
      )
    all_subgroups.append(subgroups)

  return _SpmdPlanCoordinationResult(
      all_same_package_path=all_same_package_path,
      check_symmetry=True,
      all_subgroups=all_subgroups,
  )


def _validate_spmd_compile_symmetry(
    compile_payloads: Sequence[Mapping[str, Any]],
) -> None:
  """Verifies per-bucket executables, constant schema, and host contracts."""
  ref = compile_payloads[0]
  for shared_field in ("weights_blob_size", "constants_schema"):
    mismatched_ranks = [
        p["rank"]
        for p in compile_payloads
        if p[shared_field] != ref[shared_field]
    ]
    if mismatched_ranks:
      if shared_field == "constants_schema":
        ref_summary = ", ".join(
            f"{name} ({dtype} {shape})"
            for name, dtype, shape in ref[shared_field]
        )
      else:
        ref_summary = str(ref[shared_field])
      raise tt_errors.tt_error(
          ValueError,
          f"symmetry mismatch for {shared_field} on ranks {mismatched_ranks}"
          f" compared to rank 0 ({ref_summary})",
          is_user_message=True,
      )

  ref_shared_contract = ref["shared_host_contract"]
  for contract_field in (
      "in_spec",
      "out_spec",
      "constants",
      "wrapper_metadata",
      "compatibility",
  ):
    mismatched_ranks = [
        p["rank"]
        for p in compile_payloads
        if p["shared_host_contract"][contract_field]
        != ref_shared_contract[contract_field]
    ]
    if mismatched_ranks:
      raise tt_errors.tt_error(
          ValueError,
          f"symmetry mismatch for host contract field {contract_field!r} on"
          f" ranks {mismatched_ranks} compared to rank 0",
          is_user_message=True,
      )

  num_buckets = len(ref["buckets"])
  for b_idx in range(num_buckets):
    ref_b = ref["buckets"][b_idx]
    uid_mismatches = [
        p["rank"]
        for p in compile_payloads
        if p["buckets"][b_idx]["exec_uid"] != ref_b["exec_uid"]
    ]
    if uid_mismatches:
      raise tt_errors.tt_error(
          RuntimeError,
          "executable symmetry check failed: ranks"
          f" {uid_mismatches} compiled a different PJRT executable than rank 0"
          f" (unique_identifier={ref_b['exec_uid']!r})",
          is_user_message=True,
      )

    for field in ("num_partitions", "is_subslice", "subslice_bounds"):
      mismatched_ranks = [
          p["rank"]
          for p in compile_payloads
          if p["buckets"][b_idx][field] != ref_b[field]
      ]
      if mismatched_ranks:
        raise tt_errors.tt_error(  # ERROR_COV_INFEASIBLE=Identical exec_uid already guarantees matching partition and subslice metadata.
            ValueError,
            f"symmetry mismatch for {field} on ranks {mismatched_ranks}"
            f" compared to rank 0 ({ref_b[field]})",
            is_user_message=True,
        )

    ref_b_contract = ref_b["host_contract"]
    for contract_field in (
        "updates_default_generator_state",
        "mlir_output_count",
        "user_inputs",
        "pjrt_inputs",
        "buffer_mutations",
        "user_input_mutations",
        "user_outputs",
    ):
      mismatched_ranks = [
          p["rank"]
          for p in compile_payloads
          if p["buckets"][b_idx]["host_contract"][contract_field]
          != ref_b_contract[contract_field]
      ]
      if mismatched_ranks:
        raise tt_errors.tt_error(
            ValueError,
            f"symmetry mismatch for host contract field {contract_field!r} on"
            f" ranks {mismatched_ranks} compared to rank 0",
            is_user_message=True,
        )


def _compute_spmd_partition_mappings(
    all_payloads: Sequence[Mapping[str, Any]],
    all_subgroups: Sequence[Sequence[Sequence[int]]],
    *,
    has_collectives: bool,
    subslice_bounds: Sequence[int] | None,
    exec_da: Sequence[int] | None,
    num_partitions: int,
    world_size: int,
) -> tuple[list[int], list[list[int]], list[list[list[int]]]]:
  """Computes partition-to-rank and partition-replica-group mappings."""
  dev_to_rank = {
      int(p["global_device_id"]): int(p["rank"]) for p in all_payloads
  }
  partition_world_ranks: list[int] = []
  component_partition_world_ranks: list[list[int]] = []
  all_partition_replica_groups: list[list[list[int]]] = []
  if has_collectives and subslice_bounds is None:
    if (
        exec_da is None
        or len(exec_da) != world_size
        or not all(int(d) in dev_to_rank for d in exec_da)
    ):
      raise tt_errors.tt_error(  # ERROR_COV_INFEASIBLE=Live full-world collectives always carry a complete device assignment.
          RuntimeError,
          "failed to construct complete full-world partition-to-rank mapping"
          f" for {world_size} ranks",
      )
    partition_world_ranks = [dev_to_rank[int(d)] for d in exec_da]
    if len(set(partition_world_ranks)) != world_size:
      raise tt_errors.tt_error(  # ERROR_COV_INFEASIBLE=PJRT device assignments contain distinct device IDs.
          RuntimeError,
          "failed to construct bijective full-world partition-to-rank mapping"
          f" for {world_size} ranks",
      )
    rank_to_part = {r: idx for idx, r in enumerate(partition_world_ranks)}
    for subgroups in all_subgroups:
      all_partition_replica_groups.append(
          sorted(
              ([rank_to_part[r] for r in g] for g in subgroups),
              key=lambda g: g[0],
          )
      )
  elif has_collectives and subslice_bounds is not None:
    seen_comps: dict[tuple[int, ...], list[int]] = {}
    for p in all_payloads:
      p_loaded_da = p.get("loaded_da")
      if (
          p_loaded_da is not None
          and len(p_loaded_da) == num_partitions
          and all(int(d) in dev_to_rank for d in p_loaded_da)
      ):
        comp_ranks = [dev_to_rank[int(d)] for d in p_loaded_da]
        seen_comps.setdefault(tuple(sorted(comp_ranks)), comp_ranks)
    comps = sorted(seen_comps.values(), key=min)
    flat_comp_ranks = list(itertools.chain.from_iterable(comps))
    if (
        len(comps) * num_partitions != world_size
        or len(flat_comp_ranks) != world_size
        or set(flat_comp_ranks) != set(range(world_size))
    ):
      raise tt_errors.tt_error(  # ERROR_COV_INFEASIBLE=All live sub-mesh executables record resolved_device_assignment.
          RuntimeError,
          "failed to construct complete sub-mesh component partition mapping"
          f" for {num_partitions} partitions across {world_size} ranks",
      )
    component_partition_world_ranks = comps
    ref_rank_to_part = {r: idx for idx, r in enumerate(comps[0])}
    for idx, subgroups in enumerate(all_subgroups):
      part_groups = sorted(
          (
              [ref_rank_to_part[r] for r in g]
              for g in subgroups
              if g[0] in ref_rank_to_part
              and all(r in ref_rank_to_part for r in g)
          ),
          key=lambda g: g[0],
      )
      flat_part = list(itertools.chain.from_iterable(part_groups))
      if (
          not part_groups
          or len(flat_part) != num_partitions
          or set(flat_part) != set(range(num_partitions))
      ):
        raise tt_errors.tt_error(  # ERROR_COV_INFEASIBLE=Sub-mesh collectives stay within each component.
            RuntimeError,
            "failed to construct complete sub-mesh partition replica groups"
            f" for process group {idx} across {num_partitions} partitions",
        )
      all_partition_replica_groups.append(part_groups)
  return (
      partition_world_ranks,
      component_partition_world_ranks,
      all_partition_replica_groups,
  )


@dataclasses.dataclass
class _LocalPackagingPlan:
  """Pre-compilation local plan built from an `ExportedProgram`."""

  validated_model_name: str
  parsed_opts: _ParsedOptions
  out_path: pathlib.Path
  decomposed_ep: torch.export.ExportedProgram
  is_fully_spmd_safe: bool
  has_collectives: bool
  group_entries: list[tuple[str, int, list[int]]]
  constants: list[_ConstantEntry]
  fqn_to_constant_idx: dict[str, int]
  user_inputs: list[dict[str, Any]]
  user_input_dtypes: list[torch.dtype]
  user_input_name_to_idx: dict[str, int]
  arg_idx_to_user_input: dict[int, int]
  pjrt_inputs: list[dict[str, Any]]
  use_buckets: bool
  bucket_shape_list: list[list[list[int]]]
  weights_blob_size: int
  resolved_pkg_path: str
  resolved_ext_weights_path: str
  deviceless_pg_specs: list[tuple[str, list[int], list[list[int]]]]


def _extract_signature_inputs(
    exported_program: torch.export.ExportedProgram,
    orig_noncontig_labels: Mapping[str, str],
    orig_numels: Mapping[str, int],
    post_noncontig_labels: Mapping[str, str],
    post_numels: Mapping[str, int],
    *,
    materialize_weights: bool = True,
) -> _ExtractedSignatureInputs:
  """Extracts lifted constants, user inputs, and input specs from signature."""
  signature = exported_program.graph_signature
  placeholder_by_name = {
      n.name: n for n in exported_program.graph.nodes if n.op == "placeholder"
  }

  constants: list[_ConstantEntry] = []
  fqn_to_constant_idx: dict[str, int] = {}
  user_inputs: list[dict[str, Any]] = []
  user_input_dtypes: list[torch.dtype] = []
  user_input_raw_shapes: list[Any] = []
  user_input_name_to_idx: dict[str, int] = {}
  arg_idx_to_user_input: dict[int, int] = {}
  pjrt_inputs: list[dict[str, Any]] = []
  merged_noncontig_labels: dict[str, str] = {}
  merged_numels: dict[str, int] = {}
  placeholder_labels: dict[str, str] = {}

  for arg_idx, spec in enumerate(signature.input_specs):
    if spec.kind in (
        graph_signature.InputKind.PARAMETER,
        graph_signature.InputKind.BUFFER,
        graph_signature.InputKind.CONSTANT_TENSOR,
    ):
      if (
          not isinstance(spec.arg, graph_signature.TensorArgument)
          or spec.target is None
      ):
        raise tt_errors.tt_error(  # ERROR_COV_INFEASIBLE=Lifted states are TensorArguments.
            ValueError,
            f"expected TensorArgument with target for {spec.kind.name}, got"
            f" {spec.arg}",
        )
      tensor = _resolve_constant_tensor(
          exported_program, spec.kind, spec.target
      )
      if tensor.device.type == "meta":
        if spec.kind == graph_signature.InputKind.CONSTANT_TENSOR:
          raise tt_errors.tt_error(
              ValueError,
              f"cannot AOT-package meta constant tensor {spec.target!r};"
              " materialize lifted constant tensors on CPU before export",
              is_user_message=True,
          )
        if materialize_weights:
          raise tt_errors.tt_error(
              ValueError,
              f"cannot materialize meta tensor weights for {spec.target!r};"
              " use weights_mode='external' without weights_path",
              is_user_message=True,
          )
      dtype_str = _dtype_to_manifest_str(tensor.dtype)
      shape = _extract_static_shape(tensor.shape, spec.target)
      placeholder_labels[spec.arg.name] = (
          f"lifted {spec.kind.name.lower()} {spec.target!r}"
      )
      merged_numels[spec.arg.name] = math.prod(shape) if shape else 1
      bad_label = (
          post_noncontig_labels.get(spec.arg.name)
          or post_noncontig_labels.get(spec.target)
          or orig_noncontig_labels.get(spec.arg.name)
          or orig_noncontig_labels.get(spec.target)
      )
      if bad_label is not None:
        merged_noncontig_labels[spec.arg.name] = bad_label
      const_idx = fqn_to_constant_idx.get(spec.target)
      if const_idx is None:
        const_idx = len(constants)
        fqn_to_constant_idx[spec.target] = const_idx
        constants.append(
            _ConstantEntry(
                name=spec.arg.name,
                original_fqn=spec.target,
                kind=_input_kind_to_manifest_str(spec.kind),
                dtype_str=dtype_str,
                shape=shape,
                tensor=tensor,
            )
        )
      pjrt_inputs.append({"kind": "constant", "index": const_idx})
    elif spec.kind == graph_signature.InputKind.USER_INPUT:
      if not isinstance(spec.arg, graph_signature.TensorArgument):
        label = getattr(spec.arg, "name", "") or str(spec.arg)
        raise tt_errors.tt_error(
            ValueError,
            f"unsupported non-tensor user input {label!r} for AOT packaging",
            is_user_message=True,
        )
      node = placeholder_by_name.get(spec.arg.name)
      if node is None:
        raise tt_errors.tt_error(  # ERROR_COV_INFEASIBLE=TensorArgument input has FX placeholder node.
            RuntimeError,
            f"missing FX placeholder node for user input {spec.arg.name!r}",
        )
      val = node.meta.get("val")
      tensor_meta = node.meta.get("tensor_meta")
      if isinstance(val, torch.Tensor):
        raw_shape = val.shape
        dtype = val.dtype
      elif tensor_meta is not None:
        raw_shape = tensor_meta.shape
        dtype = tensor_meta.dtype
      else:
        raise tt_errors.tt_error(  # ERROR_COV_INFEASIBLE=ExportedProgram placeholders have val metadata.
            ValueError,
            f"missing tensor metadata for user input {spec.arg.name!r}",
        )
      dtype_str = _dtype_to_manifest_str(dtype)
      placeholder_labels[spec.arg.name] = f"user input {spec.arg.name!r}"
      static_numel = post_numels.get(spec.arg.name) or orig_numels.get(
          spec.arg.name
      )
      if static_numel is not None:
        merged_numels[spec.arg.name] = static_numel
      bad_label = post_noncontig_labels.get(
          spec.arg.name
      ) or orig_noncontig_labels.get(spec.arg.name)
      if bad_label is not None:
        merged_noncontig_labels[spec.arg.name] = bad_label
      user_idx = len(user_inputs)
      user_input_name_to_idx[spec.arg.name] = user_idx
      arg_idx_to_user_input[arg_idx] = user_idx
      user_inputs.append({
          "name": spec.arg.name,
          "dtype": dtype_str,
          "shape": [],
      })
      user_input_dtypes.append(dtype)
      user_input_raw_shapes.append(raw_shape)
      pjrt_inputs.append({"kind": "user_input", "index": user_idx})
    else:
      raise tt_errors.tt_error(
          ValueError,
          f"unsupported input spec {spec.kind.name} for AOT packaging",
      )
  return _ExtractedSignatureInputs(
      constants=constants,
      fqn_to_constant_idx=fqn_to_constant_idx,
      user_inputs=user_inputs,
      user_input_dtypes=user_input_dtypes,
      user_input_raw_shapes=user_input_raw_shapes,
      user_input_name_to_idx=user_input_name_to_idx,
      arg_idx_to_user_input=arg_idx_to_user_input,
      pjrt_inputs=pjrt_inputs,
      merged_noncontig_labels=merged_noncontig_labels,
      merged_numels=merged_numels,
      placeholder_labels=placeholder_labels,
  )


def _prepare_local_packaging_plan(
    exported_program: torch.export.ExportedProgram,
    *,
    package_path: str | os.PathLike[str],
    model_name: str,
    options: Mapping[str, Any] | None,
    rank: int,
) -> _LocalPackagingPlan:
  """Validates inputs/options and extracts the pre-compile packaging plan."""
  if not isinstance(exported_program, torch.export.ExportedProgram):
    raise tt_errors.tt_error(
        TypeError,
        "expected exported_program to be a torch.export.ExportedProgram, got"
        f" {tt_errors.to_string(type(exported_program))}",
    )

  validated_model_name = _validate_model_name(model_name)
  parsed_opts = _parse_options(options)
  out_path = _validate_package_path(package_path, parsed_opts.unpacked)
  materialize_weights = (
      parsed_opts.weights_mode != "external"
      or parsed_opts.weights_path is not None
  )

  target_topology = parsed_opts.target_topology
  deviceless_world_size = 0
  if target_topology is not None:
    deviceless_compat = tpu_torch_compile.resolve_deviceless_topology_info(
        target_topology
    )
    deviceless_world_size = int(deviceless_compat["num_devices"])

  # Capture pre-decomposition placeholder/constant layouts and preserve the
  # original `ExportedProgram` (including tracer `_guards_code`) before
  # `run_decompositions({})` normalizes placeholder metadata.
  orig_ep = exported_program
  orig_noncontig_labels, orig_numels = _collect_original_input_layout_info(
      orig_ep
  )
  is_fully_spmd_safe = _is_graph_fully_spmd_safe(orig_ep.graph_module)
  # Lower from Export IR to Core ATen functional IR so buffer and user-input
  # mutations become explicit `BUFFER_MUTATION` / `USER_INPUT_MUTATION` specs.
  decomposed_ep = orig_ep.run_decompositions({})
  post_noncontig_labels, post_numels = _collect_original_input_layout_info(
      decomposed_ep
  )

  has_collectives, group_entries = _extract_collective_groups(
      decomposed_ep.graph_module
  )
  if has_collectives and not is_fully_spmd_safe:
    raise tt_errors.tt_error(
        ValueError,
        "cannot AOT-package graph containing collectives without full"
        " @torch.tpu.distributed.spmd_safe coverage; decorate the exported"
        " function or forward method with @torch.tpu.distributed.spmd_safe",
    )

  deviceless_pg_specs: list[tuple[str, list[int], list[list[int]]]] = []
  if target_topology is not None and has_collectives:
    dist_world_size = dist.get_world_size()
    if dist_world_size != deviceless_world_size:
      raise tt_errors.tt_error(
          ValueError,
          "expected distributed world_size to match target_topology"
          f" {target_topology!r} device count ({deviceless_world_size}), got"
          f" {dist_world_size}",
      )
    for group_name, _, member_ranks in group_entries:
      subgroups = _build_deviceless_subgroup_partition(
          member_ranks, deviceless_world_size
      )
      deviceless_pg_specs.append((group_name, member_ranks, subgroups))

  sig_inputs = _extract_signature_inputs(
      decomposed_ep,
      orig_noncontig_labels,
      orig_numels,
      post_noncontig_labels,
      post_numels,
      materialize_weights=materialize_weights,
  )

  use_buckets = parsed_opts.shape_buckets is not None
  if use_buckets:
    assert parsed_opts.shape_buckets is not None
    bucket_shape_list = _normalize_shape_buckets(
        parsed_opts.shape_buckets,
        [u["name"] for u in sig_inputs.user_inputs],
        sig_inputs.user_input_dtypes,
        sig_inputs.user_input_raw_shapes,
        orig_ep,
        orig_ep.range_constraints,
    )
  else:
    bucket_shape_list = [[
        _extract_static_shape(raw_shape, spec["name"])
        for spec, raw_shape in zip(
            sig_inputs.user_inputs,
            sig_inputs.user_input_raw_shapes,
            strict=True,
        )
    ]]

  for bucket_shapes in bucket_shape_list:
    bucket_numels = dict(sig_inputs.merged_numels)
    for spec, b_shape in zip(
        sig_inputs.user_inputs, bucket_shapes, strict=True
    ):
      bucket_numels[spec["name"]] = math.prod(b_shape) if b_shape else 1
    _validate_no_unsupported_storage_sensitive_ops(
        decomposed_ep.graph_module,
        sig_inputs.merged_noncontig_labels,
        bucket_numels,
        sig_inputs.placeholder_labels,
    )

  weights_blob_size = _plan_weights_blob(sig_inputs.constants)
  resolved_pkg_path = os.path.abspath(os.fspath(out_path))
  resolved_ext_weights_path = (
      os.path.abspath(parsed_opts.weights_path.replace("{rank}", str(rank)))
      if (
          parsed_opts.weights_mode == "external"
          and parsed_opts.weights_path is not None
          and weights_blob_size > 0
      )
      else ""
  )
  _validate_single_rank_output_paths(
      resolved_pkg_path, parsed_opts.unpacked, resolved_ext_weights_path
  )

  return _LocalPackagingPlan(
      validated_model_name=validated_model_name,
      parsed_opts=parsed_opts,
      out_path=out_path,
      decomposed_ep=decomposed_ep,
      is_fully_spmd_safe=is_fully_spmd_safe,
      has_collectives=has_collectives,
      group_entries=group_entries,
      constants=sig_inputs.constants,
      fqn_to_constant_idx=sig_inputs.fqn_to_constant_idx,
      user_inputs=sig_inputs.user_inputs,
      user_input_dtypes=sig_inputs.user_input_dtypes,
      user_input_name_to_idx=sig_inputs.user_input_name_to_idx,
      arg_idx_to_user_input=sig_inputs.arg_idx_to_user_input,
      pjrt_inputs=sig_inputs.pjrt_inputs,
      use_buckets=use_buckets,
      bucket_shape_list=bucket_shape_list,
      weights_blob_size=weights_blob_size,
      resolved_pkg_path=resolved_pkg_path,
      resolved_ext_weights_path=resolved_ext_weights_path,
      deviceless_pg_specs=deviceless_pg_specs,
  )


def _publish_independent_artifacts(
    *,
    out_path: pathlib.Path,
    validated_model_name: str,
    parsed_opts: _ParsedOptions,
    extra_artifacts: Mapping[str, bytes],
    constants: Sequence[_ConstantEntry],
    weights_blob_size: int,
    resolved_ext_weights_path: str,
    manifest: dict[str, Any],
    wrapper_metadata: dict[str, str],
) -> None:
  """Publishes artifacts atomically for single-rank or independent ranks."""
  embedded_constants = (
      constants if parsed_opts.weights_mode == "embedded" else None
  )
  embedded_weights_blob_size = (
      weights_blob_size if parsed_opts.weights_mode == "embedded" else 0
  )
  weights_out_path = (
      pathlib.Path(resolved_ext_weights_path)
      if resolved_ext_weights_path
      else None
  )
  tmp_ext_weights: pathlib.Path | None = None
  tmp_zip_dir: pathlib.Path | None = None
  tmp_zip: pathlib.Path | None = None
  try:
    if weights_out_path is not None:
      tmp_ext_weights = _stage_external_weights_file(
          weights_out_path, constants, weights_blob_size
      )
    if parsed_opts.unpacked:
      model_dir = out_path / "data" / "aotinductor" / validated_model_name
      _publish_unpacked_generation(
          model_dir,
          validated_model_name,
          extra_artifacts,
          embedded_constants,
          embedded_weights_blob_size,
          manifest,
          wrapper_metadata,
      )
    else:
      tmp_zip_dir, tmp_zip = _stage_pt2_archive(
          out_path,
          validated_model_name,
          extra_artifacts,
          embedded_constants,
          embedded_weights_blob_size,
          manifest,
          wrapper_metadata,
      )
      os.replace(tmp_zip, out_path)
      tmp_zip = None
    if tmp_ext_weights is not None and weights_out_path is not None:
      os.replace(tmp_ext_weights, weights_out_path)
      tmp_ext_weights = None
  finally:
    if tmp_zip_dir is not None:
      shutil.rmtree(tmp_zip_dir, ignore_errors=True)
    if tmp_ext_weights is not None:
      tmp_ext_weights.unlink(missing_ok=True)


def _run_coordinated_spmd_phase(
    attempt_id: int,
    rank: int,
    phase: str,
    fn: Callable[[dict[str, Any]], None],
) -> list[dict[str, Any]]:
  """Runs a local publish step and exchanges status with SPMD peers."""
  local_exc: BaseException | None = None
  record: dict[str, Any] = {"ok": True, "rank": rank}
  try:
    fn(record)
  # Forward rank-local publish failures so peer ranks abort barriers cleanly.
  except Exception as exc:  # pylint: disable=broad-exception-caught
    local_exc = exc
    record = _make_phase_error_record(rank, phase, exc)
  records = _exchange_spmd_phase(attempt_id, phase, record)
  _check_phase_records(records, phase, local_exc)
  return records


def _stage_unpacked_dir(
    *,
    model_dir: pathlib.Path,
    validated_model_name: str,
    extra_artifacts: Mapping[str, bytes],
    embedded_constants: Sequence[_ConstantEntry] | None,
    embedded_weights_blob_size: int,
    manifest: dict[str, Any],
    wrapper_metadata: dict[str, str],
) -> tuple[set[str], pathlib.Path]:
  """Creates a sibling staging dir and writes unpacked AOT artifacts."""
  prev_owned = _read_manifest_owned_files(model_dir)
  model_dir.parent.mkdir(parents=True, exist_ok=True)
  staging_dir = pathlib.Path(
      tempfile.mkdtemp(
          prefix=f".{validated_model_name}.staging.",
          dir=model_dir.parent,
      )
  )
  try:
    _write_artifacts_to_dir(
        staging_dir,
        validated_model_name,
        embedded_constants,
        embedded_weights_blob_size,
        manifest,
        wrapper_metadata,
        extra_artifacts=extra_artifacts,
    )
  except BaseException:
    shutil.rmtree(staging_dir, ignore_errors=True)
    raise
  return prev_owned, staging_dir


def _publish_coordinated_artifacts(
    *,
    attempt_id: int,
    rank: int,
    shared_writer_only: bool,
    out_path: pathlib.Path,
    validated_model_name: str,
    parsed_opts: _ParsedOptions,
    extra_artifacts: Mapping[str, bytes],
    constants: Sequence[_ConstantEntry],
    weights_blob_size: int,
    resolved_ext_weights_path: str,
    rank_weights_file_template: str,
    manifest: dict[str, Any],
    wrapper_metadata: dict[str, str],
) -> None:
  """Two-phase coordinated publication leaving prior generations intact on error."""
  embedded_constants = (
      constants if parsed_opts.weights_mode == "embedded" else None
  )
  embedded_weights_blob_size = (
      weights_blob_size if parsed_opts.weights_mode == "embedded" else 0
  )
  weights_out_path = (
      pathlib.Path(resolved_ext_weights_path)
      if resolved_ext_weights_path
      else None
  )
  model_dir = out_path / "data" / "aotinductor" / validated_model_name

  owned_staging_dir: pathlib.Path | None = None
  tmp_zip_dir: pathlib.Path | None = None
  tmp_zip: pathlib.Path | None = None
  tmp_ext_weights: pathlib.Path | None = None
  prev_owned: set[str] = set()

  def _stage_unpacked_for_rank0() -> pathlib.Path:
    nonlocal prev_owned, owned_staging_dir
    prev_owned, owned_staging_dir = _stage_unpacked_dir(
        model_dir=model_dir,
        validated_model_name=validated_model_name,
        extra_artifacts=extra_artifacts,
        embedded_constants=embedded_constants,
        embedded_weights_blob_size=embedded_weights_blob_size,
        manifest=manifest,
        wrapper_metadata=wrapper_metadata,
    )
    return owned_staging_dir

  def _commit_artifacts(unpacked_dir: pathlib.Path | None) -> None:
    nonlocal owned_staging_dir, tmp_zip_dir, tmp_zip, tmp_ext_weights
    if tmp_ext_weights is not None and weights_out_path is not None:
      os.replace(tmp_ext_weights, weights_out_path)
      tmp_ext_weights = None
    if unpacked_dir is not None and (not shared_writer_only or rank == 0):
      _commit_staged_unpacked_dir(unpacked_dir, model_dir, prev_owned, manifest)
      owned_staging_dir = None
    elif tmp_zip is not None and (not shared_writer_only or rank == 0):
      os.replace(tmp_zip, out_path)
      tmp_zip = None
      if tmp_zip_dir is not None:
        shutil.rmtree(tmp_zip_dir, ignore_errors=True)
        tmp_zip_dir = None

  try:
    if parsed_opts.unpacked and shared_writer_only:

      def _prep_shared(record: dict[str, Any]) -> None:
        if rank == 0:
          record["staging_dir"] = str(_stage_unpacked_for_rank0())

      prep_records = _run_coordinated_spmd_phase(
          attempt_id, rank, "publish_prep", _prep_shared
      )
      shared_staging_dir = pathlib.Path(prep_records[0]["staging_dir"])

      def _stage_shared(_record: dict[str, Any]) -> None:
        nonlocal tmp_ext_weights
        if rank != 0 and not shared_staging_dir.is_dir():
          raise tt_errors.tt_error(  # ERROR_COV_INFEASIBLE=Requires non-shared filesystem across ranks.
              RuntimeError,
              f"rank {rank} cannot see shared staging directory written by"
              f" rank 0 at {shared_staging_dir!r}; ensure package_path is on a"
              " shared filesystem",
              is_user_message=True,
          )
        if parsed_opts.weights_mode == "sharded" and weights_blob_size > 0:
          shard_name = rank_weights_file_template.replace("{rank}", str(rank))
          _write_weights_blob_file(
              shared_staging_dir / shard_name, constants, weights_blob_size
          )
        if weights_out_path is not None:
          tmp_ext_weights = _stage_external_weights_file(
              weights_out_path, constants, weights_blob_size
          )

      _run_coordinated_spmd_phase(
          attempt_id, rank, "publish_stage", _stage_shared
      )
      _run_coordinated_spmd_phase(
          attempt_id,
          rank,
          "publish_commit",
          lambda _r: _commit_artifacts(
              shared_staging_dir if rank == 0 else None
          ),
      )
      return

    def _stage_local(_record: dict[str, Any]) -> None:
      nonlocal tmp_ext_weights, tmp_zip_dir, tmp_zip
      if weights_out_path is not None:
        tmp_ext_weights = _stage_external_weights_file(
            weights_out_path, constants, weights_blob_size
        )
      if not shared_writer_only or rank == 0:
        if parsed_opts.unpacked:
          _stage_unpacked_for_rank0()
        else:
          tmp_zip_dir, tmp_zip = _stage_pt2_archive(
              out_path,
              validated_model_name,
              extra_artifacts,
              embedded_constants,
              embedded_weights_blob_size,
              manifest,
              wrapper_metadata,
          )

    _run_coordinated_spmd_phase(attempt_id, rank, "publish_stage", _stage_local)
    _run_coordinated_spmd_phase(
        attempt_id,
        rank,
        "publish_commit",
        lambda _r: _commit_artifacts(owned_staging_dir),
    )
  finally:
    if owned_staging_dir is not None:
      shutil.rmtree(owned_staging_dir, ignore_errors=True)
    if tmp_zip_dir is not None:
      shutil.rmtree(tmp_zip_dir, ignore_errors=True)
    if tmp_ext_weights is not None:
      tmp_ext_weights.unlink(missing_ok=True)


def _build_mutation_and_output_specs(
    signature: graph_signature.ExportGraphSignature,
    output_plan: export.AotOutputPlan,
    mlir_result_tensors: Sequence[torch.Tensor],
    user_inputs: Sequence[Mapping[str, Any]],
    fqn_to_constant_idx: Mapping[str, int],
    user_input_name_to_idx: Mapping[str, int],
    arg_idx_to_user_input: Mapping[int, int],
) -> tuple[list[dict[str, int]], list[dict[str, int]], list[dict[str, Any]]]:
  """Builds manifest mutation and user output specs from traced output plan."""
  if len(output_plan.output_indices) != len(signature.output_specs):
    raise tt_errors.tt_error(  # ERROR_COV_INFEASIBLE=Internal FX output cardinality invariant.
        RuntimeError,
        f"expected {len(signature.output_specs)} traced outputs matching"
        f" output_specs, got {len(output_plan.output_indices)}",
    )

  buffer_mutations: list[dict[str, int]] = []
  user_input_mutations: list[dict[str, int]] = []
  user_outputs: list[dict[str, Any]] = []
  mlir_idx_to_mutated_user_input: dict[int, int] = {}

  # First pass: validate output specs and collect mutations so user outputs
  # can map views of mutated user inputs directly to `user_input_view`.
  for out_spec, mlir_idx in zip(
      signature.output_specs, output_plan.output_indices, strict=True
  ):
    if mlir_idx is None:
      raise tt_errors.tt_error(
          ValueError,
          f"unsupported non-tensor output spec {out_spec.kind.name} for AOT"
          " packaging",
      )
    if out_spec.kind == graph_signature.OutputKind.BUFFER_MUTATION:
      const_idx = fqn_to_constant_idx.get(out_spec.target or "")
      if const_idx is None:
        raise tt_errors.tt_error(  # ERROR_COV_INFEASIBLE=Guaranteed by ExportedProgram signature.
            RuntimeError,
            f"unknown buffer mutation target {out_spec.target!r}",
        )
      buffer_mutations.append({
          "mlir_output_idx": mlir_idx,
          "constant_idx": const_idx,
      })
    elif out_spec.kind == graph_signature.OutputKind.USER_INPUT_MUTATION:
      user_idx = user_input_name_to_idx.get(out_spec.target or "")
      if user_idx is None:
        raise tt_errors.tt_error(  # ERROR_COV_INFEASIBLE=Guaranteed by ExportedProgram signature.
            RuntimeError,
            f"unknown user input mutation target {out_spec.target!r}",
        )
      user_input_mutations.append({
          "mlir_output_idx": mlir_idx,
          "user_input_idx": user_idx,
      })
      mlir_idx_to_mutated_user_input[mlir_idx] = user_idx
    elif out_spec.kind != graph_signature.OutputKind.USER_OUTPUT:
      raise tt_errors.tt_error(
          ValueError,
          f"unsupported output spec {out_spec.kind.name} for AOT packaging",
      )

  # Second pass: build user output specs preserving shared-storage aliases.
  for out_idx, (out_spec, mlir_idx) in enumerate(
      zip(signature.output_specs, output_plan.output_indices, strict=True)
  ):
    if out_spec.kind != graph_signature.OutputKind.USER_OUTPUT:
      continue
    if not isinstance(out_spec.arg, graph_signature.TensorArgument):
      raise tt_errors.tt_error(  # ERROR_COV_INFEASIBLE=Non-tensor outputs rejected by mlir_idx is None.
          ValueError,
          f"expected TensorArgument for USER_OUTPUT, got {out_spec.arg}",
      )
    alias_error = (
        output_plan.output_alias_errors[out_idx]
        if out_idx < len(output_plan.output_alias_errors)
        else None
    )
    if alias_error is not None:
      raise tt_errors.tt_error(ValueError, alias_error)

    assert mlir_idx is not None
    raw_layout = (
        output_plan.output_layouts[out_idx]
        if out_idx < len(output_plan.output_layouts)
        else None
    )
    out_layout = (
        raw_layout
        if raw_layout is not None
        else output_plan.expected_layouts[mlir_idx]
    )
    shape, stride, storage_offset = out_layout
    raw_dtype = (
        output_plan.output_dtypes[out_idx]
        if out_idx < len(output_plan.output_dtypes)
        else None
    )
    out_dtype = (
        raw_dtype
        if raw_dtype is not None
        else mlir_result_tensors[mlir_idx].dtype
    )
    if (
        out_dtype == torch.float4_e2m1fn_x2
        and not tpu_torch_compile.can_restride_contiguous_metadata_only(
            out_dtype, list(shape), list(stride), storage_offset
        )
    ):
      raise tt_errors.tt_error(
          ValueError,
          "non-contiguous or offset float4_e2m1fn_x2 user output layout is"
          " not supported for AOT packaging",
      )
    dtype_str = _dtype_to_manifest_str(out_dtype)

    input_arg_idx = (
        output_plan.output_input_alias[out_idx]
        if out_idx < len(output_plan.output_input_alias)
        else None
    )
    aliased_user_idx = (
        arg_idx_to_user_input.get(input_arg_idx)
        if input_arg_idx is not None
        else None
    )
    if aliased_user_idx is None:
      aliased_user_idx = mlir_idx_to_mutated_user_input.get(mlir_idx)

    if aliased_user_idx is not None:
      if user_inputs[aliased_user_idx]["dtype"] != dtype_str:
        raise tt_errors.tt_error(  # ERROR_COV_INFEASIBLE=export.py output_alias_errors rejects cross-dtype user-input aliases before this defensive check.
            ValueError,
            "cross-dtype shared-storage output alias is not supported for AOT"
            " packaging",
        )
      user_outputs.append({
          "source": "user_input_view",
          "user_input_idx": aliased_user_idx,
          "dtype": dtype_str,
          "shape": list(shape),
          "stride": list(stride),
          "storage_offset": storage_offset,
      })
    elif (
        out_idx < len(output_plan.output_is_shared_base_view)
        and output_plan.output_is_shared_base_view[out_idx]
    ):
      user_outputs.append({
          "source": "mlir_output_view",
          "mlir_output_idx": mlir_idx,
          "dtype": dtype_str,
          "shape": list(shape),
          "stride": list(stride),
          "storage_offset": storage_offset,
      })
    else:
      user_outputs.append({
          "mlir_output_idx": mlir_idx,
          "dtype": dtype_str,
          "shape": list(shape),
          "stride": list(stride),
          "storage_offset": storage_offset,
      })
  return buffer_mutations, user_input_mutations, user_outputs


@annotations.forbid_in_torch_compile(
    "aot_compile_and_package performs ahead-of-time compilation and packaging"
    " outside torch.compile regions."
)
@annotations.experimental(
    "torch.tpu.compiler.aot_compile_and_package is experimental and subject to"
    " change."
)
def aot_compile_and_package(
    exported_program: torch.export.ExportedProgram,
    *,
    package_path: str | os.PathLike[str],
    model_name: str = "model",
    options: Mapping[str, Any] | None = None,
) -> str:
  """Ahead-of-time compiles an `ExportedProgram` for TPU into a `.pt2` package.

  The produced `.pt2` archive (or unpacked package directory when
  `options={"unpacked": True}`) follows PyTorch's standard AOTInductor
  directory structure with `AOTI_DEVICE_KEY="tpu"`, backed by a serialized
  PJRT executable, optional external 64-byte-aligned weight blobs (embedded,
  external, or rank-sharded for SPMD), optional embedded StableHLO portable
  bytecode, and `tpu_manifest.json`. It can be loaded either from Python
  (`torch._inductor.aoti_load_package` for default `model_name="model"`, or
  `torch._inductor.package.load_package` / `AOTIModelPackageLoader` for
  non-default `model_name`) or from Python-free C++ (`torch_tpu::Init()` +
  `torch::inductor::AOTIModelPackageLoader`).

  PyTorch Version Capability Matrix:
    * PyTorch 2.11: Producer packaging works where export APIs are available,
      but the TPU C++ runner factory is unavailable (serving raises
      unimplemented).
    * PyTorch 2.12: Supports `.pt2` ZIP archive loading and TPU weight reloads
      (`load_constants` with TPU tensors). Unpacked directory loading,
      CPU-to-TPU `allow_h2d_copy=True`, and detailed C-ABI callback error
      messages are unavailable.
    * PyTorch 2.13: Adds unpacked directory loading (`options={"unpacked":
      True}`), CPU-to-TPU weight reloads (`allow_h2d_copy=True`), and detailed
      C-ABI callback error messages (`get_last_error`).
    * PyTorch 2.14+: Adds `did_call_load_constants()` readiness reporting.

  Layout & Aliasing Contract:
    * Lifted constants and non-contiguous/offset runtime inputs are compacted
      to contiguous offset-0 storage for execution. Graphs with storage-order-
      sensitive ops (e.g., `aten.as_strided*`) on non-contiguous or
      nonzero-offset inputs/constants are rejected at export time.
    * Output views sharing storage with user inputs (including mutated user
      inputs) or sibling outputs preserve aliasing on load, while model-owned
      mutable buffers remain isolated from caller mutations of returned views.

  Multi-chip SPMD & Distributed Participation:
    * Multi-chip SPMD graphs containing collectives must have full
      `@torch.tpu.distributed.spmd_safe` coverage on the exported computation.
    * When `torch.distributed` is initialized with `world_size > 1`, live
      `aot_compile_and_package` calls require participation from all ranks even
      when the exported graph has no collectives so ranks coordinate output
      ownership and symmetry checks cleanly. Collective-free ranks writing to
      distinct non-sharded `package_path` destinations remain independent after
      the initial plan exchange (including independent static shapes or bucket
      menus).
    * For multi-bucket SPMD collective packages, all bucket executables are
      loaded eagerly at runner construction and share a single HBM constant
      bank; at runtime, callers across all ranks must select the same shape
      bucket in the same execution order.

  Args:
    exported_program: `torch.export.ExportedProgram` to compile (static-shape,
      or dynamic-shape when `options={"shape_buckets": ...}` is provided).
    package_path: Output `.pt2` archive path (or root directory when
      `options={"unpacked": True}`).
    model_name: Model subdirectory name inside `data/aotinductor/`.
    options: Optional packaging configuration supporting:  * `compat_policy`:
      `"fail_closed"` (default) or `"recompile_from_stablehlo"`. *
      `embed_stablehlo`: Whether to embed `<model_name>.stablehlo.mlirbc`.
      Defaults to `True` for `"recompile_from_stablehlo"` and `False` for
      `"fail_closed"`. * `unpacked`: If `True`, writes an extracted `.pt2`
      directory layout instead of a zip archive. Defaults to `False`. *
      `weights_mode`: `"embedded"` (default, stores `<model_name>_weights.blob`
      in package), `"external"` (omits weights from package so callers supply
      weights at load time or via `weights_path`), or `"sharded"` (requires
      `unpacked=True`; rank 0 writes shared `.pjrt`/manifest and each rank
      writes `<model_name>_weights_rank_<rank>.bin`). * `weights_path`: Optional
      external weight blob output path (supports `"{rank}"` formatting) when
      `weights_mode="external"`. * `target_topology`: Optional TPU topology
      string matching `<platform>:<dims>` (e.g. `"TPU v5 lite:1x1"`, `"TPU v5
      lite:2x4"`, or `"TPU v5 lite:2x2x2"`) for single-process offline
        deviceless compilation on CPU-only hosts without initializing TPU
        hardware. Rejects `weights_mode="sharded"`. Graphs with collectives
        require a single-process process group (e.g. `backend="fake"`) whose
        `world_size` equals the target topology device count; no cross-rank
        coordination is performed, so invoke from a single process. Combine with
        `weights_mode="external"` (without `weights_path`) and
        `torch.device("meta")` for zero-RAM SPMD export. * `shape_buckets`:
        Optional non-empty sequence of concrete input shape specs compiled into
        one package sharing a single HBM constant buffer and routed by input
        shape signature at runtime. For a single-input model, each entry is a
        shape like `(4, 8)`; for a multi-input model, each entry is a sequence
        of shapes matching flattened user inputs like `((4, 8), (4,))`. Requires
        matching `dynamic_shapes` in `torch.export.export` when shapes differ
        from export shapes. * `metadata`: Optional `dict[str, str]` merged into
        `<model_name>.wrapper_metadata.json`.

  Returns:
    The string path to the generated `.pt2` archive or unpacked directory.
  """
  is_deviceless_request = (
      isinstance(options, Mapping)
      and options.get("target_topology") is not None
  )
  dist_active = (
      not is_deviceless_request
      and dist.is_initialized()
      and dist.get_world_size() > 1
  )
  rank = (
      dist.get_rank()
      if (dist.is_initialized() and not is_deviceless_request)
      else 0
  )
  # Allocate one coordinated attempt ID before any fallible local planning so
  # asymmetric failures on one rank are reported promptly to all peers without
  # desynchronizing subsequent attempts.
  attempt_id: int | None = next(_SPMD_PACKAGE_SEQ) if dist_active else None

  plan: _LocalPackagingPlan | None = None
  plan_exc: BaseException | None = None
  try:
    plan = _prepare_local_packaging_plan(
        exported_program,
        package_path=package_path,
        model_name=model_name,
        options=options,
        rank=rank,
    )
  # Catch all planning exceptions when distributed so this rank still sends an
  # error record to SPMD peers rather than hanging the collective barrier.
  except Exception as exc:  # pylint: disable=broad-exception-caught
    if not dist_active:
      raise
    plan_exc = exc

  all_same_package_path = False
  check_symmetry = False
  all_subgroups: list[list[list[int]]] = []
  if dist_active:
    assert attempt_id is not None
    if plan_exc is not None:
      plan_record = _make_phase_error_record(rank, "plan", plan_exc)
    else:
      assert plan is not None
      plan_record = {
          "ok": True,
          "rank": rank,
          "has_collectives": plan.has_collectives,
          "group_sizes": [g[1] for g in plan.group_entries],
          "group_member_ranks": [g[2] for g in plan.group_entries],
          "weights_mode": plan.parsed_opts.weights_mode,
          "compat_policy": plan.parsed_opts.compat_policy,
          "embed_stablehlo": plan.parsed_opts.embed_stablehlo,
          "unpacked": plan.parsed_opts.unpacked,
          "model_name": plan.validated_model_name,
          "package_path": plan.resolved_pkg_path,
          "external_weights_path": plan.resolved_ext_weights_path,
          "use_buckets": plan.use_buckets,
          "bucket_shapes": [
              [list(s) for s in b] for b in plan.bucket_shape_list
          ],
      }
    plan_records = _exchange_spmd_phase(attempt_id, "plan", plan_record)
    _check_phase_records(plan_records, "plan", plan_exc)
    assert plan is not None
    plan_coord = _validate_spmd_plan_coordination(
        plan_records,
        plan.group_entries,
        len(plan_records),
        weights_mode=plan.parsed_opts.weights_mode,
        has_collectives=plan.has_collectives,
    )
    all_same_package_path = plan_coord.all_same_package_path
    check_symmetry = plan_coord.check_symmetry
    all_subgroups = plan_coord.all_subgroups
  else:
    assert plan is not None
    all_subgroups = (
        [subgroups for _, _, subgroups in plan.deviceless_pg_specs]
        if plan.parsed_opts.target_topology is not None
        else [[member_ranks] for _, _, member_ranks in plan.group_entries]
    )

  validated_model_name = plan.validated_model_name
  parsed_opts = plan.parsed_opts
  target_topology = parsed_opts.target_topology
  out_path = plan.out_path
  decomposed_ep = plan.decomposed_ep
  is_fully_spmd_safe = plan.is_fully_spmd_safe
  has_collectives = plan.has_collectives
  group_entries = plan.group_entries
  constants = plan.constants
  fqn_to_constant_idx = plan.fqn_to_constant_idx
  user_inputs = plan.user_inputs
  user_input_dtypes = plan.user_input_dtypes
  user_input_name_to_idx = plan.user_input_name_to_idx
  arg_idx_to_user_input = plan.arg_idx_to_user_input
  pjrt_inputs = plan.pjrt_inputs
  use_buckets = plan.use_buckets
  bucket_shape_list = plan.bucket_shape_list
  weights_blob_size = plan.weights_blob_size
  signature = decomposed_ep.graph_signature

  weights_blob_file = (
      f"{validated_model_name}_weights.blob"
      if parsed_opts.weights_mode == "embedded" and weights_blob_size > 0
      else ""
  )
  rank_weights_file_template = (
      f"{validated_model_name}_weights_rank_{{rank}}.bin"
      if parsed_opts.weights_mode == "sharded" and weights_blob_size > 0
      else ""
  )

  coordinate_compile_and_publish = dist_active and check_symmetry
  compile_exc: BaseException | None = None
  extra_artifacts: dict[str, bytes] = {}
  compat_info: dict[str, Any] | None = None
  in_spec_str = ""
  out_spec_str = ""
  constants_manifest: list[dict[str, Any]] = []
  wrapper_metadata: dict[str, str] = {}
  shared_host_contract: dict[str, Any] = {}
  compiled_buckets: list[dict[str, Any]] = []

  try:
    call_spec = decomposed_ep.call_spec
    in_spec_str = (
        pytree.treespec_dumps(call_spec.in_spec)
        if call_spec.in_spec is not None
        else ""
    )
    out_spec_str = (
        pytree.treespec_dumps(call_spec.out_spec)
        if call_spec.out_spec is not None
        else ""
    )
    constants_manifest = [
        {
            "name": entry.name,
            "original_fqn": entry.original_fqn,
            "kind": entry.kind,
            "dtype": entry.dtype_str,
            "shape": entry.shape,
            "blob_offset": entry.blob_offset,
            "blob_nbytes": entry.blob_nbytes,
        }
        for entry in constants
    ]
    wrapper_metadata = {
        **parsed_opts.metadata,
        "AOTI_DEVICE_KEY": "tpu",
        "AOTI_MODEL_NAME": validated_model_name,
    }

    for b_idx, bucket_shapes in enumerate(bucket_shape_list):
      bucket_name = (
          f"{validated_model_name}_b{b_idx}"
          if use_buckets
          else validated_model_name
      )
      user_inputs_manifest = [
          {**u, "shape": list(shape)}
          for u, shape in zip(user_inputs, bucket_shapes, strict=True)
      ]
      trace_args = [
          (
              tpu_torch_compile.placeholder(
                  constants[b["index"]].shape,
                  constants[b["index"]].tensor.dtype,
              )
              if b["kind"] == "constant"
              else tpu_torch_compile.placeholder(
                  bucket_shapes[b["index"]], user_input_dtypes[b["index"]]
              )
          )
          for b in pjrt_inputs
      ]

      if is_fully_spmd_safe:
        tpu_distributed.enter_spmd_safe_region()
      try:
        if target_topology is not None:
          exported_mlir = export.fx_to_mlir_deviceless(
              decomposed_ep.graph_module,
              trace_args,
              target_topology=target_topology,
              build_mlir_module=parsed_opts.embed_stablehlo,
              module_name=bucket_name,
              preserve_output_aliases=True,
              deviceless_pg_specs=plan.deviceless_pg_specs,
          )
        else:
          exported_mlir = export.fx_to_mlir(
              decomposed_ep.graph_module,
              trace_args,
              build_mlir_module=parsed_opts.embed_stablehlo,
              module_name=bucket_name,
              preserve_output_aliases=True,
          )
      finally:
        if is_fully_spmd_safe:
          tpu_distributed.exit_spmd_safe_region()
      if exported_mlir.is_noop or exported_mlir.aot_output_plan is None:
        raise tt_errors.tt_error(
            ValueError,
            "cannot AOT-package a no-op exported program with zero tensor"
            " outputs",
        )

      output_plan = exported_mlir.aot_output_plan
      buffer_mutations, user_input_mutations, user_outputs = (
          _build_mutation_and_output_specs(
              signature,
              output_plan,
              exported_mlir.mlir_result_tensors,
              user_inputs_manifest,
              fqn_to_constant_idx,
              user_input_name_to_idx,
              arg_idx_to_user_input,
          )
      )

      stablehlo_bytes = (
          exported_mlir.serialize_portable_artifact()
          if parsed_opts.embed_stablehlo
          else None
      )
      if target_topology is not None:
        pjrt_bytes = bytes(exported_mlir.serialized_executable or b"")
        bucket_compat_info = dict(exported_mlir.compatibility or {})
        exec_da = exported_mlir.device_assignment
        loaded_da = None
        subslice_bounds = exported_mlir.subslice_bounds
        exec_uid = ""
        da_permutation_invariant = bool(
            exported_mlir.device_assignment_permutation_invariant
        )
        deviceless_partition_world_ranks = list(
            exported_mlir.partition_world_ranks or []
        )
      else:
        executable = exported_mlir.executable
        if executable is None:
          raise tt_errors.tt_error(  # ERROR_COV_INFEASIBLE=Live non-noop FX compilation always returns an executable.
              RuntimeError,
              "expected compiled PJRT executable for live AOT packaging",
          )
        pjrt_bytes = tpu_torch_compile.serialize_executable(executable)
        bucket_compat_info = tpu_torch_compile.get_runtime_compatibility_info()
        exec_da = executable.device_assignment()
        loaded_da = executable.loaded_device_assignment()
        subslice_bounds = executable.subslice_bounds()
        exec_uid = executable.executable_unique_identifier()
        da_permutation_invariant = False
        deviceless_partition_world_ranks = []

      if compat_info is None:
        compat_info = bucket_compat_info
      elif bucket_compat_info != compat_info:
        raise tt_errors.tt_error(  # ERROR_COV_INFEASIBLE=Single-process compatibility info is invariant across buckets.
            RuntimeError,
            "compatibility metadata changed between bucket 0 and bucket"
            f" {b_idx}",
        )
      world_size = int(bucket_compat_info["num_devices"])

      if parsed_opts.weights_mode == "sharded" and (
          world_size <= 1
          or not dist.is_initialized()
          or dist.get_world_size() != world_size
      ):
        dist_world_size = dist.get_world_size() if dist.is_initialized() else 0
        raise tt_errors.tt_error(
            ValueError,
            "expected an initialized distributed process group with"
            f" world_size > 1 matching runtime num_devices ({world_size}) for"
            " weights_mode 'sharded', got dist_initialized="
            f"{dist.is_initialized()}, dist_world_size={dist_world_size}",
        )

      if has_collectives and not exec_da:
        raise tt_errors.tt_error(  # ERROR_COV_INFEASIBLE=TPU PJRT executables with collectives always carry a device assignment.
            RuntimeError,
            "compiled PJRT executable with collectives is missing a device"
            " assignment",
        )
      num_partitions = len(exec_da) if (has_collectives and exec_da) else 1
      if (
          has_collectives
          and num_partitions < world_size
          and (subslice_bounds is None)
      ):
        raise tt_errors.tt_error(
            ValueError,
            "sub-mesh AOT packaging requires a contiguous axis-aligned TPU"
            f" subslice for {num_partitions} partitions on {world_size}"
            " devices",
        )

      exec_filename = f"{bucket_name}.pjrt"
      shlo_filename = (
          f"{bucket_name}.stablehlo.mlirbc"
          if stablehlo_bytes is not None
          else ""
      )
      extra_artifacts[exec_filename] = pjrt_bytes
      if stablehlo_bytes is not None:
        extra_artifacts[shlo_filename] = stablehlo_bytes

      bucket_host_contract = {
          "updates_default_generator_state": bool(
              exported_mlir.updates_default_generator_state
          ),
          "mlir_output_count": len(output_plan.expected_layouts),
          "user_inputs": user_inputs_manifest,
          "pjrt_inputs": pjrt_inputs,
          "buffer_mutations": buffer_mutations,
          "user_input_mutations": user_input_mutations,
          "user_outputs": user_outputs,
      }
      compiled_buckets.append({
          "exec_filename": exec_filename,
          "shlo_filename": shlo_filename,
          "updates_default_generator_state": bool(
              exported_mlir.updates_default_generator_state
          ),
          "mlir_output_count": len(output_plan.expected_layouts),
          "user_inputs": user_inputs_manifest,
          "buffer_mutations": buffer_mutations,
          "user_input_mutations": user_input_mutations,
          "user_outputs": user_outputs,
          "world_size": world_size,
          "exec_da": exec_da,
          "loaded_da": loaded_da,
          "subslice_bounds": subslice_bounds,
          "num_partitions": num_partitions,
          "exec_uid": exec_uid,
          "da_permutation_invariant": da_permutation_invariant,
          "deviceless_partition_world_ranks": deviceless_partition_world_ranks,
          "host_contract": bucket_host_contract,
      })

    assert compat_info is not None
    shared_host_contract = {
        "in_spec": in_spec_str,
        "out_spec": out_spec_str,
        "constants": constants_manifest,
        "wrapper_metadata": wrapper_metadata,
        "compatibility": compat_info,
    }
  # Catch all compile/validation failures so multi-rank SPMD exchanges the
  # error record instead of stalling peer ranks at the next phase barrier.
  except Exception as exc:  # pylint: disable=broad-exception-caught
    if not coordinate_compile_and_publish:
      raise
    compile_exc = exc

  compile_records: list[dict[str, Any]] = []
  if coordinate_compile_and_publish:
    assert attempt_id is not None
    if compile_exc is not None:
      compile_record = _make_phase_error_record(rank, "compile", compile_exc)
    else:
      compile_record = {
          "ok": True,
          "rank": rank,
          "global_device_id": int(tpu_distributed.global_device_id()),
          "weights_blob_size": weights_blob_size,
          "constants_schema": [
              [c.original_fqn, c.dtype_str, c.shape] for c in constants
          ],
          "shared_host_contract": shared_host_contract,
          "buckets": [
              {
                  "exec_uid": cb["exec_uid"],
                  "loaded_da": (
                      list(cb["loaded_da"])
                      if cb["loaded_da"] is not None
                      else None
                  ),
                  "num_partitions": cb["num_partitions"],
                  "is_subslice": cb["subslice_bounds"] is not None,
                  "subslice_bounds": (
                      list(cb["subslice_bounds"])
                      if cb["subslice_bounds"] is not None
                      else None
                  ),
                  "host_contract": cb["host_contract"],
              }
              for cb in compiled_buckets
          ],
      }
    compile_records = _exchange_spmd_phase(
        attempt_id, "compile", compile_record
    )
    _check_phase_records(compile_records, "compile", compile_exc)
    _validate_spmd_compile_symmetry(compile_records)

  buckets_manifest: list[dict[str, Any]] = []
  for b_idx, cb in enumerate(compiled_buckets):
    b_world_size = cb["world_size"]
    b_exec_da = cb["exec_da"]
    b_subslice_bounds = cb["subslice_bounds"]
    b_num_partitions = cb["num_partitions"]
    b_da_perm_inv = cb["da_permutation_invariant"]
    b_deviceless_pwr = cb["deviceless_partition_world_ranks"]

    all_partition_replica_groups: list[list[list[int]]] = (
        [[[0]] for _ in group_entries]
        if (has_collectives and not dist_active and target_topology is None)
        else []
    )
    if target_topology is not None and has_collectives and b_deviceless_pwr:
      ref_rank_to_part = {r: idx for idx, r in enumerate(b_deviceless_pwr)}
      for subgroups in all_subgroups:
        part_groups = sorted(
            (
                [ref_rank_to_part[r] for r in g]
                for g in subgroups
                if g[0] in ref_rank_to_part
                and all(r in ref_rank_to_part for r in g)
            ),
            key=lambda g: g[0],
        )
        all_partition_replica_groups.append(part_groups)

    partition_world_ranks: list[int]
    if target_topology is not None and b_subslice_bounds is None:
      partition_world_ranks = b_deviceless_pwr
    elif (
        target_topology is None
        and has_collectives
        and b_subslice_bounds is None
        and b_num_partitions == 1
    ):
      partition_world_ranks = [0]
    else:
      partition_world_ranks = []
    component_partition_world_ranks: list[list[int]] = []

    if coordinate_compile_and_publish:
      bucket_rank_payloads = [
          {
              "rank": rec["rank"],
              "global_device_id": rec["global_device_id"],
              "loaded_da": rec["buckets"][b_idx]["loaded_da"],
          }
          for rec in compile_records
      ]
      (
          partition_world_ranks,
          component_partition_world_ranks,
          all_partition_replica_groups,
      ) = _compute_spmd_partition_mappings(
          bucket_rank_payloads,
          all_subgroups,
          has_collectives=has_collectives,
          subslice_bounds=b_subslice_bounds,
          exec_da=b_exec_da,
          num_partitions=b_num_partitions,
          world_size=len(compile_records),
      )

    bucket_dict: dict[str, Any] = {
        "executable_file": cb["exec_filename"],
        "stablehlo_file": cb["shlo_filename"],
        "updates_default_generator_state": cb[
            "updates_default_generator_state"
        ],
        "mlir_output_count": cb["mlir_output_count"],
        "user_inputs": cb["user_inputs"],
        "pjrt_inputs": pjrt_inputs,
        "buffer_mutations": cb["buffer_mutations"],
        "user_input_mutations": cb["user_input_mutations"],
        "user_outputs": cb["user_outputs"],
    }
    if has_collectives or b_world_size > 1:
      pg_manifest_entries: list[dict[str, Any]] = []
      for idx, ((group_name, group_size, _), subgroups) in enumerate(
          zip(group_entries, all_subgroups, strict=True)
      ):
        pg_entry: dict[str, Any] = {
            "group_name": group_name,
            "group_size": group_size,
            "subgroups": subgroups,
        }
        if idx < len(all_partition_replica_groups) and (
            all_partition_replica_groups[idx]
        ):
          pg_entry["partition_replica_groups"] = all_partition_replica_groups[
              idx
          ]
        pg_manifest_entries.append(pg_entry)
      spmd_manifest: dict[str, Any] = {
          "deviceless": target_topology is not None,
          "world_size": b_world_size,
          "num_partitions": b_num_partitions,
          "is_subslice": b_subslice_bounds is not None,
          "device_assignment": (
              list(b_exec_da)
              if (has_collectives and b_exec_da is not None)
              else []
          ),
          "device_assignment_permutation_invariant": b_da_perm_inv,
          "rank_weights_file_template": rank_weights_file_template,
          "process_groups": pg_manifest_entries,
      }
      if b_subslice_bounds is not None:
        spmd_manifest["subslice_bounds"] = list(b_subslice_bounds)
      if partition_world_ranks:
        spmd_manifest["partition_world_ranks"] = partition_world_ranks
      if component_partition_world_ranks:
        spmd_manifest["component_partition_world_ranks"] = (
            component_partition_world_ranks
        )
      bucket_dict["spmd"] = spmd_manifest
    buckets_manifest.append(bucket_dict)

  assert compat_info is not None
  manifest: dict[str, Any] = {
      "schema_version": _MANIFEST_SCHEMA_VERSION,
      "model_name": validated_model_name,
      "compat_policy": parsed_opts.compat_policy,
      "weights_blob_file": weights_blob_file,
      "weights_blob_size": weights_blob_size,
      "deviceless": target_topology is not None,
      "compatibility": compat_info,
      "in_spec": in_spec_str,
      "out_spec": out_spec_str,
      "constants": constants_manifest,
  }
  if use_buckets:
    manifest["buckets"] = buckets_manifest
  else:
    manifest.update(buckets_manifest[0])

  # Validate the finished manifest against the real C++ parser before writing
  # any artifacts so writer/reader invariants cannot drift silently.
  tpu_torch_compile.validate_aot_manifest(json.dumps(manifest))

  if coordinate_compile_and_publish:
    assert attempt_id is not None
    _publish_coordinated_artifacts(
        attempt_id=attempt_id,
        rank=rank,
        shared_writer_only=all_same_package_path,
        out_path=out_path,
        validated_model_name=validated_model_name,
        parsed_opts=parsed_opts,
        extra_artifacts=extra_artifacts,
        constants=constants,
        weights_blob_size=weights_blob_size,
        resolved_ext_weights_path=plan.resolved_ext_weights_path,
        rank_weights_file_template=rank_weights_file_template,
        manifest=manifest,
        wrapper_metadata=wrapper_metadata,
    )
    return str(out_path)

  _publish_independent_artifacts(
      out_path=out_path,
      validated_model_name=validated_model_name,
      parsed_opts=parsed_opts,
      extra_artifacts=extra_artifacts,
      constants=constants,
      weights_blob_size=weights_blob_size,
      resolved_ext_weights_path=plan.resolved_ext_weights_path,
      manifest=manifest,
      wrapper_metadata=wrapper_metadata,
  )
  return str(out_path)
