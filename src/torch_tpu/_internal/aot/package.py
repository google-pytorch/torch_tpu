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

from collections.abc import Mapping, Sequence, Set as AbstractSet
import ctypes
import dataclasses
import json
import math
import operator
import os
import pathlib
import shutil
import tempfile
from typing import Any

import torch
import torch.export
from torch.export import graph_signature
from torch.export.pt2_archive import _package
from torch.export.pt2_archive import _package_weights
import torch.utils._pytree as pytree
from torch_tpu._internal import errors as tt_errors
from torch_tpu._internal.compile import tpu_torch_compile
from torch_tpu._internal.export import export
from torch_tpu._internal.utils import annotations
from torch_tpu._internal.utils import fx_utils

_MANIFEST_SCHEMA_VERSION = 1
_BLOB_ALIGNMENT = 64
_ALLOWED_OPTIONS = frozenset({
    "compat_policy",
    "embed_stablehlo",
    "metadata",
    "unpacked",
})
_ALLOWED_COMPAT_POLICIES = frozenset({
    "fail_closed",
    "recompile_from_stablehlo",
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


@dataclasses.dataclass(frozen=True)
class _ParsedOptions:
  """Validated packaging options for `aot_compile_and_package`."""

  compat_policy: str
  embed_stablehlo: bool
  unpacked: bool
  metadata: dict[str, str]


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

  return _ParsedOptions(
      compat_policy=compat_policy,
      embed_stablehlo=embed_stablehlo,
      unpacked=unpacked,
      metadata=dict(raw_metadata),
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
  return owned


def _write_artifacts_to_dir(
    out_dir: pathlib.Path,
    model_name: str,
    pjrt_bytes: bytes,
    stablehlo_bytes: bytes | None,
    constants: Sequence[_ConstantEntry],
    weights_blob_size: int,
    manifest: dict[str, Any],
    wrapper_metadata: dict[str, str],
) -> list[str]:
  out_dir.mkdir(parents=True, exist_ok=True)
  artifact_paths: list[str] = []

  wrapper_so_path = out_dir / f"{model_name}.wrapper.so"
  wrapper_so_path.write_bytes(b"")
  artifact_paths.append(str(wrapper_so_path))

  wrapper_meta_path = out_dir / f"{model_name}.wrapper_metadata.json"
  wrapper_meta_path.write_text(json.dumps(wrapper_metadata, indent=2))
  artifact_paths.append(str(wrapper_meta_path))

  pjrt_path = out_dir / f"{model_name}.pjrt"
  pjrt_path.write_bytes(pjrt_bytes)
  artifact_paths.append(str(pjrt_path))

  if stablehlo_bytes is not None:
    stablehlo_path = out_dir / f"{model_name}.stablehlo.mlirbc"
    stablehlo_path.write_bytes(stablehlo_bytes)
    artifact_paths.append(str(stablehlo_path))

  if weights_blob_size > 0:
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
    pjrt_bytes: bytes,
    stablehlo_bytes: bytes | None,
    constants: Sequence[_ConstantEntry],
    weights_blob_size: int,
    manifest: dict[str, Any],
    wrapper_metadata: dict[str, str],
) -> None:
  """Stages a complete unpacked model generation and swaps it into `model_dir`."""
  prev_owned: set[str] = set()
  prev_manifest_path = model_dir / "tpu_manifest.json"
  if prev_manifest_path.is_file():
    try:
      prev_manifest = json.loads(prev_manifest_path.read_text())
      if isinstance(prev_manifest, Mapping):
        prev_owned = _collect_manifest_owned_files(prev_manifest)
    except (OSError, json.JSONDecodeError):
      prev_owned = set()

  model_dir.parent.mkdir(parents=True, exist_ok=True)
  staging_dir = pathlib.Path(
      tempfile.mkdtemp(prefix=f".{model_name}.staging.", dir=model_dir.parent)
  )
  try:
    staged_paths = _write_artifacts_to_dir(
        staging_dir,
        model_name,
        pjrt_bytes,
        stablehlo_bytes,
        constants,
        weights_blob_size,
        manifest,
        wrapper_metadata,
    )
    model_dir.mkdir(parents=True, exist_ok=True)
    # Replace all non-manifest artifacts first, then commit tpu_manifest.json
    # last so an error during staging never modifies the prior generation.
    staged_manifest: pathlib.Path | None = None
    for path_str in staged_paths:
      src = pathlib.Path(path_str)
      if src.name == "tpu_manifest.json":
        staged_manifest = src
        continue
      os.replace(src, model_dir / src.name)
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
  finally:
    shutil.rmtree(staging_dir, ignore_errors=True)


@dataclasses.dataclass(frozen=True)
class _ExtractedSignatureInputs:
  constants: list[_ConstantEntry]
  fqn_to_constant_idx: dict[str, int]
  user_inputs: list[dict[str, Any]]
  user_input_name_to_idx: dict[str, int]
  arg_idx_to_user_input: dict[int, int]
  pjrt_inputs: list[dict[str, Any]]
  trace_args: list[torch.Tensor]
  merged_noncontig_labels: dict[str, str]
  merged_numels: dict[str, int]
  placeholder_labels: dict[str, str]


def _extract_signature_inputs_and_trace_args(
    exported_program: torch.export.ExportedProgram,
    orig_noncontig_labels: Mapping[str, str],
    orig_numels: Mapping[str, int],
    post_noncontig_labels: Mapping[str, str],
    post_numels: Mapping[str, int],
) -> _ExtractedSignatureInputs:
  """Extracts lifted constants, user inputs, and FX trace args from signature."""
  signature = exported_program.graph_signature
  placeholder_by_name = {
      n.name: n for n in exported_program.graph.nodes if n.op == "placeholder"
  }

  constants: list[_ConstantEntry] = []
  fqn_to_constant_idx: dict[str, int] = {}
  user_inputs: list[dict[str, Any]] = []
  user_input_name_to_idx: dict[str, int] = {}
  arg_idx_to_user_input: dict[int, int] = {}
  pjrt_inputs: list[dict[str, Any]] = []
  trace_args: list[torch.Tensor] = []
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
      trace_args.append(tpu_torch_compile.placeholder(shape, tensor.dtype))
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
      shape = _extract_static_shape(raw_shape, spec.arg.name)
      placeholder_labels[spec.arg.name] = f"user input {spec.arg.name!r}"
      merged_numels[spec.arg.name] = (
          post_numels.get(spec.arg.name)
          or orig_numels.get(spec.arg.name)
          or (math.prod(shape) if shape else 1)
      )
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
          "shape": shape,
      })
      pjrt_inputs.append({"kind": "user_input", "index": user_idx})
      trace_args.append(tpu_torch_compile.placeholder(shape, dtype))
    else:
      raise tt_errors.tt_error(
          ValueError,
          f"unsupported input spec {spec.kind.name} for AOT packaging",
      )
  return _ExtractedSignatureInputs(
      constants=constants,
      fqn_to_constant_idx=fqn_to_constant_idx,
      user_inputs=user_inputs,
      user_input_name_to_idx=user_input_name_to_idx,
      arg_idx_to_user_input=arg_idx_to_user_input,
      pjrt_inputs=pjrt_inputs,
      trace_args=trace_args,
      merged_noncontig_labels=merged_noncontig_labels,
      merged_numels=merged_numels,
      placeholder_labels=placeholder_labels,
  )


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
  mlir_idx_to_mutated_user_input: dict[int, int] = {}
  user_outputs: list[dict[str, Any]] = []

  # First pass: validate output specs and collect mutations so user outputs can
  # map views of mutated user inputs directly to `user_input_view`.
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
        raise tt_errors.tt_error(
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


def _publish_aot_output(
    out_path: pathlib.Path,
    validated_model_name: str,
    parsed_opts: _ParsedOptions,
    pjrt_bytes: bytes,
    stablehlo_bytes: bytes | None,
    constants: Sequence[_ConstantEntry],
    weights_blob_size: int,
    manifest: dict[str, Any],
) -> str:
  """Publishes packaged artifacts to an unpacked directory or `.pt2` archive."""
  wrapper_metadata: dict[str, str] = {
      **parsed_opts.metadata,
      "AOTI_DEVICE_KEY": "tpu",
      "AOTI_MODEL_NAME": validated_model_name,
  }
  if parsed_opts.unpacked:
    model_dir = out_path / "data" / "aotinductor" / validated_model_name
    _publish_unpacked_generation(
        model_dir,
        validated_model_name,
        pjrt_bytes,
        stablehlo_bytes,
        constants,
        weights_blob_size,
        manifest,
        wrapper_metadata,
    )
    return str(out_path)

  out_path.parent.mkdir(parents=True, exist_ok=True)
  with tempfile.TemporaryDirectory() as tmp_dir:
    artifact_paths = _write_artifacts_to_dir(
        pathlib.Path(tmp_dir),
        validated_model_name,
        pjrt_bytes,
        stablehlo_bytes,
        constants,
        weights_blob_size,
        manifest,
        wrapper_metadata,
    )
    aoti_artifact_paths: list[str | _package_weights.Weights] = list(
        artifact_paths
    )
    # Stage inside a sibling temp directory using the exact target filename so
    # PyTorch's `package_pt2` derives the expected archive prefix
    # (`out_path.stem`) while `os.replace` stays atomic on the same filesystem.
    tmp_zip_dir = pathlib.Path(
        tempfile.mkdtemp(prefix=f".{out_path.name}.", dir=out_path.parent)
    )
    tmp_zip = tmp_zip_dir / out_path.name
    try:
      _package.package_pt2(
          str(tmp_zip),
          aoti_files={validated_model_name: aoti_artifact_paths},
      )
      os.replace(tmp_zip, out_path)
    finally:
      shutil.rmtree(tmp_zip_dir, ignore_errors=True)
  return str(out_path)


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
  PJRT executable, an external 64-byte-aligned weight blob, optional embedded
  StableHLO portable bytecode, and `tpu_manifest.json`. It can be loaded either
  from Python (`torch._inductor.aoti_load_package` for default
  `model_name="model"`, or `torch._inductor.package.load_package` /
  `AOTIModelPackageLoader` for non-default `model_name`) or from Python-free
  C++ (`torch_tpu::Init()` + `torch::inductor::AOTIModelPackageLoader`).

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

  Args:
    exported_program: Static-shape `torch.export.ExportedProgram` to compile.
    package_path: Output `.pt2` archive path (or root directory when
      `options={"unpacked": True}`).
    model_name: Model subdirectory name inside `data/aotinductor/`.
    options: Optional packaging configuration supporting:  * `compat_policy`:
      `"fail_closed"` (default) or `"recompile_from_stablehlo"`. *
      `embed_stablehlo`: Whether to embed `<model_name>.stablehlo.mlirbc`.
      Defaults to `True` for `"recompile_from_stablehlo"` and `False` for
      `"fail_closed"`. * `unpacked`: If `True`, writes an extracted `.pt2`
      directory layout instead of a zip archive. Defaults to `False`. *
      `metadata`: Optional `dict[str, str]` merged into
      `<model_name>.wrapper_metadata.json`.

  Returns:
    The string path to the generated `.pt2` archive or unpacked directory.
  """
  if not isinstance(exported_program, torch.export.ExportedProgram):
    raise tt_errors.tt_error(
        TypeError,
        "expected exported_program to be a torch.export.ExportedProgram, got"
        f" {tt_errors.to_string(type(exported_program))}",
    )

  validated_model_name = _validate_model_name(model_name)
  parsed_opts = _parse_options(options)
  out_path = _validate_package_path(package_path, parsed_opts.unpacked)

  # Capture pre-decomposition placeholder/constant layouts so storage-sensitive
  # ops reading non-contiguous or nonzero-offset storage are caught even if
  # `run_decompositions({})` normalizes placeholder metadata.
  orig_noncontig_labels, orig_numels = _collect_original_input_layout_info(
      exported_program
  )

  # Lower from Export IR to Core ATen functional IR so buffer and user-input
  # mutations become explicit `BUFFER_MUTATION` / `USER_INPUT_MUTATION` specs.
  exported_program = exported_program.run_decompositions({})
  post_noncontig_labels, post_numels = _collect_original_input_layout_info(
      exported_program
  )
  signature = exported_program.graph_signature
  sig_inputs = _extract_signature_inputs_and_trace_args(
      exported_program,
      orig_noncontig_labels,
      orig_numels,
      post_noncontig_labels,
      post_numels,
  )

  _validate_no_unsupported_storage_sensitive_ops(
      exported_program.graph_module,
      sig_inputs.merged_noncontig_labels,
      sig_inputs.merged_numels,
      sig_inputs.placeholder_labels,
  )

  exported_mlir = export.fx_to_mlir(
      exported_program.graph_module,
      sig_inputs.trace_args,
      build_mlir_module=parsed_opts.embed_stablehlo,
      module_name=validated_model_name,
      preserve_output_aliases=True,
  )
  if exported_mlir.is_noop or exported_mlir.aot_output_plan is None:
    raise tt_errors.tt_error(
        ValueError,
        "cannot AOT-package a no-op exported program with zero tensor outputs",
    )

  output_plan = exported_mlir.aot_output_plan
  buffer_mutations, user_input_mutations, user_outputs = (
      _build_mutation_and_output_specs(
          signature,
          output_plan,
          exported_mlir.mlir_result_tensors,
          sig_inputs.user_inputs,
          sig_inputs.fqn_to_constant_idx,
          sig_inputs.user_input_name_to_idx,
          sig_inputs.arg_idx_to_user_input,
      )
  )

  executable = exported_mlir.executable
  if executable is None:
    raise tt_errors.tt_error(  # ERROR_COV_INFEASIBLE=Live non-noop FX compilation always returns an executable.
        RuntimeError,
        "expected compiled PJRT executable for live AOT packaging",
    )
  pjrt_bytes = tpu_torch_compile.serialize_executable(executable)
  stablehlo_bytes = (
      exported_mlir.serialize_portable_artifact()
      if parsed_opts.embed_stablehlo
      else None
  )
  weights_blob_size = _plan_weights_blob(sig_inputs.constants)
  compat_info = tpu_torch_compile.get_runtime_compatibility_info()

  call_spec = exported_program.call_spec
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

  manifest: dict[str, Any] = {
      "schema_version": _MANIFEST_SCHEMA_VERSION,
      "model_name": validated_model_name,
      "executable_file": f"{validated_model_name}.pjrt",
      "stablehlo_file": (
          f"{validated_model_name}.stablehlo.mlirbc"
          if stablehlo_bytes is not None
          else ""
      ),
      "compat_policy": parsed_opts.compat_policy,
      "weights_blob_file": (
          f"{validated_model_name}_weights.blob"
          if weights_blob_size > 0
          else ""
      ),
      "weights_blob_size": weights_blob_size,
      "compatibility": compat_info,
      "in_spec": in_spec_str,
      "out_spec": out_spec_str,
      "updates_default_generator_state": bool(
          exported_mlir.updates_default_generator_state
      ),
      "mlir_output_count": len(output_plan.expected_layouts),
      "constants": [
          {
              "name": entry.name,
              "original_fqn": entry.original_fqn,
              "kind": entry.kind,
              "dtype": entry.dtype_str,
              "shape": entry.shape,
              "blob_offset": entry.blob_offset,
              "blob_nbytes": entry.blob_nbytes,
          }
          for entry in sig_inputs.constants
      ],
      "user_inputs": sig_inputs.user_inputs,
      "pjrt_inputs": sig_inputs.pjrt_inputs,
      "buffer_mutations": buffer_mutations,
      "user_input_mutations": user_input_mutations,
      "user_outputs": user_outputs,
  }

  # Validate the finished manifest against the real C++ parser before writing
  # any artifacts so writer/reader invariants cannot drift silently.
  tpu_torch_compile.validate_aot_manifest(json.dumps(manifest))

  return _publish_aot_output(
      out_path,
      validated_model_name,
      parsed_opts,
      pjrt_bytes,
      stablehlo_bytes,
      sig_inputs.constants,
      weights_blob_size,
      manifest,
  )
