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

from collections.abc import Mapping, Sequence
import ctypes
import dataclasses
import json
import os
import pathlib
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


def _is_physically_contiguous_layout(
    shape: Sequence[int], stride: Sequence[int], storage_offset: int
) -> bool:
  if storage_offset != 0 or len(shape) != len(stride):
    return False
  if any(dim == 0 for dim in shape):
    return True
  expected_stride = 1
  for i in range(len(shape) - 1, -1, -1):
    dim = shape[i]
    if dim > 1 and stride[i] != expected_stride:
      return False
    expected_stride *= max(dim, 1)
  return True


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
  # Remove stale optional artifacts when overwriting an existing unpacked dir.
  if stablehlo_bytes is None:
    (out_dir / f"{model_name}.stablehlo.mlirbc").unlink(missing_ok=True)
  if weights_blob_size == 0:
    for stale_blob in out_dir.glob("*.blob"):
      stale_blob.unlink(missing_ok=True)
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
  from Python (`torch._inductor.aoti_load_package`) or from Python-free C++
  (`torch_tpu::Init()` + `torch::inductor::AOTIModelPackageLoader`).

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

  # Lower from Export IR to Core ATen functional IR so buffer and user-input
  # mutations become explicit `BUFFER_MUTATION` / `USER_INPUT_MUTATION` specs.
  exported_program = exported_program.run_decompositions({})

  signature = exported_program.graph_signature
  placeholder_by_name = {
      n.name: n for n in exported_program.graph.nodes if n.op == "placeholder"
  }

  constants: list[_ConstantEntry] = []
  fqn_to_constant_idx: dict[str, int] = {}
  user_inputs: list[dict[str, Any]] = []
  user_input_name_to_idx: dict[str, int] = {}
  pjrt_inputs: list[dict[str, Any]] = []
  trace_args: list[torch.Tensor] = []

  for spec in signature.input_specs:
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
      user_idx = len(user_inputs)
      user_input_name_to_idx[spec.arg.name] = user_idx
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

  exported_mlir = export.fx_to_mlir(
      exported_program.graph_module,
      trace_args,
      build_mlir_module=parsed_opts.embed_stablehlo,
      module_name=validated_model_name,
  )
  if exported_mlir.is_noop or exported_mlir.aot_output_plan is None:
    raise tt_errors.tt_error(
        ValueError,
        "cannot AOT-package a no-op exported program with zero tensor outputs",
    )

  output_plan = exported_mlir.aot_output_plan
  if len(output_plan.output_indices) != len(signature.output_specs):
    raise tt_errors.tt_error(  # ERROR_COV_INFEASIBLE=Internal FX output cardinality invariant.
        RuntimeError,
        f"expected {len(signature.output_specs)} traced outputs matching"
        f" output_specs, got {len(output_plan.output_indices)}",
    )

  buffer_mutations: list[dict[str, int]] = []
  user_input_mutations: list[dict[str, int]] = []
  user_outputs: list[dict[str, Any]] = []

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
    elif out_spec.kind == graph_signature.OutputKind.USER_OUTPUT:
      if not isinstance(out_spec.arg, graph_signature.TensorArgument):
        raise tt_errors.tt_error(  # ERROR_COV_INFEASIBLE=Non-tensor outputs rejected by mlir_idx is None.
            ValueError,
            f"expected TensorArgument for USER_OUTPUT, got {out_spec.arg}",
        )
      result_tensor = exported_mlir.mlir_result_tensors[mlir_idx]
      shape, stride, storage_offset = output_plan.expected_layouts[mlir_idx]
      if (
          result_tensor.dtype == torch.float4_e2m1fn_x2
          and not _is_physically_contiguous_layout(
              shape, stride, storage_offset
          )
      ):
        raise tt_errors.tt_error(
            ValueError,
            "non-contiguous or offset float4_e2m1fn_x2 user output layout is"
            " not supported for AOT packaging",
        )
      user_outputs.append({
          "mlir_output_idx": mlir_idx,
          "dtype": _dtype_to_manifest_str(result_tensor.dtype),
          "shape": list(shape),
          "stride": list(stride),
          "storage_offset": storage_offset,
      })
    else:
      raise tt_errors.tt_error(
          ValueError,
          f"unsupported output spec {out_spec.kind.name} for AOT packaging",
      )

  pjrt_bytes = tpu_torch_compile.serialize_executable(exported_mlir.executable)
  stablehlo_bytes = (
      exported_mlir.serialize_portable_artifact()
      if parsed_opts.embed_stablehlo
      else None
  )
  weights_blob_size = _plan_weights_blob(constants)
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
          for entry in constants
      ],
      "user_inputs": user_inputs,
      "pjrt_inputs": pjrt_inputs,
      "buffer_mutations": buffer_mutations,
      "user_input_mutations": user_input_mutations,
      "user_outputs": user_outputs,
  }

  wrapper_metadata: dict[str, str] = {
      **parsed_opts.metadata,
      "AOTI_DEVICE_KEY": "tpu",
      "AOTI_MODEL_NAME": validated_model_name,
  }

  if parsed_opts.unpacked:
    model_dir = out_path / "data" / "aotinductor" / validated_model_name
    _write_artifacts_to_dir(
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
    _package.package_pt2(
        str(out_path),
        aoti_files={validated_model_name: aoti_artifact_paths},
    )
  return str(out_path)
