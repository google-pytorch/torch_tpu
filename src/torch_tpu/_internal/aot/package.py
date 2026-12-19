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
import itertools
import json
import os
import pathlib
import tempfile
from typing import Any

import torch
import torch.distributed as dist
import torch.export
from torch.export import graph_signature
from torch.export.pt2_archive import _package
from torch.export.pt2_archive import _package_weights
import torch.utils._pytree as pytree
from torch_tpu._internal import errors as tt_errors
from torch_tpu._internal.compile import tpu_torch_compile
from torch_tpu._internal.distributed import collective_ops
from torch_tpu._internal.distributed import process_group_utils
from torch_tpu._internal.distributed import spmd_util
from torch_tpu._internal.distributed import tpu_distributed
from torch_tpu._internal.export import export
from torch_tpu._internal.utils import annotations

_MANIFEST_SCHEMA_VERSION = 1
_BLOB_ALIGNMENT = 64
_SPMD_PACKAGE_SEQ = itertools.count()
_ALLOWED_OPTIONS = frozenset({
    "compat_policy",
    "embed_stablehlo",
    "metadata",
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


@dataclasses.dataclass(frozen=True)
class _ParsedOptions:
  """Validated packaging options for `aot_compile_and_package`."""

  compat_policy: str
  embed_stablehlo: bool
  unpacked: bool
  weights_mode: str
  weights_path: str | None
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
        weights_mode="embedded",
        weights_path=None,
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
      weights_mode=weights_mode,
      weights_path=weights_path_str,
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
    group_name = str(group)
    # pylint: disable=protected-access
    pg = dist.distributed_c10d._resolve_process_group(
        dist.distributed_c10d.GroupName(group_name)
    )
    # pylint: enable=protected-access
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
      for inp in node.all_input_nodes:
        if inp.op == "get_attr" and isinstance(inp.target, str):
          attr = getattr(module, inp.target, None)
          if isinstance(attr, torch.fx.GraphModule):
            _visit_module(attr)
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


def _write_artifacts_to_dir(
    out_dir: pathlib.Path,
    model_name: str,
    pjrt_bytes: bytes,
    stablehlo_bytes: bytes | None,
    constants: Sequence[_ConstantEntry] | None,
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

  if constants is not None and weights_blob_size > 0:
    blob_path = out_dir / f"{model_name}_weights.blob"
    _write_weights_blob_file(blob_path, constants, weights_blob_size)
    artifact_paths.append(str(blob_path))

  manifest_path = out_dir / "tpu_manifest.json"
  manifest_path.write_text(json.dumps(manifest, indent=2))
  artifact_paths.append(str(manifest_path))

  return artifact_paths


def _exchange_spmd_package_metadata(
    seq: int,
    local_payload: Mapping[str, Any],
) -> list[dict[str, Any]]:
  """Exchanges per-rank SPMD packaging metadata via the default c10d Store."""
  rank = dist.get_rank()
  world_size = dist.get_world_size()
  store = dist.distributed_c10d._get_default_store()  # pylint: disable=protected-access
  key_prefix = f"torchtpu_aot_pkg_sym:{seq}:"
  store.set(f"{key_prefix}{rank}", json.dumps(local_payload))
  keys = [f"{key_prefix}{r}" for r in range(world_size)]
  raw_entries = [store.get(k) for k in keys]
  return [json.loads(raw.decode("utf-8")) for raw in raw_entries]


def _spmd_store_barrier(seq: int, phase: str) -> None:
  """Synchronizes all distributed ranks on a named store key phase."""
  rank = dist.get_rank()
  world_size = dist.get_world_size()
  store = dist.distributed_c10d._get_default_store()  # pylint: disable=protected-access
  key_prefix = f"torchtpu_aot_pkg_sync:{seq}:{phase}:"
  store.set(f"{key_prefix}{rank}", "1")
  store.wait([f"{key_prefix}{r}" for r in range(world_size)])


@dataclasses.dataclass(frozen=True)
class _SpmdCoordinationResult:
  """Cross-rank coordination outputs for multi-rank AOT packaging."""

  all_subgroups: list[list[list[int]]]
  all_partition_replica_groups: list[list[list[int]]]
  partition_world_ranks: list[int]
  component_partition_world_ranks: list[list[int]]
  all_same_package_path: bool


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
  return all_same_package_path


def _validate_spmd_coordination_symmetry(
    all_payloads: Sequence[Mapping[str, Any]],
    group_entries: Sequence[tuple[str, int, list[int]]],
    world_size: int,
    *,
    weights_mode: str,
    all_same_package_path: bool,
    has_collectives: bool,
) -> list[list[list[int]]]:
  """Verifies cross-rank option/executable/subgroup symmetry and returns subgroups."""
  ref = all_payloads[0]
  any_collectives = has_collectives or any(
      bool(p["group_sizes"]) for p in all_payloads
  )
  check_symmetry = (
      any_collectives
      or any(p["weights_mode"] == "sharded" for p in all_payloads)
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
          p["rank"] for p in all_payloads if p[opt_field] != ref[opt_field]
      ]
      if opt_mismatches:
        raise tt_errors.tt_error(
            ValueError,
            f"symmetry mismatch for {opt_field} on ranks {opt_mismatches}"
            f" compared to rank 0 ({ref[opt_field]})",
            is_user_message=True,
        )

  unique_paths = {p["package_path"] for p in all_payloads}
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
    return []

  group_size_mismatches = [
      p["rank"] for p in all_payloads if p["group_sizes"] != ref["group_sizes"]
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
    for p in all_payloads:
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

  uid_mismatches = [
      p["rank"] for p in all_payloads if p["exec_uid"] != ref["exec_uid"]
  ]
  if uid_mismatches:
    raise tt_errors.tt_error(
        RuntimeError,
        "executable symmetry check failed: ranks"
        f" {uid_mismatches} compiled a different PJRT executable than rank 0"
        f" (unique_identifier={ref['exec_uid']!r})",
        is_user_message=True,
    )

  for field in (
      "num_partitions",
      "is_subslice",
      "subslice_bounds",
      "weights_blob_size",
      "constants_schema",
  ):
    mismatched_ranks = [
        p["rank"] for p in all_payloads if p[field] != ref[field]
    ]
    if mismatched_ranks:
      if field == "constants_schema":
        ref_summary = ", ".join(
            f"{name} ({dtype} {shape})" for name, dtype, shape in ref[field]
        )
      else:
        ref_summary = str(ref[field])
      raise tt_errors.tt_error(
          ValueError,
          f"symmetry mismatch for {field} on ranks {mismatched_ranks}"
          f" compared to rank 0 ({ref_summary})",
          is_user_message=True,
      )
  return all_subgroups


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
  if (
      has_collectives
      and subslice_bounds is None
      and exec_da is not None
      and len(exec_da) == world_size
  ):
    if all(int(d) in dev_to_rank for d in exec_da):
      partition_world_ranks = [dev_to_rank[int(d)] for d in exec_da]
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
    comps = sorted(seen_comps.values(), key=lambda c: min(c))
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
  return (
      partition_world_ranks,
      component_partition_world_ranks,
      all_partition_replica_groups,
  )


def _coordinate_spmd_packaging(
    seq: int,
    *,
    has_collectives: bool,
    exec_uid: str,
    exec_da: Sequence[int] | None,
    loaded_da: Sequence[int] | None,
    num_partitions: int,
    subslice_bounds: Sequence[int] | None,
    group_entries: Sequence[tuple[str, int, list[int]]],
    weights_blob_size: int,
    constants: Sequence[_ConstantEntry],
    out_path: pathlib.Path,
    weights_mode: str,
    compat_policy: str,
    embed_stablehlo: bool,
    unpacked: bool,
    model_name: str,
    external_weights_path: str | None,
) -> _SpmdCoordinationResult:
  """Coordinates multi-rank packaging paths and verifies SPMD symmetry."""
  rank = dist.get_rank()
  resolved_pkg_path = os.path.abspath(os.fspath(out_path))
  resolved_ext_weights_path = (
      os.path.abspath(external_weights_path.replace("{rank}", str(rank)))
      if (
          weights_mode == "external"
          and external_weights_path is not None
          and weights_blob_size > 0
      )
      else ""
  )
  local_payload = {
      "rank": rank,
      "global_device_id": int(tpu_distributed.global_device_id()),
      "exec_uid": exec_uid,
      "loaded_da": list(loaded_da) if loaded_da is not None else None,
      "num_partitions": num_partitions,
      "is_subslice": subslice_bounds is not None,
      "subslice_bounds": (
          list(subslice_bounds) if subslice_bounds is not None else None
      ),
      "group_sizes": [g[1] for g in group_entries],
      "group_member_ranks": [g[2] for g in group_entries],
      "weights_blob_size": weights_blob_size,
      "weights_mode": weights_mode,
      "compat_policy": compat_policy,
      "embed_stablehlo": embed_stablehlo,
      "unpacked": unpacked,
      "model_name": model_name,
      "constants_schema": [
          [c.original_fqn, c.dtype_str, c.shape] for c in constants
      ],
      "package_path": resolved_pkg_path,
      "external_weights_path": resolved_ext_weights_path,
  }
  all_payloads = _exchange_spmd_package_metadata(seq, local_payload)
  world_size = len(all_payloads)

  all_same_package_path = _validate_spmd_coordination_paths(
      all_payloads, world_size
  )
  all_subgroups = _validate_spmd_coordination_symmetry(
      all_payloads,
      group_entries,
      world_size,
      weights_mode=weights_mode,
      all_same_package_path=all_same_package_path,
      has_collectives=has_collectives,
  )
  (
      partition_world_ranks,
      component_partition_world_ranks,
      all_partition_replica_groups,
  ) = _compute_spmd_partition_mappings(
      all_payloads,
      all_subgroups,
      has_collectives=has_collectives,
      subslice_bounds=subslice_bounds,
      exec_da=exec_da,
      num_partitions=num_partitions,
      world_size=world_size,
  )

  return _SpmdCoordinationResult(
      all_subgroups=all_subgroups,
      all_partition_replica_groups=all_partition_replica_groups,
      partition_world_ranks=partition_world_ranks,
      component_partition_world_ranks=component_partition_world_ranks,
      all_same_package_path=all_same_package_path,
  )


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
  (`torch._inductor.aoti_load_package`) or from Python-free C++
  (`torch_tpu::Init()` + `torch::inductor::AOTIModelPackageLoader`).

  Multi-chip SPMD graphs containing collectives must have full
  `@torch.tpu.distributed.spmd_safe` coverage on the exported computation.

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
      `weights_mode`: `"embedded"` (default, stores `<model_name>_weights.blob`
      in package), `"external"` (omits weights from package so callers supply
      weights at load time or via `weights_path`), or `"sharded"` (requires
      `unpacked=True`; rank 0 writes shared `.pjrt`/manifest and each rank
      writes `<model_name>_weights_rank_<rank>.bin`). * `weights_path`: Optional
      external weight blob output path (supports `"{rank}"` formatting) when
      `weights_mode="external"`. * `metadata`: Optional `dict[str, str]` merged
      into `<model_name>.wrapper_metadata.json`.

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

  is_fully_spmd_safe = _is_graph_fully_spmd_safe(exported_program.graph_module)

  # Lower from Export IR to Core ATen functional IR so buffer and user-input
  # mutations become explicit `BUFFER_MUTATION` / `USER_INPUT_MUTATION` specs.
  exported_program = exported_program.run_decompositions({})

  has_collectives, group_entries = _extract_collective_groups(
      exported_program.graph_module
  )
  if has_collectives and not is_fully_spmd_safe:
    raise tt_errors.tt_error(
        ValueError,
        "cannot AOT-package graph containing collectives without full"
        " @torch.tpu.distributed.spmd_safe coverage; decorate the exported"
        " function or forward method with @torch.tpu.distributed.spmd_safe",
    )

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

  if is_fully_spmd_safe:
    tpu_distributed.enter_spmd_safe_region()
  try:
    exported_mlir = export.fx_to_mlir(
        exported_program.graph_module,
        trace_args,
        build_mlir_module=parsed_opts.embed_stablehlo,
        module_name=validated_model_name,
    )
  finally:
    if is_fully_spmd_safe:
      tpu_distributed.exit_spmd_safe_region()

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
  world_size = int(compat_info["num_devices"])

  if parsed_opts.weights_mode == "sharded" and (
      world_size <= 1
      or not dist.is_initialized()
      or dist.get_world_size() != world_size
  ):
    dist_world_size = dist.get_world_size() if dist.is_initialized() else 0
    raise tt_errors.tt_error(
        ValueError,
        "expected an initialized distributed process group with world_size > 1"
        f" matching runtime num_devices ({world_size}) for weights_mode"
        f" 'sharded', got dist_initialized={dist.is_initialized()},"
        f" dist_world_size={dist_world_size}",
    )

  exec_da = exported_mlir.executable.device_assignment()
  loaded_da = exported_mlir.executable.loaded_device_assignment()
  if has_collectives and not exec_da:
    raise tt_errors.tt_error(  # ERROR_COV_INFEASIBLE=TPU PJRT executables with collectives always carry a device assignment.
        RuntimeError,
        "compiled PJRT executable with collectives is missing a device"
        " assignment",
    )
  subslice_bounds = exported_mlir.executable.subslice_bounds()
  num_partitions = len(exec_da) if (has_collectives and exec_da) else 1
  if (
      has_collectives
      and num_partitions < world_size
      and (subslice_bounds is None)
  ):
    raise tt_errors.tt_error(
        ValueError,
        "sub-mesh AOT packaging requires a contiguous axis-aligned TPU"
        f" subslice for {num_partitions} partitions on {world_size} devices",
    )

  exec_uid = exported_mlir.executable.executable_unique_identifier()

  dist_active = dist.is_initialized() and dist.get_world_size() > 1
  all_subgroups = [[member_ranks] for _, _, member_ranks in group_entries]
  all_partition_replica_groups: list[list[list[int]]] = (
      [[[0]] for _ in group_entries]
      if (has_collectives and not dist_active)
      else []
  )
  partition_world_ranks: list[int] = (
      [0]
      if (has_collectives and subslice_bounds is None and num_partitions == 1)
      else []
  )
  component_partition_world_ranks: list[list[int]] = []
  all_same_package_path = False
  spmd_seq: int | None = None
  if dist_active:
    spmd_seq = next(_SPMD_PACKAGE_SEQ)
    coord = _coordinate_spmd_packaging(
        spmd_seq,
        has_collectives=has_collectives,
        exec_uid=exec_uid,
        exec_da=exec_da,
        loaded_da=loaded_da,
        num_partitions=num_partitions,
        subslice_bounds=subslice_bounds,
        group_entries=group_entries,
        weights_blob_size=weights_blob_size,
        constants=constants,
        out_path=out_path,
        weights_mode=parsed_opts.weights_mode,
        compat_policy=parsed_opts.compat_policy,
        embed_stablehlo=parsed_opts.embed_stablehlo,
        unpacked=parsed_opts.unpacked,
        model_name=validated_model_name,
        external_weights_path=parsed_opts.weights_path,
    )
    all_subgroups = coord.all_subgroups
    all_partition_replica_groups = coord.all_partition_replica_groups
    partition_world_ranks = coord.partition_world_ranks
    component_partition_world_ranks = coord.component_partition_world_ranks
    all_same_package_path = coord.all_same_package_path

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
      "weights_blob_file": weights_blob_file,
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
  if has_collectives or world_size > 1:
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
        pg_entry["partition_replica_groups"] = all_partition_replica_groups[idx]
      pg_manifest_entries.append(pg_entry)
    spmd_manifest: dict[str, Any] = {
        "world_size": world_size,
        "num_partitions": num_partitions,
        "is_subslice": subslice_bounds is not None,
        "device_assignment": (
            list(exec_da) if (has_collectives and exec_da is not None) else []
        ),
        "rank_weights_file_template": rank_weights_file_template,
        "process_groups": pg_manifest_entries,
    }
    if subslice_bounds is not None:
      spmd_manifest["subslice_bounds"] = list(subslice_bounds)
    if partition_world_ranks:
      spmd_manifest["partition_world_ranks"] = partition_world_ranks
    if component_partition_world_ranks:
      spmd_manifest["component_partition_world_ranks"] = (
          component_partition_world_ranks
      )
    manifest["spmd"] = spmd_manifest

  wrapper_metadata: dict[str, str] = {
      **parsed_opts.metadata,
      "AOTI_DEVICE_KEY": "tpu",
      "AOTI_MODEL_NAME": validated_model_name,
  }

  rank = dist.get_rank() if dist.is_initialized() else 0
  embedded_constants = (
      constants if parsed_opts.weights_mode == "embedded" else None
  )
  embedded_weights_blob_size = (
      weights_blob_size if parsed_opts.weights_mode == "embedded" else 0
  )

  if (
      parsed_opts.weights_mode == "external"
      and parsed_opts.weights_path is not None
      and weights_blob_size > 0
  ):
    weights_out_path = pathlib.Path(
        parsed_opts.weights_path.replace("{rank}", str(rank))
    )
    weights_out_path.parent.mkdir(parents=True, exist_ok=True)
    _write_weights_blob_file(weights_out_path, constants, weights_blob_size)

  shared_writer_only = dist_active and all_same_package_path

  if parsed_opts.unpacked:
    model_dir = out_path / "data" / "aotinductor" / validated_model_name
    if not shared_writer_only or rank == 0:
      _write_artifacts_to_dir(
          model_dir,
          validated_model_name,
          pjrt_bytes,
          stablehlo_bytes,
          embedded_constants,
          embedded_weights_blob_size,
          manifest,
          wrapper_metadata,
      )
    if shared_writer_only and spmd_seq is not None:
      _spmd_store_barrier(spmd_seq, "dir_ready")
      if rank != 0 and not (model_dir / "tpu_manifest.json").exists():
        raise tt_errors.tt_error(  # ERROR_COV_INFEASIBLE=Requires non-shared filesystem across ranks.
            RuntimeError,
            f"rank {rank} cannot see shared package written by rank 0 at"
            f" {model_dir!r}; ensure package_path is on a shared filesystem",
        )
    if parsed_opts.weights_mode == "sharded" and weights_blob_size > 0:
      shard_path = model_dir / rank_weights_file_template.replace(
          "{rank}", str(rank)
      )
      _write_weights_blob_file(shard_path, constants, weights_blob_size)
    if shared_writer_only and spmd_seq is not None:
      _spmd_store_barrier(spmd_seq, "shards_ready")
    return str(out_path)

  if not shared_writer_only or rank == 0:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp_dir:
      artifact_paths = _write_artifacts_to_dir(
          pathlib.Path(tmp_dir),
          validated_model_name,
          pjrt_bytes,
          stablehlo_bytes,
          embedded_constants,
          embedded_weights_blob_size,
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
  if shared_writer_only and spmd_seq is not None:
    _spmd_store_barrier(spmd_seq, "pt2_ready")
  return str(out_path)
