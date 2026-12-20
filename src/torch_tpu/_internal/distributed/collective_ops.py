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

"""Defines the collective-op registry used by TorchTPU FX logic."""

import functools
import operator

import torch
from torch.distributed import _functional_collectives as fc
from torch_tpu._internal import errors as tt_errors

# pylint: disable=protected-access
COLLECTIVE_OPS = (
    torch.ops._c10d_functional.all_reduce,
    torch.ops._c10d_functional.all_reduce_,
    torch.ops._c10d_functional.all_reduce_coalesced,
    torch.ops._c10d_functional.all_reduce_coalesced_,
    torch.ops._c10d_functional.all_gather_into_tensor,
    torch.ops._c10d_functional.all_gather_into_tensor_out,
    torch.ops._c10d_functional.all_gather_into_tensor_coalesced,
    torch.ops._c10d_functional.reduce_scatter_tensor,
    torch.ops._c10d_functional.reduce_scatter_tensor_out,
    torch.ops._c10d_functional.reduce_scatter_tensor_coalesced,
    torch.ops._c10d_functional.all_to_all_single,
    torch.ops._c10d_functional.broadcast,
    torch.ops._c10d_functional.broadcast_,
)


def _optional_c10d_ops(*names: str) -> tuple[object, ...]:
  ops = []
  for name in names:
    op = getattr(torch.ops._c10d_functional, name, None)
    if op is not None:
      ops.append(op)
  return tuple(ops)


_P2P_OPS = _optional_c10d_ops("isend", "irecv", "batch_p2p_ops")

_LIST_P2P_OPS = _optional_c10d_ops("batch_p2p_ops")

_WAIT_TENSORS_OP = getattr(torch.ops._c10d_functional, "wait_tensors", None)

_WAIT_TENSOR_OPS = (
    torch.ops._c10d_functional.wait_tensor,
    *((_WAIT_TENSORS_OP,) if _WAIT_TENSORS_OP is not None else ()),
    fc.wait_tensor,
)
# pylint: enable=protected-access

# This module can be imported before TorchTPU's C++ schemas are registered, so
# match backend-local collectives by schema name instead of resolving
# torch.ops.tpu attributes at import time.
_TPU_COLLECTIVE_NAMES = frozenset({
    "tpu::_all_gather_dim",
    "tpu::_reduce_scatter_dim",
})


def is_collective_op(op: object) -> bool:
  """Returns whether an operator is a collective recognized by TorchTPU."""
  op = getattr(op, "overloadpacket", op)
  if op in COLLECTIVE_OPS:
    return True
  default = getattr(op, "default", None)
  schema = getattr(default, "_schema", None)
  return schema is not None and schema.name in _TPU_COLLECTIVE_NAMES


def is_p2p_op(op: object) -> bool:
  """Returns whether `op` is a PyTorch functional P2P op."""
  return getattr(op, "overloadpacket", op) in _P2P_OPS


def is_wait_tensor_op(op: object) -> bool:
  """Returns whether `op` is functional `wait_tensor` or `wait_tensors`."""
  return getattr(op, "overloadpacket", op) in _WAIT_TENSOR_OPS


def is_wait_tensors_op(op: object) -> bool:
  """Returns whether `op` is list-returning functional `wait_tensors`."""
  return (
      _WAIT_TENSORS_OP is not None
      and getattr(op, "overloadpacket", op) is _WAIT_TENSORS_OP
  )


def _is_p2p_ref(node: object) -> bool:
  """Returns whether `node` is a P2P launch, wait, or getitem unpacking one."""
  return isinstance(node, torch.fx.Node) and is_p2p_host_node(node)


def is_p2p_wait_node(node: torch.fx.Node) -> bool:
  """Returns whether `node` waits on P2P handles, rejecting mixed waits."""
  if node.op != "call_function" or not is_wait_tensor_op(node.target):
    return False
  if not node.args:
    return False
  arg0 = node.args[0]
  refs = arg0 if isinstance(arg0, (tuple, list)) else (arg0,)
  if not refs:
    return False
  p2p_flags = [_is_p2p_ref(ref) for ref in refs]
  if any(p2p_flags):
    if not all(p2p_flags):
      raise tt_errors.tt_error(
          ValueError,
          "mixed P2P and non-P2P wait_tensors is not supported",
      )
    return True
  return False


def is_p2p_getitem_node(node: torch.fx.Node) -> bool:
  """Returns whether `node` unpacks a list-returning P2P op or `wait_tensors`."""
  if node.op != "call_function" or node.target is not operator.getitem:
    return False
  if (
      len(node.args) != 2
      or not isinstance(node.args[1], int)
      or isinstance(node.args[1], bool)
  ):
    return False
  producer = node.args[0]
  if not isinstance(producer, torch.fx.Node) or producer.op != "call_function":
    return False
  producer_op = getattr(producer.target, "overloadpacket", producer.target)
  return producer_op in _LIST_P2P_OPS or (
      is_wait_tensors_op(producer.target) and is_p2p_wait_node(producer)
  )


def is_p2p_host_node(node: torch.fx.Node) -> bool:
  """Returns whether `node` is a P2P op, its wait, or associated getitem."""
  if node.op != "call_function":
    return False
  return (
      is_p2p_op(node.target)
      or is_p2p_wait_node(node)
      or is_p2p_getitem_node(node)
  )


def install_p2p_export_shim() -> None:
  """Works around PyTorch c10d/functional_collectives None vs -1 mismatch.

  `torch.distributed.isend` and `irecv` pass `group_dst=None` / `group_src=None`
  through `handle_torch_function`, whereas
  `_functional_collectives.isend_inplace`
  and `irecv_inplace` expect sentinel `-1` when omitted under non-strict
  `torch.export.export`.
  """
  # TODO(cbasile): Remove once upstream PyTorch normalizes None -> -1 for
  # isend_inplace/irecv_inplace in non-strict export.
  for fn_name, kw in (
      ("isend_inplace", "group_dst"),
      ("irecv_inplace", "group_src"),
  ):
    orig = getattr(fc, fn_name, None)
    if orig is None or getattr(orig, "_tt_p2p_shim", False):
      continue

    @functools.wraps(orig)
    def _compat(*args, _orig=orig, _kw=kw, **kwargs):
      if kwargs.get(_kw, -1) is None:
        kwargs[_kw] = -1
      return _orig(*args, **kwargs)

    setattr(_compat, "_tt_p2p_shim", True)
    setattr(fc, fn_name, _compat)
