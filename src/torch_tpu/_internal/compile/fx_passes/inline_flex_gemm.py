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

"""Inlines `torch.ops.higher_order.flex_gemm` subgraphs into plain ATen ops."""

import contextlib
import operator
from typing import Any

import torch
from torch import fx
from torch._dynamo import utils as dynamo_utils
from torch.fx.experimental import const_fold
from torch.utils import _pytree as pytree
from torch_tpu._internal import errors as tt_errors

_LOW_PRECISION_DTYPES = frozenset({torch.bfloat16, torch.float16})


def _promote_gemm_call(
    gemm_node: fx.Node,
) -> tuple[Any, tuple[Any, ...], dict[str, Any]] | None:
  """Builds an FP32-accumulating call signature for supported GEMM ops.

  Returns:
    `(target, args, kwargs)` configured for float32 output, or None if
    `gemm_node` is not a supported GEMM op or lacks the expected overload
    signature.
  """
  target = gemm_node.target
  args, kwargs = gemm_node.args, dict(gemm_node.kwargs)
  aten = torch.ops.aten
  dtype_ops: dict[Any, tuple[int, Any]] = {
      aten.mm.default: (2, getattr(aten.mm, "dtype", None)),
      aten.bmm.default: (2, getattr(aten.bmm, "dtype", None)),
      aten.addmm.default: (3, getattr(aten.addmm, "dtype", None)),
      aten.baddbmm.default: (3, getattr(aten.baddbmm, "dtype", None)),
  }
  if (spec := dtype_ops.get(target)) is not None:
    arity, dtype_op = spec
    if dtype_op and len(args) == arity and (arity == 3 or not kwargs):
      return dtype_op, (*args, torch.float32), kwargs
    return None
  for op_name, idx in (("_scaled_mm_v2", 9), ("_grouped_mm", 4)):
    if target == getattr(getattr(aten, op_name, None), "default", None):
      if len(args) > idx:
        kwargs.pop("out_dtype", None)
        return target, (*args[:idx], torch.float32, *args[idx + 1 :]), kwargs
      return target, args, {**kwargs, "out_dtype": torch.float32}
  return None


def _classify_transition(orig_val: Any, new_val: Any) -> bool | None:
  """Validates a dry-run transition and checks for FP32 promotion.

  Returns:
    True if the transition is valid and any low-precision tensor leaf promoted
    to float32, False if valid with no promoted leaves (e.g. a dtype barrier),
    or None if structure, shapes, devices, dtypes, or non-tensor leaves are
    incompatible (requiring promotion bailout).
  """
  orig_leaves, orig_spec = pytree.tree_flatten(orig_val)
  new_leaves, new_spec = pytree.tree_flatten(new_val)
  if orig_spec != new_spec:
    return None
  any_promoted = False
  for orig, new in zip(orig_leaves, new_leaves, strict=True):
    if isinstance(orig, torch.Tensor):
      if (
          not isinstance(new, torch.Tensor)
          or new.shape != orig.shape
          or new.device != orig.device
      ):
        return None
      if new.dtype != orig.dtype:
        if orig.dtype in _LOW_PRECISION_DTYPES and new.dtype == torch.float32:
          any_promoted = True
        else:
          return None
    elif orig is not new and (type(orig) is not type(new) or orig != new):
      return None
  return any_promoted


def _plan_fp32_promotion(
    body_gm: fx.GraphModule,
    gemm_node: fx.Node,
    promoted_call: tuple[Any, tuple[Any, ...], dict[str, Any]],
    body_output: fx.Node,
) -> tuple[dict[fx.Node, Any], dict[fx.Node, torch.Tensor]]:
  """Runs a transactional FakeTensor dry-run to promote the GEMM to FP32."""
  orig_val = gemm_node.meta.get("val")
  if (
      not isinstance(orig_val, torch.Tensor)
      or orig_val.device.type != "tpu"
      or orig_val.dtype not in _LOW_PRECISION_DTYPES
      or all(user.op == "output" for user in gemm_node.users)
      or (fake_mode := dynamo_utils.detect_fake_mode(orig_val)) is None
  ):
    return {}, {}

  promoted_target, promoted_args, promoted_kwargs = promoted_call
  guard_ctx = (
      fake_mode.shape_env.suppress_guards()
      if fake_mode.shape_env is not None
      else contextlib.nullcontext()
  )
  promoted_vals: dict[fx.Node, Any] = {}

  def lookup(node: fx.Node) -> Any:
    return promoted_vals[node] if node in promoted_vals else node.meta["val"]

  try:
    with fake_mode, guard_ctx:
      new_gemm = promoted_target(
          *fx.node.map_arg(promoted_args, lookup),
          **fx.node.map_arg(promoted_kwargs, lookup),
      )
      if _classify_transition(orig_val, new_gemm) is not True:
        return {}, {}
      promoted_vals[gemm_node] = new_gemm

      for node in body_gm.graph.nodes:
        if node.op == "output" or not any(
            inp in promoted_vals for inp in node.all_input_nodes
        ):
          continue
        target = node.target
        is_op = isinstance(
            target, torch._ops.OpOverload  # pylint: disable=protected-access
        )
        if (
            node.op != "call_function"
            or (not is_op and target is not operator.getitem)
            or (is_op and target._schema.is_mutable)  # pylint: disable=protected-access
        ):
          return {}, {}
        new_val = target(
            *fx.node.map_arg(node.args, lookup),
            **fx.node.map_arg(dict(node.kwargs), lookup),
        )
        transition = _classify_transition(node.meta["val"], new_val)
        if transition is None:
          return {}, {}
        if transition:
          promoted_vals[node] = new_val

      cast_vals: dict[fx.Node, torch.Tensor] = {
          leaf: torch.ops.aten._to_copy.default(  # pylint: disable=protected-access
              promoted_vals[leaf], dtype=leaf.meta["val"].dtype
          )
          for leaf in body_output.all_input_nodes
          if leaf in promoted_vals
      }
  # Arbitrary ops under FakeTensorMode raise varied errors; skip promotion.
  except Exception:  # pylint: disable=broad-exception-caught
    return {}, {}
  return promoted_vals, cast_vals


def _inline_flex_gemm_node(
    parent_gm: fx.GraphModule, flex_node: fx.Node, inline_asm_hop: Any
) -> bool:
  """Inlines one `flex_gemm` HOP call node into `parent_gm`."""
  gemm_op, body_graph_node, operands, gemm_kwargs = flex_node.args[:4]
  if not isinstance(body_graph_node, fx.Node) or not isinstance(
      operands, (tuple, list)
  ):
    return False
  submod_name = str(body_graph_node.target)
  body_gm = parent_gm.get_submodule(submod_name)
  if not isinstance(body_gm, fx.GraphModule) or body_gm.graph.find_nodes(
      op="call_module"
  ):
    return False

  if inline_asm_hop is not None and body_gm.graph.find_nodes(
      op="call_function", target=inline_asm_hop
  ):
    raise tt_errors.tt_error(  # ERROR_COV_MIN_TORCH_VERSION=2.17
        NotImplementedError,
        "inline_asm_elementwise inside flex_gemm epilogue is not supported"
        " on TPU",
        api_name="flex_gemm",
    )

  placeholders = body_gm.graph.find_nodes(op="placeholder")
  body_output = body_gm.graph.output_node()
  body_gemm_op: Any = (
      getattr(
          getattr(torch.ops.aten, "_scaled_mm_v2", None), "default", gemm_op
      )
      if isinstance(gemm_kwargs, dict)
      and gemm_kwargs.get("flex_gemm_op") == "scaled_mm"
      else gemm_op
  )
  candidates = body_gm.graph.find_nodes(op="call_function", target=body_gemm_op)
  gemm_node = candidates[0] if len(candidates) == 1 else None
  promoted_call = _promote_gemm_call(gemm_node) if gemm_node else None
  promoted_vals, cast_vals = (
      _plan_fp32_promotion(body_gm, gemm_node, promoted_call, body_output)
      if gemm_node and promoted_call
      else ({}, {})
  )

  parent_graph = parent_gm.graph
  value_map: dict[fx.Node, Any] = dict(zip(placeholders, operands, strict=True))
  copied_attrs: dict[str, str] = {}

  with parent_graph.inserting_before(flex_node):
    for node in body_gm.graph.nodes:
      if node.op in ("placeholder", "output"):
        continue
      if node.op == "get_attr":
        body_attr = str(node.target)
        if body_attr not in copied_attrs:
          name = const_fold.get_unique_attr_name_in_module(
              parent_gm, f"_{submod_name}_{body_attr}"
          )
          setattr(
              parent_gm,
              name,
              # pylint: disable-next=protected-access
              fx.graph_module._get_attr(body_gm, body_attr),
          )
          copied_attrs[body_attr] = name
        new_node = parent_graph.get_attr(copied_attrs[body_attr])
        new_node.meta = dict(node.meta)
      elif promoted_vals and promoted_call and gemm_node and node is gemm_node:
        target, args, kwargs = promoted_call
        new_node = parent_graph.call_function(
            target,
            fx.node.map_arg(args, value_map.__getitem__),
            fx.node.map_arg(kwargs, value_map.__getitem__),
        )
        new_node.meta = dict(node.meta)
      else:
        new_node = parent_graph.node_copy(node, value_map.__getitem__)
      if node in promoted_vals:
        new_node.meta["val"] = promoted_vals[node]
        new_node.meta.pop("tensor_meta", None)
      value_map[node] = new_node

    for leaf, cast_val in cast_vals.items():
      cast = parent_graph.call_function(
          torch.ops.aten._to_copy.default,  # pylint: disable=protected-access
          (value_map[leaf],),
          {"dtype": cast_val.dtype},
      )
      cast.meta["val"] = cast_val
      value_map[leaf] = cast

    mapped_ret = fx.node.map_arg(body_output.args[0], value_map.__getitem__)

  if isinstance(mapped_ret, fx.Node):
    flex_node.replace_all_uses_with(mapped_ret)
  else:
    if isinstance(mapped_ret, (tuple, list)):
      for user in list(flex_node.users):
        if (
            user.op == "call_function"
            and user.target is operator.getitem
            and isinstance((idx := user.args[1]), int)
            and -len(mapped_ret) <= idx < len(mapped_ret)
        ):
          elem = mapped_ret[idx]
          if isinstance(elem, fx.Node):
            user.replace_all_uses_with(elem)
          else:
            for guser in list(user.users):
              guser._replace_input_with(user, elem)  # pylint: disable=protected-access
          parent_graph.erase_node(user)
    for user in list(flex_node.users):
      user._replace_input_with(flex_node, mapped_ret)  # pylint: disable=protected-access

  parent_graph.erase_node(flex_node)
  if not body_graph_node.users:
    parent_graph.erase_node(body_graph_node)
    if not parent_graph.find_nodes(op="get_attr", target=submod_name):
      parent_gm.delete_submodule(submod_name)
  return True


def apply(gm: fx.GraphModule) -> None:
  """Inlines all `flex_gemm` HOP calls in `gm`, promoting GEMMs to FP32."""
  flex_gemm_hop = getattr(torch.ops.higher_order, "flex_gemm", None)
  if flex_gemm_hop is None:
    return
  for child in list(gm.children()):
    if isinstance(child, fx.GraphModule):
      apply(child)

  inline_asm_hop = getattr(
      torch.ops.higher_order, "inline_asm_elementwise", None
  )
  modified = False
  for node in list(
      gm.graph.find_nodes(op="call_function", target=flex_gemm_hop)
  ):
    modified |= _inline_flex_gemm_node(gm, node, inline_asm_hop)
  if modified:
    gm.graph.lint()
    gm.recompile()
