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

"""CPU unit tests for the inline_flex_gemm FX pass."""

import importlib
import operator
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch import fx
from torch._dynamo import source as dynamo_source
from torch._subclasses import fake_tensor
from torch.fx.experimental import symbolic_shapes
from torch_tpu import _loader
from torch_tpu._internal.compile import grouped_mm_meta
from torch_tpu._internal.compile import meta_registration_overrides
from torch_tpu._internal.compile.fx_passes import inline_flex_gemm
from torch_tpu._internal.utils import test_utils as utils
from tests import seed_test_utils

_SKIP_NO_FLEX_GEMM = utils.skip_if_torch_lt(
    (2, 17), require_attr="nn.functional.flex_mm"
)


def _ensure_flex_gemm_registered():
  # Importing the module registers `torch.ops.higher_order.flex_gemm`.
  importlib.import_module("torch._higher_order_ops.flex_gemm")
  return torch.ops.higher_order.flex_gemm


def _find_ops(gm: fx.GraphModule, target: Any) -> list[fx.Node]:
  return gm.graph.find_nodes(op="call_function", target=target)


def _build_parent_gm(
    body_gm: fx.GraphModule,
    gemm_op: Any,
    operand_vals: tuple[Any, ...],
    *,
    gemm_kwargs: dict[str, Any] | None = None,
    unpack_getitem: bool = False,
    submod_name: str = "flex_gemm_body_graph_0",
) -> fx.GraphModule:
  """Builds a parent GraphModule calling `flex_gemm` on `body_gm`."""
  flex_hop = _ensure_flex_gemm_registered()
  root = torch.nn.Module()
  setattr(root, submod_name, body_gm)
  graph = fx.Graph()
  ph_nodes = []
  for idx, val in enumerate(operand_vals):
    ph = graph.placeholder(f"arg_{idx}")
    if val is not None:
      ph.meta["val"] = val
    ph_nodes.append(ph)
  body_attr = graph.get_attr(submod_name)
  flex_node = graph.call_function(
      flex_hop,
      (
          gemm_op,
          body_attr,
          tuple(ph_nodes),
          dict(gemm_kwargs or {}),
          {"backend": "QUACK"},
      ),
  )
  if unpack_getitem:
    out0 = graph.call_function(operator.getitem, (flex_node, 0))
    out1 = graph.call_function(operator.getitem, (flex_node, 1))
    graph.output((out0, out1))
  else:
    graph.output(flex_node)
  return fx.GraphModule(root, graph)


def _trace_body_with_fake_vals(
    fake_mode: fake_tensor.FakeTensorMode,
    operand_vals: tuple[Any, ...],
    build_fn,
) -> fx.GraphModule:
  """Constructs a body GraphModule with FakeTensor `meta['val']` populated."""
  root = torch.nn.Module()
  graph = fx.Graph()
  phs = []
  for idx, val in enumerate(operand_vals):
    ph = graph.placeholder(f"p_{idx}")
    if val is not None:
      ph.meta["val"] = val
    phs.append(ph)
  with fake_mode:
    ret = build_fn(root, graph, phs)
  graph.output(ret)
  return fx.GraphModule(root, graph)


def _call_with_val(graph: fx.Graph, target: Any, args, kwargs=None) -> fx.Node:
  kwargs = kwargs or {}
  node = graph.call_function(target, args, kwargs)
  val_args = fx.node.map_arg(args, lambda n: n.meta["val"])
  val_kwargs = fx.node.map_arg(kwargs, lambda n: n.meta["val"])
  node.meta["val"] = target(*val_args, **val_kwargs)
  return node


class InlineFlexGemmNoopTest(seed_test_utils.RepeatableTest):

  def test_noop_without_flex_gemm_nodes(self):
    graph = fx.Graph()
    a = graph.placeholder("a")
    b = graph.placeholder("b")
    mm = graph.call_function(torch.ops.aten.mm.default, (a, b))
    graph.output(mm)
    gm = fx.GraphModule(torch.nn.Module(), graph)
    before = gm.code

    inline_flex_gemm.apply(gm)
    self.assertEqual(gm.code, before)


@_SKIP_NO_FLEX_GEMM
class InlineFlexGemmTest(seed_test_utils.RepeatableTest):

  @classmethod
  def setUpClass(cls) -> None:
    super().setUpClass()
    # Register the "tpu" PrivateUse1 device name on CPU-only test runners.
    _loader._init_device("tpu")  # pylint: disable=protected-access  # INIT_DEVICE_OK=CPU runner
    meta_registration_overrides.register()
    grouped_mm_meta.register()

  def test_splicing_submodule_cleanup_and_shared_submod(self):
    fake_mode = fake_tensor.FakeTensorMode()
    with fake_mode:
      a_fake = torch.empty((4, 8), dtype=torch.bfloat16)
      b_fake = torch.empty((8, 6), dtype=torch.bfloat16)

    def build_body(root, g, phs):
      del root
      mm = _call_with_val(g, torch.ops.aten.mm.default, (phs[0], phs[1]))
      return _call_with_val(g, torch.ops.aten.relu.default, (mm,))

    body_gm = _trace_body_with_fake_vals(
        fake_mode, (a_fake, b_fake), build_body
    )
    parent_gm = _build_parent_gm(
        body_gm, torch.ops.aten.mm.default, (a_fake, b_fake)
    )
    inline_flex_gemm.apply(parent_gm)

    self.assertFalse(hasattr(parent_gm, "flex_gemm_body_graph_0"))
    self.assertEmpty(_find_ops(parent_gm, torch.ops.higher_order.flex_gemm))
    self.assertEmpty(parent_gm.graph.find_nodes(op="get_attr"))
    # CPU tensors must stay unpromoted (`aten.mm.dtype` has no CPU kernel).
    self.assertEmpty(_find_ops(parent_gm, torch.ops.aten.mm.dtype))
    a = torch.randn(4, 8, dtype=torch.bfloat16)
    b = torch.randn(8, 6, dtype=torch.bfloat16)
    out = parent_gm(a, b)
    expected = torch.relu(torch.mm(a, b))
    utils.assert_close(out, expected)

    # Two flex_gemm nodes referencing the same submodule via distinct get_attr
    # nodes: inlining the first must keep the submodule alive for the second.
    flex_hop = _ensure_flex_gemm_registered()
    shared_root = torch.nn.Module()
    shared_root.shared_body = body_gm
    g = fx.Graph()
    pa, pb = g.placeholder("a"), g.placeholder("b")
    f0 = g.call_function(
        flex_hop,
        (
            torch.ops.aten.mm.default,
            g.get_attr("shared_body"),
            (pa, pb),
            {},
            {},
        ),
    )
    f1 = g.call_function(
        flex_hop,
        (
            torch.ops.aten.mm.default,
            g.get_attr("shared_body"),
            (pa, pb),
            {},
            {},
        ),
    )
    g.output(g.call_function(torch.ops.aten.add.Tensor, (f0, f1)))
    shared_gm = fx.GraphModule(shared_root, g)
    inline_flex_gemm.apply(shared_gm)
    self.assertFalse(hasattr(shared_gm, "shared_body"))
    utils.assert_close(shared_gm(a, b), expected + expected)

  @parameterized.named_parameters(
      ("mm", "mm"),
      ("bmm", "bmm"),
      ("addmm", "addmm"),
      ("baddbmm", "baddbmm"),
      ("scaled_mm_v2", "scaled_mm_v2"),
      ("grouped_mm", "grouped_mm"),
  )
  def test_fp32_promotion_and_cast_back_all_six_ops(self, kind: str):
    fake_mode = fake_tensor.FakeTensorMode()
    gemm_kwargs: dict[str, Any] = {}
    simple_specs = {
        "mm": (
            ((4, 8), (8, 6)),
            torch.ops.aten.mm.default,
            torch.ops.aten.mm.dtype,
            {},
        ),
        "bmm": (
            ((2, 4, 8), (2, 8, 6)),
            torch.ops.aten.bmm.default,
            torch.ops.aten.bmm.dtype,
            {},
        ),
        "addmm": (
            ((4, 6), (4, 8), (8, 6)),
            torch.ops.aten.addmm.default,
            torch.ops.aten.addmm.dtype,
            {"beta": 0.5, "alpha": 2.0},
        ),
        "baddbmm": (
            ((2, 4, 6), (2, 4, 8), (2, 8, 6)),
            torch.ops.aten.baddbmm.default,
            torch.ops.aten.baddbmm.dtype,
            {"beta": 0.5, "alpha": 1.5},
        ),
    }
    with fake_mode:
      if kind in simple_specs:
        shapes, hop_op, expected_promoted_op, gemm_kwargs = simple_specs[kind]
        vals = tuple(
            torch.empty(s, dtype=torch.bfloat16, device="tpu") for s in shapes
        )
        build_gemm = lambda g, phs: _call_with_val(
            g, hop_op, tuple(phs), gemm_kwargs
        )
      elif kind == "scaled_mm_v2":
        vals = (
            torch.empty((128, 128), dtype=torch.float8_e4m3fn, device="tpu"),
            torch.empty(
                (128, 128), dtype=torch.float8_e4m3fn, device="tpu"
            ).t(),
            torch.empty((512,), dtype=torch.float8_e8m0fnu, device="tpu"),
            torch.empty((512,), dtype=torch.float8_e8m0fnu, device="tpu"),
        )
        # Surrogate aten.mm.default with flex_gemm_op="scaled_mm".
        hop_op = torch.ops.aten.mm.default
        gemm_kwargs = {"flex_gemm_op": "scaled_mm"}
        expected_promoted_op = torch.ops.aten._scaled_mm_v2.default
        build_gemm = lambda g, phs: _call_with_val(
            g,
            torch.ops.aten._scaled_mm_v2.default,
            (
                phs[0],
                phs[1],
                [phs[2]],
                [3],
                [1],
                [phs[3]],
                [3],
                [1],
                None,
                torch.bfloat16,
                [],
                False,
            ),
        )
      else:
        # _grouped_mm requires TPU device for our meta override allowing f32.
        vals = (
            torch.empty((16, 8), dtype=torch.bfloat16, device="tpu"),
            torch.empty((2, 8, 6), dtype=torch.bfloat16, device="tpu"),
            torch.empty((2,), dtype=torch.int32, device="tpu"),
        )
        hop_op = torch.ops.aten._grouped_mm.default
        expected_promoted_op = torch.ops.aten._grouped_mm.default
        build_gemm = lambda g, phs: _call_with_val(
            g, torch.ops.aten._grouped_mm.default, (phs[0], phs[1], phs[2])
        )

    body_gm = _trace_body_with_fake_vals(
        fake_mode,
        vals,
        lambda r, g, phs: _call_with_val(
            g, torch.ops.aten.relu.default, (build_gemm(g, phs),)
        ),
    )
    parent_gm = _build_parent_gm(body_gm, hop_op, vals, gemm_kwargs=gemm_kwargs)
    inline_flex_gemm.apply(parent_gm)

    promoted_nodes = _find_ops(parent_gm, expected_promoted_op)
    self.assertLen(promoted_nodes, 1)
    self.assertEqual(promoted_nodes[0].meta["val"].dtype, torch.float32)
    if kind in ("addmm", "baddbmm"):
      self.assertEqual(promoted_nodes[0].kwargs, gemm_kwargs)
    elif kind == "scaled_mm_v2":
      self.assertEqual(promoted_nodes[0].args[9], torch.float32)
    elif kind == "grouped_mm":
      self.assertEqual(promoted_nodes[0].kwargs.get("out_dtype"), torch.float32)

    relu_nodes = _find_ops(parent_gm, torch.ops.aten.relu.default)
    self.assertLen(relu_nodes, 1)
    self.assertEqual(relu_nodes[0].meta["val"].dtype, torch.float32)

    cast_nodes = _find_ops(parent_gm, torch.ops.aten._to_copy.default)
    self.assertLen(cast_nodes, 1)
    self.assertEqual(cast_nodes[0].kwargs["dtype"], torch.bfloat16)
    self.assertEqual(cast_nodes[0].meta["val"].dtype, torch.bfloat16)

  def test_skip_promotion_for_fp32_identity_and_no_fake_mode(self):
    fake_mode = fake_tensor.FakeTensorMode()

    # 1. Already float32 on TPU: no promotion, no cast-back.
    with fake_mode:
      a32 = torch.empty((4, 8), dtype=torch.float32, device="tpu")
      b32 = torch.empty((8, 6), dtype=torch.float32, device="tpu")
    body_f32 = _trace_body_with_fake_vals(
        fake_mode,
        (a32, b32),
        lambda r, g, phs: _call_with_val(
            g,
            torch.ops.aten.relu.default,
            (_call_with_val(g, torch.ops.aten.mm.default, (phs[0], phs[1])),),
        ),
    )
    gm_f32 = _build_parent_gm(body_f32, torch.ops.aten.mm.default, (a32, b32))
    inline_flex_gemm.apply(gm_f32)
    self.assertEmpty(_find_ops(gm_f32, torch.ops.aten.mm.dtype))
    self.assertEmpty(_find_ops(gm_f32, torch.ops.aten._to_copy.default))

    # 2. Identity epilogue on bf16 TPU: no promotion, no cast-back.
    with fake_mode:
      a16 = torch.empty((4, 8), dtype=torch.bfloat16, device="tpu")
      b16 = torch.empty((8, 6), dtype=torch.bfloat16, device="tpu")
    body_id = _trace_body_with_fake_vals(
        fake_mode,
        (a16, b16),
        lambda r, g, phs: _call_with_val(
            g, torch.ops.aten.mm.default, (phs[0], phs[1])
        ),
    )
    gm_id = _build_parent_gm(body_id, torch.ops.aten.mm.default, (a16, b16))
    inline_flex_gemm.apply(gm_id)
    self.assertEmpty(_find_ops(gm_id, torch.ops.aten.mm.dtype))
    self.assertLen(_find_ops(gm_id, torch.ops.aten.mm.default), 1)

    # 3. No FakeTensor metadata: cleanly inlined without promotion.
    raw_graph = fx.Graph()
    p0, p1 = raw_graph.placeholder("a"), raw_graph.placeholder("b")
    mm_raw = raw_graph.call_function(torch.ops.aten.mm.default, (p0, p1))
    raw_graph.output(
        raw_graph.call_function(torch.ops.aten.relu.default, (mm_raw,))
    )
    body_raw = fx.GraphModule(torch.nn.Module(), raw_graph)
    gm_raw = _build_parent_gm(body_raw, torch.ops.aten.mm.default, (None, None))
    inline_flex_gemm.apply(gm_raw)
    self.assertEmpty(_find_ops(gm_raw, torch.ops.aten.mm.dtype))
    self.assertLen(_find_ops(gm_raw, torch.ops.aten.mm.default), 1)

  def test_lifted_get_attr_constant_transfer(self):
    fake_mode = fake_tensor.FakeTensorMode()
    const_tensor = torch.full((6,), 2.0, dtype=torch.bfloat16)
    with fake_mode:
      a = torch.empty((4, 8), dtype=torch.bfloat16)
      b = torch.empty((8, 6), dtype=torch.bfloat16)
      const_fake = torch.empty((6,), dtype=torch.bfloat16)

    def build_body(root, g, phs):
      root.register_buffer("_tensor_constant0", const_tensor)
      c_node = g.get_attr("_tensor_constant0")
      c_node.meta["val"] = const_fake
      mm = _call_with_val(g, torch.ops.aten.mm.default, (phs[0], phs[1]))
      return _call_with_val(g, torch.ops.aten.add.Tensor, (mm, c_node))

    body_gm = _trace_body_with_fake_vals(fake_mode, (a, b), build_body)
    parent_gm = _build_parent_gm(body_gm, torch.ops.aten.mm.default, (a, b))
    # Pre-register a colliding attribute name on parent_gm to verify uniqueness.
    parent_gm.register_buffer(
        "_flex_gemm_body_graph_0__tensor_constant0",
        torch.zeros((6,), dtype=torch.bfloat16),
    )
    inline_flex_gemm.apply(parent_gm)

    a_real = torch.ones((4, 8), dtype=torch.bfloat16)
    b_real = torch.ones((8, 6), dtype=torch.bfloat16)
    out = parent_gm(a_real, b_real)
    utils.assert_close(out, torch.full((4, 6), 10.0, dtype=torch.bfloat16))

  @parameterized.named_parameters(
      ("getitem_users", True),
      ("direct_tuple_output", False),
  )
  def test_multi_output_rewiring_and_selective_cast_back(
      self, unpack_getitem: bool
  ):
    fake_mode = fake_tensor.FakeTensorMode()
    with fake_mode:
      a = torch.empty((4, 8), dtype=torch.bfloat16, device="tpu")
      b = torch.empty((8, 6), dtype=torch.bfloat16, device="tpu")

    def build_body(root, g, phs):
      del root
      mm = _call_with_val(g, torch.ops.aten.mm.default, (phs[0], phs[1]))
      out_relu = _call_with_val(g, torch.ops.aten.relu.default, (mm,))
      out_mask = _call_with_val(g, torch.ops.aten.gt.Scalar, (mm, 0.0))
      return (out_relu, out_mask)

    body_gm = _trace_body_with_fake_vals(fake_mode, (a, b), build_body)
    parent_gm = _build_parent_gm(
        body_gm,
        torch.ops.aten.mm.default,
        (a, b),
        unpack_getitem=unpack_getitem,
    )
    inline_flex_gemm.apply(parent_gm)

    self.assertEmpty(_find_ops(parent_gm, operator.getitem))
    # Only the promoted bf16 relu output gets cast back; bool mask does not.
    cast_nodes = _find_ops(parent_gm, torch.ops.aten._to_copy.default)
    self.assertLen(cast_nodes, 1)
    self.assertEqual(cast_nodes[0].kwargs["dtype"], torch.bfloat16)

    # Also verify CPU tuple execution works cleanly (unpromoted inlining).
    with fake_mode:
      a_cpu_f = torch.empty((4, 8), dtype=torch.bfloat16)
      b_cpu_f = torch.empty((8, 6), dtype=torch.bfloat16)
    cpu_body = _trace_body_with_fake_vals(
        fake_mode, (a_cpu_f, b_cpu_f), build_body
    )
    cpu_parent = _build_parent_gm(
        cpu_body,
        torch.ops.aten.mm.default,
        (a_cpu_f, b_cpu_f),
        unpack_getitem=unpack_getitem,
    )
    inline_flex_gemm.apply(cpu_parent)
    a_real = torch.randn(4, 8, dtype=torch.bfloat16)
    b_real = torch.randn(8, 6, dtype=torch.bfloat16)
    out_relu, out_mask = cpu_parent(a_real, b_real)
    ref = torch.mm(a_real, b_real)
    self.assertEqual(out_relu.dtype, torch.bfloat16)
    self.assertEqual(out_mask.dtype, torch.bool)
    utils.assert_close(out_relu, torch.relu(ref))
    self.assertTrue(torch.equal(out_mask, ref > 0))

  def test_symint_wiring_suppresses_spurious_guards(self):
    shape_env = symbolic_shapes.ShapeEnv()
    fake_mode = fake_tensor.FakeTensorMode(shape_env=shape_env)
    s0 = shape_env.create_symintnode(
        shape_env.create_symbol(8, dynamo_source.ConstantSource("m")),
        hint=8,
    )
    with fake_mode:
      a = torch.empty((s0, 8), dtype=torch.bfloat16, device="tpu")
      b = torch.empty((8, 6), dtype=torch.bfloat16, device="tpu")

    def build_body(root, g, phs):
      del root
      mm = _call_with_val(g, torch.ops.aten.mm.default, (phs[0], phs[1]))
      viewed = _call_with_val(
          g, torch.ops.aten.view.default, (mm, [phs[2], 3, 2])
      )
      return _call_with_val(g, torch.ops.aten.sum.dim_IntList, (viewed, [-1]))

    body_gm = _trace_body_with_fake_vals(fake_mode, (a, b, s0), build_body)
    parent_gm = _build_parent_gm(body_gm, torch.ops.aten.mm.default, (a, b, s0))
    guards_before = len(shape_env.guards)
    inline_flex_gemm.apply(parent_gm)

    self.assertEqual(len(shape_env.guards), guards_before)
    view_nodes = _find_ops(parent_gm, torch.ops.aten.view.default)
    self.assertLen(view_nodes, 1)
    phs_parent = parent_gm.graph.find_nodes(op="placeholder")
    self.assertEqual(view_nodes[0].args[1][0], phs_parent[2])

  @parameterized.named_parameters(
      ("view_dtype", "view_dtype"),
      ("chained_mm", "chained_mm"),
      ("mutable_op", "mutable_op"),
      ("scatter", "scatter"),
  )
  def test_dtype_sensitive_bailouts_fallback_unpromoted(self, case: str):
    fake_mode = fake_tensor.FakeTensorMode()
    with fake_mode:
      a = torch.empty((4, 8), dtype=torch.bfloat16, device="tpu")
      b = torch.empty((8, 6), dtype=torch.bfloat16, device="tpu")
      extra_w = torch.empty((6, 4), dtype=torch.bfloat16, device="tpu")
      dst = torch.empty((4, 6), dtype=torch.bfloat16, device="tpu")
      idx = torch.zeros((4, 6), dtype=torch.int64, device="tpu")

    if case == "view_dtype":
      vals = (a, b)
      build_body = lambda r, g, phs: _call_with_val(
          g,
          torch.ops.aten.view.dtype,
          (
              _call_with_val(g, torch.ops.aten.mm.default, (phs[0], phs[1])),
              torch.int16,
          ),
      )
    elif case == "chained_mm":
      vals = (a, b, extra_w)
      build_body = lambda r, g, phs: _call_with_val(
          g,
          torch.ops.aten.mm.default,
          (
              _call_with_val(g, torch.ops.aten.mm.default, (phs[0], phs[1])),
              phs[2],
          ),
      )
    elif case == "mutable_op":
      vals = (a, b)
      build_body = lambda r, g, phs: _call_with_val(
          g,
          torch.ops.aten.relu_.default,
          (_call_with_val(g, torch.ops.aten.mm.default, (phs[0], phs[1])),),
      )
    else:
      vals = (a, b, dst, idx)
      build_body = lambda r, g, phs: _call_with_val(
          g,
          torch.ops.aten.scatter.src,
          (
              phs[2],
              1,
              phs[3],
              _call_with_val(g, torch.ops.aten.mm.default, (phs[0], phs[1])),
          ),
      )

    body_gm = _trace_body_with_fake_vals(fake_mode, vals, build_body)
    parent_gm = _build_parent_gm(body_gm, torch.ops.aten.mm.default, vals)
    inline_flex_gemm.apply(parent_gm)

    self.assertEmpty(_find_ops(parent_gm, torch.ops.higher_order.flex_gemm))
    self.assertEmpty(_find_ops(parent_gm, torch.ops.aten.mm.dtype))
    self.assertEmpty(_find_ops(parent_gm, torch.ops.aten._to_copy.default))

  def test_unbacked_symint_op_bails_out_cleanly(self):
    shape_env = symbolic_shapes.ShapeEnv()
    fake_mode = fake_tensor.FakeTensorMode(shape_env=shape_env)
    with fake_mode:
      a = torch.empty((4, 8), dtype=torch.bfloat16, device="tpu")
      b = torch.empty((8, 6), dtype=torch.bfloat16, device="tpu")

    body_gm = _trace_body_with_fake_vals(
        fake_mode,
        (a, b),
        lambda r, g, phs: _call_with_val(
            g,
            torch.ops.aten.nonzero.default,
            (_call_with_val(g, torch.ops.aten.mm.default, (phs[0], phs[1])),),
        ),
    )
    parent_gm = _build_parent_gm(body_gm, torch.ops.aten.mm.default, (a, b))
    inline_flex_gemm.apply(parent_gm)

    self.assertEmpty(_find_ops(parent_gm, torch.ops.higher_order.flex_gemm))
    self.assertEmpty(_find_ops(parent_gm, torch.ops.aten.mm.dtype))
    self.assertLen(_find_ops(parent_gm, torch.ops.aten.nonzero.default), 1)

  def test_promoted_cast_back_strides_and_tensor_meta_sync(self):
    fake_mode = fake_tensor.FakeTensorMode()
    with fake_mode:
      a = torch.empty((4, 8), dtype=torch.bfloat16, device="tpu")
      b = torch.empty((8, 6), dtype=torch.bfloat16, device="tpu")

    def build_body(root, g, phs):
      del root
      mm = _call_with_val(g, torch.ops.aten.mm.default, (phs[0], phs[1]))
      mm.meta["tensor_meta"] = "stale"
      unsq = _call_with_val(g, torch.ops.aten.unsqueeze.default, (mm, 0))
      expanded = _call_with_val(
          g, torch.ops.aten.expand.default, (unsq, [4, 4, 6])
      )
      expanded.meta["tensor_meta"] = "stale"
      return expanded

    body_gm = _trace_body_with_fake_vals(fake_mode, (a, b), build_body)
    parent_gm = _build_parent_gm(body_gm, torch.ops.aten.mm.default, (a, b))
    inline_flex_gemm.apply(parent_gm)

    mm_nodes = _find_ops(parent_gm, torch.ops.aten.mm.dtype)
    self.assertLen(mm_nodes, 1)
    self.assertNotIn("tensor_meta", mm_nodes[0].meta)

    expand_nodes = _find_ops(parent_gm, torch.ops.aten.expand.default)
    self.assertLen(expand_nodes, 1)
    self.assertEqual(expand_nodes[0].meta["val"].dtype, torch.float32)
    self.assertNotIn("tensor_meta", expand_nodes[0].meta)

    cast_nodes = _find_ops(parent_gm, torch.ops.aten._to_copy.default)
    self.assertLen(cast_nodes, 1)
    cast_val = cast_nodes[0].meta["val"]
    self.assertEqual(cast_val.dtype, torch.bfloat16)
    self.assertEqual(cast_val.shape, (4, 4, 6))
    self.assertEqual(cast_val.stride(), (24, 6, 1))

  def test_nested_flex_gemm_in_body_inlined_bottom_up(self):
    flex_hop = _ensure_flex_gemm_registered()
    fake_mode = fake_tensor.FakeTensorMode()
    with fake_mode:
      a_f = torch.empty((4, 8), dtype=torch.bfloat16)
      b_f = torch.empty((8, 6), dtype=torch.bfloat16)
      c_f = torch.empty((6, 5), dtype=torch.bfloat16)
      mm0_f = torch.empty((4, 6), dtype=torch.bfloat16)

    inner_body = _trace_body_with_fake_vals(
        fake_mode,
        (mm0_f, c_f),
        lambda r, g, phs: _call_with_val(
            g,
            torch.ops.aten.relu.default,
            (_call_with_val(g, torch.ops.aten.mm.default, (phs[0], phs[1])),),
        ),
    )

    def build_outer_body(root, g, phs):
      root.inner_flex_body = inner_body
      mm0 = _call_with_val(g, torch.ops.aten.mm.default, (phs[0], phs[1]))
      return g.call_function(
          flex_hop,
          (
              torch.ops.aten.mm.default,
              g.get_attr("inner_flex_body"),
              (mm0, phs[2]),
              {},
              {},
          ),
      )

    outer_body = _trace_body_with_fake_vals(
        fake_mode, (a_f, b_f, c_f), build_outer_body
    )
    parent_gm = _build_parent_gm(
        outer_body, torch.ops.aten.mm.default, (a_f, b_f, c_f)
    )
    inline_flex_gemm.apply(parent_gm)

    self.assertEmpty(_find_ops(parent_gm, flex_hop))
    self.assertFalse(hasattr(parent_gm, "flex_gemm_body_graph_0"))
    self.assertLen(_find_ops(parent_gm, torch.ops.aten.mm.default), 2)
    a = torch.randn(4, 8, dtype=torch.bfloat16)
    b = torch.randn(8, 6, dtype=torch.bfloat16)
    c = torch.randn(6, 5, dtype=torch.bfloat16)
    utils.assert_close(parent_gm(a, b, c), torch.relu(torch.mm(a, b) @ c))

  def test_dtype_barriers_preserved_without_cast_back(self):
    fake_mode = fake_tensor.FakeTensorMode()
    with fake_mode:
      a = torch.empty((4, 8), dtype=torch.bfloat16, device="tpu")
      b = torch.empty((8, 6), dtype=torch.bfloat16, device="tpu")

    def build_body(root, g, phs):
      del root
      mm = _call_with_val(g, torch.ops.aten.mm.default, (phs[0], phs[1]))
      as_f32 = _call_with_val(
          g, torch.ops.aten._to_copy.default, (mm,), {"dtype": torch.float32}
      )
      as_fp8 = _call_with_val(
          g,
          torch.ops.aten._to_copy.default,
          (mm,),
          {"dtype": torch.float8_e4m3fn},
      )
      return (as_f32, as_fp8)

    body_gm = _trace_body_with_fake_vals(fake_mode, (a, b), build_body)
    parent_gm = _build_parent_gm(
        body_gm, torch.ops.aten.mm.default, (a, b), unpack_getitem=True
    )
    inline_flex_gemm.apply(parent_gm)

    # GEMM promoted, both explicit casts acted as barriers, zero cast-backs added.
    self.assertLen(_find_ops(parent_gm, torch.ops.aten.mm.dtype), 1)
    cast_nodes = _find_ops(parent_gm, torch.ops.aten._to_copy.default)
    self.assertLen(cast_nodes, 2)
    self.assertEqual(
        {n.kwargs["dtype"] for n in cast_nodes},
        {torch.float32, torch.float8_e4m3fn},
    )

  def test_inline_asm_elementwise_raises_not_implemented(self):
    from torch._higher_order_ops.inline_asm_elementwise import inline_asm_elementwise  # pylint: disable=g-import-not-at-top,import-outside-toplevel

    body_graph = fx.Graph()
    p0, p1 = body_graph.placeholder("a"), body_graph.placeholder("b")
    mm = body_graph.call_function(torch.ops.aten.mm.default, (p0, p1))
    asm = body_graph.call_function(
        inline_asm_elementwise,
        (
            mm,
            mm,
            "cvt.rn.satfinite.e2m1x2.f32 $0, $1, $2;",
            "=r,r,r",
            torch.uint8,
        ),
    )
    body_graph.output(asm)
    body_gm = fx.GraphModule(torch.nn.Module(), body_graph)
    parent_gm = _build_parent_gm(
        body_gm, torch.ops.aten.mm.default, (None, None)
    )
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=CPU unit test for FX pass; TPU error coverage is in tpu_errors_test.py.
        NotImplementedError,
        r"^flex_gemm\(\): inline_asm_elementwise inside flex_gemm epilogue is"
        r" not supported on TPU$",
    ):
      inline_flex_gemm.apply(parent_gm)


if __name__ == "__main__":
  absltest.main()
