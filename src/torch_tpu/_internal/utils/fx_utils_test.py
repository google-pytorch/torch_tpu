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

from absl.testing import absltest
import torch
from torch_tpu._internal.utils import fx_utils
from tests import seed_test_utils


class _ModuleWithNonTensorAttr(torch.nn.Module):

  def __init__(self, non_tensor_attr: int):
    super().__init__()
    self.non_tensor_attr = non_tensor_attr


class FxUtilsTest(seed_test_utils.RepeatableTest):

  def test_iter_tensor_get_attrs_basic_and_deduplication(self):
    graph = torch.fx.Graph()
    x_node = graph.placeholder("x")
    first_const = graph.get_attr("const_tensor")
    duplicate_const = graph.get_attr("const_tensor")
    param_node = graph.get_attr("param_attr")
    nested_node = graph.get_attr("sub.nested_tensor")
    graph.get_attr("non_tensor_attr")
    sum_node = graph.call_function(
        torch.ops.aten.add.Tensor, (x_node, first_const)
    )
    sum_node = graph.call_function(
        torch.ops.aten.add.Tensor, (sum_node, duplicate_const)
    )
    sum_node = graph.call_function(
        torch.ops.aten.add.Tensor, (sum_node, param_node)
    )
    out = graph.call_function(
        torch.ops.aten.add.Tensor, (sum_node, nested_node)
    )
    graph.output(out)

    const_tensor = torch.tensor([1.0, 2.0])
    param_attr = torch.nn.Parameter(torch.tensor([3.0, 4.0]))
    nested_tensor = torch.tensor([5.0, 6.0])

    sub_mod = torch.nn.Module()
    sub_mod.register_buffer("nested_tensor", nested_tensor)

    root = _ModuleWithNonTensorAttr(non_tensor_attr=42)
    root.register_buffer("const_tensor", const_tensor)
    root.register_parameter("param_attr", param_attr)
    root.add_module("sub", sub_mod)
    gm = torch.fx.GraphModule(root, graph)

    results = list(fx_utils.iter_tensor_get_attrs(gm))

    self.assertLen(results, 3)
    self.assertEqual(
        [(mod, name) for mod, name, _ in results],
        [
            (gm, "const_tensor"),
            (gm, "param_attr"),
            (gm, "sub.nested_tensor"),
        ],
    )
    self.assertIs(results[0][2], const_tensor)
    self.assertIs(results[1][2], param_attr)
    self.assertIs(results[2][2], nested_tensor)

  def test_iter_tensor_get_attrs_skip_targets(self):
    graph = torch.fx.Graph()
    x_node = graph.placeholder("x")
    keep_node = graph.get_attr("keep_attr")
    skip_node = graph.get_attr("skip_attr")
    sum_node = graph.call_function(
        torch.ops.aten.add.Tensor, (x_node, keep_node)
    )
    graph.output(
        graph.call_function(torch.ops.aten.add.Tensor, (sum_node, skip_node))
    )

    keep_tensor = torch.tensor([1.0, 2.0])
    skip_tensor = torch.tensor([3.0, 4.0])
    root = torch.nn.Module()
    root.register_buffer("keep_attr", keep_tensor)
    root.register_buffer("skip_attr", skip_tensor)
    gm = torch.fx.GraphModule(root, graph)

    results = list(
        fx_utils.iter_tensor_get_attrs(gm, skip_targets={"skip_attr"})
    )

    self.assertLen(results, 1)
    self.assertIs(results[0][0], gm)
    self.assertEqual(results[0][1], "keep_attr")
    self.assertIs(results[0][2], keep_tensor)

  def test_iter_tensor_get_attrs_accepts_owned_and_detached_graph(self):
    graph = torch.fx.Graph()
    x_node = graph.placeholder("x")
    const_node = graph.get_attr("const_tensor")
    graph.output(
        graph.call_function(torch.ops.aten.add.Tensor, (x_node, const_node))
    )
    const_tensor = torch.tensor([1.0, 2.0])
    root = torch.nn.Module()
    root.register_buffer("const_tensor", const_tensor)
    gm = torch.fx.GraphModule(root, graph)

    owned_results = list(fx_utils.iter_tensor_get_attrs(gm.graph))
    self.assertLen(owned_results, 1)
    self.assertIs(owned_results[0][0], gm)
    self.assertEqual(owned_results[0][1], "const_tensor")
    self.assertIs(owned_results[0][2], const_tensor)

    detached_graph = torch.fx.Graph()
    detached_graph.get_attr("const_tensor")
    self.assertEmpty(list(fx_utils.iter_tensor_get_attrs(detached_graph)))

  def test_iter_tensor_get_attrs_nested_graph_modules(self):
    child_graph = torch.fx.Graph()
    child_x = child_graph.placeholder("x")
    child_const_node = child_graph.get_attr("child_tensor")
    child_graph.output(
        child_graph.call_function(
            torch.ops.aten.add.Tensor, (child_x, child_const_node)
        )
    )
    child_tensor = torch.tensor([1.0, 2.0])
    child_root = torch.nn.Module()
    child_root.register_buffer("child_tensor", child_tensor)
    child_gm = torch.fx.GraphModule(child_root, child_graph)

    parent_graph = torch.fx.Graph()
    parent_x = parent_graph.placeholder("x")
    parent_const_node = parent_graph.get_attr("parent_tensor")
    child_out = parent_graph.call_module("child", (parent_x,))
    parent_graph.output(
        parent_graph.call_function(
            torch.ops.aten.add.Tensor, (child_out, parent_const_node)
        )
    )
    parent_tensor = torch.tensor([3.0, 4.0])
    parent_root = torch.nn.Module()
    parent_root.register_buffer("parent_tensor", parent_tensor)
    parent_root.add_module("child", child_gm)
    parent_gm = torch.fx.GraphModule(parent_root, parent_graph)

    results = list(fx_utils.iter_tensor_get_attrs(parent_gm))

    self.assertLen(results, 2)
    self.assertIs(results[0][0], parent_gm)
    self.assertEqual(results[0][1], "parent_tensor")
    self.assertIs(results[0][2], parent_tensor)
    self.assertIs(results[1][0], child_gm)
    self.assertEqual(results[1][1], "child_tensor")
    self.assertIs(results[1][2], child_tensor)

  def test_get_subgraph_modules(self):
    def _make_identity_gm() -> torch.fx.GraphModule:
      g = torch.fx.Graph()
      x = g.placeholder("x")
      g.output(x)
      return torch.fx.GraphModule(torch.nn.Module(), g)

    true_gm = _make_identity_gm()
    false_gm = _make_identity_gm()

    root = torch.nn.Module()
    root.add_module("true_fn", true_gm)
    root.add_module("false_fn", false_gm)
    root.register_buffer("non_gm", torch.tensor(1.0))
    root.register_buffer("missing_submod", torch.tensor(0.0))

    graph = torch.fx.Graph()
    pred = graph.placeholder("pred")
    x = graph.placeholder("x")
    true_attr = graph.get_attr("true_fn")
    false_attr = graph.get_attr("false_fn")
    non_gm_attr = graph.get_attr("non_gm")
    missing_attr = graph.get_attr("missing_submod")
    add_node = graph.call_function(torch.ops.aten.add.Tensor, (x, non_gm_attr))
    cond_node = graph.call_function(
        torch.ops.higher_order.cond,
        (pred, true_attr, false_attr, (x, non_gm_attr, missing_attr)),
    )
    graph.output(cond_node)
    gm = torch.fx.GraphModule(root, graph)
    del gm.missing_submod

    self.assertEmpty(list(fx_utils.get_subgraph_modules(None, cond_node)))
    self.assertEmpty(list(fx_utils.get_subgraph_modules(gm, add_node)))
    self.assertEqual(
        list(fx_utils.get_subgraph_modules(gm, cond_node)),
        [true_gm, false_gm],
    )

  def test_iter_tensor_get_attrs_qualified_skip_targets(self):
    child_graph = torch.fx.Graph()
    child_x = child_graph.placeholder("x")
    child_const = child_graph.get_attr("_tensor_constant0")
    child_graph.output(
        child_graph.call_function(
            torch.ops.aten.add.Tensor, (child_x, child_const)
        )
    )
    child_tensor = torch.tensor([1.0, 2.0])
    child_root = torch.nn.Module()
    child_root.register_buffer("_tensor_constant0", child_tensor)
    child_gm = torch.fx.GraphModule(child_root, child_graph)

    parent_graph = torch.fx.Graph()
    parent_x = parent_graph.placeholder("x")
    parent_const = parent_graph.get_attr("_tensor_constant0")
    child_out = parent_graph.call_module("child", (parent_x,))
    parent_graph.output(
        parent_graph.call_function(
            torch.ops.aten.add.Tensor, (child_out, parent_const)
        )
    )
    parent_tensor = torch.tensor([3.0, 4.0])
    parent_root = torch.nn.Module()
    parent_root.register_buffer("_tensor_constant0", parent_tensor)
    parent_root.add_module("child", child_gm)
    parent_gm = torch.fx.GraphModule(parent_root, parent_graph)

    skip_root = list(
        fx_utils.iter_tensor_get_attrs(
            parent_gm, skip_targets={"_tensor_constant0"}
        )
    )
    self.assertLen(skip_root, 1)
    self.assertIs(skip_root[0][0], child_gm)
    self.assertEqual(skip_root[0][1], "_tensor_constant0")
    self.assertIs(skip_root[0][2], child_tensor)

    skip_child = list(
        fx_utils.iter_tensor_get_attrs(
            parent_gm, skip_targets={"child._tensor_constant0"}
        )
    )
    self.assertLen(skip_child, 1)
    self.assertIs(skip_child[0][0], parent_gm)
    self.assertEqual(skip_child[0][1], "_tensor_constant0")
    self.assertIs(skip_child[0][2], parent_tensor)

  def test_iter_tensor_get_attrs_skip_nested_module_prefix(self):
    def _make_const_submod(tensor: torch.Tensor) -> torch.fx.GraphModule:
      g = torch.fx.Graph()
      px = g.placeholder("x")
      c = g.get_attr("_tensor_constant0")
      g.output(g.call_function(torch.ops.aten.add.Tensor, (px, c)))
      mod = torch.nn.Module()
      mod.register_buffer("_tensor_constant0", tensor)
      return torch.fx.GraphModule(mod, g)

    grandchild_tensor = torch.tensor([1.0, 2.0])
    grandchild_gm = _make_const_submod(grandchild_tensor)

    child_graph = torch.fx.Graph()
    cx = child_graph.placeholder("x")
    cc = child_graph.get_attr("_tensor_constant0")
    gc_out = child_graph.call_module("grandchild", (cx,))
    child_graph.output(
        child_graph.call_function(torch.ops.aten.add.Tensor, (gc_out, cc))
    )
    child_tensor = torch.tensor([3.0, 4.0])
    child_root = torch.nn.Module()
    child_root.register_buffer("_tensor_constant0", child_tensor)
    child_root.add_module("grandchild", grandchild_gm)
    child_gm = torch.fx.GraphModule(child_root, child_graph)

    sibling_tensor = torch.tensor([5.0, 6.0])
    sibling_gm = _make_const_submod(sibling_tensor)

    parent_graph = torch.fx.Graph()
    px = parent_graph.placeholder("x")
    pc = parent_graph.get_attr("_tensor_constant0")
    c_out = parent_graph.call_module("child", (px,))
    s_out = parent_graph.call_module("child_other", (c_out,))
    parent_graph.output(
        parent_graph.call_function(torch.ops.aten.add.Tensor, (s_out, pc))
    )
    parent_tensor = torch.tensor([7.0, 8.0])
    parent_root = torch.nn.Module()
    parent_root.register_buffer("_tensor_constant0", parent_tensor)
    parent_root.add_module("child", child_gm)
    parent_root.add_module("child_other", sibling_gm)
    parent_gm = torch.fx.GraphModule(parent_root, parent_graph)

    kept = list(
        fx_utils.iter_tensor_get_attrs(parent_gm, skip_targets={"child"})
    )
    self.assertEqual(
        [(gm, attr) for gm, attr, _ in kept],
        [(parent_gm, "_tensor_constant0"), (sibling_gm, "_tensor_constant0")],
    )
    self.assertIs(kept[0][2], parent_tensor)
    self.assertIs(kept[1][2], sibling_tensor)

  def test_is_integer_dtype(self):
    for dtype in (
        torch.uint8,
        torch.uint16,
        torch.uint32,
        torch.uint64,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    ):
      with self.subTest(dtype=dtype):
        self.assertTrue(fx_utils.is_integer_dtype(dtype))
    for dtype in (torch.bool, torch.float32, torch.bfloat16, torch.complex64):
      with self.subTest(dtype=dtype):
        self.assertFalse(fx_utils.is_integer_dtype(dtype))


if __name__ == "__main__":
  absltest.main()
