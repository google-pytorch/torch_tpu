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

"""Unit tests for GraphTransformContext."""

from __future__ import annotations
from absl.testing import absltest
import sympy
import torch
from torch._dynamo.backends.common import aot_autograd
from torch_tpu._internal.compile.dynamic import graph_transform_context
from torch_tpu._internal.compile.dynamic import graph_transformations
from torch_tpu._internal.compile.dynamic import output_sym_shape
from torch_tpu._internal.compile.dynamic import sym_bounds_manager
from torch_tpu._internal.compile.dynamic import sym_utils
from tests import seed_test_utils


class GraphTransformContextTest(seed_test_utils.RepeatableTest):

  def test_has_dynamic_shape(self):
    captured_gm = None

    def fw_compiler(graph_module, example_inputs):
      del example_inputs
      nonlocal captured_gm
      captured_gm = graph_module
      return graph_module

    @torch.compile(backend=aot_autograd(fw_compiler=fw_compiler), dynamic=True)
    def f(x, y):
      return x + 1, y + 1

    t1 = torch.ones(4)
    t2 = torch.ones(4)
    torch._dynamo.mark_dynamic(t1, 0, min=2, max=8)

    f(t1, t2)

    self.assertIsNotNone(captured_gm)
    placeholders = list(
        captured_gm.graph.find_nodes(op="placeholder", sort=True)
    )
    # Dynamic placeholder vs static placeholder
    self.assertTrue(sym_utils.has_dynamic_shape(placeholders[1]))
    self.assertFalse(sym_utils.has_dynamic_shape(placeholders[2]))

  def test_symbol_manager_extraction(self):
    captured_sm = None
    captured_output_sym_shapes = None

    def fw_compiler(graph_module, example_inputs):
      nonlocal captured_sm, captured_output_sym_shapes
      bm = sym_bounds_manager.SymBoundsManager(example_inputs)
      captured_sm = graph_transform_context.GraphTransformContext(
          graph_module, example_inputs, bm.get_fallback_symbol_bounds()
      )
      captured_output_sym_shapes = output_sym_shape.create_output_sym_shapes(
          graph_module, example_inputs
      )
      return graph_module

    @torch.compile(backend=aot_autograd(fw_compiler=fw_compiler), dynamic=True)
    def f(x):
      return x + 1

    t = torch.ones(4)
    torch._dynamo.mark_dynamic(t, 0, min=2, max=8)

    f(t)

    self.assertIsNotNone(captured_sm)
    self.assertEqual([s.is_dynamic for s in captured_output_sym_shapes], [True])
    self.assertEqual(
        captured_sm.get_symint_bounds(captured_sm.example_inputs[1].shape[0]),
        (2, 8),
    )
    self.assertEqual(
        captured_sm.get_upper_bound(captured_sm.example_inputs[1].shape[0]), 8
    )

  def test_symbol_manager_static_shape(self):
    captured_sm = None
    captured_output_sym_shapes = None

    def fw_compiler(graph_module, example_inputs):
      nonlocal captured_sm, captured_output_sym_shapes
      bm = sym_bounds_manager.SymBoundsManager(example_inputs)
      captured_sm = graph_transform_context.GraphTransformContext(
          graph_module, example_inputs, bm.get_fallback_symbol_bounds()
      )
      captured_output_sym_shapes = output_sym_shape.create_output_sym_shapes(
          graph_module, example_inputs
      )
      return graph_module

    @torch.compile(backend=aot_autograd(fw_compiler=fw_compiler))
    def f(x):
      return x + 1

    t = torch.ones(2, 3)

    f(t)

    self.assertIsNotNone(captured_sm)
    self.assertEqual(
        [s.is_dynamic for s in captured_output_sym_shapes], [False]
    )
    self.assertEqual(
        captured_sm.get_upper_bound(captured_sm.example_inputs[0].shape[0]), 2
    )
    self.assertEqual(
        captured_sm.get_upper_bound(captured_sm.example_inputs[0].shape[1]), 3
    )

  def test_validate_bounds_with_multi_symbol_sum_guard(self):
    captured_bm = None

    def fw_compiler(graph_module, example_inputs):
      nonlocal captured_bm
      captured_bm = sym_bounds_manager.SymBoundsManager(example_inputs)
      captured_bm.get_fallback_symbol_bounds()
      return graph_module

    @torch.compile(backend=aot_autograd(fw_compiler=fw_compiler), dynamic=True)
    def f(x, y):
      assert x.shape[0] + y.shape[0] == 64
      return x * 2, y * 3

    t1 = torch.ones(20)
    t2 = torch.ones(44)
    torch._dynamo.mark_dynamic(t1, 0)
    torch._dynamo.mark_dynamic(t2, 0)

    f(t1, t2)

    self.assertIsNotNone(captured_bm)

  def test_scan_inputs_create_placeholders_digit_and_empty_names(self):
    """Tests ScanInputsCreatePlaceholdersPass prefixes digit/empty SymInts."""
    ph_names: list[str] = []

    def fw_compiler(graph_module, example_inputs):
      shape_env = next(
          x.node.shape_env
          for x in example_inputs
          if isinstance(x, torch.SymInt)
      )
      sym = next(x for x in example_inputs if isinstance(x, torch.SymInt))
      bm = sym_bounds_manager.SymBoundsManager(example_inputs)
      ctx = graph_transform_context.GraphTransformContext(
          graph_module, example_inputs, bm.get_fallback_symbol_bounds()
      )
      sub_graph = torch.fx.Graph()
      ph_digit = sub_graph.placeholder("digit_sym")
      ph_digit.meta["val"] = 4 * sym
      ph_empty = sub_graph.placeholder("empty_sym")
      ph_empty.meta["val"] = shape_env.create_symintnode(
          sympy.Symbol("???"), hint=4
      )
      ph_tensor = sub_graph.placeholder("x")
      ph_tensor.meta["val"] = torch.empty((), device="cpu")
      sub_graph.output(ph_tensor)
      sub_gm = torch.fx.GraphModule({}, sub_graph)
      graph_transformations.ScanInputsCreatePlaceholdersPass(
          ctx, [ph_digit, ph_empty, ph_tensor]
      )(sub_gm)
      ph_names.extend(
          n.name
          for n in sub_gm.graph.find_nodes(op="placeholder")
          if n not in (ph_digit, ph_empty, ph_tensor)
      )
      return graph_module

    @torch.compile(backend=aot_autograd(fw_compiler=fw_compiler), dynamic=True)
    def f(x):
      return x + 1

    f(torch.ones(6))
    self.assertLen(ph_names, 2)
    self.assertRegex(ph_names[0], r"^sym_4_s\d+_size$")
    self.assertEqual(ph_names[1], "sym_size")

  def test_symexpr_to_aten_mod_and_cleandiv(self):
    """Tests CUSTOM_SYMPY_FUNCS handles Mod, PythonMod, and CleanDiv."""
    graph = torch.fx.Graph()
    s0_ph = graph.placeholder("s0_size")
    s0_ph.meta["val"] = torch.empty((), dtype=torch.int32)
    out = graph.output(s0_ph)
    gm = torch.fx.GraphModule({}, graph)

    s0 = sympy.Symbol("s0")
    expr = (
        sympy.Function("CleanDiv")(s0, 2)
        + sympy.Function("PythonMod")(s0, 3)
        + sympy.Mod(s0, 4)
    )
    node = sym_utils.symexpr_to_aten(gm, out, expr, {"s0": s0_ph})
    self.assertIsNotNone(node)
    out.args = (node,)
    gm.recompile()
    call_methods = [n.target for n in gm.graph.nodes if n.op == "call_method"]
    self.assertIn("to", call_methods)
    call_targets = [n.target for n in gm.graph.nodes if n.op == "call_function"]
    self.assertNotEmpty(call_targets)

    # For s0=7: 7 // 2 + (7 % 3) + (7 % 4) = 3 + 1 + 3 = 7.
    res_7 = gm(torch.tensor(7, dtype=torch.int32))
    self.assertEqual(res_7.dtype, torch.int32)
    self.assertEqual(res_7.item(), 7)

    # For s0=10: 10 // 2 + (10 % 3) + (10 % 4) = 5 + 1 + 2 = 8.
    res_10 = gm(torch.tensor(10, dtype=torch.int32))
    self.assertEqual(res_10.dtype, torch.int32)
    self.assertEqual(res_10.item(), 8)


if __name__ == "__main__":
  absltest.main()
