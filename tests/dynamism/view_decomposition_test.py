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

"""Unit tests for view decomposition."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
import sympy
import torch
from torch._dynamo import source
from torch._dynamo.backends.common import aot_autograd
from torch._subclasses import fake_tensor
from torch.fx.experimental import _config as fx_config
from torch.fx.experimental import symbolic_shapes
from torch_tpu._internal.compile.dynamic import view_decomposition
from torch_tpu._internal.utils import test_utils as utils
from tests import seed_test_utils


def _make_nonneg_backed_symint(
    shape_env: symbolic_shapes.ShapeEnv, name: str, hint: int
) -> torch.SymInt:
  """Creates a backed `SymInt` in `[0, inf)` without `positive=True`."""
  expr = shape_env.create_unspecified_symbol(
      hint,
      source.ConstantSource(name),
      dynamic_dim=symbolic_shapes.DimDynamic.DYNAMIC,
  )
  sym = shape_env.create_symintnode(expr, hint=hint)
  if not isinstance(sym, torch.SymInt):
    raise TypeError(f"Expected torch.SymInt for {name!r}, got {type(sym)}")
  symbolic_shapes.constrain_range(sym, min=0)
  return sym


class ViewDecompositionTest(seed_test_utils.RepeatableTest):

  def _is_dynamic_symint(self, val: Any) -> bool:
    """Checks if a value or node represents a dynamic (non-constant) SymInt."""
    if isinstance(val, torch.fx.Node) and "val" in val.meta:
      val = val.meta["val"]
    if isinstance(val, torch.SymInt):
      return True
    return False

  def _assert_base_shapes_match(
      self,
      node_base_shape: Sequence[int | torch.SymInt],
      tensor_base_shape: Sequence[int | torch.SymInt],
  ):
    """Verifies that base shapes match, ignoring dynamic symint dimensions."""
    self.assertLen(
        node_base_shape,
        len(tensor_base_shape),
        f"Rank mismatch: {node_base_shape} vs {tensor_base_shape}",
    )
    for i, (node_dim, tensor_dim) in enumerate(
        zip(node_base_shape, tensor_base_shape)
    ):
      if self._is_dynamic_symint(node_dim):
        # Ignore dynamic symint dimension: torch.fx.Node has SymInt while torch.Tensor has static int
        continue
      if isinstance(node_dim, torch.SymInt):
        if hasattr(node_dim, "node") and hasattr(node_dim.node, "expr"):
          expr = node_dim.node.expr
          if isinstance(expr, (int, sympy.Integer)):
            self.assertEqual(
                int(expr),
                int(tensor_dim),
                f"Dimension {i} mismatch: {node_dim} vs {tensor_dim}",
            )
            continue
        # Fallback if it's dynamic SymInt
        continue
      self.assertEqual(
          int(node_dim),
          int(tensor_dim),
          f"Dimension {i} mismatch: {node_dim} vs {tensor_dim}",
      )

  def _capture_view_node(
      self,
      base_tensor: torch.Tensor,
      view_fn: Any,
  ) -> tuple[
      torch.fx.Node,
      tuple[
          Sequence[int | torch.SymInt],
          Sequence[tuple[str, tuple[Any, ...]]],
      ]
      | None,
  ]:
    """Compiles view_fn(base_tensor) and calls view_decomposition mid-compilation inside fw_compiler."""
    torch._dynamo.reset()
    captured_node = None
    captured_decomp = None
    self.guards_before = []
    self.guards_after = []

    def fw_compiler(graph_module, example_inputs):
      del example_inputs
      nonlocal captured_node, captured_decomp
      # The argument to add is the result of view_fn
      for node in reversed(list(graph_module.graph.nodes)):
        if (
            node.op == "call_function"
            and node.target == torch.ops.aten.add.Tensor
        ):
          captured_node = node.args[0]
          break
      if captured_node is None:
        for node in reversed(list(graph_module.graph.nodes)):
          if node.op != "output":
            captured_node = node
            break
      if captured_node is not None:
        shape_env = None
        val = captured_node.meta.get("val")
        if val is not None:
          for dim in list(val.shape) + list(val.stride()):
            if isinstance(dim, torch.SymInt) and hasattr(dim.node, "shape_env"):
              shape_env = dim.node.shape_env
              break

        if shape_env is not None:
          self.guards_before = list(shape_env.guards)

        captured_decomp = view_decomposition.decompose_into_view_sequence(
            captured_node
        )

        if shape_env is not None:
          self.guards_after = list(shape_env.guards)
      return graph_module

    @torch.compile(backend=aot_autograd(fw_compiler=fw_compiler))
    def dummy_fn(x):
      y = view_fn(x)
      return y + y

    dummy_fn(base_tensor)
    self.assertIsNotNone(captured_node, "Failed to capture view node")
    return captured_node, captured_decomp

  def _print_decomposition(
      self,
      node_or_val: torch.fx.Node | torch.Tensor,
      decomp: (
          tuple[
              Sequence[int | torch.SymInt],
              Sequence[tuple[str, tuple[Any, ...]]],
          ]
          | None
      ),
  ) -> None:
    """Prints the decomposition of a tensor or FX node along with its shape and stride."""
    if isinstance(node_or_val, torch.fx.Node):
      val = node_or_val.meta.get("val")
      print(
          f"Input FX Node '{node_or_val.name}' (op={node_or_val.op},"
          f" target={getattr(node_or_val, 'target', None)}):"
      )
      if val is not None:
        print(f"  Node val shape: {val.shape}")
        print(f"  Node val stride: {val.stride()}")
    else:
      print(
          f"Input Tensor shape: {node_or_val.shape}, stride:"
          f" {node_or_val.stride()}"
      )

    if decomp is None:
      print("  Decomposition is None")
      return
    base_shape, view_ops = decomp
    print(f"  Decomp Base shape: {base_shape}")
    print(f"  Decomp View ops: {view_ops}")

  def _print_guards(self) -> None:
    """Prints the before, after, and newly added guards recorded on self."""
    guards_before_exprs = [getattr(g, "expr", g) for g in self.guards_before]
    guards_after_exprs = [getattr(g, "expr", g) for g in self.guards_after]
    print(f"  Guards before ({len(self.guards_before)}): {guards_before_exprs}")
    print(f"  Guards after ({len(self.guards_after)}): {guards_after_exprs}")
    new_guards = guards_after_exprs[len(self.guards_before) :]
    print(f"  New guards added ({len(new_guards)}): {new_guards}")

  @parameterized.named_parameters(
      ("unclamped_hint_4", False, 4),
      ("unclamped_hint_0", False, 0),
      ("clamped_hint_4", True, 4),
      ("clamped_hint_1", True, 1),
      ("clamped_hint_0", True, 0),
  )
  def test_needs_view_decomposition_symbolic_strides_no_guards(
      self, clamp_stride: bool, s1_hint: int
  ):
    shape_env = symbolic_shapes.ShapeEnv(specialize_zero_one=False)
    fake_mode = fake_tensor.FakeTensorMode(shape_env=shape_env)
    with fx_config.patch(backed_size_oblivious=True):
      s0 = _make_nonneg_backed_symint(shape_env, "s0", 3)
      s1 = _make_nonneg_backed_symint(shape_env, "s1", s1_hint)
      clamped_s1 = torch.sym_max(1, s1)
      self.assertIsInstance(clamped_s1, torch.SymInt)
      self.assertNotEqual(clamped_s1.node.expr, s1.node.expr)
      with fake_mode:
        base = torch.empty((100,))
        stride_0 = clamped_s1 * 2 if clamp_stride else s1 * 2
        tensor = base.as_strided((s0, s1, 2), (stride_0, 2, 1))
    # Evaluate outside `backed_size_oblivious` so `guard_or_false` regressions
    # cannot hide behind size-oblivious guard suppression.
    self.assertFalse(symbolic_shapes.statically_known_true(s1 == 0))
    self.assertFalse(symbolic_shapes.statically_known_true(s1 >= 1))
    guards_before = list(shape_env.guards)

    self.assertFalse(view_decomposition.needs_view_decomposition(tensor))
    self.assertIsNone(view_decomposition.decompose_into_view_sequence(tensor))
    self.assertEqual(shape_env.guards, guards_before)

  def test_needs_view_decomposition_new_empty_unbacked_dim_no_guard_error(self):
    shape_env = symbolic_shapes.ShapeEnv()
    fake_mode = fake_tensor.FakeTensorMode(shape_env=shape_env)
    u0 = shape_env.create_unbacked_symint()
    u1 = shape_env.create_unbacked_symint()
    with fake_mode:
      rebuilt = torch.empty((2, u0, u1)).new_empty((2, u0, u1))
    guards_before = list(shape_env.guards)

    self.assertFalse(view_decomposition.needs_view_decomposition(rebuilt))
    self.assertIsNone(view_decomposition.decompose_into_view_sequence(rebuilt))
    self.assertEqual(shape_env.guards, guards_before)

  @parameterized.named_parameters(
      ("zero_hint_offset", 0),
      ("nonzero_hint_offset", 4),
  )
  def test_needs_view_decomposition_symbolic_offset_no_guards(self, hint: int):
    shape_env = symbolic_shapes.ShapeEnv(specialize_zero_one=False)
    fake_mode = fake_tensor.FakeTensorMode(shape_env=shape_env)
    with fx_config.patch(backed_size_oblivious=True):
      offset = _make_nonneg_backed_symint(shape_env, "offset", hint)
      with fake_mode:
        base = torch.empty((64,))
        tensor = base.as_strided((3, 4), (4, 1), storage_offset=offset)
    is_zero = offset == 0
    self.assertIsInstance(is_zero, torch.SymBool)
    self.assertNotIn(is_zero.node.expr, (sympy.true, sympy.false))
    guards_before = list(shape_env.guards)

    self.assertTrue(view_decomposition.needs_view_decomposition(tensor))
    self.assertEqual(shape_env.guards, guards_before)

  def test_needs_view_decomposition_unbacked_offset_no_guard_error(self):
    shape_env = symbolic_shapes.ShapeEnv()
    fake_mode = fake_tensor.FakeTensorMode(shape_env=shape_env)
    offset = shape_env.create_unbacked_symint()
    symbolic_shapes.constrain_range(offset, min=0, max=52)
    with fake_mode:
      base = torch.empty((64,))
      tensor = base.as_strided((3, 4), (4, 1), storage_offset=offset)
    guards_before = list(shape_env.guards)

    self.assertTrue(view_decomposition.needs_view_decomposition(tensor))
    self.assertEqual(shape_env.guards, guards_before)

  @parameterized.named_parameters(
      ("matches_expected_at_hint", 4),
      ("exceeds_expected_at_hint", 8),
  )
  def test_needs_view_decomposition_opaque_symbolic_stride_no_guards(
      self, stride_hint: int
  ):
    shape_env = symbolic_shapes.ShapeEnv()
    fake_mode = fake_tensor.FakeTensorMode(shape_env=shape_env)
    sym_stride = _make_nonneg_backed_symint(shape_env, "s_stride", stride_hint)
    with fake_mode:
      base = torch.empty((64,))
      tensor = base.as_strided((3, 4), (sym_stride, 1))
    guards_before = list(shape_env.guards)

    self.assertFalse(
        view_decomposition.has_contiguous_strides(tensor.shape, tensor.stride())
    )
    self.assertTrue(view_decomposition.needs_view_decomposition(tensor))
    self.assertEqual(shape_env.guards, guards_before)

  def test_has_contiguous_strides_unbacked_stride_returns_false(self):
    shape_env = symbolic_shapes.ShapeEnv()
    unbacked_stride = shape_env.create_unbacked_symint()
    guards_before = list(shape_env.guards)

    self.assertFalse(
        view_decomposition.has_contiguous_strides((3, 4), (unbacked_stride, 1))
    )
    self.assertEqual(shape_env.guards, guards_before)

  def test_has_contiguous_strides_nested_int(self):
    nested = torch.nested.nested_tensor(
        [torch.empty(2, 4), torch.empty(3, 4)], layout=torch.jagged
    )
    self.assertTrue(symbolic_shapes.is_nested_int(nested.shape[1]))
    self.assertTrue(
        view_decomposition.has_contiguous_strides(nested.shape, nested.stride())
    )

  # TODO(b/582377587): Remove or update once `_decompose_layout` is guard-free.
  @parameterized.named_parameters(
      ("hint_equal_stride", 4, lambda sym: ((3, 4), (sym, 1), 0)),
      ("hint_zero_offset", 0, lambda sym: ((3, 4), (4, 1), sym)),
      ("zero_dim_hint_zero_offset", 0, lambda sym: ((), (), sym)),
      (
          "unit_dim_wide_stride_hint_equal_stride",
          4,
          lambda sym: ((1, 4, 4), (100, sym, 1), 0),
      ),
      (
          "interior_unit_dim_hint_equal_stride",
          4,
          lambda sym: ((2, 1, 4), (sym, 99, 1), 0),
      ),
  )
  def test_decompose_hint_contiguous_symbolic_layout_returns_none(
      self,
      hint: int,
      make_layout: Callable[
          [torch.SymInt],
          tuple[
              tuple[int, ...],
              tuple[int | torch.SymInt, ...],
              int | torch.SymInt,
          ],
      ],
  ):
    shape_env = symbolic_shapes.ShapeEnv(specialize_zero_one=False)
    fake_mode = fake_tensor.FakeTensorMode(shape_env=shape_env)
    with fx_config.patch(backed_size_oblivious=True):
      sym = _make_nonneg_backed_symint(shape_env, "s0", hint)
      shape, strides, offset = make_layout(sym)
      with fake_mode:
        base = torch.empty((128,))
        tensor = base.as_strided(shape, strides, storage_offset=offset)
    sym_expr = sym.node.expr
    guards_before = list(shape_env.guards)

    self.assertTrue(view_decomposition.needs_view_decomposition(tensor))
    self.assertEqual(shape_env.guards, guards_before)
    self.assertIsNone(view_decomposition.decompose_into_view_sequence(tensor))
    new_guards = shape_env.guards[len(guards_before) :]
    self.assertLen(new_guards, 1)
    self.assertEqual(new_guards[0].expr, sympy.Eq(sym_expr, hint))

  # TODO(b/582377587): Remove or update once `_decompose_layout` is guard-free.
  @parameterized.named_parameters(
      ("zero_hint_dim", 0),
      ("positive_hint_dim", 4),
  )
  def test_decompose_hint_zero_offset_with_clamped_stride_no_dim_guard(
      self, dim_hint: int
  ):
    shape_env = symbolic_shapes.ShapeEnv(specialize_zero_one=False)
    fake_mode = fake_tensor.FakeTensorMode(shape_env=shape_env)
    with fx_config.patch(backed_size_oblivious=True):
      offset = _make_nonneg_backed_symint(shape_env, "offset", 0)
      s1 = _make_nonneg_backed_symint(shape_env, "s1", dim_hint)
      with fake_mode:
        base = torch.empty((128,))
        tensor = base.as_strided(
            (3, s1, 2),
            (torch.sym_max(1, s1) * 2, 2, 1),
            storage_offset=offset,
        )
    self.assertFalse(symbolic_shapes.statically_known_true(s1 == 0))
    self.assertFalse(symbolic_shapes.statically_known_true(s1 >= 1))
    offset_expr = offset.node.expr
    s1_expr = s1.node.expr
    guards_before = list(shape_env.guards)

    self.assertIsNone(view_decomposition.decompose_into_view_sequence(tensor))
    new_guards = shape_env.guards[len(guards_before) :]
    self.assertLen(new_guards, 1)
    self.assertEqual(new_guards[0].expr, sympy.Eq(offset_expr, 0))
    self.assertNotIn(s1_expr, new_guards[0].expr.free_symbols)

  @parameterized.named_parameters(
      ("scalar", (), (), True),
      ("empty_dim", (0, 4), (1, 1), True),
      ("unit_dim_arbitrary_stride", (1, 4), (99, 1), True),
      ("interior_unit_dim", (2, 1, 4), (4, 99, 1), True),
      ("transposed", (3, 4), (1, 3), False),
      ("row_major", (3, 4), (4, 1), True),
      ("mismatched_rank_empty", (0, 4), (1,), False),
      ("mismatched_rank", (2, 3), (1,), False),
  )
  def test_has_contiguous_strides(
      self, shape: tuple[int, ...], strides: tuple[int, ...], expected: bool
  ):
    self.assertEqual(
        view_decomposition.has_contiguous_strides(shape, strides), expected
    )

  def test_decompose_dynamic_shape_and_dynamic_stride_transpose(self):
    """Tests view decomposition when torch.fx.Node has SymInt in both shape and stride."""
    # Dynamic tensor: dim 1 is dynamic
    base_dyn = torch.randn(16, 20, 8, 64)
    torch._dynamo.mark_dynamic(base_dyn, 1, min=10, max=100)

    view_node, node_decomp = self._capture_view_node(
        base_dyn, lambda x: x.transpose(1, 2)
    )

    # Static tensor view
    base_static = torch.randn(16, 20, 8, 64)
    view_static = base_static.transpose(1, 2)

    # Decompose static tensor
    tensor_decomp = view_decomposition.decompose_into_view_sequence(view_static)

    self._print_decomposition(view_node, node_decomp)
    self._print_guards()
    self._print_decomposition(view_static, tensor_decomp)

    self.assertIsNotNone(node_decomp)
    self.assertIsNotNone(tensor_decomp)

    node_base_shape, _ = node_decomp
    tensor_base_shape, tensor_view_ops = tensor_decomp

    # Verify base shape matches ignoring symint dimension
    self._assert_base_shapes_match(node_base_shape, tensor_base_shape)
    self.assertEqual(tensor_base_shape, [16, 20, 8, 64])
    self.assertEqual(tensor_view_ops, [("permute", ([0, 2, 1, 3],))])

  def test_decompose_static_shape_dynamic_stride_slice(self):
    """Tests view decomposition when torch.fx.Node has static shape but dynamic stride."""
    # Dynamic base buffer: dim 2 is dynamic
    base_dyn = torch.randn(16, 8, 256, 8)
    torch._dynamo.mark_dynamic(base_dyn, 2, min=128, max=512)

    view_node, node_decomp = self._capture_view_node(
        base_dyn, lambda x: x[:, :, -127:, :]
    )

    # Static tensor view
    base_static = torch.randn(16, 8, 256, 8)
    view_static = base_static[:, :, -127:, :]

    # Decompose static tensor
    tensor_decomp = view_decomposition.decompose_into_view_sequence(view_static)

    self._print_decomposition(view_node, node_decomp)
    self._print_guards()
    self._print_decomposition(view_static, tensor_decomp)

    self.assertIsNotNone(node_decomp)
    self.assertIsNotNone(tensor_decomp)

    node_base_shape, _ = node_decomp
    tensor_base_shape, _ = tensor_decomp

    self._assert_base_shapes_match(node_base_shape, tensor_base_shape)
    self.assertEqual(tensor_base_shape, [16, 8, 256, 8])

  def test_decompose_prefix_slice(self):
    """Tests view decomposition on prefix slice of dynamic tensor."""
    base_dyn = torch.randn(32, 200, 64)
    torch._dynamo.mark_dynamic(base_dyn, 1, min=100, max=500)

    view_node, node_decomp = self._capture_view_node(
        base_dyn, lambda x: x[:, :50, :]
    )

    base_static = torch.randn(32, 200, 64)
    view_static = base_static[:, :50, :]

    tensor_decomp = view_decomposition.decompose_into_view_sequence(view_static)

    self._print_decomposition(view_node, node_decomp)
    self._print_guards()
    self._print_decomposition(view_static, tensor_decomp)

    self.assertIsNotNone(node_decomp)
    self.assertIsNotNone(tensor_decomp)

    node_base_shape, _ = node_decomp
    tensor_base_shape, _ = tensor_decomp

    self._assert_base_shapes_match(node_base_shape, tensor_base_shape)
    self.assertEqual(tensor_base_shape, [32, 200, 64])

  def test_decompose_dynamic_slice_dynamic_shape_and_stride(self):
    """Tests view decomposition on dynamic offset slice where shape and stride have SymInt."""
    base_dyn = torch.randn(10, 40, 20)
    torch._dynamo.mark_dynamic(base_dyn, 1)

    view_node, node_decomp = self._capture_view_node(
        base_dyn, lambda x: x[:, 10:, :]
    )

    base_static = torch.randn(10, 40, 20)
    view_static = base_static[:, 10:, :]

    tensor_decomp = view_decomposition.decompose_into_view_sequence(view_static)

    self._print_decomposition(view_node, node_decomp)
    self._print_guards()
    self._print_decomposition(view_static, tensor_decomp)

    self.assertIsNotNone(node_decomp)
    self.assertIsNotNone(tensor_decomp)

    node_base_shape, node_view_ops = node_decomp
    tensor_base_shape, _ = tensor_decomp

    self._assert_base_shapes_match(node_base_shape, tensor_base_shape)
    self.assertEqual(tensor_base_shape, [10, 40, 20])

    # Verify that the view node shape and the slice end in view_ops are dynamic SymInts
    self.assertIsInstance(view_node.meta["val"].shape[1], torch.SymInt)
    self.assertEqual(node_view_ops[0][0], "slice")
    self.assertIsInstance(node_view_ops[0][1][2], torch.SymInt)

  def test_decompose_dynamic_dim0_slice_with_storage_offset(self):
    """Tests view decomposition on a tensor with dynamic dim 0 and offset 10.

    Matches the example in _delinearize_storage_offset docstring:
      base shape = (m, 3, 3) where dim 0 (m) is dynamic (SymInt).
      base_strides = (9, 3, 1).
      Slicing with [1:, :, 1:] produces offset 10 and shape (m - 1, 3, 2).
    """
    base_dyn = torch.randn(10, 3, 3)
    torch._dynamo.mark_dynamic(base_dyn, 0, min=3, max=100)

    view_node, node_decomp = self._capture_view_node(
        base_dyn, lambda x: x[1:, :, 1:]
    )

    base_static = torch.randn(10, 3, 3)
    view_static = base_static[1:, :, 1:]

    tensor_decomp = view_decomposition.decompose_into_view_sequence(view_static)

    self._print_decomposition(view_node, node_decomp)
    self._print_guards()
    self._print_decomposition(view_static, tensor_decomp)

    self.assertIsNotNone(node_decomp)
    self.assertIsNotNone(tensor_decomp)

    node_base_shape, node_view_ops = node_decomp
    tensor_base_shape, tensor_view_ops = tensor_decomp

    self._assert_base_shapes_match(node_base_shape, tensor_base_shape)
    self.assertEqual(tensor_base_shape, [10, 3, 3])

    # Verify dim 0 is a dynamic SymInt in the view node, base shape, and slice op
    self.assertIsInstance(view_node.meta["val"].shape[0], torch.SymInt)
    self.assertIsInstance(node_base_shape[0], torch.SymInt)
    self.assertEqual(node_base_shape[1:], [3, 3])

    # Slices on dim 0 and dim 2
    self.assertEqual(len(node_view_ops), 2)
    self.assertEqual(node_view_ops[0][0], "slice")
    self.assertEqual(node_view_ops[0][1][0], 0)  # dim_idx 0
    self.assertEqual(node_view_ops[0][1][1], 1)  # start 1
    self.assertIsInstance(
        node_view_ops[0][1][2], torch.SymInt
    )  # end is dynamic m

    self.assertEqual(node_view_ops[1][0], "slice")
    self.assertEqual(node_view_ops[1][1][0], 2)  # dim_idx 2
    self.assertEqual(node_view_ops[1][1][1], 1)  # start 1
    self.assertEqual(node_view_ops[1][1][2], 3)  # end 3

    # Verify static view ops match
    self.assertEqual(
        tensor_view_ops, [("slice", (0, 1, 10, 1)), ("slice", (2, 1, 3, 1))]
    )

  def test_decompose_combined_permute_and_slice(self):
    """Tests view decomposition with both permute and slice operations."""
    base_dyn = torch.randn(16, 128, 8, 64)
    torch._dynamo.mark_dynamic(base_dyn, 1, min=64, max=256)

    view_node, node_decomp = self._capture_view_node(
        base_dyn, lambda x: x.transpose(1, 2)[:, :, :50, :]
    )

    base_static = torch.randn(16, 128, 8, 64)
    view_static = base_static.transpose(1, 2)[:, :, :50, :]

    tensor_decomp = view_decomposition.decompose_into_view_sequence(view_static)

    self._print_decomposition(view_node, node_decomp)
    self._print_guards()
    self._print_decomposition(view_static, tensor_decomp)

    self.assertIsNotNone(node_decomp)
    self.assertIsNotNone(tensor_decomp)

    node_base_shape, _ = node_decomp
    tensor_base_shape, _ = tensor_decomp

    self._assert_base_shapes_match(node_base_shape, tensor_base_shape)
    self.assertEqual(tensor_base_shape, [16, 128, 8, 64])

  def test_decompose_multi_dimensional_slice(self):
    """Tests view decomposition with slicing along multiple dimensions."""
    base_dyn = torch.randn(20, 100, 50)
    torch._dynamo.mark_dynamic(base_dyn, 1, min=50, max=200)

    view_node, node_decomp = self._capture_view_node(
        base_dyn, lambda x: x[5:15, :40, 10:30]
    )

    base_static = torch.randn(20, 100, 50)
    view_static = base_static[5:15, :40, 10:30]

    tensor_decomp = view_decomposition.decompose_into_view_sequence(view_static)

    self._print_decomposition(view_node, node_decomp)
    self._print_guards()
    self._print_decomposition(view_static, tensor_decomp)

    self.assertIsNotNone(node_decomp)
    self.assertIsNotNone(tensor_decomp)

    node_base_shape, _ = node_decomp
    tensor_base_shape, tensor_view_ops = tensor_decomp

    self._assert_base_shapes_match(node_base_shape, tensor_base_shape)
    self.assertEqual(tensor_base_shape, [15, 100, 50])
    self.assertEqual(
        tensor_view_ops,
        [
            ("slice", (0, 5, 15, 1)),
            ("slice", (1, 0, 40, 1)),
            ("slice", (2, 10, 30, 1)),
        ],
    )

  def test_delinearize_storage_offset(self):
    """Tests delinearizing storage offsets into multidimensional coordinate offsets."""
    base_strides = [5000, 50, 1]

    # Zero offset
    self.assertEqual(
        view_decomposition._delinearize_storage_offset(0, base_strides),
        [0, 0, 0],
    )

    # Offset entirely on innermost dimension (stride = 1)
    self.assertEqual(
        view_decomposition._delinearize_storage_offset(10, base_strides),
        [0, 0, 10],
    )

    # Offset across multiple dimensions (5 * 5000 + 0 * 50 + 10 = 25010)
    self.assertEqual(
        view_decomposition._delinearize_storage_offset(25010, base_strides),
        [5, 0, 10],
    )

    # Offset across all dimensions (3 * 5000 + 4 * 50 + 7 = 15207)
    self.assertEqual(
        view_decomposition._delinearize_storage_offset(15207, base_strides),
        [3, 4, 7],
    )

    # 1D tensor offset
    self.assertEqual(
        view_decomposition._delinearize_storage_offset(15, [1]),
        [15],
    )

    # Docstring example: base_strides = [9, 3, 1], offset = 10 -> [1, 0, 1]
    self.assertEqual(
        view_decomposition._delinearize_storage_offset(10, [9, 3, 1]),
        [1, 0, 1],
    )

  def test_decompose_contiguous_tensor_returns_none(self):
    """Tests that contiguous tensor returns None for both node and tensor."""
    base_dyn = torch.randn(16, 20, 8, 64)
    torch._dynamo.mark_dynamic(base_dyn, 1, min=10, max=100)

    view_node, node_decomp = self._capture_view_node(base_dyn, lambda x: x)

    base_static = torch.randn(16, 20, 8, 64)

    tensor_decomp = view_decomposition.decompose_into_view_sequence(base_static)

    self._print_decomposition(view_node, node_decomp)
    self._print_guards()
    self._print_decomposition(base_static, tensor_decomp)

    self.assertIsNone(node_decomp)
    self.assertIsNone(tensor_decomp)

  def test_decompose_adds_symint_constraint(self):
    """Tests that view decomposition works with dynamic SymInt shapes."""
    base_dyn = torch.randn(128, 1024)
    torch._dynamo.mark_dynamic(base_dyn, 1)

    view_node, node_decomp = self._capture_view_node(
        base_dyn, lambda x: x.view(16, 8, -1, 8)[:, :, :127, :]
    )
    self._print_decomposition(view_node, node_decomp)
    self._print_guards()

    self.assertIsNotNone(node_decomp)
    base_shape, _ = node_decomp
    self.assertTrue(any(isinstance(dim, torch.SymInt) for dim in base_shape))
    self.assertGreater(len(self.guards_after), len(self.guards_before))

  def test_needs_view_decomposition(self):
    """Tests needs_view_decomposition and _is_contiguous_tensor."""
    # Contiguous tensor with storage_offset == 0
    contiguous_tensor = torch.randn(10, 20)
    self.assertEqual(contiguous_tensor.storage_offset(), 0)
    self.assertTrue(view_decomposition._is_contiguous_tensor(contiguous_tensor))

    # Sliced tensor with non-zero storage offset
    sliced_tensor = contiguous_tensor[5:, :]
    self.assertNotEqual(sliced_tensor.storage_offset(), 0)
    self.assertFalse(view_decomposition._is_contiguous_tensor(sliced_tensor))

    # Transposed non-contiguous tensor
    transposed_tensor = contiguous_tensor.transpose(0, 1)
    self.assertFalse(
        view_decomposition._is_contiguous_tensor(transposed_tensor)
    )

    # Empty / None checks
    with self.assertRaises(AssertionError):  # ASSERT_RAISES_OK=Input check.
      view_decomposition._is_contiguous_tensor(None)
    self.assertTrue(view_decomposition._is_contiguous_tensor(torch.randn(0)))

    # FX placeholder nodes
    graph = torch.fx.Graph()
    contig_node = graph.placeholder("x")
    contig_node.meta["val"] = contiguous_tensor
    self.assertFalse(view_decomposition.needs_view_decomposition(contig_node))

    offset_node = graph.placeholder("y")
    offset_node.meta["val"] = sliced_tensor
    self.assertTrue(view_decomposition.needs_view_decomposition(offset_node))

    call_node = graph.call_function(
        torch.ops.aten.add.Tensor, args=(contig_node, contig_node)
    )
    call_node.meta["val"] = sliced_tensor
    self.assertTrue(view_decomposition.needs_view_decomposition(call_node))

    scalar_node = graph.placeholder("s")
    scalar_node.meta["val"] = 42
    self.assertFalse(view_decomposition.needs_view_decomposition(scalar_node))

    none_node = graph.placeholder("none_val")
    self.assertFalse(view_decomposition.needs_view_decomposition(none_node))

    # Direct runtime torch.Tensor tests
    self.assertTrue(view_decomposition.needs_view_decomposition(sliced_tensor))
    self.assertFalse(
        view_decomposition.needs_view_decomposition(contiguous_tensor)
    )
    self.assertFalse(view_decomposition.needs_view_decomposition(42))
    self.assertFalse(view_decomposition.needs_view_decomposition(None))

  def test_validate_dimension_slice(self):
    """Tests _validate_dimension_slice for boundary checks and divisibility validation."""
    # Valid slice within bounds
    self.assertTrue(
        view_decomposition._validate_dimension_slice(
            dim_idx=0,
            size=10,
            stride=1,
            prev_stride=10,
            dim_offset=0,
            base_size=10,
            is_reshaped_dim=False,
        )
    )
    self.assertTrue(
        view_decomposition._validate_dimension_slice(
            dim_idx=1,
            size=5,
            stride=1,
            prev_stride=20,
            dim_offset=10,
            base_size=20,
            is_reshaped_dim=False,
        )
    )

    # Invalid slice: required_end (dim_offset + size) exceeds base_size
    self.assertFalse(
        view_decomposition._validate_dimension_slice(
            dim_idx=1,
            size=20,
            stride=1,
            prev_stride=25,
            dim_offset=10,
            base_size=25,
            is_reshaped_dim=False,
        )
    )
    self.assertFalse(
        view_decomposition._validate_dimension_slice(
            dim_idx=0,
            size=30,
            stride=1,
            prev_stride=25,
            dim_offset=0,
            base_size=25,
            is_reshaped_dim=False,
        )
    )
    # Invalid slice: negative dim_offset
    self.assertFalse(
        view_decomposition._validate_dimension_slice(
            dim_idx=1,
            size=5,
            stride=1,
            prev_stride=20,
            dim_offset=-2,
            base_size=20,
            is_reshaped_dim=False,
        )
    )

    # Reshaped dimension with valid divisibility (512 % 64 == 0)
    self.assertTrue(
        view_decomposition._validate_dimension_slice(
            dim_idx=1,
            size=8,
            stride=64,
            prev_stride=512,
            dim_offset=0,
            base_size=8,
            is_reshaped_dim=True,
        )
    )

    # Reshaped dimension with invalid divisibility (512 % 60 != 0)
    self.assertFalse(
        view_decomposition._validate_dimension_slice(
            dim_idx=1,
            size=8,
            stride=60,
            prev_stride=512,
            dim_offset=0,
            base_size=8,
            is_reshaped_dim=True,
        )
    )

  # TODO(b/582377587): Remove when enabling test_decompose_broadcast_views.
  def test_decompose_unsupported_stride_zero(self):
    """Tests that decompose_into_view_sequence raises NotImplementedError for stride == 0."""
    t = torch.randn(1, 10).expand(4, 10)
    with self.assertRaises(NotImplementedError):  # ASSERT_RAISES_OK=Unit test.
      view_decomposition.decompose_into_view_sequence(t)

  # TODO(b/582377587): Remove when enabling
  # test_decompose_strided_slices_static_replay.
  def test_decompose_unsupported_non_unit_step_slice(self):
    """Tests that decompose_into_view_sequence raises NotImplementedError for non-unit step slice."""
    t = torch.randn(20, 20)[:, ::2]
    with self.assertRaises(NotImplementedError):  # ASSERT_RAISES_OK=Unit test.
      view_decomposition.decompose_into_view_sequence(t)

  @parameterized.named_parameters(
      # Innermost 2-element rows fix base_stride[1] = 2, so outer stride 7
      # (7 % 2 != 0) cannot align onto any contiguous 3-D base without
      # flattening.
      (
          "non_multiple_outer_stride",
          lambda: torch.arange(20.0).as_strided((2, 2, 2), (7, 2, 1)),
      ),
      (
          "overlapping_sliding_window",
          lambda: torch.arange(20.0).as_strided((2, 2), (1, 1)),
      ),
  )
  def test_decompose_unsupported_strided_layouts(
      self, make_view: Callable[[], torch.Tensor]
  ):
    """Tests that permanently unsupported strided layouts raise."""
    view = make_view()
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Unit test.
        NotImplementedError, "Unsupported view decomposition"
    ):
      view_decomposition.decompose_into_view_sequence(view)
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Unit test.
        NotImplementedError, "Unsupported view decomposition"
    ):
      view_decomposition.get_base_tensor(view)

  @parameterized.named_parameters(
      # Outer stride 3 is divisible by base_stride[1] = 1:
      # base[:6].view(2, 3)[:, ::2].
      (
          "as_strided_outer_stride_divisible",
          lambda: torch.arange(20.0).as_strided((2, 2), (3, 2)),
          [2, 3],
          [("slice", (1, 0, 3, 2))],
      ),
      (
          "2d_col_step2",
          lambda: torch.randn(4, 11)[:, ::2],
          [4, 11],
          [("slice", (1, 0, 11, 2))],
      ),
      (
          "2d_col_offset1_step2",
          lambda: torch.randn(4, 11)[:, 1::2],
          [4, 11],
          [("slice", (1, 1, 10, 2))],
      ),
      (
          "2d_col_offset1_step3",
          lambda: torch.randn(4, 11)[:, 1::3],
          [4, 11],
          [("slice", (1, 1, 11, 3))],
      ),
      (
          "1d_step2",
          lambda: torch.randn(10)[::2],
          [9],
          [("slice", (0, 0, 9, 2))],
      ),
      (
          "1d_offset1_step2",
          lambda: torch.randn(10)[1::2],
          [10],
          [("slice", (0, 1, 10, 2))],
      ),
      (
          "3d_transposed_step2",
          lambda: torch.randn(2, 8, 10).transpose(1, 2)[:, ::2, :],
          [2, 8, 10],
          [("slice", (2, 0, 9, 2)), ("permute", ([0, 2, 1],))],
      ),
      (
          "3d_odd_dim1_step2",
          lambda: torch.randn(2, 11, 4)[:, ::2, :],
          [2, 11, 4],
          [("slice", (1, 0, 11, 2))],
      ),
  )
  @absltest.skip("TODO(b/582377587): Enable with general view decomposition.")
  def test_decompose_strided_slices_static_replay(
      self,
      make_view: Callable[[], torch.Tensor],
      expected_base_shape: Sequence[int],
      expected_view_ops: Sequence[tuple[str, tuple[Any, ...]]],
  ):
    """Tests static view decomposition and replay for non-unit slice steps."""
    self._assert_view_replay(
        make_view(),
        expected_base_shape=expected_base_shape,
        expected_view_ops=expected_view_ops,
    )

  @absltest.skip("TODO(b/582377587): Enable with general view decomposition.")
  def test_decompose_stray_unit_dim_stride_fallback(self):
    """Tests fallback to unit-free tail when size-1 stride fails bounds."""
    # After transpose(1, 2), shape is (1, 8, 4) with strides (3, 1, 8): size-1
    # dim 0 has bogus stride 3 (< size 8 of dim 1), so _build_body fails stride
    # validation on the stride-sorted layout and falls back to
    # _build_unit_free_tail.
    base = torch.arange(32.0)
    view = base.as_strided((1, 4, 8), (3, 8, 1)).transpose(1, 2)
    self._assert_view_replay(
        view,
        expected_base_shape=[4, 8, 1],
        expected_view_ops=[("permute", ([2, 1, 0],))],
    )

  @parameterized.named_parameters(
      ("even_dim1_step2", (4, 10), 1, lambda x: x[:, ::2], 1, 2),
      ("odd_dim1_step2", (4, 11), 1, lambda x: x[:, ::2], 1, 2),
      ("even_dim1_offset1_step2", (4, 10), 1, lambda x: x[:, 1::2], 1, 2),
      ("odd_dim1_offset1_step2", (4, 11), 1, lambda x: x[:, 1::2], 1, 2),
      (
          "even_transpose_step2",
          (2, 4, 10),
          2,
          lambda x: x.transpose(1, 2)[:, :, ::2],
          2,
          1,
      ),
      (
          "odd_transpose_step2",
          (2, 4, 11),
          2,
          lambda x: x.transpose(1, 2)[:, :, ::2],
          2,
          1,
      ),
      (
          "even_transpose_inner_step2",
          (2, 4, 10),
          2,
          lambda x: x.transpose(1, 2)[:, ::2, :],
          2,
          2,
      ),
      (
          "odd_transpose_inner_step2",
          (2, 4, 11),
          2,
          lambda x: x.transpose(1, 2)[:, ::2, :],
          2,
          2,
      ),
      ("even_mid_dim1_step2", (2, 10, 4), 1, lambda x: x[:, ::2, :], 1, 2),
      ("odd_mid_dim1_step2", (2, 11, 4), 1, lambda x: x[:, ::2, :], 1, 2),
      ("mod0_dim1_step3", (4, 12), 1, lambda x: x[:, ::3], 1, 3),
      ("mod1_dim1_step3", (4, 10), 1, lambda x: x[:, 1::3], 1, 3),
      ("mod2_mid_dim1_step3", (2, 11, 4), 1, lambda x: x[:, 2::3, :], 1, 3),
  )
  @absltest.skip("TODO(b/582377587): Enable with general view decomposition.")
  def test_decompose_dynamic_strided_views_no_parity_guards(
      self,
      base_shape: Sequence[int],
      dyn_dim: int,
      view_fn: Callable[[torch.Tensor], torch.Tensor],
      slice_dim: int,
      expected_step: int,
  ):
    """Tests decomposing dynamic strided views adds no parity/divisibility guards."""
    base_static = torch.randn(base_shape)
    view_static = view_fn(base_static)
    tensor_decomp = view_decomposition.decompose_into_view_sequence(view_static)
    self.assertIsNotNone(tensor_decomp)
    static_base_shape, _ = tensor_decomp

    base_dyn = torch.randn(base_shape)
    torch._dynamo.mark_dynamic(
        base_dyn, dyn_dim, min=max(4, 2 * expected_step), max=100
    )
    view_node, node_decomp = self._capture_view_node(base_dyn, view_fn)
    self._print_decomposition(view_node, node_decomp)
    self._print_guards()

    self.assertIsNotNone(node_decomp)
    node_base_shape, node_view_ops = node_decomp
    # On static even shapes (e.g. [2, 10, 4][:, ::2, :]), concrete strides
    # [40, 8, 1] are divisible by 8 and may coalesce to [2, 5, 8], whereas
    # the dynamic trace keeps [2, s0, 4] with step=2 to avoid a parity
    # guard; both represent the same base storage layout.
    expected_base = list(base_shape) if expected_step > 1 else static_base_shape
    self._assert_base_shapes_match(node_base_shape, expected_base)
    self.assertIsInstance(node_base_shape[slice_dim], torch.SymInt)
    slice_ops = [args for op, args in node_view_ops if op == "slice"]
    self.assertLen(slice_ops, 1)
    self.assertEqual(slice_ops[0][0], slice_dim)
    self.assertEqual(slice_ops[0][3], expected_step)
    self.assertEqual(self.guards_after, self.guards_before)

  def _capture_placeholder_decompositions(
      self, views: Sequence[torch.Tensor]
  ) -> Sequence[
      tuple[
          Sequence[int | torch.SymInt],
          Sequence[tuple[str, tuple[Any, ...]]],
      ]
  ]:
    """Compiles `view + 1` on `views` and records placeholder decompositions."""
    torch._dynamo.reset()
    decomps = []

    def fw_compiler(graph_module, example_inputs):
      del example_inputs
      for node in graph_module.graph.nodes:
        if node.op == "placeholder" and isinstance(
            node.meta.get("val"), torch.Tensor
        ):
          decomp = view_decomposition.decompose_into_view_sequence(node)
          self.assertIsNotNone(decomp)
          decomps.append(decomp)
          break
      return graph_module

    compiled_add = torch.compile(
        lambda view: view + 1,
        backend=aot_autograd(fw_compiler=fw_compiler),
        dynamic=None,
    )
    for view in views:
      utils.assert_close(compiled_add(view), view + 1)
    return decomps

  @parameterized.named_parameters(
      (
          "unit_slices",
          lambda base: base[:, 1:3, 2:6],
          ((2, 20, 8), (2, 30, 8), (2, 40, 8)),
          [1, 1],
      ),
      (
          "strided_outer_unit_inner",
          lambda base: base[:, ::2, 2:6],
          ((2, 10, 8), (2, 11, 8), (2, 12, 8)),
          [2, 1],
      ),
  )
  @absltest.skip("TODO(b/582377587): Enable with general view decomposition.")
  def test_decompose_automatic_dynamic_opaque_outer_stride_slices(
      self,
      view_fn: Callable[[torch.Tensor], torch.Tensor],
      sizes: Sequence[Sequence[int]],
      expected_steps: Sequence[int],
  ):
    """Tests opaque Dynamo outer strides with unit/strided inner slices."""
    decomps = self._capture_placeholder_decompositions(
        [view_fn(torch.randn(shape)) for shape in sizes]
    )
    # Call 0 compiles static, call 1 compiles dynamic; call 2 must reuse it.
    self.assertLen(decomps, 2)
    dyn_base_shape, dyn_view_ops = decomps[1]
    self.assertEqual(dyn_base_shape[0], 2)
    self.assertIsInstance(dyn_base_shape[1], torch.SymInt)
    self.assertSequenceEqual(dyn_base_shape[2:], [8])
    self.assertSequenceEqual(
        [args[3] for op, args in dyn_view_ops if op == "slice"],
        expected_steps,
    )

  def test_get_base_tensor_sliced(self):
    """Tests get_base_tensor on sliced view tensor."""
    orig = torch.randn(16, 32, 64)
    view = orig[2:10, 5:25, :]
    base = view_decomposition.get_base_tensor(view)
    self.assertTrue(base.is_contiguous())
    self.assertEqual(list(base.shape), [10, 32, 64])
    utils.assert_close(base[2:10, 5:25, :], view)

  def test_get_base_tensor_transposed(self):
    """Tests get_base_tensor on transposed view tensor."""
    orig = torch.randn(16, 32)
    view = orig.t()
    base = view_decomposition.get_base_tensor(view)
    self.assertTrue(base.is_contiguous())
    self.assertEqual(list(base.shape), [16, 32])
    utils.assert_close(base.t(), view)

  def test_get_base_tensor_contiguous(self):
    """Tests get_base_tensor returns input directly when already contiguous."""
    orig = torch.randn(16, 32)
    base = view_decomposition.get_base_tensor(orig)
    self.assertIs(base, orig)

  def _assert_view_replay(
      self,
      view: torch.Tensor,
      expected_base_shape: Sequence[int],
      expected_view_ops: Sequence[tuple[str, tuple[Any, ...]]],
  ) -> None:
    """Checks decomposition and that replaying it on the runtime base matches."""
    base_shape, view_ops = view_decomposition.decompose_into_view_sequence(view)
    self.assertSequenceEqual(base_shape, expected_base_shape)
    self.assertSequenceEqual(view_ops, expected_view_ops)

    base = view_decomposition.get_base_tensor(view)
    self.assertSequenceEqual(base.shape, expected_base_shape)
    self.assertTrue(base.is_contiguous())
    self.assertLessEqual(base.numel(), _storage_numel(view))
    replayed = base
    for op_type, op_args in view_ops:
      match op_type:
        case "slice":
          dim_idx, start, end, step = op_args
          replayed = torch.ops.aten.slice.Tensor(
              replayed, dim_idx, start, end, step
          )
        case "select":
          dim_idx, index = op_args
          replayed = torch.ops.aten.select.int(replayed, dim_idx, index)
        case "view":
          replayed = replayed.view(*op_args[0])
        case "expand":
          replayed = replayed.expand(*op_args[0])
        case "permute":
          replayed = replayed.permute(*op_args[0])
        case _:
          self.fail(f"Unexpected view op: {op_type}")
    self.assertEqual(replayed.shape, view.shape)
    self.assertEqual(replayed.data_ptr(), view.data_ptr())
    # Strides of size-1 dims are layout-irrelevant and may differ.
    for size, replayed_st, view_st in zip(
        view.shape, replayed.stride(), view.stride()
    ):
      if size != 1:
        self.assertEqual(replayed_st, view_st)
    utils.assert_close(replayed, view)

  def test_unit_dim_arbitrary_stride_is_contiguous(self):
    """Tests that strides of size-1 dims are ignored (c10 contiguity)."""
    # torch.zeros_like() copies the stride of a size-1 batch dim verbatim, e.g.
    # HF linear-attention recurrent states: storage holds 8 * 4 * 64 elements.
    shape, stride = (1, 8, 4, 64), (4096, 256, 64, 1)
    state = torch.zeros_like(torch.empty_strided(shape, stride))
    self.assertEqual(state.stride(), stride)
    self.assertTrue(state.is_contiguous())

    self.assertTrue(view_decomposition._is_contiguous_tensor(state))
    self.assertFalse(view_decomposition.needs_view_decomposition(state))
    self.assertIsNone(view_decomposition.decompose_into_view_sequence(state))
    self.assertIs(view_decomposition.get_base_tensor(state), state)

    # Stride-0 size-1 dims (expand to size 1) are not broadcasts either.
    self.assertTrue(
        view_decomposition._is_contiguous_tensor(torch.randn(8).expand(1, 8))
    )
    # Empty tensors are contiguous regardless of strides.
    self.assertTrue(
        view_decomposition._is_contiguous_tensor(
            torch.empty_strided((0, 4), (1, 0))
        )
    )

  def test_unit_dim_arbitrary_stride_transposed(self):
    """Tests a transposed view of a state whose size-1 dim has a bogus stride."""
    shape, stride = (1, 8, 4, 64), (4096, 256, 64, 1)
    state = torch.empty_strided(shape, stride).copy_(torch.randn(shape))
    view = state.transpose(1, 2)  # [1, 4, 8, 64], strides [4096, 64, 256, 1]

    # Sorting by stride would imply a [1, 16, 4, 64] base, twice the storage, so
    # the size-1 dim is ordered innermost; base covers exactly the 2048 elements.
    self._assert_view_replay(
        view,
        expected_base_shape=[8, 4, 64, 1],
        expected_view_ops=[("permute", ([3, 1, 0, 2],))],
    )

  def test_unit_dim_sliced_views(self):
    """Tests genuine views whose size-1 dims come from slicing or select."""
    orig = torch.randn(4, 8)

    # Column slice: size-1 inner dim.
    self._assert_view_replay(
        orig[:, 3:4],
        expected_base_shape=[4, 8],
        expected_view_ops=[("slice", (1, 3, 4, 1))],
    )
    # Row slice: size-1 outer dim keeps its slot.
    self._assert_view_replay(
        orig[2:3, 1:5],
        expected_base_shape=[3, 8],
        expected_view_ops=[("slice", (0, 2, 3, 1)), ("slice", (1, 1, 5, 1))],
    )

  @absltest.skip("TODO(b/582377587): Enable with general view decomposition.")
  def test_unit_dim_from_unsqueeze_after_transpose(self):
    """Tests a transposed view unsqueezed at dim 0, as in vision attention."""
    query = torch.randn(256, 16 * 80).view(256, 16, 80)
    view = query.transpose(0, 1).unsqueeze(0)  # [1, 16, 256, 80]
    self.assertEqual(view.stride(), (1280, 80, 1280, 1))

    self._assert_view_replay(
        view,
        expected_base_shape=[256, 16, 80, 1],
        expected_view_ops=[("permute", ([3, 1, 0, 2],))],
    )

  @absltest.skip("TODO(b/582377587): Enable with general view decomposition.")
  def test_decompose_dynamic_unit_dim_from_unsqueeze_after_transpose(self):
    """Tests the dynamic variant of an unsqueezed transposed view."""
    base_dyn = torch.randn(256, 16, 80)
    torch._dynamo.mark_dynamic(base_dyn, 0, min=10, max=1024)

    view_node, node_decomp = self._capture_view_node(
        base_dyn, lambda x: x.transpose(0, 1).unsqueeze(0)
    )
    self._print_decomposition(view_node, node_decomp)
    self._print_guards()

    self.assertIsNotNone(node_decomp)
    node_base_shape, node_view_ops = node_decomp
    self.assertIsInstance(node_base_shape[0], torch.SymInt)
    self._assert_base_shapes_match(node_base_shape, [256, 16, 80, 1])
    self.assertEqual(node_view_ops, [("permute", ([3, 1, 0, 2],))])
    self.assertEqual(self.guards_after, self.guards_before)

  def test_decompose_dynamic_unit_dim_transpose(self):
    """Tests a dynamic transposed view with a size-1 dim adds no guards."""
    base_dyn = torch.randn(1, 20, 8, 64)
    torch._dynamo.mark_dynamic(base_dyn, 1, min=10, max=100)

    view_node, node_decomp = self._capture_view_node(
        base_dyn, lambda x: x.transpose(1, 2)
    )
    self._print_decomposition(view_node, node_decomp)
    self._print_guards()

    self.assertIsNotNone(node_decomp)
    node_base_shape, node_view_ops = node_decomp
    # The stride-sorted base fits the storage, so the size-1 dim keeps its slot.
    self.assertIsInstance(node_base_shape[1], torch.SymInt)
    self._assert_base_shapes_match(node_base_shape, [1, 20, 8, 64])
    self.assertEqual(node_view_ops, [("permute", ([0, 2, 1, 3],))])
    self.assertEqual(self.guards_after, self.guards_before)

  def test_decompose_dynamic_unit_dim_slices_keep_layout(self):
    """Tests size-1 slices of dynamic tensors keep the base dims, one slice."""
    # (base shape, dynamic dim, view fn, slice op on the static base).
    cases = [
        ((1, 20, 64), 1, lambda x: x[:, -1:, :], (1, 19, 20, 1)),
        ((2, 20, 64), 1, lambda x: x[:, -1:, :], (1, 19, 20, 1)),
        ((1, 20, 64), 1, lambda x: x[:, 3:4, :], (1, 3, 4, 1)),
        ((1, 20), 1, lambda x: x[:, -1:], (1, 19, 20, 1)),
        ((2, 4, 20, 8), 2, lambda x: x[:, :, -1:, :], (2, 19, 20, 1)),
        ((1, 4, 20, 8), 2, lambda x: x[:, :, :1, :], (2, 0, 1, 1)),
    ]
    for base_shape, dyn_dim, view_fn, slice_op in cases:
      with self.subTest(base_shape=base_shape, slice_op=slice_op):
        self._assert_view_replay(
            view_fn(torch.randn(base_shape)),
            expected_base_shape=list(base_shape),
            expected_view_ops=[("slice", slice_op)],
        )

        base_dyn = torch.randn(base_shape)
        torch._dynamo.mark_dynamic(base_dyn, dyn_dim, min=10, max=100)
        view_node, node_decomp = self._capture_view_node(base_dyn, view_fn)
        self._print_decomposition(view_node, node_decomp)
        self._print_guards()

        self.assertIsNotNone(node_decomp)
        node_base_shape, node_view_ops = node_decomp
        self._assert_base_shapes_match(node_base_shape, list(base_shape))
        self.assertIsInstance(node_base_shape[dyn_dim], torch.SymInt)
        self.assertLen(node_view_ops, 1)
        self.assertEqual(node_view_ops[0][0], "slice")
        self.assertEqual(node_view_ops[0][1][0], slice_op[0])
        self.assertEqual(self.guards_after, self.guards_before)

  # TODO(b/582377587): Remove when enabling
  # test_zero_dim_view_with_storage_offset_decomposes.
  def test_zero_dim_view_with_storage_offset_is_not_decomposed(self):
    """Tests that 0-d views with a storage offset are passed through as is."""
    cases = [
        torch.tensor([0, 1]).select(0, 1),
        torch.arange(6.0).view(2, 3)[1, 2],
    ]
    for view in cases:
      with self.subTest(view=view):
        self.assertEqual(view.shape, ())
        self.assertNotEqual(view.storage_offset(), 0)
        self.assertIsNone(view_decomposition.decompose_into_view_sequence(view))
        self.assertIs(view_decomposition.get_base_tensor(view), view)

  @parameterized.named_parameters(
      (
          "1d_select",
          lambda: torch.tensor([0.0, 1.0]).select(0, 1),
          [2],
          [("select", (0, 1))],
      ),
      (
          "2d_scalar_index",
          lambda: torch.arange(6.0).view(2, 3)[1, 2],
          [6],
          [("select", (0, 5))],
      ),
  )
  @absltest.skip("TODO(b/582377587): Enable with general view decomposition.")
  def test_zero_dim_view_with_storage_offset_decomposes(
      self,
      make_view: Callable[[], torch.Tensor],
      expected_base_shape: Sequence[int],
      expected_ops: Sequence[tuple[str, tuple[Any, ...]]],
  ):
    """Tests that 0-d views with a storage offset decompose into select."""
    view = make_view()
    self.assertEqual(view.shape, ())
    self.assertNotEqual(view.storage_offset(), 0)
    self._assert_view_replay(
        view,
        expected_base_shape=expected_base_shape,
        expected_view_ops=expected_ops,
    )

  @parameterized.named_parameters(
      (
          "2d_expand",
          lambda: torch.randn(1, 8).expand(4, 8),
          [8, 1],
          [("permute", ([1, 0],)), ("expand", ([4, 8],))],
      ),
      (
          "3d_mid_expand",
          lambda: torch.randn(2, 1, 8).expand(2, 4, 8),
          [2, 8, 1],
          [("permute", ([0, 2, 1],)), ("expand", ([2, 4, 8],))],
      ),
      (
          "1d_to_3d_expand",
          lambda: torch.randn(8).expand(2, 4, 8),
          [8, 1, 1],
          [("permute", ([1, 2, 0],)), ("expand", ([2, 4, 8],))],
      ),
      (
          "0d_offset_expand",
          lambda: torch.arange(10.0)[5].expand(3, 4),
          [6, 1],
          [("slice", (0, 5, 6, 1)), ("expand", ([3, 4],))],
      ),
      (
          "sliced_unit_expand",
          lambda: torch.randn(10, 8)[2:5, 1:2].expand(3, 6),
          [5, 8],
          [
              ("slice", (0, 2, 5, 1)),
              ("slice", (1, 1, 2, 1)),
              ("expand", ([3, 6],)),
          ],
      ),
  )
  @absltest.skip("TODO(b/582377587): Enable with general view decomposition.")
  def test_decompose_broadcast_views(
      self,
      make_view: Callable[[], torch.Tensor],
      expected_base_shape: Sequence[int],
      expected_view_ops: Sequence[tuple[str, tuple[Any, ...]]],
  ):
    """Tests broadcast views (stride == 0, size > 1) via expand."""
    self._assert_view_replay(
        make_view(),
        expected_base_shape=expected_base_shape,
        expected_view_ops=expected_view_ops,
    )

  @absltest.skip("TODO(b/582377587): Enable with general view decomposition.")
  def test_decompose_dynamic_broadcast_view_no_guards(self):
    """Tests dynamic broadcast view (`expand`) decomposition adds no guards."""
    base_dyn = torch.randn(10, 1, 8)
    torch._dynamo.mark_dynamic(base_dyn, 0, min=4, max=32)
    view_node, node_decomp = self._capture_view_node(
        base_dyn, lambda x: x.expand(x.shape[0], 4, 8)
    )
    self._print_decomposition(view_node, node_decomp)
    self._print_guards()
    self.assertIsNotNone(node_decomp)
    dyn_base_shape, dyn_view_ops = node_decomp
    self.assertIsInstance(dyn_base_shape[0], torch.SymInt)
    self.assertSequenceEqual(dyn_base_shape[1:], [8, 1])
    self.assertEqual(dyn_view_ops[0], ("permute", ([0, 2, 1],)))
    self.assertEqual([op for op, _ in dyn_view_ops], ["permute", "expand"])
    self.assertEqual(self.guards_after, self.guards_before)

  @parameterized.named_parameters(
      (
          "2d_view",
          lambda flat: flat[4103 : 4103 + 16 * 64].view(16, 64),
          [4103 + 16 * 64],
          [
              ("slice", (0, 4103, 4103 + 16 * 64, 1)),
              ("view", ([16, 64],)),
          ],
      ),
      (
          "2d_transposed",
          lambda flat: flat[4103 : 4103 + 16 * 64].view(16, 64).t(),
          [4103 + 16 * 64],
          [
              ("slice", (0, 4103, 4103 + 16 * 64, 1)),
              ("view", ([16, 64],)),
              ("permute", ([1, 0],)),
          ],
      ),
      (
          "3d_expanded",
          lambda flat: (
              flat[4103 : 4103 + 16 * 64].view(1, 16, 64).expand(3, 16, 64)
          ),
          [4103 + 16 * 64],
          [
              ("slice", (0, 4103, 4103 + 16 * 64, 1)),
              ("view", ([16, 64, 1],)),
              ("permute", ([2, 0, 1],)),
              ("expand", ([3, 16, 64],)),
          ],
      ),
  )
  @absltest.skip("TODO(b/582377587): Enable with general view decomposition.")
  def test_decompose_unaligned_flat_buffer_views(
      self,
      view_fn: Callable[[torch.Tensor], torch.Tensor],
      expected_base_shape: Sequence[int],
      expected_view_ops: Sequence[tuple[str, tuple[Any, ...]]],
  ):
    """Tests unaligned 1D buffer slices reshaped into multi-dim views."""
    flat = torch.arange(20000.0)
    self._assert_view_replay(
        view_fn(flat),
        expected_base_shape=expected_base_shape,
        expected_view_ops=expected_view_ops,
    )

  @parameterized.named_parameters(
      ("offset_4103_varying_rows", 4103, ((8, 64), (12, 64), (16, 64))),
      ("offset_5_varying_cols", 5, ((16, 4), (16, 8), (16, 12))),
  )
  @absltest.skip("TODO(b/582377587): Enable with general view decomposition.")
  def test_decompose_dynamic_unaligned_flat_buffer_views(
      self,
      offset: int,
      shape_seq: Sequence[tuple[int, int]],
  ):
    """Tests dynamic unaligned 1D buffer slices decompose to 1D slice+view."""
    flat = torch.arange(20000.0)
    decomps = self._capture_placeholder_decompositions([
        flat[offset : offset + rows * cols].view(rows, cols)
        for rows, cols in shape_seq
    ])
    self.assertLen(decomps, 2)
    dyn_base_shape, dyn_view_ops = decomps[1]
    self.assertLen(dyn_base_shape, 1)
    self.assertIsInstance(dyn_base_shape[0], torch.SymInt)
    self.assertEqual([op for op, _ in dyn_view_ops], ["slice", "view"])

  @parameterized.named_parameters(
      (
          "full_seq",
          lambda rope: rope[..., 1],
          [20, 64],
          [("slice", (1, 1, 64, 2))],
      ),
      (
          "sliced_seq",
          lambda rope: rope[2:, ..., 1],
          [20, 64],
          [("slice", (0, 2, 20, 1)), ("slice", (1, 1, 64, 2))],
      ),
  )
  @absltest.skip("TODO(b/582377587): Enable with general view decomposition.")
  def test_decompose_rope_cache_select_inner_stride(
      self,
      view_fn: Callable[[torch.Tensor], torch.Tensor],
      expected_base_shape: Sequence[int],
      expected_view_ops: Sequence[tuple[str, tuple[Any, ...]]],
  ):
    """Tests select views with innermost stride != 1 and non-zero offset."""
    rope_cache = torch.randn(20, 32, 2)
    self._assert_view_replay(
        view_fn(rope_cache),
        expected_base_shape=expected_base_shape,
        expected_view_ops=expected_view_ops,
    )

  @absltest.skip("TODO(b/582377587): Enable with general view decomposition.")
  def test_decompose_dynamic_rope_cache_select_inner_stride(self):
    """Tests dynamic select views with innermost stride != 1 add no guards."""
    rope_dyn = torch.randn(20, 32, 2)
    torch._dynamo.mark_dynamic(rope_dyn, 0, min=4, max=64)
    view_node, node_decomp = self._capture_view_node(
        rope_dyn, lambda rope: rope[..., 1]
    )
    self._print_decomposition(view_node, node_decomp)
    self._print_guards()
    self.assertIsNotNone(node_decomp)
    dyn_base_shape, dyn_view_ops = node_decomp
    self.assertIsInstance(dyn_base_shape[0], torch.SymInt)
    self._assert_base_shapes_match(dyn_base_shape, [20, 64])
    self.assertEqual(dyn_view_ops, [("slice", (1, 1, 64, 2))])
    self.assertEqual(self.guards_after, self.guards_before)

  def test_delinearize_storage_offset_zero_dims(self):
    """Tests that a non-zero offset over zero dims raises, and 0 returns []."""
    with self.assertRaises(  # ASSERT_RAISES_OK=internal signal.
        NotImplementedError
    ):
      view_decomposition._delinearize_storage_offset(1, [])
    self.assertEqual(view_decomposition._delinearize_storage_offset(0, []), [])

  def test_zero_dim_tensor_without_offset_is_contiguous(self):
    """Tests that a 0-d tensor at offset 0 goes through the contiguous path."""
    scalar = torch.arange(3.0)[0]
    self.assertIsNone(view_decomposition.decompose_into_view_sequence(scalar))
    self.assertIs(view_decomposition.get_base_tensor(scalar), scalar)

  def test_decompose_base_exceeding_storage_raises(self):
    """Tests that views whose inferred base exceeds their storage raise."""
    cases = [
        # [::2, None] on a 9-element buffer infers a [5, 2] base.
        torch.arange(9.0)[::2, None],
        # The reporter's original counterexample: diagonal of a reshaped
        # tensor, whose stride-sorted and unit-free bases both exceed
        # the 4-element storage.
        torch.arange(4).reshape(2, 2, 1).diagonal(0, 0, 1),
    ]
    for view in cases:
      with self.subTest(view=view):
        with self.assertRaises(  # ASSERT_RAISES_OK=internal signal.
            NotImplementedError
        ):
          view_decomposition.decompose_into_view_sequence(view)
        with self.assertRaises(  # ASSERT_RAISES_OK=internal signal.
            NotImplementedError
        ):
          view_decomposition.get_base_tensor(view)

  def test_decompose_strided_slice_trailing_unit_dim_fits_storage(self):
    """Tests that the same view decomposes when the base fits the storage."""
    # Same shape and strides as the 9-element case, one more element of
    # storage: the [5, 2] base fits and the decomposition still works.
    self._assert_view_replay(
        torch.arange(10.0)[::2, None],
        expected_base_shape=[5, 2],
        expected_view_ops=[("slice", (1, 0, 1, 1))],
    )


def _storage_numel(tensor: torch.Tensor) -> int:
  return tensor.untyped_storage().nbytes() // tensor.element_size()


if __name__ == "__main__":
  absltest.main()
