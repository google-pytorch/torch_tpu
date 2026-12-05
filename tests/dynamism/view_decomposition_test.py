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
from torch._dynamo.backends.common import aot_autograd
from torch_tpu._internal.compile.dynamic import view_decomposition
from torch_tpu._internal.utils import test_utils as utils
from tests import seed_test_utils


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

  def test_decompose_unsupported_non_multiple_stride(self):
    """Tests that non-multiple outer strides raise NotImplementedError."""
    # Innermost 2-element rows fix base_stride[1] = 2, so outer stride 7
    # (7 % 2 != 0) cannot align onto any contiguous 3-D base without flattening.
    t = torch.arange(20.0).as_strided((2, 2, 2), (7, 2, 1))
    with self.assertRaises(NotImplementedError):  # ASSERT_RAISES_OK=Unit test.
      view_decomposition.decompose_into_view_sequence(t)
    with self.assertRaises(NotImplementedError):  # ASSERT_RAISES_OK=Unit test.
      view_decomposition.get_base_tensor(t)

  def test_decompose_unsupported_overlapping_view(self):
    """Tests that overlapping sliding-window views raise NotImplementedError."""
    t = torch.arange(20.0).as_strided((2, 2), (1, 1))
    with self.assertRaises(NotImplementedError):  # ASSERT_RAISES_OK=Unit test.
      view_decomposition.decompose_into_view_sequence(t)
    with self.assertRaises(NotImplementedError):  # ASSERT_RAISES_OK=Unit test.
      view_decomposition.get_base_tensor(t)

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
  def test_decompose_strided_slices_static_replay(
      self,
      make_view: Callable[[], torch.Tensor],
      expected_base_shape: list[int],
      expected_view_ops: list[tuple[str, tuple[Any, ...]]],
  ):
    """Tests static view decomposition and replay for non-unit slice steps."""
    self._assert_view_replay(
        make_view(),
        expected_base_shape=expected_base_shape,
        expected_view_ops=expected_view_ops,
    )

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
  def test_decompose_dynamic_strided_views_no_parity_guards(
      self,
      base_shape: tuple[int, ...],
      dyn_dim: int,
      view_fn: Callable[[torch.Tensor], torch.Tensor],
      slice_dim: int,
      expected_step: int,
  ):
    """Tests decomposing dynamic strided views adds no parity (% 2) guards."""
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
    slice_ops = [args for op, args in node_view_ops if op == "slice"]
    self.assertNotEmpty(slice_ops)
    self.assertEqual(slice_ops[0][0], slice_dim)
    self.assertEqual(slice_ops[0][3], expected_step)
    self.assertEqual(self.guards_after, self.guards_before)

  def _capture_placeholder_decompositions(
      self, views: Sequence[torch.Tensor]
  ) -> Sequence[
      tuple[list[int | torch.SymInt], list[tuple[str, tuple[Any, ...]]]]
  ]:
    """Compiles `view + 1` on `views` and records placeholder decompositions."""
    decomps = []
    for decomp, _, _ in self._capture_placeholders_with_guards(views):
      self.assertIsNotNone(decomp)
      assert decomp is not None
      decomps.append(decomp)
    return decomps

  @parameterized.named_parameters(
      (
          "unit_slices",
          lambda b: b[:, 1:3, 2:6],
          ((2, 20, 8), (2, 30, 8), (2, 40, 8)),
          [1, 1],
      ),
      (
          "strided_outer_unit_inner",
          lambda b: b[:, ::2, 2:6],
          ((2, 10, 8), (2, 11, 8), (2, 12, 8)),
          [2, 1],
      ),
  )
  def test_decompose_automatic_dynamic_opaque_outer_stride_slices(
      self,
      view_fn: Callable[[torch.Tensor], torch.Tensor],
      sizes: tuple[tuple[int, ...], ...],
      expected_steps: list[int],
  ):
    """Tests opaque Dynamo outer strides with unit/strided inner slices."""
    decomps = self._capture_placeholder_decompositions(
        [view_fn(torch.randn(shape)) for shape in sizes]
    )
    # Call 0 compiles static, call 1 compiles dynamic; call 2 must reuse it.
    self.assertLen(decomps, 2)
    dyn_base_shape, dyn_view_ops = decomps[1]
    self.assertEqual(dyn_base_shape[2:], [8])
    self.assertEqual(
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
      expected_base_shape: list[int],
      expected_view_ops: list[tuple[str, tuple[Any, ...]]],
  ) -> None:
    """Checks decomposition and that replaying it on the runtime base matches."""
    base_shape, view_ops = view_decomposition.decompose_into_view_sequence(view)
    self.assertEqual(base_shape, expected_base_shape)
    self.assertEqual(view_ops, expected_view_ops)

    base = view_decomposition.get_base_tensor(view)
    self.assertEqual(list(base.shape), expected_base_shape)
    self.assertTrue(base.is_contiguous())
    self.assertLessEqual(base.numel(), _storage_numel(view))
    replayed = base
    for op_type, op_args in view_ops:
      if op_type == "slice":
        dim_idx, start, end, step = op_args
        replayed = torch.ops.aten.slice.Tensor(
            replayed, dim_idx, start, end, step
        )
      elif op_type == "select":
        dim_idx, index = op_args
        replayed = torch.ops.aten.select.int(replayed, dim_idx, index)
      elif op_type == "view":
        replayed = replayed.view(*op_args[0])
      elif op_type == "expand":
        replayed = replayed.expand(*op_args[0])
      elif op_type == "permute":
        replayed = replayed.permute(*op_args[0])
      else:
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

  def test_unit_dim_from_unsqueeze_after_transpose(self):
    """Tests a transposed view unsqueezed at dim 0, as in vision attention."""
    q = torch.randn(256, 16 * 80).view(256, 16, 80)
    view = q.transpose(0, 1).unsqueeze(0)  # [1, 16, 256, 80]
    self.assertEqual(view.stride(), (1280, 80, 1280, 1))

    self._assert_view_replay(
        view,
        expected_base_shape=[256, 16, 80, 1],
        expected_view_ops=[("permute", ([3, 1, 0, 2],))],
    )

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
  def test_zero_dim_view_with_storage_offset_decomposes(
      self,
      make_view: Callable[[], torch.Tensor],
      expected_base_shape: list[int],
      expected_ops: list[tuple[str, tuple[Any, ...]]],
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
  def test_decompose_broadcast_views(
      self,
      make_view: Callable[[], torch.Tensor],
      expected_base_shape: list[int],
      expected_view_ops: list[tuple[str, tuple[Any, ...]]],
  ):
    """Tests broadcast views (stride == 0, size > 1) via expand."""
    self._assert_view_replay(
        make_view(),
        expected_base_shape=expected_base_shape,
        expected_view_ops=expected_view_ops,
    )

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
    self.assertEqual(dyn_base_shape[1:], [8, 1])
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
  def test_decompose_unaligned_flat_buffer_views(
      self,
      view_fn: Callable[[torch.Tensor], torch.Tensor],
      expected_base_shape: list[int],
      expected_view_ops: list[tuple[str, tuple[Any, ...]]],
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
  def test_decompose_dynamic_unaligned_flat_buffer_views(
      self,
      offset: int,
      shape_seq: tuple[tuple[int, int], ...],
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
    self.assertEqual([op for op, _ in dyn_view_ops], ["slice", "view"])

  @parameterized.named_parameters(
      ("full_seq", lambda r: r[..., 1], [20, 64], [("slice", (1, 1, 64, 2))]),
      (
          "sliced_seq",
          lambda r: r[2:, ..., 1],
          [20, 64],
          [("slice", (0, 2, 20, 1)), ("slice", (1, 1, 64, 2))],
      ),
  )
  def test_decompose_rope_cache_select_inner_stride(
      self,
      view_fn: Callable[[torch.Tensor], torch.Tensor],
      expected_base_shape: list[int],
      expected_view_ops: list[tuple[str, tuple[Any, ...]]],
  ):
    """Tests select views with innermost stride != 1 and non-zero offset."""
    rope_cache = torch.randn(20, 32, 2)
    self._assert_view_replay(
        view_fn(rope_cache),
        expected_base_shape=expected_base_shape,
        expected_view_ops=expected_view_ops,
    )

  def test_decompose_dynamic_rope_cache_select_inner_stride(self):
    """Tests dynamic select views with innermost stride != 1 add no guards."""
    rope_dyn = torch.randn(20, 32, 2)
    torch._dynamo.mark_dynamic(rope_dyn, 0, min=4, max=64)
    view_node, node_decomp = self._capture_view_node(
        rope_dyn, lambda r: r[..., 1]
    )
    self._print_decomposition(view_node, node_decomp)
    self._print_guards()
    self.assertIsNotNone(node_decomp)
    dyn_base_shape, dyn_view_ops = node_decomp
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

  def _capture_placeholders_with_guards(
      self, views: Sequence[torch.Tensor]
  ) -> list[
      tuple[
          tuple[list[Any], list[tuple[str, tuple[Any, ...]]]] | None,
          list[Any],
          list[Any],
      ]
  ]:
    """Compiles add on `views` and records decomp and ShapeEnv guards."""
    torch._dynamo.reset()
    captured = []

    def fw_compiler(graph_module, example_inputs):
      del example_inputs
      for node in graph_module.graph.nodes:
        if node.op == "placeholder" and isinstance(
            node.meta.get("val"), torch.Tensor
        ):
          val = node.meta["val"]
          shape_env = next(
              (
                  d.node.shape_env
                  for d in (*val.shape, *val.stride(), val.storage_offset())
                  if isinstance(d, torch.SymInt)
                  and hasattr(d.node, "shape_env")
              ),
              None,
          )
          guards_before = list(shape_env.guards) if shape_env else []
          decomp = view_decomposition.decompose_into_view_sequence(node)
          guards_after = list(shape_env.guards) if shape_env else []
          captured.append((decomp, guards_before, guards_after))
          break
      return graph_module

    compiled_add = torch.compile(
        lambda view: view + 1,
        backend=aot_autograd(fw_compiler=fw_compiler),
        dynamic=None,
    )
    for view in views:
      utils.assert_close(compiled_add(view), view + 1)
    return captured

  @parameterized.named_parameters(
      (
          "col_select_2d",
          lambda: [
              torch.arange(4.0 * s).reshape(4, s)[:, 2] for s in (8, 11, 16)
          ],
          2,
          {0: 4},
          [("select", (1, 2))],
      ),
      (
          "col_select_3d_transposed",
          lambda: [
              torch.arange(2.0 * 4 * s)
              .reshape(2, 4, s)[:, :, 1]
              .transpose(0, 1)
              for s in (8, 11, 16)
          ],
          3,
          {0: 2, 1: 4},
          [("select", (2, 1)), ("permute", ([1, 0],))],
      ),
      (
          "col_select_2d_dynamic_index",
          lambda: [
              torch.arange(float(k * s)).reshape(k, s)[:, t]
              for k, s, t in ((4, 8, 2), (5, 11, 3), (6, 16, 5))
          ],
          2,
          {},
          [("select", (1, None))],
      ),
  )
  def test_decompose_dynamic_inner_stride_select_no_stride_guard(
      self,
      make_views_fn: Callable[[], Sequence[torch.Tensor]],
      expected_rank: int,
      expected_static_dims: dict[int, int],
      expected_ops: list[tuple[str, tuple[Any, ...]]],
  ):
    """Tests M[:, j] dynamic innermost stride lifting without Eq guards."""
    captured = self._capture_placeholders_with_guards(make_views_fn())
    self.assertLen(captured, 2)
    decomp, _, guards_after = captured[1]
    self.assertIsNotNone(decomp)
    base_shape, view_ops = decomp
    self.assertLen(base_shape, expected_rank)
    for dim_idx in range(expected_rank):
      if dim_idx in expected_static_dims:
        self.assertEqual(base_shape[dim_idx], expected_static_dims[dim_idx])
      else:
        self.assertIsInstance(base_shape[dim_idx], torch.SymInt)
        self.assertNotEmpty(base_shape[dim_idx].node.expr.free_symbols)
    self.assertLen(view_ops, len(expected_ops))
    for (op, args), (exp_op, exp_args) in zip(
        view_ops, expected_ops, strict=True
    ):
      self.assertEqual(op, exp_op)
      if exp_op == "select" and exp_args[1] is None:
        self.assertEqual(args[0], exp_args[0])
        self.assertIsInstance(args[1], torch.SymInt)
        self.assertNotEmpty(args[1].node.expr.free_symbols)
      else:
        self.assertEqual(args, exp_args)
    self.assertFalse(
        any(isinstance(getattr(g, "expr", g), sympy.Eq) for g in guards_after)
    )

  def test_decompose_dynamic_inner_stride_low_storage_in_graph(self):
    """Tests in-graph insufficient-storage dynamic stride declines lifting."""
    buf_small = torch.arange(2.0 * 11 - 1)
    lifted_seen: list[Any] = []

    def lift_fw_compiler(graph_module, example_inputs):
      del example_inputs
      for node in graph_module.graph.nodes:
        if node.op == "call_function" and node.target == (
            torch.ops.aten.add.Tensor
        ):
          val = node.args[0].meta["val"]
          shape_env = val.stride()[0].node.shape_env
          before = list(shape_env.guards)
          lifted = (
              # pylint: disable=protected-access
              view_decomposition._try_decompose_dynamic_inner_stride_select(
                  list(val.shape),
                  list(val.stride()),
                  None,
                  val.storage_offset(),
                  buf_small.numel(),
              )
              # pylint: enable=protected-access
          )
          lifted_seen.append((lifted, before, list(shape_env.guards)))
          break
      return graph_module

    n_t = torch.empty(11)
    torch._dynamo.mark_dynamic(n_t, 0, min=4, max=20)
    torch._dynamo.reset()
    compiled_lift = torch.compile(
        lambda t: buf_small.as_strided((2,), (t.shape[0],), 0) + 1.0,
        backend=aot_autograd(fw_compiler=lift_fw_compiler),
    )
    compiled_lift(n_t)
    self.assertLen(lifted_seen, 1)
    self.assertIsNone(lifted_seen[0][0])
    self.assertEqual(lifted_seen[0][2], lifted_seen[0][1])

  def test_decompose_dynamic_inner_stride_low_storage_placeholder_fallback(
      self,
  ):
    """Tests insufficient-storage placeholder dynamic stride falls back."""
    captured_small = self._capture_placeholders_with_guards([
        torch.arange(2.0 * s - 1).as_strided((2,), (s,), storage_offset=0)
        for s in (8, 11)
    ])
    self.assertLen(captured_small, 2)
    decomp_small, _, _ = captured_small[1]
    self.assertIsNotNone(decomp_small)
    base_shape_small, view_ops_small = decomp_small
    self.assertLen(base_shape_small, 1)
    self.assertNotIn("select", [op for op, _ in view_ops_small])

  def test_decompose_in_graph_concrete_offset_symbolic_stride_no_mod_guard(
      self,
  ):
    """Tests in-graph concrete offset + symbolic stride uses 1-D fallback."""
    flat = torch.arange(1000.0)
    n_t = torch.empty(8)
    torch._dynamo.mark_dynamic(n_t, 0, min=4, max=20)
    _, node_decomp = self._capture_view_node(
        n_t, lambda t: flat[8 : 8 + 16 * t.shape[0]].view(16, t.shape[0])
    )
    self.assertIsNotNone(node_decomp)
    node_base, node_ops = node_decomp
    self.assertLen(node_base, 1)
    self.assertEqual([op for op, _ in node_ops], ["slice", "view"])
    self.assertEqual(self.guards_after, self.guards_before)

  def _assert_concrete_offset_symbolic_stride_ops(
      self, view_ops: Sequence[tuple[str, tuple[Any, ...]]]
  ) -> None:
    self.assertEqual([op for op, _ in view_ops], ["slice", "view"])
    slice_dim, slice_start, _, slice_step = view_ops[0][1]
    self.assertEqual(slice_dim, 0)
    self.assertEqual(slice_start, 8)
    self.assertEqual(slice_step, 1)
    view_shape = view_ops[1][1][0]
    self.assertLen(view_shape, 2)
    self.assertEqual(view_shape[0], 16)
    self.assertIsInstance(view_shape[1], torch.SymInt)

  def test_decompose_concrete_offset_symbolic_stride_ascending(self):
    """Tests ascending concrete-offset + symbolic-stride avoids Mod guards."""
    flat = torch.arange(1000.0)
    captured = self._capture_placeholders_with_guards(
        [flat[8 : 8 + 16 * s].view(16, s) for s in (4, 8, 12, 16)]
    )
    self.assertLen(captured, 3)
    decomp, guards_before, guards_after = captured[-1]
    self.assertIsNotNone(decomp)
    base_shape, view_ops = decomp
    self.assertLen(base_shape, 1)
    self._assert_concrete_offset_symbolic_stride_ops(view_ops)
    new_guards = guards_after[len(guards_before) :]
    self.assertFalse(
        any(isinstance(getattr(g, "expr", g), sympy.Eq) for g in new_guards)
    )
    self.assertFalse(any("Mod" in str(g.expr) for g in new_guards))

  def test_decompose_concrete_offset_symbolic_stride_descending(self):
    """Tests descending concrete-offset + symbolic-stride avoids Mod guards."""
    flat = torch.arange(1000.0)
    captured = self._capture_placeholders_with_guards(
        [flat[8 : 8 + 16 * s].view(16, s) for s in (4, 12, 8, 16)]
    )
    self.assertLen(captured, 2)
    decomp, guards_before, guards_after = captured[-1]
    self.assertIsNotNone(decomp)
    base_shape, view_ops = decomp
    self.assertLen(base_shape, 1)
    self._assert_concrete_offset_symbolic_stride_ops(view_ops)
    new_guards = guards_after[len(guards_before) :]
    self.assertFalse(
        any(isinstance(getattr(g, "expr", g), sympy.Eq) for g in new_guards)
    )
    self.assertFalse(any("Mod" in str(g.expr) for g in new_guards))
    self.assertFalse(
        any(
            isinstance(getattr(g, "expr", g), sympy.StrictLessThan)
            for g in new_guards
        )
    )

  def test_mixed_symbolic_constant_nd_offsets_static_replay(self):
    """Tests static replay for cache[:, -4:, 1:] across two offset dims."""
    cache_static = torch.arange(2 * 10 * 8.0).reshape(2, 10, 8)[:, -4:, 1:]
    self._assert_view_replay(
        cache_static,
        expected_base_shape=[2, 10, 8],
        expected_view_ops=[("slice", (1, 6, 10, 1)), ("slice", (2, 1, 8, 1))],
    )

  def test_decompose_mixed_symbolic_constant_nd_offsets(self):
    """Tests in-graph mixed symbolic and constant N-D slice offsets."""
    cache_dyn = torch.randn(2, 10, 8)
    torch._dynamo.mark_dynamic(cache_dyn, 1, min=6, max=64)
    _, node_decomp = self._capture_view_node(cache_dyn, lambda c: c[:, -4:, 1:])
    self.assertIsNotNone(node_decomp)
    base_shape, view_ops = node_decomp
    self._assert_base_shapes_match(base_shape, [2, 10, 8])
    self.assertEqual(
        [args[0] for op, args in view_ops if op == "slice"], [1, 2]
    )
    self.assertEqual(view_ops[1], ("slice", (2, 1, 8, 1)))
    self.assertEqual(self.guards_after, self.guards_before)

  def test_decompose_cat_slice_mixed_symbolic_constant_nd_offsets(self):
    """Tests in-graph cat+slice with mixed symbolic and constant offsets."""
    q_dyn = torch.randn(2, 8, 8)
    torch._dynamo.mark_dynamic(q_dyn, 1, min=6, max=32)

    def cat_slice_fn(q):
      qkv = torch.cat([q, q, q], dim=1)
      return qkv[:, q.shape[1] + 1 : q.shape[1] + 4, 1:]

    _, split_decomp = self._capture_view_node(q_dyn, cat_slice_fn)
    self.assertIsNotNone(split_decomp)
    split_base, split_ops = split_decomp
    self.assertLen(split_base, 3)
    self.assertEqual(split_base[0], 2)
    self.assertEqual(split_base[2], 8)
    self.assertEqual(
        [args[0] for op, args in split_ops if op == "slice"], [1, 2]
    )
    self.assertEqual(split_ops[1], ("slice", (2, 1, 8, 1)))
    self.assertFalse(
        any(
            isinstance(getattr(g, "expr", g), sympy.Eq)
            for g in self.guards_after[len(self.guards_before) :]
        )
    )

  def test_decompose_graph_input_mixed_symbolic_constant_nd_offsets(self):
    """Tests graph-input split slice with mixed symbolic+constant offsets."""
    captured_split = self._capture_placeholders_with_guards([
        torch.arange(float(b * 3 * s * 8))
        .reshape(b, 3 * s, 8)
        .split(s, dim=1)[1][:, 1:4, 1:]
        for b, s in ((2, 8), (3, 12), (4, 16), (5, 20))
    ])
    self.assertLen(captured_split, 2)
    split_in_decomp, _, _ = captured_split[1]
    self.assertIsNotNone(split_in_decomp)
    split_in_base, split_in_ops = split_in_decomp
    self.assertLen(split_in_base, 3)
    self.assertEqual(split_in_base[2], 8)
    self.assertEqual(
        [args[0] for op, args in split_in_ops if op == "slice"], [1, 2]
    )

  def test_decompose_dim0_odd_strided_slice_static_replay(self):
    """Tests static replay for dim-0 strided slice on an odd row count."""
    odd_view = torch.arange(11 * 4.0).reshape(11, 4)[::2]
    self._assert_view_replay(
        odd_view,
        expected_base_shape=[11, 4],
        expected_view_ops=[("slice", (0, 0, 11, 2))],
    )

  def test_decompose_dim0_odd_strided_slice_graph_input_no_parity_guard(self):
    """Tests dim-0 strided slice graph inputs avoid stride absorption & Mod."""
    captured = self._capture_placeholders_with_guards(
        [torch.arange(float(s * 4)).reshape(s, 4)[::2] for s in (8, 11, 10, 13)]
    )
    self.assertLen(captured, 2)
    decomp, guards_before, guards_after = captured[1]
    self.assertIsNotNone(decomp)
    base_shape, view_ops = decomp
    self.assertLen(base_shape, 2)
    self.assertEqual(base_shape[1], 4)
    self.assertIsInstance(base_shape[0], torch.SymInt)
    self.assertLessEqual(base_shape[0].node.hint * 4, 11 * 4)
    self.assertEqual([op for op, _ in view_ops], ["slice"])
    self.assertEqual(view_ops[0][1][0], 0)
    self.assertEqual(view_ops[0][1][3], 2)
    new_guards = guards_after[len(guards_before) :]
    self.assertFalse(any("Mod" in str(g.expr) for g in new_guards))
    row_syms = base_shape[0].node.expr.free_symbols
    self.assertFalse(
        any(
            isinstance(getattr(g, "expr", g), sympy.Eq)
            and bool(row_syms & g.expr.free_symbols)
            for g in new_guards
        )
    )

  @parameterized.named_parameters(
      ("even_10", 10),
      ("odd_11", 11),
  )
  def test_decompose_dim0_strided_slice_in_graph_no_parity_guard(
      self, size: int
  ):
    """Tests in-graph x[::2] at even and odd sizes emits no parity guards."""
    x_dyn = torch.randn(size, 4)
    torch._dynamo.mark_dynamic(x_dyn, 0, min=4, max=20)
    _, node_decomp = self._capture_view_node(x_dyn, lambda x: x[::2])
    self.assertIsNotNone(node_decomp)
    dyn_base, dyn_ops = node_decomp
    self.assertEqual(dyn_base[1], 4)
    self.assertLessEqual(dyn_base[0].node.hint, size)
    self.assertEqual([op for op, _ in dyn_ops], ["slice"])
    self.assertEqual(dyn_ops[0][1][0], 0)
    self.assertEqual(dyn_ops[0][1][3], 2)
    self.assertEqual(self.guards_after, self.guards_before)

  def test_decompose_unit_dim_dynamic_stride_no_eq_guard(self):
    """Tests size-1 dim with dynamic stride emits zero guards."""
    captured = self._capture_placeholders_with_guards(
        [torch.arange(float(s)).reshape(1, s)[:, 2] for s in (8, 11, 16)]
    )
    self.assertLen(captured, 2)
    decomp, guards_before, guards_after = captured[1]
    self.assertIsNotNone(decomp)
    base_shape, view_ops = decomp
    self.assertEqual(base_shape, [3])
    self.assertEqual(view_ops, [("slice", (0, 2, 3, 1))])
    self.assertEmpty(guards_after[len(guards_before) :])

  def test_contiguous_check_allows_clamped_zero_lower_bound_strides(self):
    """Tests new_empty clamped strides do not emit >= 1 guards."""
    torch._dynamo.reset()
    results: list[tuple[bool, int, int]] = []

    def fw_compiler(graph_module, example_inputs):
      tensor = next(
          arg for arg in example_inputs if isinstance(arg, torch.Tensor)
      )
      shape_env = tensor.shape[0].node.shape_env
      empty_clamped = tensor.new_empty((4, tensor.shape[0] - 3))
      guards_before = len(shape_env.guards)
      needs_decomp = view_decomposition.needs_view_decomposition(empty_clamped)
      guards_after = len(shape_env.guards)
      results.append((needs_decomp, guards_before, guards_after))
      return graph_module

    x_dyn = torch.ones((5, 4), dtype=torch.float32)
    # pylint: disable=protected-access
    with torch.fx.experimental._config.patch(backed_size_oblivious=True):
      # pylint: enable=protected-access
      torch._dynamo.mark_dynamic(x_dyn, 0, min=3, max=8)
      torch.compile(
          lambda inp: inp + 1.0,
          backend=aot_autograd(fw_compiler=fw_compiler),
          fullgraph=True,
      )(x_dyn)

    self.assertLen(results, 1)
    needs_decomp, guards_before, guards_after = results[0]
    self.assertFalse(needs_decomp)
    self.assertEqual(guards_after, guards_before)

  @parameterized.named_parameters(
      ("negative_shift", -1),
      ("overflow_shift", 9),
  )
  def test_div_expr_preserves_symbolic_plus_constant_remainder(
      self, shift: int
  ):
    """Tests _div_expr keeps q intact when remainder has free symbols."""
    s23 = sympy.Symbol("s23", integer=True)
    expr = s23 + shift
    # pylint: disable=protected-access
    quotient, rem = view_decomposition._div_expr(expr, sympy.Integer(8))
    # pylint: enable=protected-access
    self.assertEqual(quotient, 0)
    self.assertEqual(rem, expr)

  def test_decompose_known_symbol_even_hint_strided_no_parity_guard(self):
    """Tests (2, s0, 1)[:, ::2, :] at even hint s0=10 adds 0 parity guards."""
    x_dyn = torch.randn(2, 10, 1)
    torch._dynamo.mark_dynamic(x_dyn, 1, min=3, max=32)
    _, node_decomp = self._capture_view_node(x_dyn, lambda x: x[:, ::2, :])
    self.assertIsNotNone(node_decomp)
    base_shape, view_ops = node_decomp
    self.assertEqual(base_shape[0], 2)
    self.assertEqual(base_shape[2], 1)
    self.assertIsInstance(base_shape[1], torch.SymInt)
    self.assertEqual([op for op, _ in view_ops], ["slice"])
    self.assertEqual(view_ops[0][1][0], 1)
    self.assertEqual(view_ops[0][1][3], 2)
    self.assertEqual(self.guards_after, self.guards_before)

  def test_decompose_unit_dim_concrete_stray_stride_emits_step_one(self):
    """Tests unit dim with concrete stray stride + dynamic offset steps 1."""
    buf = torch.arange(20.0)
    n_t = torch.empty(4)
    torch._dynamo.mark_dynamic(n_t, 0, min=2, max=15)
    _, node_decomp = self._capture_view_node(
        n_t, lambda t: buf.reshape(1, 20)[:, t.shape[0]]
    )
    self.assertIsNotNone(node_decomp)
    base_shape, view_ops = node_decomp
    self.assertLen(base_shape, 1)
    self.assertEqual([op for op, _ in view_ops], ["slice"])
    self.assertEqual(view_ops[0][1][3], 1)

  def test_decompose_dynamic_inner_stride_storage_numel_soundness_guard(self):
    """Tests dynamic inner-stride lifting recompiles when storage shrinks."""
    cases = ((8, 16), (11, 22), (15, 29))
    views = [
        torch.arange(float(buf_len)).as_strided(
            (2,), (stride,), storage_offset=0
        )
        for stride, buf_len in cases
    ]
    captured = self._capture_placeholders_with_guards(views)
    self.assertLen(captured, 3)
    lifted_decomp, _, _ = captured[1]
    self.assertIsNotNone(lifted_decomp)
    self.assertLen(lifted_decomp[0], 2)
    self.assertIn("select", [op for op, _ in lifted_decomp[1]])

    fallback_decomp, _, _ = captured[2]
    self.assertIsNotNone(fallback_decomp)
    self.assertLen(fallback_decomp[0], 1)
    self.assertNotIn("select", [op for op, _ in fallback_decomp[1]])

  def test_decompose_marked_dynamic_transposed_input_no_storage_clamp(self):
    """Tests marked-dynamic transposed input does not clamp to storage size."""
    torch._dynamo.reset()
    seen: list[tuple[Any, list[Any], list[Any]]] = []

    def fw_compiler(graph_module, example_inputs):
      del example_inputs
      for node in graph_module.graph.nodes:
        if node.op == "placeholder" and isinstance(
            node.meta.get("val"), torch.Tensor
        ):
          val = node.meta["val"]
          shape_env = val.shape[1].node.shape_env
          guards_before = list(shape_env.guards)
          decomp = view_decomposition.decompose_into_view_sequence(node)
          guards_after = list(shape_env.guards)
          seen.append((decomp, guards_before, guards_after))
          break
      return graph_module

    kv_view = torch.randn(2, 16, 40).transpose(1, 2)
    torch._dynamo.mark_dynamic(kv_view, 1, min=4, max=256)
    compiled_add = torch.compile(
        lambda kv: kv + 1.0,
        backend=aot_autograd(fw_compiler=fw_compiler),
        fullgraph=True,
    )
    utils.assert_close(compiled_add(kv_view), kv_view + 1.0)

    self.assertLen(seen, 1)
    decomp, guards_before, guards_after = seen[0]
    self.assertIsNotNone(decomp)
    base_shape, view_ops = decomp
    self.assertEqual(base_shape[0], 2)
    self.assertEqual(base_shape[1], 16)
    self.assertIsInstance(base_shape[2], torch.SymInt)
    self.assertEqual(view_ops, [("permute", ([0, 2, 1],))])
    self.assertEmpty(guards_after[len(guards_before) :])


def _storage_numel(tensor: torch.Tensor) -> int:
  return tensor.untyped_storage().nbytes() // tensor.element_size()


if __name__ == "__main__":
  absltest.main()
