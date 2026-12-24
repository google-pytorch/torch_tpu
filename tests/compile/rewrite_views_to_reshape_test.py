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

"""Unit tests for the `rewrite_views_to_reshape` FX pass."""

import operator
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch import fx
from torch_tpu._internal.compile.fx_passes import rewrite_views_to_reshape
from torch_tpu._internal.utils import test_utils
from tests import seed_test_utils

aten = torch.ops.aten


def _make_transpose_view_branch() -> tuple[fx.GraphModule, fx.Node]:
  branch_g = fx.Graph()
  arg = branch_g.placeholder("arg")
  arg_t = branch_g.call_function(aten.transpose.int, (arg, 0, 1))
  view_node = branch_g.call_function(aten.view.default, (arg_t, [12]))
  branch_g.output((view_node,))
  return fx.GraphModule(torch.nn.Module(), branch_g), view_node


class RewriteViewsToReshapeTest(seed_test_utils.RepeatableTest):

  @parameterized.named_parameters(
      ("view", aten.view.default),
      ("unsafe_view", aten._unsafe_view.default),
  )
  def test_rewrites_reachable_view_and_keeps_unrelated_view(self, target: Any):
    graph = fx.Graph()
    x = graph.placeholder("x")
    y = graph.placeholder("y")
    x_t = graph.call_function(aten.transpose.int, (x, 0, 1))
    x_view = graph.call_function(target, (x_t, [12]))
    y_view = graph.call_function(target, (y, [12]))
    graph.output((x_view, y_view))
    gm = fx.GraphModule(torch.nn.Module(), graph)

    rewrite_views_to_reshape.apply(gm, [x])

    self.assertEqual(x_view.target, aten.reshape.default)
    self.assertEqual(x_view.args, (x_t, [12]))
    self.assertEqual(y_view.target, target)

  @parameterized.named_parameters(
      ("view_copy", aten.view_copy.default, ([3, 1, 4],)),
      (
          "reshape_alias_copy",
          aten._reshape_alias_copy.default,
          ([3, 1, 4], [4, 4, 1]),
      ),
  )
  def test_rewrites_copy_variants_with_contiguous_clone(
      self, target: Any, extra_args: tuple[Any, ...]
  ):
    graph = fx.Graph()
    x = graph.placeholder("x")
    x_t = graph.call_function(aten.transpose.int, (x, 0, 1))
    view_node = graph.call_function(target, (x_t, *extra_args))
    view_node.meta["tag"] = "preserved"
    add_node = graph.call_function(aten.add.Tensor, (view_node, 1))
    graph.output((view_node, add_node))
    gm = fx.GraphModule(torch.nn.Module(), graph)

    rewrite_views_to_reshape.apply(gm, [x])

    self.assertEqual(view_node.target, aten.reshape.default)
    self.assertEqual(view_node.args, (x_t, [3, 1, 4]))
    clone_node = add_node.args[0]
    self.assertIsInstance(clone_node, fx.Node)
    self.assertEqual(clone_node.target, aten.clone.default)
    self.assertLen(clone_node.args, 1)
    self.assertIs(clone_node.args[0], view_node)
    self.assertEqual(
        clone_node.kwargs, {"memory_format": torch.contiguous_format}
    )
    self.assertEqual(clone_node.meta["tag"], "preserved")
    self.assertIsNot(clone_node.meta, view_node.meta)
    self.assertEqual(list(view_node.users), [clone_node])

    # Reshaping transposed (3, 4) to (3, 1, 4) stays a non-contiguous view, so
    # execution verifies both the fresh copy and `torch.contiguous_format`.
    inp = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    copied_out, added_out = gm(inp)
    self.assertTrue(copied_out.is_contiguous())
    self.assertNotEqual(copied_out.data_ptr(), inp.data_ptr())
    test_utils.assert_close(copied_out, inp.T.reshape(3, 1, 4))
    test_utils.assert_close(added_out, inp.T.reshape(3, 1, 4) + 1)

  def test_copy_variant_propagates_reachability_to_downstream_view(self):
    graph = fx.Graph()
    x = graph.placeholder("x")
    copied = graph.call_function(aten.view_copy.default, (x, [4, 3]))
    downstream = graph.call_function(aten.view.default, (copied, [12]))
    graph.output(downstream)
    gm = fx.GraphModule(torch.nn.Module(), graph)

    rewrite_views_to_reshape.apply(gm, [x])

    self.assertEqual(copied.target, aten.reshape.default)
    self.assertEqual(downstream.target, aten.reshape.default)
    clone_node = downstream.args[0]
    self.assertIsInstance(clone_node, fx.Node)
    self.assertEqual(clone_node.target, aten.clone.default)
    self.assertIs(clone_node.args[0], copied)

  @parameterized.named_parameters(
      (
          "positional_stride_dropped",
          aten._reshape_alias.default,
          ([12], [1]),
          {},
      ),
      (
          "positional_size_kwarg_stride",
          aten._reshape_alias.default,
          ([12],),
          {"stride": [1]},
      ),
      (
          "size_kwarg_with_positional_self",
          aten.view.default,
          (),
          {"size": [12]},
      ),
      (
          "reshape_alias_kwargs_drop_stride",
          aten._reshape_alias.default,
          (),
          {"size": [12], "stride": [1]},
      ),
  )
  def test_rewrites_args_and_kwargs_for_reshape(
      self,
      target: Any,
      extra_args: tuple[Any, ...],
      kwargs: dict[str, Any],
  ):
    graph = fx.Graph()
    x = graph.placeholder("x")
    view_node = graph.call_function(target, (x, *extra_args), kwargs)
    graph.output(view_node)
    gm = fx.GraphModule(torch.nn.Module(), graph)

    rewrite_views_to_reshape.apply(gm, [x])

    self.assertEqual(view_node.target, aten.reshape.default)
    self.assertEqual(view_node.args, (x, [12]))
    self.assertEmpty(view_node.kwargs)
    inp = torch.arange(12, dtype=torch.float32).reshape(3, 4).T
    test_utils.assert_close(gm(inp), inp.reshape(12))

  def test_rewrites_self_and_size_kwargs_to_positional(self):
    graph = fx.Graph()
    x = graph.placeholder("x")
    view_node = graph.call_function(
        aten.view.default, (), {"self": x, "size": [12]}
    )
    graph.output(view_node)
    gm = fx.GraphModule(torch.nn.Module(), graph)

    rewrite_views_to_reshape.apply(gm, [x])

    self.assertEqual(view_node.target, aten.reshape.default)
    self.assertEqual(view_node.args, (x, [12]))
    self.assertEmpty(view_node.kwargs)
    inp = torch.arange(12, dtype=torch.float32).reshape(3, 4).T
    test_utils.assert_close(gm(inp), inp.reshape(12))

  def test_empty_restrided_placeholders_is_noop(self):
    graph = fx.Graph()
    x = graph.placeholder("x")
    view_node = graph.call_function(aten.view.default, (x, [12]))
    graph.output(view_node)
    gm = fx.GraphModule(torch.nn.Module(), graph)

    rewrite_views_to_reshape.apply(gm, [])

    self.assertEqual(view_node.target, aten.view.default)

  def test_leaves_as_strided_untouched(self):
    graph = fx.Graph()
    x = graph.placeholder("x")
    strided = graph.call_function(aten.as_strided.default, (x, [2, 2], [2, 1]))
    view_node = graph.call_function(aten.view.default, (x, [12]))
    graph.output((strided, view_node))
    gm = fx.GraphModule(torch.nn.Module(), graph)

    rewrite_views_to_reshape.apply(gm, [x])

    self.assertEqual(strided.target, aten.as_strided.default)
    self.assertEqual(view_node.target, aten.reshape.default)

  def test_recurses_into_reachable_higher_order_op_subgraphs(self):
    reachable_branch, reachable_view = _make_transpose_view_branch()
    unrelated_branch, unrelated_view = _make_transpose_view_branch()
    graph = fx.Graph()
    pred = graph.placeholder("pred")
    x = graph.placeholder("x")
    y = graph.placeholder("y")
    r_fn = graph.get_attr("reachable_branch")
    u_fn = graph.get_attr("unrelated_branch")
    r_out = graph.call_function(
        torch.ops.higher_order.cond, (pred, r_fn, r_fn, (x,))
    )
    u_out = graph.call_function(
        torch.ops.higher_order.cond, (pred, u_fn, u_fn, (y,))
    )
    graph.output((r_out, u_out))
    gm = fx.GraphModule(
        {
            "reachable_branch": reachable_branch,
            "unrelated_branch": unrelated_branch,
        },
        graph,
    )

    rewrite_views_to_reshape.apply(gm, [x])

    self.assertEqual(reachable_view.target, aten.reshape.default)
    self.assertEqual(unrelated_view.target, aten.view.default)
    x_inp = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    y_inp = torch.arange(12, dtype=torch.float32).reshape(3, 4).T
    (r_val,), (u_val,) = gm(torch.tensor(True), x_inp, y_inp)
    test_utils.assert_close(r_val, x_inp.T.reshape(12))
    test_utils.assert_close(u_val, y_inp.T.reshape(12))

  def test_rewritten_graph_executes_on_transposed_contiguous_input(self):
    graph = fx.Graph()
    y = graph.placeholder("y")
    y_t = graph.call_function(aten.transpose.int, (y, 0, 1))
    out = graph.call_function(aten.view.default, (y_t, [12]))
    graph.output(out)
    gm = fx.GraphModule(torch.nn.Module(), graph)

    y_contiguous = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=PyTorch view error.
        RuntimeError, "view size is not compatible"
    ):
      gm(y_contiguous)

    rewrite_views_to_reshape.apply(gm, [y])

    test_utils.assert_close(gm(y_contiguous), y_contiguous.T.reshape(12))

  @parameterized.named_parameters(
      ("empty", None, False, aten.view.default, aten.view.default),
      ("unrelated", "unrelated", False, aten.view.default, aten.view.default),
      ("direct", "a", True, aten.reshape.default, aten.view.default),
      # Tracking `b1` while `b_first` reads element 0 checks conservative
      # placeholder-level matching across nested pytree arguments.
      ("nested", "b1", True, aten.view.default, aten.reshape.default),
  )
  def test_apply_for_args_matches_direct_and_nested_tensors(
      self,
      tracked_key: str | None,
      expected_matched: bool,
      expected_a_target: Any,
      expected_b_target: Any,
  ):
    graph = fx.Graph()
    a = graph.placeholder("a")
    b = graph.placeholder("b")
    a_view = graph.call_function(aten.view.default, (a, [6]))
    b_first = graph.call_function(operator.getitem, (b, 0))
    b_view = graph.call_function(aten.view.default, (b_first, [6]))
    graph.output((a_view, b_view))
    gm = fx.GraphModule(torch.nn.Module(), graph)

    tensors = {
        "a": torch.zeros(2, 3),
        "b0": torch.zeros(2, 3),
        "b1": torch.zeros(2, 3),
        "unrelated": torch.zeros(2, 3),
    }
    tracked_ids = set() if tracked_key is None else {id(tensors[tracked_key])}

    matched = rewrite_views_to_reshape.apply_for_args(
        gm, [tensors["a"], (tensors["b0"], tensors["b1"])], tracked_ids
    )

    self.assertEqual(matched, expected_matched)
    self.assertEqual(a_view.target, expected_a_target)
    self.assertEqual(b_view.target, expected_b_target)

  def test_apply_for_args_returns_true_without_view_ops(self):
    graph = fx.Graph()
    x = graph.placeholder("x")
    graph.output(graph.call_function(aten.add.Tensor, (x, 1)))
    gm = fx.GraphModule(torch.nn.Module(), graph)
    tensor = torch.zeros(2, 3)

    self.assertTrue(
        rewrite_views_to_reshape.apply_for_args(gm, [tensor], {id(tensor)})
    )

  def test_apply_for_args_raises_on_mismatched_arg_count(self):
    graph = fx.Graph()
    graph.output(graph.placeholder("x"))
    gm = fx.GraphModule(torch.nn.Module(), graph)
    tensor = torch.zeros(2, 3)

    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Built-in zip strict error.
        ValueError, r"zip\(\) argument"
    ):
      rewrite_views_to_reshape.apply_for_args(
          gm, [tensor, tensor], {id(tensor)}
      )


if __name__ == "__main__":
  absltest.main()
