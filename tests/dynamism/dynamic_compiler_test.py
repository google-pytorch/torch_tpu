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

"""CPU unit tests for DynamicCompiler and DynamicTpuCompiledExecutable."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import copy
import sys
import types
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch._dynamo.backends import common as dynamo_common
from torch._subclasses import fake_tensor as fake_tensor_lib
from torch.fx.passes import shape_prop
from torch_tpu._internal.compile import compiler
from torch_tpu._internal.compile import split_compiler
from torch_tpu._internal.compile.dynamic import dynamic_compiler
from torch_tpu._internal.compile.dynamic import dynamic_executable
from torch_tpu._internal.compile.dynamic import sym_bounds_manager
from torch_tpu._internal.compile.dynamic import wide_plane_bounds
from torch_tpu._internal.utils import test_utils as utils
from tests import seed_test_utils


class _FakeCompiledArtifact(compiler.CompiledArtifact):

  def __call__(
      self,
      inputs: Sequence[Any],
      output_shapes: Any = None,
  ) -> tuple[torch.Tensor]:
    del output_shapes
    scalar_tensor, weight = inputs
    return (weight + scalar_tensor.to(weight.dtype),)

  def __reduce__(self):
    return (_FakeCompiledArtifact, ())


class _FakeStaticCompiler(compiler.StaticCompiler):

  def __init__(self):
    super().__init__(async_compile=False)
    self.calls: list[dict[str, Any]] = []

  def __call__(
      self,
      graph_module: torch.fx.GraphModule,
      example_inputs: Sequence[Any],
      **kwargs: Any,
  ) -> compiler.CompiledArtifact:
    del graph_module, example_inputs
    self.calls.append(kwargs)
    return _FakeCompiledArtifact()


class DynamicCompilerTest(seed_test_utils.RepeatableTest):

  def test_zero_element_dynamic_input_check_is_guard_free(self):
    seen: dict[str, Any] = {}

    def fw_compiler(graph_module, example_inputs):
      shape_env = next(
          x.node.shape_env
          for x in example_inputs
          if isinstance(x, torch.SymInt)
      )
      guards_before = set(shape_env.guards)
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Python backend error.
          NotImplementedError,
          r"Zero-element dynamic input tensor.*dynamic=False",
      ):
        dynamic_compiler.DynamicCompiler()(graph_module, list(example_inputs))
      seen["guards_before"] = guards_before
      seen["guards_after"] = set(shape_env.guards)
      return graph_module

    @torch.compile(backend=dynamo_common.aot_autograd(fw_compiler=fw_compiler))
    def fn(x):
      return x * 2 + 1

    x = torch.zeros((0, 6), dtype=torch.int64)
    # Leave upper bound unset so SymBoundsManager.add_bound_checks would add
    # a guard onto shape_env.guards if reached before validation.
    torch._dynamo.mark_dynamic(x, 1)
    fn(x)

    self.assertEqual(seen["guards_after"], seen["guards_before"])

  def test_validate_dynamic_example_inputs(self):
    seen: dict[str, bool] = {}

    def fw_compiler(graph_module, example_inputs):
      traced = list(example_inputs)
      sym = next(x for x in traced if isinstance(x, torch.SymInt))
      dyn_nonzero = next(x for x in traced if isinstance(x, torch.Tensor))
      static_zero = torch.zeros((0, 4), dtype=torch.float32)

      # Static zero-element tensors, scalars, None, and non-zero dynamic tensors
      # pass validation without raising.
      dynamic_executable.validate_dynamic_example_inputs(
          [None, sym, static_zero, 2.5, dyn_nonzero]
      )

      fake_mode = torch._guards.detect_fake_mode(traced)
      with fake_mode:
        dyn_zero = torch.empty((0, sym), dtype=torch.float32)
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Python backend error.
          NotImplementedError,
          r"Zero-element dynamic input tensor at position 2 \(shape \[0, s",
      ):
        dynamic_executable.validate_dynamic_example_inputs(
            [static_zero, dyn_nonzero, dyn_zero]
        )
      seen["ran"] = True
      return graph_module

    @torch.compile(
        backend=dynamo_common.aot_autograd(fw_compiler=fw_compiler),
        dynamic=True,
    )
    def fn(x):
      return x + 1

    fn(torch.ones((4, 8)))
    self.assertTrue(seen["ran"])

  def _make_mixed_executables(self):
    out: dict[str, Any] = {}

    def fw_compiler(graph_module, example_inputs):
      traced = list(example_inputs)
      sym = next(x for x in traced if isinstance(x, torch.SymInt))
      dyn_x = next(x for x in traced if isinstance(x, torch.Tensor))
      shape_env = sym.node.shape_env
      bounds = sym_bounds_manager.SymBoundsManager(
          traced
      ).get_fallback_symbol_bounds()
      mixed_inputs = [None, sym, dyn_x, 0.5, torch.ones(3)]
      bounded_inputs, input_bounds = (
          dynamic_compiler._create_bounded_model_inputs(mixed_inputs, bounds)  # pylint: disable=protected-access
      )
      spec = dynamic_executable.BucketCompilationSpec(
          symbol_bounds=bounds,
          graph_module=graph_module,
          bounded_model_inputs=bounded_inputs,
          model_input_bounds=input_bounds,
      )
      guards_before = len(shape_env.guards)
      for key, use_in_graph in (
          ("in_graph", True),
          ("pad_subgraph", False),
      ):
        exe = dynamic_executable.DynamicTpuCompiledExecutable(
            static_compiler=_FakeStaticCompiler(),
            example_inputs=mixed_inputs,
            bucket_specs=[spec],
            output_sym_shapes=[],
            is_fwd=True,
            view_arg_indices=set(),
            use_pad_real_to_static=use_in_graph,
        )
        exe._backend_device = torch.device("cpu")  # pylint: disable=protected-access
        out[key] = exe
      out["guards_added"] = len(shape_env.guards) - guards_before
      return graph_module

    @torch.compile(
        backend=dynamo_common.aot_autograd(fw_compiler=fw_compiler),
        dynamic=True,
    )
    def fn(x):
      return x + 1

    fn(torch.ones((4, 8)))
    return out["in_graph"], out["pad_subgraph"], out["guards_added"]

  def test_dynamic_executable_input_packing_plan(self):
    exe_in_graph, exe_pad_subgraph, guards_added = (
        self._make_mixed_executables()
    )
    self.assertEqual(guards_added, 0)
    self.assertEqual(exe_in_graph._dynamic_target_indices, {1})  # pylint: disable=protected-access
    self.assertEqual(exe_pad_subgraph._dynamic_target_indices, {1})  # pylint: disable=protected-access
    self.assertEqual(exe_in_graph._static_tensor_map, [(2, 1), (4, 3)])  # pylint: disable=protected-access
    self.assertEmpty(exe_in_graph._dynamic_tensor_map)  # pylint: disable=protected-access
    self.assertEqual(exe_pad_subgraph._static_tensor_map, [(4, 3)])  # pylint: disable=protected-access
    self.assertEqual(exe_pad_subgraph._dynamic_tensor_map, [(0, 1)])  # pylint: disable=protected-access

    meta_dyn = torch.empty((4, 8), device="meta")
    stat_y = torch.ones(3)
    in_graph_inputs = exe_in_graph._get_model_inputs(  # pylint: disable=protected-access
        [None, 4, meta_dyn, 0.5, stat_y]
    )
    self.assertIs(in_graph_inputs[1], meta_dyn)
    self.assertIs(in_graph_inputs[3], stat_y)

    padded_dyn = torch.empty((16, 8), device="meta")
    subgraph_inputs = exe_pad_subgraph._get_model_inputs(  # pylint: disable=protected-access
        [None, 4, meta_dyn, 0.5, stat_y], [padded_dyn]
    )
    self.assertIs(subgraph_inputs[1], padded_dyn)

  @parameterized.named_parameters(
      ("in_graph_pad", True),
      ("pad_subgraph", False),
  )
  def test_dynamic_executable_symint_only_call(
      self, use_pad_real_to_static: bool
  ):
    holder: dict[str, Any] = {}

    def fw_compiler(graph_module, example_inputs):
      traced = list(example_inputs)
      sym = next(x for x in traced if isinstance(x, torch.SymInt))
      bounds = sym_bounds_manager.SymBoundsManager(
          traced
      ).get_fallback_symbol_bounds()
      sym_only_inputs = [sym, torch.ones(3)]
      sym_bounded, sym_input_bounds = (
          dynamic_compiler._create_bounded_model_inputs(sym_only_inputs, bounds)  # pylint: disable=protected-access
      )
      sym_spec = dynamic_executable.BucketCompilationSpec(
          symbol_bounds=bounds,
          graph_module=graph_module,
          bounded_model_inputs=sym_bounded,
          model_input_bounds=sym_input_bounds,
      )
      sym_exe = dynamic_executable.DynamicTpuCompiledExecutable(
          static_compiler=_FakeStaticCompiler(),
          example_inputs=sym_only_inputs,
          bucket_specs=[sym_spec],
          output_sym_shapes=[],
          is_fwd=True,
          view_arg_indices=set(),
          use_pad_real_to_static=use_pad_real_to_static,
      )
      sym_exe._backend_device = torch.device("cpu")  # pylint: disable=protected-access
      holder["sym_exe"] = sym_exe
      return graph_module

    @torch.compile(
        backend=dynamo_common.aot_autograd(fw_compiler=fw_compiler),
        dynamic=True,
    )
    def fn(x):
      return x + 1

    fn(torch.ones((4, 8)))
    (got_out,) = holder["sym_exe"](5, torch.ones(3))
    utils.assert_close(got_out, torch.full((3,), 6.0))

  def test_dynamic_executable_runtime_validation_errors(self):
    exe_in_graph, _, _ = self._make_mixed_executables()
    stat_y = torch.ones(3)
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Internal runtime check.
        ValueError,
        "CPU tensors are not supported in dynamic shapes compilation",
    ):
      exe_in_graph(None, 4, torch.ones((4, 8), device="cpu"), 0.5, stat_y)

    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Internal runtime check.
        NotImplementedError,
        r"Zero-element dynamic input tensor at position 2 \(shape \[0, 8\]\)",
    ):
      exe_in_graph(None, 4, torch.empty((0, 8), device="meta"), 0.5, stat_y)

  @parameterized.named_parameters(
      ("in_tree_google3", None, True),
      ("oss_0_0_50", "0.0.50", False),
      ("oss_0_0_53_1", "0.0.53.1", False),
      ("oss_0_0_54", "0.0.54", True),
      ("oss_0_0_55", "0.0.55", True),
  )
  def test_supports_wide_pad_real_to_static_by_libtpu_version(
      self,
      version: str | None,
      expected: bool,
  ):
    fake_libtpu = (
        None if version is None else types.SimpleNamespace(__version__=version)
    )
    with mock.patch.dict(sys.modules, {"libtpu": fake_libtpu}):
      self.assertEqual(
          dynamic_compiler.supports_wide_pad_real_to_static(), expected
      )

  def test_can_use_pad_real_to_static_across_dtypes_and_versions(self):
    # pylint: disable=protected-access
    seen: dict[str, bool] = {}
    wide_dtypes = (
        torch.int64,
        torch.float64,
        torch.complex64,
        torch.complex128,
    )
    narrow_dtypes = (torch.bfloat16, torch.float32, torch.int32, torch.bool)

    def fw_compiler(graph_module, example_inputs):
      traced = list(example_inputs)
      sym = next(x for x in traced if isinstance(x, torch.SymInt))
      fake_mode = torch._guards.detect_fake_mode(traced)
      with fake_mode:
        dyn_by_dtype = {
            dtype: torch.empty((sym, 4), dtype=dtype)
            for dtype in (*wide_dtypes, *narrow_dtypes)
        }
        static_i64 = torch.empty((2, 4), dtype=torch.int64)

      for version, wide_supported in (
          (None, True),
          ("0.0.53.1", False),
          ("0.0.54", True),
      ):
        fake_libtpu = (
            None
            if version is None
            else types.SimpleNamespace(__version__=version)
        )
        with mock.patch.dict(sys.modules, {"libtpu": fake_libtpu}):
          for dtype in wide_dtypes:
            self.assertEqual(
                dynamic_compiler._can_use_pad_real_to_static(
                    [dyn_by_dtype[dtype]]
                ),
                wide_supported,
            )
          for dtype in narrow_dtypes:
            self.assertTrue(
                dynamic_compiler._can_use_pad_real_to_static(
                    [dyn_by_dtype[dtype]]
                )
            )
          self.assertTrue(
              dynamic_compiler._can_use_pad_real_to_static(
                  [static_i64, sym, 1.0]
              )
          )
      seen["ran"] = True
      return graph_module

    @torch.compile(
        backend=dynamo_common.aot_autograd(fw_compiler=fw_compiler),
        dynamic=True,
    )
    def fn(x):
      return x + 1

    fn(torch.ones((4, 8)))
    self.assertTrue(seen["ran"])

  def _make_gm_with_output(self, out_val: Any) -> torch.fx.GraphModule:
    graph = torch.fx.Graph()
    out_node = graph.placeholder("out")
    out_node.meta["val"] = out_val
    graph.output((out_node,))
    return torch.fx.GraphModule(torch.nn.Module(), graph)

  def _trace_with_dynamic_dim(
      self,
      trace_size: int,
      max_bound: int,
      check_fn: Callable[[Any, Any, Any, Any], None],
  ) -> None:
    seen: dict[str, bool] = {}

    def fw_compiler(graph_module, example_inputs):
      traced = list(example_inputs)
      sym = next(x for x in traced if isinstance(x, torch.SymInt))
      fake_mode = torch._guards.detect_fake_mode(traced)
      bounds = sym_bounds_manager.SymBoundsManager(
          traced
      ).get_fallback_symbol_bounds()
      guards_before = set(sym.node.shape_env.guards)
      check_fn(sym, fake_mode, bounds, graph_module)
      seen["guards_unchanged"] = set(sym.node.shape_env.guards) == guards_before
      return graph_module

    @torch.compile(backend=dynamo_common.aot_autograd(fw_compiler=fw_compiler))
    def fn(x):
      return x + 1

    x = torch.ones(trace_size)
    torch._dynamo.mark_dynamic(x, 0, min=2, max=max_bound)
    fn(x)
    self.assertTrue(seen["guards_unchanged"])

  @parameterized.named_parameters(
      ("1d_chunk_1025", [1025], None, None, 2048 * 4),
      ("1d_exact_2gib", [536870912], None, None, 1 << 31),
      ("zero_dim", [524288, 0], None, None, 0),
      ("compact_2nd_minor_1", [1048576, 1, 128], None, None, 512 * 1024 * 1024),
      (
          "compact_2nd_minor_3_layout",
          [1048576, 3, 128],
          [2, 1, 0],
          None,
          1 << 31,
      ),
      ("tall_narrow_col_major", [4194304, 8], [0, 1], None, 128 * 1024 * 1024),
      ("tall_narrow_row_major", [4194304, 8], [1, 0], None, 1 << 31),
      (
          "device_layout_drops_trace_tile",
          [524288, 128, 5],
          ([0, 2, 1], [[2, 128]], 0),
          None,
          1 << 31,
      ),
      ("empty_first_tile", [524288, 897], ([1, 0], [()], 0), None, 1 << 31),
      ("trace_shape_flip_4x897", [524288, 897], None, (4, 897), 1 << 31),
  )
  def test_max_padded_plane_bytes(
      self,
      shape: list[int],
      layout: Any,
      trace_shape: tuple[int, ...] | None,
      expected: int,
  ):
    self.assertEqual(
        wide_plane_bounds.max_padded_plane_bytes(
            shape, torch.int64, layout, trace_shape
        ),
        expected,
    )

  def test_extract_layout_and_pjrt_default_layout_precedence(self):
    # pylint: disable=protected-access
    plane_bytes = wide_plane_bounds.max_padded_plane_bytes
    extract = wide_plane_bounds._extract_layout
    self.assertEqual(extract(([0, 1], [[8, 128]], 0), 2), ((0, 1), (8, 128)))
    self.assertEqual(extract(([0, 1], [()], 0), 2), ((0, 1), None))
    self.assertEqual(extract((1, 0), 2), ((1, 0), None))
    for bad in (None, [], [0, 0], [0, 1, 2], "invalid"):
      self.assertIsNone(extract(bad, 2))
    self.assertLess(
        plane_bytes([524288, 897], torch.int64, trace_shape=(905, 897)), 1 << 31
    )

    # PJRT get_default_layout takes precedence over CPU fallback, respects
    # bounded_shape's top_tile, and drops top_tile from trace_shape.
    default_layouts = {
        (1048576, 2, 128): ([2, 1, 0], [[4, 128]], 0),
        (524288, 128, 2): ([0, 2, 1], [[2, 128]], 0),
        (524288, 897): ([1, 0], [[-1, 128]], 0),
    }
    with mock.patch.object(
        wide_plane_bounds.tpu_torch_compile,
        "get_default_layout",
        autospec=True,
        side_effect=lambda dtype, shape: default_layouts.get(
            tuple(shape), ([0, 1, 2], [[8, 128]], 0)
        ),
    ):
      self.assertEqual(plane_bytes([1048576, 2, 128], torch.int64), 1 << 31)
      self.assertEqual(
          plane_bytes(
              [524288, 128, 5], torch.int64, trace_shape=(524288, 128, 2)
          ),
          1 << 31,
      )
      self.assertEqual(plane_bytes([524288, 897], torch.int64), 1 << 31)

  @parameterized.named_parameters(
      ("2d_aligned_below_2gib", 4, 524280, lambda s: (s, 1024)),
      ("1d_below_2gib", 4, 524287 * 1024, lambda s: (s,)),
      ("3d_below_2gib", 4, 262136, lambda s: (2, s, 1024)),
      ("compact_2nd_minor_1_512mib", 4, 1048576, lambda s: (s, 1, 128)),
      ("compact_2nd_minor_2_1gib", 4, 1048576, lambda s: (s, 2, 128)),
      ("tall_narrow_min2_trace16", 16, 4194304, lambda s: (s, 8)),
      ("transposed_897_min2_trace905", 905, 524288, lambda s: (s, 897)),
      ("zero_dim_dynamic_tensor", 4, 524288, lambda s: (s, 0)),
  )
  def test_validate_wide_dynamic_plane_bounds_allows_under_2gib(
      self,
      trace_size: int,
      max_bound: int,
      shape_fn: Callable[[torch.SymInt], tuple[int | torch.SymInt, ...]],
  ):
    # pylint: disable=protected-access
    dtypes = (torch.int64, torch.float64, torch.complex64, torch.complex128)

    def check(sym, fake_mode, bounds, _):
      with fake_mode:
        dyn = {d: torch.empty(shape_fn(sym), dtype=d) for d in dtypes}
        static_small = torch.empty((2, 4), dtype=torch.float32)
      small_out_gm = self._make_gm_with_output(static_small)
      for dtype in dtypes:
        dynamic_compiler._validate_wide_dynamic_plane_bounds(
            [dyn[dtype]], small_out_gm, bounds
        )
        dynamic_compiler._validate_wide_dynamic_plane_bounds(
            [static_small], self._make_gm_with_output(dyn[dtype]), bounds
        )

    self._trace_with_dynamic_dim(trace_size, max_bound, check)

  @parameterized.named_parameters(
      ("2d_exact_2gib", 524288, lambda s: (s, 1024)),
      ("2d_minor_tile_2gib", 524288, lambda s: (s, 1017)),
      ("2d_second_minor_tile_2gib", 524287, lambda s: (s, 1024)),
      ("1d_chunk_2gib", 536870000, lambda s: (s,)),
      ("compact_2nd_minor_4_2gib", 1048576, lambda s: (s, 4, 128)),
      ("3d_second_minor_tile_2gib", 58255, lambda s: (9, s, 1024)),
  )
  def test_validate_wide_dynamic_plane_bounds_rejects_over_2gib(
      self,
      max_bound: int,
      shape_fn: Callable[[torch.SymInt], tuple[int | torch.SymInt, ...]],
  ):
    # pylint: disable=protected-access
    def check(sym, fake_mode, bounds, _):
      with fake_mode:
        wide = torch.empty(shape_fn(sym), dtype=torch.int64)
        narrow = torch.empty(shape_fn(sym), dtype=torch.float32)
        static_small = torch.empty((2, 4), dtype=torch.float32)
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Python backend error.
          NotImplementedError, r"Dynamic input tensor.*2 GiB.*dynamic=False"
      ):
        dynamic_compiler._validate_wide_dynamic_plane_bounds(
            [wide], self._make_gm_with_output(static_small), bounds
        )
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Python backend error.
          NotImplementedError, r"Dynamic output tensor.*2 GiB.*dynamic=False"
      ):
        dynamic_compiler._validate_wide_dynamic_plane_bounds(
            [narrow], self._make_gm_with_output(wide), bounds
        )
      dynamic_compiler._validate_wide_dynamic_plane_bounds(
          [narrow], self._make_gm_with_output(narrow), bounds
      )

    self._trace_with_dynamic_dim(4, max_bound, check)

  @parameterized.named_parameters(
      ("traced_4x897_input_flip", 524288, lambda s: (s, 897)),
      ("traced_4x8_input_flip", 4194304, lambda s: (s, 8)),
  )
  def test_validate_wide_dynamic_plane_bounds_traced_input_flip(
      self,
      max_bound: int,
      shape_fn: Callable[[torch.SymInt], tuple[int | torch.SymInt, ...]],
  ):
    # pylint: disable=protected-access
    def check(sym, fake_mode, bounds, _):
      with fake_mode:
        wide = torch.empty(shape_fn(sym), dtype=torch.int64)
        static_small = torch.empty((2, 4), dtype=torch.float32)
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Python backend error.
          NotImplementedError, r"Dynamic input tensor.*2 GiB.*dynamic=False"
      ):
        dynamic_compiler._validate_wide_dynamic_plane_bounds(
            [wide], self._make_gm_with_output(static_small), bounds
        )
      # Outputs use bounded_shape's default layout, which stays < 2 GiB.
      dynamic_compiler._validate_wide_dynamic_plane_bounds(
          [static_small], self._make_gm_with_output(wide), bounds
      )

    self._trace_with_dynamic_dim(4, max_bound, check)

  def test_dynamic_compiler_fence_preserves_layout_and_is_guard_free(self):
    # pylint: disable=protected-access
    seen: dict[str, bool] = {}

    def fw_check(role: str):
      def _compiler(graph_module, example_inputs):
        traced = list(example_inputs)
        sym = next(x for x in traced if isinstance(x, torch.SymInt))
        guards_before = set(sym.node.shape_env.guards)
        dc = dynamic_compiler.DynamicCompiler(num_buckets=2)
        dc.static_compiler = _FakeStaticCompiler()
        cloned = torch.fx.GraphModule(
            graph_module, copy.deepcopy(graph_module.graph)
        )
        cloned.meta = copy.copy(graph_module.meta)
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Python backend error.
            NotImplementedError,
            rf"Dynamic {role} tensor.*\[524288, 1024\].*2147483648 bytes",
        ):
          dc(cloned, list(traced))
        seen[role] = set(sym.node.shape_env.guards) == guards_before
        return graph_module

      return _compiler

    def fw_layout_preserved(graph_module, example_inputs):
      traced = list(example_inputs)
      idx, arg = next(
          (i, a) for i, a in enumerate(traced) if isinstance(a, torch.Tensor)
      )
      arg._tpu_device_layout = ([1, 0], [[8, 128]], 0)

      def replace_without_layout(gm, inputs):
        del gm
        replaced = list(inputs)
        replaced[idx] = replaced[idx].new_empty(replaced[idx].shape)
        return set(), replaced

      dc = dynamic_compiler.DynamicCompiler(num_buckets=1)
      dc.static_compiler = _FakeStaticCompiler()
      with mock.patch.object(
          dynamic_compiler,
          "apply_pre_dynamism_transformations",
          autospec=True,
          side_effect=replace_without_layout,
      ):
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Python backend error.
            NotImplementedError,
            r"Dynamic input tensor.*\[4194304, 8\].*2147483648 bytes",
        ):
          dc(graph_module, list(traced))
      seen["layout_preserved"] = True
      return graph_module

    for fn, backend, shape, dtype, max_b in (
        (
            lambda x: x[:2] + 1,
            fw_check("input"),
            (4, 1024),
            torch.int64,
            524288,
        ),
        (
            lambda x: x.to(torch.int64) + 1,
            fw_check("output"),
            (4, 1024),
            torch.float32,
            524288,
        ),
        (
            lambda x: x[:2] + 1,
            fw_layout_preserved,
            (16, 8),
            torch.int64,
            4194304,
        ),
    ):
      x = torch.zeros(shape, dtype=dtype)
      torch._dynamo.mark_dynamic(x, 0, min=2, max=max_b)
      torch.compile(backend=dynamo_common.aot_autograd(fw_compiler=backend))(
          fn
      )(x)

    self.assertEqual(
        seen, {"input": True, "output": True, "layout_preserved": True}
    )

  def test_dynamic_executable_rejects_runtime_layout_cache_miss_over_2gib(self):
    # pylint: disable=protected-access
    seen: dict[str, bool] = {}

    def fw_compiler(graph_module, example_inputs):
      dc = dynamic_compiler.DynamicCompiler(num_buckets=2, bucket_size=128)
      fake_static = _FakeStaticCompiler()
      fake_static._async_compile = True
      dc.static_compiler = fake_static
      exe = dc(graph_module, list(example_inputs))

      # Bucket 0 ([128, 8]) fits under [1, 0], while lookahead bucket 1
      # ([4194304, 8]) hits 2 GiB and must be skipped. Layout index 0 is the
      # int32 runtime-size placeholder tensor.
      layout_key = ((), (1, 0))
      exe.get_executable(
          layout_key, argument_layouts=[[], [1, 0]], bucket_idx=0
      )
      self.assertIn((0, layout_key), exe._model_executables)
      self.assertNotIn((1, layout_key), exe._model_executables)
      compiles_before = len(fake_static.calls)

      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Python backend error.
          NotImplementedError,
          r"^Dynamic input tensor.*\[4194304, 8\].*2147483648 bytes",
      ):
        exe.get_executable(
            layout_key, argument_layouts=[[], [1, 0]], bucket_idx=1
        )
      self.assertLen(fake_static.calls, compiles_before)
      self.assertNotIn((1, layout_key), exe._model_executables)
      seen["checked"] = True
      return graph_module

    x = torch.zeros((16, 8), dtype=torch.int64)
    torch._dynamo.mark_dynamic(x, 0, min=2, max=4194304)
    torch.compile(backend=dynamo_common.aot_autograd(fw_compiler=fw_compiler))(
        lambda t: t[:2] + 1
    )(x)
    self.assertTrue(seen["checked"])

  def test_view_arg_base_shape_fns_int_evaluation(self):
    """Tests _build_view_arg_base_shape_fns evaluates Max/Min/FloorDiv/Mod."""
    holder: dict[str, Any] = {}

    def fw_compiler(graph_module, example_inputs):
      traced = list(example_inputs)
      sym = next(x for x in traced if isinstance(x, torch.SymInt))
      bounds = sym_bounds_manager.SymBoundsManager(
          traced
      ).get_fallback_symbol_bounds()
      expr_dim = torch.sym_max(torch.sym_min(sym, 12), (sym // 2) + (sym % 3))
      fake_mode = torch._guards.detect_fake_mode(traced)
      with fake_mode:
        view_base = torch.empty((expr_dim, 4), dtype=torch.float32)
      inputs = [sym, view_base]
      bounded_inputs, input_bounds = (
          dynamic_compiler._create_bounded_model_inputs(inputs, bounds)  # pylint: disable=protected-access
      )
      spec = dynamic_executable.BucketCompilationSpec(
          symbol_bounds=bounds,
          graph_module=graph_module,
          bounded_model_inputs=bounded_inputs,
          model_input_bounds=input_bounds,
      )
      exe = dynamic_executable.DynamicTpuCompiledExecutable(
          static_compiler=_FakeStaticCompiler(),
          example_inputs=inputs,
          bucket_specs=[spec],
          output_sym_shapes=[],
          is_fwd=True,
          view_arg_indices={1},
      )
      holder["dim_fns"] = exe._view_arg_base_shape_fns.get(1)  # pylint: disable=protected-access
      return graph_module

    @torch.compile(
        backend=dynamo_common.aot_autograd(fw_compiler=fw_compiler),
        dynamic=True,
    )
    def fn(x):
      return x + 1

    fn(torch.ones((6, 4)))
    dim_fns = holder["dim_fns"]
    self.assertIsNotNone(dim_fns)
    self.assertEqual([fn([6, None]) for fn in dim_fns], [6, 4])
    self.assertEqual([fn([15, None]) for fn in dim_fns], [12, 4])
    self.assertEqual([fn([26, None]) for fn in dim_fns], [15, 4])

  def test_normalize_saved_tpu_bw_inputs_preserves_metadata(self):
    """Tests _normalize_saved_tpu_bw_inputs preserves TPU/pinned attrs."""
    fake_mode = fake_tensor_lib.FakeTensorMode()
    layout_marker = object()
    with fake_mode:
      base = torch.empty((6, 4), dtype=torch.float32)
      saved_view = base[2:]
      example_inp = base[2:].clone()
      # pylint: disable=protected-access
      example_inp._is_pinned_host = True
      example_inp._tpu_device_layout = layout_marker
      # pylint: enable=protected-access

    graph = torch.fx.Graph()
    saved_ph = graph.placeholder("saved_view")
    saved_ph.meta["val"] = saved_view
    # pylint: disable=protected-access
    saved_ph.meta["tensor_meta"] = shape_prop._extract_tensor_metadata(
        saved_view
    )
    # pylint: enable=protected-access
    graph.output(saved_ph)
    gm = torch.fx.GraphModule({}, graph)

    sc = split_compiler.SplitCompiler(_FakeStaticCompiler())
    # pylint: disable=protected-access
    sc._fw_output_is_tpu_materialized = [True]
    tracing_ctx = types.SimpleNamespace(
        fw_metadata=types.SimpleNamespace(
            num_symints_saved_for_bw=0,
            num_tensors_saved_with_no_vc_check=0,
            tensors_saved_for_backwards_slice=slice(0, 1),
        )
    )
    normalized = sc._normalize_saved_tpu_bw_inputs(
        gm,
        [example_inp],
        fake_tensor_lib.FakeTensorMode(),
        tracing_ctx,
        False,
    )
    # pylint: enable=protected-access

    self.assertLen(normalized, 1)
    norm_tensor = normalized[0]
    self.assertIs(norm_tensor, saved_ph.meta["val"])
    self.assertEqual(norm_tensor.storage_offset(), 0)
    self.assertTrue(norm_tensor.is_contiguous())
    self.assertTrue(getattr(norm_tensor, "_is_pinned_host", False))
    self.assertIs(
        getattr(norm_tensor, "_tpu_device_layout", None), layout_marker
    )
    self.assertEqual(saved_ph.meta["tensor_meta"].shape, saved_view.shape)

  @parameterized.named_parameters(
      (
          "transposed",
          lambda dyn_tensor: dyn_tensor[-2:].t(),
          (6, 4),
          (4, 2),
          (1, 4),
          8,
      ),
      (
          "strided_non_dense",
          lambda dyn_tensor: dyn_tensor[-2:, ::2],
          (6, 6),
          (2, 3),
          (6, 2),
          11,
      ),
      (
          "broadcast_expand",
          lambda dyn_tensor: dyn_tensor[-1].expand(2, 4),
          (6, 4),
          (2, 4),
          (0, 1),
          4,
      ),
  )
  def test_normalize_saved_tpu_bw_inputs_preserves_concrete_strides(
      self,
      make_view_fn: Callable[[torch.Tensor], torch.Tensor],
      input_shape: tuple[int, int],
      expected_shape: tuple[int, int],
      expected_stride: tuple[int, int],
      expected_storage_numel: int,
  ):
    """Tests static-shaped concrete-stride dynamic-offset views keep strides."""
    tracing_ctx = types.SimpleNamespace(
        fw_metadata=types.SimpleNamespace(
            num_symints_saved_for_bw=0,
            num_tensors_saved_with_no_vc_check=0,
            tensors_saved_for_backwards_slice=slice(0, 1),
        )
    )
    view_holder: dict[str, Any] = {}

    def view_fw_compiler(graph_module, example_inputs):
      traced = list(example_inputs)
      dyn_tensor = next(x for x in traced if isinstance(x, torch.Tensor))
      dyn_fake_mode = torch._guards.detect_fake_mode(traced)
      with dyn_fake_mode:
        saved_view = make_view_fn(dyn_tensor)
      bw_graph = torch.fx.Graph()
      t_ph = bw_graph.placeholder("saved_view")
      t_ph.meta["val"] = saved_view
      # pylint: disable=protected-access
      t_ph.meta["tensor_meta"] = shape_prop._extract_tensor_metadata(saved_view)
      bw_graph.output(t_ph)
      bw_gm = torch.fx.GraphModule({}, bw_graph)
      bw_splitter = split_compiler.SplitCompiler(_FakeStaticCompiler())
      bw_splitter._fw_output_is_tpu_materialized = [True]
      norm_list = bw_splitter._normalize_saved_tpu_bw_inputs(
          bw_gm,
          [saved_view],
          dyn_fake_mode,
          tracing_ctx,
          False,
      )
      # pylint: enable=protected-access
      view_holder["orig_offset"] = saved_view.storage_offset()
      view_holder["norm"] = norm_list[0]
      view_holder["ph_val"] = t_ph.meta["val"]
      view_holder["ph_meta"] = t_ph.meta["tensor_meta"]
      return graph_module

    torch._dynamo.reset()

    @torch.compile(
        backend=dynamo_common.aot_autograd(fw_compiler=view_fw_compiler),
        dynamic=None,
    )
    def trace_dyn(x):
      return x + 1

    dyn_input = torch.ones(input_shape, dtype=torch.float32)
    torch._dynamo.mark_dynamic(dyn_input, 0, min=4, max=16)
    trace_dyn(dyn_input)

    self.assertIsInstance(view_holder["orig_offset"], torch.SymInt)
    norm_view = view_holder["norm"]
    self.assertIs(norm_view, view_holder["ph_val"])
    self.assertEqual(tuple(norm_view.shape), expected_shape)
    self.assertEqual(tuple(norm_view.stride()), expected_stride)
    self.assertEqual(norm_view.storage_offset(), 0)
    self.assertEqual(
        norm_view.untyped_storage().nbytes() // norm_view.element_size(),
        expected_storage_numel,
    )
    self.assertEqual(view_holder["ph_meta"].stride, expected_stride)


if __name__ == "__main__":
  absltest.main()
