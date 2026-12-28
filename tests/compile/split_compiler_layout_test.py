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

"""CPU-only unit tests for dynamic output layout alignment in SplitCompiler."""

from collections.abc import Callable, Mapping, Sequence
import copy
import dataclasses
import operator
import sys
import types
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch import _guards
from torch import fx
from torch._dynamo import source
from torch._functorch import config as functorch_config
from torch._inductor import utils as inductor_utils
from torch._subclasses import fake_tensor
from torch.fx.experimental import symbolic_shapes
from torch.fx.passes import shape_prop
from torch.utils import _pytree as pytree
from torch_tpu import _loader
from torch_tpu._internal.compile import compiler
from torch_tpu._internal.compile import split_compiler
from torch_tpu._internal.compile import torch_tpu_compiled_executable
from torch_tpu._internal.compile import tpu_torch_compile
from torch_tpu._internal.compile.dynamic import dynamic_compiler
from torch_tpu._internal.distributed import collective_ops
from torch_tpu._internal.distributed import handshake
from torch_tpu._internal.utils import test_utils
from tests import seed_test_utils

aten = torch.ops.aten


@dataclasses.dataclass(frozen=True)
class _RecordedCall:
  """Snapshot of a single submodule compilation call.

  Attributes:
    targets: `call_function` targets present in the submodule graph.
    placeholder_vals: `meta["val"]` entries for the submodule's placeholders.
    placeholder_metas: Shallow copies of placeholder `meta["tensor_meta"]`.
    example_inputs: Example inputs passed to the base compiler.
  """

  targets: Sequence[Any]
  placeholder_vals: Sequence[Any]
  placeholder_metas: Sequence[Any]
  example_inputs: Sequence[Any]


class _FakeCompiledArtifact(torch_tpu_compiled_executable.CompiledArtifact):
  """Minimal `CompiledArtifact` stub for CPU-only `SplitCompiler` tests."""

  def __init__(
      self,
      recorded: _RecordedCall | None = None,
      dynamic_output_mask: Sequence[bool] | None = None,
  ):
    super().__init__()
    self.recorded = recorded
    self._dynamic_output_mask = (
        None if dynamic_output_mask is None else tuple(dynamic_output_mask)
    )

  @property
  def dynamic_output_mask(self) -> Sequence[bool] | None:
    return self._dynamic_output_mask

  def __call__(self, *args: Any, **kwargs: Any) -> Any:
    del kwargs
    return args

  def __reduce__(self) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    return _FakeCompiledArtifact, ()


class _RecordingCompiler(compiler.Compiler):
  """Fake base compiler that records compiled submodules and example inputs."""

  def __init__(
      self,
      dynamic_output_masks: Sequence[Sequence[bool] | None] | None = None,
  ):
    super().__init__()
    self.calls: list[_RecordedCall] = []
    self._dynamic_output_masks = dynamic_output_masks

  def __call__(
      self,
      graph_module: fx.GraphModule,
      example_inputs: Sequence[inductor_utils.InputType],
      is_fwd: bool = True,
      module_name: str | None = None,
  ) -> _FakeCompiledArtifact:
    del is_fwd, module_name
    placeholders = graph_module.graph.find_nodes(op="placeholder", sort=True)
    recorded = _RecordedCall(
        targets=[
            node.target
            for node in graph_module.graph.nodes
            if node.op == "call_function"
        ],
        placeholder_vals=[
            placeholder.meta.get("val") for placeholder in placeholders
        ],
        placeholder_metas=[
            copy.copy(placeholder.meta.get("tensor_meta"))
            for placeholder in placeholders
        ],
        example_inputs=list(example_inputs),
    )
    call_idx = len(self.calls)
    self.calls.append(recorded)
    if self._dynamic_output_masks is not None:
      mask = self._dynamic_output_masks[call_idx]
    else:
      fake_mode = next(
          (
              mode
              for arg in example_inputs
              if (mode := fake_tensor.maybe_get_fake_mode(arg)) is not None
          ),
          None,
      )
      if fake_mode is None:
        mask = None
      else:
        with fake_mode:
          fake_out = graph_module(*example_inputs)
        mask = tuple(
            isinstance(leaf, torch.Tensor)
            and any(isinstance(dim, torch.SymInt) for dim in leaf.shape)
            for leaf in pytree.tree_leaves(fake_out)
        )
    return _FakeCompiledArtifact(recorded, dynamic_output_mask=mask)


def _make_fake_mode_and_symint(
    name: str = "s0", hint: int = 6
) -> tuple[fake_tensor.FakeTensorMode, torch.SymInt]:
  shape_env = symbolic_shapes.ShapeEnv()
  sym = shape_env.create_symintnode(
      shape_env.create_symbol(
          hint,
          source.ConstantSource(name),
          dynamic_dim=symbolic_shapes.DimDynamic.DYNAMIC,
      ),
      hint=hint,
  )
  if not isinstance(sym, torch.SymInt):
    raise TypeError(f"Expected torch.SymInt for {name!r}, got {type(sym)}")
  return fake_tensor.FakeTensorMode(shape_env=shape_env), sym


def _make_fw_metadata(
    *,
    num_symints_saved_for_bw: int = 0,
    tensors_saved_for_backwards_slice: slice = slice(0, 1),
    tokens: Mapping[str, torch.Tensor] | None = None,
) -> types.SimpleNamespace:
  return types.SimpleNamespace(
      num_symints_saved_for_bw=num_symints_saved_for_bw,
      num_opaque_objects_saved_for_bw=0,
      num_tensors_saved_with_no_vc_check=0,
      tensors_saved_for_backwards_slice=tensors_saved_for_backwards_slice,
      tokens={} if tokens is None else tokens,
  )


def _make_tensor_meta(
    tensor: torch.Tensor,
    *,
    stride: tuple[int, ...] | None = None,
    memory_format: torch.memory_format | None = None,
    qparams: Mapping[str, Any] | None = None,
) -> shape_prop.TensorMetadata:
  return shape_prop.TensorMetadata(
      shape=tensor.shape,
      dtype=tensor.dtype,
      requires_grad=tensor.requires_grad,
      stride=tensor.stride() if stride is None else stride,
      memory_format=memory_format,
      is_quantized=False,
      qparams={} if qparams is None else dict(qparams),
  )


def _make_cpu_copy_submod() -> fx.GraphModule:
  graph = fx.Graph()
  inp = graph.placeholder("y")
  graph.output(
      graph.call_function(
          aten._to_copy.default, (inp,), {"device": torch.device("cpu")}
      )
  )
  return fx.GraphModule(torch.nn.Module(), graph)


def _make_transpose_submod() -> fx.GraphModule:
  graph = fx.Graph()
  graph.output(
      graph.call_function(aten.transpose.int, (graph.placeholder("x"), 0, 1))
  )
  return fx.GraphModule(torch.nn.Module(), graph)


def _make_transpose_view_submod(
    placeholder_val: torch.Tensor,
    *,
    tensor_meta: shape_prop.TensorMetadata | None = None,
) -> fx.GraphModule:
  graph = fx.Graph()
  inp = graph.placeholder("z")
  inp.meta["val"] = placeholder_val
  if tensor_meta is not None:
    inp.meta["tensor_meta"] = tensor_meta
  transposed = graph.call_function(aten.transpose.int, (inp, 0, 1))
  graph.output(graph.call_function(aten.view.default, (transposed, [-1])))
  return fx.GraphModule(torch.nn.Module(), graph)


class SplitCompilerLayoutTest(seed_test_utils.RepeatableTest):

  @classmethod
  def setUpClass(cls) -> None:
    super().setUpClass()
    # Register the "tpu" PrivateUse1 device name on CPU-only test runners.
    _loader._init_device("tpu")  # pylint: disable=protected-access  # INIT_DEVICE_OK=CPU runner

  def test_submod_compiler_restrides_dynamic_tpu_output_for_downstream_submod(
      self,
  ):
    fake_mode, s0 = _make_fake_mode_and_symint()
    with fake_mode:
      x = torch.empty((s0, 4), device="tpu")
      y_transposed = x.transpose(0, 1)

    sub0 = _make_transpose_submod()
    sub1 = _make_transpose_view_submod(
        y_transposed, tensor_meta=_make_tensor_meta(y_transposed)
    )

    parent_g = fx.Graph()
    p_x = parent_g.placeholder("x")
    p_y = parent_g.call_module("submod_0", (p_x,))
    p_out = parent_g.call_module("submod_1", (p_y,))
    parent_g.output(p_out)
    parent = fx.GraphModule({"submod_0": sub0, "submod_1": sub1}, parent_g)

    rec = _RecordingCompiler()
    interp = split_compiler._SubmodCompiler(  # pylint: disable=protected-access
        parent, rec.__call__, fake_mode, base_module_name="mod"
    )
    interp.run(x)

    self.assertLen(rec.calls, 2)
    self.assertIsNotNone(parent.compiled_submod_0.submod.recorded)
    sub1_call = parent.compiled_submod_1.submod.recorded
    sub1_arg = sub1_call.example_inputs[0]
    self.assertTrue(
        symbolic_shapes.statically_known_true(sub1_arg.stride()[0] == s0)
    )
    self.assertEqual(sub1_arg.stride()[1], 1)
    self.assertEqual(sub1_arg.storage_offset(), 0)
    self.assertIs(sub1_call.placeholder_vals[0], sub1_arg)
    self.assertTrue(
        symbolic_shapes.statically_known_true(
            sub1_call.placeholder_metas[0].stride[0] == s0
        )
    )
    self.assertEqual(sub1_call.placeholder_metas[0].stride[1], 1)
    self.assertEqual(
        sub1_call.placeholder_metas[0].memory_format, torch.contiguous_format
    )
    self.assertEqual(
        sub1_call.targets, [aten.transpose.int, aten.reshape.default]
    )

  def test_submod_compiler_restrides_concretized_symint_when_mask_true(self):
    fake_mode, s0 = _make_fake_mode_and_symint(hint=6)
    with fake_mode:
      x = torch.empty((s0, 4), device="tpu")
      y_transposed = x.transpose(0, 1)
    self.assertTrue(bool(s0 == 6))
    self.assertIsInstance(y_transposed.shape[1], torch.SymInt)
    self.assertFalse(symbolic_shapes.has_free_symbols(y_transposed.shape))

    parent_g = fx.Graph()
    p_y = parent_g.call_module("submod_0", (parent_g.placeholder("x"),))
    parent_g.output(parent_g.call_module("submod_1", (p_y,)))
    parent = fx.GraphModule(
        {
            "submod_0": _make_transpose_submod(),
            "submod_1": _make_transpose_view_submod(y_transposed),
        },
        parent_g,
    )

    rec = _RecordingCompiler(dynamic_output_masks=[(True,), (True,)])
    interp = split_compiler._SubmodCompiler(  # pylint: disable=protected-access
        parent, rec.__call__, fake_mode
    )
    interp.run(x)

    sub1_call = parent.compiled_submod_1.submod.recorded
    sub1_arg = sub1_call.example_inputs[0]
    self.assertIn(id(sub1_arg), interp.dynamic_tpu_outputs)
    self.assertTrue(
        symbolic_shapes.statically_known_true(sub1_arg.stride()[0] == 6)
    )
    self.assertEqual(sub1_arg.stride()[1], 1)
    self.assertEqual(sub1_arg.storage_offset(), 0)
    self.assertEqual(
        sub1_call.targets, [aten.transpose.int, aten.reshape.default]
    )

  @parameterized.named_parameters(
      dict(testcase_name="static_compiler_none", mask=None),
      dict(testcase_name="folded_passthrough_false", mask=(False,)),
  )
  def test_submod_compiler_skips_concretized_symint_when_mask_not_dynamic(
      self, mask: Sequence[bool] | None
  ):
    fake_mode, s0 = _make_fake_mode_and_symint(hint=6)
    with fake_mode:
      x = torch.empty((s0, 4), device="tpu")
      y_transposed = x.transpose(0, 1)
    self.assertTrue(bool(s0 == 6))
    self.assertIsInstance(y_transposed.shape[1], torch.SymInt)
    self.assertFalse(symbolic_shapes.has_free_symbols(y_transposed.shape))

    parent_g = fx.Graph()
    p_y = parent_g.call_module("submod_0", (parent_g.placeholder("x"),))
    parent_g.output(parent_g.call_module("submod_1", (p_y,)))
    parent = fx.GraphModule(
        {
            "submod_0": _make_transpose_submod(),
            "submod_1": _make_transpose_view_submod(y_transposed),
        },
        parent_g,
    )

    rec = _RecordingCompiler(dynamic_output_masks=[mask, None])
    interp = split_compiler._SubmodCompiler(  # pylint: disable=protected-access
        parent, rec.__call__, fake_mode
    )
    interp.run(x)

    sub1_call = parent.compiled_submod_1.submod.recorded
    self.assertEmpty(interp.dynamic_tpu_outputs)
    self.assertEqual(sub1_call.example_inputs[0].stride(), (1, 4))
    self.assertEqual(sub1_call.targets, [aten.transpose.int, aten.view.default])

  def test_submod_compiler_propagates_stride_change_when_mask_is_none(self):
    fake_mode, s0 = _make_fake_mode_and_symint(hint=6)
    with fake_mode:
      x = torch.empty((s0, 4), device="tpu")
      y_transposed = x.transpose(0, 1)
    self.assertTrue(bool(s0 == 6))

    g_alias = fx.Graph()
    g_alias.output(
        g_alias.call_function(aten.alias.default, (g_alias.placeholder("y"),))
    )
    parent_g = fx.Graph()
    p0 = parent_g.call_module("submod_0", (parent_g.placeholder("x"),))
    p1 = parent_g.call_module("submod_1", (p0,))
    parent_g.output(parent_g.call_module("submod_2", (p1,)))
    parent = fx.GraphModule(
        {
            "submod_0": _make_transpose_submod(),
            "submod_1": fx.GraphModule(torch.nn.Module(), g_alias),
            "submod_2": _make_transpose_view_submod(y_transposed),
        },
        parent_g,
    )

    rec = _RecordingCompiler(dynamic_output_masks=[(True,), None, None])
    interp = split_compiler._SubmodCompiler(  # pylint: disable=protected-access
        parent, rec.__call__, fake_mode
    )
    interp.run(x)

    sub2_call = parent.compiled_submod_2.submod.recorded
    sub2_arg = sub2_call.example_inputs[0]
    self.assertIs(sub2_call.placeholder_vals[0], sub2_arg)
    self.assertNotIn(id(sub2_arg), interp.dynamic_tpu_outputs)
    self.assertEqual(
        sub2_call.targets, [aten.transpose.int, aten.reshape.default]
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="symbolic_stride",
          hint=8,
          build_slice=lambda graph, inp: graph.call_function(
              aten.slice.Tensor, (inp, 1, 2, 6)
          ),
          expected_shape=(4, 4),
          expected_stride=(4, 1),
          stale_stride=(1, 4),
          make_runtime_view=lambda: torch.arange(32.0).reshape(4, 8)[:, 2:6],
      ),
      dict(
          testcase_name="symbolic_stride_boundary_hint",
          hint=4,
          build_slice=lambda graph, inp: graph.call_function(
              aten.slice.Tensor, (inp, 1, 0, 4)
          ),
          expected_shape=(4, 4),
          expected_stride=(4, 1),
          stale_stride=(1, 4),
          make_runtime_view=lambda: torch.arange(32.0).reshape(4, 8)[:, 0:4],
      ),
      dict(
          testcase_name="symbolic_stride_transposed",
          hint=8,
          build_slice=lambda graph, inp: graph.call_function(
              aten.transpose.int,
              (graph.call_function(aten.slice.Tensor, (inp, 1, 2, 6)), 0, 1),
          ),
          expected_shape=(4, 4),
          expected_stride=(4, 1),
          stale_stride=(1, 4),
          make_runtime_view=lambda: (
              torch.arange(32.0).reshape(4, 8)[:, 2:6].transpose(0, 1)
          ),
      ),
      dict(
          testcase_name="symbolic_offset",
          hint=8,
          # Transpose after slicing so `preserve_format` would keep stride
          # `(1, 2)` and only the `storage_offset()` check forces `(2, 1)`.
          build_slice=lambda graph, inp: graph.call_function(
              aten.transpose.int,
              (
                  graph.call_function(
                      aten.view.default,
                      (
                          graph.call_function(
                              aten.slice.Tensor,
                              (
                                  graph.call_function(
                                      aten.select.int, (inp, 0, 1)
                                  ),
                                  0,
                                  0,
                                  4,
                              ),
                          ),
                          [2, 2],
                      ),
                  ),
                  0,
                  1,
              ),
          ),
          expected_shape=(2, 2),
          expected_stride=(2, 1),
          stale_stride=(1, 2),
          make_runtime_view=lambda: (
              torch.arange(12.0)[4:8].view(2, 2).transpose(0, 1)
          ),
      ),
  )
  def test_submod_compiler_normalizes_static_shape_symbolic_layout(
      self,
      hint: int,
      build_slice: Callable[[fx.Graph, fx.Node], fx.Node],
      expected_shape: tuple[int, ...],
      expected_stride: tuple[int, ...],
      stale_stride: tuple[int, ...],
      make_runtime_view: Callable[[], torch.Tensor],
  ):
    fake_mode, s0 = _make_fake_mode_and_symint(hint=hint)
    shape_env = fake_mode.shape_env
    self.assertIsNotNone(shape_env)
    # Keep `s0` symbolic while ensuring the static slice fits without clamping.
    self.assertTrue(bool(s0 >= hint))
    self.assertTrue(symbolic_shapes.has_free_symbols(s0))
    with fake_mode:
      x = torch.empty((s0, 4), device="tpu", requires_grad=True)
      stale_static = torch.empty(expected_shape, device="tpu")

    g_slice = fx.Graph()
    g_slice.output(build_slice(g_slice, g_slice.placeholder("y")))
    sub1 = fx.GraphModule(torch.nn.Module(), g_slice)

    g_consumer = fx.Graph()
    c_in = g_consumer.placeholder("s")
    c_in.meta["val"] = stale_static
    c_in.meta["tensor_meta"] = _make_tensor_meta(
        stale_static, stride=stale_stride
    )
    g_consumer.output(g_consumer.call_function(aten.view.default, (c_in, [-1])))
    sub2 = fx.GraphModule(torch.nn.Module(), g_consumer)

    parent_g = fx.Graph()
    p0 = parent_g.call_module("submod_0", (parent_g.placeholder("x"),))
    p1 = parent_g.call_module("submod_1", (p0,))
    parent_g.output(parent_g.call_module("submod_2", (p1,)))
    parent = fx.GraphModule(
        {
            "submod_0": _make_transpose_submod(),
            "submod_1": sub1,
            "submod_2": sub2,
        },
        parent_g,
    )

    rec = _RecordingCompiler(dynamic_output_masks=[(True,), (False,), (False,)])
    interp = split_compiler._SubmodCompiler(  # pylint: disable=protected-access
        parent, rec.__call__, fake_mode
    )
    guards_before = len(shape_env.guards)
    interp.run(x)

    self.assertLen(shape_env.guards, guards_before)
    sub2_call = parent.compiled_submod_2.submod.recorded
    sub2_arg = sub2_call.example_inputs[0]
    self.assertTrue(sub2_arg.requires_grad)
    self.assertEqual(tuple(sub2_arg.shape), expected_shape)
    self.assertFalse(symbolic_shapes.has_free_symbols(sub2_arg))
    self.assertEqual(sub2_arg.stride(), expected_stride)
    self.assertEqual(sub2_arg.storage_offset(), 0)
    self.assertIs(sub2_call.placeholder_vals[0], sub2_arg)
    self.assertEqual(sub2_call.placeholder_metas[0].stride, expected_stride)
    self.assertEqual(
        sub2_call.placeholder_metas[0].memory_format, torch.contiguous_format
    )
    self.assertEqual(
        parent.compiled_submod_2.eager_tpu_arg_layouts,
        ((0, expected_stride, None),),
    )
    self.assertEqual(sub2_call.targets, [aten.reshape.default])

    runtime_view = make_runtime_view()
    runtime_contiguous = runtime_view.clone(
        memory_format=torch.contiguous_format
    )
    self.assertIs(
        parent.compiled_submod_2(runtime_contiguous), runtime_contiguous
    )
    coerced = parent.compiled_submod_2(runtime_view)
    self.assertEqual(coerced.stride(), expected_stride)
    self.assertEqual(coerced.storage_offset(), 0)
    test_utils.assert_close(coerced, runtime_view)

  def test_submod_compiler_normalizes_concretized_shape_symbolic_stride(self):
    fake_mode, s0 = _make_fake_mode_and_symint(name="s0", hint=8)
    shape_env = fake_mode.shape_env
    self.assertIsNotNone(shape_env)
    s1 = shape_env.create_symintnode(
        shape_env.create_symbol(
            4,
            source.ConstantSource("s1"),
            dynamic_dim=symbolic_shapes.DimDynamic.DYNAMIC,
        ),
        hint=4,
    )
    self.assertTrue(bool(s0 >= 8))
    self.assertTrue(bool(s1 <= 4))
    with fake_mode:
      # Build the slice before concretizing `s1` so `shape[1]` stays a
      # 0-free-symbol `torch.SymInt` while `stride[0]` stays symbolic (`s0`).
      y_view = torch.empty((4, s0), device="tpu")[:, :s1]
      stale_static = torch.empty((4, 4), device="tpu")
    self.assertTrue(bool(s1 == 4))
    self.assertIsInstance(y_view.shape[1], torch.SymInt)
    self.assertFalse(symbolic_shapes.has_free_symbols(y_view.shape))
    self.assertTrue(symbolic_shapes.has_free_symbols(y_view.stride()))

    g_consumer = fx.Graph()
    c_in = g_consumer.placeholder("s")
    c_in.meta["val"] = stale_static
    g_consumer.output(g_consumer.call_function(aten.view.default, (c_in, [-1])))

    parent_g = fx.Graph()
    parent_g.output(
        parent_g.call_module("submod_0", (parent_g.placeholder("s"),))
    )
    parent = fx.GraphModule(
        {"submod_0": fx.GraphModule(torch.nn.Module(), g_consumer)},
        parent_g,
    )

    rec = _RecordingCompiler(dynamic_output_masks=[(False,)])
    interp = split_compiler._SubmodCompiler(  # pylint: disable=protected-access
        parent, rec.__call__, fake_mode, stride_changed_tensors=[y_view]
    )
    guards_before = len(shape_env.guards)
    interp.run(y_view)

    self.assertLen(shape_env.guards, guards_before)
    sub_arg = parent.compiled_submod_0.submod.recorded.example_inputs[0]
    self.assertFalse(symbolic_shapes.has_free_symbols(sub_arg))
    self.assertFalse(
        any(isinstance(dim, torch.SymInt) for dim in sub_arg.shape)
    )
    self.assertEqual(sub_arg.stride(), (4, 1))
    self.assertEqual(sub_arg.storage_offset(), 0)
    self.assertEqual(
        parent.compiled_submod_0.eager_tpu_arg_layouts, ((0, (4, 1), None),)
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="transposed_drops_device_layout",
          make_view=lambda s0: (
              torch.empty((4, s0), device="tpu").transpose(0, 1)[:4, :]
          ),
          sym_stride_dim=1,
          attr_name="_tpu_device_layout",
          attr_value=([1, 0], [[8, 128]], 0),
          expected_layout=None,
          expect_pinned=False,
      ),
      dict(
          testcase_name="contiguous_preserves_device_layout",
          make_view=lambda s0: torch.empty((4, s0), device="tpu"),
          sym_stride_dim=0,
          attr_name="_tpu_device_layout",
          attr_value=([1, 0], [[8, 128]], 0),
          expected_layout=([1, 0], [[8, 128]], 0),
          expect_pinned=False,
      ),
      dict(
          testcase_name="transposed_preserves_pinned_host",
          make_view=lambda s0: (
              torch.empty((4, s0), device="tpu").transpose(0, 1)[:4, :]
          ),
          sym_stride_dim=1,
          attr_name="_is_pinned_host",
          attr_value=True,
          expected_layout=None,
          expect_pinned=True,
      ),
      dict(
          testcase_name="contiguous_preserves_pinned_host",
          make_view=lambda s0: torch.empty((4, s0), device="tpu"),
          sym_stride_dim=0,
          attr_name="_is_pinned_host",
          attr_value=True,
          expected_layout=None,
          expect_pinned=True,
      ),
  )
  def test_submod_compiler_normalizes_concretized_symbolic_stride(
      self,
      make_view: Callable[[torch.SymInt], torch.Tensor],
      sym_stride_dim: int,
      attr_name: str,
      attr_value: object,
      expected_layout: (
          tuple[Sequence[int], Sequence[Sequence[int]], int] | None
      ),
      expect_pinned: bool,
  ):
    fake_mode, s0 = _make_fake_mode_and_symint(hint=4)
    shape_env = fake_mode.shape_env
    self.assertIsNotNone(shape_env)
    self.assertTrue(bool(s0 >= 4))
    with fake_mode:
      # Build the tensor before concretizing `s0` so the stride stays a
      # 0-free-symbol `torch.SymInt` (mirroring mid-traversal concretization).
      y_view = make_view(s0)
      stale_val = torch.empty((4, 4), device="tpu")
    setattr(y_view, attr_name, attr_value)
    self.assertTrue(bool(s0 == 4))
    self.assertFalse(symbolic_shapes.has_free_symbols(y_view.shape))
    self.assertIsInstance(y_view.stride()[sym_stride_dim], torch.SymInt)
    self.assertFalse(symbolic_shapes.has_free_symbols(y_view.stride()))

    parent_g = fx.Graph()
    parent_g.output(
        parent_g.call_module("submod_0", (parent_g.placeholder("inp"),))
    )
    parent = fx.GraphModule(
        {"submod_0": _make_transpose_view_submod(stale_val)}, parent_g
    )

    rec = _RecordingCompiler(dynamic_output_masks=[(False,)])
    interp = split_compiler._SubmodCompiler(  # pylint: disable=protected-access
        parent,
        rec.__call__,
        fake_mode,
        stride_changed_tensors=[y_view],
    )
    guards_before = len(shape_env.guards)
    interp.run(y_view)

    compiled_sub0 = parent.compiled_submod_0
    self.assertEqual(compiled_sub0.eager_tpu_arg_layouts, ((0, (4, 1), None),))
    sub0_call = compiled_sub0.submod.recorded
    sub0_arg = sub0_call.example_inputs[0]
    self.assertEqual(sub0_arg.stride(), (4, 1))
    self.assertFalse(
        any(isinstance(stride, torch.SymInt) for stride in sub0_arg.stride())
    )
    self.assertEqual(sub0_arg.storage_offset(), 0)
    self.assertIs(sub0_call.placeholder_vals[0], sub0_arg)
    self.assertEqual(
        getattr(sub0_arg, "_tpu_device_layout", None), expected_layout
    )
    self.assertEqual(compiler.is_pinned_host_tensor(sub0_arg), expect_pinned)
    self.assertLen(shape_env.guards, guards_before)

  def test_submod_compiler_coerces_static_symbolic_layout_through_cpu(self):
    fake_mode, s0 = _make_fake_mode_and_symint(hint=8)
    self.assertTrue(bool(s0 >= 8))
    with fake_mode:
      x = torch.empty((s0, 4), device="tpu")
      stale_cpu = torch.empty((4, 4), device="cpu")

    # `y` is restrided to `(s0, 1)`, so `y.t()[2:6, :]` has static shape
    # `(4, 4)` and un-lowered symbolic stride `(1, s0)`.
    g_slice = fx.Graph()
    y_t = g_slice.call_function(
        aten.transpose.int, (g_slice.placeholder("y"), 0, 1)
    )
    g_slice.output(g_slice.call_function(aten.slice.Tensor, (y_t, 0, 2, 6)))

    g_cpu = fx.Graph()
    copied = g_cpu.call_function(
        aten._to_copy.default,
        (g_cpu.placeholder("s"),),
        {"device": torch.device("cpu")},
    )
    g_cpu.output(g_cpu.call_function(aten.add.Tensor, (copied, 1.0)))

    parent_g = fx.Graph()
    p0 = parent_g.call_module("submod_0", (parent_g.placeholder("x"),))
    p1 = parent_g.call_module("submod_1", (p0,))
    p2 = parent_g.call_module("submod_2", (p1,))
    parent_g.output(parent_g.call_module("submod_3", (p2,)))
    parent = fx.GraphModule(
        {
            "submod_0": _make_transpose_submod(),
            "submod_1": fx.GraphModule(torch.nn.Module(), g_slice),
            "submod_2": fx.GraphModule(torch.nn.Module(), g_cpu),
            "submod_3": _make_transpose_view_submod(stale_cpu),
        },
        parent_g,
    )

    rec = _RecordingCompiler(dynamic_output_masks=[(True,), (False,), (False,)])
    interp = split_compiler._SubmodCompiler(  # pylint: disable=protected-access
        parent,
        rec.__call__,
        fake_mode,
        cpu_submods=frozenset({"submod_2"}),
    )
    interp.run(x)

    sub3_arg = parent.compiled_submod_3.submod.recorded.example_inputs[0]
    self.assertFalse(symbolic_shapes.has_free_symbols(sub3_arg))
    self.assertEqual(sub3_arg.stride(), (1, 4))
    self.assertEqual(
        parent.compiled_submod_3.eager_tpu_arg_layouts,
        ((0, (1, 4), None),),
    )

  def test_submod_compiler_coerces_unmasked_static_output_only(self):
    fake_mode, s0 = _make_fake_mode_and_symint(hint=8)
    shape_env = fake_mode.shape_env
    self.assertIsNotNone(shape_env)
    self.assertTrue(bool(s0 >= 8))
    with fake_mode:
      x = torch.empty((s0, 4), device="tpu", requires_grad=True)
      stale_dyn = x.transpose(0, 1)
      stale_dyn_cpu = stale_dyn.to("cpu")
      stale_static = torch.empty((4, 4), device="tpu")

    # `y` is restrided to `(s0, 1)`. `submod_1` emits a masked dynamic sibling
    # alongside an unmasked static-shaped clone whose un-lowered stride is
    # concrete `(1, 4)` (no `SymInt`), while dynamic slice lowering produces a
    # contiguous `(4, 1)` buffer at runtime.
    g_split = fx.Graph()
    y_in = g_split.placeholder("y")
    dyn_out = g_split.call_function(aten.alias.default, (y_in,))
    y_t = g_split.call_function(aten.transpose.int, (y_in, 0, 1))
    sliced = g_split.call_function(aten.slice.Tensor, (y_t, 0, 2, 6))
    static_out = g_split.call_function(aten.clone.default, (sliced,))
    g_split.output((dyn_out, static_out))

    g_consumer = fx.Graph()
    d_in = g_consumer.placeholder("d")
    d_in.meta["val"] = stale_dyn
    w_in = g_consumer.placeholder("w")
    w_in.meta["val"] = stale_static
    g_consumer.output((
        g_consumer.call_function(aten.alias.default, (d_in,)),
        g_consumer.call_function(aten.alias.default, (w_in,)),
    ))

    parent_g = fx.Graph()
    p0 = parent_g.call_module("submod_0", (parent_g.placeholder("x"),))
    p1 = parent_g.call_module("submod_1", (p0,))
    g0 = parent_g.call_function(operator.getitem, (p1, 0))
    g1 = parent_g.call_function(operator.getitem, (p1, 1))
    p2 = parent_g.call_module("submod_2", (g0, g1))
    p_cpu = parent_g.call_module("submod_cpu", (g0,))
    p3 = parent_g.call_module("submod_3", (p_cpu,))
    parent_g.output((p2, p3))
    parent = fx.GraphModule(
        {
            "submod_0": _make_transpose_submod(),
            "submod_1": fx.GraphModule(torch.nn.Module(), g_split),
            "submod_2": fx.GraphModule(torch.nn.Module(), g_consumer),
            "submod_cpu": _make_cpu_copy_submod(),
            "submod_3": _make_transpose_view_submod(stale_dyn_cpu),
        },
        parent_g,
    )

    rec = _RecordingCompiler(
        dynamic_output_masks=[(True,), (True, False), (True, False), (True,)]
    )
    interp = split_compiler._SubmodCompiler(  # pylint: disable=protected-access
        parent,
        rec.__call__,
        fake_mode,
        cpu_submods=frozenset({"submod_cpu"}),
    )
    guards_before = len(shape_env.guards)
    interp.run(x)

    compiled_sub2 = parent.compiled_submod_2
    sub2_call = compiled_sub2.submod.recorded
    sub2_static = sub2_call.example_inputs[1]
    self.assertEqual(sub2_static.stride(), (1, 4))
    self.assertFalse(
        any(isinstance(stride, torch.SymInt) for stride in sub2_static.stride())
    )
    self.assertEqual(compiled_sub2.eager_tpu_arg_layouts, ((1, (1, 4), None),))
    self.assertEqual(sub2_static.storage_offset(), 0)
    self.assertTrue(sub2_static.requires_grad)
    self.assertIs(sub2_call.placeholder_vals[1], sub2_static)
    # The masked dynamic sibling must not taint a CPU submodule consuming only
    # that sibling.
    self.assertEmpty(parent.compiled_submod_3.eager_tpu_arg_layouts)
    self.assertLen(shape_env.guards, guards_before)

    rt_dyn = torch.arange(32.0).reshape(4, 8)
    rt_contig = torch.arange(16.0).reshape(4, 4)
    out_dyn, out_static = compiled_sub2(rt_dyn, rt_contig)
    self.assertIs(out_dyn, rt_dyn)
    self.assertEqual(out_static.stride(), (1, 4))
    self.assertEqual(out_static.storage_offset(), 0)
    test_utils.assert_close(out_static, rt_contig)
    rt_matching = rt_contig.t().contiguous().t()
    _, out_same = compiled_sub2(rt_dyn, rt_matching)
    self.assertIs(out_same, rt_matching)

  def test_submod_compiler_leaves_unrelated_static_siblings_uncoerced(self):
    fake_mode, s0 = _make_fake_mode_and_symint(hint=8)
    self.assertTrue(bool(s0 >= 8))
    with fake_mode:
      x = torch.empty((s0, 4), device="tpu")
      static_tpu = torch.empty((4, 8), device="tpu")
      static_cpu = torch.empty((4, 4), device="cpu")
      stale_tainted = torch.empty((4, 2), device="tpu")
      stale_unrelated = static_tpu[:, 4:]
      stale_tainted_cpu = torch.empty((4, 2), device="cpu")

    # `submod_1` returns an FX list literal (`immutable_list`) mixing a masked
    # dynamic output, a container-valued `aten.split` reachable from `y`, and an
    # unrelated static slice with stride `(8, 1)` and offset `4`.
    g_mid = fx.Graph()
    y_in = g_mid.placeholder("y")
    a_in = g_mid.placeholder("a")
    dyn_out = g_mid.call_function(aten.alias.default, (y_in,))
    y_t = g_mid.call_function(aten.transpose.int, (y_in, 0, 1))
    sliced = g_mid.call_function(aten.slice.Tensor, (y_t, 0, 2, 6))
    cloned = g_mid.call_function(aten.clone.default, (sliced,))
    tainted_chunks = g_mid.call_function(aten.split.Tensor, (cloned, 2, 1))
    a_sin = g_mid.call_function(aten.sin.default, (a_in,))
    unrelated = g_mid.call_function(aten.slice.Tensor, (a_sin, 1, 4, 8))
    g_mid.output([dyn_out, tainted_chunks, unrelated])

    g_tpu_consumer = fx.Graph()
    t_in = g_tpu_consumer.placeholder("tainted")
    t_in.meta["val"] = stale_tainted
    u_in = g_tpu_consumer.placeholder("unrelated")
    u_in.meta["val"] = stale_unrelated
    g_tpu_consumer.output((
        g_tpu_consumer.call_function(aten.alias.default, (t_in,)),
        g_tpu_consumer.call_function(aten.alias.default, (u_in,)),
    ))

    g_cpu = fx.Graph()
    c_tainted = g_cpu.placeholder("tainted")
    c_unrelated = g_cpu.placeholder("unrelated_cpu")
    copied = g_cpu.call_function(
        aten._to_copy.default, (c_tainted,), {"device": torch.device("cpu")}
    )
    g_cpu.output((
        g_cpu.call_function(aten.add.Tensor, (copied, 1.0)),
        g_cpu.call_function(aten.add.Tensor, (c_unrelated, 1.0)),
    ))

    g_cpu_consumer = fx.Graph()
    ct_in = g_cpu_consumer.placeholder("cpu_tainted")
    ct_in.meta["val"] = stale_tainted_cpu
    cu_in = g_cpu_consumer.placeholder("cpu_unrelated")
    cu_in.meta["val"] = static_cpu
    g_cpu_consumer.output((
        g_cpu_consumer.call_function(aten.alias.default, (ct_in,)),
        g_cpu_consumer.call_function(aten.view.default, (cu_in, [-1])),
    ))

    parent_g = fx.Graph()
    p_x = parent_g.placeholder("x")
    p_a = parent_g.placeholder("a")
    p_b = parent_g.placeholder("b")
    p0 = parent_g.call_module("submod_0", (p_x,))
    p1 = parent_g.call_module("submod_1", (p0, p_a))
    chunks_node = parent_g.call_function(operator.getitem, (p1, 1))
    tainted_node = parent_g.call_function(operator.getitem, (chunks_node, 0))
    unrelated_node = parent_g.call_function(operator.getitem, (p1, 2))
    p2 = parent_g.call_module("submod_2", (tainted_node, unrelated_node))
    p_cpu = parent_g.call_module("submod_cpu", (tainted_node, p_b))
    cpu_tainted = parent_g.call_function(operator.getitem, (p_cpu, 0))
    cpu_unrelated = parent_g.call_function(operator.getitem, (p_cpu, 1))
    p3 = parent_g.call_module("submod_3", (cpu_tainted, cpu_unrelated))
    parent_g.output((p2, p3))
    parent = fx.GraphModule(
        {
            "submod_0": _make_transpose_submod(),
            "submod_1": fx.GraphModule(torch.nn.Module(), g_mid),
            "submod_2": fx.GraphModule(torch.nn.Module(), g_tpu_consumer),
            "submod_cpu": fx.GraphModule(torch.nn.Module(), g_cpu),
            "submod_3": fx.GraphModule(torch.nn.Module(), g_cpu_consumer),
        },
        parent_g,
    )

    rec = _RecordingCompiler(
        dynamic_output_masks=[
            (True,),
            (True, False, False, False),
            (False, False),
            (False, False),
        ]
    )
    interp = split_compiler._SubmodCompiler(  # pylint: disable=protected-access
        parent,
        rec.__call__,
        fake_mode,
        cpu_submods=frozenset({"submod_cpu"}),
    )
    interp.run(x, static_tpu, static_cpu)

    compiled_sub2 = parent.compiled_submod_2
    self.assertEqual(compiled_sub2.eager_tpu_arg_layouts, ((0, (1, 4), None),))
    sub2_unrelated = compiled_sub2.submod.recorded.example_inputs[1]
    self.assertEqual(sub2_unrelated.stride(), (8, 1))
    self.assertEqual(sub2_unrelated.storage_offset(), 4)
    self.assertNotIn(id(sub2_unrelated), interp.stride_changed_tensors)

    compiled_sub3 = parent.compiled_submod_3
    self.assertEqual(compiled_sub3.eager_tpu_arg_layouts, ((0, (1, 4), None),))
    self.assertEqual(
        compiled_sub3.submod.recorded.targets,
        [aten.alias.default, aten.view.default],
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="exact_match_view",
          base_shape=(6,),
          build_view=lambda graph, inp: graph.call_function(
              aten.view.default, (inp, [3, 2])
          ),
          expected_stride=(2, 1),
          expect_pinned=True,
      ),
      dict(
          testcase_name="size_one_stride_alias",
          base_shape=(4,),
          build_view=lambda graph, inp: graph.call_function(
              aten.transpose.int,
              (graph.call_function(aten.view.default, (inp, [4, 1])), 0, 1),
          ),
          expected_stride=(4, 1),
          expect_pinned=True,
      ),
      dict(
          testcase_name="zero_element_channels_last",
          base_shape=(24,),
          build_view=lambda graph, inp: graph.call_function(
              aten.as_strided.default,
              (inp, [1, 2, 0, 4], [24, 1, 8, 2], 0),
          ),
          expected_stride=(8, 1, 8, 2),
          expect_pinned=True,
      ),
      dict(
          testcase_name="nonzero_offset_slice",
          base_shape=(6,),
          build_view=lambda graph, inp: graph.call_function(
              aten.slice.Tensor, (inp, 0, 2, 6)
          ),
          expected_stride=(1,),
          expect_pinned=True,
      ),
      dict(
          testcase_name="expanded_view",
          base_shape=(4,),
          build_view=lambda graph, inp: graph.call_function(
              aten.expand.default,
              (graph.call_function(aten.view.default, (inp, [1, 4])), [4, 4]),
          ),
          expected_stride=(4, 1),
          expect_pinned=True,
      ),
      dict(
          testcase_name="negated_nonzero_offset_slice",
          base_shape=(6,),
          build_view=lambda graph, inp: graph.call_function(
              aten._neg_view.default,
              (graph.call_function(aten.slice.Tensor, (inp, 0, 2, 6)),),
          ),
          expected_stride=(1,),
          expect_pinned=False,
      ),
      dict(
          testcase_name="zero_element_nonzero_offset_slice",
          base_shape=(6,),
          build_view=lambda graph, inp: graph.call_function(
              aten.slice.Tensor, (inp, 0, 2, 2)
          ),
          expected_stride=(1,),
          expect_pinned=False,
      ),
  )
  def test_submod_compiler_preserves_pinned_host_on_coercion(
      self,
      base_shape: tuple[int, ...],
      build_view: Callable[[fx.Graph, fx.Node], fx.Node],
      expected_stride: tuple[int, ...],
      expect_pinned: bool,
  ):
    fake_mode, _ = _make_fake_mode_and_symint(hint=6)
    with fake_mode:
      offloaded = torch.empty(base_shape, device="tpu")
    setattr(offloaded, "_is_pinned_host", True)

    # Omit `meta["val"]` on `submod_0`'s output so the eager-TPU branch runs
    # `submod_0` under `fake_mode` and preserves `offloaded` as `_base`.
    g_eager = fx.Graph()
    off_in = g_eager.placeholder("offloaded")
    g_eager.output(build_view(g_eager, off_in))

    g_consumer = fx.Graph()
    v_in = g_consumer.placeholder("v")
    g_consumer.output(g_consumer.call_function(aten.alias.default, (v_in,)))

    parent_g = fx.Graph()
    p_off = parent_g.placeholder("offloaded")
    p0 = parent_g.call_module("submod_0", (p_off,))
    parent_g.output(parent_g.call_module("submod_1", (p0,)))
    parent = fx.GraphModule(
        {
            "submod_0": fx.GraphModule(torch.nn.Module(), g_eager),
            "submod_1": fx.GraphModule(torch.nn.Module(), g_consumer),
        },
        parent_g,
    )

    rec = _RecordingCompiler(dynamic_output_masks=[(False,)])
    interp = split_compiler._SubmodCompiler(  # pylint: disable=protected-access
        parent,
        rec.__call__,
        fake_mode,
        eager_tpu_submods=frozenset({"submod_0"}),
    )
    interp.run(offloaded)

    compiled_sub1 = parent.compiled_submod_1
    self.assertEqual(
        compiled_sub1.eager_tpu_arg_layouts, ((0, expected_stride, None),)
    )
    sub1_call = compiled_sub1.submod.recorded
    sub1_arg = sub1_call.example_inputs[0]
    self.assertEqual(sub1_arg.storage_offset(), 0)
    self.assertIs(sub1_call.placeholder_vals[0], sub1_arg)
    self.assertEqual(compiler.is_pinned_host_tensor(sub1_arg), expect_pinned)

  def test_wrapper_module_aliases_zero_element_channels_last(self):
    empty_slice = torch.empty((1, 2, 3, 4), memory_format=torch.channels_last)[
        :, :, :0, :
    ]
    wrapper = split_compiler._WrapperModule(  # pylint: disable=protected-access
        lambda tensor: (tensor,),
        unwrap_singleton_tuple=True,
        eager_tpu_arg_layouts=[(0, (8, 1, 8, 2), None)],
    )
    out = wrapper(empty_slice)
    self.assertEqual(out.stride(), (8, 1, 8, 2))
    self.assertEqual(out.storage_offset(), 0)
    self.assertEqual(
        out.untyped_storage().data_ptr(),
        empty_slice.untyped_storage().data_ptr(),
    )
    self.assertEqual(
        out.untyped_storage().nbytes(), empty_slice.untyped_storage().nbytes()
    )

  def test_submod_compiler_propagates_stride_change_through_cpu_submod(self):
    fake_mode, s0 = _make_fake_mode_and_symint()
    with fake_mode:
      x = torch.empty((s0, 4), device="tpu")
      x_t_cpu = x.transpose(0, 1).to("cpu")

    sub0 = _make_transpose_submod()
    sub_cpu = _make_cpu_copy_submod()
    sub2 = _make_transpose_view_submod(x_t_cpu)

    parent_g = fx.Graph()
    p0 = parent_g.call_module("submod_0", (parent_g.placeholder("x"),))
    p1 = parent_g.call_module("submod_1", (p0,))
    p2 = parent_g.call_module("submod_2", (p1,))
    parent_g.output(p2)
    parent = fx.GraphModule(
        {"submod_0": sub0, "submod_1": sub_cpu, "submod_2": sub2}, parent_g
    )

    rec = _RecordingCompiler()
    interp = split_compiler._SubmodCompiler(  # pylint: disable=protected-access
        parent,
        rec.__call__,
        fake_mode,
        cpu_submods=frozenset({"submod_1"}),
    )
    interp.run(x)

    self.assertLen(rec.calls, 2)
    sub2_call = parent.compiled_submod_2.submod.recorded
    sub2_arg = sub2_call.example_inputs[0]
    self.assertIs(sub2_call.placeholder_vals[0], sub2_arg)
    self.assertTrue(
        symbolic_shapes.statically_known_true(sub2_arg.stride()[0] == s0)
    )
    self.assertEqual(sub2_arg.stride()[1], 1)
    self.assertEqual(
        sub2_call.targets, [aten.transpose.int, aten.reshape.default]
    )

  @parameterized.named_parameters(
      dict(testcase_name="direct", through_cpu=False),
      dict(testcase_name="through_cpu", through_cpu=True),
  )
  def test_submod_compiler_propagates_stride_change_through_eager_tpu(
      self, through_cpu: bool
  ):
    fake_mode, s0 = _make_fake_mode_and_symint()
    with fake_mode:
      x = torch.empty((s0, 4), device="tpu", requires_grad=True)
      x_t = x.transpose(0, 1)
      downstream_val = x_t.to("cpu") if through_cpu else x_t

    g_eager = fx.Graph()
    e_in = g_eager.placeholder("y")
    e_in.meta["val"] = x_t
    e_out = g_eager.call_function(aten.alias.default, (e_in,))
    e_out.meta["val"] = x_t
    g_eager.output(e_out)
    sub_eager = fx.GraphModule(torch.nn.Module(), g_eager)
    stale_meta = _make_tensor_meta(
        downstream_val,
        stride=(4, 1),
        memory_format=torch.contiguous_format,
        qparams={"scale": 1.0},
    )
    sub_final = _make_transpose_view_submod(
        downstream_val, tensor_meta=stale_meta
    )

    parent_g = fx.Graph()
    cur = parent_g.call_module("submod_0", (parent_g.placeholder("x"),))
    cur = parent_g.call_module("submod_1", (cur,))
    submods: dict[str, fx.GraphModule] = {
        "submod_0": _make_transpose_submod(),
        "submod_1": sub_eager,
        "submod_final": sub_final,
    }
    cpu_submods: frozenset[str] = frozenset()
    if through_cpu:
      cur = parent_g.call_module("submod_2", (cur,))
      submods["submod_2"] = _make_cpu_copy_submod()
      cpu_submods = frozenset({"submod_2"})
    parent_g.output(parent_g.call_module("submod_final", (cur,)))
    parent = fx.GraphModule(submods, parent_g)

    rec = _RecordingCompiler()
    interp = split_compiler._SubmodCompiler(  # pylint: disable=protected-access
        parent,
        rec.__call__,
        fake_mode,
        cpu_submods=cpu_submods,
        eager_tpu_submods=frozenset({"submod_1"}),
    )
    shape_env = fake_mode.shape_env
    self.assertIsNotNone(shape_env)
    guards_before = len(shape_env.guards)
    interp.run(x)

    self.assertLen(shape_env.guards, guards_before)
    self.assertLen(rec.calls, 2)
    compiled_final = parent.compiled_submod_final
    final_call = compiled_final.submod.recorded
    self.assertIs(final_call.placeholder_vals[0], final_call.example_inputs[0])
    self.assertTrue(final_call.example_inputs[0].requires_grad)
    self.assertTrue(final_call.placeholder_metas[0].requires_grad)
    self.assertEqual(final_call.placeholder_metas[0].stride, (1, 4))
    self.assertIsNone(final_call.placeholder_metas[0].memory_format)
    # `layout_utils.update_placeholder_tensor_meta` preserves `qparams`, whereas
    # `shape_prop._extract_tensor_metadata` resets it to `{}` on float tensors.
    self.assertEqual(final_call.placeholder_metas[0].qparams, {"scale": 1.0})
    self.assertEqual(compiled_final.eager_tpu_arg_layouts, ((0, (1, 4), None),))
    self.assertEqual(
        final_call.targets, [aten.transpose.int, aten.reshape.default]
    )

  def test_forward_records_context_and_backward_restrides_saved_activation(
      self,
  ):
    fake_mode, s0 = _make_fake_mode_and_symint()
    with fake_mode:
      tok = torch.empty((0,), device="tpu")
      x_dyn = torch.empty((s0, 4), device="tpu")
      x_static = torch.empty((4, 3), device="tpu")
      x_pass = torch.empty((s0, 4), device="tpu").transpose(0, 1)
      x_pass_t = x_pass.transpose(0, 1)
      y_dyn = x_dyn[3:]
      y_dyn_flat = y_dyn.reshape(-1)
      y_static = x_static.transpose(0, 1)
      y_static_t = y_static.transpose(0, 1)

    fw_g = fx.Graph()
    f_tok = fw_g.placeholder("tok")
    f_tok.meta["val"] = tok
    fx_dyn = fw_g.placeholder("x_dyn")
    fx_dyn.meta["val"] = x_dyn
    fx_static = fw_g.placeholder("x_static")
    fx_static.meta["val"] = x_static
    fx_pass = fw_g.placeholder("x_pass")
    fx_pass.meta["val"] = x_pass
    fy_dyn = fw_g.call_function(aten.slice.Tensor, (fx_dyn, 0, 3, sys.maxsize))
    fy_dyn.meta["val"] = y_dyn
    fy_static = fw_g.call_function(aten.transpose.int, (fx_static, 0, 1))
    fy_static.meta["val"] = y_static
    fw_g.output((f_tok, fy_dyn, fy_static, fx_pass))
    fw_gm = fx.GraphModule(torch.nn.Module(), fw_g)

    bw_g = fx.Graph()
    bs_dyn = bw_g.placeholder("saved_dyn")
    bs_dyn.meta["val"] = y_dyn
    bs_static = bw_g.placeholder("saved_static")
    bs_static.meta["val"] = y_static
    bs_pass = bw_g.placeholder("saved_pass")
    bs_pass.meta["val"] = x_pass
    bv_dyn = bw_g.call_function(aten.view.default, (bs_dyn, [-1]))
    bv_dyn.meta["val"] = y_dyn_flat
    bv_static = bw_g.call_function(aten.transpose.int, (bs_static, 0, 1))
    bv_static.meta["val"] = y_static_t
    bv_pass = bw_g.call_function(aten.transpose.int, (bs_pass, 0, 1))
    bv_pass.meta["val"] = x_pass_t
    bw_g.output((bv_dyn, bv_static, bv_pass))
    bw_gm = fx.GraphModule(torch.nn.Module(), bw_g)

    tracing_ctx = _guards.TracingContext(fake_mode)
    tracing_ctx.fw_metadata = _make_fw_metadata(
        tensors_saved_for_backwards_slice=slice(0, 3),
        tokens={"tok0": tok},
    )

    rec = _RecordingCompiler()
    sc = split_compiler.SplitCompiler(rec)
    with (
        functorch_config.patch(unlift_effect_tokens=False),
        _guards.tracing(tracing_ctx),
    ):
      sc(fw_gm, [tok, x_dyn, x_static, x_pass], is_fwd=True, module_name="fw")

    expected_mask = [False, True, False, False]
    self.assertEqual(
        sc.compilation_context.fw_output_is_dynamic_tpu, expected_mask
    )
    self.assertEqual(
        rec.compilation_context.fw_output_is_dynamic_tpu, expected_mask
    )
    self.assertEqual(sc.compilation_context.fw_num_lifted_tokens, 1)

    # Flip `unlift_effect_tokens` to verify backward uses the forward count.
    with (
        functorch_config.patch(unlift_effect_tokens=True),
        _guards.tracing(tracing_ctx),
    ):
      bw_exec = sc(
          bw_gm, [y_dyn, y_static, x_pass], is_fwd=False, module_name="bw"
      )

    self.assertLen(bw_exec.compiled_executables, 1)
    bw_call = bw_exec.compiled_executables[0].recorded
    self.assertEqual(bw_call.example_inputs[0].storage_offset(), 0)
    self.assertIs(bw_call.placeholder_vals[0], bw_call.example_inputs[0])
    self.assertEqual(bw_call.example_inputs[1].stride(), (1, 3))
    self.assertEqual(bw_call.example_inputs[2].stride(), (1, 4))
    self.assertEqual(
        bw_call.targets,
        [aten.reshape.default, aten.transpose.int, aten.transpose.int],
    )

  def test_split_compiler_with_dynamic_compiler_aligns_forward_and_backward(
      self,
  ):
    fake_mode, s0 = _make_fake_mode_and_symint(name="s0", hint=8)
    shape_env = fake_mode.shape_env
    self.assertIsNotNone(shape_env)
    s1 = shape_env.create_symintnode(
        shape_env.create_symbol(
            6,
            source.ConstantSource("s1"),
            dynamic_dim=symbolic_shapes.DimDynamic.DYNAMIC,
        ),
        hint=6,
    )
    with fake_mode:
      x_dyn = torch.empty((s0, 4), device="tpu")
      x_conc = torch.empty((s1, 4), device="tpu")
      y_dyn = x_dyn.transpose(0, 1)
      y_conc = x_conc.transpose(0, 1)
      y_dyn_t = y_dyn.transpose(0, 1)
      y_conc_t = y_conc.transpose(0, 1)
      y_dyn_flat = y_dyn_t.view(-1)
    self.assertTrue(bool(s1 == 6))
    with fake_mode:
      # Use concrete target size 24 instead of -1: `sym_utils.symexpr_to_aten`
      # does not yet lower a 0-free-symbol constant `SymInt` in `meta["val"]`.
      y_conc_flat = y_conc_t.view(24)

    fw_g = fx.Graph()
    f_s0 = fw_g.placeholder("s0")
    f_s0.meta["val"] = s0
    f_dyn = fw_g.placeholder("x_dyn")
    f_dyn.meta["val"] = x_dyn
    f_conc = fw_g.placeholder("x_conc")
    f_conc.meta["val"] = x_conc
    fy_dyn = fw_g.call_function(aten.transpose.int, (f_dyn, 0, 1))
    fy_dyn.meta["val"] = y_dyn
    fy_conc = fw_g.call_function(aten.transpose.int, (f_conc, 0, 1))
    fy_conc.meta["val"] = y_conc
    fw_g.output((fy_dyn, fy_conc, f_conc))
    fw_gm = fx.GraphModule(torch.nn.Module(), fw_g)

    bw_g = fx.Graph()
    b_s0 = bw_g.placeholder("s0")
    b_s0.meta["val"] = s0
    b_dyn = bw_g.placeholder("saved_dyn")
    b_dyn.meta["val"] = y_dyn
    b_conc = bw_g.placeholder("saved_conc")
    b_conc.meta["val"] = y_conc
    b_dyn_t = bw_g.call_function(aten.transpose.int, (b_dyn, 0, 1))
    b_dyn_t.meta["val"] = y_dyn_t
    b_dyn_v = bw_g.call_function(aten.view.default, (b_dyn_t, [-1]))
    b_dyn_v.meta["val"] = y_dyn_flat
    b_conc_t = bw_g.call_function(aten.transpose.int, (b_conc, 0, 1))
    b_conc_t.meta["val"] = y_conc_t
    b_conc_v = bw_g.call_function(aten.view.default, (b_conc_t, [24]))
    b_conc_v.meta["val"] = y_conc_flat
    bw_g.output((b_dyn_v, b_conc_v))
    bw_gm = fx.GraphModule(torch.nn.Module(), bw_g)

    tracing_ctx = _guards.TracingContext(fake_mode)
    tracing_ctx.fw_metadata = _make_fw_metadata(
        num_symints_saved_for_bw=1,
        tensors_saved_for_backwards_slice=slice(0, 2),
    )
    sc = split_compiler.SplitCompiler(dynamic_compiler.DynamicCompiler())
    with fake_mode, _guards.tracing(tracing_ctx):
      sc(fw_gm, [s0, x_dyn, x_conc], is_fwd=True, module_name="fw")
      self.assertEqual(
          sc.compilation_context.fw_output_is_dynamic_tpu, [True, True, False]
      )
      bw_exec = sc(bw_gm, [s0, y_dyn, y_conc], is_fwd=False, module_name="bw")

    self.assertLen(bw_exec.compiled_executables, 1)
    dyn_exec = bw_exec.compiled_executables[0]
    self.assertEmpty(dyn_exec._view_arg_indices)  # pylint: disable=protected-access
    self.assertEqual(dyn_exec.dynamic_output_mask, (True, False))

  def test_split_compiler_with_dynamic_compiler_handles_container_output_node(
      self,
  ):
    fake_mode, s0 = _make_fake_mode_and_symint(name="s0", hint=8)
    with fake_mode:
      x_dyn = torch.empty((s0, 4), device="tpu")
      split_vals = aten.split.Tensor(x_dyn, 2, 1)

    fw_g = fx.Graph()
    f_s0 = fw_g.placeholder("s0")
    f_s0.meta["val"] = s0
    f_dyn = fw_g.placeholder("x_dyn")
    f_dyn.meta["val"] = x_dyn
    f_split = fw_g.call_function(aten.split.Tensor, (f_dyn, 2, 1))
    f_split.meta["val"] = split_vals
    fw_g.output((f_split,))
    fw_gm = fx.GraphModule(torch.nn.Module(), fw_g)

    sc = split_compiler.SplitCompiler(dynamic_compiler.DynamicCompiler())
    with fake_mode:
      sc(fw_gm, [s0, x_dyn], is_fwd=True, module_name="fw")

    self.assertEqual(
        sc.compilation_context.fw_output_is_dynamic_tpu, [True, True]
    )

  def test_static_only_forward_resets_lifted_tokens_and_skips_backward_restride(
      self,
  ):
    fake_mode, s0 = _make_fake_mode_and_symint()
    with fake_mode:
      tok = torch.empty((0,), device="tpu")
      x_static = torch.empty((4, 3), device="tpu")
      y_static = x_static.transpose(0, 1)
      y_dyn = torch.empty((s0, 4), device="tpu").transpose(0, 1)
      y_dyn_t = y_dyn.transpose(0, 1)
      y_dyn_flat = y_dyn_t.view(-1)

    fw_g = fx.Graph()
    f_tok = fw_g.placeholder("tok")
    f_tok.meta["val"] = tok
    f_x = fw_g.placeholder("x")
    f_x.meta["val"] = x_static
    f_y = fw_g.call_function(aten.transpose.int, (f_x, 0, 1))
    f_y.meta["val"] = y_static
    fw_g.output((f_tok, f_y))
    fw_gm = fx.GraphModule(torch.nn.Module(), fw_g)

    bw_g = fx.Graph()
    b_in = bw_g.placeholder("saved")
    b_in.meta["val"] = y_dyn
    b_t = bw_g.call_function(aten.transpose.int, (b_in, 0, 1))
    b_t.meta["val"] = y_dyn_t
    b_v = bw_g.call_function(aten.view.default, (b_t, [-1]))
    b_v.meta["val"] = y_dyn_flat
    bw_g.output((b_v,))
    bw_gm = fx.GraphModule(torch.nn.Module(), bw_g)

    tracing_ctx = _guards.TracingContext(fake_mode)
    tracing_ctx.fw_metadata = _make_fw_metadata(tokens={"tok0": tok})
    sc = split_compiler.SplitCompiler(_RecordingCompiler())
    sc.compilation_context.fw_num_lifted_tokens = 2

    with (
        functorch_config.patch(unlift_effect_tokens=False),
        _guards.tracing(tracing_ctx),
    ):
      sc(fw_gm, [tok, x_static], is_fwd=True, module_name="fw")
      self.assertEqual(
          sc.compilation_context.fw_output_is_dynamic_tpu, [False, False]
      )
      self.assertEqual(sc.compilation_context.fw_num_lifted_tokens, 0)
      bw_exec = sc(bw_gm, [y_dyn], is_fwd=False, module_name="bw")

    self.assertLen(bw_exec.compiled_executables, 1)
    bw_call = bw_exec.compiled_executables[0].recorded
    self.assertEqual(bw_call.example_inputs[0].stride(), (1, 4))
    self.assertEqual(bw_call.targets, [aten.transpose.int, aten.view.default])

  def test_forward_dispatch_stage_recompile_preserves_lifted_tokens(self):
    fake_mode, s0 = _make_fake_mode_and_symint()
    with fake_mode:
      tok = torch.empty((0,), device="tpu")
      x_dyn = torch.empty((s0, 4), device="tpu")
      y_dyn = x_dyn.transpose(0, 1)

    fw_g = fx.Graph()
    f_tok = fw_g.placeholder("tok")
    f_tok.meta["val"] = tok
    f_x = fw_g.placeholder("x")
    f_x.meta["val"] = x_dyn
    f_y = fw_g.call_function(aten.transpose.int, (f_x, 0, 1))
    f_y.meta["val"] = y_dyn
    fw_g.output((f_tok, f_y))
    fw_gm = fx.GraphModule(torch.nn.Module(), fw_g)

    tracing_ctx = _guards.TracingContext(fake_mode)
    tracing_ctx.fw_metadata = _make_fw_metadata(tokens={"tok0": tok})
    sc = split_compiler.SplitCompiler(_RecordingCompiler())
    with (
        mock.patch.object(
            tpu_torch_compile,
            "get_handshake_stage_env_var_once",
            autospec=True,
            return_value=tpu_torch_compile.HandshakeStage.DISPATCH_STAGE,
        ),
        mock.patch.object(
            handshake, "should_handshake", autospec=True, return_value=True
        ),
        functorch_config.patch(unlift_effect_tokens=False),
        _guards.tracing(tracing_ctx),
    ):
      executable = sc(fw_gm, [tok, x_dyn], is_fwd=True, module_name="fw")

    self.assertEqual(sc.compilation_context.fw_num_lifted_tokens, 1)
    self.assertIsNotNone(executable.recompile_fn)
    self.assertIsNone(_guards.TracingContext.try_get())
    with functorch_config.patch(unlift_effect_tokens=True):
      recompiled = executable.recompile_fn()

    self.assertLen(recompiled.compiled_executables, 1)
    self.assertEqual(
        sc.compilation_context.fw_output_is_dynamic_tpu, [False, True]
    )
    self.assertEqual(sc.compilation_context.fw_num_lifted_tokens, 1)

  def test_dispatch_stage_recompile_preserves_restrided_backward_inputs(self):
    fake_mode, s0 = _make_fake_mode_and_symint()
    with fake_mode:
      y_t = torch.empty((s0, 4), device="tpu").transpose(0, 1)
      y_t_cpu = y_t.to("cpu")
      y_tt = y_t.transpose(0, 1)
      y_flat = y_tt.reshape(-1)

    # Route the saved activation through a CPU node with stale `(1, 4)`
    # `meta["val"]` so the downstream TPU placeholder is only refreshed when
    # `_SnapshotState.stride_changed_input_indices` is forwarded on recompile.
    bw_g = fx.Graph()
    bs = bw_g.placeholder("saved")
    bs.meta["val"] = y_t
    b_cpu = bw_g.call_function(
        aten._to_copy.default, (bs,), {"device": torch.device("cpu")}
    )
    b_cpu.meta["val"] = y_t_cpu
    b_tpu = bw_g.call_function(
        aten._to_copy.default, (b_cpu,), {"device": torch.device("tpu")}
    )
    b_tpu.meta["val"] = y_t
    bt = bw_g.call_function(aten.transpose.int, (b_tpu, 0, 1))
    bt.meta["val"] = y_tt
    bv = bw_g.call_function(aten.view.default, (bt, [-1]))
    bv.meta["val"] = y_flat
    bw_g.output((bv,))
    bw_gm = fx.GraphModule(torch.nn.Module(), bw_g)

    rec = _RecordingCompiler()
    sc = split_compiler.SplitCompiler(rec)
    sc.compilation_context.fw_output_is_dynamic_tpu = [True]

    tracing_ctx = _guards.TracingContext(fake_mode)
    tracing_ctx.fw_metadata = _make_fw_metadata()
    with (
        mock.patch.object(
            tpu_torch_compile,
            "get_handshake_stage_env_var_once",
            autospec=True,
            return_value=tpu_torch_compile.HandshakeStage.DISPATCH_STAGE,
        ),
        mock.patch.object(
            handshake, "should_handshake", autospec=True, return_value=True
        ),
        _guards.tracing(tracing_ctx),
    ):
      executable = sc(bw_gm, [y_t], is_fwd=False, module_name="bw")

    self.assertIsNotNone(executable.recompile_fn)
    # Run outside TracingContext and FakeTensorMode to mirror dispatch-time
    # recompilation.
    self.assertIsNone(_guards.TracingContext.try_get())
    with mock.patch.object(
        collective_ops,
        "COLLECTIVE_OPS",
        collective_ops.COLLECTIVE_OPS + (aten.transpose,),
    ):
      recompiled = executable.recompile_fn()

    # Splits into [_to_copy(tpu)], [transpose], and [reshape] after the CPU op.
    self.assertEqual(
        [exe.recorded.targets for exe in recompiled.compiled_executables],
        [
            [aten._to_copy.default],
            [aten.transpose.int],
            [aten.reshape.default],
        ],
    )
    for exe in recompiled.compiled_executables[:2]:
      call = exe.recorded
      arg = call.example_inputs[0]
      self.assertIs(call.placeholder_vals[0], arg)
      self.assertTrue(
          symbolic_shapes.statically_known_true(arg.stride()[0] == s0)
      )
      self.assertEqual(arg.stride()[1], 1)


if __name__ == "__main__":
  absltest.main()
