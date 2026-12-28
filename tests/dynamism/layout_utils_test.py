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

"""Unit tests for dynamic FakeTensor layout restriding utilities."""

from collections.abc import Callable, Mapping, Sequence
import types
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch import _guards
from torch import fx
from torch._dynamo import source
from torch._dynamo.backends import common as dynamo_common
from torch._functorch import config as functorch_config
from torch._functorch import partitioners
from torch._functorch._aot_autograd import descriptors as aot_descriptors
from torch._subclasses import fake_tensor
from torch.fx.experimental import symbolic_shapes
from torch.fx.passes import shape_prop
from torch_tpu import _loader
from torch_tpu._internal.compile.dynamic import layout_utils
from torch_tpu._internal.utils import test_utils
from tests import seed_test_utils

aten = torch.ops.aten
_UNSET = object()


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
    num_symints_saved_for_bw: int | None = 0,
    num_opaque_objects_saved_for_bw: int | None = 0,
    num_tensors_saved_with_no_vc_check: int | None = 0,
    tensors_saved_for_backwards_slice: slice = slice(0, 1),
    tokens: Mapping[str, object] | None = None,
    saved_tensor_is_graph_input: Sequence[bool] | object = _UNSET,
) -> types.SimpleNamespace:
  # Use `SimpleNamespace` so tests can stay independent of `ViewAndMutationMeta`
  # constructor changes and omit `saved_tensor_is_graph_input` (PyTorch < 2.14).
  metadata = types.SimpleNamespace(
      num_symints_saved_for_bw=num_symints_saved_for_bw,
      num_opaque_objects_saved_for_bw=num_opaque_objects_saved_for_bw,
      num_tensors_saved_with_no_vc_check=num_tensors_saved_with_no_vc_check,
      tensors_saved_for_backwards_slice=tensors_saved_for_backwards_slice,
      tokens={} if tokens is None else tokens,
  )
  if saved_tensor_is_graph_input is not _UNSET:
    metadata.saved_tensor_is_graph_input = saved_tensor_is_graph_input
  return metadata


def _make_tracing_ctx(
    fake_mode: fake_tensor.FakeTensorMode, fw_metadata: Any
) -> _guards.TracingContext:
  tracing_ctx = _guards.TracingContext(fake_mode)
  tracing_ctx.fw_metadata = fw_metadata
  return tracing_ctx


def _make_tensor_meta(
    *, is_quantized: bool = False
) -> shape_prop.TensorMetadata:
  return shape_prop.TensorMetadata(
      shape=torch.Size([3, 4]),
      dtype=torch.float32,
      requires_grad=False,
      stride=(1, 3),
      memory_format=None,
      is_quantized=is_quantized,
      qparams={"scale": 1.0},
  )


def _build_post_saved_bw_case(
    num_opaque: int,
    post_saved_desc: aot_descriptors.AOTInput,
) -> tuple[
    fake_tensor.FakeTensorMode,
    fx.GraphModule,
    list[Any],
    fx.Node,
    fx.Node,
]:
  fake_mode, s0 = _make_fake_mode_and_symint()
  with fake_mode:
    saved = torch.empty((s0, 4)).transpose(0, 1)
    post_saved = torch.empty((s0, 4)).transpose(0, 1)
  graph = fx.Graph()
  ph_saved = graph.placeholder("saved")
  ph_saved.meta["val"] = saved
  example_inputs: list[Any] = [saved]
  for idx in range(num_opaque):
    ph_opaque = graph.placeholder(f"opaque_{idx}")
    ph_opaque.meta["val"] = object()
    example_inputs.append(ph_opaque.meta["val"])
  ph_post = graph.placeholder("post_saved")
  ph_post.meta["val"] = post_saved
  ph_post.meta["desc"] = post_saved_desc
  example_inputs.append(post_saved)
  graph.output((ph_saved, ph_post))
  gm = fx.GraphModule(torch.nn.Module(), graph)
  return fake_mode, gm, example_inputs, ph_saved, ph_post


class LayoutUtilsTest(seed_test_utils.RepeatableTest):

  @classmethod
  def setUpClass(cls) -> None:
    super().setUpClass()
    # Register the "tpu" PrivateUse1 device name on CPU-only test runners.
    _loader._init_device("tpu")  # pylint: disable=protected-access  # INIT_DEVICE_OK=CPU runner

  @parameterized.named_parameters(
      ("non_tensor", lambda: 42),
      ("real_tensor", lambda: torch.zeros(4, 3)),
  )
  def test_to_contiguous_skips_non_fake_inputs(
      self, make_value: Callable[[], Any]
  ):
    value = make_value()
    out, rebuilt, stride_changed = layout_utils.to_contiguous_fake_tensor(value)
    self.assertIs(out, value)
    self.assertFalse(rebuilt)
    self.assertFalse(stride_changed)

  def test_to_contiguous_skips_non_strided_fake_tensor(self):
    fake_mode, s0 = _make_fake_mode_and_symint()
    with fake_mode:
      tensor = torch.empty((s0, 4), layout=torch.sparse_coo)
    out, rebuilt, stride_changed = layout_utils.to_contiguous_fake_tensor(
        tensor
    )
    self.assertIs(out, tensor)
    self.assertFalse(rebuilt)
    self.assertFalse(stride_changed)

  def test_to_contiguous_rebuilds_static_fake_tensor(self):
    fake_mode = fake_tensor.FakeTensorMode()
    with fake_mode:
      tensor = torch.empty((4, 3)).transpose(0, 1)
    out, rebuilt, stride_changed = layout_utils.to_contiguous_fake_tensor(
        tensor
    )
    self.assertTrue(rebuilt)
    self.assertTrue(stride_changed)
    self.assertEqual(out.shape, (3, 4))
    self.assertEqual(out.stride(), (4, 1))
    self.assertEqual(out.storage_offset(), 0)

  def test_to_contiguous_dynamic_already_contiguous_reports_no_stride_change(
      self,
  ):
    fake_mode, s0 = _make_fake_mode_and_symint()
    with fake_mode:
      tensor = torch.empty((s0, 4))
    out, rebuilt, stride_changed = layout_utils.to_contiguous_fake_tensor(
        tensor
    )
    self.assertTrue(rebuilt)
    self.assertFalse(stride_changed)
    self.assertIsNot(out, tensor)
    self.assertTrue(symbolic_shapes.statically_known_true(out.shape[0] == s0))
    self.assertEqual(out.shape[1], 4)
    self.assertEqual(out.storage_offset(), 0)
    self.assertFalse(hasattr(out, "_tpu_device_layout"))
    self.assertFalse(hasattr(out, "_is_pinned_host"))

  def test_to_contiguous_dynamic_transposed_reports_stride_change(self):
    fake_mode, s0 = _make_fake_mode_and_symint()
    with fake_mode:
      transposed = torch.empty((s0, 4), requires_grad=True).transpose(0, 1)
    out, rebuilt, stride_changed = layout_utils.to_contiguous_fake_tensor(
        transposed
    )

    self.assertTrue(rebuilt)
    self.assertTrue(stride_changed)
    self.assertTrue(out.requires_grad)
    self.assertEqual(out.shape[0], 4)
    self.assertTrue(symbolic_shapes.statically_known_true(out.shape[1] == s0))
    self.assertEqual(out.storage_offset(), 0)
    self.assertTrue(
        symbolic_shapes.statically_known_true(out.stride()[0] == s0)
    )
    self.assertEqual(out.stride()[1], 1)

  def test_to_contiguous_nonzero_offset_reports_stride_change(self):
    fake_mode, s0 = _make_fake_mode_and_symint()
    with fake_mode:
      sliced = torch.empty((s0, 4))[3:]
    out, rebuilt, stride_changed = layout_utils.to_contiguous_fake_tensor(
        sliced
    )

    self.assertTrue(rebuilt)
    self.assertTrue(stride_changed)
    self.assertEqual(out.storage_offset(), 0)

  def test_to_contiguous_hint_equal_stride_reports_change_without_guards(self):
    fake_mode, s0 = _make_fake_mode_and_symint(hint=4)
    shape_env = fake_mode.shape_env
    self.assertIsNotNone(shape_env)
    with fake_mode:
      base = torch.empty((4 * s0 + 16,))
      tensor = base.as_strided((4, s0), (4, 1), 0)
    guards_before = len(shape_env.guards)

    _, rebuilt, stride_changed = layout_utils.to_contiguous_fake_tensor(tensor)

    self.assertTrue(rebuilt)
    self.assertTrue(stride_changed)
    self.assertLen(shape_env.guards, guards_before)

  @parameterized.named_parameters(
      ("same_layout", (4, 1), 0, True),
      ("different_stride", (8, 1), 0, False),
      ("different_offset", (4, 1), 4, False),
  )
  def test_has_same_static_strides_and_offset(
      self,
      other_stride: tuple[int, int],
      other_offset: int,
      expected: bool,
  ):
    fake_mode, s0 = _make_fake_mode_and_symint()
    with fake_mode:
      first = torch.empty((s0, 4))
      base = torch.empty((64,))
      second = base.as_strided((s0, 4), other_stride, other_offset)

    self.assertEqual(
        layout_utils.has_same_static_strides_and_offset(first, second),
        expected,
    )

  @parameterized.named_parameters(
      (
          "matching_symbolic_stride",
          lambda base, s0: (
              torch.empty((4, s0)),
              base.as_strided((4, s0), (s0, 1), 0),
          ),
          True,
      ),
      (
          "hint_equal_stride",
          lambda base, s0: (
              torch.empty((4, s0)),
              base.as_strided((4, s0), (4, 1), 0),
          ),
          False,
      ),
      (
          "hint_equal_offset",
          lambda base, s0: (
              base.as_strided((4, s0), (s0, 1), 4),
              base.as_strided((4, s0), (s0, 1), s0),
          ),
          False,
      ),
      (
          "mismatched_rank",
          lambda base, s0: (torch.empty((4, s0)), torch.empty((s0,))),
          False,
      ),
  )
  def test_has_same_static_strides_and_offset_symbolic_no_guards(
      self,
      make_pair: Callable[
          [torch.Tensor, torch.SymInt], tuple[torch.Tensor, torch.Tensor]
      ],
      expected: bool,
  ):
    fake_mode, s0 = _make_fake_mode_and_symint(hint=4)
    shape_env = fake_mode.shape_env
    self.assertIsNotNone(shape_env)
    with fake_mode:
      base = torch.empty((5 * s0 + 16,))
      first, second = make_pair(base, s0)
    guards_before = len(shape_env.guards)

    self.assertEqual(
        layout_utils.has_same_static_strides_and_offset(first, second),
        expected,
    )
    self.assertLen(shape_env.guards, guards_before)

  @parameterized.named_parameters(
      ("tensor_takes_precedence", "cpu", "tensor_layout", "tensor_layout"),
      ("falls_back_to_metadata_source", "cpu", None, "fallback_layout"),
      ("tpu_device_preserved", "tpu", None, "fallback_layout"),
  )
  def test_to_contiguous_preserves_tpu_metadata_and_pinned_host(
      self, device: str, tensor_layout: str | None, expected_layout: str
  ):
    fake_mode, s0 = _make_fake_mode_and_symint()
    with fake_mode:
      tensor = torch.empty((s0, 4), device=device)
      if tensor_layout is not None:
        setattr(tensor, "_tpu_device_layout", tensor_layout)
      meta_base = torch.empty((s0, 4), device=device)
      setattr(meta_base, "_is_pinned_host", True)
      meta_view = meta_base.transpose(0, 1)
      setattr(meta_view, "_tpu_device_layout", "fallback_layout")

    out, rebuilt, _ = layout_utils.to_contiguous_fake_tensor(
        tensor, metadata_source=meta_view
    )

    self.assertTrue(rebuilt)
    self.assertEqual(out.device.type, device)
    self.assertEqual(getattr(out, "_tpu_device_layout"), expected_layout)
    self.assertTrue(getattr(out, "_is_pinned_host"))

  @parameterized.named_parameters(
      ("contiguous", False, (4, 1), torch.contiguous_format),
      ("transposed", True, (1, 4), None),
  )
  def test_update_placeholder_tensor_meta_with_existing_meta(
      self,
      transpose: bool,
      expected_stride: tuple[int, int],
      expected_memory_format: torch.memory_format | None,
  ):
    graph = fx.Graph()
    placeholder = graph.placeholder("a")
    placeholder.meta["tensor_meta"] = _make_tensor_meta(is_quantized=True)
    fake_mode, s0 = _make_fake_mode_and_symint()
    with fake_mode:
      stale = torch.empty((s0, 4))
      tensor = torch.empty((s0, 4), dtype=torch.bfloat16, requires_grad=True)
      if transpose:
        tensor = tensor.transpose(0, 1)
    placeholder.meta["example_value"] = stale

    layout_utils.update_placeholder_tensor_meta(placeholder, tensor)

    self.assertIs(placeholder.meta["val"], tensor)
    self.assertIs(placeholder.meta["example_value"], tensor)
    meta = placeholder.meta["tensor_meta"]
    self.assertTrue(
        all(
            symbolic_shapes.statically_known_true(meta_dim == tensor_dim)
            for meta_dim, tensor_dim in zip(
                meta.shape, tensor.shape, strict=True
            )
        )
    )
    self.assertEqual(meta.stride, expected_stride)
    self.assertEqual(meta.dtype, torch.bfloat16)
    self.assertTrue(meta.requires_grad)
    self.assertEqual(meta.memory_format, expected_memory_format)
    self.assertTrue(meta.is_quantized)
    self.assertEqual(meta.qparams, {"scale": 1.0})

  def test_update_placeholder_tensor_meta_without_existing_meta(self):
    graph = fx.Graph()
    placeholder = graph.placeholder("b")
    fake_mode, s0 = _make_fake_mode_and_symint()
    with fake_mode:
      tensor = torch.empty((s0, 4))

    layout_utils.update_placeholder_tensor_meta(placeholder, tensor)

    self.assertIs(placeholder.meta["val"], tensor)
    self.assertNotIn("example_value", placeholder.meta)
    self.assertNotIn("tensor_meta", placeholder.meta)

  def test_update_placeholder_tensor_meta_hint_equal_stride_no_guards(self):
    graph = fx.Graph()
    placeholder = graph.placeholder("c")
    placeholder.meta["tensor_meta"] = _make_tensor_meta()
    fake_mode, s0 = _make_fake_mode_and_symint(hint=4)
    shape_env = fake_mode.shape_env
    self.assertIsNotNone(shape_env)
    with fake_mode:
      base = torch.empty((4 * s0 + 16,))
      tensor = base.as_strided((4, s0), (4, 1), 0)
    guards_before = len(shape_env.guards)

    layout_utils.update_placeholder_tensor_meta(placeholder, tensor)

    self.assertIsNone(placeholder.meta["tensor_meta"].memory_format)
    self.assertLen(shape_env.guards, guards_before)

  def test_update_placeholder_tensor_meta_non_strided_clears_stride(self):
    graph = fx.Graph()
    placeholder = graph.placeholder("sparse")
    placeholder.meta["tensor_meta"] = _make_tensor_meta(is_quantized=True)
    fake_mode, s0 = _make_fake_mode_and_symint()
    with fake_mode:
      tensor = torch.empty(
          (s0, 4), dtype=torch.float64, layout=torch.sparse_coo
      )

    layout_utils.update_placeholder_tensor_meta(placeholder, tensor)

    self.assertIs(placeholder.meta["val"], tensor)
    meta = placeholder.meta["tensor_meta"]
    self.assertTrue(symbolic_shapes.statically_known_true(meta.shape[0] == s0))
    self.assertEqual(meta.shape[1], 4)
    self.assertEqual(meta.dtype, torch.float64)
    self.assertEqual(meta.stride, ())
    self.assertIsNone(meta.memory_format)
    self.assertTrue(meta.is_quantized)
    self.assertEqual(meta.qparams, {"scale": 1.0})

  @parameterized.named_parameters(
      dict(
          testcase_name="missing_ctx",
          unlift_effect_tokens=False,
          has_ctx=False,
          tokens=None,
          expected=0,
      ),
      dict(
          testcase_name="missing_fw_metadata",
          unlift_effect_tokens=False,
          has_ctx=True,
          tokens=None,
          expected=0,
      ),
      dict(
          testcase_name="lifted_tokens",
          unlift_effect_tokens=False,
          has_ctx=True,
          tokens={"tok0": object(), "tok1": object()},
          expected=2,
      ),
      dict(
          testcase_name="unlifted_tokens",
          unlift_effect_tokens=True,
          has_ctx=True,
          tokens={"tok0": object()},
          expected=0,
      ),
  )
  def test_count_lifted_effect_tokens(
      self,
      unlift_effect_tokens: bool,
      has_ctx: bool,
      tokens: Mapping[str, Any] | None,
      expected: int,
  ):
    fake_mode = fake_tensor.FakeTensorMode()
    tracing_ctx = None
    if has_ctx:
      fw_metadata = None if tokens is None else _make_fw_metadata(tokens=tokens)
      tracing_ctx = _make_tracing_ctx(fake_mode, fw_metadata)

    with functorch_config.patch(unlift_effect_tokens=unlift_effect_tokens):
      self.assertEqual(
          layout_utils.count_lifted_effect_tokens(tracing_ctx), expected
      )

  @parameterized.named_parameters(
      ("missing_mask", None, True, _make_fw_metadata()),
      ("missing_tracing_ctx", [True], False, None),
      ("missing_fw_metadata", [True], True, None),
      (
          "missing_num_symints",
          [True],
          True,
          _make_fw_metadata(num_symints_saved_for_bw=None),
      ),
      (
          "missing_no_vc_check",
          [True],
          True,
          _make_fw_metadata(num_tensors_saved_with_no_vc_check=None),
      ),
      (
          "negative_num_lifted_tokens",
          [False, True],
          True,
          _make_fw_metadata(saved_tensor_is_graph_input=[False]),
          -1,
      ),
      (
          "negative_num_symints",
          [True],
          True,
          _make_fw_metadata(num_symints_saved_for_bw=-1),
      ),
      (
          "negative_num_opaque",
          [True, True],
          True,
          _make_fw_metadata(
              tensors_saved_for_backwards_slice=slice(0, 2),
              num_opaque_objects_saved_for_bw=-1,
          ),
      ),
      (
          "saved_tensor_count_mismatch",
          [True, True],
          True,
          _make_fw_metadata(
              tensors_saved_for_backwards_slice=slice(0, 2),
              saved_tensor_is_graph_input=[False],
          ),
      ),
      (
          "saved_tensor_count_mismatch_empty",
          [True],
          True,
          _make_fw_metadata(
              tensors_saved_for_backwards_slice=slice(0, 1),
              saved_tensor_is_graph_input=[],
          ),
      ),
      (
          "all_false_mask",
          [False, False],
          True,
          _make_fw_metadata(tensors_saved_for_backwards_slice=slice(0, 2)),
      ),
      (
          "offset_exceeds_placeholders",
          [True],
          True,
          _make_fw_metadata(num_symints_saved_for_bw=2),
      ),
      (
          "mask_exceeds_placeholders",
          [True, True, True],
          True,
          _make_fw_metadata(tensors_saved_for_backwards_slice=slice(0, 3)),
      ),
      (
          "mask_and_opaque_exceed_placeholders",
          [True, True],
          True,
          _make_fw_metadata(
              tensors_saved_for_backwards_slice=slice(0, 2),
              num_opaque_objects_saved_for_bw=1,
          ),
      ),
  )
  def test_restride_bw_early_returns(
      self,
      fw_mask: Sequence[bool] | None,
      has_ctx: bool,
      fw_metadata: Any,
      num_lifted_tokens: int = 0,
  ):
    fake_mode, s0 = _make_fake_mode_and_symint()
    with fake_mode:
      transposed = torch.empty((s0, 4)).transpose(0, 1)
      tangent = torch.empty((s0, 4)).transpose(0, 1)
    graph = fx.Graph()
    ph = graph.placeholder("saved")
    ph.meta["val"] = transposed
    ph_tangent = graph.placeholder("tangent")
    ph_tangent.meta["val"] = tangent
    transposed_node = graph.call_function(aten.transpose.int, (ph, 0, 1))
    view_node = graph.call_function(aten.view.default, (transposed_node, [-1]))
    graph.output((view_node, ph_tangent))
    gm = fx.GraphModule(torch.nn.Module(), graph)
    example_inputs = [transposed, tangent]
    tracing_ctx = _make_tracing_ctx(fake_mode, fw_metadata) if has_ctx else None

    out_inputs, indices = layout_utils.restride_bw_dynamic_inputs_to_contiguous(
        gm,
        example_inputs,
        fw_mask,
        tracing_ctx,
        num_lifted_tokens=num_lifted_tokens,
    )

    self.assertIs(out_inputs, example_inputs)
    self.assertEqual(indices, ())
    self.assertIs(ph.meta["val"], transposed)
    self.assertIs(ph_tangent.meta["val"], tangent)
    self.assertEqual(view_node.target, aten.view.default)

  def test_restride_bw_bails_on_placeholder_input_count_mismatch(self):
    fake_mode, s0 = _make_fake_mode_and_symint()
    with fake_mode:
      transposed = torch.empty((s0, 4)).transpose(0, 1)
    graph = fx.Graph()
    ph = graph.placeholder("saved")
    ph.meta["val"] = transposed
    graph.output(ph)
    gm = fx.GraphModule(torch.nn.Module(), graph)
    example_inputs = [transposed, transposed]
    tracing_ctx = _make_tracing_ctx(fake_mode, _make_fw_metadata())

    out_inputs, indices = layout_utils.restride_bw_dynamic_inputs_to_contiguous(
        gm, example_inputs, [True], tracing_ctx
    )

    self.assertIs(out_inputs, example_inputs)
    self.assertEqual(indices, ())
    self.assertIs(ph.meta["val"], transposed)

  def test_restride_bw_skips_marked_placeholder_without_fake_val(self):
    fake_mode = fake_tensor.FakeTensorMode()
    real_tensor = torch.zeros(4, 3).transpose(0, 1)
    graph = fx.Graph()
    ph_saved = graph.placeholder("saved")
    ph_saved.meta["val"] = real_tensor
    graph.output(ph_saved)
    gm = fx.GraphModule(torch.nn.Module(), graph)
    tracing_ctx = _make_tracing_ctx(
        fake_mode, _make_fw_metadata(saved_tensor_is_graph_input=[False])
    )

    out_inputs, indices = layout_utils.restride_bw_dynamic_inputs_to_contiguous(
        gm, [real_tensor], [True], tracing_ctx
    )

    self.assertEqual(indices, ())
    self.assertIs(out_inputs[0], real_tensor)
    self.assertIs(ph_saved.meta["val"], real_tensor)

  @parameterized.named_parameters(
      dict(testcase_name="aligned_with_tangent", num_opaque=0),
      dict(testcase_name="aligned_with_opaque_object", num_opaque=1),
  )
  def test_restride_bw_aligned_post_saved_desc_restrides(self, num_opaque: int):
    tangent_desc = aot_descriptors.TangentAOTInput(
        aot_descriptors.PlainAOTOutput(0)
    )
    fake_mode, gm, example_inputs, ph_saved, ph_post = (
        _build_post_saved_bw_case(num_opaque, tangent_desc)
    )
    saved, post_saved = example_inputs[0], example_inputs[-1]
    # Omit `saved_tensor_is_graph_input` to match PyTorch < 2.14.
    fw_metadata = _make_fw_metadata(num_opaque_objects_saved_for_bw=num_opaque)
    tracing_ctx = _make_tracing_ctx(fake_mode, fw_metadata)

    out_inputs, indices = layout_utils.restride_bw_dynamic_inputs_to_contiguous(
        gm, example_inputs, [True], tracing_ctx
    )

    self.assertEqual(indices, (0,))
    self.assertIsNot(ph_saved.meta["val"], saved)
    self.assertIs(out_inputs[0], ph_saved.meta["val"])
    self.assertIs(ph_post.meta["val"], post_saved)

  @parameterized.named_parameters(
      dict(
          testcase_name="shifted_into_tangent",
          post_saved_desc=aot_descriptors.TangentAOTInput(
              aot_descriptors.PlainAOTOutput(0)
          ),
          saved_tensor_is_graph_input=_UNSET,
      ),
      dict(
          testcase_name="shifted_into_backward_token",
          post_saved_desc=aot_descriptors.BackwardTokenAOTInput(0),
          saved_tensor_is_graph_input=_UNSET,
      ),
      dict(
          testcase_name="shifted_into_philox_seed",
          post_saved_desc=aot_descriptors.PhiloxBackwardSeedAOTInput(),
          saved_tensor_is_graph_input=_UNSET,
      ),
      dict(
          testcase_name="shifted_into_philox_base_offset",
          post_saved_desc=aot_descriptors.PhiloxBackwardBaseOffsetAOTInput(),
          saved_tensor_is_graph_input=_UNSET,
      ),
      dict(
          testcase_name="shifted_despite_matching_saved_tensor_is_graph_input",
          post_saved_desc=aot_descriptors.TangentAOTInput(
              aot_descriptors.PlainAOTOutput(0)
          ),
          saved_tensor_is_graph_input=[False, False],
      ),
  )
  def test_restride_bw_shifted_post_saved_desc_bails_out(
      self,
      post_saved_desc: aot_descriptors.AOTInput,
      saved_tensor_is_graph_input: Sequence[bool] | object,
  ):
    fake_mode, gm, example_inputs, ph_saved, ph_post = (
        _build_post_saved_bw_case(0, post_saved_desc)
    )
    saved, post_saved = example_inputs[0], example_inputs[-1]
    fw_metadata = _make_fw_metadata(
        tensors_saved_for_backwards_slice=slice(0, 2),
        saved_tensor_is_graph_input=saved_tensor_is_graph_input,
    )
    tracing_ctx = _make_tracing_ctx(fake_mode, fw_metadata)

    out_inputs, indices = layout_utils.restride_bw_dynamic_inputs_to_contiguous(
        gm, example_inputs, [True, True], tracing_ctx
    )

    self.assertEqual(indices, ())
    self.assertIs(out_inputs, example_inputs)
    self.assertIs(ph_saved.meta["val"], saved)
    self.assertIs(ph_post.meta["val"], post_saved)

  @parameterized.named_parameters(
      (
          "lifted_effect_token",
          False,
          [False, False, True, False, True, False, False],
      ),
      (
          "unlifted_effect_token",
          True,
          [False, True, False, True, False, False],
      ),
  )
  def test_restride_bw_maps_indices_and_rewrites_reachable_views(
      self, unlift_effect_tokens: bool, fw_mask: Sequence[bool]
  ):
    fake_mode, s0 = _make_fake_mode_and_symint()
    with fake_mode:
      saved_transposed = torch.empty((s0, 4)).transpose(0, 1)
      saved_unmarked = torch.empty((s0, 4)).transpose(0, 1)
      saved_contiguous = torch.empty((s0, 4))
      saved_static = torch.empty((4, 3)).transpose(0, 1)
      tangent = torch.empty((4, s0)).transpose(0, 1)
      meta_src = torch.empty((4, s0))
      setattr(meta_src, "_is_pinned_host", True)

    graph = fx.Graph()
    ph_transposed = graph.placeholder("saved_transposed")
    ph_transposed.meta["val"] = saved_transposed
    ph_transposed.meta["tensor_meta"] = _make_tensor_meta()
    # Create `ph_sym` after `ph_transposed` and prepend it so graph order
    # differs from placeholder creation order (`find_nodes(..., sort=True)`).
    ph_sym = graph.placeholder("s0")
    ph_sym.meta["val"] = s0
    ph_transposed.prepend(ph_sym)
    ph_unmarked = graph.placeholder("saved_unmarked")
    ph_unmarked.meta["val"] = saved_unmarked
    ph_contiguous = graph.placeholder("saved_contiguous")
    ph_contiguous.meta["val"] = saved_contiguous
    ph_static = graph.placeholder("saved_static")
    ph_static.meta["val"] = saved_static
    ph_tangent = graph.placeholder("tangent")
    ph_tangent.meta["val"] = tangent

    def _transpose_and_view(node: fx.Node) -> fx.Node:
      transposed_node = graph.call_function(aten.transpose.int, (node, 0, 1))
      return graph.call_function(aten.view.default, (transposed_node, [-1]))

    view_transposed = _transpose_and_view(ph_transposed)
    view_unmarked = _transpose_and_view(ph_unmarked)
    view_contiguous = graph.call_function(
        aten.view.default, (ph_contiguous, [-1])
    )
    view_static = _transpose_and_view(ph_static)
    view_tangent = _transpose_and_view(ph_tangent)
    graph.output((
        view_transposed,
        view_unmarked,
        view_contiguous,
        view_static,
        view_tangent,
    ))
    gm = fx.GraphModule(torch.nn.Module(), graph)

    # 1 leading user output (False), 4 saved tensors (slice(1, -1)), and 1
    # trailing saved SymInt (False), matching ViewAndMutationMeta.
    fw_metadata = _make_fw_metadata(
        num_symints_saved_for_bw=1,
        tensors_saved_for_backwards_slice=slice(1, -1),
        tokens={"tok0": object()},
        saved_tensor_is_graph_input=[False, False, False, False],
    )
    tracing_ctx = _make_tracing_ctx(fake_mode, fw_metadata)
    example_inputs = [
        s0,
        meta_src,
        saved_unmarked,
        saved_contiguous,
        saved_static,
        tangent,
    ]

    with functorch_config.patch(unlift_effect_tokens=unlift_effect_tokens):
      num_lifted_tokens = layout_utils.count_lifted_effect_tokens(tracing_ctx)
    # Flip the global config before backward to mirror lazy backward lowering.
    with functorch_config.patch(unlift_effect_tokens=not unlift_effect_tokens):
      new_inputs, indices = (
          layout_utils.restride_bw_dynamic_inputs_to_contiguous(
              gm,
              example_inputs,
              fw_mask,
              tracing_ctx,
              num_lifted_tokens=num_lifted_tokens,
          )
      )

    self.assertEqual(indices, (1,))
    restrided = new_inputs[1]
    self.assertIsInstance(restrided, torch.Tensor)
    self.assertTrue(
        symbolic_shapes.statically_known_true(restrided.stride()[0] == s0)
    )
    self.assertEqual(restrided.stride()[1], 1)
    self.assertEqual(restrided.storage_offset(), 0)
    self.assertIs(ph_transposed.meta["val"], restrided)
    self.assertEqual(
        ph_transposed.meta["tensor_meta"].memory_format, torch.contiguous_format
    )
    self.assertTrue(getattr(restrided, "_is_pinned_host"))
    self.assertIs(new_inputs[2], saved_unmarked)
    self.assertIsNot(new_inputs[3], saved_contiguous)
    self.assertIs(ph_contiguous.meta["val"], new_inputs[3])
    self.assertIs(new_inputs[4], saved_static)
    self.assertIs(new_inputs[5], tangent)

    self.assertEqual(view_transposed.target, aten.reshape.default)
    self.assertEqual(view_unmarked.target, aten.view.default)
    self.assertEqual(view_contiguous.target, aten.view.default)
    self.assertEqual(view_static.target, aten.view.default)
    self.assertEqual(view_tangent.target, aten.view.default)
    with fake_mode:
      gm(*new_inputs)

  def test_restride_bw_restrides_concretized_symint_saved_activation(self):
    fake_mode, s0 = _make_fake_mode_and_symint(hint=6)
    with fake_mode:
      saved = torch.empty((s0, 4)).transpose(0, 1)
    # Simulate a later forward submodule concretizing `s0` in `ShapeEnv` after
    # an earlier compiled TPU submodule already marked this output as dynamic.
    self.assertTrue(bool(s0 == 6))
    self.assertIsInstance(saved.shape[1], torch.SymInt)
    self.assertFalse(symbolic_shapes.has_free_symbols(saved.shape))

    graph = fx.Graph()
    ph_saved = graph.placeholder("saved")
    ph_saved.meta["val"] = saved
    ph_saved.meta["tensor_meta"] = _make_tensor_meta()
    transposed = graph.call_function(aten.transpose.int, (ph_saved, 0, 1))
    view_node = graph.call_function(aten.view.default, (transposed, [-1]))
    graph.output(view_node)
    gm = fx.GraphModule(torch.nn.Module(), graph)
    tracing_ctx = _make_tracing_ctx(
        fake_mode, _make_fw_metadata(saved_tensor_is_graph_input=[False])
    )

    new_inputs, indices = layout_utils.restride_bw_dynamic_inputs_to_contiguous(
        gm, [saved], [True], tracing_ctx
    )

    self.assertEqual(indices, (0,))
    restrided = new_inputs[0]
    self.assertIsInstance(restrided, torch.Tensor)
    self.assertTrue(
        symbolic_shapes.statically_known_true(restrided.stride()[0] == 6)
    )
    self.assertEqual(restrided.stride()[1], 1)
    self.assertEqual(restrided.storage_offset(), 0)
    self.assertIs(ph_saved.meta["val"], restrided)
    self.assertEqual(
        ph_saved.meta["tensor_meta"].memory_format, torch.contiguous_format
    )
    self.assertEqual(view_node.target, aten.reshape.default)
    with fake_mode:
      gm(*new_inputs)

  def test_restride_bw_with_real_aot_autograd_metadata(self):
    captured: dict[str, Any] = {}

    def fw_compiler(
        gm: fx.GraphModule, example_inputs: Sequence[Any]
    ) -> Callable[..., Any]:
      del example_inputs
      tracing_ctx = _guards.TracingContext.try_get()
      captured["num_lifted_tokens"] = layout_utils.count_lifted_effect_tokens(
          tracing_ctx
      )
      output_node = next(
          n for n in reversed(gm.graph.nodes) if n.op == "output"
      )
      raw_outputs = output_node.args[0]
      self.assertIsInstance(raw_outputs, (tuple, list))
      fw_mask = [
          isinstance(node, fx.Node)
          and node.op != "placeholder"
          and isinstance(node.meta.get("val"), torch.Tensor)
          and symbolic_shapes.has_free_symbols(node.meta["val"].shape)
          for node in raw_outputs
      ]
      captured["fw_mask"] = fw_mask

      def run_fw(*args: Any) -> tuple[Any, ...]:
        outs = gm(*args)
        # Clone to simulate PJRT returning fresh contiguous offset-0 buffers
        # (`.contiguous()` keeps a non-zero `storage_offset` on row-major
        # slices).
        return tuple(
            out.clone(memory_format=torch.contiguous_format)
            if is_dyn and isinstance(out, torch.Tensor)
            else out
            for out, is_dyn in zip(outs, fw_mask, strict=True)
        )

      return run_fw

    def bw_compiler(
        gm: fx.GraphModule, example_inputs: Sequence[Any]
    ) -> fx.GraphModule:
      tracing_ctx = _guards.TracingContext.try_get()
      new_inputs, indices = (
          layout_utils.restride_bw_dynamic_inputs_to_contiguous(
              gm,
              example_inputs,
              captured["fw_mask"],
              tracing_ctx,
              num_lifted_tokens=captured["num_lifted_tokens"],
          )
      )
      placeholders = gm.graph.find_nodes(op="placeholder", sort=True)
      captured["indices"] = indices
      captured["restrided"] = [
          (new_inputs[idx], placeholders[idx].meta["val"]) for idx in indices
      ]
      return gm

    def fn(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
      act = x.sin()[2:]
      return act @ weight

    x_ref = torch.randn(6, 4, requires_grad=True)
    w_ref = torch.randn(4, 3, requires_grad=True)
    x = x_ref.detach().clone().requires_grad_(True)
    weight = w_ref.detach().clone().requires_grad_(True)
    torch._dynamo.mark_dynamic(x, 0, min=4, max=12)  # pylint: disable=protected-access

    compiled_fn = torch.compile(
        fn,
        backend=dynamo_common.aot_autograd(
            fw_compiler=fw_compiler,
            bw_compiler=bw_compiler,
            partition_fn=partitioners.default_partition,
        ),
    )
    out_ref = fn(x_ref, w_ref)
    out_ref.sum().backward()
    out = compiled_fn(x, weight)
    out.sum().backward()

    self.assertEqual(captured["num_lifted_tokens"], 0)
    self.assertNotEmpty(captured["indices"])
    for new_input, placeholder_val in captured["restrided"]:
      self.assertIs(placeholder_val, new_input)
      self.assertEqual(new_input.storage_offset(), 0)
      self.assertEqual(new_input.stride(), (4, 1))
    test_utils.assert_close(out.detach(), out_ref.detach())
    test_utils.assert_close(x.grad, x_ref.grad)
    test_utils.assert_close(weight.grad, w_ref.grad)


if __name__ == "__main__":
  absltest.main()
