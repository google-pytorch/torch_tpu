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

"""Tests deviceless FX tracing on hosts without TPU hardware."""

import operator

from absl.testing import absltest
import torch
import torch.export
from torch_tpu._internal import testing as tt_testing
from torch_tpu._internal.compile import nested_compile_region
from torch_tpu._internal.compile import scan as _scan  # noqa: F401  # pylint: disable=unused-import
from torch_tpu._internal.compile import tpu_torch_compile
from torch_tpu._internal.export import export as torch_tpu_export


class ExportNoTpuTest(
    absltest.TestCase  # ABSLTEST_OK=Deterministic deviceless FX tracing tests.
):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    if tt_testing.has_tpu_device_nodes():
      raise absltest.SkipTest(
          "Host has VFIO/accel device files, so PjRt initialization may be "
          "attempted."
      )

  def setUp(self):
    super().setUp()
    self.assertFalse(tt_testing.pjrt_init_attempted())

  def test_deviceless_trace_factory_pin_memory_and_rng_without_pjrt_init(self):
    backend = torch._C._get_privateuse1_backend_name()  # pylint: disable=protected-access
    self.assertEqual(backend, "privateuseone")

    self.assertFalse(torch_tpu_export.is_deviceless_tracing())
    with torch_tpu_export.deviceless_tracing():
      self.assertTrue(torch_tpu_export.is_deviceless_tracing())
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Tests nested restore.
          RuntimeError, "inner"
      ):
        with torch_tpu_export.deviceless_tracing():
          self.assertTrue(torch_tpu_export.is_deviceless_tracing())
          raise RuntimeError("inner")
      self.assertTrue(torch_tpu_export.is_deviceless_tracing())
    self.assertFalse(torch_tpu_export.is_deviceless_tracing())

    class _FactoryPinMemoryAndRngMod(torch.nn.Module):

      def forward(self, x: torch.Tensor) -> torch.Tensor:
        pinned = torch.zeros_like(
            torch.empty(4, dtype=torch.float32, device="cpu", pin_memory=True)
        )
        zeros = torch.zeros(4, dtype=torch.float32, device="cpu")
        noise = torch.rand(4, dtype=torch.float32, device="cpu")
        return x + pinned + zeros + noise

    class _MetaFactoryMod(torch.nn.Module):

      def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + torch.ones(4, dtype=torch.float32, device="meta")

    exported = torch.export.export(
        _FactoryPinMemoryAndRngMod(),
        (torch.ones(4, dtype=torch.float32),),
        strict=False,
    )
    with torch.device("meta"):
      meta_exported = torch.export.export(
          _MetaFactoryMod(),
          (torch.empty(4, dtype=torch.float32),),
          strict=False,
      )
    self.assertTrue(
        any(
            node.kwargs.get("pin_memory") is True
            for node in exported.graph_module.graph.nodes
        )
    )

    with torch_tpu_export.deviceless_tracing():
      placeholder = tpu_torch_compile.placeholder([4], torch.float32)
    self.assertEqual(placeholder.device.type, backend)

    traced = torch_tpu_export._trace_fx_graph(  # pylint: disable=protected-access
        exported.graph_module, [placeholder], deviceless=True
    )
    self.assertFalse(traced.is_noop)
    self.assertTrue(traced.updates_default_generator_state)
    self.assertLen(traced.argument_tensors, 2)
    self.assertLen(traced.result_tensors, 2)
    self.assertEqual(traced.result_tensors[0].device.type, backend)

    meta_traced = torch_tpu_export._trace_fx_graph(  # pylint: disable=protected-access
        meta_exported.graph_module, [placeholder], deviceless=True
    )
    self.assertFalse(meta_traced.is_noop)
    self.assertLen(meta_traced.result_tensors, 1)
    self.assertEqual(meta_traced.result_tensors[0].device.type, backend)
    self.assertFalse(tt_testing.pjrt_init_attempted())

  def test_deviceless_while_loop_select_on_unrenamed_privateuse1(self):
    backend = torch._C._get_privateuse1_backend_name()  # pylint: disable=protected-access
    self.assertEqual(backend, "privateuseone")

    cond_graph = torch.fx.Graph()
    c_i = cond_graph.placeholder("i")
    _ = cond_graph.placeholder("acc")
    _ = cond_graph.placeholder("tbl")
    cond_graph.output(
        cond_graph.call_function(torch.ops.aten.lt.Scalar, (c_i, 2))
    )
    cond_gm = torch.fx.GraphModule({}, cond_graph)

    body_graph = torch.fx.Graph()
    b_i = body_graph.placeholder("i")
    b_acc = body_graph.placeholder("acc")
    b_tbl = body_graph.placeholder("tbl")
    # Build the FakeTensor backward pattern where `_local_scalar_dense` feeds
    # only `aten.select.int` across an unrenamed `privateuse1` carry/input.
    scalar_idx = body_graph.call_function(
        torch.ops.aten._local_scalar_dense.default,  # pylint: disable=protected-access
        (b_i,),
    )
    selected = body_graph.call_function(
        torch.ops.aten.select.int, (b_tbl, 0, scalar_idx)
    )
    next_i = body_graph.call_function(torch.ops.aten.add.Tensor, (b_i, 1))
    next_acc = body_graph.call_function(
        torch.ops.aten.add.Tensor, (b_acc, selected)
    )
    body_graph.output((next_i, next_acc))
    body_gm = torch.fx.GraphModule({}, body_graph)

    outer_root = torch.nn.Module()
    outer_root.cond_fn = cond_gm
    outer_root.body_fn = body_gm
    outer_graph = torch.fx.Graph()
    p_i = outer_graph.placeholder("i")
    p_acc = outer_graph.placeholder("acc")
    p_tbl = outer_graph.placeholder("tbl")
    g_cond = outer_graph.get_attr("cond_fn")
    g_body = outer_graph.get_attr("body_fn")
    loop_out = outer_graph.call_function(
        torch.ops.higher_order.while_loop,
        (g_cond, g_body, (p_i, p_acc), (p_tbl,)),
    )
    outer_graph.output(
        outer_graph.call_function(operator.getitem, (loop_out, 1))
    )
    outer_gm = torch.fx.GraphModule(outer_root, outer_graph)

    with torch_tpu_export.deviceless_tracing():
      t_i = tpu_torch_compile.placeholder([], torch.int32)
      t_acc = tpu_torch_compile.placeholder([4], torch.float32)
      t_tbl = tpu_torch_compile.placeholder([2, 4], torch.float32)
    self.assertEqual(t_i.device.type, backend)

    traced = torch_tpu_export._trace_fx_graph(  # pylint: disable=protected-access
        outer_gm, [t_i, t_acc, t_tbl], deviceless=True
    )
    self.assertFalse(traced.is_noop)
    self.assertLen(traced.result_tensors, 1)
    self.assertEqual(traced.result_tensors[0].device.type, backend)
    self.assertEqual(tuple(traced.result_tensors[0].shape), (4,))
    self.assertFalse(tt_testing.pjrt_init_attempted())

  def test_deviceless_scan_preserves_outer_rng_and_exception_state(self):
    backend = torch._C._get_privateuse1_backend_name()  # pylint: disable=protected-access
    self.assertEqual(backend, "privateuseone")

    body_graph = torch.fx.Graph()
    b_carry = body_graph.placeholder("carry")
    b_elem = body_graph.placeholder("elem")
    next_carry = body_graph.call_function(
        torch.ops.aten.add.Tensor, (b_carry, b_elem)
    )
    step_out = body_graph.call_function(
        torch.ops.aten.mul.Scalar, (next_carry, 2.0)
    )
    body_graph.output((next_carry, step_out))
    body_gm = torch.fx.GraphModule({}, body_graph)

    outer_root = torch.nn.Module()
    outer_root.combine_fn = body_gm
    outer_graph = torch.fx.Graph()
    p_init = outer_graph.placeholder("init")
    p_xs = outer_graph.placeholder("xs")
    g_combine = outer_graph.get_attr("combine_fn")
    scan_out = outer_graph.call_function(
        torch.ops.higher_order.scan,
        (g_combine, [p_init], [p_xs], []),
    )
    final_carry = outer_graph.call_function(operator.getitem, (scan_out, 0))
    noise = outer_graph.call_function(
        torch.ops.aten.rand.default,
        ([4],),
        {"dtype": torch.float32, "device": torch.device("cpu")},
    )
    outer_graph.output(
        outer_graph.call_function(
            torch.ops.aten.add.Tensor, (final_carry, noise)
        )
    )
    outer_gm = torch.fx.GraphModule(outer_root, outer_graph)

    with torch_tpu_export.deviceless_tracing():
      t_init = tpu_torch_compile.placeholder([4], torch.float32)
      t_xs = tpu_torch_compile.placeholder([3, 4], torch.float32)

    traced = torch_tpu_export._trace_fx_graph(  # pylint: disable=protected-access
        outer_gm, [t_init, t_xs], deviceless=True
    )
    self.assertFalse(traced.is_noop)
    self.assertTrue(traced.updates_default_generator_state)
    self.assertLen(traced.result_tensors, 2)
    self.assertEqual(traced.result_tensors[0].device.type, backend)
    self.assertEqual(tuple(traced.result_tensors[0].shape), (4,))
    mlir_mod = tpu_torch_compile.build_mlir(
        result_tensors=traced.result_tensors,
        argument_tensors=traced.argument_tensors,
    )
    self.assertIn(
        "stablehlo.while", tpu_torch_compile.serialize_mlir_text(mlir_mod)
    )
    self.assertFalse(tt_testing.pjrt_init_attempted())

    # Exception inside a nested scan must restore outer deviceless and
    # generator scope without initializing PJRT.
    def _boom(*_):
      raise RuntimeError("deviceless scan boom")

    bad_body_graph = torch.fx.Graph()
    _ = bad_body_graph.placeholder("carry")
    _ = bad_body_graph.placeholder("elem")
    bad_body_graph.output(bad_body_graph.call_function(_boom, ()))
    bad_body_gm = torch.fx.GraphModule({}, bad_body_graph)
    bad_root = torch.nn.Module()
    bad_root.combine_fn = bad_body_gm
    bad_outer_graph = torch.fx.Graph()
    bp_init = bad_outer_graph.placeholder("init")
    bp_xs = bad_outer_graph.placeholder("xs")
    bg_combine = bad_outer_graph.get_attr("combine_fn")
    bad_outer_graph.output(
        bad_outer_graph.call_function(
            torch.ops.higher_order.scan,
            (bg_combine, [bp_init], [bp_xs], []),
        )
    )
    bad_outer_gm = torch.fx.GraphModule(bad_root, bad_outer_graph)

    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Tests exception cleanup.
        RuntimeError, "deviceless scan boom"
    ):
      torch_tpu_export._trace_fx_graph(  # pylint: disable=protected-access
          bad_outer_gm, [t_init, t_xs], deviceless=True
      )
    self.assertFalse(torch_tpu_export.is_deviceless_tracing())
    self.assertFalse(tt_testing.pjrt_init_attempted())

    # A subsequent trace with RNG still succeeds cleanly.
    traced_after = torch_tpu_export._trace_fx_graph(  # pylint: disable=protected-access
        outer_gm, [t_init, t_xs], deviceless=True
    )
    self.assertTrue(traced_after.updates_default_generator_state)
    self.assertFalse(tt_testing.pjrt_init_attempted())

  def test_deviceless_cold_nested_region_preserves_outer_rng_and_exception(
      self,
  ):
    backend = torch._C._get_privateuse1_backend_name()  # pylint: disable=protected-access
    self.assertEqual(backend, "privateuseone")
    nested_compile_region.clear_cache()

    sub_graph = torch.fx.Graph()
    s_x = sub_graph.placeholder("x")
    sub_graph.output((
        sub_graph.call_function(torch.ops.aten.add.Tensor, (s_x, s_x)),
    ))
    sub_gm = torch.fx.GraphModule({}, sub_graph)

    outer_root = torch.nn.Module()
    outer_root.sub_mod = sub_gm
    outer_graph = torch.fx.Graph()
    p_x = outer_graph.placeholder("x")
    g_sub = outer_graph.get_attr("sub_mod")
    sub_out = outer_graph.call_function(
        torch.ops.higher_order.invoke_subgraph,
        (g_sub, "cold_deviceless_region", p_x),
    )
    sub_tensor = outer_graph.call_function(operator.getitem, (sub_out, 0))
    noise = outer_graph.call_function(
        torch.ops.aten.rand.default,
        ([4],),
        {"dtype": torch.float32, "device": torch.device("cpu")},
    )
    outer_graph.output(
        outer_graph.call_function(
            torch.ops.aten.add.Tensor, (sub_tensor, noise)
        )
    )
    outer_gm = torch.fx.GraphModule(outer_root, outer_graph)

    with torch_tpu_export.deviceless_tracing():
      t_x = tpu_torch_compile.placeholder([4], torch.float32)

    traced = torch_tpu_export._trace_fx_graph(  # pylint: disable=protected-access
        outer_gm, [t_x], deviceless=True
    )
    self.assertFalse(traced.is_noop)
    self.assertTrue(traced.updates_default_generator_state)
    self.assertLen(traced.result_tensors, 2)
    self.assertEqual(traced.result_tensors[0].device.type, backend)
    self.assertEqual(tuple(traced.result_tensors[0].shape), (4,))
    self.assertFalse(tt_testing.pjrt_init_attempted())

    # Exception inside a cold nested compile region must restore outer
    # deviceless and generator state without touching PJRT.
    nested_compile_region.clear_cache()

    def _boom(*_):
      raise RuntimeError("deviceless nested region boom")

    bad_sub_graph = torch.fx.Graph()
    _ = bad_sub_graph.placeholder("x")
    bad_sub_graph.output((bad_sub_graph.call_function(_boom, ()),))
    bad_sub_gm = torch.fx.GraphModule({}, bad_sub_graph)
    bad_root = torch.nn.Module()
    bad_root.sub_mod = bad_sub_gm
    bad_outer_graph = torch.fx.Graph()
    bp_x = bad_outer_graph.placeholder("x")
    bg_sub = bad_outer_graph.get_attr("sub_mod")
    bad_outer_graph.output(
        bad_outer_graph.call_function(
            torch.ops.higher_order.invoke_subgraph,
            (bg_sub, "cold_deviceless_boom", bp_x),
        )
    )
    bad_outer_gm = torch.fx.GraphModule(bad_root, bad_outer_graph)

    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Tests exception cleanup.
        RuntimeError, "deviceless nested region boom"
    ):
      torch_tpu_export._trace_fx_graph(  # pylint: disable=protected-access
          bad_outer_gm, [t_x], deviceless=True
      )
    self.assertFalse(torch_tpu_export.is_deviceless_tracing())
    self.assertFalse(tt_testing.pjrt_init_attempted())

    # Subsequent cold trace with RNG still succeeds without PJRT init.
    nested_compile_region.clear_cache()
    traced_after = torch_tpu_export._trace_fx_graph(  # pylint: disable=protected-access
        outer_gm, [t_x], deviceless=True
    )
    self.assertTrue(traced_after.updates_default_generator_state)
    self.assertFalse(tt_testing.pjrt_init_attempted())

  def test_trace_fx_to_mlir_normal_and_noop_without_pjrt_init(self):
    class _AddAndNoneMod(torch.nn.Module):

      def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        return (x + torch.ones(4, dtype=torch.float32, device="cpu"), None)

    exported = torch.export.export(
        _AddAndNoneMod(),
        (torch.ones(4, dtype=torch.float32),),
        strict=False,
    )
    with torch_tpu_export.deviceless_tracing():
      placeholder = tpu_torch_compile.placeholder([4], torch.float32)
      normal_mlir = torch_tpu_export.trace_fx_to_mlir(
          exported.graph_module, [placeholder]
      )
    self.assertFalse(normal_mlir.is_noop)
    self.assertIsNotNone(normal_mlir.module)
    self.assertIsNone(normal_mlir.executable)
    self.assertLen(normal_mlir.mlir_result_tensors, 1)
    self.assertIn("func.func", normal_mlir.serialize_text())
    reconstructed_dummy = torch.zeros(4, dtype=torch.float32)
    reconstructed = normal_mlir.reconstruct_fx_outputs_fn(
        [placeholder], [reconstructed_dummy]
    )
    self.assertIsInstance(reconstructed, tuple)
    self.assertLen(reconstructed, 2)
    self.assertIs(reconstructed[0], reconstructed_dummy)
    self.assertIsNone(reconstructed[1])

    noop_graph = torch.fx.Graph()
    _ = noop_graph.placeholder("x")
    noop_graph.output((None, None))
    noop_gm = torch.fx.GraphModule(torch.nn.Module(), noop_graph)
    with torch_tpu_export.deviceless_tracing():
      noop_mlir = torch_tpu_export.trace_fx_to_mlir(noop_gm, [placeholder])
    self.assertTrue(noop_mlir.is_noop)
    self.assertIsNone(noop_mlir.module)
    self.assertIsNone(noop_mlir.executable)
    self.assertEmpty(noop_mlir.mlir_result_tensors)
    self.assertEqual(
        noop_mlir.reconstruct_fx_outputs_fn([placeholder], []), (None, None)
    )
    self.assertFalse(tt_testing.pjrt_init_attempted())


if __name__ == "__main__":
  absltest.main()
