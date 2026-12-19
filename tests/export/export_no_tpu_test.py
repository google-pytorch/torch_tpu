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


if __name__ == "__main__":
  absltest.main()
