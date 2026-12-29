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

from collections.abc import Callable
import operator
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch._dynamo import source as dynamo_source
from torch._functorch._aot_autograd import descriptors as _aot_descriptors
from torch._subclasses import fake_tensor as fake_tensor_mod
from torch.fx.experimental import symbolic_shapes
from torch_tpu._internal.compile import _backend
from torch_tpu._internal.compile import compiler
from torch_tpu._internal.utils import test_utils as utils
from tests import seed_test_utils

# CPU-only test hosts do not auto-register the TPU PrivateUse1 backend name.
if torch._C._get_privateuse1_backend_name() != "tpu":  # pylint: disable=protected-access
  torch.utils.rename_privateuse1_backend("tpu")


class CompilerHelpersTest(seed_test_utils.RepeatableTest):

  @parameterized.named_parameters(
      dict(
          testcase_name="contiguous_full_storage",
          make_value=lambda: torch.zeros(4, 8),
          expected=True,
      ),
      dict(
          testcase_name="scalar",
          make_value=lambda: torch.tensor(1.0),
          expected=True,
      ),
      dict(
          testcase_name="empty",
          make_value=lambda: torch.empty(0, 4),
          expected=True,
      ),
      dict(
          testcase_name="none",
          make_value=lambda: None,
          expected=False,
      ),
      dict(
          testcase_name="int",
          make_value=lambda: 42,
          expected=False,
      ),
      dict(
          testcase_name="sparse_non_strided",
          make_value=lambda: torch.sparse_coo_tensor(
              torch.tensor([[0], [1]]), torch.tensor([1.0]), (2, 2)
          ),
          expected=False,
      ),
      dict(
          testcase_name="nonzero_storage_offset",
          make_value=lambda: torch.zeros(4, 8)[1:],
          expected=False,
      ),
      dict(
          testcase_name="partial_slice_zero_offset",
          make_value=lambda: torch.zeros(4, 8)[:2],
          expected=False,
      ),
      dict(
          testcase_name="transposed",
          make_value=lambda: torch.zeros(4, 8).t(),
          expected=False,
      ),
      dict(
          testcase_name="strided_slice",
          make_value=lambda: torch.zeros(4, 8)[:, ::2],
          expected=False,
      ),
  )
  def test_is_full_storage_contiguous(
      self, make_value: Callable[[], Any], expected: bool
  ):
    self.assertEqual(
        compiler.is_full_storage_contiguous(make_value()), expected
    )

  def test_is_full_storage_contiguous_symbolic_fake_tensor(self):
    shape_env = symbolic_shapes.ShapeEnv()
    with fake_tensor_mod.FakeTensorMode(shape_env=shape_env):
      sym_dim = shape_env.create_unbacked_symint()
      symbolic_tensor = torch.empty((sym_dim, 8))
      self.assertFalse(compiler.is_full_storage_contiguous(symbolic_tensor))

  def test_mark_pinned_host_inputs_preserves_descriptor_without_top_level_reload(
      self,
  ):
    graph = torch.fx.Graph()
    p0 = graph.placeholder("p0")
    p1 = graph.placeholder("p1")
    desc0 = _aot_descriptors.PlainAOTInput(0)
    desc1 = _aot_descriptors.PlainAOTInput(1)
    p0.meta["desc"] = desc0
    p1.meta["desc"] = desc1
    graph.output((p0, p1))
    gm = torch.fx.GraphModule({}, graph)

    with fake_tensor_mod.FakeTensorMode():
      fake_inputs = [
          torch.empty((4,), device="tpu"),
          torch.empty((4,), device="tpu"),
      ]
      fake_inputs[0]._is_pinned_host = True  # pylint: disable=protected-access
      pinned_descs = _backend._get_pinned_host_inputs(fake_inputs[0], desc0)  # pylint: disable=protected-access
      self.assertEqual(pinned_descs, {desc0})
      self.assertEmpty(_backend._get_pinned_host_inputs(fake_inputs[1], desc1))  # pylint: disable=protected-access

      fresh_fakes = [
          torch.empty((4,), device="tpu"),
          torch.empty((4,), device="tpu"),
      ]
      _backend._mark_pinned_host_inputs(gm, fresh_fakes, pinned_descs)  # pylint: disable=protected-access
      self.assertTrue(compiler.is_pinned_host_tensor(fresh_fakes[0]))
      self.assertFalse(compiler.is_pinned_host_tensor(fresh_fakes[1]))


class _UnrunnableArtifact(compiler.CompiledArtifact):

  def __call__(self, *args: Any, **kwargs: Any) -> Any:
    raise AssertionError("The test only compiles.")

  def __reduce__(self):
    return (_UnrunnableArtifact, ())


class TpuBackendTest(seed_test_utils.RepeatableTest):

  def test_static_compile_keeps_int_inputs_concrete(self):
    # An int input that sizes a buffer: `s // 8 * 8` rows, as for an
    # all-gather over 8 ranks.
    graph = torch.fx.Graph()
    s = graph.placeholder("s")
    x = graph.placeholder("x")
    rows = graph.call_function(
        operator.mul, (graph.call_function(operator.floordiv, (s, 8)), 8)
    )
    buf = graph.call_function(torch.zeros, ((rows, 16),), {"device": "tpu"})
    graph.output((graph.call_function(torch.add, (buf, x)),))
    gm = torch.fx.GraphModule({}, graph)
    # A static compile for one size, from a FakeTensorMode with a ShapeEnv.
    fake_mode = fake_tensor_mod.FakeTensorMode(
        shape_env=symbolic_shapes.ShapeEnv()
    )
    with fake_mode:
      x_fake = torch.empty((512, 16), device="tpu")
    lowered = []

    def lower(unused_self, graph_module, *unused_args, **unused_kwargs):
      lowered.append(graph_module)
      return _UnrunnableArtifact()

    # Only the TPU lowering is replaced; it needs a TPU.
    with (
        mock.patch.object(
            compiler.StaticCompiler,
            "_compile",
            autospec=True,
            side_effect=lower,
        ),
        torch._guards.tracing(torch._guards.TracingContext(fake_mode)),  # pylint: disable=protected-access
    ):
      _backend.TpuBackend()(gm, [512, x_fake])

    sizes = [
        size
        for graph_module in lowered
        for node in graph_module.graph.nodes
        if isinstance(val := node.meta.get("val"), torch.Tensor)
        for size in val.shape
    ]
    self.assertNotEmpty(sizes)
    self.assertEmpty([size for size in sizes if isinstance(size, torch.SymInt)])

  def test_static_compile_with_int_and_traced_real_inputs(self):
    # An int input next to a real tensor that the TracingContext holds a
    # symbolic context for, as Dynamo does: aot_autograd must not re-fakify
    # that tensor with static shapes.
    graph = torch.fx.Graph()
    s = graph.placeholder("s")
    x = graph.placeholder("x")
    rows = graph.call_function(
        operator.mul, (graph.call_function(operator.floordiv, (s, 8)), 8)
    )
    buf = graph.call_function(torch.zeros, ((rows, 16),))
    graph.output((graph.call_function(torch.add, (buf, x)),))
    gm = torch.fx.GraphModule({}, graph)
    fake_mode = fake_tensor_mod.FakeTensorMode(
        shape_env=symbolic_shapes.ShapeEnv()
    )
    x_real = torch.randn(512, 16)
    context = torch._guards.TracingContext(fake_mode)  # pylint: disable=protected-access
    context.tensor_to_context[x_real] = symbolic_shapes.StatefulSymbolicContext(
        dynamic_sizes=[symbolic_shapes.DimDynamic.STATIC] * 2,
        constraint_sizes=[None] * 2,
        tensor_source=dynamo_source.LocalSource("x"),
    )
    with torch._guards.tracing(context):  # pylint: disable=protected-access
      compiled = _backend.TpuBackend()(gm, [512, x_real])
    utils.assert_close(compiled(512, x_real)[0], x_real)

  def test_dynamo_compile_of_real_inputs(self):
    # Dynamo hands the backend real tensors and keeps a symbolic context for
    # each in the TracingContext, so aot_autograd must not re-fakify them with
    # static shapes.
    model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.GELU()).eval()
    x = torch.randn(4, 8)
    compiled = torch.compile(model, backend=_backend.TpuBackend())
    with torch.inference_mode():
      utils.assert_close(compiled(x), model(x))


if __name__ == "__main__":
  absltest.main()
