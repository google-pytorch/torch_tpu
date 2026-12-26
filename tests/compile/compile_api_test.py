# Copyright 2025 Google LLC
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

"""Directly test the PyBind11 API for compiled mode, without using Dynamo."""

from collections.abc import Callable
import functools
import itertools
import pickle
import re
import textwrap
import threading
from typing import Any, TypeAlias

from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch import _higher_order_ops
import torch._dynamo.backends.registry as backend_registry
from torch._subclasses import fake_tensor
from torch.fx.experimental.proxy_tensor import make_fx
from torch_tpu import _loader
from torch_tpu._internal import execution_mode
from torch_tpu._internal import export as torch_tpu_export
from torch_tpu._internal import testing as tt_testing
from torch_tpu._internal.compile import _backend
from torch_tpu._internal.compile import compiler
from torch_tpu._internal.compile import split_compiler
from torch_tpu._internal.compile import tpu_torch_compile
from torch_tpu._internal.compile.compiler import StaticCompiler
from torch_tpu._internal.compile.debug import TpuCompileDebug
from torch_tpu._internal.compile.dynamic import dynamic_compiler
from torch_tpu._internal.device_utils import annotations
from torch_tpu._internal.utils import test_utils as utils
from tests import seed_test_utils

try:
  # pylint: disable=g-import-not-at-top
  from torch._functorch._activation_offloading import offload_ops

  _HAS_AO_OPS = offload_ops is not None
except (ImportError, AttributeError):
  _HAS_AO_OPS = False

EagerMode: TypeAlias = execution_mode.EagerMode

# Tuning knobs for the `async_traverse_and_compile` concurrency stress tests.
_NUM_CONCURRENT_WORKERS = 4
_CONCURRENT_ITERATIONS_PER_WORKER = 3
_CONCURRENCY_TEST_TIMEOUT_SECS = 120.0
# Bounds the interleaved eager worker so it cannot spin indefinitely if the
# compile workers deadlock.
_MAX_EAGER_INTERLEAVE_ITERATIONS = 1000


@torch.compile
def global_compile_plus_one(x):
  return x + 1


# Collects `TpuCompileDebug`s of `global_compile_plus_one_with_debug_callback`.
_GLOBAL_COMPILE_DEBUGS: list[TpuCompileDebug] = []


@torch.compile(options={'debug_callback': _GLOBAL_COMPILE_DEBUGS.append})
def global_compile_plus_one_with_debug_callback(x):
  return x + 1


def eager_mode_compile_fx_graph():
  """Enable EagerMode._INTERNAL_COMPILE_FX_GRAPH.

  This prevents tensor materialization during Python execution and enables
  `build_mlir` to trace the deferred ops and generate MLIR.

  Returns:
    A context manager for setting the execution mode.
  """
  return execution_mode.set_eager_mode(EagerMode._INTERNAL_COMPILE_FX_GRAPH)


# TODO: add more test coverage for the direct compile API.
class CompileApiTest(seed_test_utils.RepeatableTest):

  def setUp(self):
    super().setUp()
    if not torch.accelerator.is_available():
      self.skipTest('TPU accelerator not available in this test environment.')
    tt_testing.reset_eager_state()
    self.device = torch.accelerator.current_accelerator()

  def test_traverse_and_compile_with_argument_layouts(self):
    x = torch.randn(2, 1, 8, 16, device=self.device, dtype=torch.bfloat16)
    y = torch.randn(2, 1, 9, 16, device=self.device, dtype=torch.bfloat16)
    torch.accelerator.synchronize(self.device)

    with eager_mode_compile_fx_graph():
      z = torch.cat([x, y], dim=-2)

    compile_result = tpu_torch_compile.traverse_and_compile(
        [z], [x, y], argument_layouts=[[3, 2, 1, 0], []]
    )
    self.assertIsNotNone(compile_result.executable)
    results = tpu_torch_compile.execute(compile_result.executable, [x, y])
    self.assertLen(results, 1)
    expected = torch.cat([x.cpu(), y.cpu()], dim=-2)
    utils.assert_close(results[0].cpu(), expected)

  def test_traverse_and_compile_with_forced_layout(self):
    # Case 1: Force default layout [1, 0]. Execution should PASS.
    with eager_mode_compile_fx_graph():
      x1 = torch.ones(2, 3, device='cpu').to(device=torch.device('tpu'))
      z1 = x1 + x1

    compile_result_pass = tpu_torch_compile.traverse_and_compile(
        [z1], [x1], argument_layouts=[[1, 0]]
    )
    self.assertIsNotNone(compile_result_pass.executable)

    input_tensor = torch.ones(2, 3, device=torch.device('tpu'))
    input_tensor.cpu()  # Force materialization

    input_layout = tpu_torch_compile.get_device_layout_if_materialized(
        input_tensor
    )
    self.assertIsNotNone(input_layout)
    self.assertEqual(input_layout[0], [1, 0])

    results_pass = tpu_torch_compile.execute(
        compile_result_pass.executable, [input_tensor]
    )
    self.assertLen(results_pass, 1)
    results_pass[0].cpu()  # Verify it passes

    # Case 2: Force non-default layout [0, 1]. Execution should FAIL with
    # default input.
    with eager_mode_compile_fx_graph():
      x2 = torch.ones(2, 3, device='cpu').to(device=torch.device('tpu'))
      z2 = x2 + x2

    compile_result_fail = tpu_torch_compile.traverse_and_compile(
        [z2], [x2], argument_layouts=[[0, 1]]
    )
    self.assertIsNotNone(compile_result_fail.executable)

    results_fail = tpu_torch_compile.execute(
        compile_result_fail.executable, [input_tensor]
    )
    self.assertLen(results_fail, 1)

    with self.assertRaises(  # ASSERT_RAISES_OK=verifying behavior not message
        RuntimeError
    ) as err:
      results_fail[0].cpu()

    self.assertIn('layout', str(err.exception).lower())
    tt_testing.reset_eager_state()

  def test_compilation_cache_with_forced_layouts(self):
    # Enable cache (should be enabled by default, but let's be sure)
    torch.tpu._set_allow_cache(True)
    torch.tpu._clear_cache()

    initial_hits = torch.tpu._get_cache_hits()
    initial_misses = torch.tpu._get_cache_misses()

    # Compile Model 1 with forced layout [1, 0]
    with eager_mode_compile_fx_graph():
      x1 = torch.ones(2, 3, device='cpu').to(device=torch.device('tpu'))
      z1 = x1 + x1

    # First compilation: should be a MISS
    compile_result1 = tpu_torch_compile.traverse_and_compile(
        [z1], [x1], argument_layouts=[[1, 0]]
    )
    self.assertIsNotNone(compile_result1.executable)

    self.assertEqual(torch.tpu._get_cache_hits(), initial_hits)
    self.assertEqual(torch.tpu._get_cache_misses(), initial_misses + 1)

    # Compile Model 2 with same forced layout [1, 0] (same graph structure)
    with eager_mode_compile_fx_graph():
      x2 = torch.ones(2, 3, device='cpu').to(device=torch.device('tpu'))
      z2 = x2 + x2

    # Second compilation with same layout: should be a HIT
    compile_result2 = tpu_torch_compile.traverse_and_compile(
        [z2], [x2], argument_layouts=[[1, 0]]
    )
    self.assertIsNotNone(compile_result2.executable)

    self.assertEqual(torch.tpu._get_cache_hits(), initial_hits + 1)
    self.assertEqual(torch.tpu._get_cache_misses(), initial_misses + 1)

    # Compile Model 3 with DIFFERENT forced layout [0, 1]
    with eager_mode_compile_fx_graph():
      x3 = torch.ones(2, 3, device='cpu').to(device=torch.device('tpu'))
      z3 = x3 + x3

    # Third compilation with different layout: should be a MISS
    compile_result3 = tpu_torch_compile.traverse_and_compile(
        [z3], [x3], argument_layouts=[[0, 1]]
    )
    self.assertIsNotNone(compile_result3.executable)

    self.assertEqual(torch.tpu._get_cache_hits(), initial_hits + 1)
    self.assertEqual(torch.tpu._get_cache_misses(), initial_misses + 2)

  def test_traverse_and_compile_skip_middle_layout(self):
    with eager_mode_compile_fx_graph():
      x = torch.ones(2, 3, device='cpu').to(device=torch.device('tpu'))
      y = torch.ones(2, 3, device='cpu').to(device=torch.device('tpu'))
      z = torch.ones(2, 3, device='cpu').to(device=torch.device('tpu'))
      out = (x + y) * z

    # 3 arguments: x, y, z. Skip y (middle one).
    compile_result = tpu_torch_compile.traverse_and_compile(
        [out], [x, y, z], argument_layouts=[[0, 1], [], [0, 1]]
    )
    self.assertIsNotNone(compile_result.executable)

    # Verify execution with matching layouts passes
    layout = annotations.TpuLayout(minor_to_major=[0, 1])
    with annotations.LayoutContext(layout):
      input_x = torch.ones(2, 3, device='cpu').to(device=torch.device('tpu'))
      input_z = torch.ones(2, 3, device='cpu').to(device=torch.device('tpu'))

    # y keeps default layout (usually [1, 0] for 2x3)
    input_y = torch.ones(2, 3, device='cpu').to(device=torch.device('tpu'))

    results = tpu_torch_compile.execute(
        compile_result.executable, [input_x, input_y, input_z]
    )
    self.assertLen(results, 1)
    results[0].cpu()  # Verify it passes

  def test_traverse_and_compile_shared_base_takes_full_view_layout(self):
    x = torch.randn(8, 8, device=self.device, dtype=torch.bfloat16)
    torch.accelerator.synchronize(self.device)
    x_t = x.t()

    with eager_mode_compile_fx_graph():
      z = x_t + x

    # Both arguments share x's base buffer. The [0, 1] layout belongs to the
    # transposed view, so only x's [1, 0] layout may be applied to the base.
    compile_result = tpu_torch_compile.traverse_and_compile(
        [z], [x_t, x], argument_layouts=[[0, 1], [1, 0]], build_mlir_module=True
    )
    self.assertIsNotNone(compile_result.executable)
    self.assertIsNotNone(compile_result.module)
    mlir_text = tpu_torch_compile.serialize_mlir_text(compile_result.module)
    self.assertIn('mhlo.layout_mode = "{1,0}"', mlir_text)
    self.assertNotIn('mhlo.layout_mode = "{0,1}"', mlir_text)

    results = tpu_torch_compile.execute(compile_result.executable, [x_t, x])
    self.assertLen(results, 1)
    utils.assert_close(results[0].cpu(), x.cpu().t() + x.cpu())

  def test_traverse_and_compile_shared_base_conflicting_layouts_ignored(self):
    x = torch.randn(8, 8, device=self.device, dtype=torch.bfloat16)
    torch.accelerator.synchronize(self.device)
    x_view = x[:]

    with eager_mode_compile_fx_graph():
      z = x + x_view

    # Both arguments are full views of x's base buffer but request different
    # layouts, so the base buffer gets no layout.
    compile_result = tpu_torch_compile.traverse_and_compile(
        [z], [x, x_view], argument_layouts=[[1, 0], [0, 1]]
    )
    self.assertIsNotNone(compile_result.executable)

    results = tpu_torch_compile.execute(compile_result.executable, [x, x_view])
    self.assertLen(results, 1)
    utils.assert_close(results[0].cpu(), x.cpu() + x.cpu())

  def test_traverse_and_compile_view_takes_base_rank_layout(self):
    x = torch.randn(4, 8, device=self.device, dtype=torch.bfloat16)
    torch.accelerator.synchronize(self.device)
    x_row = x[0]

    with eager_mode_compile_fx_graph():
      z = x_row * 2

    # `x_row` is 1D, but its layout applies to the 2D base buffer of `x`, so
    # the layout must have the base buffer's rank.
    compile_result = tpu_torch_compile.traverse_and_compile(
        [z], [x_row], argument_layouts=[[0, 1]]
    )

    param_layouts = compile_result.executable.get_parameter_layouts()
    self.assertLen(param_layouts, 1)
    minor_to_major, _, _ = param_layouts[0]
    self.assertEqual(minor_to_major, [0, 1])

  def test_layout_context_auto_extracted_in_static_compile(self):
    layout = annotations.TpuLayout(minor_to_major=[0, 1], tiles=[[8, 128]])
    with annotations.LayoutContext(layout):
      x = torch.ones(16, 128, device='cpu').to(device=torch.device('tpu'))

    def fn(val):
      return val + 1.0

    gm = make_fx(fn, tracing_mode='fake')(x)
    compiler_instance = compiler.StaticCompiler()
    executable = compiler_instance(gm, [x])

    param_layouts = executable.parameter_layouts
    self.assertLen(param_layouts, 1)
    self.assertIsNotNone(param_layouts[0])
    minor_to_major, tiles, _ = param_layouts[0]
    self.assertEqual(minor_to_major, [0, 1])
    self.assertEqual(tiles, [[8, 128]])

  def test_compile_with_tiled_argument_layouts(self):
    """Verifies compilation and layout extraction with user-specified tiled argument layouts."""

    def fn(x):
      return x * 2.0

    x = torch.ones(16, 128, device='cpu').to(device=torch.device('tpu'))
    gm = make_fx(fn)(x)
    compiler_instance = compiler.StaticCompiler()
    executable = compiler_instance(
        gm, [x], argument_layouts=[([1, 0], [[8, 128]])]
    )

    param_layouts = executable.parameter_layouts
    self.assertLen(param_layouts, 1)
    self.assertIsNotNone(param_layouts[0])
    minor_to_major, tiles, _ = param_layouts[0]
    self.assertEqual(minor_to_major, [1, 0])
    self.assertEqual(tiles, [[8, 128]])

    res = executable(x)
    utils.assert_close(res.cpu(), x.cpu() * 2.0)

    # Verify execution with matching tiled layout on device as well
    layout = annotations.TpuLayout(minor_to_major=[1, 0], tiles=[[8, 128]])
    with annotations.LayoutContext(layout):
      tiled_x = torch.ones(16, 128, device='cpu').to(device=torch.device('tpu'))
    res_tiled = executable(tiled_x)
    utils.assert_close(res_tiled.cpu(), tiled_x.cpu() * 2.0)

  def test_get_non_default_device_layout(self):
    default_x = torch.ones(16, 128, device='cpu').to(device=torch.device('tpu'))
    self.assertIsNone(compiler.get_non_default_device_layout(default_x))

    # Non-TPU and FakeTensor inputs return None without hitting C++.
    self.assertIsNone(
        compiler.get_non_default_device_layout(torch.ones(16, 128))
    )
    with fake_tensor.FakeTensorMode():
      fake_x = torch.ones(16, 128, device='tpu')
    self.assertIsNone(compiler.get_non_default_device_layout(fake_x))

    layout = annotations.TpuLayout(minor_to_major=[0, 1])
    with annotations.LayoutContext(layout):
      custom_x = torch.ones(16, 128, device='cpu').to(
          device=torch.device('tpu')
      )
    self.assertEqual(
        compiler.get_non_default_device_layout(custom_x)[0], [0, 1]
    )

    # Views have no direct materialized buffer, so C++ returns None without
    # creating a deferred view op.
    self.assertIsNone(
        compiler.get_non_default_device_layout(custom_x.view(8, 256))
    )

    # Dynamic-shaped materialized buffers return None.
    pad_result = tpu_torch_compile.get_dynamic_pad_module(
        [([1, 4], torch.int32)], [([1], [8])]
    )
    padded = tpu_torch_compile.execute(
        pad_result.executable,
        [torch.ones(1, 4, dtype=torch.int32, device='tpu')],
        output_shapes=[tpu_torch_compile.OutputShape(is_dynamic=True)],
    )[0]
    self.assertTrue(tpu_torch_compile.is_device_shape_dynamic(padded))
    self.assertIsNone(compiler.get_non_default_device_layout(padded))

    # Pinned-host buffers must return None from C++ without querying layout.
    pinned_placeholder = tpu_torch_compile.placeholder(
        [16, 128], torch.float32, is_pinned_host=True
    )
    self.assertIsNone(
        compiler.get_non_default_device_layout(pinned_placeholder)
    )

    # `_is_pinned_host` on a materialized non-default tensor must short-circuit
    # in Python (without it, C++ would return the [0, 1] layout).
    with annotations.LayoutContext(layout):
      marked_pinned = torch.ones(16, 128, device='cpu').to(
          device=torch.device('tpu')
      )
    marked_pinned._is_pinned_host = True
    self.assertIsNone(compiler.get_non_default_device_layout(marked_pinned))

    # A contiguous same-shape view whose `_base` has `_is_pinned_host` would
    # return `[0, 1]` from C++ if Python did not walk `_base`.
    marked_view = marked_pinned.view(16, 128)
    self.assertIs(marked_view._base, marked_pinned)
    self.assertEqual(
        tpu_torch_compile.get_non_default_device_layout(marked_view)[0], [0, 1]
    )
    self.assertIsNone(compiler.get_non_default_device_layout(marked_view))

  @absltest.skipIf(
      not _HAS_AO_OPS,
      '`torch._functorch._activation_offloading.offload_ops` is not available'
      ' in this PyTorch version',
  )
  def test_get_non_default_device_layout_offloaded(self):
    default_x = torch.ones(16, 128, device='cpu').to(device=torch.device('tpu'))
    offloaded = torch.ops.ao.offload(default_x)
    torch.accelerator.synchronize()
    self.assertTrue(tpu_torch_compile.is_pinned_host(offloaded))
    self.assertTrue(tpu_torch_compile.is_pinned_host(offloaded.view(-1)))
    self.assertTrue(tpu_torch_compile.is_pinned_host(offloaded.t()))
    self.assertIsNone(compiler.get_non_default_device_layout(offloaded))

  def test_is_pinned_host_on_views(self):
    pinned = tpu_torch_compile.placeholder(
        [4, 8], torch.float32, is_pinned_host=True
    )
    self.assertTrue(tpu_torch_compile.is_pinned_host(pinned))
    self.assertTrue(tpu_torch_compile.is_pinned_host(pinned.view(-1)))
    self.assertTrue(tpu_torch_compile.is_pinned_host(pinned.t()))
    self.assertTrue(tpu_torch_compile.is_pinned_host(pinned[1:]))
    self.assertTrue(
        tpu_torch_compile.is_pinned_host(
            tpu_torch_compile.placeholder_like(pinned.t())
        )
    )

    device_tensor = torch.ones(4, 8, device=self.device)
    self.assertFalse(tpu_torch_compile.is_pinned_host(device_tensor))
    self.assertFalse(tpu_torch_compile.is_pinned_host(device_tensor.view(-1)))
    self.assertFalse(tpu_torch_compile.is_pinned_host(device_tensor.t()))

  def _assert_placeholder_like_attaches_base_layout(
      self, tensor: torch.Tensor, transposed: torch.Tensor | None = None
  ) -> None:
    rows, cols = tensor.shape
    placeholder = tpu_torch_compile.placeholder_like(
        tensor, layout=([0, 1], [], 0)
    )
    transposed_placeholder = tpu_torch_compile.placeholder_like(
        tensor.t() if transposed is None else transposed, layout=([0, 1], [], 0)
    )
    self.assertEqual(tuple(placeholder.shape), (rows, cols))
    self.assertEqual(tuple(transposed_placeholder.shape), (cols, rows))
    transposed_base = transposed_placeholder._base
    self.assertIsNotNone(transposed_base)
    self.assertEqual(tuple(transposed_base.shape), (rows, cols))
    # Enter FX compile mode so `build_mlir` can inspect placeholders even while
    # a graph capture is active.
    with eager_mode_compile_fx_graph():
      mlir_text = tpu_torch_compile.serialize_mlir_text(
          tpu_torch_compile.build_mlir([placeholder], [placeholder])
      )
      base_mlir_text = tpu_torch_compile.serialize_mlir_text(
          tpu_torch_compile.build_mlir([transposed_base], [transposed_base])
      )
    expected_layout = (
        f'tensor<{rows}x{cols}xf32> {{mhlo.layout_mode = "{{0,1}}"}}'
    )
    self.assertIn(expected_layout, mlir_text)
    self.assertIn(expected_layout, base_mlir_text)

  def test_placeholder_like_attaches_layout_to_base_buffer(self):
    tensor = torch.ones(4, 8, device=self.device)
    self._assert_placeholder_like_attaches_base_layout(tensor)

  @absltest.skipIf(
      utils.get_torch_version() < (2, 12),
      'torch.accelerator.Graph requires PyTorch >= 2.12.',
  )
  def test_is_pinned_host_and_placeholder_like_during_graph_capture(self):
    capture_stream = torch.Stream()
    other_stream = torch.Stream()
    x = torch.ones(4, 8, device=self.device)
    dst = torch.ones(4, 8, device=self.device)
    untouched = torch.full((4, 8), 3.0, device=self.device)
    untouched_t = untouched.t()
    pinned = tpu_torch_compile.placeholder(
        [4, 8], torch.float32, is_pinned_host=True
    )
    pinned_flat = pinned.view(-1)
    pinned_t = pinned.t()
    pinned_slice = pinned[1:]
    torch.accelerator.synchronize(self.device)

    graph = torch.accelerator.Graph()
    with capture_stream, graph:
      self.assertFalse(tpu_torch_compile.is_pinned_host(untouched))
      # `is_pinned_host` must not mark `untouched` as capture-tracked (FX
      # sub-traces reject reads of capture-tracked tensors).
      with eager_mode_compile_fx_graph():
        _ = untouched + 1
      # Reading `is_pinned_host` (including on pre-existing views) on a
      # non-capture stream during capture must still read the base buffer
      # without hitting capture-stream validation.
      with other_stream:
        self.assertTrue(tpu_torch_compile.is_pinned_host(pinned))
        self.assertTrue(tpu_torch_compile.is_pinned_host(pinned_flat))
        self.assertTrue(tpu_torch_compile.is_pinned_host(pinned_t))
        self.assertTrue(tpu_torch_compile.is_pinned_host(pinned_slice))
      self._assert_placeholder_like_attaches_base_layout(untouched, untouched_t)
      with eager_mode_compile_fx_graph():
        _ = untouched + 1

      # Metadata reads on tensors written inside the capture must neither read
      # stale state nor break capture/replay.
      written = x + 1.0
      dst.add_(1.0)
      self.assertFalse(tpu_torch_compile.is_pinned_host(written))
      self.assertFalse(tpu_torch_compile.is_pinned_host(dst))
      self._assert_placeholder_like_attaches_base_layout(dst)

    graph.replay()
    utils.assert_close(written.cpu(), torch.full((4, 8), 2.0))
    utils.assert_close(dst.cpu(), torch.full((4, 8), 2.0))
    utils.assert_close(untouched.cpu(), torch.full((4, 8), 3.0))

    x.fill_(5.0)
    dst.fill_(10.0)
    graph.replay()
    utils.assert_close(written.cpu(), torch.full((4, 8), 6.0))
    utils.assert_close(dst.cpu(), torch.full((4, 8), 11.0))

  def test_build_mlir(self):
    with eager_mode_compile_fx_graph():
      x = torch.ones(10, device='cpu').to(device=torch.device('tpu'))
      y = torch.ones(10, device='cpu').to(device=torch.device('tpu'))
      z = x + y
    result_tensors = [z]
    argument_tensors = [x, y]
    mlir = tpu_torch_compile.build_mlir(result_tensors, argument_tensors)
    mlir_text = tpu_torch_compile.serialize_mlir_text(mlir)
    self.assertIn(
        'func.func @main(%arg0: tensor<10xf32>, %arg1: tensor<10xf32>)',
        mlir_text,
    )
    self.assertIn('stablehlo.add', mlir_text)

  def test_extra_input_to_build_mlir(self):
    with eager_mode_compile_fx_graph():
      x = torch.ones(10, device='cpu').to(device=torch.device('tpu'))
      y = torch.ones(10, device='cpu').to(device=torch.device('tpu'))
      extra = torch.ones(10, device='cpu').to(device=torch.device('tpu'))
      z = x + y
    result_tensors = [z]
    argument_tensors = [x, y, extra]
    mlir = tpu_torch_compile.build_mlir(result_tensors, argument_tensors)
    mlir_text = tpu_torch_compile.serialize_mlir_text(mlir)
    self.assertIn('func @main', mlir_text)
    self.assertIn('%arg2', mlir_text)

  def test_compile_preserves_dispatch_order(self):
    with eager_mode_compile_fx_graph():
      x = torch.ones(10, device='cpu').to(device=torch.device('tpu'))
      y = torch.ones(10, device='cpu').to(device=torch.device('tpu'))
      a = torch.sin(x)
      b = torch.cos(y)
      z = a + b

    with self.subTest('build_mlir'):
      mlir = tpu_torch_compile.build_mlir([z], [x, y])
      mlir_text = tpu_torch_compile.serialize_mlir_text(mlir)
      self.assertLess(
          mlir_text.index('stablehlo.sine'),
          mlir_text.index('stablehlo.cosine'),
      )

    with self.subTest('traverse_and_compile'):
      compile_result = tpu_torch_compile.traverse_and_compile(
          [z], [x, y], build_mlir_module=True
      )
      mlir_text = tpu_torch_compile.serialize_mlir_text(compile_result.module)
      self.assertLess(
          mlir_text.index('stablehlo.sine'),
          mlir_text.index('stablehlo.cosine'),
      )

  def test_compile_returns_values_of_lazy_views(self):
    def fn(z):
      y = z * 2
      # A lazy conjugate view shares the buffer of `y`, and the imaginary part
      # of one is a lazy negative view of the imaginary part of `y`.
      return y, y.conj(), y.imag, y.conj().imag, y.conj().imag

    z = torch.tensor([1 + 2j, 3 - 4j], device='tpu')

    y, conjugate, imaginary, opposite, same_opposite = torch.compile(
        fn, backend='tpu'
    )(z)

    self.assertEqual(y.tolist(), [2 + 4j, 6 - 8j])
    self.assertEqual(conjugate.tolist(), [2 - 4j, 6 + 8j])
    self.assertEqual(imaginary.tolist(), [4.0, -8.0])
    self.assertEqual(opposite.tolist(), [-4.0, 8.0])
    self.assertEqual(same_opposite.tolist(), [-4.0, 8.0])

  def test_compile_backend_defaults_to_tpu(self):
    x = torch.ones(10, device=torch.device('tpu'))
    debugs = []

    out = torch.compile(
        lambda arg: arg + 1, options={'debug_callback': debugs.append}
    )(x)

    # Only the TPU backend understands the `debug_callback` option.
    self.assertLen(debugs, 1)
    self.assertEqual(out.device.type, 'tpu')
    utils.assert_close(out.cpu(), torch.full((10,), 2.0))

  def test_global_compile_decorator_backend_defaults_to_tpu(self):
    x = torch.ones(10, device=torch.device('tpu'))
    del _GLOBAL_COMPILE_DEBUGS[:]

    out = global_compile_plus_one_with_debug_callback(x)

    self.assertLen(_GLOBAL_COMPILE_DEBUGS, 1)
    self.assertEqual(out.device.type, 'tpu')
    utils.assert_close(out.cpu(), torch.full((10,), 2.0))

  def test_compile_backend_defaults_to_torch_default_if_no_tpu_tensor(self):
    x = torch.ones(10, device=torch.device('cpu'))

    with utils.count_tpu_compilations() as compilations:
      out = torch.compile(lambda arg: arg + 1)(x)

    self.assertEqual(compilations.count, 0)
    self.assertEqual(out.device.type, 'cpu')
    utils.assert_close(out, torch.full((10,), 2.0))

  def test_global_compile_decorator_backend_defaults_to_torch_default_if_no_tpu_tensor(
      self,
  ):
    x = torch.ones(10, device=torch.device('cpu'))

    with utils.count_tpu_compilations() as compilations:
      out = global_compile_plus_one(x)

    self.assertEqual(compilations.count, 0)
    self.assertEqual(out.device.type, 'cpu')
    utils.assert_close(out, torch.full((10,), 2.0))

  def test_compile_explicit_backend_is_respected(self):
    x = torch.ones(10, device=torch.device('tpu'))
    graphs = []

    def recording_backend(gm, example_inputs):
      del example_inputs  # Unused.
      graphs.append(gm)
      return gm.forward

    out = torch.compile(lambda arg: arg + 1, backend=recording_backend)(x)

    # A TPU input would select the TPU backend if `backend` were ignored.
    self.assertLen(graphs, 1)
    utils.assert_close(out.cpu(), torch.full((10,), 2.0))

  @parameterized.named_parameters(
      dict(
          testcase_name='direct_call_default_backend',
          compile_fn=torch.compile,
      ),
      dict(
          testcase_name='direct_call_model_kwarg',
          compile_fn=lambda fn: torch.compile(model=fn),
      ),
      dict(
          testcase_name='direct_call_backend_none',
          compile_fn=lambda fn: torch.compile(fn, backend=None),
      ),
      dict(
          testcase_name='direct_call_backend_str',
          compile_fn=lambda fn: torch.compile(fn, backend='tpu'),
      ),
      dict(
          testcase_name='direct_call_lookup_backend',
          compile_fn=lambda fn: torch.compile(
              fn, backend=backend_registry.lookup_backend('tpu')
          ),
      ),
      dict(
          testcase_name='direct_call_backend_instance',
          compile_fn=lambda fn: torch.compile(
              fn, backend=_backend.TpuBackend()
          ),
      ),
      dict(
          testcase_name='bare_decorator',
          compile_fn=torch.compile,
      ),
      dict(
          testcase_name='decorator_with_parens',
          compile_fn=lambda fn: torch.compile()(fn),
      ),
      dict(
          testcase_name='decorator_with_tpu_backend_str',
          compile_fn=lambda fn: torch.compile(backend='tpu')(fn),
      ),
      dict(
          testcase_name='decorator_with_tpu_backend_instance',
          compile_fn=lambda fn: torch.compile(backend=_backend.TpuBackend())(
              fn
          ),
      ),
  )
  def test_compile_tpu_defaults_dynamic_to_false(self, compile_fn):
    def fn(x):
      return x + 1

    with absltest.mock.patch.object(
        _loader, '_torch_compile', wraps=_loader._torch_compile
    ) as mock_torch_compile:
      compiled_fn = compile_fn(fn)
      self.assertGreaterEqual(mock_torch_compile.call_count, 1)
      _, kwargs = mock_torch_compile.call_args_list[0]
      self.assertIn('dynamic', kwargs)
      self.assertFalse(kwargs['dynamic'])

      x = torch.ones(5, device=self.device)
      res = compiled_fn(x)
      utils.assert_close(res.cpu(), (x + 1).cpu())

  def test_nn_module_compile_defaults_dynamic_to_false(self):
    class SimpleModule(torch.nn.Module):

      def forward(self, x):
        return x * 2.0 + 1.0

    model = SimpleModule().to(device=self.device)
    with absltest.mock.patch.object(
        _loader, '_torch_compile', wraps=_loader._torch_compile
    ) as mock_torch_compile:
      model.compile()
      mock_torch_compile.assert_called_once()
      _, kwargs = mock_torch_compile.call_args
      self.assertIn('dynamic', kwargs)
      self.assertFalse(kwargs['dynamic'])

    x = torch.randn(2, 5, device=self.device)
    out = model(x)
    utils.assert_close(out.cpu(), (x * 2.0 + 1.0).cpu())

  def test_compile_non_tpu_backend_does_not_set_dynamic_false(self):
    def fn(x):
      return x + 1

    with absltest.mock.patch.object(
        _loader, '_torch_compile', wraps=_loader._torch_compile
    ) as mock_torch_compile:
      compiled_fn = torch.compile(fn, backend='aot_eager')
      mock_torch_compile.assert_called_once()
      _, kwargs = mock_torch_compile.call_args
      self.assertNotIn('dynamic', kwargs)

      x = torch.ones(5)
      res = compiled_fn(x)
      utils.assert_close(res, x + 1)

    with absltest.mock.patch.object(
        _loader, '_torch_compile', wraps=_loader._torch_compile
    ) as mock_torch_compile:

      @torch.compile(backend='aot_eager')
      def foo(x):
        return x + 1

      self.assertGreaterEqual(mock_torch_compile.call_count, 1)
      initial_kwargs = mock_torch_compile.call_args_list[0][1]
      self.assertNotIn('dynamic', initial_kwargs)

      x = torch.ones(5)
      res = foo(x)
      utils.assert_close(res, x + 1)

  def test_compile_explicit_dynamic_overrides_preserved(self):
    def fn(x):
      return x + 1

    for backend in (None, 'tpu'):
      for dynamic_val in (True, False, None):
        with self.subTest(backend=backend, dynamic=dynamic_val):
          kwargs_to_pass = {'dynamic': dynamic_val}
          if backend is not None:
            kwargs_to_pass['backend'] = backend

          with absltest.mock.patch.object(
              _loader, '_torch_compile', wraps=_loader._torch_compile
          ) as mock_torch_compile:
            torch.compile(fn, **kwargs_to_pass)
            mock_torch_compile.assert_called_once()
            _, kwargs = mock_torch_compile.call_args
            self.assertIn('dynamic', kwargs)
            self.assertIs(kwargs['dynamic'], dynamic_val)

    with absltest.mock.patch.object(
        _loader, '_torch_compile', wraps=_loader._torch_compile
    ) as mock_torch_compile:

      @torch.compile(dynamic=True)
      def foo_dyn_true(x):
        return x + 1

      initial_kwargs = mock_torch_compile.call_args_list[0][1]
      self.assertIn('dynamic', initial_kwargs)
      self.assertTrue(initial_kwargs['dynamic'])

      x = torch.ones(5, device=self.device)
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Verifies dynamic=True.
          Exception,
          r'TPU backend does not support torch\.compile\(\.\.\., dynamic=True',
      ):
        foo_dyn_true(x)

    with absltest.mock.patch.object(
        _loader, '_torch_compile', wraps=_loader._torch_compile
    ) as mock_torch_compile:

      @torch.compile(dynamic=None)
      def foo_dyn_none(x):
        return x + 1

      initial_kwargs = mock_torch_compile.call_args_list[0][1]
      self.assertIn('dynamic', initial_kwargs)
      self.assertIsNone(initial_kwargs['dynamic'])

      x = torch.ones(5, device=self.device)
      res = foo_dyn_none(x)
      utils.assert_close(res.cpu(), (x + 1).cpu())

  def test_compile_inductor_backend_on_tpu_raises(self):
    x = torch.ones(10, device=torch.device('tpu'))
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Python-only check alongside other torch.compile backend selection tests
        RuntimeError, re.escape(_loader._INDUCTOR_TPU_ERROR)
    ):
      torch.compile(lambda arg: arg + 1, backend='inductor')(x)

  @parameterized.named_parameters(
      dict(testcase_name='on_cpu', device='cpu', options=None),
      dict(
          testcase_name='on_tpu_with_pallas_option',
          device='tpu',
          options={'tpu_backend': 'pallas'},
      ),
  )
  def test_compile_inductor_backend_succeeds(self, device, options):
    x = torch.ones(10, device=torch.device(device))
    with absltest.mock.patch(
        'torch._inductor.compile_fx.compile_fx',
        side_effect=lambda gm, *args, **kwargs: gm,
    ) as mock_compile_fx:
      res = torch.compile(
          lambda arg: arg + 1,
          backend='inductor',
          options=options,
      )(x)
    mock_compile_fx.assert_called_once()
    utils.assert_close(res.cpu(), (x + 1).cpu())

  def test_compile_default_backend_no_recompilations(self):
    num_calls = 0

    def user_context() -> str:
      nonlocal num_calls
      num_calls += 1
      return 'user_context: ' + str(num_calls)

    torch._dynamo.register_hook_for_recompile_user_context(user_context)

    def f(x):
      return x + 1

    for _ in range(10):
      torch.compile(f)(torch.randn(1, 5, device=torch.device('tpu')))
    self.assertEqual(num_calls, 1)

  @parameterized.named_parameters(
      (f'{backend}_{mode}', backend, mode, expect_warning)
      for backend, (mode, expect_warning) in itertools.product(
          (None, 'tpu'),  # backend
          (  # (mode, expect_warning)
              (None, False),
              ('default', False),
              ('reduce-overhead', True),
              ('max-autotune', True),
              ('max-autotune-no-cudagraphs', True),
              ('foo-bar', True),
          ),
      )
  )
  def test_compile_mode(self, backend, mode, expect_warning):
    """Verify that we can gracefully handle different modes.

    Regression test for google-pytorch/torch_tpu#4298.
    """
    # The parameterized cases compile the same lambda, whose shared code
    # object would otherwise hit Dynamo's recompile limit (8).
    torch._dynamo.reset()

    kwargs = {'mode': mode}
    if backend is not None:
      kwargs['backend'] = backend
    x = torch.ones(10, device=torch.device('tpu'))

    log_context = (
        self.assertLogs(level='WARNING')
        if expect_warning
        else self.assertNoLogs(level='WARNING')
    )
    with log_context as cm:
      torch.compile(lambda arg: arg + 1, **kwargs)(x)

    if expect_warning:
      self.assertIsNotNone(cm)
      self.assertTrue(
          any(
              f'TPU backend ignores `mode` kwarg, got mode="{mode}".' in msg
              for msg in cm.output
          )
      )

  def test_execute_with_output_shapes(self):
    with eager_mode_compile_fx_graph():
      x = torch.ones(10, device='cpu').to(device=torch.device('tpu'))
      y = torch.ones(10, device='cpu').to(device=torch.device('tpu'))
      z = x + y

    mlir = tpu_torch_compile.build_mlir([z], [x, y])
    executable = tpu_torch_compile.compile_mlir(mlir)

    results = tpu_torch_compile.execute(
        executable, [x, y], [tpu_torch_compile.OutputShape([10])]
    )
    self.assertLen(results, 1)
    self.assertEqual(results[0].shape, (10,))

  def test_execute_with_smaller_output_shapes(self):
    ub = 10
    dim = 5

    with eager_mode_compile_fx_graph():
      placeholder_x = tpu_torch_compile.dynamic_placeholder(
          [ub], torch.float32, ([0], [ub])
      )
      placeholder_y = tpu_torch_compile.dynamic_placeholder(
          [ub], torch.float32, ([0], [ub])
      )
      z = placeholder_x + placeholder_y

    mlir = tpu_torch_compile.build_mlir(
        [z], [placeholder_x, placeholder_y], use_stablehlo_bounds=True
    )
    executable = tpu_torch_compile.compile_mlir(mlir)

    x = torch.ones(ub, dtype=torch.float32, device='tpu')
    y = torch.ones(ub, dtype=torch.float32, device='tpu')

    size = torch.tensor(dim, dtype=torch.int32, device='tpu')
    x = torch.ops.tpu._set_dimension_logical_size(x, 0, size)
    y = torch.ops.tpu._set_dimension_logical_size(y, 0, size)

    results = tpu_torch_compile.execute(
        executable,
        [x, y],
        [tpu_torch_compile.OutputShape([dim], is_dynamic=True)],
    )
    self.assertLen(results, 1)
    self.assertEqual(results[0].shape, (dim,))

    expected = torch.full((dim,), 2.0, dtype=torch.float32)
    utils.assert_close(results[0].cpu(), expected)

  def test_compile_mlir_executes_cached_module_and_rejects_invalid_mlir(self):
    valid_mod = tpu_torch_compile.parse_mlir_text("""
      module {
        func.func @main(%x: tensor<2xf32>) -> tensor<2xf32> {
          %y = stablehlo.add %x, %x : tensor<2xf32>
          return %y : tensor<2xf32>
        }
      }
    """)
    mlir_before = tpu_torch_compile.serialize_mlir_text(valid_mod)
    executable = tpu_torch_compile.compile_mlir(valid_mod)
    self.assertEqual(
        tpu_torch_compile.serialize_mlir_text(valid_mod), mlir_before
    )
    (out,) = tpu_torch_compile.execute(
        executable,
        [torch.tensor([1.5, -2.0], dtype=torch.float32, device=self.device)],
    )
    utils.assert_close(out.cpu(), torch.tensor([3.0, -4.0]))

    executable2 = tpu_torch_compile.compile_mlir(valid_mod)
    (out2,) = tpu_torch_compile.execute(
        executable2,
        [torch.tensor([0.5, 4.0], dtype=torch.float32, device=self.device)],
    )
    utils.assert_close(out2.cpu(), torch.tensor([1.0, 8.0]))

    invalid_mod = tpu_torch_compile.parse_mlir_text('module {}')
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=verifying PyCompileMlir error path
        RuntimeError, r'failed to compile MLIR module'
    ):
      tpu_torch_compile.compile_mlir(invalid_mod)

  def test_get_or_compile_pad_module(self):
    tensor_info = [([1, 4], torch.int64)]
    bounds_list = [([1], [8])]

    compile_result = tpu_torch_compile.get_or_compile_pad_module(
        tensor_info, bounds_list, build_mlir_module=True
    )

    with self.subTest('Test MLIR Output'):
      mlir_text = tpu_torch_compile.serialize_mlir_text(compile_result.module)
      expected_mlir = textwrap.dedent("""\
          module @pad_module {
            func.func @main(%arg0: tensor<1x4xi64>) -> tensor<1x8xi64> {
              %c = stablehlo.constant dense<0> : tensor<i64>
              %0 = stablehlo.pad %arg0, %c, low = [0, 0], high = [0, 4], interior = [0, 0] : (tensor<1x4xi64>, tensor<i64>) -> tensor<1x8xi64>
              return %0 : tensor<1x8xi64>
            }
          }""")
      self.assertEqual(mlir_text.strip(), expected_mlir.strip())
      self.assertIsNotNone(compile_result.executable)

    with self.subTest('Test Execution Results'):
      result = tpu_torch_compile.execute(
          compile_result.executable,
          [torch.ones(1, 4, dtype=torch.int64).to(device=torch.device('tpu'))],
      )
      self.assertLen(result, 1)
      padded_tensor = result[0]
      self.assertEqual(padded_tensor.shape, (1, 8))
      self.assertEqual(padded_tensor.dtype, torch.int64)
      expected = torch.tensor([[1, 1, 1, 1, 0, 0, 0, 0]], dtype=torch.int64)
      utils.assert_close(padded_tensor.cpu(), expected)

  def test_get_or_compile_slice_module(self):
    target_shapes = [[1, 4]]
    padded_shapes = [[1, 8]]
    input_scalar_types = [torch.float32]

    compile_result = tpu_torch_compile.get_or_compile_slice_module(
        target_shapes, padded_shapes, input_scalar_types, build_mlir_module=True
    )

    with self.subTest('Test MLIR Output'):
      mlir_text = tpu_torch_compile.serialize_mlir_text(compile_result.module)
      expected_mlir = textwrap.dedent("""\
          module @slice_module {
            func.func @main(%arg0: tensor<1x?xf32, #stablehlo.bounds<?, 8>>) -> tensor<1x4xf32> {
              %c = stablehlo.constant dense<8> : tensor<i32>
              %0 = stablehlo.set_dimension_size %arg0, %c, dim = 1 : (tensor<1x?xf32, #stablehlo.bounds<?, 8>>, tensor<i32>) -> tensor<1x8xf32>
              %1 = stablehlo.slice %0 [0:1, 0:4] : (tensor<1x8xf32>) -> tensor<1x4xf32>
              return %1 : tensor<1x4xf32>
            }
          }""")
      self.assertEqual(mlir_text.strip(), expected_mlir.strip())
      self.assertIsNotNone(compile_result.executable)

    with self.subTest('Test Execution Results'):
      x = torch.ones(1, 8, dtype=torch.float32, device='tpu')
      size = torch.tensor(4, dtype=torch.int32, device='tpu')
      x = torch.ops.tpu._set_dimension_logical_size(x, 1, size)
      result = tpu_torch_compile.execute(
          compile_result.executable,
          [x],
      )
      self.assertLen(result, 1)
      self.assertEqual(result[0].shape, (1, 4))
      self.assertEqual(result[0].dtype, torch.float32)
      expected = torch.ones(1, 4, dtype=torch.float32)
      utils.assert_close(result[0].cpu(), expected)

  def test_make_constant_tensor(self):
    # Arrange
    tpu_device = torch.device('tpu')
    x = torch.tensor([[1, 2], [3, 4]], dtype=torch.float32, device='cpu')

    # Act
    y = tpu_torch_compile.make_constant_tensor(x)
    mlir = tpu_torch_compile.build_mlir([y], [])
    mlir_text = tpu_torch_compile.serialize_mlir_text(mlir)
    actual = y.cpu()

    # Assert
    # y has the same shape and dtype as x.
    self.assertEqual(y.shape, x.shape)
    self.assertEqual(y.dtype, x.dtype)
    # y is on the TPU.
    self.assertEqual(y.device.type, tpu_device.type)

    expected_mlir = """module @tt_jit_make_constant_tensor_torchtpu_internal_constant {
  func.func @main() -> tensor<2x2xf32> {
    %cst = stablehlo.constant dense<[[1.000000e+00, 2.000000e+00], [3.000000e+00, 4.000000e+00]]> : tensor<2x2xf32>
    return %cst : tensor<2x2xf32>
  }
}"""
    self.assertEqual(mlir_text.strip(), expected_mlir.strip())

    # The logical values of y should be identical to x.
    utils.assert_close(actual=actual, expected=x)

  def test_make_constant_bool_tensor(self):
    # Arrange
    tpu_device = torch.device('tpu')
    x = torch.tensor(
        [[False, True], [True, False]], dtype=torch.bool, device='cpu'
    )

    # Act
    y = tpu_torch_compile.make_constant_tensor(x)
    mlir = tpu_torch_compile.build_mlir([y], [])
    mlir_text = tpu_torch_compile.serialize_mlir_text(mlir)
    actual = y.cpu()

    # Assert
    # y has the same shape and dtype as x.
    self.assertEqual(y.shape, x.shape)
    self.assertEqual(y.dtype, x.dtype)
    # y is on the TPU.
    self.assertEqual(y.device.type, tpu_device.type)

    expected_mlir = """module @tt_jit_make_constant_tensor_torchtpu_internal_constant {
  func.func @main() -> tensor<2x2xi1> {
    %c = stablehlo.constant dense<[[false, true], [true, false]]> : tensor<2x2xi1>
    return %c : tensor<2x2xi1>
  }
}"""
    self.assertEqual(mlir_text.strip(), expected_mlir.strip())

    # The logical values of y should be identical to x.
    utils.assert_close(actual=actual, expected=x)

  def test_make_constant_complex_tensor(self):
    # Arrange
    tpu_device = torch.device('tpu')
    x_real = torch.tensor([[1, 2], [3, 4]], dtype=torch.float32, device='cpu')
    x_imag = torch.tensor([[5, 6], [7, 8]], dtype=torch.float32, device='cpu')
    x = torch.complex(x_real, x_imag)

    # Act
    y = tpu_torch_compile.make_constant_tensor(x)
    mlir = tpu_torch_compile.build_mlir([y], [])
    mlir_text = tpu_torch_compile.serialize_mlir_text(mlir)
    actual = y.cpu()

    # Assert
    # y has the same shape and dtype as x.
    self.assertEqual(y.shape, x.shape)
    self.assertEqual(y.dtype, x.dtype)
    # y is on the TPU.
    self.assertEqual(y.device.type, tpu_device.type)

    expected_mlir = """module @tt_jit_make_constant_tensor_torchtpu_internal_constant {
  func.func @main() -> tensor<2x2xcomplex<f32>> {
    %cst = stablehlo.constant dense<[[(1.000000e+00,5.000000e+00), (2.000000e+00,6.000000e+00)], [(3.000000e+00,7.000000e+00), (4.000000e+00,8.000000e+00)]]> : tensor<2x2xcomplex<f32>>
    return %cst : tensor<2x2xcomplex<f32>>
  }
}"""
    self.assertEqual(mlir_text.strip(), expected_mlir.strip())

    # The logical values of y should be identical to x.
    utils.assert_close(actual=actual, expected=x)

  def test_make_constant_tensor_slice(self):
    # Arrange
    tpu_device = torch.device('tpu')
    base = torch.arange(16, dtype=torch.float32, device='cpu')  # 64 bytes
    x = base[4:12]  # 32 bytes, offset=4, contiguous
    self.assertTrue(x.is_contiguous())

    # Act
    y = tpu_torch_compile.make_constant_tensor(x)
    mlir = tpu_torch_compile.build_mlir([y], [])
    mlir_text = tpu_torch_compile.serialize_mlir_text(mlir)
    actual = y.cpu()

    # Assert
    # y has the same shape and dtype as x.
    self.assertEqual(y.shape, x.shape)
    self.assertEqual(y.dtype, x.dtype)
    # y is on the TPU.
    self.assertEqual(y.device.type, tpu_device.type)

    expected_mlir = """module @tt_jit_make_constant_tensor_torchtpu_internal_constant {
  func.func @main() -> tensor<8xf32> {
    %cst = stablehlo.constant dense<[4.000000e+00, 5.000000e+00, 6.000000e+00, 7.000000e+00, 8.000000e+00, 9.000000e+00, 1.000000e+01, 1.100000e+01]> : tensor<8xf32>
    return %cst : tensor<8xf32>
  }
}"""
    self.assertEqual(mlir_text.strip(), expected_mlir.strip())

    # The logical values of y should be identical to x.
    utils.assert_close(actual=actual, expected=x)

  def test_make_constant_tensor_strided_slice(self):
    # Arrange
    tpu_device = torch.device('tpu')
    base = torch.arange(16, dtype=torch.float32, device='cpu')  # 64 bytes
    x = base[::2]  # 32 bytes, offset=0, non-contiguous
    self.assertFalse(x.is_contiguous())

    # Act
    y = tpu_torch_compile.make_constant_tensor(x)
    mlir = tpu_torch_compile.build_mlir([y], [])
    mlir_text = tpu_torch_compile.serialize_mlir_text(mlir)
    actual = y.cpu()

    # Assert
    # y has the same shape and dtype as x.
    self.assertEqual(y.shape, x.shape)
    self.assertEqual(y.dtype, x.dtype)
    # y is on the TPU.
    self.assertEqual(y.device.type, tpu_device.type)

    expected_mlir = """module @tt_jit_make_constant_tensor_torchtpu_internal_constant {
  func.func @main() -> tensor<8xf32> {
    %cst = stablehlo.constant dense<[0.000000e+00, 2.000000e+00, 4.000000e+00, 6.000000e+00, 8.000000e+00, 1.000000e+01, 1.200000e+01, 1.400000e+01]> : tensor<8xf32>
    return %cst : tensor<8xf32>
  }
}"""
    self.assertEqual(mlir_text.strip(), expected_mlir.strip())

    # The logical values of y should be identical to x.
    utils.assert_close(actual=actual, expected=x)

  def test_assign_constant_tensor(self):
    # Arrange
    tpu_device = torch.device('tpu')
    cpu_src = torch.tensor([[1, 2], [3, 4]], dtype=torch.float32, device='cpu')
    tpu_dst = torch.empty_like(cpu_src, device=tpu_device)

    # Act
    tpu_torch_compile.assign_constant_tensor(cpu_src, tpu_dst)
    mlir = tpu_torch_compile.build_mlir([tpu_dst], [])
    mlir_text = tpu_torch_compile.serialize_mlir_text(mlir)
    actual = tpu_dst.cpu()

    # Assert
    # tpu_dst has the same shape and dtype as cpu_src.
    self.assertEqual(tpu_dst.shape, (2, 2))
    self.assertEqual(tpu_dst.dtype, torch.float32)
    # tpu_dst is (still) on the TPU.
    self.assertEqual(tpu_dst.device.type, tpu_device.type)

    expected_mlir = """module @tt_jit_assign_constant_tensor_torchtpu_internal_constant {
  func.func @main() -> tensor<2x2xf32> {
    %cst = stablehlo.constant dense<[[1.000000e+00, 2.000000e+00], [3.000000e+00, 4.000000e+00]]> : tensor<2x2xf32>
    return %cst : tensor<2x2xf32>
  }
}"""
    self.assertEqual(mlir_text.strip(), expected_mlir.strip())

    # The logical values of tpu_dst should be identical to cpu_src.
    utils.assert_close(actual=actual, expected=cpu_src)

  def test_is_constant_tensor(self):
    cpu_t = torch.tensor([[1, 2], [3, 4]], dtype=torch.float32, device='cpu')
    self.assertFalse(tpu_torch_compile.is_constant_tensor(cpu_t))

    tpu_device = torch.device('tpu')
    regular_tpu = torch.empty((2, 2), dtype=torch.float32, device=tpu_device)
    self.assertFalse(tpu_torch_compile.is_constant_tensor(regular_tpu))

    constant_tpu = tpu_torch_compile.make_constant_tensor(cpu_t)
    self.assertTrue(tpu_torch_compile.is_constant_tensor(constant_tpu))

  def test_assign_constant_tensor_non_contiguous(self):
    # Arrange
    tpu_device = torch.device('tpu')
    cpu_src = torch.tensor([[1, 2], [3, 4]], dtype=torch.float32, device='cpu')
    # tpu_dst is non-contiguous, but has the right shape and dtype.
    tpu_dst = torch.empty(3, 2, dtype=torch.float32, device=tpu_device)[1:3, :]
    expected_strides = tpu_dst.stride()
    expected_storage_offset = tpu_dst.storage_offset()
    expected_shape = tpu_dst.shape
    expected_dtype = tpu_dst.dtype

    # Act
    tpu_torch_compile.assign_constant_tensor(cpu_src, tpu_dst)
    mlir = tpu_torch_compile.build_mlir([tpu_dst], [])
    mlir_text = tpu_torch_compile.serialize_mlir_text(mlir)
    actual = tpu_dst.cpu()

    # Assert
    # tpu_dst's layout metadata should be preserved.
    self.assertEqual(tpu_dst.shape, expected_shape)
    self.assertEqual(tpu_dst.dtype, expected_dtype)
    self.assertEqual(tpu_dst.stride(), expected_strides)
    self.assertEqual(tpu_dst.storage_offset(), expected_storage_offset)

    # tpu_dst is (still) on the TPU.
    self.assertEqual(tpu_dst.device.type, tpu_device.type)

    # The MLIR reflects that the elements of the original tensor (NaNs,
    # 0x7FC00000) which are outside of tpu_dst's view are preserved, using a
    # dynamic_update_slice and slice operation.
    expected_mlir = """module @tt_jit_build_mlir_compile_mlir_as_strided {
  func.func @main() -> tensor<2x2xf32> {
    %cst = stablehlo.constant dense<0x7FC00000> : tensor<3x2xf32>
    %cst_0 = stablehlo.constant dense<[[1.000000e+00, 2.000000e+00], [3.000000e+00, 4.000000e+00]]> : tensor<2x2xf32>
    %c = stablehlo.constant dense<1> : tensor<i64>
    %c_1 = stablehlo.constant dense<0> : tensor<i64>
    %0 = stablehlo.dynamic_update_slice %cst, %cst_0, %c, %c_1 : (tensor<3x2xf32>, tensor<2x2xf32>, tensor<i64>, tensor<i64>) -> tensor<3x2xf32>
    %1 = stablehlo.slice %0 [1:3, 0:2] : (tensor<3x2xf32>) -> tensor<2x2xf32>
    return %1 : tensor<2x2xf32>
  }
}"""
    self.assertEqual(mlir_text.strip(), expected_mlir.strip())

    # The logical values of tpu_dst should be identical to cpu_src.
    utils.assert_close(actual=actual, expected=cpu_src)

  def test_dynamic_view_writeback(self):
    with eager_mode_compile_fx_graph():
      base = torch.empty(21, device='tpu')
      out_view = base[0:20]
      x = tpu_torch_compile.dynamic_placeholder(
          [20], torch.float32, ([0], [30])
      )
      torch.lgamma(x, out=out_view)

    mlir = tpu_torch_compile.build_mlir([out_view], [x])
    executable = tpu_torch_compile.compile_mlir(mlir)
    self.assertIsNotNone(executable)

  def test_optimization_barrier(self):
    with eager_mode_compile_fx_graph():
      inputs = [
          torch.ones(10, device='cpu').to(device=torch.device('tpu')),
          torch.ones(10, device='cpu').to(device=torch.device('tpu')),
      ]
      results = torch.tpu.ops.optimization_barrier(inputs)
    expected_mlir = """%0:2 = stablehlo.optimization_barrier %arg0, %arg1 : tensor<10xf32>, tensor<10xf32>"""

    mlir_text = tpu_torch_compile.serialize_mlir_text(
        tpu_torch_compile.build_mlir(results, inputs)
    )

    self.assertIn(expected_mlir, mlir_text)

  def test_optimization_barrier_gradients_pass_through_one_barrier(self):
    def fn(a, b):
      a, b = torch.tpu.ops.optimization_barrier([a * 2.0, b * 3.0])
      return (a * b).sum()

    a = torch.ones(10, device=torch.device('tpu'), requires_grad=True)
    b = torch.ones(10, device=torch.device('tpu'), requires_grad=True)
    debugs = []
    compiled_fn = torch.compile(
        fn,
        backend='tpu',
        fullgraph=True,
        options={'debug_callback': debugs.append},
    )

    compiled_fn(a, b).backward()

    self.assertLen(debugs, 1)
    barrier = ':2 = stablehlo.optimization_barrier'
    self.assertEqual(debugs[0].stablehlo_forward_text[0].count(barrier), 1)
    self.assertEqual(debugs[0].stablehlo_backward_text[0].count(barrier), 1)
    utils.assert_close(a.grad.cpu(), torch.full((10,), 6.0))
    utils.assert_close(b.grad.cpu(), torch.full((10,), 6.0))

  def test_optimization_barrier_compiled_autograd_is_traceable(self):
    a = torch.ones(10, device=torch.device('tpu'), requires_grad=True)
    frozen = torch.ones(10, device=torch.device('tpu'))
    debugs = []
    compiler_fn = torch.compile(
        backend='tpu',
        fullgraph=True,
        options={'debug_callback': debugs.append},
    )
    with torch._dynamo.compiled_autograd._enable(compiler_fn):
      a_fenced, frozen_fenced = torch.tpu.ops.optimization_barrier(
          [a * 2.0, frozen]
      )
      (a_fenced + frozen_fenced).sum().backward()

    self.assertLen(debugs, 1)
    self.assertEqual(
        debugs[0]
        .stablehlo_forward_text[0]
        .count('stablehlo.optimization_barrier'),
        1,
    )
    utils.assert_close(a.grad.cpu(), torch.full((10,), 2.0))
    self.assertIsNone(frozen.grad)

  def test_force_strides_no_op(self):
    # Arrange: create a contiguous tensor on CPU and a copy of it on the TPU
    expected = torch.arange(24, device='cpu').view(2, 3, 4)
    x = expected.to(device='tpu')

    # Act: force the strides to be contiguous (they already are)
    y = tpu_torch_compile.force_strides(
        x, expected.stride(), expected.storage_offset()
    )

    # Assert: the tensor metadata is unchanged
    self.assertEqual(y.shape, expected.shape)
    self.assertEqual(y.dtype, expected.dtype)
    self.assertEqual(y.stride(), expected.stride())
    self.assertEqual(y.storage_offset(), expected.storage_offset())

    # Assert: the tensor values are unchanged
    actual = y.cpu()
    utils.assert_close(actual=actual, expected=expected)

  def test_force_strides_permute(self):
    # Arrange: create a permuted tensor on the CPU, and a copy of it
    # on the TPU.
    expected = torch.arange(24, device='cpu').view(2, 3, 4).permute(2, 1, 0)
    x = expected.to(device='tpu')

    # Since the expected tensor is non_overlapping and dense, the original
    # strides are preserved for it in the compiled output. We can assert this
    # by checking the output shape and values.

    # Act: force the strides to match expected
    y = tpu_torch_compile.force_strides(
        x, expected.stride(), expected.storage_offset()
    )

    # Assert: the tensor metadata is changed to match expected
    self.assertEqual(y.shape, expected.shape)
    self.assertEqual(y.dtype, expected.dtype)
    self.assertEqual(y.stride(), expected.stride())
    self.assertEqual(y.storage_offset(), expected.storage_offset())

    # Assert: the tensor values are unchanged
    actual = y.cpu()
    utils.assert_close(actual=actual, expected=expected)

  def test_force_strides_slice(self):
    # Arrange: create a sliced tensor on the CPU, and a contiguous copy of it
    # on the TPU.
    expected = torch.arange(60, device='cpu').view(3, 4, 5)[1:, ::2, :4]
    x = expected.to(device='tpu')
    self.assertTrue(x.is_contiguous())

    # Act: force the strides to match expected
    y = tpu_torch_compile.force_strides(
        x, expected.stride(), expected.storage_offset()
    )

    # Assert: the tensor metadata is changed to match expected
    self.assertEqual(y.shape, expected.shape)
    self.assertEqual(y.dtype, expected.dtype)
    self.assertEqual(y.stride(), expected.stride())
    self.assertEqual(y.storage_offset(), expected.storage_offset())

    # Assert: the tensor values are unchanged
    actual = y.cpu()
    utils.assert_close(actual=actual, expected=expected)

  def test_force_strides_strided_middle_dimension(self):
    # Arrange: create a strided slice on the CPU, where the size of the sliced
    # middle dimension is not a multiple of the step, and a contiguous copy of
    # it on the TPU.
    expected = torch.arange(384, device='cpu').view(12, 4, 8, 1)[:, 0:4:3]
    x = expected.to(device='tpu')
    self.assertTrue(x.is_contiguous())

    # Act: force the strides to match expected
    y = tpu_torch_compile.force_strides(
        x, expected.stride(), expected.storage_offset()
    )

    # Assert: the tensor metadata is changed to match expected
    self.assertEqual(y.shape, expected.shape)
    self.assertEqual(y.dtype, expected.dtype)
    self.assertEqual(y.stride(), expected.stride())
    self.assertEqual(y.storage_offset(), expected.storage_offset())

    # Assert: the tensor values are unchanged
    actual = y.cpu()
    utils.assert_close(actual=actual, expected=expected)

  def test_force_strides_broadcast(self):
    # Arrange: create a broadcasted tensor on the CPU, and a contiguous copy of
    # it on the TPU.
    expected = torch.arange(6, device='cpu').view(2, 3, 1).expand(2, 3, 4)
    x = expected.to(device='tpu')
    self.assertTrue(x.is_contiguous())

    # Act: force the strides to match expected
    y = tpu_torch_compile.force_strides(
        x, expected.stride(), expected.storage_offset()
    )

    # Assert: the tensor metadata is changed to match expected
    self.assertEqual(y.shape, expected.shape)
    self.assertEqual(y.dtype, expected.dtype)
    self.assertEqual(y.stride(), expected.stride())
    self.assertEqual(y.storage_offset(), expected.storage_offset())

    # Assert: the tensor values are unchanged
    actual = y.cpu()
    utils.assert_close(actual=actual, expected=expected)

  def test_force_strides_one_dimension_overlap(self):
    # Arrange: create a tensor on the CPU with overlapping strides on a single
    # dimension
    expected = torch.arange(13, dtype=torch.float32, device='cpu').as_strided(
        size=(2, 3, 4), stride=(6, 1, 1), storage_offset=1
    )
    # Check that the view logic is correct on the CPU.
    # expected[0] and expected[1] each contain overlapping data,
    # but expected[0] and expected[1] are disjoint from each other.
    expected_values = torch.tensor(
        [
            [[1.0, 2.0, 3.0, 4.0], [2.0, 3.0, 4.0, 5.0], [3.0, 4.0, 5.0, 6.0]],
            [
                [7.0, 8.0, 9.0, 10.0],
                [8.0, 9.0, 10.0, 11.0],
                [9.0, 10.0, 11.0, 12.0],
            ],
        ],
        dtype=torch.float32,
        device='cpu',
    )
    utils.assert_close(actual=expected, expected=expected_values)
    x = expected.to(device='tpu')
    self.assertEqual(x.stride(), expected.to(device='cpu', copy=True).stride())

    # Act: force the strides to match expected
    y = tpu_torch_compile.force_strides(
        x, expected.stride(), expected.storage_offset()
    )

    # Assert: the tensor metadata is changed to match expected
    self.assertEqual(y.shape, expected.shape)
    self.assertEqual(y.dtype, expected.dtype)
    self.assertEqual(y.stride(), expected.stride())
    self.assertEqual(y.storage_offset(), expected.storage_offset())

    # Assert: the tensor values are unchanged
    actual = y.cpu()
    utils.assert_close(actual=actual, expected=expected)

  def test_force_strides_two_dimension_overlap(self):
    # Arrange: create a tensor on the CPU with overlapping strides on multiple
    # dimensions
    expected = torch.arange(12, dtype=torch.float32, device='cpu').as_strided(
        size=(2, 3, 4), stride=(5, 1, 1), storage_offset=1
    )
    # Check that the view logic is correct on the CPU.
    # expected[0] and expected[1] each contain overlapping data, and they also
    # overlap with each other.
    expected_values = torch.tensor(
        [
            [[1.0, 2.0, 3.0, 4.0], [2.0, 3.0, 4.0, 5.0], [3.0, 4.0, 5.0, 6.0]],
            [
                [6.0, 7.0, 8.0, 9.0],
                [7.0, 8.0, 9.0, 10.0],
                [8.0, 9.0, 10.0, 11.0],
            ],
        ],
        dtype=torch.float32,
        device='cpu',
    )
    utils.assert_close(actual=expected, expected=expected_values)
    x = expected.to(device='tpu')
    self.assertEqual(x.stride(), expected.to(device='cpu', copy=True).stride())

    # Act: force the strides to match expected
    y = tpu_torch_compile.force_strides(
        x, expected.stride(), expected.storage_offset()
    )

    # Assert: the tensor metadata is changed to match expected
    self.assertEqual(y.shape, expected.shape)
    self.assertEqual(y.dtype, expected.dtype)
    self.assertEqual(y.stride(), expected.stride())
    self.assertEqual(y.storage_offset(), expected.storage_offset())

    # Assert: the tensor values are unchanged
    actual = y.cpu()
    utils.assert_close(actual=actual, expected=expected)

  def test_optimization_barrier_on_non_contiguous_tensor(self):
    class Model(torch.nn.Module):

      def forward(self, x):
        return x.t()

    model = Model()
    x = torch.ones((2, 2), device=torch.device('tpu'))
    self.assertEqual(x.shape, (2, 2))

    gm = make_fx(model)(x)

    # Mark the transpose node for recompute
    for node in gm.graph.nodes:
      if 'aten.t' in str(node.target):
        node.meta['recompute'] = (
            torch.utils.checkpoint.CheckpointPolicy.MUST_RECOMPUTE
        )

    # Compile with StaticCompiler.
    compiler_instance = compiler.StaticCompiler()
    x = torch.ones((2, 2), device=torch.device('tpu'))
    # is_fwd=False triggers backward pass compilation which invokes marking of
    # activation checkpoints.
    executable = compiler_instance(gm, [x], is_fwd=False)

    res = executable([x])

    # Assert: the output should preserve the transposed strides (1, 2)
    # instead of being contiguous (2, 1)
    self.assertEqual(res.shape, (2, 2))
    self.assertEqual(res.stride(), (1, 2))

  def test_static_compiler_none_args(self):
    class Model(torch.nn.Module):

      def forward(self, x, y):
        if y is not None:
          return x + y
        return x + x

    model = Model()
    x = torch.ones((2, 2), device=torch.device('tpu'))

    gm = make_fx(model)(x, None)

    compiler_instance = compiler.StaticCompiler()
    executable = compiler_instance(gm, [x, None])

    _ = executable([x])

  def test_static_compiler_scalar(self):
    class Model(torch.nn.Module):

      def forward(self, x, y):
        return x + y

    model = Model()
    x = torch.ones((2, 2), device=torch.device('tpu'))
    x.cpu()  # Force materialization to verify layout extraction with scalars

    gm = make_fx(model)(x, 1)

    compiler_instance = compiler.StaticCompiler()
    executable = compiler_instance(gm, [x, 1])

    _ = executable([x, 1])

  def test_dynamic_placeholder(self):
    max_dynamic_dim = 100
    static_dim_1 = 128
    static_dim_2 = 64
    logical_dynamic_dim = 4

    with eager_mode_compile_fx_graph():
      sizes = [max_dynamic_dim, static_dim_1]
      dtype = torch.bfloat16
      bounds = ([0], [max_dynamic_dim])
      dynamic_placeholder = tpu_torch_compile.dynamic_placeholder(
          sizes, dtype, bounds
      )
      static_placeholder = torch.ones(
          static_dim_1,
          static_dim_2,
          dtype=torch.bfloat16,
          device='cpu',
      ).to(device=torch.device('tpu'))
      res = torch.matmul(dynamic_placeholder, static_placeholder)

    result_tensors = [res]
    argument_tensors = [dynamic_placeholder, static_placeholder]
    mlir = tpu_torch_compile.build_mlir(
        result_tensors, argument_tensors, use_stablehlo_bounds=True
    )
    mlir_text = tpu_torch_compile.serialize_mlir_text(mlir)

    # Compare complete MLIR (ignoring dynamic module name)
    normalized_mlir_text = re.sub(
        r'module @tt_jit_[a-zA-Z0-9_]+ {',
        'module @tt_jit_compile_api_test_test_dynamic_placeholder_mm {',
        mlir_text,
    )
    expected_mlir = textwrap.dedent("""\
        module @tt_jit_compile_api_test_test_dynamic_placeholder_mm {
          func.func @main(%arg0: tensor<?x128xbf16, #stablehlo.bounds<100, ?>>, %arg1: tensor<128x64xbf16>) -> tensor<?x64xbf16, #stablehlo.bounds<100, ?>> {
            %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<?x128xbf16, #stablehlo.bounds<100, ?>>, tensor<128x64xbf16>) -> tensor<?x64xbf16, #stablehlo.bounds<100, ?>>
            return %0 : tensor<?x64xbf16, #stablehlo.bounds<100, ?>>
          }
        }""")

    self.assertEqual(normalized_mlir_text.strip(), expected_mlir.strip())

    # Compile and execute to verify the result
    executable = tpu_torch_compile.compile_mlir(mlir)

    physical_dynamic_input = torch.randn(
        max_dynamic_dim,
        static_dim_1,
        dtype=torch.bfloat16,
        device=torch.device('tpu'),
    )
    logical_size = torch.tensor(
        logical_dynamic_dim, dtype=torch.int32, device=torch.device('tpu')
    )
    dynamic_input = torch.ops.tpu._set_dimension_logical_size(
        physical_dynamic_input, 0, logical_size
    )

    static_input = torch.randn(
        static_dim_1,
        static_dim_2,
        dtype=torch.bfloat16,
        device=torch.device('tpu'),
    )

    results = tpu_torch_compile.execute(
        executable,
        [dynamic_input, static_input],
        output_shapes=[
            tpu_torch_compile.OutputShape([logical_dynamic_dim, static_dim_2])
        ],
    )
    self.assertLen(results, 1)
    actual_res = results[0]
    self.assertEqual(actual_res.shape, (logical_dynamic_dim, static_dim_2))

    expected_dynamic_input = physical_dynamic_input[
        :logical_dynamic_dim, :
    ].cpu()
    expected_static_input = static_input.cpu()
    expected_res = torch.matmul(expected_dynamic_input, expected_static_input)

    utils.assert_close(actual_res, expected_res, rtol=1e-2, atol=1e-2)

  def test_compiled_module_output_to_eager_op_dynamic_major_dim(self):
    """Verifies passing compiled module outputs (dynamic PJRT buffers) into eager ops works."""
    max_dynamic_dim = 100
    static_dim_1 = 128
    static_dim_2 = 64
    logical_dynamic_dim = 4

    with eager_mode_compile_fx_graph():
      sizes = [max_dynamic_dim, static_dim_1]
      dtype = torch.bfloat16
      bounds = ([0], [max_dynamic_dim])
      dynamic_placeholder = tpu_torch_compile.dynamic_placeholder(
          sizes, dtype, bounds
      )
      static_placeholder = torch.ones(
          static_dim_1,
          static_dim_2,
          dtype=torch.bfloat16,
          device='cpu',
      ).to(device=torch.device('tpu'))
      res = torch.matmul(dynamic_placeholder, static_placeholder)

    result_tensors = [res]
    argument_tensors = [dynamic_placeholder, static_placeholder]
    mlir = tpu_torch_compile.build_mlir(
        result_tensors, argument_tensors, use_stablehlo_bounds=True
    )
    executable = tpu_torch_compile.compile_mlir(mlir)

    physical_dynamic_input = torch.randn(
        max_dynamic_dim,
        static_dim_1,
        dtype=torch.bfloat16,
        device=torch.device('tpu'),
    )
    logical_size = torch.tensor(
        logical_dynamic_dim, dtype=torch.int32, device=torch.device('tpu')
    )
    dynamic_input = torch.ops.tpu._set_dimension_logical_size(
        physical_dynamic_input, 0, logical_size
    )

    static_input = torch.randn(
        static_dim_1,
        static_dim_2,
        dtype=torch.bfloat16,
        device=torch.device('tpu'),
    )

    results = tpu_torch_compile.execute(
        executable,
        [dynamic_input, static_input],
        output_shapes=[
            tpu_torch_compile.OutputShape(
                [logical_dynamic_dim, static_dim_2], is_dynamic=True
            )
        ],
    )
    compiled_output = results[0]
    self.assertTrue(tpu_torch_compile.is_device_shape_dynamic(compiled_output))

    # Perform an eager operation on the compiled output
    eager_result = compiled_output + 1.0

    # Verify expected values
    expected_dynamic_input = physical_dynamic_input[
        :logical_dynamic_dim, :
    ].cpu()
    expected_static_input = static_input.cpu()
    expected_res = (
        torch.matmul(expected_dynamic_input, expected_static_input) + 1.0
    )

    utils.assert_close(eager_result.cpu(), expected_res, rtol=1e-2, atol=1e-2)

  def test_compiled_module_output_to_eager_op_dynamic_intermediate_dim(self):
    """Verifies 3D tensor with dynamic middle dimension passed to eager ops works."""
    batch_dim = 8
    max_dynamic_dim = 100
    static_dim_2 = 64
    logical_dynamic_dim = 4

    with eager_mode_compile_fx_graph():
      sizes = [batch_dim, max_dynamic_dim, static_dim_2]
      dtype = torch.bfloat16
      bounds = ([1], [max_dynamic_dim])
      dynamic_placeholder = tpu_torch_compile.dynamic_placeholder(
          sizes, dtype, bounds
      )
      res = dynamic_placeholder * 2.0

    result_tensors = [res]
    argument_tensors = [dynamic_placeholder]
    mlir = tpu_torch_compile.build_mlir(
        result_tensors, argument_tensors, use_stablehlo_bounds=True
    )
    executable = tpu_torch_compile.compile_mlir(mlir)

    physical_dynamic_input = torch.randn(
        batch_dim,
        max_dynamic_dim,
        static_dim_2,
        dtype=torch.bfloat16,
        device=torch.device('tpu'),
    )
    logical_size = torch.tensor(
        logical_dynamic_dim, dtype=torch.int32, device=torch.device('tpu')
    )
    dynamic_input = torch.ops.tpu._set_dimension_logical_size(
        physical_dynamic_input, 1, logical_size
    )

    results = tpu_torch_compile.execute(
        executable,
        [dynamic_input],
        output_shapes=[
            tpu_torch_compile.OutputShape(
                [batch_dim, logical_dynamic_dim, static_dim_2]
            )
        ],
    )
    compiled_output = results[0]
    self.assertEqual(
        compiled_output.shape, (batch_dim, logical_dynamic_dim, static_dim_2)
    )

    # Eager mode op (+ 1.0) on 3D tensor output
    eager_result = compiled_output + 1.0

    expected_input = physical_dynamic_input[:, :logical_dynamic_dim, :].cpu()
    expected_res = (expected_input * 2.0) + 1.0

    utils.assert_close(eager_result.cpu(), expected_res, rtol=1e-2, atol=1e-2)

  def test_compiled_module_output_to_eager_op_dynamic_minor_dim(self):
    """Verifies passing compiled module outputs (dynamic PJRT buffers) into eager ops works."""
    max_dynamic_dim = 256
    static_dim = 128
    logical_dynamic_dim = 4

    with eager_mode_compile_fx_graph():
      sizes = [static_dim, max_dynamic_dim]
      dtype = torch.bfloat16
      bounds = ([1], [max_dynamic_dim])
      dynamic_placeholder = tpu_torch_compile.dynamic_placeholder(
          sizes, dtype, bounds
      )
      res = dynamic_placeholder * 2.0

    result_tensors = [res]
    argument_tensors = [dynamic_placeholder]
    mlir = tpu_torch_compile.build_mlir(
        result_tensors, argument_tensors, use_stablehlo_bounds=True
    )
    executable = tpu_torch_compile.compile_mlir(mlir)

    physical_dynamic_input = torch.randn(
        static_dim,
        max_dynamic_dim,
        dtype=torch.bfloat16,
        device=torch.device('tpu'),
    )
    logical_size = torch.tensor(
        logical_dynamic_dim, dtype=torch.int32, device=torch.device('tpu')
    )
    dynamic_input = torch.ops.tpu._set_dimension_logical_size(
        physical_dynamic_input, 1, logical_size
    )

    results = tpu_torch_compile.execute(
        executable,
        [dynamic_input],
        output_shapes=[
            tpu_torch_compile.OutputShape([static_dim, logical_dynamic_dim])
        ],
    )
    compiled_output = results[0]
    self.assertEqual(compiled_output.shape, (static_dim, logical_dynamic_dim))

    # Eager mode op (+ 1.0) on 2D output with dynamic minor dimension
    eager_result = compiled_output + 1.0

    expected_input = physical_dynamic_input[:, :logical_dynamic_dim].cpu()
    expected_res = (expected_input * 2.0) + 1.0

    utils.assert_close(eager_result.cpu(), expected_res, rtol=1e-2, atol=1e-2)

  def test_eager_module_inputs_different_layouts(self):
    """Verifies eager op execution with input tensors having different layouts."""
    dim0, dim1 = 8, 64
    x = torch.randn(dim0, dim1, dtype=torch.bfloat16, device='tpu')

    # Tensor 1 created with default layout [1, 0]
    t_default = torch.randn(dim0, dim1, dtype=torch.bfloat16, device='cpu').to(
        device=torch.device('tpu')
    )

    # Tensor 2 created with non-default column-major layout [0, 1]
    layout_non_default = annotations.TpuLayout(minor_to_major=[0, 1])
    with annotations.LayoutContext(layout_non_default):
      t_non_default = torch.randn(
          dim0, dim1, dtype=torch.bfloat16, device='cpu'
      ).to(device=torch.device('tpu'))

    # Eager Op 1: operates with default layout input
    eager_result_1 = x + t_default

    # Eager Op 2: operates with non-default layout input
    eager_result_2 = x + t_non_default

    expected_res_1 = x.cpu() + t_default.cpu()
    expected_res_2 = x.cpu() + t_non_default.cpu()

    utils.assert_close(
        eager_result_1.cpu(), expected_res_1, rtol=1e-2, atol=1e-2
    )
    utils.assert_close(
        eager_result_2.cpu(), expected_res_2, rtol=1e-2, atol=1e-2
    )

  def test_get_default_layout(self):
    layout = tpu_torch_compile.get_default_layout(torch.float32, [2, 3])
    self.assertIsInstance(layout, tuple)
    self.assertLen(layout, 3)
    minor_to_major, tiles, element_size_in_bits = layout
    self.assertIsInstance(minor_to_major, list)
    self.assertIsInstance(tiles, list)
    self.assertIsInstance(element_size_in_bits, int)
    self.assertEqual(minor_to_major, [1, 0])

    # Packed float4_e2m1fn_x2 tensors double their last dimension on TPU;
    # [100, 64] packed has unpacked XLA shape [100, 128].
    for packed_shape in ([8, 64], [100, 64]):
      fp4_x = (
          torch.zeros(packed_shape, dtype=torch.uint8)
          .view(torch.float4_e2m1fn_x2)
          .to(device=torch.device('tpu'))
      )
      device_layout = tpu_torch_compile.get_device_layout_if_materialized(fp4_x)
      default_layout = tpu_torch_compile.get_default_layout(
          fp4_x.dtype, list(fp4_x.shape)
      )
      self.assertEqual(default_layout[:2], device_layout[:2])
      self.assertIsNone(compiler.get_non_default_device_layout(fp4_x))

  def test_is_device_shape_dynamic(self):
    x_static = torch.ones(2, 3, device='tpu')
    self.assertFalse(tpu_torch_compile.is_device_shape_dynamic(x_static))

    def fn(x):
      return x + 1

    compiled_fn = torch.compile(fn, backend='tpu')
    dynamic_input = torch.randn(5, 10, device='tpu')
    torch._dynamo.mark_dynamic(dynamic_input, 0)
    dynamic_output = compiled_fn(dynamic_input)
    self.assertTrue(tpu_torch_compile.is_device_shape_dynamic(dynamic_output))

  @parameterized.named_parameters(
      ('leading_dim_even', 0, (4, 4), (6, 4)),
      ('leading_dim_odd', 0, (4, 3), (6, 3)),
      ('last_dim_even', 1, (4, 4), (4, 6)),
      ('last_dim_odd', 1, (4, 3), (4, 5)),
  )
  def test_dynamic_compile_fp4(self, dynamic_dim, shape1, shape2):
    torch._dynamo.reset()

    @torch.compile(backend='tpu')
    def fn(x):
      return x.clone()

    for idx, shape in enumerate((shape1, shape2)):
      numel = shape[0] * shape[1]
      raw = (torch.arange(numel, dtype=torch.uint8) * 17 + idx).reshape(shape)
      x = raw.view(torch.float4_e2m1fn_x2).to(device='tpu')
      if idx == 0:
        torch._dynamo.mark_dynamic(x, dynamic_dim)
      out = fn(x)
      self.assertEqual(tuple(out.shape), shape)
      self.assertEqual(out.dtype, torch.float4_e2m1fn_x2)
      self.assertTrue(torch.equal(out.cpu().view(torch.uint8), raw))

  @parameterized.named_parameters(
      ('leading_dim_odd', 0, [4, 3], [8, 3], 8),
      ('last_dim_odd', 1, [4, 3], [4, 6], 6),
  )
  def test_dynamic_pad_and_slice_fp4(
      self, dynamic_dim, target_shape, padded_shape, upper_bound
  ):
    pad_result = tpu_torch_compile.get_dynamic_pad_module(
        [(target_shape, torch.float4_e2m1fn_x2)],
        [([dynamic_dim], [upper_bound])],
    )
    slice_result = tpu_torch_compile.get_or_compile_slice_module(
        [target_shape],
        [padded_shape],
        [torch.float4_e2m1fn_x2],
    )

    numel = target_shape[0] * target_shape[1]
    raw = (torch.arange(numel, dtype=torch.uint8) * 13 + 5).reshape(
        target_shape
    )
    x = raw.view(torch.float4_e2m1fn_x2).to(device='tpu')

    padded = tpu_torch_compile.execute(
        pad_result.executable,
        [x],
        output_shapes=[tpu_torch_compile.OutputShape(is_dynamic=True)],
    )[0]
    self.assertEqual(tuple(padded.shape), tuple(padded_shape))
    self.assertTrue(tpu_torch_compile.is_device_shape_dynamic(padded))

    logical_size = torch.tensor(
        target_shape[dynamic_dim], dtype=torch.int32, device='tpu'
    )
    marked = torch.ops.tpu._set_dimension_logical_size(
        padded, dynamic_dim, logical_size
    )
    sliced = tpu_torch_compile.execute(slice_result.executable, [marked])[0]
    self.assertEqual(tuple(sliced.shape), tuple(target_shape))
    self.assertEqual(sliced.dtype, torch.float4_e2m1fn_x2)
    self.assertTrue(torch.equal(sliced.cpu().view(torch.uint8), raw))

  def test_get_dynamic_pad_module(self):
    tensor_info = [([1, 4], torch.int32)]
    bounds_list = [([1], [8])]

    compile_result = tpu_torch_compile.get_dynamic_pad_module(
        tensor_info, bounds_list
    )
    self.assertIsNotNone(compile_result.executable)
    self.assertIsNotNone(compile_result.module)

    mlir_text = tpu_torch_compile.serialize_mlir_text(compile_result.module)
    self.assertIn('stablehlo.set_dimension_size', mlir_text)

    input_tensor = torch.ones(1, 4, dtype=torch.int32, device='tpu')
    result = tpu_torch_compile.execute(
        compile_result.executable,
        [input_tensor],
        output_shapes=[tpu_torch_compile.OutputShape(is_dynamic=True)],
    )
    self.assertLen(result, 1)
    padded_tensor = result[0]
    self.assertEqual(padded_tensor.shape, (1, 8))
    self.assertTrue(tpu_torch_compile.is_device_shape_dynamic(padded_tensor))

    expected = torch.tensor([[1, 1, 1, 1]], dtype=torch.int32)
    utils.assert_close(padded_tensor.cpu()[:, :4], expected)

    # Also test when runtime dimension size equals upper bound ([1, 8] <= [1, 8]).
    at_bound_info = [([1, 8], torch.int32)]
    at_bound_compile_result = tpu_torch_compile.get_dynamic_pad_module(
        at_bound_info, bounds_list
    )
    at_bound_input = torch.ones(1, 8, dtype=torch.int32, device='tpu')
    at_bound_result = tpu_torch_compile.execute(
        at_bound_compile_result.executable,
        [at_bound_input],
        output_shapes=[tpu_torch_compile.OutputShape(is_dynamic=True)],
    )
    self.assertLen(at_bound_result, 1)
    at_bound_padded = at_bound_result[0]
    self.assertEqual(at_bound_padded.shape, (1, 8))
    self.assertTrue(tpu_torch_compile.is_device_shape_dynamic(at_bound_padded))
    utils.assert_close(
        at_bound_padded.cpu(), torch.ones(1, 8, dtype=torch.int32)
    )

  def test_static_compiler_buffer_donation(self):
    def simple_fn(x, y):
      return x + y, x * 2

    x = torch.randn(2, 3, device=self.device)
    y = torch.randn(2, 3, device=self.device)

    gm = make_fx(simple_fn)(x, y)

    debug: TpuCompileDebug = TpuCompileDebug()
    comp = StaticCompiler(debug=debug)

    donated_inputs = [0]
    compiled_executable = comp(gm, [x, y], donated_inputs=donated_inputs)

    self.assertIsNotNone(compiled_executable)
    self.assertLen(debug.stablehlo_forward_text, 1)
    self.assertIn('jax.buffer_donor = true', debug.stablehlo_forward_text[0])

    x_cpu = x.cpu().clone()
    y_cpu = y.cpu().clone()
    expected_add = x_cpu + y_cpu
    expected_mul = x_cpu * 2

    res = compiled_executable(x, y)

    utils.assert_close(res[0].cpu(), expected_add)
    utils.assert_close(res[1].cpu(), expected_mul)

    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=verify buffer donation
        RuntimeError,
        r'to_copy\(\): cannot start a device to host copy from a donated or'
        r' deleted buffer',
    ):
      x.cpu()

    # y should still be accessible
    y.cpu()

  @parameterized.named_parameters(
      dict(testcase_name='clone', share=lambda x, y: ((x, y), x.clone())),
      dict(
          testcase_name='lazy_clone',
          share=lambda x, y: ((x, y), torch._lazy_clone(x)),
      ),
      dict(testcase_name='duplicate_argument', share=lambda x, y: ((x, x), x)),
  )
  def test_static_compiler_buffer_donation_skips_shared_buffer(
      self,
      share: Callable[
          [torch.Tensor, torch.Tensor],
          tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor],
      ],
  ):
    """A donated input buffer that another tensor shares isn't consumed."""

    def simple_fn(x, y):
      return x + y, x * 2

    x = torch.randn(2, 3, device=self.device)
    y = torch.randn(2, 3, device=self.device)
    compiled_executable = StaticCompiler()(
        make_fx(simple_fn)(x, y), [x, y], donated_inputs=[0]
    )
    args, sharer = share(x, y)
    x_cpu, second_cpu = (arg.cpu() for arg in args)

    res = compiled_executable(*args)

    utils.assert_close(res[0].cpu(), x_cpu + second_cpu)
    utils.assert_close(res[1].cpu(), x_cpu * 2)
    utils.assert_close(x.cpu(), x_cpu)
    utils.assert_close(sharer.cpu(), x_cpu)

  @absltest.skipIf(
      not _HAS_AO_OPS,
      '`torch._functorch._activation_offloading.offload_ops` is not available'
      ' in this PyTorch version',
  )
  def test_static_compiler_buffer_donation_consumes_shared_pinned_host_buffer(
      self,
  ):
    """Shared pinned host buffers are donated since PJRT cannot deny them."""

    def add_one_on_host(h):
      return torch.ops.ao.offload(torch.ops.ao.reload(h, self.device) + 1.0)

    h = torch.ops.ao.offload(torch.zeros(16, 128, device=self.device))
    compiled_executable = StaticCompiler()(
        make_fx(add_one_on_host)(h), [h], donated_inputs=[0]
    )
    h_clone = h.clone()

    res = compiled_executable(h)

    utils.assert_close(res.cpu(), torch.ones(16, 128))
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=verify buffer donation
        RuntimeError, r'donated or deleted buffer'
    ):
      h_clone.cpu()

  def test_static_compiler_buffer_donation_skips_aliased_view_and_dedup_args(
      self,
  ):
    def add_slice_fn(a, b):
      return a + b.unsqueeze(0)

    x_slice = torch.randn(4, 3, device=self.device)
    x_row = x_slice[0]
    x_slice_cpu = x_slice.cpu()
    slice_gm = make_fx(add_slice_fn)(x_slice, x_row)
    slice_exec = StaticCompiler()(
        slice_gm, [x_slice, x_row], donated_inputs=[0]
    )
    expected_slice = x_slice_cpu + x_slice_cpu[0].unsqueeze(0)
    res_slice = slice_exec(x_slice, x_row)
    utils.assert_close(res_slice.cpu(), expected_slice)
    utils.assert_close(x_slice.cpu(), x_slice_cpu)
    utils.assert_close(x_row.cpu(), x_slice_cpu[0])

    # Positive check: when distinct tensors are passed, slice_exec donates arg 0.
    x_fresh = torch.randn(4, 3, device=self.device)
    other_row = torch.randn(3, device=self.device)
    expected_fresh = x_fresh.cpu() + other_row.cpu().unsqueeze(0)
    res_fresh = slice_exec(x_fresh, other_row)
    utils.assert_close(res_fresh.cpu(), expected_fresh)
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=verify buffer donation
        RuntimeError, r'donated or deleted buffer'
    ):
      x_fresh.cpu()

    def add_flat_fn(a, b):
      return a + b.view(a.shape)

    x_mat = torch.randn(2, 3, device=self.device)
    x_flat = x_mat.view(-1)
    x_mat_cpu = x_mat.cpu()
    flat_gm = make_fx(add_flat_fn)(x_mat, x_flat)
    flat_exec = StaticCompiler()(flat_gm, [x_mat, x_flat], donated_inputs=[0])
    expected_flat = x_mat_cpu * 2
    res_flat = flat_exec(x_mat, x_flat)
    utils.assert_close(res_flat.cpu(), expected_flat)
    utils.assert_close(x_mat.cpu(), x_mat_cpu)
    utils.assert_close(x_flat.cpu(), x_mat_cpu.reshape(-1))

    # Deduplicated identical arguments ([px, px] -> argument_indices [0, 0])
    # still skip donation because two runtime arguments alias parameter 0.
    px = torch.randn(2, 3, device=self.device)
    px_cpu = px.cpu()
    with eager_mode_compile_fx_graph():
      pz = px + px
    dedup_result = tpu_torch_compile.traverse_and_compile(
        [pz], [px, px], donated_inputs=[0]
    )
    res_dedup = tpu_torch_compile.execute(dedup_result.executable, [px, px])
    utils.assert_close(res_dedup[0].cpu(), px_cpu * 2)
    utils.assert_close(px.cpu(), px_cpu)

    # Aliased view arguments ([pa, pa.t()]) share storage across runtime
    # arguments, so donation must be skipped.
    pa = torch.randn(2, 3, device=self.device)
    pa_t = pa.t()
    pa_cpu = pa.cpu()
    with eager_mode_compile_fx_graph():
      pz_alias = pa + pa_t.t()
    alias_result = tpu_torch_compile.traverse_and_compile(
        [pz_alias], [pa, pa_t], donated_inputs=[0]
    )
    res_alias = tpu_torch_compile.execute(alias_result.executable, [pa, pa_t])
    utils.assert_close(res_alias[0].cpu(), pa_cpu * 2)
    utils.assert_close(pa.cpu(), pa_cpu)
    utils.assert_close(pa_t.cpu(), pa_cpu.t())

  def test_static_compiler_buffer_donation_changes_cache_key(self):
    def simple_fn(x, y):
      return x - y, x * 3

    x = torch.randn(3, 5, device=self.device)
    y = torch.randn(3, 5, device=self.device)
    gm = make_fx(simple_fn)(x, y)
    comp = StaticCompiler()

    for donated_first in (False, True):
      with self.subTest(donated_first=donated_first):
        torch.tpu._clear_cache()
        initial_hits = torch.tpu._get_cache_hits()

        for donate_x in (donated_first, not donated_first):
          comp(
              gm,
              [x, y],
              donated_inputs=[0] if donate_x else [],
          )
        self.assertEqual(torch.tpu._get_cache_hits(), initial_hits)

        comp(gm, [x, y], donated_inputs=[0] if donated_first else [])
        self.assertEqual(torch.tpu._get_cache_hits(), initial_hits + 1)

  @parameterized.named_parameters(
      ('basic', lambda buf, x: buf.add_(x), False),
      ('unsqueezed', lambda buf, x: buf.unsqueeze_(0).add_(x), False),
      ('inference_mode', lambda buf, x: buf.add_(x), True),
  )
  def test_static_compiler_writes_back_input_mutation(
      self, write, inference_mode
  ):
    def step(buf, x):
      write(buf, x)
      return (x * 2,)

    buf = torch.zeros(4, device=self.device)
    x = torch.arange(4, dtype=torch.float32, device=self.device)
    gm = make_fx(step)(buf.clone(), x)
    with torch.inference_mode(inference_mode):
      if inference_mode:
        buf = torch.zeros(4, device=self.device)
      compiled_executable = StaticCompiler()(gm, [buf, x])
      for calls in (1, 2):
        (res,) = compiled_executable(buf, x)
        utils.assert_close(res.cpu(), x.cpu() * 2)
        utils.assert_close(buf.cpu(), x.cpu() * calls)

  def test_static_compiler_write_back_disabled_leaves_input_unchanged(self):
    def step(buf, x):
      buf.add_(x)
      return (x * 2,)

    buf = torch.zeros(4, device=self.device)
    x = torch.arange(4, dtype=torch.float32, device=self.device)
    gm = make_fx(step)(buf.clone(), x)
    compiled_executable = StaticCompiler(write_back_mutated_inputs=False)(
        gm, [buf, x]
    )
    (res,) = compiled_executable(buf, x)
    utils.assert_close(res.cpu(), x.cpu() * 2)
    utils.assert_close(buf.cpu(), torch.zeros(4))

  def test_static_compiler_writes_back_input_mutation_through_view(self):
    def step(buf, x):
      buf[1].add_(x)
      buf.t()[0].mul_(2)
      return (x + 1,)

    buf = torch.ones(3, 4, device=self.device)
    x = torch.arange(4, dtype=torch.float32, device=self.device)
    expected = buf.cpu().clone()
    step(expected, x.cpu())
    gm = make_fx(step)(buf.clone(), x)
    compiled_executable = StaticCompiler()(gm, [buf, x])

    (res,) = compiled_executable(buf, x)
    utils.assert_close(res.cpu(), x.cpu() + 1)
    utils.assert_close(buf.cpu(), expected)

  def test_static_compiler_writes_back_zero_output_graph(self):
    def step(buf, x):
      buf.add_(x)
      return ()

    buf = torch.zeros(4, device=self.device)
    x = torch.arange(4, dtype=torch.float32, device=self.device)
    gm = make_fx(step)(buf.clone(), x)
    compiled_executable = StaticCompiler()(gm, [buf, x])

    for calls in (1, 2):
      self.assertEqual(compiled_executable(buf, x), ())
      utils.assert_close(buf.cpu(), x.cpu() * calls)

  def test_static_compiler_write_back_is_picklable(self):
    def step(buf, x):
      buf.add_(x)
      return (x * 2,)

    buf = torch.zeros(4, device=self.device)
    x = torch.arange(4, dtype=torch.float32, device=self.device)
    gm = make_fx(step)(buf.clone(), x)
    compiled_executable = StaticCompiler()(gm, [buf, x])
    unpickled = pickle.loads(pickle.dumps(compiled_executable))

    (res,) = unpickled(buf, x)
    utils.assert_close(res.cpu(), x.cpu() * 2)
    utils.assert_close(buf.cpu(), x.cpu())

  def test_static_compiler_donated_input_mutation_is_written_back(self):
    def step(buf, x):
      buf.mul_(x)
      return (x.sum(),)

    buf = torch.full((8, 128), 3.0, device=self.device)
    x = torch.full((8, 128), 2.0, device=self.device)
    gm = make_fx(step)(buf.clone(), x)
    debug = TpuCompileDebug()
    compiled_executable = StaticCompiler(debug=debug)(
        gm, [buf, x], donated_inputs=[0]
    )

    self.assertIn('jax.buffer_donor = true', debug.stablehlo_forward_text[0])
    compiled_executable(buf, x)
    utils.assert_close(buf.cpu(), torch.full((8, 128), 6.0))

  def test_static_compiler_donated_partial_view_return_still_writes_back(self):
    def step(buf, x):
      buf.add_(x)
      return (buf[0],)

    buf = torch.zeros(8, 128, device=self.device)
    x = torch.arange(8 * 128, dtype=torch.float32, device=self.device).reshape(
        8, 128
    )
    gm = make_fx(step)(buf.clone(), x)
    compiled_executable = StaticCompiler()(gm, [buf, x], donated_inputs=[0])

    (first_row,) = compiled_executable(buf, x)
    utils.assert_close(first_row.cpu(), x.cpu()[0])
    utils.assert_close(buf.cpu(), x.cpu())

  def test_static_compiler_non_tensor_before_donated_returned_mutated_input(
      self,
  ):
    # A non-tensor argument shifts args indices relative to tensor-only
    # donated_inputs indices. Donated+returned buf (tensor index 0, arg index 1)
    # must still skip write-back rather than duplicating the output.
    def step(scale, buf, x):
      return (buf.add_(x * scale),)

    buf = torch.zeros(8, 128, device=self.device)
    x = torch.ones(8, 128, device=self.device)
    gm = make_fx(step)(2.0, buf.clone(), x)
    compiled_executable = StaticCompiler()(
        gm, [2.0, buf, x], donated_inputs=[0]
    )

    (res,) = compiled_executable(2.0, buf, x)
    utils.assert_close(res.cpu(), torch.full((8, 128), 2.0))
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=verify buffer donation
        RuntimeError,
        r'to_copy\(\): cannot start a device to host copy from a donated or'
        r' deleted buffer',
    ):
      buf.cpu()

  def test_static_compiler_warns_on_input_mutation_with_dynamic_shapes(self):
    def step(buf, x):
      buf.mul_(x)
      return (x.sum(),)

    buf = torch.full((8, 128), 3.0, device=self.device)
    x = torch.full((8, 128), 2.0, device=self.device)
    gm = make_fx(step)(buf.clone(), x)

    # Write-back is not supported with bounds yet: warn, keep the old output.
    with self.assertLogs(level='WARNING') as logs:
      compiled_executable = StaticCompiler(use_stablehlo_bounds=True)(
          gm, [buf, x]
      )
    self.assertIn('write-back is not supported', '\n'.join(logs.output))
    compiled_executable(buf, x)
    utils.assert_close(buf.cpu(), torch.full((8, 128), 3.0))

  @parameterized.named_parameters(
      ('pure', False, (4, 4), (2, 4)),
      ('write_to_scan_result', True, (4, 16, 16), (2, 16)),
  )
  def test_fx_to_mlir_without_input_mutation_is_unchanged(
      self, use_scan, a_shape, b_shape
  ):
    if use_scan:

      def step(ws, h):
        def body(c, w):
          n = c @ w
          return n, n.sum()

        h_n, ys = _higher_order_ops.scan(body, h, ws)
        h_n.mul_(0.5)
        return (h_n, ys)

    else:

      def step(w, x):
        return (x @ w, w.sum())

    a = torch.randn(a_shape, device=self.device)
    b = torch.randn(b_shape, device=self.device)
    gm = make_fx(step)(a.clone(), b.clone())

    texts = []
    for write_back in (False, True):
      exported = torch_tpu_export.fx_to_mlir(
          gm,
          [tpu_torch_compile.placeholder_like(t) for t in (a, b)],
          write_back_mutated_inputs=write_back,
      )
      self.assertIsInstance(exported, torch_tpu_export.ExportedMlir)
      self.assertLen(exported.mlir_result_tensors, 2)
      texts.append(exported.serialize_text())
    self.assertEqual(texts[0], texts[1])

  def test_static_compiler_writes_back_scan_output_to_input_buffers(self):
    def step(h, ws, c0, c1):
      def body(carry, w):
        nxt = carry + w
        count = torch.zeros_like(nxt[0])
        count.add_(nxt.sum(dim=0))
        return nxt, count

      carry, ys = _higher_order_ops.scan(body, h, ws)
      c0.add_(ys[0])
      c1.add_(ys[1])
      return (carry,)

    h = torch.ones(2, 4, device=self.device)
    ws = torch.arange(16, dtype=torch.float32, device=self.device).reshape(
        2, 2, 4
    )
    c0 = torch.zeros(4, device=self.device)
    c1 = torch.zeros(4, device=self.device)
    exp_c0, exp_c1 = c0.cpu().clone(), c1.cpu().clone()
    (exp_out,) = step(h.cpu(), ws.cpu(), exp_c0, exp_c1)

    gm = make_fx(step, tracing_mode='fake')(h, ws, c0.clone(), c1.clone())
    compiled_executable = StaticCompiler()(gm, [h, ws, c0, c1])
    for calls in (1, 2):
      (out,) = compiled_executable(h, ws, c0, c1)
      utils.assert_close(out.cpu(), exp_out)
      utils.assert_close(c0.cpu(), exp_c0 * calls)
      utils.assert_close(c1.cpu(), exp_c1 * calls)

  def test_static_compiler_writes_back_raw_library_op_mutation(self):
    lib = torch.library.Library('custom_tpu_test_raw', 'DEF')
    self.addCleanup(lib._destroy)  # pylint: disable=protected-access
    lib.define('add_into(Tensor(a!) t, Tensor u) -> ()')

    def add_into(t, u):
      t.add_(u)

    lib.impl('add_into', add_into, 'CompositeExplicitAutograd')
    lib.impl('add_into', lambda t, u: None, 'Meta')

    def step(buf, x):
      torch.ops.custom_tpu_test_raw.add_into(buf, x)
      return (x * 2,)

    buf = torch.zeros(4, device=self.device)
    x = torch.arange(4, dtype=torch.float32, device=self.device)
    gm = make_fx(step)(buf.clone(), x)
    compiled_executable = StaticCompiler()(gm, [buf, x])
    for calls in (1, 2):
      compiled_executable(buf, x)
      utils.assert_close(buf.cpu(), x.cpu() * calls)

  def test_static_compiler_inputs_written_from_one_source_stay_separate(self):
    def step(a, b, c):
      a.copy_(c)
      b.copy_(c)
      return (c * 2,)

    a = torch.zeros(8, 128, device=self.device)
    b = torch.zeros(8, 128, device=self.device)
    c = torch.zeros(8, 128, device=self.device)
    gm = make_fx(step)(a.clone(), b.clone(), c)
    compiled_executable = StaticCompiler()(gm, [a, b, c], donated_inputs=[0])

    # If a and b shared one buffer, donating a on call 2 would delete b's.
    for value in (1.0, 2.0):
      c = torch.full((8, 128), value, device=self.device)
      compiled_executable(a, b, c)
      utils.assert_close(a.cpu(), c.cpu())
      utils.assert_close(b.cpu(), c.cpu())

  def test_static_compiler_writes_back_returned_input_mutation(self):
    def step(buf, x):
      return (buf.add_(x),)

    buf = torch.zeros(4, device=self.device)
    x = torch.ones(4, device=self.device)
    gm = make_fx(step)(buf.clone(), x)
    compiled_executable = StaticCompiler()(gm, [buf, x])

    for calls in (1, 2):
      (res,) = compiled_executable(buf, x)
      utils.assert_close(res.cpu(), x.cpu() * calls)
      utils.assert_close(buf.cpu(), x.cpu() * calls)

  @parameterized.named_parameters(
      ('resize_same_numel', lambda buf: buf.resize_(2, 2).add_(1)),
      ('as_strided', lambda buf: buf.as_strided_((2,), (2,)).add_(1)),
      ('resize_larger', lambda buf: buf.resize_(8).fill_(1)),
  )
  def test_static_compiler_drops_shape_changing_input_write(self, write):
    def step(buf, x):
      write(buf)
      return (x * 2,)

    buf = torch.zeros(4, device=self.device)
    x = torch.arange(4, dtype=torch.float32, device=self.device)
    gm = make_fx(step)(buf.clone(), x)

    # The new value does not fit back into a (4,) tensor: warn, and drop the
    # write as before, instead of raising on every call.
    with self.assertLogs(level='WARNING') as logs:
      compiled_executable = StaticCompiler()(gm, [buf, x])
    self.assertIn("changed the input's shape", '\n'.join(logs.output))
    for _ in range(2):
      (res,) = compiled_executable(buf, x)
      utils.assert_close(res.cpu(), x.cpu() * 2)
    utils.assert_close(buf.cpu(), torch.zeros(4))

  def test_static_compiler_auto_buffer_donation_with_mutable_custom_op(self):
    @torch.library.custom_op(
        'custom_tpu_test::table_update', mutates_args={'table'}
    )
    def table_update(table: torch.Tensor, grad: torch.Tensor) -> None:
      table.add_(grad)

    @table_update.register_fake
    def _(table: torch.Tensor, grad: torch.Tensor) -> None:
      return

    def model_fn(table, grad):
      torch.ops.custom_tpu_test.table_update(table, grad)
      return table

    table = torch.randn(4, 8, device=self.device)
    grad = torch.randn(4, 8, device=self.device)

    gm = make_fx(model_fn)(table, grad)
    comp = StaticCompiler(debug=True)
    compiled_executable = comp(gm, [table, grad], donated_inputs=[0])

    self.assertIsNotNone(compiled_executable)
    self.assertTrue(hasattr(compiled_executable, 'mlir_text'))
    self.assertIn('jax.buffer_donor = true', compiled_executable.mlir_text)

    # Verify no clones of table are present
    self.assertNotIn('aten.clone', compiled_executable.graph_module_debug_str)

  def test_static_compiler_clone_preserved_when_mutated_tensor_read_downstream(
      self,
  ):
    """Verifies that when an input is mutated by a custom op but also read

    downstream, the graph executes correctly and returns both the mutated
    and unmutated/derived tensors.
    """

    @torch.library.custom_op(
        'custom_tpu_test::table_update_preserved_clone',
        mutates_args={'table'},
    )
    def table_update_preserved_clone(
        table: torch.Tensor, grad: torch.Tensor
    ) -> None:
      table.add_(grad)

    @table_update_preserved_clone.register_fake
    def _(table: torch.Tensor, grad: torch.Tensor) -> None:
      return

    def model_fn(table, grad):
      orig = table * 2.0
      torch.ops.custom_tpu_test.table_update_preserved_clone(table, grad)
      return table, orig

    table = torch.randn(4, 8, device=self.device)
    grad = torch.randn(4, 8, device=self.device)

    gm = make_fx(model_fn)(table, grad)
    comp = StaticCompiler(debug=True)
    compiled_executable = comp(gm, [table, grad])

    self.assertIsNotNone(compiled_executable)

    table_cpu = table.cpu().clone()
    grad_cpu = grad.cpu().clone()
    expected_mutated = table_cpu + grad_cpu
    expected_orig_scaled = table_cpu * 2.0

    res = compiled_executable(table, grad)
    self.assertLen(res, 2)
    utils.assert_close(res[0].cpu(), expected_mutated)
    utils.assert_close(res[1].cpu(), expected_orig_scaled)

  def test_static_compiler_mixed_mutable_and_immutable_arguments(self):
    """Verifies that in a graph with mixed mutable and immutable inputs,

    only the mutable input is buffer donated and clone-eliminated, while
    immutable inputs remain intact and non-donated.
    """

    @torch.library.custom_op(
        'custom_tpu_test::table_update_mixed', mutates_args={'table'}
    )
    def table_update_mixed(table: torch.Tensor, grad: torch.Tensor) -> None:
      table.add_(grad)

    @table_update_mixed.register_fake
    def _(table: torch.Tensor, grad: torch.Tensor) -> None:
      return

    def model_fn(table, pure_x, pure_y):
      torch.ops.custom_tpu_test.table_update_mixed(table, pure_x)
      computed = pure_x * pure_y + 1.0
      return table, computed

    table = torch.randn(4, 8, device=self.device)
    pure_x = torch.randn(4, 8, device=self.device)
    pure_y = torch.randn(4, 8, device=self.device)

    gm = make_fx(model_fn)(table, pure_x, pure_y)
    comp = StaticCompiler(debug=True)
    compiled_executable = comp(gm, [table, pure_x, pure_y], donated_inputs=[0])

    self.assertIsNotNone(compiled_executable)
    self.assertIn('jax.buffer_donor = true', compiled_executable.mlir_text)
    self.assertNotIn('aten.clone', compiled_executable.graph_module_debug_str)

    table_cpu = table.cpu().clone()
    pure_x_cpu = pure_x.cpu().clone()
    pure_y_cpu = pure_y.cpu().clone()
    expected_table = table_cpu + pure_x_cpu
    expected_computed = pure_x_cpu * pure_y_cpu + 1.0

    res = compiled_executable(table, pure_x, pure_y)
    self.assertLen(res, 2)
    utils.assert_close(res[0].cpu(), expected_table)
    utils.assert_close(res[1].cpu(), expected_computed)

    # Donated input 0 should be consumed
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=verify buffer donation
        RuntimeError,
        r'to_copy\(\): cannot start a device to host copy from a donated or'
        r' deleted buffer',
    ):
      table.cpu()

    # Immutable inputs 1 and 2 must remain valid and un-donated
    utils.assert_close(pure_x.cpu(), pure_x_cpu)
    utils.assert_close(pure_y.cpu(), pure_y_cpu)

  def test_static_compiler_multiple_mutating_ops(self):
    """Verifies that multiple independent mutable ops in a single graph

    are all reinplaced without clones and donated correctly.
    """

    @torch.library.custom_op(
        'custom_tpu_test::multi_table_update_1', mutates_args={'t1'}
    )
    def multi_table_update_1(t1: torch.Tensor, g1: torch.Tensor) -> None:
      t1.add_(g1)

    @multi_table_update_1.register_fake
    def _(t1: torch.Tensor, g1: torch.Tensor) -> None:
      return

    @torch.library.custom_op(
        'custom_tpu_test::multi_table_update_2', mutates_args={'t2'}
    )
    def multi_table_update_2(t2: torch.Tensor, g2: torch.Tensor) -> None:
      t2.mul_(g2)

    @multi_table_update_2.register_fake
    def _(t2: torch.Tensor, g2: torch.Tensor) -> None:
      return

    def model_fn(t1, t2, g1, g2):
      torch.ops.custom_tpu_test.multi_table_update_1(t1, g1)
      torch.ops.custom_tpu_test.multi_table_update_2(t2, g2)
      return t1, t2

    t1 = torch.randn(4, 8, device=self.device)
    t2 = torch.randn(4, 8, device=self.device)
    g1 = torch.randn(4, 8, device=self.device)
    g2 = torch.randn(4, 8, device=self.device)

    gm = make_fx(model_fn)(t1, t2, g1, g2)
    comp = StaticCompiler(debug=True)
    compiled_executable = comp(gm, [t1, t2, g1, g2], donated_inputs=[0, 1])

    self.assertIsNotNone(compiled_executable)
    self.assertIn('jax.buffer_donor = true', compiled_executable.mlir_text)
    self.assertNotIn('aten.clone', compiled_executable.graph_module_debug_str)

    t1_cpu = t1.cpu().clone()
    t2_cpu = t2.cpu().clone()
    g1_cpu = g1.cpu().clone()
    g2_cpu = g2.cpu().clone()
    expected_t1 = t1_cpu + g1_cpu
    expected_t2 = t2_cpu * g2_cpu

    res = compiled_executable(t1, t2, g1, g2)
    self.assertLen(res, 2)
    utils.assert_close(res[0].cpu(), expected_t1)
    utils.assert_close(res[1].cpu(), expected_t2)

    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=verify buffer donation
        RuntimeError,
        r'to_copy\(\): cannot start a device to host copy from a donated or'
        r' deleted buffer',
    ):
      t1.cpu()

    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=verify buffer donation
        RuntimeError,
        r'to_copy\(\): cannot start a device to host copy from a donated or'
        r' deleted buffer',
    ):
      t2.cpu()

  def test_static_compiler_custom_op_with_multiple_mutated_args(self):
    """Verifies custom ops with multiple mutated arguments (e.g.

    table and state).
    """

    @torch.library.custom_op(
        'custom_tpu_test::dual_state_update', mutates_args={'table', 'state'}
    )
    def dual_state_update(
        table: torch.Tensor, state: torch.Tensor, grad: torch.Tensor
    ) -> None:
      table.add_(grad)
      state.add_(grad * 2.0)

    @dual_state_update.register_fake
    def _(table: torch.Tensor, state: torch.Tensor, grad: torch.Tensor) -> None:
      return

    def model_fn(table, state, grad):
      torch.ops.custom_tpu_test.dual_state_update(table, state, grad)
      return table, state

    table = torch.randn(4, 8, device=self.device)
    state = torch.randn(4, 8, device=self.device)
    grad = torch.randn(4, 8, device=self.device)

    gm = make_fx(model_fn)(table, state, grad)
    comp = StaticCompiler(debug=True)
    compiled_executable = comp(gm, [table, state, grad], donated_inputs=[0, 1])

    self.assertIsNotNone(compiled_executable)
    self.assertIn('jax.buffer_donor = true', compiled_executable.mlir_text)
    self.assertNotIn('aten.clone', compiled_executable.graph_module_debug_str)

    table_cpu = table.cpu().clone()
    state_cpu = state.cpu().clone()
    grad_cpu = grad.cpu().clone()
    expected_table = table_cpu + grad_cpu
    expected_state = state_cpu + grad_cpu * 2.0

    res = compiled_executable(table, state, grad)
    self.assertLen(res, 2)
    utils.assert_close(res[0].cpu(), expected_table)
    utils.assert_close(res[1].cpu(), expected_state)

  def test_static_compiler_intermediate_mutation_not_donated(self):
    """Verifies mutating an intermediate tensor created within the graph

    executes cleanly and does not donate input arguments.
    """

    @torch.library.custom_op(
        'custom_tpu_test::intermediate_update', mutates_args={'target'}
    )
    def intermediate_update(target: torch.Tensor, inc: torch.Tensor) -> None:
      target.add_(inc)

    @intermediate_update.register_fake
    def _(target: torch.Tensor, inc: torch.Tensor) -> None:
      return

    def model_fn(x, y):
      inter = x + y
      torch.ops.custom_tpu_test.intermediate_update(inter, x)
      return inter

    x = torch.randn(4, 8, device=self.device)
    y = torch.randn(4, 8, device=self.device)

    gm = make_fx(model_fn)(x, y)
    comp = StaticCompiler(debug=True)
    compiled_executable = comp(gm, [x, y], donated_inputs=[])

    self.assertIsNotNone(compiled_executable)
    self.assertNotIn('jax.buffer_donor = true', compiled_executable.mlir_text)

    x_cpu = x.cpu().clone()
    y_cpu = y.cpu().clone()
    expected = (x_cpu + y_cpu) + x_cpu

    res = compiled_executable(x, y)
    utils.assert_close(res.cpu(), expected)

    # Inputs x and y were not donated
    utils.assert_close(x.cpu(), x_cpu)
    utils.assert_close(y.cpu(), y_cpu)

  def test_static_compiler_chained_mutations_on_same_tensor(self):
    """Verifies that sequential chained in-place mutations on the same tensor

    are all reinplaced cleanly without inserting intermediate clones.
    """

    @torch.library.custom_op(
        'custom_tpu_test::chain_update_add', mutates_args={'t'}
    )
    def chain_update_add(t: torch.Tensor, g: torch.Tensor) -> None:
      t.add_(g)

    @chain_update_add.register_fake
    def _(t: torch.Tensor, g: torch.Tensor) -> None:
      return

    @torch.library.custom_op(
        'custom_tpu_test::chain_update_mul', mutates_args={'t'}
    )
    def chain_update_mul(t: torch.Tensor, scale: torch.Tensor) -> None:
      t.mul_(scale)

    @chain_update_mul.register_fake
    def _(t: torch.Tensor, scale: torch.Tensor) -> None:
      return

    def model_fn(t, g, scale):
      torch.ops.custom_tpu_test.chain_update_add(t, g)
      torch.ops.custom_tpu_test.chain_update_mul(t, scale)
      return t

    t = torch.randn(4, 8, device=self.device)
    g = torch.randn(4, 8, device=self.device)
    scale = torch.randn(4, 8, device=self.device)

    gm = make_fx(model_fn)(t, g, scale)
    comp = StaticCompiler(debug=True)
    compiled_executable = comp(gm, [t, g, scale], donated_inputs=[0])

    self.assertIsNotNone(compiled_executable)
    self.assertIn('jax.buffer_donor = true', compiled_executable.mlir_text)
    self.assertNotIn('aten.clone', compiled_executable.graph_module_debug_str)

    t_cpu = t.cpu().clone()
    g_cpu = g.cpu().clone()
    scale_cpu = scale.cpu().clone()
    expected = (t_cpu + g_cpu) * scale_cpu

    res = compiled_executable(t, g, scale)
    utils.assert_close(res.cpu(), expected)

  def test_static_compiler_pure_functional_graph_no_donation(self):
    """Verifies that standard pure functional graphs compile and execute without

    buffer donors or defensive clones.
    """

    def model_fn(a, b, c):
      return (a * b) + c

    a = torch.randn(8, 8, device=self.device)
    b = torch.randn(8, 8, device=self.device)
    c = torch.randn(8, 8, device=self.device)

    gm = make_fx(model_fn)(a, b, c)
    comp = StaticCompiler(debug=True)
    compiled_executable = comp(gm, [a, b, c])

    self.assertIsNotNone(compiled_executable)
    self.assertNotIn('jax.buffer_donor = true', compiled_executable.mlir_text)
    self.assertNotIn('aten.clone', compiled_executable.graph_module_debug_str)

    expected = (a.cpu() * b.cpu()) + c.cpu()
    res = compiled_executable(a, b, c)
    utils.assert_close(res.cpu(), expected)

  def test_static_compiler_async_with_mutable_custom_op(self):
    """Verifies async StaticCompiler works with mutable custom ops and buffer donation."""

    @torch.library.custom_op(
        'custom_tpu_test::async_table_update', mutates_args={'table'}
    )
    def async_table_update(table: torch.Tensor, grad: torch.Tensor) -> None:
      table.add_(grad)

    @async_table_update.register_fake
    def _(table: torch.Tensor, grad: torch.Tensor) -> None:
      return

    def model_fn(table, grad):
      torch.ops.custom_tpu_test.async_table_update(table, grad)
      return table

    table = torch.randn(4, 8, device=self.device)
    grad = torch.randn(4, 8, device=self.device)

    gm = make_fx(model_fn)(table, grad)
    comp = StaticCompiler(async_compile=True, debug=True)
    async_artifact = comp(gm, [table, grad], donated_inputs=[0])

    self.assertIsInstance(async_artifact, compiler.AsyncCompiledArtifact)

    table_cpu = table.cpu().clone()
    grad_cpu = grad.cpu().clone()
    expected = table_cpu + grad_cpu

    res = async_artifact(table, grad)
    utils.assert_close(res.cpu(), expected)

    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=verify buffer donation
        RuntimeError,
        r'to_copy\(\): cannot start a device to host copy from a donated or'
        r' deleted buffer',
    ):
      table.cpu()

  def test_executable_layouts(self):
    with eager_mode_compile_fx_graph():
      x = torch.ones(2, 3, device='cpu').to(device=torch.device('tpu'))
      y = torch.ones(2, 3, device='cpu').to(device=torch.device('tpu'))
      z = x + y

    mlir = tpu_torch_compile.build_mlir([z], [x, y])
    executable = tpu_torch_compile.compile_mlir(mlir)

    param_layouts = executable.get_parameter_layouts()
    output_layouts = executable.get_output_layouts()

    self.assertIsInstance(param_layouts, list)
    self.assertLen(param_layouts, 2)
    self.assertIsInstance(output_layouts, list)
    self.assertLen(output_layouts, 1)

    for layout in param_layouts + output_layouts:
      if layout is not None:
        self.assertIsInstance(layout, tuple)
        self.assertLen(layout, 3)
        minor_to_major, tiles, element_size_in_bits = layout
        self.assertIsInstance(minor_to_major, list)
        self.assertIsInstance(tiles, list)
        self.assertIsInstance(element_size_in_bits, int)
        self.assertEqual(minor_to_major, [1, 0])

  def test_storage_aware_placeholders_transpose(self):
    x = torch.randn(16, 32)
    y = x.t()
    placeholders = compiler._create_storage_aware_placeholders([x, y])
    ph_x, ph_y = placeholders[0], placeholders[1]
    self.assertEqual(ph_x.shape, x.shape)
    self.assertEqual(ph_x.stride(), x.stride())
    self.assertEqual(ph_y.shape, y.shape)
    self.assertEqual(ph_y.stride(), y.stride())
    self.assertEqual(
        ph_x.untyped_storage().data_ptr(),
        ph_y.untyped_storage().data_ptr(),
    )

  def test_storage_aware_placeholders_slices(self):
    w = torch.randn(100, 32)
    s1 = w[0:40]
    s2 = w[40:100]
    placeholders = compiler._create_storage_aware_placeholders([s1, s2])
    ph_s1, ph_s2 = placeholders[0], placeholders[1]
    self.assertEqual(ph_s1.shape, s1.shape)
    self.assertEqual(ph_s2.shape, s2.shape)
    self.assertEqual(ph_s1.storage_offset(), s1.storage_offset())
    self.assertEqual(ph_s2.storage_offset(), s2.storage_offset())
    self.assertEqual(
        ph_s1.untyped_storage().data_ptr(),
        ph_s2.untyped_storage().data_ptr(),
    )

  def test_storage_aware_placeholders_mixed_dtypes_fallback(self):
    x = torch.randn(16, 32, dtype=torch.float32)
    y = x.view(torch.bfloat16)
    placeholders = compiler._create_storage_aware_placeholders([x, y])
    ph_x, ph_y = placeholders[0], placeholders[1]
    self.assertEqual(ph_x.shape, x.shape)
    self.assertEqual(ph_x.dtype, torch.float32)
    self.assertEqual(ph_y.shape, y.shape)
    self.assertEqual(ph_y.dtype, torch.bfloat16)

  def test_storage_aware_placeholders_dynamic_bounds_fallback(self):
    x = torch.randn(16, 32)
    y = x.t()
    bounds = [([0], [16]), None]
    with absltest.mock.patch.object(
        tpu_torch_compile,
        'dynamic_placeholder',
        wraps=tpu_torch_compile.dynamic_placeholder,
    ) as mock_dynamic_ph:
      placeholders = compiler._create_storage_aware_placeholders(
          [x, y], bounds=bounds
      )
      mock_dynamic_ph.assert_called_once()
    ph_x, ph_y = placeholders[0], placeholders[1]
    self.assertEqual(ph_x.shape, x.shape)
    self.assertEqual(ph_y.shape, y.shape)

  def test_storage_aware_placeholders_disabled_fallback(self):
    x = torch.randn(16, 32)
    y = x.t()
    placeholders = compiler._create_storage_aware_placeholders(
        [x, y], enabled=False
    )
    ph_x, ph_y = placeholders[0], placeholders[1]
    self.assertEqual(ph_x.shape, x.shape)
    self.assertEqual(ph_y.shape, y.shape)
    self.assertNotEqual(
        ph_x.untyped_storage().data_ptr(),
        ph_y.untyped_storage().data_ptr(),
    )

  def test_traverse_and_compile_shared_storage_deduplication(self):
    # The knob is read through the memoizing env getter, which cannot observe a
    # mutation of os.environ made after the first read.
    with absltest.mock.patch.object(
        compiler.env, 'get_bool_env_once', return_value=True
    ):

      @torch.compile
      def fn(a, b):
        return a + b.t()

      x = torch.randn(16, 32, device='tpu')
      y = x.t()
      out = fn(x, y)
      utils.assert_close(out.cpu(), (x + y.t()).cpu())

  def test_async_traverse_and_compile_basic(self):
    x = torch.randn(4, 8, device=self.device)
    y = torch.randn(4, 8, device=self.device)
    torch.accelerator.synchronize(self.device)
    with eager_mode_compile_fx_graph():
      z = x + y * 2.0

    async_result = tpu_torch_compile.async_traverse_and_compile(
        [z], [x, y], fast_compile=False
    )
    self.assertIsNotNone(async_result)
    executable = async_result.get()
    self.assertIsNotNone(executable)
    self.assertTrue(async_result.is_ready())

    results = tpu_torch_compile.execute(executable, [x, y])
    self.assertLen(results, 1)
    expected = x.cpu() + y.cpu() * 2.0
    utils.assert_close(results[0].cpu(), expected)

  def test_async_traverse_and_compile_view_output(self):
    x = torch.randn(4, 8, device=self.device)
    y = torch.randn(4, 8, device=self.device)
    torch.accelerator.synchronize(self.device)
    x_ph = tpu_torch_compile.placeholder_like(x)
    y_ph = tpu_torch_compile.placeholder_like(y)
    with eager_mode_compile_fx_graph():
      # `z` is a view; its `kAsStrided` `DeferredOp` is created lazily inside
      # `GetBuffer(z)` during `async_traverse_and_compile`.
      z = (x_ph + y_ph * 2.0).t()

    async_result = tpu_torch_compile.async_traverse_and_compile(
        [z], [x_ph, y_ph], fast_compile=False
    )
    # Trigger eager materialization on the stream while `z` is still live to
    # verify `GetBuffer(z)` did not enqueue `z` (which depends on placeholders)
    # onto the global eager `EventsQueue`.
    eager_check = (x + y).cpu()
    utils.assert_close(eager_check, x.cpu() + y.cpu())

    executable = async_result.get()
    results = tpu_torch_compile.execute(executable, [x, y])
    self.assertLen(results, 1)
    utils.assert_close(results[0].cpu(), (x.cpu() + y.cpu() * 2.0).t())

    # Also test calling `async_traverse_and_compile` on a view output when the
    # outer eager mode is `DEFER_NEVER` and when multiple view outputs are
    # passed in `result_tensors` (which would trigger repeated-op detection on
    # `kAsStrided` inside `GetBuffer` if not guarded by
    # `kInternalCompileFxGraph`).
    with execution_mode.set_eager_mode(execution_mode.EagerMode.DEFER_NEVER):
      with eager_mode_compile_fx_graph():
        z_defer_never = (x_ph + y_ph * 3.0).t()
      async_result_dn = tpu_torch_compile.async_traverse_and_compile(
          [z_defer_never], [x_ph, y_ph], fast_compile=False
      )
      exec_dn = async_result_dn.get()
      res_dn = tpu_torch_compile.execute(exec_dn, [x, y])
      utils.assert_close(res_dn[0].cpu(), (x.cpu() + y.cpu() * 3.0).t())

    with eager_mode_compile_fx_graph():
      base = x + y * 2.0
      view_outputs = [base.t() for _ in range(20)]
    async_result_multi = tpu_torch_compile.async_traverse_and_compile(
        view_outputs, [x, y], fast_compile=False
    )
    exec_multi = async_result_multi.get()
    res_multi = tpu_torch_compile.execute(exec_multi, [x, y])
    self.assertLen(res_multi, 20)

  def test_async_traverse_and_compile_with_build_mlir_module(self):
    x = torch.randn(2, 4, device=self.device)
    torch.accelerator.synchronize(self.device)
    with eager_mode_compile_fx_graph():
      z = torch.relu(x)

    async_result = tpu_torch_compile.async_traverse_and_compile(
        [z], [x], build_mlir_module=True
    )
    self.assertIsNotNone(async_result.module)
    executable = async_result.get()
    self.assertIsNotNone(executable)

    results = tpu_torch_compile.execute(executable, [x])
    self.assertLen(results, 1)
    utils.assert_close(results[0].cpu(), torch.relu(x.cpu()))

  def test_async_traverse_and_compile_deduplicated_args(self):
    x = torch.randn(4, 4, device=self.device)
    torch.accelerator.synchronize(self.device)
    with eager_mode_compile_fx_graph():
      z = x + x

    # Pass the duplicate tensor x twice in argument_tensors
    async_result = tpu_torch_compile.async_traverse_and_compile([z], [x, x])
    executable = async_result.get()
    self.assertIsNotNone(executable)

    results = tpu_torch_compile.execute(executable, [x, x])
    self.assertLen(results, 1)
    utils.assert_close(results[0].cpu(), x.cpu() + x.cpu())

  def test_async_traverse_and_compile_multiple_get_calls(self):
    x = torch.randn(3, 3, device=self.device)
    torch.accelerator.synchronize(self.device)
    with eager_mode_compile_fx_graph():
      z = x * 3.0

    async_result = tpu_torch_compile.async_traverse_and_compile([z], [x])
    exec1 = async_result.get()
    exec2 = async_result.get()
    self.assertIsNotNone(exec1)
    self.assertIsNotNone(exec2)

    res1 = tpu_torch_compile.execute(exec1, [x])
    res2 = tpu_torch_compile.execute(exec2, [x])
    utils.assert_close(res1[0].cpu(), x.cpu() * 3.0)
    utils.assert_close(res2[0].cpu(), x.cpu() * 3.0)

  def _run_workers(self, workers):
    """Runs `workers` concurrently and fails the test if any of them raised.

    Args:
      workers: A sequence of zero-argument callables to run, one per thread.

    Exceptions cannot cross a thread boundary, so each worker records its
    failure and the main thread re-raises them as a single assertion.
    """
    failures = []
    failures_lock = threading.Lock()

    def guarded(worker_id, worker):
      try:
        worker()
      except Exception as e:  # pylint: disable=broad-except
        with failures_lock:
          failures.append(f'worker {worker_id}: {e!r}')

    threads = [
        threading.Thread(target=guarded, args=(i, worker))
        for i, worker in enumerate(workers)
    ]
    for thread in threads:
      thread.start()
    for thread in threads:
      thread.join(timeout=_CONCURRENCY_TEST_TIMEOUT_SECS)
    self.assertEmpty(
        [thread for thread in threads if thread.is_alive()],
        'worker threads did not finish before the timeout',
    )
    self.assertEmpty(failures)

  def test_async_traverse_and_compile_concurrent_distinct_graphs(self):
    """Concurrently compiles distinct graphs with no external serialization.

    `async_traverse_and_compile` is thread-compatible: concurrent calls are
    safe as long as each call's graph is disjoint from the others. Each worker
    therefore owns its input tensors and traces its own graph, and no lock is
    taken. Distinct shapes per (worker, iteration) produce distinct cache keys,
    so the workers race to populate the compilation cache rather than trivially
    sharing one entry.

    Inputs are allocated up front on the main thread so the workers do not also
    contend on the process-global default RNG generator, which would confound a
    failure here with an unrelated source of races.
    """
    inputs = {
        (worker_id, i): (
            torch.randn(2 + worker_id, 3 + i, device=self.device),
            torch.randn(2 + worker_id, 3 + i, device=self.device),
        )
        for worker_id in range(_NUM_CONCURRENT_WORKERS)
        for i in range(_CONCURRENT_ITERATIONS_PER_WORKER)
    }
    torch.accelerator.synchronize(self.device)
    start_barrier = threading.Barrier(_NUM_CONCURRENT_WORKERS)

    def worker(worker_id):
      # Maximize overlap by having every thread start tracing at once.
      start_barrier.wait(timeout=_CONCURRENCY_TEST_TIMEOUT_SECS)
      for i in range(_CONCURRENT_ITERATIONS_PER_WORKER):
        x, y = inputs[(worker_id, i)]
        with eager_mode_compile_fx_graph():
          z = x * 2.0 + y
        async_result = tpu_torch_compile.async_traverse_and_compile([z], [x, y])

        executable = async_result.get()
        self.assertIsNotNone(executable)
        # `get()` returned, so compilation is necessarily complete.
        self.assertTrue(async_result.is_ready())
        results = tpu_torch_compile.execute(executable, [x, y])
        self.assertLen(results, 1)
        utils.assert_close(results[0].cpu(), x.cpu() * 2.0 + y.cpu())

    self._run_workers([
        functools.partial(worker, worker_id)
        for worker_id in range(_NUM_CONCURRENT_WORKERS)
    ])

  def test_async_traverse_and_compile_concurrent_shared_cache_entry(self):
    """Pressure tests threads racing to compile the *same* graph, unlocked.

    Every worker traces an identical graph over its own equally shaped tensors,
    so the graphs stay disjoint while the cache keys collide. Exactly one
    thread should win the race and populate the entry; the rest must await the
    same shared future and still observe a valid executable.
    """
    inputs = {
        (worker_id, i): torch.randn(8, 8, device=self.device)
        for worker_id in range(_NUM_CONCURRENT_WORKERS)
        for i in range(_CONCURRENT_ITERATIONS_PER_WORKER)
    }
    torch.accelerator.synchronize(self.device)
    start_barrier = threading.Barrier(_NUM_CONCURRENT_WORKERS)

    def worker(worker_id):
      start_barrier.wait(timeout=_CONCURRENCY_TEST_TIMEOUT_SECS)
      for i in range(_CONCURRENT_ITERATIONS_PER_WORKER):
        x = inputs[(worker_id, i)]
        with eager_mode_compile_fx_graph():
          z = torch.relu(x) * 4.0
        async_result = tpu_torch_compile.async_traverse_and_compile([z], [x])

        executable = async_result.get()
        self.assertIsNotNone(executable)
        results = tpu_torch_compile.execute(executable, [x])
        self.assertLen(results, 1)
        utils.assert_close(results[0].cpu(), torch.relu(x.cpu()) * 4.0)

    self._run_workers([
        functools.partial(worker, worker_id)
        for worker_id in range(_NUM_CONCURRENT_WORKERS)
    ])

  def test_async_traverse_and_compile_concurrent_get_on_shared_result(self):
    """Many threads await a single `AsyncCompileResult` with aliased arguments.

    `AsyncCompileResult` synchronizes `Get()` via `absl::call_once`, so
    `LoadedExecutableWithMetadata::WithArgumentIndices` is applied at most once
    even when `argument_indices` is non-empty (`[x, x]`), and every concurrent
    or repeated `get()` call returns the exact same executable instance.
    """
    x = torch.randn(16, 16, device=self.device)
    torch.accelerator.synchronize(self.device)
    with eager_mode_compile_fx_graph():
      z = x * 3.0 - 1.0
    # Pass `[x, x]` so `argument_indices` is non-empty and `WithArgumentIndices`
    # is exercised inside `AsyncCompileResult::Get`'s `absl::call_once`.
    async_result = tpu_torch_compile.async_traverse_and_compile([z], [x, x])
    # Exact fp32 arithmetic only: a transcendental such as `tanh` differs
    # between TPU and CPU by more than the default tolerance, which would make
    # this test fail for numerical reasons unrelated to the concurrency it pins.
    expected = x.cpu() * 3.0 - 1.0

    start_barrier = threading.Barrier(_NUM_CONCURRENT_WORKERS)
    executables: list[tpu_torch_compile.LoadedExecutableWithMetadata] = []
    executables_lock = threading.Lock()

    def worker():
      start_barrier.wait(timeout=_CONCURRENCY_TEST_TIMEOUT_SECS)
      for _ in range(_CONCURRENT_ITERATIONS_PER_WORKER):
        # `is_ready()` must be safe to poll concurrently with `get()`.
        self.assertIsInstance(async_result.is_ready(), bool)
        executable = async_result.get()
        self.assertIsNotNone(executable)
        with executables_lock:
          executables.append(executable)
        results = tpu_torch_compile.execute(executable, [x, x])
        self.assertLen(results, 1)
        utils.assert_close(results[0].cpu(), expected)

    self._run_workers([worker] * _NUM_CONCURRENT_WORKERS)
    self.assertTrue(async_result.is_ready())
    self.assertNotEmpty(executables)
    for exe in executables[1:]:
      self.assertIs(exe, executables[0])

  def test_async_traverse_and_compile_concurrent_with_eager_execution(self):
    """Interleaves unguarded eager execution with in-flight async compilations.

    The eager worker issues and synchronizes real device work on tensors that
    are disjoint from every compile worker's graph, with no lock held by
    anyone. This checks that tracing plus `async_traverse_and_compile` on one
    thread does not disturb, and is not disturbed by, ordinary eager dispatch
    and materialization on another.
    """
    inputs = {
        (worker_id, i): torch.randn(4 + worker_id, 5 + i, device=self.device)
        for worker_id in range(_NUM_CONCURRENT_WORKERS)
        for i in range(_CONCURRENT_ITERATIONS_PER_WORKER)
    }
    torch.accelerator.synchronize(self.device)
    stop_eager = threading.Event()
    eager_iterations = []
    eager_iterations_lock = threading.Lock()
    # The eager worker must keep running until *every* compile worker is done,
    # so track the outstanding workers rather than stopping on the first exit.
    compile_workers_remaining = _NUM_CONCURRENT_WORKERS
    compile_workers_remaining_lock = threading.Lock()

    def compute(t):
      # Exact fp32 arithmetic only, so the result matches CPU bit for bit: a
      # transcendental such as `sin` is approximated differently on each TPU
      # generation and can differ from CPU by more than the default tolerance,
      # which would make this test fail for numerical reasons unrelated to the
      # concurrency it pins.
      return t * 2.0 + 1.0

    def compile_worker(worker_id):
      nonlocal compile_workers_remaining
      try:
        for i in range(_CONCURRENT_ITERATIONS_PER_WORKER):
          x = inputs[(worker_id, i)]
          with eager_mode_compile_fx_graph():
            z = compute(x)
          async_result = tpu_torch_compile.async_traverse_and_compile([z], [x])

          executable = async_result.get()
          self.assertIsNotNone(executable)
          results = tpu_torch_compile.execute(executable, [x])
          self.assertLen(results, 1)
          utils.assert_close(results[0].cpu(), compute(x.cpu()))
      finally:
        # Release the eager worker once the last compile worker exits, even on
        # failure, so the test cannot hang waiting on it.
        with compile_workers_remaining_lock:
          compile_workers_remaining -= 1
          if compile_workers_remaining == 0:
            stop_eager.set()

    def eager_worker():
      iterations = 0
      while (
          not stop_eager.is_set()
          and iterations < _MAX_EAGER_INTERLEAVE_ITERATIONS
      ):
        a = torch.ones(8, 8, device=self.device) * 2.0
        b = torch.matmul(a, a) + 1.0
        observed = b.cpu()
        # An 8x8 matmul of all-2.0 gives 8 * 2 * 2 = 32, plus the bias of 1.0.
        utils.assert_close(observed, torch.full((8, 8), 33.0))
        iterations += 1
      with eager_iterations_lock:
        eager_iterations.append(iterations)

    compile_workers = [
        functools.partial(compile_worker, worker_id)
        for worker_id in range(_NUM_CONCURRENT_WORKERS)
    ]
    self._run_workers(compile_workers + [eager_worker])
    # Guard against the eager worker exiting before it interleaved any work.
    self.assertNotEmpty(eager_iterations)
    self.assertGreater(eager_iterations[0], 0)

  def test_traverse_and_compile_duplicate_inputs_deduplicated(self):
    x = torch.ones(2, 3, device='cpu').to(device=torch.device('tpu'))
    with eager_mode_compile_fx_graph():
      z = x + x
    compile_result = tpu_torch_compile.traverse_and_compile([z], [x, x])
    self.assertIsNotNone(compile_result.executable)
    results = tpu_torch_compile.execute(compile_result.executable, [x, x])
    self.assertLen(results, 1)
    utils.assert_close(results[0].cpu(), (x + x).cpu())

  def test_traverse_and_compile_mlir_module_includes_layout_mode(self):
    with eager_mode_compile_fx_graph():
      x = torch.ones(2, 3, device='cpu').to(device=torch.device('tpu'))
      z = x + x

    compile_result = tpu_torch_compile.traverse_and_compile(
        [z], [x], argument_layouts=[[0, 1]], build_mlir_module=True
    )
    self.assertIsNotNone(compile_result.module)
    mlir_text = tpu_torch_compile.serialize_mlir_text(compile_result.module)
    self.assertIn('mhlo.layout_mode = "{0,1}"', mlir_text)

    recompiled = tpu_torch_compile.compile_mlir(compile_result.module)
    recompiled_layouts = recompiled.get_parameter_layouts()
    self.assertEqual(
        recompiled_layouts,
        compile_result.executable.get_parameter_layouts(),
    )
    self.assertLen(recompiled_layouts, 1)
    self.assertIsNotNone(recompiled_layouts[0])
    self.assertEqual(recompiled_layouts[0][0], [0, 1])

    dedup_result = tpu_torch_compile.traverse_and_compile(
        [z], [x, x], argument_layouts=[[0, 1], [0, 1]], build_mlir_module=True
    )
    self.assertIsNotNone(dedup_result.module)
    dedup_mlir_text = tpu_torch_compile.serialize_mlir_text(dedup_result.module)
    self.assertIn('mhlo.layout_mode = "{0,1}"', dedup_mlir_text)

  @parameterized.named_parameters(
      ('execute', lambda: tpu_torch_compile.execute(None, [])),
      (
          'make_compiled_runner',
          lambda: tpu_torch_compile.make_compiled_runner(None),
      ),
      ('compile_mlir', lambda: tpu_torch_compile.compile_mlir(None)),
      (
          'serialize_mlir_text',
          lambda: tpu_torch_compile.serialize_mlir_text(None),
      ),
      (
          'serialize_mlir_bytecode',
          lambda: tpu_torch_compile.serialize_mlir_bytecode(None),
      ),
      (
          'serialize_mlir_portable_artifact',
          lambda: tpu_torch_compile.serialize_mlir_portable_artifact(None),
      ),
      (
          'serialize_executable',
          lambda: tpu_torch_compile.serialize_executable(None),
      ),
  )
  def test_non_nullable_bindings_reject_none(self, call_fn):
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=pybind11 TypeError from .none(false)
        TypeError, 'incompatible function arguments'
    ):
      call_fn()


def _make_static(
    dbg: bool | TpuCompileDebug | None,
) -> StaticCompiler:
  return StaticCompiler(async_compile=True, debug=dbg)


def _make_dynamic(
    dbg: bool | TpuCompileDebug | None,
) -> dynamic_compiler.DynamicCompiler:
  return dynamic_compiler.DynamicCompiler(debug=dbg, num_buckets=2)


class _DummyExecutable:
  """Minimal `__reduce__` wrapper modeling a cyclic executable reference."""

  def __init__(self, recompile_fn: Callable[[], Any]):
    self.recompile_fn = recompile_fn

  def __reduce__(self):
    return (_DummyExecutable, (self.recompile_fn,))


class CompilerPickleTest(seed_test_utils.RepeatableTest):

  @parameterized.named_parameters(
      ('static', _make_static),
      ('dynamic', _make_dynamic),
  )
  def test_pickle_drops_compile_debug_without_mutating_live_instances(
      self,
      make_base_compiler: Callable[
          [bool | TpuCompileDebug | None], compiler.Compiler
      ],
  ):
    dbg = TpuCompileDebug()
    base = make_base_compiler(dbg)
    split_comp = split_compiler.SplitCompiler(base)
    exe = _DummyExecutable(functools.partial(split_comp._compile_graph))
    dbg.compiled_executables.append(exe)

    restored_exe = pickle.loads(pickle.dumps(exe))
    restored_split = restored_exe.recompile_fn.func.__self__
    self.assertIsNone(restored_split._debug)
    self.assertIsNone(restored_split.base_compiler._debug)
    self.assertIs(split_comp._debug, dbg)
    self.assertIs(base._debug, dbg)
    if isinstance(base, dynamic_compiler.DynamicCompiler):
      self.assertIsInstance(
          restored_split.base_compiler, dynamic_compiler.DynamicCompiler
      )
      self.assertIsNone(restored_split.base_compiler.static_compiler._debug)
      self.assertIs(base.static_compiler._debug, dbg)

    restored_base = pickle.loads(pickle.dumps(base))
    self.assertIsNone(restored_base._debug)
    self.assertIs(base._debug, dbg)
    if isinstance(base, dynamic_compiler.DynamicCompiler):
      self.assertIsInstance(restored_base, dynamic_compiler.DynamicCompiler)
      self.assertIsNone(restored_base.static_compiler._debug)
      self.assertIs(base.static_compiler._debug, dbg)

  @parameterized.named_parameters(
      ('static_none', _make_static, None),
      ('static_false', _make_static, False),
      ('static_true', _make_static, True),
      ('dynamic_none', _make_dynamic, None),
      ('dynamic_false', _make_dynamic, False),
      ('dynamic_true', _make_dynamic, True),
  )
  def test_pickle_preserves_non_container_debug_values(
      self,
      make_base_compiler: Callable[
          [bool | TpuCompileDebug | None], compiler.Compiler
      ],
      debug_val: bool | None,
  ):
    split_comp = split_compiler.SplitCompiler(make_base_compiler(debug_val))
    restored = pickle.loads(pickle.dumps(split_comp))
    self.assertIs(restored._debug, debug_val)
    self.assertIs(restored.base_compiler._debug, debug_val)
    if isinstance(restored.base_compiler, dynamic_compiler.DynamicCompiler):
      self.assertIs(restored.base_compiler.static_compiler._debug, debug_val)


if __name__ == '__main__':
  absltest.main()
