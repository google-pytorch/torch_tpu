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

"""Checks that graph capture and replay on TPU behave like on CUDA.

The tests run on TPU with torch.accelerator.Graph and TorchTPU, and on CUDA
with torch.cuda.CUDAGraph and PyTorch alone, since loading TorchTPU makes TPU
the accelerator. TorchTPU and CUDA error messages differ, so tests check
messages only for errors raised by PyTorch.

graph_test.py and tpu_errors_test.py cover TPU-specific features and intentional
divergences from CUDA:
* Rejecting operations on uncaptured streams during capture, copying TPU
  tensors to pinned CPU tensors without blocking, reading or setting generator
  states during capture, untyped storage allocation, pre-existing storage
  growth, and copy-on-write storages during capture.
* Validating causal vector-clock synchronization at `capture_end()` (rejecting
  unsynchronized cross-stream tensor, storage, and compiled generator-state
  accesses rather than allowing runtime races; concurrent eager RNG draws on
  forked branches remain isolated just like CUDA).
* Skipping `_assert_async` during capture and `repeat_interleave`
  `output_size` / non-negative `repeats` checks on replay.
* Rejecting `uint8` `bincount` without invalidating capture (CUDA invalidates
  via `.item()`).
* Retaining pre-capture input storages after the Python tensor is freed.
* Dumping StableHLO MLIR rather than Graphviz DOT from `debug_dump()`, and
  warning rather than raising when the captured graph was discarded.
* FX sub-traces, bounded dynamism, eager execution modes, layout contexts, and
  precision contexts.
"""

import contextlib
import gc
import re

from absl import flags
from absl.testing import absltest
from absl.testing import parameterized
import torch

_BACKEND = flags.DEFINE_enum(
    "backend", "tpu", ["tpu", "gpu"], "The backend to test."
)


def _torch_major_minor() -> tuple[int, int]:
  match = re.match(r"(\d+)\.(\d+)", torch.__version__)
  if match is None:
    raise ValueError(f"unexpected torch.__version__: {torch.__version__!r}")
  return int(match.group(1)), int(match.group(2))


@absltest.skipIf(
    not hasattr(torch.accelerator, "Graph"),
    "torch.accelerator.Graph requires PyTorch >= 2.12.",
)
class GraphCudaRefTest(
    parameterized.TestCase  # ABSLTEST_OK=no TorchTPU on GPU
):
  """Tests graph capture and replay on the current device."""

  def setUp(self):
    super().setUp()
    device_type = "cuda" if _BACKEND.value == "gpu" else "tpu"
    accelerator = torch.accelerator.current_accelerator()
    self.assertIsNotNone(accelerator)
    self.assertEqual(accelerator.type, device_type)
    self.device = torch.device(
        device_type, torch.accelerator.current_device_index()
    )
    self.device_module = torch.get_device_module(device_type)
    torch.manual_seed(1234)
    # Graphs must be captured on a non-default stream.
    self.stream = torch.Stream(device=self.device)

  def tearDown(self):
    torch.accelerator.synchronize()
    super().tearDown()

  def _new_graph(self, keep_graph=False):
    # CUDA does not implement torch.accelerator.Graph.
    if self.device.type == "cuda":
      return torch.cuda.CUDAGraph(keep_graph=keep_graph)
    return torch.accelerator.Graph(keep_graph=keep_graph)

  @contextlib.contextmanager
  def _capture(self, graph, pool=None):
    """Captures the body of the with statement on the side stream."""
    with self.stream:
      if self.device.type == "cuda":
        graph.capture_begin(pool=pool)
      else:
        if pool is not None:
          graph.graph_pool = pool
        graph.capture_begin()
      try:
        yield
      except BaseException:
        try:
          graph.capture_end()
        except RuntimeError:
          # Both CUDA and TPU reject capture_end() on an invalidated capture;
          # ignore so the original exception propagates.
          pass
        raise
      else:
        graph.capture_end()

  def _warm_up(self, fn):
    """Calls fn on the side stream, as CUDA requires before capture.

    CUDA initializes some state on first use, such as cuBLAS handles, which
    capture does not allow.

    Args:
      fn: The function to call.
    """
    current_stream = torch.accelerator.current_stream()
    self.stream.wait_stream(current_stream)
    with self.stream:
      fn()
    current_stream.wait_stream(self.stream)

  def _assert_values(self, tensor, expected):
    self.assertEqual(tensor.cpu().tolist(), expected)

  def test_capture_on_default_stream_raises(self):
    x = torch.tensor([1.0, 2.0], device=self.device)
    graph = self._new_graph()
    with self.assertRaises(RuntimeError):  # ASSERT_RAISES_OK=CUDA parity
      graph.capture_begin()

    # The graph can still capture on another stream, and replay on the default
    # stream.
    with self._capture(graph):
      y = x + 1.0
    graph.replay()
    self._assert_values(y, [2.0, 3.0])

  def test_replay_requires_capture_and_capture_requires_reset(self):
    x = torch.tensor([1.0, 2.0], device=self.device)
    graph = self._new_graph()
    with self.assertRaises(RuntimeError):  # ASSERT_RAISES_OK=CUDA parity
      graph.replay()

    with self._capture(graph):
      _ = x + 1.0
    with self.stream:
      with self.assertRaises(RuntimeError):  # ASSERT_RAISES_OK=CUDA parity
        graph.capture_begin()

    graph.reset()
    with self._capture(graph):
      y = x + 2.0
    graph.replay()
    self._assert_values(y, [3.0, 4.0])

  def test_other_methods_raise_without_captured_graph(self):
    x = torch.tensor([1.0, 2.0], device=self.device)
    graph = self._new_graph()
    with self.assertRaises(RuntimeError):  # ASSERT_RAISES_OK=CUDA parity
      graph.instantiate()
    with self.assertRaises(RuntimeError):  # ASSERT_RAISES_OK=CUDA parity
      graph.pool()

    with self._capture(graph):
      _ = x + 1.0
    # Only graphs that keep the captured graph can be instantiated again.
    with self.assertRaises(RuntimeError):  # ASSERT_RAISES_OK=CUDA parity
      graph.instantiate()
    graph.reset()
    with self.assertRaises(RuntimeError):  # ASSERT_RAISES_OK=CUDA parity
      graph.replay()
    with self.assertRaises(RuntimeError):  # ASSERT_RAISES_OK=CUDA parity
      graph.pool()

    # The graph can still capture and replay.
    with self._capture(graph):
      y = x + 2.0
    graph.replay()
    self._assert_values(y, [3.0, 4.0])

  def test_capture_continues_after_capture_end_on_another_stream(self):
    x = torch.tensor([1.0, 2.0], device=self.device)
    other_stream = torch.Stream(device=self.device)
    graph = self._new_graph()
    with self._capture(graph):
      y = x + 1.0
      with other_stream:
        with self.assertRaises(RuntimeError):  # ASSERT_RAISES_OK=CUDA parity
          graph.capture_end()
      z = y * 2.0
    graph.replay()
    self._assert_values(z, [4.0, 6.0])

  def test_capture_stream_reports_capture(self):
    x = torch.tensor([1.0, 2.0], device=self.device)
    default_stream = torch.accelerator.current_stream()
    other_stream = torch.Stream(device=self.device)
    graph = self._new_graph()
    self.assertFalse(self.stream.is_capturing())
    with self._capture(graph):
      self.assertTrue(self.stream.is_capturing())
      self.assertTrue(torch.accelerator.current_stream().is_capturing())
      self.assertFalse(default_stream.is_capturing())
      self.assertFalse(other_stream.is_capturing())
      with other_stream:
        self.assertFalse(torch.accelerator.current_stream().is_capturing())
      y = x + 1.0
    self.assertFalse(self.stream.is_capturing())
    graph.replay()
    self._assert_values(y, [2.0, 3.0])

    # An invalidated capture still reports is_capturing() == True until
    # capture_end().
    invalidated_graph = self._new_graph()
    with self.stream:
      invalidated_graph.capture_begin()
      capture_end_called = False
      try:
        with self.assertRaises(RuntimeError):  # ASSERT_RAISES_OK=CUDA parity
          torch.accelerator.synchronize()
        self.assertTrue(self.stream.is_capturing())
        capture_end_called = True
        with self.assertRaises(RuntimeError):  # ASSERT_RAISES_OK=CUDA parity
          invalidated_graph.capture_end()
        self.assertFalse(self.stream.is_capturing())
      finally:
        if not capture_end_called:
          try:
            invalidated_graph.capture_end()
          except RuntimeError:
            # Capture may already have been invalidated before cleanup.
            pass
        invalidated_graph.reset()

  def test_kept_graphs_instantiate_on_first_replay_or_when_asked(self):
    x = torch.tensor([1.0, 2.0], device=self.device)
    kept = self._new_graph(keep_graph=True)
    debug = self._new_graph()
    # Debug mode keeps the captured graph, like keep_graph=True.
    debug.enable_debug_mode()
    with self._capture(kept):
      y = x + 1.0
    with self._capture(debug):
      z = x * 2.0

    kept.replay()
    debug.instantiate()
    debug.replay()
    self._assert_values(y, [2.0, 3.0])
    self._assert_values(z, [2.0, 4.0])

    # Graphs that keep the captured graph can be instantiated repeatedly.
    x.fill_(5.0)
    for graph in (kept, debug):
      graph.instantiate()
      graph.instantiate()
      graph.replay()
    self._assert_values(y, [6.0, 6.0])
    self._assert_values(z, [10.0, 10.0])

  def test_replays_rerun_captured_operations_on_current_values(self):
    x = torch.tensor([1.0, 2.0], device=self.device)
    z = torch.tensor([10.0, 20.0], device=self.device)
    acc = torch.zeros(2, device=self.device)
    graph = self._new_graph()
    with self._capture(graph):
      ones = torch.full((2,), 1.0, device=self.device)
      y = x + ones
      acc.add_(y)
      x.copy_(z)

    # Capture runs nothing.
    self._assert_values(x, [1.0, 2.0])
    self._assert_values(acc, [0.0, 0.0])

    # Every replay reads the values that tensors have when it runs, before it
    # overwrites them.
    graph.replay()
    self._assert_values(ones, [1.0, 1.0])
    self._assert_values(y, [2.0, 3.0])
    self._assert_values(acc, [2.0, 3.0])
    self._assert_values(x, [10.0, 20.0])
    graph.replay()
    self._assert_values(y, [11.0, 21.0])
    self._assert_values(acc, [13.0, 24.0])
    z.fill_(100.0)
    graph.replay()
    self._assert_values(x, [100.0, 100.0])

  def test_direct_slot_copy_without_compute_ops(self):
    src = torch.tensor([5.0, 6.0, 7.0], device=self.device)
    dst = torch.zeros_like(src)
    graph = self._new_graph()
    with self._capture(graph):
      dst.copy_(src)

    graph.replay()
    self._assert_values(dst, [5.0, 6.0, 7.0])
    src.fill_(42.0)
    graph.replay()
    self._assert_values(dst, [42.0, 42.0, 42.0])

  def test_reinterpret_view_input_replay(self):
    x = torch.zeros(4, dtype=torch.float32, device=self.device)
    graph = self._new_graph()
    with self._capture(graph):
      y = x * 2.0

    x.view(2, 2).copy_(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
    graph.replay()
    self._assert_values(y, [2.0, 4.0, 6.0, 8.0])

    x.view(torch.int32).copy_(
        torch.tensor([5.0, 6.0, 7.0, 8.0]).view(torch.int32)
    )
    graph.replay()
    self._assert_values(y, [10.0, 12.0, 14.0, 16.0])

  def test_replays_write_to_tensors_from_capture(self):
    x = torch.tensor([1.0, 2.0], device=self.device)
    out = torch.zeros(2, device=self.device)
    acc = torch.zeros(2, device=self.device)
    acc_version = acc._version
    graph = self._new_graph()
    with self._capture(graph):
      y = x * 2.0
      torch.add(x, 1.0, out=out)
      acc.add_(x)
    # Capture increments version counters, but replays do not.
    self.assertGreater(acc._version, acc_version)
    acc_version = acc._version
    y_data_ptr = y.data_ptr()

    out.fill_(-1.0)
    for _ in range(3):
      graph.replay()
    self.assertEqual(acc._version, acc_version)
    self.assertEqual(y.data_ptr(), y_data_ptr)
    self._assert_values(y, [2.0, 4.0])
    self._assert_values(out, [2.0, 3.0])
    self._assert_values(acc, [3.0, 6.0])

    # Outputs keep the values of the last replay after the graph is deleted.
    del graph
    gc.collect()
    y.add_(1.0)
    self._assert_values(y, [3.0, 5.0])

  def test_replays_views_reductions_matmuls_and_casts(self):
    x = torch.arange(6, dtype=torch.float32, device=self.device)
    ones = torch.ones(3, 2, device=self.device)
    self._warm_up(lambda: x.view(2, 3) @ ones)
    graph = self._new_graph()
    with self._capture(graph):
      x[3:].mul_(2.0)
      transposed = x.view(2, 3).t() + 0.5
      total = x.sum()
      product = x.view(2, 3) @ ones
      truncated = (x + 0.75).to(torch.int32)

    graph.replay()
    self._assert_values(x, [0.0, 1.0, 2.0, 6.0, 8.0, 10.0])
    self._assert_values(transposed, [[0.5, 6.5], [1.5, 8.5], [2.5, 10.5]])
    self._assert_values(total, 27.0)
    self._assert_values(product, [[3.0, 3.0], [24.0, 24.0]])
    self.assertEqual(truncated.dtype, torch.int32)
    self._assert_values(truncated, [0, 1, 2, 6, 8, 10])
    graph.replay()
    self._assert_values(x, [0.0, 1.0, 2.0, 12.0, 16.0, 20.0])
    self._assert_values(transposed, [[0.5, 12.5], [1.5, 16.5], [2.5, 20.5]])
    self._assert_values(total, 51.0)
    self._assert_values(product, [[3.0, 3.0], [48.0, 48.0]])
    self._assert_values(truncated, [0, 1, 2, 12, 16, 20])

  def test_replays_repeat_interleave_with_output_size(self):
    x = torch.tensor([1.0, 2.0], device=self.device)
    x_grad = torch.tensor([1.0, 2.0], device=self.device, requires_grad=True)
    empty_1d = torch.empty(0, device=self.device)
    empty_grad = torch.empty(0, device=self.device, requires_grad=True)
    empty_2d = torch.empty(2, 0, device=self.device)
    repeats = torch.tensor([1, 2], device=self.device)
    one_repeat = torch.tensor([2], device=self.device)
    scalar_repeat = torch.tensor(2, device=self.device)
    self._warm_up(lambda: x.repeat_interleave(repeats, output_size=3))
    self._warm_up(lambda: x.repeat_interleave(one_repeat, output_size=4))
    self._warm_up(lambda: x.repeat_interleave(scalar_repeat, output_size=4))
    self._warm_up(
        lambda: x_grad.repeat_interleave(one_repeat, output_size=4)
        .sum()
        .backward()
    )
    x_grad.grad = None

    graph = self._new_graph()
    with self._capture(graph):
      # Unlike without output_size, the output shape does not depend on the
      # values of repeats, so capture records the operation. Also test 0D
      # repeats, empty repeated dims (with and without output_size), and the
      # requires_grad autograd path with 1-element tensor repeats.
      y = x.repeat_interleave(repeats, output_size=3)
      z = x.repeat_interleave(one_repeat, output_size=4)
      z_0d = x.repeat_interleave(scalar_repeat, output_size=4)
      out_empty_1d = empty_1d.repeat_interleave(one_repeat, output_size=4)
      out_empty_grad = empty_grad.repeat_interleave(one_repeat, output_size=4)
      out_empty_1d_no_size = empty_1d.repeat_interleave(one_repeat)
      out_empty_2d = empty_2d.repeat_interleave(
          one_repeat, dim=1, output_size=4
      )
      out_empty_2d_no_size = empty_2d.repeat_interleave(one_repeat, dim=1)
      loss = x_grad.repeat_interleave(one_repeat, output_size=4).sum()
      loss.backward()

    graph.replay()
    self._assert_values(y, [1.0, 2.0, 2.0])
    self._assert_values(z, [1.0, 1.0, 2.0, 2.0])
    self._assert_values(z_0d, [1.0, 1.0, 2.0, 2.0])
    self.assertEqual(tuple(out_empty_1d.shape), (0,))
    self.assertEqual(tuple(out_empty_grad.shape), (0,))
    self.assertEqual(tuple(out_empty_1d_no_size.shape), (0,))
    self.assertEqual(tuple(out_empty_2d.shape), (2, 0))
    self.assertEqual(tuple(out_empty_2d_no_size.shape), (2, 0))
    self._assert_values(x_grad.grad, [2.0, 2.0])
    x.copy_(torch.tensor([3.0, 4.0]))
    repeats.copy_(torch.tensor([2, 1]))
    x_grad.grad.zero_()
    graph.replay()
    self._assert_values(y, [3.0, 3.0, 4.0])
    self._assert_values(z, [3.0, 3.0, 4.0, 4.0])
    self._assert_values(z_0d, [3.0, 3.0, 4.0, 4.0])
    self._assert_values(x_grad.grad, [2.0, 2.0])

  def test_assert_async_true_condition_replays(self):
    x = torch.tensor([1.0, 2.0], device=self.device)
    graph = self._new_graph()
    with self._capture(graph):
      torch._assert_async((x > 0).all())
      y = x + 1.0

    graph.replay()
    self._assert_values(y, [2.0, 3.0])

  def test_graphs_sharing_pool_replay_in_capture_order(self):
    x = torch.tensor([1.0, 2.0], device=self.device)
    first_graph = self._new_graph()
    with self._capture(first_graph):
      y1 = x + 1.0
    if self.device.type == "cuda":
      self.assertNotEqual(first_graph.pool(), (0, 0))
    else:
      # TPU graphs do not use memory pools, so pool() returns (0, 0).
      self.assertEqual(first_graph.pool(), (0, 0))
    second_graph = self._new_graph()
    with self._capture(second_graph, pool=first_graph.pool()):
      y2 = y1 * 2.0
    self.assertEqual(second_graph.pool(), first_graph.pool())

    first_graph.replay()
    second_graph.replay()
    self._assert_values(y2, [4.0, 6.0])
    x.fill_(5.0)
    first_graph.replay()
    second_graph.replay()
    self._assert_values(y2, [12.0, 12.0])

    # Resetting first_graph leaves previously replayed outputs intact.
    first_graph.reset()
    self._assert_values(y1, [6.0, 6.0])

  def test_replaying_empty_graph(self):
    graph = self._new_graph()
    with self._capture(graph):
      pass
    graph.replay()

  def test_replay_on_another_stream(self):
    x = torch.tensor([1.0, 2.0], device=self.device)
    graph = self._new_graph()
    with self._capture(graph):
      y = x + 1.0
    other_stream = torch.Stream(device=self.device)
    current_stream = torch.accelerator.current_stream()
    other_stream.wait_stream(current_stream)
    with other_stream:
      graph.replay()
    current_stream.wait_stream(other_stream)
    self._assert_values(y, [2.0, 3.0])

  def test_cpu_scalars_keep_value_from_capture(self):
    x = torch.tensor([1.0, 2.0], device=self.device)
    scale = torch.tensor(2.0)
    graph = self._new_graph()
    with self._capture(graph):
      y = x * scale
    scale.fill_(5.0)
    graph.replay()
    self._assert_values(y, [2.0, 4.0])

  def test_replay_after_captured_outputs_are_freed(self):
    x = torch.tensor([1.0, 2.0], device=self.device)
    keep = torch.zeros(2, device=self.device)
    graph = self._new_graph()
    with self._capture(graph):
      y = x + 1.0
      keep.copy_(y * 2.0)

    # The graph keeps using the memory of tensors allocated during capture
    # (pre-capture input `x` must remain alive on CUDA).
    del y
    graph.replay()
    self._assert_values(keep, [4.0, 6.0])

  def test_backward_and_optimizer_step(self):
    gen = torch.Generator().manual_seed(0)
    w0 = torch.randn(4, generator=gen)
    xs = [torch.randn(4, generator=gen) for _ in range(3)]
    ts = [torch.randn((), generator=gen) for _ in range(3)]

    w_ref = w0.clone().requires_grad_()
    opt_ref = torch.optim.SGD([w_ref], lr=0.1)
    for x, t in zip(xs, ts, strict=True):
      opt_ref.zero_grad(set_to_none=True)
      (((w_ref * x).sum() - t) ** 2).backward()
      opt_ref.step()

    w = w0.to(self.device).requires_grad_()
    opt = torch.optim.SGD([w], lr=0.1)
    static_x = torch.zeros(4, device=self.device)
    static_t = torch.zeros((), device=self.device)

    def train_step():
      (((w * static_x).sum() - static_t) ** 2).backward()
      opt.step()

    # The gradients of the warm-up step are zero, so it does not change w.
    self._warm_up(train_step)
    opt.zero_grad(set_to_none=True)
    graph = self._new_graph()
    with self._capture(graph):
      train_step()
    torch.testing.assert_close(  # TORCH_ASSERT_CLOSE_OK=no TorchTPU on CUDA
        w.detach().cpu(), w0
    )

    for x, t in zip(xs, ts, strict=True):
      static_x.copy_(x)
      static_t.copy_(t)
      graph.replay()
    torch.testing.assert_close(  # TORCH_ASSERT_CLOSE_OK=no TorchTPU on CUDA
        w.detach().cpu(), w_ref.detach(), rtol=1e-4, atol=1e-4
    )

  def test_backward_accumulates_into_existing_gradients(self):
    w = torch.ones(4, device=self.device, requires_grad=True)
    x = torch.full((4,), 2.0, device=self.device)
    self._warm_up(lambda: (w * x).sum().backward())
    with torch.no_grad():
      w.grad.zero_()
    grad = w.grad
    graph = self._new_graph()
    with self._capture(graph):
      self.assertTrue(torch._C._is_multithreading_enabled())
      (w * x).sum().backward()
    self.assertTrue(torch._C._is_multithreading_enabled())
    self._assert_values(grad, [0.0] * 4)

    graph.replay()
    self._assert_values(grad, [2.0] * 4)
    x.fill_(3.0)
    graph.replay()
    self._assert_values(grad, [5.0] * 4)
    self.assertIs(w.grad, grad)

  def test_optimizer_step_capture_requires_capturable(self):
    if self.device.type == "tpu" and _torch_major_minor() < (2, 15):
      self.skipTest(
          "PyTorch 2.15 generalized"
          " Optimizer._accelerator_graph_capture_health_check from CUDA/XPU to"
          " all accelerators (accelerator is not None). On PyTorch < 2.15 it"
          " ignores TPU graph capture and does not raise RuntimeError when"
          " capturable=False."
      )
    w = torch.ones(4, device=self.device, requires_grad=True)
    self._warm_up(lambda: w.sum().backward())
    opt = torch.optim.Adam([w], lr=0.1, capturable=False)
    graph = self._new_graph()
    with self.stream:
      graph.capture_begin()
      try:
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=raised by PyTorch
            RuntimeError, "capturable is False"
        ):
          opt.step()
      finally:
        try:
          graph.capture_end()
        except RuntimeError:
          # Capture may already be invalidated after the expected failure.
          pass
        graph.reset()

  @absltest.skipIf(
      not hasattr(torch.autograd.graph, "set_override_stale_capture_stream"),
      "set_override_stale_capture_stream() requires PyTorch >= 2.13.",
  )
  def test_backward_with_accumulate_grad_node_from_warmup(self):
    w = torch.ones(4, device=self.device, requires_grad=True)
    x = torch.full((4,), 2.0, device=self.device)
    # Keeping the autograd graph of the warmup alive keeps the AccumulateGrad
    # node of `w`, which runs on the default stream.
    loss = (w * x).sum()
    loss.backward()
    w.grad = None

    graph = self._new_graph()
    with self.stream:
      graph.capture_begin()
      try:
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=raised by PyTorch
            RuntimeError, "stale reference to the default stream"
        ):
          (w * x).sum().backward()
      finally:
        try:
          graph.capture_end()
        except RuntimeError:
          # Capture may already be invalidated after the expected failure.
          pass
        graph.reset()

    torch.autograd.graph.set_override_stale_capture_stream(True)
    try:
      graph = self._new_graph()
      with self._capture(graph):
        (w * x).sum().backward()
    finally:
      torch.autograd.graph.set_override_stale_capture_stream(False)
    graph.replay()
    self._assert_values(w.grad, [2.0] * 4)
    del loss

  def test_replays_advance_rng_offset(self):
    out = torch.empty(16, device=self.device)
    graph = self._new_graph()
    with self._capture(graph):
      out.uniform_()

    graph.replay()
    sample1 = out.cpu()
    graph.replay()
    self.assertFalse(torch.equal(out.cpu(), sample1))

    # Setting the seed resets the offset that the next replay starts from.
    torch.manual_seed(1234)
    graph.replay()
    self.assertTrue(torch.equal(out.cpu(), sample1))

  def test_replays_draw_same_numbers_as_eager_operations(self):
    out = torch.empty(16, device=self.device)
    graph = self._new_graph()
    with self._capture(graph):
      out.uniform_()

    torch.manual_seed(7)
    first = torch.empty(16, device=self.device).uniform_()
    second = torch.empty(16, device=self.device).uniform_()
    # A replay draws the numbers that the captured operation would draw if it
    # ran eagerly instead, and advances the offset as much.
    torch.manual_seed(7)
    graph.replay()
    after_replay = torch.empty(16, device=self.device).uniform_()
    self.assertTrue(torch.equal(out.cpu(), first.cpu()))
    self.assertTrue(torch.equal(after_replay.cpu(), second.cpu()))

  @parameterized.named_parameters(
      ("synchronize_device", lambda self, **_: torch.accelerator.synchronize()),
      (
          "synchronize_capture_stream",
          lambda self, **_: self.stream.synchronize(),
      ),
      (
          "synchronize_other_stream",
          lambda self, other_stream, **_: other_stream.synchronize(),
      ),
      ("query_capture_stream", lambda self, **_: self.stream.query()),
      (
          "query_other_stream",
          lambda self, other_stream, **_: other_stream.query(),
      ),
      ("query_event", lambda self, event, **_: event.query()),
      ("synchronize_event", lambda self, event, **_: event.synchronize()),
      ("wait_on_event", lambda self, event, **_: self.stream.wait_event(event)),
      ("item", lambda self, x, **_: x.sum().item()),
      ("replay", lambda self, other_graph, **_: other_graph.replay()),
      (
          "blocking_copy_from_pinned",
          lambda self, x, pinned, **_: x.copy_(pinned),
      ),
      (
          "blocking_copy_to_pinned",
          lambda self, x, pinned, **_: pinned.copy_(x),
      ),
      # The shapes of these outputs depend on the values of tensors.
      ("nonzero", lambda self, x, **_: x.nonzero()),
      ("boolean_mask_indexing", lambda self, x, **_: x[x > 1.0]),
      ("unique", lambda self, x, **_: x.unique()),
      ("unique_dim", lambda self, x, **_: x.unsqueeze(0).unique(dim=0)),
      (
          "repeat_interleave",
          lambda self, x, repeats, **_: x.repeat_interleave(repeats),
      ),
      (
          "repeat_interleave_one_repeat",
          lambda self, x, one_repeat, **_: x.repeat_interleave(one_repeat),
      ),
      (
          "repeat_interleave_autograd_one_repeat",
          lambda self, x_grad, one_repeat, **_: x_grad.repeat_interleave(
              one_repeat
          ),
      ),
  )
  def test_waiting_for_device_invalidates_capture(self, wait_fn):
    x = torch.tensor([1.0, 2.0], device=self.device)
    x_grad = torch.tensor([1.0, 2.0], device=self.device, requires_grad=True)
    repeats = torch.tensor([1, 2], device=self.device)
    one_repeat = torch.tensor([2], device=self.device)
    pinned = torch.zeros(2).pin_memory()
    event = torch.Event(device=self.device)
    event.record()
    other_stream = torch.Stream(device=self.device)
    other_graph = self._new_graph()
    with self._capture(other_graph):
      _ = x * 3.0

    graph = self._new_graph()
    try:
      with self.stream:
        graph.capture_begin()
        capture_end_called = False
        try:
          _ = x + 1.0
          with self.assertRaises(RuntimeError):  # ASSERT_RAISES_OK=CUDA parity
            wait_fn(
                self,
                x=x,
                x_grad=x_grad,
                repeats=repeats,
                one_repeat=one_repeat,
                pinned=pinned,
                event=event,
                other_stream=other_stream,
                other_graph=other_graph,
            )
          # CUDA cannot allocate memory on a stream whose capture is
          # invalidated, so capture ends right away.
          capture_end_called = True
          with self.assertRaises(RuntimeError):  # ASSERT_RAISES_OK=CUDA parity
            graph.capture_end()
          self.assertFalse(self.stream.is_capturing())
        finally:
          # Avoid calling capture_end() a second time on CUDA (which leaves
          # CUDA in cudaErrorIllegalState); only clean up if an earlier
          # assertion failed before capture_end() ran.
          if not capture_end_called:
            try:
              graph.capture_end()
            except RuntimeError:
              # Capture may already have been invalidated before cleanup.
              pass
      with self.assertRaises(RuntimeError):  # ASSERT_RAISES_OK=CUDA parity
        graph.replay()

      # Like after a successful capture, reset() is required to capture again.
      with self.stream:
        with self.assertRaises(RuntimeError):  # ASSERT_RAISES_OK=CUDA parity
          graph.capture_begin()
      graph.reset()
      with self._capture(graph):
        y = x + 2.0
      graph.replay()
      self._assert_values(y, [3.0, 4.0])
    finally:
      graph.reset()

  @parameterized.named_parameters(
      ("mismatched_shapes", lambda x: x + x[:3]),
      ("mismatched_matrix_shapes", lambda x: x.view(2, 2) @ x.view(4, 1)),
  )
  def test_non_invalidating_errors_during_capture(self, call):
    x = torch.ones(4, device=self.device)
    graph = self._new_graph()
    with self._capture(graph):
      with self.assertRaises(RuntimeError):  # ASSERT_RAISES_OK=CUDA parity
        call(x)
      y = x + 1.0
    graph.replay()
    self._assert_values(y, [2.0] * 4)

  @parameterized.named_parameters(
      (
          "new_generator",
          lambda generator: torch.Generator(device=generator.device),
      ),
      ("clone_state", lambda generator: generator.clone_state()),
      ("manual_seed", lambda generator: generator.manual_seed(4321)),
      ("seed", lambda generator: generator.seed()),
      ("get_offset", lambda generator: generator.get_offset()),
      ("set_offset", lambda generator: generator.set_offset(0)),
  )
  def test_unsupported_generator_ops_during_capture_raises(self, call):
    generator = self.device_module.default_generators[self.device.index]
    x = torch.ones(4, device=self.device)
    graph = self._new_graph()
    with self._capture(graph):
      with self.assertRaises(RuntimeError):  # ASSERT_RAISES_OK=CUDA parity
        call(generator)
      y = x + 1.0
    graph.replay()
    self._assert_values(y, [2.0] * 4)
    self.assertEqual(generator.initial_seed(), 1234)

  def test_graphsafe_set_get_rng_state(self):
    gen1 = torch.Generator(device=self.device)
    gen1.manual_seed(1111)
    gen2 = torch.Generator(device=self.device)
    gen2.graphsafe_set_state(gen1.graphsafe_get_state())

    out = torch.empty(16, device=self.device)
    gen3 = torch.Generator(device=self.device)
    graph = self._new_graph()
    with self._capture(graph):
      out.uniform_(generator=gen1)
      # Sharing generator state handles via graphsafe_get/set_state is safe
      # during capture as well as before capture.
      gen3.graphsafe_set_state(gen1.graphsafe_get_state())

    graph.replay()
    sample1 = out.cpu().clone()
    offset1 = gen2.get_offset()
    self.assertGreater(offset1, 0)
    self.assertEqual(gen1.get_offset(), offset1)
    self.assertEqual(gen3.get_offset(), offset1)

    graph.replay()
    self.assertFalse(torch.equal(out.cpu(), sample1))
    self.assertGreater(gen2.get_offset(), offset1)

    # Reseeding the shared state through gen2 outside capture resets replays.
    gen2.manual_seed(1111)
    graph.replay()
    self.assertTrue(torch.equal(out.cpu(), sample1))

  def test_two_generators_in_one_graph(self):
    gen1 = torch.Generator(device=self.device)
    gen1.manual_seed(101)
    gen2 = torch.Generator(device=self.device)
    gen2.manual_seed(202)
    out1 = torch.empty(16, device=self.device)
    out2 = torch.empty(16, device=self.device)

    graph = self._new_graph()
    with self._capture(graph):
      out1.uniform_(generator=gen1)
      out2.uniform_(generator=gen2)

    graph.replay()
    s1_1 = out1.cpu().clone()
    s2_1 = out2.cpu().clone()
    graph.replay()
    s1_2 = out1.cpu().clone()
    s2_2 = out2.cpu().clone()
    self.assertFalse(torch.equal(s1_2, s1_1))
    self.assertFalse(torch.equal(s2_2, s2_1))

    # Re-seeding only gen1 resets out1 without rewinding gen2.
    gen1.manual_seed(101)
    graph.replay()
    self.assertTrue(torch.equal(out1.cpu(), s1_1))
    self.assertFalse(torch.equal(out2.cpu(), s2_1))
    self.assertFalse(torch.equal(out2.cpu(), s2_2))

  def test_two_graphs_sharing_default_generator(self):
    self.device_module.manual_seed(3333)
    e1 = torch.empty(16, device=self.device)
    e1.uniform_()
    e2 = torch.empty(8, device=self.device)
    e2.normal_()
    e3 = torch.empty(16, device=self.device)
    e3.uniform_()
    expected = (e1.cpu(), e2.cpu(), e3.cpu())

    out1 = torch.empty(16, device=self.device)
    out2 = torch.empty(8, device=self.device)
    first_graph = self._new_graph()
    with self._capture(first_graph):
      out1.uniform_()
    second_graph = self._new_graph()
    with self._capture(second_graph):
      out2.normal_()

    self.device_module.manual_seed(3333)
    first_graph.replay()
    self.assertTrue(torch.equal(out1.cpu(), expected[0]))
    second_graph.replay()
    self.assertTrue(torch.equal(out2.cpu(), expected[1]))
    first_graph.replay()
    self.assertTrue(torch.equal(out1.cpu(), expected[2]))

  def test_setting_current_seed_during_capture(self):
    generator = self.device_module.default_generators[self.device.index]
    out = torch.empty(16, device=self.device)
    graph = self._new_graph()
    with self._capture(graph):
      torch.manual_seed(1234)
      self.device_module.manual_seed(1234)
      generator.manual_seed(1234)
      self.assertEqual(generator.initial_seed(), 1234)
      out.uniform_()

    # Setting the current seed keeps the offset, so replays still advance it.
    graph.replay()
    sample1 = out.cpu()
    graph.replay()
    self.assertFalse(torch.equal(out.cpu(), sample1))

  @parameterized.named_parameters(
      ("blocking_copy", lambda self, x, **_: x.copy_(torch.zeros(4))),
      (
          "non_blocking_copy",
          lambda self, x, **_: x.copy_(torch.zeros(4), non_blocking=True),
      ),
      ("0d_copy", lambda self, x, **_: x.copy_(torch.tensor(2.0))),
      (
          "tensor_literal",
          lambda self, **_: torch.tensor([1.0, 2.0], device=self.device),
      ),
      (
          "0d_tensor_literal",
          lambda self, **_: torch.tensor(2.0, device=self.device),
      ),
      # These copies go through temporary CPU tensors, which are not pinned.
      (
          "broadcasting_copy_from_pinned",
          lambda self, x, pinned_scalar, **_: x.copy_(
              pinned_scalar, non_blocking=True
          ),
      ),
      (
          "non_contiguous_copy_from_pinned",
          lambda self, x, pinned_strided, **_: x.copy_(
              pinned_strided, non_blocking=True
          ),
      ),
      (
          "blocking_dtype_conversion_from_pinned",
          lambda self, x, pinned_int, **_: x.copy_(pinned_int),
      ),
      ("cpu", lambda self, x, **_: x.cpu()),
      ("tolist", lambda self, x, **_: x.tolist()),
      # bincount copies a reduction of its input to a CPU tensor, which is
      # not pinned.
      ("bincount", lambda self, x, **_: x.long().bincount()),
  )
  def test_copies_of_unpinned_cpu_memory_during_capture_raise(self, call):
    # Pinned memory is allocated before capture.
    pinned_scalar = torch.zeros(1).pin_memory()
    pinned_strided = torch.zeros(8).pin_memory()[::2]
    pinned_int = torch.zeros(4, dtype=torch.int32).pin_memory()
    x = torch.ones(4, device=self.device)
    graph = self._new_graph()
    with self._capture(graph):
      with self.assertRaises(RuntimeError):  # ASSERT_RAISES_OK=CUDA parity
        call(
            self,
            x=x,
            pinned_scalar=pinned_scalar,
            pinned_strided=pinned_strided,
            pinned_int=pinned_int,
        )
      y = x + 1.0
    graph.replay()
    self._assert_values(y, [2.0] * 4)

  def test_non_blocking_copies_from_pinned_memory_read_it_at_replay(self):
    host = torch.ones(4).pin_memory()
    int_host = torch.ones(4, dtype=torch.int32).pin_memory()
    scalar_host = torch.tensor(1.0).pin_memory()
    x = torch.zeros(4, device=self.device)
    prev_x = torch.full((4,), 10.0, device=self.device)
    converted = torch.zeros(4, device=self.device)
    graph = self._new_graph()
    with self._capture(graph):
      before_overwrite = prev_x * 2.0
      prev_x.copy_(host, non_blocking=True)
      x.copy_(host, non_blocking=True)
      y = x * 2.0
      converted.copy_(int_host, non_blocking=True)
      z = scalar_host.to(self.device, non_blocking=True) + 1.0
    self._assert_values(x, [0.0] * 4)

    # Every replay copies the values that the pinned tensors have when it runs,
    # while earlier reads of an overwritten tensor still see its pre-replay
    # value.
    expected_prev = 10.0
    for value in (7.0, 3.0):
      host.fill_(value)
      int_host.fill_(int(value))
      scalar_host.fill_(value)
      graph.replay()
      self._assert_values(before_overwrite, [2 * expected_prev] * 4)
      self._assert_values(prev_x, [value] * 4)
      self._assert_values(x, [value] * 4)
      self._assert_values(y, [2 * value] * 4)
      self._assert_values(converted, [value] * 4)
      self._assert_values(z, value + 1.0)
      expected_prev = value

  def test_copying_no_elements_during_capture(self):
    x = torch.tensor([1.0, 2.0], device=self.device)
    graph = self._new_graph()
    with self._capture(graph):
      torch.empty(0, device=self.device).copy_(torch.empty(0))
      torch.empty(0).copy_(torch.empty(0, device=self.device))
      torch.empty(0, 2, device=self.device).copy_(torch.empty(1, 2))
      with self.assertRaises(RuntimeError):  # ASSERT_RAISES_OK=CUDA parity
        torch.empty(0, 2, device=self.device).copy_(torch.empty(0, 3))
      y = x + 1.0
    graph.replay()
    self._assert_values(y, [2.0, 3.0])

  @torch._inductor.config.patch(compile_threads=1)
  def test_torch_compile_inside_graph_capture(self):
    backend = "tpu" if self.device.type == "tpu" else "inductor"

    @torch.compile(backend=backend, fullgraph=True)
    def compiled_affine(a, b):
      return a * 2.0 + b

    @torch.compile(backend=backend, fullgraph=True)
    def compiled_unwarmed(a):
      return a * 3.0 - 1.0

    x = torch.tensor([1.0, 2.0, 3.0, 4.0], device=self.device)
    bias = torch.tensor([0.5, 1.5, 2.5, 3.5], device=self.device)
    _ = compiled_affine(x, bias)
    torch.accelerator.synchronize()

    graph = self._new_graph()
    with self._capture(graph):
      pre = x + 1.0
      mid = compiled_affine(pre, bias)
      out = mid + 10.0
      # TODO: b/595239307 - Remove version guard once minimum OSS PyTorch is
      # >= 2.16.0.
      if self.device.type != "tpu" or _torch_major_minor() >= (2, 16):
        # PyTorch 2.16 generalized Dynamo's graph-capture JIT guard from CUDA
        # to all accelerators.
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=raised by PyTorch
            RuntimeError, "cannot JIT compile during"
        ):
          _ = compiled_unwarmed(x)

    graph.replay()
    self._assert_values(out, [14.5, 17.5, 20.5, 23.5])

    x.copy_(torch.tensor([2.0, -1.0, 0.0, 3.0], device=self.device))
    graph.replay()
    self._assert_values(out, [16.5, 11.5, 14.5, 21.5])

  def test_diamond_fork_join_with_events(self):
    x = torch.tensor([1.0, 2.0], device=self.device)
    branch_acc = torch.zeros(2, device=self.device)
    branch_stream = torch.Stream(device=self.device)
    sync_event = torch.Event(device=self.device)
    dangling_event = torch.Event(device=self.device)

    graph = self._new_graph()
    with self._capture(graph):
      self.assertFalse(branch_stream.is_capturing())
      stem = x + 1.0
      sync_event.record()
      # Record a second un-awaited event to verify extra captured events do not
      # force cross-stream synchronization or block capture completion.
      dangling_event.record()
      branch_stream.wait_event(sync_event)
      self.assertTrue(branch_stream.is_capturing())

      left = stem * 2.0
      with branch_stream:
        self.assertTrue(torch.accelerator.current_stream().is_capturing())
        right = stem * 3.0
        branch_acc.add_(right)
        # Re-recording the same Event object inside capture overwrites its
        # recorded snapshot cleanly for the join wait.
        sync_event.record(branch_stream)

      self.stream.wait_event(sync_event)
      self.assertTrue(branch_stream.is_capturing())
      out = left + right

    self.assertFalse(self.stream.is_capturing())
    self.assertFalse(branch_stream.is_capturing())
    self._assert_values(branch_acc, [0.0, 0.0])

    graph.replay()
    self._assert_values(out, [10.0, 15.0])
    self._assert_values(branch_acc, [6.0, 9.0])

    x.copy_(torch.tensor([3.0, -1.0]))
    graph.replay()
    self._assert_values(out, [20.0, 0.0])
    self._assert_values(branch_acc, [18.0, 9.0])

  def test_three_stream_fanout_fanin_and_transitive_chain(self):
    s1 = torch.Stream(device=self.device)
    s2 = torch.Stream(device=self.device)

    with self.subTest("fanout_fanin"):
      x = torch.tensor([2.0, 3.0], device=self.device)
      graph = self._new_graph()
      with self._capture(graph):
        base = x + 1.0
        s1.wait_stream(self.stream)
        s2.wait_stream(self.stream)
        b0 = base * 2.0
        with s1:
          b1 = base * 3.0
        with s2:
          b2 = base * 5.0
        self.stream.wait_stream(s1)
        self.stream.wait_stream(s2)
        total = b0 + b1 + b2

      graph.replay()
      self._assert_values(total, [30.0, 40.0])
      x.fill_(4.0)
      graph.replay()
      self._assert_values(total, [50.0, 50.0])

    with self.subTest("transitive_chain"):
      x = torch.tensor([1.0, 4.0], device=self.device)
      g_chain = self._new_graph()
      with self._capture(g_chain):
        step0 = x + 2.0
        s1.wait_stream(self.stream)
        with s1:
          step1 = step0 * 2.0
        # s2 enrolls transitively through s1 without waiting directly on
        # self.stream.
        s2.wait_stream(s1)
        self.assertTrue(s2.is_capturing())
        with s2:
          step2 = step1 - 1.0
        # Joining `s2` transitively covers `s1` because `s2` already waited on
        # `s1`, so `self.stream` does not need a direct `wait_stream(s1)`.
        self.stream.wait_stream(s2)
        result = step2 * 3.0

      g_chain.replay()
      self._assert_values(result, [15.0, 33.0])
      x.copy_(torch.tensor([0.0, 2.0]))
      g_chain.replay()
      self._assert_values(result, [9.0, 21.0])

  def test_multi_stream_pinned_copy_and_rng_fork_join(self):
    def run_rng_capture_and_replays(seed: int, replays: int):
      torch.manual_seed(seed)
      host = torch.tensor([5.0, 6.0, 7.0, 8.0]).pin_memory()
      prefetch_stream = torch.Stream(device=self.device)
      with self.stream:
        x = torch.tensor([1.0, 2.0, 3.0, 4.0], device=self.device)
        staged = torch.zeros(4, device=self.device)
        rand_main = torch.empty(8, device=self.device)
        rand_side = torch.empty(8, device=self.device)

      graph = self._new_graph()
      with self._capture(graph):
        prefetch_stream.wait_stream(self.stream)
        main_val = x * 2.0
        rand_main.uniform_()
        with prefetch_stream:
          staged.copy_(host, non_blocking=True)
          scaled_host = staged + 1.0
          rand_side.uniform_()
        self.stream.wait_stream(prefetch_stream)
        combined = main_val + scaled_host

      with self.stream:
        graph.replay()
        self._assert_values(combined, [8.0, 11.0, 14.0, 17.0])
        main_sample1 = rand_main.cpu().clone()
        side_sample1 = rand_side.cpu().clone()
        main_sample2 = None
        side_sample2 = None
        if replays >= 2:
          host.copy_(torch.tensor([10.0, 20.0, 30.0, 40.0]))
          x.fill_(3.0)
          graph.replay()
          self._assert_values(combined, [17.0, 27.0, 37.0, 47.0])
          main_sample2 = rand_main.cpu().clone()
          side_sample2 = rand_side.cpu().clone()

        post_sample = torch.empty(8, device=self.device)
        post_sample.uniform_()
        post_sample_cpu = post_sample.cpu().clone()
      return (
          main_sample1,
          side_sample1,
          main_sample2,
          side_sample2,
          post_sample_cpu,
      )

    main1, side1, main2, side2, post_after_2 = run_rng_capture_and_replays(
        seed=2026, replays=2
    )
    self.assertFalse(torch.equal(main1, side1))
    self.assertFalse(torch.equal(main2, side2))
    self.assertFalse(torch.equal(main2, main1))
    self.assertFalse(torch.equal(side2, side1))
    self.assertFalse(torch.equal(post_after_2, main2))
    self.assertFalse(torch.equal(post_after_2, side2))

    # Re-seeding with the same seed reproduces exact captured draws and
    # post-graph RNG state, while stopping after 1 replay yields a different
    # post-graph offset than 2 replays.
    ref_main1, ref_side1, ref_main2, ref_side2, ref_post_after_2 = (
        run_rng_capture_and_replays(seed=2026, replays=2)
    )
    self.assertTrue(torch.equal(main1, ref_main1))
    self.assertTrue(torch.equal(side1, ref_side1))
    self.assertTrue(torch.equal(main2, ref_main2))
    self.assertTrue(torch.equal(side2, ref_side2))
    self.assertTrue(torch.equal(post_after_2, ref_post_after_2))

    one_main1, one_side1, _, _, post_after_1 = run_rng_capture_and_replays(
        seed=2026, replays=1
    )
    self.assertTrue(torch.equal(main1, one_main1))
    self.assertTrue(torch.equal(side1, one_side1))
    self.assertFalse(torch.equal(post_after_1, post_after_2))

  @parameterized.named_parameters(
      (
          "unjoined_with_op",
          lambda x, _: x + 1.0,
          False,
          [9.0, 10.0],
          [3.0, 4.0],
      ),
      (
          "trailing_op_after_join",
          lambda x, _: x + 1.0,
          True,
          [9.0, 10.0],
          [3.0, 4.0],
      ),
      (
          "unjoined_with_copy",
          lambda x, dest: dest.copy_(x),
          False,
          [1.0, 2.0],
          [2.0, 3.0],
      ),
      # Functional kernel whose temporary is discarded immediately so
      # capture_end() still sees it before storage tracking ends.
      (
          "unjoined_with_discarded_non_out_op",
          lambda x, _: torch.relu(x),
          False,
          [9.0, 10.0],
          [2.0, 3.0],
      ),
  )
  def test_unjoined_forked_stream_fails_capture_end(
      self,
      fork_op,
      rejoin_then_trailing_op: bool,
      expected_dest: list[float],
      expected_out: list[float],
  ):
    x = torch.tensor([1.0, 2.0], device=self.device)
    dest = torch.tensor([9.0, 10.0], device=self.device)
    forked_stream = torch.Stream(device=self.device)

    graph = self._new_graph()
    ended = False
    with self.stream:
      graph.capture_begin()
      try:
        _ = x * 3.0
        forked_stream.wait_stream(self.stream)
        with forked_stream:
          fork_op(x, dest)
        if rejoin_then_trailing_op:
          self.stream.wait_stream(forked_stream)
          with forked_stream:
            _ = x * 2.0
        ended = True
        with self.assertRaises(RuntimeError):  # ASSERT_RAISES_OK=CUDA parity
          graph.capture_end()
      finally:
        if not ended:
          try:
            graph.capture_end()
          except RuntimeError:
            # Capture may already have been invalidated before cleanup.
            pass
          graph.reset()
    self.assertFalse(self.stream.is_capturing())
    self.assertFalse(forked_stream.is_capturing())
    self._assert_values(dest, [9.0, 10.0])
    graph.reset()

    # Structurally identical control with proper join succeeds and replays.
    with self._capture(graph):
      _ = x * 3.0
      forked_stream.wait_stream(self.stream)
      with forked_stream:
        forked_val = fork_op(x, dest)
      self.stream.wait_stream(forked_stream)
      out = forked_val + 1.0
    graph.replay()
    self._assert_values(dest, expected_dest)
    self._assert_values(out, expected_out)

  def test_empty_forked_stream_succeeds_and_replays(self):
    x = torch.tensor([1.0, 2.0], device=self.device)
    s1 = torch.Stream(device=self.device)
    s2 = torch.Stream(device=self.device)

    with self.subTest("single_and_transitive_empty_fork"):
      graph = self._new_graph()
      with self._capture(graph):
        y = x * 3.0
        s1.wait_stream(self.stream)
        s2.wait_stream(s1)
        out = y + 1.0
      self.assertFalse(s1.is_capturing())
      self.assertFalse(s2.is_capturing())
      graph.replay()
      self._assert_values(out, [4.0, 7.0])
      x.fill_(2.0)
      graph.replay()
      self._assert_values(out, [7.0, 7.0])

    with self.subTest("trailing_empty_wait_after_join"):
      x.copy_(torch.tensor([3.0, 5.0]))
      g_trail = self._new_graph()
      with self._capture(g_trail):
        s1.wait_stream(self.stream)
        with s1:
          branched = x + 2.0
        self.stream.wait_stream(s1)
        out_trail = branched * 2.0
        s1.wait_stream(self.stream)
      self.assertFalse(s1.is_capturing())
      g_trail.replay()
      self._assert_values(out_trail, [10.0, 14.0])

    with self.subTest("unjoined_zero_element_d2d_copy"):
      x.copy_(torch.tensor([4.0, 6.0]))
      empty_src = torch.empty(0, dtype=torch.float32, device=self.device)
      empty_dst = torch.empty(0, dtype=torch.float32, device=self.device)
      g_empty_copy = self._new_graph()
      with self._capture(g_empty_copy):
        live = x + 1.0
        s1.wait_stream(self.stream)
        with s1:
          empty_dst.copy_(empty_src)
      self.assertFalse(s1.is_capturing())
      g_empty_copy.replay()
      self._assert_values(live, [5.0, 7.0])
      x.copy_(torch.tensor([7.0, 8.0]))
      g_empty_copy.replay()
      self._assert_values(live, [8.0, 9.0])

  def test_forking_onto_default_stream_invalidates_capture(self):
    x = torch.tensor([1.0, 2.0], device=self.device)
    out = torch.tensor([7.0, 8.0], device=self.device)
    default_stream = torch.accelerator.current_stream()
    fork_event = torch.Event(device=self.device)
    graph = self._new_graph()
    ended = False
    with self.stream:
      graph.capture_begin()
      try:
        out.fill_(99.0)
        _ = x + 1.0
        fork_event.record()
        with self.assertRaises(RuntimeError):  # ASSERT_RAISES_OK=CUDA parity
          default_stream.wait_event(fork_event)
        ended = True
        with self.assertRaises(RuntimeError):  # ASSERT_RAISES_OK=CUDA parity
          graph.capture_end()
      finally:
        if not ended:
          try:
            graph.capture_end()
          except RuntimeError:
            # Capture may already have been invalidated before cleanup.
            pass
          graph.reset()
    self.assertFalse(self.stream.is_capturing())
    self._assert_values(out, [7.0, 8.0])
    graph.reset()

    # Structurally identical control targeting a non-default forked stream and
    # joining back succeeds.
    side_stream = torch.Stream(device=self.device)
    with self._capture(graph):
      y = x + 1.0
      fork_event.record(self.stream)
      side_stream.wait_event(fork_event)
      with side_stream:
        out.copy_(y * 3.0)
      self.stream.wait_stream(side_stream)
    graph.replay()
    self._assert_values(out, [6.0, 9.0])

  def test_captured_event_query_sync_and_external_wait_raise(self):
    x = torch.tensor([1.0, 2.0], device=self.device)
    branch_stream = torch.Stream(device=self.device)
    captured_event = torch.Event(device=self.device)
    eager_event = torch.Event(enable_timing=True, device=self.device)
    timed_captured = torch.Event(enable_timing=True, device=self.device)
    eager_event.record()
    torch.accelerator.synchronize()

    graph = self._new_graph()
    with self._capture(graph):
      y = x + 1.0
      captured_event.record()
      timed_captured.record()
      branch_stream.wait_event(captured_event)
      with branch_stream:
        z = y * 2.0
      self.stream.wait_stream(branch_stream)

    with self.assertRaises(RuntimeError):  # ASSERT_RAISES_OK=CUDA parity
      captured_event.query()
    with self.assertRaises(RuntimeError):  # ASSERT_RAISES_OK=CUDA parity
      captured_event.synchronize()
    with self.assertRaises(RuntimeError):  # ASSERT_RAISES_OK=CUDA parity
      self.stream.wait_event(captured_event)
    with self.assertRaises(RuntimeError):  # ASSERT_RAISES_OK=CUDA parity
      eager_event.elapsed_time(timed_captured)
    with self.assertRaises(RuntimeError):  # ASSERT_RAISES_OK=CUDA parity
      timed_captured.elapsed_time(eager_event)

    graph.replay()
    self._assert_values(z, [4.0, 6.0])

    # Re-recording outside capture turns the event back into a normal eager
    # event.
    captured_event.record(self.stream)
    captured_event.synchronize()
    self.assertTrue(captured_event.query())


if __name__ == "__main__":
  absltest.main()
