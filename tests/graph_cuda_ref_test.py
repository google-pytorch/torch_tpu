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
* Rejecting event recording, operations on other streams, untyped storage
  allocation, pre-existing storage growth, copy-on-write storages, pinned
  CPU/TPU copies, and RNG ops during capture (until follow-up changes add
  capture support).
* Skipping `_assert_async` during capture and `repeat_interleave`
  `output_size` / non-negative `repeats` checks on replay.
* Rejecting `uint8` `bincount` without invalidating capture (CUDA invalidates
  via `.item()`).
* Retaining pre-capture input storages after the Python tensor is freed.
* FX sub-traces, bounded dynamism, eager execution modes, and precision
  contexts.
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
    self.assertEqual(torch.accelerator.current_accelerator().type, device_type)
    self.device = torch.device(
        device_type, torch.accelerator.current_device_index()
    )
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
          # Capture may already have been invalidated or never started; ignore
          # so the original exception propagates.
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
    with self.stream, self.assertRaises(  # ASSERT_RAISES_OK=CUDA parity
        RuntimeError
    ):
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
    with self.stream, self.assertRaises(  # ASSERT_RAISES_OK=CUDA parity
        RuntimeError
    ):
      graph.capture_end()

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
    with self.stream:
      graph.capture_begin()
      y = x + 1.0
      with other_stream, self.assertRaises(  # ASSERT_RAISES_OK=CUDA parity
          RuntimeError
      ):
        graph.capture_end()
      z = y * 2.0
      graph.capture_end()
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
      try:
        with self.assertRaises(RuntimeError):  # ASSERT_RAISES_OK=CUDA parity
          torch.accelerator.synchronize()
        self.assertTrue(self.stream.is_capturing())
        with self.assertRaises(RuntimeError):  # ASSERT_RAISES_OK=CUDA parity
          invalidated_graph.capture_end()
      finally:
        invalidated_graph.reset()
    self.assertFalse(self.stream.is_capturing())

  def test_kept_graphs_instantiate_on_first_replay_or_when_asked(self):
    x = torch.tensor([1.0, 2.0], device=self.device)
    kept = self._new_graph(keep_graph=True)
    with self._capture(kept):
      y = x + 1.0

    kept.replay()
    self._assert_values(y, [2.0, 3.0])

    # Graphs that keep the captured graph can be instantiated repeatedly.
    x.fill_(5.0)
    kept.instantiate()
    kept.instantiate()
    kept.replay()
    self._assert_values(y, [6.0, 6.0])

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
    g1 = self._new_graph()
    with self._capture(g1):
      y1 = x + 1.0
    if self.device.type == "cuda":
      self.assertNotEqual(g1.pool(), (0, 0))
    else:
      self.assertEqual(g1.pool(), (0, 0))
    g2 = self._new_graph()
    with self._capture(g2, pool=g1.pool()):
      y2 = y1 * 2.0
    self.assertEqual(g2.pool(), g1.pool())

    g1.replay()
    g2.replay()
    self._assert_values(y2, [4.0, 6.0])
    x.fill_(5.0)
    g1.replay()
    g2.replay()
    self._assert_values(y2, [12.0, 12.0])

    # Resetting g1 leaves previously replayed outputs intact.
    g1.reset()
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
        capture_ended = False
        try:
          _ = x + 1.0
          with self.assertRaises(RuntimeError):  # ASSERT_RAISES_OK=CUDA parity
            wait_fn(
                self,
                x=x,
                x_grad=x_grad,
                repeats=repeats,
                one_repeat=one_repeat,
                event=event,
                other_stream=other_stream,
                other_graph=other_graph,
            )
          # CUDA cannot allocate memory on a stream whose capture is
          # invalidated, so capture ends right away.
          capture_ended = True
          with self.assertRaises(RuntimeError):  # ASSERT_RAISES_OK=CUDA parity
            graph.capture_end()
        finally:
          # Avoid calling capture_end() a second time on CUDA (which leaves
          # CUDA in cudaErrorIllegalState); only clean up if an earlier
          # assertion failed before capture_end() ran.
          if not capture_ended:
            try:
              graph.capture_end()
            except RuntimeError:
              # Capture may already have been invalidated before cleanup.
              pass
      with self.assertRaises(RuntimeError):  # ASSERT_RAISES_OK=CUDA parity
        graph.replay()

      # Like after a successful capture, reset() is required to capture again.
      with self.stream, self.assertRaises(  # ASSERT_RAISES_OK=CUDA parity
          RuntimeError
      ):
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
      # Signed int bincount and unpinned `.cpu()` raise without invalidating
      # capture on both CUDA and TPU (uint8 bincount differs on CUDA).
      ("bincount", lambda x: x.long().bincount()),
      ("cpu_copy", lambda x: x.cpu()),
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


if __name__ == "__main__":
  absltest.main()
