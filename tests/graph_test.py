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

"""Unit tests for torch.accelerator.Graph on TPU."""

import gc

from absl.testing import absltest
import torch
from torch_tpu._internal.utils import test_utils as utils
from tests import seed_test_utils


@absltest.skipIf(
    utils.get_torch_version() < (2, 12),
    "torch.accelerator.Graph requires PyTorch >= 2.12.",
)
class GraphTest(seed_test_utils.RepeatableTest):
  """Tests for torch.accelerator.Graph capture and replay on TPU."""

  def setUp(self):
    super().setUp()
    self.device = torch.device("tpu", torch.accelerator.current_device_index())
    # Like CUDA graphs, graphs are captured on a non-default stream.
    self.stream = torch.Stream(device=self.device)

  def test_context_manager_capture_and_multiple_replays(self):
    x = torch.tensor([1.0, 2.0, 3.0, 4.0], device="tpu")
    y = torch.zeros_like(x)

    g = torch.accelerator.Graph()
    with self.stream, g:
      z = (x + 2.0) * 3.0
      y.copy_(z)

    # First replay with initial x.
    g.replay()
    utils.assert_close(y.cpu(), torch.tensor([9.0, 12.0, 15.0, 18.0]))
    utils.assert_close(z.cpu(), torch.tensor([9.0, 12.0, 15.0, 18.0]))

    # Mutate x in-place and replay again.
    x.fill_(10.0)
    g.replay()
    utils.assert_close(y.cpu(), torch.tensor([36.0, 36.0, 36.0, 36.0]))
    utils.assert_close(z.cpu(), torch.tensor([36.0, 36.0, 36.0, 36.0]))

    # Mutate x via copy_ from CPU and replay again.
    x.copy_(torch.tensor([-1.0, 0.0, 1.0, 2.0]))
    g.replay()
    utils.assert_close(y.cpu(), torch.tensor([3.0, 6.0, 9.0, 12.0]))

  def test_manual_capture_begin_end_and_inplace_ops(self):
    x = torch.ones((4,), dtype=torch.float32, device="tpu")
    out = torch.zeros((4,), dtype=torch.float32, device="tpu")

    g = torch.accelerator.Graph()
    with self.stream:
      g.capture_begin()
      x.add_(2.0)
      torch.mul(x, 4.0, out=out)
      g.capture_end()

    # Before replay, x should still have its pre-capture value (1.0).
    utils.assert_close(x.cpu(), torch.ones((4,)))

    # First replay: x becomes 1 + 2 = 3, out becomes 3 * 4 = 12.
    g.replay()
    utils.assert_close(x.cpu(), torch.full((4,), 3.0))
    utils.assert_close(out.cpu(), torch.full((4,), 12.0))

    # Second replay: x becomes 3 + 2 = 5, out becomes 5 * 4 = 20.
    g.replay()
    utils.assert_close(x.cpu(), torch.full((4,), 5.0))
    utils.assert_close(out.cpu(), torch.full((4,), 20.0))

  def test_direct_slot_copy_without_compute_ops(self):
    src = torch.tensor([5.0, 6.0, 7.0], device="tpu")
    dst = torch.zeros_like(src)

    g = torch.accelerator.Graph()
    with self.stream, g:
      dst.copy_(src)

    g.replay()
    utils.assert_close(dst.cpu(), torch.tensor([5.0, 6.0, 7.0]))

    src.fill_(42.0)
    g.replay()
    utils.assert_close(dst.cpu(), torch.full((3,), 42.0))

  def test_constant_writes_standalone_and_with_compute(self):
    # Standalone constant write (no non-constant eager ops).
    dst_only = torch.zeros((4,), dtype=torch.float32, device="tpu")
    g_const = torch.accelerator.Graph()
    with self.stream, g_const:
      dst_only.fill_(3.0)

    g_const.replay()
    utils.assert_close(dst_only.cpu(), torch.full((4,), 3.0))
    # Mutating the output eagerly after replay must not corrupt the graph's
    # constant source via auto-donation.
    dst_only.add_(10.0)
    utils.assert_close(dst_only.cpu(), torch.full((4,), 13.0))
    g_const.replay()
    utils.assert_close(dst_only.cpu(), torch.full((4,), 3.0))

    # Standalone `IsConstantOp` writes (`torch.empty` and zero-size tensor),
    # exercising `pending_constants` when there are no non-constant eager ops.
    g_empty = torch.accelerator.Graph()
    with self.stream, g_empty:
      empty_out = torch.empty((4,), dtype=torch.float32, device="tpu")
      zero_out = torch.empty((0,), dtype=torch.float32, device="tpu")

    g_empty.replay()
    self.assertEqual(tuple(empty_out.shape), (4,))
    self.assertEqual(empty_out.dtype, torch.float32)
    self.assertEqual(tuple(zero_out.shape), (0,))
    self.assertEqual(zero_out.numel(), 0)
    empty_out.fill_(9.0)
    g_empty.replay()
    self.assertEqual(tuple(empty_out.cpu().shape), (4,))
    self.assertEqual(tuple(zero_out.cpu().shape), (0,))

    # Constant write combined with compute ops (including `IsConstantOp`
    # `torch.empty` and zero-size tensors).
    x = torch.tensor([1.0, 2.0, 3.0, 4.0], device="tpu")
    dst_mixed = torch.ones((4,), dtype=torch.float32, device="tpu")
    g_mixed = torch.accelerator.Graph()
    with self.stream, g_mixed:
      y = x * 2.0
      dst_mixed.fill_(7.0)
      empty_mixed = torch.empty((4,), dtype=torch.float32, device="tpu")
      zero_mixed = torch.empty((0,), dtype=torch.float32, device="tpu")

    g_mixed.replay()
    utils.assert_close(y.cpu(), torch.tensor([2.0, 4.0, 6.0, 8.0]))
    utils.assert_close(dst_mixed.cpu(), torch.full((4,), 7.0))
    self.assertEqual(tuple(empty_mixed.cpu().shape), (4,))
    self.assertEqual(tuple(zero_mixed.cpu().shape), (0,))
    dst_mixed.zero_()
    x.fill_(5.0)
    g_mixed.replay()
    utils.assert_close(y.cpu(), torch.full((4,), 10.0))
    utils.assert_close(dst_mixed.cpu(), torch.full((4,), 7.0))
    self.assertEqual(tuple(empty_mixed.cpu().shape), (4,))
    self.assertEqual(tuple(zero_mixed.cpu().shape), (0,))

  def test_inplace_view_write_on_preexisting_tensor(self):
    x = torch.tensor([1.0, 2.0, 3.0, 4.0], device="tpu")
    src = torch.tensor([10.0, 20.0], device="tpu")
    dst = torch.tensor([1.0, 2.0, 3.0, 4.0], device="tpu")
    g = torch.accelerator.Graph()
    with self.stream, g:
      x[1:3].add_(5.0)
      dst[1:3].copy_(src)

    g.replay()
    utils.assert_close(x.cpu(), torch.tensor([1.0, 7.0, 8.0, 4.0]))
    utils.assert_close(dst.cpu(), torch.tensor([1.0, 10.0, 20.0, 4.0]))
    src.fill_(99.0)
    g.replay()
    utils.assert_close(x.cpu(), torch.tensor([1.0, 12.0, 13.0, 4.0]))
    utils.assert_close(dst.cpu(), torch.tensor([1.0, 99.0, 99.0, 4.0]))

  def test_reinterpret_view_input_replay(self):
    # Overwrite the input storage through a reinterpreted shape and dtype
    # between capture and replay to exercise ReadStorageInput's view path.
    x = torch.tensor(
        [[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32, device="tpu"
    )
    g = torch.accelerator.Graph()
    with self.stream, g:
      y = x + 1.0

    new_vals = torch.tensor([10.0, 20.0, 30.0, 40.0], dtype=torch.float32)
    x.view(-1).view(torch.int32).copy_(new_vals.view(torch.int32).to("tpu"))
    g.replay()
    utils.assert_close(y.cpu(), torch.tensor([[11.0, 21.0], [31.0, 41.0]]))

  def test_backward_pass_capture_and_replay(self):
    w = torch.tensor([2.0, -3.0, 4.0], device="tpu", requires_grad=True)
    x = torch.tensor([1.0, 2.0, 3.0], device="tpu")

    g = torch.accelerator.Graph()
    with self.stream, g:
      # Like CUDA graph capture, autograd multithreading stays enabled during
      # capture and backward ops record onto the forward capture stream.
      self.assertTrue(torch._C._is_multithreading_enabled())
      if w.grad is not None:
        w.grad.zero_()
      loss = (w * x).sum()
      loss.backward()

    g.replay()
    utils.assert_close(w.grad.cpu(), torch.tensor([1.0, 2.0, 3.0]))

    w.grad.zero_()
    x.copy_(torch.tensor([5.0, 6.0, 7.0]))
    g.replay()
    utils.assert_close(w.grad.cpu(), torch.tensor([5.0, 6.0, 7.0]))

  def test_keep_graph_explicit_instantiate_twice_and_replay(self):
    x = torch.tensor([1.0, 2.0], device="tpu")
    g = torch.accelerator.Graph(keep_graph=True)
    with self.stream, g:
      y = x * 3.0

    g.instantiate()
    g.instantiate()
    g.replay()
    utils.assert_close(y.cpu(), torch.tensor([3.0, 6.0]))

  def test_read_captured_output_before_first_replay(self):
    x = torch.tensor([1.0, 2.0, 3.0], device="tpu")
    g = torch.accelerator.Graph()
    with self.stream, g:
      y = x + 1.0

    # Reading a captured output before the first replay must succeed (cleared
    # buffer contract) without crashing or hanging.
    pre_replay = y.cpu()
    self.assertEqual(pre_replay.shape, (3,))

    g.replay()
    utils.assert_close(y.cpu(), torch.tensor([2.0, 3.0, 4.0]))

  def test_reset_and_pool_sharing(self):
    x = torch.tensor([2.0, 3.0], device="tpu")

    g1 = torch.accelerator.Graph()
    with self.stream, g1:
      y1 = x + 1.0

    self.assertEqual(g1.pool(), (0, 0))

    g2 = torch.accelerator.Graph(pool=(1, 0))
    with self.stream, g2:
      y2 = x * 5.0
    self.assertEqual(g2.pool(), (0, 0))

    g1.replay()
    g2.replay()
    utils.assert_close(y1.cpu(), torch.tensor([3.0, 4.0]))
    utils.assert_close(y2.cpu(), torch.tensor([10.0, 15.0]))

    # Reset g1: previously replayed outputs remain valid, and g1 can recapture.
    g1.reset()
    utils.assert_close(y1.cpu(), torch.tensor([3.0, 4.0]))

    with self.stream, g1:
      y1_new = x - 1.0
    g1.replay()
    utils.assert_close(y1_new.cpu(), torch.tensor([1.0, 2.0]))

  def test_capture_end_on_other_stream_keeps_capture(self):
    x = torch.tensor([1.0, 2.0], device="tpu")
    other_stream = torch.Stream(device=x.device)
    g = torch.accelerator.Graph()
    with self.stream:
      g.capture_begin()
      y = x + 1.0
      with other_stream:
        with self.assertRaises(RuntimeError):  # ASSERT_RAISES_OK=state check
          g.capture_end()
      z = y * 2.0
      g.capture_end()
    g.replay()
    utils.assert_close(z.cpu(), torch.tensor([4.0, 6.0]))

  def test_invalidated_capture_requires_reset_before_recapture(self):
    x = torch.tensor([1.0, 2.0], device="tpu")
    other_graph = torch.accelerator.Graph()
    with self.stream, other_graph:
      _ = x * 3.0

    g = torch.accelerator.Graph()
    with self.stream:
      g.capture_begin()
      _ = x + 1.0
      with self.assertRaises(RuntimeError):  # ASSERT_RAISES_OK=state check
        other_graph.replay()
      with self.assertRaises(RuntimeError):  # ASSERT_RAISES_OK=state check
        g.capture_end()
    with self.assertRaises(RuntimeError):  # ASSERT_RAISES_OK=state check
      g.replay()

    # Like a CUDA graph, reset() is required before capturing again.
    with self.stream:
      with self.assertRaises(RuntimeError):  # ASSERT_RAISES_OK=state check
        g.capture_begin()
    g.reset()
    with self.stream, g:
      y = x + 2.0
    g.replay()
    utils.assert_close(y.cpu(), torch.tensor([3.0, 4.0]))

  def test_streams_report_graph_capture(self):
    x = torch.tensor([1.0, 2.0], device="tpu")
    default_stream = torch.accelerator.current_stream()
    other_stream = torch.Stream(device=self.device)

    g = torch.accelerator.Graph()
    self.assertFalse(self.stream.is_capturing())

    with self.stream:
      g.capture_begin()
      try:
        self.assertTrue(self.stream.is_capturing())
        self.assertTrue(torch.accelerator.current_stream().is_capturing())
        self.assertFalse(default_stream.is_capturing())
        self.assertFalse(other_stream.is_capturing())
        with other_stream:
          self.assertFalse(torch.accelerator.current_stream().is_capturing())
        _ = x + 1.0

        # Like on CUDA, a capture invalidated by an error remains active until
        # capture_end().
        with self.assertRaises(RuntimeError):  # ASSERT_RAISES_OK=state check
          torch.accelerator.synchronize()
        self.assertTrue(self.stream.is_capturing())
        with self.assertRaises(RuntimeError):  # ASSERT_RAISES_OK=state check
          g.capture_end()
      finally:
        g.reset()

    self.assertFalse(self.stream.is_capturing())

  def test_destroying_graph_mid_capture_aborts_capture(self):
    x = torch.tensor([1.0, 2.0], device="tpu")
    g = torch.accelerator.Graph()
    with self.stream:
      g.capture_begin()
      y = x + 1.0
      del g
      gc.collect()
    self.assertFalse(self.stream.is_capturing())
    with self.assertRaises(RuntimeError):  # ASSERT_RAISES_OK=state check
      _ = y.cpu()


if __name__ == "__main__":
  absltest.main()
