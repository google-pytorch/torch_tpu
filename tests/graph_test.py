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
import threading
import warnings

from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch import _higher_order_ops
from torch_tpu._internal import dynamism
from torch_tpu._internal import execution_mode
from torch_tpu._internal import testing as tt_testing
from torch_tpu._internal.utils import test_utils as utils
from tests import seed_test_utils

_LARGE_TENSOR_BYTES = 64 * 1024 * 1024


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
    # Overwrite the input storage through views with different shapes and dtypes
    # between capture and replay to exercise ReadStorageInput's view path.
    x = torch.zeros(4, dtype=torch.float32, device="tpu")
    g = torch.accelerator.Graph()
    with self.stream, g:
      y = x * 2.0

    x.view(2, 2).copy_(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
    g.replay()
    utils.assert_close(y.cpu(), torch.tensor([2.0, 4.0, 6.0, 8.0]))

    x.view(torch.int32).copy_(
        torch.tensor([5.0, 6.0, 7.0, 8.0]).view(torch.int32)
    )
    g.replay()
    utils.assert_close(y.cpu(), torch.tensor([10.0, 12.0, 14.0, 16.0]))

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

  def test_write_after_read_and_tensors_created_in_capture(self):
    x = torch.tensor([1.0, 2.0, 3.0], device="tpu")
    z = torch.tensor([10.0, 20.0, 30.0], device="tpu")

    g = torch.accelerator.Graph()
    with self.stream, g:
      a = torch.full((3,), 4.0, device="tpu")
      y = x + a
      x.copy_(z)

    # First replay: y reads initial x ([1, 2, 3]) + 4 = [5, 6, 7], while x is
    # overwritten with z ([10, 20, 30]).
    g.replay()
    utils.assert_close(a.cpu(), torch.full((3,), 4.0))
    utils.assert_close(y.cpu(), torch.tensor([5.0, 6.0, 7.0]))
    utils.assert_close(x.cpu(), torch.tensor([10.0, 20.0, 30.0]))

    # Second replay: y reads updated x ([10, 20, 30]) + 4 = [14, 24, 34].
    z.fill_(100.0)
    g.replay()
    utils.assert_close(y.cpu(), torch.tensor([14.0, 24.0, 34.0]))
    utils.assert_close(x.cpu(), torch.full((3,), 100.0))

  def test_replay_after_inputs_and_outputs_are_freed(self):
    x = torch.tensor([1.0, 2.0], device="tpu")
    keep = torch.zeros_like(x)
    g = torch.accelerator.Graph()
    with self.stream, g:
      y = x + 1.0
      keep.copy_(y * 2.0)

    # Like a CUDA graph, the graph keeps reading and writing the storages of
    # its inputs and outputs after the user frees them.
    del x, y
    g.replay()
    utils.assert_close(keep.cpu(), torch.tensor([4.0, 6.0]))

  @parameterized.named_parameters(
      dict(testcase_name="small", num_elements=4),
      dict(testcase_name="large", num_elements=_LARGE_TENSOR_BYTES // 4 + 1),
  )
  def test_small_and_large_multi_output_graphs(self, num_elements: int):
    def run_body(inp):
      tmp = inp + 1.0
      y = tmp * 2.0
      return y, tmp + y

    # Verify both small and large (>_LARGE_TENSOR_BYTES float32) multi-output
    # graphs replay correctly when an intermediate (`tmp`) is shared across
    # outputs (`y` and `z`).
    x = torch.ones(num_elements, dtype=torch.float32, device="tpu")
    g = torch.accelerator.Graph()
    with self.stream, g:
      y, z = run_body(x)

    g.replay()
    utils.assert_close(y.cpu(), torch.full((num_elements,), 4.0))
    utils.assert_close(z.cpu(), torch.full((num_elements,), 6.0))

    x.fill_(2.0)
    g.replay()
    utils.assert_close(y.cpu(), torch.full((num_elements,), 6.0))
    utils.assert_close(z.cpu(), torch.full((num_elements,), 9.0))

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

  def test_backward_and_optimizer_step_in_captured_graph(self):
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

    w = w0.clone().to("tpu").requires_grad_()
    opt = torch.optim.SGD([w], lr=0.1)
    static_x = torch.zeros(4, device="tpu")
    static_t = torch.zeros((), device="tpu")
    g = torch.accelerator.Graph()
    with self.stream, g:
      (((w * static_x).sum() - static_t) ** 2).backward()
      opt.step()

    self.assertTrue(torch._C._is_multithreading_enabled())
    utils.assert_close(w.detach().cpu(), w0)
    for x, t in zip(xs, ts, strict=True):
      static_x.copy_(x)
      static_t.copy_(t)
      g.replay()
    utils.assert_close(w.detach().cpu(), w_ref.detach(), rtol=1e-4, atol=1e-4)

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

  @absltest.skipIf(
      utils.get_torch_version() < (2, 15),
      "PyTorch 2.15 generalized"
      " Optimizer._accelerator_graph_capture_health_check from CUDA/XPU to all"
      " accelerators (accelerator is not None). On PyTorch < 2.15 it ignores"
      " TPU graph capture and does not raise RuntimeError when"
      " capturable=False.",
  )
  def test_optimizer_step_capture_requires_capturable(self):
    w = torch.ones(4, device="tpu", requires_grad=True)
    w.sum().backward()
    opt = torch.optim.Adam([w], lr=0.1, capturable=False)
    g = torch.accelerator.Graph()
    with self.stream:
      g.capture_begin()
      try:
        # PyTorch optimizers find out about the capture from
        # `torch.Stream.is_capturing()`.
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=raised by PyTorch
            RuntimeError, "capturable is False"
        ):
          opt.step()
      finally:
        g.reset()

  @parameterized.product(
      fused=(False, True),
      alias_during_capture=(False, True),
  )
  def test_capturable_and_fused_adam_step_replays(
      self, fused: bool, alias_during_capture: bool
  ):
    """Checks replays of a captured Adam step against eager CPU steps.

    Parameterizes fused vs. unfused and alias creation during capture to ensure
    fused Adam does not donate graph inputs shared by aliases, and that tensors
    sharing the parameter buffer when a replay reads it keep its pre-step value.

    Args:
      fused: Whether the TPU optimizer uses the fused implementation, which
        donates the buffers of its arguments.
      alias_during_capture: Whether tensors also share the buffer of the
        parameter during capture.
    """
    gen = torch.Generator().manual_seed(0)
    w0 = torch.randn(4, generator=gen)
    xs = [torch.randn(4, generator=gen) for _ in range(4)]

    def loss_fn(w, x):
      return ((w * x).sum() - 1.0) ** 2

    w_ref = w0.clone().requires_grad_()
    opt_ref = torch.optim.Adam([w_ref], lr=0.1)

    def step_ref(x):
      opt_ref.zero_grad(set_to_none=True)
      loss_fn(w_ref, x).backward()
      opt_ref.step()

    w = w0.to("tpu").requires_grad_()
    opt = torch.optim.Adam([w], lr=0.1, fused=fused, capturable=True)
    static_x = xs[0].to("tpu")
    snapshot_of_w = torch.zeros(4, device="tpu")
    # Like for CUDA graphs, warm up on the capture stream, so that the
    # optimizer state exists before capture.
    with self.stream:
      loss_fn(w, static_x).backward()
      opt.step()
    step_ref(xs[0])

    g = torch.accelerator.Graph()
    with self.stream, g:
      if alias_during_capture:
        snapshot_of_w.copy_(w.detach())
        clone_of_w = w.detach().clone()
      opt.zero_grad(set_to_none=True)
      loss_fn(w, static_x).backward()
      opt.step()

    for x in xs[1:]:
      w_before_step = w_ref.detach().clone()
      step_ref(x)
      static_x.copy_(x)
      # Tensors that share the buffer of `w` when the replay reads it.
      aliases = [
          w.detach().clone(),
          torch.zeros(4, device="tpu").copy_(w.detach()),
      ]
      g.replay()
      if alias_during_capture:
        aliases.extend((snapshot_of_w, clone_of_w))
      for alias in aliases:
        utils.assert_close(alias.cpu(), w_before_step, rtol=1e-4, atol=1e-4)
      utils.assert_close(w.detach().cpu(), w_ref.detach(), rtol=1e-4, atol=1e-4)

  @parameterized.named_parameters(
      dict(
          testcase_name="defer_never",
          mode=execution_mode.EagerMode.DEFER_NEVER,
      ),
      dict(
          testcase_name="defer_never_and_launch_blocking",
          mode=execution_mode.EagerMode.DEFER_NEVER_AND_LAUNCH_BLOCKING,
      ),
      dict(
          testcase_name="defer_and_fuse",
          mode=execution_mode.EagerMode.DEFER_AND_FUSE,
      ),
  )
  def test_capture_and_replay_in_every_eager_mode(
      self, mode: execution_mode.EagerMode
  ):
    with execution_mode.set_eager_mode(mode):
      x = torch.tensor([1.0, 2.0, 3.0], device="tpu")
      y = torch.zeros_like(x)
      g = torch.accelerator.Graph()
      with self.stream, g:
        y.copy_(x * 2.0 + 1.0)

      utils.assert_close(y.cpu(), torch.zeros(3))
      g.replay()
      utils.assert_close(y.cpu(), torch.tensor([3.0, 5.0, 7.0]))
      x.fill_(-1.0)
      g.replay()
      utils.assert_close(y.cpu(), torch.full((3,), -1.0))

  def test_async_assertions_are_not_checked_during_capture(self):
    x = torch.tensor([1.0, -1.0], device="tpu")
    g = torch.accelerator.Graph()
    prev_warn_always = torch.is_warn_always_enabled()
    torch.set_warn_always(True)
    try:
      with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with self.stream, g:
          # Only the replays compute the condition, which is false, and replays
          # do not check assertions (unlike CUDA, which checks them on every
          # replay).
          torch._assert_async((x > 0).all())
          y = x + 1.0
    finally:
      torch.set_warn_always(prev_warn_always)

    self.assertTrue(
        any(
            "torch._assert_async() is not checked while a graph capture is"
            " active"
            in str(w.message)
            for w in caught
        ),
        f"Expected async-assertion capture warning, got: {caught}",
    )
    g.replay()
    utils.assert_close(y.cpu(), torch.tensor([2.0, 0.0]))
    utils.assert_close((x * 2.0).cpu(), torch.tensor([2.0, -2.0]))

  def test_capture_preserves_precision_context_across_scope_exit(self):
    # Verify that capture_begin() and capture_end() can span different Python
    # context scopes and that ops captured inside Precision.HIGHEST retain fp32
    # matmul precision on replay (1.0 + 2**-12 is lost in default bf16 MXU).
    val = 1.0 + 2.0**-12
    a = torch.full((2, 2), val, dtype=torch.float32, device="tpu")
    b = torch.eye(2, dtype=torch.float32, device="tpu")
    g = torch.accelerator.Graph()
    with self.stream:
      try:
        with torch.tpu.precision(torch.tpu.Precision.HIGHEST):
          g.capture_begin()
          y = a @ b
        z = y + 1.0
        g.capture_end()
      except BaseException:
        g.reset()
        raise

    g.replay()
    expected = torch.full((2, 2), val + 1.0, dtype=torch.float32)
    utils.assert_close(z.cpu(), expected, rtol=0.0, atol=1e-6)

  def test_associative_scan_during_capture(self):
    # Tracing the combine function of the scan runs an FX trace during
    # capture, which capture does not record. Use a test-local lambda so the
    # scan body MLIR cache is cold and tracing definitely runs during capture.
    x = torch.tensor([1.0, 2.0, 3.0, 4.0], device="tpu")
    g = torch.accelerator.Graph()
    with self.stream, g:
      y = _higher_order_ops.associative_scan(
          lambda a, b: a + b, x, dim=0, combine_mode="pointwise"
      )

    g.replay()
    utils.assert_close(y.cpu(), torch.tensor([1.0, 3.0, 6.0, 10.0]))
    x.fill_(1.0)
    g.replay()
    utils.assert_close(y.cpu(), torch.tensor([1.0, 2.0, 3.0, 4.0]))

  def test_fx_trace_during_capture_is_not_captured(self):
    x = torch.tensor([1.0, 2.0], device="tpu")
    write_only = torch.tensor([13.0, 14.0], device="tpu")
    untracked = torch.tensor([5.0, 6.0], device="tpu")
    tracked_scalar = torch.tensor(9.0, device="tpu")
    untracked_scalar = torch.tensor(11.0, device="tpu")
    g = torch.accelerator.Graph()
    with self.stream, g:
      y = x + 1.0
      write_only.fill_(7.0)
      tracked_scalar_out = tracked_scalar + 1.0
      empty_captured = torch.empty(0, device=self.device)
      with execution_mode.set_eager_mode(
          execution_mode.EagerMode._INTERNAL_COMPILE_FX_GRAPH
      ):
        # Allocations, copies, .item(), ops, and mark_dynamic on untracked or
        # FX-local storages inside an FX sub-trace bypass the enclosing capture.
        _ = torch.UntypedStorage(16, device=self.device)
        copied = torch.tensor([3.0, 4.0], device="tpu")
        copied_cpu = copied.cpu()
        untracked_cpu = untracked.cpu()
        fx_scalar_item = torch.tensor(7.0, device="tpu").item()
        untracked_scalar_item = untracked_scalar.item()
        fx_dyn = torch.ones(4, device="tpu")
        dynamism.mark_dynamic(fx_dyn, 0, 2, 8)
        fx_dyn_info = dynamism.get_dynamism_info(fx_dyn)
        # Reading, writing, resizing, or marking dynamic a storage already
        # tracked by the enclosing capture fails without invalidating capture.
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=state check
            RuntimeError,
            "cannot use a tensor accessed by a graph capture in progress",
        ):
          _ = x.cpu()
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=state check
            RuntimeError,
            "cannot use a tensor accessed by a graph capture in progress",
        ):
          _ = y.cpu()
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=state check
            RuntimeError,
            "cannot use a tensor accessed by a graph capture in progress",
        ):
          _ = y + 1.0
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=state check
            RuntimeError,
            "cannot use a tensor accessed by a graph capture in progress",
        ):
          _ = write_only + 1.0
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=state check
            RuntimeError,
            "cannot use a tensor accessed by a graph capture in progress",
        ):
          untracked.copy_(x)
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=state check
            RuntimeError,
            "cannot use a tensor accessed by a graph capture in progress",
        ):
          untracked.copy_(y)
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=state check
            RuntimeError,
            "cannot use a tensor accessed by a graph capture in progress",
        ):
          untracked.copy_(write_only)
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=state check
            RuntimeError,
            "cannot use a tensor accessed by a graph capture in progress",
        ):
          _ = tracked_scalar.item()
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=state check
            RuntimeError,
            "cannot use a tensor accessed by a graph capture in progress",
        ):
          x.add_(1.0)
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=state check
            RuntimeError,
            "cannot use a tensor accessed by a graph capture in progress",
        ):
          x.resize_(4)
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=state check
            RuntimeError,
            "cannot use a tensor accessed by a graph capture in progress",
        ):
          y.resize_(4)
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=state check
            RuntimeError,
            "cannot use a tensor accessed by a graph capture in progress",
        ):
          x.copy_(torch.tensor([9.0, 9.0]))
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=state check
            RuntimeError,
            "cannot use a tensor accessed by a graph capture in progress",
        ):
          torch.empty(2).copy_(x)
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=state check
            RuntimeError,
            "cannot use a tensor accessed by a graph capture in progress",
        ):
          empty_captured.copy_(torch.empty(0))
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=state check
            RuntimeError,
            "cannot use a tensor accessed by a graph capture in progress",
        ):
          torch.empty(0).copy_(empty_captured)
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=state check
            RuntimeError,
            "cannot use a tensor accessed by a graph capture in progress",
        ):
          empty_captured.copy_(
              torch.empty(0, dtype=torch.bfloat16, device=self.device)
          )
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=state check
            RuntimeError,
            "cannot use a tensor accessed by a graph capture in progress",
        ):
          torch.empty(0, dtype=torch.bfloat16, device=self.device).copy_(
              empty_captured
          )
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=state check
            RuntimeError,
            "cannot mark a tensor dynamic while capturing a graph",
        ):
          dynamism.mark_dynamic(x, 0, 2, 4)
    utils.assert_close(copied_cpu, torch.tensor([3.0, 4.0]))
    utils.assert_close(copied.cpu(), torch.tensor([3.0, 4.0]))
    utils.assert_close(untracked_cpu, torch.tensor([5.0, 6.0]))
    utils.assert_close(untracked.cpu(), torch.tensor([5.0, 6.0]))
    utils.assert_close(write_only.cpu(), torch.tensor([13.0, 14.0]))
    self.assertEqual(fx_scalar_item, 7.0)
    self.assertEqual(untracked_scalar_item, 11.0)
    self.assertLen(fx_dyn_info, 1)
    self.assertEqual(fx_dyn_info[0].upper_bound, 8)
    g.replay()
    utils.assert_close(y.cpu(), torch.tensor([2.0, 3.0]))
    utils.assert_close(write_only.cpu(), torch.tensor([7.0, 7.0]))
    utils.assert_close(tracked_scalar_out.cpu(), torch.tensor(10.0))

  def test_dynamism_during_capture(self):
    x = torch.ones(4, device="tpu")
    dynamism.mark_dynamic(x, 0, 2, 8)
    unused_dyn = torch.ones(4, device="tpu")
    dynamism.mark_dynamic(unused_dyn, 0, 2, 8)
    static = torch.tensor([1.0, 2.0, 3.0, 4.0], device="tpu")

    g = torch.accelerator.Graph()
    with self.stream, g:
      self.assertEmpty(dynamism.get_dynamism_info(static))
      # Inspecting dynamism before a tensor is read in capture reports its
      # pre-capture dynamic bounds without installing a placeholder.
      unused_info = dynamism.get_dynamism_info(unused_dyn)
      self.assertLen(unused_info, 1)
      self.assertEqual(unused_info[0].upper_bound, 8)
      with execution_mode.set_eager_mode(
          execution_mode.EagerMode._INTERNAL_COMPILE_FX_GRAPH
      ):
        unused_dyn_cpu = unused_dyn.cpu()

      # Reading a tensor with bounded-dynamic dimensions fails closed without
      # invalidating capture, while static ops in the same capture succeed.
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=fail-closed dynamic input
          NotImplementedError,
          "cannot capture a graph over a tensor with a dynamic shape",
      ):
        _ = x + static
      y = static + 1.0
      self.assertEmpty(dynamism.get_dynamism_info(y))
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=state check
          RuntimeError,
          "cannot mark a tensor dynamic while capturing a graph",
      ):
        dynamism.mark_dynamic(static, 0, 2, 8)

    utils.assert_close(unused_dyn_cpu, torch.ones(4))

    # Pre-capture dynamic bounds on `x` remain intact after capture.
    info = dynamism.get_dynamism_info(x)
    self.assertLen(info, 1)
    self.assertEqual(info[0].dimension, 0)
    self.assertEqual(info[0].lower_bound, 2)
    self.assertEqual(info[0].upper_bound, 8)

    g.replay()
    utils.assert_close(y.cpu(), torch.tensor([2.0, 3.0, 4.0, 5.0]))
    static.fill_(10.0)
    g.replay()
    utils.assert_close(y.cpu(), torch.tensor([11.0, 11.0, 11.0, 11.0]))

  @absltest.skipIf(
      not hasattr(torch.autograd.graph, "set_override_stale_capture_stream"),
      "set_override_stale_capture_stream() requires PyTorch >= 2.13.",
  )
  def test_backward_with_accumulate_grad_node_from_warmup(self):
    w = torch.ones(4, device="tpu", requires_grad=True)
    x = torch.full((4,), 2.0, device="tpu")
    # Keeping the autograd graph of the warmup alive keeps the AccumulateGrad
    # node of `w`, which runs on the default stream.
    loss = (w * x).sum()
    loss.backward()
    w.grad = None

    g = torch.accelerator.Graph()
    with self.stream:
      g.capture_begin()
      try:
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=raised by PyTorch
            RuntimeError, "stale reference to the default stream"
        ):
          (w * x).sum().backward()
      finally:
        g.reset()

    torch.autograd.graph.set_override_stale_capture_stream(True)
    try:
      g = torch.accelerator.Graph()
      with self.stream, g:
        (w * x).sum().backward()
    finally:
      torch.autograd.graph.set_override_stale_capture_stream(False)
    g.replay()
    utils.assert_close(w.grad.cpu(), torch.full((4,), 2.0))
    del loss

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

  def test_resize_created_tensor_during_capture(self):
    x = torch.tensor([0.5, -0.5], device=self.device)
    g = torch.accelerator.Graph()
    with self.stream, g:
      created = torch.empty(2, device=self.device)
      created.resize_(4)
      created.fill_(7.0)

      stor_resized = torch.empty(2, device=self.device)
      stor_resized.untyped_storage().resize_(0)
      stor_resized.untyped_storage().resize_(16)
      stor_resized.untyped_storage().resize_(8)
      stor_resized.resize_(2)
      stor_resized.fill_(3.0)

      out_resized = torch.empty(0, device=self.device)
      torch.add(x, 1.0, out=out_resized)
    g.replay()
    utils.assert_close(created.cpu(), torch.full((4,), 7.0))
    utils.assert_close(stor_resized.cpu(), torch.full((2,), 3.0))
    utils.assert_close(out_resized.cpu(), torch.tensor([1.5, 0.5]))

    x.fill_(5.0)
    g.replay()
    utils.assert_close(out_resized.cpu(), torch.full((2,), 6.0))

  def test_two_output_op_out_variant_during_capture(self):
    x = torch.tensor([0.5, -0.5], device=self.device)
    out = torch.empty_like(x)
    buf = torch.empty_like(x)
    g = torch.accelerator.Graph()
    with self.stream, g:
      torch.ops.aten.log_sigmoid_forward(x, output=out, buffer=buf)
    x.copy_(torch.tensor([1.0, -1.0], device=self.device))
    g.replay()
    utils.assert_close(
        out.cpu(), torch.nn.functional.logsigmoid(torch.tensor([1.0, -1.0]))
    )

  def test_shrink_and_same_size_resize_during_capture(self):
    x = torch.tensor([1.0, 2.0, 3.0, 4.0], device=self.device)
    untouched = torch.tensor([5.0, 6.0], device=self.device)
    cow_base = torch.tensor([7.0, 8.0, 9.0, 10.0], device=self.device)
    cow_shrink = torch._lazy_clone(cow_base)
    g = torch.accelerator.Graph()
    with self.stream, g:
      # Resizes that fit within existing storage capacity update only metadata
      # and are allowed on pre-existing tensors (including COW tensors) during
      # capture without polluting capture tracking (matching CUDA).
      x.resize_(2, 2)
      x.resize_(2)
      cow_shrink.resize_(2)
      # A rejected growing resize on a pre-existing tensor must not pollute
      # capture tracking (e.g. a later _lazy_clone must not break capture_end).
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=state check
          RuntimeError,
          "cannot resize a tensor storage created before graph capture",
      ):
        untouched.resize_(4)
      untouched_clone = torch._lazy_clone(untouched)
      y = x + 10.0
    g.replay()
    utils.assert_close(y.cpu(), torch.tensor([11.0, 12.0]))
    utils.assert_close(cow_shrink.cpu(), torch.tensor([7.0, 8.0]))
    utils.assert_close(cow_base.cpu(), torch.tensor([7.0, 8.0, 9.0, 10.0]))
    utils.assert_close(untouched_clone.cpu(), torch.tensor([5.0, 6.0]))

  def test_set_during_capture(self):
    src = torch.tensor([1.0, 2.0, 3.0, 4.0], device=self.device)
    dst = torch.empty(0, device=self.device)
    g = torch.accelerator.Graph()
    with self.stream, g:
      dst.set_(src.untyped_storage(), 0, (4,), (1,))
      out = dst * 2.0
    g.replay()
    utils.assert_close(out.cpu(), torch.tensor([2.0, 4.0, 6.0, 8.0]))

    src.fill_(5.0)
    g.replay()
    utils.assert_close(out.cpu(), torch.full((4,), 10.0))

  def test_cow_eager_inplace_resize_and_partial_view_preserve_clone(self):
    cow_base = torch.tensor([1.0, 2.0], device=self.device)
    lazy = torch._lazy_clone(cow_base)

    # Eager in-place writes materialize COW in O(1) without mutating the
    # original tensor, clearing the materializer for data_ptr/resize_.
    lazy.fill_(9.0)
    self.assertNotEqual(lazy.data_ptr(), 0)
    lazy.resize_(4)
    lazy.fill_(11.0)
    utils.assert_close(cow_base.cpu(), torch.tensor([1.0, 2.0]))
    utils.assert_close(lazy.cpu(), torch.full((4,), 11.0))

    lazy_view = torch._lazy_clone(cow_base)
    lazy_view[:1].copy_(torch.tensor([7.0], device=self.device))
    utils.assert_close(cow_base.cpu(), torch.tensor([1.0, 2.0]))
    utils.assert_close(lazy_view.cpu(), torch.tensor([7.0, 2.0]))

    # Deleting a lazy clone lets subsequent direct in-place writes unwrap the
    # unique COW storage in place while preserving its data address.
    orig_data_ptr = torch._C._data_address(cow_base)
    lazy_deleted = torch._lazy_clone(cow_base)
    del lazy_deleted
    self.assertTrue(torch._C._is_cow_tensor(cow_base))
    cow_base.fill_(5.0)
    self.assertFalse(torch._C._is_cow_tensor(cow_base))
    self.assertEqual(torch._C._data_address(cow_base), orig_data_ptr)
    utils.assert_close(cow_base.cpu(), torch.tensor([5.0, 5.0]))

  def test_cow_materialize_via_data_ptr_preserves_clone(self):
    base = torch.tensor([1.0, 2.0], device=self.device)
    lazy = torch._lazy_clone(base)
    self.assertNotEqual(lazy.data_ptr(), 0)
    self.assertFalse(torch._C._is_cow_tensor(lazy))
    self.assertNotEqual(
        torch._C._data_address(lazy), torch._C._data_address(base)
    )
    lazy.add_(1.0)
    base.mul_(3.0)
    utils.assert_close(lazy.cpu(), torch.tensor([2.0, 3.0]))
    utils.assert_close(base.cpu(), torch.tensor([3.0, 6.0]))

  def test_cow_eager_direct_resize_preserves_clone(self):
    cow_base = torch.tensor([1.0, 2.0], device=self.device)
    lazy_resized = torch._lazy_clone(cow_base)
    lazy_resized.resize_(4)
    self.assertNotEqual(lazy_resized.data_ptr(), 0)
    lazy_resized[2:].fill_(9.0)
    utils.assert_close(cow_base.cpu(), torch.tensor([1.0, 2.0]))
    utils.assert_close(lazy_resized.cpu(), torch.tensor([1.0, 2.0, 9.0, 9.0]))

    lazy_storage = torch._lazy_clone(cow_base)
    lazy_storage.untyped_storage().resize_(16)
    self.assertNotEqual(lazy_storage.data_ptr(), 0)
    lazy_storage.fill_(5.0)
    utils.assert_close(cow_base.cpu(), torch.tensor([1.0, 2.0]))
    utils.assert_close(lazy_storage.cpu(), torch.tensor([5.0, 5.0]))

  def test_cow_eager_fused_sgd_and_foreach_preserve_clone(self):
    param = torch.tensor([1.0, 2.0], device=self.device)
    param_lazy = torch._lazy_clone(param)
    grad = torch.tensor([0.5, 1.0], device=self.device)
    torch._fused_sgd_(
        [param],
        [grad],
        [],
        weight_decay=0.0,
        momentum=0.0,
        lr=1.0,
        dampening=0.0,
        nesterov=False,
        maximize=False,
        is_first_step=True,
    )
    utils.assert_close(param.cpu(), torch.tensor([0.5, 1.0]))
    utils.assert_close(param_lazy.cpu(), torch.tensor([1.0, 2.0]))

    cow_base = torch.tensor([1.0, 2.0], device=self.device)
    other = torch.tensor([3.0, 4.0], device=self.device)
    lazy = torch._lazy_clone(cow_base)
    torch._foreach_add_([other, lazy], 1.0)
    utils.assert_close(other.cpu(), torch.tensor([4.0, 5.0]))
    utils.assert_close(cow_base.cpu(), torch.tensor([1.0, 2.0]))
    utils.assert_close(lazy.cpu(), torch.tensor([2.0, 3.0]))

    # Multi-output dispatch with a COW output followed by an autodonated
    # partial view under DEFER_NEVER must not prematurely execute the stream.
    with torch.tpu.set_eager_mode(torch.tpu.EagerMode.DEFER_NEVER):
      cow_base = torch.tensor([1.0, 2.0], device=self.device)
      lazy = torch._lazy_clone(cow_base)
      view_base = torch.tensor([10.0, 20.0], device=self.device)
      torch._foreach_add_([lazy, view_base[:1]], 1.0)
      utils.assert_close(cow_base.cpu(), torch.tensor([1.0, 2.0]))
      utils.assert_close(lazy.cpu(), torch.tensor([2.0, 3.0]))
      utils.assert_close(view_base.cpu(), torch.tensor([11.0, 20.0]))

  def test_cow_post_capture_replay_preserves_clone(self):
    x = torch.tensor([1.0, 2.0], device=self.device)
    g = torch.accelerator.Graph()
    with self.stream, g:
      out = x + 1.0
    g.replay()
    utils.assert_close(out.cpu(), torch.tensor([2.0, 3.0]))

    lazy_out = torch._lazy_clone(out)
    x.fill_(10.0)
    g.replay()
    utils.assert_close(out.cpu(), torch.tensor([11.0, 11.0]))
    utils.assert_close(lazy_out.cpu(), torch.tensor([2.0, 3.0]))

  def test_default_generator_capture_does_not_poison_init(self):
    tt_testing.reset_default_device_generators()
    try:
      g = torch.accelerator.Graph()
      with self.stream, g:
        with self.assertRaises(RuntimeError):  # ASSERT_RAISES_OK=state check
          torch.tpu.manual_seed(4321)
      # Generator initialization must not be poisoned after capture ends.
      torch.tpu.manual_seed(4321)
    finally:
      tt_testing.reset_default_device_generators()

  def test_other_thread_rejected_during_process_wide_capture(self):
    x = torch.tensor([1.0, 2.0], device=self.device)
    other_error = []

    def worker():
      try:
        _ = x.cpu()
      except RuntimeError as exc:
        other_error.append(exc)

    g = torch.accelerator.Graph()
    with self.stream, g:
      y = x + 1.0
      t = threading.Thread(target=worker, daemon=True)
      t.start()
      t.join(timeout=60)
      self.assertFalse(t.is_alive())

    self.assertLen(other_error, 1)
    g.replay()
    utils.assert_close(y.cpu(), torch.tensor([2.0, 3.0]))


if __name__ == "__main__":
  absltest.main()
