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

import contextlib
import copy
import gc
import itertools
import os
import threading
import warnings

from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch import _higher_order_ops
from torch.fx.experimental.proxy_tensor import make_fx
from torch_tpu._internal import dynamism
from torch_tpu._internal import execution_mode
from torch_tpu._internal import testing as tt_testing
from torch_tpu._internal.compile import compiler
from torch_tpu._internal.device import _device_ops_backend
from torch_tpu._internal.device_utils import annotations as layout_annotations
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

  def _debug_dump(self, graph):
    """Returns the text that graph.debug_dump() writes."""
    dump_path = os.path.join(self.create_tempdir().full_path, "graph.mlir")
    graph.debug_dump(dump_path)
    with open(dump_path, "r", encoding="utf-8") as f:
      return f.read()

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

  def test_partial_view_copy_during_capture(self):
    src = torch.tensor([10.0, 20.0], device="tpu")
    dst = torch.tensor([1.0, 2.0, 3.0, 4.0], device="tpu")
    g = torch.accelerator.Graph()
    with self.stream, g:
      dst[1:3].copy_(src)

    g.replay()
    utils.assert_close(dst.cpu(), torch.tensor([1.0, 10.0, 20.0, 4.0]))
    src.fill_(99.0)
    g.replay()
    utils.assert_close(dst.cpu(), torch.tensor([1.0, 99.0, 99.0, 4.0]))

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

  @parameterized.named_parameters(
      dict(testcase_name="keep_graph", keep_graph=True, debug_mode=False),
      dict(testcase_name="debug_mode", keep_graph=False, debug_mode=True),
  )
  def test_keep_graph_instantiate_and_debug_dump(
      self, keep_graph: bool, debug_mode: bool
  ):
    x = torch.tensor([1.0, 2.0, 3.0, 4.0], device="tpu")

    graph = torch.accelerator.Graph(keep_graph=keep_graph)
    if debug_mode:
      graph.enable_debug_mode()
    with self.stream, graph:
      y = x + 1.0
      z = y * 2.0

    graph.instantiate()
    mlir_text = self._debug_dump(graph)
    self.assertIn("stablehlo.add", mlir_text)
    self.assertIn("stablehlo.multiply", mlir_text)

    graph.replay()
    utils.assert_close(z.cpu(), torch.tensor([4.0, 6.0, 8.0, 10.0]))

  def test_debug_dump_without_keep_graph_or_debug_mode_warns(self):
    x = torch.tensor([1.0, 2.0], device="tpu")
    graph = torch.accelerator.Graph()
    with self.stream, graph:
      y = x + 1.0

    dump_path = os.path.join(
        self.create_tempdir().full_path, "missing_dump.mlir"
    )
    with self.assertWarnsRegex(
        UserWarning, r"before capture_end\(\); no graph dump produced"
    ):
      graph.debug_dump(dump_path)
    self.assertFalse(os.path.exists(dump_path))

    # Calling enable_debug_mode() after capture_end() cannot resurrect stages
    # that were already discarded at capture completion.
    graph.enable_debug_mode()
    with self.assertWarnsRegex(
        UserWarning, r"before capture_end\(\); no graph dump produced"
    ):
      graph.debug_dump(dump_path)
    self.assertFalse(os.path.exists(dump_path))

    graph.replay()
    utils.assert_close(y.cpu(), torch.tensor([2.0, 3.0]))

    # Debug mode persists across reset(), so recapturing retains debug stages.
    graph.reset()
    with self.stream, graph:
      y = x + 2.0
    self.assertIn("stablehlo.add", self._debug_dump(graph))
    graph.replay()
    utils.assert_close(y.cpu(), torch.tensor([3.0, 4.0]))

  @parameterized.named_parameters(
      dict(testcase_name="small_default", num_elements=4, debug_mode=False),
      dict(testcase_name="small_debug", num_elements=4, debug_mode=True),
      dict(
          testcase_name="large_default",
          num_elements=_LARGE_TENSOR_BYTES // 4 + 1,
          debug_mode=False,
      ),
      dict(
          testcase_name="large_debug",
          num_elements=_LARGE_TENSOR_BYTES // 4 + 1,
          debug_mode=True,
      ),
  )
  def test_capture_keeps_full_graph_without_splitting_stages(
      self, num_elements: int, debug_mode: bool
  ):
    def run_body(inp):
      tmp = inp + 1.0
      y = tmp * 2.0
      return y, tmp + y

    # Verify both small and large (>_LARGE_TENSOR_BYTES float32) multi-output
    # graphs stay a single unsplit XLA graph even when an intermediate (`tmp`)
    # is shared across outputs (`y` and `z`).
    x = torch.ones(num_elements, dtype=torch.float32, device="tpu")
    g = torch.accelerator.Graph()
    if debug_mode:
      g.enable_debug_mode()
    with self.stream, g:
      y, z = run_body(x)

    if debug_mode:
      mlir_text = self._debug_dump(g)
      self.assertIn("stablehlo.multiply", mlir_text)
      self.assertNotIn("// -----", mlir_text)
      self.assertNotIn("// Stage ", mlir_text)

    g.replay()
    utils.assert_close(y.cpu(), torch.full((num_elements,), 4.0))
    utils.assert_close(z.cpu(), torch.full((num_elements,), 6.0))

    x.fill_(2.0)
    g.replay()
    utils.assert_close(y.cpu(), torch.full((num_elements,), 6.0))
    utils.assert_close(z.cpu(), torch.full((num_elements,), 9.0))

  def test_instantiate_does_not_change_debug_dump_and_empty_graph_dump(self):
    x = torch.tensor([1.0, 2.0], device="tpu")
    graph = torch.accelerator.Graph(keep_graph=True)
    with self.stream, graph:
      _ = x + 1.0

    dump_before_instantiate = self._debug_dump(graph)
    self.assertIn("stablehlo.add", dump_before_instantiate)
    graph.instantiate()
    self.assertEqual(self._debug_dump(graph), dump_before_instantiate)
    graph.instantiate()
    self.assertEqual(self._debug_dump(graph), dump_before_instantiate)

    empty_graph = torch.accelerator.Graph(keep_graph=True)
    with self.stream, empty_graph:
      pass
    with warnings.catch_warnings():
      warnings.simplefilter("error")
      self.assertEqual(self._debug_dump(empty_graph), "")

  def test_many_rng_ops_in_captured_graph(self):
    # Outside of capture, the state of a generator is materialized every few
    # updates, which would invalidate the capture.
    torch.tpu.manual_seed(1234)
    outs = [torch.empty(8, device="tpu") for _ in range(6)]
    g = torch.accelerator.Graph()
    with self.stream, g:
      for out in outs:
        out.uniform_()

    g.replay()
    first = [out.cpu() for out in outs]
    for a, b in itertools.combinations(first, 2):
      self.assertFalse(torch.equal(a, b))
    g.replay()
    for a, out in zip(first, outs, strict=True):
      self.assertFalse(torch.equal(a, out.cpu()))
    torch.tpu.manual_seed(1234)
    g.replay()
    for a, out in zip(first, outs, strict=True):
      utils.assert_close(out.cpu(), a)

  def test_default_generators_during_capture(self):
    device_idx = torch.accelerator.current_device_index()
    generators = torch.tpu.default_generators

    def has_fx_graph_generator():
      with execution_mode.set_eager_mode(
          execution_mode.EagerMode._INTERNAL_COMPILE_FX_GRAPH
      ):
        try:
          _device_ops_backend.get_default_generator(device_idx)
        except RuntimeError:
          return False
      return True

    had_fx_graph_generator = has_fx_graph_generator()
    torch.tpu.manual_seed(1234)
    out = torch.empty(8, device="tpu")
    g = torch.accelerator.Graph()
    with self.stream, g:
      # Capture does not trace an FX graph, so the default generators remain
      # the eager ones, which capture records the updates of.
      self.assertIs(torch.tpu.default_generators, generators)
      out.uniform_(generator=generators[device_idx])
    # Nor does capture register the generators of FX graphs.
    self.assertEqual(has_fx_graph_generator(), had_fx_graph_generator)

    g.replay()
    sample = out.cpu()
    torch.tpu.manual_seed(1234)
    expected = torch.empty(8, device="tpu").uniform_()
    utils.assert_close(sample, expected.cpu())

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
    pinned = torch.tensor([7.0, 8.0]).pin_memory()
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
        copied_pinned = pinned.to("tpu", non_blocking=True)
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
    pinned.fill_(0.0)
    utils.assert_close(copied_cpu, torch.tensor([3.0, 4.0]))
    utils.assert_close(copied.cpu(), torch.tensor([3.0, 4.0]))
    utils.assert_close(copied_pinned.cpu(), torch.tensor([7.0, 8.0]))
    utils.assert_close(untracked_cpu, torch.tensor([5.0, 6.0]))
    utils.assert_close(untracked.cpu(), torch.tensor([5.0, 6.0]))
    utils.assert_close(write_only.cpu(), torch.tensor([13.0, 14.0]))
    self.assertEqual(fx_scalar_item, 7.0)
    self.assertEqual(untracked_scalar_item, 11.0)
    self.assertLen(fx_dyn_info, 1)
    self.assertEqual(fx_dyn_info[0].upper_bound, 8)
    g.replay()
    utils.assert_close(copied_pinned.cpu(), torch.tensor([7.0, 8.0]))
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
    x = torch.tensor([0.5, -0.5, 2.0], device=self.device)
    values = torch.empty_like(x)
    indices = torch.empty(x.shape, dtype=torch.int64, device=self.device)
    g = torch.accelerator.Graph()
    with self.stream, g:
      torch.sort(x, out=(values, indices))
    x.copy_(torch.tensor([1.0, -2.0, 0.25], device=self.device))
    g.replay()
    expected_values, expected_indices = torch.sort(
        torch.tensor([1.0, -2.0, 0.25])
    )
    utils.assert_close(values.cpu(), expected_values, rtol=0, atol=0)
    utils.assert_close(indices.cpu(), expected_indices, rtol=0, atol=0)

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
    try:
      g = torch.accelerator.Graph()
      with self.stream, g:
        # capture_begin() pre-initializes default generators; reset them during
        # capture to verify uninitialized access does not poison later init.
        tt_testing.reset_default_device_generators()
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

  def test_multi_stream_fork_join_events_and_is_capturing(self):
    x = torch.tensor([1.0, 2.0], device=self.device)
    branch_stream = torch.Stream(device=self.device)
    sync_event = torch.Event(device=self.device)
    self.assertFalse(self.stream.is_capturing())
    self.assertFalse(branch_stream.is_capturing())

    graph = torch.accelerator.Graph()
    with self.stream, graph:
      stem = x + 1.0
      sync_event.record()
      self.assertFalse(branch_stream.is_capturing())
      branch_stream.wait_event(sync_event)
      self.assertTrue(self.stream.is_capturing())
      self.assertTrue(branch_stream.is_capturing())

      left = stem * 2.0
      with branch_stream:
        self.assertTrue(torch.accelerator.current_stream().is_capturing())
        right = stem * 3.0
        # Re-recording the same Event object inside capture overwrites its
        # recorded snapshot cleanly for the join wait.
        sync_event.record(branch_stream)

      self.stream.wait_event(sync_event)
      self.assertTrue(branch_stream.is_capturing())
      out = left + right

    self.assertFalse(self.stream.is_capturing())
    self.assertFalse(branch_stream.is_capturing())

    graph.replay()
    utils.assert_close(out.cpu(), torch.tensor([10.0, 15.0]))
    x.copy_(torch.tensor([3.0, -1.0]))
    graph.replay()
    utils.assert_close(out.cpu(), torch.tensor([20.0, 0.0]))

    # Re-recording outside capture restores normal eager event behavior.
    sync_event.record(self.stream)
    sync_event.synchronize()
    self.assertTrue(sync_event.query())

    # Aborting a forked capture with `reset()` stops capture on all streams.
    aborted = torch.accelerator.Graph()
    with self.stream:
      aborted.capture_begin()
      branch_stream.wait_stream(self.stream)
      with branch_stream:
        _ = x + 2.0
      self.assertTrue(self.stream.is_capturing())
      self.assertTrue(branch_stream.is_capturing())
      aborted.reset()
    self.assertFalse(self.stream.is_capturing())
    self.assertFalse(branch_stream.is_capturing())

  def test_foreign_pool_id_is_ignored(self):
    x = torch.tensor([1.0, 2.0], device=self.device)
    graph = torch.accelerator.Graph(pool=(1, 0))
    with self.stream, graph:
      y = x + 1.0
    self.assertEqual(graph.pool(), (0, 0))
    graph.replay()
    utils.assert_close(y.cpu(), torch.tensor([2.0, 3.0]))

  def test_replay_after_inputs_and_outputs_are_freed(self):
    x = torch.tensor([1.0, 2.0], device=self.device)
    keep = torch.zeros(2, device=self.device)
    graph = torch.accelerator.Graph()
    with self.stream, graph:
      y = x + 1.0
      keep.copy_(y * 2.0)

    # Unlike CUDA, TPU graph capture retains references to pre-capture input
    # storages as well as captured outputs.
    del x, y
    graph.replay()
    utils.assert_close(keep.cpu(), torch.tensor([4.0, 6.0]))

  def test_repeat_interleave_skips_output_size_validation_on_replay(self):
    vals = torch.tensor([1.0, 2.0], device=self.device)
    repeats = torch.tensor([1, 2], device=self.device)

    graph = torch.accelerator.Graph()
    with self.stream, graph:
      out_sized = vals.repeat_interleave(repeats, output_size=3)

    # Unlike CUDA, TPU skips runtime `output_size` validation on replay when the
    # sum of `repeats` differs from `output_size`.
    repeats.copy_(torch.tensor([1, 1], device=self.device))
    graph.replay()
    self.assertEqual(tuple(out_sized.shape), (3,))

  def test_recording_event_during_capture(self):
    x = torch.tensor([1.0, 2.0], device=self.device)
    uncaptured_stream = torch.Stream(device=self.device)
    pre_event = torch.Event(device=self.device)
    pre_event.record(uncaptured_stream)
    g = torch.accelerator.Graph()
    with self.stream, g:
      # Recording an event on the capture stream succeeds, whereas recording on
      # an uncaptured stream raises without invalidating the capture.
      captured_event = torch.Event(device=self.device)
      captured_event.record()
      with uncaptured_stream:
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=capture continues
            RuntimeError,
            "cannot record an event on an uncaptured stream while capturing a"
            " graph",
        ):
          torch.Event(device=self.device).record()
      # Making a non-capturing stream wait on an event must not invalidate
      # capture (the wait check is per stream).
      uncaptured_stream.wait_event(pre_event)
      y = x + 1.0
    g.replay()
    utils.assert_close(y.cpu(), torch.tensor([2.0, 3.0]))

  def test_rng_under_inference_mode(self):
    try:
      with torch.inference_mode():
        tt_testing.reset_default_device_generators()
        local_gen = torch.Generator(device=self.device)
        out_default = torch.empty((16,), device=self.device)
        out_local = torch.empty((16,), device=self.device)
        g = torch.accelerator.Graph()
        with self.stream, g:
          out_default.uniform_()
          out_local.uniform_(generator=local_gen)

      # Updating RNG state outside inference_mode after capture/init under
      # inference_mode must not fail on inference tensor version counters.
      eager_default = torch.rand((16,), device=self.device)
      eager_local = torch.rand((16,), device=self.device, generator=local_gen)
      self.assertEqual(eager_default.shape, (16,))
      self.assertEqual(eager_local.shape, (16,))

      g.replay()
      sample1 = out_default.cpu().clone()
      local1 = out_local.cpu().clone()
      g.replay()
      self.assertFalse(torch.equal(sample1, out_default.cpu()))
      self.assertFalse(torch.equal(local1, out_local.cpu()))
    finally:
      tt_testing.reset_default_device_generators()

  def test_aborted_capture_and_failed_replay_do_not_advance_rng_state(self):
    torch.tpu.manual_seed(1234)
    generator = torch.tpu.default_generators[
        torch.accelerator.current_device_index()
    ]
    expected_next = torch.empty(16, device="tpu").uniform_().cpu()

    torch.tpu.manual_seed(1234)
    offset_before = generator.get_offset()
    g_abort = torch.accelerator.Graph()
    with self.stream:
      g_abort.capture_begin()
      _ = torch.empty(16, device="tpu").uniform_()
      with self.assertRaises(RuntimeError):  # ASSERT_RAISES_OK=invalidates
        torch.accelerator.synchronize()
      with self.assertRaises(RuntimeError):  # ASSERT_RAISES_OK=aborted
        g_abort.capture_end()
    self.assertEqual(generator.get_offset(), offset_before)
    utils.assert_close(
        torch.empty(16, device="tpu").uniform_().cpu(), expected_next
    )

    torch.tpu.manual_seed(1234)
    out = torch.empty(16, device="tpu")
    g_fail = torch.accelerator.Graph()
    with self.stream, g_fail:
      out.uniform_()
    out.resize_(32)
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=verifies atomicity
        RuntimeError, "storage was resized"
    ):
      g_fail.replay()
    self.assertEqual(generator.get_offset(), offset_before)
    utils.assert_close(
        torch.empty(16, device="tpu").uniform_().cpu(), expected_next
    )

  @parameterized.named_parameters(
      ("gru", torch.nn.GRU),
      ("lstm", torch.nn.LSTM),
  )
  def test_gru_and_lstm_with_dropout_in_captured_graph(self, rnn_cls):
    torch.manual_seed(42)
    rnn = rnn_cls(input_size=4, hidden_size=4, num_layers=2, dropout=0.5).to(
        "tpu"
    )
    rnn.train()
    eager_rnn = copy.deepcopy(rnn)
    x = torch.randn(3, 2, 4, device="tpu", requires_grad=True)
    eager_x = x.detach().clone().requires_grad_(True)

    torch.tpu.manual_seed(999)
    g = torch.accelerator.Graph()
    with self.stream, g:
      out, _ = rnn(x)
      loss = out.sum()
      loss.backward()

    torch.tpu.manual_seed(77)
    g.replay()
    out1 = out.detach().cpu().clone()
    grad1 = x.grad.detach().cpu().clone()

    # Second replay advances RNG state and uses fresh dropout masks.
    g.replay()
    out2 = out.detach().cpu().clone()
    grad2 = x.grad.detach().cpu().clone()
    self.assertFalse(torch.equal(out1, out2))
    self.assertFalse(torch.equal(grad1, grad2))

    # Each replay draws the same dropout masks as eager execution from the
    # same initial seed.
    torch.tpu.manual_seed(77)
    eager_out1, _ = eager_rnn(eager_x)
    eager_out1.sum().backward()
    utils.assert_close(out1, eager_out1.detach().cpu())
    utils.assert_close(grad1, eager_x.grad.detach().cpu())

    eager_x.grad = None
    eager_rnn.zero_grad(set_to_none=True)
    eager_out2, _ = eager_rnn(eager_x)
    eager_out2.sum().backward()
    utils.assert_close(out2, eager_out2.detach().cpu())
    utils.assert_close(grad2, eager_x.grad.detach().cpu())

    # Re-seeding reproduces the first replay exactly.
    torch.tpu.manual_seed(77)
    g.replay()
    utils.assert_close(out.detach().cpu(), out1)
    utils.assert_close(x.grad.detach().cpu(), grad1)

  @parameterized.named_parameters(
      ("gru", torch.nn.GRU),
      ("lstm", torch.nn.LSTM),
  )
  def test_gru_and_lstm_forward_capture_with_eager_backward(self, rnn_cls):
    torch.manual_seed(42)
    rnn = rnn_cls(input_size=4, hidden_size=4, num_layers=2, dropout=0.5).to(
        "tpu"
    )
    rnn.train()
    eager_rnn = copy.deepcopy(rnn)
    x = torch.randn(3, 2, 4, device="tpu", requires_grad=True)
    eager_x = x.detach().clone().requires_grad_(True)

    torch.tpu.manual_seed(999)
    g = torch.accelerator.Graph()
    with self.stream, g:
      out, _ = rnn(x)

    torch.tpu.manual_seed(77)
    g.replay()
    out1 = out.detach().cpu().clone()
    # Advance the default generator between forward replay and eager backward so
    # backward would read the wrong dropout mask if it aliased the live state.
    _ = torch.rand(64, device="tpu")
    out.sum().backward(retain_graph=True)
    grad1 = x.grad.detach().cpu().clone()

    x.grad = None
    rnn.zero_grad(set_to_none=True)
    g.replay()
    out2 = out.detach().cpu().clone()
    _ = torch.rand(64, device="tpu")
    out.sum().backward()
    grad2 = x.grad.detach().cpu().clone()
    self.assertFalse(torch.equal(out1, out2))
    self.assertFalse(torch.equal(grad1, grad2))

    # Each replay's eager backward uses the pre-advance RNG snapshot captured
    # during that forward replay, matching eager execution.
    torch.tpu.manual_seed(77)
    eager_out1, _ = eager_rnn(eager_x)
    eager_out1.sum().backward()
    utils.assert_close(out1, eager_out1.detach().cpu())
    utils.assert_close(grad1, eager_x.grad.detach().cpu())
    # Match the extra draw after replay 1 so forward 2 starts from the same
    # RNG state.
    _ = torch.rand(64, device="tpu")

    eager_x.grad = None
    eager_rnn.zero_grad(set_to_none=True)
    eager_out2, _ = eager_rnn(eager_x)
    eager_out2.sum().backward()
    utils.assert_close(out2, eager_out2.detach().cpu())
    utils.assert_close(grad2, eager_x.grad.detach().cpu())

  def test_non_blocking_copy_from_pinned_cpu_tensor_during_capture(self):
    # Copy-only graph (no compute stages): StorageWrite resolves directly to
    # HostInput.
    host_only = torch.tensor([1.0, 2.0, 3.0, 4.0]).pin_memory()
    dst_only = torch.zeros(4, device="tpu")
    g_copy_only = torch.accelerator.Graph()
    with self.stream, g_copy_only:
      dst_only.copy_(host_only, non_blocking=True)
    host_only.copy_(torch.tensor([5.0, 6.0, 7.0, 8.0]))
    g_copy_only.replay()
    utils.assert_close(dst_only.cpu(), torch.tensor([5.0, 6.0, 7.0, 8.0]))

    # Non-contiguous TPU destination, bool (PRED) host input, and deferred
    # stream-wait transfer retaining pinned memory until completion.
    host = torch.ones(4).pin_memory()
    bool_host = torch.tensor([True, False, True, False]).pin_memory()
    strided_dst = torch.zeros(8, device="tpu")
    bool_dst = torch.zeros(4, dtype=torch.bool, device="tpu")

    g = torch.accelerator.Graph()
    with self.stream, g:
      strided_dst[::2].copy_(host, non_blocking=True)
      bool_dst.copy_(bool_host, non_blocking=True)
      y = strided_dst * 2.0

    work_stream = torch.Stream(device=self.device)
    replay_stream = torch.Stream(device=self.device)
    event = torch.Event(device="tpu")
    with work_stream:
      pending = torch.ones(1024, device="tpu") + 1.0
      event.record()
    host.fill_(9.0)
    bool_host.copy_(torch.tensor([False, True, False, True]))
    with replay_stream:
      replay_stream.wait_event(event)
      g.replay()
    torch.accelerator.current_stream().wait_stream(replay_stream)
    self.assertEqual(pending[0].item(), 2.0)
    utils.assert_close(
        strided_dst.cpu(),
        torch.tensor([9.0, 0.0, 9.0, 0.0, 9.0, 0.0, 9.0, 0.0]),
    )
    utils.assert_close(
        y.cpu(), torch.tensor([18.0, 0.0, 18.0, 0.0, 18.0, 0.0, 18.0, 0.0])
    )
    self.assertEqual(bool_dst.cpu().tolist(), [False, True, False, True])

    # Sub-byte dtypes such as float4_e2m1fn_x2 pack two elements per byte on
    # the host, whereas their device layout is unpacked.
    fp4_host = (
        torch.zeros(2, 4, dtype=torch.uint8)
        .pin_memory()
        .view(torch.float4_e2m1fn_x2)
    )
    fp4_x = torch.empty(2, 4, dtype=torch.float4_e2m1fn_x2, device="tpu")
    g_fp4 = torch.accelerator.Graph()
    with self.stream, g_fp4:
      fp4_x.copy_(fp4_host, non_blocking=True)
    fp4_host.view(torch.uint8).fill_(0x21)
    g_fp4.replay()
    utils.assert_close(fp4_x.cpu(), fp4_host)

  def test_host_input_preserves_capture_layout_context(self):
    # Capturing a 1D host copy outside LayoutContext must ignore an ambient 2D
    # LayoutContext at replay time.
    host_1d = torch.ones(4).pin_memory()
    dst_1d = torch.zeros(4, device="tpu")
    g_default = torch.accelerator.Graph()
    with self.stream, g_default:
      dst_1d.copy_(host_1d, non_blocking=True)
      out_1d = dst_1d + 1.0
    host_1d.fill_(3.0)
    col_major_2d = layout_annotations.TpuLayout(minor_to_major=[0, 1])
    with layout_annotations.LayoutContext(col_major_2d):
      g_default.replay()
    utils.assert_close(out_1d.cpu(), torch.full((4,), 4.0))

    # Capturing inside a custom LayoutContext preserves that layout on replay
    # even outside the context, and copying into a tensor with a non-default
    # layout preserves the destination's layout without a LayoutContext —
    # including on the pending RunAfter path (after wait_event) and for lazy
    # conj/neg pinned views.
    host_2d = torch.arange(6, dtype=torch.float32).reshape(2, 3).pin_memory()
    host_2d_complex = torch.tensor(
        [
            [1.0 + 2.0j, 3.0 - 4.0j, 5.0 + 6.0j],
            [-1.0 + 1.0j, 2.0 - 3.0j, 4.0 + 0.5j],
        ],
        dtype=torch.complex64,
    ).pin_memory()
    dst_ctx = torch.zeros(2, 3, device="tpu")
    dst_ctx_neg = torch.zeros(2, 3, device="tpu")
    dst_ctx_conj = torch.zeros(2, 3, dtype=torch.complex64, device="tpu")
    with layout_annotations.LayoutContext(col_major_2d):
      dst_existing = torch.zeros(2, 3).to("tpu")
      dst_existing_neg = torch.zeros(2, 3).to("tpu")
      dst_existing_conj = torch.zeros(2, 3, dtype=torch.complex64).to("tpu")
      g_ctx = torch.accelerator.Graph()
      with self.stream, g_ctx:
        dst_ctx.copy_(host_2d, non_blocking=True)
        dst_ctx_neg.copy_(torch._neg_view(host_2d), non_blocking=True)
        dst_ctx_conj.copy_(host_2d_complex.conj(), non_blocking=True)
    g_existing = torch.accelerator.Graph()
    with self.stream, g_existing:
      dst_existing.copy_(host_2d, non_blocking=True)
      dst_existing_neg.copy_(torch._neg_view(host_2d), non_blocking=True)
      dst_existing_conj.copy_(host_2d_complex.conj(), non_blocking=True)

    # Exercise the pending HostToDeviceTransfer::RunAfter path by making the
    # replay stream wait on an active event from another stream.
    other_stream = torch.Stream(device=self.device)
    big = torch.ones((512, 512), device=self.device)
    ev = torch.Event(device=self.device)
    with other_stream:
      _ = big @ big
      ev.record(other_stream)
    host_2d.fill_(5.0)
    with self.stream:
      self.stream.wait_event(ev)
      g_ctx.replay()
      g_existing.replay()
      after_compute = dst_ctx + 1.0
      dst_ctx.copy_(torch.full((2, 3), 7.0))
    torch.accelerator.synchronize()
    for tensor in (
        dst_ctx,
        dst_ctx_neg,
        dst_ctx_conj,
        dst_existing,
        dst_existing_neg,
        dst_existing_conj,
    ):
      self.assertEqual(
          layout_annotations.get_device_layout_if_materialized(tensor)[0],
          [0, 1],
      )
    utils.assert_close(after_compute.cpu(), torch.full((2, 3), 6.0))
    utils.assert_close(dst_ctx.cpu(), torch.full((2, 3), 7.0))
    utils.assert_close(dst_ctx_neg.cpu(), torch.full((2, 3), -5.0))
    utils.assert_close(dst_ctx_conj.cpu(), host_2d_complex.conj())
    utils.assert_close(dst_existing.cpu(), torch.full((2, 3), 5.0))
    utils.assert_close(dst_existing_neg.cpu(), torch.full((2, 3), -5.0))
    utils.assert_close(dst_existing_conj.cpu(), host_2d_complex.conj())

  def test_non_blocking_copy_to_pinned_cpu_during_capture_raises(self):
    x = torch.ones(4, device="tpu")
    pinned = torch.zeros(4).pin_memory()
    g = torch.accelerator.Graph()
    with self.stream, g:
      # Unlike on CUDA, non-blocking copies to pinned CPU tensors are not
      # supported and raise without invalidating the capture.
      non_blocking_copies_to_pinned = (
          ("copy_", lambda: pinned.copy_(x, non_blocking=True)),
          ("to", lambda: x.to("cpu", non_blocking=True)),
      )
      for name, copy_fn in non_blocking_copies_to_pinned:
        with self.subTest(name):
          with self.assertRaisesRegex(  # ASSERT_RAISES_OK=capture continues
              RuntimeError,
              "copying a TPU tensor to a pinned CPU tensor without blocking"
              " while capturing a graph is not supported",
          ):
            copy_fn()
      y = x + 1.0
    g.replay()
    utils.assert_close(y.cpu(), torch.full((4,), 2.0))

  def test_debug_check_ops_during_capture(self):
    vals = torch.tensor([1.0, 2.0, 3.0, 4.0], device="tpu")
    idx = torch.tensor([0, 2, 1], device="tpu", dtype=torch.int64)
    dst = torch.zeros(4, device="tpu")
    mask = torch.tensor([True, False, True, False], device="tpu")
    src = torch.tensor([9.0, 8.0], device="tpu")
    probs = torch.full((64,), 0.5, device="tpu")

    g = torch.accelerator.Graph()
    with execution_mode.set_eager_mode(
        execution_mode.EagerMode.DEFER_NEVER_AND_LAUNCH_BLOCKING
    ):
      with self.stream, g:
        taken = torch.take(vals, idx)
        hist = torch.histc(vals, bins=4, min=0.0, max=0.0)
        dst.masked_scatter_(mask, src)
        bern = torch.bernoulli(probs)

    torch.tpu.manual_seed(123)
    g.replay()
    utils.assert_close(taken.cpu(), torch.tensor([1.0, 3.0, 2.0]))
    utils.assert_close(hist.cpu(), torch.tensor([1.0, 1.0, 1.0, 1.0]))
    utils.assert_close(dst.cpu(), torch.tensor([9.0, 0.0, 8.0, 0.0]))
    self.assertEqual(bern.shape, (64,))
    bern1 = bern.cpu().clone()
    g.replay()
    self.assertFalse(torch.equal(bern1, bern.cpu()))
    torch.tpu.manual_seed(123)
    g.replay()
    self.assertTrue(torch.equal(bern1, bern.cpu()))

  def test_tpu_stream_query_outside_capture(self):
    s = torch.tpu.Stream(device=self.device)
    self.assertTrue(s.query())

  def test_assert_async_false_at_replay_and_mismatched_equal(self):
    x = torch.ones(2, device="tpu")
    a = torch.ones(2, device="tpu")
    b = torch.ones(3, device="tpu")
    g = torch.accelerator.Graph()
    with self.stream, g:
      torch._assert_async((x > 0).all())
      y = x + 3.0
      # Shape-mismatched torch.equal returns False without materializing.
      self.assertFalse(torch.equal(a, b))

    # Flipping x to negative would fail an eager assertion, but replays skip
    # async assertions cleanly.
    x.fill_(-1.0)
    g.replay()
    utils.assert_close(y.cpu(), torch.full((2,), 2.0))

  def test_failed_replay_validation_leaves_tensors_unchanged(self):
    host = torch.tensor([1.0, 2.0]).pin_memory()
    x_host = torch.zeros(2, device="tpu")
    x_out = torch.tensor([1.0, 2.0], device="tpu")
    y = torch.zeros(2, device="tpu")

    g = torch.accelerator.Graph()
    with self.stream, g:
      x_host.copy_(host, non_blocking=True)
      torch.add(x_out, 1.0, out=y)

    # Resize output `y` so write-target validation fails after every input
    # (including `host`) has been validated.
    host.fill_(42.0)
    y.resize_(4)
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=verifies atomicity
        RuntimeError, "output tensor storage was resized"
    ):
      g.replay()
    utils.assert_close(x_host.cpu(), torch.zeros(2))

  def test_capture_created_tensor_holding_host_input(self):
    host = torch.tensor([1.0, 2.0]).pin_memory()
    g = torch.accelerator.Graph()
    with self.stream, g:
      w = host.to("tpu", non_blocking=True)
    # Readable (empty fill) before the first replay, not poisoned.
    self.assertEqual(tuple(w.cpu().shape), (2,))
    host.fill_(5.0)
    g.replay()
    utils.assert_close(w.cpu(), torch.tensor([5.0, 5.0]))

  def test_host_input_slice_lifetime_conj_and_neg(self):
    # Pinned slice with storage_offset > 0 and dropped Python host handle.
    base = torch.arange(8, dtype=torch.float32).pin_memory()
    sliced = base[2:6]
    out_slice = torch.zeros(4, device="tpu")
    out_dropped = torch.zeros(2, device="tpu")
    pinned_temp = torch.tensor([9.0, 10.0]).pin_memory()

    # Lazy conj and neg views of pinned CPU tensors.
    pinned_complex = torch.tensor(
        [1.0 + 2.0j, 3.0 - 4.0j], dtype=torch.complex64
    ).pin_memory()
    out_complex = torch.zeros(2, dtype=torch.complex64, device="tpu")
    pinned_neg = torch.tensor([2.0, -5.0]).pin_memory()
    out_neg = torch.zeros(2, device="tpu")

    g = torch.accelerator.Graph()
    with self.stream, g:
      out_slice.copy_(sliced, non_blocking=True)
      out_dropped.copy_(pinned_temp, non_blocking=True)
      out_complex.copy_(pinned_complex.conj(), non_blocking=True)
      out_neg.copy_(torch._neg_view(pinned_neg), non_blocking=True)

    del pinned_temp, sliced
    gc.collect()
    base[2:6].copy_(torch.tensor([11.0, 12.0, 13.0, 14.0]))
    pinned_complex.copy_(torch.tensor([5.0 + 6.0j, -7.0 + 8.0j]))
    pinned_neg.copy_(torch.tensor([-3.0, 8.0]))

    g.replay()
    utils.assert_close(out_slice.cpu(), torch.tensor([11.0, 12.0, 13.0, 14.0]))
    utils.assert_close(out_dropped.cpu(), torch.tensor([9.0, 10.0]))
    utils.assert_close(
        out_complex.cpu(),
        torch.tensor([5.0 - 6.0j, -7.0 - 8.0j], dtype=torch.complex64),
    )
    utils.assert_close(out_neg.cpu(), torch.tensor([3.0, -8.0]))

  def test_copy_shape_mismatch_higher_rank_src_does_not_invalidate_capture(
      self,
  ):
    tpu_2d = torch.ones((2, 4), device=self.device)
    pinned_1d = torch.zeros(4).pin_memory()
    pinned_2d = torch.zeros((2, 2)).pin_memory()
    tpu_empty_1d = torch.empty(0, device=self.device)
    cpu_empty_2d = torch.empty(2, 0)
    x = torch.tensor([1.0, 2.0], device=self.device)

    g = torch.accelerator.Graph()
    with self.stream, g:
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=verifies broadcast check
          RuntimeError, "doesn't match the broadcast shape"
      ):
        x.copy_(pinned_2d, non_blocking=True)
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=verifies broadcast check
          RuntimeError, "doesn't match the broadcast shape"
      ):
        pinned_1d.copy_(tpu_2d)
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=verifies broadcast check
          RuntimeError, "doesn't match the broadcast shape"
      ):
        tpu_empty_1d.copy_(cpu_empty_2d)
      y = x + 1.0
    g.replay()
    utils.assert_close(y.cpu(), torch.tensor([2.0, 3.0]))

  def test_torch_compile_inside_graph_capture(self):
    @torch.compile(backend="tpu", fullgraph=True)
    def compiled_affine(a, b):
      return a * 2.0 + b

    @torch.compile(backend="tpu", fullgraph=True)
    def compiled_with_mutation(buf):
      buf.add_(1.0)
      return buf * 2.0

    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device="tpu")
    bias = torch.tensor([[0.5, 1.5], [2.5, 3.5]], device="tpu")
    acc = torch.zeros((4,), device="tpu")
    donor_in = torch.tensor([2.0, 5.0], device="tpu")
    donated_exec = compiler.StaticCompiler()(
        make_fx(lambda t: t * 3.0)(donor_in),
        [donor_in],
        donated_inputs=[0],
    )
    # Warm up compiled functions prior to capture.
    _ = compiled_affine(x.t(), bias)
    _ = compiled_with_mutation(acc)
    acc.zero_()
    torch.accelerator.synchronize()

    g = torch.accelerator.Graph(keep_graph=True)
    with self.stream, g:
      pre = x + 1.0
      # Passes a transposed view of an eager intermediate and a created constant
      # into a precompiled torch.compile executable, followed by eager epilogue
      # ops that also read `pre` across the precompiled boundary.
      mid = compiled_affine(
          pre.t(), torch.ones((2, 2), dtype=torch.float32, device="tpu")
      )
      out = mid + pre + bias
      mutated_out = compiled_with_mutation(acc)
      donated_out = donated_exec(donor_in)

    dump_text = self._debug_dump(g)
    self.assertIn("// Precompiled executable:", dump_text)
    self.assertIn("\n// -----\n// Stage 1 of ", dump_text)

    g.replay()
    expected_pre = torch.tensor([[2.0, 3.0], [4.0, 5.0]])
    expected_out = (expected_pre.t() * 2.0 + 1.0) + expected_pre + bias.cpu()
    utils.assert_close(out.cpu(), expected_out)
    utils.assert_close(acc.cpu(), torch.ones(4))
    utils.assert_close(mutated_out.cpu(), torch.full((4,), 2.0))
    utils.assert_close(donated_out.cpu(), torch.tensor([6.0, 15.0]))
    utils.assert_close(donor_in.cpu(), torch.tensor([2.0, 5.0]))

    x.copy_(torch.tensor([[2.0, -1.0], [0.0, 3.0]]))
    donor_in.copy_(torch.tensor([4.0, -3.0]))
    g.replay()
    expected_pre2 = torch.tensor([[3.0, 0.0], [1.0, 4.0]])
    expected_out2 = (expected_pre2.t() * 2.0 + 1.0) + expected_pre2 + bias.cpu()
    utils.assert_close(out.cpu(), expected_out2)
    utils.assert_close(acc.cpu(), torch.full((4,), 2.0))
    utils.assert_close(mutated_out.cpu(), torch.full((4,), 4.0))
    utils.assert_close(donated_out.cpu(), torch.tensor([12.0, -9.0]))
    utils.assert_close(donor_in.cpu(), torch.tensor([4.0, -3.0]))

  def test_torch_compile_capture_pinned_and_duplicate_inputs(self):
    @torch.compile(backend="tpu", fullgraph=True)
    def compiled_multi(a, b):
      s = a + b
      d = a * 3.0
      return s, d, s.view(-1)

    warm_x = torch.ones((2, 2), device="tpu")
    _ = compiled_multi(warm_x, warm_x)
    torch.accelerator.synchronize()

    # Pinned HostInput -> precompiled executable, duplicate inputs, and
    # multi-output with aliased view, discarded output, and external write.
    host_in = torch.tensor([[1.0, 2.0], [3.0, 4.0]]).pin_memory()
    tpu_in = torch.zeros((2, 2), device="tpu")
    ext_out = torch.zeros((4,), device="tpu")

    g = torch.accelerator.Graph()
    with self.stream, g:
      tpu_in.copy_(host_in, non_blocking=True)
      sum_out, _discarded, flat_alias = compiled_multi(tpu_in, tpu_in)
      eager_from_compiled = sum_out + 10.0
      ext_out.copy_(flat_alias)

    host_in.copy_(torch.tensor([[2.0, 3.0], [4.0, 5.0]]))
    g.replay()
    utils.assert_close(
        eager_from_compiled.cpu(), torch.tensor([[14.0, 16.0], [18.0, 20.0]])
    )
    utils.assert_close(ext_out.cpu(), torch.tensor([4.0, 6.0, 8.0, 10.0]))

  def test_torch_compile_capture_dynamic(self):
    @torch.compile(backend="tpu", fullgraph=True)
    def compiled_dynamic(t):
      return t * 2.0 + 1.0

    # Warm up with torch._dynamo.mark_dynamic bounds.
    warm_dyn = torch.ones((4,), device="tpu")
    torch._dynamo.mark_dynamic(warm_dyn, 0, min=2, max=8)
    _ = compiled_dynamic(warm_dyn)
    torch.accelerator.synchronize()

    dyn_in = torch.tensor([1.0, 2.0, 3.0, 4.0], device="tpu")
    g = torch.accelerator.Graph()
    with self.stream, g:
      dyn_out = compiled_dynamic(dyn_in)
      dyn_plus_one = dyn_out + 1.0

    dyn_in.copy_(torch.tensor([3.0, -1.0, 0.0, 2.0]))
    g.replay()
    utils.assert_close(dyn_out.cpu(), torch.tensor([7.0, -1.0, 1.0, 5.0]))
    utils.assert_close(dyn_plus_one.cpu(), torch.tensor([8.0, 0.0, 2.0, 6.0]))

    dyn_in.copy_(torch.tensor([-2.0, 4.0, 1.5, -0.5]))
    g.replay()
    utils.assert_close(dyn_out.cpu(), torch.tensor([-3.0, 9.0, 4.0, 0.0]))
    utils.assert_close(dyn_plus_one.cpu(), torch.tensor([-2.0, 10.0, 5.0, 1.0]))

  def test_torch_compile_capture_aborted_poisons_outputs(self):
    @torch.compile(backend="tpu", fullgraph=True)
    def compiled_dynamic(t):
      return t * 2.0 + 1.0

    warm_dyn = torch.ones((4,), device="tpu")
    torch._dynamo.mark_dynamic(warm_dyn, 0, min=2, max=8)
    _ = compiled_dynamic(warm_dyn)
    torch.accelerator.synchronize()

    dyn_in = torch.tensor([1.0, 2.0, 3.0, 4.0], device="tpu")
    # Aborted capture containing a precompiled executable poisons its output
    # with the aborted-capture error rather than leaving it permanently stuck.
    g_abort = torch.accelerator.Graph()
    with self.stream:
      g_abort.capture_begin()
      aborted_out = compiled_dynamic(dyn_in)
      with self.assertRaises(RuntimeError):  # ASSERT_RAISES_OK=invalidates
        torch.accelerator.synchronize()
      with self.assertRaises(RuntimeError):  # ASSERT_RAISES_OK=aborted
        g_abort.capture_end()
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=aborted output poisoned
        RuntimeError,
        "cannot use a tensor created during an aborted graph capture",
    ):
      _ = aborted_out.cpu()

  def test_get_device_layout_if_materialized_during_capture(self):
    col_major_2d = layout_annotations.TpuLayout(minor_to_major=[0, 1])
    with layout_annotations.LayoutContext(col_major_2d):
      untouched = torch.arange(6, dtype=torch.float32).reshape(2, 3).to("tpu")
      tracked = torch.arange(6, dtype=torch.float32).reshape(2, 3).to("tpu")
      unmaterialized_empty = torch.empty(
          (2, 3), dtype=torch.float32, device="tpu"
      )
    default_h2d = torch.arange(6, dtype=torch.float32).reshape(2, 3).to("tpu")
    eager_materialized = default_h2d + 2.0
    torch.accelerator.synchronize()
    self.assertEqual(
        torch.tpu.get_device_layout_if_materialized(untouched)[0], [0, 1]
    )
    expected_default_h2d_layout = torch.tpu.get_device_layout_if_materialized(
        default_h2d
    )
    self.assertIsNotNone(expected_default_h2d_layout)
    expected_eager_layout = torch.tpu.get_device_layout_if_materialized(
        eager_materialized
    )
    self.assertIsNotNone(expected_eager_layout)
    self.assertIsNone(
        torch.tpu.get_device_layout_if_materialized(unmaterialized_empty)
    )

    @torch.compile(backend="tpu", fullgraph=True)
    def compiled_scale(t):
      return t * 2.0

    warm = torch.ones((4,), device="tpu")
    warm_out = compiled_scale(warm)
    torch.accelerator.synchronize()
    expected_compiled_layout = torch.tpu.get_device_layout_if_materialized(
        warm_out
    )
    self.assertIsNotNone(expected_compiled_layout)
    default_in = torch.ones((4,), device="tpu")

    g = torch.accelerator.Graph()
    with self.stream, g:
      # Untouched pre-capture tensors keep returning their materialized layout.
      untouched_layout = torch.tpu.get_device_layout_if_materialized(untouched)
      # Reading pre-capture tensors installs capture placeholders; querying
      # them during capture resolves their pre-capture buffer layout without
      # awaiting the placeholder or throwing.
      tracked_out = tracked + 1.0
      tracked_layout = torch.tpu.get_device_layout_if_materialized(tracked)
      default_h2d_out = default_h2d + 1.0
      default_h2d_layout = torch.tpu.get_device_layout_if_materialized(
          default_h2d
      )
      eager_out = eager_materialized + 1.0
      eager_layout = torch.tpu.get_device_layout_if_materialized(
          eager_materialized
      )
      # An unmaterialized pre-capture deferred tensor (even created under a
      # LayoutContext) stays None after capture installs a placeholder for it.
      _ = unmaterialized_empty * 0.0
      unmaterialized_empty_layout = torch.tpu.get_device_layout_if_materialized(
          unmaterialized_empty
      )
      # Unmaterialized deferred eager outputs still return None.
      deferred_layout = torch.tpu.get_device_layout_if_materialized(tracked_out)
      # Captured precompiled outputs report their compiled layout without
      # awaiting or throwing.
      compiled_out = compiled_scale(default_in)
      compiled_layout = torch.tpu.get_device_layout_if_materialized(
          compiled_out
      )

    self.assertIsNotNone(untouched_layout)
    self.assertEqual(untouched_layout[0], [0, 1])
    self.assertIsNotNone(tracked_layout)
    self.assertEqual(tracked_layout[0], [0, 1])
    self.assertEqual(default_h2d_layout, expected_default_h2d_layout)
    self.assertEqual(eager_layout, expected_eager_layout)
    self.assertIsNone(unmaterialized_empty_layout)
    self.assertIsNone(deferred_layout)
    self.assertEqual(compiled_layout, expected_compiled_layout)
    g.replay()
    utils.assert_close(
        tracked_out.cpu(),
        torch.arange(6, dtype=torch.float32).reshape(2, 3) + 1.0,
    )
    utils.assert_close(
        default_h2d_out.cpu(),
        torch.arange(6, dtype=torch.float32).reshape(2, 3) + 1.0,
    )
    utils.assert_close(
        eager_out.cpu(),
        torch.arange(6, dtype=torch.float32).reshape(2, 3) + 3.0,
    )
    utils.assert_close(compiled_out.cpu(), torch.full((4,), 2.0))

  def test_normal_tensor_std_during_capture(self):
    mean = torch.zeros(8, device="tpu")
    std = torch.full((8,), 2.0, device="tpu")

    g = torch.accelerator.Graph()
    with self.stream, g:
      sample = torch.normal(mean, std)
      sample_scalar_mean = torch.normal(1.5, std)

    torch.tpu.manual_seed(456)
    g.replay()
    self.assertEqual(sample.shape, (8,))
    self.assertEqual(sample_scalar_mean.shape, (8,))
    sample1 = sample.cpu().clone()
    scalar_mean1 = sample_scalar_mean.cpu().clone()
    g.replay()
    self.assertFalse(torch.equal(sample1, sample.cpu()))
    self.assertFalse(torch.equal(scalar_mean1, sample_scalar_mean.cpu()))
    torch.tpu.manual_seed(456)
    g.replay()
    self.assertTrue(torch.equal(sample1, sample.cpu()))
    self.assertTrue(torch.equal(scalar_mean1, sample_scalar_mean.cpu()))

  def test_local_generator_high_bits_during_capture(self):
    high_seed = (1 << 63) + 12345
    high_offset = (1 << 63) + 16
    local_gen = torch.Generator(device=self.device)
    local_gen.manual_seed(high_seed)
    local_gen.set_offset(high_offset)
    self.assertEqual(local_gen.initial_seed(), high_seed)
    self.assertEqual(local_gen.get_offset(), high_offset)

    saved_state = local_gen.graphsafe_get_state()
    other_gen = torch.Generator(device=self.device)
    other_gen.graphsafe_set_state(saved_state)

    out_local = torch.empty(8, device="tpu")
    g_local = torch.accelerator.Graph()
    with self.stream, g_local:
      out_local.uniform_(generator=local_gen)
    g_local.replay()
    sample1 = out_local.cpu().clone()
    g_local.replay()
    self.assertFalse(torch.equal(sample1, out_local.cpu()))
    # `other_gen` shares the captured state object via graphsafe_get/set_state.
    self.assertGreater(other_gen.get_offset(), high_offset)

  def test_checkpoint_preserve_rng_state_during_capture(self):
    x = torch.tensor(
        [1.0, 2.0, 3.0, 4.0], device=self.device, requires_grad=True
    )
    g = torch.accelerator.Graph()
    with self.stream, g:
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=capture continues
          RuntimeError,
          "get_rng_state\\(\\): cannot read the state of a generator while"
          " capturing a graph",
      ):
        torch.utils.checkpoint.checkpoint(
            lambda t: t * 2.0 + 1.0,
            x,
            use_reentrant=False,
            preserve_rng_state=True,
        )
      y = torch.utils.checkpoint.checkpoint(
          lambda t: t * 2.0 + 1.0,
          x,
          use_reentrant=False,
          preserve_rng_state=False,
      )
      y.sum().backward()

    g.replay()
    utils.assert_close(y.detach().cpu(), torch.tensor([3.0, 5.0, 7.0, 9.0]))
    utils.assert_close(x.grad.detach().cpu(), torch.full((4,), 2.0))

  def test_torch_compile_rng_inside_graph_capture(self):
    @torch.compile(backend="tpu", fullgraph=True)
    def compiled_with_rng_and_mutation(buf):
      noise = torch.rand_like(buf)
      buf.add_(1.0)
      return noise

    acc = torch.zeros((4,), device="tpu")
    _ = compiled_with_rng_and_mutation(acc)
    acc.zero_()
    torch.accelerator.synchronize()

    g = torch.accelerator.Graph()
    with self.stream, g:
      rng_sample = compiled_with_rng_and_mutation(acc)

    g.replay()
    utils.assert_close(acc.cpu(), torch.ones(4))
    sample1 = rng_sample.cpu().clone()

    g.replay()
    utils.assert_close(acc.cpu(), torch.full((4,), 2.0))
    sample2 = rng_sample.cpu().clone()
    self.assertFalse(torch.equal(sample1, sample2))

  def test_views_during_capture_do_not_track_reads_or_reject_cow(self):
    unread = torch.tensor([1.0, 2.0, 3.0, 4.0], device=self.device)
    used = torch.tensor([5.0, 6.0, 7.0, 8.0], device=self.device)
    cow_base = torch.tensor([9.0, 10.0, 11.0, 12.0], device=self.device)
    cow_tensor = torch._lazy_clone(cow_base)
    self.assertTrue(torch._C._is_cow_tensor(cow_tensor))

    graph = torch.accelerator.Graph()
    with self.stream, graph:
      # Creating metadata-only views on a pre-existing COW tensor succeeds
      # during capture without materializing or rejecting it, while reading or
      # writing those views still fails.
      cow_view = cow_tensor.view(2, 2)
      cow_reshaped = cow_tensor.reshape(2, 2)
      cow_strided = cow_tensor.as_strided((2,), (2,), 1)
      cow_unfolded = cow_tensor.unfold(0, 2, 1)
      self.assertTrue(torch._C._is_cow_tensor(cow_tensor))
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=state check
          NotImplementedError,
          "cannot read a copy-on-write tensor storage while capturing a graph",
      ):
        _ = cow_view + 1.0
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=state check
          NotImplementedError,
          "cannot write to a copy-on-write tensor storage while capturing a"
          " graph",
      ):
        cow_view.fill_(1.0)
      self.assertTrue(torch._C._is_cow_tensor(cow_tensor))

      # Unread views on a pre-existing tensor must not install a capture
      # placeholder, so subsequent `_lazy_clone` keeps working cleanly.
      unread_view = unread.view(2, 2)
      unread_strided = unread.as_strided((2,), (2,), 1)
      unread_clone = torch._lazy_clone(unread)

      # Consuming a view in a captured op still tracks the underlying storage.
      used_view = used.view(2, 2)
      out = used_view + 1.0

      # Reading an unread view under _INTERNAL_COMPILE_FX_GRAPH inside capture
      # directly verifies that no capture placeholder was installed, while
      # reading a view of a consumed input fails.
      with execution_mode.set_eager_mode(
          execution_mode.EagerMode._INTERNAL_COMPILE_FX_GRAPH
      ):
        unread_view_cpu = unread_view.cpu()
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=state check
            RuntimeError,
            "cannot use a tensor accessed by a graph capture in progress",
        ):
          _ = used_view.cpu()

    utils.assert_close(unread_view_cpu, torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
    utils.assert_close(unread_strided.cpu(), torch.tensor([2.0, 4.0]))
    utils.assert_close(unread_clone.cpu(), torch.tensor([1.0, 2.0, 3.0, 4.0]))

    utils.assert_close(
        cow_view.cpu(), torch.tensor([[9.0, 10.0], [11.0, 12.0]])
    )
    utils.assert_close(
        cow_reshaped.cpu(), torch.tensor([[9.0, 10.0], [11.0, 12.0]])
    )
    utils.assert_close(cow_strided.cpu(), torch.tensor([10.0, 12.0]))
    utils.assert_close(
        cow_unfolded.cpu(),
        torch.tensor([[9.0, 10.0], [10.0, 11.0], [11.0, 12.0]]),
    )

    graph.replay()
    utils.assert_close(out.cpu(), torch.tensor([[6.0, 7.0], [8.0, 9.0]]))

    used.copy_(torch.tensor([10.0, 20.0, 30.0, 40.0]))
    graph.replay()
    utils.assert_close(out.cpu(), torch.tensor([[11.0, 21.0], [31.0, 41.0]]))

  def _assert_pairwise_distinct(self, tensors, label):
    for first_idx, first in enumerate(tensors):
      for second in tensors[first_idx + 1 :]:
        self.assertFalse(torch.equal(first, second), msg=label)

  @parameterized.named_parameters(
      ("single_stream", False),
      ("forked", True),
  )
  def test_captured_eager_rng_accumulates_and_finalizes(self, forked: bool):
    x = torch.zeros(16, device=self.device)
    branch_stream = torch.Stream(device=self.device) if forked else None
    generator = torch.tpu.default_generators[
        torch.accelerator.current_device_index()
    ]
    saved_state = generator.get_state().clone()
    offset_before = generator.get_offset()

    def run_draws(capture_outputs: bool):
      first = torch.rand_like(x)
      if forked:
        branch_stream.wait_stream(self.stream)
        with branch_stream:
          second = torch.rand_like(x)
        self.stream.wait_stream(branch_stream)
      else:
        second = torch.rand_like(x)
      third = torch.rand_like(x)
      if capture_outputs:
        return first, second, third
      return [first.cpu().clone(), second.cpu().clone(), third.cpu().clone()]

    # Record uncaptured reference draws from the same RNG state: 3 graph
    # draws (replay1), 1 interleaved eager draw, and 3 graph draws (replay2).
    with self.stream:
      ref_replay1 = run_draws(capture_outputs=False)
    offset_after_ref_replay1 = generator.get_offset()
    with self.stream:
      ref_post = torch.rand_like(x).cpu().clone()
      ref_replay2 = run_draws(capture_outputs=False)
    offset_after_ref_replay2 = generator.get_offset()
    torch.accelerator.synchronize()

    generator.set_state(saved_state)
    self.assertEqual(generator.get_offset(), offset_before)

    # Resetting an in-progress capture (`capture_begin()` without
    # `capture_end()`) aborts the capture and discards accumulated eager RNG
    # steps without shifting the persistent offset.
    aborted_graph = torch.accelerator.Graph()
    with self.stream:
      aborted_graph.capture_begin()
      _ = run_draws(capture_outputs=True)
      aborted_graph.reset()
    self.assertEqual(generator.get_offset(), offset_before)
    if forked:
      self.assertFalse(branch_stream.is_capturing())

    graph = torch.accelerator.Graph(keep_graph=True)
    with self.stream, graph:
      first, second, third = run_draws(capture_outputs=True)
      combined = first + second + third

    # Capture must pass per-op step deltas as runtime tensor inputs (without
    # baking offset constants into StableHLO IR) and accumulate eager RNG
    # offsets onto the captured graph without mutating generator state before
    # replay.
    dump_text = self._debug_dump(graph)
    self.assertNotIn("dense<[0,", dump_text)
    self.assertEqual(
        sum(
            "stablehlo.add " in line and ": tensor<2xui64>" in line
            for line in dump_text.splitlines()
        ),
        3,
    )
    self.assertEqual(generator.get_offset(), offset_before)

    graph.replay()
    replay1 = [first.cpu().clone(), second.cpu().clone(), third.cpu().clone()]
    utils.assert_close(combined.cpu(), sum(replay1))
    self._assert_pairwise_distinct(replay1, "replay1 draws")
    for actual, expected in zip(replay1, ref_replay1, strict=True):
      utils.assert_close(actual, expected)
    self.assertEqual(generator.get_offset(), offset_after_ref_replay1)

    with self.stream:
      post_replay = torch.rand_like(x).cpu().clone()
    utils.assert_close(post_replay, ref_post)
    self._assert_pairwise_distinct(
        [*replay1, post_replay], "replay1 vs post-replay eager draw"
    )

    graph.replay()
    replay2 = [first.cpu().clone(), second.cpu().clone(), third.cpu().clone()]
    utils.assert_close(combined.cpu(), sum(replay2))
    self._assert_pairwise_distinct(replay2, "replay2 draws")
    self._assert_pairwise_distinct(
        [*replay2, post_replay], "replay2 vs post-replay eager draw"
    )
    for actual, expected in zip(replay2, ref_replay2, strict=True):
      utils.assert_close(actual, expected)
    self.assertEqual(generator.get_offset(), offset_after_ref_replay2)
    for idx, tensor in enumerate(replay2):
      self.assertFalse(torch.equal(tensor, replay1[idx]))

  @parameterized.named_parameters(
      ("single_stream", False),
      ("forked", True),
  )
  def test_captured_eager_and_compiled_rng_mixed(self, forked: bool):
    @torch.compile(backend="tpu", fullgraph=True)
    def compiled_rand_add(tensor):
      return tensor + torch.rand_like(tensor)

    x = torch.zeros(16, device=self.device)
    _ = compiled_rand_add(x)
    torch.accelerator.synchronize()

    side_stream = torch.Stream(device=self.device) if forked else None
    default_gen = torch.tpu.default_generators[
        torch.accelerator.current_device_index()
    ]
    custom_gen = torch.Generator(device=self.device).manual_seed(54321)
    saved_default_state = default_gen.get_state().clone()
    saved_custom_state = custom_gen.get_state().clone()
    default_offset_before = default_gen.get_offset()
    custom_offset_before = custom_gen.get_offset()

    def run_mixed_sequence():
      # Draw on `custom_gen` first so it precedes `default_gen` in capture
      # bookkeeping when `compiled_rand_add` resets only `default_gen`.
      custom_before = torch.empty_like(x).uniform_(generator=custom_gen)
      eager_before_1 = torch.rand_like(x)
      eager_before_2 = torch.rand_like(x)
      if forked:
        side_stream.wait_stream(self.stream)
        with side_stream:
          compiled_out = compiled_rand_add(x)
        self.stream.wait_stream(side_stream)
      else:
        compiled_out = compiled_rand_add(x)
      custom_after = torch.empty_like(x).uniform_(generator=custom_gen)
      eager_after = torch.rand_like(x)
      return (
          custom_before,
          eager_before_1,
          eager_before_2,
          compiled_out,
          custom_after,
          eager_after,
      )

    with self.stream:
      ref_replay1 = [t.cpu().clone() for t in run_mixed_sequence()]
    default_offset_after_ref1 = default_gen.get_offset()
    custom_offset_after_ref1 = custom_gen.get_offset()
    with self.stream:
      ref_replay2 = [t.cpu().clone() for t in run_mixed_sequence()]
    default_offset_after_ref2 = default_gen.get_offset()
    custom_offset_after_ref2 = custom_gen.get_offset()
    torch.accelerator.synchronize()

    default_gen.set_state(saved_default_state)
    custom_gen.set_state(saved_custom_state)
    self.assertEqual(default_gen.get_offset(), default_offset_before)
    self.assertEqual(custom_gen.get_offset(), custom_offset_before)

    graph = torch.accelerator.Graph()
    with self.stream, graph:
      outputs = run_mixed_sequence()
      combined = (
          outputs[0]
          + outputs[1]
          + outputs[2]
          + outputs[3]
          + outputs[4]
          + outputs[5]
      )
    self.assertEqual(default_gen.get_offset(), default_offset_before)
    self.assertEqual(custom_gen.get_offset(), custom_offset_before)

    graph.replay()
    replay1 = [t.cpu().clone() for t in outputs]
    utils.assert_close(combined.cpu(), sum(replay1))
    self._assert_pairwise_distinct(replay1, "mixed replay1 draws")
    for actual, expected in zip(replay1, ref_replay1, strict=True):
      utils.assert_close(actual, expected)
    self.assertEqual(default_gen.get_offset(), default_offset_after_ref1)
    self.assertEqual(custom_gen.get_offset(), custom_offset_after_ref1)

    graph.replay()
    replay2 = [t.cpu().clone() for t in outputs]
    utils.assert_close(combined.cpu(), sum(replay2))
    self._assert_pairwise_distinct(replay2, "mixed replay2 draws")
    for actual, expected in zip(replay2, ref_replay2, strict=True):
      utils.assert_close(actual, expected)
    self.assertEqual(default_gen.get_offset(), default_offset_after_ref2)
    self.assertEqual(custom_gen.get_offset(), custom_offset_after_ref2)
    for idx, tensor in enumerate(replay2):
      self.assertFalse(torch.equal(tensor, replay1[idx]))

  def test_captured_eager_rng_reset_by_terminal_compiled_rng(self):
    @torch.compile(backend="tpu", fullgraph=True)
    def compiled_rand_add(tensor):
      return tensor + torch.rand_like(tensor)

    x = torch.zeros(16, device=self.device)
    _ = compiled_rand_add(x)
    torch.accelerator.synchronize()

    default_gen = torch.tpu.default_generators[
        torch.accelerator.current_device_index()
    ]
    saved_state = default_gen.get_state().clone()
    offset_before = default_gen.get_offset()

    def run_sequence():
      # Advance `default_gen` via eager first, then end the capture with a
      # compiled RNG op so `FinalizeActiveGraphCaptureGenerators()` sees
      # `accumulated_steps == 0` after `ResetAccumulatedSteps()`.
      eager_draw = torch.rand_like(x)
      compiled_out = compiled_rand_add(x)
      return eager_draw, compiled_out

    with self.stream:
      ref_replay1 = [t.cpu().clone() for t in run_sequence()]
      ref_post = torch.rand_like(x).cpu().clone()
      offset_after_post = default_gen.get_offset()
      ref_replay2 = [t.cpu().clone() for t in run_sequence()]
      offset_after_ref2 = default_gen.get_offset()
    torch.accelerator.synchronize()

    default_gen.set_state(saved_state)
    self.assertEqual(default_gen.get_offset(), offset_before)

    graph = torch.accelerator.Graph()
    with self.stream, graph:
      eager_out, compiled_out = run_sequence()
      combined = eager_out + compiled_out
    self.assertEqual(default_gen.get_offset(), offset_before)

    graph.replay()
    replay1 = [eager_out.cpu().clone(), compiled_out.cpu().clone()]
    utils.assert_close(combined.cpu(), sum(replay1))
    self._assert_pairwise_distinct(replay1, "terminal compiled replay1")
    for actual, expected in zip(replay1, ref_replay1, strict=True):
      utils.assert_close(actual, expected)

    with self.stream:
      post_eager = torch.rand_like(x).cpu().clone()
    utils.assert_close(post_eager, ref_post)
    self.assertEqual(default_gen.get_offset(), offset_after_post)

    graph.replay()
    replay2 = [eager_out.cpu().clone(), compiled_out.cpu().clone()]
    utils.assert_close(combined.cpu(), sum(replay2))
    self._assert_pairwise_distinct(replay2, "terminal compiled replay2")
    for actual, expected in zip(replay2, ref_replay2, strict=True):
      utils.assert_close(actual, expected)
    self.assertEqual(default_gen.get_offset(), offset_after_ref2)
    for idx, tensor in enumerate(replay2):
      self.assertFalse(torch.equal(tensor, replay1[idx]))

  def test_captured_eager_rng_multiple_generators_accumulate_and_finalize(self):
    x = torch.zeros(16, device=self.device)
    default_gen = torch.tpu.default_generators[
        torch.accelerator.current_device_index()
    ]
    custom_gen = torch.Generator(device=self.device).manual_seed(98765)

    saved_default_state = default_gen.get_state().clone()
    saved_custom_state = custom_gen.get_state().clone()
    default_offset_before = default_gen.get_offset()
    custom_offset_before = custom_gen.get_offset()

    def draw_sequence():
      d1 = torch.empty_like(x).uniform_(generator=default_gen)
      c1 = torch.empty_like(x).uniform_(generator=custom_gen)
      d2 = torch.empty_like(x).uniform_(generator=default_gen)
      c2 = torch.empty_like(x).uniform_(generator=custom_gen)
      return d1, c1, d2, c2

    with self.stream:
      ref_replay1 = [t.cpu().clone() for t in draw_sequence()]
    default_offset_after_ref1 = default_gen.get_offset()
    custom_offset_after_ref1 = custom_gen.get_offset()
    with self.stream:
      ref_replay2 = [t.cpu().clone() for t in draw_sequence()]
    default_offset_after_ref2 = default_gen.get_offset()
    custom_offset_after_ref2 = custom_gen.get_offset()
    torch.accelerator.synchronize()

    default_gen.set_state(saved_default_state)
    custom_gen.set_state(saved_custom_state)
    self.assertEqual(default_gen.get_offset(), default_offset_before)
    self.assertEqual(custom_gen.get_offset(), custom_offset_before)

    graph = torch.accelerator.Graph()
    with self.stream, graph:
      d1, c1, d2, c2 = draw_sequence()
      combined = d1 + c1 + d2 + c2

    self.assertEqual(default_gen.get_offset(), default_offset_before)
    self.assertEqual(custom_gen.get_offset(), custom_offset_before)

    graph.replay()
    replay1 = [t.cpu().clone() for t in (d1, c1, d2, c2)]
    utils.assert_close(combined.cpu(), sum(replay1))
    self._assert_pairwise_distinct(replay1, "multi-generator replay1 draws")
    for actual, expected in zip(replay1, ref_replay1, strict=True):
      utils.assert_close(actual, expected)
    self.assertEqual(default_gen.get_offset(), default_offset_after_ref1)
    self.assertEqual(custom_gen.get_offset(), custom_offset_after_ref1)

    graph.replay()
    replay2 = [t.cpu().clone() for t in (d1, c1, d2, c2)]
    utils.assert_close(combined.cpu(), sum(replay2))
    self._assert_pairwise_distinct(replay2, "multi-generator replay2 draws")
    for actual, expected in zip(replay2, ref_replay2, strict=True):
      utils.assert_close(actual, expected)
    self.assertEqual(default_gen.get_offset(), default_offset_after_ref2)
    self.assertEqual(custom_gen.get_offset(), custom_offset_after_ref2)
    for idx, tensor in enumerate(replay2):
      self.assertFalse(torch.equal(tensor, replay1[idx]))

  def test_single_stream_pinned_host_copy_after_compiled_stage(self):
    @torch.compile(backend="tpu", fullgraph=True)
    def stage_fn(tensor, scale):
      return tensor * scale

    x = torch.tensor([1.0, 2.0], device=self.device)
    pinned = torch.tensor([3.0, 4.0]).pin_memory()
    staged = torch.zeros(2, device=self.device)
    scale_a = torch.tensor([2.0, 2.0], device=self.device)
    scale_b = torch.tensor([10.0, 10.0], device=self.device)

    # Warm up compiled stages prior to capture.
    _ = stage_fn(x, scale_a)
    torch.accelerator.synchronize()

    graph = torch.accelerator.Graph(keep_graph=True)
    with self.stream, graph:
      stage0_out = stage_fn(x, scale_a)
      staged.copy_(pinned, non_blocking=True)
      # Read the host copy directly inside a precompiled stage, and reuse the
      # same host copy in a second stage without emitting a duplicate copy.
      stage1_out = stage_fn(staged, scale_b)
      stage2_out = stage_fn(stage0_out, staged)

    dump_text = self._debug_dump(graph)
    self.assertIn("// Precompiled executable:", dump_text)
    self.assertIn("\n// -----\n// Stage 1 of 3\n", dump_text)
    self.assertIn("\n// -----\n// Stage 2 of 3\n", dump_text)
    self.assertEqual(dump_text.count("// Host copy: input "), 1)
    self.assertLess(
        dump_text.index("// Stage 0 of 3\n"),
        dump_text.index("// Host copy: input "),
    )
    self.assertLess(
        dump_text.index("// Host copy: input "),
        dump_text.index("\n// -----\n// Stage 1 of 3\n"),
    )

    graph.replay()
    utils.assert_close(stage1_out.cpu(), torch.tensor([30.0, 40.0]))
    utils.assert_close(stage2_out.cpu(), torch.tensor([6.0, 16.0]))
    pinned.copy_(torch.tensor([5.0, 6.0]))
    x.copy_(torch.tensor([4.0, 5.0]))
    graph.replay()
    utils.assert_close(stage1_out.cpu(), torch.tensor([50.0, 60.0]))
    utils.assert_close(stage2_out.cpu(), torch.tensor([40.0, 60.0]))

  def test_single_stream_pinned_host_copy_preserves_eager_fusion(self):
    # A pinned host copy between eager ops on a single stream must not insert a
    # graph break, keeping surrounding eager ops fused in a single stage. Also
    # verify a dead host copy overwritten inside the same capture is skipped on
    # replay.
    x = torch.tensor([1.0, 2.0], device=self.device)
    pinned = torch.tensor([3.0, 4.0]).pin_memory()
    dst = torch.zeros(2, device=self.device)
    dead_pinned = torch.tensor([99.0, 100.0]).pin_memory()
    overwritten = torch.zeros(2, device=self.device)

    graph = torch.accelerator.Graph(keep_graph=True)
    with self.stream, graph:
      a = x + 1.0
      dst.copy_(pinned, non_blocking=True)
      overwritten.copy_(dead_pinned, non_blocking=True)
      overwritten.fill_(7.0)
      out = a + dst

    dump_text = self._debug_dump(graph)
    self.assertNotIn("// -----", dump_text)
    self.assertNotIn("// Stage ", dump_text)
    self.assertEqual(dump_text.count("// Host copy: input "), 1)

    # Unpinning `dead_pinned` would fail `ValidateHostInput` on replay if the
    # skipped dead host copy were still emitted in `inputs_`.
    dead_pinned.share_memory_()

    graph.replay()
    utils.assert_close(out.cpu(), torch.tensor([5.0, 7.0]))
    utils.assert_close(overwritten.cpu(), torch.tensor([7.0, 7.0]))
    pinned.copy_(torch.tensor([10.0, 20.0]))
    graph.replay()
    utils.assert_close(out.cpu(), torch.tensor([12.0, 23.0]))

  def test_multi_stream_pinned_dense_and_torch_compile(self):
    @torch.compile(backend="tpu", fullgraph=True)
    def compiled_scale_bias(a, b):
      return a * 2.0 + b

    x = torch.tensor([1.0, 2.0, 3.0, 4.0], device=self.device)
    bias = torch.tensor([0.5, 1.5, 2.5, 3.5], device=self.device)
    dense_stream = torch.tpu.Stream(device=self.device, pinned="dense")
    side_stream = torch.tpu.Stream(device=self.device)
    self.assertTrue(dense_stream.is_dense)
    self.assertFalse(side_stream.is_dense)
    _ = compiled_scale_bias(x, bias)
    torch.accelerator.synchronize()

    graph = torch.accelerator.Graph(keep_graph=True)
    with dense_stream, graph:
      stem = x + 1.0
      side_stream.wait_stream(dense_stream)
      dense_out = compiled_scale_bias(stem, bias)
      with side_stream:
        side_const = torch.ones((4,), dtype=torch.float32, device=self.device)
        side_out = stem * 3.0 - side_const
      dense_stream.wait_stream(side_stream)
      out = dense_out + side_out

    dump_text = self._debug_dump(graph)
    stages = dump_text.split("\n// -----\n")
    compiled_stages = [s for s in stages if "// Precompiled executable:" in s]
    eager_stages = [s for s in stages if "// Precompiled executable:" not in s]
    dense_eager_stages = [
        s for s in eager_stages if "stablehlo.subtract" not in s
    ]
    side_eager_stages = [s for s in eager_stages if "stablehlo.subtract" in s]
    self.assertLen(compiled_stages, 1, msg=dump_text)
    # `torch.compile` lowers via FX export without stream core-pinning
    # attributes; eager stages on `dense_stream` still preserve `"dense"`.
    self.assertNotIn("_xla_compute_type", compiled_stages[0], msg=dump_text)
    self.assertLen(dense_eager_stages, 2, msg=dump_text)
    self.assertLen(side_eager_stages, 1, msg=dump_text)
    for stage in dense_eager_stages:
      self.assertIn('_xla_compute_type = "dense"', stage)
    self.assertNotIn('_xla_compute_type = "dense"', side_eager_stages[0])

    graph.replay()
    expected_stem = torch.tensor([2.0, 3.0, 4.0, 5.0])
    expected_out = (expected_stem * 2.0 + bias.cpu()) + (
        expected_stem * 3.0 - 1.0
    )
    utils.assert_close(out.cpu(), expected_out)

    x.copy_(torch.tensor([2.0, -1.0, 0.0, 3.0]))
    bias.fill_(1.0)
    graph.replay()
    expected_stem2 = torch.tensor([3.0, 0.0, 1.0, 4.0])
    expected_out2 = (expected_stem2 * 2.0 + 1.0) + (expected_stem2 * 3.0 - 1.0)
    utils.assert_close(out.cpu(), expected_out2)

  def test_capture_prunes_dead_temporaries_and_pinned_copies(self):
    @torch.compile(backend="tpu", fullgraph=True)
    def compiled_double(t):
      return t + t

    live_in = torch.tensor([1.0, 2.0, 3.0, 4.0], device=self.device)
    _ = compiled_double(live_in)
    torch.accelerator.synchronize()

    dead_input = torch.ones(4, device=self.device)
    dead_pinned = torch.ones(4, pin_memory=True)
    overwritten_direct = torch.empty(4, device=self.device)
    overwritten_deferred = torch.empty(4, device=self.device)
    live_out = torch.empty(4, device=self.device)

    graph = torch.accelerator.Graph(keep_graph=True)
    with self.stream, graph:
      # Flush Segment 0 via compiled_double while dead temporaries are still
      # alive so CollectDeferredOpsForGraphBreakLocked retains them across the
      # graph break, exercising backward pruning across segments.
      tmp = dead_input * 2.0
      tmp2 = dead_pinned.to(self.device, non_blocking=True) * 3.0
      dead_empty_op = torch.empty((2, 3), device=self.device) * 2.0
      dead_const_op = torch.full((4,), 7.0, device=self.device) * 5.0
      cross_seg = dead_input * 4.0
      overwritten_direct.copy_(dead_pinned, non_blocking=True)
      overwritten_deferred.copy_(
          dead_pinned.to(self.device, non_blocking=True).neg()
      )

      mid = compiled_double(live_in)

      cross_seg_dead = cross_seg.neg()
      del tmp, tmp2, dead_empty_op, dead_const_op, cross_seg
      overwritten_direct.fill_(3.0)
      overwritten_deferred.fill_(4.0)
      live_mid = compiled_double(mid)
      del cross_seg_dead
      live_out.copy_(
          live_mid + live_in + overwritten_direct + overwritten_deferred
      )

    graph.instantiate()
    dump_text = self._debug_dump(graph)
    self.assertTrue(
        dump_text.startswith("// Stage 0 of 4\n// Precompiled executable:"),
        dump_text,
    )
    self.assertIn("\n// -----\n// Stage 1 of 4\n", dump_text)
    self.assertIn(
        "\n// -----\n// Stage 2 of 4\n// Precompiled executable:", dump_text
    )
    self.assertIn("\n// -----\n// Stage 3 of 4\n", dump_text)
    self.assertNotIn("stablehlo.multiply", dump_text)
    self.assertNotIn("stablehlo.negate", dump_text)
    self.assertNotIn("2x3xf32", dump_text)
    self.assertNotIn("7.0", dump_text)
    self.assertNotIn("Host copy:", dump_text)

    dead_input.resize_(8)
    dead_pinned.untyped_storage().resize_(0)
    live_in.copy_(torch.tensor([2.0, 4.0, 6.0, 8.0]))

    graph.replay()
    utils.assert_close(live_out.cpu(), torch.tensor([17.0, 27.0, 37.0, 47.0]))

  def test_multi_stream_reset_and_destroy_abort_forked_stream(self):
    x = torch.tensor([1.0, 2.0], device=self.device)
    forked_stream = torch.Stream(device=self.device)

    def assert_aborted_state(aborted_tensor):
      self.assertFalse(self.stream.is_capturing())
      self.assertFalse(forked_stream.is_capturing())
      utils.assert_close(x.cpu(), torch.tensor([1.0, 2.0]))
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=aborted capture tensor
          RuntimeError, "cannot use a tensor created during an aborted"
      ):
        aborted_tensor.cpu()

    with self.subTest("reset_aborts_forked_stream"):
      g_reset = torch.accelerator.Graph()
      reset_done = False
      with self.stream:
        g_reset.capture_begin()
        try:
          forked_stream.wait_stream(self.stream)
          with forked_stream:
            aborted_branch = x + 5.0
            x.fill_(99.0)
          self.assertTrue(self.stream.is_capturing())
          self.assertTrue(forked_stream.is_capturing())
        finally:
          g_reset.reset()
          reset_done = True
      self.assertTrue(reset_done)
      assert_aborted_state(aborted_branch)

    with self.subTest("destroy_aborts_forked_stream"):
      g_destroy = torch.accelerator.Graph()
      with self.stream:
        g_destroy.capture_begin()
        try:
          forked_stream.wait_stream(self.stream)
          with forked_stream:
            aborted_branch2 = x * 4.0
            x.fill_(77.0)
        except BaseException:
          g_destroy.reset()
          raise
      del g_destroy
      gc.collect()
      assert_aborted_state(aborted_branch2)


@absltest.skipIf(
    utils.get_torch_version() < (2, 12),
    "torch.accelerator.Graph requires PyTorch >= 2.12.",
)
class MultiStreamGraphStorageTest(seed_test_utils.RepeatableTest):
  """Behavioral validation for cross-stream storage writes during capture."""

  def setUp(self):
    super().setUp()
    self.device = torch.device("tpu", torch.accelerator.current_device_index())
    self.stream = torch.Stream(device=self.device)

  def _unjoined_fork_pattern(self, branch_stream: torch.Stream) -> str:
    return rf"unjoined stream\(s\): {branch_stream.stream_id}"

  def _cross_stream_dependency_pattern(
      self, producer_stream: torch.Stream, consumer_stream: torch.Stream
  ) -> str:
    return (
        rf"stream {producer_stream.stream_id} \(producer\).*"
        rf"stream {consumer_stream.stream_id} \(consumer\).*"
        rf"device {self.device.index} requires synchronizing streams"
    )

  @contextlib.contextmanager
  def _assert_capture_end_fails(self, error_pattern: str):
    graph = torch.accelerator.Graph()
    with self.stream:
      graph.capture_begin()
      ended = False
      try:
        yield graph
        ended = True
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=multi-stream capture contract
            RuntimeError, error_pattern
        ):
          graph.capture_end()
      finally:
        if not ended:
          graph.reset()

  @parameterized.named_parameters(
      ("copy_existing", "copy_existing"),
      ("empty_like_copy", "empty_like_copy"),
      ("clone", "clone"),
      ("resize_grow", "resize_grow"),
      ("storage_resize_zero", "storage_resize_zero"),
  )
  def test_unjoined_fork_storage_write_fails(self, variant: str):
    branch_stream = torch.Stream(device=self.device)
    src = torch.ones(4, device=self.device)
    branch_dst = torch.zeros(4, device=self.device)
    mid_event = torch.Event()

    with self._assert_capture_end_fails(
        self._unjoined_fork_pattern(branch_stream)
    ):
      if variant == "storage_resize_zero":
        created = src + 1.0
        branch_stream.wait_stream(self.stream)
        with branch_stream:
          mid_event.record(branch_stream)
        self.stream.wait_event(mid_event)
        with branch_stream:
          created.untyped_storage().resize_(0)
        return

      branch_stream.wait_stream(self.stream)
      if variant in ("empty_like_copy", "clone"):
        with branch_stream:
          branch_val = src + 1.0
          fresh_dst = (
              None if variant == "clone" else torch.empty_like(branch_val)
          )
          mid_event.record(branch_stream)
        self.stream.wait_event(mid_event)
        with branch_stream:
          if variant == "clone":
            _ = branch_val.clone()
          else:
            fresh_dst.copy_(branch_val)
      elif variant == "copy_existing":
        with branch_stream:
          branch_dst.copy_(src)
      else:
        with branch_stream:
          resized = torch.empty(0, device=self.device)
          resized.resize_(4)

  @parameterized.named_parameters(
      ("preexisting_overwrite", "preexisting_overwrite"),
      ("repeated_copy_update", "repeated_copy_update"),
      ("fresh_storage_waw", "fresh_storage_waw"),
      ("storage_resize_truncate", "storage_resize_truncate"),
  )
  def test_unsynchronized_cross_stream_storage_waw_fails(self, variant: str):
    branch_stream = torch.Stream(device=self.device)
    first_src = torch.ones(4, device=self.device)
    overwrite_src = torch.full((4,), 2.0, device=self.device)
    producer, consumer = (
        (branch_stream, self.stream)
        if variant == "storage_resize_truncate"
        else (self.stream, branch_stream)
    )

    with self._assert_capture_end_fails(
        self._cross_stream_dependency_pattern(producer, consumer)
    ):
      if variant == "preexisting_overwrite":
        dst = torch.zeros(4, device=self.device)
        branch_stream.wait_stream(self.stream)
        dst.copy_(first_src)
        with branch_stream:
          dst.copy_(overwrite_src)
      elif variant == "repeated_copy_update":
        dst = torch.zeros(4, device=self.device)
        dst.copy_(first_src)
        branch_stream.wait_stream(self.stream)
        dst.copy_(first_src)
        with branch_stream:
          dst.copy_(overwrite_src)
      elif variant == "fresh_storage_waw":
        main_val = first_src + 1.0
        fresh_dst = torch.empty_like(main_val)
        branch_stream.wait_stream(self.stream)
        fresh_dst.copy_(main_val)
        with branch_stream:
          fresh_dst.copy_(overwrite_src)
      else:
        branch_stream.wait_stream(self.stream)
        with branch_stream:
          fork_tensor = first_src + 1.0
        fork_tensor.untyped_storage().resize_(0)
      self.stream.wait_stream(branch_stream)

  @parameterized.named_parameters(
      ("existing_storage_copy", "existing_storage_copy", True),
      ("fresh_empty_like_copy", "fresh_empty_like_copy", False),
      ("alias_copy_eager", "alias_copy_eager", True),
      ("alias_copy_compiled", "alias_copy_compiled", True),
      ("self_view_copy", "self_view_copy", True),
      ("resize_grow_read", "resize_grow_read", True),
      ("zero_element_compiled_resize", "zero_element_compiled_resize", True),
  )
  def test_unsynchronized_cross_stream_storage_raw_fails(
      self, variant: str, branch_produces: bool
  ):
    branch_stream = torch.Stream(device=self.device)
    src = torch.tensor([1.0, 2.0], device=self.device)

    @torch.compile(backend="tpu", fullgraph=True)
    def compiled_add_one(tensor):
      return tensor + 1.0

    if variant == "alias_copy_compiled":
      _ = compiled_add_one(src)
      torch.accelerator.synchronize()
    elif variant == "zero_element_compiled_resize":
      _ = compiled_add_one(torch.empty(0, device=self.device))
      torch.accelerator.synchronize()

    producer, consumer = (
        (branch_stream, self.stream)
        if branch_produces
        else (self.stream, branch_stream)
    )
    with self._assert_capture_end_fails(
        self._cross_stream_dependency_pattern(producer, consumer)
    ):
      if variant == "existing_storage_copy":
        copied = torch.zeros(2, device=self.device)
        branch_stream.wait_stream(self.stream)
        with branch_stream:
          copied.copy_(src)
        _ = copied + 1.0
      elif variant == "fresh_empty_like_copy":
        main_val = src + 1.0
        fresh_dst = torch.empty_like(main_val)
        branch_stream.wait_stream(self.stream)
        fresh_dst.copy_(main_val)
        with branch_stream:
          _ = fresh_dst + 10.0
      elif variant in ("alias_copy_eager", "alias_copy_compiled"):
        copy_alias_dst = torch.zeros(2, device=self.device)
        branch_stream.wait_stream(self.stream)
        with branch_stream:
          produced = (
              compiled_add_one(src)
              if variant == "alias_copy_compiled"
              else src * 3.0
          )
        copy_alias_dst.copy_(produced)
      elif variant == "self_view_copy":
        branch_stream.wait_stream(self.stream)
        with branch_stream:
          fork_tensor = src + 1.0
        fork_tensor.view_as(fork_tensor).copy_(fork_tensor)
      elif variant == "resize_grow_read":
        branch_stream.wait_stream(self.stream)
        with branch_stream:
          resized = torch.empty(0, device=self.device)
          resized.resize_(4)
        _ = resized + 1.0
      else:
        branch_stream.wait_stream(self.stream)
        with branch_stream:
          fork_tensor = compiled_add_one(torch.empty(0, device=self.device))
        fork_tensor.resize_(4)
      self.stream.wait_stream(branch_stream)

  @parameterized.named_parameters(
      ("eager", False),
      ("compiled", True),
  )
  def test_unsynchronized_cross_stream_overwrite_created_tensor_fails(
      self, use_compiled: bool
  ):
    branch_stream = torch.Stream(device=self.device)
    src = torch.ones(4, device=self.device)
    overwrite_src = torch.full((4,), 2.0, device=self.device)

    @torch.compile(backend="tpu", fullgraph=True)
    def compiled_add_one(tensor):
      return tensor + 1.0

    if use_compiled:
      _ = compiled_add_one(src)
      torch.accelerator.synchronize()

    with self._assert_capture_end_fails(
        self._cross_stream_dependency_pattern(branch_stream, self.stream)
    ):
      branch_stream.wait_stream(self.stream)
      with branch_stream:
        fork_tensor = compiled_add_one(src) if use_compiled else (src + 1.0)
      fork_tensor.copy_(overwrite_src)
      self.stream.wait_stream(branch_stream)

  @parameterized.named_parameters(
      ("copy_", "copy_"),
      ("clone", "clone"),
      ("resize_", "resize_"),
  )
  def test_synchronized_cross_stream_storage_replay(self, op_kind: str):
    branch_stream = torch.Stream(device=self.device)
    src = torch.tensor([1.0, 2.0, 3.0, 4.0], device=self.device)
    copied = torch.zeros_like(src)
    fork_event = torch.Event()
    join_event = torch.Event()

    graph = torch.accelerator.Graph()
    with self.stream:
      graph.capture_begin()
      main_val = src * 2.0
      fork_event.record(self.stream)
      branch_stream.wait_event(fork_event)
      with branch_stream:
        if op_kind == "copy_":
          copied.copy_(main_val)
          branch_out = copied
        elif op_kind == "clone":
          branch_out = main_val.clone()
        else:
          resized = torch.empty(0, device=self.device)
          resized.resize_(src.numel())
          resized.copy_(main_val)
          branch_out = resized
        join_event.record(branch_stream)
      self.stream.wait_event(join_event)
      out = branch_out + 1.0
      graph.capture_end()

    graph.replay()
    utils.assert_close(out.cpu(), torch.tensor([3.0, 5.0, 7.0, 9.0]))

    with torch.no_grad():
      src.copy_(torch.tensor([5.0, 6.0, 7.0, 8.0], device=self.device))
    graph.replay()
    utils.assert_close(out.cpu(), torch.tensor([11.0, 13.0, 15.0, 17.0]))


if __name__ == "__main__":
  absltest.main()
