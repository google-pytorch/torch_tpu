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

"""Unit tests for the `trace_context` direct compilation module."""

from collections.abc import Callable, Iterator, Sequence
import concurrent.futures
import contextlib
import sys
import threading
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch._subclasses import fake_tensor
from torch_tpu._internal import execution_mode
from torch_tpu._internal import testing as tt_testing
from torch_tpu._internal.compile import tpu_torch_compile
from torch_tpu._internal.compile import trace_context
from torch_tpu._internal.device import _device_module
from torch_tpu._internal.device import _device_ops_backend
from torch_tpu._internal.utils import test_utils
from tests import seed_test_utils

_FORBIDDEN_IN_COMPILE_REGEX = r"Attempt to trace forbidden callable"


class TraceContextTest(seed_test_utils.RepeatableTest):

  def setUp(self):
    super().setUp()
    tt_testing.reset_eager_state()
    torch._dynamo.reset()

  @contextlib.contextmanager
  def _assert_cache_delta(self, *, hits: int, misses: int) -> Iterator[None]:
    hits_before = torch.tpu._get_cache_hits()  # pylint: disable=protected-access
    misses_before = torch.tpu._get_cache_misses()  # pylint: disable=protected-access
    yield
    self.assertEqual(
        torch.tpu._get_cache_hits() - hits_before,  # pylint: disable=protected-access
        hits,
    )
    self.assertEqual(
        torch.tpu._get_cache_misses() - misses_before,  # pylint: disable=protected-access
        misses,
    )

  def _assert_rng_advances_and_reproduces(
      self,
      exe: Callable[[Sequence[torch.Tensor]], Sequence[torch.Tensor]],
      inputs: Sequence[torch.Tensor],
      *,
      seed: int,
      compare_executable: (
          Callable[[Sequence[torch.Tensor]], Sequence[torch.Tensor]] | None
      ) = None,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    torch.tpu.manual_seed(seed)
    (first,) = exe(inputs)
    (second,) = exe(inputs)
    self.assertFalse(torch.equal(first.cpu(), second.cpu()))

    replay_exe = exe if compare_executable is None else compare_executable
    torch.tpu.manual_seed(seed)
    (first_replay,) = replay_exe(inputs)
    (second_replay,) = replay_exe(inputs)
    test_utils.assert_close(first.cpu(), first_replay.cpu())
    test_utils.assert_close(second.cpu(), second_replay.cpu())
    return first, second

  def test_compile_sync_and_execute(self):
    x = torch.randn(4, 8, device="tpu")
    w = torch.randn(8, 16, device="tpu")
    b = torch.randn(16, device="tpu")

    with trace_context.trace_context() as ctx:
      self.assertTrue(torch.compiler.is_compiling())
      ph_x, ph_w, ph_b = ctx.prepare_inputs([x, w, b])
      out = torch.matmul(ph_x, ph_w) + ph_b
      scale = ph_x.sum()
      exe = ctx.compile(
          [out, scale],
          [ph_x, ph_w, ph_b],
          module_name="my-model.layer_0/step:1",
      )

    self.assertFalse(torch.compiler.is_compiling())
    self.assertIsInstance(exe, trace_context.CompiledExecutable)
    self.assertTrue(callable(exe))
    self.assertLen(exe.input_layouts, 3)

    res = exe([x, w, b])
    expected_out = (torch.matmul(x, w) + b).cpu()
    expected_scale = x.sum().cpu()

    self.assertLen(res, 2)
    test_utils.assert_close(res[0].cpu(), expected_out)
    test_utils.assert_close(res[1].cpu(), expected_scale)

  def test_compile_async_parallel_specializations_and_as_completed(self):
    shapes = [(4, 8), (8, 8), (16, 8)]
    futures = []
    callback_results = []

    for shape in shapes:
      sample = torch.randn(*shape, device="tpu")
      with trace_context.trace_context() as ctx:
        (ph,) = ctx.prepare_inputs([sample])
        out = torch.sin(ph) + ph
        future = ctx.compile_async([out], [ph])
        self.assertIsInstance(future, concurrent.futures.Future)
        futures.append(future)

    callback_done = threading.Event()
    futures[0].add_done_callback(
        lambda future: (callback_results.append(future), callback_done.set())
    )
    completed = list(concurrent.futures.as_completed(futures, timeout=60.0))
    self.assertLen(completed, len(shapes))

    executables = [future.result(timeout=10.0) for future in futures]
    self.assertTrue(callback_done.wait(timeout=10.0))
    self.assertEqual(callback_results, [futures[0]])
    for shape, exe in zip(shapes, executables, strict=True):
      x = torch.ones(*shape, device="tpu")
      (out,) = exe([x])
      expected = torch.sin(torch.ones(*shape)) + 1.0
      test_utils.assert_close(out.cpu(), expected)

  def test_compile_and_compile_async_cache_hit_and_miss(self):
    x = torch.ones(4, 8, device="tpu") * 2.0
    torch.accelerator.synchronize()

    def _trace_and_compile(*, is_async: bool = False):
      with trace_context.trace_context() as ctx:
        (ph,) = ctx.prepare_inputs([x])
        out = (ph * 13.5 + 7.25) - 1.125
        if is_async:
          return ctx.compile_async([out], [ph])
        return ctx.compile([out], [ph])

    with self._assert_cache_delta(hits=0, misses=1):
      exe1 = _trace_and_compile()

    with self._assert_cache_delta(hits=1, misses=0):
      exe2 = _trace_and_compile()

    with self._assert_cache_delta(hits=1, misses=0):
      fut3 = _trace_and_compile(is_async=True)
    self.assertTrue(fut3.done())

    (res1,) = exe1([x])
    (res2,) = exe2([x])
    (res3,) = fut3.result()([x])
    test_utils.assert_close(res1.cpu(), res2.cpu())
    test_utils.assert_close(res1.cpu(), res3.cpu())

  def test_compile_async_ready_error_surfaces_through_future(self):
    x = torch.ones(2, 2, device="tpu")

    class _FailingReadyResult:

      def is_ready(self) -> bool:
        return True

      def get(self):
        raise RuntimeError("injected ready compile failure")

    with mock.patch.object(
        trace_context.tpu_torch_compile,
        "async_traverse_and_compile",
        autospec=True,
        return_value=_FailingReadyResult(),
    ):
      with trace_context.trace_context() as ctx:
        (ph,) = ctx.prepare_inputs([x])
        fut = ctx.compile_async([ph + 1.0], [ph])

    self.assertTrue(fut.done())
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=validation
        RuntimeError, "injected ready compile failure"
    ):
      fut.result()

  def test_export_mlir_text(self):
    x = torch.randn(4, 4, device="tpu")
    unused = torch.ones(4, 4, device="tpu") * 99.0
    custom_layout = torch.tpu.TpuLayout(minor_to_major=[0, 1])
    with torch.tpu.LayoutContext(custom_layout):
      y = torch.randn(4, 4).to("tpu")

    with trace_context.trace_context() as ctx:
      ph_x, ph_unused, ph_y = ctx.prepare_inputs([x, unused, y])
      out = ph_x + ph_y * 2.0
      mlir_text = ctx.export_mlir_text(
          [out],
          [ph_x, ph_unused, ph_y],
          donated_inputs=[0],
          module_name="my-model.layer_0",
      )
      mlir_debug = ctx.export_mlir_text([out], [ph_x, ph_y], debug_info=True)
      exe = ctx.compile([out], [ph_x, ph_y])

    self.assertIsInstance(mlir_text, str)
    self.assertIn("stablehlo", mlir_text)
    self.assertIn("my_model_layer_0", mlir_text)
    self.assertIn("jax.buffer_donor = true", mlir_text)
    self.assertIn("mhlo.layout_mode", mlir_text)
    self.assertIn("%arg0", mlir_text)
    self.assertIn("%arg2", mlir_text)
    self.assertNotIn("%arg3", mlir_text)
    self.assertIsInstance(mlir_debug, str)
    self.assertIn("loc(", mlir_debug)
    (res,) = exe([x, y])
    test_utils.assert_close(res.cpu(), x.cpu() + y.cpu() * 2.0)

  def test_used_input_indices(self):
    w0 = torch.randn(4, 4, device="tpu")
    w1_unused = torch.randn(4, 4, device="tpu")
    w2 = torch.randn(4, 4, device="tpu")
    x = torch.randn(4, 4, device="tpu")
    int_x = torch.arange(4, dtype=torch.int32, device="tpu")

    with trace_context.trace_context() as ctx:
      ph_w0, ph_w1, ph_w2, ph_x, ph_int = ctx.prepare_inputs(
          [w0, w1_unused, w2, x, int_x]
      )
      out = torch.matmul(ph_x, ph_w0) + ph_w2

      # Full input list: reports all live inputs in sorted index order.
      self.assertEqual(
          ctx.used_input_indices([out], [ph_w0, ph_w1, ph_w2, ph_x]),
          (0, 2, 3),
      )
      # Subset query (e.g. only model weights): unprovided graph inputs are
      # ignored, and the pruned list compiles cleanly.
      live_weights = ctx.used_input_indices([out], [ph_w0, ph_w1, ph_w2])
      self.assertEqual(live_weights, (0, 2))
      pruned_inputs = [[ph_w0, ph_w1, ph_w2][i] for i in live_weights] + [ph_x]
      exe = ctx.compile([out], pruned_inputs)

      # Passthrough output and derived view output both mark their input live.
      self.assertEqual(
          ctx.used_input_indices([ph_w2], [ph_w1, ph_w2]),
          (1,),
      )
      self.assertEqual(
          ctx.used_input_indices([ph_w0.transpose(0, 1)], [ph_w0, ph_w1]),
          (0,),
      )

      # Constant output with no live inputs (both non-empty and empty `inputs`).
      const_out = torch.ones(2, 2, device="tpu")
      self.assertEqual(ctx.used_input_indices([const_out], [ph_w0, ph_w1]), ())
      self.assertEqual(ctx.used_input_indices([const_out], []), ())

      # Traversal-level liveness stays consistent with `compile()` even for ops
      # like integer `isnan` that fold to constants during MLIR lowering.
      isnan_out = torch.isnan(ph_int)
      isnan_live = ctx.used_input_indices([isnan_out], [ph_w1, ph_int])
      isnan_inputs = [[ph_w1, ph_int][i] for i in isnan_live]
      isnan_exe = ctx.compile([isnan_out], isnan_inputs)

    (res,) = exe([w0, w2, x])
    test_utils.assert_close(res.cpu(), (torch.matmul(x, w0) + w2).cpu())
    (isnan_res,) = isnan_exe([[w1_unused, int_x][i] for i in isnan_live])
    self.assertFalse(isnan_res.cpu().any().item())

  def test_prepare_inputs_decouples_sliced_views_and_preserves_layouts(self):
    pool_64 = torch.arange(64, dtype=torch.float32, device="tpu")
    pool_16 = torch.arange(16, dtype=torch.float32, device="tpu") * 3.0
    standalone_8 = torch.full((8,), 5.0, dtype=torch.float32, device="tpu")

    custom_layout = torch.tpu.TpuLayout(minor_to_major=[0, 1])
    cpu_w = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    with torch.tpu.LayoutContext(custom_layout):
      w_custom = cpu_w.to("tpu")
    unused = torch.ones(4, 4, dtype=torch.float32, device="tpu")

    with trace_context.trace_context() as ctx:
      sym_slice, _, sym_w = ctx.prepare_inputs([pool_64[:8], unused, w_custom])
      out = sym_slice[2:6] + sym_w.diagonal()
      exe = ctx.compile([out], [sym_slice, sym_w])

    self.assertEqual(
        exe.input_layouts[1],
        torch.tpu.get_device_layout_if_materialized(w_custom),
    )
    for runtime_arg in (pool_64[:8], pool_16[:8], standalone_8):
      (actual,) = exe([runtime_arg, w_custom])
      expected = runtime_arg.cpu()[2:6] + cpu_w.diagonal()
      test_utils.assert_close(actual.cpu(), expected)

    m = torch.arange(16, dtype=torch.float32, device="tpu").reshape(4, 4)
    torch.accelerator.synchronize()
    with trace_context.trace_context() as ctx:
      sym_m_t, sym_reshaped = ctx.prepare_inputs(
          [m.t(), pool_64[:16].view(4, 4)]
      )
      exe_t = ctx.compile([sym_m_t + sym_reshaped], [sym_m_t, sym_reshaped])

    m2 = torch.arange(16, 32, dtype=torch.float32, device="tpu").reshape(4, 4)
    (actual_t,) = exe_t([m2.t(), pool_16.view(4, 4)])
    test_utils.assert_close(
        actual_t.cpu(), m2.cpu().t() + pool_16.cpu().view(4, 4)
    )

    with trace_context.trace_context() as ctx:
      (sym_w_t,) = ctx.prepare_inputs([w_custom.t()])
      exe_w_t = ctx.compile([sym_w_t + 1.0], [sym_w_t])
    (actual_w_t,) = exe_w_t([w_custom.t()])
    test_utils.assert_close(actual_w_t.cpu(), cpu_w.t() + 1.0)

    # Scalar (0D), empty views over custom-layout storage, and non-default
    # tiled TpuLayouts work.
    scalar = torch.tensor(3.0, device="tpu")
    empty_2d = w_custom[:0]
    tiled_layout = torch.tpu.TpuLayout(minor_to_major=[0, 1], tiles=[[8, 128]])
    with torch.tpu.LayoutContext(tiled_layout):
      tiled_input = torch.ones(8, 128, dtype=torch.float32).to("tpu")
    with trace_context.trace_context() as ctx:
      sym_scalar, sym_empty, sym_tiled = ctx.prepare_inputs(
          [scalar, empty_2d, tiled_input]
      )
      exe_recorded = ctx.compile(
          [sym_scalar + 1.0, sym_empty], [sym_scalar, sym_empty]
      )
      exe_tiled = ctx.compile([sym_tiled * 2.0], [sym_tiled])
    self.assertSequenceEqual(
        exe_tiled.input_layouts,
        (torch.tpu.get_device_layout_if_materialized(tiled_input),),
    )
    res_scalar, res_empty = exe_recorded([scalar, empty_2d])
    (res_tiled,) = exe_tiled([tiled_input])
    test_utils.assert_close(res_scalar.cpu(), torch.tensor(4.0))
    self.assertEqual(tuple(res_empty.shape), (0, 4))
    test_utils.assert_close(res_tiled.cpu(), (tiled_input * 2.0).cpu())

  def test_prepare_inputs_without_recording_layouts(self):
    cpu_w = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    with torch.tpu.LayoutContext(torch.tpu.TpuLayout(minor_to_major=[0, 1])):
      w_custom = cpu_w.to("tpu")
    w_default = cpu_w.to("tpu")

    with trace_context.trace_context() as ctx:
      (sym_w,) = ctx.prepare_inputs([w_custom], record_layouts=False)
      exe = ctx.compile([sym_w * 2.0], [sym_w])

    (actual,) = exe([w_default])
    test_utils.assert_close(actual.cpu(), cpu_w * 2.0)
    # The executable expects the default layout, so an input with another
    # layout is rejected rather than misread.
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=validation
        RuntimeError, "which the program was compiled for"
    ):
      (mismatched,) = exe([w_custom])
      mismatched.cpu()

  def test_prepare_inputs_rejects_cpu_and_fake_tensors(self):
    cpu_tensor = torch.ones(2, 2)
    tpu_tensor = torch.ones(2, 2, device="tpu")
    with fake_tensor.FakeTensorMode() as fake_mode:
      fake_tpu_tensor = fake_mode.from_tensor(tpu_tensor)

    with trace_context.trace_context() as ctx:
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=validation
          RuntimeError, "PrivateUse1|TPU|tpu"
      ):
        ctx.prepare_inputs([cpu_tensor])
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=validation
          NotImplementedError, "FakeTensor"
      ):
        ctx.prepare_inputs([fake_tpu_tensor])

  def test_prepare_inputs_preserves_pinned_host(self):
    pinned = tpu_torch_compile.placeholder(
        [4, 8], torch.float32, is_pinned_host=True
    )
    device_tensor = torch.ones(4, 8, device="tpu")
    with trace_context.trace_context() as ctx:
      sym_pinned, sym_pinned_t, sym_device = ctx.prepare_inputs(
          [pinned, pinned.t(), device_tensor]
      )
    self.assertTrue(tpu_torch_compile.is_pinned_host(sym_pinned))
    self.assertTrue(tpu_torch_compile.is_pinned_host(sym_pinned_t))
    self.assertFalse(tpu_torch_compile.is_pinned_host(sym_device))

  def test_donated_inputs(self):
    x = torch.ones(4, 4, device="tpu") * 5.0
    y = torch.ones(4, 4, device="tpu") * 2.0
    x_donated = torch.ones(4, 4, device="tpu") * 5.0
    torch.accelerator.synchronize()

    with trace_context.trace_context() as ctx:
      ph_x, ph_y = ctx.prepare_inputs([x, y])
      out = ph_x + ph_y
      exe = ctx.compile([out], [ph_x, ph_y], donated_inputs=[0])
      exe_no_donate = ctx.compile([out], [ph_x, ph_y], donated_inputs=None)

    (res,) = exe([x_donated, y])
    test_utils.assert_close(res.cpu(), torch.ones(4, 4) * 7.0)
    test_utils.assert_close(y.cpu(), torch.ones(4, 4) * 2.0)
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=validation
        RuntimeError,
        r"(Buffer has been deleted or donated|cannot start a device to"
        r" host copy from a donated or deleted buffer)",
    ):
      _ = x_donated.cpu()

    (res_no_donate,) = exe_no_donate([x, y])
    test_utils.assert_close(res_no_donate.cpu(), torch.ones(4, 4) * 7.0)
    test_utils.assert_close(x.cpu(), torch.ones(4, 4) * 5.0)

  def test_rebind_inputs_sync_and_async(self):
    x = torch.ones(2, 3, device="tpu")
    state = torch.full((2, 3), 2.0, device="tpu")
    torch.accelerator.synchronize()

    with trace_context.trace_context() as ctx:
      ph_x, ph_state = ctx.prepare_inputs([x, state])
      new_state = ph_state + ph_x
      out = new_state * 3.0
      fut_async = ctx.compile_async(
          [out, new_state],
          [ph_x, ph_state],
          donated_inputs=[1],
          rebind_inputs=[(1, 1)],
      )
      exe_sync = ctx.compile(
          [out, new_state],
          [ph_x, ph_state],
          donated_inputs=[1],
          rebind_inputs=[(1, 1)],
      )
      # Second compile_async hits the compilation cache (`is_ready()` path).
      fut_cached = ctx.compile_async(
          [out, new_state],
          [ph_x, ph_state],
          donated_inputs=[1],
          rebind_inputs=[(1, 1)],
      )

    exe_async = fut_async.result(timeout=60.0)
    exe_cached = fut_cached.result(timeout=60.0)
    for step, exe in enumerate((exe_sync, exe_async, exe_cached), start=1):
      self.assertEqual(exe.rebind_inputs, [(1, 1)])
      outputs = exe([x, state])
      self.assertLen(outputs, 1)
      expected = torch.full((2, 3), 2.0 + step)
      test_utils.assert_close(state.cpu(), expected)
      test_utils.assert_close(outputs[0].cpu(), expected * 3.0)

  def test_trace_context_disables_grad_and_restores_on_exception(self):
    x = torch.ones(4, 4, device="tpu", requires_grad=True)
    prev_mode = torch.tpu.eager_mode
    self.assertTrue(torch.is_grad_enabled())

    with trace_context.trace_context() as ctx:
      self.assertFalse(torch.is_grad_enabled())
      (ph_x,) = ctx.prepare_inputs([x])
      out = ph_x * 3.0
      self.assertFalse(out.requires_grad)
      exe = ctx.compile([out], [ph_x])

    self.assertTrue(torch.is_grad_enabled())
    (res,) = exe([x.detach()])
    test_utils.assert_close(res.cpu(), torch.ones(4, 4) * 3.0)

    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=validation
        ValueError, "boom"
    ):
      with trace_context.trace_context(uses_rng=True):
        self.assertTrue(torch.compiler.is_compiling())
        if torch.compiler.is_compiling():
          raise ValueError("boom")

    self.assertEqual(torch.tpu.eager_mode, prev_mode)
    self.assertFalse(torch.compiler.is_compiling())
    self.assertTrue(torch.is_grad_enabled())

    # Sequential reuse of the same `trace_context` instance works cleanly.
    reusable_ctx = trace_context.trace_context()
    with reusable_ctx as ctx:
      (ph1,) = ctx.prepare_inputs([x])
      exe1 = ctx.compile([ph1 + 1.0], [ph1])
    with reusable_ctx as ctx:
      (ph2,) = ctx.prepare_inputs([x])
      exe2 = ctx.compile([ph2 + 2.0], [ph2])
    test_utils.assert_close(exe1([x.detach()])[0].cpu(), torch.ones(4, 4) * 2.0)
    test_utils.assert_close(exe2([x.detach()])[0].cpu(), torch.ones(4, 4) * 3.0)

  def test_multithreaded_trace_context_concurrency(self):
    num_threads = 4
    barrier = threading.Barrier(num_threads)
    results: list[torch.Tensor | None] = [None] * num_threads
    errors: list[Exception] = []

    def worker(tid: int) -> None:
      try:
        sample = torch.ones(4, 4, device="tpu") * float(tid + 1)
        barrier.wait(timeout=10.0)
        with trace_context.trace_context() as ctx:
          self.assertTrue(torch.compiler.is_compiling())
          self.assertFalse(torch.is_grad_enabled())
          (ph,) = ctx.prepare_inputs([sample])
          out = ph * float(tid + 2)
          fut = ctx.compile_async([out], [ph])
        self.assertTrue(torch.is_grad_enabled())
        exe = fut.result(timeout=60.0)
        (res,) = exe([sample])
        results[tid] = res.cpu()
      # Record any worker exception so the main test thread can fail cleanly.
      except Exception as exc:  # pylint: disable=broad-exception-caught
        errors.append(exc)

    threads = [
        threading.Thread(target=worker, args=(i,)) for i in range(num_threads)
    ]
    for thread in threads:
      thread.start()
    for thread in threads:
      thread.join(timeout=60.0)

    self.assertEmpty(errors)
    self.assertFalse(torch.compiler.is_compiling())
    for tid in range(num_threads):
      expected = torch.ones(4, 4) * float(tid + 1) * float(tid + 2)
      self.assertIsNotNone(results[tid])
      test_utils.assert_close(results[tid], expected)

  def test_shutdown_runtime_drains_async_wait_executor_before_teardown(self):
    _ = torch.zeros(1, device="tpu")
    self.assertTrue(torch.tpu.is_initialized())
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    self.addCleanup(executor.shutdown, wait=True)

    started = threading.Event()
    release = threading.Event()
    shutdown_called = threading.Event()
    events: list[str] = []

    def in_flight_wait() -> None:
      started.set()
      self.assertTrue(release.wait(timeout=10.0))
      events.append("worker_done")

    orig_shutdown = executor.shutdown

    def tracked_shutdown(wait: bool = True, **kwargs) -> None:
      shutdown_called.set()
      orig_shutdown(wait=wait, **kwargs)

    future = executor.submit(in_flight_wait)
    self.assertTrue(started.wait(timeout=10.0))

    with (
        mock.patch.dict(
            sys.modules,
            {
                "torch_tpu._internal.compile.compiler": None,
                "torch_tpu._internal.compile._backend": None,
                "torch_tpu._internal.compile.torch_tpu_compiled_executable": (
                    None
                ),
            },
        ),
        mock.patch.object(
            trace_context,
            "_ASYNC_WAIT_EXECUTOR",
            executor,
        ),
        mock.patch.object(
            executor,
            "shutdown",
            autospec=True,
            side_effect=tracked_shutdown,
        ),
        mock.patch.object(
            _device_module._device_ops_backend,
            "_shutdown_runtime",
            autospec=True,
            side_effect=lambda: events.append("backend_shutdown"),
        ),
    ):
      shutdown_thread = threading.Thread(target=torch.tpu._shutdown_runtime)
      shutdown_thread.start()
      try:
        self.assertTrue(shutdown_called.wait(timeout=10.0))
        self.assertEmpty(events)
      finally:
        release.set()
        shutdown_thread.join(timeout=10.0)
      self.assertFalse(shutdown_thread.is_alive())

    future.result(timeout=10.0)
    self.assertEqual(
        events,
        [
            "worker_done",
            "backend_shutdown",
        ],
    )
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=validation
        RuntimeError, "cannot schedule new futures after shutdown"
    ):
      executor.submit(lambda: None)

  def test_overlapping_trace_context_is_compiling_flag(self):
    # Deterministic non-LIFO interleaving across two threads:
    # A enters -> B enters -> A exits -> B checks is_compiling() -> B exits.
    a_entered = threading.Event()
    b_entered = threading.Event()
    a_exited = threading.Event()
    errors: list[Exception] = []
    b_compiling_after_a_exit: list[bool] = []

    def thread_a() -> None:
      try:
        with trace_context.trace_context():
          a_entered.set()
          self.assertTrue(b_entered.wait(timeout=10.0))
      # Record thread failures so the main test thread can assert on them.
      except Exception as exc:  # pylint: disable=broad-exception-caught
        errors.append(exc)
      finally:
        a_exited.set()

    def thread_b() -> None:
      try:
        self.assertTrue(a_entered.wait(timeout=10.0))
        with trace_context.trace_context():
          b_entered.set()
          self.assertTrue(a_exited.wait(timeout=10.0))
          b_compiling_after_a_exit.append(torch.compiler.is_compiling())
      # Record thread failures so the main test thread can assert on them.
      except Exception as exc:  # pylint: disable=broad-exception-caught
        errors.append(exc)

    ta = threading.Thread(target=thread_a)
    tb = threading.Thread(target=thread_b)
    ta.start()
    tb.start()
    ta.join(timeout=30.0)
    tb.join(timeout=30.0)

    self.assertEmpty(errors)
    self.assertEqual(b_compiling_after_a_exit, [True])
    self.assertFalse(torch.compiler.is_compiling())

    # Also verify the PyTorch <= 2.15 global-flag fallback directly (google3
    # runs on PyTorch >= 2.16 TLS, which skips this branch).
    had_flag = hasattr(torch.compiler, "_is_compiling_flag")
    orig_flag = getattr(torch.compiler, "_is_compiling_flag", False)
    setattr(torch.compiler, "_is_compiling_flag", False)
    try:
      cm_a = trace_context._GlobalCompileFlagSession()  # pylint: disable=protected-access
      cm_b = trace_context._GlobalCompileFlagSession()  # pylint: disable=protected-access
      cm_a.__enter__()
      self.assertTrue(getattr(torch.compiler, "_is_compiling_flag"))
      cm_b.__enter__()
      cm_a.__exit__(None, None, None)
      self.assertTrue(getattr(torch.compiler, "_is_compiling_flag"))
      cm_b.__exit__(None, None, None)
      self.assertFalse(getattr(torch.compiler, "_is_compiling_flag"))
    finally:
      if had_flag:
        setattr(torch.compiler, "_is_compiling_flag", orig_flag)
      else:
        delattr(torch.compiler, "_is_compiling_flag")

  def test_error_calling_methods_outside_active_context(self):
    x = torch.ones(4, 4, device="tpu")

    with trace_context.trace_context() as exited_ctx:
      (ph_x,) = exited_ctx.prepare_inputs([x])
      out = ph_x + 1.0

    unentered_ctx = trace_context.trace_context()
    for ctx_name, inactive_ctx in (
        ("exited", exited_ctx),
        ("unentered", unentered_ctx),
    ):
      for method_name, call in (
          ("prepare_inputs", lambda c=inactive_ctx: c.prepare_inputs([x])),
          (
              "export_mlir_text",
              lambda c=inactive_ctx: c.export_mlir_text([out], [ph_x]),
          ),
          (
              "used_input_indices",
              lambda c=inactive_ctx: c.used_input_indices([out], [ph_x]),
          ),
          ("compile", lambda c=inactive_ctx: c.compile([out], [ph_x])),
          (
              "compile_async",
              lambda c=inactive_ctx: c.compile_async([out], [ph_x]),
          ),
      ):
        with self.subTest(context=ctx_name, method=method_name):
          with self.assertRaisesRegex(  # ASSERT_RAISES_OK=validation
              RuntimeError, "trace_context"
          ):
            call()

  def test_nested_trace_context_and_rng_restoration(self):
    x = torch.ones(4, 4, device="tpu") * 2.0

    with trace_context.trace_context(uses_rng=True) as outer_ctx:
      (ph_outer,) = outer_ctx.prepare_inputs([x])
      r_before = torch.randn_like(ph_outer)

      # Nested context with `uses_rng=True` captures its own RNG graph without
      # disturbing the enclosing context's generator state.
      with trace_context.trace_context(uses_rng=True) as inner_rng_ctx:
        (ph_inner,) = inner_rng_ctx.prepare_inputs([x])
        inner_out = ph_inner * 3.0 + torch.randn_like(ph_inner)
        inner_rng_exe = inner_rng_ctx.compile([inner_out], [ph_inner])

      # Nested context with `uses_rng=False` hides the enclosing generator so
      # random ops fail, while deterministic ops compile cleanly.
      with trace_context.trace_context(uses_rng=False) as inner_det_ctx:
        (ph_det,) = inner_det_ctx.prepare_inputs([x])
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=validation
            RuntimeError, "expected export mode default generator to be set"
        ):
          _ = torch.randn_like(ph_det)
        det_out = ph_det + 5.0
        inner_det_exe = inner_det_ctx.compile([det_out], [ph_det])

      # Exception inside a nested context restores the enclosing context's
      # compiler, autograd, and RNG state.
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=validation
          ValueError, "nested_boom"
      ):
        with trace_context.trace_context(uses_rng=True):
          _ = torch.randn(4, 4, device="tpu")
          if torch.compiler.is_compiling():
            raise ValueError("nested_boom")

      self.assertTrue(torch.compiler.is_compiling())
      self.assertFalse(torch.is_grad_enabled())

      # Executing a compiled callable while the outer context is still active
      # is rejected.
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=validation
          RuntimeError,
          "cannot execute a CompiledExecutable while tracing a compiled graph",
      ):
        inner_det_exe([x])

      # Random ops in the outer context after nested contexts exit continue to
      # chain on the restored outer generator.
      r_after = torch.randn_like(ph_outer)
      outer_out = ph_outer + r_before + r_after
      outer_exe = outer_ctx.compile([outer_out], [ph_outer])

    self.assertFalse(torch.compiler.is_compiling())
    self.assertTrue(torch.is_grad_enabled())

    # Same two draws without nested contexts. Comparing against it fails if a
    # nested context advanced or reset the outer generator.
    with trace_context.trace_context(uses_rng=True) as ref_ctx:
      (ph_ref,) = ref_ctx.prepare_inputs([x])
      ref_out = ph_ref + torch.randn_like(ph_ref) + torch.randn_like(ph_ref)
      ref_exe = ref_ctx.compile([ref_out], [ph_ref])

    (det_res,) = inner_det_exe([x])
    test_utils.assert_close(det_res.cpu(), torch.ones(4, 4) * 7.0)
    self._assert_rng_advances_and_reproduces(inner_rng_exe, [x], seed=101)
    self._assert_rng_advances_and_reproduces(
        outer_exe, [x], seed=202, compare_executable=ref_exe
    )

  def test_error_nested_setup_failure_restores_enclosing_state(self):
    x = torch.ones(4, 4, device="tpu")

    with trace_context.trace_context(uses_rng=True) as outer_ctx:
      (ph,) = outer_ctx.prepare_inputs([x])
      # Fail after `set_export_mode_default_device_generator` has overwritten
      # the thread's generator override so rollback must restore `outer_ctx`'s.
      with mock.patch.object(
          trace_context.tpu_torch_compile,
          "get_device_state_tensor",
          autospec=True,
          side_effect=RuntimeError("injected_failure"),
      ):
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=validation
            RuntimeError, "injected_failure"
        ):
          with trace_context.trace_context(uses_rng=True):
            pass

      # If rollback failed to restore `outer_ctx`'s generator, `randn_like`
      # would draw from the leaked inner generator and `uses_rng` would be
      # False.
      out = ph + torch.randn_like(ph)
      exe = outer_ctx.compile([out], [ph])

    self.assertTrue(exe.uses_rng)
    self._assert_rng_advances_and_reproduces(exe, [x], seed=17)

  def test_nested_inside_external_export_mode_preserves_rng_override(self):
    outer_gen = _device_ops_backend.make_export_mode_placeholder_generator(0)
    outer_state_before = tpu_torch_compile.get_device_state_tensor(outer_gen)
    try:
      tpu_torch_compile.set_export_mode_default_device_generator(outer_gen, 0)
      with execution_mode.set_eager_mode(
          execution_mode.EagerMode._INTERNAL_COMPILE_FX_GRAPH  # pylint: disable=protected-access
      ):
        with trace_context.trace_context(uses_rng=False):
          pass
        with trace_context.trace_context(uses_rng=True):
          _ = torch.randn((4, 4), device="tpu")
        restored = _device_ops_backend.get_default_generator(0)
        self.assertEqual(
            tpu_torch_compile.get_device_state_tensor(restored).data_ptr(),
            outer_state_before.data_ptr(),
        )
    finally:
      tpu_torch_compile.clear_export_mode_default_device_generators()

  @parameterized.named_parameters(
      ("prepare_inputs", lambda ctx: ctx.prepare_inputs([])),
      ("export_mlir_text", lambda ctx: ctx.export_mlir_text([], [])),
      ("used_input_indices", lambda ctx: ctx.used_input_indices([], [])),
      ("compile", lambda ctx: ctx.compile([], [])),
      ("compile_async", lambda ctx: ctx.compile_async([], [])),
  )
  def test_error_enclosing_context_method_rejected_while_nested(self, call):
    with trace_context.trace_context() as outer_ctx:
      with trace_context.trace_context():
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=validation
            RuntimeError, "innermost active"
        ):
          call(outer_ctx)

  def test_error_non_lifo_exit_rejected(self):
    x = torch.ones(4, 4, device="tpu")
    with trace_context.trace_context() as outer_ctx:
      (ph_outer,) = outer_ctx.prepare_inputs([x])
      with trace_context.trace_context() as inner_ctx:
        (ph_inner,) = inner_ctx.prepare_inputs([x])
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=validation
            RuntimeError, "inner nested contexts"
        ):
          outer_ctx.__exit__(None, None, None)
        # Inner context remains usable and exits cleanly in LIFO order.
        inner_exe = inner_ctx.compile([ph_inner + 2.0], [ph_inner])
      outer_exe = outer_ctx.compile([ph_outer + 1.0], [ph_outer])
    test_utils.assert_close(inner_exe([x])[0].cpu(), torch.ones(4, 4) * 3.0)
    test_utils.assert_close(outer_exe([x])[0].cpu(), torch.ones(4, 4) * 2.0)

  def test_error_nested_scope_and_reentry_guards(self):
    x = torch.ones(4, 4, device="tpu")

    with trace_context.trace_context() as outer_ctx:
      (ph_outer,) = outer_ctx.prepare_inputs([x])
      outer_out = ph_outer + 1.0

      # Re-entering the same active instance raises RuntimeError without
      # invalidating the active context.
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=validation
          RuntimeError, "already active"
      ):
        with outer_ctx:
          pass

      with trace_context.trace_context() as inner_ctx:
        (ph_inner,) = inner_ctx.prepare_inputs([x])
        inner_out = ph_inner + 2.0

        # Placeholders prepared in the outer context are rejected as inputs to
        # the inner context.
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=validation
            ValueError, "to be a symbolic tensor returned by"
        ):
          inner_ctx.compile([outer_out], [ph_outer])

        inner_exe = inner_ctx.compile([inner_out], [ph_inner])

      # Once the inner context exits, the outer context is innermost again.
      outer_exe = outer_ctx.compile([outer_out], [ph_outer])

    (inner_res,) = inner_exe([x])
    (outer_res,) = outer_exe([x])
    test_utils.assert_close(inner_res.cpu(), torch.ones(4, 4) * 3.0)
    test_utils.assert_close(outer_res.cpu(), torch.ones(4, 4) * 2.0)

  def test_error_compile_argument_validation(self):
    tpu_tensor = torch.ones(2, 2, device="tpu")
    cpu_tensor = torch.ones(2, 2)
    torch.accelerator.synchronize()
    with trace_context.trace_context() as ctx:
      ph, ph2 = ctx.prepare_inputs([tpu_tensor, tpu_tensor])
      out = ph + 1.0
      out_both = ph + ph2

      invalid_calls = (
          (
              "prepare_bare_tensor",
              TypeError,
              "sequence of torch.Tensor",
              lambda: ctx.prepare_inputs(tpu_tensor),  # pytype: disable=wrong-arg-types
          ),
          (
              "prepare_set_inputs",
              TypeError,
              "sequence of torch.Tensor",
              # Intentionally pass a set to verify runtime validation.
              lambda: ctx.prepare_inputs({tpu_tensor}),  # pytype: disable=wrong-arg-types  # pyrefly: ignore[bad-argument-type]
          ),
          (
              "prepare_str_inputs",
              TypeError,
              "sequence of torch.Tensor",
              # Intentionally pass a str (a Sequence) to verify validation.
              lambda: ctx.prepare_inputs("abc"),  # pytype: disable=wrong-arg-types  # pyrefly: ignore[bad-argument-type]
          ),
          (
              "prepare_string_element",
              TypeError,
              "incompatible",
              lambda: ctx.prepare_inputs(["not_a_tensor"]),  # pytype: disable=wrong-arg-types
          ),
          (
              "empty_outputs",
              ValueError,
              "at least one tensor",
              lambda: ctx.compile([], [ph]),
          ),
          (
              "empty_outputs_async",
              ValueError,
              "at least one tensor",
              lambda: ctx.compile_async([], [ph]),
          ),
          (
              "donated_non_sequence",
              TypeError,
              "sequence of int",
              lambda: ctx.compile(
                  [out],
                  [ph],
                  # Intentionally pass a dict to verify runtime validation.
                  donated_inputs={0: "x"},  # pytype: disable=wrong-arg-types  # pyrefly: ignore[bad-argument-type]
              ),
          ),
          (
              "donated_bool",
              TypeError,
              "donated_inputs entry to be an int",
              lambda: ctx.compile([out], [ph], donated_inputs=[False]),
          ),
          (
              "donated_out_of_range",
              IndexError,
              "out of range",
              lambda: ctx.compile([out], [ph], donated_inputs=[1]),
          ),
          (
              "donated_negative",
              IndexError,
              "out of range",
              lambda: ctx.compile([out], [ph], donated_inputs=[-1]),
          ),
          (
              "donated_duplicate",
              ValueError,
              "duplicate indices",
              lambda: ctx.compile([out_both], [ph, ph2], donated_inputs=[0, 0]),
          ),
          (
              "non_sequence_outputs",
              TypeError,
              "sequence of torch.Tensor",
              lambda: ctx.compile(out, [ph]),  # pytype: disable=wrong-arg-types
          ),
          (
              "non_placeholder_input",
              ValueError,
              "to be a symbolic tensor returned by",
              lambda: ctx.compile([out + 1.0], [out]),
          ),
          (
              "cpu_input",
              ValueError,
              "to be a symbolic tensor returned by",
              lambda: ctx.compile([out], [cpu_tensor]),
          ),
          (
              "derived_transpose_view_input",
              ValueError,
              "got a derived view",
              lambda: ctx.compile([ph.t() + 1.0], [ph.t()]),
          ),
          (
              "duplicate_input",
              ValueError,
              r"duplicate tensor at `inputs\[1\]`",
              lambda: ctx.compile([ph + ph], [ph, ph]),
          ),
          (
              "cow_duplicate_input",
              ValueError,
              r"duplicate tensor at `inputs\[1\]`",
              lambda: ctx.compile(
                  [ph + ph], [ph, torch.ops.aten._lazy_clone(ph)]
              ),
          ),
          (
              "materialized_output",
              ValueError,
              "got an already-materializing tensor",
              lambda: ctx.compile([tpu_tensor], [ph]),
          ),
          (
              "missing_input",
              RuntimeError,
              "failed to validate and reorder traversal inputs",
              lambda: ctx.compile([out_both], [ph]),
          ),
      )
      for case_name, exc_type, pattern, call in invalid_calls:
        with self.subTest(case=case_name):
          with self.assertRaisesRegex(  # ASSERT_RAISES_OK=validation
              exc_type, pattern
          ):
            call()

  def test_forbid_in_torch_compile(self):
    tpu_tensor = torch.ones(2, 2, device="tpu")

    precreated_ctx = trace_context.trace_context()

    def _enter(context_manager, x):
      with context_manager:
        return x + 1.0

    for case_name, fn in (
        ("trace_context", lambda x: _enter(trace_context.trace_context(), x)),
        ("precreated_trace_context", lambda x: _enter(precreated_ctx, x)),
        ("prepare_inputs", lambda x: precreated_ctx.prepare_inputs([x])),
        (
            "export_mlir_text",
            lambda x: precreated_ctx.export_mlir_text([x], [x]),
        ),
        (
            "used_input_indices",
            lambda x: precreated_ctx.used_input_indices([x], [x]),
        ),
        ("compile", lambda x: precreated_ctx.compile([x], [x])),
        ("compile_async", lambda x: precreated_ctx.compile_async([x], [x])),
    ):
      with self.subTest(case=case_name):
        torch._dynamo.reset()
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=validation
            AssertionError, _FORBIDDEN_IN_COMPILE_REGEX
        ):
          torch.compile(fn, backend="tpu")(tpu_tensor)

  def test_batched_input_identity_validation(self):
    x = torch.arange(8, dtype=torch.float32, device="tpu").reshape(2, 4)

    # Unmutated placeholders succeed under `torch.inference_mode()`, while
    # in-place mutations are rejected as ValueError.
    with torch.inference_mode():
      with trace_context.trace_context() as ctx:
        (ph,) = ctx.prepare_inputs([x])
        out = ph * 2.0
        mlir_text = ctx.export_mlir_text([out], [ph])
        exe = ctx.compile([out], [ph])
        ph.add_(1.0)
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=validation
            ValueError, "modified in-place"
        ):
          ctx.compile([ph + 1.0], [ph])
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=validation
            ValueError, "modified in-place"
        ):
          ctx.export_mlir_text([ph + 1.0], [ph])
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=validation
            ValueError, "modified in-place"
        ):
          ctx.used_input_indices([ph + 1.0], [ph])
      self.assertIn("stablehlo", mlir_text)
      test_utils.assert_close(exe([x])[0].cpu(), (x * 2.0).cpu())

    # `.data`, `copy_` aliasing (concrete and placeholder), and functional
    # `batch_norm` (`bump_version=false`) are all caught by buffer identity.
    with trace_context.trace_context() as ctx:
      ph_data, ph_copy_concrete, ph_copy_ph, ph_other = ctx.prepare_inputs(
          [x, x, x, x]
      )
      ph_data.data.add_(1.0)
      ph_copy_concrete.copy_(x)
      ph_copy_ph.copy_(ph_other)
      for name, bad_in in (
          ("data_mutation", ph_data),
          ("copy_concrete_alias", ph_copy_concrete),
          ("copy_placeholder_alias", ph_copy_ph),
      ):
        with self.subTest(case=name):
          with self.assertRaisesRegex(  # ASSERT_RAISES_OK=validation
              ValueError, "modified in-place"
          ):
            ctx.compile([bad_in + 1.0], [bad_in])

    bn_x = torch.randn(2, 4, 2, 2, device="tpu")
    running_mean = torch.zeros(4, device="tpu")
    running_var = torch.ones(4, device="tpu")
    with trace_context.trace_context() as ctx:
      ph_bn_x, ph_mean, ph_var = ctx.prepare_inputs(
          [bn_x, running_mean, running_var]
      )
      bn_out = torch.nn.functional.batch_norm(
          ph_bn_x, ph_mean, ph_var, training=True
      )
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=validation
          ValueError, "modified in-place"
      ):
        ctx.compile([bn_out], [ph_bn_x, ph_mean, ph_var])

  def test_uses_rng_active_and_reproducible(self):
    custom_layout = torch.tpu.TpuLayout(minor_to_major=[0, 1])
    with torch.tpu.LayoutContext(custom_layout):
      x = torch.zeros(16, 16).to("tpu")

    with trace_context.trace_context(uses_rng=True) as ctx:
      (ph_x,) = ctx.prepare_inputs([x])
      out = ph_x + torch.randn_like(ph_x)
      mlir_text = ctx.export_mlir_text([out], [ph_x])
      self.assertIn("stablehlo", mlir_text)
      self.assertIn("%arg0", mlir_text)
      self.assertIn("%arg1", mlir_text)
      exe = ctx.compile([out], [ph_x])

    with trace_context.trace_context(uses_rng=True) as ctx:
      (ph_x_async,) = ctx.prepare_inputs([x])
      out_async = (ph_x_async + torch.randn_like(ph_x_async)) * 2.0
      async_future = ctx.compile_async([out_async], [ph_x_async])

    async_exe = async_future.result(timeout=30.0)
    self.assertTrue(exe.uses_rng)
    self.assertTrue(async_exe.uses_rng)
    self.assertSequenceEqual(
        exe.input_layouts,
        (torch.tpu.get_device_layout_if_materialized(x),),
    )

    restored_raw = trace_context.CompiledExecutable.deserialize(
        exe.serialize(),
        uses_rng=exe.uses_rng,
        subslice_origin=exe.subslice_origin,
    )
    self.assertTrue(restored_raw.uses_rng)
    self.assertEqual(restored_raw.input_layouts, exe.input_layouts)
    self._assert_rng_advances_and_reproduces(
        exe, [x], seed=42, compare_executable=restored_raw
    )
    self._assert_rng_advances_and_reproduces(async_exe, [x], seed=77)

  def test_uses_rng_zero_user_inputs(self):
    with trace_context.trace_context(uses_rng=True) as ctx:
      out = torch.randn((8, 8), device="tpu")
      exe = ctx.compile([out], [])

    self.assertTrue(exe.uses_rng)
    self.assertEmpty(exe.input_layouts)
    self._assert_rng_advances_and_reproduces(exe, [], seed=123)

  def test_uses_rng_empty_tensor(self):
    with trace_context.trace_context(uses_rng=True) as ctx:
      out = torch.randn((0, 4), device="tpu")
      mlir_text = ctx.export_mlir_text([out], [])
      exe = ctx.compile([out], [])

    self.assertIn("stablehlo", mlir_text)
    (res,) = exe([])
    self.assertEqual(tuple(res.shape), (0, 4))

  def test_uses_rng_dead_generator_pruning(self):
    x = torch.ones(4, 4, device="tpu")

    with trace_context.trace_context(uses_rng=True) as ctx:
      (ph_x,) = ctx.prepare_inputs([x])
      out = ph_x + 3.0
      mlir_text = ctx.export_mlir_text([out], [ph_x])
      exe = ctx.compile([out], [ph_x])

    self.assertFalse(exe.uses_rng)
    self.assertIn("%arg0", mlir_text)
    self.assertNotIn("%arg1", mlir_text)
    (res,) = exe([x])
    test_utils.assert_close(res.cpu(), torch.ones(4, 4) * 4.0)

  def test_uses_rng_deterministic_graph_not_poisoned_by_earlier_rng(self):
    x = torch.ones(4, 4, device="tpu")

    with trace_context.trace_context(uses_rng=True) as ctx:
      (ph_x,) = ctx.prepare_inputs([x])
      out_rng = ph_x + torch.randn_like(ph_x)
      out_det = ph_x * 2.0
      exe_rng = ctx.compile([out_rng], [ph_x])
      mlir_det = ctx.export_mlir_text([out_det], [ph_x])
      exe_det = ctx.compile([out_det], [ph_x])

    self.assertTrue(exe_rng.uses_rng)
    self.assertFalse(exe_det.uses_rng)
    self.assertIn("%arg0", mlir_det)
    self.assertNotIn("%arg1", mlir_det)

    # Running `exe_det` must not advance the default TPU RNG state.
    torch.tpu.manual_seed(99)
    (before,) = exe_rng([x])
    torch.tpu.manual_seed(99)
    (det_res,) = exe_det([x])
    (after,) = exe_rng([x])
    test_utils.assert_close(det_res.cpu(), torch.ones(4, 4) * 2.0)
    test_utils.assert_close(before.cpu(), after.cpu())

  def test_uses_rng_failed_compile_does_not_poison_block(self):
    x = torch.zeros(4, 4, device="tpu")

    with trace_context.trace_context(uses_rng=True) as ctx:
      ph_x, ph_y = ctx.prepare_inputs([x, x])
      out = ph_x + ph_y + torch.randn_like(ph_x)
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=validation
          RuntimeError, "failed to validate and reorder traversal inputs"
      ):
        ctx.compile([out], [ph_x])
      # A failed compile must not commit RNG state or poison the block.
      exe = ctx.compile([out], [ph_x, ph_y])

    self.assertTrue(exe.uses_rng)
    self._assert_rng_advances_and_reproduces(exe, [x, x], seed=314)

  def test_eager_rng_state_apis_raise_inside_trace_context(self):
    with trace_context.trace_context(uses_rng=True):
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=validation
          RuntimeError, "not supported on an export-mode TPU generator"
      ):
        torch.tpu.get_rng_state()
    with trace_context.trace_context(uses_rng=False):
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=validation
          RuntimeError, "not supported on an export-mode TPU generator"
      ):
        torch.tpu.initial_seed()


if __name__ == "__main__":
  absltest.main()
