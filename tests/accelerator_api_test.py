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

"""Systematic tests for torch.accelerator.* APIs supported by TorchTPU."""

from collections import OrderedDict
import concurrent.futures
import gc
import os
import threading
import time
from typing import Any, TypeAlias
import warnings

from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch_tpu._internal import execution_mode
from torch_tpu._internal import sync
from torch_tpu._internal import testing as tt_testing
from torch_tpu._internal.device import _device_ops_backend
from torch_tpu._internal.utils import annotations
from torch_tpu._internal.utils import test_utils as utils
from torch_tpu._internal.utils import utils as tt_utils
from tests import seed_test_utils

EagerMode: TypeAlias = execution_mode.EagerMode
_EagerMode: TypeAlias = execution_mode._EagerMode


def setUpModule():
  # Compare torch.accelerator APIs with the internal torch.tpu APIs they use.
  annotations._internal_apis_allowed_for_testing = True  # pylint: disable=protected-access


def _usable_device_count() -> int:
  """Returns the number of devices this process uses (PJRT addressable)."""
  return _device_ops_backend.get_addressable_device_count()


class AcceleratorDeviceTest(seed_test_utils.RepeatableTest):
  """Tests device and availability APIs in torch.accelerator."""

  def setUp(self):
    super().setUp()
    tt_testing.reset_eager_state()
    self._orig_device_index = torch.accelerator.current_device_index()

  def tearDown(self):
    torch.accelerator.set_device_index(self._orig_device_index)
    super().tearDown()

  def test_current_accelerator(self):
    acc_default = torch.accelerator.current_accelerator()
    self.assertIsInstance(acc_default, torch.device)
    self.assertEqual(acc_default, torch.device("tpu"))
    self.assertIsNone(acc_default.index)

    acc_unchecked = torch.accelerator.current_accelerator(check_available=False)
    self.assertEqual(acc_unchecked, torch.device("tpu"))

    acc_checked = torch.accelerator.current_accelerator(check_available=True)
    self.assertEqual(acc_checked, torch.device("tpu"))

  def test_is_available(self):
    avail = torch.accelerator.is_available()
    self.assertIsInstance(avail, bool)
    self.assertTrue(avail)
    self.assertEqual(avail, torch.tpu.is_available())
    self.assertEqual(avail, torch.accelerator.device_count() > 0)

  def test_device_count(self):
    count = torch.accelerator.device_count()
    self.assertIsInstance(count, int)
    self.assertGreater(count, 0)
    self.assertEqual(count, torch.tpu.device_count())
    self.assertGreaterEqual(count, _usable_device_count())

  def test_current_device_index(self):
    idx = torch.accelerator.current_device_index()
    self.assertIsInstance(idx, int)
    self.assertGreaterEqual(idx, 0)
    self.assertLess(idx, torch.accelerator.device_count())
    self.assertEqual(idx, torch.tpu.current_device())

  def test_current_device_idx_deprecated(self):
    with self.assertWarnsRegex(
        FutureWarning, "Use `current_device_index` instead"
    ):
      idx = torch.accelerator.current_device_idx()
    self.assertIsInstance(idx, int)
    self.assertEqual(idx, torch.accelerator.current_device_index())

  def test_set_device_index(self):
    for valid_device in (0, "tpu:0", torch.device("tpu", 0)):
      with self.subTest(valid_device=valid_device):
        torch.accelerator.set_device_index(valid_device)
        self.assertEqual(torch.accelerator.current_device_index(), 0)

    if _usable_device_count() > 1:
      for device_one in (1, "tpu:1", torch.device("tpu", 1)):
        with self.subTest(device_one=device_one):
          torch.accelerator.set_device_index(device_one)
          self.assertEqual(torch.accelerator.current_device_index(), 1)
          torch.accelerator.set_device_index(0)
          self.assertEqual(torch.accelerator.current_device_index(), 0)

    # Negative index is a documented no-op in C++ at::accelerator::setDeviceIndex.
    before_idx = torch.accelerator.current_device_index()
    torch.accelerator.set_device_index(-1)
    self.assertEqual(torch.accelerator.current_device_index(), before_idx)

    # Positional-only parameter enforcement.
    with self.assertRaises(  # ASSERT_RAISES_OK=Positional-only API check
        TypeError
    ):
      torch.accelerator.set_device_index(device=0)  # pytype: disable=wrong-keyword-args

    # Unindexed device raises ValueError.
    for unindexed in ("tpu", torch.device("tpu")):
      with self.subTest(unindexed=unindexed):
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=PyTorch accelerator API contract check
            ValueError,
            "Expected a torch.device with a specified index or an integer",
        ):
          torch.accelerator.set_device_index(unindexed)

    # Mismatched device type raises ValueError.
    for wrong_type in ("cpu", "cpu:0", torch.device("cpu", 0)):
      with self.subTest(wrong_type=wrong_type):
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=PyTorch accelerator API contract check
            ValueError, "doesn't match the current accelerator"
        ):
          torch.accelerator.set_device_index(wrong_type)

    # The first unusable index raises, with a hint if the device is visible.
    out_of_range = _usable_device_count()
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=PyTorch accelerator API contract check
        RuntimeError,
        "is not supported yet"
        if out_of_range < torch.accelerator.device_count()
        else "",
    ):
      torch.accelerator.set_device_index(out_of_range)

  def test_set_device_idx_deprecated(self):
    for valid_device in (0, "tpu:0", torch.device("tpu", 0)):
      with self.subTest(valid_device=valid_device):
        with self.assertWarnsRegex(
            FutureWarning, "Use `set_device_index` instead"
        ):
          torch.accelerator.set_device_idx(valid_device)
        self.assertEqual(torch.accelerator.current_device_index(), 0)

    with self.assertRaises(  # ASSERT_RAISES_OK=Positional-only API check
        TypeError
    ):
      with self.assertWarnsRegex(
          FutureWarning, "Use `set_device_index` instead"
      ):
        torch.accelerator.set_device_idx(device=0)  # pytype: disable=wrong-keyword-args

  def test_device_index_context_manager(self):
    initial_idx = torch.accelerator.current_device_index()

    # None is a no-op context manager.
    with torch.accelerator.device_index(None):
      self.assertEqual(torch.accelerator.current_device_index(), initial_idx)
    self.assertEqual(torch.accelerator.current_device_index(), initial_idx)

    # Valid device index 0 enters and restores cleanly.
    with torch.accelerator.device_index(0):
      self.assertEqual(torch.accelerator.current_device_index(), 0)
    self.assertEqual(torch.accelerator.current_device_index(), initial_idx)

    # If multiple devices are available, verify switching and restoration
    # including when an exception occurs inside the block.
    if _usable_device_count() > 1:
      with torch.accelerator.device_index(0):
        self.assertEqual(torch.accelerator.current_device_index(), 0)
        with torch.accelerator.device_index(1):
          self.assertEqual(torch.accelerator.current_device_index(), 1)
        self.assertEqual(torch.accelerator.current_device_index(), 0)

      with self.assertRaises(  # ASSERT_RAISES_OK=Context manager cleanup test
          ZeroDivisionError
      ):
        with torch.accelerator.device_index(1):
          self.assertEqual(torch.accelerator.current_device_index(), 1)
          _ = 1 / 0
      self.assertEqual(torch.accelerator.current_device_index(), initial_idx)

    # Positional-only parameter enforcement.
    with self.assertRaises(  # ASSERT_RAISES_OK=Positional-only API check
        TypeError
    ):
      torch.accelerator.device_index(device=0)  # pytype: disable=wrong-keyword-args

    # Negative or out-of-range device index raises RuntimeError on context entry.
    for bad_index in (-1, _usable_device_count()):
      with self.subTest(bad_index=bad_index):
        with self.assertRaises(  # ASSERT_RAISES_OK=PyTorch accelerator API contract check
            RuntimeError
        ):
          with torch.accelerator.device_index(bad_index):
            pass

  def test_tensor_device_index_matches_requested_device(self):
    """Verifies tensors created on tpu:N report device index N.

    Regression test: the TPU allocator and MakeTensor used to tag every tensor
    as device 0 regardless of the device it was created on. PyTorch's structured
    kernels set a device guard from the output tensor's device, so a mis-tagged
    tensor caused subsequent ops to be recorded on device 0's events queue while
    their inputs lived on device N's queue, which raced during materialization.
    """
    num_devices = _usable_device_count()
    if num_devices < 2:
      self.skipTest(
          "Requires multiple devices to verify device index metadata."
      )
    idx = num_devices - 1
    dev = torch.device("tpu", idx)
    with torch.accelerator.device_index(idx):
      empty = torch.empty(10, device=dev)
      ones = torch.ones(10, device=dev)
      rand = torch.rand(10, device=dev)
      scaled = ones * 2
      stacked = torch.stack([ones, rand])
    for name, t in [
        ("empty", empty),
        ("ones", ones),
        ("rand", rand),
        ("mul", scaled),
        ("stack", stacked),
    ]:
      self.assertEqual(t.device.index, idx, msg=f"{name}.device = {t.device}")

  def test_device_index_context_manager_torch_compile(self):
    # Dynamo fullgraph support for torch.accelerator.device_index was added in
    # PyTorch 2.14 (AcceleratorDeviceIndexVariable); older PyTorch versions
    # graph-break on device_index.__init__.
    supports_fullgraph = tt_utils.parse_version(torch.__version__) >= (
        2,
        14,
        0,
    )

    @torch.compile(backend="tpu", fullgraph=supports_fullgraph)
    def fn(x):
      with torch.accelerator.device_index(0):
        return x + 1

    x = torch.ones(4, device="tpu")
    y = fn(x)
    utils.assert_close(y.cpu(), torch.full((4,), 2.0))

  def test_invalid_tpu_device_index_raises(self):
    """Verifies out-of-range or invalid TPU device indices raise errors."""
    bad_idx = max(7, torch.accelerator.device_count())
    invalid_ops = [
        ("zeros_str", lambda: torch.zeros(2, device=f"tpu:{bad_idx}")),
        (
            "zeros_device",
            lambda: torch.zeros(2, device=torch.device("tpu", bad_idx)),
        ),
        ("ones", lambda: torch.ones(2, device=f"tpu:{bad_idx}")),
        ("empty", lambda: torch.empty(2, device=f"tpu:{bad_idx}")),
        ("full", lambda: torch.full((2,), 1.0, device=f"tpu:{bad_idx}")),
        (
            "empty_strided",
            lambda: torch.empty_strided((2,), (1,), device=f"tpu:{bad_idx}"),
        ),
        (
            "tril_indices",
            lambda: torch.tril_indices(2, 2, device=f"tpu:{bad_idx}"),
        ),
        (
            "efficientzerotensor",
            lambda: torch._efficientzerotensor((2,), device=f"tpu:{bad_idx}"),
        ),
        ("cpu_to_int", lambda: torch.zeros(2).to(bad_idx)),
        ("cpu_to_str", lambda: torch.zeros(2).to(f"tpu:{bad_idx}")),
        (
            "cpu_to_device",
            lambda: torch.zeros(2).to(torch.device("tpu", bad_idx)),
        ),
        ("tpu_to_int", lambda: torch.zeros(2, device="tpu:0").to(bad_idx)),
        (
            "tpu_to_str",
            lambda: torch.zeros(2, device="tpu:0").to(f"tpu:{bad_idx}"),
        ),
        (
            "get_memory_info_int",
            lambda: torch.accelerator.get_memory_info(bad_idx),
        ),
        (
            "get_memory_info_str",
            lambda: torch.accelerator.get_memory_info(f"tpu:{bad_idx}"),
        ),
        (
            "get_memory_info_neg",
            lambda: torch.accelerator.get_memory_info(-2),
        ),
    ]
    for name, fn in invalid_ops:
      with self.subTest(op=name):
        with self.assertRaises(  # ASSERT_RAISES_OK=Invalid device index check
            (RuntimeError, ValueError)
        ):
          fn()

  def test_valid_tpu_device_index_succeeds(self):
    """Verifies valid TPU device specifications succeed."""
    for dev in ("tpu", "tpu:0", torch.device("tpu", 0)):
      with self.subTest(device=dev):
        self.assertEqual(torch.zeros(2, device=dev).device.index, 0)
        self.assertEqual(torch.ones(2, device=dev).device.index, 0)
        self.assertEqual(torch.empty(2, device=dev).device.index, 0)
        self.assertEqual(torch.full((2,), 1.0, device=dev).device.index, 0)
        self.assertEqual(
            torch.empty_strided((2,), (1,), device=dev).device.index, 0
        )
        self.assertEqual(torch.tril_indices(2, 2, device=dev).device.index, 0)
        self.assertEqual(
            torch._efficientzerotensor((2,), device=dev).device.index, 0
        )

    for to_target in ("tpu", "tpu:0", torch.device("tpu", 0), 0):
      with self.subTest(to_target=to_target):
        cpu_to_tpu = torch.zeros(2).to(to_target)
        self.assertEqual(cpu_to_tpu.device, torch.device("tpu", 0))
        tpu_to_tpu = torch.zeros(2, device="tpu:0").to(to_target)
        self.assertEqual(tpu_to_tpu.device, torch.device("tpu", 0))
        free_bytes, total_bytes = torch.accelerator.get_memory_info(to_target)
        self.assertGreater(total_bytes, 0)
        self.assertGreaterEqual(free_bytes, 0)


class AcceleratorStreamAndSyncTest(seed_test_utils.RepeatableTest):
  """Tests stream and synchronization APIs in torch.accelerator."""

  def setUp(self):
    super().setUp()
    tt_testing.reset_eager_state()
    self.old_eager_mode = execution_mode.eager_mode
    execution_mode.eager_mode = EagerMode.DEFER_AND_FUSE
    self._orig_stream = torch.accelerator.current_stream()

  def tearDown(self):
    torch.accelerator.set_stream(self._orig_stream)
    execution_mode.eager_mode = self.old_eager_mode
    super().tearDown()

  def test_current_stream(self):
    for device_arg in (
        None,
        0,
        "tpu",
        "tpu:0",
        torch.device("tpu"),
        torch.device("tpu", 0),
    ):
      with self.subTest(device_arg=device_arg):
        s = (
            torch.accelerator.current_stream()
            if device_arg is None
            else torch.accelerator.current_stream(device_arg)
        )
        self.assertIsInstance(s, torch.Stream)
        self.assertEqual(s.device, torch.device("tpu", 0))
        self.assertEqual(s.device_index, 0)
        self.assertEqual(s, torch.tpu.current_stream())

    # Positional-only parameter enforcement.
    with self.assertRaises(  # ASSERT_RAISES_OK=Positional-only API check
        TypeError
    ):
      torch.accelerator.current_stream(device=0)  # pytype: disable=wrong-keyword-args

    # Mismatched device type raises ValueError.
    for wrong_type in ("cpu", torch.device("cpu"), torch.device("cpu", 0)):
      with self.subTest(wrong_type=wrong_type):
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=PyTorch accelerator API contract check
            ValueError, "doesn't match the current accelerator"
        ):
          torch.accelerator.current_stream(wrong_type)

    # Out-of-range or negative index raises RuntimeError.
    for bad_index in (-1, _usable_device_count(), 100):
      with self.subTest(bad_index=bad_index):
        with self.assertRaises(  # ASSERT_RAISES_OK=PyTorch accelerator API contract check
            RuntimeError
        ):
          torch.accelerator.current_stream(bad_index)

  def test_set_stream(self):
    default_stream = torch.accelerator.current_stream()
    new_tpu_stream = torch.tpu.Stream()
    dummy = torch.empty(1, device="tpu")
    new_generic_stream = torch.Stream(device=dummy.device)
    del dummy

    # Setting a TpuStream updates current_stream.
    torch.accelerator.set_stream(new_tpu_stream)
    self.assertEqual(torch.accelerator.current_stream(), new_tpu_stream)
    self.assertEqual(torch.tpu.current_stream(), new_tpu_stream)

    # Setting a generic torch.Stream updates current_stream.
    torch.accelerator.set_stream(new_generic_stream)
    self.assertEqual(torch.accelerator.current_stream(), new_generic_stream)

    # Restoring default stream.
    torch.accelerator.set_stream(default_stream)
    self.assertEqual(torch.accelerator.current_stream(), default_stream)

    # Switching away from a stream via set_stream materializes pending lazy ops
    # on that stream in the background.
    x = torch.ones(4, device="tpu")
    self.assertFalse(sync.is_materializing(x))
    torch.accelerator.set_stream(new_tpu_stream)

    time_slept = 0.0
    while time_slept < 30.0 and not sync.is_materializing(x):
      time.sleep(0.1)
      time_slept += 0.1
    self.assertLess(
        time_slept,
        30.0,
        "tensor did not start materializing within 30.0 seconds",
    )

    torch.accelerator.set_stream(default_stream)

  def test_set_stream_defers_materialization_error(self):
    device = torch.device("tpu", torch.accelerator.current_device_index())
    default_stream = torch.accelerator.current_stream(device)

    seed = torch.ones(1, dtype=torch.int8, device=device)
    _ = seed.cpu()  # Materialize seed so cumsum is the only failing op.

    # Switching away from a stream with a synchronous materialization failure
    # must not raise during set_stream; the error is preserved for the next
    # sync on the exited stream.
    side_stream = torch.tpu.Stream(device=device)
    bad = seed.expand(1 << 31).cumsum(0, dtype=torch.int8)
    torch.accelerator.set_stream(side_stream)
    self.assertEqual(torch.accelerator.current_stream(device), side_stream)
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=tests deferred stream error
        NotImplementedError, "expected scan dimension size"
    ):
      default_stream.synchronize()
    default_stream.synchronize()
    del bad
    torch.accelerator.set_stream(default_stream)

  def test_autograd_stream_guard_does_not_terminate_on_backward_error(self):
    device = torch.device("tpu", torch.accelerator.current_device_index())
    seed = torch.ones(1, dtype=torch.int8, device=device)
    _ = seed.cpu()  # Materialize seed so cumsum is the only failing op.

    # Exiting autograd's C++ OptionalStreamGuard on a non-default stream with
    # a failing deferred op must not call std::terminate() from noexcept
    # ~InlineStreamGuard().
    class _FailingBackwardFn(torch.autograd.Function):
      fail_backward = False
      keep = []

      @staticmethod
      def forward(ctx, x):
        return x * 2.0

      @staticmethod
      def backward(ctx, grad_out):
        if _FailingBackwardFn.fail_backward:
          _FailingBackwardFn.keep.append(
              seed.expand((1 << 31) + 1).cumsum(0, dtype=torch.int8)
          )
        return grad_out * 2.0

    autograd_stream = torch.tpu.Stream(device=device)
    with torch.tpu.stream(autograd_stream):
      x = torch.ones((4, 4), device=device, requires_grad=True)
      y = _FailingBackwardFn.apply(x)
      gy = torch.ones((4, 4), device=device)
    torch.accelerator.synchronize()
    y.backward(gy, retain_graph=True)
    torch.accelerator.synchronize()
    x.grad = None

    _FailingBackwardFn.fail_backward = True
    try:
      y.backward(gy)
      # Autograd post-processing records a leaf-stream event on autograd_stream
      # to sync the caller stream, consuming the stream future into an
      # OkCallback event; the failing tensor itself still carries the error.
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=tests deferred backward error
          NotImplementedError, "expected scan dimension size"
      ):
        _ = _FailingBackwardFn.keep[0].cpu()
    finally:
      _FailingBackwardFn.keep.clear()
      torch.accelerator.synchronize()

  def test_stream_context_allows_fx_trace(self):
    device = torch.device("tpu", torch.accelerator.current_device_index())
    default_stream = torch.accelerator.current_stream(device)
    fx_stream = torch.tpu.Stream(device=device)

    with execution_mode.set_eager_mode(EagerMode._INTERNAL_COMPILE_FX_GRAPH):
      with torch.tpu.stream(fx_stream):
        self.assertEqual(torch.accelerator.current_stream(device), fx_stream)
    self.assertEqual(torch.accelerator.current_stream(device), default_stream)

  def test_synchronize_device_args_and_errors(self):
    for device_arg in (
        None,
        0,
        "tpu",
        "tpu:0",
        torch.device("tpu"),
        torch.device("tpu", 0),
    ):
      with self.subTest(device_arg=device_arg):
        x = torch.ones(8, device="tpu")
        self.assertFalse(sync.is_materialized(x))
        if device_arg is None:
          torch.accelerator.synchronize()
        else:
          torch.accelerator.synchronize(device_arg)
        self.assertTrue(sync.is_materialized(x))

    # Positional-only parameter enforcement.
    with self.assertRaises(  # ASSERT_RAISES_OK=Positional-only API check
        TypeError
    ):
      torch.accelerator.synchronize(device=0)  # pytype: disable=wrong-keyword-args

    # Mismatched device type raises ValueError.
    for wrong_type in ("cpu", torch.device("cpu")):
      with self.subTest(wrong_type=wrong_type):
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=PyTorch accelerator API contract check
            ValueError, "doesn't match the current accelerator"
        ):
          torch.accelerator.synchronize(wrong_type)

  def test_accelerator_synchronize_device_materialized(self):
    x = torch.ones(10, device=torch.device("tpu"))
    y = torch.ones(11, device=torch.device("tpu"))

    self.assertFalse(sync.is_materializing(x))
    self.assertFalse(sync.is_materializing(y))

    torch.accelerator.synchronize()

    self.assertTrue(sync.is_materializing(x))
    self.assertTrue(sync.is_materializing(y))

  def test_accelerator_synchronize_device_ready(self):
    x = torch.ones(10, device=torch.device("tpu"))
    y = torch.ones(11, device=torch.device("tpu"))

    self.assertFalse(sync.is_materialized(x))
    self.assertFalse(sync.is_materialized(y))

    torch.accelerator.synchronize()

    self.assertTrue(sync.is_materialized(x))
    self.assertTrue(sync.is_materialized(y))

  def test_accelerator_synchronize_from_multiple_threads(self):
    size = 8192 * 8192
    t_tpu = torch.ones(size, device="tpu", dtype=torch.float32)
    t_cpu = torch.empty(size, device="cpu", pin_memory=True)

    t_cpu.copy_(t_tpu, non_blocking=True)

    def sync_and_check():
      torch.accelerator.synchronize()
      utils.assert_close(t_cpu, torch.ones(size, dtype=torch.float32))

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
      futures = [
          executor.submit(sync_and_check),
          executor.submit(sync_and_check),
      ]
      for future in concurrent.futures.as_completed(futures):
        future.result()

  def test_accelerator_synchronize_compiled_mode(self):
    def func(lhs, rhs):
      return lhs.mm(rhs)

    compiled = torch.compile(func, backend="tpu")

    x = torch.ones(256, 256, dtype=torch.float32, device="tpu")
    y = compiled(x, x)
    torch.accelerator.synchronize()
    self.assertTrue(sync.is_materialized(y))
    expected = torch.full((256, 256), 256.0, dtype=torch.float32, device="cpu")
    utils.assert_close(y.cpu(), expected)

  def test_non_blocking_returns_immediately_accelerator(self):
    device = torch.device("tpu")
    size = 8192  # 8192x8192 int32 = 256MB

    # 1. Warmup: compile the 'a + b' graph and drive materialization.
    a_cpu = torch.randint(1, 10, (size, size), dtype=torch.int32)
    b_cpu = torch.randint(1, 10, (size, size), dtype=torch.int32)
    a = a_cpu.to(device)
    b = b_cpu.to(device)
    c = a + b
    cpu_dst = torch.empty_like(c, device="cpu", pin_memory=True)
    cpu_dst.copy_(c, non_blocking=True)
    torch.accelerator.synchronize()

    # 2. Main test: measure immediate return of a TPU computation copy.
    a2_cpu = torch.randint(1, 10, (size, size), dtype=torch.int32)
    b2_cpu = torch.randint(1, 10, (size, size), dtype=torch.int32)
    a2 = a2_cpu.to(device)
    b2 = b2_cpu.to(device)
    c2 = a2 + b2

    t0 = time.time()
    cpu_dst.copy_(c2, non_blocking=True)
    async_duration = time.time() - t0

    torch.accelerator.synchronize()

    # 3. Measure blocking return of the same size.
    a3_cpu = torch.randint(1, 10, (size, size), dtype=torch.int32)
    b3_cpu = torch.randint(1, 10, (size, size), dtype=torch.int32)
    a3 = a3_cpu.to(device)
    b3 = b3_cpu.to(device)
    c3 = a3 + b3

    t1 = time.time()
    cpu_dst.copy_(c3, non_blocking=False)
    sync_duration = time.time() - t1

    self.assertLess(async_duration, 0.01)  # 10ms threshold
    self.assertLess(async_duration, sync_duration)

  def test_accelerator_synchronize_default(self):
    """Tests that torch.accelerator.synchronize() correctly waits for async ops."""
    size = 1024 * 1024
    t_tpu = torch.ones(size, device="tpu", dtype=torch.float32)
    t_cpu = torch.empty(size, device="cpu", pin_memory=True)

    t_cpu.copy_(t_tpu, non_blocking=True)
    torch.accelerator.synchronize()

    utils.assert_close(t_cpu, torch.ones(size, dtype=torch.float32))

  def test_to_cpu_non_blocking_accelerator(self):
    device = torch.device("tpu")

    size = 2048
    a_cpu = torch.randint(1, 10, (size, size), dtype=torch.int32)
    b_cpu = torch.randint(1, 10, (size, size), dtype=torch.int32)

    a = a_cpu.to(device)
    b = b_cpu.to(device)

    c = a * 2 + b
    cpu_tensor = c.to("cpu", non_blocking=True)

    self.assertEqual(cpu_tensor.device.type, "cpu")
    self.assertTrue(cpu_tensor.is_pinned())

    torch.accelerator.synchronize()

    expected_cpu_tensor = a_cpu * 2 + b_cpu
    utils.assert_close(cpu_tensor, expected_cpu_tensor)

  def test_h2d_accelerator_sync(self):
    """Verifies that torch.accelerator.synchronize() waits for H2D transfers."""
    size = 4096

    cpu_tensor = torch.ones(
        size, size, dtype=torch.float32, device="cpu"
    ).pin_memory()

    # Warmup
    _ = cpu_tensor.to("tpu", non_blocking=True)
    torch.accelerator.synchronize()

    cpu_tensor.fill_(1.0)

    tpu_tensor = cpu_tensor.to("tpu", non_blocking=True)
    torch.accelerator.synchronize()

    # Modify the host tensor immediately after synchronize
    cpu_tensor.fill_(2.0)

    result_tensor = tpu_tensor.cpu()
    mean_val = result_tensor.mean().item()
    self.assertEqual(
        mean_val,
        1.0,
        "torch.accelerator.synchronize() failed to wait for H2D transfer.",
    )


class AcceleratorMemoryTest(seed_test_utils.RepeatableTest):
  """Tests memory management APIs in torch.accelerator and torch.accelerator.memory."""

  def setUp(self):
    super().setUp()
    tt_testing.reset_eager_state()

  def _settle_device_memory(self):
    """Completes pending device work and frees before reading memory stats.

    Buffers dropped earlier (e.g. by previous tests or by `setUp()`) are freed
    asynchronously once the device work using them completes, so without this,
    such frees could land between two reads of the memory stats.
    """
    gc.collect()
    torch.accelerator.synchronize()

  def test_memory_module_aliases(self):
    self.assertIs(
        torch.accelerator.empty_cache, torch.accelerator.memory.empty_cache
    )
    if hasattr(torch.accelerator, "empty_host_cache"):
      self.assertIs(
          torch.accelerator.empty_host_cache,
          torch.accelerator.memory.empty_host_cache,
      )
    self.assertIs(
        torch.accelerator.get_memory_info,
        torch.accelerator.memory.get_memory_info,
    )
    self.assertIs(
        torch.accelerator.max_memory_allocated,
        torch.accelerator.memory.max_memory_allocated,
    )
    self.assertIs(
        torch.accelerator.max_memory_reserved,
        torch.accelerator.memory.max_memory_reserved,
    )
    self.assertIs(
        torch.accelerator.memory_allocated,
        torch.accelerator.memory.memory_allocated,
    )
    self.assertIs(
        torch.accelerator.memory_reserved,
        torch.accelerator.memory.memory_reserved,
    )
    self.assertIs(
        torch.accelerator.memory_stats, torch.accelerator.memory.memory_stats
    )
    self.assertIs(
        torch.accelerator.reset_peak_memory_stats,
        torch.accelerator.memory.reset_peak_memory_stats,
    )

  def test_empty_cache(self):
    self.assertIsNone(torch.accelerator.empty_cache())
    self.assertIsNone(torch.accelerator.memory.empty_cache())

    t = torch.ones(1024, device="tpu")
    torch.accelerator.synchronize()
    del t
    gc.collect()

    self.assertIsNone(torch.accelerator.empty_cache())
    self.assertIsNone(torch.accelerator.memory.empty_cache())

  @absltest.skipIf(
      not hasattr(torch.accelerator, "empty_host_cache"),
      "torch.accelerator.empty_host_cache is not available in PyTorch "
      f"{torch.__version__}.",
  )
  def test_empty_host_cache(self):
    # Initialize the TPU backend so _accelerator_emptyHostCache() reaches
    # TpuPinnedAllocator::empty_cache() instead of returning early.
    _ = torch.accelerator.current_device_index()

    class _CppWarningBridge:
      """Runs a callback inside C++ HANDLE_TH_ERRORS (PyWarningHandler)."""

      def __init__(self, fn):
        self.fn = fn
        self.result = None

      @classmethod
      def __torch_function__(cls, func, types, args=(), kwargs=None):
        del func, types, kwargs
        bridge = args[0]
        bridge.result = bridge.fn()
        return None

    def call_with_cpp_warning_capture(fn):
      bridge: Any = _CppWarningBridge(fn)
      torch.abs(bridge)
      return bridge.result

    prev_warn_always = torch.is_warn_always_enabled()
    torch.set_warn_always(True)
    try:
      with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        self.assertIsNone(
            call_with_cpp_warning_capture(torch.accelerator.empty_host_cache)
        )
        self.assertIsNone(
            call_with_cpp_warning_capture(
                torch.accelerator.memory.empty_host_cache
            )
        )

        t = torch.ones(1024, pin_memory=True)
        del t
        gc.collect()

        self.assertIsNone(
            call_with_cpp_warning_capture(torch.accelerator.empty_host_cache)
        )
        self.assertIsNone(
            call_with_cpp_warning_capture(
                torch.accelerator.memory.empty_host_cache
            )
        )
    finally:
      torch.set_warn_always(prev_warn_always)
    self.assertEmpty(caught)

  @parameterized.named_parameters(
      ("defer_and_fuse", EagerMode.DEFER_AND_FUSE),
      ("defer_never", EagerMode.DEFER_NEVER),
  )
  def test_distinct_scalars_do_not_accumulate_device_buffers(self, mode):
    def add_distinct_scalars():
      with execution_mode.set_eager_mode(mode):
        t = torch.ones(8, device="tpu")
        t_cpu = torch.ones(8)
        gc.collect()
        torch.accelerator.synchronize()
        before = torch.accelerator.memory_stats()["allocation.all.current"]

        # Each distinct Python scalar is materialized once as a device buffer.
        # The scalars and all partial sums are exact in float32, so reading a
        # wrong scalar buffer changes the result.
        for i in range(4000):
          scalar = (-1) ** i * (1.0 + i / 4096)
          t = t + scalar
          t_cpu = t_cpu + scalar
        torch.accelerator.synchronize()
        gc.collect()

        after = torch.accelerator.memory_stats()["allocation.all.current"]
        return t.cpu(), t_cpu, after - before

    # Run in a new thread, which starts with an empty scalar buffer cache. The
    # thread frees its cache on exit, so it takes both snapshots itself.
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
      native_id = executor.submit(threading.get_native_id).result()
      future = executor.submit(add_distinct_scalars)
    # Before Python 3.13, the executor shutdown can return before the thread
    # runs its C++ thread_local destructors, which free its cache. Wait until
    # the thread is gone, so that the cache is freed before the next test.
    while os.path.exists(f"/proc/self/task/{native_id}"):
      time.sleep(0.001)
    actual, expected, growth = future.result()
    utils.assert_close(actual, expected)
    # The cache keeps two generations of at most kMaxCachedScalarBuffers (1024,
    # op_dispatcher.cc) buffers each. Without a bound, it would keep all 4000.
    self.assertLessEqual(growth, 2 * 1024 + 8)

  def test_queued_op_keeps_scalar_buffer_after_cache_eviction(self):
    with execution_mode.set_eager_mode(_EagerMode.INTERNAL_DEFER_ALL):
      x = torch.ones(8, device="tpu")
      y = x + 0.25
      # Pass 3072 distinct scalars, three times kMaxCachedScalarBuffers (1024,
      # in op_dispatcher.cc), so both generations turn over and 0.25 is
      # evicted. Then only the queued add for y holds its 0.25 buffer.
      for i in range(3072):
        _ = x + (2.0 + i / 4096)
      self.assertFalse(sync.is_materializing(y))
      # 0.25 now misses the cache, so the graph gets a second 0.25 buffer.
      z = y + 0.25
      torch.accelerator.synchronize()
    utils.assert_close(y.cpu(), torch.full((8,), 1.25))
    utils.assert_close(z.cpu(), torch.full((8,), 1.5))

  @parameterized.named_parameters(
      ("defer_and_fuse", EagerMode.DEFER_AND_FUSE),
      ("defer_never", EagerMode.DEFER_NEVER),
  )
  def test_scalar_cycle_longer_than_one_generation_stays_cached(self, mode):
    # 1500 distinct scalars do not fit in one generation of the cache
    # (kMaxCachedScalarBuffers = 1024, op_dispatcher.cc) but fit in two. A
    # single map that is cleared when full would miss on at least 476 of them
    # on every pass. Two warm-up passes make every value fresh whatever the
    # cache held before; the third pass then creates no scalar buffers.
    scalars = [7.0 + i / 8192 for i in range(1500)]
    with execution_mode.set_eager_mode(mode):
      t = torch.zeros(8, device="tpu")
      t_cpu = torch.zeros(8)
      for _ in range(2):
        for scalar in scalars:
          t = t + scalar
          t_cpu = t_cpu + scalar
      torch.accelerator.synchronize()
      gc.collect()
      before = torch.accelerator.memory_stats()["allocation.all.current"]
      for scalar in scalars:
        t = t + scalar
        t_cpu = t_cpu + scalar
      torch.accelerator.synchronize()
      gc.collect()
      growth = (
          torch.accelerator.memory_stats()["allocation.all.current"] - before
      )
    utils.assert_close(t.cpu(), t_cpu)
    # Only the result tensor is new; every scalar buffer was a cache hit.
    self.assertLessEqual(growth, 8)

  @parameterized.named_parameters(
      ("top_level", torch.accelerator.get_memory_info),
      ("memory_submodule", torch.accelerator.memory.get_memory_info),
  )
  def test_get_memory_info(self, get_memory_info_fn):
    for device_arg in (
        None,
        0,
        "tpu",
        "tpu:0",
        torch.device("tpu"),
        torch.device("tpu", 0),
    ):
      with self.subTest(device_arg=device_arg):
        info = (
            get_memory_info_fn()
            if device_arg is None
            else get_memory_info_fn(device_arg)
        )
        self.assertIsInstance(info, tuple)
        self.assertLen(info, 2)
        free_bytes, total_bytes = info
        self.assertIsInstance(free_bytes, int)
        self.assertIsInstance(total_bytes, int)
        self.assertGreater(total_bytes, 0)
        self.assertGreaterEqual(free_bytes, 0)
        self.assertLessEqual(free_bytes, total_bytes)

    # Allocating a materialized tensor decreases free memory while total remains
    # constant.
    gc.collect()
    torch.accelerator.synchronize()
    free_before, total_before = get_memory_info_fn()
    size_in_bytes = 4 * 1024 * 1024
    t = torch.randn(size_in_bytes // 4, device="cpu").to(
        torch.accelerator.current_accelerator()
    )
    torch.accelerator.synchronize()
    free_during, total_during = get_memory_info_fn()
    self.assertEqual(total_during, total_before)
    self.assertLessEqual(free_during, free_before - size_in_bytes)

    del t
    gc.collect()
    torch.accelerator.synchronize()
    free_after, total_after = get_memory_info_fn()
    self.assertEqual(total_after, total_before)
    self.assertGreater(free_after, free_during)

    # Positional-only parameter enforcement.
    with self.assertRaises(  # ASSERT_RAISES_OK=Positional-only API check
        TypeError
    ):
      get_memory_info_fn(device_index=0)  # pytype: disable=wrong-keyword-args

    # Invalid device checks.
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=PyTorch accelerator API contract check
        ValueError, "doesn't match the current accelerator"
    ):
      get_memory_info_fn("cpu")

  def test_get_memory_info_excludes_reserved_memory(self):
    # As with CUDA, allocated memory isn't free, including the memory that the
    # runtime reserves for compiled programs.
    t = torch.randn(1024, 1024, device="tpu")
    compiled = torch.compile(lambda x: (x @ x.T).softmax(-1) @ x, backend="tpu")
    compiled(t).cpu()
    free, total = torch.accelerator.get_memory_info()
    self.assertLessEqual(free + torch.accelerator.memory_allocated(), total)

  @parameterized.named_parameters(
      ("top_level", torch.accelerator.memory_stats),
      ("memory_submodule", torch.accelerator.memory.memory_stats),
  )
  def test_memory_stats(self, memory_stats_fn):
    for device_arg in (
        None,
        0,
        "tpu",
        "tpu:0",
        torch.device("tpu"),
        torch.device("tpu", 0),
    ):
      with self.subTest(device_arg=device_arg):
        stats = (
            memory_stats_fn()
            if device_arg is None
            else memory_stats_fn(device_arg)
        )
        self.assertIsInstance(stats, OrderedDict)
        self.assertIn("active_bytes.all.current", stats)
        self.assertIn("active_bytes.all.peak", stats)
        self.assertIn("allocated_bytes.all.current", stats)
        self.assertIn("allocated_bytes.all.peak", stats)
        self.assertIn("reserved_bytes.all.current", stats)
        self.assertIn("reserved_bytes.all.peak", stats)
        self.assertIn("allocation.all.current", stats)
        self.assertIn("num_ooms", stats)

    with self.assertRaises(  # ASSERT_RAISES_OK=Positional-only API check
        TypeError
    ):
      memory_stats_fn(device_index=0)  # pytype: disable=wrong-keyword-args

    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=PyTorch accelerator API contract check
        ValueError, "doesn't match the current accelerator"
    ):
      memory_stats_fn("cpu")

  @parameterized.named_parameters(
      (
          "top_level",
          torch.accelerator.reset_peak_memory_stats,
          torch.accelerator.memory_allocated,
          torch.accelerator.max_memory_allocated,
      ),
      (
          "memory_submodule",
          torch.accelerator.memory.reset_peak_memory_stats,
          torch.accelerator.memory.memory_allocated,
          torch.accelerator.memory.max_memory_allocated,
      ),
  )
  def test_reset_peak_memory_stats(
      self, reset_peak_fn, memory_allocated_fn, max_memory_allocated_fn
  ):
    """Tests that resetting memory stats works correctly."""
    # 1. Reset stats to establish a clean baseline where peak == current
    self._settle_device_memory()
    reset_peak_fn()

    allocated_before = memory_allocated_fn()
    max_allocated_before = max_memory_allocated_fn()
    self.assertEqual(max_allocated_before, allocated_before)

    # 2. Allocate some memory (e.g., 4MB)
    size_in_bytes = 4 * 1024 * 1024
    num_elements = size_in_bytes // 4
    t = torch.randn(num_elements, device="cpu").to(
        torch.accelerator.current_accelerator()
    )
    # 3. Verify peak memory increased
    allocated_after = memory_allocated_fn()
    max_allocated_after = max_memory_allocated_fn()
    self.assertGreaterEqual(allocated_after, allocated_before + size_in_bytes)
    self.assertGreaterEqual(max_allocated_after, allocated_after)
    # 4. Free the allocated tensor
    del t
    self._settle_device_memory()
    allocated_after_free = memory_allocated_fn()
    self.assertLess(allocated_after_free, allocated_after)

    # 5. Reset peak memory stats again
    reset_peak_fn()

    max_allocated_after_reset = max_memory_allocated_fn()
    self.assertEqual(max_allocated_after_reset, allocated_after_free)

    with self.assertRaises(  # ASSERT_RAISES_OK=Positional-only API check
        TypeError
    ):
      reset_peak_fn(device_index=0)  # pytype: disable=wrong-keyword-args

  @parameterized.named_parameters(
      (
          "top_level",
          torch.accelerator.reset_peak_memory_stats,
          torch.accelerator.memory_allocated,
          torch.accelerator.max_memory_allocated,
      ),
      (
          "memory_submodule",
          torch.accelerator.memory.reset_peak_memory_stats,
          torch.accelerator.memory.memory_allocated,
          torch.accelerator.memory.max_memory_allocated,
      ),
  )
  def test_memory_allocated_and_max_memory_allocated(
      self, reset_peak_fn, memory_allocated_fn, max_memory_allocated_fn
  ):
    """Tests that memory allocation works with the device."""
    # Allocate a known amount of memory (4MB).
    size_in_bytes = 4 * 1024 * 1024
    num_elements = size_in_bytes // 4

    def allocate():
      t = torch.randn(
          num_elements, device=torch.accelerator.current_accelerator()
      )
      t = t + 1
      _ = t.cpu()
      return t

    # Warm up so that the scalars these ops use are already in the device
    # scalar cache. Otherwise, caching them could evict other cached scalars
    # and free their buffers between the measurements below.
    allocate()
    self._settle_device_memory()

    reset_peak_fn()
    allocated_before = memory_allocated_fn()
    max_allocated_before = max_memory_allocated_fn()
    self.assertGreaterEqual(allocated_before, 0)
    self.assertEqual(max_allocated_before, allocated_before)

    t = allocate()
    self._settle_device_memory()

    allocated_after = memory_allocated_fn()
    max_allocated_after = max_memory_allocated_fn()

    self.assertGreater(allocated_after, allocated_before)
    self.assertGreaterEqual(allocated_after, allocated_before + size_in_bytes)

    self.assertGreater(max_allocated_after, 0)
    self.assertGreater(max_allocated_after, max_allocated_before)
    self.assertGreaterEqual(max_allocated_after, allocated_after)

    for device_arg in (0, "tpu:0", torch.device("tpu", 0)):
      with self.subTest(device_arg=device_arg):
        self.assertEqual(memory_allocated_fn(device_arg), allocated_after)
        self.assertEqual(
            max_memory_allocated_fn(device_arg), max_allocated_after
        )
    # Keep the tensor alive through the memory reads above.
    del t

    with self.assertRaises(  # ASSERT_RAISES_OK=Positional-only API check
        TypeError
    ):
      memory_allocated_fn(device_index=0)  # pytype: disable=wrong-keyword-args
    with self.assertRaises(  # ASSERT_RAISES_OK=Positional-only API check
        TypeError
    ):
      max_memory_allocated_fn(device_index=0)  # pytype: disable=wrong-keyword-args

  @parameterized.named_parameters(
      (
          "top_level",
          torch.accelerator.memory_reserved,
          torch.accelerator.max_memory_reserved,
          torch.accelerator.memory_stats,
      ),
      (
          "memory_submodule",
          torch.accelerator.memory.memory_reserved,
          torch.accelerator.memory.max_memory_reserved,
          torch.accelerator.memory.memory_stats,
      ),
  )
  def test_memory_reserved_and_max_memory_reserved(
      self, memory_reserved_fn, max_memory_reserved_fn, memory_stats_fn
  ):
    t = torch.ones(1024, device="tpu")
    torch.accelerator.synchronize()
    del t

    for device_arg in (
        None,
        0,
        "tpu",
        "tpu:0",
        torch.device("tpu"),
        torch.device("tpu", 0),
    ):
      with self.subTest(device_arg=device_arg):
        reserved = (
            memory_reserved_fn()
            if device_arg is None
            else memory_reserved_fn(device_arg)
        )
        max_reserved = (
            max_memory_reserved_fn()
            if device_arg is None
            else max_memory_reserved_fn(device_arg)
        )
        stats = (
            memory_stats_fn()
            if device_arg is None
            else memory_stats_fn(device_arg)
        )
        self.assertIsInstance(reserved, int)
        self.assertIsInstance(max_reserved, int)
        self.assertGreaterEqual(reserved, 0)
        self.assertGreaterEqual(max_reserved, reserved)
        self.assertEqual(reserved, stats.get("reserved_bytes.all.current", 0))
        self.assertEqual(max_reserved, stats.get("reserved_bytes.all.peak", 0))

    with self.assertRaises(  # ASSERT_RAISES_OK=Positional-only API check
        TypeError
    ):
      memory_reserved_fn(device_index=0)  # pytype: disable=wrong-keyword-args
    with self.assertRaises(  # ASSERT_RAISES_OK=Positional-only API check
        TypeError
    ):
      max_memory_reserved_fn(device_index=0)  # pytype: disable=wrong-keyword-args

  def test_memory_reserved_includes_allocated_memory(self):
    # As with CUDA, the reserved memory includes the allocated memory, including
    # the memory that the runtime reserves for compiled programs.
    t = torch.randn(1024, 1024, device="tpu")
    compiled = torch.compile(lambda x: (x @ x.T).softmax(-1) @ x, backend="tpu")
    compiled(t).cpu()
    self.assertGreaterEqual(
        torch.accelerator.memory_reserved(),
        torch.accelerator.memory_allocated(),
    )
    self.assertGreaterEqual(
        torch.accelerator.max_memory_reserved(),
        torch.accelerator.max_memory_allocated(),
    )


class AcceleratorRandomTest(seed_test_utils.RepeatableTest):
  """Tests RNG APIs in torch.accelerator.random."""

  def setUp(self):
    super().setUp()
    if not hasattr(torch.accelerator, "random"):
      self.skipTest(
          "torch.accelerator.random is not available in PyTorch "
          f"{torch.__version__} (requires PyTorch >= 2.14)."
      )
    tt_testing.reset_eager_state()

  def test_initial_seed(self):
    torch.manual_seed(987654)
    seed = torch.accelerator.random.initial_seed()
    self.assertIsInstance(seed, int)
    self.assertEqual(seed, 987654)
    self.assertEqual(seed, torch.tpu.initial_seed())

    torch.tpu.manual_seed(123456)
    for device_arg in (
        None,
        0,
        "tpu",
        "tpu:0",
        torch.device("tpu"),
        torch.device("tpu", 0),
    ):
      with self.subTest(device_arg=device_arg):
        actual = (
            torch.accelerator.random.initial_seed()
            if device_arg is None
            else torch.accelerator.random.initial_seed(device_arg)
        )
        self.assertEqual(actual, 123456)

    with self.assertRaises(  # ASSERT_RAISES_OK=Positional-only API check
        TypeError
    ):
      torch.accelerator.random.initial_seed(device=0)  # pytype: disable=wrong-keyword-args

    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=PyTorch accelerator API contract check
        ValueError, "doesn't match the current accelerator"
    ):
      torch.accelerator.random.initial_seed("cpu")

    with self.assertRaises(  # ASSERT_RAISES_OK=PyTorch accelerator API contract check
        RuntimeError
    ):
      torch.accelerator.random.initial_seed(_usable_device_count())

  def test_get_rng_state(self):
    torch.manual_seed(42)
    state_before = torch.accelerator.random.get_rng_state()
    self.assertIsInstance(state_before, torch.Tensor)
    self.assertEqual(state_before.dtype, torch.uint8)
    self.assertEqual(state_before.device.type, "cpu")
    self.assertEqual(state_before.ndim, 1)
    utils.assert_close(state_before, torch.tpu.get_rng_state())

    for device_arg in (
        0,
        "tpu",
        "tpu:0",
        torch.device("tpu"),
        torch.device("tpu", 0),
    ):
      with self.subTest(device_arg=device_arg):
        utils.assert_close(
            torch.accelerator.random.get_rng_state(device_arg), state_before
        )

    # Running a random op on TPU advances the RNG state.
    _ = torch.rand(16, device="tpu").cpu()
    state_after = torch.accelerator.random.get_rng_state()
    self.assertFalse(torch.equal(state_before, state_after))

    # Re-seeding with the same seed restores the initial state.
    torch.manual_seed(42)
    state_reseeded = torch.accelerator.random.get_rng_state()
    utils.assert_close(state_reseeded, state_before)

    with self.assertRaises(  # ASSERT_RAISES_OK=Positional-only API check
        TypeError
    ):
      torch.accelerator.random.get_rng_state(device=0)  # pytype: disable=wrong-keyword-args

    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=PyTorch accelerator API contract check
        ValueError, "doesn't match the current accelerator"
    ):
      torch.accelerator.random.get_rng_state("cpu")

    with self.assertRaises(  # ASSERT_RAISES_OK=PyTorch accelerator API contract check
        RuntimeError
    ):
      torch.accelerator.random.get_rng_state(_usable_device_count())

  def test_get_rng_state_all(self):
    torch.manual_seed(2026)
    if _usable_device_count() < torch.accelerator.device_count():
      # TODO(b/555281188): Generators exist only for addressable devices.
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=TPU runtime limitation
          RuntimeError, "expected device_index between 0 and"
      ):
        torch.accelerator.random.get_rng_state_all()
      return
    all_states = torch.accelerator.random.get_rng_state_all()
    self.assertIsInstance(all_states, list)
    self.assertLen(all_states, torch.accelerator.device_count())
    for idx, state in enumerate(all_states):
      self.assertIsInstance(state, torch.Tensor)
      self.assertEqual(state.dtype, torch.uint8)
      self.assertEqual(state.device.type, "cpu")
      if idx == torch.accelerator.current_device_index():
        utils.assert_close(state, torch.accelerator.random.get_rng_state(idx))


if __name__ == "__main__":
  absltest.main()
