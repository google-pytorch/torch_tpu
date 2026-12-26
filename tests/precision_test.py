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

import concurrent.futures
import enum
import json
import threading
import warnings

from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch._dynamo import testing as dynamo_testing
from torch._dynamo import utils as dynamo_utils
from torch._functorch import config as functorch_config
from torch._functorch._aot_autograd import autograd_cache
from torch.nn.attention import sdpa_kernel
from torch.nn.attention import SDPBackend
import torch_tpu._internal.precision as p
from torch_tpu._internal.precision import precision_impl as p_impl
from torch_tpu._internal.utils import test_utils
from torch_tpu._internal.utils import utils
from tests import seed_test_utils

precision = p.precision
Precision = p.Precision

# Absolute tolerance when comparing compiled and eager interpolate outputs.
_INTERPOLATE_ATOL = 1e-5


def _interpolate_antialias(x: torch.Tensor) -> torch.Tensor:
  # Lowers via `GetAndAddPrecisionWithDefaultTo(..., HIGHEST)`, so unscoped
  # "medium" lowers with HIGHEST while `with precision(Precision.DEFAULT):`
  # lowers with DEFAULT.
  return torch.nn.functional.interpolate(
      x, size=(16, 16), mode="bilinear", antialias=True
  )


class PrecisionTest(seed_test_utils.RepeatableTest):

  def setUp(self):
    super().setUp()
    self._original_warn_always = torch._C._get_warnAlways()
    torch._C._set_warnAlways(True)

  def tearDown(self):
    torch._C._set_warnAlways(self._original_warn_always)
    super().tearDown()

  def test_precision_exports_to_torch_module(self):
    self.assertTrue(torch.tpu.precision)
    self.assertTrue(torch.tpu.Precision)

    with torch.tpu.precision(torch.tpu.Precision.HIGHEST):
      self.assertEqual(p_impl._get_precision(), Precision.HIGHEST)

  def test_context_manager(self):
    self.assertEqual(p_impl._get_precision(), Precision.DEFAULT)
    with precision(Precision.HIGH):
      self.assertEqual(p_impl._get_precision(), Precision.HIGH)
    self.assertEqual(p_impl._get_precision(), Precision.DEFAULT)

    with precision(Precision.HIGHEST):
      self.assertEqual(p_impl._get_precision(), Precision.HIGHEST)
    self.assertEqual(p_impl._get_precision(), Precision.DEFAULT)

  def test_nested_context_manager(self):
    self.assertEqual(p_impl._get_precision(), Precision.DEFAULT)
    with precision(Precision.HIGH):
      self.assertEqual(p_impl._get_precision(), Precision.HIGH)
      with precision(Precision.HIGHEST):
        self.assertEqual(p_impl._get_precision(), Precision.HIGHEST)
      self.assertEqual(p_impl._get_precision(), Precision.HIGH)
    self.assertEqual(p_impl._get_precision(), Precision.DEFAULT)

  def test_exception_handling(self):
    self.assertEqual(p_impl._get_precision(), Precision.DEFAULT)
    try:
      with precision(Precision.HIGH):
        self.assertEqual(p_impl._get_precision(), Precision.HIGH)
        raise ValueError("Test Exception")
    except ValueError:
      pass
    self.assertEqual(p_impl._get_precision(), Precision.DEFAULT)

  def test_matmul_runs(self):
    a = torch.randn(10, 10, device="tpu")
    b = torch.randn(10, 10, device="tpu")

    with precision(Precision.DEFAULT):
      c = torch.matmul(a, b)
      self.assertEqual(c.shape, (10, 10))

    with precision(Precision.HIGH):
      d = torch.matmul(a, b)
      self.assertEqual(d.shape, (10, 10))

    with precision(Precision.HIGHEST):
      e = torch.matmul(a, b)
      self.assertEqual(e.shape, (10, 10))

  def test_precision_in_shlo(self):
    device = torch.device("tpu")
    a = torch.randn(10, 10, device=device)
    b = torch.randn(10, 10, device=device)

    def model(a, b):
      return torch.matmul(a, b)

    with precision(Precision.DEFAULT):
      self.assertIn(
          "precision = [DEFAULT, DEFAULT]",
          utils.format_model(model, a, b, shlo=True),
      )
      self.assertEqual(model(a, b).shape, (10, 10))

    with precision(Precision.HIGH):
      self.assertIn(
          "precision = [HIGH, HIGH]",
          utils.format_model(model, a, b, shlo=True),
      )
      self.assertEqual(model(a, b).shape, (10, 10))

    with precision(Precision.HIGHEST):
      self.assertIn(
          "precision = [HIGHEST, HIGHEST]",
          utils.format_model(model, a, b, shlo=True),
      )
      self.assertEqual(model(a, b).shape, (10, 10))

  def test_nested_precision_in_shlo(self):
    device = torch.device("tpu")
    a = torch.randn(10, 10, device=device)
    b = torch.randn(10, 10, device=device)

    def model(a, b):
      return torch.matmul(a, b)

    self.assertIn(
        "precision = [DEFAULT, DEFAULT]",
        utils.format_model(model, a, b, shlo=True),
    )

    with precision(Precision.HIGH):
      d = torch.matmul(a, b)
      self.assertIn(
          "precision = [HIGH, HIGH]",
          utils.format_model(model, a, b, shlo=True),
      )
      self.assertEqual(d.shape, (10, 10))
      with precision(Precision.HIGHEST):
        e = torch.matmul(a, b)
        self.assertIn(
            "precision = [HIGHEST, HIGHEST]",
            utils.format_model(model, a, b, shlo=True),
        )
        self.assertEqual(e.shape, (10, 10))
      f = torch.matmul(a, b)
      self.assertIn(
          "precision = [HIGH, HIGH]",
          utils.format_model(model, a, b, shlo=True),
      )
      self.assertEqual(f.shape, (10, 10))

  def test_nested_precision_layer_in_shlo(self):
    device = torch.device("tpu")
    a = torch.randn(10, 10, device=device)
    b = torch.randn(10, 10, device=device)
    torch.accelerator.synchronize()

    class Model(torch.nn.Module):

      def forward(self, a, b):
        self.matmul_default = torch.matmul(a, b)
        with precision(Precision.HIGH):
          self.matmul_high = torch.matmul(self.matmul_default, b)
        with precision(Precision.HIGHEST):
          self.matmul_highest = torch.matmul(self.matmul_high, b)
        self.matmul_default_2 = torch.matmul(self.matmul_highest, b)
        return [
            self.matmul_default,
            self.matmul_high,
            self.matmul_highest,
            self.matmul_default_2,
        ]

    model = Model()
    model_str = utils.format_model(model, a, b, shlo=True)
    self.assertRegex(
        model_str,
        r"(?s).*precision = \[DEFAULT, DEFAULT\]"
        r".*precision = \[HIGH, HIGH\]"
        r".*precision = \[HIGHEST, HIGHEST\]"
        r".*precision = \[DEFAULT, DEFAULT\]",
    )

  def test_thread_local(self):
    # Set precision in main thread
    self.assertEqual(p_impl._get_precision(), Precision.DEFAULT)

    def worker_high():
      with precision(Precision.HIGH):
        self.assertEqual(p_impl._get_precision(), Precision.HIGH)

    def worker_highest():
      # Start without any context, should default to default
      self.assertEqual(p_impl._get_precision(), Precision.DEFAULT)
      with precision(Precision.HIGHEST):
        self.assertEqual(p_impl._get_precision(), Precision.HIGHEST)

    with precision(Precision.DEFAULT):
      t1 = threading.Thread(target=worker_high)
      t2 = threading.Thread(target=worker_highest)

      t1.start()
      t2.start()

      t1.join()
      t2.join()

      # The main thread should still be default
      self.assertEqual(p_impl._get_precision(), Precision.DEFAULT)

  def test_thread_local_stress(self):

    def worker(target_precision):
      for _ in range(100):
        with precision(target_precision):
          self.assertEqual(p_impl._get_precision(), target_precision)
        self.assertEqual(p_impl._get_precision(), Precision.DEFAULT)

    threads = []
    configs = [
        Precision.HIGH,
        Precision.HIGHEST,
        Precision.DEFAULT,
    ]
    for i in range(10):
      config = configs[i % len(configs)]
      t = threading.Thread(target=worker, args=(config,))
      threads.append(t)
      t.start()

    for t in threads:
      t.join()

  def test_thread_local_inheritance(self):
    def child_worker():
      # Child thread should NOT inherit the parent's precision context.
      self.assertEqual(p_impl._get_precision(), Precision.DEFAULT)

    with precision(Precision.HIGH):
      self.assertEqual(p_impl._get_precision(), Precision.HIGH)
      t = threading.Thread(target=child_worker)
      t.start()
      t.join()
      self.assertEqual(p_impl._get_precision(), Precision.HIGH)

  def test_thread_pool_executor(self):
    def worker(target_precision, target_impl_precision):
      with precision(target_precision):
        self.assertEqual(p_impl._get_precision(), target_impl_precision)
      return p_impl._get_precision()

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
      futures = []
      futures.append(executor.submit(worker, Precision.HIGH, Precision.HIGH))
      futures.append(
          executor.submit(worker, Precision.HIGHEST, Precision.HIGHEST)
      )

      for future in concurrent.futures.as_completed(futures):
        self.assertEqual(future.result(), Precision.DEFAULT)

  def test_nested_thread_local(self):
    def worker():
      with precision(Precision.HIGH):
        self.assertEqual(p_impl._get_precision(), Precision.HIGH)
        with precision(Precision.HIGHEST):
          self.assertEqual(p_impl._get_precision(), Precision.HIGHEST)
        self.assertEqual(p_impl._get_precision(), Precision.HIGH)
      self.assertEqual(p_impl._get_precision(), Precision.DEFAULT)

    t = threading.Thread(target=worker)
    t.start()
    t.join()

  def test_precision_is_python_native_int_enum(self):
    self.assertTrue(issubclass(Precision, enum.IntEnum))
    self.assertIs(Precision, p_impl.Precision)
    self.assertEqual(
        [m.name for m in Precision], ["DEFAULT", "HIGH", "HIGHEST"]
    )
    self.assertEqual([int(m) for m in Precision], [0, 1, 2])
    # Values returned from C++ are the canonical enum singletons.
    self.assertIs(p_impl._get_precision(), Precision.DEFAULT)
    with precision(Precision.HIGH):
      self.assertIs(p_impl._get_precision(), Precision.HIGH)
    self.assertIs(Precision(2), Precision.HIGHEST)
    # Members serialize like any other Python enum.
    self.assertEqual(json.dumps(Precision.HIGH), "1")
    self.assertEqual(
        torch.utils._pytree.EnumEncoder().default(Precision.HIGH)["name"],
        "HIGH",
    )

  def test_precision_enum_traceable_by_dynamo(self):
    def branch_on_precision(x, mode):
      if mode == Precision.HIGHEST:
        return x + 1.0
      return x * 2.0

    def construct_from_value(x, value):
      return x * (Precision(value) + 1)

    x = torch.tensor([1.0, 2.0])
    compiled_branch = torch.compile(
        branch_on_precision, backend="eager", fullgraph=True
    )
    self.assertTrue(torch.equal(compiled_branch(x, Precision.HIGHEST), x + 1.0))
    self.assertTrue(torch.equal(compiled_branch(x, Precision.DEFAULT), x * 2.0))
    compiled_construct = torch.compile(
        construct_from_value, backend="eager", fullgraph=True
    )
    self.assertTrue(torch.equal(compiled_construct(x, 2), x * 3.0))

  def test_torch_compile_precision_caching_bug(self):
    # Arrange
    n = 256
    device = torch.device("tpu")
    eye = torch.eye(n, dtype=torch.float32, device=device)

    one_plus_beyond_bf16_epsilon = 1 + 2**-8
    # Under DEFAULT (bf16 math), one_plus_beyond_bf16_epsilon rounds to 1.0.
    expected_default = 1.0
    # Under HIGHEST (f32 math), one_plus_beyond_bf16_epsilon is preserved.
    expected_highest = 1.0 + 2**-7 + 2**-16

    a = eye.clone() * one_plus_beyond_bf16_epsilon

    def tensor_square(a):
      return a @ a

    # Verify eager semantics.
    with precision(Precision.DEFAULT):
      actual = tensor_square(a)
      self.assertEqual(actual[0, 0].item(), expected_default)
    with precision(Precision.HIGHEST):
      actual = tensor_square(a)
      self.assertEqual(actual[0, 0].item(), expected_highest)

    # Populate torch.compile cache.
    with precision(Precision.HIGHEST):
      actual = torch.compile(tensor_square)(a)
      self.assertEqual(actual[0, 0].item(), expected_highest)

    # Act
    with precision(Precision.DEFAULT):
      actual = torch.compile(tensor_square)(a)

      # Assert
      # The frame compiled under HIGHEST must not be reused under DEFAULT.
      self.assertEqual(actual[0, 0].item(), expected_default)

  def test_torch_compile_recompiles_on_global_precision_change(self):
    n = 256
    device = torch.device("tpu")
    eye = torch.eye(n, dtype=torch.float32, device=device)
    # Under DEFAULT (bf16 math), the product rounds to 1.0. Under HIGHEST
    # (f32 math), it keeps the bits below bf16 precision.
    a = eye * (1 + 2**-8)
    expected_default = 1.0
    expected_highest = 1.0 + 2**-7 + 2**-16
    counter = dynamo_testing.CompileCounterWithBackend("tpu")
    compiled = torch.compile(lambda a: a @ a, backend=counter, fullgraph=True)
    saved = torch.get_float32_matmul_precision()

    # Without the on-disk cache, only Dynamo's guards decide what is reused.
    with functorch_config.patch(enable_autograd_cache=False):
      try:
        torch.set_float32_matmul_precision("highest")
        self.assertEqual(compiled(a)[0, 0].item(), expected_highest)
        torch.set_float32_matmul_precision("medium")
        self.assertEqual(compiled(a)[0, 0].item(), expected_default)
        # Returning to HIGHEST reuses the first program.
        torch.set_float32_matmul_precision("highest")
        self.assertEqual(compiled(a)[0, 0].item(), expected_highest)
        self.assertEqual(counter.frame_count, 2)
      finally:
        torch.set_float32_matmul_precision(saved)

  def test_dynamic_shape_compile_recompiles_on_global_precision_change(self):
    device = torch.device("tpu")
    # Under DEFAULT (bf16 math), the product rounds to 1.0. Under HIGHEST
    # (f32 math), it keeps the bits below bf16 precision.
    x = torch.eye(200, 256, device=device) * (1 + 2**-8)
    w = torch.eye(256, device=device) * (1 + 2**-8)
    torch._dynamo.mark_dynamic(x, 0, min=2, max=256)
    expected_default = 1.0
    expected_highest = 1.0 + 2**-7 + 2**-16
    counter = dynamo_testing.CompileCounterWithBackend("tpu")
    compiled = torch.compile(
        lambda x, w: x @ w, backend=counter, fullgraph=True
    )
    saved = torch.get_float32_matmul_precision()

    try:
      torch.set_float32_matmul_precision("medium")
      with precision(Precision.HIGHEST):
        # DynamicCompiler propagates the HIGHEST context to its worker thread,
        # so the first call already computes at HIGHEST precision.
        self.assertEqual(compiled(x, w)[0, 0].item(), expected_highest)
      # Outside the HIGHEST context, global precision is medium (DEFAULT), so
      # Dynamo must recompile for DEFAULT precision.
      self.assertEqual(compiled(x, w)[0, 0].item(), expected_default)
      self.assertEqual(counter.frame_count, 2)
      # Re-entering the explicit HIGHEST context reuses the first frame.
      with precision(Precision.HIGHEST):
        self.assertEqual(compiled(x, w)[0, 0].item(), expected_highest)
      self.assertEqual(counter.frame_count, 2)
      # Switching global precision to highest compiles a distinct unscoped
      # frame.
      torch.set_float32_matmul_precision("highest")
      self.assertEqual(compiled(x, w)[0, 0].item(), expected_highest)
      self.assertEqual(counter.frame_count, 3)
    finally:
      torch.set_float32_matmul_precision(saved)

  def test_precision_guard_key_distinguishes_scoped_and_global(self):
    saved = torch.get_float32_matmul_precision()
    try:
      keys = set()
      for global_mode, scoped_mode in (
          ("medium", Precision.DEFAULT),
          ("high", Precision.HIGH),
          ("highest", Precision.HIGHEST),
      ):
        torch.set_float32_matmul_precision(global_mode)
        unscoped_key = p_impl._get_precision_guard_key()
        with precision(scoped_mode):
          scoped_key = p_impl._get_precision_guard_key()
        keys.update((unscoped_key, scoped_key))
      self.assertLen(keys, 6)
    finally:
      torch.set_float32_matmul_precision(saved)

  def _interpolate_input_and_eager_outputs(
      self,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns the input and its unscoped and scoped-DEFAULT eager outputs."""
    torch.manual_seed(0)
    x = torch.randn(1, 4, 8, 8, device="tpu", dtype=torch.float32)
    eager_unscoped = _interpolate_antialias(x).cpu()
    with precision(Precision.DEFAULT):
      eager_scoped = _interpolate_antialias(x).cpu()
    # The two precisions must differ by much more than the comparison tolerance
    # for the checks to tell the two compiled programs apart.
    self.assertGreater(
        (eager_unscoped - eager_scoped).abs().max().item(),
        100 * _INTERPOLATE_ATOL,
    )
    return x, eager_unscoped, eager_scoped

  @parameterized.named_parameters(
      ("scoped_first", True),
      ("unscoped_first", False),
  )
  def test_compile_guard_distinguishes_scoped_default_from_unscoped_medium(
      self, first_scoped: bool
  ):
    saved = torch.get_float32_matmul_precision()
    try:
      torch.set_float32_matmul_precision("medium")
      x, eager_unscoped, eager_scoped = (
          self._interpolate_input_and_eager_outputs()
      )

      with functorch_config.patch(enable_autograd_cache=False):
        torch._dynamo.reset()
        counter = dynamo_testing.CompileCounterWithBackend("tpu")
        compiled = torch.compile(
            _interpolate_antialias, backend=counter, fullgraph=True
        )

        def run(scoped: bool) -> torch.Tensor:
          if scoped:
            with precision(Precision.DEFAULT):
              return compiled(x).cpu()
          return compiled(x).cpu()

        def expected(scoped: bool) -> torch.Tensor:
          return eager_scoped if scoped else eager_unscoped

        test_utils.assert_close(
            run(first_scoped),
            expected(first_scoped),
            rtol=0,
            atol=_INTERPOLATE_ATOL,
        )
        self.assertEqual(counter.frame_count, 1)

        test_utils.assert_close(
            run(not first_scoped),
            expected(not first_scoped),
            rtol=0,
            atol=_INTERPOLATE_ATOL,
        )
        self.assertEqual(counter.frame_count, 2)

        # Returning to the first state reuses its compiled frame.
        test_utils.assert_close(
            run(first_scoped),
            expected(first_scoped),
            rtol=0,
            atol=_INTERPOLATE_ATOL,
        )
        self.assertEqual(counter.frame_count, 2)
    finally:
      torch.set_float32_matmul_precision(saved)

  def test_aot_autograd_cache_distinguishes_scoped_default_from_unscoped_medium(
      self,
  ):
    saved = torch.get_float32_matmul_precision()
    try:
      torch.set_float32_matmul_precision("medium")
      x, eager_unscoped, eager_scoped = (
          self._interpolate_input_and_eager_outputs()
      )

      def compile_and_run(scoped: bool) -> torch.Tensor:
        torch._dynamo.reset()
        dynamo_utils.counters.clear()
        compiled = torch.compile(
            _interpolate_antialias, backend="tpu", fullgraph=True
        )
        if scoped:
          with precision(Precision.DEFAULT):
            return compiled(x).cpu()
        return compiled(x).cpu()

      def cache_hits() -> int:
        return dynamo_utils.counters["aot_autograd"]["autograd_cache_hit"]

      autograd_cache.AOTAutogradCache.clear()
      with functorch_config.patch(enable_autograd_cache=True):
        test_utils.assert_close(
            compile_and_run(scoped=True),
            eager_scoped,
            rtol=0,
            atol=_INTERPOLATE_ATOL,
        )
        self.assertEqual(cache_hits(), 0)

        test_utils.assert_close(
            compile_and_run(scoped=False),
            eager_unscoped,
            rtol=0,
            atol=_INTERPOLATE_ATOL,
        )
        self.assertEqual(cache_hits(), 0)

        # Re-running in scoped DEFAULT hits the first cache entry.
        test_utils.assert_close(
            compile_and_run(scoped=True),
            eager_scoped,
            rtol=0,
            atol=_INTERPOLATE_ATOL,
        )
        self.assertEqual(cache_hits(), 1)
    finally:
      torch.set_float32_matmul_precision(saved)

  def test_pytorch_global_precision(self):
    try:
      torch.set_float32_matmul_precision("high")
      self.assertEqual(p_impl._get_precision(), Precision.HIGH)

      a = torch.randn(10, 10, device="tpu")
      b = torch.randn(10, 10, device="tpu")

      def model(a, b):
        return torch.matmul(a, b)

      self.assertIn(
          "precision = [HIGH, HIGH]",
          utils.format_model(model, a, b, shlo=True),
      )
    finally:
      torch.set_float32_matmul_precision("medium")

  def test_pytorch_global_precision_scoped_override(self):
    try:
      torch.set_float32_matmul_precision("highest")
      self.assertEqual(p_impl._get_precision(), Precision.HIGHEST)

      a = torch.randn(10, 10, device="tpu")
      b = torch.randn(10, 10, device="tpu")

      def model(a, b):
        return torch.matmul(a, b)

      with precision(Precision.DEFAULT):
        self.assertEqual(p_impl._get_precision(), Precision.DEFAULT)
        self.assertIn(
            "precision = [DEFAULT, DEFAULT]",
            utils.format_model(model, a, b, shlo=True),
        )

      self.assertEqual(p_impl._get_precision(), Precision.HIGHEST)
      self.assertIn(
          "precision = [HIGHEST, HIGHEST]",
          utils.format_model(model, a, b, shlo=True),
      )
    finally:
      torch.set_float32_matmul_precision("medium")

  def test_pytorch_global_precision_is_process_wide(self):
    try:
      torch.set_float32_matmul_precision("high")
      self.assertEqual(p_impl._get_precision(), Precision.HIGH)

      def worker():
        # Precision is process-wide.
        self.assertEqual(p_impl._get_precision(), Precision.HIGH)

      t = threading.Thread(target=worker)
      t.start()
      t.join()
    finally:
      torch.set_float32_matmul_precision("medium")

  def test_global_precision_is_process_wide(self):
    try:
      p_impl._set_global_precision(Precision.HIGH)
      self.assertEqual(p_impl._get_global_precision(), Precision.HIGH)

      def worker():
        # Global precision is process-wide std::atomic.
        self.assertEqual(p_impl._get_global_precision(), Precision.HIGH)

      t = threading.Thread(target=worker)
      t.start()
      t.join()
    finally:
      p_impl._set_global_precision(Precision.DEFAULT)

  def test_get_float32_matmul_precision_default(self):
    self.assertEqual(torch.get_float32_matmul_precision(), "medium")

  def test_get_float32_matmul_precision_after_set(self):
    self.assertEqual(torch.get_float32_matmul_precision(), "medium")
    try:
      torch.set_float32_matmul_precision("high")
      self.assertEqual(torch.get_float32_matmul_precision(), "high")
    finally:
      torch.set_float32_matmul_precision("medium")

  def test_no_warning_when_calling_matmul_setting_matmul_precision_medium(self):
    a = torch.randn(10, 10, device="tpu")
    b = torch.randn(10, 10, device="tpu")

    with warnings.catch_warnings(record=True) as w:
      warnings.simplefilter("always")
      warnings.filterwarnings(
          "ignore", category=UserWarning, message=r".*is experimental.*"
      )
      with precision(Precision.DEFAULT):
        torch.matmul(a, b)
      self.assertEmpty(w)

  def test_no_warning_when_calling_matmul_setting_matmul_precision_highest(
      self,
  ):
    a = torch.randn(10, 10, device="tpu")
    b = torch.randn(10, 10, device="tpu")

    with warnings.catch_warnings(record=True) as w:
      warnings.simplefilter("always")
      warnings.filterwarnings(
          "ignore", category=UserWarning, message=r".*is experimental.*"
      )
      with precision(Precision.HIGHEST):
        torch.matmul(a, b)
      self.assertEmpty(w)

  def test_no_warning_when_set_as_medium_explicitly(self):
    a = torch.randn(10, 10, device="tpu")
    b = torch.randn(10, 10, device="tpu")

    self.assertEqual(torch.get_float32_matmul_precision(), "medium")
    try:
      torch.set_float32_matmul_precision("medium")

      with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        torch.matmul(a, b)
        for warning in w:
          self.assertNotIn("TPU is using", str(warning.message))

    finally:
      torch.set_float32_matmul_precision("medium")

  def test_warning_when_set_as_highest(self):
    a = torch.randn(10, 10, device="tpu")
    b = torch.randn(10, 10, device="tpu")

    self.assertEqual(torch.get_float32_matmul_precision(), "medium")
    try:
      torch.set_float32_matmul_precision("highest")

      with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        torch.matmul(a, b)
        self.assertLen(w, 1)
        self.assertIn(
            "TPU is using HIGHEST precision as requested",
            str(w[0].message),
        )

    finally:
      torch.set_float32_matmul_precision("medium")

  def test_warning_when_set_as_high(self):
    self.assertEqual(torch.get_float32_matmul_precision(), "medium")

    a = torch.randn(10, 10, device="tpu")
    b = torch.randn(10, 10, device="tpu")

    self.assertEqual(torch.get_float32_matmul_precision(), "medium")
    try:
      torch.set_float32_matmul_precision("high")

      with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        torch.matmul(a, b)
        self.assertLen(w, 1)
        self.assertIn(
            "TPU is using HIGH precision as requested",
            str(w[0].message),
        )

    finally:
      torch.set_float32_matmul_precision("medium")

  def test_warning_only_once(self):
    self.assertEqual(torch.get_float32_matmul_precision(), "medium")

    # This test verifies that TORCH_WARN_ONCE actually warns only once.
    # We temporarily disable warnAlways to test this.
    torch._C._set_warnAlways(False)

    a = torch.randn(10, 10, device="tpu")
    b = torch.randn(10, 10, device="tpu")

    try:
      torch.set_float32_matmul_precision("highest")

      # First call should warn
      with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        torch.matmul(a, b)
        self.assertLen(w, 1)
        self.assertIn(
            "TPU is using HIGHEST precision as requested",
            str(w[0].message),
        )

      # Second call should NOT warn
      with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        torch.matmul(a, b)
        self.assertEmpty(w)

    finally:
      torch.set_float32_matmul_precision("medium")

  def test_flash_sdpa_precision(self):
    q, k, v = (torch.randn(1, 4, 256, 64) for _ in range(3))

    def run(device, dtype, mode=None):
      tensors = [t.to(device=device, dtype=dtype) for t in (q, k, v)]
      if mode is None:
        out = torch.nn.functional.scaled_dot_product_attention(*tensors)
      else:
        with precision(mode), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
          out = torch.nn.functional.scaled_dot_product_attention(*tensors)
      return out.detach().cpu()

    def rel_err(a, b):
      return ((a.double() - b).norm() / b.norm()).item()

    ref_out = run("cpu", torch.float64)
    fwd_err = {}
    for mode in (Precision.DEFAULT, Precision.HIGH, Precision.HIGHEST):
      out = run("tpu", torch.float32, mode)
      fwd_err[mode] = rel_err(out, ref_out)

    self.assertLess(fwd_err[Precision.HIGHEST], 1e-4)
    self.assertLess(fwd_err[Precision.HIGHEST], fwd_err[Precision.HIGH])
    self.assertLess(fwd_err[Precision.HIGH], fwd_err[Precision.DEFAULT])

  def test_sdpa_math_precision_in_shlo(self):
    device = torch.device("tpu")
    q, k, v = (torch.randn(1, 4, 16, 16, device=device) for _ in range(3))

    def model(q, k, v):
      with sdpa_kernel(SDPBackend.MATH):
        return torch.nn.functional.scaled_dot_product_attention(q, k, v)

    for mode, expected in (
        (Precision.HIGH, "precision = [HIGH, HIGH]"),
        (Precision.HIGHEST, "precision = [HIGHEST, HIGHEST]"),
    ):
      with self.subTest(mode=mode):
        with precision(mode):
          shlo = utils.format_model(model, q, k, v, shlo=True)
          self.assertIn(expected, shlo)

  def test_sdpa_precision_comparison_issue_4847(self):
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 4, 32, 64) for _ in range(3))
    ref = torch.nn.functional.scaled_dot_product_attention(
        q.double(), k.double(), v.double()
    )
    err = lambda x: (
        (x.cpu().double() - ref).abs().mean() / ref.abs().mean()
    ).item()
    q, k, v = q.to("tpu"), k.to("tpu"), v.to("tpu")

    default_err = {}
    math_err = {}
    eager_err = {}
    try:
      for mode in ["highest", "high", "medium"]:
        torch.set_float32_matmul_precision(mode)
        default_err[mode] = err(
            torch.nn.functional.scaled_dot_product_attention(q, k, v)
        )
        with sdpa_kernel(SDPBackend.MATH):
          math_err[mode] = err(
              torch.nn.functional.scaled_dot_product_attention(q, k, v)
          )
        eager_err[mode] = err(
            torch.softmax(q @ k.transpose(-1, -2) / 8, -1) @ v
        )
        print(
            f"ISSUE_4847: {mode:8s} default={default_err[mode]:.1e}"
            f" MATH={math_err[mode]:.1e} eager={eager_err[mode]:.1e}"
        )
    finally:
      torch.set_float32_matmul_precision("medium")

    for mode in ["highest", "high", "medium"]:
      self.assertAlmostEqual(math_err[mode], eager_err[mode], delta=1e-5)
    self.assertLess(math_err["highest"], 1e-4)
    self.assertLess(math_err["highest"], math_err["high"])
    self.assertLess(math_err["high"], math_err["medium"])
    self.assertLess(default_err["highest"], 1e-4)
    self.assertLess(default_err["highest"], default_err["high"])
    self.assertLess(default_err["high"], default_err["medium"])

  def test_no_tf32_guard_shlo_and_precedence(self):
    class MatrixPowerModule(torch.nn.Module):

      def forward(self, x):
        # at::linalg_matrix_power uses at::NoTF32Guard internally before
        # dispatching to at::matmul.
        return torch.linalg.matrix_power(x, 2)

    def matmul_model(x):
      return torch.matmul(x, x)

    model = MatrixPowerModule()
    x = torch.randn(16, 16, device="tpu", dtype=torch.float32)
    torch.accelerator.synchronize()

    try:
      # 1. Default global precision ("medium" / DEFAULT): NoTF32Guard forces
      # HIGHEST during the guarded op, and restores DEFAULT on guard exit.
      torch.set_float32_matmul_precision("medium")
      shlo = utils.format_model(model, x, shlo=True)
      self.assertIn("precision = [HIGHEST, HIGHEST]", shlo)
      shlo_after_guard = utils.format_model(matmul_model, x, shlo=True)
      self.assertIn("precision = [DEFAULT, DEFAULT]", shlo_after_guard)
      self.assertNotIn("precision = [HIGHEST, HIGHEST]", shlo_after_guard)

      # 2. Global "high" precision: NoTF32Guard still forces HIGHEST, and
      # restores HIGH on guard exit.
      torch.set_float32_matmul_precision("high")
      shlo_high_global = utils.format_model(model, x, shlo=True)
      self.assertIn("precision = [HIGHEST, HIGHEST]", shlo_high_global)
      shlo_after_high_guard = utils.format_model(matmul_model, x, shlo=True)
      self.assertIn("precision = [HIGH, HIGH]", shlo_after_high_guard)
      self.assertNotIn("precision = [HIGHEST, HIGHEST]", shlo_after_high_guard)

      # 3. Explicit `with precision(...)` context manager overrides NoTF32Guard,
      # and exiting the context manager restores NoTF32Guard -> HIGHEST for
      # guarded ops and global precision for unguarded ops.
      torch.set_float32_matmul_precision("medium")
      with precision(Precision.DEFAULT):
        shlo_scoped_default = utils.format_model(model, x, shlo=True)
        self.assertIn("precision = [DEFAULT, DEFAULT]", shlo_scoped_default)

      with precision(Precision.HIGH):
        shlo_scoped_high = utils.format_model(model, x, shlo=True)
        self.assertIn("precision = [HIGH, HIGH]", shlo_scoped_high)

      shlo_restored = utils.format_model(model, x, shlo=True)
      self.assertIn("precision = [HIGHEST, HIGHEST]", shlo_restored)
      shlo_matmul_restored = utils.format_model(matmul_model, x, shlo=True)
      self.assertIn("precision = [DEFAULT, DEFAULT]", shlo_matmul_restored)
    finally:
      torch.set_float32_matmul_precision("medium")

  def test_no_tf32_guard_backward_precision(self):
    torch.manual_seed(0)
    a_cpu = torch.randn(32, 32, dtype=torch.float64).triu()
    a_cpu.diagonal().add_(2.0)
    b_cpu = torch.randn(32, 32, dtype=torch.float64)

    a_ref = a_cpu.clone().requires_grad_(True)
    b_ref = b_cpu.clone().requires_grad_(True)
    torch.linalg.solve_triangular(a_ref, b_ref, upper=True).sum().backward()

    def run_bwd(mode=None):
      a = (
          a_cpu.to(device="tpu", dtype=torch.float32)
          .detach()
          .requires_grad_(True)
      )
      b = (
          b_cpu.to(device="tpu", dtype=torch.float32)
          .detach()
          .requires_grad_(True)
      )
      out = torch.linalg.solve_triangular(a, b, upper=True)
      loss = out.sum()
      if mode is None:
        loss.backward()
      else:
        with precision(mode):
          loss.backward()
      return (
          (a.grad.cpu().double() - a_ref.grad).norm() / a_ref.grad.norm()
      ).item()

    try:
      # Without context manager, backward uses NoTF32Guard -> HIGHEST even under
      # "medium" or "high".
      torch.set_float32_matmul_precision("medium")
      err_unscoped_medium = run_bwd(mode=None)

      torch.set_float32_matmul_precision("high")
      err_unscoped_high = run_bwd(mode=None)

      torch.set_float32_matmul_precision("medium")
      err_scoped_default = run_bwd(mode=Precision.DEFAULT)
      err_scoped_high = run_bwd(mode=Precision.HIGH)
      err_scoped_highest = run_bwd(mode=Precision.HIGHEST)
    finally:
      torch.set_float32_matmul_precision("medium")

    self.assertAlmostEqual(err_unscoped_medium, err_scoped_highest, places=6)
    self.assertAlmostEqual(err_unscoped_high, err_scoped_highest, places=6)
    self.assertLess(err_scoped_highest, 1e-5)
    self.assertLess(err_scoped_highest, err_scoped_high)
    self.assertLess(err_scoped_high, err_scoped_default)

  def test_no_tf32_guard_no_performance_warning(self):
    x = torch.randn(16, 16, device="tpu", dtype=torch.float32)
    torch.set_float32_matmul_precision("medium")
    with warnings.catch_warnings(record=True) as w:
      warnings.simplefilter("always")
      torch.linalg.matrix_power(x, 2)
      for warning in w:
        self.assertNotIn("TPU is using", str(warning.message))


if __name__ == "__main__":
  absltest.main()
