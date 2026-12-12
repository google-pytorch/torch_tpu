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

"""Tests for perflab/torch_base_test.py."""

from collections.abc import Callable
import gc
import os
from typing import Sequence
import unittest
from unittest import mock
import weakref

from absl.testing import absltest
from absl.testing import flagsaver
from absl.testing import parameterized
import torch
from torch import nn
from perflab import common
from perflab import context as context_lib
from perflab import discovery as discovery_lib
from perflab import export as export_lib
from perflab import flags as flags_lib
from perflab import measure as measure_lib
from perflab import mode as mode_lib
from perflab import registry as registry_lib
from perflab import step_lib
from perflab import steps
from perflab import target as target_lib
from perflab import torch_base_test
from tests import seed_test_utils

# Registers the steppers that `make_run_step` resolves.
discovery_lib.import_submodules(steps)

# Captured once at import time before any test calls `reset_state()`, so
# `setUp` restores the unpatched PyTorch function between tests.
_ORIG_CREATE_RESOLUTION_CALLBACK = (
    torch._jit_internal.createResolutionCallbackFromFrame
)

_IN_FEATURES = 4
_OUT_FEATURES = 3
_BATCH_SIZE = 2


def _forward_factory(ctx: context_lib.Context):
  del ctx  # Unused.
  return (
      nn.Linear(_IN_FEATURES, _OUT_FEATURES),
      (torch.randn(_BATCH_SIZE, _IN_FEATURES),),
      {},
  )


def _training_factory(ctx: context_lib.Context):
  del ctx  # Unused.
  model = nn.Linear(_IN_FEATURES, _OUT_FEATURES)
  optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
  return model, (torch.randn(_BATCH_SIZE, _IN_FEATURES),), {}, optimizer


def _failing_factory(ctx: context_lib.Context):
  del ctx  # Unused.
  raise RuntimeError("simulated factory failure")


def _spec(
    name: str,
    factory: registry_lib.Factory,
    stepper: step_lib.StepperType,
    skipped_run_modes: frozenset[str] = frozenset(),
) -> registry_lib.BenchmarkSpec:
  return registry_lib.BenchmarkSpec(
      name=name,
      factory=factory,
      stepper=stepper,
      presubmit=registry_lib.PresubmitPolicy.RUN,
      dtype=target_lib.DType.FP32,
      skipped_run_modes=skipped_run_modes,
  )


_FORWARD_SPEC = _spec(
    "toy_forward", _forward_factory, step_lib.StepperType.FORWARD
)
_TRAINING_SPEC = _spec(
    "toy_training", _training_factory, step_lib.StepperType.TRAINING
)
_FAILING_SPEC = _spec(
    "toy_failing", _failing_factory, step_lib.StepperType.FORWARD
)
_SKIPPED_SPEC = _spec(
    "toy_skipped",
    _forward_factory,
    step_lib.StepperType.FORWARD,
    skipped_run_modes=frozenset({common.RunMode.EAGER_DEFAULT.value}),
)


def _cpu_context() -> context_lib.Context:
  return context_lib.Context(
      target=target_lib.make_target(
          target_lib.Platform.CPU, dtype=target_lib.DType.FP32
      ),
      run_scope=context_lib.RunScope.PRESUBMIT,
  )


class MakeRunStepTest(seed_test_utils.RepeatableTest):

  def test_forward_step_runs_the_model(self):
    stepper, _ = torch_base_test.make_run_step(
        _FORWARD_SPEC, _cpu_context(), common.RunMode.EAGER_DEFAULT
    )

    out = stepper.get_step_fn()()

    self.assertEqual(out.shape, (_BATCH_SIZE, _OUT_FEATURES))
    self.assertFalse(out.requires_grad)

  def test_training_step_updates_params(self):
    stepper, _ = torch_base_test.make_run_step(
        _TRAINING_SPEC, _cpu_context(), common.RunMode.EAGER_DEFAULT
    )
    params = stepper.get_params()
    before = {name: p.detach().clone() for name, p in params.items()}

    loss = stepper.get_step_fn()()

    self.assertEqual(loss.ndim, 0)
    for name, p in params.items():
      self.assertFalse(torch.equal(before[name], p), name)

  def test_seeds_rngs_before_building(self):
    def build_weight():
      stepper, _ = torch_base_test.make_run_step(
          _TRAINING_SPEC, _cpu_context(), common.RunMode.EAGER_DEFAULT
      )
      return stepper.get_params()["weight"].detach().clone()

    first = build_weight()
    torch.manual_seed(1234)
    second = build_weight()

    self.assertTrue(torch.equal(first, second))


def _fake_test_class(
    failures: Sequence[discovery_lib.ImportFailure] = (),
) -> type[torch_base_test.BaseTorchBenchmarkTest]:
  """Returns a test class that runs the toy cases below on CPU.

  The class is built here rather than at module level so that the test loader
  does not run the `test_benchmark_imports` method it inherits.

  Args:
    failures: The import failures that the class reports.
  """

  class FakeTorchBenchmarkTest(torch_base_test.BaseTorchBenchmarkTest):
    framework = mode_lib.Framework.TORCH
    platform = target_lib.Platform.CPU
    import_failures = tuple(failures)

    def forward_case(self):
      self.run_case(_FORWARD_SPEC, common.RunMode.EAGER_DEFAULT)

    def failing_case(self):
      self.run_case(_FAILING_SPEC, common.RunMode.EAGER_DEFAULT)

    def skipped_case(self):
      self.run_case(_SKIPPED_SPEC, common.RunMode.EAGER_DEFAULT)

  return FakeTorchBenchmarkTest


class RunCaseTest(seed_test_utils.RepeatableTest):

  def setUp(self):
    super().setUp()
    self.enter_context(
        mock.patch.object(
            torch._jit_internal,
            "createResolutionCallbackFromFrame",
            _ORIG_CREATE_RESOLUTION_CALLBACK,
        )
    )
    self.enter_context(
        flagsaver.flagsaver(
            (flags_lib.RUN_IN_SUBPROCESS, False),
            (flags_lib.SKIP_BEHAVIOR, "skip"),
            (flags_lib.DRY_RUN, False),
            (flags_lib.COUNT_FLOPS, False),
            (measure_lib.MIN_WARMUP_STEPS, 1),
            (measure_lib.MAX_WARMUP_STEPS, 1),
            (measure_lib.POST_WARMUP_STEPS, 0),
        )
    )
    self.exported = []
    self.enter_context(
        mock.patch.object(export_lib, "export", new=self.exported.append)
    )
    self.mock_export_skip = self.enter_context(
        mock.patch.object(export_lib, "export_skip", autospec=True)
    )

  def _run(
      self,
      method_name: str,
      failures: Sequence[discovery_lib.ImportFailure] = (),
  ) -> unittest.TestResult:
    result = unittest.TestResult()  # UNITTEST_OK=result of a fake test case
    _fake_test_class(failures)(method_name).run(result)
    return result

  def test_measured_case_is_exported_as_succeeded(self):
    result = self._run("forward_case")

    self.assertEmpty(result.errors)
    self.assertEmpty(result.failures)
    self.assertEmpty(result.skipped)
    (data,) = self.exported
    self.assertEqual(data.spec_name, "toy_forward")
    self.assertEqual(data.platform, target_lib.Platform.CPU)
    self.assertEqual(data.framework, mode_lib.Framework.TORCH)
    self.assertEqual(data.run_mode, common.RunMode.EAGER_DEFAULT)
    self.assertTrue(data.succeeded)
    self.assertGreater(data.metrics.e2e_wall_time_seconds, 0.0)
    self.assertGreater(data.metrics.first_step_time_seconds, 0.0)

  def test_failed_case_is_exported_as_failed(self):
    result = self._run("failing_case")

    self.assertLen(result.errors, 1)
    self.assertIn("simulated factory failure", result.errors[0][1])
    (data,) = self.exported
    self.assertEqual(data.spec_name, "toy_failing")
    self.assertFalse(data.succeeded)

  def test_skipped_case_is_not_run(self):
    result = self._run("skipped_case")

    self.assertLen(result.skipped, 1)
    self.assertEmpty(self.exported)
    self.mock_export_skip.assert_not_called()

  def test_dry_run_writes_the_test_method_name(self):
    output_dir = self.create_tempdir().full_path
    self.enter_context(
        mock.patch.dict(os.environ, {"TEST_UNDECLARED_OUTPUTS_DIR": output_dir})
    )

    with flagsaver.flagsaver((flags_lib.DRY_RUN, True)):
      result = self._run("forward_case")

    self.assertEmpty(result.errors)
    self.assertEmpty(self.exported)
    with open(os.path.join(output_dir, "test_targets.txt")) as f:
      self.assertEqual(f.read(), "forward_case\n")

  def test_import_failures_fail_the_imports_test(self):
    failure = discovery_lib.ImportFailure(
        module="perflab.models.broken", error=ImportError("no module")
    )

    result = self._run("test_benchmark_imports", failures=[failure])

    self.assertLen(result.failures, 1)
    self.assertIn("perflab.models.broken", result.failures[0][1])

  def test_imports_test_passes_without_import_failures(self):
    result = self._run("test_benchmark_imports")

    self.assertTrue(result.wasSuccessful())


class ResetStateTest(seed_test_utils.RepeatableTest):

  def setUp(self):
    super().setUp()
    self.enter_context(
        mock.patch.object(
            torch._jit_internal,
            "createResolutionCallbackFromFrame",
            _ORIG_CREATE_RESOLUTION_CALLBACK,
        )
    )
    self.enter_context(mock.patch.dict(os.environ, {}, clear=False))
    self.addCleanup(torch._dynamo.reset)

  def _make_compiled_counter(
      self,
  ) -> tuple[Callable[[torch.Tensor], torch.Tensor], list[int]]:
    compile_calls = [0]

    def _counting_backend(gm, example_inputs):
      del example_inputs
      compile_calls[0] += 1
      return gm

    compiled = torch.compile(lambda x: x + 1, backend=_counting_backend)
    return compiled, compile_calls

  def _make_unreachable_cycle_ref(self) -> weakref.ReferenceType[object]:
    class _CycleNode:
      peer: object = None

    first_node, second_node = _CycleNode(), _CycleNode()
    first_node.peer = second_node
    second_node.peer = first_node
    return weakref.ref(first_node)

  @parameterized.named_parameters(
      dict(
          testcase_name="eager_default", run_mode=common.RunMode.EAGER_DEFAULT
      ),
      dict(testcase_name="compiled", run_mode=common.RunMode.COMPILED),
  )
  def test_cuda_reset_clears_dynamo_gc_and_allocator_in_order(
      self, run_mode: common.RunMode
  ):
    compiled, compile_calls = self._make_compiled_counter()
    x = torch.zeros(2)
    compiled(x)
    compiled(x)
    self.assertEqual(compile_calls[0], 1)

    gc.disable()
    self.addCleanup(gc.enable)
    cycle_ref = self._make_unreachable_cycle_ref()
    self.assertIsNotNone(cycle_ref())

    cuda_events: list[object] = []
    self.enter_context(
        mock.patch.object(
            torch.cuda,
            "is_initialized",
            autospec=True,
            return_value=True,
        )
    )
    self.enter_context(
        mock.patch.object(
            torch.cuda,
            "synchronize",
            autospec=True,
            side_effect=lambda dev=None: cuda_events.append(
                ("synchronize", dev)
            ),
        )
    )

    def _empty_cache():
      # Cyclic garbage must be collected before releasing cached CUDA blocks.
      self.assertIsNone(cycle_ref())
      cuda_events.append("empty_cache")

    self.enter_context(
        mock.patch.object(
            torch.cuda,
            "empty_cache",
            autospec=True,
            side_effect=_empty_cache,
        )
    )
    self.enter_context(
        mock.patch.object(
            torch.cuda,
            "reset_peak_memory_stats",
            autospec=True,
            side_effect=lambda dev=None: cuda_events.append(
                ("reset_peak_memory_stats", dev)
            ),
        )
    )
    target = target_lib.make_target(target_lib.Platform.B200_1)
    device = torch.device("cuda")

    torch_base_test.reset_state(target, device, run_mode)

    self.assertIsNone(cycle_ref())
    self.assertEqual(
        cuda_events,
        [
            ("synchronize", device),
            "empty_cache",
            ("reset_peak_memory_stats", device),
        ],
    )
    compiled(x)
    self.assertEqual(compile_calls[0], 2)

  @parameterized.named_parameters(
      dict(
          testcase_name="before_cuda_init",
          device_type="cuda",
          cuda_initialized=False,
      ),
      dict(
          testcase_name="cpu_device",
          device_type="cpu",
          cuda_initialized=True,
      ),
  )
  def test_cuda_target_skips_cuda_runtime_calls_when_uninitialized_or_cpu(
      self, device_type: str, cuda_initialized: bool
  ):
    compiled, compile_calls = self._make_compiled_counter()
    x = torch.zeros(2)
    compiled(x)
    self.assertEqual(compile_calls[0], 1)

    gc.disable()
    self.addCleanup(gc.enable)
    cycle_ref = self._make_unreachable_cycle_ref()
    self.assertIsNotNone(cycle_ref())

    self.enter_context(
        mock.patch.object(
            torch.cuda,
            "is_initialized",
            autospec=True,
            return_value=cuda_initialized,
        )
    )
    mock_sync = self.enter_context(
        mock.patch.object(torch.cuda, "synchronize", autospec=True)
    )
    mock_empty = self.enter_context(
        mock.patch.object(torch.cuda, "empty_cache", autospec=True)
    )
    mock_reset_peak = self.enter_context(
        mock.patch.object(torch.cuda, "reset_peak_memory_stats", autospec=True)
    )
    target = target_lib.make_target(target_lib.Platform.B200_1)

    torch_base_test.reset_state(
        target, torch.device(device_type), common.RunMode.EAGER_DEFAULT
    )

    self.assertIsNone(cycle_ref())
    compiled(x)
    self.assertEqual(compile_calls[0], 2)
    mock_sync.assert_not_called()
    mock_empty.assert_not_called()
    mock_reset_peak.assert_not_called()

  def test_cpu_eager_target_skips_cuda_and_dynamo_reset(self):
    compiled, compile_calls = self._make_compiled_counter()
    x = torch.zeros(2)
    compiled(x)
    self.assertEqual(compile_calls[0], 1)

    mock_sync = self.enter_context(
        mock.patch.object(torch.cuda, "synchronize", autospec=True)
    )
    mock_empty = self.enter_context(
        mock.patch.object(torch.cuda, "empty_cache", autospec=True)
    )
    mock_reset_peak = self.enter_context(
        mock.patch.object(torch.cuda, "reset_peak_memory_stats", autospec=True)
    )
    target = target_lib.make_target(target_lib.Platform.CPU)

    torch_base_test.reset_state(
        target, torch.device("cpu"), common.RunMode.EAGER_DEFAULT
    )

    compiled(x)
    self.assertEqual(compile_calls[0], 1)
    mock_sync.assert_not_called()
    mock_empty.assert_not_called()
    mock_reset_peak.assert_not_called()

  def test_reset_state_sets_teardown_cupti_on_cuda_only(self):
    os.environ.pop("TEARDOWN_CUPTI", None)
    self.enter_context(
        mock.patch.object(
            torch.cuda, "is_initialized", autospec=True, return_value=False
        )
    )

    torch_base_test.reset_state(
        target_lib.make_target(target_lib.Platform.CPU),
        torch.device("cpu"),
        common.RunMode.EAGER_DEFAULT,
    )
    self.assertNotIn("TEARDOWN_CUPTI", os.environ)

    torch_base_test.reset_state(
        target_lib.make_target(target_lib.Platform.B200_1),
        torch.device("cuda"),
        common.RunMode.EAGER_DEFAULT,
    )
    self.assertEqual(os.environ.get("TEARDOWN_CUPTI"), "1")

    os.environ["TEARDOWN_CUPTI"] = "0"
    torch_base_test.reset_state(
        target_lib.make_target(target_lib.Platform.B200_1),
        torch.device("cuda"),
        common.RunMode.EAGER_DEFAULT,
    )
    self.assertEqual(os.environ.get("TEARDOWN_CUPTI"), "0")

  def test_reset_state_prevents_jit_resolution_callback_frame_leak(self):
    self.assertIs(
        torch._jit_internal.createResolutionCallbackFromFrame,
        _ORIG_CREATE_RESOLUTION_CALLBACK,
    )
    saved_callbacks: list[Callable[[str], object]] = []

    class _Sentinel:
      pass

    def _inner_creating_callback():
      local_val = 42
      saved_callbacks.append(
          torch._jit_internal.createResolutionCallbackFromFrame(0)
      )
      return local_val

    def _outer_holding_model():
      sentinel = _Sentinel()
      ref = weakref.ref(sentinel)
      _inner_creating_callback()
      return ref

    torch_base_test.reset_state(
        target_lib.make_target(target_lib.Platform.B200_1),
        torch.device("cpu"),
        common.RunMode.EAGER_DEFAULT,
    )
    self.assertIsNot(
        torch._jit_internal.createResolutionCallbackFromFrame,
        _ORIG_CREATE_RESOLUTION_CALLBACK,
    )
    sentinel_ref = _outer_holding_model()
    gc.collect()

    self.assertIsNone(sentinel_ref())
    rcb = saved_callbacks[0]
    self.assertEqual(rcb("local_val"), 42)
    self.assertIs(rcb("torch"), torch)
    self.assertIs(rcb("int"), int)
    self.assertIsNone(rcb("_nonexistent_symbol_xyz"))


if __name__ == "__main__":
  absltest.main()
