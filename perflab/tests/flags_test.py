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

"""Tests for perflab/flags.py."""

import os
from unittest import mock

from absl import flags
from absl.testing import absltest
from absl.testing import flagsaver
from absl.testing import parameterized
from perflab.core import context as context_lib
from perflab.core import mode as run_mode_lib
from perflab.core import target as target_lib
from perflab.runner import flags as flags_lib
from tests import seed_test_utils


class FakeTensorModeValidatorTest(seed_test_utils.RepeatableTest):

  @parameterized.parameters(
      context_lib.RunScope.PRESUBMIT, context_lib.RunScope.FULL
  )
  def test_accepted_on_cpu(self, run_scope: context_lib.RunScope):
    with (
        mock.patch.dict(os.environ, {target_lib.PLATFORM_ENV_VAR: "cpu"}),
        flagsaver.flagsaver(
            (flags_lib.RUN_SCOPE, run_scope),
            (flags_lib.FAKE_TENSOR_MODE, True),
        ),
    ):
      self.assertTrue(flags_lib.FAKE_TENSOR_MODE.value)

  @parameterized.parameters("v5e_1x1", "b200_1", "v7_1x1x1")
  def test_rejected_outside_cpu(self, platform: str):
    with mock.patch.dict(os.environ, {target_lib.PLATFORM_ENV_VAR: platform}):
      with self.assertRaisesRegex(
          flags.IllegalFlagValueError, "fake_tensor_mode is only valid"
      ):
        with flagsaver.flagsaver((flags_lib.FAKE_TENSOR_MODE, True)):
          pass


class BatchSweepFlagsTest(seed_test_utils.RepeatableTest):

  def test_parse_batch_sizes_and_run_modes(self):
    self.assertEqual(flags_lib.parse_batch_sizes(["8", "2", "8"]), (2, 8))
    self.assertEqual(
        flags_lib.parse_run_modes(["eager_optimized", "compiled"]),
        frozenset({
            run_mode_lib.RunMode.EAGER_OPTIMIZED,
            run_mode_lib.RunMode.COMPILED,
        }),
    )

  def test_batch_sweep_requires_full_scope(self):
    with flagsaver.flagsaver(
        (flags_lib.RUN_SCOPE, context_lib.RunScope.FULL),
        (flags_lib.BATCH_SWEEP, True),
    ):
      self.assertTrue(flags_lib.BATCH_SWEEP.value)
    with self.assertRaisesRegex(
        flags.IllegalFlagValueError, "batch_sweep is only valid"
    ):
      with flagsaver.flagsaver(
          (flags_lib.RUN_SCOPE, context_lib.RunScope.PRESUBMIT),
          (flags_lib.BATCH_SWEEP, True),
      ):
        pass

  @parameterized.parameters(["0"], ["-4", "8"], ["x"])
  def test_batch_sweep_sizes_must_be_positive_integers(self, *values: str):
    with self.assertRaises(flags.IllegalFlagValueError):
      with flagsaver.flagsaver((flags_lib.BATCH_SWEEP_SIZES, list(values))):
        pass

  @parameterized.parameters([], ["compiled", "eager"], ["COMPILED"])
  def test_batch_sweep_run_modes_must_be_run_modes(self, *values: str):
    with self.assertRaisesRegex(
        flags.IllegalFlagValueError, "batch_sweep_run_modes"
    ):
      with flagsaver.flagsaver((flags_lib.BATCH_SWEEP_RUN_MODES, list(values))):
        pass

  def test_batch_sweep_only_requires_batch_sweep(self):
    with flagsaver.flagsaver(
        (flags_lib.BATCH_SWEEP, True), (flags_lib.BATCH_SWEEP_ONLY, True)
    ):
      self.assertTrue(flags_lib.BATCH_SWEEP_ONLY.value)
    with self.assertRaisesRegex(
        flags.IllegalFlagValueError, "batch_sweep_only is only valid with"
    ):
      with flagsaver.flagsaver(
          (flags_lib.BATCH_SWEEP, False), (flags_lib.BATCH_SWEEP_ONLY, True)
      ):
        pass


class MeasureConfigFromFlagsTest(seed_test_utils.RepeatableTest):

  @parameterized.named_parameters(
      dict(
          testcase_name="event_probe_keeps_steps_when_xprof_disabled",
          uses_xprof_device_time=False,
          enable_xprof=False,
          xprof_steps=2,
          expected_steps=2,
      ),
      dict(
          testcase_name="event_probe_keeps_steps_when_xprof_enabled",
          uses_xprof_device_time=False,
          enable_xprof=True,
          xprof_steps=2,
          expected_steps=2,
      ),
      dict(
          testcase_name="event_probe_zero_when_xprof_steps_nonpositive",
          uses_xprof_device_time=False,
          enable_xprof=False,
          xprof_steps=0,
          expected_steps=0,
      ),
      dict(
          testcase_name="xprof_probe_zero_when_xprof_disabled",
          uses_xprof_device_time=True,
          enable_xprof=False,
          xprof_steps=2,
          expected_steps=0,
      ),
      dict(
          testcase_name="xprof_probe_keeps_steps_when_xprof_enabled",
          uses_xprof_device_time=True,
          enable_xprof=True,
          xprof_steps=2,
          expected_steps=2,
      ),
      dict(
          testcase_name="xprof_probe_zero_when_xprof_steps_nonpositive",
          uses_xprof_device_time=True,
          enable_xprof=True,
          xprof_steps=0,
          expected_steps=0,
      ),
  )
  def test_device_time_steps(
      self,
      uses_xprof_device_time: bool,
      enable_xprof: bool,
      xprof_steps: int,
      expected_steps: int,
  ):
    with flagsaver.flagsaver(
        (flags_lib.ENABLE_XPROF, enable_xprof),
        (flags_lib.XPROF_STEPS, xprof_steps),
    ):
      config = flags_lib.measure_config_from_flags(
          uses_xprof_device_time=uses_xprof_device_time
      )
    self.assertEqual(config.device_time_steps, expected_steps)


if __name__ == "__main__":
  absltest.main()
