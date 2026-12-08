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

"""Tests for perflab/workload.py and the throughput metrics."""

from absl.testing import absltest
from absl.testing import parameterized
import torch
from perflab.core import descriptors
from perflab.core import metrics as metrics_lib
from perflab.core import workload as workload_lib
from tests import seed_test_utils

_FORWARD = descriptors.Forward()


class WorkloadTest(seed_test_utils.RepeatableTest):

  def test_with_batch_size(self):
    self.assertEqual(
        workload_lib.Workload(16, 2048).with_batch_size(4),
        workload_lib.Workload(4, 2048),
    )

  def test_require_seq_len(self):
    self.assertEqual(workload_lib.Workload(2, 128).require_seq_len(), 128)
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=test
        ValueError, "declares no seq_len"
    ):
      workload_lib.Workload(2).require_seq_len()

  def test_invalid_workload(self):
    with self.assertRaisesRegex(
        ValueError, "batch_size"
    ):  # ASSERT_RAISES_OK=test
      workload_lib.Workload(batch_size=0)
    with self.assertRaisesRegex(ValueError, "seq_len"):  # ASSERT_RAISES_OK=test
      workload_lib.Workload(batch_size=1, seq_len=0)


class StepWorkTest(seed_test_utils.RepeatableTest):

  def test_forward(self):
    workload = workload_lib.Workload(batch_size=4, seq_len=128)
    self.assertEqual(
        workload_lib.step_work(workload, _FORWARD),
        workload_lib.StepWork(
            workload=workload, samples_per_step=4, tokens_per_step=512
        ),
    )

  def test_training_accumulates_micro_batches(self):
    workload = workload_lib.Workload(batch_size=4, seq_len=128)
    self.assertEqual(
        workload_lib.step_work(workload, descriptors.Training(accum_steps=3)),
        workload_lib.StepWork(
            workload=workload, samples_per_step=12, tokens_per_step=1536
        ),
    )

  def test_samples_without_tokens(self):
    workload = workload_lib.Workload(batch_size=32)
    self.assertEqual(
        workload_lib.step_work(workload, _FORWARD),
        workload_lib.StepWork(
            workload=workload, samples_per_step=32, tokens_per_step=None
        ),
    )

  def test_devices_of_a_replica_share_the_work(self):
    # The 8 devices of a tensor-parallel replica process the same 4 x 128
    # tokens, so each does 1/8 of the work.
    workload = workload_lib.Workload(batch_size=4, seq_len=128)
    self.assertEqual(
        workload_lib.step_work(workload, _FORWARD, devices_per_replica=8),
        workload_lib.StepWork(
            workload=workload, samples_per_step=0.5, tokens_per_step=64
        ),
    )

  def test_devices_of_a_replica_share_the_decoded_tokens(self):
    # The 8 devices of a tensor-parallel replica generate the same 4 x 16
    # tokens, so each does 1/8 of the work.
    workload = workload_lib.Workload(batch_size=4, seq_len=2048)
    self.assertEqual(
        workload_lib.step_work(
            workload,
            descriptors.Decode(output_tokens=16),
            devices_per_replica=8,
        ),
        workload_lib.StepWork(
            workload=workload, samples_per_step=None, tokens_per_step=8
        ),
    )

  def test_invalid_devices_per_replica(self):
    with self.assertRaisesRegex(
        ValueError, "devices_per_replica"
    ):  # ASSERT_RAISES_OK=test
      workload_lib.step_work(
          workload_lib.Workload(1), _FORWARD, devices_per_replica=0
      )

  def test_decode_counts_generated_tokens(self):
    workload = workload_lib.Workload(batch_size=4, seq_len=2048)
    self.assertEqual(
        workload_lib.step_work(workload, descriptors.Decode()),
        workload_lib.StepWork(
            workload=workload,
            samples_per_step=None,
            tokens_per_step=4 * descriptors.DEFAULT_DECODE_OUTPUT_TOKENS,
        ),
    )
    self.assertEqual(
        workload_lib.step_work(workload, descriptors.Decode(output_tokens=8)),
        workload_lib.StepWork(
            workload=workload, samples_per_step=None, tokens_per_step=32
        ),
    )


class CheckBuiltInputsTest(seed_test_utils.RepeatableTest):

  @parameterized.named_parameters(
      (
          "token_ids",
          workload_lib.Workload(4, 128),
          descriptors.ModelInputs(
              "model",
              kwargs={"input_ids": torch.zeros(4, 128, dtype=torch.long)},
          ),
      ),
      (
          "inputs_embeds",
          workload_lib.Workload(2, 16),
          descriptors.ModelInputs(
              "model", kwargs={"inputs_embeds": torch.zeros(2, 16, 32)}
          ),
      ),
      (
          "decoder_token_ids",
          workload_lib.Workload(16, 448),
          descriptors.ModelInputs(
              "model",
              kwargs={
                  "input_features": torch.zeros(16, 80, 3000),
                  "decoder_input_ids": torch.zeros(16, 448),
              },
          ),
      ),
      (
          "packed_token_ids",
          workload_lib.Workload(2, 1024),
          descriptors.ModelInputs(
              "model", args=(torch.zeros(2048, dtype=torch.long),)
          ),
      ),
      (
          "images",
          workload_lib.Workload(32),
          descriptors.ModelInputs(
              "model", args=(torch.zeros(32, 3, 224, 224),)
          ),
      ),
      (
          "nested",
          workload_lib.Workload(8),
          descriptors.ModelInputs(
              "model", kwargs={"inputs": [{"pixel_values": torch.zeros(8, 3)}]}
          ),
      ),
  )
  def test_matches(self, workload, model_inputs):
    self.assertIsNone(workload_lib.check_built_inputs(workload, model_inputs))

  @parameterized.named_parameters(
      (
          "other_batch_size",
          workload_lib.Workload(16, 128),
          descriptors.ModelInputs(
              "model",
              kwargs={"input_ids": torch.zeros(4, 128, dtype=torch.long)},
          ),
      ),
      (
          "other_seq_len",
          workload_lib.Workload(4, 2048),
          descriptors.ModelInputs(
              "model",
              kwargs={"input_ids": torch.zeros(4, 512, dtype=torch.long)},
          ),
      ),
      (
          "other_image_batch",
          workload_lib.Workload(8),
          descriptors.ModelInputs(
              "model", args=(torch.zeros(32, 3, 224, 224),)
          ),
      ),
      (
          "no_tensors",
          workload_lib.Workload(1),
          descriptors.ModelInputs("model", args=(1, 2), kwargs={"x": "y"}),
      ),
  )
  def test_mismatches(self, workload, model_inputs):
    mismatch = workload_lib.check_built_inputs(workload, model_inputs)
    self.assertIsNotNone(mismatch)
    self.assertIn(str(workload), mismatch)


class ThroughputMetricsTest(seed_test_utils.RepeatableTest):

  def test_throughput_from_wall_and_device_time(self):
    metrics = metrics_lib.PerformanceMetrics(
        post_warmup_step_time_seconds=0.5,
        throughput_step_time_seconds=0.5,
        average_post_warmup_device_time_seconds=0.25,
        step_work=workload_lib.StepWork(
            workload=workload_lib.Workload(batch_size=4, seq_len=128),
            samples_per_step=4,
            tokens_per_step=512,
        ),
    )
    metric_map = metrics.metric_map()
    expected = {
        "batch_size": 4.0,
        "seq_len": 128.0,
        "samples_per_step": 4.0,
        "tokens_per_step": 512.0,
        "samples_per_second": 8.0,
        "device_samples_per_second": 16.0,
        "tokens_per_second": 1024.0,
        "device_tokens_per_second": 2048.0,
    }
    self.assertEqual({key: metric_map.get(key) for key in expected}, expected)

  def test_throughput_from_pipelined_step_time(self):
    metrics = metrics_lib.PerformanceMetrics(
        post_warmup_step_time_seconds=0.5,
        pipelined_step_time_seconds=0.25,
        num_pipelined_steps=40,
        throughput_step_time_seconds=0.25,
        average_post_warmup_device_time_seconds=0.2,
        step_work=workload_lib.StepWork(
            workload=workload_lib.Workload(batch_size=4, seq_len=128),
            samples_per_step=4,
            tokens_per_step=512,
        ),
    )
    metric_map = metrics.metric_map()
    expected = {
        # The throughput comes from the pipelined steps; the latency and the
        # device throughput are unchanged.
        "samples_per_second": 16.0,
        "tokens_per_second": 2048.0,
        "device_samples_per_second": 20.0,
        "device_tokens_per_second": 2560.0,
        "post_warmup_step_time_seconds": 0.5,
        "pipelined_step_time_seconds": 0.25,
        "pipelined_step_time_ms": 250.0,
        "num_pipelined_steps": 40.0,
    }
    self.assertEqual({key: metric_map.get(key) for key in expected}, expected)
    self.assertNotIn("pipelined_samples_per_second", metric_map)
    self.assertNotIn("pipelined_tokens_per_second", metric_map)

  def test_throughput_from_synchronized_steps_without_pipelined_steps(self):
    # Decode and torchax, whose steppers do not support pipelined steps, keep
    # the synchronized throughput.
    metric_map = metrics_lib.PerformanceMetrics(
        post_warmup_step_time_seconds=0.5,
        throughput_step_time_seconds=0.5,
        step_work=workload_lib.StepWork(
            workload=workload_lib.Workload(batch_size=2, seq_len=2048),
            samples_per_step=None,
            tokens_per_step=32,
        ),
    ).metric_map()
    self.assertEqual(metric_map["tokens_per_second"], 64.0)
    for key in (
        "pipelined_step_time_seconds",
        "pipelined_step_time_ms",
        "num_pipelined_steps",
    ):
      self.assertNotIn(key, metric_map)

  def test_no_throughput_without_throughput_step_time(self):
    # E.g. the pipelined steps were disabled or ran out of memory.
    metric_map = metrics_lib.PerformanceMetrics(
        post_warmup_step_time_seconds=0.5,
        throughput_step_time_seconds=None,
        average_post_warmup_device_time_seconds=0.25,
        step_work=workload_lib.StepWork(
            workload=workload_lib.Workload(batch_size=4, seq_len=128),
            samples_per_step=4,
            tokens_per_step=512,
        ),
    ).metric_map()
    self.assertNotIn("samples_per_second", metric_map)
    self.assertNotIn("tokens_per_second", metric_map)
    # The latency and the device throughput are still exported.
    self.assertEqual(metric_map["post_warmup_step_time_seconds"], 0.5)
    self.assertEqual(metric_map["device_samples_per_second"], 16.0)

  def test_no_device_throughput_without_device_time(self):
    metrics = metrics_lib.PerformanceMetrics(
        post_warmup_step_time_seconds=2.0,
        throughput_step_time_seconds=2.0,
        step_work=workload_lib.StepWork(
            workload=workload_lib.Workload(batch_size=8),
            samples_per_step=8,
            tokens_per_step=None,
        ),
    )
    metric_map = metrics.metric_map()
    self.assertEqual(metric_map["samples_per_second"], 4.0)
    for key in (
        "seq_len",
        "tokens_per_step",
        "tokens_per_second",
        "device_samples_per_second",
    ):
      self.assertNotIn(key, metric_map)

  def test_decode_exports_only_tokens(self):
    metrics = metrics_lib.PerformanceMetrics(
        post_warmup_step_time_seconds=0.5,
        throughput_step_time_seconds=0.5,
        step_work=workload_lib.StepWork(
            workload=workload_lib.Workload(batch_size=2, seq_len=2048),
            samples_per_step=None,
            tokens_per_step=32,
        ),
    )
    metric_map = metrics.metric_map()
    self.assertEqual(metric_map["tokens_per_second"], 64.0)
    self.assertNotIn("samples_per_second", metric_map)

  def test_no_throughput_without_step_work(self):
    metric_map = metrics_lib.PerformanceMetrics(
        post_warmup_step_time_seconds=0.5, throughput_step_time_seconds=0.5
    ).metric_map()
    for key in ("batch_size", "samples_per_second", "tokens_per_second"):
      self.assertNotIn(key, metric_map)


if __name__ == "__main__":
  absltest.main()
