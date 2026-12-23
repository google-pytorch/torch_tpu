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

"""Unit tests for torch_tpu._loader."""

import enum
from unittest import mock

from absl import flags
from absl.testing import absltest
import torch
from torch_tpu import _loader
from torch_tpu._internal.distributed import multiprocessing
from torch_tpu._internal.distributed import tpu_distributed
from torch_tpu._internal.utils import hardware
from tests import seed_test_utils
from tests import subprocess_test_utils


class TestMode(enum.Enum):
  """Subprocess test modes for loader initialization tests."""

  REGISTER_BACKENDS_AFTER_GLOO_INIT = "register_backends_after_gloo_init"


_TEST_MODE = flags.DEFINE_enum_class(
    "test_mode", None, TestMode, "The test mode to run."
)


class LoaderWorkerTest(seed_test_utils.MultiProcessRepeatableTest):
  """Worker test class running individual test cases in isolated subprocesses."""

  def setUp(self) -> None:
    if _TEST_MODE.value is None:
      self.skipTest("test_mode flag not provided.")
    super().setUp()

  def test_register_backends_after_gloo_init(self) -> None:
    self.assertFalse(_loader._LOADED)  # pylint: disable=protected-access
    self.assertFalse(torch.distributed.is_backend_available("tpu_dist"))
    self.assertFalse(torch.distributed.is_backend_available("tpu"))

    torch.distributed.init_process_group(
        backend="gloo",
        store=torch.distributed.HashStore(),
        rank=0,
        world_size=1,
    )
    self.addCleanup(torch.distributed.destroy_process_group)
    self.assertTrue(torch.distributed.is_initialized())

    with mock.patch.object(
        hardware, "get_tpu_device_count", autospec=True, return_value=1
    ):
      _loader.load()

    self.assertIn("tpu_dist", torch.distributed.Backend.backend_list)
    self.assertIn("tpu", torch.distributed.Backend.backend_list)
    self.assertTrue(torch.distributed.is_backend_available("tpu_dist"))
    self.assertTrue(torch.distributed.is_backend_available("tpu"))
    self.assertEqual(
        torch.distributed.Backend.default_device_backend_map.get("tpu"),
        "tpu_dist",
    )
    for backend_name in ("TPU_DIST", "TPU"):
      # pylint: disable-next=protected-access
      plugin = torch.distributed.Backend._plugins[backend_name]
      self.assertTrue(plugin.extended_api)
      self.assertEqual(
          plugin.creator_fn,
          tpu_distributed.create_process_group,
      )


class LoaderTest(
    subprocess_test_utils.SubprocessTestMixin,
    seed_test_utils.MultiProcessRepeatableTest,
):
  """Parent test running isolated worker subprocesses for loader tests."""

  WORKER_TEST_METHOD_TEMPLATE = "LoaderWorkerTest.test_{mode.value}"

  def setUp(self) -> None:
    super().setUp()
    if _TEST_MODE.value is not None:
      self.skipTest("Skipping parent test in sub-test mode.")

  def test_registers_distributed_backends_when_pg_already_initialized(
      self,
  ) -> None:
    self.run_sub_test(
        TestMode.REGISTER_BACKENDS_AFTER_GLOO_INIT,
        env_updates={"TORCH_DEVICE_BACKEND_AUTOLOAD": "0"},
    )


if __name__ == "__main__":
  multiprocessing.handle_test_main(absltest.main)
