# Copyright 2025 Google LLC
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

"""Basic single TPU tests for TPU process group backend."""

import datetime
from unittest import mock

from absl import logging
from absl.testing import absltest
from absl.testing import parameterized
import portpicker
import torch
from torch_tpu._internal.compile import tpu_torch_compile
from torch_tpu._internal.distributed import handshake
from torch_tpu._internal.distributed import tpu_distributed
from tests import seed_test_utils


class SingleTpuPGTest(seed_test_utils.MultiProcessRepeatableTest):

  def tearDown(self):
    super().tearDown()
    if torch.distributed.is_initialized():
      torch.distributed.destroy_process_group()

  def test_init_pg(self):
    """Test registration and initialization call from PyTorch."""

    device = torch.device("tpu")
    logging.info("TPU device: %s", device)
    logging.info("global_device_id: %s", tpu_distributed.global_device_id())
    logging.info(
        "device_debug_string: %s", tpu_distributed.device_debug_string()
    )

    # `tpu_dist` is auto-registered by torch_tpu's loader when the TPU device
    # is initialized; no manual register_backend() call is needed here.
    self.assertTrue(torch.distributed.is_backend_available("tpu_dist"))

    # Standard initialization of a PyTorch ProcessGroup.
    torch.distributed.init_process_group(
        backend="tpu_dist",
        init_method=f"tcp://localhost:{portpicker.pick_unused_port()}",
        rank=0,
        world_size=1,
    )
    self.assertTrue(torch.distributed.is_initialized())

  def test_init_pg_default_backend_on_tpu(self):
    """Test default backend resolution on TPU without specifying backend."""
    torch.distributed.init_process_group(
        init_method=f"tcp://localhost:{portpicker.pick_unused_port()}",
        rank=0,
        world_size=1,
    )
    self.assertTrue(torch.distributed.is_initialized())
    self.assertEqual(torch.distributed.get_backend_config(), "tpu:tpu_dist")

  @parameterized.parameters(
      tpu_torch_compile.HandshakeStage.OFF,
      tpu_torch_compile.HandshakeStage.COMPILE_STAGE,
      tpu_torch_compile.HandshakeStage.DISPATCH_STAGE,
  )
  def test_init_pg_initializes_handshake(
      self, stage: tpu_torch_compile.HandshakeStage
  ) -> None:
    self.addCleanup(handshake.Handshake._reset_instances)
    # Each process reads the stage and port environment variables only once, so
    # they cannot select new values for each case.
    with (
        mock.patch.object(
            tpu_torch_compile,
            "get_handshake_stage_env_var_once",
            autospec=True,
            return_value=stage,
        ),
        mock.patch.object(
            handshake,
            "_get_validated_port",
            autospec=True,
            return_value=portpicker.pick_unused_port(),
        ),
    ):
      torch.distributed.init_process_group(
          backend="tpu_dist",
          init_method=f"tcp://localhost:{portpicker.pick_unused_port()}",
          rank=0,
          world_size=1,
      )
    self.assertEqual(
        handshake._HandshakeServer._instance is not None,
        stage != tpu_torch_compile.HandshakeStage.OFF,
    )

  def test_manual_pg(self):
    """Test manual/explicit ProcessGroup creation."""

    device = torch.device("tpu")
    logging.info("TPU device: %s", device)

    store = torch.distributed.TCPStore(
        host_name="localhost",
        port=portpicker.pick_unused_port(),
        world_size=1,
        is_master=True,
    )
    pg = tpu_distributed.create_process_group(
        store, 0, 1, datetime.timedelta(seconds=5)
    )
    logging.info("ProcessGroup: %s", pg)
    self.assertEqual(pg._get_backend_name(), "tpu_dist")

  def test_local_device_coords(self):
    """Test local_device_coords binding returns coordinate list."""
    device = torch.device("tpu")
    logging.info("TPU device: %s", device)
    coords = tpu_distributed.local_device_coords()
    logging.info("local_device_coords: %s", coords)
    self.assertIsInstance(coords, list)


if __name__ == "__main__":
  absltest.main()
