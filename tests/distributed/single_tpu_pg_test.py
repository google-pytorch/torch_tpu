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

from absl import logging
from absl.testing import absltest
from absl.testing import parameterized
import portpicker
import torch
import torch_tpu  # noqa: F401  # pylint: disable=unused-import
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

  @absltest.skipIf(
      not hasattr(torch.accelerator, "Graph"),
      "torch.accelerator.Graph requires PyTorch >= 2.12.",
  )
  @parameterized.named_parameters(
      dict(
          testcase_name="defer_never",
          eager_mode=torch.tpu.EagerMode.DEFER_NEVER,
      ),
      dict(
          testcase_name="defer_never_and_launch_blocking",
          eager_mode=torch.tpu.EagerMode.DEFER_NEVER_AND_LAUNCH_BLOCKING,
      ),
  )
  def test_async_collective_graph_capture_under_defer_never(self, eager_mode):
    """Tests async collective capture/replay under DEFER_NEVER eager modes."""
    torch.distributed.init_process_group(
        backend="tpu_dist",
        init_method=f"tcp://localhost:{portpicker.pick_unused_port()}",
        rank=0,
        world_size=1,
    )
    x = torch.ones(4, dtype=torch.float32, device="tpu")
    stream = torch.tpu.Stream()
    g = torch.accelerator.Graph()
    with torch.tpu.set_eager_mode(eager_mode):
      with torch.tpu.stream(stream):
        with g:
          x.add_(1.0)
          work = torch.distributed.all_reduce(
              x, op=torch.distributed.ReduceOp.SUM, async_op=True
          )
          work.wait()
        self.assertEqual(x.cpu().tolist(), [1.0, 1.0, 1.0, 1.0])
        g.replay()
        self.assertEqual(x.cpu().tolist(), [2.0, 2.0, 2.0, 2.0])
        g.replay()
        self.assertEqual(x.cpu().tolist(), [3.0, 3.0, 3.0, 3.0])


if __name__ == "__main__":
  absltest.main()
