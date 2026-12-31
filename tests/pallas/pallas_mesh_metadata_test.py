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

"""Physical topology in compile-only meshes must follow device assignment."""

from types import SimpleNamespace
from unittest import mock

from absl.testing import absltest
import torch
import torch.distributed as dist
from torch_tpu._internal.device import _device_ops_backend
from torch_tpu._internal.pallas import pallas


class PallasMeshMetadataTest(absltest.TestCase):  # ABSLTEST_OK=mock-only test without RNG or TPU init

  def setUp(self):
    super().setUp()
    self.assertFalse(_device_ops_backend._is_initialized())

  def tearDown(self):
    self.assertFalse(_device_ops_backend._is_initialized())
    super().tearDown()

  def test_subgroup_assignment_preserves_physical_topology(self):
    attrs = [
        SimpleNamespace(id=7, coords=(1, 0, 2), core_on_chip=0),
        SimpleNamespace(id=42, coords=(1, 0, 2), core_on_chip=1),
        SimpleNamespace(id=15, coords=(0, 1, 3), core_on_chip=0),
        SimpleNamespace(id=3, coords=(0, 1, 3), core_on_chip=1),
    ]
    group = object()
    with (
        mock.patch.object(dist, "is_initialized", return_value=True),
        mock.patch.object(
            dist,
            "get_world_size",
            side_effect=lambda pg=None: 2 if pg is group else 4,
        ),
        mock.patch.object(
            _device_ops_backend,
            "_get_local_device_attributes",
            return_value={"device_kind": "TPU v7x"},
        ),
        mock.patch.object(
            pallas.device_mesh, "get_device_assignment", return_value=[42, 15]
        ),
        mock.patch.object(
            pallas.tpu_distributed,
            "global_device_attributes",
            return_value=attrs,
        ),
    ):
      mesh = torch.tpu.pallas.get_pallas_mesh(
          "tp", mesh_shape=(2,), process_group=group
      )
    self.assertEqual([d.id for d in mesh.devices.flat], [42, 15])
    self.assertEqual(
        [d.coords for d in mesh.devices.flat], [(1, 0, 2), (0, 1, 3)]
    )
    self.assertEqual([d.core_on_chip for d in mesh.devices.flat], [1, 0])

  def test_permuted_assignment_preserves_physical_topology(self):
    attrs = [
        SimpleNamespace(id=7, coords=(1, 0, 2), core_on_chip=0),
        SimpleNamespace(id=42, coords=(1, 0, 2), core_on_chip=1),
        SimpleNamespace(id=15, coords=(0, 1, 3), core_on_chip=0),
        SimpleNamespace(id=3, coords=(0, 1, 3), core_on_chip=1),
    ]
    order = [15, 3, 7, 42]
    with (
        mock.patch.object(dist, "is_initialized", return_value=True),
        mock.patch.object(dist, "get_world_size", return_value=4),
        mock.patch.object(
            _device_ops_backend,
            "_get_local_device_attributes",
            return_value={"device_kind": "TPU v7x"},
        ),
        mock.patch.object(
            pallas.device_mesh, "get_device_assignment", return_value=order
        ),
        mock.patch.object(
            pallas.tpu_distributed,
            "global_device_attributes",
            return_value=attrs,
        ),
    ):
      mesh = torch.tpu.pallas.get_pallas_mesh(("dp", "tp"), mesh_shape=(2, 2))
    self.assertEqual(mesh.devices.shape, (2, 2))
    self.assertEqual([d.id for d in mesh.devices.flat], order)
    self.assertEqual(
        [d.coords for d in mesh.devices.flat],
        [(0, 1, 3), (0, 1, 3), (1, 0, 2), (1, 0, 2)],
    )
    self.assertEqual([d.core_on_chip for d in mesh.devices.flat], [0, 1, 0, 1])
    self.assertEqual(
        [d.process_index for d in mesh.devices.flat], [0, 1, 2, 3]
    )

  def test_unknown_physical_attributes_remain_unavailable(self):
    attrs = [SimpleNamespace(id=0, coords=None, core_on_chip=None)]
    with (
        mock.patch.object(dist, "is_initialized", return_value=True),
        mock.patch.object(dist, "get_world_size", return_value=2),
        mock.patch.object(
            _device_ops_backend,
            "_get_local_device_attributes",
            return_value={"device_kind": "TPU"},
        ),
        mock.patch.object(
            pallas.device_mesh, "get_device_assignment", return_value=[]
        ),
        mock.patch.object(
            pallas.tpu_distributed,
            "global_device_attributes",
            return_value=attrs,
        ),
    ):
      mesh = torch.tpu.pallas.get_pallas_mesh("expert")
    self.assertEqual([d.id for d in mesh.devices.flat], [0, 1])
    for device in mesh.devices.flat:
      self.assertFalse(hasattr(device, "coords"))
      self.assertFalse(hasattr(device, "core_on_chip"))


if __name__ == "__main__":
  absltest.main()
