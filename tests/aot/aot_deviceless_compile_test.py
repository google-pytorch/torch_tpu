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

"""Public-API-only CPU deviceless AOT compilation tests (no TPU hardware)."""

import inspect
import json
import pathlib
import tempfile
import threading
from typing import Any
import zipfile

from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch import distributed as dist
from torch import nn
import torch_tpu  # noqa: F401


class _CpuExportModel(nn.Module):
  """Model exercising parameters, buffers, factory ops, and RNG on CPU."""

  def __init__(self, features: int = 8):
    super().__init__()
    self.fc1 = nn.Linear(features, features)
    self.fc2 = nn.Linear(features, features)
    self.register_buffer("step_offset", torch.zeros(features))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    self.step_offset.add_(1.0)
    ones = torch.ones(x.shape, dtype=x.dtype, device=x.device)
    noise = torch.randn_like(x) * 0.01
    return self.fc2(torch.nn.functional.gelu(self.fc1(x + ones))) + (
        self.step_offset + noise
    )


class _MetaExportModel(nn.Module):
  """Model exported with `meta` tensors for zero-RAM offline compilation."""

  def __init__(self, features: int = 16):
    super().__init__()
    self.fc = nn.Linear(features, features)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return torch.relu(self.fc(x))


class _SpmdAllReduceModel(nn.Module):
  """SPMD model compiled on CPU with fake process groups."""

  def __init__(self, group: dist.ProcessGroup | None = None):
    super().__init__()
    self._group = group
    self.fc = nn.Linear(8, 8, bias=False)

  @torch.tpu.distributed.spmd_safe
  def forward(self, x: torch.Tensor) -> torch.Tensor:
    out = self.fc(x)
    dist.all_reduce(out, group=self._group)
    return out


class _SpmdAllGatherModel(nn.Module):
  """Order-sensitive SPMD model using all_gather_into_tensor."""

  @torch.tpu.distributed.spmd_safe
  def forward(self, x: torch.Tensor) -> torch.Tensor:
    out = torch.empty(
        (x.shape[0] * 8, x.shape[1]), dtype=x.dtype, device=x.device
    )
    dist.all_gather_into_tensor(out, x)
    return out


class _SpmdBroadcastModel(nn.Module):
  """SPMD model exercising float32 and bool dist.broadcast."""

  def __init__(self, src: int, group: dist.ProcessGroup | None = None):
    super().__init__()
    self._src = src
    self._group = group

  @torch.tpu.distributed.spmd_safe
  def forward(
      self, x: torch.Tensor, flag: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    out = x.clone()
    out_flag = flag.clone()
    dist.broadcast(out, src=self._src, group=self._group)
    dist.broadcast(out_flag, src=self._src, group=self._group)
    return out, out_flag


def _read_manifest_from_pt2(
    test_case: absltest.TestCase,  # ABSLTEST_OK=Deterministic deviceless test.
    pt2_path: pathlib.Path,
) -> tuple[dict[str, Any], list[str]]:
  with zipfile.ZipFile(pt2_path, "r") as zf:
    names = zf.namelist()
    manifest_members = [n for n in names if n.endswith("tpu_manifest.json")]
    test_case.assertLen(manifest_members, 1, msg=str(names))
    return json.loads(zf.read(manifest_members[0])), names


class AotDevicelessCompileTest(
    parameterized.TestCase  # ABSLTEST_OK=Deterministic deviceless test.
):
  """Verifies offline deviceless compilation without initializing TPU hardware."""

  def test_single_chip_cpu_export_with_factory_buffer_and_rng(self) -> None:
    self.assertFalse(torch.tpu.is_initialized())
    torch.default_generator.manual_seed(0)
    model = _CpuExportModel().eval()
    x = torch.randn(4, 8)
    exported = torch.export.export(model, (x,))

    with tempfile.TemporaryDirectory() as tmpdir:
      pt2_path = pathlib.Path(tmpdir) / "cpu_deviceless.pt2"
      torch.tpu.compiler.aot_compile_and_package(
          exported,
          package_path=pt2_path,
          options={"target_topology": "TPU v5 lite:1x1"},
      )
      self.assertFalse(torch.tpu.is_initialized())

      manifest, names = _read_manifest_from_pt2(self, pt2_path)
      self.assertTrue(any(n.endswith("model.pjrt") for n in names))
      self.assertTrue(any(n.endswith("model_weights.blob") for n in names))
      self.assertEqual(
          manifest["compatibility"]["target_device_kind"], "TPU v5 lite"
      )
      self.assertEqual(manifest["compatibility"]["num_devices"], 1)
      self.assertTrue(manifest["updates_default_generator_state"])
      self.assertLen(manifest["buffer_mutations"], 1)

  def test_zero_ram_meta_export_external_weights(self) -> None:
    self.assertFalse(torch.tpu.is_initialized())
    with torch.device("meta"):
      model = _MetaExportModel().eval()
      x = torch.empty(4, 16)
      exported = torch.export.export(model, (x,))

    with tempfile.TemporaryDirectory() as tmpdir:
      pt2_path = pathlib.Path(tmpdir) / "meta_deviceless.pt2"
      torch.tpu.compiler.aot_compile_and_package(
          exported,
          package_path=pt2_path,
          options={
              "target_topology": "TPU v5 lite:1x1",
              "weights_mode": "external",
          },
      )
      self.assertFalse(torch.tpu.is_initialized())

      manifest, names = _read_manifest_from_pt2(self, pt2_path)
      self.assertFalse(any(n.endswith(".blob") for n in names))
      self.assertEqual(manifest["weights_blob_file"], "")
      self.assertGreater(manifest["weights_blob_size"], 0)
      self.assertGreaterEqual(len(manifest["constants"]), 2)
      for const in manifest["constants"]:
        self.assertGreater(const["blob_nbytes"], 0)
        self.assertEqual(const["blob_offset"] % 64, 0)

  @parameterized.named_parameters(
      ("2x4", "TPU v5 lite:2x4"),
      ("2x2x2", "TPU v5 lite:2x2x2"),
  )
  def test_eight_chip_full_spmd_deviceless_compile(
      self, target_topology: str
  ) -> None:
    self.assertFalse(torch.tpu.is_initialized())
    dist.init_process_group(
        backend="fake",
        store=dist.HashStore(),
        rank=0,
        world_size=8,
    )
    try:
      with torch.device("meta"):
        full_model = _SpmdAllReduceModel().eval()
        x = torch.empty(2, 8)
        full_ep = torch.export.export(full_model, (x,))

      with tempfile.TemporaryDirectory() as tmpdir:
        full_pt2 = pathlib.Path(tmpdir) / "spmd_full.pt2"
        torch.tpu.compiler.aot_compile_and_package(
            full_ep,
            package_path=full_pt2,
            options={
                "target_topology": target_topology,
                "weights_mode": "external",
            },
        )
        full_manifest, _ = _read_manifest_from_pt2(self, full_pt2)
        self.assertTrue(full_manifest["spmd"]["deviceless"])
        self.assertEqual(full_manifest["spmd"]["world_size"], 8)
        self.assertEqual(full_manifest["spmd"]["num_partitions"], 8)
        self.assertFalse(full_manifest["spmd"]["is_subslice"])
        self.assertTrue(
            full_manifest["spmd"]["device_assignment_permutation_invariant"]
        )
        self.assertEqual(
            full_manifest["spmd"]["device_assignment"],
            [0, 1, 2, 3, 4, 5, 6, 7],
        )
        self.assertEqual(
            full_manifest["spmd"]["partition_world_ranks"],
            [0, 1, 2, 3, 4, 5, 6, 7],
        )
    finally:
      dist.destroy_process_group()
    self.assertFalse(torch.tpu.is_initialized())

  def test_eight_chip_subslice_and_order_sensitive_collectives(self) -> None:
    self.assertFalse(torch.tpu.is_initialized())
    target_topology = "TPU v5 lite:2x4"
    dist.init_process_group(
        backend="fake",
        store=dist.HashStore(),
        rank=0,
        world_size=8,
    )
    try:
      with tempfile.TemporaryDirectory() as tmpdir:
        x = torch.empty(2, 8, device="meta")
        sub_group = dist.new_group(ranks=[0, 1, 2, 3])
        with torch.device("meta"):
          sub_model = _SpmdAllReduceModel(group=sub_group).eval()
          sub_ep = torch.export.export(sub_model, (x,))

        sub_pt2 = pathlib.Path(tmpdir) / "spmd_subslice.pt2"
        torch.tpu.compiler.aot_compile_and_package(
            sub_ep,
            package_path=sub_pt2,
            options={
                "target_topology": target_topology,
                "weights_mode": "external",
            },
        )
        sub_manifest, _ = _read_manifest_from_pt2(self, sub_pt2)
        self.assertEqual(sub_manifest["spmd"]["world_size"], 8)
        self.assertEqual(sub_manifest["spmd"]["num_partitions"], 4)
        self.assertTrue(sub_manifest["spmd"]["is_subslice"])
        self.assertTrue(
            sub_manifest["spmd"]["device_assignment_permutation_invariant"]
        )
        self.assertEqual(sub_manifest["spmd"]["subslice_bounds"], [2, 2, 1])
        self.assertNotIn("partition_world_ranks", sub_manifest["spmd"])
        self.assertNotIn(
            "component_partition_world_ranks", sub_manifest["spmd"]
        )
        self.assertEqual(
            sub_manifest["spmd"]["process_groups"][0][
                "partition_replica_groups"
            ],
            [[0, 1, 2, 3]],
        )

        # Multi-group deviceless subslice populates `partition_replica_groups`
        # for every process group from the pre-subslice component device
        # assignment while still omitting `partition_world_ranks` and
        # `component_partition_world_ranks`.
        pair_group = dist.new_group(ranks=[0, 1])

        class _MultiGroupSubsliceModel(nn.Module):

          @torch.tpu.distributed.spmd_safe
          def forward(self, t: torch.Tensor) -> torch.Tensor:
            t = torch.ops._c10d_functional.all_reduce(
                t, "sum", pair_group.group_name
            )
            t = torch.ops._c10d_functional.wait_tensor(t)
            t = torch.ops._c10d_functional.broadcast(t, 0, sub_group.group_name)
            return torch.ops._c10d_functional.wait_tensor(t)

        with torch.device("meta"):
          multi_sub_model = _MultiGroupSubsliceModel().eval()
          multi_sub_ep = torch.export.export(multi_sub_model, (x,))
        multi_sub_pt2 = pathlib.Path(tmpdir) / "spmd_multi_subslice.pt2"
        torch.tpu.compiler.aot_compile_and_package(
            multi_sub_ep,
            package_path=multi_sub_pt2,
            options={
                "target_topology": target_topology,
                "weights_mode": "external",
            },
        )
        multi_sub_manifest, _ = _read_manifest_from_pt2(self, multi_sub_pt2)
        self.assertTrue(multi_sub_manifest["spmd"]["is_subslice"])
        self.assertEqual(multi_sub_manifest["spmd"]["num_partitions"], 4)
        self.assertNotIn("partition_world_ranks", multi_sub_manifest["spmd"])
        self.assertNotIn(
            "component_partition_world_ranks", multi_sub_manifest["spmd"]
        )
        pg_by_size = {
            pg["group_size"]: pg
            for pg in multi_sub_manifest["spmd"]["process_groups"]
        }
        self.assertEqual(
            pg_by_size[2]["partition_replica_groups"], [[0, 1], [2, 3]]
        )
        self.assertEqual(
            pg_by_size[4]["partition_replica_groups"], [[0, 1, 2, 3]]
        )

        with torch.device("meta"):
          ag_model = _SpmdAllGatherModel().eval()
          ag_ep = torch.export.export(ag_model, (x,))

        ag_pt2 = pathlib.Path(tmpdir) / "spmd_all_gather.pt2"
        torch.tpu.compiler.aot_compile_and_package(
            ag_ep,
            package_path=ag_pt2,
            options={
                "target_topology": target_topology,
                "weights_mode": "external",
            },
        )
        ag_manifest, _ = _read_manifest_from_pt2(self, ag_pt2)
        self.assertFalse(
            ag_manifest["spmd"]["device_assignment_permutation_invariant"]
        )
    finally:
      dist.destroy_process_group()
    self.assertFalse(torch.tpu.is_initialized())

  @parameterized.named_parameters(("src_0", 0), ("src_3", 3))
  def test_eight_chip_broadcast_order_sensitive(self, src: int) -> None:
    self.assertFalse(torch.tpu.is_initialized())
    target_topology = "TPU v5 lite:2x4"
    dist.init_process_group(
        backend="fake",
        store=dist.HashStore(),
        rank=0,
        world_size=8,
    )
    try:
      with tempfile.TemporaryDirectory() as tmpdir:
        x = torch.empty(2, 8, device="meta")
        # Deviceless broadcast (src=0 and src=3, float32 + bool) compiles
        # without TPU hardware and marks permutation_invariant=False.
        with torch.device("meta"):
          bcast_model = _SpmdBroadcastModel(src=src).eval()
          bcast_flag = torch.empty((2, 8), dtype=torch.bool)
          bcast_ep = torch.export.export(bcast_model, (x, bcast_flag))
        bcast_pt2 = pathlib.Path(tmpdir) / f"spmd_bcast_src{src}.pt2"
        torch.tpu.compiler.aot_compile_and_package(
            bcast_ep,
            package_path=bcast_pt2,
            options={"target_topology": target_topology},
        )
        bcast_manifest, _ = _read_manifest_from_pt2(self, bcast_pt2)
        self.assertFalse(
            bcast_manifest["spmd"]["device_assignment_permutation_invariant"]
        )
    finally:
      dist.destroy_process_group()
    self.assertFalse(torch.tpu.is_initialized())

  def test_nonzero_offset_subgroup_tiling(self) -> None:
    self.assertFalse(torch.tpu.is_initialized())
    target_topology = "TPU v5 lite:2x4"
    # Non-zero-offset 2-chip group [2, 3] tiles by translation across 8 chips
    # into [[2, 3], [0, 1], [4, 5], [6, 7]].
    dist.init_process_group(
        backend="fake",
        store=dist.HashStore(),
        rank=2,
        world_size=8,
    )
    try:
      tile_group = dist.new_group(ranks=[2, 3])
      with torch.device("meta"):
        tile_model = _SpmdAllReduceModel(group=tile_group).eval()
        tile_ep = torch.export.export(tile_model, (torch.empty(2, 8),))
      with tempfile.TemporaryDirectory() as tmpdir:
        tile_pt2 = pathlib.Path(tmpdir) / "spmd_tile_23.pt2"
        torch.tpu.compiler.aot_compile_and_package(
            tile_ep,
            package_path=tile_pt2,
            options={
                "target_topology": target_topology,
                "weights_mode": "external",
            },
        )
        tile_manifest, _ = _read_manifest_from_pt2(self, tile_pt2)
        tile_subgroups = tile_manifest["spmd"]["process_groups"][0]["subgroups"]
        self.assertEqual(tile_subgroups[0], [2, 3])
        self.assertCountEqual(tile_subgroups, [[0, 1], [2, 3], [4, 5], [6, 7]])
    finally:
      dist.destroy_process_group()
    self.assertFalse(torch.tpu.is_initialized())

  def test_nonzero_offset_half_slice_complement(self) -> None:
    self.assertFalse(torch.tpu.is_initialized())
    target_topology = "TPU v5 lite:2x4"
    # Non-zero-offset half-slice [2, 3, 4, 5] forms an unambiguous 2-group
    # complement [[2, 3, 4, 5], [0, 1, 6, 7]].
    dist.init_process_group(
        backend="fake",
        store=dist.HashStore(),
        rank=2,
        world_size=8,
    )
    try:
      mid_group = dist.new_group(ranks=[2, 3, 4, 5])
      with torch.device("meta"):
        mid_model = _SpmdAllReduceModel(group=mid_group).eval()
        mid_ep = torch.export.export(mid_model, (torch.empty(2, 8),))
      with tempfile.TemporaryDirectory() as tmpdir:
        mid_pt2 = pathlib.Path(tmpdir) / "spmd_mid_subslice.pt2"
        torch.tpu.compiler.aot_compile_and_package(
            mid_ep,
            package_path=mid_pt2,
            options={
                "target_topology": target_topology,
                "weights_mode": "external",
            },
        )
        mid_manifest, _ = _read_manifest_from_pt2(self, mid_pt2)
        mid_pg_spec = mid_manifest["spmd"]["process_groups"][0]
        self.assertEqual(mid_pg_spec["subgroups"], [[2, 3, 4, 5], [0, 1, 6, 7]])
    finally:
      dist.destroy_process_group()
    self.assertFalse(torch.tpu.is_initialized())

  def test_unsorted_subgroup_tiling(self) -> None:
    if "sort_ranks" not in inspect.signature(dist.new_group).parameters:
      self.skipTest(
          "torch.distributed.new_group(sort_ranks=...) requires PyTorch >= 2.12"
      )
    self.assertFalse(torch.tpu.is_initialized())
    target_topology = "TPU v5 lite:2x4"
    # Unsorted process groups (`sort_ranks=False`) anchor offsets to
    # `min(members)` so sibling subgroups tile cleanly while preserving
    # intra-group rank order.
    dist.init_process_group(
        backend="fake",
        store=dist.HashStore(),
        rank=0,
        world_size=8,
    )
    try:
      rev2_group = dist.new_group(ranks=[1, 0], sort_ranks=False)
      rev4_group = dist.new_group(ranks=[3, 2, 1, 0], sort_ranks=False)
      with torch.device("meta"):
        rev2_ep = torch.export.export(
            _SpmdAllReduceModel(group=rev2_group).eval(), (torch.empty(2, 8),)
        )
        rev4_ep = torch.export.export(
            _SpmdAllReduceModel(group=rev4_group).eval(), (torch.empty(2, 8),)
        )
      with tempfile.TemporaryDirectory() as tmpdir:
        rev2_pt2 = pathlib.Path(tmpdir) / "spmd_rev2.pt2"
        torch.tpu.compiler.aot_compile_and_package(
            rev2_ep,
            package_path=rev2_pt2,
            options={
                "target_topology": target_topology,
                "weights_mode": "external",
            },
        )
        rev2_manifest, _ = _read_manifest_from_pt2(self, rev2_pt2)
        self.assertEqual(
            rev2_manifest["spmd"]["process_groups"][0]["subgroups"],
            [[1, 0], [3, 2], [5, 4], [7, 6]],
        )

        rev4_pt2 = pathlib.Path(tmpdir) / "spmd_rev4.pt2"
        torch.tpu.compiler.aot_compile_and_package(
            rev4_ep,
            package_path=rev4_pt2,
            options={
                "target_topology": target_topology,
                "weights_mode": "external",
            },
        )
        rev4_manifest, _ = _read_manifest_from_pt2(self, rev4_pt2)
        self.assertEqual(
            rev4_manifest["spmd"]["process_groups"][0]["subgroups"],
            [[3, 2, 1, 0], [7, 6, 5, 4]],
        )
    finally:
      dist.destroy_process_group()
    self.assertFalse(torch.tpu.is_initialized())

  def test_single_chip_model_on_multichip_topology_compiles_single_partition(
      self,
  ) -> None:
    self.assertFalse(torch.tpu.is_initialized())
    with torch.device("meta"):
      model = _MetaExportModel().eval()
      ep = torch.export.export(model, (torch.empty(4, 16),))

    with tempfile.TemporaryDirectory() as tmpdir:
      pt2_path = pathlib.Path(tmpdir) / "single_on_2x4.pt2"
      torch.tpu.compiler.aot_compile_and_package(
          ep,
          package_path=pt2_path,
          options={
              "target_topology": "TPU v5 lite:2x4",
              "weights_mode": "external",
          },
      )
      self.assertFalse(torch.tpu.is_initialized())
      manifest, _ = _read_manifest_from_pt2(self, pt2_path)
      self.assertEqual(manifest["spmd"]["world_size"], 8)
      self.assertEqual(manifest["spmd"]["num_partitions"], 1)
      self.assertEqual(manifest["spmd"]["device_assignment"], [])
      self.assertFalse(manifest["spmd"]["is_subslice"])

  def test_while_loop_deviceless_compile(self) -> None:
    self.assertFalse(torch.tpu.is_initialized())

    class _WhileLoopModel(nn.Module):

      def forward(self, step: torch.Tensor, acc: torch.Tensor) -> torch.Tensor:
        def cond_fn(
            i: torch.Tensor, unused_state: torch.Tensor
        ) -> torch.Tensor:
          return i < 4

        def body_fn(
            i: torch.Tensor, state: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
          return i + 1, state + 1.0

        _, final_acc = torch.ops.higher_order.while_loop(
            cond_fn, body_fn, (step, acc), ()
        )
        return final_acc

    model = _WhileLoopModel().eval()
    ep = torch.export.export(
        model,
        (
            torch.tensor(0, dtype=torch.int64),
            torch.ones(2, 4, dtype=torch.float32),
        ),
    )
    with tempfile.TemporaryDirectory() as tmpdir:
      pt2_path = pathlib.Path(tmpdir) / "while_loop_deviceless.pt2"
      torch.tpu.compiler.aot_compile_and_package(
          ep,
          package_path=pt2_path,
          options={"target_topology": "TPU v5 lite:1x1"},
      )
      self.assertFalse(torch.tpu.is_initialized())
      manifest, names = _read_manifest_from_pt2(self, pt2_path)
      self.assertTrue(any(n.endswith("model.pjrt") for n in names))
      self.assertEqual(
          manifest["compatibility"]["target_device_kind"], "TPU v5 lite"
      )
      self.assertFalse(torch.tpu.is_initialized())

  def test_scan_deviceless_compile_with_post_rng(self) -> None:
    self.assertFalse(torch.tpu.is_initialized())

    class _ScanWithRngModel(nn.Module):

      def forward(self, init: torch.Tensor, xs: torch.Tensor) -> torch.Tensor:
        def combine_fn(
            carry: torch.Tensor, elem: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
          next_carry = carry + elem
          return next_carry, next_carry * 2.0

        final_carry, _ = torch.ops.higher_order.scan(
            combine_fn, [init], [xs], []
        )
        noise = torch.randn_like(final_carry[0]) * 0.01
        return final_carry[0] + noise

    model = _ScanWithRngModel().eval()
    ep = torch.export.export(
        model,
        (
            torch.zeros(4, dtype=torch.float32),
            torch.ones(3, 4, dtype=torch.float32),
        ),
    )
    with tempfile.TemporaryDirectory() as tmpdir:
      pt2_path = pathlib.Path(tmpdir) / "scan_deviceless.pt2"
      torch.tpu.compiler.aot_compile_and_package(
          ep,
          package_path=pt2_path,
          options={"target_topology": "TPU v5 lite:1x1"},
      )
      self.assertFalse(torch.tpu.is_initialized())
      manifest, names = _read_manifest_from_pt2(self, pt2_path)
      self.assertTrue(any(n.endswith("model.pjrt") for n in names))
      self.assertTrue(manifest["updates_default_generator_state"])
      self.assertEqual(
          manifest["compatibility"]["target_device_kind"], "TPU v5 lite"
      )
      self.assertFalse(torch.tpu.is_initialized())

  def test_deviceless_spmd_preserves_public_c10d_group_and_graph(self) -> None:
    self.assertFalse(torch.tpu.is_initialized())
    target_topology = "TPU v5 lite:2x4"
    dist.init_process_group(
        backend="fake",
        store=dist.HashStore(),
        rank=0,
        world_size=8,
    )
    try:
      sub_group = dist.new_group(ranks=[0, 1, 2, 3])
      orig_name = sub_group.group_name
      orig_ranks = list(dist.get_process_group_ranks(sub_group))
      with torch.device("meta"):
        model = _SpmdAllReduceModel(group=sub_group).eval()
        ep = torch.export.export(model, (torch.empty(2, 8),))
      orig_graph_str = str(ep.graph)
      self.assertIn(orig_name, orig_graph_str)

      stop_event = threading.Event()
      reader_errors: list[str] = []
      reads_completed = 0

      def _reader() -> None:
        nonlocal reads_completed
        # pylint: disable=protected-access
        group_key = dist.distributed_c10d.GroupName(orig_name)
        while not stop_event.is_set():
          try:
            resolved = dist.distributed_c10d._resolve_process_group(group_key)
            if resolved is not sub_group:
              reader_errors.append(
                  f"expected original ProcessGroup identity, got {resolved!r}"
              )
              return
            ranks = list(dist.get_process_group_ranks(resolved))
            if ranks != orig_ranks:
              reader_errors.append(f"expected ranks {orig_ranks}, got {ranks}")
              return
            reads_completed += 1
          # Record any background reader exception for main-thread assertion.
          except Exception as exc:  # pylint: disable=broad-exception-caught
            reader_errors.append(repr(exc))
            return
        # pylint: enable=protected-access

      reader = threading.Thread(target=_reader, daemon=True)
      reader.start()
      try:
        with tempfile.TemporaryDirectory() as tmpdir:
          pt2_first = pathlib.Path(tmpdir) / "spmd_first.pt2"
          torch.tpu.compiler.aot_compile_and_package(
              ep,
              package_path=pt2_first,
              options={
                  "target_topology": target_topology,
                  "weights_mode": "external",
              },
          )
          # Trigger an error path between two valid deviceless compiles to
          # ensure public c10d registrations remain unaffected on unwind.
          with self.assertRaises(  # ASSERT_RAISES_OK=Verifies error-path group preservation.
              ValueError
          ):
            torch.tpu.compiler.aot_compile_and_package(
                ep,
                package_path=pathlib.Path(tmpdir) / "spmd_bad.pt2",
                options={
                    "target_topology": "TPU v5 lite:1x1",
                    "weights_mode": "external",
                },
            )
          pt2_second = pathlib.Path(tmpdir) / "spmd_second.pt2"
          torch.tpu.compiler.aot_compile_and_package(
              ep,
              package_path=pt2_second,
              options={
                  "target_topology": target_topology,
                  "weights_mode": "external",
              },
          )
          for pt2_path in (pt2_first, pt2_second):
            manifest, _ = _read_manifest_from_pt2(self, pt2_path)
            pg_names = [
                pg["group_name"] for pg in manifest["spmd"]["process_groups"]
            ]
            self.assertEqual(pg_names, [orig_name])
      finally:
        stop_event.set()
        reader.join(timeout=10.0)

      self.assertEmpty(reader_errors)
      self.assertGreater(reads_completed, 0)
      self.assertEqual(str(ep.graph), orig_graph_str)
    finally:
      dist.destroy_process_group()
    self.assertFalse(torch.tpu.is_initialized())

  def test_deviceless_shape_buckets_zero_dim_on_scaled_derived_dim(
      self,
  ) -> None:
    self.assertFalse(torch.tpu.is_initialized())

    class _AddOneModel(nn.Module):

      def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 1.0

    batch = torch.export.Dim("batch", min=0, max=4)
    with torch.device("meta"):
      ep = torch.export.export(
          _AddOneModel().eval(),
          (torch.empty(4, 4),),
          dynamic_shapes={"x": {0: 2 * batch}},
      )
    with tempfile.TemporaryDirectory() as tmpdir:
      pt2_path = pathlib.Path(tmpdir) / "zero_scaled_bucket.pt2"
      torch.tpu.compiler.aot_compile_and_package(
          ep,
          package_path=pt2_path,
          options={
              "target_topology": "TPU v5 lite:1x1",
              "weights_mode": "external",
              "shape_buckets": [(0, 4), (4, 4)],
          },
      )
      manifest, _ = _read_manifest_from_pt2(self, pt2_path)
      self.assertEqual(
          [b["user_inputs"][0]["shape"] for b in manifest["buckets"]],
          [[0, 4], [4, 4]],
      )
    self.assertFalse(torch.tpu.is_initialized())

  def test_deviceless_shape_buckets_shifted_zero_symbol_dim(self) -> None:
    self.assertFalse(torch.tpu.is_initialized())

    class _AddOneModel(nn.Module):

      def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 1.0

    batch = torch.export.Dim("batch", min=0, max=4)
    with torch.device("meta"):
      shifted_ep = torch.export.export(
          _AddOneModel().eval(),
          (torch.empty(3, 4),),
          dynamic_shapes={"x": {0: batch + 1}},
      )
      scaled_shifted_ep = torch.export.export(
          _AddOneModel().eval(),
          (torch.empty(6, 4),),
          dynamic_shapes={"x": {0: 2 * batch + 2}},
      )
    with tempfile.TemporaryDirectory() as tmpdir:
      shifted_pt2 = pathlib.Path(tmpdir) / "shifted_zero_sym.pt2"
      torch.tpu.compiler.aot_compile_and_package(
          shifted_ep,
          package_path=shifted_pt2,
          options={
              "target_topology": "TPU v5 lite:1x1",
              "weights_mode": "external",
              "shape_buckets": [(1, 4), (4, 4)],
          },
      )
      shifted_manifest, _ = _read_manifest_from_pt2(self, shifted_pt2)
      self.assertEqual(
          [b["user_inputs"][0]["shape"] for b in shifted_manifest["buckets"]],
          [[1, 4], [4, 4]],
      )

      scaled_pt2 = pathlib.Path(tmpdir) / "scaled_shifted_zero_sym.pt2"
      torch.tpu.compiler.aot_compile_and_package(
          scaled_shifted_ep,
          package_path=scaled_pt2,
          options={
              "target_topology": "TPU v5 lite:1x1",
              "weights_mode": "external",
              "shape_buckets": [(2, 4), (6, 4)],
          },
      )
      scaled_manifest, _ = _read_manifest_from_pt2(self, scaled_pt2)
      self.assertEqual(
          [b["user_inputs"][0]["shape"] for b in scaled_manifest["buckets"]],
          [[2, 4], [6, 4]],
      )
    self.assertFalse(torch.tpu.is_initialized())

  def test_shape_buckets_rejects_in_range_reversed_inequality_guard(
      self,
  ) -> None:
    self.assertFalse(torch.tpu.is_initialized())

    class _BranchOnDimOrderModel(nn.Module):

      def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(0) < x.size(1):
          return x + 1.0
        return x * 2.0

    ep = torch.export.export(
        _BranchOnDimOrderModel().eval(),
        (torch.randn(4, 8),),
        dynamic_shapes={
            "x": {0: torch.export.Dim.AUTO, 1: torch.export.Dim.AUTO}
        },
    )

    # First prove the reference exported module itself accepts (2, 6) and
    # rejects the in-range reversed inequality (8, 4).
    orig_mod = ep.module()
    ref_ok = orig_mod(torch.ones(2, 6))
    torch.testing.assert_close(  # TORCH_ASSERT_CLOSE_OK=Public-API reference check.
        ref_ok, torch.full((2, 6), 2.0)
    )
    with self.assertRaises(  # ASSERT_RAISES_OK=Reference ExportedProgram guard check.
        (AssertionError, RuntimeError, ValueError)
    ):
      orig_mod(torch.ones(8, 4))

    with tempfile.TemporaryDirectory() as tmpdir:
      ok_pt2 = pathlib.Path(tmpdir) / "branch_ok.pt2"
      torch.tpu.compiler.aot_compile_and_package(
          ep,
          package_path=ok_pt2,
          options={
              "target_topology": "TPU v5 lite:1x1",
              "shape_buckets": [(2, 6), (4, 8)],
          },
      )
      manifest, _ = _read_manifest_from_pt2(self, ok_pt2)
      self.assertEqual(
          [b["user_inputs"][0]["shape"] for b in manifest["buckets"]],
          [[2, 6], [4, 8]],
      )

      # Reversed inequality (8, 4) lies inside per-axis ranges but violates the
      # tracer branch guard `x.size(0) < x.size(1)` and must be rejected.
      bad_pt2 = pathlib.Path(tmpdir) / "branch_bad.pt2"
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=F-03 reversed inequality guard check.
          ValueError, "violates exported program guard"
      ):
        torch.tpu.compiler.aot_compile_and_package(
            ep,
            package_path=bad_pt2,
            options={
                "target_topology": "TPU v5 lite:1x1",
                "shape_buckets": [(2, 6), (8, 4)],
            },
        )
      self.assertFalse(bad_pt2.exists())

      # If `example_inputs` is stripped while residual `_guards_code` exists,
      # fail closed rather than silently skipping guard validation.
      ep_no_examples = torch.export.export(
          _BranchOnDimOrderModel().eval(),
          (torch.randn(4, 8),),
          dynamic_shapes={
              "x": {0: torch.export.Dim.AUTO, 1: torch.export.Dim.AUTO}
          },
      )
      ep_no_examples._example_inputs = None  # pylint: disable=protected-access
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=F-03 missing guard evaluator fail-closed check.
          ValueError, "cannot validate shape_buckets against residual export"
      ):
        torch.tpu.compiler.aot_compile_and_package(
            ep_no_examples,
            package_path=pathlib.Path(tmpdir) / "branch_no_ex.pt2",
            options={
                "target_topology": "TPU v5 lite:1x1",
                "shape_buckets": [(2, 6)],
            },
        )
    self.assertFalse(torch.tpu.is_initialized())


if __name__ == "__main__":
  absltest.main()
