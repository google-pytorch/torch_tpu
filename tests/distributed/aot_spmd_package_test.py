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

"""Multi-process SPMD AOT packaging and loading E2E tests."""

from collections.abc import Sequence
import inspect
import json
import pathlib
from typing import Any
from unittest import mock

from absl.testing import absltest
import torch
from torch import distributed as dist
from torch_tpu._internal.aot import package as aot_package
from torch_tpu._internal.distributed import tpu_distributed
from torch_tpu._internal.utils import test_utils as utils
from torch_tpu._internal.distributed import multiprocessing
from tests.distributed import continuous_test_utils
from tests.distributed import distributed_utils

_SUPPORTS_AOT_ZIP_LOAD = utils.get_torch_version() >= (2, 12)
_SUPPORTS_AOT_DIR_LOAD = utils.get_torch_version() >= (2, 13)


def _shared_dir_for_test(
    test_case: continuous_test_utils.TpuMultiProcContinuousTest, name: str
) -> pathlib.Path:
  """Returns a rank-shared temporary directory keyed by `name`."""
  store = dist.distributed_c10d._get_default_store()  # pylint: disable=protected-access
  key = f"aot_spmd_py_test_dir:{name}"
  if dist.get_rank() == 0:
    path = test_case.create_tempdir(name=f"aot_spmd_{name}").full_path
    store.set(key, path)
  else:
    path = store.get(key).decode("utf-8")
  return pathlib.Path(path)


def _load_constants_from_cpu(
    loaded: Any,
    cpu_weights: dict[str, torch.Tensor],
    *,
    check_full_update: bool,
) -> None:
  """Loads constants from CPU on PyTorch >= 2.13 or via TPU tensors on < 2.13."""
  if utils.get_torch_version() >= (2, 13):
    loaded.load_constants(
        cpu_weights,
        check_full_update=check_full_update,
        allow_h2d_copy=True,
    )
  else:
    loaded.load_constants(
        {k: v.to("tpu") for k, v in cpu_weights.items()},
        check_full_update=check_full_update,
    )


class _SpmdAllReduceMlp(torch.nn.Module):
  """Full-slice tensor-parallel style MLP using @spmd_safe collectives."""

  def __init__(self, weight_val: float):
    super().__init__()
    self.weight = torch.nn.Parameter(torch.full((2, 4), weight_val))

  @torch.tpu.distributed.spmd_safe
  def forward(self, x: torch.Tensor) -> torch.Tensor:
    y = x * self.weight
    dist.all_reduce(y)
    return y


class _MultiCollectiveSpmdModule(torch.nn.Module):
  """Full-slice SPMD module combining all_reduce, all_gather, reduce_scatter."""

  def __init__(self, world_size: int, rank: int):
    super().__init__()
    self._world_size = world_size
    self.scale = torch.nn.Parameter(torch.full((2, 4), float(rank + 1)))

  @torch.tpu.distributed.spmd_safe
  def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scaled = x * self.scale
    ar = scaled.clone()
    dist.all_reduce(ar)
    gathered = torch.empty(
        (self._world_size * 2, 4), dtype=x.dtype, device=x.device
    )
    dist.all_gather_into_tensor(gathered, scaled)
    rs = torch.empty((2, 4), dtype=x.dtype, device=x.device)
    dist.reduce_scatter_tensor(rs, gathered)
    return ar, rs


class _SubmeshAllReduceModule(torch.nn.Module):
  """Sub-mesh SPMD module performing all_reduce on a caller-selected group."""

  def __init__(self, group: dist.ProcessGroup, weight_val: float):
    super().__init__()
    self._group = group
    self.weight = torch.nn.Parameter(torch.full((4,), weight_val))

  @torch.tpu.distributed.spmd_safe
  def forward(self, x: torch.Tensor) -> torch.Tensor:
    y = x + self.weight
    dist.all_reduce(y, group=self._group)
    return y


class _MixedGroupSpmdModule(torch.nn.Module):
  """Combined TP(2) + PCP(4) SPMD module."""

  def __init__(self, tp_group: dist.ProcessGroup, pcp_group: dist.ProcessGroup):
    super().__init__()
    self._tp_group = tp_group
    self._pcp_group = pcp_group

  @torch.tpu.distributed.spmd_safe
  def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    dist.all_reduce(a, group=self._tp_group)
    dist.all_reduce(b, group=self._pcp_group)
    return torch.stack([a, b])


def _destroy_pgs(pgs: Sequence[Any]) -> None:
  for pg in pgs:
    if pg is not None:
      dist.destroy_process_group(pg)


def _get_contiguous_submesh_groups(
    test_case: continuous_test_utils.TpuMultiProcContinuousTest, rank: int
) -> tuple[dist.ProcessGroup, list[list[int]], list[Any]]:
  """Builds 2 contiguous half-slice boxes over the 4- or 8-chip topology."""
  attrs = tpu_distributed.global_device_attributes()
  coords_by_rank = [tuple(a.coords) for a in attrs]
  max_y = max(c[1] for c in coords_by_rank)
  if max_y >= 3:
    box0 = [r for r, c in enumerate(coords_by_rank) if c[1] < 2]
    box1 = [r for r, c in enumerate(coords_by_rank) if c[1] >= 2]
  else:
    split_axis = max(range(3), key=lambda d: max(c[d] for c in coords_by_rank))
    half = (max(c[split_axis] for c in coords_by_rank) + 1) // 2
    box0 = [r for r, c in enumerate(coords_by_rank) if c[split_axis] < half]
    box1 = [r for r, c in enumerate(coords_by_rank) if c[split_axis] >= half]
  has_sort_ranks = "sort_ranks" in inspect.signature(dist.new_group).parameters
  if has_sort_ranks:
    # Sort each half-slice in physical coordinate order so both submeshes map
    # group ranks to identical subslice-local device assignments even when
    # Forge assigns permuted world ranks across the two halves.
    box0 = sorted(box0, key=lambda r: (coords_by_rank[r], r))
    box1 = sorted(box1, key=lambda r: (coords_by_rank[r], r))
  layout = [box0, box1]
  mine = None
  created_pgs: list[Any] = []
  for ranks in layout:
    g = dist.new_group(
        ranks=ranks,
        **({"sort_ranks": False} if has_sort_ranks else {}),
    )
    created_pgs.append(g)
    if rank in ranks:
      mine = g
  if mine is None:
    test_case.fail(f"Expected rank {rank} to appear in submesh layout {layout}")
  return mine, layout, created_pgs


class AotSpmdPackageTest(continuous_test_utils.TpuMultiProcContinuousTest):
  """E2E SPMD AOT tests for TorchTPU."""

  world_size = distributed_utils.get_tpu_device_count()

  def test_full_slice_spmd_sharded_strict_and_non_strict(self) -> None:
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    shared_dir = _shared_dir_for_test(self, "full_slice_sharded")
    strict_pkg_dirs: list[pathlib.Path] = []
    for strict in (False, True):
      pkg_dir = shared_dir / f"pkg_strict_{int(strict)}"
      strict_pkg_dirs.append(pkg_dir)
      model = _MultiCollectiveSpmdModule(world_size, rank).to("tpu").eval()
      x = torch.full((2, 4), float(rank + 1), device="tpu")
      ep = torch.export.export(model, (x,), strict=strict)
      torch.tpu.compiler.aot_compile_and_package(
          ep,
          package_path=pkg_dir,
          options={
              "unpacked": True,
              "weights_mode": "sharded",
          },
      )
      if _SUPPORTS_AOT_DIR_LOAD:
        loaded = torch._inductor.aoti_load_package(str(pkg_dir))
        test_x = torch.full((2, 4), float(rank + 2), device="tpu")
        with torch.no_grad():
          ref_ar, ref_rs = model(test_x)
        out_ar, out_rs = loaded(test_x)
        utils.assert_close(out_ar.cpu(), ref_ar.cpu())
        utils.assert_close(out_rs.cpu(), ref_rs.cpu())
    dist.barrier()
    if rank == 0:
      for pkg_dir in strict_pkg_dirs:
        model_dir = pkg_dir / "data" / "aotinductor" / "model"
        pjrt_files = list(model_dir.glob("*.pjrt"))
        shard_files = list(model_dir.glob("model_weights_rank_*.bin"))
        self.assertLen(pjrt_files, 1)
        self.assertLen(shard_files, world_size)
        manifest = json.loads((model_dir / "tpu_manifest.json").read_text())
        self.assertEqual(manifest["spmd"]["world_size"], world_size)
        self.assertEqual(manifest["spmd"]["num_partitions"], world_size)
        self.assertFalse(manifest["spmd"]["is_subslice"])
        self.assertEqual(
            sorted(manifest["spmd"]["partition_world_ranks"]),
            list(range(world_size)),
        )
        self.assertEqual(
            manifest["spmd"]["process_groups"][0]["subgroups"],
            [list(range(world_size))],
        )
    dist.barrier()

  def test_external_decoupled_weights_pt2(self) -> None:
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    shared_dir = _shared_dir_for_test(self, "external_pt2")
    pt2_path = shared_dir / "spmd_ext.pt2"
    weights_tmpl = str(shared_dir / "ext_weights_{rank}.bin")
    model = _SpmdAllReduceMlp(float(rank + 1)).to("tpu").eval()
    x = torch.full((2, 4), 2.0, device="tpu")
    ep = torch.export.export(model, (x,))
    torch.tpu.compiler.aot_compile_and_package(
        ep,
        package_path=pt2_path,
        options={
            "weights_mode": "external",
            "weights_path": weights_tmpl,
        },
    )
    written_blob = pathlib.Path(weights_tmpl.replace("{rank}", str(rank)))
    self.assertTrue(written_blob.exists())
    blob_tensor = torch.frombuffer(
        bytearray(written_blob.read_bytes()[: 2 * 4 * 4]), dtype=torch.float32
    ).reshape(2, 4)
    utils.assert_close(blob_tensor, torch.full((2, 4), float(rank + 1)))

    if _SUPPORTS_AOT_ZIP_LOAD:
      loaded = torch._inductor.aoti_load_package(str(pt2_path))
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=external weights
          RuntimeError, "is not loaded"
      ):
        loaded(x)
      _load_constants_from_cpu(
          loaded,
          {"weight": torch.full((2, 4), float(rank + 1))},
          check_full_update=True,
      )
      out = loaded(x)
      expected_val = 2.0 * sum(r + 1 for r in range(world_size))
      utils.assert_close(out.cpu(), torch.full((2, 4), expected_val))
    dist.barrier()

  def test_collective_free_sharded_and_distinct_embedded_spmd(self) -> None:
    rank = dist.get_rank()
    shared_dir = _shared_dir_for_test(self, "collective_free")

    class _LocalScaleModule(torch.nn.Module):

      def __init__(self, scale: float):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.full((4,), scale))

      def forward(self, inp: torch.Tensor) -> torch.Tensor:
        return inp * self.scale

    model = _LocalScaleModule(float(rank + 1)).to("tpu").eval()
    x = torch.full((4,), 2.0, device="tpu")
    ep = torch.export.export(model, (x,))

    # Collective-free shared package with sharded weights.
    sharded_dir = shared_dir / "sharded_local"
    torch.tpu.compiler.aot_compile_and_package(
        ep,
        package_path=sharded_dir,
        options={"unpacked": True, "weights_mode": "sharded"},
    )
    if _SUPPORTS_AOT_DIR_LOAD:
      loaded_sharded = torch._inductor.aoti_load_package(str(sharded_dir))
      utils.assert_close(
          loaded_sharded(x).cpu(), torch.full((4,), 2.0 * (rank + 1))
      )

    # Collective-free distinct per-rank embedded packages with distinct static
    # input shapes across ranks.
    rank_x = torch.full((2 + rank, 4), 2.0, device="tpu")
    ep_distinct = torch.export.export(model, (rank_x,))
    distinct_pt2 = shared_dir / f"local_rank_{rank}.pt2"
    torch.tpu.compiler.aot_compile_and_package(
        ep_distinct, package_path=distinct_pt2
    )
    if _SUPPORTS_AOT_ZIP_LOAD:
      loaded_distinct = torch._inductor.aoti_load_package(str(distinct_pt2))
      utils.assert_close(
          loaded_distinct(rank_x).cpu(),
          torch.full((2 + rank, 4), 2.0 * (rank + 1)),
      )
    dist.barrier()

  def test_submesh_spmd_shared_pjrt_and_recompile_fallback(self) -> None:
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    shared_dir = _shared_dir_for_test(self, "submesh")
    sub_group, layout, created_pgs = _get_contiguous_submesh_groups(self, rank)
    try:
      pkg_dir = shared_dir / "submesh_pkg"
      model = (
          _SubmeshAllReduceModule(sub_group, float(rank + 1)).to("tpu").eval()
      )
      x = torch.full((4,), 1.0, device="tpu")
      with torch.no_grad():
        expected = model(x)
      ep = torch.export.export(model, (x,))
      torch.tpu.compiler.aot_compile_and_package(
          ep,
          package_path=pkg_dir,
          options={
              "unpacked": True,
              "weights_mode": "sharded",
              "compat_policy": "recompile_from_stablehlo",
          },
      )

      my_box = next(b for b in layout if rank in b)
      expected_sum = sum((r + 1) + 1 for r in my_box)
      if _SUPPORTS_AOT_DIR_LOAD:
        loaded = torch._inductor.aoti_load_package(str(pkg_dir))
        actual = loaded(x)
        utils.assert_close(actual.cpu(), expected.cpu())
        # Also verify outputs actually differ across the two contiguous boxes.
        utils.assert_close(actual.cpu(), torch.full((4,), float(expected_sum)))

        dist.barrier()
        if rank == 0:
          model_dir = pkg_dir / "data" / "aotinductor" / "model"
          manifest_path = model_dir / "tpu_manifest.json"
          manifest = json.loads(manifest_path.read_text())
          manifest["compatibility"][
              "pjrt_version"
          ] = "TAMPERED_FOR_SUBSLICE_RECOMPILE"
          manifest_path.write_text(json.dumps(manifest))
          # Corrupt cached .pjrt so passing load proves StableHLO recompilation.
          (model_dir / "model.pjrt").write_bytes(b"CORRUPTED_PJRT_BYTES")
        dist.barrier()

        recompiled = torch._inductor.aoti_load_package(str(pkg_dir))
        recompiled_out = recompiled(x)
        utils.assert_close(
            recompiled_out.cpu(), torch.full((4,), float(expected_sum))
        )
      dist.barrier()
      if rank == 0:
        model_dir = pkg_dir / "data" / "aotinductor" / "model"
        self.assertLen(list(model_dir.glob("*.pjrt")), 1)
        re_manifest = json.loads((model_dir / "tpu_manifest.json").read_text())
        self.assertTrue(re_manifest["spmd"]["is_subslice"])
        self.assertLen(re_manifest["spmd"]["subslice_bounds"], 3)
        self.assertTrue(
            all(b > 0 for b in re_manifest["spmd"]["subslice_bounds"])
        )
        self.assertEqual(re_manifest["spmd"]["num_partitions"], world_size // 2)
        self.assertEqual(re_manifest["spmd"]["world_size"], world_size)
        self.assertEqual(
            re_manifest["spmd"]["process_groups"][0]["subgroups"],
            sorted(layout, key=lambda g: g[0]),
        )
        self.assertLen(
            re_manifest["spmd"]["component_partition_world_ranks"], 2
        )
        self.assertNotEmpty(
            re_manifest["spmd"]["process_groups"][0]["partition_replica_groups"]
        )
      dist.barrier()

      # Repeat packaging on the same host hits the warm Tier-2 cache and must
      # still populate component_partition_world_ranks and
      # partition_replica_groups in tpu_manifest.json.
      warm_pkg_dir = shared_dir / "submesh_pkg_warm"
      torch.tpu.compiler.aot_compile_and_package(
          ep,
          package_path=warm_pkg_dir,
          options={
              "unpacked": True,
              "weights_mode": "external",
              "compat_policy": "fail_closed",
          },
      )
      dist.barrier()
      if rank == 0:
        warm_manifest = json.loads(
            (
                warm_pkg_dir
                / "data"
                / "aotinductor"
                / "model"
                / "tpu_manifest.json"
            ).read_text()
        )
        self.assertLen(
            warm_manifest["spmd"]["component_partition_world_ranks"], 2
        )
        self.assertNotEmpty(
            warm_manifest["spmd"]["process_groups"][0][
                "partition_replica_groups"
            ]
        )
      dist.barrier()
    finally:
      _destroy_pgs(created_pgs)

  def test_mixed_process_groups_spmd(self) -> None:
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    shared_dir = _shared_dir_for_test(self, "mixed_pgs")
    tp_layout = [[r, r + 1] for r in range(0, world_size, 2)]
    pcp_layout = [list(range(t, world_size, 2)) for t in range(2)]
    created_pgs: list[Any] = []
    try:
      tp_group = None
      for ranks in tp_layout:
        g = dist.new_group(ranks=ranks)
        created_pgs.append(g)
        if rank in ranks:
          tp_group = g
      pcp_group = None
      for ranks in pcp_layout:
        g = dist.new_group(ranks=ranks)
        created_pgs.append(g)
        if rank in ranks:
          pcp_group = g
      if tp_group is None or pcp_group is None:
        self.fail("Expected rank to belong to both TP and PCP groups")

      pt2_path = shared_dir / "mixed_spmd.pt2"
      model = _MixedGroupSpmdModule(tp_group, pcp_group).to("tpu").eval()
      a = torch.full((4,), float(rank + 1), device="tpu")
      b = torch.full((4,), float(rank + 1), device="tpu")
      with torch.no_grad():
        expected = model(a.clone(), b.clone())
      ep = torch.export.export(model, (a.clone(), b.clone()))
      torch.tpu.compiler.aot_compile_and_package(
          ep,
          package_path=pt2_path,
          options={"weights_mode": "external"},
      )
      if _SUPPORTS_AOT_ZIP_LOAD:
        loaded = torch._inductor.aoti_load_package(str(pt2_path))
        actual = loaded(a, b)
        utils.assert_close(actual.cpu(), expected.cpu())
      dist.barrier()

      # Cross-slice sub-mesh recompile with non-identity partition order
      # (pcp_group first, tp_group second): verify CP matches live CP and TP
      # matches live TP with live_device_assignment permuted by
      # component_partition_world_ranks[0] instead of identity rank order.
      cross_pkg_dir = shared_dir / "cross_slice_non_identity_multi_pg"
      cp_first_model = (
          _MixedGroupSpmdModule(pcp_group, tp_group).to("tpu").eval()
      )
      a2 = torch.full((4,), float(rank + 1), device="tpu")
      b2 = torch.full((4,), float((rank + 1) * 10), device="tpu")
      with torch.no_grad():
        expected_cp_first = cp_first_model(a2.clone(), b2.clone())
      ep_cp_first = torch.export.export(
          cp_first_model, (a2.clone(), b2.clone())
      )
      torch.tpu.compiler.aot_compile_and_package(
          ep_cp_first,
          package_path=cross_pkg_dir,
          options={
              "unpacked": True,
              "weights_mode": "external",
              "compat_policy": "recompile_from_stablehlo",
          },
      )
      dist.barrier()
      if rank == 0:
        model_dir = cross_pkg_dir / "data" / "aotinductor" / "model"
        manifest_path = model_dir / "tpu_manifest.json"
        cross_manifest = json.loads(manifest_path.read_text())
        pwr = cross_manifest["spmd"]["partition_world_ranks"]
        self.assertLen(pwr, world_size)
        cross_manifest["compatibility"]["num_devices"] = 2 * world_size
        cross_manifest["spmd"]["world_size"] = 2 * world_size
        cross_manifest["spmd"]["num_partitions"] = world_size
        cross_manifest["spmd"]["is_subslice"] = True
        cross_manifest["spmd"]["subslice_bounds"] = [world_size, 1, 1]
        cross_manifest["spmd"].pop("partition_world_ranks", None)
        cross_manifest["spmd"]["component_partition_world_ranks"] = [
            pwr,
            [r + world_size for r in pwr],
        ]
        for pg in cross_manifest["spmd"]["process_groups"]:
          pg["subgroups"] = pg["subgroups"] + [
              [r + world_size for r in g] for g in pg["subgroups"]
          ]
        manifest_path.write_text(json.dumps(cross_manifest))
        (model_dir / "model.pjrt").write_bytes(b"CORRUPT_UNUSED_ON_CROSS_SLICE")
      dist.barrier()
      if _SUPPORTS_AOT_DIR_LOAD:
        cross_loaded = torch._inductor.aoti_load_package(str(cross_pkg_dir))
        cross_actual = cross_loaded(a2, b2)
        utils.assert_close(cross_actual.cpu(), expected_cp_first.cpu())
      dist.barrier()
    finally:
      _destroy_pgs(created_pgs)

  def test_asymmetric_write_failure_preserves_generation_and_sharded_to_external_cleanup(
      self,
  ) -> None:
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    shared_dir = _shared_dir_for_test(self, "atomic_gen")
    pkg_dir = shared_dir / "model_gen"
    model_dir = pkg_dir / "data" / "aotinductor" / "model"
    x = torch.full((2, 4), 1.0, device="tpu")

    # 1. Publish generation 1 (sharded, weights = rank + 1).
    ep_gen1 = torch.export.export(
        _SpmdAllReduceMlp(float(rank + 1)).to("tpu").eval(), (x,)
    )
    torch.tpu.compiler.aot_compile_and_package(
        ep_gen1,
        package_path=pkg_dir,
        options={"unpacked": True, "weights_mode": "sharded"},
    )
    gen1_expected = float(sum(r + 1 for r in range(world_size)))
    if _SUPPORTS_AOT_DIR_LOAD:
      loaded1 = torch._inductor.aoti_load_package(str(pkg_dir))
      utils.assert_close(loaded1(x).cpu(), torch.full((2, 4), gen1_expected))

    # 2. Inject a write failure on rank 1 during generation 2 staging.
    ep_gen2 = torch.export.export(
        _SpmdAllReduceMlp(float(rank + 11)).to("tpu").eval(), (x,)
    )
    orig_write_blob = aot_package._write_weights_blob_file  # pylint: disable=protected-access

    def _failing_write_on_rank1(blob_path, constants, total_size):
      if rank == 1:
        raise OSError("simulated shard write failure on rank 1")
      return orig_write_blob(blob_path, constants, total_size)

    with mock.patch.object(
        aot_package,
        "_write_weights_blob_file",
        autospec=True,
        side_effect=_failing_write_on_rank1,
    ):
      if rank == 1:
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=injected OSError
            OSError, "simulated shard write failure on rank 1"
        ):
          torch.tpu.compiler.aot_compile_and_package(
              ep_gen2,
              package_path=pkg_dir,
              options={"unpacked": True, "weights_mode": "sharded"},
          )
      else:
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=peer failure report
            RuntimeError,
            r"peer rank 1 failed during AOT packaging phase 'publish_stage'"
            r" \(OSError\): simulated shard write failure on rank 1",
        ):
          torch.tpu.compiler.aot_compile_and_package(
              ep_gen2,
              package_path=pkg_dir,
              options={"unpacked": True, "weights_mode": "sharded"},
          )

    # Prior generation 1 must remain completely intact and loadable.
    if _SUPPORTS_AOT_DIR_LOAD:
      loaded_still_gen1 = torch._inductor.aoti_load_package(str(pkg_dir))
      utils.assert_close(
          loaded_still_gen1(x).cpu(), torch.full((2, 4), gen1_expected)
      )

    # 3. Subsequent valid call in the same processes must succeed cleanly.
    torch.tpu.compiler.aot_compile_and_package(
        ep_gen2,
        package_path=pkg_dir,
        options={"unpacked": True, "weights_mode": "sharded"},
    )
    gen2_expected = float(sum(r + 11 for r in range(world_size)))
    if _SUPPORTS_AOT_DIR_LOAD:
      loaded2 = torch._inductor.aoti_load_package(str(pkg_dir))
      utils.assert_close(loaded2(x).cpu(), torch.full((2, 4), gen2_expected))
    dist.barrier()
    if rank == 0:
      self.assertLen(
          list(model_dir.glob("model_weights_rank_*.bin")), world_size
      )
    dist.barrier()

    # 4. Overwrite sharded -> external in the same unpacked directory:
    # obsolete rank shard files must be removed while external weights work.
    ext_weights_tmpl = str(shared_dir / "ext_overwrite_{rank}.bin")
    torch.tpu.compiler.aot_compile_and_package(
        ep_gen2,
        package_path=pkg_dir,
        options={
            "unpacked": True,
            "weights_mode": "external",
            "weights_path": ext_weights_tmpl,
        },
    )
    dist.barrier()
    if rank == 0:
      self.assertEmpty(list(model_dir.glob("model_weights_rank_*.bin")))
    if _SUPPORTS_AOT_DIR_LOAD:
      loaded_ext = torch._inductor.aoti_load_package(str(pkg_dir))
      _load_constants_from_cpu(
          loaded_ext,
          {"weight": torch.full((2, 4), float(rank + 11))},
          check_full_update=True,
      )
      utils.assert_close(loaded_ext(x).cpu(), torch.full((2, 4), gen2_expected))
    dist.barrier()

  def test_extract_collective_groups_dotted_subgraph_and_partition_bijection(
      self,
  ) -> None:
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    tp_layout = [[r, r + 1] for r in range(0, world_size, 2)]
    created_pgs: list[Any] = []
    try:
      tp_group = None
      for ranks in tp_layout:
        g = dist.new_group(ranks=ranks)
        created_pgs.append(g)
        if rank in ranks:
          tp_group = g
      self.assertIsNotNone(tp_group)
      assert tp_group is not None
      world_pg = dist.group.WORLD
      assert world_pg is not None

      # Build a GraphModule whose higher-order `cond` references dotted
      # subgraphs (`branches.true_fn` / `branches.false_fn`) containing a
      # collective on `tp_group`, followed by a root collective on `WORLD`.
      def _branch_body(t: torch.Tensor) -> torch.Tensor:
        return torch.ops._c10d_functional.all_reduce(
            t, "sum", tp_group.group_name
        )

      true_gm = torch.fx.symbolic_trace(_branch_body)
      false_gm = torch.fx.symbolic_trace(_branch_body)

      root_graph = torch.fx.Graph()
      pred_node = root_graph.placeholder("pred")
      x_node = root_graph.placeholder("x")
      true_attr = root_graph.get_attr("branches.true_fn")
      false_attr = root_graph.get_attr("branches.false_fn")
      cond_node = root_graph.call_function(
          torch.ops.higher_order.cond,
          (pred_node, true_attr, false_attr, (x_node,)),
      )
      root_ar = root_graph.call_function(
          torch.ops._c10d_functional.all_reduce,
          (cond_node, "sum", world_pg.group_name),
      )
      root_graph.output(root_ar)

      branches = torch.nn.Module()
      branches.true_fn = true_gm
      branches.false_fn = false_gm
      root_mod = torch.nn.Module()
      root_mod.branches = branches
      root_gm = torch.fx.GraphModule(root_mod, root_graph)

      has_coll, group_entries = aot_package._extract_collective_groups(root_gm)  # pylint: disable=protected-access
      self.assertTrue(has_coll)
      # Dotted subgraph collective (`tp_group`) MUST appear BEFORE the root
      # collective (`world_pg`), proving execution-order dotted resolution.
      self.assertEqual(
          [g[0] for g in group_entries],
          [tp_group.group_name, world_pg.group_name],
      )

      # Verify `_compute_spmd_partition_mappings` fails closed instead of
      # silently emitting empty mappings on incomplete or non-bijective inputs.
      payloads = [
          {"rank": 0, "global_device_id": 10},
          {"rank": 1, "global_device_id": 11},
      ]
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=missing exec_da
          RuntimeError, "complete full-world partition-to-rank mapping"
      ):
        aot_package._compute_spmd_partition_mappings(  # pylint: disable=protected-access
            payloads,
            [[[0, 1]]],
            has_collectives=True,
            subslice_bounds=None,
            exec_da=[10, 999],
            num_partitions=2,
            world_size=2,
        )
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=duplicate exec_da
          RuntimeError, "bijective full-world partition-to-rank mapping"
      ):
        aot_package._compute_spmd_partition_mappings(  # pylint: disable=protected-access
            payloads,
            [[[0, 1]]],
            has_collectives=True,
            subslice_bounds=None,
            exec_da=[10, 10],
            num_partitions=2,
            world_size=2,
        )
      sub_payloads = [
          {"rank": 0, "global_device_id": 0, "loaded_da": [0, 1]},
          {"rank": 1, "global_device_id": 1, "loaded_da": [0, 1]},
          {"rank": 2, "global_device_id": 2, "loaded_da": [2, 3]},
          {"rank": 3, "global_device_id": 3, "loaded_da": [2, 3]},
      ]
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=cross-component group
          RuntimeError, "complete sub-mesh partition replica groups"
      ):
        aot_package._compute_spmd_partition_mappings(  # pylint: disable=protected-access
            sub_payloads,
            [[[0, 2], [1, 3]]],
            has_collectives=True,
            subslice_bounds=[2, 1, 1],
            exec_da=[0, 1],
            num_partitions=2,
            world_size=4,
        )
    finally:
      _destroy_pgs(created_pgs)


if __name__ == "__main__":
  multiprocessing.handle_test_main(absltest.main)
