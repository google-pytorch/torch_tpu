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

"""Unit tests for the op_testing framework."""

from collections.abc import Iterator, Mapping, Sequence
import contextlib
import dataclasses
import gzip
import hashlib
import json
import os
import pathlib
import plistlib
import re
import sys
import tempfile
import types
from typing import Any
import unittest
from unittest import mock

from absl.testing import absltest
from absl.testing import flagsaver
from absl.testing import parameterized
import torch
from torch._dynamo import utils as dynamo_utils
from torch._inductor import codecache
from torch._subclasses import fake_tensor
from torch.testing._internal import common_methods_invocations
from torch.utils import _pytree
from torch_tpu._internal.utils import test_utils
from tests import dynamism_test_utils
from tests import goldens_pin
from tests import op_testing
from tests import ops_test
from tests import oss_utils
from tests import seed_test_utils
from tests import test_utils as tests_test_utils
from tests import unbounded_dynamic_test_launcher

op_db = common_methods_invocations.op_db

# Capture Dynamo's default recompile_limit at import time before SeededTest.setUp
# overrides it via disable_cache_limit().
_DEFAULT_DYNAMO_RECOMPILE_LIMIT = (
    torch._dynamo.config.recompile_limit  # pylint: disable=protected-access
)


class FakeSample:
  """A fake test sample for an op."""

  def __init__(
      self,
      name: str,
      input_value: torch.Tensor,
      args: tuple[Any, ...],
      kwargs: Mapping[str, Any],
  ):
    self.name = name
    self.input = input_value
    self.args = args
    self.kwargs = kwargs


@dataclasses.dataclass(frozen=True, slots=True)
class _SampleDataclassOptions:
  """Local dataclass fixture for OSS-compatible $$dataclass round-trip tests."""

  mode: str
  chunk_size: int
  tags: frozenset[str] = frozenset()
  derived: str = dataclasses.field(init=False)

  def __post_init__(self):
    object.__setattr__(self, "derived", f"{self.mode}:{self.chunk_size}")


@dataclasses.dataclass(frozen=True, slots=True)
class _InitVarDataclassOptions:
  """Dataclass with InitVar to verify the object.__new__ TypeError fallback."""

  base: int
  scale: dataclasses.InitVar[int]
  scaled: int = dataclasses.field(init=False)

  def __post_init__(self, scale: int):
    object.__setattr__(self, "scaled", self.base * scale)


class _SlotsOnlyObject:
  """Fixture without __dict__ to verify unsupported types fail loudly."""

  __slots__ = ("value",)

  def __init__(self, value: int):
    self.value = value


class OpTestingTest(op_testing.OpInfoTestBase):
  """Tests for the op_testing framework itself."""

  def test_torch_tpu_vs_gpu_max_samples(self):
    op = next(op for op in op_db if op.name == "add")
    fake_samples = [
        (
            op_testing.OpInput(FakeSample(f"s{i}", torch.zeros(1), (), {})),
            op_testing.OpOutput(torch.zeros(1)),
        )
        for i in range(5)
    ]
    golden_data = op_testing.GoldenGpuData()
    for op_input, op_output in fake_samples:
      golden_data.add(
          self._testMethodName,
          op_testing.OpVariant.BASE,
          torch.float32,
          op_input,
          op_output,
      )
    with (
        flagsaver.flagsaver(test_mode=op_testing.TestMode.TORCH_TPU_VS_GPU),
        mock.patch.object(op_testing, "_GOLDEN_GPU_DATA", golden_data),
    ):
      # 1. max_samples argument limits returned samples.
      res = self._get_golden_input_output_pairs(
          op=op,
          dtype=torch.float32,
          variant=op_testing.OpVariant.BASE,
          max_samples=2,
      )
      self.assertEqual(res, fake_samples[:2])

      # 2. When max_samples is None, --max_samples_per_op_dtype flag is respected.
      with flagsaver.flagsaver(max_samples_per_op_dtype=3):
        res = self._get_golden_input_output_pairs(
            op=op,
            dtype=torch.float32,
            variant=op_testing.OpVariant.BASE,
            max_samples=None,
        )
        self.assertEqual(res, fake_samples[:3])

      # 3. Default or negative max_samples returns all samples.
      with flagsaver.flagsaver(max_samples_per_op_dtype=-1):
        res = self._get_golden_input_output_pairs(
            op=op,
            dtype=torch.float32,
            variant=op_testing.OpVariant.BASE,
            max_samples=None,
        )
        self.assertEqual(res, fake_samples)

  def _make_golden_sample_tree(
      self, op_name: str, value: float
  ) -> _pytree.PyTree:
    data = op_testing.GoldenGpuData()
    sample = (
        op_testing.OpInput(
            FakeSample(f"s_{value}", torch.tensor([value]), (), {})
        ),
        op_testing.OpOutput(torch.tensor([value])),
    )
    data.add(op_name, op_testing.OpVariant.BASE, torch.float32, *sample)
    return data.to_plistlib_pytree()

  def test_golden_gpu_data_merge_is_lazy(self):
    tree = self._make_golden_sample_tree("test_op", 1.0)
    golden_data = op_testing.GoldenGpuData()

    # Merging alone must not trigger tensor deserialization.
    with mock.patch.object(
        op_testing.OpInput,
        "from_plistlib_pytree",
        wraps=op_testing.OpInput.from_plistlib_pytree,
    ) as mock_deser:
      golden_data.merge_plistlib_pytree(tree)
      mock_deser.assert_not_called()

  def test_golden_gpu_data_get_samples_deserializes_and_caches_in_place(self):
    tree = self._make_golden_sample_tree("test_op", 1.0)
    golden_data = op_testing.GoldenGpuData()
    golden_data.merge_plistlib_pytree(tree)

    with mock.patch.object(
        op_testing.OpInput,
        "from_plistlib_pytree",
        wraps=op_testing.OpInput.from_plistlib_pytree,
    ) as mock_deser:
      samples1 = golden_data.get_samples(
          "test_op", op_testing.OpVariant.BASE, torch.float32
      )
      samples2 = golden_data.get_samples(
          "test_op", op_testing.OpVariant.BASE, torch.float32
      )

    # Deserialized once, cached for subsequent calls, returns correct tensor.
    self.assertEqual(mock_deser.call_count, 1)
    self.assertIs(samples1[0], samples2[0])
    self.assertEqual(samples1[0][1].output_value.item(), 1.0)

  def test_golden_gpu_data_incremental_merge_does_not_redecode_existing_samples(
      self,
  ):
    # Load sample 1 and trigger its deserialization.
    tree1 = self._make_golden_sample_tree("test_op", 1.0)
    tree2 = self._make_golden_sample_tree("test_op", 2.0)
    golden_data = op_testing.GoldenGpuData()
    golden_data.merge_plistlib_pytree(tree1)
    golden_data.get_samples("test_op", op_testing.OpVariant.BASE, torch.float32)

    # Merge sample 2 and retrieve all samples.
    with mock.patch.object(
        op_testing.OpInput,
        "from_plistlib_pytree",
        wraps=op_testing.OpInput.from_plistlib_pytree,
    ) as mock_deser:
      golden_data.merge_plistlib_pytree(tree2)
      samples = golden_data.get_samples(
          "test_op", op_testing.OpVariant.BASE, torch.float32
      )

    # Only sample 2 was decoded (call count is 1, not 2).
    self.assertEqual(mock_deser.call_count, 1)
    self.assertLen(samples, 2)
    self.assertEqual(samples[0][1].output_value.item(), 1.0)
    self.assertEqual(samples[1][1].output_value.item(), 2.0)

  @parameterized.named_parameters(
      ("coo", lambda t: t.to_sparse()),
      ("csr", lambda t: t.to_sparse_csr()),
      ("csc", lambda t: t.to_sparse_csc()),
      ("bsr", lambda t: t.to_sparse_bsr(blocksize=(1, 1))),
      ("bsc", lambda t: t.to_sparse_bsc(blocksize=(1, 1))),
  )
  def test_plistlib_sparse_tensor_serialization(self, to_sparse_fn):
    for dtype in (torch.float32, torch.complex64):
      dense = torch.tensor(
          [[1.0, 2.0], [3.0, 4.0]], dtype=dtype, requires_grad=True
      )
      sparse = to_sparse_fn(dense.detach()).requires_grad_(True)
      encoded = op_testing._to_plistlib_compatible(sparse)
      restored = op_testing._from_plistlib_compatible(encoded)
      self.assertEqual(restored.layout, sparse.layout)
      self.assertEqual(restored.dtype, dtype)
      if sparse.layout == torch.sparse_coo:
        test_utils.assert_close(restored, sparse)
      else:
        test_utils.assert_close(restored.to_dense(), dense.detach())

  def test_plistlib_float8_e8m0fnu_serialization(self):
    # TODO: b/576283069 - Remove hasattr check once minimum OSS PyTorch is
    # >= 2.12.0.
    if not hasattr(torch, "float8_e8m0fnu"):
      # For pytorch < 2.12
      self.skipTest("float8_e8m0fnu is not supported")
    t = torch.ones((4, 4), dtype=torch.float8_e8m0fnu)
    encoded = op_testing._to_plistlib_compatible(t)
    restored = op_testing._from_plistlib_compatible(encoded)
    self.assertEqual(restored.dtype, torch.float8_e8m0fnu)
    self.assertTrue(
        torch.equal(restored.view(torch.uint8), t.view(torch.uint8))
    )

  def test_supports_out(self):
    add_op = next(op for op in op_db if op.name == "add")
    self.assertTrue(op_testing._supports_out(add_op))

    foreach_abs_op = op_testing._get_op("_foreach_abs")
    self.assertFalse(op_testing._supports_out(foreach_abs_op))

  def test_find_cast_pairs(self):
    # Distinct dtypes with both allowed upcast (int32 -> float32) and illegal downcast (float32 -> int32).
    pairs = op_testing.find_cast_pairs([torch.float32, torch.int32])
    self.assertEqual(pairs.allowed_pair, (torch.int32, torch.float32))
    self.assertEqual(pairs.illegal_pair, (torch.float32, torch.int32))

    # All pairs allowed (e.g. float32 <-> float64).
    pairs = op_testing.find_cast_pairs([torch.float32, torch.float64])
    self.assertEqual(pairs.allowed_pair, (torch.float32, torch.float64))
    self.assertIsNone(pairs.illegal_pair)

  def test_find_cast_pairs_duplicate_dtypes(self):
    # Duplicate entries of the same dtype should not yield identical pairs (e.g. float32 -> float32).
    pairs = op_testing.find_cast_pairs([torch.float32, torch.float32])
    self.assertIsNone(pairs.allowed_pair)
    self.assertIsNone(pairs.illegal_pair)

    # Duplicates mixed with other dtypes should yield distinct pairs.
    pairs = op_testing.find_cast_pairs(
        [torch.float32, torch.float32, torch.int32]
    )
    self.assertEqual(pairs.allowed_pair, (torch.int32, torch.float32))
    self.assertEqual(pairs.illegal_pair, (torch.float32, torch.int32))

  def test_find_cast_pairs_insufficient_dtypes(self):
    self.assertEqual(
        op_testing.find_cast_pairs([]),
        op_testing.CastPairs(illegal_pair=None, allowed_pair=None),
    )
    self.assertEqual(
        op_testing.find_cast_pairs([torch.float32]),
        op_testing.CastPairs(illegal_pair=None, allowed_pair=None),
    )

  @parameterized.parameters(
      ("_main",),
      ("torch_tpu",),
  )
  def test_load_golden_files_from_test_srcdir(self, workspace_name):
    with tempfile.TemporaryDirectory() as tmpdir:
      tmp_path = pathlib.Path(tmpdir)
      dummy_test_utils_path = (
          tmp_path / "site-packages" / "tests" / "test_utils.py"
      )
      dummy_test_utils_path.parent.mkdir(parents=True)

      test_srcdir = tmp_path / "runfiles"
      target_tests_dir = test_srcdir / workspace_name / "tests"
      target_tests_dir.mkdir(parents=True)

      prefix = op_testing._golden_file_prefix()
      golden_paths = [
          self._write_golden_file(target_tests_dir, f"{prefix}0.gz", [1.0]),
          self._write_golden_file(
              target_tests_dir,
              f"{prefix}{op_testing._GPU_GOLDEN_HOPPER_SUFFIX}0.gz",
              [2.0],
              test_case_name="test_fake_op_hopper",
          ),
      ]
      pin_data = goldens_pin.GoldenPathPinFile(
          version=1,
          gcs_bucket="torchtpu-goldens",
          goldens={
              path.name: goldens_pin.GoldenPath(
                  sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  gcs_path=f"ops_test/test/{path.name}",
              )
              for path in golden_paths
          },
      )
      # Pre-existing samples must be cleared by the load.
      golden_data = op_testing.GoldenGpuData()
      stale = torch.full((1,), -1.0)
      golden_data.add(
          "test_stale_op",
          op_testing.OpVariant.BASE,
          torch.float32,
          op_testing.OpInput(FakeSample("stale", stale, (), {})),
          op_testing.OpOutput(stale),
      )
      with (
          flagsaver.flagsaver(golden_data_base_dir=""),
          mock.patch.dict(os.environ, {"TEST_SRCDIR": str(test_srcdir)}),
          mock.patch.object(
              tests_test_utils, "__file__", str(dummy_test_utils_path)
          ),
          mock.patch.object(
              pathlib.Path, "cwd", return_value=tmp_path / "empty_cwd"
          ),
          mock.patch.object(op_testing, "_GOLDEN_GPU_DATA", golden_data),
          mock.patch.object(
              tests_test_utils.goldens_pin,
              "parse_goldens_pin",
              return_value=pin_data,
          ),
      ):
        op_testing._load_golden_files()

      def loaded_values(test_case_name: str) -> list[float]:
        samples = golden_data.get_samples(
            test_case_name, op_testing.OpVariant.BASE, torch.float32
        )
        return [op_output.output_value.item() for _, op_output in samples]

      self.assertEqual(loaded_values("test_fake_op"), [1.0])
      self.assertEqual(loaded_values("test_fake_op_hopper"), [2.0])
      self.assertEqual(loaded_values("test_stale_op"), [])

  def test_load_golden_files_candidate_dirs(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      tmp_path = pathlib.Path(tmpdir)
      dummy_test_utils_path = (
          tmp_path / "site-packages" / "tests" / "test_utils.py"
      )
      dummy_test_utils_path.parent.mkdir(parents=True)

      test_srcdir = tmp_path / "runfiles"

      with (
          flagsaver.flagsaver(golden_data_base_dir=""),
          mock.patch.dict(os.environ, {"TEST_SRCDIR": str(test_srcdir)}),
          mock.patch.object(
              tests_test_utils, "__file__", str(dummy_test_utils_path)
          ),
          mock.patch.object(
              pathlib.Path, "cwd", return_value=tmp_path / "empty_cwd"
          ),
      ):
        candidate_dirs = [
            str(d)
            for d in tests_test_utils.goldens_candidate_local_dirs(
                base_dir=op_testing._GOLDEN_DATA_BASE_DIR.value
            )
        ]
        self.assertIn(str(test_srcdir / "_main" / "tests"), candidate_dirs)
        self.assertIn(str(test_srcdir / "torch_tpu" / "tests"), candidate_dirs)
        self.assertNotIn("google3", "".join(candidate_dirs))

  def test_do_test_op_skips_when_all_dtypes_excluded(self):
    op = op_testing._get_op("abs")
    all_dtypes = tuple(
        dict.fromkeys((*op_testing.ALL_NUMERIC_DTYPES, *op.dtypes))
    )
    with self.assertRaises(  # ASSERT_RAISES_OK=Testing framework skip error.
        unittest.case.SkipTest
    ) as cm:
      self.do_test_op(
          "abs",
          exclude_dtypes=all_dtypes,
      )
    self.assertIn("All dtypes excluded for abs", str(cm.exception))

  def test_do_test_op_fails_when_zero_subtests_executed(self):
    with mock.patch.object(
        self, "_get_golden_input_output_pairs", return_value=[]
    ):
      with self.assertRaises(  # ASSERT_RAISES_OK=Testing zero subtest failure.
          self.failureException
      ) as cm:
        self.do_test_op("abs")
      self.assertIn("executed 0 subtests for golden_device", str(cm.exception))

  def test_dump_dynamism_coverage_smoke(self):
    op = op_testing._get_op("abs")
    all_dtypes = tuple(
        dict.fromkeys((*op_testing.ALL_NUMERIC_DTYPES, *op.dtypes))
    )
    with (
        tempfile.TemporaryDirectory() as tmpdir,
        mock.patch.dict(
            os.environ,
            {"TEST_UNDECLARED_OUTPUTS_DIR": tmpdir, "TEST_SHARD_INDEX": "0"},
        ),
        mock.patch.object(op_testing, "_DYNAMISM_COVERAGE", []),
        flagsaver.flagsaver(check_dynamism=True, dump_dynamism_coverage=True),
    ):
      with self.assertRaises(  # ASSERT_RAISES_OK=Testing coverage skip path.
          unittest.case.SkipTest
      ):
        self.do_test_op("abs", exclude_dtypes=all_dtypes)
      op_testing.tear_down_test_module()
      output_file = pathlib.Path(tmpdir) / "dynamism_coverage00.jsonl"
      self.assertTrue(output_file.exists())
      lines = output_file.read_text().splitlines()
      self.assertLen(lines, 1)
      record = json.loads(lines[0])
      self.assertEqual(record["op_name"], "abs")
      self.assertEqual(record["subtests_run"], 0)
      self.assertEqual(record["plans"], [])
      self.assertNotEmpty(record["skips"])

  def test_dump_op_coverage_all_dtypes_excluded(self):
    op = op_testing._get_op("abs")
    all_dtypes = tuple(
        dict.fromkeys((*op_testing.ALL_NUMERIC_DTYPES, *op.dtypes))
    )
    with (
        tempfile.TemporaryDirectory() as tmpdir,
        mock.patch.dict(
            os.environ,
            {"TEST_UNDECLARED_OUTPUTS_DIR": tmpdir, "TEST_SHARD_INDEX": "0"},
        ),
        mock.patch.object(op_testing, "_OP_COVERAGE", []),
        flagsaver.flagsaver(dump_op_coverage=True),
    ):
      with self.assertRaises(  # ASSERT_RAISES_OK=Testing coverage skip path.
          unittest.case.SkipTest
      ):
        self.do_test_op("abs", exclude_dtypes=all_dtypes)
      op_testing.tear_down_test_module()
      output_file = pathlib.Path(tmpdir) / "op_coverage00.jsonl"
      self.assertTrue(output_file.exists())
      record = json.loads(output_file.read_text().splitlines()[0])
      self.assertEqual(record["op_name"], "abs")
      self.assertEqual(record["mode"], "eager")
      self.assertIn("All dtypes excluded", record["op_skip_reason"])
      self.assertEqual(record["skip_categories"], {"all_dtypes_excluded": 1})
      self.assertTrue(record["dtypes"]["float32"]["excluded"])

  @contextlib.contextmanager
  def _isolated_test_result(self) -> Iterator[unittest.TestResult]:
    """Isolates subTest skips and failures into a fresh `TestResult`."""
    dummy_result = unittest.TestResult()
    orig_outcome = self._outcome
    self._outcome = unittest.case._Outcome(dummy_result)  # pylint: disable=protected-access
    try:
      yield dummy_result
    finally:
      self._outcome = orig_outcome

  def test_dump_op_coverage_records_dtype_outcomes(self):
    sample_in = op_testing.OpInput(
        FakeSample("s0", torch.tensor([1.0]), (), {})
    )
    ok_pair = (sample_in, op_testing.OpOutput(torch.tensor([1.0])))
    err_pair = (sample_in, op_testing.OpOutput(RuntimeError("unsupported")))

    def fake_pairs(op, dtype, variant, **kwargs):
      del op, variant, kwargs
      if dtype == torch.bool:
        return [err_pair]
      return [ok_pair]

    def fake_run_on_tpu(
        subtest_name, op, variant, dtype, *, golden_input, **kwargs
    ):
      del subtest_name, op, variant, kwargs
      if dtype == torch.bool:
        return RuntimeError("unsupported"), golden_input
      if dtype == torch.float16:
        return torch.tensor([999.0]), golden_input
      return torch.tensor([1.0]), golden_input

    self.set_accuracy_overrides(tpu_gpu_overrides={}, grad_gpu_overrides={})
    with (
        tempfile.TemporaryDirectory() as tmpdir,
        mock.patch.dict(
            os.environ,
            {"TEST_UNDECLARED_OUTPUTS_DIR": tmpdir, "TEST_SHARD_INDEX": "0"},
        ),
        mock.patch.object(op_testing, "_OP_COVERAGE", []),
        mock.patch.object(
            self, "_get_golden_input_output_pairs", side_effect=fake_pairs
        ),
        # op_testing_test runs without libtpu, so torch.device("tpu") is
        # unavailable; stub _run_on_tpu while exercising _sub_test() directly.
        mock.patch.object(self, "_run_on_tpu", side_effect=fake_run_on_tpu),
        flagsaver.flagsaver(dump_op_coverage=True),
    ):
      # Run do_test_op directly; isolate subTest failures via a dummy result so
      # the outer test doesn't fail on the intentional float16 mismatch.
      with self._isolated_test_result():
        excluded = (
            torch.complex64,
            torch.float64,
            torch.bfloat16,
            torch.uint8,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
        )
        self.do_test_op(
            "abs",
            exclude_dtypes=excluded,
            exclude_inplace_dtypes=excluded,
            check_out_variant=False,
        )
      op_testing.tear_down_test_module()
      record = json.loads(
          (pathlib.Path(tmpdir) / "op_coverage00.jsonl")
          .read_text()
          .splitlines()[0]
      )
      self.assertEqual(record["op_name"], "abs")
      self.assertEqual(record["mode"], "eager")
      self.assertEqual(record["subtests_passed"], 2)
      self.assertEqual(record["subtests_failure_parity"], 2)
      self.assertEqual(record["subtests_failed"], 2)
      self.assertEqual(record["dtypes"]["float32"]["passed"], 2)
      self.assertEqual(record["dtypes"]["bool"]["failure_parity"], 2)
      self.assertEqual(record["dtypes"]["float16"]["failed"], 2)
      self.assertTrue(record["dtypes"]["complex64"]["excluded"])
      self.assertTrue(record["dtypes"]["complex64"]["excluded_inplace"])

  def test_dump_op_coverage_out_cast_failure_does_not_fail_input_dtype(self):
    self.set_accuracy_overrides(tpu_gpu_overrides={}, grad_gpu_overrides={})
    # A fake float32 -> float64 out-cast golden that no correct abs() result
    # matches, so that the out-cast subtest genuinely fails.
    golden_data = op_testing.GoldenGpuData()
    golden_data.add(
        self._testMethodName,
        op_testing.OpVariant.OUT,
        torch.float32,
        op_testing.OpInput(FakeSample("s0", torch.tensor([1.0]), (), {})),
        op_testing.OpOutput(torch.tensor([999.0], dtype=torch.float64)),
        out_dtype_override=torch.float64,
    )
    self._op_coverage = op_testing.OpCoverage(
        test_name=self._testMethodName,
        op_name="abs",
        aten_name="abs",
        mode="eager",
    )
    try:
      with (
          mock.patch.object(op_testing, "_GOLDEN_GPU_DATA", golden_data),
          self._isolated_test_result() as dummy_result,
      ):
        self._test_torch_tpu_vs_golden(
            op_testing._get_op("abs"),
            torch.float32,
            op_testing.OpVariant.OUT,
            compute_grad=False,
            use_compiled=False,
            check_value=None,
            check_dtype=True,
            check_device=True,
            check_op_failures=True,
            skip_output_indices=(),
            skip_if=None,
            max_samples_per_op_dtype=1,
            out_dtype_override=torch.float64,
        )
    finally:
      coverage = self._op_coverage
      self._op_coverage = None
    self.assertLen(dummy_result.errors + dummy_result.failures, 1)
    self.assertEqual(coverage.subtests_failed, 1)
    self.assertEqual(coverage.dtypes["float32"].failed, 0)

  def _run_unimplemented_abs_test(
      self, *, dump_op_coverage: bool
  ) -> tuple[unittest.TestResult, list[dict[str, Any]], bool]:
    """Runs an @unimplemented_on_tpu abs test.

    Args:
      dump_op_coverage: The value of --dump_op_coverage for the run.

    Returns:
      The test result, the op coverage records of the run, and whether the
      test method ran.
    """
    ran = []

    # Defined locally so that the test loader doesn't collect it.
    class UnimplementedAbsTest(op_testing.OpInfoTestBase):

      @op_testing.unimplemented_on_tpu("abs is not implemented")
      def test_abs(self):
        ran.append(True)
        self.do_test_op("abs", exclude_dtypes=(torch.complex64,))

    start = len(op_testing._OP_COVERAGE)
    self.addCleanup(op_testing._OP_COVERAGE.__delitem__, slice(start, None))
    result = unittest.TestResult()
    with flagsaver.flagsaver(dump_op_coverage=dump_op_coverage):
      UnimplementedAbsTest("test_abs").run(result)
    records = [r.to_json() for r in op_testing._OP_COVERAGE[start:]]
    return result, records, bool(ran)

  def test_dump_op_coverage_records_unimplemented_op(self):
    result, records, ran = self._run_unimplemented_abs_test(
        dump_op_coverage=True
    )

    self.assertTrue(ran)
    self.assertEmpty(result.errors + result.failures)
    self.assertEqual(
        [reason for _, reason in result.skipped],
        ["Unimplemented on TPU: abs is not implemented"],
    )
    self.assertLen(records, 1)
    record = records[0]
    self.assertEqual(record["test_name"], "test_abs")
    self.assertEqual(record["op_name"], "abs")
    self.assertEqual(record["mode"], "eager")
    self.assertEqual(
        record["op_skip_reason"], "Unimplemented on TPU: abs is not implemented"
    )
    self.assertEqual(record["skip_categories"], {"unimplemented_on_tpu": 1})
    self.assertEqual(
        (record["subtests_passed"], record["subtests_failed"]), (0, 0)
    )
    self.assertTrue(record["dtypes"]["complex64"]["excluded"])
    self.assertFalse(record["dtypes"]["float32"]["excluded"])
    self.assertEqual(record["dtypes"]["float32"]["passed"], 0)

  def test_unimplemented_op_without_dump_op_coverage_skips_in_set_up(self):
    result, records, ran = self._run_unimplemented_abs_test(
        dump_op_coverage=False
    )

    self.assertFalse(ran)
    self.assertEmpty(result.errors + result.failures)
    self.assertEqual(
        [reason for _, reason in result.skipped],
        ["Unimplemented on TPU: abs is not implemented"],
    )
    self.assertEmpty(records)

  def test_dump_op_coverage_compiled_deny_listed(self):
    self.set_accuracy_overrides(tpu_gpu_overrides={}, grad_gpu_overrides={})
    sample_in = op_testing.OpInput(
        FakeSample("s0", torch.tensor([1.0]), (), {})
    )
    ok_pair = (sample_in, op_testing.OpOutput(torch.tensor([1.0])))
    exclude = tuple(
        d for d in op_testing.UNQUANTIZED_NUMERIC_DTYPES if d != torch.float32
    )

    def fake_run_on_tpu(
        subtest_name, op, variant, dtype, *, golden_input, **kwargs
    ):
      del subtest_name, op, variant, dtype, kwargs
      return RuntimeError("expected compiled failure"), golden_input

    with (
        tempfile.TemporaryDirectory() as tmpdir,
        mock.patch.dict(
            os.environ,
            {"TEST_UNDECLARED_OUTPUTS_DIR": tmpdir, "TEST_SHARD_INDEX": "0"},
        ),
        mock.patch.object(op_testing, "_OP_COVERAGE", []),
        mock.patch.object(
            op_testing, "_COMPILED_DENY_LIST", frozenset({"randn"})
        ),
        mock.patch.object(
            self,
            "_get_golden_input_output_pairs",
            return_value=[ok_pair],
            autospec=True,
        ),
        # op_testing_test runs without libtpu, so stub _run_on_tpu to simulate a
        # failing compiled run on a deny-listed op.
        mock.patch.object(
            self, "_run_on_tpu", side_effect=fake_run_on_tpu, autospec=True
        ),
        flagsaver.flagsaver(dump_op_coverage=True, use_compiled=True),
    ):
      with self._isolated_test_result() as dummy_result:
        self.do_test_op(
            "randn", exclude_dtypes=exclude, check_out_variant=False
        )
      op_testing.tear_down_test_module()
      self.assertEmpty(dummy_result.errors + dummy_result.failures)
      record = json.loads(
          (pathlib.Path(tmpdir) / "op_coverage00.jsonl")
          .read_text()
          .splitlines()[0]
      )
      self.assertEqual(record["op_name"], "randn")
      self.assertEqual(record["mode"], "compiled")
      self.assertEqual(record["subtests_passed"], 0)
      self.assertGreater(record["subtests_skipped"], 0)
      self.assertGreater(record["skip_categories"]["compiled_deny_listed"], 0)

  def test_compiled_deny_list_expected_failure_passes_and_short_circuits(self):
    self.set_accuracy_overrides(tpu_gpu_overrides={}, grad_gpu_overrides={})
    sample0 = op_testing.OpInput(FakeSample("s0", torch.tensor([1.0]), (), {}))
    sample1 = op_testing.OpInput(FakeSample("s1", torch.tensor([2.0]), (), {}))
    pairs = [
        (sample0, op_testing.OpOutput(torch.tensor([1.0]))),
        (sample1, op_testing.OpOutput(torch.tensor([2.0]))),
    ]
    exclude = tuple(
        d
        for d in op_testing.UNQUANTIZED_NUMERIC_DTYPES
        if d not in (torch.float32, torch.float16)
    )
    calls = []

    def fake_run_on_tpu(
        subtest_name, op, variant, dtype, *, golden_input, **kwargs
    ):
      del subtest_name, op, kwargs
      calls.append((variant, dtype, golden_input.name))
      return RuntimeError("compiled failure"), golden_input

    with (
        mock.patch.object(
            op_testing, "_COMPILED_DENY_LIST", frozenset({"abs"})
        ),
        mock.patch.object(
            self,
            "_get_golden_input_output_pairs",
            return_value=pairs,
            autospec=True,
        ),
        mock.patch.object(
            self, "_run_on_tpu", side_effect=fake_run_on_tpu, autospec=True
        ),
        flagsaver.flagsaver(use_compiled=True),
        self._isolated_test_result() as dummy_result,
    ):
      self.do_test_op("abs", exclude_dtypes=exclude)
    self.assertEmpty(dummy_result.errors + dummy_result.failures)
    # Short-circuits after the first failure across samples, dtypes, and
    # variants sharing the same deny-list key.
    self.assertLen(calls, 1)

  @parameterized.named_parameters(
      dict(
          testcase_name="op_entry",
          deny_list_entry="abs",
          check_out_variant=False,
      ),
      dict(
          testcase_name="out_only_entry",
          deny_list_entry="abs.out",
          check_out_variant=True,
      ),
  )
  def test_compiled_deny_list_unexpected_pass_fails(
      self, deny_list_entry, check_out_variant
  ):
    self.set_accuracy_overrides(tpu_gpu_overrides={}, grad_gpu_overrides={})
    sample_in = op_testing.OpInput(
        FakeSample("s0", torch.tensor([1.0]), (), {})
    )
    ok_pair = (sample_in, op_testing.OpOutput(torch.tensor([1.0])))
    exclude = tuple(
        d for d in op_testing.UNQUANTIZED_NUMERIC_DTYPES if d != torch.float32
    )

    with (
        mock.patch.object(
            op_testing, "_COMPILED_DENY_LIST", frozenset({deny_list_entry})
        ),
        mock.patch.object(
            self,
            "_get_golden_input_output_pairs",
            return_value=[ok_pair],
            autospec=True,
        ),
        mock.patch.object(
            self,
            "_run_on_tpu",
            side_effect=lambda *args, golden_input, **kwargs: (
                torch.tensor([1.0]),
                golden_input,
            ),
            autospec=True,
        ),
        flagsaver.flagsaver(use_compiled=True),
    ):
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Testing xpass failure.
          self.failureException,
          rf"'{re.escape(deny_list_entry)}' in _COMPILED_DENY_LIST passed all"
          r" tested compiled subtests.*Remove the entry from"
          r" _COMPILED_DENY_LIST",
      ):
        self.do_test_op(
            "abs",
            exclude_dtypes=exclude,
            exclude_inplace_dtypes=exclude,
            check_out_variant=check_out_variant,
        )

  @parameterized.named_parameters(
      dict(
          testcase_name="filtered_dtypes",
          deny_list_entry="abs",
          check_out_variant=False,
          flags_kwargs={"use_compiled": True, "dtypes": ["float32"]},
      ),
      dict(
          testcase_name="compute_grad_out_only",
          deny_list_entry="abs.out",
          check_out_variant=True,
          flags_kwargs={"use_compiled": True, "compute_grad": True},
      ),
  )
  def test_compiled_deny_list_skips_xpass_check(
      self, deny_list_entry, check_out_variant, flags_kwargs
  ):
    self.set_accuracy_overrides(tpu_gpu_overrides={}, grad_gpu_overrides={})
    sample_in = op_testing.OpInput(
        FakeSample("s0", torch.tensor([1.0]), (), {})
    )
    ok_pair = (sample_in, op_testing.OpOutput(torch.tensor([1.0])))
    exclude = tuple(
        d for d in op_testing.UNQUANTIZED_NUMERIC_DTYPES if d != torch.float32
    )

    with (
        mock.patch.object(
            op_testing, "_COMPILED_DENY_LIST", frozenset({deny_list_entry})
        ),
        mock.patch.object(
            self,
            "_get_golden_input_output_pairs",
            return_value=[ok_pair],
            autospec=True,
        ),
        mock.patch.object(
            self,
            "_run_on_tpu",
            side_effect=lambda *args, golden_input, **kwargs: (
                torch.tensor([1.0]),
                golden_input,
            ),
            autospec=True,
        ),
        flagsaver.flagsaver(**flags_kwargs),
    ):
      self.do_test_op(
          "abs",
          exclude_dtypes=exclude,
          exclude_inplace_dtypes=exclude,
          check_out_variant=check_out_variant,
      )

  def test_compiled_deny_list_out_only_does_not_mask_base_failures(self):
    self.set_accuracy_overrides(tpu_gpu_overrides={}, grad_gpu_overrides={})
    sample_in = op_testing.OpInput(
        FakeSample("s0", torch.tensor([1.0]), (), {})
    )
    ok_pair = (sample_in, op_testing.OpOutput(torch.tensor([1.0])))
    exclude = tuple(
        d for d in op_testing.UNQUANTIZED_NUMERIC_DTYPES if d != torch.float32
    )

    def fake_run_on_tpu(
        subtest_name, op, variant, dtype, *, golden_input, **kwargs
    ):
      del subtest_name, op, dtype, kwargs
      if variant == op_testing.OpVariant.BASE:
        return RuntimeError("base regression"), golden_input
      if variant == op_testing.OpVariant.OUT:
        return RuntimeError("expected out failure"), golden_input
      return torch.tensor([1.0]), golden_input

    with (
        mock.patch.object(
            op_testing, "_COMPILED_DENY_LIST", frozenset({"abs.out"})
        ),
        mock.patch.object(
            self,
            "_get_golden_input_output_pairs",
            return_value=[ok_pair],
            autospec=True,
        ),
        mock.patch.object(
            self, "_run_on_tpu", side_effect=fake_run_on_tpu, autospec=True
        ),
        flagsaver.flagsaver(use_compiled=True),
        self._isolated_test_result() as dummy_result,
    ):
      self.do_test_op(
          "abs", exclude_dtypes=exclude, exclude_inplace_dtypes=exclude
      )
    # BASE failed loudly while OUT's expected failure did not add a failure.
    self.assertLen(dummy_result.failures, 1)
    self.assertEmpty(dummy_result.errors)
    self.assertIn("base regression", dummy_result.failures[0][1])

  def test_dump_op_coverage_writes_empty_shard_file(self):
    with (
        tempfile.TemporaryDirectory() as tmpdir,
        mock.patch.dict(
            os.environ,
            {"TEST_UNDECLARED_OUTPUTS_DIR": tmpdir, "TEST_SHARD_INDEX": "0"},
        ),
        mock.patch.object(op_testing, "_OP_COVERAGE", []),
        flagsaver.flagsaver(dump_op_coverage=True),
    ):
      op_testing.tear_down_test_module()
      output_file = pathlib.Path(tmpdir) / "op_coverage00.jsonl"
      self.assertTrue(output_file.exists())
      self.assertEqual(output_file.read_text(), "")

  def test_dump_op_coverage_check_grad_false_records_op_metadata(self):
    with (
        tempfile.TemporaryDirectory() as tmpdir,
        mock.patch.dict(
            os.environ,
            {"TEST_UNDECLARED_OUTPUTS_DIR": tmpdir, "TEST_SHARD_INDEX": "0"},
        ),
        mock.patch.object(op_testing, "_OP_COVERAGE", []),
        flagsaver.flagsaver(compute_grad=True, dump_op_coverage=True),
    ):
      with self.assertRaises(  # ASSERT_RAISES_OK=Testing coverage skip path.
          unittest.case.SkipTest
      ):
        self.do_test_op("abs", check_grad=False)
      op_testing.tear_down_test_module()
      record = json.loads(
          (pathlib.Path(tmpdir) / "op_coverage00.jsonl")
          .read_text()
          .splitlines()[0]
      )
      self.assertEqual(record["op_name"], "abs")
      self.assertEqual(record["aten_name"], "abs")
      self.assertEqual(record["mode"], "grad")
      self.assertFalse(record["check_grad"])
      self.assertTrue(record["supports_out"])
      self.assertTrue(record["supports_inplace"])
      self.assertIn("check_grad is False", record["op_skip_reason"])
      self.assertEqual(record["skip_categories"], {"no_grad": 1})

  @parameterized.parameters(
      (256, 8),  # Aligned: M=256, K_log=8 (K=256)
      (64, 4),  # Unaligned M < 128
      (1, 4),  # Edge case: M=1
      (128, 2),  # Unaligned K_log < 4
      (32, 2),  # Both unaligned
  )
  def test_swizzle_unswizzle_scale_roundtrip(self, m, k_logical):
    # LHS scale: [M, K_logical]
    lhs_scale = torch.randn(m, k_logical, dtype=torch.float32)
    lhs_swizzled = op_testing._swizzle_lhs_scale(lhs_scale)
    m_blocks = (m + 127) // 128
    k_blocks = (k_logical + 3) // 4
    self.assertEqual(lhs_swizzled.numel(), m_blocks * 128 * k_blocks * 4)
    lhs_restored = op_testing._unswizzle_lhs_scale(lhs_swizzled, m, k_logical)
    test_utils.assert_close(lhs_restored, lhs_scale)

    # RHS scale: [K_logical, N]
    n = m
    rhs_scale = torch.randn(k_logical, n, dtype=torch.float32)
    rhs_swizzled = op_testing._swizzle_rhs_scale(rhs_scale)
    n_blocks = (n + 127) // 128
    self.assertEqual(rhs_swizzled.numel(), n_blocks * 128 * k_blocks * 4)
    rhs_restored = op_testing._unswizzle_rhs_scale(rhs_swizzled, k_logical, n)
    test_utils.assert_close(rhs_restored, rhs_scale)

  @parameterized.named_parameters(
      ("sm90", 9, op_testing.GPU_SM90),
      ("sm100", 10, op_testing.GPU_SM100),
  )
  def test_golden_target_gpu_arch(self, major, expected_target):
    mock_prop = mock.MagicMock(major=major)
    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True),
        mock.patch.object(
            torch.cuda, "get_device_properties", return_value=mock_prop
        ),
    ):
      self.assertEqual(op_testing.golden_target_gpu_arch(), expected_target)

  @parameterized.named_parameters(
      ("no_cuda", False, 0, "CUDA is not available"),
      (
          "unsupported_major_11",
          True,
          11,
          "Unsupported GPU compute capability 11",
      ),
  )
  def test_golden_target_gpu_arch_error(
      self, cuda_available, major, error_regex
  ):
    mock_prop = mock.MagicMock(major=major)
    with (
        mock.patch.object(
            torch.cuda, "is_available", return_value=cuda_available
        ),
        mock.patch.object(
            torch.cuda, "get_device_properties", return_value=mock_prop
        ),
    ):
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Testing GPU arch validation error.
          RuntimeError, error_regex
      ):
        op_testing.golden_target_gpu_arch()

  @parameterized.named_parameters(
      ("sm90", op_testing.GPU_SM90, "ops_test_gpu_golden_hopper2.gz"),
      ("sm100", op_testing.GPU_SM100, "ops_test_gpu_golden2.gz"),
  )
  def test_golden_file_basename(self, target_gpu, expected_name):
    with mock.patch.object(
        op_testing,
        "golden_target_gpu_arch",
        return_value=target_gpu,
    ):
      self.assertEqual(op_testing._golden_file_basename(2), expected_name)

  def _run_golden_arch_test(
      self, method_name: str
  ) -> tuple[Sequence[str], unittest.TestResult]:
    """Runs one method of a test class using record_gpu_goldens_on."""
    ran = []

    class GoldenArchTest(op_testing.OpInfoTestBase):

      @op_testing.record_gpu_goldens_on(op_testing.GPU_SM90)
      def test_tagged(self):
        ran.append(self._testMethodName)

      def test_untagged(self):
        ran.append(self._testMethodName)

    result = unittest.TestResult()
    GoldenArchTest(method_name).run(result)
    self.assertEmpty(result.errors)
    self.assertEmpty(result.failures)
    return ran, result

  @parameterized.named_parameters(
      ("tagged_on_hopper", "test_tagged", op_testing.GPU_SM90, True),
      ("tagged_on_blackwell", "test_tagged", op_testing.GPU_SM100, False),
      ("untagged_on_hopper", "test_untagged", op_testing.GPU_SM90, False),
      ("untagged_on_blackwell", "test_untagged", op_testing.GPU_SM100, True),
  )
  def test_record_gpu_goldens_on_gen_mode(
      self, method_name, current_arch, expect_run
  ):
    with (
        flagsaver.flagsaver(test_mode=op_testing.TestMode.GEN_GPU_GOLDEN),
        mock.patch.object(
            op_testing, "golden_target_gpu_arch", return_value=current_arch
        ),
    ):
      ran, result = self._run_golden_arch_test(method_name)
    self.assertEqual(ran, [method_name] if expect_run else [])
    self.assertLen(result.skipped, 0 if expect_run else 1)

  @parameterized.parameters("test_tagged", "test_untagged")
  def test_record_gpu_goldens_on_other_modes(self, method_name):
    # Outside gen_gpu_golden mode, the GPU is never queried and every test runs.
    with (
        flagsaver.flagsaver(test_mode=op_testing.TestMode.TORCH_TPU_VS_GPU),
        mock.patch.object(
            op_testing,
            "golden_target_gpu_arch",
            side_effect=AssertionError("unexpected GPU query"),
        ),
    ):
      ran, result = self._run_golden_arch_test(method_name)
    self.assertEqual(ran, [method_name])
    self.assertEmpty(result.skipped)

  def test_record_gpu_goldens_on_tags_method_in_place(self):
    def test_method(self):
      del self

    decorated = op_testing.record_gpu_goldens_on(op_testing.GPU_SM90)(
        test_method
    )
    self.assertIs(decorated, test_method)
    self.assertEqual(
        getattr(decorated, op_testing._GPU_GOLDEN_ARCH_ATTR),
        op_testing.GPU_SM90,
    )

  def _write_golden_file(
      self,
      directory: pathlib.Path,
      name: str,
      values: Sequence[float],
      test_case_name: str = "test_fake_op",
  ) -> pathlib.Path:
    """Writes a golden file holding one sample per entry in `values`."""
    golden_data = op_testing.GoldenGpuData()
    for value in values:
      tensor = torch.full((1,), value)
      golden_data.add(
          test_case_name,
          op_testing.OpVariant.BASE,
          torch.float32,
          op_testing.OpInput(FakeSample(f"s{value}", tensor, (), {})),
          op_testing.OpOutput(tensor),
      )
    path = directory / name
    with gzip.open(path, "wb") as f:
      f.write(
          plistlib.dumps(
              golden_data.to_plistlib_pytree(), fmt=plistlib.FMT_BINARY
          )
      )
    return path

  def _load_goldens_from(
      self,
      directory: pathlib.Path,
      test_case_name: str = "test_fake_op",
  ) -> Sequence[float]:
    """Pins and loads the goldens in `directory`; returns one key's values."""
    pin_data = goldens_pin.GoldenPathPinFile(
        version=1,
        gcs_bucket="torchtpu-goldens",
        goldens={
            name: goldens_pin.GoldenPath(
                sha256=hashlib.sha256(
                    (directory / name).read_bytes()
                ).hexdigest(),
                gcs_path=f"ops_test/test/{name}",
            )
            for name in (path.name for path in directory.glob("*.gz"))
        },
    )
    golden_data = op_testing.GoldenGpuData()
    with (
        flagsaver.flagsaver(golden_data_base_dir=str(directory)),
        mock.patch.object(op_testing, "_GOLDEN_GPU_DATA", golden_data),
        mock.patch.object(
            tests_test_utils.goldens_pin,
            "parse_goldens_pin",
            return_value=pin_data,
        ),
    ):
      op_testing._load_golden_files()
    samples = golden_data.get_samples(
        test_case_name, op_testing.OpVariant.BASE, torch.float32
    )
    return [op_output.output_value.item() for _, op_output in samples]

  def test_load_golden_files_unions_both_architectures(self):
    with tempfile.TemporaryDirectory() as tmp:
      directory = pathlib.Path(tmp)
      self._write_golden_file(directory, "ops_test_gpu_golden0.gz", [1.0])
      self._write_golden_file(directory, "ops_test_gpu_golden1.gz", [2.0])
      self._write_golden_file(
          directory,
          "ops_test_gpu_golden_hopper0.gz",
          [3.0],
          test_case_name="test_fake_op_hopper",
      )

      self.assertEqual(self._load_goldens_from(directory), [1.0, 2.0])
      self.assertEqual(
          self._load_goldens_from(directory, "test_fake_op_hopper"), [3.0]
      )

  def test_load_golden_files_accepts_empty_hopper_file(self):
    with tempfile.TemporaryDirectory() as tmp:
      directory = pathlib.Path(tmp)
      self._write_golden_file(directory, "ops_test_gpu_golden0.gz", [1.0])
      self._write_golden_file(directory, "ops_test_gpu_golden_hopper0.gz", [])

      self.assertEqual(self._load_goldens_from(directory), [1.0])

  def test_load_golden_files_ignores_other_prefixes(self):
    with tempfile.TemporaryDirectory() as tmp:
      directory = pathlib.Path(tmp)
      self._write_golden_file(directory, "ops_test_gpu_golden0.gz", [1.0])
      self._write_golden_file(
          directory,
          "ops_test_gpu_golden_hopper0.gz",
          [2.0],
          test_case_name="test_fake_op_hopper",
      )
      self._write_golden_file(directory, "ops_test_gpu_golden_grad0.gz", [3.0])
      self._write_golden_file(
          directory, "ops_test_gpu_golden_grad_hopper0.gz", [4.0]
      )
      self._write_golden_file(
          directory, "ops_test_gpu_golden_compiled0.gz", [5.0]
      )

      self.assertEqual(self._load_goldens_from(directory), [1.0])
      self.assertEqual(
          self._load_goldens_from(directory, "test_fake_op_hopper"), [2.0]
      )

  def test_load_golden_files_rejects_cross_arch_shared_key(self):
    with tempfile.TemporaryDirectory() as tmp:
      directory = pathlib.Path(tmp)
      self._write_golden_file(directory, "ops_test_gpu_golden0.gz", [1.0])
      self._write_golden_file(
          directory, "ops_test_gpu_golden_hopper0.gz", [2.0]
      )

      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Testing duplicate golden keys error.
          ValueError,
          "ops_test_gpu_golden0.gz and ops_test_gpu_golden_hopper0.gz both"
          " hold",
      ):
        self._load_goldens_from(directory)

  def test_monolithic_fallback_when_per_test_case_dir_absent(self):
    with tempfile.TemporaryDirectory() as tmp:
      directory = pathlib.Path(tmp)
      self._write_golden_file(directory, "ops_test_gpu_golden0.gz", [42.0])

      self.assertEqual(self._load_goldens_from(directory), [42.0])
      self.assertEmpty(
          self._load_goldens_from(directory, test_case_name="test_nonexistent")
      )

  def test_lazy_load_from_per_test_case_dir(self):
    with tempfile.TemporaryDirectory() as tmp:
      directory = pathlib.Path(tmp)
      per_test_case_dir = directory / "ops_test_gpu_golden_per_test_case"
      per_test_case_dir.mkdir()

      golden_writer = op_testing.GoldenGpuData()
      tensor = torch.full((1,), 84.0)
      golden_writer.add(
          "test_fake_lazy_op",
          op_testing.OpVariant.BASE,
          torch.float32,
          op_testing.OpInput(FakeSample("s84", tensor, (), {})),
          op_testing.OpOutput(tensor),
      )
      all_trees = golden_writer.to_plistlib_pytree()
      op_tree = all_trees["test_fake_lazy_op"]

      with open(per_test_case_dir / "test_fake_lazy_op.plist", "wb") as f:
        plistlib.dump(op_tree, f, fmt=plistlib.FMT_BINARY)

      golden_data = op_testing.GoldenGpuData()
      with (
          flagsaver.flagsaver(golden_data_base_dir=str(directory)),
          mock.patch.object(op_testing, "_GOLDEN_GPU_DATA", golden_data),
      ):
        samples = golden_data.get_samples(
            "test_fake_lazy_op", op_testing.OpVariant.BASE, torch.float32
        )
        self.assertLen(samples, 1)
        self.assertEqual(samples[0][1].output_value.item(), 84.0)

        empty_samples = golden_data.get_samples(
            "test_nonexistent_op", op_testing.OpVariant.BASE, torch.float32
        )
        self.assertEmpty(empty_samples)

  def test_dynamo_cache_limit_disabled_across_subtests(self):
    self.assertTrue(
        torch._dynamo.config.fail_on_recompile_limit_hit  # pylint: disable=protected-access
    )
    cnt = torch._dynamo.testing.CompileCounter()  # pylint: disable=protected-access
    compiled_fn = torch.compile(lambda x: x + 1, backend=cnt, dynamic=False)

    num_subtests = _DEFAULT_DYNAMO_RECOMPILE_LIMIT + 4
    # With fail_on_recompile_limit_hit=True, we are checking that calling
    # compiled_fn across more subtests than the default recompile limit does
    # not raise an exception.
    for i in range(1, num_subtests + 1):
      with self.subTest(i=i):
        compiled_fn(torch.ones(i))

    self.assertEqual(cnt.frame_count, num_subtests)

  def test_unimplemented_on_tpu_tags_function_in_place(self):
    def sample_bare(self):
      del self

    def sample_reason(self):
      del self

    decorated_bare = op_testing.unimplemented_on_tpu(sample_bare)
    self.assertIs(decorated_bare, sample_bare)
    self.assertTrue(
        getattr(decorated_bare, op_testing._UNIMPLEMENTED_ON_TPU_ATTR, None)
    )

    decorated_reason = op_testing.unimplemented_on_tpu("needs lowering")(
        sample_reason
    )
    self.assertIs(decorated_reason, sample_reason)
    self.assertEqual(
        getattr(decorated_reason, op_testing._UNIMPLEMENTED_ON_TPU_ATTR, None),
        "needs lowering",
    )

    with self.assertRaises(  # ASSERT_RAISES_OK=Testing framework decorator error.
        ValueError
    ):
      op_testing.unimplemented_on_tpu("")

  @parameterized.named_parameters(
      (
          "gen_gpu_golden_eager",
          op_testing.TestMode.GEN_GPU_GOLDEN,
          False,
          False,
          True,
      ),
      (
          "gen_gpu_golden_grad",
          op_testing.TestMode.GEN_GPU_GOLDEN,
          False,
          True,
          True,
      ),
      (
          "gen_gpu_golden_compiled",
          op_testing.TestMode.GEN_GPU_GOLDEN,
          True,
          False,
          True,
      ),
      (
          "torch_tpu_vs_gpu_eager",
          op_testing.TestMode.TORCH_TPU_VS_GPU,
          False,
          False,
          False,
      ),
      (
          "torch_tpu_vs_gpu_compiled",
          op_testing.TestMode.TORCH_TPU_VS_GPU,
          True,
          False,
          False,
      ),
      ("perf", op_testing.TestMode.PERF, False, False, False),
      (
          "dump_dtype_exclusions",
          op_testing.TestMode.DUMP_DTYPE_EXCLUSIONS,
          False,
          False,
          False,
      ),
  )
  def test_unimplemented_on_tpu_mode_gating(
      self, mode, use_compiled, compute_grad, expect_run
  ):
    ran = []

    class DummyUnimplementedTest(op_testing.OpInfoTestBase):

      @op_testing.unimplemented_on_tpu
      def test_bare(self):
        ran.append(self._testMethodName)

      @op_testing.unimplemented_on_tpu("custom reason")
      def test_with_reason(self):
        ran.append(self._testMethodName)

    with (
        flagsaver.flagsaver(
            test_mode=mode,
            use_compiled=use_compiled,
            compute_grad=compute_grad,
        ),
        mock.patch.object(
            op_testing,
            "golden_target_gpu_arch",
            return_value=op_testing.GPU_SM100,
        ),
    ):
      for method_name in ("test_bare", "test_with_reason"):
        result = unittest.TestResult()
        DummyUnimplementedTest(method_name).run(result)
        self.assertEmpty(result.errors)
        self.assertEmpty(result.failures)
        if expect_run:
          self.assertEmpty(result.skipped)
        else:
          self.assertLen(result.skipped, 1)

    if expect_run:
      self.assertEqual(ran, ["test_bare", "test_with_reason"])
    else:
      self.assertEmpty(ran)

  def test_unimplemented_on_tpu_does_not_corrupt_dtype_exclusions(self):
    class SharedOpTest(op_testing.OpInfoTestBase):

      def test_implemented(self):
        op_testing._record_gpu_dtype_exclusions(
            "shared_op",
            exclude_dtypes=(torch.float64,),
            exclude_inplace_dtypes=(),
        )

      @op_testing.unimplemented_on_tpu
      def test_unimplemented_variant(self):
        op_testing._record_gpu_dtype_exclusions(
            "shared_op",
            exclude_dtypes=(),
            exclude_inplace_dtypes=(),
        )

    exclusions: dict[str, dict[str, set[str]]] = {}
    with (
        flagsaver.flagsaver(
            test_mode=op_testing.TestMode.DUMP_DTYPE_EXCLUSIONS
        ),
        mock.patch.object(op_testing, "_DTYPE_EXCLUSIONS", exclusions),
    ):
      for method_name in ("test_implemented", "test_unimplemented_variant"):
        result = unittest.TestResult()
        SharedOpTest(method_name).run(result)
        self.assertEmpty(result.errors)
        self.assertEmpty(result.failures)

    self.assertEqual(
        exclusions["shared_op"]["exclude_dtypes"],
        {"torch.float64"},
    )

  def test_unimplemented_on_tpu_respects_gpu_arch_in_gen_mode(self):
    ran = []

    class ArchTaggedTest(op_testing.OpInfoTestBase):

      @op_testing.unimplemented_on_tpu
      def test_default_blackwell(self):
        ran.append(self._testMethodName)

      @op_testing.record_gpu_goldens_on(op_testing.GPU_SM90)
      @op_testing.unimplemented_on_tpu
      def test_hopper_tagged(self):
        ran.append(self._testMethodName)

    with (
        flagsaver.flagsaver(
            test_mode=op_testing.TestMode.GEN_GPU_GOLDEN,
            use_compiled=False,
        ),
        mock.patch.object(
            op_testing,
            "golden_target_gpu_arch",
            return_value=op_testing.GPU_SM90,
        ),
    ):
      for method_name in ("test_default_blackwell", "test_hopper_tagged"):
        result = unittest.TestResult()
        ArchTaggedTest(method_name).run(result)
        self.assertEmpty(result.errors)
        self.assertEmpty(result.failures)

    self.assertEqual(ran, ["test_hopper_tagged"])

  def test_min_torch_version_tags_function_in_place(self):
    def sample(self):
      del self

    decorated = op_testing.min_torch_version(
        (2, 16), require_attr="ops.aten.add.Tensor", reason="needs add"
    )(sample)
    self.assertIs(decorated, sample)
    self.assertIsNotNone(
        getattr(decorated, op_testing._MIN_TORCH_VERSION_ATTR, None)
    )

    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Testing framework decorator error.
        ValueError, "must not be empty"
    ):
      op_testing.min_torch_version(())

  @parameterized.named_parameters(
      ("gen_gpu_golden", op_testing.TestMode.GEN_GPU_GOLDEN, False),
      ("torch_tpu_vs_gpu", op_testing.TestMode.TORCH_TPU_VS_GPU, False),
      ("torch_tpu_vs_gpu_compiled", op_testing.TestMode.TORCH_TPU_VS_GPU, True),
      ("perf", op_testing.TestMode.PERF, False),
      (
          "dump_dtype_exclusions",
          op_testing.TestMode.DUMP_DTYPE_EXCLUSIONS,
          False,
      ),
  )
  def test_min_torch_version_mode_gating(self, mode, use_compiled):
    ran = []

    class DummyVersionedTest(op_testing.OpInfoTestBase):

      @op_testing.min_torch_version((2, 16))
      def test_requires_2_16(self):
        ran.append(self._testMethodName)

      @op_testing.min_torch_version(
          (2, 16), require_attr="ops.aten._missing_nightly_op"
      )
      def test_requires_missing_attr(self):
        ran.append(self._testMethodName)

      @op_testing.min_torch_version((2, 16), require_attr="nn.functional.relu")
      def test_requires_present_attr(self):
        ran.append(self._testMethodName)

      @op_testing.min_torch_version(
          (2, 16), require_opinfo=("cdist", "nonexistent_variant")
      )
      def test_requires_missing_opinfo_variant(self):
        ran.append(self._testMethodName)

      @op_testing.min_torch_version(
          (2, 16), require_opinfo=("cdist", "zero_norm")
      )
      def test_requires_present_opinfo_variant(self):
        ran.append(self._testMethodName)

    all_methods = (
        "test_requires_2_16",
        "test_requires_missing_attr",
        "test_requires_present_attr",
        "test_requires_missing_opinfo_variant",
        "test_requires_present_opinfo_variant",
    )
    with (
        flagsaver.flagsaver(test_mode=mode, use_compiled=use_compiled),
        mock.patch.object(
            op_testing,
            "golden_target_gpu_arch",
            return_value=op_testing.GPU_SM100,
            autospec=True,
        ),
    ):
      for torch_version, expected_ran in (
          ((2, 14), []),
          (
              (2, 16),
              [
                  "test_requires_2_16",
                  "test_requires_present_attr",
                  "test_requires_present_opinfo_variant",
              ],
          ),
      ):
        ran.clear()
        with mock.patch.object(
            test_utils,
            "get_torch_version",
            return_value=torch_version,
            autospec=True,
        ):
          for method_name in all_methods:
            result = unittest.TestResult()
            DummyVersionedTest(method_name).run(result)
            self.assertEmpty(result.errors)
            self.assertEmpty(result.failures)
            self.assertLen(result.skipped, int(method_name not in expected_ran))
        self.assertEqual(ran, expected_ran)

  def test_golden_partition_is_disjoint_complete_over_ops_test(self):
    all_names = op_testing._sorted_test_case_names(ops_test.TestOps)
    total_shards = 50
    num_parts = 4
    seen: list[str] = []
    bucket_sizes: list[int] = []
    for part in range(num_parts):
      spec = f"{part}/{num_parts}"
      for shard in range(total_shards):
        bucket = [
            name
            for idx, name in enumerate(all_names)
            if idx % total_shards == shard
            and op_testing._in_golden_partition(
                ops_test.TestOps, name, total_shards, spec
            )
        ]
        bucket_sizes.append(len(bucket))
        foreach_count = sum(n.startswith("test_foreach_") for n in bucket)
        self.assertLessEqual(foreach_count, 1)
        seen.extend(bucket)
    self.assertEqual(len(seen), len(all_names))
    self.assertEqual(set(seen), set(all_names))
    self.assertLessEqual(max(bucket_sizes) - min(bucket_sizes), 1)

  def test_golden_partition_invalid_spec_raises(self):
    for bad in ("0", "0/0", "4/4", "-1/4", "a/b", "1/2/3"):
      with self.assertRaises(ValueError):  # ASSERT_RAISES_OK=test harness check
        op_testing._parse_golden_partition(bad)

  def test_golden_partition_ignored_when_test_filter_set(self):
    ran = []

    class PartitionedTest(op_testing.OpInfoTestBase):

      def test_a(self):
        ran.append("test_a")

      def test_b(self):
        ran.append("test_b")

    with (
        flagsaver.flagsaver(
            test_mode=op_testing.TestMode.GEN_GPU_GOLDEN,
            golden_partition="0/2",
        ),
        mock.patch.dict(
            os.environ, {"TEST_TOTAL_SHARDS": "1", "TESTBRIDGE_TEST_ONLY": "*"}
        ),
        mock.patch.object(
            op_testing,
            "golden_target_gpu_arch",
            return_value=op_testing.GPU_SM100,
        ),
    ):
      for method_name in ("test_a", "test_b"):
        res = unittest.TestResult()
        PartitionedTest(method_name).run(res)
        self.assertEmpty(res.errors)
        self.assertEmpty(res.skipped)
    self.assertEqual(ran, ["test_a", "test_b"])

  def test_is_golden_compiler_failure(self):
    class InductorError(Exception):
      pass

    class BackendCompilerFailed(Exception):
      pass

    self.assertTrue(op_testing._is_golden_compiler_failure(InductorError("x")))
    self.assertTrue(
        op_testing._is_golden_compiler_failure(BackendCompilerFailed("x"))
    )
    self.assertTrue(
        op_testing._is_golden_compiler_failure(
            BackendCompilerFailed(
                "backend='inductor' raised:\n"
                "RuntimeError: expand: the requested shape has too few"
                " dimensions!"
            )
        )
    )
    self.assertTrue(
        op_testing._is_golden_compiler_failure(
            BackendCompilerFailed(
                "backend='inductor' raised:\n"
                "NotImplementedError: Casting from torch.float64 to"
                " torch.int4 is not supported"
            )
        )
    )
    self.assertTrue(
        op_testing._is_golden_compiler_failure(
            BackendCompilerFailed(
                "backend='inductor' raised:\n"
                'NotImplementedError: "fill_out" not implemented for'
                " 'Float4_e2m1fn_x2'"
            )
        )
    )
    self.assertFalse(
        op_testing._is_golden_compiler_failure(
            BackendCompilerFailed(
                "backend='inductor' raised:\n"
                "NotImplementedError: Subtraction, the `-` operator, with two"
                " bool tensors is not supported."
            )
        )
    )
    self.assertFalse(
        op_testing._is_golden_compiler_failure(
            BackendCompilerFailed(
                "backend='inductor' raised:\n"
                'NotImplementedError: "ufunc_add_CUDA" not implemented for'
                " 'Float8_e4m3fn'"
            )
        )
    )
    self.assertFalse(op_testing._is_golden_compiler_failure(RuntimeError("x")))
    self.assertFalse(op_testing._is_golden_compiler_failure(42))

  def test_sample_inputs_scaled_grouped_mm_v2_valid(self):
    samples = list(
        op_testing._sample_inputs_scaled_grouped_mm_v2(
            None,
            torch.device("cpu"),
            torch.float8_e4m3fn,
        )
    )
    self.assertLen(samples, 5)
    for sample in samples:
      self.assertIsInstance(sample.input, torch.Tensor)
      # (mat2, scale_a, recipe_a, swizzle_a, scale_b, recipe_b, swizzle_b)
      self.assertLen(sample.args, 7)
      self.assertIsInstance(sample.args[0], torch.Tensor)

  def test_out_casting_tests_recording_unions_unexcluded_pairs(self):
    op = op_testing._get_op("add")
    dtypes = (
        torch.bool,
        torch.uint8,
        torch.int32,
        torch.float32,
        torch.float64,
    )
    # Excluding uint8/bool shifts find_cast_pairs from bool->uint8 to int32->...
    excluded = (torch.bool, torch.uint8)
    replay_pairs = op_testing._out_casting_tests(
        op,
        dtypes,
        exclude_dtypes=excluded,
        check_op_failures=True,
        compute_grad=False,
        use_compiled=False,
        recording=False,
    )
    recorded_pairs = op_testing._out_casting_tests(
        op,
        dtypes,
        exclude_dtypes=excluded,
        check_op_failures=True,
        compute_grad=False,
        use_compiled=False,
        recording=True,
    )
    flat_replay = {
        (src, dst)
        for src, targets in replay_pairs.items()
        for dst, _ in targets
    }
    flat_recorded = {
        (src, dst)
        for src, targets in recorded_pairs.items()
        for dst, _ in targets
    }
    # Current replay pairs must be preserved inside recorded pairs.
    self.assertTrue(flat_replay.issubset(flat_recorded))
    # Unexcluded cast pairs are also present without needing regeneration.
    unexcluded_cast = op_testing.find_cast_pairs(dtypes)
    self.assertIn(unexcluded_cast.allowed_pair, flat_recorded)
    self.assertIn(unexcluded_cast.illegal_pair, flat_recorded)
    # No duplicate (src, dst) entries for the same source dtype.
    for targets in recorded_pairs.values():
      dsts = [dst for dst, _ in targets]
      self.assertLen(dsts, len(set(dsts)))

  def test_do_test_op_recording_ignores_check_grad_and_check_out_variant(self):
    recorded_variants: set[op_testing.OpVariant] = set()

    def fake_run(
        op,
        dtype,
        variant,
        *,
        compute_grad,
        use_compiled,
        check_value,
        check_dtype,
        check_device,
        check_op_failures,
        skip_output_indices,
        skip_if,
        max_samples_per_op_dtype,
        out_dtype_override=None,
    ):
      del (
          op,
          dtype,
          compute_grad,
          use_compiled,
          check_value,
          check_dtype,
          check_device,
          check_op_failures,
          skip_output_indices,
          skip_if,
          max_samples_per_op_dtype,
          out_dtype_override,
      )
      recorded_variants.add(variant)

    with (
        flagsaver.flagsaver(
            test_mode=op_testing.TestMode.GEN_GPU_GOLDEN,
            compute_grad=True,
            dtypes=["float32"],
        ),
        mock.patch.object(
            self,
            "_test_torch_tpu_vs_golden",
            autospec=True,
            side_effect=fake_run,
        ),
    ):
      self.do_test_op("add", check_grad=False, check_out_variant=False)
    self.assertIn(op_testing.OpVariant.BASE, recorded_variants)
    self.assertIn(op_testing.OpVariant.OUT, recorded_variants)

    # Confirm non-recording replay mode still honors check_grad=False.
    self._do_test_op_called = False
    with flagsaver.flagsaver(
        test_mode=op_testing.TestMode.TORCH_TPU_VS_GPU,
        compute_grad=True,
        dtypes=["float32"],
    ):
      with self.assertRaises(  # ASSERT_RAISES_OK=Testing framework skip path.
          unittest.SkipTest
      ):
        self.do_test_op("add", check_grad=False, check_out_variant=False)

  def test_compiled_supports_op_input_rejects_empty_tensor_in_kwargs(self):
    sample_with_empty_kw = op_testing.OpInput(
        FakeSample("empty_kw", torch.ones(2), (), {"bias": torch.ones(0)})
    )
    self.assertFalse(
        op_testing._compiled_supports_op_input(
            sample_with_empty_kw, op_testing.OpVariant.BASE
        )
    )
    # Non-OUT variants must not exempt an `out` kwarg carrying an empty tensor.
    sample_base_empty_out = op_testing.OpInput(
        FakeSample("base_out", torch.ones(2), (), {"out": torch.empty((0,))})
    )
    self.assertFalse(
        op_testing._compiled_supports_op_input(
            sample_base_empty_out, op_testing.OpVariant.BASE
        )
    )

  def test_compiled_supports_op_input_allows_zero_element_out_buffer(self):
    sample_single_out = op_testing.OpInput(
        FakeSample("single_out", torch.ones(2), (), {"out": torch.empty((0,))})
    )
    self.assertTrue(
        op_testing._compiled_supports_op_input(
            sample_single_out, op_testing.OpVariant.OUT
        )
    )
    sample_tuple_out = op_testing.OpInput(
        FakeSample(
            "tuple_out",
            torch.ones(2),
            (),
            {"out": (torch.empty((0,)), torch.empty((0,)))},
        )
    )
    self.assertTrue(
        op_testing._compiled_supports_op_input(
            sample_tuple_out, op_testing.OpVariant.OUT
        )
    )
    # Other empty kwargs alongside `out=` must still be rejected.
    sample_other_empty_kw = op_testing.OpInput(
        FakeSample(
            "other_empty_kw",
            torch.ones(2),
            (),
            {"out": torch.empty((0,)), "bias": torch.ones(0)},
        )
    )
    self.assertFalse(
        op_testing._compiled_supports_op_input(
            sample_other_empty_kw, op_testing.OpVariant.OUT
        )
    )
    # Sparse `out=` placeholders must still be rejected by `has_sparse`.
    sparse_out = torch.sparse_coo_tensor(
        indices=torch.empty((1, 0), dtype=torch.int64),
        values=torch.empty((0,), dtype=torch.float32),
        size=(0,),
    )
    sample_sparse_out = op_testing.OpInput(
        FakeSample("sparse_out", torch.ones(2), (), {"out": sparse_out})
    )
    self.assertFalse(
        op_testing._compiled_supports_op_input(
            sample_sparse_out, op_testing.OpVariant.OUT
        )
    )

  def test_compiled_deny_list_key(self):
    add_op = op_testing._get_op("add")
    with mock.patch.object(
        op_testing, "_COMPILED_DENY_LIST", frozenset({"add"})
    ):
      self.assertEqual(
          op_testing._compiled_deny_list_key(add_op, op_testing.OpVariant.BASE),
          "add",
      )
      self.assertEqual(
          op_testing._compiled_deny_list_key(
              add_op, op_testing.OpVariant.INPLACE
          ),
          "add",
      )
      self.assertEqual(
          op_testing._compiled_deny_list_key(add_op, op_testing.OpVariant.OUT),
          "add",
      )

    with mock.patch.object(
        op_testing, "_COMPILED_DENY_LIST", frozenset({"add.out"})
    ):
      self.assertIsNone(
          op_testing._compiled_deny_list_key(add_op, op_testing.OpVariant.BASE)
      )
      self.assertIsNone(
          op_testing._compiled_deny_list_key(
              add_op, op_testing.OpVariant.INPLACE
          )
      )
      self.assertEqual(
          op_testing._compiled_deny_list_key(add_op, op_testing.OpVariant.OUT),
          "add.out",
      )

    with mock.patch.object(
        op_testing, "_COMPILED_DENY_LIST", frozenset({"add", "add.out"})
    ):
      self.assertEqual(
          op_testing._compiled_deny_list_key(add_op, op_testing.OpVariant.BASE),
          "add",
      )
      self.assertEqual(
          op_testing._compiled_deny_list_key(add_op, op_testing.OpVariant.OUT),
          "add.out",
      )

  def test_read_golden_pairs_filters_before_compiler_failures_and_cap(self):
    class InductorError(Exception):
      pass

    op = op_testing._get_op("add")
    variant = op_testing.OpVariant.BASE

    def make_pair(name: str, out_val: Any):
      inp = op_testing.OpInput(FakeSample(name, torch.ones(1), (), {}))
      return (inp, op_testing.OpOutput(out_val))

    # Case 1: skip_if-matched sample + InductorError must retain the
    # InductorError so replay records a skipped subTest instead of 0 subtests.
    golden_data = op_testing.GoldenGpuData()
    for inp, out in (
        make_pair("skip_me", torch.ones(1)),
        make_pair("comp_err", InductorError("triton fail")),
    ):
      golden_data.add(self._testMethodName, variant, torch.float32, inp, out)
    with mock.patch.object(op_testing, "_GOLDEN_GPU_DATA", golden_data):
      selected = self._read_golden_pairs(
          op,
          torch.float32,
          variant,
          max_samples=5,
          out_dtype_override=None,
          use_compiled=True,
          skip_if=lambda _v, s: s.name == "skip_me",
      )
    self.assertEqual([inp.name for inp, _ in selected], ["comp_err"])

    # Case 2: check_op_failures=False with runtime exception + InductorError
    # keeps the InductorError so a skipped subTest is recorded.
    golden_err = op_testing.GoldenGpuData()
    for inp, out in (
        make_pair("runtime_err", RuntimeError("expected")),
        make_pair("comp_err", InductorError("triton fail")),
    ):
      golden_err.add(self._testMethodName, variant, torch.float32, inp, out)
    with mock.patch.object(op_testing, "_GOLDEN_GPU_DATA", golden_err):
      selected = self._read_golden_pairs(
          op,
          torch.float32,
          variant,
          max_samples=5,
          out_dtype_override=None,
          use_compiled=True,
          check_op_failures=False,
      )
    self.assertEqual([inp.name for inp, _ in selected], ["comp_err"])

    # Case 3: skip_if prefix exceeds max_samples budget, followed by compiler
    # error and usable sample; usable takes priority under cap=1 while both
    # stay visible inside cap=5 (no silent dropping).
    golden_cap = op_testing.GoldenGpuData()
    for i in range(5):
      inp, out = make_pair(f"skip_{i}", torch.ones(1))
      golden_cap.add(self._testMethodName, variant, torch.float32, inp, out)
    for inp, out in (
        make_pair("comp_err", InductorError("triton fail")),
        make_pair("valid_late", torch.ones(1)),
    ):
      golden_cap.add(self._testMethodName, variant, torch.float32, inp, out)
    with mock.patch.object(op_testing, "_GOLDEN_GPU_DATA", golden_cap):
      capped_one = self._read_golden_pairs(
          op,
          torch.float32,
          variant,
          max_samples=1,
          out_dtype_override=None,
          use_compiled=True,
          skip_if=lambda _v, s: s.name.startswith("skip_"),
      )
      capped_five = self._read_golden_pairs(
          op,
          torch.float32,
          variant,
          max_samples=5,
          out_dtype_override=None,
          use_compiled=True,
          skip_if=lambda _v, s: s.name.startswith("skip_"),
      )
    self.assertEqual([inp.name for inp, _ in capped_one], ["valid_late"])
    self.assertEqual(
        [inp.name for inp, _ in capped_five], ["valid_late", "comp_err"]
    )

    # Case 4: every sample filtered by skip_if falls back to samples[:1] so
    # the skip reason is still printed once.
    with mock.patch.object(op_testing, "_GOLDEN_GPU_DATA", golden_cap):
      all_skipped = self._read_golden_pairs(
          op,
          torch.float32,
          variant,
          max_samples=5,
          out_dtype_override=None,
          use_compiled=True,
          skip_if=lambda _v, _s: True,
      )
    self.assertEqual([inp.name for inp, _ in all_skipped], ["skip_0"])

  def test_subtest_name_includes_out_dtype_override(self):
    class InductorError(Exception):
      pass

    op = op_testing._get_op("abs")
    inp = op_testing.OpInput(FakeSample("", torch.ones(1), (), {}))
    golden_data = op_testing.GoldenGpuData()
    golden_data.add(
        self._testMethodName,
        op_testing.OpVariant.OUT,
        torch.complex64,
        inp,
        op_testing.OpOutput(InductorError("compile err")),
        out_dtype_override=torch.float64,
    )
    recorded_names: list[str] = []
    orig_subtest = self.subTest

    def capture_subtest(**kwargs):
      recorded_names.append(kwargs["subtest_name"])
      return orig_subtest(**kwargs)

    with (
        flagsaver.flagsaver(test_mode=op_testing.TestMode.TORCH_TPU_VS_GPU),
        mock.patch.object(op_testing, "_GOLDEN_GPU_DATA", golden_data),
        mock.patch.object(self, "subTest", side_effect=capture_subtest),
    ):
      self._subtests_run = 0
      self._test_torch_tpu_vs_golden(
          op=op,
          dtype=torch.complex64,
          variant=op_testing.OpVariant.OUT,
          check_op_failures=True,
          check_value=None,
          check_dtype=True,
          check_device=True,
          skip_output_indices=(),
          skip_if=None,
          compute_grad=False,
          use_compiled=True,
          max_samples_per_op_dtype=1,
          out_dtype_override=torch.float64,
      )
    self.assertEqual(recorded_names, ["abs.out_complex64_subtest0_out_float64"])
    self.assertEqual(self._subtests_run, 1)

  def test_get_op_variant_matching(self):
    # Omitting variant_test_name preserves first-match behavior (e.g.
    # test_normal_ -> "in_place" and torch._scaled_mm -> "rowwise").
    self.assertEqual(op_testing._get_op("normal").variant_test_name, "in_place")
    self.assertEqual(
        op_testing._get_op("normal", variant_test_name="").variant_test_name,
        "",
    )
    self.assertEqual(
        op_testing._get_op("torch._scaled_mm").variant_test_name,
        "rowwise",
    )
    self.assertEqual(
        op_testing._get_op(
            "torch._scaled_mm", variant_test_name=""
        ).variant_test_name,
        "",
    )
    # Ops with no "" variant still resolve when variant_test_name is omitted.
    self.assertEqual(
        op_testing._get_op("div").variant_test_name,
        "no_rounding_mode",
    )
    self.assertEqual(
        op_testing._get_op(
            "round", variant_test_name="decimals_0"
        ).variant_test_name,
        "decimals_0",
    )
    self.assertEqual(
        op_testing._get_op("round", variant_test_name="").variant_test_name,
        "",
    )
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Testing framework _get_op error.
        ValueError, "variant_test_name='nonexistent'"
    ):
      op_testing._get_op("abs", variant_test_name="nonexistent")

  def test_plistlib_extended_types_serialization(self):
    payload: dict[str, Any] = {
        "slice": slice(0, 3, None),
        "slice_step": slice(1, 10, 2),
        "ellipsis": Ellipsis,
        "layout": torch.sparse_csr,
        "empty_set": set(),
        "set_vals": {"b", "a", "c"},
        "frozenset_vals": frozenset({3, 1, 2}),
        "local_options": _SampleDataclassOptions(
            mode="accurate",
            chunk_size=64,
            tags=frozenset({"fp32", "bf16"}),
        ),
        "initvar_options": _InitVarDataclassOptions(base=7, scale=3),
    }
    if hasattr(torch.nn, "LinearCrossEntropyOptions"):
      payload["lce_options"] = torch.nn.LinearCrossEntropyOptions(
          acc_policy="accurate",
          chunking_method="aspect_ratio",
      )
    encoded = op_testing._to_plistlib_compatible(payload)
    dumped = plistlib.dumps(encoded, fmt=plistlib.FMT_BINARY)
    loaded = plistlib.loads(dumped, fmt=plistlib.FMT_BINARY)
    restored = op_testing._from_plistlib_compatible(loaded)
    self.assertEqual(restored, payload)
    self.assertEqual(restored["local_options"].derived, "accurate:64")
    self.assertEqual(restored["initvar_options"].scaled, 21)
    self.assertIsInstance(restored["empty_set"], set)
    self.assertIsInstance(restored["set_vals"], set)
    self.assertIsInstance(restored["frozenset_vals"], frozenset)

    # Set serialization order must be deterministic.
    enc_a = op_testing._to_plistlib_compatible({"s": {"z", "a", "m"}})
    enc_b = op_testing._to_plistlib_compatible({"s": {"m", "z", "a"}})
    self.assertEqual(enc_a, enc_b)

  def test_plistlib_pairwise_distance_roundtrip(self):
    orig = torch.nn.PairwiseDistance(p=2.0, eps=1e-6)
    encoded = op_testing._to_plistlib_compatible(orig)
    dumped = plistlib.dumps(encoded, fmt=plistlib.FMT_BINARY)
    loaded = plistlib.loads(dumped, fmt=plistlib.FMT_BINARY)
    restored = op_testing._from_plistlib_compatible(loaded)
    self.assertIsInstance(restored, torch.nn.PairwiseDistance)
    self.assertIsInstance(restored._non_persistent_buffers_set, set)
    self.assertEqual(restored._non_persistent_buffers_set, set())
    x1 = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    x2 = torch.tensor([[0.5, 1.5], [2.5, 3.5]])
    test_utils.assert_close(restored(x1, x2), orig(x1, x2))

  def test_plistlib_unsupported_object_raises_type_error(self):
    with self.assertRaises(  # ASSERT_RAISES_OK=Testing framework plistlib error.
        TypeError
    ):
      op_testing._to_plistlib_compatible(_SlotsOnlyObject(42))

  @parameterized.named_parameters(
      ("csr", lambda t: t.to_sparse_csr()),
      ("csc", lambda t: t.to_sparse_csc()),
      ("bsr", lambda t: t.to_sparse_bsr(blocksize=(1, 1))),
      ("bsc", lambda t: t.to_sparse_bsc(blocksize=(1, 1))),
  )
  def test_op_input_and_out_handle_compressed_sparse_tensors(self, to_sparse):
    sparse = to_sparse(torch.tensor([[1.0, 0.0], [0.0, 2.0]]))
    sample = op_testing.SampleInput(
        sparse, args=(sparse,), kwargs={"other": sparse}
    )
    op_in = op_testing.OpInput(sample)
    self.assertEqual(op_in.input_value.layout, sparse.layout)
    self.assertEqual(op_in.args[0].layout, sparse.layout)
    self.assertEqual(op_in.kwargs["other"].layout, sparse.layout)
    test_utils.assert_close(op_in.args[0].to_dense(), sparse.to_dense())

    op_out = op_testing.OpOutput(sparse)
    self.assertEqual(op_out.output_value.layout, sparse.layout)

    zero_out = op_testing._prepare_zero_element_out_tensors(
        sparse, out_dtype_override=torch.float64
    )
    self.assertEqual(zero_out.layout, sparse.layout)
    self.assertEqual(zero_out.dtype, torch.float64)

  def test_golden_gpu_data_pre_encodes_in_gen_gpu_golden_mode(self):
    golden_data = op_testing.GoldenGpuData()
    tensor = torch.tensor([3.5])
    with flagsaver.flagsaver(test_mode=op_testing.TestMode.GEN_GPU_GOLDEN):
      golden_data.add(
          "test_fake_op",
          op_testing.OpVariant.BASE,
          torch.float32,
          op_testing.OpInput(FakeSample("s0", tensor, (), {})),
          op_testing.OpOutput(tensor),
      )
    stored = golden_data._data["test_fake_op"][op_testing.OpVariant.BASE.value][
        "float32"
    ]
    self.assertLen(stored, 1)
    self.assertIsInstance(stored[0], op_testing._PreEncodedSample)

    tree = golden_data.to_plistlib_pytree()
    self.assertIn("test_fake_op", tree)
    decoded = golden_data.get_samples(
        "test_fake_op", op_testing.OpVariant.BASE, torch.float32
    )
    self.assertLen(decoded, 1)
    self.assertEqual(decoded[0][1].output_value.item(), 3.5)

  def test_grid_sampler_3d_sample_inputs_caps_tensor_size(self):
    gs3d_op = op_testing._get_op("grid_sampler_3d")
    samples = op_testing._sample_inputs(
        gs3d_op, torch.device("cpu"), torch.float32
    )
    self.assertNotEmpty(samples)
    for sample in samples:
      self.assertLessEqual(op_testing._sample_max_tensor_numel(sample), 100_000)

  def test_all_known_ops_have_test_in_ops_test(self):
    # Synthetic CUDA-only NVRTC JIT harness ops in common_methods_invocations.py
    # (not real ATen operators; compiling them with NVRTC slows/times out GPU
    # smoke shards).
    excluded_jiterator_op_names = frozenset({
        "jiterator_2inputs_2outputs",
        "jiterator_4inputs_with_extra_args",
        "jiterator_binary",
        "jiterator_binary_return_by_ref",
        "jiterator_unary",
    })
    non_aten_excluded_op_keys = frozenset(
        (op.name, op.variant_test_name)
        for db in (
            op_testing.autograd_function_db.autograd_function_db,
            op_testing.custom_op_db.custom_op_db,
            op_testing.hop_db.hop_db,
            # dsl_ops_by_dsl was added after PyTorch 2.11 (used in OSS RBE).
            *getattr(common_methods_invocations, "dsl_ops_by_dsl", {}).values(),
        )
        for op in db
    )
    expected_ops: dict[tuple[str, str], op_testing.OpInfo] = {}
    for op in op_testing._KNOWN_OPS:
      if op.name in excluded_jiterator_op_names:
        continue
      key = (op.name, op.variant_test_name)
      if key not in non_aten_excluded_op_keys and key not in expected_ops:
        expected_ops[key] = op

    existing_method_names: set[str] = set()
    covered_op_keys: set[tuple[str, str]] = set()
    missing_foreach_category: list[str] = []
    unexpected_jiterator_tests: list[str] = []
    recorded_calls: list[tuple[str, str | None]] = []

    def record(
        test_self: op_testing.OpInfoTestBase,
        op_name: str,
        *,
        variant_test_name: str | None = None,
        **kwargs: Any,
    ) -> None:
      del test_self, kwargs
      recorded_calls.append((op_name, variant_test_name))

    test_instance = ops_test.TestOps("test_abs")
    with mock.patch.object(ops_test.TestOps, "do_test_op", record):
      for attr_name in sorted(dir(ops_test.TestOps)):
        if not attr_name.startswith("test_"):
          continue
        method = getattr(test_instance, attr_name)
        if not callable(method):
          continue
        existing_method_names.add(attr_name)
        if op_testing._check_min_torch_version(method):
          continue
        has_foreach_category = "foreach" in getattr(method, "categories", set())
        is_unimplemented = bool(
            getattr(method, op_testing._UNIMPLEMENTED_ON_TPU_ATTR, None)
        )
        recorded_calls.clear()
        method()
        self.assertNotEmpty(
            recorded_calls,
            f"TestOps.{attr_name} did not invoke do_test_op().",
        )
        for op_name, variant_test_name in recorded_calls:
          if op_name in excluded_jiterator_op_names:
            unexpected_jiterator_tests.append(attr_name)
            continue
          try:
            resolved = op_testing._get_op(
                op_name, variant_test_name=variant_test_name
            )
          except ValueError:
            # Older OSS PyTorch versions (e.g. 2.11) may lack OpInfos added in
            # newer PyTorch snapshots. Tolerate missing unimplemented stubs in
            # OSS while enforcing strict resolution internally.
            if is_unimplemented and oss_utils.is_oss():
              continue
            raise
          covered_op_keys.add((resolved.name, resolved.variant_test_name))
          if (
              isinstance(resolved, op_testing.core.ForeachFuncInfo)
              and not has_foreach_category
          ):
            missing_foreach_category.append(attr_name)

    self.assertEmpty(
        unexpected_jiterator_tests,
        "Synthetic NVRTC jiterator_* ops should not be registered in"
        f" ops_test.py: {unexpected_jiterator_tests}",
    )
    self.assertEmpty(
        missing_foreach_category,
        "ForeachFuncInfo tests in ops_test.py missing @category('foreach'):"
        f" {missing_foreach_category}",
    )

    if oss_utils.is_oss():
      # Nightly OSS PyTorch may introduce new OpInfos before they are imported
      # internally; only enforce full coverage in internal builds.
      return

    missing_keys = [key for key in expected_ops if key not in covered_op_keys]
    if missing_keys:
      used_names = set(existing_method_names)
      stubs: list[str] = []
      for op_name, variant_test_name in sorted(missing_keys):
        op = expected_ops[(op_name, variant_test_name)]
        raw_slug = op_name
        if raw_slug.startswith("__") and raw_slug.endswith("__"):
          raw_slug = f"dunder_{raw_slug.strip('_')}"
        if variant_test_name:
          raw_slug = f"{raw_slug}_{variant_test_name}"
        slug = re.sub(r"[^a-zA-Z0-9_]+", "_", raw_slug).strip("_")
        method_name = f"test_{slug}"
        suffix = 2
        while method_name in used_names:
          method_name = f"test_{slug}_{suffix}"
          suffix += 1
        used_names.add(method_name)

        lines = []
        if isinstance(op, op_testing.core.ForeachFuncInfo):
          lines.append('  @category("foreach")')
        lines.append("  @op_testing.unimplemented_on_tpu")
        lines.append(f"  def {method_name}(self):")
        needs_explicit_variant = bool(variant_test_name) or (
            op_testing._get_op(op_name).variant_test_name != ""
        )
        if needs_explicit_variant:
          lines.append(
              f'    self.do_test_op("{op_name}",'
              f' variant_test_name="{variant_test_name}")'
          )
        else:
          lines.append(f'    self.do_test_op("{op_name}")')
        stubs.append("\n".join(lines))

      stubs_text = "\n\n".join(stubs) + "\n"
      self.fail(
          f"{len(missing_keys)} OpInfo(s) in _KNOWN_OPS are missing test_*"
          " methods in ops_test.TestOps. Add the following stubs to"
          f" ops_test.py:\n\n{stubs_text[:4000]}"
      )

  def test_compile_tpu_deny_list_and_empty_input_behavior(self):
    # Empty inputs skip on TPU (even in static compiled mode) but compile on the
    # golden device so golden generation does not drop remaining samples.
    add_op = next(op for op in op_db if op.name == "add")
    empty_input = op_testing.OpInput(FakeSample("s", torch.ones(0), (), {}))
    self.assertTrue(
        callable(
            self._compile(
                add_op,
                add_op,
                op_testing.OpVariant.BASE,
                torch.device("cpu"),
                empty_input,
                is_dynamic_test=False,
            )
        )
    )
    # CPU-only unit tests do not register the `tpu` PyTorch device, so pass a
    # lightweight device-like object with `type == "tpu"`.
    tpu_device = types.SimpleNamespace(type="tpu")
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Testing TPU empty skip.
        unittest.SkipTest, r"TpuBackend does not support"
    ):
      self._compile(
          add_op,
          add_op,
          op_testing.OpVariant.BASE,
          tpu_device,  # pytype: disable=wrong-arg-types
          empty_input,
          is_dynamic_test=False,
      )

    # Deny-listed ops compile on the golden device AND on TPU in static compiled
    # TPU-vs-GPU mode (so do_test_op can verify they still fail), while dynamic
    # compiled mode still skips them early.
    randn_op = next(op for op in op_db if op.name == "randn")
    non_empty_input = op_testing.OpInput(FakeSample("s", torch.ones(2), (), {}))
    with mock.patch.object(
        op_testing, "_COMPILED_DENY_LIST", frozenset({"randn"})
    ):
      self.assertTrue(
          callable(
              self._compile(
                  randn_op,
                  randn_op,
                  op_testing.OpVariant.BASE,
                  torch.device("cpu"),
                  non_empty_input,
                  is_dynamic_test=False,
              )
          )
      )
      self.assertTrue(
          callable(
              self._compile(
                  randn_op,
                  randn_op,
                  op_testing.OpVariant.BASE,
                  tpu_device,  # pytype: disable=wrong-arg-types
                  non_empty_input,
                  is_dynamic_test=False,
              )
          )
      )
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Testing dynamic skip.
          unittest.SkipTest, r"TpuBackend does not support"
      ):
        self._compile(
            randn_op,
            randn_op,
            op_testing.OpVariant.BASE,
            tpu_device,  # pytype: disable=wrong-arg-types
            non_empty_input,
            is_dynamic_test=True,
        )
      with (
          flagsaver.flagsaver(test_mode=op_testing.TestMode.PERF),
          self.assertRaisesRegex(  # ASSERT_RAISES_OK=Testing perf skip.
              unittest.SkipTest, r"TpuBackend does not support"
          ),
      ):
        self._compile(
            randn_op,
            randn_op,
            op_testing.OpVariant.BASE,
            tpu_device,  # pytype: disable=wrong-arg-types
            non_empty_input,
            is_dynamic_test=False,
        )
      with (
          flagsaver.flagsaver(compute_grad=True),
          self.assertRaisesRegex(  # ASSERT_RAISES_OK=Testing grad skip.
              unittest.SkipTest, r"TpuBackend does not support"
          ),
      ):
        self._compile(
            randn_op,
            randn_op,
            op_testing.OpVariant.BASE,
            tpu_device,  # pytype: disable=wrong-arg-types
            non_empty_input,
            is_dynamic_test=False,
        )

  def test_generate_compiled_golden_pairs_records_empty_and_compiler_errors(
      self,
  ):
    class _FakeOp:
      name = "randn"
      variant_test_name = ""
      ref = None
      inplace_variant = None

      def __call__(self, x):
        return x + 1.0

    def _failing_backend(gm, example_inputs):
      if example_inputs and example_inputs[0].numel() == 0:
        raise RuntimeError("inductor crash")
      return gm.forward

    real_compile = torch.compile
    self.golden_device = torch.device("cpu")
    samples = [
        FakeSample("ok", torch.ones(2), (), {}),
        FakeSample("empty_crash", torch.ones(0), (), {}),
    ]
    with (
        mock.patch.object(
            op_testing, "_COMPILED_DENY_LIST", frozenset({"randn"})
        ),
        mock.patch.object(
            op_testing, "_sample_inputs", return_value=samples, autospec=True
        ),
        mock.patch.object(
            torch,
            "compile",
            side_effect=lambda fn, **kw: real_compile(
                fn, **{**kw, "backend": _failing_backend}
            ),
            autospec=True,
        ),
    ):
      pairs = self._generate_golden_pairs(
          _FakeOp(),  # pytype: disable=wrong-arg-types
          torch.float32,
          op_testing.OpVariant.BASE,
          max_samples=-1,
          use_compiled=True,
      )
    self.assertLen(pairs, 2)
    test_utils.assert_close(pairs[0][1].output_value, torch.full((2,), 2.0))
    self.assertEqual(
        type(pairs[1][1].output_value).__name__, "BackendCompilerFailed"
    )

  def _seed_compiler_caches(self) -> tuple[types.ModuleType, str]:
    """Seeds real Dynamo and Inductor caches and schedules restoration."""
    sentinel_mod = types.ModuleType("_test_inductor_sentinel")
    sentinel_warn = "_test_dynamo_sentinel_warning"
    codecache.PyCodeCache.modules.append(sentinel_mod)
    dynamo_utils.warn_once_cache.add(sentinel_warn)

    def _cleanup() -> None:
      if sentinel_mod in codecache.PyCodeCache.modules:
        codecache.PyCodeCache.modules.remove(sentinel_mod)
      dynamo_utils.warn_once_cache.discard(sentinel_warn)

    self.addCleanup(_cleanup)
    return sentinel_mod, sentinel_warn

  def test_generate_golden_pairs_frees_compiled_caches_only_when_compiled(self):
    op = next(op for op in op_db if op.name == "add")
    samples = [FakeSample("s0", torch.ones(2), (torch.ones(2),), {})]
    expected_out = torch.full((2,), 2.0)
    self.golden_device = torch.device("cpu")
    sentinel_mod, sentinel_warn = self._seed_compiler_caches()

    with (
        mock.patch.object(
            op_testing, "_sample_inputs", return_value=samples, autospec=True
        ),
        mock.patch.object(
            self, "_run_op", return_value=expected_out, autospec=True
        ),
        mock.patch.object(
            torch.cuda, "is_available", return_value=True, autospec=True
        ),
        mock.patch.object(
            torch.cuda, "empty_cache", autospec=True
        ) as mock_empty_cache,
    ):
      eager_pairs = self._generate_golden_pairs(
          op,
          torch.float32,
          op_testing.OpVariant.BASE,
          max_samples=-1,
          use_compiled=False,
      )
      self.assertLen(eager_pairs, 1)
      test_utils.assert_close(eager_pairs[0][1].output_value, expected_out)
      self.assertIn(sentinel_mod, codecache.PyCodeCache.modules)
      self.assertIn(sentinel_warn, dynamo_utils.warn_once_cache)
      mock_empty_cache.assert_not_called()

      compiled_pairs = self._generate_golden_pairs(
          op,
          torch.float32,
          op_testing.OpVariant.BASE,
          max_samples=-1,
          use_compiled=True,
      )
      self.assertLen(compiled_pairs, 1)
      test_utils.assert_close(compiled_pairs[0][1].output_value, expected_out)
      self.assertNotIn(sentinel_mod, codecache.PyCodeCache.modules)
      self.assertNotIn(sentinel_warn, dynamo_utils.warn_once_cache)
      mock_empty_cache.assert_called_once()

  def test_generate_golden_pairs_frees_compiled_caches_on_error(self):
    op = next(op for op in op_db if op.name == "add")
    samples = [FakeSample("s0", torch.ones(2), (torch.ones(2),), {})]
    self.golden_device = torch.device("cpu")
    sentinel_mod, sentinel_warn = self._seed_compiler_caches()

    with (
        mock.patch.object(
            op_testing, "_sample_inputs", return_value=samples, autospec=True
        ),
        mock.patch.object(
            self, "_run_op", side_effect=RuntimeError("boom"), autospec=True
        ),
        mock.patch.object(
            torch.cuda, "is_available", return_value=True, autospec=True
        ),
        mock.patch.object(
            torch.cuda, "empty_cache", autospec=True
        ) as mock_empty_cache,
    ):
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Testing finally cleanup.
          RuntimeError, "boom"
      ):
        self._generate_golden_pairs(
            op,
            torch.float32,
            op_testing.OpVariant.BASE,
            max_samples=-1,
            use_compiled=True,
        )
    self.assertNotIn(sentinel_mod, codecache.PyCodeCache.modules)
    self.assertNotIn(sentinel_warn, dynamo_utils.warn_once_cache)
    mock_empty_cache.assert_called_once()

  def test_compiled_mode_fails_on_missing_golden_samples(self):
    op = next(op for op in op_db if op.name == "add")
    empty_goldens = op_testing.GoldenGpuData()
    with (
        flagsaver.flagsaver(
            test_mode=op_testing.TestMode.TORCH_TPU_VS_GPU,
            use_compiled=True,
        ),
        mock.patch.object(op_testing, "_GOLDEN_GPU_DATA", empty_goldens),
    ):
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Testing missing golden failure.
          AssertionError, "No GPU golden samples found"
      ):
        self._get_golden_input_output_pairs(
            op=op,
            dtype=torch.float32,
            variant=op_testing.OpVariant.BASE,
            use_compiled=True,
            max_samples=None,
        )
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Testing missing out-cast golden failure.
          AssertionError, r"out_dtype_override=torch\.float64"
      ):
        self._get_golden_input_output_pairs(
            op=op,
            dtype=torch.float32,
            variant=op_testing.OpVariant.OUT,
            use_compiled=True,
            max_samples=None,
            out_dtype_override=torch.float64,
        )

  def test_do_test_op_compiled_fails_when_zero_subtests_run(self):
    class InductorError(Exception):
      pass

    sample_in = op_testing.OpInput(
        FakeSample("s", torch.ones(2), (torch.ones(2),), {})
    )
    writer = op_testing.GoldenGpuData()
    writer.add(
        self._testMethodName,
        op_testing.OpVariant.BASE,
        torch.float32,
        sample_in,
        op_testing.OpOutput(InductorError("triton fail")),
    )
    golden_data = op_testing.GoldenGpuData()
    golden_data.merge_plistlib_pytree(writer.to_plistlib_pytree())
    exclude_non_f32 = tuple(
        d for d in op_testing.UNQUANTIZED_NUMERIC_DTYPES if d != torch.float32
    )
    with (
        flagsaver.flagsaver(
            test_mode=op_testing.TestMode.TORCH_TPU_VS_GPU,
            use_compiled=True,
        ),
        mock.patch.object(op_testing, "_GOLDEN_GPU_DATA", golden_data),
    ):
      # Even when recorded samples are compiler failures, filtering every sample
      # via skip_if must fail the zero-subtest guard.
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Testing 0-subtest guard in compiled mode.
          AssertionError, "executed 0 subtests"
      ):
        self.do_test_op(
            "add",
            check_out_variant=False,
            exclude_dtypes=exclude_non_f32,
            exclude_inplace_dtypes=op_testing.UNQUANTIZED_NUMERIC_DTYPES,
            skip_if=lambda _variant, _op_input: True,
        )

  def test_do_test_op_compiled_counts_visible_compiler_failure_skip(self):
    class InductorError(Exception):
      pass

    sample_in = op_testing.OpInput(
        FakeSample("s", torch.ones(2), (torch.ones(2),), {})
    )
    writer = op_testing.GoldenGpuData()
    writer.add(
        self._testMethodName,
        op_testing.OpVariant.BASE,
        torch.float32,
        sample_in,
        op_testing.OpOutput(InductorError("triton fail")),
    )
    golden_data = op_testing.GoldenGpuData()
    golden_data.merge_plistlib_pytree(writer.to_plistlib_pytree())
    exclude_non_f32 = tuple(
        d for d in op_testing.UNQUANTIZED_NUMERIC_DTYPES if d != torch.float32
    )
    with (
        flagsaver.flagsaver(
            test_mode=op_testing.TestMode.TORCH_TPU_VS_GPU,
            use_compiled=True,
        ),
        mock.patch.object(op_testing, "_GOLDEN_GPU_DATA", golden_data),
    ):
      self.do_test_op(
          "add",
          check_out_variant=False,
          exclude_dtypes=exclude_non_f32,
          exclude_inplace_dtypes=op_testing.UNQUANTIZED_NUMERIC_DTYPES,
      )
    self.assertEqual(self._subtests_run, 1)


@dataclasses.dataclass(frozen=True)
class _RecordedDoTestOpCall:
  """Arguments captured from a single `TestOps.do_test_op` invocation."""

  test_name: str
  op_name: str
  variant_test_name: str
  check_grad: bool

  @property
  def full_key(self) -> str:
    if self.variant_test_name:
      return f"{self.op_name}.{self.variant_test_name}"
    return self.op_name

  @property
  def exact_key(self) -> str:
    return f"{self.op_name}.{self.variant_test_name}"


class DynamismDenyListsTest(seed_test_utils.RepeatableTest):
  """Tests for the dynamism op deny lists in dynamism_test_utils."""

  _DENY_LISTS = {
      "DYNAMISM_DENY_LISTS": dynamism_test_utils.DYNAMISM_DENY_LISTS,
      "DYNAMISM_NOT_APPLICABLE_OPS": (
          dynamism_test_utils.DYNAMISM_NOT_APPLICABLE_OPS
      ),
  }

  def _collect_test_ops_calls(self) -> list[_RecordedDoTestOpCall]:
    calls: list[_RecordedDoTestOpCall] = []
    current_test_name = ""

    def record(
        test_self: op_testing.OpInfoTestBase,
        op_name: str,
        *,
        check_grad: bool = True,
        variant_test_name: str | None = None,
        **kwargs: Any,
    ) -> None:
      del test_self, kwargs
      resolved = op_testing._get_op(
          op_name, variant_test_name=variant_test_name
      )
      calls.append(
          _RecordedDoTestOpCall(
              test_name=current_test_name,
              op_name=op_name,
              variant_test_name=resolved.variant_test_name,
              check_grad=check_grad,
          )
      )

    test_instance = ops_test.TestOps("test_abs")
    with mock.patch.object(ops_test.TestOps, "do_test_op", record):
      for attr_name in sorted(dir(ops_test.TestOps)):
        if not attr_name.startswith("test_"):
          continue
        method = getattr(test_instance, attr_name)
        if not callable(method):
          continue
        if getattr(method, op_testing._UNIMPLEMENTED_ON_TPU_ATTR, None):
          continue
        if op_testing._check_min_torch_version(method):
          continue
        before = len(calls)
        current_test_name = attr_name
        method()
        self.assertGreater(
            len(calls),
            before,
            f"TestOps.{attr_name} did not invoke do_test_op().",
        )
    return calls

  @staticmethod
  def _variant_key_to_base_op_name() -> dict[str, str]:
    base_names = {op.name for op in op_testing._KNOWN_OPS}
    mapping: dict[str, str] = {}
    for op in op_testing._KNOWN_OPS:
      variant_key = f"{op.name}.{op.variant_test_name}"
      if variant_key not in base_names:
        mapping[variant_key] = op.name
    return mapping

  def test_entries_are_known_ops(self):
    # verify_op_supports_dynamism() matches OpInfo.name,
    # OpInfo.name.variant_test_name, or OpInfo.name. (base variant only), so a
    # misspelled or stale entry would silently stop skipping its op.
    known_op_keys = {op.name for op in op_testing._KNOWN_OPS} | {
        f"{op.name}.{op.variant_test_name}" for op in op_testing._KNOWN_OPS
    }
    for list_name, deny_lists in self._DENY_LISTS.items():
      for reason, ops in deny_lists.items():
        with self.subTest(deny_list=list_name, reason=reason):
          self.assertEmpty(sorted(set(ops) - known_op_keys))

  def test_entries_have_valid_modes(self):
    for list_name, deny_lists in self._DENY_LISTS.items():
      for reason, ops in deny_lists.items():
        for op_name, modes in ops.items():
          with self.subTest(deny_list=list_name, reason=reason, op=op_name):
            self.assertNotEmpty(modes)
            self.assertContainsSubset(modes, dynamism_test_utils.ALL_MODES)

  def test_deny_lists_are_disjoint(self):
    variant_to_base = self._variant_key_to_base_op_name()
    seen: dict[tuple[str, dynamism_test_utils.DynamismMode], str] = {}
    duplicates: list[str] = []
    for list_name, deny_lists in self._DENY_LISTS.items():
      for reason, ops in deny_lists.items():
        location = f"{list_name}[{reason!r}]"
        for op_key, modes in ops.items():
          for mode in modes:
            key = (op_key, mode)
            if key in seen:
              duplicates.append(
                  f"{op_key} ({mode.value}) in both {seen[key]} and {location}"
              )
            else:
              seen[key] = location
    for (op_key, mode), location in seen.items():
      base_op = variant_to_base.get(op_key)
      if base_op is not None and (base_op, mode) in seen:
        duplicates.append(
            f"variant {op_key} ({mode.value}) in {location} overlaps base"
            f" {base_op} in {seen[(base_op, mode)]}"
        )
    self.assertEmpty(duplicates)

  def test_entries_have_live_test_ops_coverage(self):
    calls = self._collect_test_ops_calls()
    tested_keys = {call.op_name for call in calls} | {
        call.exact_key for call in calls
    }
    tested_full_keys = {call.full_key for call in calls}

    for list_name, deny_lists in self._DENY_LISTS.items():
      for reason, ops in deny_lists.items():
        with self.subTest(deny_list=list_name, reason=reason):
          self.assertEmpty(
              sorted(set(ops) - tested_keys),
              "Entries without a TestOps method have no live dynamism test.",
          )

    with self.subTest(deny_list="SYMBOLIC_SHAPES_KNOWN_FAILURES"):
      self.assertEmpty(
          sorted(
              set(ops_test.SYMBOLIC_SHAPES_KNOWN_FAILURES) - tested_full_keys
          ),
          "SYMBOLIC_SHAPES_KNOWN_FAILURES keys must match a TestOps call.",
      )

  def test_no_compile_grad_entries_on_check_grad_false_ops(self):
    calls = self._collect_test_ops_calls()
    grad_checked_keys = {call.op_name for call in calls if call.check_grad} | {
        call.exact_key for call in calls if call.check_grad
    }
    dead_entries = [
        op_key
        for ops in dynamism_test_utils.DYNAMISM_DENY_LISTS.values()
        for op_key, modes in ops.items()
        if dynamism_test_utils.COMPILE_GRAD in modes
        and op_key not in grad_checked_keys
    ]
    self.assertEmpty(
        sorted(dead_entries),
        "COMPILE_GRAD entries on ops with check_grad=False never execute.",
    )

  def test_no_compiled_entries_masked_by_compiled_deny_list(self):
    variant_to_base = self._variant_key_to_base_op_name()
    compiled_modes = {
        dynamism_test_utils.COMPILE,
        dynamism_test_utils.COMPILE_GRAD,
    }
    masked_entries = [
        (op_key, mode.value)
        for ops in dynamism_test_utils.DYNAMISM_DENY_LISTS.values()
        for op_key, modes in ops.items()
        if variant_to_base.get(op_key, op_key) in op_testing._COMPILED_DENY_LIST
        for mode in modes
        if mode in compiled_modes
    ]
    self.assertEmpty(
        sorted(masked_entries),
        "Ops in op_testing._COMPILED_DENY_LIST already skip all compiled"
        " variants, so COMPILE/COMPILE_GRAD entries in DYNAMISM_DENY_LISTS are"
        " masked.",
    )

  def test_partial_support_ops_are_known_and_enabled(self):
    known_op_keys = {op.name for op in op_testing._KNOWN_OPS} | {
        dynamism_test_utils.op_deny_list_key(op)
        for op in op_testing._KNOWN_OPS
        if op.variant_test_name
    }
    not_applicable_ops: set[str] = set()
    for ops in dynamism_test_utils.DYNAMISM_NOT_APPLICABLE_OPS.values():
      not_applicable_ops.update(ops)
    fully_denied_ops: set[str] = set()
    for ops in dynamism_test_utils.DYNAMISM_DENY_LISTS.values():
      for op_key, modes in ops.items():
        if modes == dynamism_test_utils.ALL_MODES:
          fully_denied_ops.add(op_key)
    for (
        op_key,
        reason,
    ) in dynamism_test_utils.DYNAMISM_PARTIAL_SUPPORT_OPS.items():
      with self.subTest(op=op_key):
        self.assertIn(op_key, known_op_keys)
        self.assertTrue(reason)
        self.assertNotIn(op_key, not_applicable_ops)
        self.assertNotIn(op_key, fully_denied_ops)

  def test_verify_op_supports_dynamism_variant_keys(self):
    pad_reflect = next(
        op
        for op in op_testing._KNOWN_OPS
        if op.name == "nn.functional.pad" and op.variant_test_name == "reflect"
    )
    pad_replicate = next(
        op
        for op in op_testing._KNOWN_OPS
        if op.name == "nn.functional.pad"
        and op.variant_test_name == "replicate"
    )
    with mock.patch.dict(
        dynamism_test_utils.DYNAMISM_DENY_LISTS,
        {
            "reflect only": {
                "nn.functional.pad.reflect": {
                    dynamism_test_utils.EAGER,
                    dynamism_test_utils.COMPILE,
                },
            },
            "all pad in compile": {
                "nn.functional.pad": {dynamism_test_utils.COMPILE},
            },
        },
        clear=True,
    ):
      reflect_eager = dynamism_test_utils.verify_op_supports_dynamism(
          pad_reflect, mode=dynamism_test_utils.EAGER
      )
      self.assertIsNotNone(reflect_eager)
      self.assertIn("nn.functional.pad.reflect", reflect_eager.reason)
      self.assertIn("reflect only", reflect_eager.reason)
      self.assertIsNone(
          dynamism_test_utils.verify_op_supports_dynamism(
              pad_replicate, mode=dynamism_test_utils.EAGER
          )
      )
      # Variant-specific entry takes precedence over base entry.
      reflect_compile = dynamism_test_utils.verify_op_supports_dynamism(
          pad_reflect, mode=dynamism_test_utils.COMPILE
      )
      self.assertIsNotNone(reflect_compile)
      self.assertIn("reflect only", reflect_compile.reason)
      replicate_compile = dynamism_test_utils.verify_op_supports_dynamism(
          pad_replicate, mode=dynamism_test_utils.COMPILE
      )
      self.assertIsNotNone(replicate_compile)
      self.assertIn("all pad in compile", replicate_compile.reason)

  def test_verify_op_supports_dynamism_base_only_key(self):
    cdist_base = next(
        op
        for op in op_testing._KNOWN_OPS
        if op.name == "cdist" and not op.variant_test_name
    )
    cdist_zero = next(
        op
        for op in op_testing._KNOWN_OPS
        if op.name == "cdist" and op.variant_test_name == "zero_norm"
    )
    with mock.patch.dict(
        dynamism_test_utils.DYNAMISM_DENY_LISTS,
        {
            "base cdist only": {
                "cdist.": {dynamism_test_utils.EAGER},
            },
        },
        clear=True,
    ):
      base_skip = dynamism_test_utils.verify_op_supports_dynamism(
          cdist_base, mode=dynamism_test_utils.EAGER
      )
      self.assertIsNotNone(base_skip)
      self.assertIn("base cdist only", base_skip.reason)
      self.assertIsNone(
          dynamism_test_utils.verify_op_supports_dynamism(
              cdist_zero, mode=dynamism_test_utils.EAGER
          )
      )

  def test_collect_test_ops_calls_resolves_default_variant(self):
    calls = self._collect_test_ops_calls()
    div_calls = [call for call in calls if call.test_name == "test_div"]
    self.assertLen(div_calls, 1)
    self.assertEqual(div_calls[0].variant_test_name, "no_rounding_mode")
    self.assertEqual(div_calls[0].exact_key, "div.no_rounding_mode")
    self.assertEqual(div_calls[0].full_key, "div.no_rounding_mode")
    cdist_calls = [call for call in calls if call.test_name == "test_cdist"]
    self.assertLen(cdist_calls, 1)
    self.assertEqual(cdist_calls[0].variant_test_name, "")
    self.assertEqual(cdist_calls[0].exact_key, "cdist.")
    self.assertEqual(cdist_calls[0].full_key, "cdist")

  def test_if_torch_ge(self):
    entries = {"_scaled_addmm": {dynamism_test_utils.EAGER}}
    with mock.patch.object(
        test_utils, "get_torch_version", return_value=(2, 14), autospec=True
    ):
      self.assertEmpty(dynamism_test_utils.if_torch_ge((2, 16), entries))
      self.assertEqual(
          dynamism_test_utils.if_torch_ge((2, 14), entries), entries
      )
    with mock.patch.object(
        test_utils, "get_torch_version", return_value=(2, 16), autospec=True
    ):
      self.assertEmpty(
          dynamism_test_utils.if_torch_ge(
              (2, 16),
              entries,
              require_attr="ops.aten._missing_nightly_op",
          )
      )
      self.assertEqual(
          dynamism_test_utils.if_torch_ge(
              (2, 16), entries, require_attr="nn.functional.relu"
          ),
          entries,
      )

  @parameterized.named_parameters(
      ("in_tree_google3", None, True),
      ("oss_0_0_50", "0.0.50", False),
      ("oss_0_0_53_1", "0.0.53.1", False),
      ("oss_0_0_54", "0.0.54", True),
      ("oss_0_0_55", "0.0.55", True),
  )
  def test_supports_1byte_multi_dim_layout_by_libtpu_version(
      self,
      version: str | None,
      expected: bool,
  ):
    fake_libtpu = (
        None if version is None else types.SimpleNamespace(__version__=version)
    )
    with mock.patch.dict(sys.modules, {"libtpu": fake_libtpu}):
      self.assertEqual(
          dynamism_test_utils.supports_1byte_multi_dim_layout(), expected
      )

  @parameterized.parameters(
      ("abs", dynamism_test_utils.COMPILE),
      ("isnan", dynamism_test_utils.COMPILE),
      ("clamp", dynamism_test_utils.COMPILE_GRAD),
  )
  def test_verify_op_supports_dynamism_denies_1byte_ops_on_old_libtpu(
      self,
      op_name: str,
      mode: dynamism_test_utils.DynamismMode,
  ):
    fake_libtpu = types.SimpleNamespace(__version__="0.0.53.1")
    with mock.patch.dict(sys.modules, {"libtpu": fake_libtpu}):
      skip = dynamism_test_utils.verify_op_supports_dynamism(
          op_testing._get_op(op_name), mode=mode
      )
    self.assertIsNotNone(skip)
    self.assertEqual(
        skip.category, dynamism_test_utils.SkipCategory.DENY_LISTED
    )

  @parameterized.product(
      version=(None, "0.0.54"),
      op_and_mode=(
          ("abs", dynamism_test_utils.COMPILE),
          ("isnan", dynamism_test_utils.COMPILE),
          ("clamp", dynamism_test_utils.COMPILE_GRAD),
      ),
  )
  def test_verify_op_supports_dynamism_allows_1byte_ops_on_new_libtpu(
      self,
      version: str | None,
      op_and_mode: tuple[str, dynamism_test_utils.DynamismMode],
  ):
    op_name, mode = op_and_mode
    fake_libtpu = (
        None if version is None else types.SimpleNamespace(__version__=version)
    )
    with mock.patch.dict(sys.modules, {"libtpu": fake_libtpu}):
      skip = dynamism_test_utils.verify_op_supports_dynamism(
          op_testing._get_op(op_name), mode=mode
      )
    self.assertIsNone(skip)


class CoupledDimDiscoveryTest(seed_test_utils.RepeatableTest):

  def test_collect_tensors_orders_kwargs_and_excludes_out(self):
    t_in = torch.zeros(2, 3)
    t_arg = torch.zeros(3, 4)
    t_alpha = torch.zeros(1)
    t_beta = torch.zeros(2, 4)
    t_out = torch.zeros(2, 4)
    op_args = dynamism_test_utils._OpArgs(  # pylint: disable=protected-access
        input_value=t_in,
        args=(t_arg, "non_tensor", 5),
        kwargs={"out": t_out, "beta": t_beta, "alpha": t_alpha, "scale": 2.0},
    )
    collected = dynamism_test_utils._collect_tensors(op_args)  # pylint: disable=protected-access
    self.assertLen(collected, 4)
    self.assertIs(collected[0], t_in)
    self.assertIs(collected[1], t_arg)
    self.assertIs(collected[2], t_alpha)
    self.assertIs(collected[3], t_beta)

  def test_run_fake_op_allocates_distinct_symbols_and_keeps_out_static(self):
    lhs = torch.ones(4, 4)
    rhs = torch.ones(4, 4)
    out = torch.empty(4, 4)
    op_args = dynamism_test_utils._OpArgs(  # pylint: disable=protected-access
        input_value=lhs,
        args=(rhs,),
        kwargs={"out": out},
    )
    t0d0 = dynamism_test_utils.TensorDim(0, 0)
    t1d1 = dynamism_test_utils.TensorDim(1, 1)
    _, initial_syms = dynamism_test_utils._run_fake_op(  # pylint: disable=protected-access
        torch.add,
        op_args,
        mode=dynamism_test_utils.DynamismMode.COMPILE,
        dynamic_dims={t0d0, t1d1},
    )
    self.assertSameElements(initial_syms.keys(), [t0d0, t1d1])
    self.assertNotEqual(initial_syms[t0d0], initial_syms[t1d1])

  def test_discover_coupled_dims_matmul(self):
    mm_op = op_testing._get_op("mm")
    dyn_info = dynamism_test_utils.DynamicOpInfo.get(mm_op)
    lhs = torch.ones(3, 4)
    rhs = torch.ones(4, 5)
    candidates = list(dyn_info.get_candidate_dims(lhs, (rhs,)))
    op_args = dynamism_test_utils._OpArgs(lhs, (rhs,), {})  # pylint: disable=protected-access
    tensors = dynamism_test_utils._collect_tensors(op_args)  # pylint: disable=protected-access

    discovered = dyn_info._discover_coupled_dims(  # pylint: disable=protected-access
        candidates,
        tensors,
        op_args,
        mm_op,
        dynamism_test_utils.DynamismMode.COMPILE,
    )
    t0d0 = dynamism_test_utils.TensorDim(0, 0)
    t0d1 = dynamism_test_utils.TensorDim(0, 1)
    t1d0 = dynamism_test_utils.TensorDim(1, 0)
    self.assertDictEqual(
        discovered,
        {
            t0d0: (t0d0,),
            t0d1: (t0d1, t1d0),
        },
    )

  def test_discover_coupled_dims_baddbmm(self):
    baddbmm_op = op_testing._get_op("baddbmm")
    dyn_info = dynamism_test_utils.DynamicOpInfo.get(baddbmm_op)
    self_t = torch.ones(2, 3, 5)
    batch1 = torch.ones(2, 3, 4)
    batch2 = torch.ones(2, 4, 5)
    candidates = list(dyn_info.get_candidate_dims(self_t, (batch1, batch2)))
    op_args = dynamism_test_utils._OpArgs(self_t, (batch1, batch2), {})  # pylint: disable=protected-access
    tensors = dynamism_test_utils._collect_tensors(op_args)  # pylint: disable=protected-access

    discovered = dyn_info._discover_coupled_dims(  # pylint: disable=protected-access
        candidates,
        tensors,
        op_args,
        baddbmm_op,
        dynamism_test_utils.DynamismMode.COMPILE,
    )
    t0d0 = dynamism_test_utils.TensorDim(0, 0)
    t0d1 = dynamism_test_utils.TensorDim(0, 1)
    t0d2 = dynamism_test_utils.TensorDim(0, 2)
    t1d0 = dynamism_test_utils.TensorDim(1, 0)
    t1d1 = dynamism_test_utils.TensorDim(1, 1)
    t2d0 = dynamism_test_utils.TensorDim(2, 0)
    t2d2 = dynamism_test_utils.TensorDim(2, 2)
    self.assertDictEqual(
        discovered,
        {
            t0d0: (t0d0, t1d0, t2d0),
            t0d1: (t0d1, t1d1),
            t0d2: (t0d2, t2d2),
        },
    )

  def test_discover_coupled_dims_keyword_tensor_args(self):
    add_op = op_testing._get_op("add")
    dyn_info = dynamism_test_utils.DynamicOpInfo.get(add_op)
    lhs = torch.ones(3, 4)
    rhs = torch.ones(3, 4)
    candidates = list(dyn_info.get_candidate_dims(lhs, ()))
    op_args = dynamism_test_utils._OpArgs(lhs, (), {"other": rhs})  # pylint: disable=protected-access
    tensors = dynamism_test_utils._collect_tensors(op_args)  # pylint: disable=protected-access

    discovered = dyn_info._discover_coupled_dims(  # pylint: disable=protected-access
        candidates,
        tensors,
        op_args,
        torch.add,
        dynamism_test_utils.DynamismMode.COMPILE,
    )
    t0d0 = dynamism_test_utils.TensorDim(0, 0)
    t0d1 = dynamism_test_utils.TensorDim(0, 1)
    t1d0 = dynamism_test_utils.TensorDim(1, 0)
    t1d1 = dynamism_test_utils.TensorDim(1, 1)
    self.assertDictEqual(
        discovered,
        {
            t0d0: (t0d0, t1d0),
            t0d1: (t0d1, t1d1),
        },
    )

  def test_discover_coupled_dims_respects_static_tensor_indices(self):
    conv2d_op = op_testing._get_op("nn.functional.conv2d")
    dyn_info = dynamism_test_utils.DynamicOpInfo.get(conv2d_op)
    # Batch size (4) matches out_channels (4) on weight, but weight must stay
    # static via ConvolutionDynamicOpInfo._static_tensor_indices.
    inp = torch.ones(4, 3, 6, 6)
    weight = torch.ones(4, 3, 3, 3)
    candidates = list(dyn_info.get_candidate_dims(inp, (weight,)))
    op_args = dynamism_test_utils._OpArgs(inp, (weight,), {})  # pylint: disable=protected-access
    tensors = dynamism_test_utils._collect_tensors(op_args)  # pylint: disable=protected-access

    discovered = dyn_info._discover_coupled_dims(  # pylint: disable=protected-access
        candidates,
        tensors,
        op_args,
        torch.nn.functional.conv2d,
        dynamism_test_utils.DynamismMode.COMPILE,
    )
    t0d0 = dynamism_test_utils.TensorDim(0, 0)
    t0d2 = dynamism_test_utils.TensorDim(0, 2)
    t0d3 = dynamism_test_utils.TensorDim(0, 3)
    self.assertDictEqual(
        discovered,
        {
            t0d0: (t0d0,),
            t0d2: (t0d2,),
            t0d3: (t0d3,),
        },
    )

  def _discover_fused_moving_avg_obs_fq_helper_coupled_dims(
      self, num_buffer_channels: int, per_row_fq: bool
  ):
    fq_op = op_testing._get_op("_fused_moving_avg_obs_fq_helper")
    dyn_info = dynamism_test_utils.DynamicOpInfo.get(fq_op)
    inp = torch.ones(3, 5)
    args = (
        torch.tensor([1]),
        torch.tensor([1]),
        torch.full((num_buffer_channels,), -1.0),
        torch.full((num_buffer_channels,), 1.0),
        torch.full((num_buffer_channels,), 0.1),
        torch.zeros((num_buffer_channels,), dtype=torch.int32),
        0.01,
        0,
        255,
        -1,
        per_row_fq,
        False,
    )
    candidates = list(dyn_info.get_candidate_dims(inp, args))
    op_args = dynamism_test_utils._OpArgs(inp, args, {})  # pylint: disable=protected-access
    tensors = dynamism_test_utils._collect_tensors(op_args)  # pylint: disable=protected-access
    return dyn_info._discover_coupled_dims(  # pylint: disable=protected-access
        candidates,
        tensors,
        op_args,
        fq_op.op,
        dynamism_test_utils.DynamismMode.COMPILE,
    )

  def test_discover_coupled_dims_fused_moving_avg_obs_fq_helper_per_channel(
      self,
  ):
    discovered = self._discover_fused_moving_avg_obs_fq_helper_coupled_dims(
        num_buffer_channels=5, per_row_fq=True
    )
    t0d0 = dynamism_test_utils.TensorDim(0, 0)
    t0d1 = dynamism_test_utils.TensorDim(0, 1)
    t3d0 = dynamism_test_utils.TensorDim(3, 0)
    t4d0 = dynamism_test_utils.TensorDim(4, 0)
    t5d0 = dynamism_test_utils.TensorDim(5, 0)
    t6d0 = dynamism_test_utils.TensorDim(6, 0)
    self.assertDictEqual(
        discovered,
        {
            t0d0: (t0d0,),
            t0d1: (t0d1, t3d0, t4d0, t5d0, t6d0),
        },
    )

  def test_discover_coupled_dims_fused_moving_avg_obs_fq_helper_per_tensor(
      self,
  ):
    discovered = self._discover_fused_moving_avg_obs_fq_helper_coupled_dims(
        num_buffer_channels=1, per_row_fq=False
    )
    t0d0 = dynamism_test_utils.TensorDim(0, 0)
    t0d1 = dynamism_test_utils.TensorDim(0, 1)
    self.assertDictEqual(discovered, {t0d0: (t0d0,), t0d1: (t0d1,)})

  def test_discover_coupled_dims_fused_moving_avg_obs_fq_helper_uninitialized(
      self,
  ):
    # Empty buffers are uninitialized, so they are not coupled.
    discovered = self._discover_fused_moving_avg_obs_fq_helper_coupled_dims(
        num_buffer_channels=0, per_row_fq=True
    )
    t0d0 = dynamism_test_utils.TensorDim(0, 0)
    t0d1 = dynamism_test_utils.TensorDim(0, 1)
    self.assertDictEqual(discovered, {t0d0: (t0d0,), t0d1: (t0d1,)})

  def test_validate_coupled_plans_filters_specialized_dims(self):
    add_op = op_testing._get_op("add")
    dyn_info = dynamism_test_utils.DynamicOpInfo(add_op)
    inp = torch.ones(3, 4)
    candidates = list(dyn_info.get_candidate_dims(inp, ()))
    op_args = dynamism_test_utils._OpArgs(inp, (), {})  # pylint: disable=protected-access
    tensors = dynamism_test_utils._collect_tensors(op_args)  # pylint: disable=protected-access

    def specialize_dim0(x):
      if x.shape[0] != 3:
        raise ValueError("dim 0 must be 3")
      return x + 1

    discovered = dyn_info._discover_coupled_dims(  # pylint: disable=protected-access
        candidates,
        tensors,
        op_args,
        specialize_dim0,
        dynamism_test_utils.DynamismMode.COMPILE,
    )
    plans = dyn_info._validate_coupled_plans(  # pylint: disable=protected-access
        candidates,
        discovered,
        op_args,
        specialize_dim0,
        dynamism_test_utils.DynamismMode.COMPILE,
    )
    t0d1 = dynamism_test_utils.TensorDim(0, 1)
    self.assertEqual(
        plans,
        (
            dynamism_test_utils.DynamicMarkingPlan(
                label="t0d1",
                tensor_dims=(t0d1,),
                coupled_dims=(t0d1,),
            ),
        ),
    )

  def test_validate_coupled_plans_eager_vs_compile_modes(self):
    mm_op = op_testing._get_op("mm")
    dyn_info = dynamism_test_utils.DynamicOpInfo(mm_op)
    lhs = torch.ones(3, 4)
    rhs = torch.ones(4, 5)
    candidates = list(dyn_info.get_candidate_dims(lhs, (rhs,)))
    op_args = dynamism_test_utils._OpArgs(lhs, (rhs,), {})  # pylint: disable=protected-access
    tensors = dynamism_test_utils._collect_tensors(op_args)  # pylint: disable=protected-access

    t0d0 = dynamism_test_utils.TensorDim(0, 0)
    t0d1 = dynamism_test_utils.TensorDim(0, 1)
    t1d0 = dynamism_test_utils.TensorDim(1, 0)

    proposed_eager = dyn_info._discover_coupled_dims(  # pylint: disable=protected-access
        candidates,
        tensors,
        op_args,
        torch.mm,
        dynamism_test_utils.DynamismMode.EAGER,
    )
    plans_eager = dyn_info._validate_coupled_plans(  # pylint: disable=protected-access
        candidates,
        proposed_eager,
        op_args,
        torch.mm,
        dynamism_test_utils.DynamismMode.EAGER,
    )
    self.assertEqual(
        plans_eager,
        (
            dynamism_test_utils.DynamicMarkingPlan(
                label="t0d0",
                tensor_dims=(t0d0,),
                coupled_dims=(t0d0,),
            ),
            dynamism_test_utils.DynamicMarkingPlan(
                label="t0d1",
                tensor_dims=(t0d1,),
                coupled_dims=(t0d1, t1d0),
            ),
        ),
    )

    proposed_compile = dyn_info._discover_coupled_dims(  # pylint: disable=protected-access
        candidates,
        tensors,
        op_args,
        torch.mm,
        dynamism_test_utils.DynamismMode.COMPILE,
    )
    plans_compile = dyn_info._validate_coupled_plans(  # pylint: disable=protected-access
        candidates,
        proposed_compile,
        op_args,
        torch.mm,
        dynamism_test_utils.DynamismMode.COMPILE,
    )
    self.assertEqual(
        plans_compile,
        (
            dynamism_test_utils.DynamicMarkingPlan(
                label="t0d0",
                tensor_dims=(t0d0,),
                coupled_dims=(t0d0,),
            ),
            dynamism_test_utils.DynamicMarkingPlan(
                label="t0d1",
                tensor_dims=(t0d1,),
                coupled_dims=(t0d1, t1d0),
            ),
            dynamism_test_utils.DynamicMarkingPlan(
                label="t0d0_t0d1",
                tensor_dims=(t0d0, t0d1),
                coupled_dims=(t0d0, t0d1, t1d0),
            ),
        ),
    )

  def test_is_valid_coupled_plan_upper_bound_guards(self):
    abs_op = op_testing._get_op("abs")
    dyn_info = dynamism_test_utils.DynamicOpInfo(abs_op)
    inp = torch.ones(4, 5)
    op_args = dynamism_test_utils._OpArgs(inp, (), {})  # pylint: disable=protected-access
    t0d0 = dynamism_test_utils.TensorDim(0, 0)

    def guard_mod3_eq_1(x):
      if x.shape[0] % 3 != 1:
        raise ValueError("dim 0 mod 3 must be 1")
      return x + 1

    # Both bucket (128 % 3 == 2) and fallback (8 % 3 == 2) upper bounds
    # violate Mod(s0, 3) == 1, so COMPILE validation must reject.
    self.assertFalse(
        dyn_info._is_valid_coupled_plan(  # pylint: disable=protected-access
            guard_mod3_eq_1,
            op_args,
            (t0d0,),
            dynamism_test_utils.DynamismMode.COMPILE,
        )
    )

  def test_is_valid_coupled_plan_compile_grad_checks_backward(self):
    abs_op = op_testing._get_op("abs")
    dyn_info = dynamism_test_utils.DynamicOpInfo(abs_op)
    inp = torch.ones(3, 4, dtype=torch.float32)
    op_args = dynamism_test_utils._OpArgs(inp, (), {})  # pylint: disable=protected-access
    t0d0 = dynamism_test_utils.TensorDim(0, 0)

    class _SpecializeBackwardFn(torch.autograd.Function):

      @staticmethod
      def forward(ctx, x):
        del ctx
        return x.clone()

      @staticmethod
      def backward(ctx, grad_output):
        del ctx
        if grad_output.shape[0] != 3:
          raise RuntimeError("backward requires static dim 0 == 3")
        return grad_output

    op_fn = _SpecializeBackwardFn.apply
    self.assertTrue(
        dyn_info._is_valid_coupled_plan(  # pylint: disable=protected-access
            op_fn,
            op_args,
            (t0d0,),
            dynamism_test_utils.DynamismMode.COMPILE,
        )
    )
    self.assertFalse(
        dyn_info._is_valid_coupled_plan(  # pylint: disable=protected-access
            op_fn,
            op_args,
            (t0d0,),
            dynamism_test_utils.DynamismMode.COMPILE_GRAD,
        )
    )

  def test_generate_exhaustive_marking_plans(self):
    baddbmm_op = op_testing._get_op("baddbmm")
    self_t = torch.ones(2, 3, 5)
    batch1 = torch.ones(2, 3, 4)
    batch2 = torch.ones(2, 4, 5)
    plans = dynamism_test_utils.generate_exhaustive_input_marking_plans(
        baddbmm_op,
        self_t,
        (batch1, batch2),
        mode=dynamism_test_utils.DynamismMode.COMPILE,
        kwargs={},
    )
    t0d0 = dynamism_test_utils.TensorDim(0, 0)
    t0d1 = dynamism_test_utils.TensorDim(0, 1)
    t0d2 = dynamism_test_utils.TensorDim(0, 2)
    t1d0 = dynamism_test_utils.TensorDim(1, 0)
    t1d1 = dynamism_test_utils.TensorDim(1, 1)
    t2d0 = dynamism_test_utils.TensorDim(2, 0)
    t2d2 = dynamism_test_utils.TensorDim(2, 2)
    self.assertEqual(
        plans,
        (
            dynamism_test_utils.DynamicMarkingPlan(
                label="t0d0",
                tensor_dims=(t0d0,),
                coupled_dims=(t0d0, t1d0, t2d0),
            ),
            dynamism_test_utils.DynamicMarkingPlan(
                label="t0d1",
                tensor_dims=(t0d1,),
                coupled_dims=(t0d1, t1d1),
            ),
            dynamism_test_utils.DynamicMarkingPlan(
                label="t0d2",
                tensor_dims=(t0d2,),
                coupled_dims=(t0d2, t2d2),
            ),
            dynamism_test_utils.DynamicMarkingPlan(
                label="t0d0_t0d1_t0d2",
                tensor_dims=(t0d0, t0d1, t0d2),
                coupled_dims=(t0d0, t0d1, t0d2, t1d0, t1d1, t2d0, t2d2),
            ),
        ),
    )

  @parameterized.parameters(
      dynamism_test_utils.DynamismMode.EAGER,
      dynamism_test_utils.DynamismMode.COMPILE,
  )
  def test_foreach_plan_couples_matching_list_elements(self, mode):
    foreach_add_op = op_testing._get_op("_foreach_add")
    self_list = [torch.ones(4, 3), torch.ones(5, 1), torch.ones(1, 6)]
    # Element 2 broadcasts from a lower rank.
    other_list = [torch.ones(4, 3), torch.ones(5, 1), torch.ones(6)]
    plans = dynamism_test_utils.generate_exhaustive_input_marking_plans(
        foreach_add_op, self_list, (other_list,), mode=mode
    )
    td = dynamism_test_utils.TensorDim
    self.assertEqual(
        plans,
        (
            dynamism_test_utils.DynamicMarkingPlan(
                label="t0d0_t1d0_t2d1",
                tensor_dims=(td(0, 0), td(1, 0), td(2, 1)),
                coupled_dims=(
                    td(0, 0),
                    td(1, 0),
                    td(2, 1),
                    td(3, 0),
                    td(4, 0),
                    td(5, 0),
                ),
            ),
        ),
    )

  def test_foreach_plan_couples_all_tensor_list_args(self):
    foreach_addcmul_op = op_testing._get_op("_foreach_addcmul")
    self_list = [torch.ones(4, 4), torch.ones(3, 3)]
    tensor1 = [torch.ones(4, 4), torch.ones(3, 3)]
    tensor2 = [torch.ones(4, 4), torch.ones(3, 3)]
    # The `scalars` tensor (one value per element) is a single tensor rather
    # than a tensor list, so it stays static.
    plans = dynamism_test_utils.generate_exhaustive_input_marking_plans(
        foreach_addcmul_op,
        self_list,
        (tensor1, tensor2, torch.ones(2)),
        mode=dynamism_test_utils.DynamismMode.EAGER,
    )
    td = dynamism_test_utils.TensorDim
    self.assertLen(plans, 1)
    self.assertEqual(
        plans[0].coupled_dims,
        (td(0, 0), td(1, 0), td(2, 0), td(3, 0), td(4, 0), td(5, 0)),
    )

  def test_weight_norm_backward_couples_saved_tensors(self):
    wn_bwd_op = op_testing._get_op("_weight_norm_interface_backward")
    grad_w = torch.ones(4, 6)
    saved_v = torch.ones(4, 6)
    saved_g = torch.ones(4, 1)
    saved_norms = torch.ones(4, 1)
    plans = dynamism_test_utils.generate_exhaustive_input_marking_plans(
        wn_bwd_op,
        grad_w,
        (saved_v, saved_g, saved_norms, 0),
        mode=dynamism_test_utils.DynamismMode.COMPILE,
    )
    td = dynamism_test_utils.TensorDim
    self.assertEqual(
        plans,
        (
            dynamism_test_utils.DynamicMarkingPlan(
                label="t0d0",
                tensor_dims=(td(0, 0),),
                coupled_dims=(td(0, 0), td(1, 0), td(2, 0), td(3, 0)),
            ),
            dynamism_test_utils.DynamicMarkingPlan(
                label="t0d1",
                tensor_dims=(td(0, 1),),
                coupled_dims=(td(0, 1), td(1, 1)),
            ),
            dynamism_test_utils.DynamicMarkingPlan(
                label="t0d0_t0d1",
                tensor_dims=(td(0, 0), td(0, 1)),
                coupled_dims=(
                    td(0, 0),
                    td(0, 1),
                    td(1, 0),
                    td(1, 1),
                    td(2, 0),
                    td(3, 0),
                ),
            ),
        ),
    )

  def test_weight_norm_backward_couples_1d_saved_tensors_on_last_dim(self):
    wn_bwd_op = op_testing._get_op("_weight_norm_interface_backward")
    grad_w = torch.ones(4, 6)
    saved_v = torch.ones(4, 6)
    saved_g = torch.ones(6)
    saved_norms = torch.ones(6)
    plans = dynamism_test_utils.generate_exhaustive_input_marking_plans(
        wn_bwd_op,
        grad_w,
        (saved_v, saved_g, saved_norms, 1),
        mode=dynamism_test_utils.DynamismMode.COMPILE,
    )
    td = dynamism_test_utils.TensorDim
    self.assertEqual(
        plans,
        (
            dynamism_test_utils.DynamicMarkingPlan(
                label="t0d0",
                tensor_dims=(td(0, 0),),
                coupled_dims=(td(0, 0), td(1, 0)),
            ),
            dynamism_test_utils.DynamicMarkingPlan(
                label="t0d1",
                tensor_dims=(td(0, 1),),
                coupled_dims=(td(0, 1), td(1, 1), td(2, 0), td(3, 0)),
            ),
            dynamism_test_utils.DynamicMarkingPlan(
                label="t0d0_t0d1",
                tensor_dims=(td(0, 0), td(0, 1)),
                coupled_dims=(
                    td(0, 0),
                    td(0, 1),
                    td(1, 0),
                    td(1, 1),
                    td(2, 0),
                    td(3, 0),
                ),
            ),
        ),
    )

  def test_generate_marking_plans_raises_untraceable_op_error(self):
    def untraceable_op(*args, **kwargs):
      del args, kwargs
      raise fake_tensor.DataDependentOutputException("synthetic_op")

    with self.assertRaises(  # ASSERT_RAISES_OK=Testing harness exception.
        dynamism_test_utils.UntraceableOpError
    ):
      dynamism_test_utils.generate_exhaustive_input_marking_plans(
          op_testing._get_op("abs"),
          torch.ones(4, 4),
          (),
          mode=dynamism_test_utils.DynamismMode.EAGER,
          op_func=untraceable_op,
      )


class UnboundedDynamicDualTest(op_testing.OpInfoTestBase):
  """Tests for unbounded-dynamic + static fallback wiring in do_test_op()."""

  def _exclude_non_float32(self) -> tuple[torch.dtype, ...]:
    op = op_testing._get_op("abs")
    all_dtypes = dict.fromkeys((*op_testing.ALL_NUMERIC_DTYPES, *op.dtypes))
    return tuple(d for d in all_dtypes if d != torch.float32)

  def _run_abs_op(
      self,
      *,
      mode: op_testing.UnboundedDynamicKernelTestMode,
      hits_delta: int,
      env: Mapping[str, str],
      extra_flags: Mapping[str, Any] | None = None,
  ) -> None:
    hits = [10]

    def _fake_sub_test(*_args, **_kwargs):
      hits[0] += hits_delta

    flag_kwargs: dict[str, Any] = {
        "test_mode": op_testing.TestMode.TORCH_TPU_VS_GPU,
        "dtypes": ["all"],
        "max_samples_per_op_dtype": -1,
        **(extra_flags or {}),
    }
    fake_pair = [(
        op_testing.OpInput(FakeSample("s0", torch.tensor([1.0]), (), {})),
        op_testing.OpOutput(torch.tensor([1.0])),
    )]
    with (
        mock.patch.dict(os.environ, env, clear=True),
        flagsaver.flagsaver(**flag_kwargs),
        mock.patch.object(torch.accelerator, "synchronize"),
        mock.patch.object(
            op_testing, "_unbounded_dynamic_hits", side_effect=lambda: hits[0]
        ),
        mock.patch.object(
            self, "_get_golden_input_output_pairs", return_value=fake_pair
        ),
        mock.patch.object(self, "_sub_test", side_effect=_fake_sub_test),
    ):
      self.do_test_op(
          "abs",
          exclude_dtypes=self._exclude_non_float32(),
          check_out_variant=False,
          unbounded_dynamic_kernel_mode=mode,
      )

  def test_primary_records_manifests_and_validates_hits(self):
    expected_id = f"{type(self).__name__}.{self._testMethodName}"
    with tempfile.TemporaryDirectory() as tmp_dir:
      static_manifest = os.path.join(tmp_dir, "static.txt")
      all_manifest = os.path.join(tmp_dir, "all.txt")
      primary_env = {
          unbounded_dynamic_test_launcher.PHASE_ENV_VAR: (
              unbounded_dynamic_test_launcher.PHASE_PRIMARY
          ),
          unbounded_dynamic_test_launcher.STATIC_MANIFEST_ENV_VAR: (
              static_manifest
          ),
          unbounded_dynamic_test_launcher.ALL_MANIFEST_ENV_VAR: all_manifest,
      }
      self._run_abs_op(
          mode=op_testing.UnboundedDynamicKernelTestMode.NOT_REQUIRED,
          hits_delta=1,
          env=primary_env,
      )
      self.assertEqual(
          unbounded_dynamic_test_launcher._read_manifest(static_manifest),
          [expected_id],
      )
      self.assertEmpty(
          unbounded_dynamic_test_launcher._read_manifest(all_manifest)
      )

      self._do_test_op_called = False
      self._run_abs_op(
          mode=op_testing.UnboundedDynamicKernelTestMode.OPTIONAL,
          hits_delta=0,
          env=primary_env,
      )
      self.assertEqual(
          unbounded_dynamic_test_launcher._read_manifest(all_manifest),
          [expected_id],
      )

    self._do_test_op_called = False
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Testing harness failure.
        self.failureException, "No unbounded dynamic kernel served"
    ):
      self._run_abs_op(
          mode=op_testing.UnboundedDynamicKernelTestMode.REQUIRED,
          hits_delta=0,
          env={
              unbounded_dynamic_test_launcher.PHASE_ENV_VAR: (
                  unbounded_dynamic_test_launcher.PHASE_PRIMARY
              )
          },
      )

    self._do_test_op_called = False
    self._run_abs_op(
        mode=op_testing.UnboundedDynamicKernelTestMode.REQUIRED,
        hits_delta=0,
        env={},
        extra_flags={"max_samples_per_op_dtype": 5},
    )

  def test_followup_none_and_all_validation(self):
    none_env = {
        unbounded_dynamic_test_launcher.PHASE_ENV_VAR: (
            unbounded_dynamic_test_launcher.PHASE_FOLLOWUP
        ),
        unbounded_dynamic_test_launcher.UNBOUNDED_DYNAMIC_KERNELS_ENV_VAR: (
            "none"
        ),
    }
    self._run_abs_op(
        mode=op_testing.UnboundedDynamicKernelTestMode.REQUIRED,
        hits_delta=0,
        env=none_env,
    )
    self._do_test_op_called = False
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Testing harness failure.
        self.failureException, "static fallback pass"
    ):
      self._run_abs_op(
          mode=op_testing.UnboundedDynamicKernelTestMode.REQUIRED,
          hits_delta=1,
          env=none_env,
      )

    all_env = {
        unbounded_dynamic_test_launcher.PHASE_ENV_VAR: (
            unbounded_dynamic_test_launcher.PHASE_FOLLOWUP
        ),
        unbounded_dynamic_test_launcher.UNBOUNDED_DYNAMIC_KERNELS_ENV_VAR: (
            "all"
        ),
    }
    self._do_test_op_called = False
    self._run_abs_op(
        mode=op_testing.UnboundedDynamicKernelTestMode.OPTIONAL,
        hits_delta=1,
        env=all_env,
    )
    self._do_test_op_called = False
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Testing harness failure.
        self.failureException, "No unbounded dynamic kernel served"
    ):
      self._run_abs_op(
          mode=op_testing.UnboundedDynamicKernelTestMode.OPTIONAL,
          hits_delta=0,
          env=all_env,
      )

  def test_tear_down_test_module_skips_in_followup_phase(self):
    with (
        mock.patch.dict(
            os.environ,
            {
                unbounded_dynamic_test_launcher.PHASE_ENV_VAR: (
                    unbounded_dynamic_test_launcher.PHASE_FOLLOWUP
                )
            },
        ),
        mock.patch.object(op_testing, "_save_op_coverage") as mock_op_cov,
        mock.patch.object(
            op_testing, "_save_dynamism_coverage"
        ) as mock_dyn_cov,
    ):
      op_testing.tear_down_test_module()
    mock_op_cov.assert_not_called()
    mock_dyn_cov.assert_not_called()


if __name__ == "__main__":
  absltest.main()
