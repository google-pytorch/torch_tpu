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

"""Unit tests for error_coverage_lib, which don't need a TPU."""

from collections.abc import Mapping, Sequence
import os
import time
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from tests import error_coverage_lib
from tests import repo_paths


class GetErrorMacroLocsTest(parameterized.TestCase):  # ABSLTEST_OK=No RNG used.

  def test_skips_test_files(self):
    self.assertEqual(error_coverage_lib.get_error_macro_locs("foo_test.cc"), [])
    self.assertEqual(
        error_coverage_lib.get_error_macro_locs("foo_test_helper.h"), []
    )

  def test_finds_macros_outside_comments_and_preprocessor_directives(self):
    cpp_file = self.create_tempfile(
        "sample.cc",
        content="""\
// TT_ERROR(error::kInternal) in single-line comment
#define MY_MACRO(x) \\
  if (x) \\
    return TT_ERROR(error::kInternal)

absl::Status Foo(int x) {
  if (x < 0) {
    return TT_ERROR(error::kInvalidArgument);
  }
  static_assert(
      true,
      "  return TT_ERROR(error::kInternal) << \\"message\\";");
  TT_RET_CHECK(x != 0, error::kInternal);  // ERROR_COV_INFEASIBLE=reason
  return absl::OkStatus();
}
""",
    )
    locs = error_coverage_lib.get_error_macro_locs(cpp_file.full_path)
    self.assertEqual(
        [(loc.line_num, loc.cov_feasible, loc.macro) for loc in locs],
        [
            (8, True, "TT_ERROR"),
            (13, False, "TT_RET_CHECK"),
        ],
    )

  def test_ignores_multiline_block_comments_but_keeps_string_literals(self):
    cpp_file = self.create_tempfile(
        "comments.cc",
        content="""\
/*
  return TT_ERROR(error::kInternal);
  #if TT_TORCH_VERSION_GE(2, 16)
*/
absl::Status Foo() {
  const char* s = "/* not a comment";
  return TT_ERROR(error::kInvalidArgument) << s;
}
absl::Status Bar() {
  /* inline comment */ return TT_RET_CHECK(false, error::kInternal);
}
""",
    )
    locs = error_coverage_lib.get_error_macro_locs(
        cpp_file.full_path, torch_version=(2, 14)
    )
    self.assertEqual(
        [(loc.line_num, loc.macro) for loc in locs],
        [(7, "TT_ERROR"), (10, "TT_RET_CHECK")],
    )

  def test_multiline_define_with_block_comment_continuations(self):
    cpp_file = self.create_tempfile(
        "macro_comment.h",
        content="""\
#define MY_KERNEL(x) \\
  /* Multi-line block comment inside a macro \\
   * with trailing backslash continuations. \\
   */ \\
  do { \\
    if (!(x)) { \\
      return TT_ERROR(error::kInternal); \\
    } \\
  } while (0)

absl::Status RealFunc() {
  return TT_ERROR(error::kInvalidArgument);
}
""",
    )
    locs = error_coverage_lib.get_error_macro_locs(
        cpp_file.full_path, torch_version=(2, 16)
    )
    self.assertEqual(
        [(loc.line_num, loc.macro) for loc in locs],
        [(12, "TT_ERROR")],
    )

  @parameterized.named_parameters(
      ("older_2_14", (2, 14), [2, 11, 14, 23, 30, 32]),
      ("middle_2_15", (2, 15), [2, 9, 18, 23, 27, 30, 32]),
      ("newer_2_16", (2, 16), [2, 6, 21, 23, 27, 30, 32]),
      ("unfiltered", None, [2, 6, 9, 11, 14, 18, 21, 23, 27, 30, 32]),
  )
  def test_filters_torch_version_preprocessor_branches(
      self, torch_version, expected_lines
  ):
    cpp_file = self.create_tempfile(
        "versioned.cc",
        content="""\
absl::Status Always() {
  return TT_ERROR(error::kInternal);
}
#if TT_TORCH_VERSION_GE(2, 16)  // trailing comment
absl::Status V16() {
  return TT_ERROR(error::kInvalidArgument);
}
#elif TT_TORCH_VERSION_GE(2, 15)
absl::Status V15() { return TT_RET_CHECK(false, error::kInternal); }
#else
absl::Status Old() { return TT_CHECK_THROW(false, error::kInternal); }
#endif
#if !TT_TORCH_VERSION_GE(2, 15)
absl::Status Pre15() { return TT_ERROR(error::kInternal); }
#endif
#if TT_TORCH_VERSION_GE(2, 15) && \\
    !TT_TORCH_VERSION_GE(2, 16)
absl::Status Only15() { return TT_ERROR(error::kInternal); }
#endif
#if defined(FOO) && TT_TORCH_VERSION_GE(2, 16)
absl::Status FooAnd16() { return TT_ERROR(error::kInternal); }
#else
absl::Status NotFooOrOld() { return TT_ERROR(error::kInternal); }
#endif
#if !(TT_TORCH_VERSION_GE(2, 15) && TT_TORCH_VERSION_GE(2, 14))
#else
absl::Status Inverted() { return TT_ERROR(error::kInternal); }
#endif
#ifdef UNKNOWN_FEATURE
absl::Status UnknownA() { return TT_ERROR(error::kInternal); }
#else
absl::Status UnknownB() { return TT_ERROR(error::kInternal); }
#endif
""",
    )
    locs = error_coverage_lib.get_error_macro_locs(
        cpp_file.full_path, torch_version=torch_version
    )
    self.assertEqual([loc.line_num for loc in locs], expected_lines)


class CanonicalizePathTest(absltest.TestCase):  # ABSLTEST_OK=No RNG used.

  def test_strips_google3_repo_path(self):
    self.assertEqual(
        error_coverage_lib.canonicalize_path(
            "third_party/py/torch_tpu/csrc/eager/foo.cc"
        ),
        "csrc/eager/foo.cc",
    )

  def test_maps_oss_overlay_to_its_exported_path(self):
    self.assertEqual(
        error_coverage_lib.canonicalize_path(
            "oss/torch_tpu/csrc/common/environment.cc"
        ),
        "csrc/common/environment.cc",
    )
    self.assertEqual(
        error_coverage_lib.canonicalize_path(
            "third_party/py/torch_tpu/oss/torch_tpu/csrc/common/environment.cc"
        ),
        "csrc/common/environment.cc",
    )

  def test_strips_leading_current_directory(self):
    self.assertEqual(
        error_coverage_lib.canonicalize_path("./csrc/common/aten_utils.h"),
        "csrc/common/aten_utils.h",
    )

  def test_keeps_oss_overlay_paths_outside_csrc(self):
    # Copybara moves only oss/torch_tpu/csrc/ to the repository root.
    self.assertEqual(
        error_coverage_lib.canonicalize_path("oss/torch_tpu/_internal/foo.cc"),
        "oss/torch_tpu/_internal/foo.cc",
    )

  def test_keeps_canonical_paths(self):
    self.assertEqual(
        error_coverage_lib.canonicalize_path("csrc/eager/foo.cc"),
        "csrc/eager/foo.cc",
    )
    self.assertEqual(
        error_coverage_lib.canonicalize_path("src/torch_tpu/foo.cc"),
        "src/torch_tpu/foo.cc",
    )


class ParseCovOutputTest(absltest.TestCase):  # ABSLTEST_OK=No RNG used.

  def test_canonicalizes_google3_and_oss_paths(self):
    output = """\
Covered third_party/py/torch_tpu/csrc/eager/foo.cc:12
some other line
Covered csrc/eager/bar.cc:34
Covered third_party/py/torch_tpu/oss/torch_tpu/csrc/common/environment.cc:5
Covered csrc/eager/bar.cc:34
"""
    self.assertEqual(
        error_coverage_lib.parse_cov_output(output),
        {
            error_coverage_lib.SourceLoc("csrc/eager/foo.cc", 12),
            error_coverage_lib.SourceLoc("csrc/eager/bar.cc", 34),
            error_coverage_lib.SourceLoc("csrc/common/environment.cc", 5),
        },
    )


class GetFileToLocsTest(absltest.TestCase):  # ABSLTEST_OK=No RNG used.

  def _create_file(self, repo_root: str, path: str, content: str) -> None:
    full_path = os.path.join(repo_root, path)
    os.makedirs(os.path.dirname(full_path), exist_ok=True)
    with open(full_path, "w") as f:
      f.write(content)

  def test_scans_repo_with_canonical_keys_and_skips_non_repo_dirs(self):
    repo_root = self.create_tempdir().full_path
    macro = "absl::Status F() { return TT_ERROR(error::kInternal); }\n"
    self._create_file(repo_root, "csrc/eager/foo.cc", macro)
    self._create_file(repo_root, "csrc/eager/foo.h", "// No macros.\n")
    self._create_file(repo_root, "csrc/eager/foo_test.cc", macro)
    self._create_file(
        repo_root, "oss/torch_tpu/csrc/common/environment.cc", macro
    )
    # Directories that aren't part of the repository.
    self._create_file(
        repo_root, "tests/_foo.venv/lib/site-packages/x/y.h", macro
    )
    self._create_file(repo_root, "site-packages/z.h", macro)
    self._create_file(repo_root, "bazel-out/k8/bin/csrc/gen.cc", macro)
    self._create_file(repo_root, "blaze-bin/csrc/gen.cc", macro)
    self._create_file(repo_root, ".hidden/foo.cc", macro)

    file_to_locs = error_coverage_lib.get_file_to_locs(repo_root)

    self.assertCountEqual(
        file_to_locs.keys(),
        ["csrc/eager/foo.cc", "csrc/common/environment.cc"],
    )
    self.assertEqual(
        [loc.line_num for loc in file_to_locs["csrc/eager/foo.cc"]], [1]
    )

  def test_skips_internal_files(self):
    repo_root = self.create_tempdir().full_path
    macro = "absl::Status F() { return TT_ERROR(error::kInternal); }\n"
    self._create_file(repo_root, "csrc/eager/foo.cc", macro)
    self._create_file(repo_root, "google/csrc/foo.cc", macro)

    self.assertCountEqual(
        error_coverage_lib.get_file_to_locs(repo_root).keys(),
        ["csrc/eager/foo.cc"],
    )

  def test_rejects_paths_with_the_same_canonical_form(self):
    repo_root = self.create_tempdir().full_path
    macro = "absl::Status F() { return TT_ERROR(error::kInternal); }\n"
    self._create_file(repo_root, "csrc/common/environment.cc", macro)
    self._create_file(
        repo_root, "oss/torch_tpu/csrc/common/environment.cc", macro
    )

    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Tests the tool's own errors.
        ValueError, "csrc/common/environment.cc"
    ):
      error_coverage_lib.get_file_to_locs(repo_root)

  def test_tracks_files_whose_coverable_macros_are_all_version_gated(self):
    repo_root = self.create_tempdir().full_path
    self._create_file(
        repo_root,
        "csrc/ops/gated.cc",
        "#if TT_TORCH_VERSION_GE(2, 16)\n"
        "absl::Status F() { return TT_ERROR(error::kInternal); }\n"
        "#endif\n",
    )
    self._create_file(
        repo_root,
        "csrc/ops/mixed.cc",
        "absl::Status G() { TT_RETURN_IF_ERROR(absl::OkStatus()); }\n"
        "#if TT_TORCH_VERSION_GE(2, 16)\n"
        "absl::Status H() { return TT_ERROR(error::kInternal); }\n"
        "#endif\n",
    )
    self._create_file(
        repo_root,
        "csrc/ops/partial.cc",
        "absl::Status A() { return TT_ERROR(error::kInternal); }\n"
        "#if TT_TORCH_VERSION_GE(2, 16)\n"
        "absl::Status B() { return TT_ERROR(error::kInternal); }\n"
        "#endif\n",
    )
    self._create_file(
        repo_root,
        "csrc/ops/no_coverable.cc",
        "absl::Status C() { TT_RETURN_IF_ERROR(absl::OkStatus()); }\n",
    )
    self._create_file(
        repo_root,
        "google/csrc/internal_gated.cc",
        "#if TT_TORCH_VERSION_GE(2, 16)\n"
        "absl::Status D() { return TT_ERROR(error::kInternal); }\n"
        "#endif\n",
    )

    scan_old = error_coverage_lib.scan_repo_error_macros(
        repo_root, torch_version=(2, 14)
    )
    self.assertCountEqual(
        scan_old.file_to_locs.keys(),
        [
            "csrc/ops/mixed.cc",
            "csrc/ops/partial.cc",
            "csrc/ops/no_coverable.cc",
        ],
    )
    self.assertCountEqual(
        scan_old.version_gated_files,
        ["csrc/ops/gated.cc", "csrc/ops/mixed.cc", "csrc/ops/partial.cc"],
    )

    scan_new = error_coverage_lib.scan_repo_error_macros(
        repo_root, torch_version=(2, 16)
    )
    self.assertCountEqual(
        scan_new.file_to_locs.keys(),
        [
            "csrc/ops/gated.cc",
            "csrc/ops/mixed.cc",
            "csrc/ops/partial.cc",
            "csrc/ops/no_coverable.cc",
        ],
    )
    self.assertEmpty(scan_new.version_gated_files)

  def test_legacy_else_and_negated_branches_not_version_gated_on_latest(self):
    repo_root = self.create_tempdir().full_path
    self._create_file(
        repo_root,
        "csrc/ops/if_else.cc",
        "#if TT_TORCH_VERSION_GE(2, 16)\n"
        "absl::Status NewPath() { return TT_ERROR(error::kInternal); }\n"
        "#else\n"
        "absl::Status OldPath() { return TT_ERROR(error::kInternal); }\n"
        "#endif\n",
    )
    self._create_file(
        repo_root,
        "csrc/ops/legacy_only.cc",
        "#if !TT_TORCH_VERSION_GE(2, 15)\n"
        "absl::Status Legacy() { return TT_ERROR(error::kInternal); }\n"
        "#endif\n",
    )

    scan_old = error_coverage_lib.scan_repo_error_macros(
        repo_root, torch_version=(2, 14)
    )
    self.assertEqual(scan_old.version_gated_files, {"csrc/ops/if_else.cc"})

    scan_latest = error_coverage_lib.scan_repo_error_macros(
        repo_root, torch_version=(2, 16)
    )
    self.assertEmpty(scan_latest.version_gated_files)
    self.assertCountEqual(
        scan_latest.file_to_locs.keys(), ["csrc/ops/if_else.cc"]
    )


class GetPerFileCoverageTest(absltest.TestCase):  # ABSLTEST_OK=No RNG used.

  def test_maps_covered_lines_to_macros(self):
    file_to_locs = {
        "csrc/foo.cc": [
            error_coverage_lib.ErrorMacroLine(10, True, "TT_ERROR"),
            error_coverage_lib.ErrorMacroLine(20, False, "TT_RET_CHECK"),
            error_coverage_lib.ErrorMacroLine(30, True, "TT_ERROR"),
            error_coverage_lib.ErrorMacroLine(40, True, "TT_RETURN_IF_ERROR"),
        ],
    }
    # A multi-line macro is reported at its last line.
    covered = {error_coverage_lib.SourceLoc("csrc/foo.cc", 11)}

    [coverage] = error_coverage_lib.get_per_file_coverage(file_to_locs, covered)

    self.assertEqual(coverage.cpp_file, "csrc/foo.cc")
    self.assertEqual(coverage.to_dict(), {"infeasible": 1, "total": 3})


class RunCovTestsTest(parameterized.TestCase):  # ABSLTEST_OK=No RNG used.

  def test_runs_each_binary_with_cov_env_and_concatenates_stdout(self):
    repo_root = self.create_tempdir().full_path
    for i, binary in enumerate(error_coverage_lib.COV_TEST_BINARIES):
      path = os.path.join(repo_root, binary)
      os.makedirs(os.path.dirname(path), exist_ok=True)
      with open(path, "w") as f:
        f.write(f"""\
#!/bin/sh
echo "Covered csrc/f{i}.cc:$TORCH_TPU_ENABLE_DEBUG_CHECKS $1"
""")
      os.chmod(path, 0o755)

    output = error_coverage_lib.run_cov_tests(repo_root)

    self.assertEqual(
        output,
        "".join(
            f"Covered csrc/f{i}.cc:1 --test_mode=cov\n"
            for i in range(len(error_coverage_lib.COV_TEST_BINARIES))
        ),
    )

  def test_does_not_pass_the_test_runner_env_to_binaries(self):
    repo_root = self.create_tempdir().full_path
    for binary in error_coverage_lib.COV_TEST_BINARIES:
      path = os.path.join(repo_root, binary)
      os.makedirs(os.path.dirname(path), exist_ok=True)
      with open(path, "w") as f:
        f.write("""\
#!/bin/sh
echo "filter=${TESTBRIDGE_TEST_ONLY-unset}" \\
    "shards=${TEST_TOTAL_SHARDS-unset}" \\
    "index=${TEST_SHARD_INDEX-unset}" \\
    "status=${TEST_SHARD_STATUS_FILE-unset}" \\
    "xml=${XML_OUTPUT_FILE-unset}" \\
    "premature_exit=${TEST_PREMATURE_EXIT_FILE-unset}" \\
    "fail_fast=${TESTBRIDGE_TEST_RUNNER_FAIL_FAST-unset}"
""")
      os.chmod(path, 0o755)

    with mock.patch.dict(
        os.environ,
        {
            "TESTBRIDGE_TEST_ONLY": "ErrorCoverageTest.test_foo",
            "TEST_TOTAL_SHARDS": "2",
            "TEST_SHARD_INDEX": "1",
            "TEST_SHARD_STATUS_FILE": "/tmp/status",
            "XML_OUTPUT_FILE": "/tmp/test.xml",
            "TEST_PREMATURE_EXIT_FILE": "/tmp/premature_exit",
            "TESTBRIDGE_TEST_RUNNER_FAIL_FAST": "1",
        },
    ):
      output = error_coverage_lib.run_cov_tests(repo_root)

    self.assertEqual(
        output,
        "filter=unset shards=unset index=unset status=unset xml=unset"
        " premature_exit=unset fail_fast=unset\n"
        * len(error_coverage_lib.COV_TEST_BINARIES),
    )

  def test_raises_if_a_binary_fails(self):
    repo_root = self.create_tempdir().full_path
    for binary in error_coverage_lib.COV_TEST_BINARIES:
      path = os.path.join(repo_root, binary)
      os.makedirs(os.path.dirname(path), exist_ok=True)
      with open(path, "w") as f:
        f.write("#!/bin/sh\necho oops >&2\nexit 3\n")
      os.chmod(path, 0o755)

    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Tests the tool's own errors.
        RuntimeError, "oops"
    ):
      error_coverage_lib.run_cov_tests(repo_root)

  def test_raises_if_a_binary_is_missing(self):
    repo_root = self.create_tempdir().full_path

    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Tests the tool's own errors.
        FileNotFoundError, "errors_test_cov"
    ):
      error_coverage_lib.run_cov_tests(repo_root)

  def _write_cov_binaries(
      self, repo_root: str, scripts: Mapping[str, str]
  ) -> None:
    for binary, script in scripts.items():
      path = os.path.join(repo_root, binary)
      os.makedirs(os.path.dirname(path), exist_ok=True)
      with open(path, "w") as f:
        f.write(script)
      os.chmod(path, 0o755)

  @parameterized.named_parameters(
      dict(
          testcase_name="dedup_and_strip",
          device_count=8,
          env={"TPU_VISIBLE_DEVICES": " 2, 5 , 2, "},
          expected=("2", "5"),
      ),
      dict(
          testcase_name="devices_precedence_over_chips",
          device_count=8,
          env={"TPU_VISIBLE_DEVICES": "4,5", "TPU_VISIBLE_CHIPS": "1,3"},
          expected=("4", "5"),
      ),
      dict(
          testcase_name="whitespace_devices_falls_back_to_chips",
          device_count=8,
          env={"TPU_VISIBLE_DEVICES": " , ", "TPU_VISIBLE_CHIPS": "1,3"},
          expected=("1", "3"),
      ),
      dict(
          testcase_name="malformed_devices_falls_back_to_chips",
          device_count=8,
          env={"TPU_VISIBLE_DEVICES": "foo,bar", "TPU_VISIBLE_CHIPS": "1,3"},
          expected=("1", "3"),
      ),
      dict(
          testcase_name="malformed_devices_falls_back_to_device_count",
          device_count=3,
          env={"TPU_VISIBLE_DEVICES": "foo,bar"},
          expected=("0", "1", "2"),
      ),
      dict(
          testcase_name="capped_by_device_count",
          device_count=2,
          env={"TPU_VISIBLE_DEVICES": "0,1,2,3"},
          expected=("0", "1"),
      ),
      dict(
          testcase_name="from_device_count",
          device_count=4,
          env={},
          expected=("0", "1", "2", "3"),
      ),
      dict(
          testcase_name="empty_when_no_env_or_devices",
          device_count=0,
          env={},
          expected=(),
      ),
  )
  def test_get_visible_tpu_chips(self, device_count, env, expected):
    self.assertEqual(
        error_coverage_lib.get_visible_tpu_chips(
            device_count=device_count, env=env
        ),
        expected,
    )

  def test_shards_single_chip_binaries_in_parallel_across_visible_chips(self):
    repo_root = self.create_tempdir().full_path
    parent_tmpdir = self.create_tempdir().full_path
    self._write_cov_binaries(
        repo_root,
        {
            binary: (
                f'#!/bin/sh\necho "{binary}:dev=${{TPU_VISIBLE_DEVICES-unset}}:'
                "chips=${TPU_VISIBLE_CHIPS-unset}:"
                "shards=${TEST_TOTAL_SHARDS-unset}:"
                "idx=${TEST_SHARD_INDEX-unset}:"
                "tmp=${TEST_TMPDIR-unset}:tmpdir=${TMPDIR-unset}:"
                'inductor=${TORCHINDUCTOR_CACHE_DIR-unset}"\n'
            )
            for binary in error_coverage_lib.COV_TEST_BINARIES
        },
    )

    with mock.patch.dict(
        os.environ,
        {
            "PATH": os.environ.get("PATH", ""),
            "TPU_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7",
            "TEST_TMPDIR": parent_tmpdir,
        },
        clear=True,
    ):
      output = error_coverage_lib.run_cov_tests(
          repo_root,
          visible_tpu_chips=("0", "1", "2", "3", "4", "5", "6", "7"),
      )

    lines = output.splitlines()
    self.assertLen(lines, 5)
    self.assertEqual(
        lines[0],
        "tests/distributed/collective_errors_test_cov:dev=0,1,2,3,4,5,6,7:"
        f"chips=unset:shards=unset:idx=unset:tmp={parent_tmpdir}:"
        "tmpdir=unset:inductor=unset",
    )
    single_records = [
        dict(kv.split("=", 1) for kv in line.split(":")[1:])
        for line in lines[1:]
    ]
    self.assertStartsWith(lines[1], "tests/errors_test_cov:")
    self.assertStartsWith(lines[2], "tests/errors_test_cov:")
    self.assertStartsWith(lines[3], "tests/tpu_errors_test_cov:")
    self.assertStartsWith(lines[4], "tests/tpu_errors_test_cov:")
    self.assertEqual(
        [record["dev"] for record in single_records], ["0", "1", "2", "3"]
    )
    self.assertEqual(
        [record["chips"] for record in single_records], ["0", "1", "2", "3"]
    )
    self.assertEqual(
        [record["shards"] for record in single_records], ["2", "2", "2", "2"]
    )
    self.assertEqual(
        [record["idx"] for record in single_records], ["0", "1", "0", "1"]
    )
    for record in single_records:
      self.assertEqual(
          os.path.commonpath([parent_tmpdir, record["tmp"]]), parent_tmpdir
      )
      self.assertEqual(os.path.basename(record["tmp"]), f"chip_{record['dev']}")
      self.assertEqual(record["tmpdir"], record["tmp"])
      self.assertEqual(
          record["inductor"], os.path.join(record["tmp"], "torchinductor")
      )
    self.assertEqual(os.listdir(parent_tmpdir), [])

  def test_runs_single_chip_binaries_unsharded_in_parallel_with_two_chips(self):
    repo_root = self.create_tempdir().full_path
    parent_tmpdir = self.create_tempdir().full_path
    self._write_cov_binaries(
        repo_root,
        {
            binary: (
                f'#!/bin/sh\necho "{binary}:dev=${{TPU_VISIBLE_DEVICES-unset}}:'
                'shards=${TEST_TOTAL_SHARDS-unset}"\n'
            )
            for binary in error_coverage_lib.COV_TEST_BINARIES
        },
    )

    with mock.patch.dict(
        os.environ,
        {"PATH": os.environ.get("PATH", ""), "TEST_TMPDIR": parent_tmpdir},
        clear=True,
    ):
      output = error_coverage_lib.run_cov_tests(
          repo_root, visible_tpu_chips=("2", "5")
      )

    self.assertEqual(
        output.splitlines(),
        [
            "tests/distributed/collective_errors_test_cov:dev=unset:shards=unset",
            "tests/errors_test_cov:dev=2:shards=unset",
            "tests/tpu_errors_test_cov:dev=5:shards=unset",
        ],
    )
    self.assertEqual(os.listdir(parent_tmpdir), [])

  def test_raises_if_sharded_single_chip_binary_fails(self):
    repo_root = self.create_tempdir().full_path
    self._write_cov_binaries(
        repo_root,
        {
            "tests/distributed/collective_errors_test_cov": (
                "#!/bin/sh\necho ok\n"
            ),
            "tests/errors_test_cov": "#!/bin/sh\nsleep 30\n",
            "tests/tpu_errors_test_cov": (
                "#!/bin/sh\necho shard_boom >&2\nexit 2\n"
            ),
        },
    )

    start = time.monotonic()
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Tests the tool's own errors.
        RuntimeError, "shard_boom"
    ):
      error_coverage_lib.run_cov_tests(
          repo_root, visible_tpu_chips=("0", "1", "2", "3")
      )
    self.assertLess(time.monotonic() - start, 10.0)


class CoverageDataTest(absltest.TestCase):  # ABSLTEST_OK=No RNG used.

  def _write(self, content: str) -> str:
    return self.create_tempfile("data.yaml", content=content).full_path

  def test_load_reads_the_stats_of_each_file(self):
    path = self._write(
        "csrc/a.cc: {total: 2, infeasible: 0}\n"
        "csrc/b.cc: {total: 1, infeasible: 1}\n"
    )

    self.assertEqual(
        error_coverage_lib.load_coverage_data(path),
        {
            "csrc/a.cc": {"infeasible": 0, "total": 2},
            "csrc/b.cc": {"infeasible": 1, "total": 1},
        },
    )

  def test_load_raises_if_the_data_file_is_missing(self):
    with self.assertRaises(  # ASSERT_RAISES_OK=Tests the tool's own errors.
        FileNotFoundError
    ):
      error_coverage_lib.load_coverage_data(
          os.path.join(self.create_tempdir().full_path, "missing.yaml")
      )

  def test_load_rejects_a_data_file_that_is_not_a_mapping(self):
    path = self._write("- csrc/a.cc\n")

    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Tests the tool's own errors.
        ValueError, "data.yaml"
    ):
      error_coverage_lib.load_coverage_data(path)

  def test_format_file_adds_the_license_header(self):
    data = {"csrc/a.cc": {"infeasible": 0, "total": 4}}

    content = error_coverage_lib.format_coverage_data_file(data)

    self.assertTrue(content.startswith("# Copyright "), content)
    self.assertIn("Apache License, Version 2.0", content)
    self.assertTrue(
        content.endswith(error_coverage_lib.dump_coverage_data(data)), content
    )

  def test_formatted_file_round_trips_through_load(self):
    data = {"csrc/a.cc": {"infeasible": 0, "total": 4}}
    path = self._write(error_coverage_lib.format_coverage_data_file(data))

    self.assertEqual(error_coverage_lib.load_coverage_data(path), data)

  def test_dump_writes_one_sorted_line_per_file(self):
    self.assertEqual(
        error_coverage_lib.dump_coverage_data({
            "csrc/b.cc": {"total": 2, "infeasible": 0},
            "csrc/a.cc": {"total": 1, "infeasible": 1},
        }),
        "csrc/a.cc: {total: 1, infeasible: 1}\n"
        "csrc/b.cc: {total: 2, infeasible: 0}\n",
    )


def _coverage(
    path: str,
    locs: Sequence[int],
    covered: Sequence[int] = (),
    infeasible: Sequence[int] = (),
) -> error_coverage_lib.CoverageForFile:
  return error_coverage_lib.CoverageForFile(
      path,
      locs=list(locs),
      covered_locs=list(covered),
      infeasible_locs=list(infeasible),
  )


def _stats(infeasible: int, total: int) -> Mapping[str, int]:
  return {"infeasible": infeasible, "total": total}


class CheckCoverageTest(absltest.TestCase):  # ABSLTEST_OK=No RNG used.

  def test_passes_when_the_baseline_matches(self):
    result = error_coverage_lib.check_coverage(
        {"csrc/a.cc": _stats(infeasible=1, total=3)},
        [_coverage("csrc/a.cc", [1, 2, 3], covered=[1, 2], infeasible=[3])],
    )

    self.assertEqual(result.regressions, [])
    self.assertEqual(result.outdated, [])
    self.assertEqual(result.infeasible_but_covered, [])
    self.assertEqual(result.warnings, [])

  def test_reports_a_regression_when_macros_are_uncovered(self):
    result = error_coverage_lib.check_coverage(
        {"csrc/a.cc": _stats(infeasible=0, total=3)},
        [_coverage("csrc/a.cc", [1, 2, 3], covered=[1])],
    )

    [regression] = result.regressions
    self.assertIn("csrc/a.cc has an error coverage regression", regression)
    self.assertIn("2 error macros in the file are uncovered", regression)
    self.assertIn("csrc/a.cc:2: TO BE COVERED", regression)
    self.assertIn("csrc/a.cc:3: TO BE COVERED", regression)
    self.assertIn("Make sure all 2 of them are covered", regression)
    self.assertEqual(result.outdated, [])

  def test_reports_uncovered_macros_in_a_file_missing_from_the_baseline(self):
    result = error_coverage_lib.check_coverage(
        {}, [_coverage("csrc/new.cc", [5, 9], covered=[5])]
    )

    [regression] = result.regressions
    self.assertIn("csrc/new.cc has an error coverage regression", regression)
    self.assertIn("may be newly added", regression)
    self.assertIn("csrc/new.cc:9: TO BE COVERED", regression)
    self.assertEqual(result.outdated, [])

  def test_reports_an_outdated_entry_for_a_gone_file(self):
    result = error_coverage_lib.check_coverage(
        {
            "csrc/gone.cc": _stats(infeasible=0, total=4),
            "csrc/gone_and_covered.cc": _stats(infeasible=1, total=4),
        },
        [],
    )

    self.assertEqual(result.regressions, [])
    self.assertLen(result.outdated, 2)
    self.assertIn("csrc/gone.cc", result.outdated[0])
    self.assertIn("Delete its entry", result.outdated[0])
    self.assertIn("csrc/gone_and_covered.cc", result.outdated[1])
    self.assertIn("Delete its entry", result.outdated[1])

  def test_reports_an_outdated_entry_for_a_file_without_macros_to_cover(self):
    # get_per_file_coverage() omits files with no error macros to cover.
    file_to_locs = {
        "csrc/a.cc": [
            error_coverage_lib.ErrorMacroLine(10, True, "TT_RETURN_IF_ERROR")
        ]
    }
    actual = error_coverage_lib.get_per_file_coverage(file_to_locs, set())

    result = error_coverage_lib.check_coverage(
        {"csrc/a.cc": _stats(infeasible=0, total=1)}, actual
    )

    [outdated] = result.outdated
    self.assertIn("csrc/a.cc", outdated)
    self.assertIn("Delete its entry", outdated)

  def test_reports_infeasible_macros_that_are_covered(self):
    result = error_coverage_lib.check_coverage(
        {"csrc/a.cc": _stats(infeasible=2, total=3)},
        [_coverage("csrc/a.cc", [1, 2, 3], covered=[1, 2], infeasible=[2, 3])],
    )

    self.assertEqual(result.regressions, [])
    self.assertEqual(result.outdated, [])
    [infeasible_but_covered] = result.infeasible_but_covered
    self.assertIn("csrc/a.cc:2", infeasible_but_covered)
    self.assertNotIn("csrc/a.cc:3", infeasible_but_covered)

  def test_only_warns_about_a_covered_file_missing_from_the_baseline(self):
    result = error_coverage_lib.check_coverage(
        {}, [_coverage("csrc/new.cc", [5], covered=[5])]
    )

    self.assertEqual(result.regressions, [])
    self.assertEqual(result.outdated, [])
    [warning] = result.warnings
    self.assertIn("csrc/new.cc", warning)

  def test_only_warns_about_total_and_infeasible_drift(self):
    result = error_coverage_lib.check_coverage(
        {"csrc/a.cc": _stats(infeasible=2, total=9)},
        [_coverage("csrc/a.cc", [1, 2, 3], covered=[1, 2], infeasible=[3])],
    )

    self.assertEqual(result.regressions, [])
    self.assertEqual(result.outdated, [])
    [warning] = result.warnings
    self.assertIn("csrc/a.cc", warning)
    self.assertIn("total=9, infeasible=2", warning)
    self.assertIn("total=3, infeasible=1", warning)

  def test_warns_instead_of_failing_outdated_for_version_gated_files(self):
    result = error_coverage_lib.check_coverage(
        {
            "csrc/gated.cc": _stats(infeasible=0, total=2),
            "csrc/deleted.cc": _stats(infeasible=0, total=1),
        },
        [],
        ignored_outdated_files={"csrc/gated.cc"},
    )

    self.assertEqual(result.regressions, [])
    [outdated] = result.outdated
    self.assertIn("csrc/deleted.cc", outdated)
    [warning] = result.warnings
    self.assertIn("csrc/gated.cc", warning)
    self.assertIn("skipping outdated check", warning)


class FailureMessageTest(absltest.TestCase):  # ABSLTEST_OK=No RNG used.

  _G3_REPO_ROOT = os.path.join("/runfiles", repo_paths.G3_REPO_PATH)
  _OSS_REPO_ROOT = "/runfiles/_main"

  def _result(
      self,
      regressions: Sequence[str] = (),
      outdated: Sequence[str] = (),
      infeasible_but_covered: Sequence[str] = (),
      warnings: Sequence[str] = (),
  ) -> error_coverage_lib.CoverageCheckResult:
    return error_coverage_lib.CoverageCheckResult(
        regressions=list(regressions),
        outdated=list(outdated),
        infeasible_but_covered=list(infeasible_but_covered),
        warnings=list(warnings),
    )

  def test_is_none_without_failures(self):
    result = self._result(warnings=["just a warning"])

    self.assertIsNone(
        error_coverage_lib.failure_message(result, self._OSS_REPO_ROOT)
    )

  def test_explains_regressions(self):
    result = self._result(regressions=["REGRESSION IN csrc/a.cc"])

    message = error_coverage_lib.failure_message(result, self._OSS_REPO_ROOT)

    self.assertIn("REGRESSION IN csrc/a.cc", message)
    self.assertIn("tests/errors_test.py", message)
    self.assertIn("ERROR_COV_INFEASIBLE", message)
    self.assertNotIn(error_coverage_lib.COVERAGE_DATA_PATH, message)

  def test_explains_infeasible_macros_that_are_covered(self):
    result = self._result(infeasible_but_covered=["csrc/a.cc:2"])

    message = error_coverage_lib.failure_message(result, self._OSS_REPO_ROOT)

    self.assertIn("csrc/a.cc:2", message)
    self.assertIn("remove the ERROR_COV_INFEASIBLE comment", message)
    self.assertIn(error_coverage_lib.COVERAGE_DATA_PATH, message)

  def test_explains_how_to_update_an_outdated_baseline_in_google3(self):
    result = self._result(outdated=["OUTDATED csrc/a.cc"])

    message = error_coverage_lib.failure_message(result, self._G3_REPO_ROOT)

    self.assertIn("OUTDATED csrc/a.cc", message)
    self.assertIn(error_coverage_lib.COVERAGE_DATA_PATH, message)
    self.assertIn(
        f"blaze run -c opt //{repo_paths.G3_REPO_PATH}/google/tools:"
        "update_error_coverage_data",
        message,
    )
    self.assertNotIn("bazel test", message)

  def test_explains_how_to_update_an_outdated_baseline_in_oss(self):
    result = self._result(outdated=["OUTDATED csrc/a.cc"])

    message = error_coverage_lib.failure_message(result, self._OSS_REPO_ROOT)

    self.assertIn("OUTDATED csrc/a.cc", message)
    self.assertIn(
        error_coverage_lib.update_command(self._OSS_REPO_ROOT), message
    )
    self.assertIn("BEGIN_YAML", message)
    self.assertNotIn("google/tools", message)


class UpdateCommandTest(absltest.TestCase):  # ABSLTEST_OK=No RNG used.

  def test_uses_blaze_in_google3(self):
    command = error_coverage_lib.update_command(
        os.path.join("/runfiles", repo_paths.G3_REPO_PATH)
    )

    self.assertStartsWith(command, "blaze test ")
    self.assertIn(
        f"//{repo_paths.G3_REPO_PATH}/tests:error_coverage_test", command
    )
    self.assertIn("--test_arg=--print_coverage_data", command)

  def test_uses_bazel_in_oss(self):
    command = error_coverage_lib.update_command("/runfiles/_main")

    self.assertIn("bazel test ", command)
    self.assertIn("//tests:error_coverage_test", command)
    self.assertIn("--test_arg=--print_coverage_data", command)


class PythonErrorCoverageTest(
    parameterized.TestCase  # ABSLTEST_OK=No RNG used.
):

  def test_canonicalizes_oss_python_overlay_path(self):
    self.assertEqual(
        error_coverage_lib.canonicalize_path(
            "oss/torch_tpu/_internal/distributed/multiprocessing.py"
        ),
        "_internal/distributed/multiprocessing.py",
    )
    self.assertEqual(
        error_coverage_lib.canonicalize_path(
            "src/torch_tpu/_internal/profiler/profiler_config.py"
        ),
        "_internal/profiler/profiler_config.py",
    )

  def test_get_py_error_locs_scans_raises_and_infeasible_comments(self):
    py_path = self.create_tempfile(
        "sample.py",
        content=(
            "def f(x):\n  if x < 0:\n    raise ValueError(\n        'bad'\n   "
            " )\n  if x == 0:\n    raise RuntimeError('unreachable')  #"
            " ERROR_COV_INFEASIBLE=defensive\n  try:\n    return 1 / x\n "
            " except ZeroDivisionError as exc:\n    if x == 1:\n      raise\n  "
            "  raise exc from None\n"
        ),
    ).full_path

    locs = error_coverage_lib.get_py_error_locs(py_path)
    self.assertEqual(
        [
            (loc.line_num, loc.end_line_num, loc.cov_feasible, loc.macro)
            for loc in locs
        ],
        [
            (3, 5, True, "PY_RAISE"),
            (7, 7, False, "PY_RAISE"),
        ],
    )

  def test_get_py_error_locs_skips_generated_pywrap_shim(self):
    py_path = self.create_tempfile(
        "shim.py",
        content=(
            "def __try_import():\n"
            '  raise RuntimeError("Could not import original test/binary'
            ' location")\n'
        ),
    ).full_path
    self.assertEmpty(error_coverage_lib.get_py_error_locs(py_path))

  def test_python_multiline_span_coverage_matching(self):
    file_to_locs = {
        "_internal/foo.py": [
            error_coverage_lib.ErrorMacroLine(
                3, True, "PY_RAISE", end_line_num=5
            ),
        ]
    }
    # Line 4 is inside the multiline raise [3, 5], so it covers line 3.
    covered = {error_coverage_lib.SourceLoc("_internal/foo.py", 4)}
    per_file = error_coverage_lib.get_per_file_coverage(file_to_locs, covered)
    self.assertEqual(per_file[0].covered_locs, [3])
    self.assertEmpty(per_file[0].to_cover_locs)

    # Line 6 is outside [3, 5], so it must not falsely cover line 3.
    not_covered = {error_coverage_lib.SourceLoc("_internal/foo.py", 6)}
    per_file = error_coverage_lib.get_per_file_coverage(
        file_to_locs, not_covered
    )
    self.assertEmpty(per_file[0].covered_locs)
    self.assertEqual(per_file[0].to_cover_locs, [3])

  def test_check_coverage_ratchets_python_not_covered(self):
    expected = {
        "_internal/foo.py": {"total": 3, "infeasible": 0, "not_covered": 2},
    }
    # Matches baseline cap (2 uncovered) -> passes.
    actual_ok = [
        error_coverage_lib.CoverageForFile(
            "_internal/foo.py",
            locs=[1, 2, 3],
            covered_locs=[1],
            infeasible_locs=[],
        )
    ]
    res_ok = error_coverage_lib.check_coverage(expected, actual_ok)
    self.assertEmpty(res_ok.regressions)

    # Exceeds baseline cap (3 uncovered > 2) -> fails.
    actual_regressed = [
        error_coverage_lib.CoverageForFile(
            "_internal/foo.py",
            locs=[1, 2, 3],
            covered_locs=[],
            infeasible_locs=[],
        )
    ]
    res_reg = error_coverage_lib.check_coverage(expected, actual_regressed)
    self.assertLen(res_reg.regressions, 1)

    # Brand-new .py file with uncovered raises -> fails.
    actual_new = [
        error_coverage_lib.CoverageForFile(
            "_internal/new_mod.py",
            locs=[10],
            covered_locs=[],
            infeasible_locs=[],
        )
    ]
    res_new = error_coverage_lib.check_coverage({}, actual_new)
    self.assertLen(res_new.regressions, 1)

  def test_is_library_py_rel_path_and_iter_library_py_files_exclusions(self):
    self.assertTrue(
        error_coverage_lib.is_library_py_rel_path("_internal/foo.py")
    )
    self.assertTrue(
        error_coverage_lib.is_library_py_rel_path("oss/torch_tpu/bar.py")
    )
    excluded = [
        "csrc/foo.cc",
        "oss/noxfile.py",
        "docs/conf.py",
        "examples/demo.py",
        "google/tools/helper.py",
        "oss/bazel/rules.py",
        "oss/ci/run.py",
        "oss/tools/check.py",
        "perflab/run.py",
        "prototypes/exp.py",
        "tests/error_testing.py",
        "_internal/benchmarks/bench.py",
        "_internal/examples/sample.py",
        "_internal/foo_test.py",
        "_internal/foo_test_utils.py",
        "_internal/test_utils.py",
        "_internal/test_fixtures.py",
        "_internal/test_helper.py",
    ]
    for path in excluded:
      with self.subTest(path=path):
        self.assertFalse(error_coverage_lib.is_library_py_rel_path(path))

    repo_root = self.create_tempdir().full_path
    for rel in [
        "_internal/lib.py",
        "oss/torch_tpu/overlay.py",
        "tests/some_test.py",
        "google/internal.py",
        "oss/noxfile.py",
        "_internal/benchmarks/b.py",
        "blaze-out/gen.py",
        "bazel-bin/gen.py",
        ".git/hook.py",
        "venv/pkg.py",
    ]:
      full_path = os.path.join(repo_root, rel)
      os.makedirs(os.path.dirname(full_path), exist_ok=True)
      with open(full_path, "w", encoding="utf-8") as f:
        f.write("x = 1\n")

    found = error_coverage_lib.iter_library_py_files(repo_root)
    self.assertEqual(
        [canonical for canonical, _ in found],
        ["_internal/lib.py", "overlay.py"],
    )

  def test_coverage_for_file_to_dict_omits_zero_not_covered(self):
    fully_covered_py = error_coverage_lib.CoverageForFile(
        "_internal/foo.py",
        locs=[1, 2],
        covered_locs=[1],
        infeasible_locs=[2],
    )
    self.assertEqual(fully_covered_py.to_dict(), {"infeasible": 1, "total": 2})

    partial_py = error_coverage_lib.CoverageForFile(
        "_internal/foo.py",
        locs=[1, 2, 3],
        covered_locs=[1],
        infeasible_locs=[2],
    )
    self.assertEqual(
        partial_py.to_dict(), {"infeasible": 1, "total": 3, "not_covered": 1}
    )

    uncovered_cpp = error_coverage_lib.CoverageForFile(
        "csrc/foo.cc",
        locs=[1, 2],
        covered_locs=[1],
        infeasible_locs=[],
    )
    self.assertEqual(uncovered_cpp.to_dict(), {"infeasible": 0, "total": 2})

  def test_check_coverage_rejects_cpp_not_covered_and_warns_on_py_improvement(
      self,
  ):
    expected_cpp = {
        "csrc/foo.cc": {"total": 1, "infeasible": 0, "not_covered": 1},
    }
    actual_cpp = [
        error_coverage_lib.CoverageForFile(
            "csrc/foo.cc", locs=[1], covered_locs=[1], infeasible_locs=[]
        )
    ]
    res_cpp = error_coverage_lib.check_coverage(expected_cpp, actual_cpp)
    self.assertLen(res_cpp.regressions, 1)
    self.assertIn("forbidden `not_covered`", res_cpp.regressions[0])

    expected_py = {
        "_internal/foo.py": {"total": 3, "infeasible": 0, "not_covered": 2},
    }
    actual_py = [
        error_coverage_lib.CoverageForFile(
            "_internal/foo.py",
            locs=[1, 2, 3],
            covered_locs=[1, 2],
            infeasible_locs=[],
        )
    ]
    res_py = error_coverage_lib.check_coverage(expected_py, actual_py)
    self.assertEmpty(res_py.regressions)
    self.assertLen(res_py.warnings, 1)
    self.assertIn("not_covered improved from 2 to 1", res_py.warnings[0])

  @parameterized.named_parameters(
      ("older_2_14", (2, 14), [(3, 3, True)]),
      ("older_2_16_3tuple", (2, 16, 9), [(3, 3, True)]),
      (
          "exact_2_17",
          (2, 17),
          [(3, 3, True), (5, 5, True), (7, 9, True), (11, 11, False)],
      ),
      (
          "newer_2_17_3tuple",
          (2, 17, 0),
          [(3, 3, True), (5, 5, True), (7, 9, True), (11, 11, False)],
      ),
      (
          "unfiltered",
          None,
          [(3, 3, True), (5, 5, True), (7, 9, True), (11, 11, False)],
      ),
  )
  def test_get_py_error_locs_filters_min_torch_version(
      self, torch_version, expected
  ):
    py_path = self.create_tempfile(
        "versioned.py",
        content=(
            "def f(x):\n"
            "  if x == 0:\n"
            "    raise ValueError('always')\n"
            "  if x == 1:\n"
            "    raise NotImplementedError('v17')  #"
            " ERROR_COV_MIN_TORCH_VERSION=2.17\n"
            "  if x == 2:\n"
            "    raise NotImplementedError(\n"
            "        'multiline'\n"
            "    )  # ERROR_COV_MIN_TORCH_VERSION=2.17\n"
            "  if x == 3:\n"
            "    raise RuntimeError('inf')  # ERROR_COV_MIN_TORCH_VERSION=2.17;"
            " ERROR_COV_INFEASIBLE=defensive\n"
        ),
    ).full_path
    locs = error_coverage_lib.get_py_error_locs(
        py_path, torch_version=torch_version
    )
    self.assertEqual(
        [(loc.line_num, loc.end_line_num, loc.cov_feasible) for loc in locs],
        expected,
    )

  def test_scan_repo_tracks_version_gated_python_files(self):
    repo_root = self.create_tempdir().full_path
    files = {
        "_internal/all_gated.py": (
            "def f():\n"
            "  raise NotImplementedError('v17')  #"
            " ERROR_COV_MIN_TORCH_VERSION=2.17\n"
        ),
        "_internal/mixed.py": (
            "def f(x):\n"
            "  if x:\n"
            "    raise ValueError('always')\n"
            "  raise NotImplementedError('v17')  #"
            " ERROR_COV_MIN_TORCH_VERSION=2.17\n"
        ),
        "_internal/unversioned.py": "def f():\n  raise ValueError('always')\n",
        "google/internal_gated.py": (
            "def f():\n"
            "  raise NotImplementedError('v17')  #"
            " ERROR_COV_MIN_TORCH_VERSION=2.17\n"
        ),
    }
    for rel, content in files.items():
      full_path = os.path.join(repo_root, rel)
      os.makedirs(os.path.dirname(full_path), exist_ok=True)
      with open(full_path, "w", encoding="utf-8") as f:
        f.write(content)

    scan_old = error_coverage_lib.scan_repo_error_macros(
        repo_root, torch_version=(2, 14)
    )
    self.assertCountEqual(
        scan_old.file_to_locs.keys(),
        ["_internal/mixed.py", "_internal/unversioned.py"],
    )
    self.assertEqual(
        [loc.line_num for loc in scan_old.file_to_locs["_internal/mixed.py"]],
        [3],
    )
    self.assertCountEqual(
        scan_old.version_gated_files,
        ["_internal/all_gated.py", "_internal/mixed.py"],
    )

    scan_new = error_coverage_lib.scan_repo_error_macros(
        repo_root, torch_version=(2, 17)
    )
    self.assertCountEqual(
        scan_new.file_to_locs.keys(),
        [
            "_internal/all_gated.py",
            "_internal/mixed.py",
            "_internal/unversioned.py",
        ],
    )
    self.assertEqual(
        [loc.line_num for loc in scan_new.file_to_locs["_internal/mixed.py"]],
        [3, 4],
    )
    self.assertEmpty(scan_new.version_gated_files)

  @parameterized.named_parameters(
      (
          "missing_minor",
          (
              "def f():\n  raise ValueError('x')  #"
              " ERROR_COV_MIN_TORCH_VERSION=2\n"
          ),
      ),
      (
          "patch_version",
          (
              "def f():\n"
              "  raise ValueError('x')  # ERROR_COV_MIN_TORCH_VERSION=2.17.0\n"
          ),
      ),
      (
          "non_numeric",
          (
              "def f():\n"
              "  raise ValueError('x')  # ERROR_COV_MIN_TORCH_VERSION=abc\n"
          ),
      ),
      (
          "conflicting_multiline",
          (
              "def f():\n"
              "  raise ValueError(  # ERROR_COV_MIN_TORCH_VERSION=2.16\n"
              "      'x'\n"
              "  )  # ERROR_COV_MIN_TORCH_VERSION=2.17\n"
          ),
      ),
      (
          "conflicting_same_line",
          (
              "def f():\n"
              "  raise ValueError('x')  # ERROR_COV_MIN_TORCH_VERSION=2.16"
              " ERROR_COV_MIN_TORCH_VERSION=2.17\n"
          ),
      ),
      (
          "valid_then_malformed_same_line",
          (
              "def f():\n"
              "  raise ValueError('x')  # ERROR_COV_MIN_TORCH_VERSION=2.17"
              " ERROR_COV_MIN_TORCH_VERSION=abc\n"
          ),
      ),
      (
          "malformed_then_valid_same_line",
          (
              "def f():\n"
              "  raise ValueError('x')  # ERROR_COV_MIN_TORCH_VERSION=abc"
              " ERROR_COV_MIN_TORCH_VERSION=2.17\n"
          ),
      ),
  )
  def test_get_py_error_locs_rejects_malformed_min_torch_version(self, content):
    py_path = self.create_tempfile("bad_marker.py", content=content).full_path
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Tests the tool's own errors.
        ValueError, "ERROR_COV_MIN_TORCH_VERSION"
    ):
      error_coverage_lib.get_py_error_locs(py_path, torch_version=(2, 14))


if __name__ == "__main__":
  absltest.main()
