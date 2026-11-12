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

# Domain experts for this package:
# zhanyong-wan
# chizhang529
# haifeng-jin
# pganssle-google
# pgmoka
# jonathan1920
# gjh8

"""Utilities for building torch_tpu."""

load(
    "//build_files:accelerator_specification_test.bzl",
    "accelerator_specification_test_suite",
)
load(
    "//build_files:build_defs.bzl",
    "torch_tpu_package_end",
)
load("//build_files:build_defs_test.bzl", "build_defs_test_suite")
load("//shims/build_defs_testing:bzl_library.bzl", "bzl_library")

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = ["//:__subpackages__"],
)

exports_files([
    "lsan_suppressions.txt",
    "tsan_suppressions.txt",
])

bzl_library(
    name = "accelerator_specification_internal_bzl",
    srcs = ["accelerator_specification_internal.bzl"],
    visibility = ["//shims/build_files:__pkg__"],
)

bzl_library(
    name = "accelerator_specification_bzl",
    srcs = ["accelerator_specification.bzl"],
    deps = [":accelerator_specification_internal_bzl"],
)

bzl_library(
    name = "rbe_bzl",
    srcs = ["rbe.bzl"],
    deps = [":tpu_tags_bzl"],
)

bzl_library(
    name = "tpu_tags_bzl",
    srcs = ["tpu_tags.bzl"],
)

bzl_library(
    name = "build_defs_bzl",
    srcs = ["build_defs.bzl"],
    deps = [
        ":accelerator_specification_internal_bzl",
        ":rbe_bzl",
        ":tpu_tags_bzl",
        "//bazel:supported_python_versions_bzl",
        "//shims/build_cleaner:build_defs_lib",
        "//shims/build_files:build_defs_bzl",
        "//shims/build_files:torch_version_bzl",
        "//shims/py_platform_test:py_platform_test_bzl",
        "//shims/py_rules:py_library_bzl",
        "//shims/py_rules:py_test_bzl",
        "@bazel_skylib//rules:build_test",
        "@rules_cc//cc:core_rules",
        "@rules_shell//shell:rules_bzl",
        "@xla//third_party/py/rules_pywrap:pywrap.default.bzl",
    ],
)

bzl_library(
    name = "py_dist_info_bzl",
    srcs = ["py_dist_info.bzl"],
    deps = [
        "//shims/build_cleaner:build_defs_lib",
    ],
)

bzl_library(
    name = "torch_rules_common_bzl",
    srcs = ["torch_rules_common.bzl"],
    deps = [":build_defs_bzl"],
)

# This library just holds the ENTRY_POINTS variable, so this target is unused;
# it only exists because cclean wants something to point to entry_points.bzl
bzl_library(
    name = "entry_points_bzl",
    srcs = ["entry_points.bzl"],
    parse_tests = False,
    visibility = ["//visibility:private"],
)

# This library just holds the WHEEL_PY_TARGETS variable, so this target is
# unused; it only exists because cclean wants something to point to wheel.bzl
bzl_library(
    name = "wheel_bzl",
    srcs = ["wheel.bzl"],
    parse_tests = False,
    visibility = ["//visibility:private"],
)

bzl_library(
    name = "accelerator_specification_test_bzl",
    srcs = ["accelerator_specification_test.bzl"],
    parse_tests = False,
    visibility = ["//visibility:private"],
    deps = [
        ":accelerator_specification_bzl",
        ":accelerator_specification_internal_bzl",
        ":tpu_tags_bzl",
        "@rules_testing//lib:test_suite_bzl",
    ],
)

bzl_library(
    name = "build_defs_test_bzl",
    srcs = ["build_defs_test.bzl"],
    parse_tests = False,
    visibility = ["//visibility:private"],
    deps = [
        ":accelerator_specification_bzl",
        ":build_defs_bzl",
        ":rbe_bzl",
        ":tpu_tags_bzl",
        "@rules_testing//lib:analysis_test_bzl",
        "@rules_testing//lib:test_suite_bzl",
    ],
)

# Creates a test suite with the given name. The individual tests in
# the suite are named build_defs_test_<suffix> and defined in build_defs_test.bzl.
build_defs_test_suite(
    name = "build_defs_test",
)

accelerator_specification_test_suite(
    name = "accelerator_specification_test",
)

torch_tpu_package_end()
