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

"""Common utilities for torch_tpu."""

load("@rules_cc//cc:cc_library.bzl", "cc_library")
load(
    "@xla//third_party/py/rules_pywrap:pywrap.default.bzl",
    "pywrap_binaries",
    "pywrap_library",
)
load("//bazel:pywrap_extensions.bzl", "PYWRAP_EXTENSIONS")
load(
    "//build_files:build_defs.bzl",
    "if_oss",
    "oss_target",
    "torch_tpu_cc_library",
    "torch_tpu_cc_test",
    "torch_tpu_package_end",
)
load(
    "//shims/build_files:build_defs.bzl",
    "add_internal_filesystem_dependencies",
)
load(
    "//shims/build_files:torch_version.bzl",
    "xla_base_filter",
)
load(
    "//shims/pybind11:pybind.bzl",
    "backend_probe_labels",
)

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = ["//:__subpackages__"],
)

torch_tpu_cc_library(
    name = "unique_file_descriptor",
    srcs = ["unique_file_descriptor.cc"],
    hdrs = ["unique_file_descriptor.h"],
)

torch_tpu_cc_library(
    name = "context_states",
    hdrs = ["context_states.h"],
    deps = [
        ":compilation_spec",
        "//shims/torch:torch_headers",
        "//shims/torch/c10/util:base",
        "@com_google_absl//absl/base:nullability",
        "@stablehlo//:stablehlo_ops",
        "@xla//xla:shape_util",
    ],
)

torch_tpu_cc_library(
    name = "libtpu_version",
    srcs = ["libtpu_version.cc"],
    hdrs = ["libtpu_version.h"],
    deps = [
        ":error_utils",
        ":version",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/synchronization",
    ],
)

torch_tpu_cc_test(
    name = "libtpu_version_test",
    srcs = ["libtpu_version_test.cc"],
    deps = [
        ":error_utils",
        ":libtpu_version",
        ":version",
        "//csrc/common:oss_test_main",
    ],
)

torch_tpu_cc_library(
    name = "version",
    srcs = ["version.cc"],
    hdrs = ["version.h"],
    deps = [
        ":error_utils",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_googlesource_code_re2//:re2",
    ],
)

torch_tpu_cc_test(
    name = "version_test",
    srcs = ["version_test.cc"],
    deps = [
        ":error_utils",
        ":status_test_utils",
        ":version",
        "//csrc/common:oss_test_main",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings",
    ],
)

torch_tpu_cc_library(
    name = "dtype",
    srcs = ["dtype.cc"],
    hdrs = ["dtype.h"],
    deps = [
        ":dimension_types",
        ":error_utils",
        ":fingerprint_utils",
        ":macro_utils",
        ":to_string",
        "//shims/torch:aten_headers",
        "//shims/torch:torch_headers",
        "//shims/torch/c10/core:base_headers",
        "//shims/torch/torch/headeronly:torch_headeronly",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Support",
        "@stablehlo//stablehlo/integrations/cpp/builder:attr_type_builder_util",
        "@xla//xla:shape_util",
        "@xla//xla:xla_data_proto_cc",
    ],
)

torch_tpu_cc_test(
    name = "dtype_test",
    srcs = ["dtype_test.cc"],
    deps = [
        ":dtype",
        ":error_utils",
        ":macro_utils",
        "//csrc/common:oss_test_main",
        "//shims/torch/c10/core:base_headers",
        "@llvm-project//mlir:IR",
        "@stablehlo//stablehlo/integrations/cpp/builder:attr_type_builder_util",
    ],
)

torch_tpu_cc_library(
    name = "dimension_types",
    hdrs = ["dimension_types.h"],
    deps = [
        "@com_google_absl//absl/container:inlined_vector",
    ],
)

torch_tpu_cc_library(
    name = "layout_utils",
    srcs = ["layout_utils.cc"],
    hdrs = ["layout_utils.h"],
    deps = [
        ":dimension_types",
        ":dtype",
        ":error_utils",
        ":shape",
        ":to_string",
        ":utils",
        "//csrc/pjrt:pjrt_state",
        "//shims/torch:aten_headers",
        "//shims/torch/c10/core:base_headers",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@stablehlo//stablehlo/integrations/cpp/builder:attr_type_builder_util",
        "@xla//xla:shape_util",
        "@xla//xla:util",
        "@xla//xla:xla_data_proto_cc",
    ],
)

torch_tpu_cc_test(
    name = "layout_utils_test",
    srcs = ["layout_utils_test.cc"],
    requires_libtpu = True,
    tags = ["requires-tpu-v5lite"],
    deps = [
        ":dimension_types",
        ":dtype",
        ":error_utils",
        ":layout_utils",
        ":shape",
        ":status_test_utils",
        "//csrc/common:oss_test_main",
        "//shims/torch:aten_headers",
        "//shims/torch:torch_headers",
        "//shims/torch/c10/core:base_headers",
        "@stablehlo//stablehlo/integrations/cpp/builder:attr_type_builder_util",
        "@xla//xla:shape_util",
    ],
)

torch_tpu_cc_library(
    name = "shape",
    srcs = ["shape.cc"],
    hdrs = ["shape.h"],
    deps = [
        ":dimension_types",
        ":dtype",
        ":error_utils",
        ":utils",
        "@com_google_absl//absl/container:inlined_vector",
        "@com_google_absl//absl/status:statusor",
        "@stablehlo//stablehlo/integrations/cpp/builder:attr_type_builder_util",
        "@xla//xla:shape_util",
    ],
)

torch_tpu_cc_library(
    name = "status_builder",
    srcs = ["status_builder.cc"],
    hdrs = ["status_builder.h"],
    deps = [
        ":env_vars",
        ":utils",
        "//shims/torch",
        "//shims/torch:torch_headers",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:cord",
    ],
)

torch_tpu_cc_library(
    name = "error_utils",
    srcs = ["error_utils.cc"],
    hdrs = ["error_utils.h"],
    deps = [
        ":device_type",
        ":env_vars",
        ":macro_utils",
        ":status_builder",
        ":utils",
        "//csrc/eager:eager_mode",
        "//csrc/ops:python_context",
        "//shims/torch",
        "//shims/torch:aten_headers",
        "//shims/torch:torch_headers",
        "//shims/torch/c10/core:base_headers",
        "//shims/torch/c10/util:base_headers",
        "//shims/torch/torch/headeronly:torch_headeronly",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/numeric:int128",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@com_googlesource_code_re2//:re2",
        "@xla//xla:xla_data_proto_cc",
    ],
)

torch_tpu_cc_library(
    name = "api_error_utils",
    hdrs = ["api_error_utils.h"],
    deps = [
        ":error_utils",
        "//csrc/ops:python_context",
    ],
)

torch_tpu_cc_library(
    name = "pybind_error_utils",
    hdrs = ["pybind_error_utils.h"],
    deps = [
        ":api_error_utils",
        "//shims/pybind11",
        "//shims/torch:torch_headers",
        "//shims/torch/torch/headeronly:torch_headeronly",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/strings",
    ],
)

torch_tpu_cc_library(
    name = "mlir_error_utils",
    srcs = ["mlir_error_utils.cc"],
    hdrs = ["mlir_error_utils.h"],
    deps = [
        ":error_utils",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@xla//xla/mlir/utils:error_util",
    ],
)

torch_tpu_cc_library(
    name = "static_shape_check",
    srcs = ["static_shape_check.cc"],
    hdrs = ["static_shape_check.h"],
    deps = [
        ":error_utils",
        ":shape",
        ":to_string",
        "//csrc/eager:device_buffer",
        "//shims/torch:aten_headers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@llvm-project//mlir:IR",
    ],
)

torch_tpu_cc_test(
    name = "error_utils_test",
    srcs = ["error_utils_test.cc"],
    # Enables the error message format checks so that they're tested in all
    # builds (they are always enabled in the internal build).
    env = {"TORCH_TPU_INTERNAL_CHECK_ERROR_FORMAT": "1"},
    shard_count = 8,
    deps = [
        ":cache_key",
        ":env_vars",
        ":error_test_utils",
        ":error_utils",
        ":status_builder",
        ":status_test_utils",
        "//csrc/common:oss_test_main",
        "//csrc/eager:eager_mode",
        "//csrc/ops:op_names",
        "//csrc/ops:python_context",
        "//csrc/ops/macros:kernel",
        "//shims/torch/c10/util:base_headers",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:cord",
        "@com_google_absl//absl/types:span",
    ],
)

# This test target cannot be built in dbg mode (-c dbg) because it includes
# pybind_error_utils.h (which transitively includes pybind11). In dbg mode (-O0),
# the compiler emits unused pybind11 inline functions that reference Python C APIs,
# which fail to link because we do not link the Python runtime.
torch_tpu_cc_test(
    name = "pybind_error_utils_test",
    srcs = ["pybind_error_utils_test.cc"],
    # Enables the error message format checks so that they're tested in all
    # builds (they are always enabled in the internal build).
    env = {"TORCH_TPU_INTERNAL_CHECK_ERROR_FORMAT": "1"},
    tags = [
        "nodbg",
    ],
    deps = [
        ":error_utils",
        ":pybind_error_utils",
        "//csrc/common:oss_test_main",
        "//shims/torch/c10/util:base_headers",
    ],
)

torch_tpu_cc_test(
    name = "mlir_error_utils_test",
    srcs = ["mlir_error_utils_test.cc"],
    deps = [
        ":error_utils",
        ":mlir_error_utils",
        "//csrc/common:oss_test_main",
        "@llvm-project//mlir:IR",
        "@xla//xla/mlir/utils:error_util",
    ],
)

torch_tpu_cc_library(
    name = "compilation_spec",
    hdrs = ["compilation_spec.h"],
    deps = [
        ":compile_options_key",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/synchronization",
        "@xla//xla/pjrt:pjrt_executable",
    ],
)

torch_tpu_cc_library(
    name = "compilation",
    srcs = ["compilation.cc"],
    hdrs = ["compilation.h"],
    deps = [
        ":compilation_spec",
        ":compile_options_key",
        ":context_manager",
        ":context_states",
        ":dimension_types",
        ":env_vars",
        ":error_utils",
        ":excess_precision",
        ":fingerprint_utils",
        ":shape",
        ":tpu_subslice_utils",
        "//csrc/eager:device_assignment",
        "//csrc/mlir:pipeline",
        "//csrc/ops:op_builder_utils",
        "//csrc/pjrt:pjrt_state",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Parser",
        "@xla//xla:shape_util",
        "@xla//xla:xla_proto_cc",
        "@xla//xla/client:executable_build_options",
        "@xla//xla/hlo/ir:hlo",
        "@xla//xla/hlo/translate:register",
        "@xla//xla/pjrt:maybe_owning_mlir_module",
        "@xla//xla/pjrt:pjrt_client",
        "@xla//xla/pjrt:pjrt_compiler",
        "@xla//xla/pjrt:pjrt_device_dimensions",
        "@xla//xla/pjrt:pjrt_executable",
        "@xla//xla/pjrt:pjrt_layout",
        "@xla//xla/pjrt:utils",
        "@xla//xla/service:computation_layout",
        "@xla//xla/service:device_assignment",
    ],
)

torch_tpu_cc_library(
    name = "excess_precision",
    srcs = ["excess_precision.cc"],
    hdrs = ["excess_precision.h"],
    deps = [
        ":env_vars",
        ":error_utils",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/strings",
        "@xla//xla/client:executable_build_options",
    ],
)

torch_tpu_cc_library(
    name = "compilation_cache_utils",
    srcs = ["compilation_cache_utils.cc"],
    hdrs = ["compilation_cache_utils.h"],
    deps = [
        ":cache_key",
        ":compilation",
        ":env_vars",
        ":error_utils",
        ":fingerprint_utils",
        ":tpu_subslice_utils",
        "//csrc/pjrt:pjrt_state",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@xla//xla/pjrt:pjrt_abi_version",
        "@xla//xla/pjrt:pjrt_client",
        "@xla//xla/pjrt:pjrt_device_dimensions",
        "@xla//xla/pjrt:pjrt_executable",
        "@xla//xla/pjrt/proto:pjrt_abi_version_proto_cc",
        "@xla//xla/tsl/platform:env",
    ],
)

torch_tpu_cc_test(
    name = "compilation_cache_utils_test",
    srcs = ["compilation_cache_utils_test.cc"],
    exec_properties = {
        "cpp_link.mem": "16g",  # Needed for asan.
    },
    requires_libtpu = True,
    deps = [
        ":compilation_cache_utils",
        ":error_utils",
        ":status_test_utils",
        "//csrc/common:oss_test_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@xla//xla/pjrt:pjrt_abi_version",
        "@xla//xla/pjrt:pjrt_client",
        "@xla//xla/pjrt:pjrt_common",
        "@xla//xla/pjrt/proto:pjrt_abi_version_proto_cc",
    ],
)

torch_tpu_cc_library(
    name = "tpu_subslice_utils",
    srcs = ["tpu_subslice_utils.cc"],
    hdrs = ["tpu_subslice_utils.h"],
    deps = [
        ":error_utils",
        ":tpu_hardware",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status:statusor",
        "@xla//xla/client:executable_build_options",
        "@xla//xla/pjrt:maybe_owning_mlir_module",
        "@xla//xla/pjrt:pjrt_client",
        "@xla//xla/pjrt:pjrt_compiler",
        "@xla//xla/pjrt:pjrt_device_dimensions",
        "@xla//xla/pjrt:pjrt_executable",
        "@xla//xla/runtime:device_id",
        "@xla//xla/service:device_assignment",
    ],
)

torch_tpu_cc_library(
    name = "tpu_subslice_test_helper",
    testonly = True,
    hdrs = ["tpu_subslice_test_helper.h"],
    deps = [
        ":error_utils",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@xla//xla:shape_util",
        "@xla//xla:xla_data_proto_cc",
        "@xla//xla/pjrt:pjrt_client",
        "@xla//xla/pjrt:pjrt_common",
        "@xla//xla/pjrt:pjrt_compiler",
        "@xla//xla/pjrt:pjrt_device_description",
        "@xla//xla/pjrt:pjrt_device_dimensions",
        "@xla//xla/runtime:device_id",
    ],
)

torch_tpu_cc_test(
    name = "tpu_subslice_utils_test",
    srcs = ["tpu_subslice_utils_test.cc"],
    deps = [
        ":error_utils",
        ":status_test_utils",
        ":tpu_subslice_test_helper",
        ":tpu_subslice_utils",
        "//csrc/common:oss_test_main",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@xla//xla:xla_data_proto_cc",
        "@xla//xla/pjrt:pjrt_client",
        "@xla//xla/pjrt:pjrt_common",
        "@xla//xla/pjrt:pjrt_compiler",
        "@xla//xla/pjrt:pjrt_device_description",
        "@xla//xla/pjrt:pjrt_device_dimensions",
        "@xla//xla/pjrt:pjrt_executable",
        "@xla//xla/runtime:device_id",
        "@xla//xla/service:device_assignment",
    ],
)

torch_tpu_cc_library(
    name = "tier2_compilation_cache",
    srcs = ["tier2_compilation_cache.cc"],
    hdrs = ["tier2_compilation_cache.h"],
    deps = [
        ":cache_key",
        ":compilation",
        ":compilation_cache_utils",
        ":env_vars",
        ":error_utils",
        ":unique_file_descriptor",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/time",
        "@xla//xla/pjrt:pjrt_device_dimensions",
        "@xla//xla/pjrt:pjrt_executable",
    ],
)

torch_tpu_cc_test(
    name = "tier2_compilation_cache_test",
    srcs = ["tier2_compilation_cache_test.cc"],
    exec_properties = {
        "cpp_link.mem": "16g",  # Needed for asan.
    },
    tags = ["requires-tpu-v5lite"],
    deps = [
        ":cache_key",
        ":compilation",
        ":compilation_cache_utils",
        ":compilation_spec",
        ":dimension_types",
        ":env_vars",
        ":error_utils",
        ":status_test_utils",
        ":tier2_compilation_cache",
        ":unique_file_descriptor",
        "//csrc/common:oss_test_main",
        "//csrc/pjrt:pjrt_state",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/time",
        "@xla//xla:shape_util",
        "@xla//xla:xla_data_proto_cc",
        "@xla//xla/hlo/builder:xla_builder",
        "@xla//xla/hlo/builder:xla_computation",
        "@xla//xla/pjrt:pjrt_client",
        "@xla//xla/pjrt:pjrt_device_dimensions",
    ],
)

# Tests that the tier-2 cache is disabled by default for world size 1.
torch_tpu_cc_test(
    name = "tier2_compilation_cache_enablement_test_default_one_device",
    srcs = ["tier2_compilation_cache_enablement_test.cc"],
    # Do not set the TORCH_TPU_TIER2_COMPILATION_CACHE environment variable.
    args = [
        "--expected_tier2_cache_name=",
    ],
    exec_properties = {
        "cpp_link.mem": "16g",  # Needed for asan.
    },
    requires_libtpu = True,
    deps = [
        ":flags",
        ":tier2_compilation_cache",
        "//csrc/common:oss_test_main",
        "@com_google_absl//absl/flags:flag",
    ],
)

# Tests that the tier-2 cache is enabled by default when tier-3 is enabled.
torch_tpu_cc_test(
    name = "tier2_compilation_cache_enablement_test_enabled_by_tier3",
    srcs = ["tier2_compilation_cache_enablement_test.cc"],
    args = [
        "--expected_tier2_cache_name=default",
    ],
    # Do not set the TORCH_TPU_TIER2_COMPILATION_CACHE environment variable.
    env = {
        # This should force enable tier-2.
        "TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT": "/tmp/cache",
    },
    exec_properties = {
        "cpp_link.mem": "16g",  # Needed for asan.
    },
    requires_libtpu = True,
    deps = [
        ":flags",
        ":tier2_compilation_cache",
        "//csrc/common:oss_test_main",
        "@com_google_absl//absl/flags:flag",
    ],
)

# Tests that the tier-2 cache is enabled by default for world size > 1.
torch_tpu_cc_test(
    name = "tier2_compilation_cache_enablement_test_default_multi_device",
    srcs = ["tier2_compilation_cache_enablement_test.cc"],
    # Do not set the TORCH_TPU_TIER2_COMPILATION_CACHE environment variable.
    args = [
        "--expected_tier2_cache_name=default",
    ],
    env = {
        "TORCH_TPU_TOPOLOGY": "2,2,1",
        "WORLD_SIZE": "4",
    },
    exec_properties = {
        "cpp_link.mem": "16g",  # Needed for asan.
    },
    requires_libtpu = True,
    deps = [
        ":flags",
        ":tier2_compilation_cache",
        "//csrc/common:oss_test_main",
        "@com_google_absl//absl/flags:flag",
    ],
)

# Tests that the tier-2 cache can be explicitly disabled for world size 1.
torch_tpu_cc_test(
    name = "tier2_compilation_cache_enablement_test_disabled_one_device",
    srcs = ["tier2_compilation_cache_enablement_test.cc"],
    args = [
        "--expected_tier2_cache_name=",
    ],
    env = {
        "TORCH_TPU_TIER2_COMPILATION_CACHE": "disabled",
    },
    exec_properties = {
        "cpp_link.mem": "16g",  # Needed for asan.
    },
    requires_libtpu = True,
    deps = [
        ":flags",
        ":tier2_compilation_cache",
        "//csrc/common:oss_test_main",
        "@com_google_absl//absl/flags:flag",
    ],
)

# Tests that the tier-2 cache can be explicitly disabled for world size > 1.
torch_tpu_cc_test(
    name = "tier2_compilation_cache_enablement_test_disabled_multi_device",
    srcs = ["tier2_compilation_cache_enablement_test.cc"],
    args = [
        "--expected_tier2_cache_name=",
    ],
    env = {
        "TORCH_TPU_TIER2_COMPILATION_CACHE": "disabled",
        "TORCH_TPU_TOPOLOGY": "2,2,1",
        "WORLD_SIZE": "4",
    },
    exec_properties = {
        "cpp_link.mem": "16g",  # Needed for asan.
    },
    requires_libtpu = True,
    deps = [
        ":flags",
        ":tier2_compilation_cache",
        "//csrc/common:oss_test_main",
        "@com_google_absl//absl/flags:flag",
    ],
)

# Tests that the tier-2 cache can be explicitly enabled for world size 1.
torch_tpu_cc_test(
    name = "tier2_compilation_cache_enablement_test_enabled_one_device",
    srcs = ["tier2_compilation_cache_enablement_test.cc"],
    args = [
        "--expected_tier2_cache_name=my_cache",
    ],
    env = {
        "TORCH_TPU_TIER2_COMPILATION_CACHE": "my_cache",
    },
    exec_properties = {
        "cpp_link.mem": "16g",  # Needed for asan.
    },
    requires_libtpu = True,
    deps = [
        ":flags",
        ":tier2_compilation_cache",
        "//csrc/common:oss_test_main",
        "@com_google_absl//absl/flags:flag",
    ],
)

# Tests that the tier-2 cache can be explicitly enabled for world size > 1.
torch_tpu_cc_test(
    name = "tier2_compilation_cache_enablement_test_enabled_multi_device",
    srcs = ["tier2_compilation_cache_enablement_test.cc"],
    args = [
        "--expected_tier2_cache_name=my_cache2",
    ],
    env = {
        "TORCH_TPU_TIER2_COMPILATION_CACHE": "my_cache2",
        "TORCH_TPU_TOPOLOGY": "2,2,1",
        "WORLD_SIZE": "4",
    },
    exec_properties = {
        "cpp_link.mem": "16g",  # Needed for asan.
    },
    requires_libtpu = True,
    deps = [
        ":flags",
        ":tier2_compilation_cache",
        "//csrc/common:oss_test_main",
        "@com_google_absl//absl/flags:flag",
    ],
)

# Tests that the tier-2 cache can be explicitly enabled via public env var for world size 1.
torch_tpu_cc_test(
    name = "tier2_compilation_cache_enablement_test_enabled_one_device_public",
    srcs = ["tier2_compilation_cache_enablement_test.cc"],
    args = [
        "--expected_tier2_cache_name=my_cache",
    ],
    env = {
        "TORCH_TPU_TIER2_COMPILATION_CACHE": "my_cache",
    },
    exec_properties = {
        "cpp_link.mem": "16g",  # Needed for asan.
    },
    requires_libtpu = True,
    deps = [
        ":flags",
        ":tier2_compilation_cache",
        "//csrc/common:oss_test_main",
        "@com_google_absl//absl/flags:flag",
    ],
)

torch_tpu_cc_library(
    name = "tier3_compilation_cache",
    srcs = ["tier3_compilation_cache.cc"],
    hdrs = ["tier3_compilation_cache.h"],
    deps = [
        ":cache_key",
        ":compilation_cache_utils",
        ":env_vars",
        ":error_utils",
        ":tier2_compilation_cache",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@xla//xla/tsl/platform:env",
        "@xla//xla/tsl/platform/cloud:gcs_file_system",  # buildcleaner: keep - for GCS support
    ] + add_internal_filesystem_dependencies(),
)

torch_tpu_cc_library(
    name = "error_utils_test_helper",
    testonly = True,
    hdrs = ["error_utils_test_helper.h"],
    # This is needed, so that the build system places this header in the build directory, changing
    # the value of `__FILE__` macro.
    #
    # For example: given a Bazel project rooted at `torch_tpu/` directory, the value of `__FILE__`
    # macro inside `error_utils_test_helper.h` would be:
    #
    #   - WITHOUT `include_prefix`:
    #       torch_tpu/csrc/common/error_utils_test_helper.h
    #
    #   - WITH `include_prefix`:
    #       bazel-out/.../torch_tpu/csrc/common/testing/error_utils_test_helper.h
    #
    # Since this header will be used to show that the normalization of paths in the build directory
    # works, we add the `include_prefix` below.
    include_prefix = "csrc/common/testing",
    deps = [
        ":error_utils",
        "@com_google_absl//absl/status",
    ],
)

torch_tpu_cc_test(
    name = "error_utils_cpp_context_test",
    srcs = [
        "error_utils_cpp_context_test.cc",
    ],
    deps = [
        ":error_utils",
        ":error_utils_test_helper",
        ":macro_utils",
        ":status_builder",
        ":utils",
        "//csrc/common:oss_test_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:cord",
        "@com_google_absl//absl/types:optional",
    ],
)

torch_tpu_cc_library(
    name = "fingerprint_utils",
    srcs = ["fingerprint_utils.cc"],
    hdrs = ["fingerprint_utils.h"],
    deps = [
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/container:inlined_vector",
        "@com_google_absl//absl/types:span",
        "@tsl//tsl/platform:fingerprint",
    ],
)

torch_tpu_cc_test(
    name = "fingerprint_utils_test",
    srcs = ["fingerprint_utils_test.cc"],
    deps = [
        ":dtype",
        ":fingerprint_utils",
        "//csrc/common:oss_test_main",
        "//csrc/ops:op_names",
        "@com_google_absl//absl/types:span",
        "@stablehlo//stablehlo/integrations/cpp/builder:attr_type_builder_util",
        "@xla//xla:xla_proto_cc",
        "@xla//xla/pjrt:pjrt_executable",
    ],
)

torch_tpu_cc_library(
    name = "macro_utils",
    srcs = ["macro_utils.cc"],
    hdrs = ["macro_utils.h"],
    deps = [
        "//shims/torch:torch_headers",
        "//shims/torch/torch/headeronly:torch_headeronly",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
    ],
)

torch_tpu_cc_library(
    name = "fixed_size_span",
    hdrs = ["fixed_size_span.h"],
    deps = [
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/types:span",
    ],
)

torch_tpu_cc_test(
    name = "fixed_size_span_test",
    srcs = ["fixed_size_span_test.cc"],
    deps = [
        ":fixed_size_span",
        "//csrc/common:oss_test_main",
        "@com_google_absl//absl/types:span",
    ],
)

torch_tpu_cc_library(
    name = "const_tensor",
    srcs = ["const_tensor.cc"],
    hdrs = ["const_tensor.h"],
    deps = [
        ":error_utils",
        "//shims/torch:aten_headers",
        "//shims/torch:torch_headers",
        "//shims/torch/c10/core:base_headers",
        "//shims/torch/c10/util:base_headers",
        "//shims/torch/torch/headeronly:torch_headeronly",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
    ],
)

torch_tpu_cc_test(
    name = "const_tensor_test",
    srcs = ["const_tensor_test.cc"],
    deps = [
        ":const_tensor",
        ":error_utils",
        ":fake_symbol",
        "//csrc/common:oss_test_main",
        "//shims/torch",
        "//shims/torch:aten",
        "//shims/torch:aten_headers",
        "//shims/torch/c10/core:base_headers",
        "//shims/torch/c10/util:base_headers",
        "//shims/torch/torch/headeronly:torch_headeronly",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
    ],
)

torch_tpu_cc_library(
    name = "fake_symbol",
    testonly = True,
    srcs = ["fake_symbol.cc"],
    hdrs = ["fake_symbol.h"],
    deps = [
        "//shims/torch",
        "//shims/torch:aten",
        "//shims/torch:aten_headers",
        "//shims/torch/c10/core:base_headers",
        "//shims/torch/c10/util:base_headers",
        "@com_google_absl//absl/strings",
    ],
)

torch_tpu_cc_library(
    name = "fake_tensor_utils",
    srcs = ["fake_tensor_utils.cc"],
    hdrs = ["fake_tensor_utils.h"],
    deps = [
        ":const_tensor",
        "//shims/torch:aten_headers",
        "//shims/torch/c10/core:base_headers",
        "//shims/torch/c10/util:base_headers",
        "//shims/torch/torch/headeronly:torch_headeronly",
    ],
)

torch_tpu_cc_test(
    name = "fake_tensor_utils_test",
    srcs = ["fake_tensor_utils_test.cc"],
    deps = [
        ":fake_tensor_utils",
        "//csrc/common:oss_test_main",
        "//shims/torch",
        "//shims/torch:aten",
        "//shims/torch:aten_headers",
        "//shims/torch/c10/core:base_headers",
        "//shims/torch/c10/util:base_headers",
        "//shims/torch/torch/headeronly:torch_headeronly",
        "@com_google_absl//absl/cleanup",
    ],
)

torch_tpu_cc_library(
    name = "constexpr_map",
    hdrs = ["constexpr_map.h"],
    deps = [":utils"],
)

torch_tpu_cc_test(
    name = "constexpr_map_test",
    srcs = ["constexpr_map_test.cc"],
    deps = [
        ":constexpr_map",
        "//csrc/common:oss_test_main",
    ],
)

torch_tpu_cc_library(
    name = "symbol_stage",
    hdrs = ["symbol_stage.h"],
)

torch_tpu_cc_test(
    name = "symbol_stage_test",
    srcs = ["symbol_stage_test.cc"],
    deps = [
        ":constexpr_map",
        ":symbol_stage",
        "//csrc/common:oss_test_main",
    ],
)

torch_tpu_cc_library(
    name = "to_string",
    srcs = ["to_string.cc"],
    hdrs = ["to_string.h"],
    deps = [
        ":const_tensor",
        ":macro_utils",
        ":utils",
        "//shims/torch:aten_headers",
        "//shims/torch:torch_headers",
        "//shims/torch/c10/core:base_headers",
        "//shims/torch/c10/util:base_headers",
        "//shims/torch/torch/headeronly:torch_headeronly",
        "@com_google_absl//absl/container:inlined_vector",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/types:span",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Support",
        "@stablehlo//:stablehlo_ops",
    ],
)

torch_tpu_cc_test(
    name = "to_string_test",
    srcs = ["to_string_test.cc"],
    deps = [
        ":fake_symbol",
        ":macro_utils",
        ":to_string",
        "//csrc/common:oss_test_main",
        "//shims/torch",
        "//shims/torch:aten",
        "//shims/torch:aten_headers",
        "//shims/torch/c10/core:base_headers",
        "//shims/torch/c10/util:base_headers",
        "//shims/torch/torch/headeronly:torch_headeronly",
        "@com_google_absl//absl/strings",
        "@llvm-project//mlir:IR",
    ],
)

torch_tpu_cc_library(
    name = "utils",
    srcs = ["utils.cc"],
    hdrs = ["utils.h"],
    deps = [
        ":dimension_types",
        "//shims/torch:aten_headers",
        "//shims/torch:torch_headers",
        "//shims/torch/c10/core:base_headers",
        "//shims/torch/c10/util:base_headers",
        "//shims/torch/torch/headeronly:torch_headeronly",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@llvm-project//llvm:Support",
    ],
)

torch_tpu_cc_test(
    name = "utils_test",
    srcs = ["utils_test.cc"],
    deps = [
        ":dimension_types",
        ":utils",
        "//csrc/common:oss_test_main",
        "//shims/torch/torch/headeronly:torch_headeronly",
    ],
)

torch_tpu_cc_library(
    name = "env_vars",
    srcs = ["env_vars.cc"],
    hdrs = ["env_vars.h"],
    deps = [
        ":constexpr_map",
        ":symbol_stage",
        ":warnings",
        "//shims/torch/c10/util:base",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@xla//xla:debug_options_flags",
    ],
)

torch_tpu_cc_library(
    name = "warnings",
    hdrs = ["warnings.h"],
    deps = [
        "//shims/torch:torch_headers",
        "//shims/torch/c10/util:base_headers",
    ],
)

torch_tpu_cc_test(
    name = "env_vars_test",
    srcs = ["env_vars_test.cc"],
    deps = [
        ":env_vars",
        ":thread_pool",
        "//csrc/common:oss_test_main",
        "//shims/torch",  # build_cleaner: keep for c10::WarningUtils
        "//shims/torch/c10/util:base",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@xla//xla:debug_options_flags",
        "@xla//xla:xla_proto_cc",
    ],
)

torch_tpu_cc_library(
    name = "reroute_warnings",
    srcs = ["reroute_warnings.cc"],
    hdrs = ["reroute_warnings.h"],
    deps = [
        "//shims/torch:torch_headers",
        "//shims/torch/c10/util:base",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/synchronization",
    ],
)

torch_tpu_cc_test(
    name = "reroute_warnings_test",
    srcs = ["reroute_warnings_test.cc"],
    deps = [
        ":reroute_warnings",
        "//csrc/common:oss_test_main",
        "//shims/torch:torch_headers",
        "//shims/torch/c10/util:base",
        "@com_google_absl//absl/strings",
    ],
)

torch_tpu_cc_library(
    name = "flags",
    srcs = ["flags.cc"],
    hdrs = ["flags.h"],
    deps = [
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/flags:commandlineflag",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/synchronization",
    ],
)

torch_tpu_cc_test(
    name = "flags_test",
    srcs = ["flags_test.cc"],
    deps = [
        ":flags",
        "//csrc/common:oss_test_main",
        "@com_google_absl//absl/flags:flag",
    ],
)

# Custom test main runner for OSS exported C++ unit tests to ensure absl
# flags are parsed.
torch_tpu_cc_library(
    name = "oss_test_main",
    testonly = True,
    srcs = ["oss_test_main.cc"],
    deps = [
        "@com_google_absl//absl/flags:parse",
        "@com_google_googletest//:gtest",
    ],
)

torch_tpu_cc_library(
    name = "aten_utils",
    srcs = ["aten_utils.cc"],
    hdrs = ["aten_utils.h"],
    deps = [
        ":device_type",
        ":dimension_types",
        ":dtype",
        ":error_utils",
        ":macro_utils",
        ":to_string",
        ":utils",
        "//shims/torch:aten_headers",
        "//shims/torch:torch_headers",
        "//shims/torch/c10/core:base_headers",
        "//shims/torch/torch/headeronly:torch_headeronly",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@stablehlo//stablehlo/integrations/cpp/builder:attr_type_builder_util",
    ],
)

torch_tpu_cc_test(
    name = "aten_utils_test",
    srcs = ["aten_utils_test.cc"],
    deps = [
        ":aten_utils",
        ":dimension_types",
        ":error_utils",
        ":status_test_utils",
        "//csrc/common:oss_test_main",
        "//shims/torch",
        "//shims/torch:aten",
        "//shims/torch:aten_headers",
        "//shims/torch/c10/core:base_headers",
        "//shims/torch/c10/util:base_headers",
        "//shims/torch/torch/headeronly:torch_headeronly",
        "@com_google_absl//absl/hash:hash_testing",
        "@com_google_absl//absl/status:status_matchers",
        "@stablehlo//stablehlo/integrations/cpp/builder:attr_type_builder_util",
    ],
)

torch_tpu_cc_library(
    name = "autograd_utils",
    hdrs = ["autograd_utils.h"],
    deps = [
        ":macro_utils",
        "//shims/torch:torch_headers",
        "//shims/torch/c10/util:base_headers",
    ],
)

torch_tpu_cc_test(
    name = "autograd_utils_test",
    srcs = ["autograd_utils_test.cc"],
    deps = [
        ":autograd_utils",
        ":macro_utils",
        "//csrc/common:oss_test_main",
        "//shims/torch",
        "//shims/torch:aten",
        "//shims/torch:aten_headers",
        "//shims/torch:torch_headers",
        "//shims/torch/c10/util:base_headers",
    ],
)

torch_tpu_cc_library(
    name = "discovery",
    srcs = ["discovery.cc"],
    hdrs = ["discovery.h"],
    deps = [
        ":env_vars",
        ":error_utils",
        ":premapped_buffer_defaults",
        ":warnings",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
    ],
)

torch_tpu_cc_test(
    name = "discovery_test",
    srcs = ["discovery_test.cc"],
    deps = [
        ":discovery",
        ":env_vars",
        ":error_utils",
        "//csrc/common:oss_test_main",
        "//shims/torch",  # build_cleaner: keep for c10::WarningUtils
        "//shims/torch/c10/util:base",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
    ],
)

# Implementation details of the TPU_PREMAPPED_BUFFER_SIZE default computed by
# :discovery. Private so that only :discovery and its unit tests can use it.
torch_tpu_cc_library(
    name = "premapped_buffer_defaults",
    srcs = ["premapped_buffer_defaults.cc"],
    hdrs = ["premapped_buffer_defaults.h"],
    visibility = ["//visibility:private"],
    deps = [
        ":env_vars",
        ":tpu_hardware",
        "@com_google_absl//absl/strings",
    ],
)

torch_tpu_cc_test(
    name = "premapped_buffer_defaults_test",
    srcs = ["premapped_buffer_defaults_test.cc"],
    deps = [
        ":env_vars",
        ":premapped_buffer_defaults",
        "//csrc/common:oss_test_main",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/strings",
    ],
)

torch_tpu_cc_library(
    name = "tpu_hardware",
    srcs = ["tpu_hardware.cc"],
    hdrs = ["tpu_hardware.h"],
    deps = [
        ":env_vars",
        ":error_utils",
        ":utils",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
    ],
)

torch_tpu_cc_test(
    name = "tpu_hardware_test",
    srcs = ["tpu_hardware_test.cc"],
    deps = [
        ":env_vars",
        ":error_utils",
        ":tpu_hardware",
        ":utils",
        "//csrc/common:oss_test_main",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/types:span",
    ],
)

torch_tpu_cc_library(
    name = "device_utils",
    hdrs = ["device_utils.h"],
    deps = [
        "@com_google_absl//absl/strings",
    ],
)

torch_tpu_cc_test(
    name = "device_utils_test",
    srcs = ["device_utils_test.cc"],
    deps = [
        ":device_utils",
        "//csrc/common:oss_test_main",
    ],
)

oss_target(
    torch_tpu_cc_library,
    name = "environment",
    srcs = ["environment.cc"],
    hdrs = ["environment.h"],
    deps = [
        ":device_utils",
        ":env_vars",
        ":error_utils",
        ":tpu_hardware",
        "//csrc/distributed/slicebuilder:discovery",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
    ],
)

oss_target(
    torch_tpu_cc_test,
    name = "environment_test",
    srcs = ["environment_test.cc"],
    requires_libtpu = True,
    deps = [
        ":env_vars",
        ":environment",
        "//csrc/common:oss_test_main",
        "//csrc/distributed/slicebuilder:discovery",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
    ],
)

torch_tpu_cc_library(
    name = "thread_pool",
    srcs = ["thread_pool.cc"],
    hdrs = ["thread_pool.h"],
    deps = [
        "@com_google_absl//absl/log:absl_check",
        "@xla//xla/tsl/platform:env",
    ],
)

# NOTE: Configures RPATH for C++ extensions in the standalone pip wheel.
# This ensures the dynamic linker can locate libtorch.so in site-packages/torch/
# at runtime. Two entries cover the two depths at which a torch-linking artifact
# lands in the wheel: the glues and the single-version common at
# site-packages/torch_tpu/{_internal,csrc/common} (../../..), and the per-version torch
# commons at site-packages/torch_tpu/csrc/common/glue_<suffix> (../../../../).
torch_tpu_cc_library(
    name = "torch_rpath_flags",
    linkopts = [
        "-Wl,-rpath='$$ORIGIN/../../torch/lib'",
        "-Wl,-rpath='$$ORIGIN/../../../torch/lib'",
        "-Wl,-rpath='$$ORIGIN/../../../../torch/lib'",
    ],
    # The per-version wheel glues in //csrc/common/glue_<suffix> pull this
    # in through their pywrap_library (extra_deps), so it must be visible to
    # this package's subpackages, not just this package.
    visibility = ["//csrc/common:__subpackages__"],
)

# Single-version aggregator used by bazel-only builds and tests (injected into
# every torch_tpu_py_test via extra_pywrap_deps). Built against the default
# PyTorch; not the wheel layout. (The extension list lives in
# pywrap_extensions.bzl so the per-version wheel pywrap_library targets under
# //csrc/common/glue_<suffix> can share it.)
pywrap_library(
    name = "pywrap_torch_tpu",
    extra_deps = [
        ":torch_rpath_flags",
        "//shims/torch:torch_python",
    ],
    visibility = ["//:__subpackages__"],
    deps = PYWRAP_EXTENSIONS,
)

pywrap_binaries(
    name = "pywrap_torch_tpu_binaries",
    dep = ":pywrap_torch_tpu",
    visibility = ["//:__subpackages__"],
)

# Aggregate of every extension's `_backend_probe` (a plain mirror of its deps).
# Fed to `xla_base_filter`, which re-exports it under the sentinel config so the
# per-version wheel pywrap_library targets can factor the shared, torch-free
# XLA/MLIR/absl backend into a single libxla_base.so.
cc_library(
    # ALLOW_CC_TARGETS=Internal aggregation target for xla_base_filter
    name = "_xla_base_agg",
    visibility = ["//visibility:private"],
    deps = backend_probe_labels(PYWRAP_EXTENSIONS),
)

xla_base_filter(
    name = "xla_base_filter",
    dep = ":_xla_base_agg",
    visibility = ["//:__subpackages__"],
)

torch_tpu_cc_library(
    name = "compile_options_key",
    hdrs = ["compile_options_key.h"],
    deps = [
        ":fingerprint_utils",
        "//shims/torch:torch_headers",
        "@com_google_absl//absl/strings:str_format",
    ],
)

torch_tpu_cc_library(
    name = "cache_key",
    srcs = ["cache_key.cc"],
    hdrs = ["cache_key.h"],
    deps = [
        ":compile_options_key",
        ":dimension_types",
        ":dtype",
        ":error_utils",
        ":fingerprint_utils",
        ":shape",
        ":to_string",
        "//csrc/ops:op_names",
        "//shims/torch:aten_headers",
        "//shims/torch:torch_headers",
        "//shims/torch/c10/core:base_headers",
        "//shims/torch/c10/util:base_headers",
        "//shims/torch/torch/headeronly:torch_headeronly",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/container:inlined_vector",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/log:absl_vlog_is_on",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/types:span",
        "@stablehlo//:stablehlo_ops",
        "@stablehlo//stablehlo/integrations/cpp/builder:attr_type_builder_util",
        "@xla//xla:xla_data_proto_cc",
    ],
)

torch_tpu_cc_library(
    name = "op_name_stack",
    srcs = ["op_name_stack.cc"],
    hdrs = ["op_name_stack.h"],
    deps = [
        ":flags",
        "//csrc/ops:op_names",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/strings",
    ],
)

torch_tpu_cc_test(
    name = "cache_key_test",
    srcs = ["cache_key_test.cc"],
    deps = [
        ":cache_key",
        ":dimension_types",
        ":error_utils",
        ":fingerprint_utils",
        ":status_test_utils",
        "//csrc/common:oss_test_main",
        "//csrc/ops:op_names",
        "//csrc/ops/macros:kernel",
        "//shims/torch:aten_headers",
        "//shims/torch:torch_headers",
        "//shims/torch/c10/core:base_headers",
        "//shims/torch/c10/util:base_headers",
        "//shims/torch/torch/headeronly:torch_headeronly",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/status:statusor",
        "@stablehlo//:stablehlo_ops",
        "@stablehlo//stablehlo/integrations/cpp/builder:attr_type_builder_util",
        "@xla//xla:xla_data_proto_cc",
    ],
)

torch_tpu_cc_test(
    name = "op_name_stack_test",
    srcs = ["op_name_stack_test.cc"],
    deps = [
        ":op_name_stack",
        "//csrc/common:oss_test_main",
        "//csrc/ops:op_names",
    ],
)

torch_tpu_cc_library(
    name = "compilation_cache",
    srcs = ["compilation_cache.cc"],
    hdrs = ["compilation_cache.h"],
    deps = [
        ":cache_key",
        ":compilation",
        ":compilation_cache_utils",
        ":compilation_spec",
        ":compile_options_key",
        ":context_manager",
        ":dimension_types",
        ":dtype",
        ":env_vars",
        ":error_utils",
        ":flags",
        ":reroute_warnings",
        ":shape",
        ":thread_pool",
        ":tier2_compilation_cache",
        ":tier3_compilation_cache",
        ":to_string",
        ":tpu_subslice_utils",
        ":unbounded_dynamic_kernel_registry",
        ":utils",
        "//csrc/common:contain",
        "//csrc/internal/dynamism:dynamism_ops",
        "//csrc/ops:op_builder_utils",
        "//csrc/pjrt:pjrt_state",
        "//shims/torch:torch_headers",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@llvm-project//mlir:IR",
        "@stablehlo//stablehlo/integrations/cpp/builder:attr_type_builder_util",
        "@tsl//tsl/platform:numbers",
        "@tsl//tsl/platform:platform_port",
        "@xla//xla/hlo/utils/concurrency:concurrency_utils",
        "@xla//xla/pjrt:pjrt_client",
        "@xla//xla/pjrt:pjrt_compiler",
        "@xla//xla/pjrt:pjrt_device_dimensions",
        "@xla//xla/pjrt:pjrt_executable",
    ],
)

torch_tpu_cc_library(
    name = "unbounded_dynamic_kernel_registry",
    srcs = ["unbounded_dynamic_kernel_registry.cc"],
    hdrs = ["unbounded_dynamic_kernel_registry.h"],
    deps = [
        ":cache_key",
        ":compilation",
        ":compilation_spec",
        ":error_utils",
        ":shape",
        "//csrc/ops:op_names",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@xla//xla/pjrt:pjrt_client",
        "@xla//xla/pjrt:pjrt_executable",
    ],
)

torch_tpu_cc_test(
    name = "unbounded_dynamic_kernel_registry_test",
    srcs = ["unbounded_dynamic_kernel_registry_test.cc"],
    # go/cppdebugflags#increasing-your-size-limits
    exec_properties = {"cpp_link.mem": "16g"},  # multiline select
    requires_libtpu = True,
    deps = [
        ":cache_key",
        ":compilation",
        ":compilation_spec",
        ":dimension_types",
        ":error_utils",
        ":fingerprint_utils",
        ":shape",
        ":unbounded_dynamic_kernel_registry",
        "//csrc/common:oss_test_main",
        "//csrc/experimental/precompiled_kernels:kernel_utils",
        "//csrc/ops:op_names",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@stablehlo//stablehlo/integrations/cpp/builder:attr_type_builder_util",
        "@xla//xla/pjrt:pjrt_client",
        "@xla//xla/pjrt:pjrt_executable",
    ],
)

oss_target(
    torch_tpu_cc_library,
    name = "contain",
    srcs = ["contain.cc"],
    hdrs = ["contain.h"],
    deps = [
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/status:statusor",
    ],
)

torch_tpu_cc_library(
    name = "compilation_test_helper",
    testonly = True,
    hdrs = ["compilation_test_helper.h"],
    deps = [
        ":compilation",
        ":compilation_spec",
        "@com_google_absl//absl/log:absl_check",
    ],
)

torch_tpu_cc_library(
    name = "mlir_test_modules",
    testonly = True,
    srcs = ["mlir_test_modules.cc"],
    hdrs = ["mlir_test_modules.h"],
    deps = [
        ":compilation",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/strings",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Parser",
        "@xla//xla/pjrt:maybe_owning_mlir_module",
    ],
)

# Since GetAllowExcessPrecision() memoizes the value of XLA_FLAGS in a static
# variable, we need three separate test targets to verify different
# environment configurations in fresh processes.
#
# Tests that excess precision defaults to False when XLA_FLAGS env var is unset.
torch_tpu_cc_test(
    name = "compilation_excess_precision_env_unset_test",
    srcs = ["compilation_excess_precision_env_test.cc"],
    env = {"EXPECTED_VALUE": "false"},
    deps = [
        ":excess_precision",
        "//csrc/common:oss_test_main",
    ],
)

# Tests that excess precision is True when XLA_FLAGS explicitly enables it.
torch_tpu_cc_test(
    name = "compilation_excess_precision_env_true_test",
    srcs = ["compilation_excess_precision_env_test.cc"],
    env = {
        "EXPECTED_VALUE": "true",
        "XLA_FLAGS": "--xla_allow_excess_precision=true",
    },
    deps = [
        ":excess_precision",
        "//csrc/common:oss_test_main",
    ],
)

# Tests that excess precision is False when XLA_FLAGS explicitly disables it.
torch_tpu_cc_test(
    name = "compilation_excess_precision_env_false_test",
    srcs = ["compilation_excess_precision_env_test.cc"],
    env = {
        "EXPECTED_VALUE": "false",
        "XLA_FLAGS": "--xla_allow_excess_precision=false",
    },
    deps = [
        ":excess_precision",
        "//csrc/common:oss_test_main",
    ],
)

# Tests that GetAllowExcessPrecisionUnmemoized parses XLA_FLAGS without
# expanding `${RANK}` in `XLA_FLAGS` or `LIBTPU_INIT_ARGS`.
torch_tpu_cc_test(
    name = "compilation_excess_precision_env_rank_placeholder_test",
    srcs = ["compilation_excess_precision_env_test.cc"],
    env = {
        "EXPECTED_VALUE": "true",
        "EXPECT_UNEXPANDED_RANK": "true",
        "LIBTPU_INIT_ARGS": "--log_dir=/tmp/libtpu_${RANK}",
        "XLA_FLAGS": "--xla_disable_hlo_passes=alice's_pass --xla_dump_to=/tmp/dump_${RANK} --xla_allow_excess_precision=\"true\"",
    },
    deps = [
        ":excess_precision",
        "//csrc/common:oss_test_main",
    ],
)

# Tests that a flag-like token embedded inside a quoted path value is ignored
# by both the unmemoized and memoized excess precision readers.
torch_tpu_cc_test(
    name = "compilation_excess_precision_env_quoted_path_test",
    srcs = ["compilation_excess_precision_env_test.cc"],
    env = {
        "EXPECTED_VALUE": "false",
        "XLA_FLAGS": "--xla_dump_to=\"/tmp/a --xla_allow_excess_precision=true b\"",
    },
    deps = [
        ":excess_precision",
        "//csrc/common:oss_test_main",
    ],
)

torch_tpu_cc_test(
    name = "compilation_test",
    srcs = ["compilation_test.cc"],
    # go/cppdebugflags#increasing-your-size-limits
    exec_properties = {"cpp_link.mem": "16g"},  # multiline select
    requires_libtpu = True,
    tags = [
        "requires-tpu-v5lite",
    ],
    deps = [
        ":cache_key",
        ":compilation",
        ":compilation_cache_utils",
        ":compilation_spec",
        ":compilation_test_helper",
        ":compile_options_key",
        ":context_manager",
        ":dimension_types",
        ":env_vars",
        ":error_utils",
        ":excess_precision",
        ":fingerprint_utils",
        ":mlir_test_modules",
        ":shape",
        ":status_test_utils",
        ":tpu_subslice_test_helper",
        ":tpu_subslice_utils",
        "//csrc/common:oss_test_main",
        "//csrc/eager:device_assignment",
        "//csrc/ops:op_builder_utils",
        "//csrc/pjrt:pjrt_state",
        "//shims/torch:torch_headers",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Parser",
        "@xla//xla:shape_util",
        "@xla//xla:xla_data_proto_cc",
        "@xla//xla:xla_proto_cc",
        "@xla//xla/hlo/builder:xla_builder",
        "@xla//xla/hlo/builder:xla_computation",
        "@xla//xla/hlo/ir:hlo",
        "@xla//xla/pjrt:maybe_owning_mlir_module",
        "@xla//xla/pjrt:pjrt_client",
        "@xla//xla/pjrt:pjrt_device_dimensions",
        "@xla//xla/pjrt:pjrt_executable",
        "@xla//xla/pjrt/plugin/xla_tpu:xla_tpu_pjrt_client",  # buildcleaner: keep
        "@xla//xla/service:computation_layout",
    ],
)

torch_tpu_cc_library(
    name = "compilation_cache_test_utils",
    testonly = True,
    srcs = ["compilation_cache_test_utils.cc"],
    hdrs = ["compilation_cache_test_utils.h"],
    deps = [
        ":cache_key",
        ":compilation",
        ":compilation_cache",
        ":compilation_spec",
        ":error_utils",
        ":shape",
        ":unbounded_dynamic_kernel_registry",
        "//csrc/ops:op_names",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@xla//xla:shape_util",
        "@xla//xla:xla_data_proto_cc",
        "@xla//xla/hlo/builder:xla_builder",
        "@xla//xla/hlo/builder:xla_computation",
        "@xla//xla/pjrt:pjrt_client",
        "@xla//xla/pjrt:pjrt_executable",
    ],
)

torch_tpu_cc_test(
    name = "compilation_cache_test",
    srcs = ["compilation_cache_test.cc"],
    # go/cppdebugflags#increasing-your-size-limits
    exec_properties = {"cpp_link.mem": "16g"},  # multiline select
    requires_libtpu = True,
    tags = ["requires-tpu-v5lite"],
    deps = [
        ":cache_key",
        ":compilation",
        ":compilation_cache",
        ":compilation_cache_test_utils",
        ":compilation_spec",
        ":compile_options_key",
        ":dimension_types",
        ":dtype",
        ":error_utils",
        ":fingerprint_utils",
        ":flags",
        ":shape",
        ":status_test_utils",
        ":unbounded_dynamic_kernel_registry",
        ":utils",
        "//csrc/common:contain",
        "//csrc/common:oss_test_main",
        "//csrc/experimental/precompiled_kernels:kernel_utils",
        "//csrc/ops:op_builder_utils",
        "//csrc/ops:op_names",
        "//csrc/pjrt:pjrt_state",
        "//shims/torch:torch_headers",
        "@com_google_absl//absl/base:log_severity",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/container:inlined_vector",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/log:scoped_mock_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "@stablehlo//stablehlo/integrations/cpp/builder:attr_type_builder_util",
        "@xla//xla/pjrt:pjrt_client",
        "@xla//xla/pjrt:pjrt_executable",
        "@xla//xla/pjrt/plugin/xla_tpu:xla_tpu_pjrt_client",  # buildcleaner: keep
    ],
)

# Tests that enable the tier-2 and tier-3 caches. They are in a separate target
# from compilation_cache_test since the cache env vars are read once per
# process.
torch_tpu_cc_test(
    name = "compilation_cache_tiered_test",
    srcs = ["compilation_cache_tiered_test.cc"],
    # go/cppdebugflags#increasing-your-size-limits
    exec_properties = {"cpp_link.mem": "16g"},  # multiline select
    requires_libtpu = True,
    tags = ["requires-tpu-v5lite"],
    deps = [
        ":cache_key",
        ":compilation",
        ":compilation_cache",
        ":compilation_cache_test_utils",
        ":compilation_cache_utils",
        ":compilation_spec",
        ":compile_options_key",
        ":dimension_types",
        ":env_vars",
        ":error_utils",
        ":fingerprint_utils",
        ":shape",
        ":tier2_compilation_cache",
        ":tier3_compilation_cache",
        ":unbounded_dynamic_kernel_registry",
        "//csrc/common:oss_test_main",
        "//csrc/experimental/precompiled_kernels:kernel_utils",
        "//csrc/ops:op_names",
        "//csrc/pjrt:pjrt_state",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@llvm-project//mlir:IR",
        "@stablehlo//stablehlo/integrations/cpp/builder:attr_type_builder_util",
        "@xla//xla/pjrt:pjrt_client",
        "@xla//xla/pjrt:pjrt_executable",
        "@xla//xla/pjrt/plugin/xla_tpu:xla_tpu_pjrt_client",  # buildcleaner: keep
    ],
)

torch_tpu_cc_test(
    name = "compilation_thread_num_test",
    srcs = ["compilation_thread_num_test.cc"],
    exec_properties = {"cpp_link.mem": "16g"},  # multiline select
    requires_libtpu = True,
    tags = [
        # Needs exclusive access to machine as we are testing hardware behavior. Without this,
        # `blaze test --runs_per_test` may fail.
        "exclusive",
    ],
    deps = [
        ":compilation_cache",
        ":flags",
        "//csrc/common:oss_test_main",
        "//shims/torch:torch_headers",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/strings",
        "@xla//xla/pjrt/plugin/xla_tpu:xla_tpu_pjrt_client",  # buildcleaner: keep
    ],
)

exports_files([
    "contain.h",
    "environment.h",
])

torch_tpu_cc_test(
    name = "compilation_parse_xla_options_test",
    srcs = ["compilation_parse_xla_options_test.cc"],
    # go/cppdebugflags#increasing-your-size-limits
    exec_properties = {"cpp_link.mem": "16g"},  # multiline select
    tags = [
        "requires-tpu-v5lite",
    ],
    deps = [
        ":compilation",
        ":compilation_spec",
        ":compilation_test_helper",
        "//csrc/common:oss_test_main",
        "//csrc/pjrt:pjrt_state",
        "//shims/torch:torch_headers",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status",
        "@xla//xla:xla_proto_cc",
        "@xla//xla/pjrt:pjrt_executable",
        "@xla//xla/pjrt/plugin/xla_tpu:xla_tpu_pjrt_client",  # buildcleaner: keep
    ],
)

torch_tpu_cc_test(
    name = "compile_options_key_test",
    srcs = ["compile_options_key_test.cc"],
    # go/cppdebugflags#increasing-your-size-limits
    exec_properties = {"cpp_link.mem": "16g"},  # multiline select
    tags = [
        "requires-tpu-v5lite",
    ],
    deps = [
        ":compilation",
        ":compilation_spec",
        ":compilation_test_helper",
        ":compile_options_key",
        ":env_vars",
        ":fingerprint_utils",
        "//csrc/common:oss_test_main",
        "//csrc/pjrt:pjrt_state",
        "@com_google_absl//absl/log:absl_check",
        "@xla//xla/pjrt:pjrt_executable",
        "@xla//xla/service:device_assignment",
    ],
)

torch_tpu_cc_test(
    name = "tier3_compilation_cache_test",
    srcs = ["tier3_compilation_cache_test.cc"],
    env = {
        "TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT": "/tmp/my_cache",
    },
    exec_properties = {
        "cpp_link.mem": "16g",  # Needed for asan.
    },
    tags = [
        "requires-tpu-v5lite",
    ],
    deps = [
        ":cache_key",
        ":compilation_cache_utils",
        ":compilation_spec",
        ":dimension_types",
        ":env_vars",
        ":error_utils",
        ":tier3_compilation_cache",
        "//csrc/common:oss_test_main",
        "//csrc/pjrt:pjrt_state",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
    ],
)

# Like tier3_compilation_cache_test, but uses a remote filesystem for the
# tier-3 cache.
torch_tpu_cc_test(
    name = "remote_tier3_compilation_cache_test",
    srcs = ["tier3_compilation_cache_test.cc"],
    env = {
        "TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT": "gs://torchtpu-shared/remote_tier3_compilation_cache_test",
    },
    exec_properties = {
        "cpp_link.mem": "16g",  # Needed for asan.
    },
    tags = [
        "requires-net:external",  # Requires remote file access.
        "requires-tpu-v5lite",
    ] + if_oss(
        # TODO: b/567928058 - RBE workers lack write access to the
        # gs://torchtpu-shared cache root used by this test.
        ["no-remote-exec"],
        [],
    ),
    deps = [
        ":cache_key",
        ":compilation_cache_utils",
        ":compilation_spec",
        ":dimension_types",
        ":env_vars",
        ":error_utils",
        ":tier3_compilation_cache",
        "//csrc/common:oss_test_main",
        "//csrc/pjrt:pjrt_state",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
    ],
)

torch_tpu_cc_test(
    name = "compilation_cache_remote_filesystem_test",
    srcs = ["compilation_cache_remote_filesystem_test.cc"],
    env = {
        "TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT": "gs://torchtpu-shared/compilation_cache_remote_filesystem_test",
    },
    exec_properties = {
        "cpp_link.mem": "16g",  # Needed for asan.
    },
    tags = [
        "requires-net:external",  # Requires remote file access.
        "requires-tpu-v5lite",
    ] + if_oss(
        # TODO: b/567928058 - RBE workers lack write access to the
        # gs://torchtpu-shared cache root used by this test.
        ["no-remote-exec"],
        [],
    ),
    deps = [
        ":cache_key",
        ":compilation_cache_utils",
        ":compilation_spec",
        ":env_vars",
        ":tier2_compilation_cache",  # buildcleaner: keep
        ":tier3_compilation_cache",
        "//csrc/common:oss_test_main",
        "//csrc/pjrt:pjrt_state",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@tsl//tsl/platform:path",
        "@xla//xla/tsl/platform:env",
    ],
)

torch_tpu_cc_library(
    name = "dynamism_utils",
    srcs = ["dynamism_utils.cc"],
    hdrs = ["dynamism_utils.h"],
    deps = [
        ":error_utils",
        "//csrc/eager:device_buffer",
        "//csrc/eager:traversal",
        "//csrc/ops:op_builder_utils",
        "//shims/torch:torch_headers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Support",
        "@stablehlo//:stablehlo_broadcast_lowering",
    ],
)

torch_tpu_cc_test(
    name = "dynamism_utils_test",
    srcs = ["dynamism_utils_test.cc"],
    exec_properties = {
        "cpp_link.mem": "16g",  # Needed for asan.
    },
    requires_libtpu = True,
    deps = [
        ":cache_key",
        ":dimension_types",
        ":dynamism_utils",
        ":error_utils",
        ":shape",
        ":status_test_utils",
        "//csrc/common:oss_test_main",
        "//csrc/eager:device_buffer",
        "//csrc/eager:traversal",
        "//csrc/ops:binary",
        "//csrc/ops:op_builder_utils",
        "//csrc/ops:op_names",
        "//csrc/ops:python_context",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@llvm-project//mlir:IR",
        "@stablehlo//:register",
        "@stablehlo//stablehlo/integrations/cpp/builder:attr_type_builder_util",
        "@stablehlo//stablehlo/integrations/cpp/builder:mlir_builder",
    ],
)

torch_tpu_cc_library(
    name = "context_manager",
    srcs = ["context_manager.cc"],
    hdrs = ["context_manager.h"],
    deps = [
        ":context_states",
        "//shims/torch:torch_headers",
        "//shims/torch/c10/util:base",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/log:absl_check",
    ],
)

torch_tpu_cc_test(
    name = "context_state_access_test",
    srcs = ["context_state_access_test.cc"],
    deps = [
        ":context_manager",
        ":context_states",
        "//csrc/common:oss_test_main",
        "//csrc/eager:eager_mode",
        "//shims/torch",
        "//shims/torch/c10/util:base_headers",
        "@com_google_absl//absl/cleanup",
    ],
)

torch_tpu_cc_library(
    name = "device_type",
    hdrs = ["device_type.h"],
    deps = [
        "//shims/torch:torch_headers",
        "//shims/torch/c10/core:base_headers",
        "//shims/torch/torch/headeronly:torch_headeronly",
    ],
)

torch_tpu_cc_test(
    name = "tier3_compilation_cache_enablement_test",
    srcs = ["tier3_compilation_cache_enablement_test.cc"],
    # go/cppdebugflags#increasing-your-size-limits
    exec_properties = {
        "cpp_link.mem": "16g",  # Avoid CppLink OOM in asan build.
    },
    requires_libtpu = True,
    deps = [
        ":compilation_cache_utils",
        ":flags",
        "//csrc/common:oss_test_main",
        "@com_google_absl//absl/flags:flag",
    ],
)

torch_tpu_cc_library(
    name = "status_test_utils",
    testonly = True,
    hdrs = ["status_test_utils.h"],
    deps = ["@com_google_googletest//:gtest"],
)

torch_tpu_cc_library(
    name = "error_test_utils",
    testonly = True,
    hdrs = ["error_test_utils.h"],
    deps = [
        ":error_utils",
        "@com_google_googletest//:gtest",
    ],
)

torch_tpu_cc_test(
    name = "status_test_utils_test",
    srcs = ["status_test_utils_test.cc"],
    deps = [
        ":error_utils",
        ":status_test_utils",
        "//csrc/common:oss_test_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
    ],
)

torch_tpu_cc_library(
    name = "process",
    srcs = ["process.cc"],
    hdrs = ["process.h"],
    deps = [
        ":env_vars",
        "@com_google_absl//absl/strings",
    ],
)

torch_tpu_cc_test(
    name = "process_test",
    srcs = ["process_test.cc"],
    deps = [
        ":process",
        "//csrc/common:oss_test_main",
    ],
)

torch_tpu_package_end()
