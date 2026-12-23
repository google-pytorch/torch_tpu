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

load(
    "//build_files:accelerator_specification.bzl",
    "run_on_config",
    "tpu_config",
    "tpus",
)
load(
    "//build_files:build_defs.bzl",
    "torch_tpu_cc_library",
    "torch_tpu_cc_test",
    "torch_tpu_package_end",
)

licenses(["notice"])

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = ["//:__subpackages__"],
)

torch_tpu_cc_library(
    name = "mosaic_custom_call",
    srcs = ["mosaic_custom_call.cc"],
    hdrs = ["mosaic_custom_call.h"],
    deps = [
        "//csrc/common:error_utils",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@xla//xla:shape_util",
        "@xla//xla:xla_data_proto_cc",
        "@xla//xla/hlo/ir:hlo",
        "@xla//xla/service:hlo_module_config",
    ],
)

torch_tpu_cc_library(
    name = "kernel_test_utils",
    testonly = True,
    srcs = ["kernel_test_utils.cc"],
    hdrs = ["kernel_test_utils.h"],
    deps = [
        "//csrc/common:error_utils",
        "@com_google_absl//absl/status:statusor",
        "@xla//xla/pjrt:pjrt_api",
        "@xla//xla/pjrt:pjrt_client",
        "@xla//xla/pjrt/c_api_client:pjrt_c_api_client",
        "@xla//xla/pjrt/plugin/xla_tpu:xla_tpu_pjrt_client",  # buildcleaner: keep
    ],
)

torch_tpu_cc_library(
    name = "kernel_utils",
    srcs = ["kernel_utils.cc"],
    hdrs = ["kernel_utils.h"],
    deps = [
        ":mosaic_custom_call",
        "//csrc/common:cache_key",
        "//csrc/common:compilation",
        "//csrc/common:compilation_spec",
        "//csrc/common:compile_options_key",
        "//csrc/common:dimension_types",
        "//csrc/common:dtype",
        "//csrc/common:error_utils",
        "//csrc/common:layout_utils",
        "//csrc/common:libtpu_version",
        "//csrc/common:shape",
        "//csrc/common:unbounded_dynamic_kernel_registry",
        "//csrc/common:version",
        "//csrc/internal/mosaic/kiln",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@xla//xla:shape_util",
        "@xla//xla:xla_data_proto_cc",
        "@xla//xla/client:executable_build_options",
        "@xla//xla/hlo/builder:xla_computation",
        "@xla//xla/hlo/ir:hlo",
        "@xla//xla/pjrt:pjrt_client",
        "@xla//xla/pjrt:pjrt_executable",
    ],
)

torch_tpu_cc_library(
    name = "stream_compaction",
    srcs = ["stream_compaction.cc"],
    hdrs = ["stream_compaction.h"],
    deps = [
        ":kernel_utils",
        "//csrc/internal/mosaic/kiln",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/types:span",
    ],
)

torch_tpu_cc_library(
    name = "matmul",
    srcs = ["matmul.cc"],
    hdrs = ["matmul.h"],
    deps = [
        ":kernel_utils",
        "//csrc/common:cache_key",
        "//csrc/common:compilation",
        "//csrc/common:compilation_spec",
        "//csrc/common:error_utils",
        "//csrc/common:fingerprint_utils",
        "//csrc/common:shape",
        "//csrc/common:unbounded_dynamic_kernel_registry",
        "//csrc/internal/mosaic:kiln_utils",
        "//csrc/internal/mosaic/kiln",
        "//csrc/ops:op_names",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@stablehlo//:stablehlo_ops",
        "@stablehlo//stablehlo/integrations/cpp/builder:attr_type_builder_util",
        "@xla//xla:shape_util",
        "@xla//xla:xla_data_proto_cc",
        "@xla//xla/pjrt:pjrt_client",
        "@xla//xla/pjrt:pjrt_executable",
    ],
)

torch_tpu_cc_library(
    name = "nonzero_indices",
    srcs = ["nonzero_indices.cc"],
    hdrs = ["nonzero_indices.h"],
    deps = [
        ":kernel_utils",
        ":mosaic_custom_call",
        ":stream_compaction",
        "//csrc/common:cache_key",
        "//csrc/common:compilation",
        "//csrc/common:compilation_spec",
        "//csrc/common:dimension_types",
        "//csrc/common:dtype",
        "//csrc/common:error_utils",
        "//csrc/common:fingerprint_utils",
        "//csrc/common:layout_utils",
        "//csrc/common:shape",
        "//csrc/common:unbounded_dynamic_kernel_registry",
        "//csrc/internal/mosaic:kiln_utils",
        "//csrc/internal/mosaic/kiln",
        "//csrc/ops:op_names",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@stablehlo//stablehlo/integrations/cpp/builder:attr_type_builder_util",
        "@xla//xla:shape_util",
        "@xla//xla:xla_data_proto_cc",
        "@xla//xla/hlo/ir:hlo",
        "@xla//xla/pjrt:pjrt_client",
        "@xla//xla/pjrt:pjrt_executable",
    ],
)

torch_tpu_cc_library(
    name = "unique",
    srcs = ["unique.cc"],
    hdrs = ["unique.h"],
    deps = [
        ":kernel_utils",
        ":stream_compaction",
        "//csrc/common:cache_key",
        "//csrc/common:compilation",
        "//csrc/common:compilation_spec",
        "//csrc/common:dtype",
        "//csrc/common:error_utils",
        "//csrc/common:fingerprint_utils",
        "//csrc/common:layout_utils",
        "//csrc/common:shape",
        "//csrc/common:unbounded_dynamic_kernel_registry",
        "//csrc/internal/mosaic:kiln_utils",
        "//csrc/internal/mosaic/kiln",
        "//csrc/ops:op_names",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status:statusor",
        "@stablehlo//stablehlo/integrations/cpp/builder:attr_type_builder_util",
        "@xla//xla:shape_util",
        "@xla//xla:xla_data_proto_cc",
        "@xla//xla/pjrt:pjrt_client",
        "@xla//xla/pjrt:pjrt_executable",
    ],
)

# Registers every precompiled unbounded dynamic kernel with
# //csrc/common:unbounded_dynamic_kernel_registry when
# loaded. Nothing references its symbols, hence `alwayslink`. Depends on
# Mosaic through the kernels, so link it only into TPU-only targets.
torch_tpu_cc_library(
    name = "kernel_registration",
    srcs = ["kernel_registration.cc"],
    deps = [
        ":matmul",
        ":nonzero_indices",
        ":unique",
        "//csrc/common:unbounded_dynamic_kernel_registry",
        "//csrc/experimental/precompiled_kernels/sort",
        "@com_google_absl//absl/log:absl_check",
    ],
    alwayslink = True,
)

torch_tpu_cc_test(
    name = "kernel_utils_test",
    srcs = ["kernel_utils_test.cc"],
    exec_properties = {
        "cpp_link.mem": "16g",  # Needed for asan.
    },
    requires_libtpu = True,
    deps = [
        ":kernel_utils",
        ":mosaic_custom_call",
        "//csrc/common:cache_key",
        "//csrc/common:fingerprint_utils",
        "//csrc/common:libtpu_version",
        "//csrc/common:oss_test_main",
        "//csrc/common:shape",
        "//csrc/common:status_test_utils",
        "//csrc/ops:op_names",
        "@com_google_absl//absl/types:span",
        "@stablehlo//stablehlo/integrations/cpp/builder:attr_type_builder_util",
        "@xla//xla:shape_util",
        "@xla//xla:xla_data_proto_cc",
        "@xla//xla/hlo/ir:hlo",
    ],
)

torch_tpu_cc_test(
    name = "matmul_test",
    srcs = ["matmul_test.cc"],
    compatible_accelerators = tpus(),
    exec_properties = {
        "cpp_link.mem": "16g",  # Needed for asan.
    },
    deps = [
        ":kernel_utils",
        ":matmul",
        "//csrc/common:cache_key",
        "//csrc/common:fingerprint_utils",
        "//csrc/common:oss_test_main",
        "//csrc/common:shape",
        "//csrc/common:unbounded_dynamic_kernel_registry",
        "//csrc/ops:op_names",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status:statusor",
        "@stablehlo//:stablehlo_ops",
        "@stablehlo//stablehlo/integrations/cpp/builder:attr_type_builder_util",
    ],
)

torch_tpu_cc_test(
    name = "mosaic_custom_call_test",
    srcs = ["mosaic_custom_call_test.cc"],
    compatible_accelerators = tpus(),
    exec_properties = {
        "cpp_link.mem": "16g",  # Needed for asan.
    },
    notest_oss = True,  # NOTEST_OSS_OK=Requires libtpu >= 0.0.48 with operand_to_metadata support
    run_on = run_on_config(
        presubmit = [tpu_config("v5p")],
        reason = "Keeps the pre-migration v5p placement.",
    ),
    deps = [
        ":kernel_test_utils",
        ":mosaic_custom_call",
        "//csrc/common:error_utils",
        "//csrc/common:oss_test_main",
        "//csrc/common:status_test_utils",
        "//csrc/internal/mosaic/kiln",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/types:span",
        "@xla//xla:literal",
        "@xla//xla:literal_util",
        "@xla//xla:shape_layout",
        "@xla//xla:shape_util",
        "@xla//xla:xla_data_proto_cc",
        "@xla//xla/hlo/ir:hlo",
        "@xla//xla/pjrt:pjrt_client",
        "@xla//xla/pjrt:pjrt_executable",
        "@xla//xla/service:hlo_runner",
    ],
)

torch_tpu_cc_test(
    name = "nonzero_indices_test",
    srcs = ["nonzero_indices_test.cc"],
    compatible_accelerators = tpus(),
    exec_properties = {
        "cpp_link.mem": "16g",  # Needed for asan.
    },
    deps = [
        ":kernel_utils",
        ":nonzero_indices",
        "//csrc/common:cache_key",
        "//csrc/common:dimension_types",
        "//csrc/common:fingerprint_utils",
        "//csrc/common:oss_test_main",
        "//csrc/common:shape",
        "//csrc/common:unbounded_dynamic_kernel_registry",
        "//csrc/ops:op_names",
        "@com_google_absl//absl/status:statusor",
        "@stablehlo//stablehlo/integrations/cpp/builder:attr_type_builder_util",
    ],
)

torch_tpu_cc_test(
    name = "unique_test",
    srcs = ["unique_test.cc"],
    compatible_accelerators = tpus(),
    exec_properties = {
        "cpp_link.mem": "16g",  # Needed for asan.
    },
    deps = [
        ":kernel_utils",
        ":unique",
        "//csrc/common:cache_key",
        "//csrc/common:fingerprint_utils",
        "//csrc/common:oss_test_main",
        "//csrc/common:shape",
        "//csrc/common:unbounded_dynamic_kernel_registry",
        "//csrc/ops:op_names",
        "@com_google_absl//absl/status:statusor",
        "@stablehlo//stablehlo/integrations/cpp/builder:attr_type_builder_util",
    ],
)

torch_tpu_package_end()
