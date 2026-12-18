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
    "//build_files:build_defs.bzl",
    "REQUIRES_V5_MULTI_DEVICE",
    "if_oss",
    "torch_tpu_cc_library",
    "torch_tpu_cc_test",
    "torch_tpu_package_end",
)
load(
    "//shims/build_files:build_defs.bzl",
    "TT_FRIENDS",
)

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = ["//:__subpackages__"],
)

torch_tpu_cc_library(
    name = "compatibility",
    srcs = ["compatibility.cc"],
    hdrs = ["compatibility.h"],
    deps = [
        "//csrc/common:compilation_cache_utils",
        "//csrc/common:env_vars",
        "//csrc/common:error_utils",
        "//csrc/common:libtpu_version",
        "//csrc/pjrt:pjrt_state",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@xla//xla/pjrt:pjrt_abi_version",
        "@xla//xla/pjrt:pjrt_api",
        "@xla//xla/pjrt:pjrt_client",
        "@xla//xla/pjrt:pjrt_compiler",
        "@xla//xla/pjrt:pjrt_device_description",
        "@xla//xla/pjrt:pjrt_device_dimensions",
        "@xla//xla/pjrt/c:pjrt_c_api_hdrs",
    ],
)

torch_tpu_cc_test(
    name = "compatibility_test",
    srcs = ["compatibility_test.cc"],
    deps = [
        ":compatibility",
        "//csrc/common:error_utils",
        "//csrc/common:oss_test_main",
        "//csrc/common:status_builder",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
    ],
)

torch_tpu_cc_library(
    name = "manifest",
    srcs = ["manifest.cc"],
    hdrs = ["manifest.h"],
    deps = [
        ":compatibility",
        "//csrc/common:dimension_types",
        "//csrc/common:error_utils",
        "//csrc/common:utils",
        "//shims/torch/c10",
        "//shims/torch/c10/core:base_headers",
        "//shims/torch/torch/headeronly:torch_headeronly",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@llvm-project//llvm:Support",
        "@tsl//tsl/platform:path",
        "@xla//xla/tsl/platform:env",
    ],
)

torch_tpu_cc_test(
    name = "manifest_test",
    srcs = ["manifest_test.cc"],
    deps = [
        ":manifest",
        "//csrc/common:error_utils",
        "//csrc/common:oss_test_main",
        "//csrc/common:status_test_utils",
        "//shims/torch/c10",
        "//shims/torch/torch/headeronly:torch_headeronly",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings",
        "@tsl//tsl/platform:path",
        "@xla//xla/tsl/platform:env",
    ],
)

torch_tpu_cc_library(
    name = "output_reconstructor",
    srcs = ["output_reconstructor.cc"],
    hdrs = ["output_reconstructor.h"],
    deps = [
        ":manifest",
        "//csrc/common:error_utils",
        "//csrc/common:to_string",
        "//csrc/common:utils",
        "//csrc/ops/view_decomposition:force_strides",
        "//shims/torch",
        "//shims/torch:aten_headers",
        "//shims/torch/c10",
        "//shims/torch/c10/core:base_headers",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
    ],
)

torch_tpu_cc_library(
    name = "deviceless_compiler",
    srcs = ["deviceless_compiler.cc"],
    hdrs = ["deviceless_compiler.h"],
    deps = [
        ":compatibility",
        "//csrc/common:compilation",
        "//csrc/common:compilation_spec",
        "//csrc/common:device_type",
        "//csrc/common:env_vars",
        "//csrc/common:error_utils",
        "//csrc/common:tpu_subslice_utils",
        "//csrc/distributed:process_group_tpu",
        "//csrc/distributed:types",
        "//csrc/eager:device_assignment",
        "//csrc/eager:prepare_traversal",
        "//csrc/eager:traversal",
        "//csrc/pjrt:pjrt_state",
        "//shims/torch",
        "//shims/torch:aten_headers",
        "//shims/torch:torch_headers",
        "//shims/torch/c10/util:base_headers",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Support",
        "@stablehlo//:stablehlo_ops",
        "@xla//xla/client:executable_build_options",
        "@xla//xla/pjrt:maybe_owning_mlir_module",
        "@xla//xla/pjrt:pjrt_common",
        "@xla//xla/pjrt:pjrt_compiler",
        "@xla//xla/pjrt:pjrt_device_description",
        "@xla//xla/pjrt:pjrt_device_dimensions",
        "@xla//xla/pjrt:pjrt_executable",
        "@xla//xla/pjrt/c_api_client:pjrt_c_api_client",
        "@xla//xla/pjrt/plugin/xla_tpu:xla_tpu_pjrt_client",  # buildcleaner: keep
        "@xla//xla/service:device_assignment",
    ],
)

torch_tpu_cc_test(
    name = "deviceless_compiler_test",
    srcs = ["deviceless_compiler_test.cc"],
    exec_properties = {
        "cpp_link.mem": "16g",
    },
    requires_libtpu = True,
    deps = [
        ":aot_test_utils",
        ":compatibility",
        ":deviceless_compiler",
        "//csrc/common:cache_key",
        "//csrc/common:compilation",
        "//csrc/common:compilation_spec",
        "//csrc/common:dimension_types",
        "//csrc/common:env_vars",
        "//csrc/common:error_utils",
        "//csrc/common:excess_precision",
        "//csrc/common:oss_test_main",
        "//csrc/common:status_test_utils",
        "//csrc/eager:device_buffer",
        "//csrc/eager:device_buffer_utils",
        "//csrc/eager:eager_mode",
        "//csrc/eager:tensor_to_buffer",
        "//csrc/ops:op_builder_utils",
        "//csrc/ops:op_names",
        "//csrc/ops:python_context",
        "//csrc/pjrt:pjrt_state",
        "//shims/torch:aten_headers",
        "//shims/torch:torch_headers",
        "//shims/torch/c10/util:base_headers",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Parser",
        "@stablehlo//:register",
        "@stablehlo//:stablehlo_ops",
        "@stablehlo//stablehlo/integrations/cpp/builder:attr_type_builder_util",
        "@stablehlo//stablehlo/integrations/cpp/builder:mlir_builder",
        "@xla//xla:debug_options_flags",
        "@xla//xla:shape_util",
        "@xla//xla:xla_data_proto_cc",
        "@xla//xla:xla_proto_cc",
        "@xla//xla/pjrt:maybe_owning_mlir_module",
        "@xla//xla/pjrt:pjrt_common",
        "@xla//xla/pjrt:pjrt_compiler",
        "@xla//xla/pjrt:pjrt_device_description",
        "@xla//xla/pjrt:pjrt_device_dimensions",
        "@xla//xla/pjrt:pjrt_executable",
        "@xla//xla/tsl/concurrency:ref_count",
        "@xla//xla/tsl/platform:subprocess",
    ],
)

torch_tpu_cc_library(
    name = "runner",
    srcs = ["runner.cc"],
    hdrs = ["runner.h"],
    deps = [
        ":compatibility",
        ":manifest",
        ":output_reconstructor",
        "//csrc/common:compilation",
        "//csrc/common:compilation_spec",
        "//csrc/common:device_type",
        "//csrc/common:dimension_types",
        "//csrc/common:dtype",
        "//csrc/common:env_vars",
        "//csrc/common:error_utils",
        "//csrc/common:macro_utils",
        "//csrc/common:status_builder",
        "//csrc/common:to_string",
        "//csrc/common:tpu_subslice_utils",
        "//csrc/common:utils",
        "//csrc/distributed:process_group_tpu",
        "//csrc/distributed:types",
        "//csrc/eager:device_assignment",
        "//csrc/eager:device_assignment_pipeline",
        "//csrc/eager:device_buffer",
        "//csrc/eager:device_gen_impl",
        "//csrc/eager:tensor_to_buffer",
        "//csrc/internal/compile:compiled_mode",
        "//csrc/ops:op_names",
        "//csrc/pjrt:pjrt_state",
        "//csrc/pjrt:pjrt_transfer",
        "//shims/torch",
        "//shims/torch:aten_headers",
        "//shims/torch:torch_headers",
        "//shims/torch/c10",
        "//shims/torch/c10/core:base_headers",
        "//shims/torch/c10/util:base_headers",
        "//shims/torch/torch/headeronly:torch_headeronly",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/container:inlined_vector",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
        "@stablehlo//stablehlo/integrations/cpp/builder:attr_type_builder_util",
        "@tsl//tsl/platform:path",
        "@xla//xla:shape_util",
        "@xla//xla:xla_data_proto_cc",
        "@xla//xla/pjrt:pjrt_client",
        "@xla//xla/pjrt:pjrt_compiler",
        "@xla//xla/pjrt:pjrt_device_dimensions",
        "@xla//xla/pjrt:pjrt_executable",
        "@xla//xla/tsl/platform:env",
    ],
    # Registers "tpu" into PyTorch's AOTIModelRunnerRegistry at static-init time.
    alwayslink = True,
)

# Convenience umbrella target for Python-free C++ hosts deploying `.pt2`
# models via `torch_tpu::Init()` + `torch::inductor::AOTIModelPackageLoader`.
torch_tpu_cc_library(
    name = "aot_runtime",
    visibility = [
        "//:__subpackages__",
    ] + TT_FRIENDS,
    deps = [
        ":runner",  # buildcleaner: keep
        "//csrc/api:distributed",  # buildcleaner: keep
        "//csrc/api:runtime",  # buildcleaner: keep
        "//csrc/eager:tpu_aten_kernels",  # buildcleaner: keep
    ],
)

torch_tpu_cc_library(
    name = "aot_test_utils",
    testonly = True,
    srcs = ["aot_test_utils.cc"],
    hdrs = ["aot_test_utils.h"],
    deps = [
        ":compatibility",
        "//csrc/common:compilation",
        "//csrc/common:compilation_spec",
        "//csrc/common:error_utils",
        "//csrc/common:tpu_subslice_utils",
        "//csrc/internal/compile:compiled_mode",
        "//csrc/ops:op_builder_utils",
        "//shims/torch",
        "//shims/torch:torch_headers",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Parser",
        "@stablehlo//:register",
        "@tsl//tsl/platform:net",
        "@tsl//tsl/platform:path",
        "@xla//xla/client:executable_build_options",
        "@xla//xla/pjrt:pjrt_executable",
        "@xla//xla/tsl/platform:env",
        "@xla//xla/tsl/platform:subprocess",
    ],
)

torch_tpu_cc_test(
    name = "runner_tpu_test",
    srcs = ["runner_tpu_test.cc"],
    exec_properties = {
        "cpp_link.mem": "16g",
    },
    tags = ["requires-tpu-v5lite"],
    deps = [
        ":aot_test_utils",
        ":compatibility",
        ":manifest",
        ":output_reconstructor",
        ":runner",
        "//csrc/api:runtime",
        "//csrc/common:dimension_types",
        "//csrc/common:error_utils",
        "//csrc/common:macro_utils",
        "//csrc/common:oss_test_main",
        "//csrc/common:status_test_utils",
        "//csrc/eager:device_gen_impl",
        "//csrc/eager:tpu_aten_kernels",  # buildcleaner: keep
        "//shims/torch",
        "//shims/torch:aten_headers",
        "//shims/torch:torch_headers",
        "//shims/torch/c10",
        "//shims/torch/c10/core:base_headers",
        "//shims/torch/torch/headeronly:torch_headeronly",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
        "@tsl//tsl/platform:path",
    ],
)

torch_tpu_cc_test(
    name = "runner_spmd_tpu_test",
    timeout = "long",
    srcs = ["runner_spmd_tpu_test.cc"],
    exec_properties = {
        "cpp_link.mem": "16g",
    },
    tags = if_oss(
        ["exclusive"],
        [],
    ) + [
        REQUIRES_V5_MULTI_DEVICE,
        "noasan",  # Multi-rank TPU test exceeds Forge memory/timeout limits under sanitizers.
        "nomsan",  # Multi-rank TPU test exceeds Forge memory/timeout limits under sanitizers.
        "notsan",  # Multi-rank TPU test exceeds Forge memory/timeout limits under sanitizers.
    ],
    deps = [
        ":aot_test_utils",
        ":compatibility",
        ":runner",
        "//csrc/api:distributed",
        "//csrc/api:runtime",
        "//csrc/common:error_utils",
        "//csrc/common:macro_utils",
        "//csrc/common:oss_test_main",
        "//csrc/common:status_test_utils",
        "//csrc/common:tpu_hardware",
        "//csrc/distributed:process_group_tpu",
        "//csrc/eager:tpu_aten_kernels",  # buildcleaner: keep
        "//csrc/pjrt:pjrt_state",
        "//shims/torch",
        "//shims/torch:aten_headers",
        "//shims/torch:torch_headers",
        "//shims/torch/c10",
        "//shims/torch/c10/core:base_headers",
        "//shims/torch/c10/util:base_headers",
        "//shims/torch/torch/headeronly:torch_headeronly",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/time",
        "@tsl//tsl/platform:path",
        "@xla//xla/tsl/platform:env",
        "@xla//xla/tsl/platform:subprocess",
    ],
)

torch_tpu_package_end()
