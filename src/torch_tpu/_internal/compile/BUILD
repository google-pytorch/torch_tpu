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

load(
    "//build_files:build_defs.bzl",
    "torch_tpu_package_end",
    "torch_tpu_py_library",
    "torch_tpu_py_test",
)
load("//shims/pybind11:pybind.bzl", "pybind_extension")

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = ["//:__subpackages__"],
)

torch_tpu_py_library(
    name = "compiler",
    srcs = ["compiler.py"],
    deps = [
        ":debug",
        ":torch_tpu_compiled_executable",
        ":tpu_torch_compile",
        "//shims/torch:pytorch",
        "//src/torch_tpu/_internal:env",
        "//src/torch_tpu/_internal/benchmarks:xprof_adapter",
        "//src/torch_tpu/_internal/compile/fx_passes:detect_causal_mask",
        "//src/torch_tpu/_internal/compile/fx_passes:fold_gqa",
        "//src/torch_tpu/_internal/compile/fx_passes:mark_activation_checkpoints",
        "//src/torch_tpu/_internal/compile/fx_passes:mark_embedded_constants",
        "//src/torch_tpu/_internal/export",
        "//src/torch_tpu/_internal/utils",
    ],
)

torch_tpu_py_library(
    name = "split_compiler",
    srcs = ["split_compiler.py"],
    deps = [
        ":compiler",
        ":torch_tpu_compiled_executable",
        ":tpu_torch_compile",
        "//shims/absl_py/logging",
        "//shims/torch:pytorch",
        "//src/torch_tpu/_internal:env",
        "//src/torch_tpu/_internal:errors",
        "//src/torch_tpu/_internal/compile/fx_passes:clone_mutated_returned_placeholders",
        "//src/torch_tpu/_internal/compile/fx_passes:force_collectives_output",
        "//src/torch_tpu/_internal/compile/fx_passes:mark_embedded_constants",
        "//src/torch_tpu/_internal/compile/fx_passes:propagate_symints",
        "//src/torch_tpu/_internal/compile/fx_passes:reorder_symints",
        "//src/torch_tpu/_internal/compile/fx_passes:sink_get_attr_constants",
        "//src/torch_tpu/_internal/distributed:collective_ops",
        "//src/torch_tpu/_internal/distributed:handshake",
        "//src/torch_tpu/_internal/distributed:process_group_utils",
        "//src/torch_tpu/_internal/distributed:spmd_util",
        "//src/torch_tpu/_internal/utils:fx_utils",
    ],
)

torch_tpu_py_library(
    name = "torch_tpu_compiled_executable",
    srcs = ["torch_tpu_compiled_executable.py"],
    deps = [
        ":tpu_torch_compile",
        "//shims/absl_py/logging",
        "//shims/torch:pytorch",
        "//src/torch_tpu/_internal:errors",
    ],
)

torch_tpu_py_library(
    name = "compile",
    srcs = [
        "__init__.py",
    ],
    visibility = [
        "//:__subpackages__",
        "//learning/agents/tern/torch_agent:__subpackages__",
    ],
    deps = [
        ":debug",
        ":flex_attention_redirect",
        ":grouped_mm_meta",
        ":meta_registration_overrides",
        ":nested_compile_region",
        ":scan",
        ":tpu_backend",
        ":while_loop",
        "//shims/torch:pytorch",
    ],
)

torch_tpu_py_library(
    name = "flex_attention_redirect",
    srcs = ["flex_attention_redirect.py"],
    deps = ["//shims/torch:pytorch"],
)

torch_tpu_py_library(
    name = "flex_attention",
    srcs = ["flex_attention.py"],
    deps = [
        ":tpu_torch_compile",
        "//shims/torch:pytorch",
        "//src/torch_tpu/_internal/device:_device_ops_backend",
        "//src/torch_tpu/_internal/execution_mode",
    ],
)

torch_tpu_py_library(
    name = "grouped_mm_meta",
    srcs = ["grouped_mm_meta.py"],
    deps = [
        ":meta_registration_overrides",
        "//shims/torch:pytorch",
    ],
)

torch_tpu_py_library(
    name = "nested_compile_region",
    srcs = ["nested_compile_region.py"],
    deps = [
        ":tpu_torch_compile",
        "//shims/torch:pytorch",
        "//src/torch_tpu/_internal:errors",
        "//src/torch_tpu/_internal/compile/fx_passes:mark_embedded_constants",
        "//src/torch_tpu/_internal/export",
        "//src/torch_tpu/_internal/pallas:tpu_torch_pallas",
    ],
)

torch_tpu_py_library(
    name = "meta_registration_overrides",
    srcs = ["meta_registration_overrides.py"],
    deps = [
        "//shims/torch:pytorch",
        "//src/torch_tpu/_internal:warnings",
        "//src/torch_tpu/_internal/utils:tt_warnings",
    ],
)

torch_tpu_py_test(
    name = "meta_registration_overrides_test",
    srcs = ["meta_registration_overrides_test.py"],
    deps = [
        ":meta_registration_overrides",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal:warnings",
        "//tests:seed_test_utils",
    ],
)

torch_tpu_py_library(
    name = "tpu_backend",
    srcs = [
        "_backend.py",
    ],
    tags = [
        # Avoid a circular dependency. Imports torch_tpu for package version.
        "ignore_for_dep=third_party.py.torch_tpu",
    ],
    deps = [
        ":compiler",
        ":debug",
        ":split_compiler",
        ":stream_boundary",
        "//shims/absl_py/logging",
        "//shims/torch:pytorch",
        "//src/torch_tpu/_internal/benchmarks:xprof_adapter",
        "//src/torch_tpu/_internal/compile/dynamic:dynamic_compiler",
        "//src/torch_tpu/_internal/compiler_options:compiler_options_impl",
        "//src/torch_tpu/_internal/device:_device_module",
        "//src/torch_tpu/_internal/distributed:device_mesh",
        "//src/torch_tpu/_internal/distributed:process_group_utils",
        "//src/torch_tpu/_internal/execution_mode",
        "//src/torch_tpu/_internal/precision:precision_impl",
        "//src/torch_tpu/_internal/sync",
        "//src/torch_tpu/_internal/utils",
    ],
)

torch_tpu_py_library(
    name = "scan",
    srcs = ["scan.py"],
    deps = [
        ":compiler",
        ":tpu_backend",
        ":tpu_torch_compile",
        "//shims/torch:pytorch",
        "//src/torch_tpu/_internal:errors",
        "//src/torch_tpu/_internal/execution_mode",
        "//src/torch_tpu/_internal/export",
    ],
)

torch_tpu_py_library(
    name = "while_loop",
    srcs = ["while_loop.py"],
    deps = [
        ":tpu_torch_compile",
        "//shims/torch:pytorch",
        "//src/torch_tpu/_internal:errors",
        "//src/torch_tpu/_internal/compile/fx_passes:mark_embedded_constants",
        "//src/torch_tpu/_internal/device:_device_ops_backend",
        "//src/torch_tpu/_internal/execution_mode",
        "//src/torch_tpu/_internal/export",
        "//src/torch_tpu/_internal/sync:sync_lib",
        "//src/torch_tpu/_internal/utils:fx_utils",
    ],
)

pybind_extension(
    name = "tpu_torch_compile",
    srcs = ["//csrc/internal/compile:tpu_torch_compile.cc"],
    common_lib_packages = [
        "torch_tpu/csrc/common",
    ],
    py_deps = [
        "//shims/torch:pytorch",
    ],
    wrap_py_init = True,
    deps = [
        "//csrc/common:cache_key",
        "//csrc/common:compilation",
        "//csrc/common:compilation_cache",
        "//csrc/common:compilation_spec",
        "//csrc/common:compile_options_key",
        "//csrc/common:context_manager",
        "//csrc/common:context_states",
        "//csrc/common:device_type",
        "//csrc/common:dimension_types",
        "//csrc/common:dtype",
        "//csrc/common:env_vars",
        "//csrc/common:error_utils",
        "//csrc/common:layout_utils",
        "//csrc/common:pybind_error_utils",
        "//csrc/common:shape",
        "//csrc/common:to_string",
        "//csrc/common:tpu_subslice_utils",
        "//csrc/common:utils",
        "//csrc/distributed:handshake",
        "//csrc/eager:device_buffer",
        "//csrc/eager:device_gen_impl",
        "//csrc/eager:eager_mode",
        "//csrc/eager:graph_capture_state",
        "//csrc/eager:graph_capture_storage",
        "//csrc/eager:tensor_to_buffer",
        "//csrc/eager:traversal",
        "//csrc/internal/compile:compiled_mode",
        "//csrc/internal/compile:dispatch_scan",
        "//csrc/internal/compile:dispatch_while_loop",
        "//csrc/internal/dynamism:dynamism_ops",
        "//csrc/ops:op_builder_utils",
        "//csrc/ops:op_names",
        "//csrc/ops:python_context",
        "//csrc/ops:scan_builder",
        "//csrc/ops/view_decomposition:contiguous_to_view",
        "//csrc/ops/view_decomposition:decomposition",
        "//csrc/ops/view_decomposition:strided_layout",
        "//csrc/pjrt:pjrt_state",
        "//shims/torch",
        "//shims/torch:aten",
        "//shims/torch:aten_headers",
        "//shims/torch:torch_headers",
        "//shims/torch/c10/core:base_headers",
        "//shims/torch/c10/util:base_headers",
        "//shims/torch/torch/headeronly:torch_headeronly",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/container:inlined_vector",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Parser",
        "@llvm-project//mlir:Support",
        "@stablehlo//stablehlo/integrations/cpp/builder:attr_type_builder_util",
        "@stablehlo//stablehlo/integrations/cpp/builder:mlir_builder",
        "@tsl//tsl/platform:fingerprint",
        "@xla//xla:shape_util",
        "@xla//xla/client:executable_build_options",
        "@xla//xla/hlo/translate/mhlo_to_hlo:type_to_shape",
        "@xla//xla/mlir/utils:error_util",
        "@xla//xla/pjrt:maybe_owning_mlir_module",
        "@xla//xla/pjrt:pjrt_client",
        "@xla//xla/pjrt:pjrt_device_dimensions",
        "@xla//xla/pjrt:pjrt_executable",
        "@xla//xla/pjrt:pjrt_layout",
        "@xla//xla/service:computation_placer",
        "@xla//xla/service:device_assignment",
    ],
)

torch_tpu_py_library(
    name = "trace_context",
    srcs = ["trace_context.py"],
    deps = [
        ":tpu_torch_compile",
        "//shims/torch:pytorch",
        "//src/torch_tpu/_internal:errors",
        "//src/torch_tpu/_internal/execution_mode",
        "//src/torch_tpu/_internal/utils:annotations",
    ],
)

torch_tpu_py_library(
    name = "debug",
    srcs = ["debug.py"],
)

torch_tpu_py_library(
    name = "stream_boundary",
    srcs = ["stream_boundary.py"],
    deps = [
        ":split_compiler",
        "//shims/absl_py/logging",
        "//shims/torch:pytorch",
        "//src/torch_tpu/_internal/stream:streams",
        "//src/torch_tpu/_internal/utils",
        "//src/torch_tpu/_internal/utils:fx_utils",
    ],
)

torch_tpu_package_end()
