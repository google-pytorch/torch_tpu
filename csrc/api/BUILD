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

# The wheel packaging rules ship this header under torch_tpu/include/ for
# tpu_sync's torch extension.
exports_files(
    [
        "tensor_buffer.h",
    ],
    visibility = ["//:__subpackages__"],
)

torch_tpu_cc_library(
    name = "runtime_internal",
    hdrs = ["runtime_internal.h"],
    visibility = ["//csrc/api:__pkg__"],
    deps = ["@com_google_absl//absl/functional:function_ref"],
)

torch_tpu_cc_library(
    name = "runtime",
    srcs = ["runtime.cc"],
    hdrs = ["runtime.h"],
    visibility = [
        "//:__subpackages__",
    ] + TT_FRIENDS,
    deps = [
        ":runtime_internal",
        "//csrc/common:compilation_cache",
        "//csrc/common:device_type",
        "//csrc/common:error_utils",
        "//csrc/common:libtpu_version",
        "//csrc/common:version",
        "//csrc/eager:materialize",
        "//csrc/eager:tensor_to_buffer",
        "//csrc/eager:tpu_aten_kernels",  # buildcleaner: keep
        "//csrc/eager:tpu_hooks",
        "//csrc/pjrt:pjrt_state",
        "//shims/torch",
        "//shims/torch:aten_headers",
        "//shims/torch/c10",
        "//shims/torch/c10/core:base_headers",
        "//shims/torch/c10/util:base_headers",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/synchronization",
    ],
)

torch_tpu_cc_test(
    name = "runtime_test",
    srcs = ["runtime_test.cc"],
    exec_properties = {
        "cpp_link.mem": "16g",
    },
    tags = ["requires-tpu-v5lite"],
    deps = [
        ":runtime",
        "//csrc/common:error_utils",
        "//csrc/common:libtpu_version",
        "//csrc/common:oss_test_main",
        "//shims/torch",
        "//shims/torch:aten_headers",
        "//shims/torch/c10",
        "//shims/torch/c10/core:base_headers",
        "//shims/torch/torch/headeronly:torch_headeronly",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings",
    ],
)

torch_tpu_cc_test(
    name = "runtime_external_hooks_test",
    srcs = ["runtime_external_hooks_test.cc"],
    exec_properties = {
        "cpp_link.mem": "16g",
    },
    # Global PJRT plugin dynamic registration still requires libtpu on OSS CPU
    # runners even though this test does not allocate TPU devices or tensors.
    requires_libtpu = True,
    deps = [
        ":runtime",
        "//csrc/common:compilation_cache",
        "//csrc/common:error_utils",
        "//csrc/common:libtpu_version",
        "//csrc/common:oss_test_main",
        "//csrc/eager:tpu_hooks",
        "//csrc/pjrt:pjrt_state",
        "//shims/torch/c10",
        "//shims/torch/c10/core:base_headers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
    ],
)

torch_tpu_cc_library(
    name = "tensor_buffer",
    srcs = ["tensor_buffer.cc"],
    hdrs = ["tensor_buffer.h"],
    visibility = [
        "//:__subpackages__",
    ] + TT_FRIENDS,
    deps = [
        "//csrc/common:error_utils",
        "//csrc/eager:device_buffer",
        "//csrc/eager:materialize",
        "//csrc/eager:structured_log_buffer",
        "//csrc/eager:tensor_to_buffer",
        "//csrc/pjrt:pjrt_state",
        "//shims/torch:aten_headers",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@xla//xla/pjrt:pjrt_client",
    ],
    # Nothing inside torch_tpu calls this API; without alwayslink the linker
    # drops tensor_buffer.o from the wheel's common library and the
    # exported symbols external plugins bind to disappear.
    alwayslink = True,
)

torch_tpu_cc_test(
    name = "tensor_buffer_test",
    srcs = ["tensor_buffer_test.cc"],
    exec_properties = {
        "cpp_link.mem": "16g",  # Needed for asan.
    },
    tags = ["requires-tpu-v5lite"],
    deps = [
        ":tensor_buffer",
        "//csrc/common:cache_key",
        "//csrc/common:compilation_cache",
        "//csrc/common:dimension_types",
        "//csrc/common:error_utils",
        "//csrc/common:oss_test_main",
        "//csrc/common:shape",
        "//csrc/common:status_test_utils",
        "//csrc/eager:current_stream",
        "//csrc/eager:device_buffer",
        "//csrc/eager:graph_capture_state",
        "//csrc/eager:graph_capture_storage",
        "//csrc/eager:materialize",
        "//csrc/eager:tensor_to_buffer",
        "//csrc/eager:tpu_hooks",
        "//csrc/ops:op_builder_utils",
        "//csrc/ops:op_names",
        "//csrc/ops:python_context",
        "//csrc/pjrt:pjrt_state",
        "//shims/torch:aten_headers",
        "//shims/torch/c10",
        "//shims/torch/c10/core:base_headers",
        "//shims/torch/c10/util:base_headers",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@stablehlo//stablehlo/integrations/cpp/builder:attr_type_builder_util",
        "@stablehlo//stablehlo/integrations/cpp/builder:mlir_builder",
        "@xla//xla/pjrt:pjrt_client",
    ],
)

torch_tpu_cc_library(
    name = "distributed",
    srcs = ["distributed.cc"],
    hdrs = ["distributed.h"],
    visibility = [
        "//:__subpackages__",
    ] + TT_FRIENDS,
    deps = [
        ":runtime",  # buildcleaner: keep
        ":runtime_internal",
        "//csrc/common:device_type",
        "//csrc/common:env_vars",
        "//csrc/common:error_utils",
        "//csrc/distributed:process_group_tpu",
        "//shims/torch",
        "//shims/torch:aten_headers",
        "//shims/torch:torch_headers",
        "//shims/torch/c10/core:base_headers",
        "//shims/torch/c10/util:base_headers",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
    ],
)

torch_tpu_cc_test(
    name = "distributed_test",
    srcs = ["distributed_test.cc"],
    # Linking `:distributed` pulls in `process_group_tpu`'s global PJRT plugin
    # dynamic registration, which requires `TPU_LIBRARY_PATH` on OSS CPU runners.
    requires_libtpu = True,
    deps = [
        ":distributed",
        ":runtime",
        ":runtime_internal",
        "//csrc/common:env_vars",
        "//csrc/common:error_utils",
        "//csrc/common:oss_test_main",
        "//csrc/common:thread_pool",
        "//shims/torch:aten_headers",
        "//shims/torch:torch_headers",
        "//shims/torch/c10/util:base_headers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
    ],
)

torch_tpu_cc_test(
    name = "distributed_tpu_test",
    srcs = ["distributed_tpu_test.cc"],
    exec_properties = {
        "cpp_link.mem": "16g",
    },
    tags = ["requires-tpu-v5lite"],
    deps = [
        ":distributed",
        ":runtime",
        "//csrc/common:env_vars",
        "//csrc/common:error_utils",
        "//csrc/common:oss_test_main",
        "//csrc/common:status_test_utils",
        "//csrc/common:thread_pool",
        "//csrc/eager:tpu_aten_kernels",  # buildcleaner: keep
        "//shims/torch",
        "//shims/torch:aten_headers",
        "//shims/torch:torch_headers",
        "//shims/torch/c10/core:base_headers",
        "//shims/torch/c10/util:base_headers",
        "//shims/torch/torch/headeronly:torch_headeronly",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@tsl//tsl/platform:net",
        "@tsl//tsl/platform:path",
    ],
)

torch_tpu_cc_test(
    name = "distributed_spmd_tpu_test",
    timeout = "long",
    srcs = ["distributed_spmd_tpu_test.cc"],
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
        ":distributed",
        ":runtime",
        "//csrc/common:error_utils",
        "//csrc/common:oss_test_main",
        "//csrc/common:status_test_utils",
        "//csrc/common:tpu_hardware",
        "//csrc/eager:tpu_aten_kernels",  # buildcleaner: keep
        "//shims/torch",
        "//shims/torch:aten_headers",
        "//shims/torch:torch_headers",
        "//shims/torch/c10/core:base_headers",
        "//shims/torch/c10/util:base_headers",
        "//shims/torch/torch/headeronly:torch_headeronly",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@tsl//tsl/platform:net",
        "@xla//xla/tsl/platform:subprocess",
    ],
)

# This must be the last line in the BUILD file.
torch_tpu_package_end()
