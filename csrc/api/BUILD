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
    ["tensor_buffer.h"],
    visibility = ["//:__subpackages__"],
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

torch_tpu_cc_library(
    name = "runtime",
    srcs = ["runtime.cc"],
    hdrs = ["runtime.h"],
    deps = [
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/synchronization",
        "//shims/torch/c10/core:base_headers",
        "//shims/torch:aten_headers",
        "//csrc/common:compilation_cache",
        "//csrc/common:device_type",
        "//csrc/common:error_utils",
        "//csrc/eager:materialize",
        "//csrc/eager:tensor_to_buffer",
        # The TPU kernels of PyTorch's operators, which nothing here calls.
        "//csrc/eager:tpu_aten_kernels",  # build_cleaner: keep
        "//csrc/eager:tpu_hooks",
        "//csrc/pjrt:pjrt_state",
    ],
)

torch_tpu_cc_test(
    name = "runtime_test",
    srcs = ["runtime_test.cc"],
    exec_properties = {
        "cpp_link.mem": "16g",  # Needed for asan.
    },
    tags = ["requires-tpu-v5lite"],
    deps = [
        ":runtime",
        "//csrc/common:oss_test_main",
        "//shims/torch:aten_headers",
        "//shims/torch/c10/core:base_headers",
        "@com_google_absl//absl/status",
    ],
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

# This must be the last line in the BUILD file.
torch_tpu_package_end()
