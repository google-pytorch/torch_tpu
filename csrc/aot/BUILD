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
    "torch_tpu_package_end",
)

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = ["//:__subpackages__"],
)

torch_tpu_cc_library(
    name = "manifest",
    srcs = ["manifest.cc"],
    hdrs = ["manifest.h"],
    deps = [
        "//csrc/common:compilation_cache_utils",
        "//csrc/common:error_utils",
        "//csrc/common:macro_utils",
        "//csrc/common:to_string",
        "//csrc/common:utils",
        "//shims/torch/c10/core:base_headers",
        "//shims/torch/torch/headeronly:torch_headeronly",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@llvm-project//llvm:Support",
    ],
)

torch_tpu_cc_library(
    name = "runner",
    srcs = ["runner.cc"],
    deps = [
        ":manifest",
        "//csrc/common:compilation",
        "//csrc/common:device_type",
        "//csrc/common:error_utils",
        "//csrc/common:macro_utils",
        "//csrc/common:to_string",
        "//csrc/common:tpu_subslice_utils",
        "//csrc/common:utils",
        "//csrc/internal/compile:compiled_mode",
        "//csrc/pjrt:pjrt_state",
        "//shims/torch:aten_headers",
        "//shims/torch:torch_headers",
        "//shims/torch/c10/core:base_headers",
        "//shims/torch/torch/headeronly:torch_headeronly",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@tsl//tsl/platform:path",
        "@xla//xla/pjrt:pjrt_client",
        "@xla//xla/pjrt:pjrt_executable",
        "@xla//xla/tsl/platform:env",
    ],
    # Nothing calls into the runner: it registers itself with PyTorch in a
    # static initializer, which the linker drops without alwayslink.
    alwayslink = True,
)

# This must be the last line in the BUILD file.
torch_tpu_package_end()
