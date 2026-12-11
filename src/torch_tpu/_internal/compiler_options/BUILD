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
# chizhang529
# zhanyong-wan

load(
    "//build_files:build_defs.bzl",
    "torch_tpu_package_end",
    "torch_tpu_py_library",
)
load("//shims/pybind11:pybind.bzl", "pybind_extension")

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = [
        "//:__subpackages__",
    ],
)

torch_tpu_py_library(
    name = "compiler_options",
    srcs = [
        "__init__.py",
    ],
    deps = [
        ":compiler_options_impl",
        "//src/torch_tpu/_internal/utils:annotations",
    ],
)

pybind_extension(
    name = "compiler_options_impl",
    srcs = ["//csrc/internal/compiler_options:compiler_options_impl.cc"],
    common_lib_packages = [
        "torch_tpu/csrc/common",
    ],
    py_deps = [
        "//shims/torch:pytorch",
    ],
    wrap_py_init = True,
    deps = [
        "//csrc/common:compilation",
        "//csrc/common:compilation_cache_utils",
        "//csrc/common:compilation_spec",
        "//csrc/common:error_utils",
        "//csrc/common:pybind_error_utils",
        "//csrc/pjrt:pjrt_state",
        "//shims/torch",
        "//shims/torch:aten",
        "//shims/torch:torch_headers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
    ],
)

torch_tpu_package_end()
