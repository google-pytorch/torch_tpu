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
    "torch_tpu_package_end",
    "torch_tpu_py_library",
)

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = ["//:__subpackages__"],
)

torch_tpu_py_library(
    name = "init",
    srcs = ["__init__.py"],
)

torch_tpu_py_library(
    name = "package",
    srcs = ["package.py"],
    deps = [
        "//shims/torch:pytorch",
        "//src/torch_tpu/_internal:errors",
        "//src/torch_tpu/_internal/compile:tpu_torch_compile",
        "//src/torch_tpu/_internal/distributed:collective_ops",
        "//src/torch_tpu/_internal/distributed:process_group_utils",
        "//src/torch_tpu/_internal/distributed:spmd_util",
        "//src/torch_tpu/_internal/distributed:tpu_distributed",
        "//src/torch_tpu/_internal/export",
        "//src/torch_tpu/_internal/utils:annotations",
        "//src/torch_tpu/_internal/utils:fx_utils",
        "@pypi//sympy",
    ],
)

torch_tpu_package_end()
