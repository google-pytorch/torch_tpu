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
    default_visibility = [
        "//perflab/frameworks:__subpackages__",
        "//perflab/runner:__subpackages__",
        "//perflab/tests:__subpackages__",
    ],
)

torch_tpu_py_library(
    name = "symbolic",
    srcs = ["__init__.py"],
)

torch_tpu_py_library(
    name = "patches",
    srcs = ["patches.py"],
    deps = [
        "//shims/torch:pytorch",
    ],
)

torch_tpu_py_library(
    name = "fake_mode",
    srcs = ["fake_mode.py"],
    deps = [
        ":patches",
        "//shims/torch:pytorch",
    ],
)

torch_tpu_py_library(
    name = "flops",
    srcs = ["flops.py"],
    deps = [
        ":fake_mode",
        "//perflab/core:common",
        "//perflab/core:context",
        "//perflab/core:registry",
        "//perflab/core:target",
        "//perflab/core:workload",
        "//perflab/frameworks/torch/steps",
        "//shims/absl_py/logging",
        "//shims/torch:pytorch",
    ],
)

torch_tpu_py_library(
    name = "memory_tracker",
    srcs = ["memory_tracker.py"],
    deps = [
        "//shims/absl_py/logging",
        "//shims/torch:pytorch",
    ],
)

torch_tpu_package_end()
