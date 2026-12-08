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

# Domain experts for this package:
# gjh8
# lukeboyer
# cbasile-g

load(
    "//build_files:build_defs.bzl",
    "torch_tpu_package_end",
    "torch_tpu_py_library",
)
load("//shims/py_rules:py_library.bzl", "py_library")

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = [
        "//perflab:__pkg__",
        "//perflab/frameworks/torch:__subpackages__",
        "//perflab/runner:__subpackages__",
        "//perflab/tests:__subpackages__",
    ],
)

torch_tpu_py_library(
    name = "init",
    srcs = ["__init__.py"],
)

py_library(
    # PY_LIBRARY_OK=Keep loss C++-free for coverage tests.
    name = "loss",
    srcs = ["loss.py"],
    type_checking = True,
    deps = [
        "//shims/absl_py/logging",
        "//shims/torch:pytorch",
    ],
)

torch_tpu_py_library(
    name = "torch_compile",
    srcs = ["torch_compile.py"],
    deps = [
        "//perflab:device_utils",
        "//perflab/core:compile",
        "//perflab/core:target",
        "//shims/torch:pytorch",
        "//src/torch_tpu/_internal/compile",
        "//src/torch_tpu/_internal/distributed:spmd_util",
    ],
)

torch_tpu_py_library(
    name = "torch_device_ops",
    srcs = ["torch_device_ops.py"],
    visibility = [
        "//perflab:__pkg__",
        "//perflab/distributed_models:__pkg__",
        "//perflab/frameworks/torch:__subpackages__",
        "//perflab/gen_utils:__pkg__",
        "//perflab/layer_utils:__pkg__",
        "//perflab/models:__pkg__",
        "//perflab/runner:__subpackages__",
        "//perflab/tests:__subpackages__",
    ],
    deps = [
        "//perflab:device_utils",
        "//perflab/core:common",
        "//perflab/core:device_ops",
        "//perflab/core:target",
        "//perflab/frameworks:probes",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
    ],
)

torch_tpu_py_library(
    name = "torch_framework",
    srcs = ["torch_framework.py"],
    deps = [
        ":torch_compile",
        ":torch_device_ops",
        "//perflab/core:common",
        "//perflab/core:compile",
        "//perflab/core:config",
        "//perflab/core:context",
        "//perflab/core:descriptors",
        "//perflab/core:device_ops",
        "//perflab/core:metrics",
        "//perflab/core:mode",
        "//perflab/core:registry",
        "//perflab/core:step_lib",
        "//perflab/core:target",
        "//perflab/core:workload",
        "//perflab/frameworks/torch/steps",
        "//perflab/symbolic:fake_mode",
        "//perflab/symbolic:flops",  # buildcleaner: keep
        "//perflab/symbolic:memory_tracker",
        "//shims/torch:pytorch",
        "//src/torch_tpu/_internal:testing",  # buildcleaner: keep
        "//src/torch_tpu/_internal/execution_mode",  # buildcleaner: keep
    ],
)

torch_tpu_package_end()
