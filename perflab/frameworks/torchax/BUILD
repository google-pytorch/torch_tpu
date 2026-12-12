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
# cbasile-g
# gjh8
# ghpvnist
# lukeboyer

load(
    "//build_files:build_defs.bzl",
    "torch_tpu_package_end",
    "torch_tpu_py_library",
)

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = [
        "//perflab/tests:__subpackages__",
        "//perflab/torchax:__pkg__",
    ],
)

torch_tpu_py_library(
    name = "init",
    srcs = ["__init__.py"],
)

torch_tpu_py_library(
    name = "torchax_device_ops",
    srcs = ["torchax_device_ops.py"],
    deps = [
        "//perflab:device_utils",
        "//perflab/core:device_ops",
        "//perflab/core:target",
        "//perflab/frameworks:probes",
        "@pypi//jax",
    ],
)

torch_tpu_py_library(
    name = "optimizer",
    srcs = ["optimizer.py"],
    deps = [
        "//perflab/core:descriptors",
        "@pypi//optax",
    ],
)

torch_tpu_py_library(
    name = "torchax_step",
    srcs = ["torchax_step.py"],
    deps = [
        ":optimizer",
        "//perflab/core:compile",
        "//perflab/core:context",
        "//perflab/core:descriptors",
        "//perflab/core:registry",
        "//shims/torch:pytorch",
        "@pypi//jax",
        "@pypi//optax",
        "@pypi//torchax",
    ],
)

torch_tpu_py_library(
    name = "framework",
    srcs = ["framework.py"],
    deps = [
        ":torchax_device_ops",
        ":torchax_step",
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
        "//tests:module_registry",  # buildcleaner: keep
        "@pypi//jax",
        "@pypi//torchax",
    ],
)

torch_tpu_package_end()
