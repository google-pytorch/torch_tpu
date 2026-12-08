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
    "if_oss",
    "torch_tpu_package_end",
    "torch_tpu_py_library",
)
load("//shims/py_rules:py_library.bzl", "py_library")

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = [
        "//perflab:__subpackages__",
    ] + if_oss(
        [],
        [
            "//src/torch_tpu/google/_internal/benchmarks:__pkg__",
            "//src/torch_tpu/google/examples/benchmarks:__subpackages__",
            "//src/torch_tpu/google/examples/huggingface_models:__pkg__",
            "//src/torch_tpu/google/prototypes/optimized_models/nemotron3/gpu_correctness:__pkg__",
        ],
    ),
)

torch_tpu_py_library(
    name = "init",
    srcs = ["__init__.py"],
)

torch_tpu_py_library(
    name = "common",
    srcs = ["common.py"],
    deps = [
        ":mode",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
    ],
)

py_library(
    # PY_LIBRARY_OK=Decouple from torch_tpu to avoid C++ dependency in coverage tests.
    name = "compile",
    srcs = ["compile.py"],
    type_checking = True,
)

torch_tpu_py_library(
    name = "config",
    srcs = ["config.py"],
    deps = [
        ":context",
        ":mode",
        ":target",
    ],
)

torch_tpu_py_library(
    name = "context",
    srcs = ["context.py"],
    deps = [
        ":target",
        ":workload",
    ],
)

py_library(
    # PY_LIBRARY_OK=Decouple from torch_tpu to avoid C++ dependency in coverage tests.
    name = "descriptors",
    srcs = ["descriptors.py"],
    type_checking = True,
)

torch_tpu_py_library(
    name = "device_ops",
    srcs = ["device_ops.py"],
)

torch_tpu_py_library(
    name = "discovery",
    srcs = ["discovery.py"],
)

torch_tpu_py_library(
    name = "framework",
    srcs = ["framework.py"],
    deps = [
        ":config",
        ":context",
        ":descriptors",
        ":device_ops",
        ":metrics",
        ":mode",
        ":registry",
        ":step_lib",
        ":target",
    ],
)

torch_tpu_py_library(
    name = "metrics",
    srcs = ["metrics.py"],
    deps = [":workload"],
)

torch_tpu_py_library(
    name = "mode",
    srcs = ["mode.py"],
    deps = [":target"],
)

torch_tpu_py_library(
    name = "registry",
    srcs = ["registry.py"],
    deps = [
        ":compile",
        ":context",
        ":descriptors",
        ":target",
        ":workload",
    ],
)

torch_tpu_py_library(
    name = "result",
    srcs = ["result.py"],
    deps = [":metrics"],
)

py_library(
    # PY_LIBRARY_OK=Decouple from torch_tpu to avoid C++ dependency in coverage tests.
    name = "step_lib",
    srcs = ["step_lib.py"],
    type_checking = True,
)

py_library(
    # PY_LIBRARY_OK=Decouple from torch_tpu to avoid C++ dependency in coverage tests.
    name = "target",
    srcs = ["target.py"],
    type_checking = True,
)

py_library(
    # PY_LIBRARY_OK=Decouple from torch_tpu to avoid C++ dependency in coverage tests.
    name = "workload",
    srcs = ["workload.py"],
    type_checking = True,
    deps = [":descriptors"],
)

torch_tpu_package_end()
