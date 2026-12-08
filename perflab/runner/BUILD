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

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = [
        "//perflab:__pkg__",
        "//perflab/tests:__subpackages__",
        "//perflab/torchax:__pkg__",
    ],
)

torch_tpu_py_library(
    name = "init",
    srcs = ["__init__.py"],
)

torch_tpu_py_library(
    name = "flags",
    srcs = ["flags.py"],
    deps = [
        "//perflab/core:config",
        "//perflab/core:context",
        "//perflab/core:mode",
        "//perflab/core:target",
        "//shims/absl_py/flags",
    ],
)

torch_tpu_py_library(
    name = "export",
    srcs = ["export.py"],
    visibility = [
        "//perflab:__pkg__",
        "//perflab/tests:__subpackages__",
        "//perflab/torchax:__pkg__",
    ] + if_oss(
        [],
        [
            "//src/torch_tpu/google/_internal/benchmarks:__pkg__",
            "//src/torch_tpu/google/examples/benchmarks/mlcompass_validation:__pkg__",
        ],
    ),
    deps = [
        "//perflab/core:metrics",
        "//perflab/core:mode",
        "//perflab/core:registry",
        "//perflab/core:result",
        "//perflab/core:target",
        "//shims/absl_py/logging",
        "//src/torch_tpu/_internal/benchmarks:export_adapter",
    ],
)

torch_tpu_py_library(
    name = "loader",
    srcs = ["loader.py"],
    visibility = [
        "//perflab:__pkg__",
        "//perflab/tests:__subpackages__",
        "//perflab/torchax:__pkg__",
    ] + if_oss(
        [],
        [
            "//src/torch_tpu/google/examples/benchmarks/e2e:__pkg__",
            "//src/torch_tpu/google/examples/benchmarks/mlcompass_validation:__pkg__",
        ],
    ),
    deps = [
        "//perflab/core:discovery",
        "//perflab/core:registry",
    ],
)

torch_tpu_py_library(
    name = "run_case",
    srcs = ["run_case.py"],
    deps = [
        ":export",
        "//perflab/core:config",
        "//perflab/core:context",
        "//perflab/core:device_ops",
        "//perflab/core:framework",
        "//perflab/core:metrics",
        "//perflab/core:mode",
        "//perflab/core:registry",
        "//perflab/core:result",
        "//perflab/core:target",
        "//perflab/core:workload",
        "//perflab/measure",
    ],
)

torch_tpu_py_library(
    name = "sharding",
    srcs = ["sharding.py"],
)

torch_tpu_py_library(
    name = "planner",
    srcs = ["planner.py"],
    deps = [
        ":run_case",
        ":sharding",
        "//perflab:batch_sweep_benchmarks",
        "//perflab/core:config",
        "//perflab/core:context",
        "//perflab/core:descriptors",
        "//perflab/core:mode",
        "//perflab/core:registry",
        "//perflab/core:target",
        "//shims/absl_py/logging",
    ],
)

torch_tpu_py_library(
    name = "sweep",
    srcs = ["sweep.py"],
    deps = [
        "//perflab/core:config",
        "//perflab/core:metrics",
        "//perflab/core:mode",
        "//perflab/core:result",
    ],
)

torch_tpu_py_library(
    name = "reporter",
    srcs = ["reporter.py"],
    deps = [
        ":export",
        ":planner",
        "//perflab/core:discovery",
        "//perflab/core:mode",
        "//perflab/core:result",
        "//perflab/core:target",
        "//shims/absl_py/logging",
    ],
)

torch_tpu_py_library(
    name = "executors_init",
    srcs = ["executors/__init__.py"],
)

torch_tpu_py_library(
    name = "executor_protocol",
    srcs = ["executors/protocol.py"],
    deps = [
        ":run_case",
        "//perflab/core:result",
    ],
)

torch_tpu_py_library(
    name = "executor_inproc",
    srcs = ["executors/inproc.py"],
    deps = [
        ":run_case",
        "//perflab/core:config",
        "//perflab/core:device_ops",
        "//perflab/core:framework",
        "//perflab/core:metrics",
        "//perflab/core:registry",
        "//perflab/core:result",
        "//perflab/measure",
        "//shims/absl_py/logging",
    ],
)

torch_tpu_py_library(
    name = "executor_forkserver",
    srcs = ["executors/forkserver.py"],
    deps = [
        ":export",
        ":loader",
        ":run_case",
        "//perflab/core:config",
        "//perflab/core:device_ops",
        "//perflab/core:result",
        "//shims/absl_py/flags",
        "//shims/absl_py/logging",
        "//src/torch_tpu/_internal/distributed:multiprocessing",
    ],
)

torch_tpu_py_library(
    name = "executor_distributed",
    testonly = True,
    srcs = ["executors/distributed.py"],
    deps = [
        ":export",
        ":loader",
        ":run_case",
        "//perflab/core:config",
        "//perflab/core:metrics",
        "//perflab/core:result",
        "//perflab/core:target",
        "//perflab/core:workload",
        "//perflab/frameworks/torch:torch_device_ops",
        "//perflab/frameworks/torch:torch_framework",
        "//shims/absl_py/logging",
        "//shims/torch:pytorch",
        "//src/torch_tpu/_internal:testing",
        "//src/torch_tpu/_internal/distributed:multiprocessing",
        "//tests/distributed:distributed_utils",
        "//tests/distributed:worker_supervisor",
        "@pypi//fairscale",
    ],
)

torch_tpu_py_library(
    name = "cli",
    srcs = ["cli.py"],
    deps = [
        ":executor_protocol",
        ":flags",
        ":planner",
        ":reporter",
        ":sharding",
        ":sweep",
        "//perflab:batch_sweep_benchmarks",
        "//perflab/core:config",
        "//perflab/core:descriptors",
        "//perflab/core:discovery",
        "//perflab/core:mode",
        "//perflab/core:registry",
        "//perflab/core:result",
        "//perflab/core:target",
        "//shims/absl_py:app",
        "//shims/absl_py/flags",
        "//shims/absl_py/logging",
        "//src/torch_tpu/_internal/distributed:multiprocessing",
    ],
)

torch_tpu_package_end()
