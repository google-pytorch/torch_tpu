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

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = ["//:__subpackages__"],
)

torch_tpu_py_library(
    name = "init",
    srcs = ["__init__.py"],
)

torch_tpu_py_library(
    name = "run_case",
    srcs = ["run_case.py"],
    deps = [
        "//perflab:cases",
        "//perflab:config",
        "//perflab:context",
        "//perflab:device_ops",
        "//perflab:export",
        "//perflab:framework",
        "//perflab:measure",
        "//perflab:metrics",
        "//perflab:registry",
        "//perflab:result",
        "//perflab:run_mode",
        "//perflab:target",
        "//perflab:workload",
    ],
)

torch_tpu_py_library(
    name = "sharding",
    srcs = ["sharding.py"],
    deps = [
        "//perflab:cases",
    ],
)

torch_tpu_py_library(
    name = "planner",
    srcs = ["planner.py"],
    deps = [
        ":run_case",
        ":sharding",
        "//perflab:batch_sweep_benchmarks",
        "//perflab:cases",
        "//perflab:config",
        "//perflab:context",
        "//perflab:descriptors",
        "//perflab:registry",
        "//perflab:run_mode",
        "//perflab:target",
        "//shims/absl_py/logging",
    ],
)

torch_tpu_py_library(
    name = "sweep",
    srcs = ["sweep.py"],
    deps = [
        "//perflab:config",
        "//perflab:metrics",
        "//perflab:result",
        "//perflab:run_mode",
    ],
)

torch_tpu_py_library(
    name = "reporter",
    srcs = ["reporter.py"],
    deps = [
        ":planner",
        "//perflab:discovery",
        "//perflab:export",
        "//perflab:result",
        "//perflab:run_mode",
        "//perflab:target",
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
        "//perflab:result",
    ],
)

torch_tpu_py_library(
    name = "executor_inproc",
    srcs = ["executors/inproc.py"],
    deps = [
        ":run_case",
        "//perflab:config",
        "//perflab:device_ops",
        "//perflab:framework",
        "//perflab:measure",
        "//perflab:metrics",
        "//perflab:registry",
        "//perflab:result",
        "//shims/absl_py/logging",
    ],
)

torch_tpu_py_library(
    name = "executor_forkserver",
    srcs = ["executors/forkserver.py"],
    deps = [
        ":run_case",
        "//perflab:config",
        "//perflab:device_ops",
        "//perflab:export",
        "//perflab:loader",
        "//perflab:result",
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
        ":run_case",
        "//perflab:config",
        "//perflab:export",
        "//perflab:loader",
        "//perflab:metrics",
        "//perflab:result",
        "//perflab:target",
        "//perflab:torch_device_ops",
        "//perflab:torch_framework",
        "//perflab:workload",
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
        ":planner",
        ":reporter",
        ":sharding",
        ":sweep",
        "//perflab:batch_sweep_benchmarks",
        "//perflab:config",
        "//perflab:descriptors",
        "//perflab:discovery",
        "//perflab:flags",
        "//perflab:registry",
        "//perflab:result",
        "//perflab:run_mode",
        "//perflab:target",
        "//shims/absl_py:app",
        "//shims/absl_py/flags",
        "//shims/absl_py/logging",
        "//src/torch_tpu/_internal/distributed:multiprocessing",
    ],
)

torch_tpu_package_end()
