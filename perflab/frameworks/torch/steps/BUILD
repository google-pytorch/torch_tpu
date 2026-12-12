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
# lizlian
# haifeng-jin
# lukeboyer
# gjh8
# ghpvnist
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
        "//perflab/frameworks/torch:__subpackages__",
        "//perflab/tests:__subpackages__",
    ],
)

py_library(
    # PY_LIBRARY_OK=Decouple from torch_tpu to avoid C++ dependency in coverage tests.
    name = "common",
    srcs = ["common.py"],
    type_checking = True,
    deps = [
        "//perflab/core:compile",
        "//perflab/core:descriptors",
        "//perflab/core:target",
    ],
)

py_library(
    # PY_LIBRARY_OK=Decouple from torch_tpu to avoid C++ dependency in coverage tests.
    name = "decode",
    srcs = ["decode.py"],
    type_checking = True,
    visibility = [
        "//perflab/frameworks/torch:__subpackages__",
        "//perflab/tests:__subpackages__",
    ] + if_oss(
        [],
        [
            "//src/torch_tpu/google/examples/huggingface_models:__pkg__",
        ],
    ),
    deps = [
        ":common",
        "//perflab/core:descriptors",
        "//perflab/core:target",
        "//shims/torch:pytorch",
        "@pypi//transformers",
    ],
)

py_library(
    # PY_LIBRARY_OK=Keep standard_train C++-free for coverage tests.
    name = "standard_train",
    srcs = ["standard_train.py"],
    type_checking = True,
    visibility = [
        "//perflab/frameworks/torch:__subpackages__",
        "//perflab/tests:__subpackages__",
    ] + if_oss(
        [],
        [
            "//src/torch_tpu/google/examples/huggingface_models:__pkg__",
        ],
    ),
    deps = [
        ":common",
        "//perflab/core:descriptors",
        "//perflab/frameworks/torch:loss",
        "//shims/torch:pytorch",
    ],
)

torch_tpu_py_library(
    name = "single_trace_trainer_adapter",
    srcs = ["single_trace_trainer_adapter.py"],
    deps = [
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/compile:compiler",
        "//src/torch_tpu/_internal/optimizers:adamw",
        "//src/torch_tpu/_internal/optimizers:muon",
        "//src/torch_tpu/_internal/optimizers:sgd",
    ],
)

torch_tpu_py_library(
    name = "steps",
    srcs = [
        "__init__.py",
        "forward.py",
        "resolve.py",
        "train.py",
    ],
    allow_multiple_srcs = True,
    visibility = [
        "//perflab/frameworks/torch:__subpackages__",
        # Narrow exception for pre-existing resolve_stepper import in symbolic/flops.py.
        "//perflab/symbolic:__pkg__",
        "//perflab/tests:__subpackages__",
    ],
    deps = [
        ":common",
        ":decode",  # build_cleaner: keep
        ":single_trace_trainer_adapter",
        ":standard_train",
        "//perflab/core:descriptors",
        "//perflab/core:target",
        "//perflab/frameworks/torch:loss",
        "//shims/absl_py/logging",
        "//shims/torch:pytorch",
    ],
)

torch_tpu_package_end()
