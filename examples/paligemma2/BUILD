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
# hwanginho

load(
    "//build_files:build_defs.bzl",
    "torch_tpu_package_end",
    "torch_tpu_py_library",
    "torch_tpu_py_test",
)

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = ["//:__subpackages__"],
)

torch_tpu_py_library(
    name = "chunked_ce_loss",
    srcs = ["chunked_ce_loss.py"],
    deps = ["//shims/torch:pytorch"],
)

torch_tpu_py_library(
    name = "torchtpu_utils",
    srcs = ["torchtpu_utils.py"],
    deps = [
        "//shims/absl_py/logging",
        "//shims/torch:pytorch",
    ],
)

torch_tpu_py_library(
    name = "train_paligemma2_fsdp_torchtpu",
    srcs = ["train_paligemma2_fsdp_torchtpu.py"],
    deps = [
        ":chunked_ce_loss",
        ":torchtpu_utils",
        "//examples/fsdp:simple_fsdp",
        "//shims/absl_py:app",
        "//shims/absl_py/flags",
        "//shims/absl_py/logging",
        "//shims/torch:pytorch",
        "@pypi//transformers",
    ],
)

torch_tpu_py_test(
    name = "paligemma2_torchtpu_test",
    size = "medium",
    srcs = ["paligemma2_torchtpu_test.py"],
    deps = [
        ":chunked_ce_loss",
        ":train_paligemma2_fsdp_torchtpu",
        "//examples/fsdp:simple_fsdp",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "@pypi//transformers",
    ],
)

torch_tpu_package_end()
