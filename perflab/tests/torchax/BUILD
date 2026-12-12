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
# zhanyong-wan
# ghpvnist

load(
    "//build_files:build_defs.bzl",
    "torch_tpu_package_end",
    "torch_tpu_py_test",
)

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = ["//:__subpackages__"],
)

torch_tpu_py_test(
    name = "torchax_device_ops_test",
    srcs = ["torchax_device_ops_test.py"],
    tags = ["notsan"],  # TODO(b/584257115): Fails under OSS TSan.
    deps = [
        "//perflab/core:target",
        "//perflab/frameworks/torchax:torchax_device_ops",
        "//shims/absl_py/testing:absltest",
        "//src/torch_tpu",
        "//tests:seed_test_utils",
        "@pypi//jax",
    ],
)

torch_tpu_py_test(
    name = "torchax_step_test",
    srcs = ["torchax_step_test.py"],
    tags = ["notsan"],  # TODO(b/584257115): Fails under OSS TSan.
    deps = [
        "//perflab/core:compile",
        "//perflab/core:config",
        "//perflab/core:context",
        "//perflab/core:descriptors",
        "//perflab/core:mode",
        "//perflab/core:registry",
        "//perflab/core:step_lib",
        "//perflab/core:target",
        "//perflab/frameworks/torchax:framework",
        "//perflab/frameworks/torchax:torchax_step",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//shims/flax",  # buildcleaner: keep
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//tests:seed_test_utils",
        "@pypi//numpy",
        "@pypi//torchax",
    ],
)

torch_tpu_py_test(
    name = "optimizer_test",
    srcs = ["optimizer_test.py"],
    tags = ["notsan"],  # TODO(b/584257115): Fails under OSS TSan.
    deps = [
        "//perflab/core:descriptors",
        "//perflab/frameworks/torchax:optimizer",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//tests:seed_test_utils",
        "@pypi//jax",
        "@pypi//numpy",
        "@pypi//optax",
    ],
)

torch_tpu_package_end()
