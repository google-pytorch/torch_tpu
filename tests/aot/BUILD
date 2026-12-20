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

load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load(
    "//build_files:build_defs.bzl",
    "REQUIRES_V5_MULTI_DEVICE",
    "if_oss",
    "torch_tpu_package_end",
    "torch_tpu_py_library",
    "torch_tpu_py_test",
)
load(
    "//shims/build_files:build_defs.bzl",
    "add_internal_init_google_dependencies",
)

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = ["//:__subpackages__"],
)

torch_tpu_py_library(
    name = "aot_test_utils",
    testonly = True,
    srcs = ["aot_test_utils.py"],
    deps = [
        "//shims/torch:pytorch",
        "//tests:repo_paths",
        "@pypi//portpicker",
    ],
)

cc_binary(
    name = "aot_serve_demo",
    testonly = True,
    srcs = ["aot_serve_demo.cc"],
    copts = ["-fexceptions"],
    defines = if_oss(
        ["TT_IS_INTERNAL_TORCH_TPU=0"],
        ["TT_IS_INTERNAL_TORCH_TPU=1"],
    ),
    exec_properties = {"cpp_link.mem": "16g"},
    features = ["-use_header_modules"],
    deps = [
        "//csrc/aot:aot_runtime",  # buildcleaner: keep
        "//csrc/api:distributed",
        "//csrc/api:runtime",
        "//shims/torch",
        "//shims/torch:aten_headers",
        "//shims/torch:torch_headers",
        "//shims/torch/c10/core:base_headers",
        "//shims/torch/c10/util:base_headers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/time",
    ] + add_internal_init_google_dependencies(),
)

torch_tpu_py_test(
    name = "aot_example_test",
    srcs = ["aot_example_test.py"],
    tags = ["requires-tpu-v5lite"],
    deps = [
        ":aot_test_utils",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
    ],
)

torch_tpu_py_test(
    name = "aot_cpp_serving_ux_test",
    srcs = ["aot_cpp_serving_ux_test.py"],
    data = [":aot_serve_demo"],
    tags = ["requires-tpu-v5lite"],
    deps = [
        ":aot_test_utils",
        "//shims/absl_py:app",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
    ],
)

torch_tpu_py_test(
    name = "aot_spmd_example_test",
    timeout = "long",
    srcs = ["aot_spmd_example_test.py"],
    data = [":aot_serve_demo"],
    tags = if_oss(
        ["exclusive"],
        [],
    ) + [
        REQUIRES_V5_MULTI_DEVICE,
        "noasan",  # Multi-process TPU test; sanitizers exceed Forge memory/timeout limits.
        "nomsan",  # Multi-process TPU test; sanitizers exceed Forge memory/timeout limits.
        "notsan",  # Multi-process TPU test; sanitizers exceed Forge memory/timeout limits.
    ],
    deps = [
        ":aot_test_utils",
        "//shims/absl_py:app",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
    ],
)

torch_tpu_py_test(
    name = "aot_test_utils_test",
    srcs = ["aot_test_utils_test.py"],
    deps = [
        ":aot_test_utils",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
    ],
)

torch_tpu_py_test(
    name = "aot_deviceless_compile_test",
    srcs = ["aot_deviceless_compile_test.py"],
    shard_count = 3,
    deps = [
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
    ],
)

torch_tpu_py_test(
    name = "aot_deviceless_tpu_ux_test",
    srcs = ["aot_deviceless_tpu_ux_test.py"],
    data = [":aot_serve_demo"],
    tags = ["requires-tpu-v5lite"],
    deps = [
        ":aot_test_utils",
        "//shims/absl_py:app",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
    ],
)

torch_tpu_py_test(
    name = "aot_spmd_deviceless_ux_test",
    timeout = "long",
    srcs = ["aot_spmd_deviceless_ux_test.py"],
    data = [":aot_serve_demo"],
    tags = if_oss(
        ["exclusive"],
        [],
    ) + [
        REQUIRES_V5_MULTI_DEVICE,
        "noasan",  # Multi-process TPU test; sanitizers exceed Forge memory/timeout limits.
        "nomsan",  # Multi-process TPU test; sanitizers exceed Forge memory/timeout limits.
        "notsan",  # Multi-process TPU test; sanitizers exceed Forge memory/timeout limits.
    ],
    deps = [
        ":aot_test_utils",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
    ],
)

torch_tpu_package_end()
