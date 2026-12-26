# Copyright 2025 Google LLC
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
    "REQUIRES_V5_MULTI_DEVICE",
    "if_oss",
    "torch_tpu_package_end",
    "torch_tpu_py_test",
)

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = ["//:__subpackages__"],
)

exports_files([
    "pallas_communication_test.py",
])

torch_tpu_py_test(
    name = "pallas_test",
    srcs = ["pallas_test.py"],
    # Not supported on vl chips.
    env = {
        "IS_OSS": if_oss("1", "0"),
        "TPU_PREMAPPED_BUFFER_SIZE": "0",
    },
    shard_count = 4,
    tags = ["requires-tpu-v5lite"],
    deps = [
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//shims/jax:pallas",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/compile",
        "//src/torch_tpu/_internal/execution_mode",
        "//src/torch_tpu/_internal/export",
        "//src/torch_tpu/_internal/ops:splash_attention",
        "//src/torch_tpu/_internal/pallas",
        "//src/torch_tpu/_internal/pallas:pallas_compat",
        "//src/torch_tpu/_internal/profiler:named_scope",
        "//src/torch_tpu/_internal/utils",
        "//src/torch_tpu/_internal/utils:test_utils",
        "//tests:seed_test_utils",
        "@pypi//jax",
        "@pypi//numpy",
        "@pypi//packaging",
    ],
)

torch_tpu_py_test(
    name = "pallas_mesh_metadata_test",
    srcs = ["pallas_mesh_metadata_test.py"],
    deps = [
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/device:_device_ops_backend",
        "//src/torch_tpu/_internal/pallas:pallas_lib",
    ],
)

torch_tpu_py_test(
    name = "pallas_signature_test",
    srcs = ["pallas_signature_test.py"],
    env = {
        "IS_OSS": if_oss("1", "0"),
        "TPU_PREMAPPED_BUFFER_SIZE": "0",
    },
    tags = ["requires-tpu-v5lite"],
    deps = [
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/pallas",
        "//src/torch_tpu/_internal/utils:test_utils",
        "//tests:seed_test_utils",
        "@pypi//jax",
    ],
)

torch_tpu_py_test(
    name = "pallas_fingerprint_test",
    srcs = ["pallas_fingerprint_test.py"],
    tags = ["requires-tpu-v5lite"],
    deps = [
        "//shims/absl_py/testing:absltest",
        "//shims/jax:pallas",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/pallas",
        "//src/torch_tpu/_internal/pallas:tpu_torch_pallas",  # buildcleaner: keep
        "//src/torch_tpu/_internal/utils:test_utils",
        "//tests:seed_test_utils",
        "@pypi//jax",
    ],
)

torch_tpu_py_test(
    name = "pallas_communication_test",
    timeout = "long",
    srcs = ["pallas_communication_test.py"],
    env = {"TPU_PREMAPPED_BUFFER_SIZE": "0"},
    tags = if_oss(
        ["exclusive"],
        [],
    ) + [
        "noasan",  # TODO(b/497035517): fix the test in asan mode.
        "nomsan",  # TODO(b/497035517): fix the test in msan mode.
        "notsan",  # TODO(b/497035517): fix the test in tsan mode.
        REQUIRES_V5_MULTI_DEVICE,
    ],
    deps = [
        "//shims/absl_py/logging",
        "//shims/absl_py/testing:absltest",
        "//shims/jax:pallas",
        "//shims/jax:pallas_tpu",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/distributed:multiprocessing",
        "//src/torch_tpu/_internal/pallas",
        "//src/torch_tpu/_internal/utils:test_utils",
        "//tests/distributed:continuous_test_utils",
        "//tests/distributed:distributed_utils",
        "@pypi//jax",
    ],
)

# The pallas_verify tests run on CPU: multi-chip kernels execute on virtual CPU
# devices in TPU interpret mode, so they need no TPU.
torch_tpu_py_test(
    name = "pallas_verify_errors_test",
    srcs = ["pallas_verify_errors_test.py"],
    env = {
        # Keeps JAX off the TPU of OSS CI hosts.
        "JAX_PLATFORMS": "cpu",
    },
    tags = [
        "nosan",  # *san builds are low-value for error tests.
    ],
    deps = [
        "//shims/absl_py/testing:absltest",
        "//shims/jax:pallas",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/pallas/verify:findings",
        "//tests:seed_test_utils",
        "@pypi//jax",
    ],
)

torch_tpu_py_test(
    name = "pallas_verify_fx_test",
    timeout = "long",  # Needed for asan.
    srcs = ["pallas_verify_fx_test.py"],
    env = {
        # Keeps JAX off the TPU of OSS CI hosts.
        "JAX_PLATFORMS": "cpu",
        "XLA_FLAGS": "--xla_force_host_platform_device_count=4",
    },
    shard_count = 4,
    tags = ["notsan"],  # TODO(b/584257115): Fails under OSS TSan.
    deps = [
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//shims/jax:pallas",
        "//shims/jax:pallas_tpu",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/pallas",
        "//src/torch_tpu/_internal/pallas:mock_device",
        "//src/torch_tpu/_internal/pallas/verify:fx_verifier",
        "//src/torch_tpu/_internal/pallas/verify:verifier",
        "//src/torch_tpu/_internal/utils:hardware",
        "//tests:seed_test_utils",
        "@pypi//jax",
        "@pypi//numpy",
    ],
)

torch_tpu_py_test(
    name = "pallas_verify_kernel_test",
    srcs = ["pallas_verify_kernel_test.py"],
    env = {
        # Keeps JAX off the TPU of OSS CI hosts.
        "JAX_PLATFORMS": "cpu",
        "XLA_FLAGS": "--xla_force_host_platform_device_count=4",
    },
    # Interpret-mode cases are slow under ASan; 4 shards hit the timeout.
    shard_count = 8,
    tags = ["notsan"],  # TODO(b/584257115): Fails under OSS TSan.
    deps = if_oss(
        ["//shims/ortools"],
        [],
    ) + [
        "//shims/absl_py/testing:absltest",
        "//shims/jax:pallas",
        "//shims/jax:pallas_tpu",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/pallas:mock_device",
        "//src/torch_tpu/_internal/pallas/verify:fx_verifier",
        "//src/torch_tpu/_internal/pallas/verify:interpret_verifier",
        "//src/torch_tpu/_internal/pallas/verify:jaxpr_model",
        "//src/torch_tpu/_internal/pallas/verify:smt_checker",
        "//src/torch_tpu/_internal/utils:test_utils",
        "//tests:seed_test_utils",
        "@pypi//jax",
        "@pypi//numpy",
    ],
)

torch_tpu_py_test(
    name = "pallas_verify_torchtpu_kernels_test",
    timeout = "long",  # Needed for msan.
    srcs = ["pallas_verify_torchtpu_kernels_test.py"],
    env = {
        # Keeps JAX off the TPU of OSS CI hosts.
        "JAX_PLATFORMS": "cpu",
        "XLA_FLAGS": "--xla_force_host_platform_device_count=4",
    },
    shard_count = 4,
    tags = ["notsan"],  # TODO(b/584257115): Fails under OSS TSan.
    deps = [
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/ops:splash_attention",
        "//src/torch_tpu/_internal/ops/scaled_grouped_mm/kernels:rowwise_scaled_grouped_mm_kernel",
        "//src/torch_tpu/_internal/ops/scaled_mm/kernels:blockwise128_scaled_mm_kernel",
        "//src/torch_tpu/_internal/ops/scaled_mm/kernels:blockwise_scaled_mm_kernel",
        "//src/torch_tpu/_internal/pallas/verify:smt_checker",
        "//src/torch_tpu/_internal/utils:test_utils",
        "//tests:seed_test_utils",
        "@pypi//jax",
    ],
)

torch_tpu_package_end()
