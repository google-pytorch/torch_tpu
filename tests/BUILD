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
    "//build_files:accelerator_specification.bzl",
    "ALL_TPUS",
    "SPARSECORE_TPUS",
    "run_on_config",
    "tpu_config",
    "tpus",
)
load(
    "//build_files:build_defs.bzl",
    "DEFAULT_TORCH_EXAMPLE_DEPS",
    "TEST_COV_ENV",
    "if_oss",
    "torch_tpu_oss_torch_example",
    "torch_tpu_package_end",
    "torch_tpu_py_library",
    "torch_tpu_py_test",
)
load("//shims/build_defs_testing:bzl_library.bzl", "bzl_library")
load("//shims/py_rules:py_binary.bzl", "py_binary")
load("//shims/py_rules:py_library.bzl", "py_library")
load(
    ":split_goldens.bzl",
    "split_gpu_goldens",
)

package(
    default_applicable_licenses = ["//:license"],
)

exports_files([
    "cpp_style_test_data.cc",
    "goldens.pin",
    "ops_test.py",
])

# ops_test records its GPU goldens on two architectures, because neither one
# covers every op. Blackwell (SM100) is the default and holds the bulk of the
# data. Hopper (SM90) holds the test case for ops such as _scaled_mm_v2 with
# recipes that only cuBLAS on Hopper implements.
#
# Per go/forge-for-ml, Blackwell and later are requested with a platform rather
# than a requires-gpu-* tag. These GPUs are hosted on both x86 and Arm, and only
# a platform also tells blaze which architecture to build the test for. The
# partitioned (1/7 MiG) variant suffices, as golden generation uses one GPU.
_GPU_GOLDEN_PLATFORM = "//buildenv/platforms/forge/gpu/b200"

_GPU_GOLDEN_TAG_SM90 = "requires-gpu-sm90"

# Hopper is the default Forge GPU pool, so they request it by tag and stay off
# scarce Blackwell capacity.
_REQUIRES_GPU_FOR_NON_OPS_TEST = "requires-gpu-sm90"

# TODO: change this back to 16 after the OSS v5 worker pool is back to normal.
_OSS_SAMPLE_LIMIT = "--max_samples_per_op_dtype=5"

# Knob for controlling how many tests to include in the OSS presubmit build.
# Set this to True to skip less important tests in OSS presubmit (they
# will still run in postsubmit).
_OSS_PRESUBMIT_OVERLOADED = False

# This can be used as the value for the nopresubmit_oss parameter in
# torch_tpu_*_test to skip the test in OSS presubmit if and only if
# the OSS presubmit is overloaded.
_WHEN_OSS_PRESUBMIT_OVERLOADED = (
    "This test is lower-priority and thus skipped in presubmit." if _OSS_PRESUBMIT_OVERLOADED else None
)

# Ops tests download GPU goldens from GCS in OSS; internally they read them from runfiles.
_OSS_GOLDEN_TAGS = if_oss(
    ["requires-net:external"],
    [],
)

# The ops_test GPU goldens, grouped by the test configuration that recorded
# them and by the GPU architecture they were recorded on. Internally they are
# read from this directory. In OSS, Bazel fetches them from GCS into
# @torch_tpu_goldens (see oss/bazel/goldens.bzl), which exports each file
# individually so that a test only pulls in the goldens it actually needs,
# exactly as it does internally.
_GPU_GOLDENS_BASE = [
    "ops_test_gpu_golden0.gz",
    "ops_test_gpu_golden1.gz",
    "ops_test_gpu_golden2.gz",
    "ops_test_gpu_golden3.gz",
    "ops_test_gpu_golden4.gz",
    "ops_test_gpu_golden5.gz",
]

_GPU_GOLDENS_HOPPER = [
    "ops_test_gpu_golden_hopper0.gz",
]

_GPU_GOLDENS_GRAD_BASE = [
    "ops_test_gpu_golden_grad0.gz",
    "ops_test_gpu_golden_grad1.gz",
    "ops_test_gpu_golden_grad2.gz",
    "ops_test_gpu_golden_grad3.gz",
    "ops_test_gpu_golden_grad4.gz",
    "ops_test_gpu_golden_grad5.gz",
]

_GPU_GOLDENS_GRAD_HOPPER = [
    "ops_test_gpu_golden_grad_hopper0.gz",
]

_GPU_GOLDENS_COMPILED_BASE = [
    "ops_test_gpu_golden_compiled0.gz",
    "ops_test_gpu_golden_compiled1.gz",
    "ops_test_gpu_golden_compiled2.gz",
    "ops_test_gpu_golden_compiled3.gz",
    "ops_test_gpu_golden_compiled4.gz",
    "ops_test_gpu_golden_compiled5.gz",
]

_GPU_GOLDENS_COMPILED_HOPPER = [
    "ops_test_gpu_golden_compiled_hopper0.gz",
]

py_binary(
    name = "split_gpu_goldens_bin",
    srcs = ["split_gpu_goldens.py"],
    main = "split_gpu_goldens.py",
    type_checking = True,
)

torch_tpu_py_library(
    name = "split_gpu_goldens_lib",
    srcs = ["split_gpu_goldens.py"],
)

torch_tpu_py_test(
    name = "split_gpu_goldens_test",
    srcs = ["split_gpu_goldens_test.py"],
    deps = [
        ":split_gpu_goldens_lib",
        "//shims/absl_py/testing:absltest",
        "//src/torch_tpu",
    ],
)

# Lives in tests/ rather than tests/torch/ so CI's
# `bazel query 'kind("py_test", //tests/torch:all)'`
# only selects PyTorch device-generic TPU tests.
torch_tpu_py_test(
    name = "torch_test_runner_test",
    srcs = ["torch_test_runner_test.py"],
    deps = [
        "//shims/absl_py/testing:absltest",
        "//src/torch_tpu",
        "//tests/torch:torch_test_runner_lib",
        "@pypi//pytest",
    ],
)

# The target name must be `<golden file prefix>_per_test_case`, matching
# op_testing._golden_file_prefix() and _GPU_GOLDEN_PER_TEST_CASE_SUFFIX.
split_gpu_goldens(
    name = "ops_test_gpu_golden_per_test_case",
    base_srcs = _GPU_GOLDENS_BASE,
    hopper_srcs = _GPU_GOLDENS_HOPPER,
    visibility = ["//:__subpackages__"],
)

split_gpu_goldens(
    name = "ops_test_gpu_golden_grad_per_test_case",
    base_srcs = _GPU_GOLDENS_GRAD_BASE,
    hopper_srcs = _GPU_GOLDENS_GRAD_HOPPER,
    visibility = ["//:__subpackages__"],
)

split_gpu_goldens(
    name = "ops_test_gpu_golden_compiled_per_test_case",
    base_srcs = _GPU_GOLDENS_COMPILED_BASE,
    hopper_srcs = _GPU_GOLDENS_COMPILED_HOPPER,
    visibility = ["//:__subpackages__"],
)

# TODO(b/576014545): Add per-test-case loading in OSS so OSS tests can also use
# per-test-case directory artifacts and drop monolithic .gz loading.
_GPU_GOLDENS_DATA = if_oss(
    [
        "@torch_tpu_goldens//:" + f
        for f in _GPU_GOLDENS_BASE + _GPU_GOLDENS_HOPPER
    ],
    [":ops_test_gpu_golden_per_test_case"],
)

_GPU_GOLDENS_GRAD_DATA = if_oss(
    [
        "@torch_tpu_goldens//:" + f
        for f in _GPU_GOLDENS_GRAD_BASE + _GPU_GOLDENS_GRAD_HOPPER
    ],
    [":ops_test_gpu_golden_grad_per_test_case"],
)

_GPU_GOLDENS_COMPILED_DATA = if_oss(
    [
        "@torch_tpu_goldens//:" + f
        for f in _GPU_GOLDENS_COMPILED_BASE + _GPU_GOLDENS_COMPILED_HOPPER
    ],
    [":ops_test_gpu_golden_compiled_per_test_case"],
)

torch_tpu_py_library(
    name = "oss_utils",
    testonly = True,
    srcs = ["oss_utils.py"],
    visibility = ["//:__subpackages__"],
    deps = [
        "//src/torch_tpu/_internal/utils",
    ] + if_oss(
        ["//shims/libtpu"],
        [],
    ),
)

torch_tpu_py_test(
    name = "api_registry_test",
    srcs = ["api_registry_test.py"],
    # Route to OSS TPU runners and exclude from OSS CPU runners
    # (running on CPU took 600+ sec due to emulated device init).
    compatible_accelerators = if_oss(tpus()),
    deps = [
        ":seed_test_utils",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu:_loader",
        "//src/torch_tpu/_internal/compiler_options",
        "//src/torch_tpu/_internal/device_utils:annotations",
        "//src/torch_tpu/_internal/distributed",
        "//src/torch_tpu/_internal/execution_mode",
        "//src/torch_tpu/_internal/ops:ops_lib",
        "//src/torch_tpu/_internal/pallas",
        "//src/torch_tpu/_internal/profiler:profiler_config",
        "//src/torch_tpu/_internal/utils:annotations",
        "//src/torch_tpu/_internal/utils:hardware",
    ],
)

torch_tpu_py_test(
    name = "oss_utils_test",
    srcs = ["oss_utils_test.py"],
    deps = [
        ":oss_utils",
        ":seed_test_utils",
        "//shims/absl_py/testing:absltest",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/utils",
    ],
)

torch_tpu_py_test(
    name = "tcmalloc_check_test",
    srcs = ["tcmalloc_check_test.py"],
    tags = ["notsan"],  # TODO(b/584257115): Fails under OSS TSan.
    use_tcmalloc = True,
    deps = [
        ":seed_test_utils",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//src/torch_tpu",
        "//src/torch_tpu:_tcmalloc_check",
        "//src/torch_tpu/_internal:env",
        "//src/torch_tpu/_internal:warnings",
        "//src/torch_tpu/_internal/distributed:multiprocessing",
    ],
)

torch_tpu_py_test(
    name = "_loader_test",
    srcs = ["_loader_test.py"],
    deps = [
        ":seed_test_utils",
        ":subprocess_test_utils",
        "//shims/absl_py/flags",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu:_loader",
        "//src/torch_tpu/_internal/distributed:multiprocessing",
        "//src/torch_tpu/_internal/utils:hardware",
    ],
)

torch_tpu_py_test(
    name = "_versioned_so_loader_test",
    srcs = ["_versioned_so_loader_test.py"],
    deps = [
        ":seed_test_utils",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//src/torch_tpu",
        "//src/torch_tpu:_versioned_so_loader",
    ],
)

torch_tpu_py_test(
    name = "ao_offload_test",
    srcs = ["ao_offload_test.py"],
    # TODO(b/583958199): TransferBufferSubAllocator::Alloc calls
    # System::DmaMap across all host HBM locations, aborting on multi-chip
    # TPU v7x runners when TPU_VISIBLE_DEVICES is restricted.
    compatible_accelerators = tpus(exclude = ["v7"]),
    deps = [
        ":seed_test_utils",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

torch_tpu_py_test(
    name = "compilation_mode_test",
    srcs = ["compilation_mode_test.py"],
    deps = [
        ":seed_test_utils",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//src/torch_tpu",
        "//src/torch_tpu:_loader",
        "//src/torch_tpu/_internal:env",
    ],
)

torch_tpu_py_test(
    name = "env_test",
    srcs = ["env_test.py"],
    compatible_accelerators = tpus(),
    shard_count = 4,
    deps = [
        ":seed_test_utils",
        ":subprocess_test_utils",
        "//shims/absl_py/flags",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu:_loader",
        "//src/torch_tpu/_internal:env",
        "//src/torch_tpu/_internal/distributed:multiprocessing",
    ],
)

torch_tpu_py_test(
    name = "env_utils_test",
    srcs = ["env_utils_test.py"],
    deps = [
        ":seed_test_utils",
        "//shims/absl_py/testing:absltest",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal:env_utils",
    ],
)

torch_tpu_py_test(
    name = "env_vars_test",
    srcs = ["env_vars_test.py"],
    compatible_accelerators = tpus(),
    deps = [
        ":seed_test_utils",
        ":subprocess_test_utils",
        "//shims/absl_py/flags",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal:testing",
        "//src/torch_tpu/_internal:warnings",
        "//src/torch_tpu/_internal/distributed:multiprocessing",
    ],
)

torch_tpu_py_test(
    name = "cpp_warnings_test",
    srcs = ["cpp_warnings_test.py"],
    deps = [
        ":seed_test_utils",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal:testing",
        "//src/torch_tpu/_internal:warnings",
    ],
)

py_library(
    # PY_LIBRARY_OK=Decouple from torch_tpu to avoid C++ dependency in coverage tests.
    name = "module_cache",
    srcs = ["module_cache.py"],
    type_checking = True,
    visibility = ["//:__subpackages__"],
    deps = [
        "//shims/absl_py/logging",
        "//shims/etils/epath",
        "//shims/torch:pytorch",
    ],
)

torch_tpu_py_test(
    name = "module_cache_test",
    srcs = ["module_cache_test.py"],
    deps = [
        ":module_cache",
        ":seed_test_utils",
        "//shims/absl_py/testing:absltest",
        "//shims/etils/epath",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
    ],
)

py_library(
    # PY_LIBRARY_OK=Decouple from torch_tpu to avoid C++ dependency in coverage tests.
    name = "module_registry",
    srcs = [
        "module_registry.py",
        "transformers_inputs.py",
    ],
    data = [
        "//perflab/huggingface_diffusers:model_configs_data",
        "//perflab/huggingface_transformers:model_configs_data",
        "//shims/model_configs:google_model_configs_data",
    ],
    type_checking = True,
    visibility = ["//:__subpackages__"],
    deps = [
        ":module_cache",
        "//shims/absl_py/flags",
        "//shims/absl_py/logging",
        "//shims/etils/epath",
        "//shims/safetensors",  # buildcleaner: keep
        "//shims/torch:pytorch",
        "@pypi//diffusers",  # build_cleaner: keep
        "@pypi//google_api_core",
        "@pypi//google_cloud_storage",
        "@pypi//timm",  # build_cleaner: keep
        "@pypi//torchvision",  # build_cleaner: keep
        "@pypi//transformers",  # build_cleaner: keep
    ],
)

torch_tpu_py_test(
    name = "module_registry_test",
    timeout = "long",
    srcs = ["module_registry_test.py"],
    data = ["//tests/compile:data/goldfish.jpg"],
    # Cannot run in OSS either: no access to the model resources.
    notap = "TODO(b/561614286): Flaky test due to unstable model cache access",
    shard_count = 6,
    tags = [
        "noasan",  # TODO: fix the test timing out in asan mode.
        "nomsan",  # TODO: fix the test in msan mode.
        "notsan",  # TODO: fix the test in tsan mode.
        "requires-net:external",
    ],
    deps = [
        ":module_cache",
        ":module_registry",
        ":seed_test_utils",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:flagsaver",
        "//shims/etils/epath",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "@pypi//google_api_core",
        "@pypi//google_cloud_storage",
        "@pypi//pillow",
        "@pypi//torchvision",
        "@pypi//transformers",
    ],
)

torch_tpu_py_test(
    name = "transformers_inputs_test",
    srcs = ["transformers_inputs_test.py"],
    deps = [
        ":module_registry",
        ":seed_test_utils",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
    ],
)

torch_tpu_py_library(
    name = "accelerator_test_utils",
    testonly = True,
    srcs = ["accelerator_test_utils.py"],
    visibility = ["//:__subpackages__"],
    deps = [
        ":oss_utils",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/utils:hardware",
    ],
)

torch_tpu_py_test(
    name = "accelerator_test_utils_test",
    srcs = ["accelerator_test_utils_test.py"],
    env = {"TORCH_TPU_INTERNAL_BLOCK_ON_STREAM_EXIT": "0"},
    deps = [
        ":accelerator_test_utils",
        ":oss_utils",
        ":seed_test_utils",
        "//shims/absl_py/testing:absltest",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/utils:hardware",
    ],
)

torch_tpu_py_library(
    name = "seed_test_utils",
    testonly = True,
    srcs = ["seed_test_utils.py"],
    visibility = ["//:__subpackages__"],
    deps = [
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//src/torch_tpu/_internal/device:_device_ops_backend",
    ],
)

torch_tpu_py_library(
    name = "subprocess_test_utils",
    testonly = True,
    srcs = ["subprocess_test_utils.py"],
    visibility = ["//:__subpackages__"],
    deps = [
        "//shims/absl_py/flags",
        "//shims/absl_py/logging",
        "//shims/absl_py/testing:absltest",
        "//src/torch_tpu/_internal/device:_device_ops_backend",
        "//src/torch_tpu/_internal/distributed:multiprocessing",
    ],
)

torch_tpu_py_library(
    name = "quantize_utils",
    testonly = True,
    srcs = ["quantize_utils.py"],
    deps = [
        "//shims/torch:pytorch",
    ],
)

torch_tpu_py_test(
    name = "quantize_utils_test",
    srcs = ["quantize_utils_test.py"],
    deps = [
        ":quantize_utils",
        ":seed_test_utils",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

torch_tpu_py_library(
    name = "op_testing",
    testonly = True,
    srcs = ["op_testing.py"],
    data = ["goldens.pin"],
    visibility = ["//:__subpackages__"],
    deps = [
        ":dynamism_test_utils",
        ":quantize_utils",
        ":seed_test_utils",
        ":test_utils",
        "//csrc/eager:tpu_aten_kernels",
        "//shims/absl_py/flags",
        "//shims/etils/epath",
        "//shims/safetensors",
        "//shims/torch:pytorch",
        "//shims/torch:testing_internal",
        "//src/torch_tpu/_internal/compile",
        "//src/torch_tpu/_internal/compiler_options",
        "//src/torch_tpu/_internal/utils",
        "//src/torch_tpu/_internal/utils:test_utils",
        "@pypi//pyyaml",
        "@pypi//sympy",
    ],
)

torch_tpu_py_library(
    name = "ops_test_lib",
    testonly = True,
    srcs = ["ops_test.py"],
    deps = [
        ":op_testing",
        ":oss_utils",
        ":quantize_utils",
        "//shims/absl_py/flags",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

torch_tpu_py_library(
    name = "ops_test_data",
    testonly = True,
    srcs = ["ops_test_data.py"],
    visibility = ["//:__subpackages__"],
    deps = [
        "//shims/absl_py/flags",
        "//shims/torch:pytorch",
    ],
)

torch_tpu_py_library(
    name = "dynamism_test_utils",
    testonly = True,
    srcs = ["dynamism_test_utils.py"],
    deps = [
        "//shims/absl_py/logging",
        "//shims/torch:pytorch",
        "//shims/torch:testing_internal",
        "//src/torch_tpu/_internal/compile/dynamic:symbol_bounds",
        "//src/torch_tpu/_internal/dynamism",
        "//src/torch_tpu/_internal/utils",
        "//src/torch_tpu/_internal/utils:test_utils",
        "@pypi//sympy",
    ],
)

# We have multiple targets for ops_test.py:
# * ops_test: TPU vs GPU (by default, we test against GPU).
# * ops_test_gen_gpu_golden: generates the golden file for the GPU backend.
# * ops_test_gen_gpu_golden_compiled: generates the golden file under torch.compile.
# * ops_test_gen_gpu_golden_compiled_part{0..3}: 4×50 disjoint partitions of
#   ops_test_gen_gpu_golden_compiled expanded by update_gpu_goldens.py on full runs.
# * ops_test_gen_gpu_golden_compiled_smoke: 1 sample/op/dtype pre-flight check.
# * ops_test_grad_tpu_vs_gpu: gradient on TPU vs GPU.
# * ops_test_gen_gpu_golden_grad: generates the golden file for gradients.
# * ops_test_gen_gpu_golden*_hopper: the same, on Hopper, for tests tagged
#   @op_testing.record_gpu_goldens_on(op_testing.GPU_SM90).
# * ops_test_perf: TPU only, for measuring compilation/execution time.
# * ops_test_dynamic: TPU vs GPU, bounds a dimension.
# * ops_test_dynamic_compiled: TPU vs GPU, bounds a dimension under torch.compile.
# * ops_test_dynamic_compiled_grad: gradient on TPU vs GPU, bounds dimensions under torch.compile.
# * ops_test_compiled: TPU vs GPU (torch.compile TpuBackend vs GPU inductor backend).
# * ops_test_static: TPU vs GPU, with unbounded dynamic kernels disabled, for
#   tests marked with @also_run_static only.

# We chose to manually maintain the duplicate tests instead of using a for-loop to generate the
# targets because:
#
# - The for-loop approach is incompatible with build_cleaner.
# - The for-loop approach breaks the Cider-torch_tpu_py_test integration (in particular,
#   it breaks running a single test case directly in the Cider UI).

torch_tpu_py_test(
    name = "foreach_ops_test_grad",
    timeout = "long",
    srcs = ["ops_test.py"],
    args = [
        "--compute_grad=True",
        "--test_categories=foreach",
    ] + if_oss(
        # Reduce samples to avoid timeouts in OSS.
        [_OSS_SAMPLE_LIMIT],
        # Forge has more resources, allowing a larger sample size.
        ["--max_samples_per_op_dtype=20"],
    ),
    compatible_accelerators = tpus(only = [
        "v5e",
        "v6e",
    ]),
    data = _GPU_GOLDENS_GRAD_DATA,
    main = "ops_test.py",
    run_on = run_on_config(
        postsubmit = if_oss(
            [tpu_config("v5e")],
            ALL_TPUS,
        ),
        reason = "Runs on every compatible TPU in postsubmit; OSS runs only v5e in postsubmit and the others nightly.",
    ),
    shard_count = 15,
    tags = [
        "noasan",  # TODO: fix the test timing out in asan mode.
        "nomsan",  # TODO: fix the test in msan mode.
        "notsan",  # TODO: fix the test in tsan mode.  # This test times out in tsan mode.
        "ops-test",  # Heavy ops test: see run_bazel_diff.py for details.
    ] + _OSS_GOLDEN_TAGS,
    deps = [
        ":dynamism_test_utils",
        ":op_testing",
        ":oss_utils",
        ":quantize_utils",
        "//csrc/eager:tpu_aten_kernels",
        "//shims/absl_py/flags",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

torch_tpu_py_test(
    name = "nonzero_ops_test_grad",
    timeout = "long",
    srcs = ["ops_test.py"],
    args = [
        "--compute_grad=True",
        "--test_categories=nonzero",
    ] + if_oss(
        # Reduce samples to avoid timeouts in OSS.
        [_OSS_SAMPLE_LIMIT],
        # Forge has more resources, allowing a larger sample size.
        ["--max_samples_per_op_dtype=20"],
    ),
    compatible_accelerators = tpus(only = [
        "v5e",
        "v6e",
    ]),
    data = _GPU_GOLDENS_GRAD_DATA,
    main = "ops_test.py",
    run_on = run_on_config(
        postsubmit = if_oss(
            [tpu_config("v5e")],
            ALL_TPUS,
        ),
        reason = "Runs on every compatible TPU in postsubmit; OSS runs only v5e in postsubmit and the others nightly.",
    ),
    shard_count = 1,
    tags = [
        "noasan",  # TODO: fix the test timing out in asan mode.
        "nomsan",  # TODO: fix the test in msan mode.
        "notsan",  # TODO: fix the test in tsan mode.  # This test times out in tsan mode.
        "ops-test",  # Heavy ops test: see run_bazel_diff.py for details.
    ] + _OSS_GOLDEN_TAGS,
    deps = [
        ":dynamism_test_utils",
        ":op_testing",
        ":oss_utils",
        ":quantize_utils",
        "//csrc/eager:tpu_aten_kernels",
        "//shims/absl_py/flags",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

torch_tpu_py_test(
    name = "searchsorted_ops_test_grad",
    timeout = "long",
    srcs = ["ops_test.py"],
    args = [
        "--compute_grad=True",
        "--test_categories=searchsorted",
    ] + if_oss(
        # Reduce samples to avoid timeouts in OSS.
        [_OSS_SAMPLE_LIMIT],
        # Forge has more resources, allowing a larger sample size.
        ["--max_samples_per_op_dtype=20"],
    ),
    compatible_accelerators = tpus(only = [
        "v5e",
        "v6e",
    ]),
    data = _GPU_GOLDENS_GRAD_DATA,
    main = "ops_test.py",
    run_on = run_on_config(
        postsubmit = if_oss(
            [tpu_config("v5e")],
            ALL_TPUS,
        ),
        reason = "Runs on every compatible TPU in postsubmit; OSS runs only v5e in postsubmit and the others nightly.",
    ),
    shard_count = 1,
    tags = [
        "noasan",  # TODO: fix the test timing out in asan mode.
        "nomsan",  # TODO: fix the test in msan mode.
        "notsan",  # TODO: fix the test in tsan mode.
        "ops-test",  # Heavy ops test: see run_bazel_diff.py for details.
    ] + _OSS_GOLDEN_TAGS,
    deps = [
        ":dynamism_test_utils",
        ":op_testing",
        ":oss_utils",
        ":quantize_utils",
        "//csrc/eager:tpu_aten_kernels",
        "//shims/absl_py/flags",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

torch_tpu_py_test(
    name = "ops_test_compiled",
    timeout = "long",  # Needed for asan.
    srcs = ["ops_test.py"],
    args = [
        "--use_compiled=True",
    ] + if_oss(
        [_OSS_SAMPLE_LIMIT],
        # Forge has more resources, allowing a larger sample size.
        ["--max_samples_per_op_dtype=20"],
    ),
    compatible_accelerators = tpus(only = [
        "v5e",
        "v6e",
    ]),
    data = _GPU_GOLDENS_COMPILED_DATA,
    main = "ops_test.py",
    nopresubmit_oss = "This slow test is enabled in postsubmit and nightly.",
    run_on = run_on_config(
        postsubmit = if_oss(
            [tpu_config("v5e")],
            ALL_TPUS,
        ),
        reason = "Runs on every compatible TPU in postsubmit; OSS runs only v5e in postsubmit and the others nightly.",
    ),
    shard_count = 40,
    tags = [
        "noasan",  # TODO: fix the timeout of test_grid_sampler in asan mode.
        "nomsan",  # TODO: fix the test in msan mode.
        "notsan",  # TODO: fix the timeout of test_grid_sampler in tsan mode.
        "ops-test",  # Heavy ops test: see run_bazel_diff.py for details.
    ] + _OSS_GOLDEN_TAGS,
    deps = [
        ":dynamism_test_utils",
        ":op_testing",
        ":oss_utils",
        ":quantize_utils",
        "//csrc/eager:tpu_aten_kernels",
        "//shims/absl_py/flags",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

torch_tpu_py_test(
    name = "ops_test",
    timeout = "long",
    srcs = ["ops_test.py"],
    args = [
        "--test_categories=-foreach,-nonzero,-searchsorted,-unique",
    ] + if_oss(
        # Reduce samples to avoid timeouts in OSS.
        [_OSS_SAMPLE_LIMIT],
        # Forge has more resources, allowing a larger sample size.
        ["--max_samples_per_op_dtype=20"],
    ),
    compatible_accelerators = tpus(only = [
        "v5e",
        "v6e",
    ]),
    data = _GPU_GOLDENS_DATA,
    main = "ops_test.py",
    run_on = run_on_config(
        postsubmit = if_oss(
            [tpu_config("v5e")],
            ALL_TPUS,
        ),
        reason = "Runs on every compatible TPU in postsubmit; OSS runs only v5e in postsubmit and the others nightly.",
    ),
    shard_count = 50,
    tags = [
        "noasan",  # This test times out in asan mode.
        "nomsan",  # This test times out in msan mode.
        "notsan",  # TODO: fix the test in tsan mode.  # This test times out in tsan mode.
        "ops-test",  # Heavy ops test: see run_bazel_diff.py for details.
    ] + _OSS_GOLDEN_TAGS,
    deps = [
        ":dynamism_test_utils",
        ":op_testing",
        ":oss_utils",
        ":quantize_utils",
        "//csrc/eager:tpu_aten_kernels",
        "//shims/absl_py/flags",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

torch_tpu_py_test(
    name = "ops_test_grad_tpu_vs_gpu",
    timeout = "long",
    srcs = ["ops_test.py"],
    args = [
        "--compute_grad=True",
        "--test_categories=-foreach,-nonzero,-searchsorted",
    ] + if_oss(
        # Reduce samples to avoid timeouts in OSS.
        [_OSS_SAMPLE_LIMIT],
        # Forge has more resources, allowing a larger sample size.
        ["--max_samples_per_op_dtype=20"],
    ),
    compatible_accelerators = tpus(only = [
        "v5e",
        "v6e",
    ]),
    data = _GPU_GOLDENS_GRAD_DATA,
    main = "ops_test.py",
    # Skip this in OSS presubmit when it's overloaded.
    nopresubmit_oss = _WHEN_OSS_PRESUBMIT_OVERLOADED,
    run_on = run_on_config(
        postsubmit = if_oss(
            [tpu_config("v5e")],
            ALL_TPUS,
        ),
        reason = "Runs on every compatible TPU in postsubmit; OSS runs only v5e in postsubmit and the others nightly.",
    ),
    shard_count = 35,
    tags = [
        "nosan",  # Rely on ops_test_grad for *san coverage.
        "ops-test",  # Heavy ops test: see run_bazel_diff.py for details.
    ] + _OSS_GOLDEN_TAGS,
    deps = [
        ":dynamism_test_utils",
        ":op_testing",
        ":oss_utils",
        ":quantize_utils",
        "//csrc/eager:tpu_aten_kernels",
        "//shims/absl_py/flags",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

torch_tpu_py_test(
    name = "foreach_ops_test",
    timeout = "long",
    srcs = ["ops_test.py"],
    args = [
        "--test_categories=foreach",
    ] + if_oss(
        # Reduce samples to avoid timeouts in OSS.
        [_OSS_SAMPLE_LIMIT],
        # Forge has more resources, allowing a larger sample size.
        ["--max_samples_per_op_dtype=20"],
    ),
    compatible_accelerators = tpus(only = [
        "v5e",
        "v6e",
    ]),
    data = _GPU_GOLDENS_DATA,
    main = "ops_test.py",
    # Skip this in OSS presubmit when it's overloaded.
    nopresubmit_oss = _WHEN_OSS_PRESUBMIT_OVERLOADED,
    run_on = run_on_config(
        postsubmit = if_oss(
            [tpu_config("v5e")],
            ALL_TPUS,
        ),
        reason = "Runs on every compatible TPU in postsubmit; OSS runs only v5e in postsubmit and the others nightly.",
    ),
    shard_count = 50,
    tags = [
        "noasan",  # This test times out in asan mode.
        "nomsan",  # This test times out in msan mode.
        "notsan",  # TODO: fix the test in tsan mode.  # This test times out in tsan mode.
        "ops-test",  # Heavy ops test: see run_bazel_diff.py for details.
    ] + _OSS_GOLDEN_TAGS,
    deps = [
        ":dynamism_test_utils",
        ":op_testing",
        ":oss_utils",
        ":quantize_utils",
        "//csrc/eager:tpu_aten_kernels",
        "//shims/absl_py/flags",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

torch_tpu_py_test(
    name = "nonzero_ops_test",
    timeout = "long",
    srcs = ["ops_test.py"],
    args = [
        "--test_categories=nonzero",
        # No sample limit: nonzero's first samples are ones that no dynamic
        # kernel serves (0-d inputs and inputs with fewer than 2 nonzeros).
    ],
    compatible_accelerators = tpus(only = [
        "v5e",
        "v6e",
    ]),
    data = _GPU_GOLDENS_DATA,
    main = "ops_test.py",
    # Skip this in OSS presubmit when it's overloaded.
    nopresubmit_oss = _WHEN_OSS_PRESUBMIT_OVERLOADED,
    run_on = run_on_config(
        postsubmit = if_oss(
            [tpu_config("v5e")],
            ALL_TPUS,
        ),
        reason = "Runs on every compatible TPU in postsubmit; OSS runs only v5e in postsubmit and the others nightly.",
    ),
    shard_count = 1,  # This test has only 1 test case.
    tags = [
        "noasan",  # This test times out in asan mode.
        "nomsan",  # This test times out in msan mode.
        "notsan",  # TODO: fix the test in tsan mode.  # This test times out in tsan mode.
        "ops-test",  # Heavy ops test: see run_bazel_diff.py for details.
    ] + _OSS_GOLDEN_TAGS,
    deps = [
        ":dynamism_test_utils",
        ":op_testing",
        ":oss_utils",
        ":quantize_utils",
        "//csrc/eager:tpu_aten_kernels",
        "//shims/absl_py/flags",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

torch_tpu_py_test(
    name = "unique_ops_test",
    timeout = "long",
    srcs = ["ops_test.py"],
    args = [
        "--test_categories=unique",
        # No sample limit, so @also_run_static checks that a dynamic kernel
        # served test_unique, which sets its own sample limit.
    ],
    compatible_accelerators = tpus(only = [
        "v5e",
        "v6e",
    ]),
    data = _GPU_GOLDENS_DATA,
    main = "ops_test.py",
    # Skip this in OSS presubmit when it's overloaded.
    nopresubmit_oss = _WHEN_OSS_PRESUBMIT_OVERLOADED,
    run_on = run_on_config(
        postsubmit = if_oss(
            [tpu_config("v5e")],
            ALL_TPUS,
        ),
        reason = "Runs on every compatible TPU in postsubmit; OSS runs only v5e in postsubmit and the others nightly.",
    ),
    shard_count = 1,  # This test has only 1 test case.
    tags = [
        "noasan",  # This test times out in asan mode.
        "nomsan",  # This test times out in msan mode.
        "notsan",  # This test times out in tsan mode.
        "ops-test",  # Heavy ops test: see run_bazel_diff.py for details.
    ] + _OSS_GOLDEN_TAGS,
    deps = [
        ":dynamism_test_utils",
        ":op_testing",
        ":oss_utils",
        ":quantize_utils",
        "//csrc/eager:tpu_aten_kernels",
        "//shims/absl_py/flags",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

# Runs only the ops_test tests marked with @also_run_static with dynamic kernels disabled.
torch_tpu_py_test(
    name = "ops_test_static",
    timeout = "long",
    srcs = ["ops_test.py"],
    args = [
        "--max_samples_per_op_dtype=10",
    ],
    compatible_accelerators = tpus(only = [
        "v5e",
        "v6e",
    ]),
    data = _GPU_GOLDENS_DATA,
    env = {"TORCH_TPU_INTERNAL_USE_UNBOUNDED_DYNAMIC_KERNELS": "none"},
    main = "ops_test.py",
    nopresubmit_oss = _WHEN_OSS_PRESUBMIT_OVERLOADED,
    run_on = run_on_config(
        postsubmit = if_oss(
            [tpu_config("v5e")],
            ALL_TPUS,
        ),
        reason = "Runs on every compatible TPU in postsubmit; OSS runs only v5e in postsubmit and the others nightly.",
    ),
    shard_count = 1,  # Increase as more tests are marked with @also_run_static.
    tags = [
        "ops-test",  # Heavy ops test: see run_bazel_diff.py for details.
    ] + _OSS_GOLDEN_TAGS,
    deps = [
        ":dynamism_test_utils",
        ":op_testing",
        ":oss_utils",
        ":quantize_utils",
        "//csrc/eager:tpu_aten_kernels",
        "//shims/absl_py/flags",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

torch_tpu_py_test(
    name = "searchsorted_ops_test",
    timeout = "long",
    srcs = ["ops_test.py"],
    args = [
        "--test_categories=searchsorted",
    ] + if_oss(
        # Reduce samples to avoid timeouts in OSS.
        [_OSS_SAMPLE_LIMIT],
        # Forge has more resources, allowing a larger sample size.
        ["--max_samples_per_op_dtype=20"],
    ),
    compatible_accelerators = tpus(only = [
        "v5e",
        "v6e",
    ]),
    data = _GPU_GOLDENS_DATA,
    main = "ops_test.py",
    # Skip this in OSS presubmit when it's overloaded.
    nopresubmit_oss = _WHEN_OSS_PRESUBMIT_OVERLOADED,
    run_on = run_on_config(
        postsubmit = if_oss(
            [tpu_config("v5e")],
            ALL_TPUS,
        ),
        reason = "Runs on every compatible TPU in postsubmit; OSS runs only v5e in postsubmit and the others nightly.",
    ),
    shard_count = 1,
    tags = [
        "noasan",  # This test times out in asan mode.
        "nomsan",  # This test times out in msan mode.
        "notsan",  # TODO: fix the test in tsan mode.
        "ops-test",  # Heavy ops test: see run_bazel_diff.py for details.
    ] + _OSS_GOLDEN_TAGS,
    deps = [
        ":dynamism_test_utils",
        ":op_testing",
        ":oss_utils",
        ":quantize_utils",
        "//csrc/eager:tpu_aten_kernels",
        "//shims/absl_py/flags",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

# This target measures the compilation time for each op.
#
# TODO: Document how to update the perf data in OSS. > op_perf.txt
#
# To debug the compilation performance of a specific op (e.g. grid_sample)
# and dtype (e.g. float32):
#   1. blaze test //tests:ops_test_perf -c opt --test_sharding_strategy=disabled --test_arg=TestOps.test_grid_sample --test_arg=--dtypes=float32
#   2. Search for "module @" in the test log to find the SHLOs corresponding to
#      the op invocations.
torch_tpu_py_test(
    name = "ops_test_perf",
    timeout = "long",  # 15 minutes. The test finishes in ~5 minutes, which is the default limit.
    srcs = ["ops_test.py"],
    args = [
        # go/keep-sorted start
        "--alsologtostderr",
        "--print_op_inputs=2",
        "--test_mode=perf",
        # go/keep-sorted end
    ] + if_oss(
        # Reduce samples to avoid timeouts in OSS.
        ["--max_samples_per_op_dtype=8"],
        # Forge has more resources, allowing a larger sample size.
        ["--max_samples_per_op_dtype=10"],
    ),
    compatible_accelerators = tpus(),
    # The perf mode measures the ops on the GPU golden inputs.
    data = _GPU_GOLDENS_DATA,
    main = "ops_test.py",
    nolocal = "slow test",
    nopresubmit = "Benchmark.",
    nopresubmit_oss = "This slow test is enabled in nightly.",
    shard_count = 50,
    tags = [
        "cpu:8",  # Specify the number of CPUs for reproducible results.
        "nofastbuild",  # Measures performance.
        "requires-net:external",  # For writing remote files.
    ],
    deps = [
        ":op_testing",
        ":oss_utils",
        ":quantize_utils",
        "//csrc/eager:tpu_aten_kernels",
        "//shims/absl_py/flags",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

torch_tpu_py_test(
    name = "ops_test_dynamic",
    timeout = "long",  # Needed for asan.
    srcs = ["ops_test.py"],
    args = [
        "--check_dynamism=True",
        "--print_op_inputs=1",
        "--max_samples_per_op_dtype=1",  # No need to test many samples to catch dynamism bugs.
    ],
    compatible_accelerators = tpus(only = [
        "v5e",
        "v6e",
    ]),
    data = _GPU_GOLDENS_DATA,
    main = "ops_test.py",
    run_on = run_on_config(
        postsubmit = if_oss(
            [tpu_config("v5e")],
            ALL_TPUS,
        ),
        reason = "Runs on every compatible TPU in postsubmit; OSS runs only v5e in postsubmit and the others nightly.",
    ),
    shard_count = 50,
    tags = [
        "nomsan",  # TODO: fix the test in msan mode.
        "notsan",  # TODO: fix the test in tsan mode.
        "ops-test",  # Heavy ops test: see run_bazel_diff.py for details.
    ] + _OSS_GOLDEN_TAGS,
    deps = [
        ":dynamism_test_utils",
        ":op_testing",
        ":oss_utils",
        ":quantize_utils",
        "//csrc/eager:tpu_aten_kernels",
        "//shims/absl_py/flags",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

torch_tpu_py_test(
    name = "ops_test_dynamic_compiled",
    timeout = "long",  # Needed for asan.
    srcs = ["ops_test.py"],
    args = [
        "--check_dynamism=True",
        "--use_compiled=True",
        "--print_op_inputs=1",
        "--max_samples_per_op_dtype=1",  # No need to test many samples to catch dynamism bugs.
    ],
    compatible_accelerators = tpus(only = [
        "v5e",
        "v6e",
    ]),
    data = _GPU_GOLDENS_COMPILED_DATA,
    main = "ops_test.py",
    nopresubmit = "Dynamic compile tests are run in postsubmit to avoid overloading the presubmit.",
    run_on = run_on_config(
        postsubmit = if_oss(
            [tpu_config("v5e")],
            ALL_TPUS,
        ),
        reason = "Runs on every compatible TPU in postsubmit; OSS runs only v5e in postsubmit and the others nightly.",
    ),
    shard_count = 50,
    tags = [
        "nomsan",  # TODO: fix the test in msan mode.
        "notsan",  # TODO: fix the test in tsan mode.
        "ops-test",  # Heavy ops test: see run_bazel_diff.py for details.
    ] + _OSS_GOLDEN_TAGS,
    deps = [
        ":dynamism_test_utils",
        ":op_testing",
        ":oss_utils",
        ":quantize_utils",
        "//csrc/eager:tpu_aten_kernels",
        "//shims/absl_py/flags",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

torch_tpu_py_test(
    name = "ops_test_dynamic_compiled_grad",
    timeout = "long",
    srcs = ["ops_test.py"],
    args = [
        "--check_dynamism=True",
        "--compute_grad=True",
        "--use_compiled=True",
        "--print_op_inputs=1",
        "--max_samples_per_op_dtype=1",  # No need to test many samples to catch dynamism bugs.
    ],
    compatible_accelerators = tpus(only = [
        "v5e",
        "v6e",
    ]),
    # TODO: b/581040310 - Generate compiled-grad GPU goldens; no
    # ops_test_gpu_golden_grad_compiled dataset exists yet, so reuse eager GPU
    # grad goldens for now.
    data = _GPU_GOLDENS_GRAD_DATA,
    main = "ops_test.py",
    nopresubmit = "Dynamic compile grad tests are run in postsubmit to avoid overloading the presubmit.",
    run_on = run_on_config(
        postsubmit = if_oss(
            [tpu_config("v5e")],
            ALL_TPUS,
        ),
        reason = "Runs on every compatible TPU in postsubmit; OSS runs only v5e in postsubmit and the others nightly.",
    ),
    shard_count = 50,
    tags = [
        "nosan",  # Rely on ops_test_grad for *san coverage.
        "ops-test",  # Heavy ops test: see run_bazel_diff.py for details.
    ] + _OSS_GOLDEN_TAGS,
    deps = [
        ":dynamism_test_utils",
        ":op_testing",
        ":oss_utils",
        ":quantize_utils",
        "//csrc/eager:tpu_aten_kernels",
        "//shims/absl_py/flags",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

# Checks that TorchTPU doesn't specialize (or throw on) the symbolic dims that
# CPU keeps symbolic, which would make torch.compile recompile for every new
# input shape. The ops run on FakeTensors only, so nothing is compiled or
# executed on TPU, which makes this much cheaper than the other ops tests.
# Known failures are listed in SYMBOLIC_SHAPES_KNOWN_FAILURES in ops_test.py.
torch_tpu_py_test(
    name = "ops_test_symbolic_shapes",
    timeout = "long",
    srcs = ["ops_test.py"],
    args = [
        "--check_symbolic_shapes",
        # 5 samples per (op, variant, dtype) is enough to catch symbolic-shape
        # specialization bugs while keeping heavy foreach ops within the TSAN
        # timeout.
        "--max_samples_per_op_dtype=5",
    ],
    compatible_accelerators = tpus(only = ["v5e"]),
    data = _GPU_GOLDENS_DATA,
    main = "ops_test.py",
    shard_count = 50,
    tags = _OSS_GOLDEN_TAGS,
    deps = [
        ":op_testing",
        ":oss_utils",
        ":quantize_utils",
        "//csrc/eager:tpu_aten_kernels",
        "//shims/absl_py/flags",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

# See go/tt-devguide#updating-gpu-goldens for how to update the GPU goldens.
torch_tpu_py_test(
    name = "ops_test_gen_gpu_golden",
    srcs = ["ops_test.py"],
    args = [
        "--test_mode=gen_gpu_golden",
    ],
    main = "ops_test.py",
    nolocal = "slow test",
    notap = "slow test - only need to run on demand for updating goldens",
    platform = _GPU_GOLDEN_PLATFORM,
    # Each shard generates one golden archive slice. Keeping shard_count tied
    # to the explicit list length lets each mode (eager, grad, compiled,
    # Hopper) scale independently. Golden .gz files are excluded from GitHub
    # export and fetched from GCS in OSS builds (see oss/bazel/goldens.bzl).
    shard_count = len(_GPU_GOLDENS_BASE),
    deps = [
        ":dynamism_test_utils",
        ":op_testing",
        ":oss_utils",
        ":quantize_utils",
        "//csrc/eager:tpu_aten_kernels",
        "//shims/absl_py/flags",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

# Compiled golden generation compiles every sample via TorchInductor (~18-22
# GPU-hours across all 795 Blackwell OpInfo tests capped at 20 samples/op/dtype).
# Blaze hard-caps shard_count at 50 per test rule, so full generation splits
# across _COMPILED_GOLDEN_PARTITIONS * 50 = 200 disjoint shards (3-4 ops/shard,
# max 1 foreach op/shard), which update_gpu_goldens.py folds into the 6 pinned
# _GPU_GOLDENS_COMPILED_BASE archives.
_COMPILED_GOLDEN_PARTITIONS = 4

_COMPILED_GOLDEN_SHARD_COUNT = 50

torch_tpu_py_test(
    name = "ops_test_gen_gpu_golden_compiled",
    timeout = "eternal",
    srcs = ["ops_test.py"],
    args = [
        "--test_mode=gen_gpu_golden",
        "--use_compiled=True",
        "--max_samples_per_op_dtype=20",
    ],
    env = {
        "TORCHINDUCTOR_COMPILE_THREADS": "0",
    },
    main = "ops_test.py",
    nolocal = "slow test",
    notap = "slow test - only need to run on demand for updating goldens",
    platform = _GPU_GOLDEN_PLATFORM,
    shard_count = _COMPILED_GOLDEN_SHARD_COUNT,
    tags = [
        "cpu:4",
        "requires-mem:28g",
    ],
    deps = [
        ":dynamism_test_utils",
        ":op_testing",
        ":oss_utils",
        ":quantize_utils",
        "//csrc/eager:tpu_aten_kernels",
        "//shims/absl_py/flags",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

torch_tpu_py_test(
    name = "ops_test_gen_gpu_golden_compiled_part0",
    timeout = "eternal",
    srcs = ["ops_test.py"],
    args = [
        "--test_mode=gen_gpu_golden",
        "--use_compiled=True",
        "--max_samples_per_op_dtype=20",
        "--golden_partition=0/{}".format(_COMPILED_GOLDEN_PARTITIONS),
    ],
    env = {
        "TORCHINDUCTOR_COMPILE_THREADS": "0",
    },
    main = "ops_test.py",
    nolocal = "slow test",
    notap = "slow test - only need to run on demand for updating goldens",
    platform = _GPU_GOLDEN_PLATFORM,
    shard_count = _COMPILED_GOLDEN_SHARD_COUNT,
    tags = [
        "cpu:4",
        "requires-mem:28g",
    ],
    deps = [
        ":dynamism_test_utils",
        ":op_testing",
        ":oss_utils",
        ":quantize_utils",
        "//csrc/eager:tpu_aten_kernels",
        "//shims/absl_py/flags",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

torch_tpu_py_test(
    name = "ops_test_gen_gpu_golden_compiled_part1",
    timeout = "eternal",
    srcs = ["ops_test.py"],
    args = [
        "--test_mode=gen_gpu_golden",
        "--use_compiled=True",
        "--max_samples_per_op_dtype=20",
        "--golden_partition=1/{}".format(_COMPILED_GOLDEN_PARTITIONS),
    ],
    env = {
        "TORCHINDUCTOR_COMPILE_THREADS": "0",
    },
    main = "ops_test.py",
    nolocal = "slow test",
    notap = "slow test - only need to run on demand for updating goldens",
    platform = _GPU_GOLDEN_PLATFORM,
    shard_count = _COMPILED_GOLDEN_SHARD_COUNT,
    tags = [
        "cpu:4",
        "requires-mem:28g",
    ],
    deps = [
        ":dynamism_test_utils",
        ":op_testing",
        ":oss_utils",
        ":quantize_utils",
        "//csrc/eager:tpu_aten_kernels",
        "//shims/absl_py/flags",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

torch_tpu_py_test(
    name = "ops_test_gen_gpu_golden_compiled_part2",
    timeout = "eternal",
    srcs = ["ops_test.py"],
    args = [
        "--test_mode=gen_gpu_golden",
        "--use_compiled=True",
        "--max_samples_per_op_dtype=20",
        "--golden_partition=2/{}".format(_COMPILED_GOLDEN_PARTITIONS),
    ],
    env = {
        "TORCHINDUCTOR_COMPILE_THREADS": "0",
    },
    main = "ops_test.py",
    nolocal = "slow test",
    notap = "slow test - only need to run on demand for updating goldens",
    platform = _GPU_GOLDEN_PLATFORM,
    shard_count = _COMPILED_GOLDEN_SHARD_COUNT,
    tags = [
        "cpu:4",
        "requires-mem:28g",
    ],
    deps = [
        ":dynamism_test_utils",
        ":op_testing",
        ":oss_utils",
        ":quantize_utils",
        "//csrc/eager:tpu_aten_kernels",
        "//shims/absl_py/flags",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

torch_tpu_py_test(
    name = "ops_test_gen_gpu_golden_compiled_part3",
    timeout = "eternal",
    srcs = ["ops_test.py"],
    args = [
        "--test_mode=gen_gpu_golden",
        "--use_compiled=True",
        "--max_samples_per_op_dtype=20",
        "--golden_partition=3/{}".format(_COMPILED_GOLDEN_PARTITIONS),
    ],
    env = {
        "TORCHINDUCTOR_COMPILE_THREADS": "0",
    },
    main = "ops_test.py",
    nolocal = "slow test",
    notap = "slow test - only need to run on demand for updating goldens",
    platform = _GPU_GOLDEN_PLATFORM,
    shard_count = _COMPILED_GOLDEN_SHARD_COUNT,
    tags = [
        "cpu:4",
        "requires-mem:28g",
    ],
    deps = [
        ":dynamism_test_utils",
        ":op_testing",
        ":oss_utils",
        ":quantize_utils",
        "//csrc/eager:tpu_aten_kernels",
        "//shims/absl_py/flags",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

# Like ops_test_gen_gpu_golden_compiled, capped at 1 sample per (op, dtype) to
# quickly verify all ~795 Blackwell ATen OpInfos serialize cleanly under
# torch.compile without running the full 200-shard generation.
torch_tpu_py_test(
    name = "ops_test_gen_gpu_golden_compiled_smoke",
    timeout = "long",
    srcs = ["ops_test.py"],
    args = [
        "--test_mode=gen_gpu_golden",
        "--use_compiled=True",
        "--max_samples_per_op_dtype=1",
    ],
    env = {
        "TORCHINDUCTOR_COMPILE_THREADS": "0",
    },
    main = "ops_test.py",
    nolocal = "slow test",
    notap = "slow test - run on demand before full compiled golden refresh",
    platform = _GPU_GOLDEN_PLATFORM,
    shard_count = _COMPILED_GOLDEN_SHARD_COUNT,
    tags = [
        "cpu:4",
        "requires-mem:28g",
    ],
    deps = [
        ":dynamism_test_utils",
        ":op_testing",
        ":oss_utils",
        ":quantize_utils",
        "//csrc/eager:tpu_aten_kernels",
        "//shims/absl_py/flags",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

# Few tests record their goldens on Hopper, so one shard is enough and the
# Hopper generators are fast enough to run on TAP.
torch_tpu_py_test(
    name = "ops_test_gen_gpu_golden_hopper",
    srcs = ["ops_test.py"],
    args = [
        "--test_mode=gen_gpu_golden",
    ],
    main = "ops_test.py",
    nolocal = "slow test",
    shard_count = len(_GPU_GOLDENS_HOPPER),
    tags = [_GPU_GOLDEN_TAG_SM90],
    deps = [
        ":op_testing",
        ":oss_utils",
        ":quantize_utils",
        "//csrc/eager:tpu_aten_kernels",
        "//shims/absl_py/flags",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

# Like ops_test_gen_gpu_golden, but only generates 1 sample per (op, dtype).
# This is for quickly verifying that the logic for generating GPU goldens is
# not broken. We run this on TAP automatically, while only running the full
# ops_test_gen_gpu_golden on demand to update the goldens.
torch_tpu_py_test(
    name = "ops_test_gen_gpu_golden_smoke",
    srcs = ["ops_test.py"],
    args = [
        "--test_mode=gen_gpu_golden",
        "--max_samples_per_op_dtype=1",
    ],
    main = "ops_test.py",
    nolocal = "slow test",
    platform = _GPU_GOLDEN_PLATFORM,
    shard_count = 12,
    deps = [
        ":dynamism_test_utils",
        ":op_testing",
        ":oss_utils",
        ":quantize_utils",
        "//csrc/eager:tpu_aten_kernels",
        "//shims/absl_py/flags",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

torch_tpu_py_test(
    name = "ops_test_dump_dtype_exclusions",
    srcs = ["ops_test.py"],
    args = ["--test_mode=dump_dtype_exclusions"],
    main = "ops_test.py",
    # Keep this test unsharded. The exclusions are accumulated in a
    # per-process global, so a sharded run would dump partial results.
    shard_count = 1,
    deps = [
        ":op_testing",
        ":oss_utils",
        ":quantize_utils",
        "//csrc/eager:tpu_aten_kernels",
        "//shims/absl_py/flags",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

torch_tpu_py_library(
    name = "goldens_pin",
    srcs = ["goldens_pin.py"],
    data = ["goldens.pin"],
    visibility = ["//:__subpackages__"],
    deps = [
        "@pypi//attrs",
        "@pypi//cattrs",
    ],
)

torch_tpu_py_test(
    name = "goldens_pin_test",
    srcs = ["goldens_pin_test.py"],
    deps = [
        ":goldens_pin",
        ":seed_test_utils",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//src/torch_tpu",
        "@pypi//hypothesis",
    ],
)

torch_tpu_py_library(
    name = "test_utils",
    testonly = True,
    srcs = ["test_utils.py"],
    data = ["goldens.pin"],
    visibility = ["//:__subpackages__"],
    deps = [
        ":goldens_pin",
        "//shims/absl_py/flags",
    ],
)

torch_tpu_py_test(
    name = "test_utils_test",
    srcs = ["test_utils_test.py"],
    data = ["goldens.pin"],
    deps = [
        ":goldens_pin",
        ":seed_test_utils",
        ":test_utils",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//src/torch_tpu",
    ],
)

torch_tpu_py_test(
    name = "op_testing_test",
    srcs = ["op_testing_test.py"],
    env = {"IS_OSS": if_oss("1", "0")},
    deps = [
        ":dynamism_test_utils",
        ":goldens_pin",
        ":op_testing",
        ":ops_test_lib",
        ":oss_utils",
        ":seed_test_utils",
        ":test_utils",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:flagsaver",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//shims/torch:testing_internal",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

torch_tpu_py_test(
    name = "ops_test_gen_gpu_golden_grad",
    srcs = ["ops_test.py"],
    args = [
        "--test_mode=gen_gpu_golden",
        "--compute_grad=True",
    ],
    main = "ops_test.py",
    nolocal = "slow test",
    notap = "slow test - only need to run on demand for updating goldens",
    platform = _GPU_GOLDEN_PLATFORM,
    shard_count = len(_GPU_GOLDENS_GRAD_BASE),
    deps = [
        ":dynamism_test_utils",
        ":op_testing",
        ":oss_utils",
        ":quantize_utils",
        "//csrc/eager:tpu_aten_kernels",
        "//shims/absl_py/flags",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

torch_tpu_py_test(
    name = "ops_test_gen_gpu_golden_grad_hopper",
    srcs = ["ops_test.py"],
    args = [
        "--test_mode=gen_gpu_golden",
        "--compute_grad=True",
    ],
    main = "ops_test.py",
    nolocal = "slow test",
    shard_count = len(_GPU_GOLDENS_GRAD_HOPPER),
    tags = [_GPU_GOLDEN_TAG_SM90],
    deps = [
        ":op_testing",
        ":oss_utils",
        ":quantize_utils",
        "//csrc/eager:tpu_aten_kernels",
        "//shims/absl_py/flags",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

torch_tpu_py_test(
    name = "ops_test_gen_gpu_golden_compiled_hopper",
    srcs = ["ops_test.py"],
    args = [
        "--test_mode=gen_gpu_golden",
        "--use_compiled=True",
        "--max_samples_per_op_dtype=20",
    ],
    env = {"TORCHINDUCTOR_COMPILE_THREADS": "0"},
    main = "ops_test.py",
    nolocal = "slow test",
    shard_count = len(_GPU_GOLDENS_COMPILED_HOPPER),
    tags = [
        _GPU_GOLDEN_TAG_SM90,
        "requires-mem:16g",
    ],
    deps = [
        ":op_testing",
        ":oss_utils",
        ":quantize_utils",
        "//csrc/eager:tpu_aten_kernels",
        "//shims/absl_py/flags",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

torch_tpu_py_test(
    name = "ops_unit_test",
    timeout = "long",  # Needed for asan.
    srcs = ["ops_unit_test.py"],
    compatible_accelerators = tpus(only = [
        "v5e",
        "v6e",
    ]),
    main = "ops_unit_test.py",
    run_on = run_on_config(
        postsubmit = if_oss(
            [tpu_config("v5e")],
            ALL_TPUS,
        ),
        reason = "Runs on every compatible TPU in postsubmit; OSS runs only v5e in postsubmit and the others nightly.",
    ),
    shard_count = 50,
    tags = [
        "nomsan",  # TODO: fix the test in msan mode.
        "notsan",  # TODO: fix the test in tsan mode.
    ],
    deps = [
        ":op_testing",
        ":ops_test_data",
        ":oss_utils",
        ":quantize_utils",
        "//csrc/eager:tpu_aten_kernels",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:flagsaver",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//shims/torch:testing_internal",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal:env",
        "//src/torch_tpu/_internal/compile:compiler",
        "//src/torch_tpu/_internal/compile:flex_attention_redirect",
        "//src/torch_tpu/_internal/compile:scan",
        "//src/torch_tpu/_internal/compile:tpu_torch_compile",
        "//src/torch_tpu/_internal/dynamism",
        "//src/torch_tpu/_internal/execution_mode",
        "//src/torch_tpu/_internal/sync",
        "//src/torch_tpu/_internal/utils:test_utils",
        "@pypi//scipy",
    ],
)

torch_tpu_py_test(
    name = "sparse_dense_matmul_test",
    timeout = "long",
    srcs = ["sparse_dense_matmul_test.py"],
    # Requires SparseCore accelerator, which is not available on TPU v5e and below.
    compatible_accelerators = SPARSECORE_TPUS,
    main = "sparse_dense_matmul_test.py",
    shard_count = 4,
    deps = [
        ":op_testing",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/compile:tpu_torch_compile",
        "//src/torch_tpu/_internal/device_utils:annotations",
        "//src/torch_tpu/_internal/execution_mode",
        "@pypi//numpy",
    ],
)

torch_tpu_py_test(
    name = "sparse_gather_test",
    srcs = ["sparse_gather_test.py"],
    # Requires SparseCore accelerator, which is not available on TPU v5e and below.
    compatible_accelerators = SPARSECORE_TPUS,
    main = "sparse_gather_test.py",
    deps = [
        ":op_testing",
        ":seed_test_utils",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "@pypi//numpy",
    ],
)

torch_tpu_py_test(
    name = "sparse_iota_test",
    srcs = ["sparse_iota_test.py"],
    # Requires SparseCore accelerator, which is not available on TPU v5e and below.
    compatible_accelerators = SPARSECORE_TPUS,
    main = "sparse_iota_test.py",
    deps = [
        ":op_testing",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "@pypi//numpy",
    ],
)

torch_tpu_py_test(
    name = "sparse_map_row_test",
    srcs = ["sparse_map_row_test.py"],
    # Requires SparseCore accelerator, which is not available on TPU v5e and below.
    compatible_accelerators = SPARSECORE_TPUS,
    main = "sparse_map_row_test.py",
    deps = [
        ":op_testing",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/compile:tpu_torch_compile",
        "//src/torch_tpu/_internal/export",
    ],
)

torch_tpu_py_test(
    name = "sparse_dense_matmul_stacking_ops_test",
    srcs = ["sparse_dense_matmul_stacking_ops_test.py"],
    # Requires SparseCore accelerator, which is not available on TPU v5e and below.
    compatible_accelerators = SPARSECORE_TPUS,
    main = "sparse_dense_matmul_stacking_ops_test.py",
    deps = [
        ":op_testing",
        ":oss_utils",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
    ],
)

torch_tpu_py_test(
    name = "eager_device_assignment_test",
    srcs = ["eager_device_assignment_test.py"],
    main = "eager_device_assignment_test.py",
    deps = [
        ":seed_test_utils",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
    ],
)

# Tests the tier-3 compilation cache.
torch_tpu_py_test(
    name = "ops_unit_test_tier3_cache",
    timeout = "long",  # Needed for asan.
    srcs = ["ops_unit_test.py"],
    # Numeric divergence in scaled_mm on TPU v7.
    compatible_accelerators = tpus(exclude = ["v7"]),
    env = {
        "TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT": "/tmp/my_cache",
    },
    main = "ops_unit_test.py",
    shard_count = 50,
    tags = [
        # Runs in the .opt presubmit. The cache code has no
        # compilation-mode-specific logic, and :ops_unit_test already runs
        # ops_unit_test.py in fastbuild and ASAN.
        "nofastbuild",
        "nomsan",  # TODO: fix the test in msan mode.
        "notsan",  # TODO: fix the test in tsan mode.
    ],
    deps = [
        ":op_testing",
        ":ops_test_data",
        ":oss_utils",
        ":quantize_utils",
        "//csrc/eager:tpu_aten_kernels",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:flagsaver",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//shims/torch:testing_internal",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal:env",
        "//src/torch_tpu/_internal/compile:compiler",
        "//src/torch_tpu/_internal/compile:flex_attention_redirect",
        "//src/torch_tpu/_internal/compile:scan",
        "//src/torch_tpu/_internal/compile:tpu_torch_compile",
        "//src/torch_tpu/_internal/dynamism",
        "//src/torch_tpu/_internal/execution_mode",
        "//src/torch_tpu/_internal/sync",
        "//src/torch_tpu/_internal/utils:test_utils",
        "@pypi//scipy",
    ],
)

torch_tpu_py_test(
    name = "compiler_option_test",
    srcs = ["compiler_option_test.py"],
    compatible_accelerators = tpus(),
    main = "compiler_option_test.py",
    run_on = if_oss(run_on_config(
        presubmit = [tpu_config("v7x")],
        reason = "Load balancing",
    )),
    deps = [
        ":op_testing",
        "//csrc/eager:tpu_aten_kernels",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/compiler_options",
        "//src/torch_tpu/_internal/compiler_options:compiler_options_impl",  # buildcleaner: keep
    ],
)

torch_tpu_py_test(
    name = "index_put_op_test",
    srcs = ["index_put_op_unit_test.py"],
    compatible_accelerators = tpus(),
    main = "index_put_op_unit_test.py",
    run_on = if_oss(run_on_config(
        presubmit = [tpu_config("v7x")],
        reason = "Load balancing",
    )),
    shard_count = 20,
    deps = [
        ":op_testing",
        "//csrc/eager:tpu_aten_kernels",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/utils",
    ],
)

torch_tpu_py_test(
    name = "fused_adam_test",
    srcs = ["fused_adam_test.py"],
    compatible_accelerators = tpus(),
    deps = [
        ":op_testing",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
    ],
)

torch_tpu_py_test(
    name = "fused_adamw_test",
    srcs = ["fused_adamw_test.py"],
    compatible_accelerators = tpus(),
    deps = [
        ":op_testing",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/compile",
    ],
)

torch_tpu_py_test(
    name = "nn_test",
    srcs = ["nn_test.py"],
    compatible_accelerators = tpus(),
    tags = [
        "notsan",  # TODO: fix the test in tsan mode.
    ],
    deps = [
        ":seed_test_utils",
        "//csrc/eager:tpu_aten_kernels",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//shims/torch:testing_internal",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/utils:test_utils",
        "@pypi//numpy",
    ],
)

torch_tpu_py_test(
    name = "tensor_test",
    srcs = ["tensor_test.py"],
    compatible_accelerators = tpus(),
    run_on = if_oss(run_on_config(
        presubmit = [tpu_config("v7x")],
        reason = "Load balancing",
    )),
    tags = [
        "nomsan",  # TODO: fix the test in msan mode.
    ],
    deps = [
        ":seed_test_utils",
        "//csrc/eager:tpu_aten_kernels",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//shims/torch:testing_internal",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/utils",
        "//src/torch_tpu/_internal/utils:test_utils",
        "@pypi//numpy",
    ],
)

torch_tpu_py_test(
    name = "jagged_tensor_test",
    srcs = ["jagged_tensor_test.py"],
    compatible_accelerators = tpus(),
    run_on = if_oss(run_on_config(
        presubmit = [tpu_config("v7x")],
        reason = "Load balancing",
    )),
    tags = [
        "nomsan",  # TODO: fix the test in msan mode.
    ],
    deps = [
        ":seed_test_utils",
        "//csrc/eager:tpu_aten_kernels",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/utils:annotations",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

torch_tpu_py_test(
    name = "fp4_test",
    srcs = ["fp4_test.py"],
    compatible_accelerators = tpus(),
    deps = [
        ":quantize_utils",
        ":seed_test_utils",
        "//csrc/eager:tpu_aten_kernels",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

torch_tpu_py_library(
    name = "error_testing",
    testonly = True,
    srcs = ["error_testing.py"],
    visibility = ["//:__subpackages__"],
    deps = [
        ":oss_utils",
        ":seed_test_utils",
        "//csrc/eager:tpu_aten_kernels",
        "//shims/absl_py/flags",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu/_internal:testing",
        "//src/torch_tpu/_internal/distributed:multiprocessing",  # build_cleaner: keep
    ],
)

torch_tpu_py_test(
    name = "error_testing_test",
    srcs = ["error_testing_test.py"],
    args = [
        "--test_mode=cpu",
    ],
    tags = [
    ],
    deps = [
        ":error_testing",
        ":oss_utils",
        ":seed_test_utils",
        "//shims/absl_py/flags",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:flagsaver",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
    ],
)

torch_tpu_py_test(
    name = "errors_test_tpu",
    srcs = ["errors_test.py"],
    args = [
        "--test_mode=tpu",
    ],
    compatible_accelerators = tpus(),
    env = {
        "TORCH_SHOW_CPP_STACKTRACES": "0",
        "TORCH_TPU_ENABLE_DEBUG_CHECKS": "1",
    },
    main = "errors_test.py",
    shard_count = 4,
    tags = [
        "nosan",  # *san builds are low-value for error tests.
    ],
    deps = [
        ":error_testing",
        ":oss_utils",
        "//csrc/eager:tpu_aten_kernels",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/compile:tpu_torch_compile",  # build_cleaner: keep
        "//src/torch_tpu/_internal/device:_device_ops_backend",
        "//src/torch_tpu/_internal/distributed:multiprocessing",
        "//src/torch_tpu/_internal/pallas:tpu_torch_pallas",  # build_cleaner: keep
        "//src/torch_tpu/_internal/utils",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

torch_tpu_py_test(
    name = "tpu_errors_test",
    srcs = ["tpu_errors_test.py"],
    args = [
        "--test_mode=tpu",
    ],
    compatible_accelerators = tpus(),
    env = {
        "TORCH_SHOW_CPP_STACKTRACES": "0",
        "TORCH_TPU_ENABLE_DEBUG_CHECKS": "1",
        "TORCH_TPU_INTERNAL_BLOCK_ON_STREAM_EXIT": "0",
    },
    main = "tpu_errors_test.py",
    shard_count = 2,
    tags = [
        "nosan",  # *san builds are low-value for error tests.
    ] + if_oss(
        # TODO: b/567928058 - test_mm_with_oom_result fails on the RBE v5e
        # workers, so run it on the self-hosted runners until that's fixed.
        ["no-remote-exec"],
        [],
    ),
    deps = [
        ":error_testing",
        "//csrc/eager:tpu_aten_kernels",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal:env",
        "//src/torch_tpu/_internal:env_utils",
        "//src/torch_tpu/_internal:testing",
        "//src/torch_tpu/_internal/batch_transfer",
        "//src/torch_tpu/_internal/compile:compiler",
        "//src/torch_tpu/_internal/compile:flex_attention",
        "//src/torch_tpu/_internal/compile:split_compiler",
        "//src/torch_tpu/_internal/compile:torch_tpu_compiled_executable",
        "//src/torch_tpu/_internal/compile:tpu_torch_compile",
        "//src/torch_tpu/_internal/compile:trace_context",
        "//src/torch_tpu/_internal/device:_device_ops_backend",
        "//src/torch_tpu/_internal/distributed",
        "//src/torch_tpu/_internal/distributed:device_utils",
        "//src/torch_tpu/_internal/distributed:gpu_env",
        "//src/torch_tpu/_internal/distributed:largest_common_spanning_subgraph",
        "//src/torch_tpu/_internal/distributed:multiprocessing",
        "//src/torch_tpu/_internal/distributed:spmd_util",
        "//src/torch_tpu/_internal/dynamism",
        "//src/torch_tpu/_internal/execution_mode",
        "//src/torch_tpu/_internal/export",
        "//src/torch_tpu/_internal/pallas",
        "//src/torch_tpu/_internal/pallas:tpu_torch_pallas",  # build_cleaner: keep
        "//src/torch_tpu/_internal/sync",
        "//src/torch_tpu/_internal/utils:hardware",
        "//src/torch_tpu/_internal/utils:test_utils",
        "//tests/distributed:distributed_utils",
    ],
)

# Collects error coverage stats without verifying the error messages.
torch_tpu_py_test(
    name = "errors_test_cov",
    srcs = ["errors_test.py"],
    args = [
        "--test_mode=cov",
    ],
    compatible_accelerators = tpus(),
    env = TEST_COV_ENV,
    main = "errors_test.py",
    notap = "Run as a data dep by :error_coverage_test.",
    tags = [
        "nosan",  # *san builds are low-value for error tests.
    ],
    visibility = ["//:__subpackages__"],
    deps = [
        ":error_testing",
        ":oss_utils",
        "//csrc/eager:tpu_aten_kernels",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/compile:tpu_torch_compile",  # build_cleaner: keep
        "//src/torch_tpu/_internal/device:_device_ops_backend",
        "//src/torch_tpu/_internal/distributed:multiprocessing",
        "//src/torch_tpu/_internal/pallas:tpu_torch_pallas",  # build_cleaner: keep
        "//src/torch_tpu/_internal/utils",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

# Collects error coverage stats without verifying the error messages.
torch_tpu_py_test(
    name = "tpu_errors_test_cov",
    srcs = ["tpu_errors_test.py"],
    args = [
        "--test_mode=cov",
    ],
    compatible_accelerators = tpus(),
    env = TEST_COV_ENV,
    main = "tpu_errors_test.py",
    notap = "Run as a data dep by :error_coverage_test.",
    tags = [
        "nosan",  # *san builds are low-value for error tests.
    ],
    visibility = ["//:__subpackages__"],
    deps = [
        ":error_testing",
        "//csrc/eager:tpu_aten_kernels",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal:env",
        "//src/torch_tpu/_internal:env_utils",
        "//src/torch_tpu/_internal:testing",
        "//src/torch_tpu/_internal/batch_transfer",
        "//src/torch_tpu/_internal/compile:compiler",
        "//src/torch_tpu/_internal/compile:flex_attention",
        "//src/torch_tpu/_internal/compile:split_compiler",
        "//src/torch_tpu/_internal/compile:torch_tpu_compiled_executable",
        "//src/torch_tpu/_internal/compile:tpu_torch_compile",
        "//src/torch_tpu/_internal/compile:trace_context",
        "//src/torch_tpu/_internal/device:_device_ops_backend",
        "//src/torch_tpu/_internal/distributed",
        "//src/torch_tpu/_internal/distributed:device_utils",
        "//src/torch_tpu/_internal/distributed:gpu_env",
        "//src/torch_tpu/_internal/distributed:largest_common_spanning_subgraph",
        "//src/torch_tpu/_internal/distributed:multiprocessing",
        "//src/torch_tpu/_internal/distributed:spmd_util",
        "//src/torch_tpu/_internal/dynamism",
        "//src/torch_tpu/_internal/execution_mode",
        "//src/torch_tpu/_internal/export",
        "//src/torch_tpu/_internal/pallas",
        "//src/torch_tpu/_internal/pallas:tpu_torch_pallas",  # build_cleaner: keep
        "//src/torch_tpu/_internal/sync",
        "//src/torch_tpu/_internal/utils:hardware",
        "//src/torch_tpu/_internal/utils:test_utils",
        "//tests/distributed:distributed_utils",
    ],
)

torch_tpu_py_test(
    name = "errors_test_gpu",
    # CUDA_LAUNCH_BLOCKING=1 runs ops synchronously, requiring long timeout to complete.
    timeout = "long",
    srcs = ["errors_test.py"],
    args = ["--test_mode=gpu"],
    env = {
        # Force synchronous CUDA kernel launches so device-side errors trigger
        # immediately at the exact Python op call instead of asynchronously.
        "CUDA_LAUNCH_BLOCKING": "1",
        "TORCH_SHOW_CPP_STACKTRACES": "0",
    },
    main = "errors_test.py",
    nolocal = "Skipping in local runs by default as it requires --config=cuda.",
    notest_oss = True,  # NOTEST_OSS_OK=Low value in maintaining for both internal and OSS and they run different versions of PyTorch.
    # 16 shards keep synchronous CUDA execution well under the 900s long timeout on slower GPU workers.
    shard_count = 16,
    tags = [
        "nosan",  # *san builds are low-value for error tests.
        "nozapfhahn",  # Requires --config=cuda; excluded from Zapfhahn coverage.
        _REQUIRES_GPU_FOR_NON_OPS_TEST,
        "wheel_test_excluded",
    ],
    deps = [
        ":error_testing",
        ":oss_utils",
        "//csrc/eager:tpu_aten_kernels",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/compile:tpu_torch_compile",  # build_cleaner: keep
        "//src/torch_tpu/_internal/device:_device_ops_backend",
        "//src/torch_tpu/_internal/distributed:multiprocessing",
        "//src/torch_tpu/_internal/pallas:tpu_torch_pallas",  # build_cleaner: keep
        "//src/torch_tpu/_internal/utils",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

torch_tpu_py_test(
    name = "errors_cpp_context_test",
    srcs = ["errors_cpp_context_test.py"],
    compatible_accelerators = tpus(),
    deps = [
        ":seed_test_utils",
        "//csrc/eager:tpu_aten_kernels",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
    ],
)

torch_tpu_py_test(
    name = "booleans_test",
    srcs = ["booleans_test.py"],
    compatible_accelerators = tpus(),
    run_on = if_oss(run_on_config(
        presubmit = [tpu_config("v7x")],
        reason = "Load balancing",
    )),
    deps = [
        ":seed_test_utils",
        "//csrc/eager:tpu_aten_kernels",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
    ],
)

torch_tpu_py_test(
    name = "backwards_test",
    srcs = ["backwards_test.py"],
    compatible_accelerators = tpus(),
    tags = [
        "notsan",  # TODO: fix the test in tsan mode.
    ],
    deps = [
        ":seed_test_utils",
        "//csrc/eager:tpu_aten_kernels",
        "//shims/absl_py/flags",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

torch_tpu_py_test(
    name = "untyped_storage_test",
    srcs = ["untyped_storage_test.py"],
    compatible_accelerators = tpus(),
    run_on = if_oss(run_on_config(
        presubmit = [tpu_config("v7x")],
        reason = "Load balancing",
    )),
    deps = [
        ":seed_test_utils",
        "//csrc/eager:tpu_aten_kernels",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

torch_tpu_py_test(
    name = "view_test",
    srcs = ["view_test.py"],
    compatible_accelerators = tpus(),
    deps = [
        ":seed_test_utils",
        "//csrc/eager:tpu_aten_kernels",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/compile",
        "//src/torch_tpu/_internal/execution_mode",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

torch_tpu_py_test(
    name = "zero_size_test",
    srcs = ["zero_size_test.py"],
    compatible_accelerators = tpus(),
    run_on = if_oss(run_on_config(
        presubmit = [tpu_config("v7x")],
        reason = "Load balancing",
    )),
    deps = [
        ":seed_test_utils",
        "//csrc/eager:tpu_aten_kernels",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
    ],
)

torch_tpu_py_test(
    name = "graph_test",
    srcs = ["graph_test.py"],
    compatible_accelerators = tpus(),
    main = "graph_test.py",
    deps = [
        ":seed_test_utils",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/compile:compiler",
        "//src/torch_tpu/_internal/device:_device_ops_backend",
        "//src/torch_tpu/_internal/device_utils:annotations",
        "//src/torch_tpu/_internal/dynamism",
        "//src/torch_tpu/_internal/execution_mode",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

torch_tpu_py_test(
    name = "graph_cuda_ref_test",
    srcs = ["graph_cuda_ref_test.py"],
    args = ["--backend=tpu"],
    compatible_accelerators = tpus(),
    main = "graph_cuda_ref_test.py",
    deps = [
        "//shims/absl_py/flags",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
    ],
)

torch_tpu_py_test(
    name = "graph_cuda_ref_test_cuda",
    srcs = ["graph_cuda_ref_test.py"],
    args = ["--backend=gpu"],
    # Loading TorchTPU would make TPU the accelerator instead of CUDA.
    autoload = False,
    main = "graph_cuda_ref_test.py",
    nolocal = "Skipping in local runs by default as it requires --config=cuda.",
    tags = [
        "nozapfhahn",  # Requires --config=cuda; excluded from Zapfhahn coverage.
        _REQUIRES_GPU_FOR_NON_OPS_TEST,
    ],
    deps = [
        "//shims/absl_py/flags",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
    ],
)

torch_tpu_py_test(
    name = "rng_test",
    srcs = ["rng_test.py"],
    compatible_accelerators = tpus(),
    main = "rng_test.py",
    deps = [
        ":seed_test_utils",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/compile:tpu_torch_compile",
        "//src/torch_tpu/_internal/device:_device_ops_backend",
        "//src/torch_tpu/_internal/device_utils:annotations",
        "//src/torch_tpu/_internal/execution_mode",
        "//src/torch_tpu/_internal/utils:annotations",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

torch_tpu_py_test(
    name = "rng_cuda_ref_test",
    srcs = ["rng_cuda_ref_test.py"],
    args = ["--backend=tpu"],
    compatible_accelerators = tpus(),
    main = "rng_cuda_ref_test.py",
    deps = [
        ":accelerator_test_utils",
        ":oss_utils",
        ":seed_test_utils",
        "//shims/absl_py/flags",
        "//shims/absl_py/logging",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/utils:annotations",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

torch_tpu_py_test(
    name = "rng_cuda_ref_test_cuda",
    srcs = ["rng_cuda_ref_test.py"],
    args = ["--backend=gpu"],
    main = "rng_cuda_ref_test.py",
    nolocal = "Skipping in local runs by default as it requires --config=cuda.",
    tags = [
        "nozapfhahn",  # Requires --config=cuda; excluded from Zapfhahn coverage.
        # Requires compute capability >= 7.0 for Triton / torch.compile.
        _REQUIRES_GPU_FOR_NON_OPS_TEST,
    ],
    deps = [
        ":accelerator_test_utils",
        ":oss_utils",
        ":seed_test_utils",
        "//shims/absl_py/flags",
        "//shims/absl_py/logging",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/utils:annotations",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

torch_tpu_py_test(
    name = "rng_multi_device_test",
    srcs = ["rng_multi_device_test.py"],
    args = ["--backend=tpu"],
    compatible_accelerators = tpus(min_chips = 4),
    main = "rng_multi_device_test.py",
    deps = [
        ":accelerator_test_utils",
        ":seed_test_utils",
        "//shims/absl_py/flags",
        "//shims/absl_py/logging",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/utils:annotations",
    ],
)

torch_tpu_py_test(
    name = "rng_multi_device_test_cuda",
    srcs = ["rng_multi_device_test.py"],
    args = ["--backend=gpu"],
    main = "rng_multi_device_test.py",
    nolocal = "Skipping in local runs by default as it requires --config=cuda.",
    tags = [
        "nozapfhahn",  # Requires --config=cuda; excluded from Zapfhahn coverage.
        # Requires 2 devices for multi-device tests.
        "requires-gpu-sm90-full:2",
    ],
    deps = [
        ":accelerator_test_utils",
        ":seed_test_utils",
        "//shims/absl_py/flags",
        "//shims/absl_py/logging",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/utils:annotations",
    ],
)

# Multi-process CUDA reference test kept separate because TPU PJRT locks
# devices, requiring worker spawning from an uninitialized parent runner.
torch_tpu_py_test(
    name = "rng_multiprocess_test",
    srcs = ["rng_multiprocess_test.py"],
    args = ["--backend=tpu"],
    compatible_accelerators = tpus(min_chips = 4),
    main = "rng_multiprocess_test.py",
    tags = [
        # Spawning 8 PyTorch processes in *san exceeds Forge's 28GB container
        # memory limit; this is an infra constraint rather than a code defect.
        "noasan",  # See comment above.
        "nomsan",  # See comment above.
        "notsan",  # See comment above.
    ],
    deps = [
        ":accelerator_test_utils",
        ":seed_test_utils",
        "//shims/absl_py/flags",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/distributed:multiprocessing",
        "//src/torch_tpu/_internal/utils:annotations",
        "//tests/distributed:distributed_utils",
    ],
)

torch_tpu_py_test(
    name = "rng_multiprocess_test_cuda",
    srcs = ["rng_multiprocess_test.py"],
    args = ["--backend=gpu"],
    main = "rng_multiprocess_test.py",
    nolocal = "Skipping in local runs by default as it requires --config=cuda.",
    tags = [
        "nozapfhahn",  # Requires --config=cuda; excluded from Zapfhahn coverage.
        # Requires compute capability >= 7.0 for Triton / torch.compile.
        # Requires 2 devices for multi-device tests.
        # Multi-device sm80 is not available on Forge.
        "requires-gpu-sm90-full:2",
    ],
    deps = [
        ":accelerator_test_utils",
        ":seed_test_utils",
        "//shims/absl_py/flags",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/distributed:multiprocessing",
        "//src/torch_tpu/_internal/utils:annotations",
        "//tests/distributed:distributed_utils",
    ],
)

torch_tpu_py_test(
    name = "accelerator_api_test",
    srcs = ["accelerator_api_test.py"],
    compatible_accelerators = tpus(min_chips = 8),
    main = "accelerator_api_test.py",
    deps = [
        ":seed_test_utils",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/device:_device_ops_backend",
        "//src/torch_tpu/_internal/execution_mode",
        "//src/torch_tpu/_internal/sync",
        "//src/torch_tpu/_internal/utils",
        "//src/torch_tpu/_internal/utils:annotations",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

torch_tpu_py_test(
    name = "synchronize_test",
    srcs = ["synchronize_test.py"],
    compatible_accelerators = tpus(),
    main = "synchronize_test.py",
    deps = [
        ":seed_test_utils",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/execution_mode",
        "//src/torch_tpu/_internal/sync",
        "//src/torch_tpu/_internal/utils:annotations",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

torch_tpu_py_test(
    name = "internal_sync_test",
    srcs = ["internal_sync_test.py"],
    compatible_accelerators = tpus(),
    main = "internal_sync_test.py",
    deps = [
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/execution_mode",
        "//src/torch_tpu/_internal/sync",
    ],
)

torch_tpu_py_test(
    name = "set_test",
    srcs = ["set_test.py"],
    compatible_accelerators = tpus(),
    main = "set_test.py",
    run_on = if_oss(run_on_config(
        presubmit = [tpu_config("v7x")],
        reason = "Load balancing",
    )),
    deps = [
        ":seed_test_utils",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

torch_tpu_py_test(
    name = "execution_mode_test",
    srcs = ["execution_mode_test.py"],
    compatible_accelerators = tpus(),
    main = "execution_mode_test.py",
    deps = [
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/execution_mode",
    ],
)

torch_tpu_py_test(
    name = "inplace_buffer_donation_test",
    size = "medium",
    srcs = ["inplace_buffer_donation_test.py"],
    compatible_accelerators = tpus(),
    main = "inplace_buffer_donation_test.py",
    shard_count = 4,
    deps = [
        ":seed_test_utils",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/execution_mode",
        "//src/torch_tpu/_internal/sync",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

torch_tpu_py_test(
    name = "adamw_test",
    srcs = ["adamw_test.py"],
    compatible_accelerators = tpus(),
    main = "adamw_test.py",
    deps = [
        ":seed_test_utils",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal:testing",
        "//src/torch_tpu/_internal/compile",
        "//src/torch_tpu/_internal/optim",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

torch_tpu_py_test(
    name = "patch_test",
    srcs = ["patch_test.py"],
    compatible_accelerators = tpus(),
    main = "patch_test.py",
    deps = [
        ":seed_test_utils",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal:testing",
        "//src/torch_tpu/_internal/compile",
        "//src/torch_tpu/_internal/optim",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

torch_tpu_py_test(
    name = "dynamism_test",
    srcs = ["dynamism_test.py"],
    compatible_accelerators = tpus(),
    main = "dynamism_test.py",
    shard_count = 4,
    deps = [
        ":op_testing",
        ":seed_test_utils",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/dynamism",
        "//src/torch_tpu/_internal/execution_mode",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

# Checks that the precompiled unbounded dynamic kernels, including the opt-in
# ones, serve the ops of dynamic_ops_test.py.
torch_tpu_py_test(
    name = "dynamic_ops_test",
    srcs = ["dynamic_ops_test.py"],
    compatible_accelerators = tpus(only = [
        "v5e",
        "v6e",
    ]),
    env = {"TORCH_TPU_INTERNAL_USE_UNBOUNDED_DYNAMIC_KERNELS": "all"},
    main = "dynamic_ops_test.py",
    run_on = run_on_config(
        postsubmit = if_oss(
            [tpu_config("v5e")],
            ALL_TPUS,
        ),
        reason = "Runs on every compatible TPU in postsubmit; OSS runs only v5e in postsubmit and the others nightly.",
    ),
    shard_count = 16,
    deps = [
        ":op_testing",
        ":oss_utils",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/compile:tpu_torch_compile",
        "//src/torch_tpu/_internal/utils",
    ],
)

# Tests ops on their static kernels. The precompiled unbounded dynamic kernels
# serve the ops they support by default, and the runtime reads
# TORCH_TPU_INTERNAL_USE_UNBOUNDED_DYNAMIC_KERNELS once per process, so these
# tests need their own target with it disabled.
torch_tpu_py_test(
    name = "ops_unit_test_static",
    srcs = ["ops_unit_test_static.py"],
    compatible_accelerators = tpus(only = [
        "v5e",
        "v6e",
    ]),
    env = {"TORCH_TPU_INTERNAL_USE_UNBOUNDED_DYNAMIC_KERNELS": "none"},
    main = "ops_unit_test_static.py",
    run_on = run_on_config(
        postsubmit = if_oss(
            [tpu_config("v5e")],
            ALL_TPUS,
        ),
        reason = "Runs on every compatible TPU in postsubmit; OSS runs only v5e in postsubmit and the others nightly.",
    ),
    deps = [
        ":op_testing",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

torch_tpu_py_test(
    name = "compilation_cache_stress_test",
    srcs = ["compilation_cache_stress_test.py"],
    compatible_accelerators = tpus(),
    deps = [
        ":seed_test_utils",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/compile:tpu_torch_compile",
    ],
)

torch_tpu_py_test(
    name = "rng_stress_test",
    srcs = ["rng_stress_test.py"],
    compatible_accelerators = tpus(),
    shard_count = 4,
    deps = [
        ":seed_test_utils",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/utils:annotations",
    ],
)

torch_tpu_py_test(
    name = "dynamism_model_test",
    srcs = ["dynamism_model_test.py"],
    compatible_accelerators = tpus(),
    main = "dynamism_model_test.py",
    tags = [
        "notsan",  # TODO(b/584628465): fix the MarkDynamic data race.
    ],
    deps = [
        ":seed_test_utils",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/dynamism",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

torch_tpu_py_test(
    name = "precision_test",
    srcs = ["precision_test.py"],
    compatible_accelerators = tpus(),
    main = "precision_test.py",
    run_on = if_oss(run_on_config(
        presubmit = [tpu_config("v7x")],
        reason = "Load balancing",
    )),
    deps = [
        ":seed_test_utils",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/precision",
        "//src/torch_tpu/_internal/precision:precision_impl",  # buildcleaner: keep
        "//src/torch_tpu/_internal/utils",
    ],
)

torch_tpu_py_test(
    name = "eager_debug_test",
    srcs = ["eager_debug_test.py"],
    compatible_accelerators = tpus(),
    deps = [
        ":seed_test_utils",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/execution_mode",
    ],
)

torch_tpu_py_test(
    name = "async_transfer_test",
    srcs = ["async_transfer_test.py"],
    compatible_accelerators = tpus(),
    main = "async_transfer_test.py",
    deps = [
        ":seed_test_utils",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/execution_mode",
        "//src/torch_tpu/_internal/sync",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

torch_tpu_py_test(
    name = "experimental_collectives_test",
    srcs = ["experimental_collectives_test.py"],
    deps = [
        ":seed_test_utils",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
    ],
)

torch_tpu_py_test(
    name = "optimization_barrier_meta_test",
    srcs = ["optimization_barrier_meta_test.py"],
    deps = [
        ":seed_test_utils",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

torch_tpu_py_test(
    name = "autoload_test_tpu",
    srcs = ["autoload_tpu_test.py"],
    compatible_accelerators = tpus(),
    main = "autoload_tpu_test.py",
    deps = [
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
    ],
)

torch_tpu_py_test(
    name = "import_test",
    size = "medium",
    srcs = ["import_test.py"],
    main = "import_test.py",
    shard_count = 5,
    tags = [],
    deps = [
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/distributed:multiprocessing",
        "//tests/api:wheel_py_targets",  # build_cleaner: keep
    ],
)

torch_tpu_py_test(
    name = "tracebacks_precedence_test",
    srcs = ["tracebacks_precedence_test.py"],
    # The flag is memoized on first use, so it's set on the command line rather
    # than at runtime.
    args = ["--torch_tpu_internal_mlir_tracebacks=true"],
    compatible_accelerators = tpus(),
    # In OSS, C++ flags can't be passed to Python tests on the command line.
    notest_oss = True,  # NOTEST_OSS_OK=The tested flag is only meant for Google internal use, and thus doesn't need to work in OSS.
    deps = [
        ":seed_test_utils",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/export",
    ],
)

torch_tpu_py_test(
    name = "amp_test",
    srcs = ["amp_test.py"],
    compatible_accelerators = tpus(),
    deps = [
        ":seed_test_utils",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//src/torch_tpu",  # build_cleaner: keep
        "//src/torch_tpu/_internal/compile:tpu_torch_compile",
        "//src/torch_tpu/_internal/execution_mode",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

torch_tpu_py_test(
    name = "tpu_backend_config_test",
    srcs = ["tpu_backend_config_test.py"],
    compatible_accelerators = tpus(),
    # To exercise global APIs that are meant to be set once, keep `shard_count` identical to
    # the number of test cases so that each process runs exactly one test case.
    # TODO: b/517257494 - write test properly to run one test case per process without
    # relying on shard count.
    shard_count = 2,
    strict = True,
    deps = [
        ":seed_test_utils",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//src/torch_tpu",  # build_cleaner: keep
        "//src/torch_tpu/_internal/execution_mode",
    ],
)

test_suite(
    name = "autoload_tests",
    tests = [
        "autoload_test_tpu",
    ],
)

torch_tpu_py_test(
    name = "tracing_test_tpu",
    srcs = ["tracing_test.py"],
    compatible_accelerators = tpus(),
    main = "tracing_test.py",
    deps = [
        ":seed_test_utils",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/dynamism",
        "//src/torch_tpu/_internal/execution_mode",
        "//src/torch_tpu/_internal/tracing",
    ],
)

test_suite(
    name = "tracing_tests",
    tests = [
        "tracing_test_tpu",
    ],
)

torch_tpu_py_test(
    name = "batch_transfer_test",
    srcs = ["batch_transfer_test.py"],
    compatible_accelerators = tpus(),
    deps = [
        ":seed_test_utils",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/batch_transfer",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

torch_tpu_py_library(
    name = "native_functions_data",
    testonly = True,
    srcs = ["native_functions_data.py"],
    visibility = ["//:__subpackages__"],
)

torch_tpu_py_test(
    name = "native_functions_test",
    srcs = ["native_functions_test.py"],
    data = if_oss(
        [],
        ["//shims/torch:aten/src/ATen/RegistrationDeclarations.h"],
    ),
    deps = [
        ":native_functions_data",
        ":seed_test_utils",
        "//csrc/eager:tpu_aten_kernels",
        "//shims/absl_py:app",
        "//shims/absl_py/flags",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "@rules_python//python/runfiles",  # build_cleaner: keep
    ],
)

# Test for ensure pytorch example works with torch_tpu. It functions as an integration test and as a
# documentation regression test. Tests downloading the raw PyTorch examples tree from GitHub.
# Therefore, this test is OSS only.
torch_tpu_oss_torch_example(
    name = "run_upstream_example_regression_tpu",
    torch_example_main = "regression/main.py",
)

# Test for ensure pytorch example works with torch_tpu. It functions as an integration test and as a
# documentation regression test. Tests downloading the raw PyTorch examples tree from GitHub.
# Therefore, this test is OSS only.
torch_tpu_oss_torch_example(
    name = "run_upstream_example_fx_invert_tpu",
    torch_example_main = "fx/invert.py",
)

# Test for ensure pytorch example works with torch_tpu. It functions as an integration test and as a
# documentation regression test. Tests downloading the raw PyTorch examples tree from GitHub.
# Therefore, this test is OSS only.
torch_tpu_oss_torch_example(
    name = "run_upstream_example_fx_module_tracer_tpu",
    torch_example_main = "fx/module_tracer.py",
)

# TODO(b/543942649): Improve pytorch GAT example to of taking in datasets as an argument.
torch_tpu_oss_torch_example(
    name = "run_upstream_example_gat_tpu",
    torch_example_args = "--dry-run",
    torch_example_main = "gat/main.py",
    deps = DEFAULT_TORCH_EXAMPLE_DEPS + [
        "@pypi//numpy",
        "@pypi//requests",
    ],
)

# Test to ensure pytorch example works with torch_tpu. It functions as an integration test and as a
# documentation regression test. Tests downloading the raw PyTorch examples tree from GitHub.
# Therefore, this test is OSS only.
torch_tpu_oss_torch_example(
    name = "run_upstream_example_dcgan_tpu",
    torch_example_args = "--dataset=fake --dry-run --accel --batchSize=4 --workers=0",
    torch_example_main = "dcgan/main.py",
)

# Test to ensure pytorch example works with torch_tpu. It functions as an integration test and as a
# documentation regression test. Tests downloading the raw PyTorch examples tree from GitHub.
# Therefore, this test is OSS only.
torch_tpu_oss_torch_example(
    name = "run_upstream_example_mnist_tpu",
    torch_example_args = "--epochs=1 --dry-run --batch-size=4 --test-batch-size=4",
    torch_example_main = "mnist/main.py",
)

# Test to ensure pytorch example works with torch_tpu. It functions as an integration test and as a
# documentation regression test. Tests downloading the raw PyTorch examples tree from GitHub.
# Therefore, this test is OSS only.
torch_tpu_oss_torch_example(
    name = "run_upstream_example_mnist_forward_forward_tpu",
    torch_example_args = "--epochs=1 --train_size=16 --test_size=16",
    torch_example_main = "mnist_forward_forward/main.py",
)

# Test to ensure pytorch example works with torch_tpu. It functions as an integration test and as a
# documentation regression test. Tests downloading the raw PyTorch examples tree from GitHub.
# Therefore, this test is OSS only.
torch_tpu_oss_torch_example(
    name = "run_upstream_example_siamese_network_tpu",
    torch_example_args = "--epochs=1 --dry-run --batch-size=4 --test-batch-size=4",
    torch_example_main = "siamese_network/main.py",
)

# Test to ensure pytorch example works with torch_tpu. It functions as an integration test and as a
# documentation regression test. Tests downloading the raw PyTorch examples tree from GitHub.
# Therefore, this test is OSS only.
torch_tpu_oss_torch_example(
    name = "run_upstream_example_vae_tpu",
    torch_example_args = "--epochs=1 --batch-size=4",
    torch_example_main = "vae/main.py",
)

# Test to ensure pytorch example works with torch_tpu. It functions as an integration test and as a
# documentation regression test. Tests downloading the raw PyTorch examples tree from GitHub.
# Therefore, this test is OSS only.
torch_tpu_oss_torch_example(
    name = "run_upstream_example_super_resolution_tpu",
    torch_example_args = "--upscale_factor=3 --batchSize=4 --testBatchSize=10 --nEpochs=1 --lr=0.001 --accel --threads=0",
    torch_example_main = "super_resolution/main.py",
    deps = DEFAULT_TORCH_EXAMPLE_DEPS + [
        "@pypi//six",
    ],
)

# Test to ensure pytorch example works with torch_tpu. It functions as an integration test and as a
# documentation regression test. Tests downloading the raw PyTorch examples tree from GitHub.
# Therefore, this test is OSS only.
torch_tpu_oss_torch_example(
    name = "run_upstream_example_imagenet_tpu",
    torch_example_args = "--pretrained --batch-size=4 --epochs=1 --workers=0",
    torch_example_main = "imagenet/main.py",
)

# Test to ensure pytorch example works with torch_tpu. It functions as an integration test and as a
# documentation regression test. Tests downloading the raw PyTorch examples tree from GitHub.
# Therefore, this test is OSS only.
torch_tpu_oss_torch_example(
    name = "run_upstream_example_fast_neural_style_tpu",
    torch_example_args = "train --epochs=1 --batch-size=4 --dataset=/tmp/gcsfuse/data/fast_neural_style --save-model-dir=saved_models --accel --log-interval=1",
    torch_example_main = "fast_neural_style/neural_style/neural_style.py",
)

torch_tpu_py_test(
    name = "scan_test",
    srcs = ["scan_test.py"],
    compatible_accelerators = tpus(),
    deps = [
        ":seed_test_utils",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/compile:debug",
        "//src/torch_tpu/_internal/compile:scan",
        "//src/torch_tpu/_internal/compile:tpu_torch_compile",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

torch_tpu_py_test(
    name = "while_loop_test",
    srcs = ["while_loop_test.py"],
    compatible_accelerators = tpus(),
    deps = [
        ":seed_test_utils",
        "//shims/absl_py/logging",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal:testing",
        "//src/torch_tpu/_internal/compile:compiler",
        "//src/torch_tpu/_internal/compile:debug",
        "//src/torch_tpu/_internal/compile:split_compiler",
        "//src/torch_tpu/_internal/compile:tpu_torch_compile",
        "//src/torch_tpu/_internal/compile:while_loop",
        "//src/torch_tpu/_internal/device:_device_ops_backend",
        "//src/torch_tpu/_internal/execution_mode",
        "//src/torch_tpu/_internal/pallas",
        "//src/torch_tpu/_internal/utils:test_utils",
        "@pypi//jax",
    ],
)

torch_tpu_py_test(
    name = "lstm_test",
    srcs = ["lstm_test.py"],
    compatible_accelerators = tpus(),
    shard_count = 4,
    deps = [
        ":seed_test_utils",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//shims/torch:testing_internal",  # build_cleaner: keep
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

torch_tpu_py_test(
    name = "gru_test",
    srcs = ["gru_test.py"],
    compatible_accelerators = tpus(),
    shard_count = 4,
    deps = [
        ":seed_test_utils",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//shims/torch:testing_internal",  # build_cleaner: keep
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/utils:test_utils",
    ],
)

torch_tpu_py_test(
    name = "fused_adagrad_test",
    srcs = ["fused_adagrad_test.py"],
    compatible_accelerators = tpus(),
    deps = [
        ":op_testing",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
    ],
)

torch_tpu_py_test(
    name = "fused_sgd_test",
    srcs = ["fused_sgd_test.py"],
    compatible_accelerators = tpus(),
    deps = [
        ":op_testing",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
    ],
)

torch_tpu_py_test(
    name = "empty_test",
    srcs = ["empty_test.py"],
    compatible_accelerators = tpus(),
    deps = [
        ":seed_test_utils",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/execution_mode",
        "//src/torch_tpu/_internal/sync",
    ],
)

torch_tpu_py_test(
    name = "tensor_factories_test",
    srcs = ["tensor_factories_test.py"],
    compatible_accelerators = tpus(),
    deps = [
        ":seed_test_utils",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
    ],
)

torch_tpu_py_test(
    name = "fused_moving_avg_obs_fq_helper_test",
    srcs = ["fused_moving_avg_obs_fq_helper_test.py"],
    compatible_accelerators = tpus(),
    deps = [
        ":op_testing",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
    ],
)

torch_tpu_py_test(
    name = "large_invert_non_strided_slice_test",
    srcs = ["large_invert_non_strided_slice_test.py"],
    compatible_accelerators = tpus(),
    deps = [
        ":seed_test_utils",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
    ],
)

torch_tpu_py_test(
    name = "view_narrow_dtype_test",
    size = "medium",
    srcs = ["view_narrow_dtype_test.py"],
    compatible_accelerators = tpus(only = ["v6e"]),
    main = "view_narrow_dtype_test.py",
    run_on = if_oss(
        run_on_config(
            postsubmit = [],
            presubmit = [],
            reason = "Keeps the pre-migration nightly-only OSS schedule.",
        ),
        run_on_config(
            presubmit = [],
            reason = "Avoid long Forge queue.",
        ),
    ),
    shard_count = 2,
    tags = ["nofastbuild"],
    deps = [
        ":seed_test_utils",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/execution_mode",
    ],
)

torch_tpu_py_library(
    name = "run_upstream_example",
    srcs = ["run_upstream_example.py"],
    deps = [
        "//shims/absl_py:app",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "@pypi//torchvision",
    ],
)

torch_tpu_py_test(
    name = "pybind_error_utils_test",
    srcs = ["pybind_error_utils_test.py"],
    deps = [
        ":seed_test_utils",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal:testing",
    ],
)

# Paths in the TorchTPU repository, and its root in google3 and OSS, in runfiles
# and in the workspace of `blaze run` / `bazel run`.
torch_tpu_py_library(
    name = "repo_paths",
    srcs = ["repo_paths.py"],
    visibility = ["//:__subpackages__"],
)

torch_tpu_py_library(
    name = "cpp_style_lib",
    testonly = True,
    srcs = ["cpp_style_lib.py"],
    visibility = ["//:__subpackages__"],
    deps = [":repo_paths"],
)

torch_tpu_py_test(
    name = "cpp_style_test",
    srcs = ["cpp_style_test.py"],
    data = [
        ":all_cpp_files_recursive",
        "//csrc:all_cpp_files_recursive",
    ],
    deps = [
        ":cpp_style_lib",
        "//shims/absl_py/testing:absltest",
        "//src/torch_tpu",
    ],
)

torch_tpu_py_test(
    name = "py_style_test",
    srcs = ["py_style_test.py"],
    data = [
        "//src/torch_tpu:all_py_files_recursive",
    ],
    deps = [
        ":error_coverage_lib",
        ":repo_paths",
        "//shims/absl_py/testing:absltest",
        "//src/torch_tpu",
    ],
)

torch_tpu_py_test(
    name = "cpp_namespace_test",
    srcs = ["cpp_namespace_test.py"],
    data = [
        ":all_cpp_files_recursive",
        "//csrc:all_cpp_files_recursive",
    ],
    deps = [
        ":cpp_style_lib",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//src/torch_tpu",
    ],
)

torch_tpu_py_test(
    name = "header_guard_lint_test",
    srcs = ["header_guard_lint_test.py"],
    data = [
        ":all_cpp_files_recursive",
        "//csrc:all_cpp_files_recursive",
    ],
    deps = [
        ":cpp_style_lib",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//src/torch_tpu",
    ],
)

# Measures how well the error tests cover the error macros in the C++ sources.
torch_tpu_py_library(
    name = "error_coverage_lib",
    testonly = True,
    srcs = ["error_coverage_lib.py"],
    visibility = ["//:__subpackages__"],
    deps = [
        ":repo_paths",
        "//shims/absl_py/logging",
        "@pypi//pyyaml",
    ],
)

torch_tpu_py_test(
    name = "error_coverage_lib_test",
    srcs = ["error_coverage_lib_test.py"],
    deps = [
        ":error_coverage_lib",
        ":repo_paths",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//src/torch_tpu",
    ],
)

# Fails if a change adds error macros that errors_test.py, tpu_errors_test.py or
# distributed/collective_errors_test.py don't cover.
# In OSS, only the presubmit job with the newest dependencies runs it.
torch_tpu_py_test(
    name = "error_coverage_test",
    timeout = "long",
    srcs = ["error_coverage_test.py"],
    # collective_errors_test_cov needs 8 chips.
    compatible_accelerators = tpus(min_chips = 8),
    data = [
        "error_coverage_data.yaml",
        ":errors_test_cov",
        ":tpu_errors_test_cov",
        "//csrc:non_test_cpp_files_recursive",
        "//src/torch_tpu:all_py_files",
        "//src/torch_tpu/_internal:wheel_test_site_packages_recursive",
        "//tests/distributed:collective_errors_test_cov",
    ] + if_oss(
        [],
        [
            # In OSS, Copybara moves these overlay files into csrc/common/ and
            # src/torch_tpu/_internal/distributed/, where the recursive
            # filegroups above already include them.
            # LINT.IfChange(oss_error_coverage_overlays)
            "//src/torch_tpu/oss/torch_tpu/_internal/distributed:wheel_test_site_packages",
            "//src/torch_tpu/oss/torch_tpu/csrc/common:non_test_cpp_files",
            # LINT.ThenChange(../copy.bara.sky:oss_root_moves)
        ],
    ),
    env = {
        "TORCH_TPU_INTERNAL_BLOCK_ON_STREAM_EXIT": "0",
    },
    tags = if_oss(
        [
            # Some error tests need PyTorch features (e.g. activation offloading)
            # that only the newest supported PyTorch has. The OSS presubmit job
            # with the newest dependencies runs this test on every PR.
            "requires-newest-deps",
        ],
        [],
    ) + [
        "nofastbuild",
        "nosan",  # *san builds are low-value for error tests.
    ],
    deps = [
        ":error_coverage_lib",
        ":repo_paths",
        "//shims/absl_py/flags",
        "//shims/absl_py/logging",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/utils:annotations",
    ],
)

# Fails if a Markdown file published on GitHub uses g3doc multi-line tables,
# which GitHub can't render.
torch_tpu_py_test(
    name = "markdown_tables_test",
    srcs = ["markdown_tables_test.py"],
    # The docs/ and examples/ directories are listed separately because in OSS
    # they're outside the torch_tpu package, so the root filegroup doesn't
    # include them.
    data = [
        "//docs:all_doc_files_recursive",
        "//docs/notebooks:all_doc_files_recursive",
        "//examples:all_doc_files_recursive",
        "//src/torch_tpu:all_doc_files_recursive",
    ],
    deps = [
        ":repo_paths",
        "//shims/absl_py/testing:absltest",
        "//src/torch_tpu",
    ],
)

torch_tpu_py_test(
    name = "flash_attention_vmem_test",
    srcs = ["flash_attention_vmem_test.py"],
    compatible_accelerators = tpus(only = [
        "v5e",
        "v7x",
    ]),
    main = "flash_attention_vmem_test.py",
    run_on = run_on_config(
        postsubmit = if_oss(
            [tpu_config("v5e")],
            ALL_TPUS,
        ),
        reason = "Runs on every compatible TPU in postsubmit; OSS runs only v5e in postsubmit and the others nightly.",
    ),
    shard_count = 25,
    deps = [
        ":seed_test_utils",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
    ],
)

torch_tpu_py_test(
    name = "parameter_tying_test",
    srcs = ["parameter_tying_test.py"],
    compatible_accelerators = tpus(),
    deps = [
        ":seed_test_utils",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
    ],
)

bzl_library(
    name = "split_goldens_bzl",
    srcs = ["split_goldens.bzl"],
    parse_tests = False,
    visibility = ["//visibility:private"],
)

# Agent skill naming rules (standard library only), shared by
# //src/torch_tpu/google/tools:skill_naming_test and
# ci/tools/check_agent_skills.py in the GitHub repository.
torch_tpu_py_library(
    name = "agent_skill_names",
    srcs = ["agent_skill_names.py"],
    visibility = ["//:__subpackages__"],
)

torch_tpu_package_end()
