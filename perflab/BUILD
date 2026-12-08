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
    "torch_tpu_py_test",
)
load("//shims/mpm:genmpm.bzl", "genmpm")
load("//shims/pkg:pkg.bzl", "pkg_binary_with_runfiles")
load("//shims/py_rules:py_binary.bzl", "py_binary")
load("//shims/py_rules:py_library.bzl", "py_library")

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = ["//:__subpackages__"],
)

exports_files([
    "benchmark_registry.pbtxt",
    "run.py",
])

torch_tpu_py_library(
    name = "run_mode",
    srcs = ["run_mode.py"],
    deps = [":target"],
)

torch_tpu_py_library(
    name = "common",
    srcs = ["common.py"],
    deps = [
        ":run_mode",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
    ],
)

torch_tpu_py_library(
    name = "device_utils",
    srcs = ["device_utils.py"],
    deps = [
        "//shims/absl_py/logging",
        "//shims/torch:pytorch",
        "//src/torch_tpu/_internal/benchmarks:xprof_adapter",
        "//src/torch_tpu/_internal/sync",
        "@pypi//jax",
        "@pypi//psutil",
    ],
)

torch_tpu_py_test(
    name = "device_utils_test",
    srcs = ["device_utils_test.py"],
    args = if_oss(
        [],
        ["--torch_tpu_internal_enable_compilation_container=true"],
    ),
    tags = [
        "requires-tpu-v5lite",
    ],
    deps = [
        ":device_utils",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/benchmarks:xprof_adapter",
        "//src/torch_tpu/_internal/utils:test_utils",
        "//tests:oss_utils",
        "//tests:seed_test_utils",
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
    name = "base_test",
    testonly = True,
    srcs = ["base_test.py"],
    deps = [
        ":cases",
        ":common",
        ":context",
        ":descriptors",
        ":device_ops",
        ":discovery",
        ":export",
        ":flags",
        ":measure",
        ":metrics",
        ":mode",
        ":registry",
        ":step_lib",
        ":target",
        ":workload",
        "//shims/absl_py/flags",
        "//shims/absl_py/logging",
        "//shims/absl_py/testing:absltest",
        "//src/torch_tpu/_internal/distributed:multiprocessing",
    ],
)

torch_tpu_py_library(
    name = "flags",
    srcs = ["flags.py"],
    deps = [
        ":config",
        ":context",
        ":run_mode",
        ":target",
        "//shims/absl_py/flags",
    ],
)

torch_tpu_py_library(
    name = "config",
    srcs = ["config.py"],
    deps = [
        ":context",
        ":run_mode",
        ":target",
    ],
)

torch_tpu_py_library(
    name = "result",
    srcs = ["result.py"],
    deps = [":metrics"],
)

torch_tpu_py_library(
    name = "export",
    srcs = ["export.py"],
    deps = [
        ":known_failures",
        ":metrics",
        ":registry",
        ":result",
        ":run_mode",
        ":target",
        "//shims/absl_py/logging",
        "//src/torch_tpu/_internal/benchmarks:export_adapter",
    ],
)

torch_tpu_py_library(
    name = "fake_memory",
    srcs = ["fake_memory.py"],
    deps = [
        "//shims/absl_py/logging",
        "//shims/torch:pytorch",
    ],
)

torch_tpu_py_library(
    name = "flops",
    srcs = ["flops.py"],
    deps = [
        ":common",
        ":context",
        ":mode",
        ":registry",
        ":target",
        ":workload",
        "//perflab/steps",
        "//shims/absl_py/logging",
        "//shims/torch:pytorch",
    ],
)

torch_tpu_py_library(
    name = "metrics",
    srcs = ["metrics.py"],
    deps = [":workload"],
)

py_library(
    # PY_LIBRARY_OK=Decouple from torch_tpu to avoid C++ dependency in coverage tests.
    name = "workload",
    srcs = ["workload.py"],
    type_checking = True,
    deps = [":descriptors"],
)

torch_tpu_py_library(
    name = "device_ops",
    srcs = ["device_ops.py"],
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
        ":registry",
        ":run_mode",
        ":step_lib",
        ":target",
    ],
)

torch_tpu_py_library(
    name = "torch_framework",
    srcs = ["torch_framework.py"],
    deps = [
        ":common",
        ":compile",
        ":config",
        ":context",
        ":descriptors",
        ":device_ops",
        ":fake_memory",
        ":flops",  # buildcleaner: keep
        ":metrics",
        ":mode",
        ":registry",
        ":run_mode",
        ":step_lib",
        ":target",
        ":torch_compile",
        ":torch_device_ops",
        ":workload",
        "//perflab/steps",
        "//shims/torch:pytorch",
        "//src/torch_tpu/_internal:testing",  # buildcleaner: keep
        "//src/torch_tpu/_internal/execution_mode",
    ],
)

torch_tpu_py_library(
    name = "run",
    srcs = ["run.py"],
    deps = [
        ":batch_sweep_benchmarks",  # buildcleaner: keep
        ":known_failures",  # buildcleaner: keep
        ":loader",  # buildcleaner: keep
        ":target",  # buildcleaner: keep
        "//perflab/runner:cli",  # buildcleaner: keep
        "//perflab/runner:sharding",  # buildcleaner: keep
    ],
)

torch_tpu_py_library(
    name = "discovery",
    srcs = ["discovery.py"],
)

torch_tpu_py_library(
    name = "loader",
    srcs = ["loader.py"],
    deps = [
        ":discovery",
        ":registry",
    ],
)

torch_tpu_py_library(
    name = "measure",
    srcs = ["measure.py"],
    deps = [
        ":config",
        ":device_ops",
        ":metrics",
        ":step_lib",
        "//shims/absl_py/logging",
        "@pypi//numpy",
    ],
)

torch_tpu_py_library(
    name = "probes",
    srcs = ["probes.py"],
    deps = [
        ":device_ops",
        "//shims/absl_py/logging",
        "//shims/torch:pytorch",
        "//src/torch_tpu/_internal/benchmarks:xprof_adapter",
    ],
)

torch_tpu_py_library(
    name = "mode",
    srcs = ["mode.py"],
    deps = [
        ":flags",
        ":run_mode",
        ":target",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/execution_mode",
    ],
)

py_library(
    # PY_LIBRARY_OK=Decouple from torch_tpu to avoid C++ dependency in coverage tests.
    name = "descriptors",
    srcs = ["descriptors.py"],
    type_checking = True,
)

py_library(
    # PY_LIBRARY_OK=Decouple from torch_tpu to avoid C++ dependency in coverage tests.
    name = "step_lib",
    srcs = ["step_lib.py"],
    type_checking = True,
)

py_library(
    # PY_LIBRARY_OK=Keep loss C++-free for coverage tests.
    name = "loss",
    srcs = ["loss.py"],
    type_checking = True,
    deps = [
        "//shims/absl_py/logging",
        "//shims/torch:pytorch",
    ],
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

py_library(
    # PY_LIBRARY_OK=Decouple from torch_tpu to avoid C++ dependency in coverage tests.
    name = "target",
    srcs = ["target.py"],
    type_checking = True,
)

torch_tpu_py_library(
    name = "torch_device_ops",
    srcs = ["torch_device_ops.py"],
    deps = [
        ":common",
        ":device_ops",
        ":device_utils",
        ":probes",
        ":target",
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
    name = "torch_compile",
    srcs = ["torch_compile.py"],
    deps = [
        ":compile",
        ":device_utils",
        ":target",
        "//shims/torch:pytorch",
        "//src/torch_tpu/_internal/compile",
        "//src/torch_tpu/_internal/distributed:spmd_util",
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

torch_tpu_py_library(
    name = "cases",
    srcs = ["cases.py"],
    deps = [
        ":batch_sweep_benchmarks",
        ":context",
        ":descriptors",
        ":flags",
        ":known_failures",
        ":mode",
        ":registry",
        ":run_mode",
        ":target",
        "//shims/absl_py/flags",
        "//shims/absl_py/logging",
        "//shims/absl_py/testing:absltest",
    ],
)

torch_tpu_py_library(
    name = "batch_sweep_benchmarks",
    srcs = ["batch_sweep_benchmarks.py"],
)

torch_tpu_py_library(
    name = "known_failures",
    srcs = ["known_failures.py"],
    deps = [
        ":run_mode",
        ":target",
    ],
)

torch_tpu_py_library(
    name = "model_helpers",
    srcs = ["model_helpers.py"],
    deps = [
        ":context",
        "//shims/torch:pytorch",
        "//tests:module_registry",
    ],
)

# The harness shared by the single-host torch benchmark binaries: builds,
# measures, and reports one benchmark case. It discovers no benchmarks, so a
# binary that depends on it chooses which benchmark modules it runs.
torch_tpu_py_library(
    name = "torch_base_test",
    testonly = True,
    srcs = ["torch_base_test.py"],
    deps = [
        ":base_test",
        ":common",
        ":compile",
        ":context",
        ":device_ops",
        ":fake_memory",
        ":flags",
        ":flops",
        ":metrics",
        ":mode",
        ":registry",
        ":step_lib",
        ":target",
        ":torch_compile",
        ":torch_device_ops",
        ":workload",
        "//perflab/steps",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
    ],
)

_TORCH_MODEL_BENCHMARK_ARGS = [
    "--suite=models",
    "--framework=torch",
    "--executor=forkserver",
]

_TORCH_MODEL_BENCHMARK_DEPS = [
    ":batch_sweep_benchmarks",  # buildcleaner: keep
    ":known_failures",  # buildcleaner: keep
    ":loader",  # buildcleaner: keep
    ":target",  # buildcleaner: keep
    ":torch_framework",  # buildcleaner: keep
    "//src/torch_tpu",
    "//perflab/models",  # buildcleaner: keep
    "//perflab/runner:cli",  # buildcleaner: keep
    "//perflab/runner:executor_forkserver",  # buildcleaner: keep
    "//perflab/runner:executor_inproc",  # buildcleaner: keep
    "//perflab/runner:sharding",  # buildcleaner: keep
]

# v5e benchmark smoke test: runs every presubmit-scope case once. The
# benchmark-smoke tag wires it into presubmit, where it blocks CL submission.
torch_tpu_py_test(
    name = "torch_benchmark_test",
    timeout = "long",
    srcs = ["run.py"],
    args = _TORCH_MODEL_BENCHMARK_ARGS + [
        "--run_scope=presubmit",
        # Deliberate, although it is the default: each case must keep running
        # in its own process to guard multi-process setup (b/552911303).
        "--run_in_subprocess",
        "--noenable_xprof",
        "--min_warmup_steps=1",
        "--max_warmup_steps=1",
        "--post_warmup_steps=0",
    ],
    data = [
        "//perflab/huggingface_transformers:model_configs_data",
        "//shims/model_configs:google_model_configs_data",
    ],
    env = {
        "BENCHMARK_PLATFORM": "v5e_1x1",
    },
    main = "run.py",
    nolocal = "user requested to run this manually",
    notest_oss = True,  # requires huggingface configs from internal infra  # NOTEST_OSS_OK=benchmarks run nightly
    shard_count = 30,
    tags = [
        "benchmark-smoke",
        "nofastbuild",  # Benchmark.
        "nosan",  # *san tests provide no benefit for benchmarks.
        "requires-net:external",
        "requires-tpu-v5lite",
    ],
    use_tcmalloc = True,
    # Do not depend on perflab/models:muse_glimmer or :qwen3_8 here: torchtitan
    # calls torch.cuda.is_available() at import time, which poisons every
    # forked benchmark child on GPU (b200) runs of this target.
    deps = _TORCH_MODEL_BENCHMARK_DEPS,
)

# CPU smoke of the torch benchmark harness that runs in the TorchTPU `.opt`
# presubmit: every presubmit-scope case runs one forward, decode, or train step
# on CPU under FakeTensorMode, so Python, import, shape, dtype, autograd, and
# config breaks block submission without allocating storage or running CPU
# kernels. The cases include every generated benchmark whose model config is
# in-tree, and building each case (not its steps) must fit in the HBM of a v7
# TensorCore (see `fake_memory.py`). Cases that cannot run on CPU are skipped
# through `known_failures.py`.
torch_tpu_py_test(
    name = "torch_benchmark_cpu_smoke_test",
    timeout = "long",
    srcs = ["run.py"],
    args = _TORCH_MODEL_BENCHMARK_ARGS + [
        "--run_scope=presubmit",
        "--min_warmup_steps=1",
        "--max_warmup_steps=1",
        "--post_warmup_steps=0",
        "--fake_tensor_mode",
        "--norun_in_subprocess",
    ],
    data = [
        "//perflab/huggingface_transformers:model_configs_data",
        "//shims/model_configs:google_model_configs_data",
    ],
    env = {
        "BENCHMARK_PLATFORM": "cpu",
    },
    main = "run.py",
    notest_oss = True,  # Not yet verified in OSS.  # NOTEST_OSS_OK=out of scope for the CPU smoke stack
    shard_count = 8,
    tags = [
        "nofastbuild",  # Runs in the .opt presubmit.
        "nosan",  # *san tests provide no benefit for benchmarks.
    ],
    # The torchtitan dep (via models:qwen3_8) exceeds the Forge input file limit
    # with precompiled .pyc inputs.
    use_precompile = False,
    use_tcmalloc = True,
    deps = if_oss(
        [],
        [
            "//perflab/models:muse_glimmer",  # buildcleaner: keep
            "//perflab/models:qwen3_8",  # buildcleaner: keep
        ],
    ) + _TORCH_MODEL_BENCHMARK_DEPS,
)

# Full-scope counterpart of `torch_benchmark_cpu_smoke_test`: builds and steps
# every case at the batch sizes, sequence lengths, and depths of the nightly
# benchmark runs (`--run_scope=full`), still on CPU under FakeTensorMode, so
# that changes to full-scope shapes, e.g. `_GEN_FULL_SCOPE_BATCH_SIZES`, are
# checked before submission too. Its 16 shards run only at submit, through the
# benchmark-smoke tag, rather than on every snapshot.
torch_tpu_py_test(
    name = "torch_benchmark_cpu_full_scope_smoke_test",
    timeout = "long",
    srcs = ["run.py"],
    args = _TORCH_MODEL_BENCHMARK_ARGS + [
        "--run_scope=full",
        "--min_warmup_steps=1",
        "--max_warmup_steps=1",
        "--post_warmup_steps=0",
        "--fake_tensor_mode",
        "--norun_in_subprocess",
    ],
    data = [
        "//perflab/huggingface_transformers:model_configs_data",
        "//shims/model_configs:google_model_configs_data",
    ],
    env = {
        "BENCHMARK_PLATFORM": "cpu",
    },
    main = "run.py",
    notest_oss = True,  # Not yet verified in OSS.  # NOTEST_OSS_OK=out of scope for the CPU smoke stack
    shard_count = 16,
    tags = [
        "benchmark-smoke",  # Runs in the third_party.py.torch_tpu.benchmark_smoke presubmit.
        "nofastbuild",
        "nosan",  # *san tests provide no benefit for benchmarks.
    ],
    # The torchtitan dep (via models:qwen3_8) exceeds the Forge input file limit
    # with precompiled .pyc inputs.
    use_precompile = False,
    use_tcmalloc = True,
    deps = if_oss(
        [],
        [
            "//perflab/models:muse_glimmer",  # buildcleaner: keep
            "//perflab/models:qwen3_8",  # buildcleaner: keep
        ],
    ) + _TORCH_MODEL_BENCHMARK_DEPS,
)

# Benchmark target intended for manually running for dev or experimental purposes
# instead of CI. Sets all the flags for expected use.
torch_tpu_py_test(
    name = "dev_benchmarks",
    timeout = "eternal",
    srcs = ["run.py"],
    args = _TORCH_MODEL_BENCHMARK_ARGS + [
        "--run_scope=full",
        "--min_warmup_steps=3",
        "--max_warmup_steps=10",
        "--post_warmup_steps=10",
        "--xprof_steps=2",
        "--enable_xprof=true",
    ],
    data = [
        "//perflab/huggingface_transformers:model_configs_data",
    ],
    env = {
        "BENCHMARK_PLATFORM": "v7_1x1x1",
    },
    main = "run.py",
    nolocal = "user requested to run this manually",
    # Cannot run in OSS either: needs HuggingFace configs from internal infra.
    notap = "Development benchmark target; run manually on demand.",
    shard_count = 50,
    tags = [
        "nofastbuild",
        "nosan",  # *san tests provide no benefit for benchmarks.
        "requires-accel-hbm",
        "requires-net:external",
        "requires-tpu-v7x",
    ],
    # The torchtitan dep (via models:qwen3_8) exceeds the Forge input file limit
    # with precompiled .pyc inputs.
    use_precompile = False,
    deps = if_oss(
        [],
        [
            "//perflab/models:muse_glimmer",  # buildcleaner: keep
            "//perflab/models:qwen3_8",  # buildcleaner: keep
        ],
    ) + _TORCH_MODEL_BENCHMARK_DEPS,
)

pkg_binary_with_runfiles(
    name = "torch_benchmark_test_with_runfiles",
    testonly = 1,
    binary = ":torch_benchmark_test",
)

# Using a temporal MPM instead of a durable MPM as these are only used for testing. It also allows
# testing changes from a local workspace.
genmpm(
    name = "torch_benchmark_test_mpm",
    testonly = 1,
    temporal = True,
    deps = [":torch_benchmark_test_with_runfiles"],
)

# Retained temporarily so legacy `distributed_runner_test` keeps running until
# legacy runner libraries are removed.
torch_tpu_py_library(
    name = "distributed_runner_lib",
    testonly = 1,
    srcs = ["distributed_runner_legacy.py"],
    deps = [
        ":cases",
        ":common",
        ":compile",
        ":context",
        ":discovery",
        ":export",
        ":flags",
        ":loader",
        ":measure",
        ":metrics",
        ":mode",
        ":registry",
        ":target",
        ":torch_compile",
        ":torch_device_ops",
        ":workload",
        "//perflab/distributed_models",
        "//perflab/steps",
        "//shims/absl_py:app",
        "//shims/absl_py/flags",
        "//shims/absl_py/logging",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal:testing",
        "//src/torch_tpu/_internal/distributed:multiprocessing",
        "//tests/distributed:distributed_utils",
        "//tests/distributed:worker_supervisor",
        "@pypi//fairscale",
    ],
)

torch_tpu_py_test(
    name = "torch_benchmark_full",
    timeout = "eternal",
    srcs = ["run.py"],
    args = _TORCH_MODEL_BENCHMARK_ARGS,
    data = [
        "//perflab/huggingface_transformers:model_configs_data",
        "//shims/model_configs:google_model_configs_data",
    ],
    env = {
        "BENCHMARK_PLATFORM": "v7_1x1x1",
    },
    main = "run.py",
    notap = "Intended to be run with nightly benchmark suite",
    shard_count = 50,
    tags = [
        "nofastbuild",  # Benchmark.
        "requires-accel-hbm",
        "requires-net:external",
        "requires-tpu-v7x",
    ],
    # The torchtitan dep (via models:qwen3_8) exceeds the Forge input file limit
    # with precompiled .pyc inputs.
    use_precompile = False,
    use_tcmalloc = True,
    deps = if_oss(
        [],
        [
            "//perflab/models:muse_glimmer",  # buildcleaner: keep
            "//perflab/models:qwen3_8",  # buildcleaner: keep
        ],
    ) + _TORCH_MODEL_BENCHMARK_DEPS,
)

# buildozer: disable=forbidden-tag-requires-gpu
torch_tpu_py_test(
    name = "torch_benchmark_full_cuda",
    timeout = "long",
    srcs = ["run.py"],
    args = _TORCH_MODEL_BENCHMARK_ARGS,
    data = [
        "//perflab/huggingface_transformers:model_configs_data",
    ],
    env = {
        "BENCHMARK_PLATFORM": "b200_1",
    },
    exec_properties = {
        "cpp_link.mem": "16g",
    },
    main = "run.py",
    notap = "Intended to be run with nightly benchmark suite",
    shard_count = 50,
    tags = [
        "nofastbuild",  # Benchmark.
        "requires-accel-hbm",
        "requires-gpu-sm100-full",
        "requires-net:external",
    ],
    # The torchtitan dep (via models:qwen3_8) exceeds the Forge input file limit
    # with precompiled .pyc inputs.
    use_precompile = False,
    deps = if_oss(
        [],
        [
            "//perflab/models:muse_glimmer",  # buildcleaner: keep
            "//perflab/models:qwen3_8",  # buildcleaner: keep
        ],
    ) + _TORCH_MODEL_BENCHMARK_DEPS,
)

_TORCH_LAYER_BENCHMARK_ARGS = [
    "--suite=layers",
    "--framework=torch",
    "--executor=forkserver",
]

_TORCH_LAYER_BENCHMARK_DEPS = [
    ":batch_sweep_benchmarks",  # buildcleaner: keep
    ":known_failures",  # buildcleaner: keep
    ":loader",  # buildcleaner: keep
    ":target",  # buildcleaner: keep
    ":torch_framework",  # buildcleaner: keep
    "//src/torch_tpu",
    "//perflab/layers",  # buildcleaner: keep
    "//perflab/runner:cli",  # buildcleaner: keep
    "//perflab/runner:executor_forkserver",  # buildcleaner: keep
    "//perflab/runner:executor_inproc",  # buildcleaner: keep
    "//perflab/runner:sharding",  # buildcleaner: keep
]

# CPU smoke of the layer benchmarks that runs in the TorchTPU `.opt` presubmit,
# like `torch_benchmark_cpu_smoke_test`: every layer benchmark runs one forward
# or train step on CPU under FakeTensorMode.
torch_tpu_py_test(
    name = "torch_layer_benchmark_cpu_smoke_test",
    timeout = "long",
    srcs = ["run.py"],
    args = _TORCH_LAYER_BENCHMARK_ARGS + [
        "--run_scope=presubmit",
        "--min_warmup_steps=1",
        "--max_warmup_steps=1",
        "--post_warmup_steps=0",
        "--fake_tensor_mode",
        "--norun_in_subprocess",
    ],
    env = {
        "BENCHMARK_PLATFORM": "cpu",
    },
    main = "run.py",
    notest_oss = True,  # Not yet verified in OSS.  # NOTEST_OSS_OK=out of scope for the CPU smoke stack
    # Grows as layer families land.
    shard_count = 2,
    tags = [
        "nofastbuild",  # Runs in the .opt presubmit.
        "nosan",  # *san tests provide no benefit for benchmarks.
    ],
    use_tcmalloc = True,
    deps = _TORCH_LAYER_BENCHMARK_DEPS,
)

torch_tpu_py_test(
    name = "torch_layer_benchmark_full",
    timeout = "eternal",
    srcs = ["run.py"],
    args = _TORCH_LAYER_BENCHMARK_ARGS,
    env = {
        "BENCHMARK_PLATFORM": "v7_1x1x1",
    },
    main = "run.py",
    notap = "Intended to be run with nightly benchmark suite",
    shard_count = 50,
    tags = [
        "nofastbuild",  # Benchmark.
        "requires-accel-hbm",
        "requires-net:external",
        "requires-tpu-v7x",
    ],
    use_tcmalloc = True,
    deps = _TORCH_LAYER_BENCHMARK_DEPS,
)

# buildozer: disable=forbidden-tag-requires-gpu
torch_tpu_py_test(
    name = "torch_layer_benchmark_full_cuda",
    timeout = "long",
    srcs = ["run.py"],
    args = _TORCH_LAYER_BENCHMARK_ARGS,
    env = {
        "BENCHMARK_PLATFORM": "b200_1",
    },
    exec_properties = {
        "cpp_link.mem": "16g",
    },
    main = "run.py",
    notap = "Intended to be run with nightly benchmark suite",
    shard_count = 50,
    tags = [
        "nofastbuild",  # Benchmark.
        "requires-accel-hbm",
        "requires-gpu-sm100-full",
        "requires-net:external",
    ],
    deps = _TORCH_LAYER_BENCHMARK_DEPS,
)

_DISTRIBUTED_RUNNER_DATA = [
    "//shims/model_configs:google_model_configs_data",
    "//perflab/huggingface_transformers:model_configs_data",
]

# The Qwen3.8 and synthetic benchmarks depend on torchtitan, which is not
# available in OSS, so they are added to the runner binaries rather than to
# `distributed_runner_lib`.
_DISTRIBUTED_RUNNER_MODEL_DEPS = if_oss(
    [],
    [
        "//perflab/distributed_models:qwen3_8",  # buildcleaner: keep
        "//perflab/distributed_models:muse_glimmer",  # buildcleaner: keep
        "//perflab/distributed_models:synthetic",  # buildcleaner: keep
    ],
)

_DISTRIBUTED_RUNNER_ARGS = [
    "--suite=distributed_models",
    "--framework=torch",
    "--executor=distributed",
]

_DISTRIBUTED_RUNNER_DEPS = _DISTRIBUTED_RUNNER_MODEL_DEPS + [
    ":batch_sweep_benchmarks",  # buildcleaner: keep
    ":known_failures",  # buildcleaner: keep
    ":loader",  # buildcleaner: keep
    ":target",  # buildcleaner: keep
    ":torch_framework",  # buildcleaner: keep
    "//shims/torch:pytorch",  # buildcleaner: keep
    "//src/torch_tpu",
    "//perflab/distributed_models",  # buildcleaner: keep
    "//perflab/runner:cli",  # buildcleaner: keep
    "//perflab/runner:executor_distributed",  # buildcleaner: keep
    "//perflab/runner:sharding",  # buildcleaner: keep
]

py_binary(
    name = "distributed_runner",
    testonly = 1,
    srcs = ["run.py"],
    args = _DISTRIBUTED_RUNNER_ARGS,
    data = _DISTRIBUTED_RUNNER_DATA,
    main = "run.py",
    type_checking = True,
    deps = _DISTRIBUTED_RUNNER_DEPS,
)

alias(
    name = "distributed_runner_bin",
    actual = ":distributed_runner",
)

pkg_binary_with_runfiles(
    name = "distributed_runner_with_runfiles",
    testonly = 1,
    binary = ":distributed_runner",
)

genmpm(
    name = "distributed_runner_mpm",
    testonly = 1,
    temporal = True,
    deps = [":distributed_runner_with_runfiles"],
)

# Distributed counterparts of `dev_benchmarks`: manual dev targets that run
# `run.py` under blaze test on a single TPU host. Select benchmarks with
# --test_filter (full target names, e.g.
# `--test_filter=qwen3_8_27b_4_layers_simple_fsdp_training_compiled`).
# The runner splits runnable targets round-robin across `shard_count` shards,
# each on its own host. Every shard still holds a full TPU host even when the
# filter leaves it nothing to run, so add `--test_sharding_strategy=disabled`
# when filtering to fewer targets than shards.
_DISTRIBUTED_DEV_BENCHMARKS_ARGS = _DISTRIBUTED_RUNNER_ARGS + [
    "--min_warmup_steps=3",
    "--max_warmup_steps=10",
    "--enable_xprof=true",
    # Surfaces the per-rank absl logs (incl. the "Metrics for ..." line) in the
    # test log.
    "--alsologtostderr",
]

# world_size=2: one TPU v7 chip, one process per TensorCore.
torch_tpu_py_test(
    name = "distributed_dev_benchmarks_ws2",
    timeout = "eternal",
    srcs = ["run.py"],
    args = _DISTRIBUTED_DEV_BENCHMARKS_ARGS,
    data = _DISTRIBUTED_RUNNER_DATA,
    env = {
        "BENCHMARK_PLATFORM": "v7_1x1x1_2tc",
    },
    main = "run.py",
    nolocal = "user requested to run this manually",
    notap = "Development benchmark target; run manually on demand.",
    shard_count = 8,
    tags = [
        "nofastbuild",
        "nosan",  # *san tests provide no benefit for benchmarks.
        "requires-accel-hbm",
        "requires-net:external",
        "requires-tpu-v7x",
    ],
    # The torchtitan dep (via distributed_models:qwen3_8) exceeds the Forge input
    # file limit with precompiled .pyc inputs.
    use_precompile = False,
    deps = _DISTRIBUTED_RUNNER_DEPS,
)

# world_size=4: two TPU v7 chips x 2 TensorCores. Forge only allocates a
# single chip or a full 4-chip host, so this takes the full host and runs on a
# 1x2x1 sub-slice of it.
torch_tpu_py_test(
    name = "distributed_dev_benchmarks_ws4",
    timeout = "eternal",
    srcs = ["run.py"],
    args = _DISTRIBUTED_DEV_BENCHMARKS_ARGS,
    data = _DISTRIBUTED_RUNNER_DATA,
    env = {
        "BENCHMARK_PLATFORM": "v7_1x2x1",
    },
    main = "run.py",
    nolocal = "user requested to run this manually",
    notap = "Development benchmark target; run manually on demand.",
    shard_count = 8,
    tags = [
        "nofastbuild",
        "nosan",  # *san tests provide no benefit for benchmarks.
        "requires-accel-hbm",
        "requires-net:external",
        "requires-tpu-v7x:4",
    ],
    # The torchtitan dep (via distributed_models:qwen3_8) exceeds the Forge input
    # file limit with precompiled .pyc inputs.
    use_precompile = False,
    deps = _DISTRIBUTED_RUNNER_DEPS,
)

# world_size=8: one TPU v7 host, 4 chips x 2 TensorCores.
torch_tpu_py_test(
    name = "distributed_dev_benchmarks_ws8",
    timeout = "eternal",
    srcs = ["run.py"],
    args = _DISTRIBUTED_DEV_BENCHMARKS_ARGS,
    data = _DISTRIBUTED_RUNNER_DATA,
    env = {
        "BENCHMARK_PLATFORM": "v7_2x2x1",
    },
    main = "run.py",
    nolocal = "user requested to run this manually",
    notap = "Development benchmark target; run manually on demand.",
    shard_count = 8,
    tags = [
        "nofastbuild",
        "nosan",  # *san tests provide no benefit for benchmarks.
        # 8 processes compiling concurrently exceed the 28g `requires-mem` cap
        # (Forge OOM). `requires-accel-hbm` raises the host RAM limit to 28 GiB
        # plus the allocated chips' HBM (go/forge-requires-mem#accel-hbm).
        # Forge rejects `requires-mem` combined with `requires-accel-hbm`.
        "requires-accel-hbm",
        # A bare "requires-tpu-v7x" allocates one chip; ":4" allocates the
        # full 4-chip host (8 TensorCores).
        "requires-tpu-v7x:4",
        "requires-net:external",
    ],
    # The torchtitan dep (via distributed_models:qwen3_8) exceeds the Forge input
    # file limit with precompiled .pyc inputs.
    use_precompile = False,
    deps = _DISTRIBUTED_RUNNER_DEPS,
)

# GPU counterpart of `distributed_dev_benchmarks_ws2`: 2 B200s, one process per
# GPU. Run with --config=cuda. Forge allocates at most 2 whole B200s, so the
# 4- and 8-GPU counterparts (b200_4 / b200_8) run through the multi-host
# benchmark launcher instead.
torch_tpu_py_test(
    name = "distributed_dev_benchmarks_cuda_ws2",
    timeout = "eternal",
    srcs = ["run.py"],
    # No XProf: it interferes with GPU collectives (b/517613809).
    args = _DISTRIBUTED_RUNNER_ARGS + [
        "--min_warmup_steps=3",
        "--max_warmup_steps=10",
        "--alsologtostderr",
    ],
    # Keeps the TPU backend from autoloading on the CUDA workers.
    autoload = False,
    data = _DISTRIBUTED_RUNNER_DATA,
    env = {
        "BENCHMARK_PLATFORM": "b200_2",
    },
    exec_properties = {
        "cpp_link.mem": "16g",
    },
    main = "run.py",
    nolocal = "user requested to run this manually",
    notap = "Development benchmark target; run manually on demand.",
    platform = "//buildenv/platforms/forge/gpu/b200_full_only:2",
    shard_count = 4,
    tags = [
        "nofastbuild",
        "nosan",  # *san tests provide no benefit for benchmarks.
        "requires-net:external",
    ],
    # The torchtitan dep (via distributed_models:qwen3_8) exceeds the Forge input
    # file limit with precompiled .pyc inputs.
    use_precompile = False,
    deps = _DISTRIBUTED_RUNNER_DEPS,
)

torch_tpu_py_library(
    name = "init",
    srcs = ["__init__.py"],
)

torch_tpu_package_end()
