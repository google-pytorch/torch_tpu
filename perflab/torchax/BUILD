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
# gjh8
# ghpvnist
# lukeboyer

load(
    "//build_files:build_defs.bzl",
    "torch_tpu_package_end",
    "torch_tpu_py_library",
    "torch_tpu_py_test",
)
load("//shims/mpm:genmpm.bzl", "genmpm")
load("//shims/pkg:pkg.bzl", "pkg_binary_with_runfiles")

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = ["//:__subpackages__"],
)

torch_tpu_py_library(
    name = "torchax_device_ops",
    srcs = ["torchax_device_ops.py"],
    deps = [
        "//perflab:device_ops",
        "//perflab:device_utils",
        "//perflab:probes",
        "//perflab:target",
        "@pypi//jax",
    ],
)

torch_tpu_py_library(
    name = "optimizer",
    srcs = ["optimizer.py"],
    deps = [
        "//perflab:descriptors",
        "@pypi//optax",
    ],
)

torch_tpu_py_library(
    name = "torchax_step",
    srcs = ["torchax_step.py"],
    deps = [
        ":optimizer",
        "//perflab:compile",
        "//perflab:context",
        "//perflab:descriptors",
        "//perflab:registry",
        "//shims/torch:pytorch",
        "@pypi//jax",
        "@pypi//optax",
        "@pypi//torchax",
    ],
)

torch_tpu_py_library(
    name = "framework",
    srcs = ["framework.py"],
    deps = [
        ":torchax_device_ops",
        ":torchax_step",
        "//perflab:common",
        "//perflab:compile",
        "//perflab:config",
        "//perflab:context",
        "//perflab:descriptors",
        "//perflab:device_ops",
        "//perflab:metrics",
        "//perflab:registry",
        "//perflab:run_mode",
        "//perflab:step_lib",
        "//perflab:target",
        "//tests:module_registry",  # buildcleaner: keep
        "@pypi//jax",
        "@pypi//torchax",
    ],
)

_TORCHAX_BENCHMARK_ARGS = [
    "--suite=models",
    "--framework=torchax",
    "--executor=forkserver",
]

_TORCHAX_BENCHMARK_DEPS = [
    ":framework",  # buildcleaner: keep
    "//src/torch_tpu",
    "//perflab:batch_sweep_benchmarks",  # buildcleaner: keep
    "//perflab:known_failures",  # buildcleaner: keep
    "//perflab:loader",  # buildcleaner: keep
    "//perflab:target",  # buildcleaner: keep
    "//perflab/models",  # buildcleaner: keep
    "//perflab/runner:cli",  # buildcleaner: keep
    "//perflab/runner:executor_forkserver",  # buildcleaner: keep
    "//perflab/runner:executor_inproc",  # buildcleaner: keep
    "//perflab/runner:sharding",  # buildcleaner: keep
]

# v5e benchmark smoke test: runs every presubmit-scope case once. The
# benchmark-smoke tag wires it into presubmit, where it blocks CL submission.
torch_tpu_py_test(
    name = "torchax_benchmark_test",
    timeout = "long",
    srcs = ["//perflab:run.py"],
    args = _TORCHAX_BENCHMARK_ARGS + [
        "--run_scope=presubmit",
        # Deliberate, although it is the default: each case must keep running
        # in its own process to guard multi-process setup (b/552911303).
        "--run_in_subprocess",
        "--noenable_xprof",
        "--min_warmup_steps=1",
        "--max_warmup_steps=1",
        "--post_warmup_steps=0",
    ],
    # TODO: remove this. It's needed now to avoid `import torch_xla2 as torchax`
    # triggering "RuntimeError: torch.register_privateuse1_backend() has already been set!
    # Current backend: tpu".
    autoload = False,
    env = {
        "BENCHMARK_PLATFORM": "v5e_1x1",
    },
    main = "//perflab:run.py",
    nolocal = "user requested to run this manually",
    notest_oss = True,  # requires huggingface configs from internal infra  # NOTEST_OSS_OK=benchmarks run nightly
    shard_count = 4,
    tags = [
        "benchmark-smoke",
        "nofastbuild",  # Benchmark.
        "nosan",  # *san tests provide no benefit for benchmarks.
        "requires-net:external",
        "requires-tpu-v5lite",
    ],
    deps = _TORCHAX_BENCHMARK_DEPS,
)

torch_tpu_py_test(
    name = "dev_benchmarks",
    timeout = "long",
    srcs = ["//perflab:run.py"],
    args = _TORCHAX_BENCHMARK_ARGS + [
        "--run_scope=full",
        "--min_warmup_steps=3",
        "--max_warmup_steps=10",
        "--post_warmup_steps=10",
        "--xprof_steps=2",
        "--enable_xprof=true",
    ],
    autoload = False,
    env = {
        "BENCHMARK_PLATFORM": "v7_1x1x1",
    },
    main = "//perflab:run.py",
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
    deps = _TORCHAX_BENCHMARK_DEPS,
)

pkg_binary_with_runfiles(
    name = "torchax_benchmark_test_with_runfiles",
    testonly = 1,
    binary = ":torchax_benchmark_test",
)

# Using a temporal MPM instead of a durable MPM as these are only used for testing. It also allows
# testing changes from a local workspace.
genmpm(
    name = "torchax_benchmark_test_mpm",
    testonly = 1,
    temporal = True,
    deps = [":torchax_benchmark_test_with_runfiles"],
)

torch_tpu_package_end()
