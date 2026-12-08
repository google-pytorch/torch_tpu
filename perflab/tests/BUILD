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
# zhanyong-wan
# agarwalt

load(
    "//build_files:build_defs.bzl",
    "internal_target",
    "torch_tpu_package_end",
    "torch_tpu_py_library",
    "torch_tpu_py_test",
)

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = ["//:__subpackages__"],
)

torch_tpu_py_test(
    name = "benchmark_registry_test",
    srcs = ["benchmark_registry_test.py"],
    data = ["//perflab:benchmark_registry.pbtxt"],
    deps = [
        "//perflab:batch_sweep_benchmarks",
        "//perflab/core:config",
        "//perflab/core:device_ops",
        "//perflab/core:mode",
        "//perflab/core:target",
        "//perflab/core:workload",
        "//perflab/measure",
        "//perflab/runner:export",
        "//perflab/runner:flags",
        "//shims/absl_py/testing:absltest",
        "//src/torch_tpu",
        "//tests:repo_paths",
        "//tests:seed_test_utils",
    ],
)

torch_tpu_py_test(
    name = "batch_size_override_test",
    srcs = ["batch_size_override_test.py"],
    data = [
        "//perflab/huggingface_transformers:model_configs_data",
        "//shims/model_configs:google_model_configs_data",
    ],
    notest_oss = True,  # NOTEST_OSS_OK=builds models from the internal in-tree model configs, which OSS does not export
    deps = [
        "//perflab/core:common",
        "//perflab/core:context",
        "//perflab/core:registry",
        "//perflab/core:target",
        "//perflab/core:workload",
        "//perflab/models",
        "//perflab/runner:flags",
        "//perflab/runner:loader",
        "//perflab/symbolic:fake_mode",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:flagsaver",
        "//shims/absl_py/testing:parameterized",
        "//src/torch_tpu",
        "//tests:seed_test_utils",
    ],
)

torch_tpu_py_test(
    name = "batch_sweep_benchmarks_test",
    srcs = ["batch_sweep_benchmarks_test.py"],
    data = [
        "//perflab/huggingface_transformers:model_configs_data",
        "//shims/model_configs:google_model_configs_data",
    ],
    notest_oss = True,  # NOTEST_OSS_OK=registers the generated benchmarks of the internal in-tree model list, which OSS does not export
    deps = [
        "//perflab:batch_sweep_benchmarks",
        "//perflab:known_failures",
        "//perflab/core:config",
        "//perflab/core:context",
        "//perflab/core:descriptors",
        "//perflab/core:mode",
        "//perflab/core:registry",
        "//perflab/core:target",
        "//perflab/models",
        "//perflab/runner:loader",
        "//perflab/runner:planner",
        "//perflab/runner:run_case",
        "//perflab/runner:sharding",
        "//shims/absl_py/logging",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//src/torch_tpu",
        "//tests:seed_test_utils",
    ],
)

torch_tpu_py_test(
    name = "benchmark_contract_test",
    srcs = ["benchmark_contract_test.py"],
    data = [
        "//perflab/huggingface_transformers:model_configs_data",
        "//shims/model_configs:google_model_configs_data",
    ],
    notest_oss = True,  # NOTEST_OSS_OK=checks the internal in-tree model configs, which OSS does not export
    deps = [
        "//perflab/core:mode",
        "//perflab/core:target",
        "//perflab/gen_utils",
        "//perflab/models",
        "//shims/absl_py/testing:absltest",
        "//src/torch_tpu",
        "//tests:seed_test_utils",
    ],
)

torch_tpu_py_test(
    name = "common_test",
    srcs = ["common_test.py"],
    deps = [
        "//perflab/core:common",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//tests:seed_test_utils",
    ],
)

torch_tpu_py_test(
    name = "conformer_test",
    srcs = ["conformer_test.py"],
    tags = [
        "nomsan",  # 3p 'py/torch' error: use-of-uninitialized-value in reduced_float_type_copy
    ],
    deps = [
        "//perflab/core:context",
        "//perflab/core:registry",
        "//perflab/core:target",
        "//perflab/models",
        "//perflab/symbolic:fake_mode",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//tests:seed_test_utils",
    ],
)

torch_tpu_py_test(
    name = "export_test",
    srcs = ["export_test.py"],
    deps = [
        "//perflab/core:metrics",
        "//perflab/core:mode",
        "//perflab/core:result",
        "//perflab/core:target",
        "//perflab/runner:export",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:flagsaver",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/benchmarks:export_adapter",
        "//tests:seed_test_utils",
    ],
)

torch_tpu_py_library(
    name = "fakes",
    testonly = True,
    srcs = ["fakes.py"],
    deps = [
        "//perflab/core:descriptors",
        "//perflab/core:device_ops",
        "//perflab/core:registry",
        "//perflab/core:target",
        "//shims/torch:pytorch",
        "@tsl//tsl/profiler/protobuf:xplane_proto_py_proto",
    ],
)

torch_tpu_py_test(
    name = "flags_test",
    srcs = ["flags_test.py"],
    deps = [
        "//perflab/core:context",
        "//perflab/core:mode",
        "//perflab/core:target",
        "//perflab/runner:flags",
        "//shims/absl_py/flags",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:flagsaver",
        "//shims/absl_py/testing:parameterized",
        "//src/torch_tpu",
        "//tests:seed_test_utils",
    ],
)

torch_tpu_py_test(
    name = "fake_memory_test",
    srcs = ["fake_memory_test.py"],
    tags = [
        "nomsan",  # 3p 'py/torch' error: use-of-uninitialized-value in reduced_float_type_copy
    ],
    deps = [
        "//perflab/symbolic:fake_mode",
        "//perflab/symbolic:memory_tracker",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//tests:seed_test_utils",
    ],
)

torch_tpu_py_test(
    name = "flops_test",
    srcs = ["flops_test.py"],
    tags = [
        "nomsan",  # 3p 'py/torch' error: use-of-uninitialized-value in reduced_float_type_copy
    ],
    deps = [
        "//perflab:model_helpers",
        "//perflab/core:context",
        "//perflab/core:descriptors",
        "//perflab/core:metrics",
        "//perflab/core:registry",
        "//perflab/core:target",
        "//perflab/core:workload",
        "//perflab/frameworks/torch:torch_device_ops",
        "//perflab/runner:flags",
        "//perflab/symbolic:flops",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:flagsaver",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//tests:seed_test_utils",
    ],
)

torch_tpu_py_test(
    name = "flops_gen_benchmarks_test",
    srcs = ["flops_gen_benchmarks_test.py"],
    data = [
        "//perflab/huggingface_transformers:model_configs_data",
        "//shims/model_configs:google_model_configs_data",
    ],
    notest_oss = True,  # NOTEST_OSS_OK=builds models from the internal in-tree model configs, which OSS does not export
    tags = [
        "nomsan",  # 3p 'py/torch' error: use-of-uninitialized-value in reduced_float_type_copy
    ],
    deps = [
        "//perflab:model_helpers",
        "//perflab/core:context",
        "//perflab/core:registry",
        "//perflab/core:target",
        "//perflab/models",
        "//perflab/runner:loader",
        "//perflab/symbolic:flops",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//tests:seed_test_utils",
    ],
)

torch_tpu_py_test(
    name = "measure_test",
    srcs = ["measure_test.py"],
    deps = [
        ":fakes",
        "//perflab:device_utils",
        "//perflab/core:config",
        "//perflab/core:device_ops",
        "//perflab/core:metrics",
        "//perflab/core:result",
        "//perflab/core:step_lib",
        "//perflab/core:workload",
        "//perflab/frameworks:probes",
        "//perflab/measure",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//tests:seed_test_utils",
    ],
)

torch_tpu_py_test(
    name = "model_helpers_test",
    srcs = ["model_helpers_test.py"],
    deps = [
        "//perflab:model_helpers",
        "//perflab/core:context",
        "//perflab/core:target",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//tests:seed_test_utils",
    ],
)

torch_tpu_py_test(
    name = "mode_test",
    srcs = ["mode_test.py"],
    tags = [
        "nomsan",  # 3p 'py/torch' error: use-of-uninitialized-value in reduced_float_type_copy
    ],
    deps = [
        "//perflab/core:mode",
        "//perflab/core:target",
        "//perflab/frameworks/torch:torch_framework",
        "//perflab/symbolic:fake_mode",
        "//perflab/symbolic:patches",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/execution_mode",
        "//tests:seed_test_utils",
    ],
)

torch_tpu_py_test(
    name = "models_presubmit_scope_test",
    srcs = ["models_presubmit_scope_test.py"],
    deps = [
        "//perflab/core:context",
        "//perflab/core:registry",
        "//perflab/core:target",
        "//perflab/models",
        "//perflab/runner:flags",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:flagsaver",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//tests:seed_test_utils",
    ],
)

torch_tpu_py_test(
    name = "registry_test",
    srcs = ["registry_test.py"],
    deps = [
        "//perflab/core:compile",
        "//perflab/core:context",
        "//perflab/core:descriptors",
        "//perflab/core:registry",
        "//perflab/core:target",
        "//perflab/core:workload",
        "//shims/absl_py/testing:absltest",
        "//src/torch_tpu",
        "//tests:seed_test_utils",
    ],
)

torch_tpu_py_test(
    name = "result_test",
    srcs = ["result_test.py"],
    deps = [
        "//perflab/core:config",
        "//perflab/core:context",
        "//perflab/core:metrics",
        "//perflab/core:mode",
        "//perflab/core:result",
        "//perflab/core:target",
        "//perflab/core:workload",
        "//perflab/runner:export",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/benchmarks:export_adapter",
        "//tests:seed_test_utils",
    ],
)

torch_tpu_py_test(
    name = "gen_benchmarks_presubmit_scope_test",
    srcs = ["gen_benchmarks_presubmit_scope_test.py"],
    data = [
        "//perflab/huggingface_transformers:model_configs_data",
        "//shims/model_configs:google_model_configs_data",
    ],
    notest_oss = True,  # NOTEST_OSS_OK=checks the internal in-tree model configs, which OSS does not export
    deps = [
        "//perflab/core:config",
        "//perflab/core:context",
        "//perflab/core:mode",
        "//perflab/core:registry",
        "//perflab/core:target",
        "//perflab/models",
        "//perflab/runner:flags",
        "//perflab/runner:planner",
        "//perflab/runner:sharding",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:flagsaver",
        "//shims/absl_py/testing:parameterized",
        "//src/torch_tpu",
        "//tests:seed_test_utils",
    ],
)

torch_tpu_py_test(
    name = "step_test",
    srcs = ["step_test.py"],
    tags = ["requires-tpu-v5lite"],
    deps = [
        "//perflab/core:compile",
        "//perflab/core:config",
        "//perflab/core:descriptors",
        "//perflab/core:device_ops",
        "//perflab/core:step_lib",
        "//perflab/core:target",
        "//perflab/frameworks/torch:torch_compile",
        "//perflab/frameworks/torch:torch_device_ops",
        "//perflab/frameworks/torch/steps",
        "//perflab/frameworks/torch/steps:decode",
        "//perflab/frameworks/torch/steps:single_trace_trainer_adapter",
        "//perflab/measure",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/utils:test_utils",
        "//tests:seed_test_utils",
        "@pypi//transformers",
    ],
)

torch_tpu_py_test(
    name = "decode_stepper_coverage_test",
    srcs = ["decode_stepper_coverage_test.py"],
    # Resolves model configs from module_registry's weights mirror, which is not
    # hermetic for TAP.
    notap = "reads model configs from external storage; run manually",
    shard_count = 4,
    tags = [
        "requires-net:external",
        "requires-tpu-v5lite",
    ],
    deps = [
        "//perflab/core:descriptors",
        "//perflab/core:target",
        "//perflab/frameworks/torch:torch_device_ops",
        "//perflab/frameworks/torch/steps:decode",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//tests:module_registry",
        "//tests:seed_test_utils",
        "@pypi//transformers",
    ],
)

torch_tpu_py_test(
    name = "target_test",
    srcs = ["target_test.py"],
    deps = [
        "//perflab/core:target",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//src/torch_tpu",
        "//tests:seed_test_utils",
    ],
)

torch_tpu_py_test(
    name = "torch_device_ops_test",
    srcs = ["torch_device_ops_test.py"],
    tags = ["requires-tpu-v5lite"],
    deps = [
        "//perflab:device_utils",
        "//perflab/core:device_ops",
        "//perflab/core:target",
        "//perflab/frameworks:probes",
        "//perflab/frameworks/torch:torch_device_ops",
        "//perflab/frameworks/torch:torch_framework",
        "//perflab/symbolic:fake_mode",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/sync",
        "//src/torch_tpu/_internal/utils:test_utils",
        "//tests:seed_test_utils",
    ],
)

torch_tpu_py_test(
    name = "compile_test",
    srcs = ["compile_test.py"],
    deps = [
        "//perflab/core:compile",
        "//perflab/core:descriptors",
        "//perflab/core:target",
        "//perflab/frameworks/torch:torch_compile",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/compile",
        "//src/torch_tpu/_internal/utils:test_utils",
        "//tests:seed_test_utils",
    ],
)

torch_tpu_py_test(
    name = "context_test",
    srcs = ["context_test.py"],
    deps = [
        "//perflab/core:context",
        "//perflab/core:target",
        "//perflab/core:workload",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//src/torch_tpu",
        "//tests:seed_test_utils",
    ],
)

torch_tpu_py_test(
    name = "discovery_test",
    srcs = ["discovery_test.py"],
    deps = [
        "//perflab/core:descriptors",  # build_cleaner: keep
        "//perflab/core:discovery",
        "//perflab/core:registry",
        "//perflab/runner:loader",
        "//shims/absl_py/testing:absltest",
        "//src/torch_tpu",
        "//tests:seed_test_utils",
    ],
)

internal_target(
    torch_tpu_py_test,
    name = "import_purity_test",
    srcs = ["import_purity_test.py"],
    autoload = False,
    data = [
        "//perflab/huggingface_transformers:model_configs_data",
        "//shims/model_configs:google_model_configs_data",
    ],
    # Avoids TOO_MANY_INPUT_FILES from torchtitan's sources.
    use_precompile = False,
    deps = [
        "//perflab/core:common",  # build_cleaner: keep
        "//perflab/core:compile",  # build_cleaner: keep
        "//perflab/core:config",  # build_cleaner: keep
        "//perflab/core:context",  # build_cleaner: keep
        "//perflab/core:descriptors",  # build_cleaner: keep
        "//perflab/core:device_ops",  # build_cleaner: keep
        "//perflab/core:discovery",  # build_cleaner: keep
        "//perflab/core:framework",  # build_cleaner: keep
        "//perflab/core:init",  # build_cleaner: keep
        "//perflab/core:metrics",  # build_cleaner: keep
        "//perflab/core:mode",  # build_cleaner: keep
        "//perflab/core:registry",  # build_cleaner: keep
        "//perflab/core:result",  # build_cleaner: keep
        "//perflab/core:step_lib",  # build_cleaner: keep
        "//perflab/core:target",  # build_cleaner: keep
        "//perflab/core:workload",  # build_cleaner: keep
        "//perflab/distributed_models",  # build_cleaner: keep
        "//perflab/distributed_models:muse_glimmer",  # build_cleaner: keep
        "//perflab/distributed_models:qwen3_8",  # build_cleaner: keep
        "//perflab/distributed_models:synthetic",  # build_cleaner: keep
        "//perflab/frameworks/torch/steps",  # build_cleaner: keep
        "//perflab/layers",  # build_cleaner: keep
        "//perflab/measure",  # build_cleaner: keep
        "//perflab/measure:init",  # build_cleaner: keep
        "//perflab/models",  # build_cleaner: keep
        "//perflab/models:muse_glimmer",  # build_cleaner: keep
        "//perflab/models:qwen3_8",  # build_cleaner: keep
        "//perflab/runner:executor_protocol",  # build_cleaner: keep
        "//perflab/runner:executors_init",  # build_cleaner: keep
        "//perflab/runner:export",  # build_cleaner: keep
        "//perflab/runner:flags",  # build_cleaner: keep
        "//perflab/runner:init",  # build_cleaner: keep
        "//perflab/runner:loader",  # build_cleaner: keep
        "//perflab/runner:planner",  # build_cleaner: keep
        "//perflab/runner:reporter",  # build_cleaner: keep
        "//perflab/runner:sharding",  # build_cleaner: keep
        "//perflab/runner:sweep",  # build_cleaner: keep
        "//shims/absl_py/flags",
        "//shims/absl_py/testing:absltest",
        "//src/torch_tpu",  # build_cleaner: keep
    ],
)

torch_tpu_py_test(
    name = "cases_test",
    srcs = ["cases_test.py"],
    deps = [
        "//perflab:batch_sweep_benchmarks",
        "//perflab:known_failures",
        "//perflab/core:config",
        "//perflab/core:context",
        "//perflab/core:descriptors",
        "//perflab/core:mode",
        "//perflab/core:registry",
        "//perflab/core:target",
        "//perflab/core:workload",
        "//perflab/runner:planner",
        "//perflab/runner:run_case",
        "//perflab/runner:sharding",
        "//shims/absl_py/testing:absltest",
        "//src/torch_tpu",
        "//tests:seed_test_utils",
    ],
)

torch_tpu_py_test(
    name = "workload_test",
    srcs = ["workload_test.py"],
    deps = [
        "//perflab/core:descriptors",
        "//perflab/core:metrics",
        "//perflab/core:workload",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//tests:seed_test_utils",
    ],
)

torch_tpu_py_test(
    name = "known_failures_test",
    srcs = ["known_failures_test.py"],
    deps = [
        "//perflab:known_failures",
        "//perflab/core:mode",
        "//perflab/core:target",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//src/torch_tpu",
        "//tests:seed_test_utils",
    ],
)

torch_tpu_py_test(
    name = "loss_test",
    srcs = ["loss_test.py"],
    deps = [
        "//perflab/frameworks/torch:loss",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//tests:seed_test_utils",
    ],
)

torch_tpu_py_test(
    name = "layer_utils_test",
    srcs = ["layer_utils_test.py"],
    deps = [
        "//perflab/layer_utils:builders",
        "//perflab/layer_utils:configs",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//tests:seed_test_utils",
    ],
)

torch_tpu_py_test(
    name = "layer_registration_test",
    srcs = ["layer_registration_test.py"],
    deps = [
        "//perflab/core:compile",
        "//perflab/core:context",
        "//perflab/core:descriptors",
        "//perflab/core:mode",
        "//perflab/core:registry",
        "//perflab/core:target",
        "//perflab/layer_utils:builders",
        "//perflab/layer_utils:configs",
        "//perflab/layer_utils:registration",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//tests:seed_test_utils",
    ],
)

torch_tpu_py_test(
    name = "layers_contract_test",
    srcs = ["layers_contract_test.py"],
    deps = [
        "//perflab/core:context",
        "//perflab/core:descriptors",
        "//perflab/core:mode",
        "//perflab/core:registry",
        "//perflab/core:target",
        "//perflab/layer_utils:builders",
        "//perflab/layer_utils:configs",
        "//perflab/layer_utils:registration",
        "//perflab/layers",
        "//perflab/models",
        "//perflab/runner:loader",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//tests:seed_test_utils",
    ],
)

torch_tpu_py_test(
    name = "distributed_llama_test",
    srcs = ["distributed_llama_test.py"],
    deps = [
        "//perflab/core:context",
        "//perflab/core:registry",
        "//perflab/core:target",
        "//perflab/distributed_models:llama",
        "//shims/absl_py/testing:absltest",
        "//src/torch_tpu",
        "//tests:seed_test_utils",
    ],
)

torch_tpu_py_test(
    name = "distributed_qwen_test",
    srcs = ["distributed_qwen_test.py"],
    deps = [
        "//perflab/core:context",
        "//perflab/core:registry",
        "//perflab/core:target",
        "//perflab/distributed_models:qwen",
        "//shims/absl_py/testing:absltest",
        "//src/torch_tpu",
        "//tests:seed_test_utils",
    ],
)

# torchtitan is not available in OSS.
internal_target(
    torch_tpu_py_test,
    name = "distributed_qwen3_8_test",
    timeout = "long",
    srcs = ["distributed_qwen3_8_test.py"],
    tags = ["requires-mem:28g"],
    # Fix to alleviate too many input files error (transformers + torchtitan).
    use_precompile = False,
    deps = [
        "//perflab/core:context",
        "//perflab/core:target",
        "//perflab/distributed_models:qwen3_8",
        "//perflab/model_utils:torchtitan_batching",
        "//perflab/model_utils:torchtitan_qwen3_5",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/distributed:multiprocessing",
        "//src/torch_tpu/_internal/utils:test_utils",
        "//tests:seed_test_utils",
        "//tests/distributed:distributed_utils",
    ],
)

internal_target(
    torch_tpu_py_test,
    name = "distributed_muse_glimmer_test",
    timeout = "long",
    srcs = ["distributed_muse_glimmer_test.py"],
    tags = ["requires-mem:28g"],
    use_precompile = False,
    deps = [
        "//perflab/core:context",
        "//perflab/core:target",
        "//perflab/distributed_models:muse_glimmer",
        "//perflab/model_utils:torchtitan_batching",
        "//perflab/model_utils:torchtitan_muse_glimmer",
        "//shims/absl_py/testing:absltest",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/distributed:multiprocessing",
        "//src/torch_tpu/_internal/utils:test_utils",
        "//tests:seed_test_utils",
        "//tests/distributed:distributed_utils",
    ],
)

# torchtitan (SimpleFSDP) is not available in OSS.
internal_target(
    torch_tpu_py_test,
    name = "distributed_synthetic_test",
    timeout = "long",
    srcs = ["distributed_synthetic_test.py"],
    shard_count = 3,
    tags = ["requires-mem:28g"],
    # Avoids TOO_MANY_INPUT_FILES from torchtitan's sources.
    use_precompile = False,
    deps = [
        "//perflab/core:context",
        "//perflab/core:registry",
        "//perflab/core:target",
        "//perflab/distributed_models:synthetic",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/distributed:multiprocessing",
        "//src/torch_tpu/_internal/utils:test_utils",
        "//tests:seed_test_utils",
        "//tests/distributed:distributed_utils",
    ],
)

torch_tpu_py_test(
    name = "runner_test",
    srcs = ["runner_test.py"],
    autoload = False,
    deps = [
        ":fakes",
        "//perflab:batch_sweep_benchmarks",
        "//perflab:run",
        "//perflab/core:config",
        "//perflab/core:context",
        "//perflab/core:descriptors",
        "//perflab/core:device_ops",
        "//perflab/core:discovery",
        "//perflab/core:metrics",
        "//perflab/core:mode",
        "//perflab/core:registry",
        "//perflab/core:result",
        "//perflab/core:target",
        "//perflab/core:workload",
        "//perflab/frameworks/torch:torch_framework",
        "//perflab/runner:cli",
        "//perflab/runner:executor_distributed",
        "//perflab/runner:executor_forkserver",
        "//perflab/runner:executor_inproc",
        "//perflab/runner:export",
        "//perflab/runner:loader",
        "//perflab/runner:planner",
        "//perflab/runner:reporter",
        "//perflab/runner:run_case",
        "//perflab/runner:sharding",
        "//perflab/runner:sweep",
        "//shims/absl_py/flags",
        "//shims/absl_py/logging",
        "//shims/absl_py/testing:absltest",
        "//shims/absl_py/testing:flagsaver",
        "//shims/absl_py/testing:parameterized",
        "//shims/torch:pytorch",
        "//src/torch_tpu",
        "//src/torch_tpu/_internal/distributed:multiprocessing",
        "//tests/distributed:worker_supervisor",
    ],
)

torch_tpu_package_end()
