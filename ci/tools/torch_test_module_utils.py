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

"""Utilities to work with upstream PyTorch test modules."""

from collections.abc import Mapping
from typing import Final

# TODO(b/563402379): triage failures and enable all test modules.
DISABLED_TEST_MODULES: Final[frozenset[str]] = frozenset({
    # go/keep-sorted start
    "complex_tensor/test_complex_tensor",
    "distributed/_tools/test_runtime_estimator",
    "distributed/fsdp/test_fsdp_apply",
    "distributed/fsdp/test_fsdp_checkpoint",
    "distributed/fsdp/test_fsdp_clip_grad_norm",
    "distributed/fsdp/test_fsdp_comm",
    "distributed/fsdp/test_fsdp_core",
    "distributed/fsdp/test_fsdp_dtensor_state_dict",
    "distributed/fsdp/test_fsdp_exec_order",
    "distributed/fsdp/test_fsdp_fine_tune",
    "distributed/fsdp/test_fsdp_input",
    "distributed/fsdp/test_fsdp_multiple_forward",
    "distributed/fsdp/test_fsdp_multiple_wrapping",
    "distributed/fsdp/test_fsdp_overlap",
    "distributed/fsdp/test_fsdp_pure_fp16",
    "distributed/fsdp/test_fsdp_traversal",
    "distributed/fsdp/test_fsdp_uneven",
    "distributed/fsdp/test_hsdp_dtensor_state_dict",
    "distributed/tensor/test_dtensor_ops",
    "distributed/test_backends",
    "distributed/test_functional_api",
    "distributed/test_functional_differentials",
    "distributed/test_local_tensor",
    "distributions/test_distributions",
    "dynamo/test_aot_autograd",
    "dynamo/test_dynamo_decompositions",
    "dynamo/test_dynamo_ops",
    "export/test_hop",
    "export/test_opinfo_schema",
    "export/test_torchbind",
    "functorch/test_control_flow",
    "functorch/test_ops",
    "functorch/test_vmap",
    "higher_order_ops/test_print",
    "higher_order_ops/test_with_effects",
    "inductor/test_compiled_optimizers",
    "inductor/test_custom_lowering",
    "inductor/test_debug_trace",
    "inductor/test_decompose_mem_bound_mm",
    "inductor/test_device_assert",
    "inductor/test_flex_decoding",
    "inductor/test_fp8",
    "inductor/test_inductor_scheduler",
    "inductor/test_torchbind",
    "inductor/test_torchinductor_opinfo",
    "inductor/test_unbacked_symints",
    "lazy/test_ts_opinfo",
    "profiler/test_kineto_registration",
    "profiler/test_memory_profiler",
    "profiler/test_profiler_tree",
    "python_native/test_tensor_utils",
    "test_binary_ufuncs",
    "test_complex",
    "test_decomp",
    "test_foreach",
    "test_linalg",
    "test_masked",
    "test_maskedtensor",
    "test_meta",
    "test_modules",
    "test_multiprocessing",
    "test_nestedtensor",
    "test_ops",
    "test_ops_fwd_gradients",
    "test_ops_gradients",
    "test_overrides",
    "test_reductions",
    "test_rounded_conversion",
    "test_scatter_gather_ops",
    "test_schema_check",
    "test_segment_reductions",
    "test_sparse",
    "test_sparse_csr",
    "test_spectral_ops",
    "test_stateless_rng",
    "test_stream",
    "test_tensor_creation_ops",
    "test_unary_ufuncs",
    # go/keep-sorted end
})

# Mapping from test module names to reasons why they are disabled in
# Google-internal builds only. These test modules fail due to Google-specific
# test environment issues and still run in OSS.
GOOGLE_INTERNAL_DISABLED_TEST_MODULES: Final[Mapping[str, str]] = {
    # go/keep-sorted start
    "inductor/test_compiled_autograd": (
        "Inductor CPU backend requires a C++ compiler."
    ),
    "python_native/test_aot_manifest": (
        "torch_test_runner rewrites sys.argv[0] to the .py module, leaving"
        " sys.executable unexecutable for subprocess.run."
    ),
    # go/keep-sorted end
}

# Mapping from test module names to number of shards.
# Per https://bazel.build/reference/be/common-definitions#common-attributes-tests,
# Bazel accepts shard counts in the range of [1, 50].
TEST_MODULE_SHARDS: Final[Mapping[str, int]] = {
    # go/keep-sorted start
    "dynamo/test_misc": 8,
    "functorch/test_eager_transforms": 2,
    "inductor/test_compiled_optimizers": 8,
    "inductor/test_torchinductor_opinfo": 16,
    "inductor/test_torchinductor_opinfo_properties": 8,
    "nn/test_convolution": 8,
    "nn/test_embedding": 8,
    "nn/test_pooling": 5,
    "profiler/test_profiler": 4,
    "test_ao_sparsity": 3,
    "test_binary_ufuncs": 8,
    "test_decomp": 50,
    "test_expanded_weights": 4,
    "test_foreach": 4,
    "test_indexing": 8,
    "test_linalg": 4,
    "test_meta": 30,
    "test_modules": 2,
    "test_nestedtensor": 5,
    "test_nn": 10,
    "test_ops": 50,
    "test_ops_fwd_gradients": 5,
    "test_ops_gradients": 20,
    "test_optim": 2,
    "test_overrides": 15,
    "test_reductions": 2,
    "test_scatter_gather_ops": 8,
    "test_shape_ops": 2,
    "test_sort_and_select": 6,
    "test_tensor_creation_ops": 8,
    "test_testing": 4,
    "test_torch": 4,
    "test_type_promotion": 4,
    "test_unary_ufuncs": 50,
    "test_utils": 4,
    "test_view_ops": 4,
    # go/keep-sorted end
}

# Test modules with no device-generic tests for TPU, including
#   1. Test modules specific to non-TPU accelerators, e.g. NCCL for Nvidia GPU.
#   2. Test modules where every test class is labelled for other hardware or
#      as GENERIC, so no TPU variant is instantiated.
_ACCELERATOR_SPECIFIC_TEST_MODULES: Final[frozenset[str]] = frozenset({
    # go/keep-sorted start
    "cpp_extensions/open_registration_extension/torch_openreg/tests/test_ops",
    "distributed/algorithms/ddp_comm_hooks/test_ddp_hooks",
    "distributed/launcher/test_run",
    "distributed/test_c10d_hooks",
    "distributed/test_c10d_nccl2",
    "distributed/test_c10d_nccl_single_rank",
    "distributed/test_ce_colls",
    "distributed/test_cupy_as_tensor",
    "distributed/test_data_parallel",
    "distributed/test_dynamo_distributed",
    "distributed/test_nccl",
    "distributed/test_overlap_bucketing_unit",
    "distributed/test_symmetric_memory",
    "distributed/test_token_switch",
    "dynamo/test_compiler_bisector",
    "dynamo/test_cudagraphs",
    "dynamo/test_fx_graph_runnable",
    "dynamo/test_getitem",
    "dynamo/test_higher_order_ops",
    "dynamo/test_user_defined_object",
    "dynamo/test_wrap_inductor_compiled_regions",
    "export/test_export_opinfo",
    "export/test_nativert",
    "functorch/test_ac",
    "functorch/test_aotdispatch",
    "functorch/test_compile_to_python",
    "higher_order_ops/test_inline_asm_elementwise",
    "higher_order_ops/test_invoke_quant",
    "inductor/test_analysis",
    "inductor/test_aoti_torchbind_constants",
    "inductor/test_avoid_modular_indexing",
    "inductor/test_b2b_gemm",
    "inductor/test_best_config",
    "inductor/test_ck_backend",
    "inductor/test_config",
    "inductor/test_cpu_flash_attention_decomposition",
    "inductor/test_cpu_select_algorithm",
    "inductor/test_cudacodecache",
    "inductor/test_cudagraph_trees",
    "inductor/test_custom_partitioner_fn",
    "inductor/test_extra_kernel_configs",
    "inductor/test_flex_flash",
    "inductor/test_flex_gemm",
    "inductor/test_flydsl_flex_attention",
    "inductor/test_flydsl_grouped_scheduler",
    "inductor/test_flydsl_template",
    "inductor/test_fuzzer",
    "inductor/test_gpu_select_algorithm",
    "inductor/test_inplace_padding",
    "inductor/test_mem_estimation",
    "inductor/test_memory",
    "inductor/test_memory_planning",
    "inductor/test_metrics",
    "inductor/test_minifier_isolate",
    "inductor/test_mix_order_reduction",
    "inductor/test_mkldnn_pattern_matcher",
    "inductor/test_nan_check_codegen",
    "inductor/test_native_matmul",
    "inductor/test_needs_exact_strides",
    "inductor/test_nested_reduction_lanes",
    "inductor/test_nv_universal_gemm",
    "inductor/test_online_softmax",
    "inductor/test_op_dtype_prop",
    "inductor/test_optimize_loop_body",
    "inductor/test_pad_as_cat",
    "inductor/test_padding",
    "inductor/test_persistent_reduction_lanes",
    "inductor/test_profiler",
    "inductor/test_quantization",
    "inductor/test_regional_aoti",
    "inductor/test_reorder_for_locality_in_training",
    "inductor/test_selective_lowering",
    "inductor/test_smoke",
    "inductor/test_snode_runtime",
    "inductor/test_split_cat_fx_aten_passes",
    "inductor/test_static_triton_launcher",
    "inductor/test_strict_numerics",
    "inductor/test_symm_mem_registry",
    "inductor/test_symmetric_mm",
    "inductor/test_torchinductor",
    "inductor/test_torchinductor_codegen_config_overrides",
    "inductor/test_torchinductor_codegen_dynamic_shapes",
    "inductor/test_torchinductor_dynamic_shapes",
    "inductor/test_triton_helpers",
    "inductor/test_triton_syntax",
    "lazy/test_reuse_ir",
    "nn/attention/test_cudnn",
    "nn/attention/test_fa3",
    "nn/attention/test_fa4",
    "profiler/test_kineto",
    "profiler/test_trace_validator",
    "python_native/test_native_aot_bmm",
    "python_native/test_pointwise_cutedsl",
    "python_native/test_pointwise_kernel",
    "python_native/test_pointwise_tma",
    "python_native/test_rmsnorm_cutedsl",
    "python_native/test_rng_dsl",
    "quantization/core/test_quantized_op",
    "test_cow",
    "test_cpp_extensions_aot",
    "test_cuda",
    "test_cudnn_sdpa",
    "test_flop_counter",
    "test_functionalization_of_rng_ops",
    "test_fx",
    "test_fx_experimental",
    "test_gpu_trace",
    "test_jit_fuser_te",
    "test_jit_llga_fuser",
    "test_jiterator",
    "test_mkldnn",
    "test_mps",
    "test_multigpu",
    "test_ops_unbacked",
    "test_quantize_tensor",
    "test_varlen_attention",
    "test_xpu",
    "xpu/test_conv",
    "xpu/test_fusion",
    "xpu/test_gemm",
    "xpu/test_lstm",
    "xpu/test_transformers",
    # go/keep-sorted end
})

# Test modules that cannot run in TorchTPU test environment.
_UNRUNNABLE_TEST_MODULES: Final[frozenset[str]] = frozenset({
    # go/keep-sorted start
    # Tests a mock OpenReg device backend, which conflicts with TorchTPU
    # PrivateUse1 registration.
    "cpp_extensions/open_registration_extension/torch_openreg/tests/test_testing",
    # Invokes pip and compiles a Python wheel dynamically during setUpClass.
    "cpp_extensions/python_agnostic_extension/test/test_python_agnostic",
    # Compiles and loads a C++ extension at import time.
    "cpp_extensions/test_libtorch_agnostic",
    # Requires at least 2 accelerator devices (@skip_if_lt_x_gpu(2)).
    "distributed/_composable/fsdp/test_fully_shard_ignore_params",
    # Requires at least 4 accelerator devices (@skip_if_lt_x_gpu(4)).
    "distributed/_composable/fsdp/test_fully_shard_spmd_types",
    # Requires at least 2 accelerator devices (@skip_if_lt_x_gpu(WORLD_SIZE)).
    "distributed/algorithms/test_join",
    # Spawns 4 worker processes (world_size=NUM_DEVICES): workers bypass
    # torch_test_runner's upfront PrivateUse1TestBase.setUpClass()
    # (AttributeError in __mp_main__) and collide on the single /dev/vfio/*
    # device held by the parent process.
    "distributed/checkpoint/test_async_process_executor",
    # Unconditionally skipped on Linux (pytorch#144918) and requires >=2
    # devices.
    "distributed/fsdp/test_distributed_checkpoint",
    # Requires at least 2 accelerator devices (@skip_if_lt_x_gpu(2)).
    "distributed/fsdp/test_fsdp_backward_prefetch",
    # Requires at least 2 accelerator devices (@skip_if_lt_x_gpu(2)).
    "distributed/fsdp/test_fsdp_freezing_weights",
    # Requires at least 2 accelerator devices (@skip_if_lt_x_gpu(2)).
    "distributed/fsdp/test_fsdp_grad_acc",
    # Spawns 2-4 worker processes (world_size=2/4): workers bypass
    # torch_test_runner's upfront PrivateUse1TestBase.setUpClass()
    # (AttributeError in __mp_main__) and collide on the single /dev/vfio/*
    # device held by the parent process.
    "distributed/tensor/test_math_ops",
    # Spawns 4 worker processes (world_size=4): workers bypass
    # torch_test_runner's upfront PrivateUse1TestBase.setUpClass()
    # (AttributeError in __mp_main__).
    "distributed/tensor/test_view_ops",
    # Requires at least 4 accelerator devices (@skip_if_lt_x_gpu(4)).
    "distributed/test_collective_utils",
    # Only runnable via test_jit.py.
    "jit/test_dtype_analysis",
    # Requires onnxruntime to validate ONNX export operator.
    "onnx/test_op_consistency",
    # Requires onnxruntime and onnxscript reference runtimes.
    "onnx/torchlib/test_ops",
    # Compiles native C++ extension code.
    "profiler/test_cpp_thread",
    # Only runnable via test_quantization.py.
    "quantization/fx/test_numeric_suite_fx",
    # Only runnable via test_quantization.py.
    "quantization/fx/test_quantize_fx",
    # Spawns an external benchmark subprocess with --gpu flags.
    "test_functional_autograd_benchmark",
    # Requires multiple accelerator devices (TEST_MULTIACCELERATOR).
    "test_stateless",
    # go/keep-sorted end
})

# Test modules for PyTorch features unsupported by TorchTPU.
_UNSUPPORTED_TEST_MODULES: Final[frozenset[str]] = frozenset({
    # go/keep-sorted start
    # Tests OpInfo operators with TorchScript, which is deprecated in PyTorch.
    "test_ops_jit",
    # go/keep-sorted end
})

EXCLUDED_TEST_MODULES: Final[frozenset[str]] = (
    _ACCELERATOR_SPECIFIC_TEST_MODULES
    | _UNSUPPORTED_TEST_MODULES
    | _UNRUNNABLE_TEST_MODULES
)
