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

load("//build_files:build_defs.bzl", "torch_tpu_cc_library", "torch_tpu_cc_test", "torch_tpu_package_end")

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = ["//:__subpackages__"],
)

torch_tpu_cc_library(
    name = "lstm_common",
    srcs = ["lstm_common.cc"],
    hdrs = ["lstm_common.h"],
    deps = [
        "@stablehlo//stablehlo/integrations/cpp/builder:mlir_builder",
        "@stablehlo//stablehlo/integrations/cpp/builder:stablehlo_builder",
    ],
)

torch_tpu_cc_library(
    name = "lstm_aten_kernels",
    srcs = ["lstm_aten_kernels.cc"],
    hdrs = ["lstm_aten_kernels.h"],
    deps = [
        ":lstm_common",
        ":lstm_mosaic_kernels",
        "//csrc/common:aten_utils",
        "//csrc/common:cache_key",
        "//csrc/common:dimension_types",
        "//csrc/common:dtype",
        "//csrc/common:error_utils",
        "//csrc/common:fake_tensor_utils",
        "//csrc/common:fixed_size_span",
        "//csrc/common:op_name_stack",
        "//csrc/common:to_string",
        "//csrc/eager:device_buffer",
        "//csrc/eager:device_gen_impl",
        "//csrc/eager:op_dispatcher",
        "//csrc/eager:tensor_to_buffer",
        "//csrc/internal/device:vmem_capacity",
        "//csrc/ops:op_builder_utils",
        "//csrc/ops:op_names",
        "//csrc/ops:precision_context",
        "//csrc/ops:python_context",
        "//csrc/ops:rng_utils",
        "//csrc/ops/dropout",
        "//csrc/ops/macros:kernel",
        "//csrc/ops/reductions:sum",
        "//csrc/ops/uniform",
        "//shims/torch:aten_headers",
        "//shims/torch:torch_headers",
        "//shims/torch/c10/core:base_headers",
        "//shims/torch/c10/util:base_headers",
        "//shims/torch/torch/headeronly:torch_headeronly",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Support",
        "@stablehlo//:stablehlo_ops",
        "@stablehlo//stablehlo/integrations/cpp/builder:attr_type_builder_util",
        "@stablehlo//stablehlo/integrations/cpp/builder:mlir_builder",
        "@stablehlo//stablehlo/integrations/cpp/builder:stablehlo_builder",
    ],
)

torch_tpu_cc_library(
    name = "lstm_mosaic_kernels",
    srcs = ["lstm_mosaic_kernels.cc"],
    hdrs = ["lstm_mosaic_kernels.h"],
    deps = [
        "//csrc/common:dimension_types",
        "//csrc/common:error_utils",
        "//csrc/internal/mosaic:kiln_custom_call",
        "//csrc/internal/mosaic/kiln",
        "//csrc/ops:op_builder_utils",
        "//csrc/ops/reductions:sum",
        "//shims/torch/torch/headeronly:torch_headeronly",
        "@com_google_absl//absl/status:statusor",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:IR",
        "@stablehlo//:stablehlo_ops",
        "@stablehlo//stablehlo/integrations/cpp/builder:attr_type_builder_util",
        "@stablehlo//stablehlo/integrations/cpp/builder:mlir_builder",
        "@stablehlo//stablehlo/integrations/cpp/builder:stablehlo_builder",
    ],
)

torch_tpu_cc_test(
    name = "lstm_mosaic_kernels_test",
    srcs = ["lstm_mosaic_kernels_test.cc"],
    deps = [
        ":lstm_mosaic_kernels",
        "//csrc/common:oss_test_main",
        "//csrc/common:status_test_utils",
        "//csrc/internal/mosaic/kiln",
        "//shims/torch/torch/headeronly:torch_headeronly",
        "@com_google_absl//absl/status:status_matchers",
        "@stablehlo//:stablehlo_ops",
        "@xla//xla/hlo/testlib:filecheck",
    ],
)

torch_tpu_package_end()
