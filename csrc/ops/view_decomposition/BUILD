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
    "torch_tpu_cc_library",
    "torch_tpu_cc_test",
    "torch_tpu_package_end",
)

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = ["//:__subpackages__"],
)

torch_tpu_cc_library(
    name = "strided_layout",
    srcs = ["strided_layout.cc"],
    hdrs = ["strided_layout.h"],
    deps = [
        "//csrc/common:dimension_types",
        "//csrc/common:to_string",
        "//shims/torch:aten_headers",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/container:inlined_vector",
        "@com_google_absl//absl/types:span",
    ],
)

torch_tpu_cc_test(
    name = "strided_layout_test",
    srcs = ["strided_layout_test.cc"],
    deps = [
        ":strided_layout",
        "//csrc/common:dimension_types",
        "//csrc/common:oss_test_main",
        "@com_google_absl//absl/types:span",
    ],
)

torch_tpu_cc_library(
    name = "view_primitive_error_utils",
    hdrs = ["view_primitive_error_utils.h"],
    deps = [
        ":strided_layout",
        "//csrc/common:to_string",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
    ],
)

torch_tpu_cc_test(
    name = "view_primitive_error_utils_test",
    srcs = ["view_primitive_error_utils_test.cc"],
    exec_properties = {
        "cpp_link.mem": "16g",  # Needed for asan.
    },
    requires_libtpu = True,
    deps = [
        ":reshape_primitive",
        ":strided_layout",
        ":view_primitive_error_utils",
        ":view_sequence",
        "//csrc/common:dimension_types",
        "//csrc/common:oss_test_main",
        "@com_google_absl//absl/types:span",
        "@llvm-project//mlir:IR",
    ],
)

torch_tpu_cc_library(
    name = "reshape_primitive",
    srcs = ["reshape_primitive.cc"],
    hdrs = ["reshape_primitive.h"],
    deps = [
        ":strided_layout",
        ":view_primitive_error_utils",
        "//csrc/common:dimension_types",
        "//csrc/common:error_utils",
        "//csrc/common:to_string",
        "//csrc/ops:op_builder_utils",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@llvm-project//mlir:IR",
        "@stablehlo//stablehlo/integrations/cpp/builder:mlir_builder",
    ],
)

torch_tpu_cc_test(
    name = "reshape_primitive_test",
    srcs = ["reshape_primitive_test.cc"],
    deps = [
        ":reshape_primitive",
        ":strided_layout",
        "//csrc/common:dimension_types",
        "//csrc/common:oss_test_main",
        "@com_google_absl//absl/types:span",
    ],
)

torch_tpu_cc_library(
    name = "transpose_primitive",
    srcs = ["transpose_primitive.cc"],
    hdrs = ["transpose_primitive.h"],
    deps = [
        ":strided_layout",
        ":view_primitive_error_utils",
        "//csrc/common:dimension_types",
        "//csrc/common:to_string",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status:statusor",
        "@stablehlo//stablehlo/integrations/cpp/builder:mlir_builder",
        "@stablehlo//stablehlo/integrations/cpp/builder:stablehlo_builder",
    ],
)

torch_tpu_cc_test(
    name = "transpose_primitive_test",
    srcs = ["transpose_primitive_test.cc"],
    deps = [
        ":strided_layout",
        ":transpose_primitive",
        "//csrc/common:oss_test_main",
    ],
)

torch_tpu_cc_library(
    name = "broadcast_primitive",
    srcs = ["broadcast_primitive.cc"],
    hdrs = ["broadcast_primitive.h"],
    deps = [
        ":strided_layout",
        ":view_primitive_error_utils",
        "//csrc/common:dimension_types",
        "//csrc/common:to_string",
        "//csrc/ops:op_builder_utils",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Support",
        "@stablehlo//stablehlo/integrations/cpp/builder:mlir_builder",
    ],
)

torch_tpu_cc_test(
    name = "broadcast_primitive_test",
    srcs = ["broadcast_primitive_test.cc"],
    deps = [
        ":broadcast_primitive",
        ":strided_layout",
        "//csrc/common:oss_test_main",
        "@com_google_absl//absl/types:span",
    ],
)

torch_tpu_cc_library(
    name = "slice_primitive",
    srcs = ["slice_primitive.cc"],
    hdrs = ["slice_primitive.h"],
    deps = [
        ":strided_layout",
        ":view_primitive_error_utils",
        "//csrc/common:dimension_types",
        "//csrc/common:error_utils",
        "//csrc/common:to_string",
        "//csrc/ops:op_builder_utils",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Support",
        "@stablehlo//:stablehlo_broadcast_lowering",
        "@stablehlo//stablehlo/integrations/cpp/builder:mlir_builder",
        "@stablehlo//stablehlo/integrations/cpp/builder:stablehlo_builder",
    ],
)

torch_tpu_cc_test(
    name = "slice_primitive_test",
    srcs = ["slice_primitive_test.cc"],
    deps = [
        ":slice_primitive",
        ":strided_layout",
        "//csrc/common:dimension_types",
        "//csrc/common:oss_test_main",
        "@com_google_absl//absl/types:span",
    ],
)

torch_tpu_cc_library(
    name = "pad_primitive",
    srcs = ["pad_primitive.cc"],
    hdrs = ["pad_primitive.h"],
    deps = [
        ":strided_layout",
        ":view_primitive_error_utils",
        "//csrc/common:dimension_types",
        "//csrc/common:to_string",
        "//csrc/ops:op_builder_utils",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status:statusor",
        "@llvm-project//mlir:IR",
        "@stablehlo//stablehlo/integrations/cpp/builder:mlir_builder",
        "@stablehlo//stablehlo/integrations/cpp/builder:stablehlo_builder",
    ],
)

torch_tpu_cc_test(
    name = "pad_primitive_test",
    srcs = ["pad_primitive_test.cc"],
    deps = [
        ":pad_primitive",
        ":strided_layout",
        "//csrc/common:oss_test_main",
        "@com_google_absl//absl/types:span",
    ],
)

torch_tpu_cc_library(
    name = "conj_primitive",
    hdrs = ["conj_primitive.h"],
    deps = [":strided_layout"],
)

torch_tpu_cc_library(
    name = "bitcast_primitive",
    srcs = ["bitcast_primitive.cc"],
    hdrs = ["bitcast_primitive.h"],
    deps = [
        ":strided_layout",
        ":view_primitive_error_utils",
        "//csrc/common:dimension_types",
        "//csrc/common:dtype",
        "//csrc/common:error_utils",
        "//csrc/common:static_shape_check",
        "//csrc/common:to_string",
        "//csrc/common:utils",
        "//csrc/ops:op_builder_utils",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@llvm-project//mlir:IR",
        "@stablehlo//stablehlo/integrations/cpp/builder:attr_type_builder_util",
        "@stablehlo//stablehlo/integrations/cpp/builder:mlir_builder",
        "@stablehlo//stablehlo/integrations/cpp/builder:stablehlo_builder",
    ],
)

torch_tpu_cc_test(
    name = "bitcast_primitive_test",
    srcs = ["bitcast_primitive_test.cc"],
    exec_properties = {
        "cpp_link.mem": "16g",  # Needed for asan.
    },
    requires_libtpu = True,
    deps = [
        ":bitcast_primitive",
        ":strided_layout",
        "//csrc/common:oss_test_main",
        "@stablehlo//stablehlo/integrations/cpp/builder:attr_type_builder_util",
    ],
)

torch_tpu_cc_library(
    name = "unfold_primitive",
    srcs = ["unfold_primitive.cc"],
    hdrs = ["unfold_primitive.h"],
    deps = [
        ":strided_layout",
        ":view_primitive_error_utils",
        "//csrc/common:dimension_types",
        "//csrc/common:utils",
        "//csrc/ops:op_builder_utils",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@llvm-project//mlir:IR",
        "@stablehlo//stablehlo/integrations/cpp/builder:mlir_builder",
        "@stablehlo//stablehlo/integrations/cpp/builder:stablehlo_builder",
    ],
)

torch_tpu_cc_test(
    name = "unfold_primitive_test",
    srcs = ["unfold_primitive_test.cc"],
    deps = [
        ":strided_layout",
        ":unfold_primitive",
        "//csrc/common:oss_test_main",
    ],
)

torch_tpu_cc_library(
    name = "view_sequence",
    srcs = ["view_sequence.cc"],
    hdrs = ["view_sequence.h"],
    deps = [
        ":bitcast_primitive",
        ":broadcast_primitive",
        ":conj_primitive",
        ":pad_primitive",
        ":reshape_primitive",
        ":slice_primitive",
        ":strided_layout",
        ":transpose_primitive",
        ":unfold_primitive",
        "//csrc/common:cache_key",
        "//csrc/common:dimension_types",
        "//csrc/common:dtype",
        "//csrc/common:error_utils",
        "//csrc/common:to_string",
        "//csrc/ops:op_builder_utils",
        "//csrc/ops:unary",
        "//shims/torch/c10/core:base_headers",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/container:inlined_vector",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:IR",
        "@stablehlo//stablehlo/integrations/cpp/builder:mlir_builder",
    ],
)

torch_tpu_cc_test(
    name = "view_sequence_test",
    srcs = ["view_sequence_test.cc"],
    exec_properties = {
        "cpp_link.mem": "16g",  # Needed for asan.
    },
    requires_libtpu = True,
    deps = [
        ":bitcast_primitive",
        ":broadcast_primitive",
        ":conj_primitive",
        ":pad_primitive",
        ":reshape_primitive",
        ":slice_primitive",
        ":strided_layout",
        ":transpose_primitive",
        ":unfold_primitive",
        ":view_sequence",
        "//csrc/common:cache_key",
        "//csrc/common:dimension_types",
        "//csrc/common:fingerprint_utils",
        "//csrc/common:oss_test_main",
        "//csrc/common:status_test_utils",
        "//csrc/ops:op_builder_utils",
        "//shims/torch:aten_headers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/types:span",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Support",
        "@stablehlo//:register",
        "@stablehlo//:stablehlo_broadcast_lowering",
        "@stablehlo//stablehlo/integrations/cpp/builder:attr_type_builder_util",
        "@stablehlo//stablehlo/integrations/cpp/builder:func_builder",
        "@stablehlo//stablehlo/integrations/cpp/builder:mlir_builder",
        "@stablehlo//stablehlo/integrations/cpp/builder:stablehlo_builder",
    ],
)

torch_tpu_cc_library(
    name = "decomposition",
    srcs = ["decomposition.cc"],
    hdrs = ["decomposition.h"],
    deps = [
        ":bitcast_primitive",
        ":broadcast_primitive",
        ":conj_primitive",
        ":pad_primitive",
        ":reshape_primitive",
        ":slice_primitive",
        ":strided_layout",
        ":transpose_primitive",
        ":unfold_primitive",
        ":view_sequence",
        "//csrc/common:dimension_types",
        "//csrc/common:dtype",
        "//csrc/common:error_utils",
        "//csrc/common:to_string",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/container:inlined_vector",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@stablehlo//stablehlo/integrations/cpp/builder:attr_type_builder_util",
    ],
)

torch_tpu_cc_test(
    name = "decomposition_test",
    srcs = ["decomposition_test.cc"],
    exec_properties = {
        "cpp_link.mem": "16g",  # Needed for asan.
    },
    requires_libtpu = True,
    deps = [
        ":bitcast_primitive",
        ":broadcast_primitive",
        ":conj_primitive",
        ":decomposition",
        ":pad_primitive",
        ":reshape_primitive",
        ":slice_primitive",
        ":strided_layout",
        ":transpose_primitive",
        ":unfold_primitive",
        ":view_sequence",
        "//csrc/common:dimension_types",
        "//csrc/common:dtype",
        "//csrc/common:error_utils",
        "//csrc/common:oss_test_main",
        "//csrc/common:status_test_utils",
        "//csrc/common:to_string",
        "//csrc/ops/stride:stride_helper",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@stablehlo//stablehlo/integrations/cpp/builder:attr_type_builder_util",
    ],
)

torch_tpu_cc_library(
    name = "inversion",
    srcs = ["inversion.cc"],
    hdrs = ["inversion.h"],
    deps = [
        ":bitcast_primitive",
        ":broadcast_primitive",
        ":conj_primitive",
        ":decomposition",
        ":pad_primitive",
        ":reshape_primitive",
        ":slice_primitive",
        ":strided_layout",
        ":transpose_primitive",
        ":unfold_primitive",
        ":view_primitive_error_utils",
        ":view_sequence",
        "//csrc/common:dimension_types",
        "//csrc/common:dtype",
        "//csrc/common:error_utils",
        "//csrc/common:shape",
        "//csrc/common:to_string",
        "//csrc/ops:op_builder_utils",
        "@com_google_absl//absl/container:inlined_vector",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@stablehlo//:stablehlo_broadcast_lowering",
        "@stablehlo//stablehlo/integrations/cpp/builder:attr_type_builder_util",
        "@stablehlo//stablehlo/integrations/cpp/builder:mlir_builder",
        "@stablehlo//stablehlo/integrations/cpp/builder:stablehlo_builder",
    ],
)

torch_tpu_cc_test(
    name = "inversion_test",
    srcs = ["inversion_test.cc"],
    exec_properties = {
        "cpp_link.mem": "16g",  # Needed for asan.
    },
    requires_libtpu = True,
    deps = [
        ":bitcast_primitive",
        ":conj_primitive",
        ":inversion",
        ":pad_primitive",
        ":reshape_primitive",
        ":slice_primitive",
        ":strided_layout",
        ":transpose_primitive",
        ":view_sequence",
        "//csrc/common:dimension_types",
        "//csrc/common:oss_test_main",
        "//csrc/common:shape",
        "//csrc/common:status_test_utils",
        "@com_google_absl//absl/types:span",
        "@stablehlo//stablehlo/integrations/cpp/builder:attr_type_builder_util",
    ],
)

torch_tpu_cc_library(
    name = "contiguous_to_view",
    srcs = ["contiguous_to_view.cc"],
    hdrs = ["contiguous_to_view.h"],
    deps = [
        ":decomposition",
        ":strided_layout",
        "//csrc/common:dimension_types",
        "//csrc/common:dtype",
        "//csrc/common:error_utils",
        "//csrc/common:layout_utils",
        "//csrc/common:to_string",
        "//csrc/common:utils",
        "//csrc/eager:device_buffer",
        "//csrc/eager:device_buffer_utils",
        "//csrc/eager:tensor_to_buffer",
        "//shims/torch:aten_headers",
        "//shims/torch/c10/core:base_headers",
        "//shims/torch/c10/util:base_headers",
        "//shims/torch/torch/headeronly:torch_headeronly",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@stablehlo//stablehlo/integrations/cpp/builder:attr_type_builder_util",
    ],
)

torch_tpu_cc_test(
    name = "contiguous_to_view_test",
    srcs = ["contiguous_to_view_test.cc"],
    exec_properties = {
        "cpp_link.mem": "16g",  # Needed for asan.
    },
    requires_libtpu = True,
    deps = [
        ":contiguous_to_view",
        "//csrc/common:dimension_types",
        "//csrc/common:error_utils",
        "//csrc/common:oss_test_main",
        "//csrc/common:status_test_utils",
        "//csrc/eager:device_buffer",
        "//csrc/eager:device_buffer_utils",
        "//csrc/eager:eager_mode",
        "//csrc/eager:tensor_to_buffer",
        "//csrc/ops:op_names",
        "//csrc/ops:python_context",
        "//shims/torch:aten_headers",
        "//shims/torch/c10/core:base_headers",
        "@stablehlo//stablehlo/integrations/cpp/builder:attr_type_builder_util",
    ],
)

torch_tpu_package_end()
