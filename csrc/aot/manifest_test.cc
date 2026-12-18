/*
 * Copyright 2026 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "csrc/aot/manifest.h"

#include <cstdint>
#include <exception>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/status_test_utils.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "torch/headeronly/core/ScalarType.h"
#include "tsl/platform/path.h"
#include "xla/tsl/platform/env.h"

namespace torch_tpu::aot {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::Not;
using ::testing::ThrowsMessage;

constexpr const char* kValidManifestJson = R"json({
  "schema_version": 1,
  "model_name": "mlp",
  "executable_file": "mlp.pjrt",
  "stablehlo_file": "mlp.stablehlo.mlirbc",
  "compat_policy": "fail_closed",
  "weights_blob_file": "mlp_weights.blob",
  "weights_blob_size": 64,
  "compatibility": {
    "torchtpu_binary_version": 6,
    "pjrt_version": "TPU PJRT 1.0",
    "libtpu_version": "",
    "xla_flags": "",
    "libtpu_init_args": "",
    "target_device_kind": "TPU v5 lite",
    "num_devices": 1
  },
  "in_spec": "in_spec_str",
  "out_spec": "out_spec_str",
  "updates_default_generator_state": true,
  "mlir_output_count": 3,
  "constants": [
    {
      "name": "p_weight",
      "original_fqn": "linear.weight",
      "kind": "parameter",
      "dtype": "bfloat16",
      "shape": [4, 8],
      "blob_offset": 0,
      "blob_nbytes": 64
    }
  ],
  "user_inputs": [
    {
      "name": "x",
      "dtype": "float32",
      "shape": [2, 4]
    }
  ],
  "pjrt_inputs": [
    {"kind": "constant", "index": 0},
    {"kind": "user_input", "index": 0}
  ],
  "buffer_mutations": [
    {"mlir_output_idx": 1, "constant_idx": 0}
  ],
  "user_input_mutations": [
    {"mlir_output_idx": 2, "user_input_idx": 0}
  ],
  "user_outputs": [
    {
      "mlir_output_idx": 0,
      "dtype": "float32",
      "shape": [2, 8],
      "stride": [1, 2],
      "storage_offset": 0
    }
  ]
})json";

TEST(ManifestTest, ParsesValidManifestAndFile) {
  TT_ASSERT_OK_AND_ASSIGN(const TpuAotManifest m,
                          ParseTpuAotManifest(kValidManifestJson));
  EXPECT_EQ(m.schema_version, 1);
  EXPECT_EQ(m.model_name, "mlp");
  EXPECT_FALSE(m.has_shape_buckets);
  ASSERT_EQ(m.buckets.size(), 1);
  EXPECT_EQ(m.buckets[0].executable_file, "mlp.pjrt");
  EXPECT_EQ(m.compat_policy, CompatPolicy::kFailClosed);
  EXPECT_EQ(m.weights_blob_size, 64);
  EXPECT_TRUE(m.buckets[0].updates_default_generator_state);
  EXPECT_EQ(m.buckets[0].mlir_output_count, 3);
  ASSERT_EQ(m.constants.size(), 1);
  EXPECT_EQ(m.constants[0].dtype, at::ScalarType::BFloat16);
  EXPECT_THAT(m.constants[0].shape, ElementsAre(4, 8));
  ASSERT_EQ(m.buckets[0].user_inputs.size(), 1);
  EXPECT_EQ(m.buckets[0].user_inputs[0].dtype, at::ScalarType::Float);
  ASSERT_EQ(m.buckets[0].pjrt_inputs.size(), 2);
  EXPECT_EQ(m.buckets[0].pjrt_inputs[0].kind, PjrtInputKind::kConstant);
  EXPECT_EQ(m.buckets[0].pjrt_inputs[1].kind, PjrtInputKind::kUserInput);
  ASSERT_EQ(m.buckets[0].user_outputs.size(), 1);
  EXPECT_THAT(m.buckets[0].user_outputs[0].stride, ElementsAre(1, 2));

  const std::string path =
      tsl::io::JoinPath(testing::TempDir(), "valid_tpu_manifest.json");
  ASSERT_THAT(
      tsl::WriteStringToFile(tsl::Env::Default(), path, kValidManifestJson),
      IsOk());
  TT_ASSERT_OK_AND_ASSIGN(const TpuAotManifest from_file,
                          LoadTpuAotManifestFromFile(path));
  EXPECT_EQ(from_file.model_name, "mlp");

  EXPECT_THAT(LoadTpuAotManifestFromFile(
                  tsl::io::JoinPath(testing::TempDir(), "missing.json")),
              StatusIs(error::kNotFound,
                       HasSubstr("failed to open tpu_manifest.json")));
}

TEST(ManifestTest, ValidatesRelativeArtifactPaths) {
  EXPECT_THAT(ValidateRelativeArtifactPath("model.pjrt"), IsOk());
  EXPECT_THAT(ValidateRelativeArtifactPath("sub/model.pjrt"), IsOk());
  EXPECT_THAT(ValidateRelativeArtifactPath(""),
              StatusIs(error::kInvalidArgument,
                       HasSubstr("expected relative artifact path")));
  EXPECT_THAT(ValidateRelativeArtifactPath("/etc/passwd"),
              StatusIs(error::kInvalidArgument,
                       HasSubstr("expected relative artifact path")));
  EXPECT_THAT(ValidateRelativeArtifactPath("."),
              StatusIs(error::kInvalidArgument,
                       HasSubstr("escapes package directory")));
  EXPECT_THAT(ValidateRelativeArtifactPath(".."),
              StatusIs(error::kInvalidArgument,
                       HasSubstr("escapes package directory")));
  EXPECT_THAT(ValidateRelativeArtifactPath("../escape.pjrt"),
              StatusIs(error::kInvalidArgument,
                       HasSubstr("escapes package directory")));
  EXPECT_THAT(ValidateRelativeArtifactPath("sub/../../escape.pjrt"),
              StatusIs(error::kInvalidArgument,
                       HasSubstr("escapes package directory")));
  EXPECT_THAT(ValidateRelativeArtifactPath("sub\\model.pjrt"),
              StatusIs(error::kInvalidArgument, HasSubstr("backslashes")));
  EXPECT_THAT(ValidateRelativeArtifactPath(std::string_view(".\0", 2)),
              StatusIs(error::kInvalidArgument, HasSubstr("NUL bytes")));
}

TEST(ManifestTest, RejectsInvalidJsonSchemaBoundsAndOverflows) {
  struct InvalidCase {
    std::string_view name;
    std::string_view json;
    std::string_view expected_substr;
  };
  constexpr InvalidCase kInvalidCases[] = {
      {"invalid_json", "{not json", "invalid JSON syntax"},
      {"wrong_schema_version", R"json({"schema_version": 99})json",
       "schema_version"},
      {"recompile_missing_stablehlo", R"json({
        "schema_version": 1,
        "model_name": "m",
        "executable_file": "m.pjrt",
        "compat_policy": "recompile_from_stablehlo",
        "compatibility": {
          "torchtpu_binary_version": 6,
          "pjrt_version": "v",
          "target_device_kind": "TPU v5 lite",
          "num_devices": 1
        },
        "in_spec": "i",
        "out_spec": "o",
        "mlir_output_count": 1
      })json",
       "stablehlo_file"},
      {"missing_target_device_kind", R"json({
        "schema_version": 1,
        "model_name": "m",
        "executable_file": "m.pjrt",
        "compatibility": {
          "torchtpu_binary_version": 6,
          "pjrt_version": "v",
          "num_devices": 1
        },
        "in_spec": "i",
        "out_spec": "o",
        "mlir_output_count": 1
      })json",
       "target_device_kind"},
      {"empty_target_device_kind", R"json({
        "schema_version": 1,
        "model_name": "m",
        "executable_file": "m.pjrt",
        "compatibility": {
          "torchtpu_binary_version": 6,
          "pjrt_version": "v",
          "target_device_kind": "",
          "num_devices": 1
        },
        "in_spec": "i",
        "out_spec": "o",
        "mlir_output_count": 1
      })json",
       "target_device_kind"},
      {"zero_num_devices", R"json({
        "schema_version": 1,
        "model_name": "m",
        "executable_file": "m.pjrt",
        "compatibility": {
          "torchtpu_binary_version": 6,
          "pjrt_version": "v",
          "target_device_kind": "TPU v5 lite",
          "num_devices": 0
        },
        "in_spec": "i",
        "out_spec": "o",
        "mlir_output_count": 1
      })json",
       "expected num_devices to be >= 1, got 0"},
      {"escaping_executable_file", R"json({
        "schema_version": 1,
        "model_name": "m",
        "executable_file": "../escape.pjrt",
        "compatibility": {
          "torchtpu_binary_version": 6,
          "pjrt_version": "v",
          "target_device_kind": "TPU v5 lite",
          "num_devices": 1
        },
        "in_spec": "i",
        "out_spec": "o",
        "mlir_output_count": 1
      })json",
       "escapes package directory"},
      {"nul_executable_file", R"json({
        "schema_version": 1,
        "model_name": "m",
        "executable_file": ".\u0000",
        "compatibility": {
          "torchtpu_binary_version": 6,
          "pjrt_version": "v",
          "target_device_kind": "TPU v5 lite",
          "num_devices": 1
        },
        "in_spec": "i",
        "out_spec": "o",
        "mlir_output_count": 1
      })json",
       "NUL bytes"},
      {"blob_range_exceeds_size", R"json({
        "schema_version": 1,
        "model_name": "m",
        "executable_file": "m.pjrt",
        "weights_blob_size": 16,
        "compatibility": {
          "torchtpu_binary_version": 6,
          "pjrt_version": "v",
          "target_device_kind": "TPU v5 lite",
          "num_devices": 1
        },
        "in_spec": "i",
        "out_spec": "o",
        "mlir_output_count": 1,
        "constants": [{
          "name": "c",
          "original_fqn": "c",
          "kind": "parameter",
          "dtype": "float32",
          "shape": [4, 4],
          "blob_offset": 8,
          "blob_nbytes": 64
        }]
      })json",
       "weights_blob_size"},
      {"user_output_idx_oob", R"json({
        "schema_version": 1,
        "model_name": "m",
        "executable_file": "m.pjrt",
        "compatibility": {
          "torchtpu_binary_version": 6,
          "pjrt_version": "v",
          "target_device_kind": "TPU v5 lite",
          "num_devices": 1
        },
        "in_spec": "i",
        "out_spec": "o",
        "mlir_output_count": 1,
        "user_outputs": [{
          "mlir_output_idx": 5,
          "dtype": "float32",
          "shape": [2],
          "stride": [1],
          "storage_offset": 0
        }]
      })json",
       "out of bounds"},
      {"blob_nbytes_mismatch", R"json({
        "schema_version": 1,
        "model_name": "m",
        "executable_file": "m.pjrt",
        "weights_blob_size": 16,
        "compatibility": {
          "torchtpu_binary_version": 6,
          "pjrt_version": "v",
          "target_device_kind": "TPU v5 lite",
          "num_devices": 1
        },
        "in_spec": "i",
        "out_spec": "o",
        "mlir_output_count": 1,
        "constants": [{
          "name": "c",
          "original_fqn": "c",
          "kind": "parameter",
          "dtype": "float32",
          "shape": [4],
          "blob_offset": 0,
          "blob_nbytes": 8
        }]
      })json",
       "expected blob_nbytes 16 for constant 'c', got 8"},
      {"fp4_0d_shape", R"json({
        "schema_version": 1,
        "model_name": "m",
        "executable_file": "m.pjrt",
        "weights_blob_size": 0,
        "compatibility": {
          "torchtpu_binary_version": 6,
          "pjrt_version": "v",
          "target_device_kind": "TPU v5 lite",
          "num_devices": 1
        },
        "in_spec": "i",
        "out_spec": "o",
        "mlir_output_count": 1,
        "constants": [{
          "name": "fp4",
          "original_fqn": "fp4",
          "kind": "parameter",
          "dtype": "float4_e2m1fn_x2",
          "shape": [],
          "blob_offset": 0,
          "blob_nbytes": 0
        }]
      })json",
       "expected float4_e2m1fn_x2 tensor to be >= 1D, got 0D"},
      {"weights_blob_file_with_zero_size", R"json({
        "schema_version": 1,
        "model_name": "m",
        "executable_file": "m.pjrt",
        "weights_blob_file": "unused.blob",
        "weights_blob_size": 0,
        "compatibility": {
          "torchtpu_binary_version": 6,
          "pjrt_version": "v",
          "target_device_kind": "TPU v5 lite",
          "num_devices": 1
        },
        "in_spec": "i",
        "out_spec": "o",
        "mlir_output_count": 1
      })json",
       "weights_blob_file"},
      {"negative_output_stride", R"json({
        "schema_version": 1,
        "model_name": "m",
        "executable_file": "m.pjrt",
        "compatibility": {
          "torchtpu_binary_version": 6,
          "pjrt_version": "v",
          "target_device_kind": "TPU v5 lite",
          "num_devices": 1
        },
        "in_spec": "i",
        "out_spec": "o",
        "mlir_output_count": 1,
        "user_outputs": [{
          "mlir_output_idx": 0,
          "dtype": "float32",
          "shape": [2],
          "stride": [-1],
          "storage_offset": 0
        }]
      })json",
       ">= 0"},
      {"overflow_output_storage_offset", R"json({
        "schema_version": 1,
        "model_name": "m",
        "executable_file": "m.pjrt",
        "compatibility": {
          "torchtpu_binary_version": 6,
          "pjrt_version": "v",
          "target_device_kind": "TPU v5 lite",
          "num_devices": 1
        },
        "in_spec": "i",
        "out_spec": "o",
        "mlir_output_count": 1,
        "user_outputs": [{
          "mlir_output_idx": 0,
          "dtype": "float32",
          "shape": [4],
          "stride": [1],
          "storage_offset": 9223372036854775807
        }]
      })json",
       "user_outputs strided view extent"},
      {"overflow_output_stride", R"json({
        "schema_version": 1,
        "model_name": "m",
        "executable_file": "m.pjrt",
        "compatibility": {
          "torchtpu_binary_version": 6,
          "pjrt_version": "v",
          "target_device_kind": "TPU v5 lite",
          "num_devices": 1
        },
        "in_spec": "i",
        "out_spec": "o",
        "mlir_output_count": 1,
        "user_outputs": [{
          "mlir_output_idx": 0,
          "dtype": "float32",
          "shape": [4],
          "stride": [4611686018427387904],
          "storage_offset": 0
        }]
      })json",
       "user_outputs strided view extent"},
      {"overflow_output_shape_bytes", R"json({
        "schema_version": 1,
        "model_name": "m",
        "executable_file": "m.pjrt",
        "compatibility": {
          "torchtpu_binary_version": 6,
          "pjrt_version": "v",
          "target_device_kind": "TPU v5 lite",
          "num_devices": 1
        },
        "in_spec": "i",
        "out_spec": "o",
        "mlir_output_count": 1,
        "user_outputs": [{
          "mlir_output_idx": 0,
          "dtype": "float32",
          "shape": [4611686018427387904, 4],
          "stride": [4, 1],
          "storage_offset": 0
        }]
      })json",
       "overflows"},
      {"overflow_output_stride_1byte_int8", R"json({
        "schema_version": 1,
        "model_name": "m",
        "executable_file": "m.pjrt",
        "compatibility": {
          "torchtpu_binary_version": 6,
          "pjrt_version": "v",
          "target_device_kind": "TPU v5 lite",
          "num_devices": 1
        },
        "in_spec": "i",
        "out_spec": "o",
        "mlir_output_count": 1,
        "user_outputs": [{
          "mlir_output_idx": 0,
          "dtype": "int8",
          "shape": [2],
          "stride": [576460752303423488],
          "storage_offset": 0
        }]
      })json",
       "user_outputs strided view extent"},
      {"non_contiguous_float4_output", R"json({
        "schema_version": 1,
        "model_name": "m",
        "executable_file": "m.pjrt",
        "compatibility": {
          "torchtpu_binary_version": 6,
          "pjrt_version": "v",
          "target_device_kind": "TPU v5 lite",
          "num_devices": 1
        },
        "in_spec": "i",
        "out_spec": "o",
        "mlir_output_count": 1,
        "user_outputs": [{
          "mlir_output_idx": 0,
          "dtype": "float4_e2m1fn_x2",
          "shape": [3, 2],
          "stride": [2, 1],
          "storage_offset": 2
        }]
      })json",
       "non-contiguous or offset float4_e2m1fn_x2"},
      {"offset_empty_float4_output", R"json({
        "schema_version": 1,
        "model_name": "m",
        "executable_file": "m.pjrt",
        "compatibility": {
          "torchtpu_binary_version": 6,
          "pjrt_version": "v",
          "target_device_kind": "TPU v5 lite",
          "num_devices": 1
        },
        "in_spec": "i",
        "out_spec": "o",
        "mlir_output_count": 1,
        "user_outputs": [{
          "mlir_output_idx": 0,
          "dtype": "float4_e2m1fn_x2",
          "shape": [0, 2],
          "stride": [2, 1],
          "storage_offset": 1
        }]
      })json",
       "non-contiguous or offset float4_e2m1fn_x2"},
      {"scalar_float4_output", R"json({
        "schema_version": 1,
        "model_name": "m",
        "executable_file": "m.pjrt",
        "compatibility": {
          "torchtpu_binary_version": 6,
          "pjrt_version": "v",
          "target_device_kind": "TPU v5 lite",
          "num_devices": 1
        },
        "in_spec": "i",
        "out_spec": "o",
        "mlir_output_count": 1,
        "user_outputs": [{
          "mlir_output_idx": 0,
          "dtype": "float4_e2m1fn_x2",
          "shape": [],
          "stride": [],
          "storage_offset": 0
        }]
      })json",
       "expected float4_e2m1fn_x2 tensor to be >= 1D"},
      {"packed_dim_changed_size1_float4_output", R"json({
        "schema_version": 1,
        "model_name": "m",
        "executable_file": "m.pjrt",
        "compatibility": {
          "torchtpu_binary_version": 6,
          "pjrt_version": "v",
          "target_device_kind": "TPU v5 lite",
          "num_devices": 1
        },
        "in_spec": "i",
        "out_spec": "o",
        "mlir_output_count": 1,
        "user_outputs": [{
          "mlir_output_idx": 0,
          "dtype": "float4_e2m1fn_x2",
          "shape": [1, 4],
          "stride": [1, 1],
          "storage_offset": 0
        }]
      })json",
       "non-contiguous or offset float4_e2m1fn_x2"},
      {"packed_dim_changed_empty_float4_output", R"json({
        "schema_version": 1,
        "model_name": "m",
        "executable_file": "m.pjrt",
        "compatibility": {
          "torchtpu_binary_version": 6,
          "pjrt_version": "v",
          "target_device_kind": "TPU v5 lite",
          "num_devices": 1
        },
        "in_spec": "i",
        "out_spec": "o",
        "mlir_output_count": 1,
        "user_outputs": [{
          "mlir_output_idx": 0,
          "dtype": "float4_e2m1fn_x2",
          "shape": [0, 4],
          "stride": [1, 0],
          "storage_offset": 0
        }]
      })json",
       "non-contiguous or offset float4_e2m1fn_x2"},
  };

  for (const InvalidCase& test_case : kInvalidCases) {
    SCOPED_TRACE(test_case.name);
    EXPECT_THAT(ParseTpuAotManifest(test_case.json),
                StatusIs(error::kInvalidArgument,
                         HasSubstr(test_case.expected_substr)));
    // Verify every manifest error passes TorchTPU's ErrorFormatChecker when
    // translated across the C++ / PyTorch boundary.
    EXPECT_THAT(
        [&]() {
          TranslateTtErrorToC10Error([&]() -> int {
            TT_THROW_IF_ERROR(ParseTpuAotManifest(test_case.json).status());
            return 0;
          });
        },
        ThrowsMessage<std::exception>(HasSubstr(test_case.expected_substr)));
  }
}

TEST(ManifestTest, AcceptsFloat4UserOutputLayoutsPreservingPackedDim) {
  auto make_manifest = [](std::string_view shape_json,
                          std::string_view stride_json) {
    return absl::StrCat(R"json({
      "schema_version": 1,
      "model_name": "m",
      "executable_file": "m.pjrt",
      "compatibility": {
        "torchtpu_binary_version": 6,
        "pjrt_version": "v",
        "target_device_kind": "TPU v5 lite",
        "num_devices": 1
      },
      "in_spec": "i",
      "out_spec": "o",
      "mlir_output_count": 1,
      "user_outputs": [{
        "mlir_output_idx": 0,
        "dtype": "float4_e2m1fn_x2",
        "shape": )json",
                        shape_json, R"json(,
        "stride": )json",
                        stride_json, R"json(,
        "storage_offset": 0
      }]
    })json");
  };

  EXPECT_THAT(ParseTpuAotManifest(make_manifest("[1, 4]", "[8, 1]")), IsOk());
  EXPECT_THAT(ParseTpuAotManifest(make_manifest("[0, 4]", "[4, 1]")), IsOk());
}

TEST(ManifestTest, ParsesAndValidatesUserInputAndMlirOutputViews) {
  constexpr const char* kValidViewManifest = R"json({
    "schema_version": 1,
    "model_name": "m",
    "executable_file": "m.pjrt",
    "compatibility": {
      "torchtpu_binary_version": 6,
      "pjrt_version": "v",
      "target_device_kind": "TPU v5 lite",
      "num_devices": 1
    },
    "in_spec": "i",
    "out_spec": "o",
    "mlir_output_count": 1,
    "user_inputs": [
      {"name": "x", "dtype": "float32", "shape": [2, 3]}
    ],
    "user_outputs": [
      {
        "source": "user_input_view",
        "user_input_idx": 0,
        "dtype": "float32",
        "shape": [3, 2],
        "stride": [1, 3],
        "storage_offset": 0
      },
      {
        "source": "mlir_output_view",
        "mlir_output_idx": 0,
        "dtype": "float32",
        "shape": [2],
        "stride": [3],
        "storage_offset": 1
      }
    ]
  })json";
  TT_ASSERT_OK_AND_ASSIGN(const TpuAotManifest manifest,
                          ParseTpuAotManifest(kValidViewManifest));
  ASSERT_EQ(manifest.buckets[0].user_outputs.size(), 2);
  EXPECT_EQ(manifest.buckets[0].user_outputs[0].source,
            UserOutputSource::kUserInputView);
  EXPECT_EQ(manifest.buckets[0].user_outputs[0].user_input_idx, 0);
  EXPECT_EQ(manifest.buckets[0].user_outputs[1].source,
            UserOutputSource::kMlirOutputView);
  EXPECT_EQ(manifest.buckets[0].user_outputs[1].mlir_output_idx, 0);
  EXPECT_EQ(manifest.buckets[0].user_outputs[1].storage_offset, 1);

  // Reject out-of-bounds user_input_view extent.
  constexpr const char* kOobInputView = R"json({
    "schema_version": 1,
    "model_name": "m",
    "executable_file": "m.pjrt",
    "compatibility": {
      "torchtpu_binary_version": 6,
      "pjrt_version": "v",
      "target_device_kind": "TPU v5 lite",
      "num_devices": 1
    },
    "in_spec": "i",
    "out_spec": "o",
    "mlir_output_count": 0,
    "user_inputs": [
      {"name": "x", "dtype": "float32", "shape": [2, 3]}
    ],
    "user_outputs": [
      {
        "source": "user_input_view",
        "user_input_idx": 0,
        "dtype": "float32",
        "shape": [4],
        "stride": [2],
        "storage_offset": 0
      }
    ]
  })json";
  EXPECT_THAT(ParseTpuAotManifest(kOobInputView),
              StatusIs(error::kInvalidArgument,
                       HasSubstr("exceeding user input 0 size 6")));
}

TEST(ManifestTest, UntrustedDtypeNamesTranslateCleanlyThroughErrorFormatCheck) {
  for (const std::string_view bad_dtype :
       {"unknown_dtype", "f32", "torch.float32", "Float", "complex32",
        "float8_e5m3fnu"}) {
    SCOPED_TRACE(bad_dtype);
    EXPECT_THAT(ParseScalarTypeName(bad_dtype),
                StatusIs(error::kInvalidArgument,
                         HasSubstr("unsupported dtype in manifest")));
    EXPECT_THAT(
        [&]() {
          TranslateTtErrorToC10Error([&]() -> int {
            TT_THROW_IF_ERROR(ParseScalarTypeName(bad_dtype).status());
            return 0;
          });
        },
        ThrowsMessage<std::exception>(
            HasSubstr("unsupported dtype in manifest")));
  }
}

TEST(ManifestTest, ParsesAndValidatesSpmdSpec) {
  const std::string spmd_json = R"json({
    "schema_version": 1,
    "model_name": "spmd_mlp",
    "executable_file": "spmd_mlp.pjrt",
    "weights_blob_file": "",
    "weights_blob_size": 128,
    "compatibility": {
      "torchtpu_binary_version": 6,
      "pjrt_version": "TPU PJRT 1.0",
      "target_device_kind": "TPU v5 lite",
      "num_devices": 8
    },
    "in_spec": "",
    "out_spec": "",
    "mlir_output_count": 1,
    "spmd": {
      "deviceless": true,
      "world_size": 8,
      "num_partitions": 4,
      "is_subslice": true,
      "subslice_bounds": [2, 2, 1],
      "device_assignment": [0, 1, 2, 3],
      "rank_weights_file_template": "spmd_mlp_weights_rank_{rank}.bin",
      "process_groups": [
        {
          "group_name": "1",
          "group_size": 4,
          "subgroups": [[0, 1, 2, 3], [4, 5, 6, 7]]
        }
      ]
    }
  })json";

  TT_ASSERT_OK_AND_ASSIGN(const TpuAotManifest m,
                          ParseTpuAotManifest(spmd_json));
  EXPECT_TRUE(m.deviceless);
  ASSERT_EQ(m.buckets.size(), 1);
  const std::optional<SpmdSpec>& spmd = m.buckets[0].spmd;
  ASSERT_TRUE(spmd.has_value());
  EXPECT_TRUE(spmd->deviceless);
  EXPECT_EQ(spmd->world_size, 8);
  EXPECT_EQ(spmd->num_partitions, 4);
  EXPECT_TRUE(spmd->is_subslice);
  ASSERT_TRUE(spmd->subslice_bounds.has_value());
  EXPECT_THAT(*spmd->subslice_bounds, ElementsAre(2, 2, 1));
  EXPECT_THAT(spmd->device_assignment, ElementsAre(0, 1, 2, 3));
  EXPECT_FALSE(spmd->device_assignment_permutation_invariant);
  EXPECT_EQ(spmd->rank_weights_file_template,
            "spmd_mlp_weights_rank_{rank}.bin");
  ASSERT_EQ(spmd->process_groups.size(), 1);
  EXPECT_EQ(spmd->process_groups[0].group_name, "1");
  EXPECT_EQ(spmd->process_groups[0].group_size, 4);
  ASSERT_EQ(spmd->process_groups[0].subgroups.size(), 2);
  EXPECT_THAT(spmd->process_groups[0].subgroups[0], ElementsAre(0, 1, 2, 3));
  EXPECT_THAT(spmd->process_groups[0].subgroups[1], ElementsAre(4, 5, 6, 7));

  // Full-slice SPMD with partition_world_ranks and
  // device_assignment_permutation_invariant.
  TT_ASSERT_OK_AND_ASSIGN(const TpuAotManifest full_m,
                          ParseTpuAotManifest(R"json({
    "schema_version": 1,
    "model_name": "m",
    "executable_file": "m.pjrt",
    "compatibility": {
      "torchtpu_binary_version": 6,
      "pjrt_version": "v",
      "target_device_kind": "TPU v5 lite",
      "num_devices": 4
    },
    "in_spec": "",
    "out_spec": "",
    "mlir_output_count": 1,
    "spmd": {
      "world_size": 4,
      "num_partitions": 4,
      "is_subslice": false,
      "device_assignment": [0, 1, 2, 3],
      "device_assignment_permutation_invariant": true,
      "partition_world_ranks": [0, 2, 1, 3],
      "process_groups": [{"group_name": "0", "group_size": 4, "subgroups": [[0, 1, 2, 3]]}]
    }
  })json"));
  ASSERT_EQ(full_m.buckets.size(), 1);
  ASSERT_TRUE(full_m.buckets[0].spmd.has_value());
  EXPECT_FALSE(full_m.buckets[0].spmd->deviceless);
  EXPECT_TRUE(full_m.buckets[0].spmd->device_assignment_permutation_invariant);
  EXPECT_THAT(full_m.buckets[0].spmd->partition_world_ranks,
              ElementsAre(0, 2, 1, 3));

  // Top-level deviceless=true propagates to spmd.deviceless when omitted, and
  // spmd.deviceless=true propagates to manifest.deviceless when top-level is
  // omitted.
  TT_ASSERT_OK_AND_ASSIGN(const TpuAotManifest propagated_to_spmd,
                          ParseTpuAotManifest(R"json({
    "schema_version": 1,
    "model_name": "m",
    "executable_file": "m.pjrt",
    "deviceless": true,
    "compatibility": {
      "torchtpu_binary_version": 6,
      "pjrt_version": "v",
      "target_device_kind": "TPU v5 lite",
      "num_devices": 4
    },
    "in_spec": "",
    "out_spec": "",
    "mlir_output_count": 1,
    "spmd": {
      "world_size": 4,
      "num_partitions": 4,
      "process_groups": [{"group_name": "0", "group_size": 4, "subgroups": [[0, 1, 2, 3]]}]
    }
  })json"));
  EXPECT_TRUE(propagated_to_spmd.deviceless);
  ASSERT_EQ(propagated_to_spmd.buckets.size(), 1);
  ASSERT_TRUE(propagated_to_spmd.buckets[0].spmd.has_value());
  EXPECT_TRUE(propagated_to_spmd.buckets[0].spmd->deviceless);

  TT_ASSERT_OK_AND_ASSIGN(const TpuAotManifest propagated_to_top,
                          ParseTpuAotManifest(R"json({
    "schema_version": 1,
    "model_name": "m",
    "executable_file": "m.pjrt",
    "compatibility": {
      "torchtpu_binary_version": 6,
      "pjrt_version": "v",
      "target_device_kind": "TPU v5 lite",
      "num_devices": 4
    },
    "in_spec": "",
    "out_spec": "",
    "mlir_output_count": 1,
    "spmd": {
      "deviceless": true,
      "world_size": 4,
      "num_partitions": 4,
      "process_groups": [{"group_name": "0", "group_size": 4, "subgroups": [[0, 1, 2, 3]]}]
    }
  })json"));
  EXPECT_TRUE(propagated_to_top.deviceless);
  ASSERT_EQ(propagated_to_top.buckets.size(), 1);
  ASSERT_TRUE(propagated_to_top.buckets[0].spmd.has_value());
  EXPECT_TRUE(propagated_to_top.buckets[0].spmd->deviceless);

  struct SpmdInvalidCase {
    const char* name;
    const char* json;
    const char* expected_substr;
  };
  const SpmdInvalidCase kInvalidCases[] = {
      {"world_size_mismatch_compat",
       R"json({
         "schema_version": 1, "model_name": "m", "executable_file": "m.pjrt",
         "compatibility": {"torchtpu_binary_version": 6, "pjrt_version": "v",
                           "target_device_kind": "TPU v5 lite", "num_devices": 4},
         "in_spec": "", "out_spec": "", "mlir_output_count": 1,
         "spmd": {"world_size": 8, "num_partitions": 8}
       })json",
       "compatibility.num_devices"},
      {"missing_subslice_bounds",
       R"json({
         "schema_version": 1, "model_name": "m", "executable_file": "m.pjrt",
         "compatibility": {"torchtpu_binary_version": 6, "pjrt_version": "v",
                           "target_device_kind": "TPU v5 lite", "num_devices": 8},
         "in_spec": "", "out_spec": "", "mlir_output_count": 1,
         "spmd": {"world_size": 8, "num_partitions": 4, "is_subslice": true,
                  "process_groups": [{"group_name": "1", "group_size": 4}]}
       })json",
       "subslice_bounds"},
      {"subslice_bounds_when_not_subslice",
       R"json({
         "schema_version": 1, "model_name": "m", "executable_file": "m.pjrt",
         "compatibility": {"torchtpu_binary_version": 6, "pjrt_version": "v",
                           "target_device_kind": "TPU v5 lite", "num_devices": 8},
         "in_spec": "", "out_spec": "", "mlir_output_count": 1,
         "spmd": {"world_size": 8, "num_partitions": 8, "is_subslice": false,
                  "subslice_bounds": [2, 4, 1]}
       })json",
       "subslice_bounds"},
      {"subslice_bounds_non_positive",
       R"json({
         "schema_version": 1, "model_name": "m", "executable_file": "m.pjrt",
         "compatibility": {"torchtpu_binary_version": 6, "pjrt_version": "v",
                           "target_device_kind": "TPU v5 lite", "num_devices": 8},
         "in_spec": "", "out_spec": "", "mlir_output_count": 1,
         "spmd": {"world_size": 8, "num_partitions": 4, "is_subslice": true,
                  "subslice_bounds": [2, 0, 1],
                  "process_groups": [{"group_name": "1", "group_size": 4}]}
       })json",
       "subslice_bounds"},
      {"subslice_bounds_exceeds_partitions",
       R"json({
         "schema_version": 1, "model_name": "m", "executable_file": "m.pjrt",
         "compatibility": {"torchtpu_binary_version": 6, "pjrt_version": "v",
                           "target_device_kind": "TPU v5 lite", "num_devices": 8},
         "in_spec": "", "out_spec": "", "mlir_output_count": 1,
         "spmd": {"world_size": 8, "num_partitions": 4, "is_subslice": true,
                  "subslice_bounds": [2, 2, 2],
                  "process_groups": [{"group_name": "1", "group_size": 4}]}
       })json",
       "subslice_bounds"},
      {"subslice_bounds_product_non_divisor",
       R"json({
         "schema_version": 1, "model_name": "m", "executable_file": "m.pjrt",
         "compatibility": {"torchtpu_binary_version": 6, "pjrt_version": "v",
                           "target_device_kind": "TPU v5 lite", "num_devices": 8},
         "in_spec": "", "out_spec": "", "mlir_output_count": 1,
         "spmd": {"world_size": 8, "num_partitions": 4, "is_subslice": true,
                  "subslice_bounds": [3, 1, 1],
                  "process_groups": [{"group_name": "1", "group_size": 4}]}
       })json",
       "subslice_bounds product"},
      {"subslice_empty_process_groups",
       R"json({
         "schema_version": 1, "model_name": "m", "executable_file": "m.pjrt",
         "compatibility": {"torchtpu_binary_version": 6, "pjrt_version": "v",
                           "target_device_kind": "TPU v5 lite", "num_devices": 8},
         "in_spec": "", "out_spec": "", "mlir_output_count": 1,
         "spmd": {"world_size": 8, "num_partitions": 4, "is_subslice": true,
                  "subslice_bounds": [2, 2, 1], "process_groups": []}
       })json",
       "process_groups must be non-empty"},
      {"template_with_weights_blob",
       R"json({
         "schema_version": 1, "model_name": "m", "executable_file": "m.pjrt",
         "weights_blob_file": "m_weights.blob", "weights_blob_size": 64,
         "compatibility": {"torchtpu_binary_version": 6, "pjrt_version": "v",
                           "target_device_kind": "TPU v5 lite", "num_devices": 8},
         "in_spec": "", "out_spec": "", "mlir_output_count": 1,
         "spmd": {"world_size": 8, "num_partitions": 8,
                  "rank_weights_file_template": "w_{rank}.bin"}
       })json",
       "rank_weights_file_template"},
      {"template_escaping",
       R"json({
         "schema_version": 1, "model_name": "m", "executable_file": "m.pjrt",
         "compatibility": {"torchtpu_binary_version": 6, "pjrt_version": "v",
                           "target_device_kind": "TPU v5 lite", "num_devices": 8},
         "in_spec": "", "out_spec": "", "mlir_output_count": 1,
         "spmd": {"world_size": 8, "num_partitions": 8,
                  "rank_weights_file_template": "../w_{rank}.bin"}
       })json",
       "escapes"},
      {"non_dividing_group_size",
       R"json({
         "schema_version": 1, "model_name": "m", "executable_file": "m.pjrt",
         "compatibility": {"torchtpu_binary_version": 6, "pjrt_version": "v",
                           "target_device_kind": "TPU v5 lite", "num_devices": 8},
         "in_spec": "", "out_spec": "", "mlir_output_count": 1,
         "spmd": {"world_size": 8, "num_partitions": 8,
                  "process_groups": [{"group_name": "0", "group_size": 3}]}
       })json",
       "group_size"},
      {"wrong_device_assignment_len",
       R"json({
         "schema_version": 1, "model_name": "m", "executable_file": "m.pjrt",
         "compatibility": {"torchtpu_binary_version": 6, "pjrt_version": "v",
                           "target_device_kind": "TPU v5 lite", "num_devices": 8},
         "in_spec": "", "out_spec": "", "mlir_output_count": 1,
         "spmd": {"world_size": 8, "num_partitions": 4,
                  "device_assignment": [0, 1]}
       })json",
       "device_assignment"},
      {"subgroups_wrong_count_before_reserve",
       R"json({
         "schema_version": 1, "model_name": "m", "executable_file": "m.pjrt",
         "compatibility": {"torchtpu_binary_version": 6, "pjrt_version": "v",
                           "target_device_kind": "TPU v5 lite", "num_devices": 8},
         "in_spec": "", "out_spec": "", "mlir_output_count": 1,
         "spmd": {"world_size": 8, "num_partitions": 8,
                  "process_groups": [{"group_name": "1", "group_size": 4,
                                      "subgroups": [[0, 1, 2, 3]]}]}
       })json",
       "subgroups length"},
      {"subgroups_duplicate_rank",
       R"json({
         "schema_version": 1, "model_name": "m", "executable_file": "m.pjrt",
         "compatibility": {"torchtpu_binary_version": 6, "pjrt_version": "v",
                           "target_device_kind": "TPU v5 lite", "num_devices": 4},
         "in_spec": "", "out_spec": "", "mlir_output_count": 1,
         "spmd": {"world_size": 4, "num_partitions": 4,
                  "process_groups": [{"group_name": "1", "group_size": 2,
                                      "subgroups": [[0, 1], [1, 2]]}]}
       })json",
       "duplicate index"},
      {"subgroups_oversized_world_size_empty_inner_no_oom",
       R"json({
         "schema_version": 1, "model_name": "m", "executable_file": "m.pjrt",
         "compatibility": {"torchtpu_binary_version": 6, "pjrt_version": "v",
                           "target_device_kind": "TPU v5 lite",
                           "num_devices": 1000000000000},
         "in_spec": "", "out_spec": "", "mlir_output_count": 1,
         "spmd": {"world_size": 1000000000000, "num_partitions": 1000000000000,
                  "process_groups": [{"group_name": "0",
                                      "group_size": 1000000000000,
                                      "subgroups": [[]]}]}
       })json",
       "expected spmd.process_groups.subgroups entry length"},
      {"partition_replica_groups_duplicate",
       R"json({
         "schema_version": 1, "model_name": "m", "executable_file": "m.pjrt",
         "compatibility": {"torchtpu_binary_version": 6, "pjrt_version": "v",
                           "target_device_kind": "TPU v5 lite", "num_devices": 8},
         "in_spec": "", "out_spec": "", "mlir_output_count": 1,
         "spmd": {"world_size": 8, "num_partitions": 4, "is_subslice": true,
                  "subslice_bounds": [2, 2, 1],
                  "process_groups": [{"group_name": "1", "group_size": 2,
                                      "partition_replica_groups": [[0, 1], [1, 2]]}]}
       })json",
       "duplicate index"},
      {"conflicting_top_false_and_spmd_true_deviceless",
       R"json({
         "schema_version": 1, "model_name": "m", "executable_file": "m.pjrt",
         "deviceless": false,
         "compatibility": {"torchtpu_binary_version": 6, "pjrt_version": "v",
                           "target_device_kind": "TPU v5 lite", "num_devices": 4},
         "in_spec": "", "out_spec": "", "mlir_output_count": 1,
         "spmd": {"deviceless": true, "world_size": 4, "num_partitions": 4}
       })json",
       "conflicting deviceless settings"},
      {"conflicting_top_true_and_spmd_false_deviceless",
       R"json({
         "schema_version": 1, "model_name": "m", "executable_file": "m.pjrt",
         "deviceless": true,
         "compatibility": {"torchtpu_binary_version": 6, "pjrt_version": "v",
                           "target_device_kind": "TPU v5 lite", "num_devices": 4},
         "in_spec": "", "out_spec": "", "mlir_output_count": 1,
         "spmd": {"deviceless": false, "world_size": 4, "num_partitions": 4}
       })json",
       "conflicting deviceless settings"},
      {"partition_world_ranks_duplicate",
       R"json({
         "schema_version": 1, "model_name": "m", "executable_file": "m.pjrt",
         "compatibility": {"torchtpu_binary_version": 6, "pjrt_version": "v",
                           "target_device_kind": "TPU v5 lite", "num_devices": 4},
         "in_spec": "", "out_spec": "", "mlir_output_count": 1,
         "spmd": {"world_size": 4, "num_partitions": 4,
                  "partition_world_ranks": [0, 1, 1, 2]}
       })json",
       "duplicate world rank"},
  };

  for (const SpmdInvalidCase& test_case : kInvalidCases) {
    SCOPED_TRACE(test_case.name);
    EXPECT_THAT(ParseTpuAotManifest(test_case.json),
                StatusIs(error::kInvalidArgument,
                         HasSubstr(test_case.expected_substr)));
    EXPECT_THAT(
        [&]() {
          TranslateTtErrorToC10Error([&]() -> int {
            TT_THROW_IF_ERROR(ParseTpuAotManifest(test_case.json).status());
            return 0;
          });
        },
        ThrowsMessage<std::exception>(HasSubstr(test_case.expected_substr)));
  }
}

TEST(ManifestTest, ParsesAndValidatesShapeBuckets) {
  auto wrap_buckets = [](std::string_view buckets_body,
                         std::string_view extra_top = "") {
    return absl::StrCat(R"json({
      "schema_version": 1,
      "model_name": "mlp",
      "compat_policy": "fail_closed",
      "weights_blob_file": "mlp_weights.blob",
      "weights_blob_size": 64,
      "compatibility": {
        "torchtpu_binary_version": 6,
        "pjrt_version": "v",
        "target_device_kind": "TPU v5 lite",
        "num_devices": 1
      },
      "in_spec": "IN",
      "out_spec": "OUT",
      "constants": [{
        "name": "p_w",
        "original_fqn": "weight",
        "kind": "parameter",
        "dtype": "bfloat16",
        "shape": [4, 8],
        "blob_offset": 0,
        "blob_nbytes": 64
      }],
      )json",
                        extra_top, R"json("buckets": )json", buckets_body,
                        "\n}");
  };

  constexpr const char* kValidBuckets = R"json([
    {
      "executable_file": "mlp_b0.pjrt",
      "stablehlo_file": "mlp_b0.stablehlo.mlirbc",
      "mlir_output_count": 1,
      "user_inputs": [{"name": "x", "dtype": "bfloat16", "shape": [1, 4]}],
      "pjrt_inputs": [{"kind": "constant", "index": 0}, {"kind": "user_input", "index": 0}],
      "user_outputs": [{"mlir_output_idx": 0, "dtype": "bfloat16", "shape": [1, 8], "stride": [8, 1]}]
    },
    {
      "executable_file": "mlp_b1.pjrt",
      "stablehlo_file": "mlp_b1.stablehlo.mlirbc",
      "mlir_output_count": 1,
      "user_inputs": [{"name": "x", "dtype": "bfloat16", "shape": [4, 4]}],
      "pjrt_inputs": [{"kind": "constant", "index": 0}, {"kind": "user_input", "index": 0}],
      "user_outputs": [{"mlir_output_idx": 0, "dtype": "bfloat16", "shape": [4, 8], "stride": [8, 1]}]
    }
  ])json";

  TT_ASSERT_OK_AND_ASSIGN(const TpuAotManifest m,
                          ParseTpuAotManifest(wrap_buckets(kValidBuckets)));
  EXPECT_TRUE(m.has_shape_buckets);
  ASSERT_EQ(m.constants.size(), 1);
  ASSERT_EQ(m.buckets.size(), 2);
  EXPECT_EQ(m.buckets[0].executable_file, "mlp_b0.pjrt");
  EXPECT_THAT(m.buckets[0].user_inputs[0].shape, ElementsAre(1, 4));
  EXPECT_THAT(m.buckets[0].user_outputs[0].shape, ElementsAre(1, 8));
  EXPECT_EQ(m.buckets[1].executable_file, "mlp_b1.pjrt");
  EXPECT_THAT(m.buckets[1].user_inputs[0].shape, ElementsAre(4, 4));
  EXPECT_THAT(m.buckets[1].user_outputs[0].shape, ElementsAre(4, 8));

  EXPECT_THAT(ParseTpuAotManifest(wrap_buckets(
                  kValidBuckets, R"json("executable_file": "x.pjrt",)json")),
              StatusIs(error::kInvalidArgument,
                       HasSubstr("must not specify top-level")));
  EXPECT_THAT(
      ParseTpuAotManifest(wrap_buckets(
          kValidBuckets,
          R"json("user_inputs": [{"name": "x", "dtype": "bfloat16", "shape": [1, 4]}],)json")),
      StatusIs(error::kInvalidArgument,
               HasSubstr("must not specify top-level")));

  struct BucketInvalidCase {
    const char* buckets_json;
    const char* expected_substr;
  };
  const BucketInvalidCase kInvalidCases[] = {
      {"[]", "non-empty"},
      {"[123]", "must be objects"},
      {R"json([{"executable_file":"b0.pjrt","mlir_output_count":1,"user_inputs":[],"user_outputs":[{"mlir_output_idx":0,"dtype":"float32","shape":[1],"stride":[1]}]}])json",
       "at least 1 user_input"},
      {R"json([{"executable_file":"b0.pjrt","mlir_output_count":1,"user_inputs":[{"name":"x","dtype":"float32","shape":[1]}],"user_outputs":[{"mlir_output_idx":0,"dtype":"float32","shape":[1],"stride":[1]}]},{"executable_file":"b1.pjrt","mlir_output_count":1,"user_inputs":[{"name":"x","dtype":"float32","shape":[1]},{"name":"y","dtype":"float32","shape":[1]}],"user_outputs":[{"mlir_output_idx":0,"dtype":"float32","shape":[1],"stride":[1]}]}])json",
       "does not match bucket 0 size"},
      {R"json([{"executable_file":"b0.pjrt","mlir_output_count":1,"user_inputs":[{"name":"x","dtype":"float32","shape":[1]}],"user_outputs":[{"mlir_output_idx":0,"dtype":"float32","shape":[1],"stride":[1]}]},{"executable_file":"b1.pjrt","mlir_output_count":1,"user_inputs":[{"name":"x","dtype":"bfloat16","shape":[2]}],"user_outputs":[{"mlir_output_idx":0,"dtype":"bfloat16","shape":[2],"stride":[1]}]}])json",
       "dtype does not match bucket 0 dtype"},
      {R"json([{"executable_file":"b0.pjrt","mlir_output_count":1,"user_inputs":[{"name":"x","dtype":"float32","shape":[1]}],"user_outputs":[{"mlir_output_idx":0,"dtype":"float32","shape":[1],"stride":[1]}]},{"executable_file":"b1.pjrt","mlir_output_count":2,"user_inputs":[{"name":"x","dtype":"float32","shape":[2]}],"user_outputs":[{"mlir_output_idx":0,"dtype":"float32","shape":[2],"stride":[1]},{"mlir_output_idx":1,"dtype":"float32","shape":[2],"stride":[1]}]}])json",
       "user_outputs size"},
      {R"json([{"executable_file":"b0.pjrt","mlir_output_count":1,"user_inputs":[{"name":"x","dtype":"float32","shape":[1]}],"user_outputs":[{"mlir_output_idx":0,"dtype":"float32","shape":[1],"stride":[1]}]},{"executable_file":"b1.pjrt","mlir_output_count":1,"user_inputs":[{"name":"x","dtype":"float32","shape":[2]}],"user_outputs":[{"mlir_output_idx":0,"dtype":"bfloat16","shape":[2],"stride":[1]}]}])json",
       "user_outputs[0] dtype does not match bucket 0 dtype"},
      {R"json([{"executable_file":"b0.pjrt","mlir_output_count":1,"user_inputs":[{"name":"x","dtype":"float32","shape":[2,4]}],"user_outputs":[{"mlir_output_idx":0,"dtype":"float32","shape":[2,4],"stride":[4,1]}]},{"executable_file":"b1.pjrt","mlir_output_count":1,"user_inputs":[{"name":"x","dtype":"float32","shape":[2,4]}],"user_outputs":[{"mlir_output_idx":0,"dtype":"float32","shape":[2,4],"stride":[4,1]}]}])json",
       "duplicate input shape signature"},
  };
  for (const BucketInvalidCase& test_case : kInvalidCases) {
    SCOPED_TRACE(test_case.expected_substr);
    const absl::StatusOr<TpuAotManifest> manifest =
        ParseTpuAotManifest(wrap_buckets(test_case.buckets_json));
    EXPECT_THAT(manifest, StatusIs(error::kInvalidArgument,
                                   HasSubstr(test_case.expected_substr)));
    if (!manifest.ok()) {
      EXPECT_THAT(
          [&]() {
            TranslateTtErrorToC10Error([&]() -> int {
              TT_THROW_IF_ERROR(manifest.status());
              return 0;
            });
          },
          ThrowsMessage<std::exception>(HasSubstr(test_case.expected_substr)));
    }
  }

  constexpr const char* kShardedTemplateMismatch = R"json({
    "schema_version": 1,
    "model_name": "mlp",
    "compat_policy": "fail_closed",
    "weights_blob_size": 64,
    "compatibility": {
      "torchtpu_binary_version": 6,
      "pjrt_version": "v",
      "target_device_kind": "TPU v5 lite",
      "num_devices": 2
    },
    "in_spec": "IN",
    "out_spec": "OUT",
    "constants": [{
      "name": "p_w",
      "original_fqn": "weight",
      "kind": "parameter",
      "dtype": "bfloat16",
      "shape": [4, 8],
      "blob_offset": 0,
      "blob_nbytes": 64
    }],
    "buckets": [
      {
        "executable_file": "b0.pjrt",
        "mlir_output_count": 1,
        "user_inputs": [{"name": "x", "dtype": "float32", "shape": [1]}],
        "user_outputs": [{"mlir_output_idx": 0, "dtype": "float32", "shape": [1], "stride": [1]}],
        "spmd": {"world_size": 2, "num_partitions": 2, "rank_weights_file_template": "w_{rank}.bin"}
      },
      {
        "executable_file": "b1.pjrt",
        "mlir_output_count": 1,
        "user_inputs": [{"name": "x", "dtype": "float32", "shape": [2]}],
        "user_outputs": [{"mlir_output_idx": 0, "dtype": "float32", "shape": [2], "stride": [1]}],
        "spmd": {"world_size": 2, "num_partitions": 2}
      }
    ]
  })json";
  EXPECT_THAT(
      ParseTpuAotManifest(kShardedTemplateMismatch),
      StatusIs(error::kInvalidArgument,
               HasSubstr(
                   "spmd.rank_weights_file_template does not match bucket 0")));

  constexpr const char* kMultiBucketPropagatesDeviceless = R"json({
    "schema_version": 1,
    "model_name": "mlp",
    "compat_policy": "fail_closed",
    "weights_blob_size": 0,
    "compatibility": {
      "torchtpu_binary_version": 6,
      "pjrt_version": "v",
      "target_device_kind": "TPU v5 lite",
      "num_devices": 2
    },
    "in_spec": "IN",
    "out_spec": "OUT",
    "buckets": [
      {
        "executable_file": "b0.pjrt",
        "mlir_output_count": 1,
        "user_inputs": [{"name": "x", "dtype": "float32", "shape": [1]}],
        "user_outputs": [{"mlir_output_idx": 0, "dtype": "float32", "shape": [1], "stride": [1]}],
        "spmd": {"deviceless": true, "world_size": 2, "num_partitions": 2}
      },
      {
        "executable_file": "b1.pjrt",
        "mlir_output_count": 1,
        "user_inputs": [{"name": "x", "dtype": "float32", "shape": [2]}],
        "user_outputs": [{"mlir_output_idx": 0, "dtype": "float32", "shape": [2], "stride": [1]}],
        "spmd": {"world_size": 2, "num_partitions": 2}
      }
    ]
  })json";
  TT_ASSERT_OK_AND_ASSIGN(
      const TpuAotManifest multi_deviceless,
      ParseTpuAotManifest(kMultiBucketPropagatesDeviceless));
  EXPECT_TRUE(multi_deviceless.deviceless);
  ASSERT_EQ(multi_deviceless.buckets.size(), 2);
  EXPECT_TRUE(multi_deviceless.buckets[0].spmd->deviceless);
  EXPECT_TRUE(multi_deviceless.buckets[1].spmd->deviceless);

  constexpr const char* kMultiBucketConflictingDeviceless = R"json({
    "schema_version": 1,
    "model_name": "mlp",
    "compat_policy": "fail_closed",
    "weights_blob_size": 0,
    "compatibility": {
      "torchtpu_binary_version": 6,
      "pjrt_version": "v",
      "target_device_kind": "TPU v5 lite",
      "num_devices": 2
    },
    "in_spec": "IN",
    "out_spec": "OUT",
    "buckets": [
      {
        "executable_file": "b0.pjrt",
        "mlir_output_count": 1,
        "user_inputs": [{"name": "x", "dtype": "float32", "shape": [1]}],
        "user_outputs": [{"mlir_output_idx": 0, "dtype": "float32", "shape": [1], "stride": [1]}],
        "spmd": {"deviceless": true, "world_size": 2, "num_partitions": 2}
      },
      {
        "executable_file": "b1.pjrt",
        "mlir_output_count": 1,
        "user_inputs": [{"name": "x", "dtype": "float32", "shape": [2]}],
        "user_outputs": [{"mlir_output_idx": 0, "dtype": "float32", "shape": [2], "stride": [1]}],
        "spmd": {"deviceless": false, "world_size": 2, "num_partitions": 2}
      }
    ]
  })json";
  EXPECT_THAT(ParseTpuAotManifest(kMultiBucketConflictingDeviceless),
              StatusIs(error::kInvalidArgument,
                       HasSubstr("conflicting deviceless settings")));
}

TEST(ManifestTest, FormatUnsupportedShapeBucketErrorTruncatesAtEight) {
  std::vector<ShapeBucketSpec> buckets;
  for (int i = 1; i <= 9; ++i) {
    ShapeBucketSpec bucket;
    bucket.user_inputs.push_back(UserInputSpec{
        .name = "x", .dtype = at::ScalarType::Float, .shape = {i, 4}});
    buckets.push_back(std::move(bucket));
  }
  const int64_t actual_dims[] = {10, 4};
  const absl::Span<const int64_t> actual_shapes[] = {actual_dims};

  const std::string short_msg = FormatUnsupportedShapeBucketError(
      actual_shapes, absl::MakeConstSpan(buckets).subspan(0, 2));
  EXPECT_EQ(short_msg,
            "no compiled shape bucket matches input shapes [[10, 4]]; "
            "supported buckets: [[1, 4]], [[2, 4]]");

  const std::string truncated_msg =
      FormatUnsupportedShapeBucketError(actual_shapes, buckets);
  EXPECT_THAT(
      truncated_msg,
      AllOf(
          HasSubstr("no compiled shape bucket matches input shapes [[10, 4]]"),
          HasSubstr("supported buckets: [[1, 4]], [[2, 4]]"),
          HasSubstr("[[8, 4]] (showing 8 of 9)"), Not(HasSubstr("[[9, 4]]"))));
}

}  // namespace
}  // namespace torch_tpu::aot
