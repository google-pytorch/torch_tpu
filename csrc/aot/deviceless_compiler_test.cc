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

#include "csrc/aot/deviceless_compiler.h"

#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "ATen/core/TensorBody.h"
#include "absl/cleanup/cleanup.h"
#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/notification.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "c10/util/Exception.h"
#include "c10/util/intrusive_ptr.h"
#include "csrc/aot/aot_test_utils.h"
#include "csrc/aot/compatibility.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/compilation.h"
#include "csrc/common/compilation_spec.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/env_vars.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/excess_precision.h"
#include "csrc/common/status_test_utils.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/device_buffer_utils.h"
#include "csrc/eager/eager_mode.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/python_context.h"
#include "csrc/pjrt/pjrt_state.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Parser/Parser.h"
#include "stablehlo/dialect/Register.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "torch/csrc/distributed/c10d/GroupRegistry.hpp"
#include "torch/csrc/distributed/c10d/ProcessGroup.hpp"
#include "torch/csrc/distributed/c10d/Types.hpp"
#include "xla/debug_options_flags.h"
#include "xla/layout.h"
#include "xla/pjrt/maybe_owning_mlir_module.h"
#include "xla/pjrt/pjrt_common.h"
#include "xla/pjrt/pjrt_compiler.h"
#include "xla/pjrt/pjrt_device_description.h"
#include "xla/pjrt/pjrt_device_dimensions.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/tsl/concurrency/ref_count.h"
#include "xla/tsl/platform/subprocess.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace torch_tpu::aot {
namespace {

using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::UnorderedElementsAre;

absl::StatusOr<at::Tensor> MakeDevicelessPlaceholder(Dimensions dims) {
  TT_ASSIGN_OR_RETURN(DeviceBufferRef placeholder,
                      DeviceBufferList::CreatePlaceholder(
                          std::move(dims), mlir::ElementType::F32));
  return MakeTensor(std::move(placeholder));
}

absl::StatusOr<at::Tensor> MakeDeferredNegTensor(const at::Tensor& input) {
  TT_ASSIGN_OR_RETURN(const DeviceBufferRef in_buf, GetBuffer(input));
  auto op_builder = [](mlir::MlirBuilder& builder,
                       absl::Span<mlir::MlirOp> inputs)
      -> absl::StatusOr<DynamicMlirOpResults> {
    return DynamicMlirOpResults{
        builder.create<mlir::stablehlo::NegOp>(inputs[0].getValue())};
  };
  internal::DeferredOpParams params{
      .op_name = OpName::kNeg,
      .op_builder = std::move(op_builder),
      .op_param_cache_keys = OpParamCacheKeys::Empty(),
      .inputs = {in_buf},
      .output_shapes = {in_buf.shape()},
  };
  TT_ASSIGN_OR_RETURN(
      std::vector<DeviceBufferRef> outputs,
      internal::CreateDeferredDeviceBufferList(std::move(params)));
  return MakeTensor(std::move(outputs[0]));
}

class EmptyTopologyDescription final : public xla::PjRtTopologyDescription {
 public:
  xla::PjRtPlatformId platform_id() const override { return xla::TpuId(); }
  std::string_view platform_name() const override { return "tpu"; }
  std::string_view platform_version() const override { return "TFRT TPU"; }
  std::vector<std::unique_ptr<const xla::PjRtDeviceDescription>>
  DeviceDescriptions() const override {
    return {};
  }
  absl::StatusOr<uint64_t> Fingerprint() const override { return 0; }
  const absl::flat_hash_map<std::string, xla::PjRtDeviceAttribute>& Attributes()
      const override {
    return attrs_;
  }
  absl::StatusOr<xla::Layout> GetDefaultLayout(
      xla::PrimitiveType, absl::Span<const int64_t>) const override {
    return absl::UnimplementedError("unused");  // Test stub.
  }

 private:
  absl::flat_hash_map<std::string, xla::PjRtDeviceAttribute> attrs_;
};

class FakePjRtExecutable final : public xla::PjRtExecutable {
 public:
  explicit FakePjRtExecutable(absl::StatusOr<std::string> serialized)
      : serialized_(std::move(serialized)) {}

  int num_replicas() const override { return 1; }
  int num_partitions() const override { return 2; }
  int64_t SizeOfGeneratedCodeInBytes() const override { return 16; }
  absl::string_view  // ABSL_STRING_VIEW_OK
  name() const override {
    return "fake_deviceless_exec";
  }
  absl::StatusOr<
      std::vector<std::vector<absl::string_view>>>  // ABSL_STRING_VIEW_OK
  GetParameterMemoryKinds() const override {
    return absl::UnimplementedError("unused");  // Test stub.
  }
  absl::StatusOr<
      std::vector<std::vector<absl::string_view>>>  // ABSL_STRING_VIEW_OK
  GetOutputMemoryKinds() const override {
    return absl::UnimplementedError("unused");  // Test stub.
  }
  absl::StatusOr<std::string> SerializeExecutable() const override {
    return serialized_;
  }
  // Leaves `GetCompileOptions()` and `FingerprintExecutable()` returning
  // `UnimplementedError` to exercise the offline fallback path.

 private:
  absl::StatusOr<std::string> serialized_;
};

mlir::OwningOpRef<mlir::ModuleOp> ParseMlir(mlir::MLIRContext& context,
                                            std::string_view text) {
  return mlir::parseSourceString<mlir::ModuleOp>(
      llvm::StringRef(text.data(), text.size()), mlir::ParserConfig{&context});
}

TEST(DevicelessCompilerTest, ResolvesSingleAndMultiChipTopologies) {
  ASSERT_FALSE(PjrtBackend::GetInstance().IsInitialized());

  TT_ASSERT_OK_AND_ASSIGN(const DevicelessTopologyInfo single_info,
                          ResolveDevicelessTopologyInfo("TPU v5 lite:1x1"));
  EXPECT_EQ(single_info.compatibility.target_device_kind, "TPU v5 lite");
  EXPECT_EQ(single_info.compatibility.num_devices, 1);
  EXPECT_THAT(single_info.ordered_device_ids, ElementsAre(0));
  EXPECT_THAT(single_info.compatibility.pjrt_version,
              HasSubstr("C API version:"));

  for (const std::string_view topo_name :
       {"TPU v5 lite:2x4", "TPU v5 lite:2x2x2", "TPU v5e:2x2x2"}) {
    TT_ASSERT_OK_AND_ASSIGN(const DevicelessTopologyInfo info,
                            ResolveDevicelessTopologyInfo(topo_name));
    EXPECT_EQ(info.compatibility.target_device_kind, "TPU v5 lite");
    EXPECT_EQ(info.compatibility.num_devices, 8);
    EXPECT_THAT(info.ordered_device_ids, ElementsAre(0, 1, 2, 3, 4, 5, 6, 7));
  }

  TT_ASSERT_OK_AND_ASSIGN(const DevicelessTopologyInfo v7_info,
                          ResolveDevicelessTopologyInfo("TPU v7:1x1x1x1"));
  EXPECT_EQ(v7_info.compatibility.num_devices, 1);
  EXPECT_THAT(v7_info.ordered_device_ids, ElementsAre(0));

  TT_ASSERT_OK_AND_ASSIGN(const DevicelessTopologyInfo v7_multi_info,
                          ResolveDevicelessTopologyInfo("TPU v7:2x2x1x2"));
  EXPECT_EQ(v7_multi_info.compatibility.num_devices, 8);
  EXPECT_THAT(v7_multi_info.ordered_device_ids,
              ElementsAre(0, 1, 2, 3, 4, 5, 6, 7));

  EXPECT_FALSE(PjrtBackend::GetInstance().IsInitialized());
}

TEST(DevicelessCompilerTest, RejectsInvalidTopologyAndEmptyDevices) {
  EXPECT_THAT(CreateDevicelessTpuTopology(""),
              StatusIs(error::kInvalidArgument));
  EXPECT_THAT(CreateDevicelessTpuTopology("not-a-valid-topology"),
              Not(absl_testing::IsOk()));
  const EmptyTopologyDescription empty_topology;
  EXPECT_THAT(CollectTopologyCompatibilityInfo(empty_topology),
              StatusIs(error::kInvalidArgument, HasSubstr("no devices")));
  EXPECT_THAT(MakeDevicelessTpuCompileOptions(CompilationMode::kFastRuntime,
                                              /*device_assignment=*/{}),
              StatusIs(error::kInvalidArgument));
  EXPECT_FALSE(PjrtBackend::GetInstance().IsInitialized());
}

TEST(DevicelessCompilerTest, CompilesSingleChipAndSpmdAndSubsliceModules) {
  mlir::DialectRegistry registry;
  mlir::stablehlo::registerAllDialects(registry);
  mlir::MLIRContext context(registry);
  context.loadAllAvailableDialects();

  constexpr std::string_view kSingleMlir = R"mlir(
    module @single {
      func.func @main(%arg0: tensor<2x2xf32>) -> tensor<2x2xf32> {
        %0 = stablehlo.add %arg0, %arg0 : tensor<2x2xf32>
        return %0 : tensor<2x2xf32>
      }
    }
  )mlir";
  TT_ASSERT_OK_AND_ASSIGN(
      const std::unique_ptr<xla::PjRtTopologyDescription> single_topo,
      CreateDevicelessTpuTopology("TPU v5 lite:1x1"));
  TT_ASSERT_OK_AND_ASSIGN(
      UniqueCompileOptions single_opts,
      MakeDevicelessTpuCompileOptions(CompilationMode::kFastRuntime, {0}));
  mlir::OwningOpRef<mlir::ModuleOp> single_mod =
      ParseMlir(context, kSingleMlir);
  ASSERT_TRUE(single_mod);
  TT_ASSERT_OK_AND_ASSIGN(
      const DevicelessCompiledExecutable single_exec,
      CompileMlirForTopology(*single_topo,
                             xla::MaybeOwningMlirModule(std::move(single_mod)),
                             std::move(*single_opts)));
  EXPECT_FALSE(single_exec.serialized_executable.empty());
  EXPECT_THAT(single_exec.device_assignment, ElementsAre(0));
  EXPECT_EQ(single_exec.subslice_origin, std::nullopt);
  EXPECT_EQ(single_exec.subslice_bounds, std::nullopt);

  TT_ASSERT_OK_AND_ASSIGN(
      UniqueCompileOptions portable_opts,
      MakePortableDevicelessTpuCompileOptions(CompilationMode::kFastRuntime));
  mlir::OwningOpRef<mlir::ModuleOp> portable_mod =
      ParseMlir(context, kSingleMlir);
  ASSERT_TRUE(portable_mod);
  TT_ASSERT_OK_AND_ASSIGN(
      const DevicelessCompiledExecutable portable_exec,
      CompileMlirForTopology(
          *single_topo, xla::MaybeOwningMlirModule(std::move(portable_mod)),
          std::move(*portable_opts)));
  EXPECT_FALSE(portable_exec.serialized_executable.empty());
  EXPECT_THAT(portable_exec.device_assignment, IsEmpty());
  EXPECT_EQ(portable_exec.subslice_origin, std::nullopt);

  constexpr std::string_view kFullSpmdMlir = R"mlir(
    module @full_spmd {
      func.func @main(%arg0: tensor<2x4xf32>) -> tensor<2x4xf32> {
        %0 = "stablehlo.all_reduce"(%arg0) ({
          ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
            %sum = stablehlo.add %lhs, %rhs : tensor<f32>
            stablehlo.return %sum : tensor<f32>
        }) {
          channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>,
          replica_groups = dense<[[0, 1, 2, 3, 4, 5, 6, 7]]> : tensor<1x8xi64>,
          use_global_device_ids
        } : (tensor<2x4xf32>) -> tensor<2x4xf32>
        return %0 : tensor<2x4xf32>
      }
    }
  )mlir";
  TT_ASSERT_OK_AND_ASSIGN(
      const std::unique_ptr<xla::PjRtTopologyDescription> spmd_topo,
      CreateDevicelessTpuTopology("TPU v5 lite:2x4"));
  TT_ASSERT_OK_AND_ASSIGN(
      UniqueCompileOptions spmd_opts,
      MakeDevicelessTpuCompileOptions(CompilationMode::kFastRuntime,
                                      {0, 1, 2, 3, 4, 5, 6, 7}));
  mlir::OwningOpRef<mlir::ModuleOp> spmd_mod =
      ParseMlir(context, kFullSpmdMlir);
  ASSERT_TRUE(spmd_mod);
  TT_ASSERT_OK_AND_ASSIGN(
      const DevicelessCompiledExecutable spmd_exec,
      CompileMlirForTopology(*spmd_topo,
                             xla::MaybeOwningMlirModule(std::move(spmd_mod)),
                             std::move(*spmd_opts)));
  EXPECT_FALSE(spmd_exec.serialized_executable.empty());
  EXPECT_THAT(spmd_exec.device_assignment, ElementsAre(0, 1, 2, 3, 4, 5, 6, 7));
  EXPECT_EQ(spmd_exec.subslice_origin, std::nullopt);
  EXPECT_TRUE(spmd_exec.device_assignment_permutation_invariant);

  constexpr std::string_view kSubsliceMlir = R"mlir(
    module @subslice_spmd {
      func.func @main(%arg0: tensor<2x4xf32>) -> tensor<2x4xf32> {
        %0 = "stablehlo.all_reduce"(%arg0) ({
          ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
            %sum = stablehlo.add %lhs, %rhs : tensor<f32>
            stablehlo.return %sum : tensor<f32>
        }) {
          channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>,
          replica_groups = dense<[[0, 1, 2, 3]]> : tensor<1x4xi64>,
          use_global_device_ids
        } : (tensor<2x4xf32>) -> tensor<2x4xf32>
        return %0 : tensor<2x4xf32>
      }
    }
  )mlir";
  TT_ASSERT_OK_AND_ASSIGN(UniqueCompileOptions subslice_opts,
                          MakeDevicelessTpuCompileOptions(
                              CompilationMode::kFastRuntime, {0, 1, 2, 3}));
  mlir::OwningOpRef<mlir::ModuleOp> subslice_mod =
      ParseMlir(context, kSubsliceMlir);
  ASSERT_TRUE(subslice_mod);
  TT_ASSERT_OK_AND_ASSIGN(
      const DevicelessCompiledExecutable subslice_exec,
      CompileMlirForTopology(
          *spmd_topo, xla::MaybeOwningMlirModule(std::move(subslice_mod)),
          std::move(*subslice_opts)));
  EXPECT_FALSE(subslice_exec.serialized_executable.empty());
  EXPECT_EQ(subslice_exec.subslice_origin,
            (xla::PjRtDeviceDimensions{0, 0, 0}));
  EXPECT_EQ(subslice_exec.subslice_bounds,
            (xla::PjRtDeviceDimensions{2, 2, 1}));
  EXPECT_TRUE(subslice_exec.device_assignment_permutation_invariant);

  constexpr std::string_view kSubsliceAllGatherMlir = R"mlir(
    module @subslice_all_gather {
      func.func @main(%arg0: tensor<2x4xf32>) -> tensor<8x4xf32> {
        %0 = "stablehlo.all_gather"(%arg0) {
          all_gather_dim = 0 : i64,
          channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>,
          replica_groups = dense<[[0, 1, 2, 3]]> : tensor<1x4xi64>,
          use_global_device_ids
        } : (tensor<2x4xf32>) -> tensor<8x4xf32>
        return %0 : tensor<8x4xf32>
      }
    }
  )mlir";
  TT_ASSERT_OK_AND_ASSIGN(UniqueCompileOptions sub_ag_opts,
                          MakeDevicelessTpuCompileOptions(
                              CompilationMode::kFastRuntime, {0, 1, 2, 3}));
  mlir::OwningOpRef<mlir::ModuleOp> sub_ag_mod =
      ParseMlir(context, kSubsliceAllGatherMlir);
  ASSERT_TRUE(sub_ag_mod);
  TT_ASSERT_OK_AND_ASSIGN(
      const DevicelessCompiledExecutable sub_ag_exec,
      CompileMlirForTopology(*spmd_topo,
                             xla::MaybeOwningMlirModule(std::move(sub_ag_mod)),
                             std::move(*sub_ag_opts)));
  EXPECT_EQ(sub_ag_exec.subslice_origin, (xla::PjRtDeviceDimensions{0, 0, 0}));
  EXPECT_EQ(sub_ag_exec.subslice_bounds, (xla::PjRtDeviceDimensions{2, 2, 1}));
  EXPECT_FALSE(sub_ag_exec.device_assignment_permutation_invariant);

  EXPECT_FALSE(PjrtBackend::GetInstance().IsInitialized());
}

TEST(DevicelessCompilerTest,
     ExtractsSerializedExecutableWhenCompileOptionsUnavailable) {
  const auto fake_ok =
      tsl::MakeRef<FakePjRtExecutable>("serialized_offline_payload");
  TT_ASSERT_OK_AND_ASSIGN(const DevicelessCompiledExecutable extracted,
                          internal::ExtractDevicelessCompiledExecutable(
                              *fake_ok, /*fallback_device_assignment=*/{2, 3}));
  EXPECT_EQ(extracted.serialized_executable, "serialized_offline_payload");
  EXPECT_THAT(extracted.device_assignment, ElementsAre(2, 3));
  EXPECT_EQ(extracted.subslice_origin, std::nullopt);
  EXPECT_EQ(extracted.subslice_bounds, std::nullopt);
  EXPECT_FALSE(extracted.device_assignment_permutation_invariant);

  const auto fake_err = tsl::MakeRef<FakePjRtExecutable>(
      absl::InternalError("serialization failed"));  // Simulates PJRT error.
  EXPECT_THAT(internal::ExtractDevicelessCompiledExecutable(
                  *fake_err, /*fallback_device_assignment=*/{0}),
              Not(absl_testing::IsOk()));
}

TEST(DevicelessCompilerTest, DeviceAssignmentPermutationInvarianceAnalysis) {
  mlir::DialectRegistry registry;
  mlir::stablehlo::registerAllDialects(registry);
  mlir::MLIRContext context(registry);
  context.loadAllAvailableDialects();

  constexpr std::string_view kFullAllReduce = R"mlir(
    module @full_all_reduce {
      func.func @main(%arg0: tensor<2x4xf32>) -> tensor<2x4xf32> {
        %0 = "stablehlo.all_reduce"(%arg0) ({
          ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
            %sum = stablehlo.add %lhs, %rhs : tensor<f32>
            stablehlo.return %sum : tensor<f32>
        }) {
          channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>,
          replica_groups = dense<[[0, 1, 2, 3, 4, 5, 6, 7]]> : tensor<1x8xi64>,
          use_global_device_ids
        } : (tensor<2x4xf32>) -> tensor<2x4xf32>
        return %0 : tensor<2x4xf32>
      }
    }
  )mlir";
  EXPECT_TRUE(IsDeviceAssignmentPermutationInvariant(
      *ParseMlir(context, kFullAllReduce), /*num_partitions=*/8));

  constexpr std::string_view kSubgroupAllReduce = R"mlir(
    module @subgroup_all_reduce {
      func.func @main(%arg0: tensor<2x4xf32>) -> tensor<2x4xf32> {
        %0 = "stablehlo.all_reduce"(%arg0) ({
          ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
            %sum = stablehlo.add %lhs, %rhs : tensor<f32>
            stablehlo.return %sum : tensor<f32>
        }) {
          channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>,
          replica_groups = dense<[[0, 1, 2, 3], [4, 5, 6, 7]]> : tensor<2x4xi64>,
          use_global_device_ids
        } : (tensor<2x4xf32>) -> tensor<2x4xf32>
        return %0 : tensor<2x4xf32>
      }
    }
  )mlir";
  EXPECT_FALSE(IsDeviceAssignmentPermutationInvariant(
      *ParseMlir(context, kSubgroupAllReduce), /*num_partitions=*/8));

  constexpr std::string_view kAllGather = R"mlir(
    module @all_gather {
      func.func @main(%arg0: tensor<2x4xf32>) -> tensor<16x4xf32> {
        %0 = "stablehlo.all_gather"(%arg0) {
          all_gather_dim = 0 : i64,
          channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>,
          replica_groups = dense<[[0, 1, 2, 3, 4, 5, 6, 7]]> : tensor<1x8xi64>,
          use_global_device_ids
        } : (tensor<2x4xf32>) -> tensor<16x4xf32>
        return %0 : tensor<16x4xf32>
      }
    }
  )mlir";
  EXPECT_FALSE(IsDeviceAssignmentPermutationInvariant(
      *ParseMlir(context, kAllGather), /*num_partitions=*/8));

  constexpr std::string_view kPartitionId = R"mlir(
    module @partition_id {
      func.func @main() -> tensor<ui32> {
        %0 = stablehlo.partition_id : tensor<ui32>
        return %0 : tensor<ui32>
      }
    }
  )mlir";
  EXPECT_FALSE(IsDeviceAssignmentPermutationInvariant(
      *ParseMlir(context, kPartitionId), /*num_partitions=*/8));

  constexpr std::string_view kFuncArgMhloSharding = R"mlir(
    module @arg_sharding {
      func.func @main(%arg0: tensor<2x4xf32> {mhlo.sharding = "{devices=[4,2]<=[8]}"}) -> tensor<2x4xf32> {
        return %arg0 : tensor<2x4xf32>
      }
    }
  )mlir";
  EXPECT_FALSE(IsDeviceAssignmentPermutationInvariant(
      *ParseMlir(context, kFuncArgMhloSharding), /*num_partitions=*/8));

  constexpr std::string_view kFuncResSdySharding = R"mlir(
    module @res_sharding {
      func.func @main(%arg0: tensor<2x4xf32>) -> (tensor<2x4xf32> {sdy.sharding = "foo"}) {
        return %arg0 : tensor<2x4xf32>
      }
    }
  )mlir";
  EXPECT_FALSE(IsDeviceAssignmentPermutationInvariant(
      *ParseMlir(context, kFuncResSdySharding), /*num_partitions=*/8));

  constexpr std::string_view kMissingUseGlobalIds = R"mlir(
    module @missing_global_ids {
      func.func @main(%arg0: tensor<2x4xf32>) -> tensor<2x4xf32> {
        %0 = "stablehlo.all_reduce"(%arg0) ({
          ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
            %sum = stablehlo.add %lhs, %rhs : tensor<f32>
            stablehlo.return %sum : tensor<f32>
        }) {
          channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>,
          replica_groups = dense<[[0, 1, 2, 3, 4, 5, 6, 7]]> : tensor<1x8xi64>
        } : (tensor<2x4xf32>) -> tensor<2x4xf32>
        return %0 : tensor<2x4xf32>
      }
    }
  )mlir";
  EXPECT_FALSE(IsDeviceAssignmentPermutationInvariant(
      *ParseMlir(context, kMissingUseGlobalIds), /*num_partitions=*/8));

  constexpr std::string_view kNonCommutativeAllReduce = R"mlir(
    module @non_commutative {
      func.func @main(%arg0: tensor<2x4xf32>) -> tensor<2x4xf32> {
        %0 = "stablehlo.all_reduce"(%arg0) ({
          ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
            %diff = stablehlo.subtract %lhs, %rhs : tensor<f32>
            stablehlo.return %diff : tensor<f32>
        }) {
          channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>,
          replica_groups = dense<[[0, 1, 2, 3, 4, 5, 6, 7]]> : tensor<1x8xi64>,
          use_global_device_ids
        } : (tensor<2x4xf32>) -> tensor<2x4xf32>
        return %0 : tensor<2x4xf32>
      }
    }
  )mlir";
  EXPECT_FALSE(IsDeviceAssignmentPermutationInvariant(
      *ParseMlir(context, kNonCommutativeAllReduce), /*num_partitions=*/8));

  constexpr std::string_view kCommutativeMulAllReduce = R"mlir(
    module @commutative_mul {
      func.func @main(%arg0: tensor<2x4xf32>) -> tensor<2x4xf32> {
        %0 = "stablehlo.all_reduce"(%arg0) ({
          ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
            %prod = stablehlo.multiply %rhs, %lhs : tensor<f32>
            stablehlo.return %prod : tensor<f32>
        }) {
          channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>,
          replica_groups = dense<[[0, 1, 2, 3, 4, 5, 6, 7]]> : tensor<1x8xi64>,
          use_global_device_ids
        } : (tensor<2x4xf32>) -> tensor<2x4xf32>
        return %0 : tensor<2x4xf32>
      }
    }
  )mlir";
  EXPECT_TRUE(IsDeviceAssignmentPermutationInvariant(
      *ParseMlir(context, kCommutativeMulAllReduce), /*num_partitions=*/8));

  mlir::MLIRContext unreg_context(registry);
  unreg_context.loadAllAvailableDialects();
  unreg_context.allowUnregisteredDialects(true);
  constexpr std::string_view kSdyOp = R"mlir(
    module @sdy_op {
      func.func @main(%arg0: tensor<2x4xf32>) -> tensor<2x4xf32> {
        %0 = "sdy.sharding_constraint"(%arg0) {sharding = "foo"} : (tensor<2x4xf32>) -> tensor<2x4xf32>
        return %0 : tensor<2x4xf32>
      }
    }
  )mlir";
  EXPECT_FALSE(IsDeviceAssignmentPermutationInvariant(
      *ParseMlir(unreg_context, kSdyOp), /*num_partitions=*/8));
}

TEST(DevicelessCompilerTest, ScopedDevicelessProcessGroupsLifecycle) {
  ASSERT_FALSE(PjrtBackend::GetInstance().IsInitialized());

  TT_ASSERT_OK_AND_ASSIGN(
      ScopedDevicelessProcessGroups empty_guard,
      ScopedDevicelessProcessGroups::Create("TPU v5 lite:2x4", {}));
  empty_guard.Restore();

  EXPECT_THAT(
      ScopedDevicelessProcessGroups::Create(
          "TPU v5 lite:2x4",
          {{.group_name = "", .member_world_ranks = {0, 1, 2, 3, 4, 5, 6, 7}}}),
      StatusIs(error::kInvalidArgument, HasSubstr("must not be empty")));

  EXPECT_THAT(
      ScopedDevicelessProcessGroups::Create(
          "TPU v5 lite:2x4",
          {{.group_name = "dup",
            .member_world_ranks = {0, 1, 2, 3},
            .subgroup_member_world_ranks = {{0, 1, 2, 3}, {4, 5, 6, 7}}},
           {.group_name = "dup",
            .member_world_ranks = {4, 5, 6, 7},
            .subgroup_member_world_ranks = {{0, 1, 2, 3}, {4, 5, 6, 7}}}}),
      StatusIs(error::kInvalidArgument, HasSubstr("duplicate")));

  const std::string group_name = "scoped_deviceless_pg_test";
  c10d::unregister_process_group(group_name);
  auto cleanup_public_pg =
      absl::MakeCleanup([&]() { c10d::unregister_process_group(group_name); });
  auto original_pg = c10::make_intrusive<c10d::ProcessGroup>(/*rank=*/0,
                                                             /*size=*/2);
  c10d::register_process_group(group_name, original_pg);

  std::string first_private_name;
  {
    TT_ASSERT_OK_AND_ASSIGN(
        ScopedDevicelessProcessGroups guard,
        ScopedDevicelessProcessGroups::Create(
            "TPU v5 lite:2x4",
            {{.group_name = group_name,
              .member_world_ranks = {0, 1, 2, 3, 4, 5, 6, 7},
              .subgroup_member_world_ranks = {{0, 1, 2, 3, 4, 5, 6, 7}}}}));
    const std::optional<std::string_view> private_name =
        guard.ResolvePrivateGroupName(group_name);
    ASSERT_TRUE(private_name.has_value());
    first_private_name = std::string(*private_name);
    EXPECT_NE(first_private_name, group_name);
    EXPECT_EQ(guard.ResolvePrivateGroupName("absent_group"), std::nullopt);

    const c10::intrusive_ptr<c10d::ProcessGroup> deviceless_pg =
        c10d::resolve_process_group(first_private_name);
    EXPECT_NE(deviceless_pg, original_pg);
    EXPECT_EQ(deviceless_pg->getSize(), 8);

    // Concurrent lookup on another thread while the deviceless guard is live
    // must still observe the untouched original public ProcessGroup.
    absl::Notification reader_checked;
    c10::intrusive_ptr<c10d::ProcessGroup> observed_pg;
    int observed_size = -1;
    std::thread reader([&]() {
      observed_pg = c10d::resolve_process_group(group_name);
      observed_size = observed_pg->getSize();
      reader_checked.Notify();
    });
    reader_checked.WaitForNotification();
    reader.join();
    EXPECT_EQ(observed_pg, original_pg);
    EXPECT_EQ(observed_size, 2);

    // Restoring twice unregisters only the trace-private group and leaves the
    // public group untouched.
    guard.Restore();
    EXPECT_THROW(c10d::resolve_process_group(first_private_name), c10::Error);
    EXPECT_EQ(c10d::resolve_process_group(group_name), original_pg);
    guard.Restore();
    EXPECT_EQ(c10d::resolve_process_group(group_name), original_pg);
  }

  // Destroying the guard on early scope exit cleans up the trace-private group
  // without restoring or disturbing `original_pg`.
  std::string unwind_private_name;
  {
    TT_ASSERT_OK_AND_ASSIGN(
        ScopedDevicelessProcessGroups guard,
        ScopedDevicelessProcessGroups::Create(
            "TPU v5 lite:2x4",
            {{.group_name = group_name,
              .member_world_ranks = {0, 1, 2, 3, 4, 5, 6, 7},
              .subgroup_member_world_ranks = {{0, 1, 2, 3, 4, 5, 6, 7}}}}));
    const std::optional<std::string_view> private_name =
        guard.ResolvePrivateGroupName(group_name);
    ASSERT_TRUE(private_name.has_value());
    unwind_private_name = std::string(*private_name);
    EXPECT_NE(unwind_private_name, first_private_name);
    EXPECT_EQ(c10d::resolve_process_group(group_name), original_pg);
  }
  EXPECT_THROW(c10d::resolve_process_group(unwind_private_name), c10::Error);
  EXPECT_EQ(c10d::resolve_process_group(group_name), original_pg);

  // Subsequent trace after RAII scope exit allocates a fresh private name
  // and works even when the public group has expired or is absent.
  original_pg.reset();
  EXPECT_THROW(c10d::resolve_process_group(group_name), c10::Error);
  {
    TT_ASSERT_OK_AND_ASSIGN(
        ScopedDevicelessProcessGroups guard,
        ScopedDevicelessProcessGroups::Create(
            "TPU v5 lite:2x4",
            {{.group_name = group_name,
              .member_world_ranks = {0, 1, 2, 3, 4, 5, 6, 7},
              .subgroup_member_world_ranks = {{0, 1, 2, 3, 4, 5, 6, 7}}}}));
    const std::optional<std::string_view> private_name =
        guard.ResolvePrivateGroupName(group_name);
    ASSERT_TRUE(private_name.has_value());
    EXPECT_NE(*private_name, unwind_private_name);
    EXPECT_EQ(
        c10d::resolve_process_group(std::string(*private_name))->getSize(), 8);
  }

  EXPECT_FALSE(PjrtBackend::GetInstance().IsInitialized());
}

constexpr const char* kRankPlaceholderWorkerEnv =
    "TORCH_TPU_DEVICELESS_RANK_WORKER";

TEST(DevicelessCompilerRankWorkerTest, VerifyRankPlaceholderPreserved) {
  if (std::getenv(kRankPlaceholderWorkerEnv) == nullptr) {
    GTEST_SKIP() << "Worker-only test invoked by "
                    "DevicelessCompilerTest.DoesNotMemoizeRankPlaceholder.";
  }
  ASSERT_FALSE(PjrtBackend::GetInstance().IsInitialized());
  constexpr std::string_view kExpectedXlaFlags =
      "--xla_dump_to=/tmp/aot_${RANK} --xla_disable_hlo_passes=test_pass";
  constexpr std::string_view kExpectedLibtpuArgs =
      "--tpu_dump_dir=/tmp/tpu_${RANK}";

  mlir::DialectRegistry registry;
  mlir::stablehlo::registerAllDialects(registry);
  mlir::MLIRContext context(registry);
  context.loadAllAvailableDialects();
  constexpr std::string_view kSingleMlir = R"mlir(
    module @rank_placeholder {
      func.func @main(%arg0: tensor<2x2xf32>) -> tensor<2x2xf32> {
        %0 = stablehlo.add %arg0, %arg0 : tensor<2x2xf32>
        return %0 : tensor<2x2xf32>
      }
    }
  )mlir";
  TT_ASSERT_OK_AND_ASSIGN(
      const std::unique_ptr<xla::PjRtTopologyDescription> topology,
      CreateDevicelessTpuTopology("TPU v5 lite:1x1"));
  TT_ASSERT_OK_AND_ASSIGN(const RuntimeCompatibilityInfo deviceless_compat,
                          CollectTopologyCompatibilityInfo(*topology));
  TT_ASSERT_OK_AND_ASSIGN(
      UniqueCompileOptions opts,
      MakeDevicelessTpuCompileOptions(CompilationMode::kFastRuntime, {0}));
  mlir::OwningOpRef<mlir::ModuleOp> mod = ParseMlir(context, kSingleMlir);
  ASSERT_TRUE(mod);
  TT_ASSERT_OK_AND_ASSIGN(
      const DevicelessCompiledExecutable exec,
      CompileMlirForTopology(*topology,
                             xla::MaybeOwningMlirModule(std::move(mod)),
                             std::move(*opts)));
  EXPECT_FALSE(exec.serialized_executable.empty());

  // Neither MakeDevicelessTpuCompileOptions nor CompileMlirForTopology may
  // expand `${RANK}` in process env vars or memoize them, while non-`${RANK}`
  // XLA flags must remain active during deviceless compilation.
  EXPECT_STREQ(std::getenv(kXlaFlagsEnvVar), kExpectedXlaFlags.data());
  EXPECT_STREQ(std::getenv(kLibtpuInitArgsEnvVar), kExpectedLibtpuArgs.data());
  EXPECT_EQ(deviceless_compat.xla_flags, kExpectedXlaFlags);
  EXPECT_EQ(deviceless_compat.libtpu_init_args, kExpectedLibtpuArgs);
  const xla::DebugOptions deviceless_debug_opts =
      xla::GetDebugOptionsFromFlags();
  EXPECT_THAT(deviceless_debug_opts.xla_dump_to(), IsEmpty());
  EXPECT_THAT(deviceless_debug_opts.xla_disable_hlo_passes(),
              ElementsAre("test_pass"));
  EXPECT_FALSE(PjrtBackend::GetInstance().IsInitialized());

  // Simulate live worker startup expanding `${RANK}` for RANK=2, and confirm
  // both process env vars and XLA's cached debug options pick up the expanded
  // path alongside the non-`${RANK}` flag, while the frozen pre-expansion
  // configuration remains immune to subsequent ambient environment changes.
  EnsureRankIsExpandedInEnvVars();
  EXPECT_STREQ(std::getenv(kXlaFlagsEnvVar),
               "--xla_dump_to=/tmp/aot_2 --xla_disable_hlo_passes=test_pass");
  EXPECT_STREQ(std::getenv(kLibtpuInitArgsEnvVar), "--tpu_dump_dir=/tmp/tpu_2");
  const xla::DebugOptions expanded_debug_opts =
      GetDefaultExecutableBuildOptions().debug_options();
  EXPECT_EQ(expanded_debug_opts.xla_dump_to(), "/tmp/aot_2");
  EXPECT_THAT(expanded_debug_opts.xla_disable_hlo_passes(),
              ElementsAre("test_pass"));

  // Mutating ambient env after initialization must not alter the frozen
  // pre-expansion flags recorded by `CollectRuntimeCompatibilityInfo()`.
  ASSERT_EQ(setenv(kXlaFlagsEnvVar, "--xla_disable_hlo_passes=ambient_only", 1),
            0);
  ASSERT_EQ(setenv(kLibtpuInitArgsEnvVar, "--tpu_dump_dir=/tmp/ambient", 1), 0);
  EXPECT_EQ(GetPreExpansionXlaFlagsEnvVarOnce().value_or(""),
            kExpectedXlaFlags);
  EXPECT_EQ(GetPreExpansionLibtpuInitArgsEnvVarOnce().value_or(""),
            kExpectedLibtpuArgs);

  RuntimeCompatibilityInfo live_compat = deviceless_compat;
  live_compat.xla_flags = GetPreExpansionXlaFlagsEnvVarOnce().value_or("");
  live_compat.libtpu_init_args =
      GetPreExpansionLibtpuInitArgsEnvVarOnce().value_or("");
  EXPECT_THAT(ValidateCompatibility(deviceless_compat, live_compat),
              absl_testing::IsOk());

  RuntimeCompatibilityInfo expanded_rank2_compat = deviceless_compat;
  expanded_rank2_compat.xla_flags =
      "--xla_dump_to=/tmp/aot_2 --xla_disable_hlo_passes=test_pass";
  expanded_rank2_compat.libtpu_init_args = "--tpu_dump_dir=/tmp/tpu_2";
  EXPECT_THAT(ValidateCompatibility(deviceless_compat, expanded_rank2_compat),
              absl_testing::IsOk());
  EXPECT_THAT(ValidateCompatibility(deviceless_compat, expanded_rank2_compat,
                                    /*rank=*/3),
              StatusIs(error::kFailedPrecondition));
  RuntimeCompatibilityInfo changed_non_rank_flag = expanded_rank2_compat;
  changed_non_rank_flag.xla_flags =
      "--xla_dump_to=/tmp/aot_2 --xla_disable_hlo_passes=other_pass";
  EXPECT_THAT(ValidateCompatibility(deviceless_compat, changed_non_rank_flag),
              StatusIs(error::kFailedPrecondition));
}

TEST(DevicelessCompilerTest,
     DevicelessCompilePreservesRankPlaceholderInFreshProcess) {
  if (std::getenv(kRankPlaceholderWorkerEnv) != nullptr) {
    GTEST_SKIP();
  }
  const std::vector<EnvVarOverride> env_overrides = {
      {kRankPlaceholderWorkerEnv, "1"},
      {kRankEnvVar, "2"},
      {kXlaFlagsEnvVar,
       "--xla_dump_to=/tmp/aot_${RANK} --xla_disable_hlo_passes=test_pass"},
      {kLibtpuInitArgsEnvVar, "--tpu_dump_dir=/tmp/tpu_${RANK}"},
      {"TESTBRIDGE_TEST_ONLY",
       "DevicelessCompilerRankWorkerTest.VerifyRankPlaceholderPreserved"},
  };
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<tsl::SubProcess> worker,
      StartWorkerSubProcess("/proc/self/exe", env_overrides));
  std::vector<std::unique_ptr<tsl::SubProcess>> workers;
  workers.push_back(std::move(worker));
  ASSERT_THAT(ReapWorkerProcesses(workers, absl::Minutes(2)),
              absl_testing::IsOk());
}

TEST(DevicelessCompilerTest,
     TraverseAndCompileDevicelessSingleChipSpmdSubsliceAndErrors) {
  ASSERT_FALSE(PjrtBackend::GetInstance().IsInitialized());

  const EagerMode prev_mode = GetEagerMode();
  SetEagerMode(EagerMode::kInternalCompileFxGraph);
  auto cleanup_mode =
      absl::MakeCleanup([prev_mode]() { SetEagerMode(prev_mode); });
  ScopedPythonContextCapturer capturer(OpName::kCompileMlir);
  ScopedPythonContextProvider provider(
      ScopedPythonContextCapturer::GetContext());

  TT_ASSERT_OK_AND_ASSIGN(const at::Tensor x, MakeDevicelessPlaceholder({4}));
  TT_ASSERT_OK_AND_ASSIGN(const at::Tensor neg_out, MakeDeferredNegTensor(x));

  // Error paths: empty result_tensors, invalid/empty target_topology, and
  // duplicate/aliased argument_tensors.
  EXPECT_THAT(TraverseAndCompileDeviceless(/*result_tensors=*/{}, {x},
                                           "TPU v5 lite:1x1")
                  .status(),
              StatusIs(error::kInvalidArgument,
                       HasSubstr("no result tensors provided")));
  EXPECT_THAT(
      TraverseAndCompileDeviceless({neg_out}, {x}, /*target_topology=*/"")
          .status(),
      StatusIs(error::kInvalidArgument));
  EXPECT_THAT(
      TraverseAndCompileDeviceless({neg_out}, {x, x}, "TPU v5 lite:1x1")
          .status(),
      StatusIs(error::kInvalidArgument, HasSubstr("duplicate or aliased")));

  // Collective-free portable compilation with build_mlir_module = false and
  // true.
  TT_ASSERT_OK_AND_ASSIGN(
      const DevicelessCompileResult portable_no_mlir,
      TraverseAndCompileDeviceless({neg_out}, {x}, "TPU v5 lite:1x1",
                                   {.build_mlir_module = false}));
  EXPECT_EQ(portable_no_mlir.module, nullptr);
  EXPECT_FALSE(portable_no_mlir.executable.serialized_executable.empty());
  EXPECT_THAT(portable_no_mlir.partition_world_ranks, IsEmpty());
  EXPECT_EQ(portable_no_mlir.compatibility.num_devices, 1);
  EXPECT_FALSE(portable_no_mlir.executable.subslice_bounds.has_value());

  TT_ASSERT_OK_AND_ASSIGN(
      const DevicelessCompileResult portable_with_mlir,
      TraverseAndCompileDeviceless(
          {neg_out}, {x}, "TPU v5 lite:1x1",
          {.build_mlir_module = true, .module_name = "deviceless_portable"}));
  ASSERT_NE(portable_with_mlir.module, nullptr);
  EXPECT_FALSE(portable_with_mlir.executable.serialized_executable.empty());
  EXPECT_THAT(portable_with_mlir.partition_world_ranks, IsEmpty());

  // Full-topology SPMD collective compilation via
  // ScopedDevicelessProcessGroups.
  const std::string full_pg_name = "deviceless_compile_full_pg";
  {
    TT_ASSERT_OK_AND_ASSIGN(
        ScopedDevicelessProcessGroups guard,
        ScopedDevicelessProcessGroups::Create(
            "TPU v5 lite:2x4",
            {{.group_name = full_pg_name,
              .member_world_ranks = {0, 1, 2, 3, 4, 5, 6, 7},
              .subgroup_member_world_ranks = {{0, 1, 2, 3, 4, 5, 6, 7}}}}));
    const std::optional<std::string_view> private_name =
        guard.ResolvePrivateGroupName(full_pg_name);
    ASSERT_TRUE(private_name.has_value());
    const c10::intrusive_ptr<c10d::ProcessGroup> pg =
        c10d::resolve_process_group(std::string(*private_name));
    TT_ASSERT_OK_AND_ASSIGN(at::Tensor y, MakeDeferredNegTensor(x));
    std::vector<at::Tensor> inout = {y};
    pg->allreduce(inout, c10d::AllreduceOptions{});
    TT_ASSERT_OK_AND_ASSIGN(
        const DevicelessCompileResult spmd_full,
        TraverseAndCompileDeviceless(inout, {x}, "TPU v5 lite:2x4"));
    EXPECT_FALSE(spmd_full.executable.serialized_executable.empty());
    EXPECT_EQ(spmd_full.compatibility.num_devices, 8);
    EXPECT_FALSE(spmd_full.executable.subslice_bounds.has_value());
    EXPECT_THAT(spmd_full.partition_world_ranks,
                UnorderedElementsAre(0, 1, 2, 3, 4, 5, 6, 7));
  }

  // Contiguous 4-chip subslice compilation via ScopedDevicelessProcessGroups.
  const std::string sub_pg_name = "deviceless_compile_sub_pg";
  {
    TT_ASSERT_OK_AND_ASSIGN(
        ScopedDevicelessProcessGroups guard,
        ScopedDevicelessProcessGroups::Create(
            "TPU v5 lite:2x4",
            {{.group_name = sub_pg_name,
              .member_world_ranks = {0, 1, 2, 3},
              .subgroup_member_world_ranks = {{0, 1, 2, 3}, {4, 5, 6, 7}}}}));
    const std::optional<std::string_view> private_name =
        guard.ResolvePrivateGroupName(sub_pg_name);
    ASSERT_TRUE(private_name.has_value());
    const c10::intrusive_ptr<c10d::ProcessGroup> pg =
        c10d::resolve_process_group(std::string(*private_name));
    TT_ASSERT_OK_AND_ASSIGN(at::Tensor y, MakeDeferredNegTensor(x));
    std::vector<at::Tensor> inout = {y};
    pg->allreduce(inout, c10d::AllreduceOptions{});
    TT_ASSERT_OK_AND_ASSIGN(
        const DevicelessCompileResult spmd_sub,
        TraverseAndCompileDeviceless(inout, {x}, "TPU v5 lite:2x4"));
    EXPECT_FALSE(spmd_sub.executable.serialized_executable.empty());
    EXPECT_EQ(spmd_sub.compatibility.num_devices, 8);
    EXPECT_TRUE(spmd_sub.executable.subslice_bounds.has_value());
    EXPECT_THAT(spmd_sub.partition_world_ranks,
                UnorderedElementsAre(0, 1, 2, 3));
  }

  EXPECT_FALSE(PjrtBackend::GetInstance().IsInitialized());
}

}  // namespace
}  // namespace torch_tpu::aot
