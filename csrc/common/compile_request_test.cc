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

#include "csrc/common/compile_request.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "csrc/common/compilation.h"
#include "csrc/common/status_test_utils.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Parser/Parser.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_compiler.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/pjrt/proto/topology_description.pb.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"

namespace torch_tpu {
namespace {

using ::testing::MatchesRegex;

mlir::OwningOpRef<mlir::ModuleOp> ParseModule(
    mlir::MLIRContext& ctx, const std::string_view mlir_text) {
  mlir::OwningOpRef<mlir::ModuleOp> module =
      mlir::parseSourceString<mlir::ModuleOp>(mlir_text, &ctx);
  EXPECT_TRUE(module);
  return module;
}

mlir::OwningOpRef<mlir::ModuleOp> BuildManyArgModule(mlir::MLIRContext& ctx,
                                                     const int num_args) {
  mlir::OpBuilder builder(&ctx);
  const mlir::Location loc = builder.getUnknownLoc();
  mlir::OwningOpRef<mlir::ModuleOp> module = mlir::ModuleOp::create(loc);
  const auto tensor_type =
      mlir::RankedTensorType::get({4}, builder.getF32Type());
  const std::vector<mlir::Type> arg_types(num_args, tensor_type);
  const auto func_type = builder.getFunctionType(arg_types, {tensor_type});
  auto func = mlir::func::FuncOp::create(loc, "main", func_type);
  func.setPublic();
  mlir::Block* const entry = func.addEntryBlock();
  builder.setInsertionPointToStart(entry);
  mlir::Value acc = entry->getArgument(0);
  for (int i = 1; i < num_args; ++i) {
    acc = mlir::stablehlo::AddOp::create(builder, loc, acc,
                                         entry->getArgument(i));
  }
  mlir::func::ReturnOp::create(builder, loc, acc);
  module->push_back(func);
  return module;
}

class FakeTopologyDescription : public xla::PjRtTopologyDescription {
 public:
  FakeTopologyDescription(std::string platform_version,
                          std::string topology_payload)
      : platform_version_(std::move(platform_version)),
        topology_payload_(std::move(topology_payload)) {}

  xla::PjRtPlatformId platform_id() const override { return xla::TpuId(); }
  std::string_view platform_name() const override { return "tpu"; }
  std::string_view platform_version() const override {
    return platform_version_;
  }
  std::vector<std::unique_ptr<const xla::PjRtDeviceDescription>>
  DeviceDescriptions() const override {
    return {};
  }
  absl::StatusOr<uint64_t> Fingerprint() const override { return uint64_t{0}; }
  absl::StatusOr<xla::Layout> GetDefaultLayout(
      xla::PrimitiveType element_type,
      absl::Span<const int64_t> dims) const override {
    return xla::Layout();
  }
  const absl::flat_hash_map<std::string, xla::PjRtDeviceAttribute>& Attributes()
      const override {
    return attrs_;
  }
  absl::StatusOr<xla::PjRtTopologyDescriptionProto> ToProto() const override {
    xla::PjRtTopologyDescriptionProto proto;
    proto.set_platform_id(xla::TpuId());
    proto.set_platform_name("tpu");
    proto.set_platform_version(platform_version_);
    proto.mutable_platform_specific_topology()->set_value(topology_payload_);
    return proto;
  }

 private:
  std::string platform_version_;
  std::string topology_payload_;
  absl::flat_hash_map<std::string, xla::PjRtDeviceAttribute> attrs_;
};

class FakePjRtClientForCompileRequest : public xla::PjRtClient {
 public:
  explicit FakePjRtClientForCompileRequest(
      std::optional<xla::PjRtPluginAttributes> plugin_attrs)
      : plugin_attrs_(std::move(plugin_attrs)) {}

  int process_index() const override { return 0; }
  int device_count() const override { return 4; }
  int addressable_device_count() const override { return 4; }
  absl::Span<xla::PjRtDevice* const> devices() const override { return {}; }
  absl::Span<xla::PjRtDevice* const> addressable_devices() const override {
    return {};
  }
  absl::Span<xla::PjRtMemorySpace* const> memory_spaces() const override {
    return {};
  }
  xla::PjRtPlatformId platform_id() const override { return xla::TpuId(); }
  std::string_view platform_name() const override { return "tpu"; }
  std::string_view platform_version() const override {
    return "FakeTpuPlatform v1";
  }
  std::optional<xla::PjRtPluginAttributes> plugin_attributes() const override {
    return plugin_attrs_;
  }

 private:
  std::optional<xla::PjRtPluginAttributes> plugin_attrs_;
};

TEST(CompileRequestTest,
     LocationStrippedStablehloIgnoresDebugLocationsAndModuleSymName) {
  auto ctx = MakeMlirContext();
  constexpr std::string_view kModA = R"mlir(
module @tt_jit_file_a_L10C1 {
  func.func public @main(%arg0: tensor<4xf32> loc("a.py":10:1)) -> tensor<4xf32> {
    %0 = stablehlo.add %arg0, %arg0 : tensor<4xf32> loc("a.py":11:2)
    return %0 : tensor<4xf32> loc("a.py":12:3)
  } loc("a.py":9:1)
} loc("a.py":1:1)
)mlir";
  constexpr std::string_view kModB = R"mlir(
module @tt_jit_file_b_L99C5 {
  func.func public @main(%arg0: tensor<4xf32> loc("other.py":99:5)) -> tensor<4xf32> {
    %0 = stablehlo.add %arg0, %arg0 : tensor<4xf32> loc("other.py":100:6)
    return %0 : tensor<4xf32> loc("other.py":101:7)
  } loc("other.py":98:1)
} loc("other.py":1:1)
)mlir";

  auto mod_a = ParseModule(*ctx, kModA);
  auto mod_b = ParseModule(*ctx, kModB);
  ASSERT_TRUE(mod_a);
  ASSERT_TRUE(mod_b);

  const mlir::Location orig_loc_a = mod_a->getLoc();
  const auto orig_sym_a = mod_a->getSymName();
  TT_ASSERT_OK_AND_ASSIGN(const std::string bytes_a,
                          SerializeLocationStrippedStablehlo(*mod_a));
  TT_ASSERT_OK_AND_ASSIGN(const std::string bytes_b,
                          SerializeLocationStrippedStablehlo(*mod_b));
  EXPECT_EQ(bytes_a, bytes_b);
  // Caller's original module locations and sym_name must remain unmutated.
  EXPECT_EQ(mod_a->getLoc(), orig_loc_a);
  EXPECT_EQ(mod_a->getSymName(), orig_sym_a);

  TT_ASSERT_OK_AND_ASSIGN(
      const CompileRequest req_a,
      CompileRequest::Create(*mod_a, xla::CompileOptions(), /*is_tpu=*/true,
                             /*xla_flags=*/"", /*libtpu_init_args=*/"",
                             "topo:v7x", "stamp:abc"));
  TT_ASSERT_OK_AND_ASSIGN(
      const CompileRequest req_b,
      CompileRequest::Create(*mod_b, xla::CompileOptions(), /*is_tpu=*/true,
                             /*xla_flags=*/"", /*libtpu_init_args=*/"",
                             "topo:v7x", "stamp:abc"));
  EXPECT_EQ(req_a.key(), req_b.key());
  EXPECT_THAT(req_a.key(), MatchesRegex("^[0-9a-f]{32}$"));
}

TEST(CompileRequestTest,
     LocationStrippedStablehloPreservesBoundedDynamicTypeExtensions) {
  auto ctx = MakeMlirContext();
  constexpr std::string_view kBounded16A = R"mlir(
module @m1 {
  func.func public @main(%arg0: tensor<?x4xf32, #stablehlo.bounds<16, ?>> loc("x.py":1:1)) -> tensor<?x4xf32, #stablehlo.bounds<16, ?>> {
    %0 = stablehlo.add %arg0, %arg0 : tensor<?x4xf32, #stablehlo.bounds<16, ?>> loc("x.py":2:1)
    return %0 : tensor<?x4xf32, #stablehlo.bounds<16, ?>>
  }
}
)mlir";
  constexpr std::string_view kBounded16B = R"mlir(
module @m2 {
  func.func public @main(%arg0: tensor<?x4xf32, #stablehlo.bounds<16, ?>> loc("y.py":50:1)) -> tensor<?x4xf32, #stablehlo.bounds<16, ?>> {
    %0 = stablehlo.add %arg0, %arg0 : tensor<?x4xf32, #stablehlo.bounds<16, ?>> loc("y.py":51:1)
    return %0 : tensor<?x4xf32, #stablehlo.bounds<16, ?>>
  }
}
)mlir";
  constexpr std::string_view kBounded32 = R"mlir(
module @m1 {
  func.func public @main(%arg0: tensor<?x4xf32, #stablehlo.bounds<32, ?>> loc("x.py":1:1)) -> tensor<?x4xf32, #stablehlo.bounds<32, ?>> {
    %0 = stablehlo.add %arg0, %arg0 : tensor<?x4xf32, #stablehlo.bounds<32, ?>> loc("x.py":2:1)
    return %0 : tensor<?x4xf32, #stablehlo.bounds<32, ?>>
  }
}
)mlir";

  auto mod_16a = ParseModule(*ctx, kBounded16A);
  auto mod_16b = ParseModule(*ctx, kBounded16B);
  auto mod_32 = ParseModule(*ctx, kBounded32);
  ASSERT_TRUE(mod_16a);
  ASSERT_TRUE(mod_16b);
  ASSERT_TRUE(mod_32);

  TT_ASSERT_OK_AND_ASSIGN(
      const CompileRequest req_16a,
      CompileRequest::Create(*mod_16a, xla::CompileOptions(), /*is_tpu=*/true,
                             "", "", "topo:v7x", "stamp:1"));
  TT_ASSERT_OK_AND_ASSIGN(
      const CompileRequest req_16b,
      CompileRequest::Create(*mod_16b, xla::CompileOptions(), /*is_tpu=*/true,
                             "", "", "topo:v7x", "stamp:1"));
  TT_ASSERT_OK_AND_ASSIGN(
      const CompileRequest req_32,
      CompileRequest::Create(*mod_32, xla::CompileOptions(), /*is_tpu=*/true,
                             "", "", "topo:v7x", "stamp:1"));

  EXPECT_EQ(req_16a.stablehlo_bytecode, req_16b.stablehlo_bytecode);
  EXPECT_EQ(req_16a.key(), req_16b.key());
  EXPECT_NE(req_16a.stablehlo_bytecode, req_32.stablehlo_bytecode);
  EXPECT_NE(req_16a.key(), req_32.key());
}

TEST(CompileRequestTest,
     LocationStrippedStablehloPreservesLayoutModeAttributes) {
  auto ctx = MakeMlirContext();
  constexpr std::string_view kLayoutAuto = R"mlir(
module {
  func.func public @main(%arg0: tensor<4x4xf32> {mhlo.layout_mode = "auto"} loc("a.py":1:1)) -> (tensor<4x4xf32> {mhlo.layout_mode = "auto"}) {
    return %arg0 : tensor<4x4xf32>
  }
}
)mlir";
  constexpr std::string_view kLayoutDefault = R"mlir(
module {
  func.func public @main(%arg0: tensor<4x4xf32> {mhlo.layout_mode = "default"} loc("a.py":1:1)) -> (tensor<4x4xf32> {mhlo.layout_mode = "default"}) {
    return %arg0 : tensor<4x4xf32>
  }
}
)mlir";
  auto mod_auto = ParseModule(*ctx, kLayoutAuto);
  auto mod_default = ParseModule(*ctx, kLayoutDefault);
  ASSERT_TRUE(mod_auto);
  ASSERT_TRUE(mod_default);

  TT_ASSERT_OK_AND_ASSIGN(
      const CompileRequest req_auto,
      CompileRequest::Create(*mod_auto, xla::CompileOptions(), /*is_tpu=*/true,
                             "", "", "topo:v7x", "stamp:1"));
  TT_ASSERT_OK_AND_ASSIGN(
      const CompileRequest req_default,
      CompileRequest::Create(*mod_default, xla::CompileOptions(),
                             /*is_tpu=*/true, "", "", "topo:v7x", "stamp:1"));
  EXPECT_NE(req_auto.stablehlo_bytecode, req_default.stablehlo_bytecode);
  EXPECT_NE(req_auto.key(), req_default.key());
}

TEST(CompileRequestTest,
     NormalizeCompileFlagsHandlesDumpsAccumulatorsAndPaths) {
  EXPECT_TRUE(IsDiagnosticCompileFlag("--xla_dump_to"));
  EXPECT_TRUE(IsDiagnosticCompileFlag("--xla_dump_hlo_as_text"));
  EXPECT_TRUE(IsDiagnosticCompileFlag("--xla_tpu_dump_logs_to_dir"));
  EXPECT_TRUE(IsDiagnosticCompileFlag("--xla_jf_dump_to"));
  EXPECT_TRUE(IsDiagnosticCompileFlag("--xla_enable_dumping"));
  EXPECT_TRUE(IsDiagnosticCompileFlag("--minloglevel"));
  EXPECT_TRUE(IsDiagnosticCompileFlag("--vmodule"));
  EXPECT_FALSE(IsDiagnosticCompileFlag("--xla_tpu_scoped_vmem_limit_kib"));

  EXPECT_EQ(NormalizeCompileFlags("--xla_dump_to=/tmp/a "
                                  "--xla_dump_hlo_as_text=false "
                                  "--xla_jf_dump_to=/tmp/llo"),
            "");
  EXPECT_EQ(NormalizeCompileFlags("--xla_tpu_scoped_vmem_limit_kib=1"),
            "--xla_tpu_scoped_vmem_limit_kib=1");

  // File-path XLA_FLAGS must never collapse to empty string.
  EXPECT_EQ(NormalizeCompileFlags("/tmp/xla_flags.txt"), "/tmp/xla_flags.txt");

  // Accumulating flags preserve all occurrences in order.
  EXPECT_EQ(NormalizeCompileFlags(
                "--xla_disable_hlo_passes=a --xla_disable_hlo_passes=b"),
            "--xla_disable_hlo_passes=a --xla_disable_hlo_passes=b");
  EXPECT_NE(NormalizeCompileFlags(
                "--xla_disable_hlo_passes=a --xla_disable_hlo_passes=b"),
            NormalizeCompileFlags("--xla_disable_hlo_passes=b"));

  // Quoted values with whitespace cannot collide with separate flags.
  EXPECT_NE(NormalizeCompileFlags("--xla_foo=\"a --xla_bar=1\""),
            NormalizeCompileFlags("--xla_foo=a --xla_bar=1"));

  // Space-separated negative numbers are preserved as values.
  EXPECT_EQ(NormalizeCompileFlags("--xla_some_limit -1"),
            "--xla_some_limit=-1");

  // Reordering and diagnostic differences normalize identically.
  EXPECT_EQ(
      NormalizeCompileFlags(
          "--xla_dump_to=/tmp/a --xla_foo=1 --xla_bar=True --xla_foo=2"),
      NormalizeCompileFlags("--xla_bar=true --xla_dump_to=/tmp/b --xla_foo=2"));
}

TEST(CompileRequestTest, CapturesPostLayoutOptionsAndLargeArgTupling) {
  auto ctx = MakeMlirContext();
  constexpr std::string_view kSimple = R"mlir(
module {
  func.func public @main(%arg0: tensor<4x4xf32>) -> tensor<4x4xf32> {
    %0 = stablehlo.add %arg0, %arg0 : tensor<4x4xf32>
    return %0 : tensor<4x4xf32>
  }
}
)mlir";
  auto simple_mod = ParseModule(*ctx, kSimple);
  ASSERT_TRUE(simple_mod);

  xla::CompileOptions opts_override_only;
  opts_override_only.env_option_overrides.emplace_back(
      "xla_dump_to", std::string("/tmp/override_only"));

  xla::CompileOptions opts_clean_debug;
  opts_clean_debug.executable_build_options.mutable_debug_options();
  xla::CompileOptions opts_dump_a;
  opts_dump_a.executable_build_options.mutable_debug_options()->set_xla_dump_to(
      "/tmp/dump_a");
  opts_dump_a.env_option_overrides.emplace_back("xla_dump_to",
                                                std::string("/tmp/override_a"));
  xla::CompileOptions opts_dump_b;
  opts_dump_b.executable_build_options.mutable_debug_options()->set_xla_dump_to(
      "/tmp/dump_b");
  opts_dump_b.executable_build_options.mutable_debug_options()
      ->set_xla_dump_hlo_as_text(true);

  TT_ASSERT_OK_AND_ASSIGN(
      const CompileRequest req_default,
      CompileRequest::Create(*simple_mod, xla::CompileOptions(),
                             /*is_tpu=*/true, "", "", "topo:v7x", "s1"));
  TT_ASSERT_OK_AND_ASSIGN(
      const CompileRequest req_override_only,
      CompileRequest::Create(*simple_mod, opts_override_only, /*is_tpu=*/true,
                             "--xla_dump_to=/tmp/only", "", "topo:v7x", "s1"));
  TT_ASSERT_OK_AND_ASSIGN(
      const CompileRequest req_clean_debug,
      CompileRequest::Create(*simple_mod, opts_clean_debug, /*is_tpu=*/true, "",
                             "", "topo:v7x", "s1"));
  TT_ASSERT_OK_AND_ASSIGN(
      const CompileRequest req_a,
      CompileRequest::Create(*simple_mod, opts_dump_a, /*is_tpu=*/true,
                             "--xla_dump_to=/tmp/a", "", "topo:v7x", "s1"));
  TT_ASSERT_OK_AND_ASSIGN(
      const CompileRequest req_b,
      CompileRequest::Create(*simple_mod, opts_dump_b, /*is_tpu=*/true,
                             "--xla_dump_to=/tmp/b", "", "topo:v7x", "s1"));
  // Diagnostic overrides and DebugOptions fields must not change the key.
  EXPECT_EQ(req_override_only.key(), req_default.key());
  EXPECT_EQ(req_a.key(), req_clean_debug.key());
  EXPECT_EQ(req_a.key(), req_b.key());

  // Changing layout options must alter the key relative to clean default.
  xla::CompileOptions opts_layout;
  xla::Shape shape = xla::ShapeUtil::MakeShape(xla::F32, {4, 4});
  *shape.mutable_layout() = xla::LayoutUtil::MakeLayout({0, 1});
  opts_layout.argument_layouts = std::vector<xla::Shape>{shape};
  TT_ASSERT_OK_AND_ASSIGN(
      const CompileRequest req_layout,
      CompileRequest::Create(*simple_mod, opts_layout, /*is_tpu=*/true, "", "",
                             "topo:v7x", "s1"));
  EXPECT_NE(req_default.key(), req_layout.key());

  // >2000 arguments on TPU must tuple arguments in CompileOptionsProto.
  auto many_arg_mod = BuildManyArgModule(*ctx, 2001);
  ASSERT_TRUE(many_arg_mod);
  TT_ASSERT_OK_AND_ASSIGN(
      const CompileRequest req_tpu,
      CompileRequest::Create(*many_arg_mod, xla::CompileOptions(),
                             /*is_tpu=*/true, "", "", "topo:v7x", "s1"));
  TT_ASSERT_OK_AND_ASSIGN(
      const CompileRequest req_non_tpu,
      CompileRequest::Create(*many_arg_mod, xla::CompileOptions(),
                             /*is_tpu=*/false, "", "", "topo:v7x", "s1"));
  EXPECT_TRUE(req_tpu.compile_options.parameter_is_tupled_arguments());
  EXPECT_FALSE(req_non_tpu.compile_options.parameter_is_tupled_arguments());
  EXPECT_NE(req_tpu.key(), req_non_tpu.key());
}

TEST(CompileRequestTest,
     KeySeparatesFlagNamespacesTopologyStampAndSchemaVersion) {
  auto ctx = MakeMlirContext();
  constexpr std::string_view kSimple = R"mlir(
module {
  func.func public @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    return %arg0 : tensor<4xf32>
  }
}
)mlir";
  auto mod = ParseModule(*ctx, kSimple);
  ASSERT_TRUE(mod);

  TT_ASSERT_OK_AND_ASSIGN(
      const CompileRequest base,
      CompileRequest::Create(*mod, xla::CompileOptions(), /*is_tpu=*/true,
                             "--xla_foo=1", "", "topo:v7x-2", "stamp:v1"));
  TT_ASSERT_OK_AND_ASSIGN(
      const CompileRequest in_libtpu_args,
      CompileRequest::Create(*mod, xla::CompileOptions(), /*is_tpu=*/true, "",
                             "--xla_foo=1", "topo:v7x-2", "stamp:v1"));
  EXPECT_NE(base.key(), in_libtpu_args.key());

  CompileRequest diff_topo = base;
  diff_topo.topology_identity = "topo:v6e-1";
  EXPECT_NE(base.key(), diff_topo.key());

  CompileRequest diff_stamp = base;
  diff_stamp.compiler_stamp = "stamp:v2";
  EXPECT_NE(base.key(), diff_stamp.key());

  CompileRequest diff_schema = base;
  diff_schema.schema_version = kCompileRequestSchemaVersion + 1;
  EXPECT_NE(base.key(), diff_schema.key());
}

TEST(CompileRequestTest,
     TopologyIdentityStripsPlatformVersionAndReflectsTopologyPayload) {
  FakeTopologyDescription topo_build_a("libtpu built 2026-12-01", "tpu7x:2x2");
  FakeTopologyDescription topo_build_b("libtpu built 2026-12-09", "tpu7x:2x2");
  FakeTopologyDescription topo_other("libtpu built 2026-12-09", "v6e:1x1");

  TT_ASSERT_OK_AND_ASSIGN(const std::string id_a,
                          GetCanonicalTopologyIdentity(topo_build_a));
  TT_ASSERT_OK_AND_ASSIGN(const std::string id_b,
                          GetCanonicalTopologyIdentity(topo_build_b));
  TT_ASSERT_OK_AND_ASSIGN(const std::string id_other,
                          GetCanonicalTopologyIdentity(topo_other));
  EXPECT_EQ(id_a, id_b);
  EXPECT_NE(id_a, id_other);
}

TEST(CompileRequestTest, ClientFactoryPrefersPluginBuildStampAndFallsBack) {
  auto ctx = MakeMlirContext();
  constexpr std::string_view kSimple = R"mlir(
module {
  func.func public @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    return %arg0 : tensor<4xf32>
  }
}
)mlir";
  auto mod = ParseModule(*ctx, kSimple);
  ASSERT_TRUE(mod);

  xla::PjRtPluginAttributes stamped_attrs;
  stamped_attrs.pjrt_c_api_major_version = 0;
  stamped_attrs.pjrt_c_api_minor_version = 90;
  stamped_attrs.attributes["pjrt_build_stamp"] =
      std::string("0123456789abcdef0123456789abcdef");
  FakePjRtClientForCompileRequest stamped_client(stamped_attrs);
  FakeTopologyDescription subslice_topo("libtpu v1", "subslice:1x1");

  TT_ASSERT_OK_AND_ASSIGN(
      const CompileRequest stamped_req,
      CompileRequest::Create(stamped_client, *mod, xla::CompileOptions()));
  EXPECT_EQ(stamped_req.compiler_stamp,
            "pjrt_build_stamp:0123456789abcdef0123456789abcdef");
  EXPECT_FALSE(stamped_req.topology_identity.empty());

  TT_ASSERT_OK_AND_ASSIGN(const CompileRequest subslice_req,
                          CompileRequest::Create(stamped_client, subslice_topo,
                                                 *mod, xla::CompileOptions()));
  EXPECT_NE(subslice_req.topology_identity, stamped_req.topology_identity);
  EXPECT_NE(subslice_req.key(), stamped_req.key());

  FakePjRtClientForCompileRequest unstamped_client(std::nullopt);
  TT_ASSERT_OK_AND_ASSIGN(
      const CompileRequest fallback_req,
      CompileRequest::Create(unstamped_client, *mod, xla::CompileOptions()));
  EXPECT_NE(fallback_req.compiler_stamp, stamped_req.compiler_stamp);
  EXPECT_FALSE(fallback_req.compiler_stamp.empty());
  EXPECT_NE(fallback_req.key(), stamped_req.key());
}

}  // namespace
}  // namespace torch_tpu
