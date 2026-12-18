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

#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/status/status_matchers.h"
#include "csrc/common/compilation.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/shape.h"
#include "csrc/common/status_test_utils.h"
#include "csrc/pjrt/pjrt_execute.h"
#include "csrc/pjrt/pjrt_state.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "xla/hlo/builder/xla_builder.h"
#include "xla/hlo/builder/xla_computation.h"
#include "xla/layout.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"

namespace torch_tpu {
namespace {

using absl_testing::StatusIs;
using testing::HasSubstr;

class PjrtExecuteRelayoutDisabledTest : public testing::Test {
 protected:
  void SetUp() override {
    ResetArgumentRelayoutFallbackCount();
    PjrtBackend::GetInstance().SetPjRtInitializationOptions(
        {.device_type = "tpu"});
    TT_ASSERT_OK_AND_ASSIGN(client_, PjrtBackend::GetInstance().GetClient());
    ASSERT_FALSE(client_->addressable_devices().empty());
    TT_ASSERT_OK_AND_ASSIGN(
        memory_space_,
        client_->addressable_devices()[0]->default_memory_space());
  }

  void TearDown() override { PjrtBackend::GetInstance().Shutdown(); }

  xla::PjRtClient* client_ = nullptr;
  xla::PjRtMemorySpace* memory_space_ = nullptr;
};

TEST_F(PjrtExecuteRelayoutDisabledTest,
       EnvVarDisablesRelayoutFallbackAndRejectsMismatch) {
  const xla::Shape default_layout_shape =
      xla::ShapeUtil::MakeShapeWithDenseLayout(xla::F32, /*dimensions=*/{8, 8},
                                               /*minor_to_major=*/{1, 0});
  xla::XlaBuilder builder("relayout_disabled_test");
  const xla::XlaOp p0 =
      xla::Parameter(&builder, 0, default_layout_shape, "input_0");
  TT_ASSERT_OK_AND_ASSIGN(const xla::XlaComputation computation,
                          builder.Build(p0));

  xla::CompileOptions compile_options;
  compile_options.argument_layouts = {default_layout_shape};
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtLoadedExecutable> loaded_exec,
      client_->CompileAndLoad(computation, compile_options));
  TT_ASSERT_OK_AND_ASSIGN(
      const SharedLoadedExecutableWithMetadata executable,
      LoadedExecutableWithMetadata::MakeShared(std::move(loaded_exec)));

  const xla::Layout col_major({0, 1});
  const std::vector<float> host_input(64, 1.0f);
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> mismatched_buf,
      client_->BufferFromHostBuffer(
          host_input.data(), xla::F32, /*dims=*/{8, 8},
          /*byte_strides=*/std::nullopt,
          xla::PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*on_done_with_host_buffer=*/nullptr, memory_space_, &col_major));

  const Shape logical_shape({8, 8}, mlir::ElementType::F32);
  EXPECT_THAT(
      Execute(executable, {mismatched_buf.get()}, {logical_shape},
              ArgumentLayoutValidation::kValidate),
      StatusIs(error::kInvalidArgument,
               HasSubstr("expected argument 0 to have on-device layout")));
  EXPECT_EQ(GetArgumentRelayoutFallbackCount(), 0);
  EXPECT_EQ(GetArgumentRelayoutCacheSize(), 0);
}

}  // namespace
}  // namespace torch_tpu
