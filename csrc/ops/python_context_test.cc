/*
 * Copyright 2025 Google LLC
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

#include "csrc/ops/python_context.h"

#include <memory>
#include <optional>

#include "c10/util/ThreadLocalDebugInfo.h"
#include "csrc/common/context_manager.h"
#include "csrc/common/context_states.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/python_context_testing.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Support/DebugStringHelper.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"

namespace torch_tpu {
namespace {

using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;

PythonContext CaptureOpContext(const OpName op) {
  const ScopedPythonContextCapturer capturer(op);
  return ScopedPythonContextCapturer::GetContext();
}

PythonContext CaptureNestedOpContext(const PythonApiName outer_api,
                                     const OpName inner_op) {
  const ScopedPythonContextCapturer outer(outer_api);
  const ScopedPythonContextCapturer inner(inner_op);
  return ScopedPythonContextCapturer::GetContext();
}

TEST(CaptureCurrentPythonTrackback, CapturesPythonStack) {
  mlir::MLIRContext ctx;
  const ScopedPythonContextCapturer capturer(OpName::kAdd);
  const ScopedTracebackForTesting traceback(
      CaptureCurrentPythonTrackback(PythonStackLocationOptions::kPythonOnly));
  auto loc = MakeMlirLocation(ctx, ScopedPythonContextCapturer::GetContext());
  EXPECT_THAT(mlir::debugString(loc),
              Not(HasSubstr("CaptureCurrentPythonTrackback")));
}

TEST(CaptureCurrentPythonTrackback, CapturesCppStackWhenRequested) {
  mlir::MLIRContext ctx;
  const ScopedPythonContextCapturer capturer(OpName::kAdd);
  const ScopedTracebackForTesting traceback(
      CaptureCurrentPythonTrackback(PythonStackLocationOptions::kPythonAndCpp));
  auto loc = MakeMlirLocation(ctx, ScopedPythonContextCapturer::GetContext());
  EXPECT_THAT(mlir::debugString(loc),
              HasSubstr("CapturesCppStackWhenRequested"));
}

TEST(ScopedPythonContextCapturer, NoObjectIsAlive) {
  EXPECT_FALSE(ScopedPythonContextCapturer::MaybeGetContext().has_value());
}

TEST(ScopedPythonContextCapturer, OneObjectIsAlive) {
  {
    ScopedPythonContextCapturer capturer(OpName::kAdd);
    EXPECT_THAT(ScopedPythonContextCapturer::GetContext().op_call_chain(),
                ElementsAre("add"));
    const auto& context = ScopedPythonContextCapturer::MaybeGetContext();
    ASSERT_TRUE(context.has_value());
    EXPECT_THAT(context->op_call_chain(), ElementsAre("add"));
  }
  const auto& context = ScopedPythonContextCapturer::MaybeGetContext();
  EXPECT_FALSE(context.has_value());
}

TEST(ScopedPythonContextCapturer, TwoObjectsAreAlive) {
  {
    ScopedPythonContextCapturer capturer(OpName::kAdd);
    {
      ScopedPythonContextCapturer capturer(OpName::kBmm);
      EXPECT_THAT(ScopedPythonContextCapturer::GetContext().op_call_chain(),
                  ElementsAre("add", "bmm"));
      const auto& context = ScopedPythonContextCapturer::MaybeGetContext();
      ASSERT_TRUE(context.has_value());
      EXPECT_THAT(context->op_call_chain(), ElementsAre("add", "bmm"));
    }
    EXPECT_THAT(ScopedPythonContextCapturer::GetContext().op_call_chain(),
                ElementsAre("add"));
    const auto& context = ScopedPythonContextCapturer::MaybeGetContext();
    ASSERT_TRUE(context.has_value());
    EXPECT_THAT(context->op_call_chain(), ElementsAre("add"));
  }
  const auto& context = ScopedPythonContextCapturer::MaybeGetContext();
  EXPECT_FALSE(context.has_value());
}

class ScopedPythonContextCapturerTrackebackTest : public testing::Test {
 protected:
  ~ScopedPythonContextCapturerTrackebackTest() override {
    // Restore the default state.
    PopContextState<EnableTracebacksContextState>();
  }
};

TEST_F(ScopedPythonContextCapturerTrackebackTest,
       CapturesTracebackWhenEnabled) {
  PushContextState<EnableTracebacksContextState>(TracebackMode::kEnabled);
  {
    ScopedPythonContextCapturer capturer(OpName::kAdd);
    auto context = ScopedPythonContextCapturer::GetContext();

    // The traceback is not nullptr, but we don't check its contents because
    // this created context has no python frames (and hence, is empty).
    ASSERT_NE(context.traceback(), nullptr);
  }
}

TEST_F(ScopedPythonContextCapturerTrackebackTest,
       DoesNotCaptureTracebackWhenDisabled) {
  PushContextState<EnableTracebacksContextState>(TracebackMode::kDisabled);
  {
    ScopedPythonContextCapturer capturer(OpName::kAdd);
    auto context = ScopedPythonContextCapturer::GetContext();
    EXPECT_TRUE(context.traceback() == nullptr);
  }
}

TEST_F(ScopedPythonContextCapturerTrackebackTest,
       ScopedTracebackForTestingRestoresPreviousTraceback) {
  PushContextState<EnableTracebacksContextState>(TracebackMode::kDisabled);
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  const auto traceback = std::make_shared<PythonTraceback>();
  {
    const ScopedTracebackForTesting traceback_override(traceback);
    EXPECT_EQ(ScopedPythonContextCapturer::GetContext().traceback(), traceback);
  }
  EXPECT_EQ(ScopedPythonContextCapturer::GetContext().traceback(), nullptr);
}

class ScopedTracebackMode {
 public:
  explicit ScopedTracebackMode(const TracebackMode mode) {
    PushContextState<EnableTracebacksContextState>(mode);
  }
  ScopedTracebackMode(const ScopedTracebackMode&) = delete;
  ScopedTracebackMode& operator=(const ScopedTracebackMode&) = delete;
  ScopedTracebackMode(ScopedTracebackMode&&) = delete;
  ScopedTracebackMode& operator=(ScopedTracebackMode&&) = delete;
  ~ScopedTracebackMode() { PopContextState<EnableTracebacksContextState>(); }
};

TEST(ScopedPythonContextCapturerLazyTracebackTest,
     DefersCaptureUntilGetContextAndGetRootOpNameDoesNotCapture) {
  const ScopedTracebackMode enabled(TracebackMode::kEnabled);
  const ScopedPythonContextCapturer capturer(OpName::kAdd);
  EXPECT_EQ(GetRootOpName(OpName::kSub), "add");
  const ScopedTracebackMode disabled(TracebackMode::kDisabled);
  EXPECT_EQ(ScopedPythonContextCapturer::GetContext().traceback(), nullptr);
}

TEST(ScopedPythonContextCapturerLazyTracebackTest,
     CachesTracebackAcrossNestedAndRepeatedGetContextAndResetsOnDestroy) {
  const ScopedTracebackMode enabled(TracebackMode::kEnabled);
  {
    const ScopedPythonContextCapturer root(OpName::kAdd);
    const MaybeSharedTraceback first_tb =
        ScopedPythonContextCapturer::GetContext().traceback();
    ASSERT_NE(first_tb, nullptr);

    const ScopedTracebackMode disabled(TracebackMode::kDisabled);
    {
      const ScopedPythonContextCapturer nested(OpName::kBmm);
      EXPECT_EQ(ScopedPythonContextCapturer::GetContext().traceback(),
                first_tb);
    }
    EXPECT_EQ(ScopedPythonContextCapturer::GetContext().traceback(), first_tb);
  }
  const ScopedTracebackMode disabled(TracebackMode::kDisabled);
  const ScopedPythonContextCapturer next_root(OpName::kAdd);
  EXPECT_EQ(ScopedPythonContextCapturer::GetContext().traceback(), nullptr);
}

TEST(ScopedPythonContextCapturerLazyTracebackTest,
     CachesDisabledStateAcrossSubsequentGetContext) {
  const ScopedTracebackMode disabled(TracebackMode::kDisabled);
  const ScopedPythonContextCapturer root(OpName::kAdd);
  EXPECT_EQ(ScopedPythonContextCapturer::GetContext().traceback(), nullptr);
  const ScopedTracebackMode enabled(TracebackMode::kEnabled);
  EXPECT_EQ(ScopedPythonContextCapturer::GetContext().traceback(), nullptr);
}

TEST(ScopedPythonContextCapturerLazyTracebackTest,
     ScopedTracebackForTestingNullptrSuppressesCaptureAndRestoresUncaptured) {
  const ScopedTracebackMode enabled(TracebackMode::kEnabled);
  {
    const ScopedPythonContextCapturer capturer(OpName::kAdd);
    {
      const ScopedTracebackForTesting override_null(nullptr);
      EXPECT_EQ(ScopedPythonContextCapturer::GetContext().traceback(), nullptr);
    }
    // Restored to uncaptured state, so lazy capture runs on next GetContext().
    EXPECT_NE(ScopedPythonContextCapturer::GetContext().traceback(), nullptr);
  }
  {
    const ScopedPythonContextCapturer capturer(OpName::kAdd);
    {
      const ScopedTracebackForTesting override_null(nullptr);
      EXPECT_EQ(ScopedPythonContextCapturer::GetContext().traceback(), nullptr);
    }
    // Restored to uncaptured state, so disabling before GetContext() avoids
    // capture.
    const ScopedTracebackMode disabled(TracebackMode::kDisabled);
    EXPECT_EQ(ScopedPythonContextCapturer::GetContext().traceback(), nullptr);
  }
}

TEST(ScopedPythonContextCapturerLazyTracebackTest,
     CapturePythonTracebackIfNeededNoOpsWithoutCapturerAndPreCaptures) {
  const ScopedTracebackMode enabled(TracebackMode::kEnabled);
  // Safe no-op when no capturer is alive; must not leave stale traceback state
  // for the next root capturer.
  CapturePythonTracebackIfNeeded();

  const ScopedPythonContextCapturer capturer(OpName::kAdd);
  CapturePythonTracebackIfNeeded();
  const ScopedTracebackMode disabled(TracebackMode::kDisabled);
  EXPECT_NE(ScopedPythonContextCapturer::GetContext().traceback(), nullptr);
}

TEST(ScopedPythonContextProvider, NoObjectIsAlive) {
  const auto& context = ScopedPythonContextProvider::MaybeGetContext();
  EXPECT_FALSE(context.has_value());
}

TEST(ScopedPythonContextProvider, OneObjectIsAlive) {
  mlir::MLIRContext ctx;
  mlir::Location loc = mlir::FileLineColLoc::get(&ctx, "add", 1, 2);
  mlir::MlirBuilder builder(ctx, loc);
  {
    ScopedPythonContextProvider provider(CaptureOpContext(OpName::kAdd),
                                         &builder);
    EXPECT_NE(builder.getLoc(), loc);
    const auto& context = ScopedPythonContextProvider::MaybeGetContext();
    ASSERT_TRUE(context.has_value());
    EXPECT_THAT(context->op_call_chain(), ElementsAre("add"));
  }
  EXPECT_EQ(builder.getLoc(), loc);
  const auto& context = ScopedPythonContextProvider::MaybeGetContext();
  EXPECT_FALSE(context.has_value());
}

TEST(ScopedPythonContextProvider, TwoObjectsAreAlive) {
  mlir::MLIRContext ctx;
  mlir::Location loc = mlir::FileLineColLoc::get(&ctx, "add", 1, 2);
  mlir::MlirBuilder builder(ctx, loc);
  {
    ScopedPythonContextProvider provider(CaptureOpContext(OpName::kAdd),
                                         &builder);
    {
      ScopedPythonContextProvider provider(CaptureOpContext(OpName::kSub),
                                           &builder);
      EXPECT_NE(builder.getLoc(), loc);
      const auto& context = ScopedPythonContextProvider::MaybeGetContext();
      ASSERT_TRUE(context.has_value());
      EXPECT_THAT(context->op_call_chain(), ElementsAre("sub"));
    }
    EXPECT_NE(builder.getLoc(), loc);
    const auto& context = ScopedPythonContextProvider::MaybeGetContext();
    ASSERT_TRUE(context.has_value());
    EXPECT_THAT(context->op_call_chain(), ElementsAre("add"));
  }
  EXPECT_EQ(builder.getLoc(), loc);
  const auto& context = ScopedPythonContextProvider::MaybeGetContext();
  EXPECT_FALSE(context.has_value());
}

TEST(GetOriginalOpName, ReturnsCurrentOpNameWhenNoContextIsAlive) {
  EXPECT_EQ(GetRootOpName(OpName::kAdd), "add");
}

TEST(GetOriginalOpName, ReturnsFirstOpNameWhenCapturerIsAlive) {
  {
    ScopedPythonContextCapturer capturer(OpName::kAdd);
    EXPECT_EQ(GetRootOpName(OpName::kSub), "add");
    {
      ScopedPythonContextCapturer capturer(OpName::kCatOut);
      EXPECT_EQ(GetRootOpName(OpName::kSub), "add");
    }
    EXPECT_EQ(GetRootOpName(OpName::kSub), "add");
  }
  EXPECT_EQ(GetRootOpName(OpName::kSub), "sub");
}

TEST(GetOriginalOpName, ReturnsFirstOpNameWhenProviderIsAlive) {
  mlir::MLIRContext ctx;
  mlir::Location loc = mlir::FileLineColLoc::get(&ctx, "add", 1, 2);
  mlir::MlirBuilder builder(ctx, loc);
  {
    ScopedPythonContextProvider provider(CaptureOpContext(OpName::kAdd),
                                         &builder);
    EXPECT_EQ(GetRootOpName(OpName::kSub), "add");
    {
      ScopedPythonContextProvider provider(
          CaptureNestedOpContext(PythonApiName("baz"), OpName::kAdd), &builder);
      EXPECT_EQ(GetRootOpName(OpName::kSub), "baz");
    }
    EXPECT_EQ(GetRootOpName(OpName::kSub), "add");
  }
  EXPECT_EQ(GetRootOpName(OpName::kSub), "sub");
}

TEST(ScopedPythonContextCapturer, CapturesNameScopesAndFormatsMlirLocation) {
  mlir::MLIRContext ctx;
  const NameScopeGuard block_scope("layers.0[SimpleTransformerBlock]");
  const NameScopeGuard attn_scope("attn[SimpleAttention]");
  // Duplicate nested scopes collapse into one while keeping the pops balanced.
  const NameScopeGuard dup_scope("attn[SimpleAttention]");

  ScopedPythonContextCapturer capturer(OpName::kBmm);
  const PythonContext context = ScopedPythonContextCapturer::GetContext();
  EXPECT_THAT(
      context.name_scopes(),
      ElementsAre("layers.0[SimpleTransformerBlock]", "attn[SimpleAttention]"));
  EXPECT_EQ(GetRootOpName(OpName::kAdd), "bmm");
  const mlir::Location loc = MakeMlirLocation(ctx, context);
  EXPECT_THAT(mlir::debugString(loc),
              HasSubstr("layers.0[SimpleTransformerBlock]/"
                        "attn[SimpleAttention]/bmm/bmm"));
}

TEST(ScopedPythonContextCapturer, InternalConstantSuppressesActiveNameScopes) {
  const NameScopeGuard block_scope("layers.0[SimpleTransformerBlock]");

  ScopedPythonContextCapturer capturer(OpName::kTorchTpuInternalConstant);
  EXPECT_THAT(ScopedPythonContextCapturer::GetContext().name_scopes(),
              IsEmpty());
}

TEST(ScopedPythonContextCapturer, PushEmptyNameScopesIsolatesFromOuterScopes) {
  const NameScopeGuard block_scope("layers.0[SimpleTransformerBlock]");
  const NameScopeHierarchyGuard clear_scopes({});

  ScopedPythonContextCapturer capturer(OpName::kBmm);
  EXPECT_THAT(ScopedPythonContextCapturer::GetContext().name_scopes(),
              IsEmpty());
}

TEST(ScopedPythonContextCapturer, PushNameScopesReplacesActiveHierarchy) {
  const NameScopeGuard outer_scope("outer_scope");
  const NameScopeHierarchyGuard mlp_scopes(
      {"layers.0[SimpleTransformerBlock]", "mlp[SimpleMLP]"});

  ScopedPythonContextCapturer capturer(OpName::kBmm);
  EXPECT_THAT(
      ScopedPythonContextCapturer::GetContext().name_scopes(),
      ElementsAre("layers.0[SimpleTransformerBlock]", "mlp[SimpleMLP]"));
}

TEST(ScopedPythonContextCapturer, NameScopesRestoreViaDebugInfoGuard) {
  std::shared_ptr<c10::ThreadLocalDebugInfo> saved_debug_info;
  {
    const NameScopeGuard backward_scope("backward_phase");
    saved_debug_info = c10::ThreadLocalDebugInfo::current();
  }
  // Scope has been popped.
  const PythonContext unguarded_context = CaptureOpContext(OpName::kAdd);
  // Restoring saved_debug_info via DebugInfoGuard (as PyTorch's C++ autograd
  // engine does when dispatching backward tasks) restores the backward
  // caller's name scopes.
  std::optional<PythonContext> guarded_context;
  {
    c10::DebugInfoGuard guard(saved_debug_info);
    guarded_context = CaptureOpContext(OpName::kMul);
  }

  ASSERT_TRUE(guarded_context.has_value());
  EXPECT_THAT(unguarded_context.name_scopes(), IsEmpty());
  EXPECT_THAT(guarded_context->name_scopes(), ElementsAre("backward_phase"));
}

TEST(ScopedPythonContextCapturer,
     KernelNameSanitizesDelimitersAndNestsUnderCustomKernel) {
  mlir::MLIRContext ctx;
  const NameScopeHierarchyGuard block_scope({"layers.0[Block]"});

  ScopedPythonContextCapturer api_capturer(PythonApiName{"call_custom_kernel"});
  ScopedPythonContextCapturer custom_kernel_capturer(OpName::kCustomKernel);
  ScopedPythonContextCapturer kernel_capturer(
      KernelName{"pallas::ns/my_kernel:v1@fn;tag"});

  const PythonContext context = ScopedPythonContextCapturer::GetContext();
  const mlir::Location loc = MakeMlirLocation(ctx, context);

  EXPECT_THAT(context.op_call_chain(),
              ElementsAre("call_custom_kernel", "custom_kernel",
                          "pallas_ns_my_kernel_v1_fn_tag"));
  EXPECT_EQ(GetRootOpName(std::nullopt), "call_custom_kernel");
  EXPECT_EQ(mlir::debugString(loc),
            "loc(\"layers.0[Block]/call_custom_kernel/custom_kernel/"
            "pallas_ns_my_kernel_v1_fn_tag\")");
}

}  // namespace
}  // namespace torch_tpu
