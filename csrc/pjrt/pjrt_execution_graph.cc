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

#include "csrc/pjrt/pjrt_execution_graph.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/absl_check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/utils.h"
#include "csrc/pjrt/pjrt_state.h"
#include "csrc/pjrt/pjrt_utils.h"
#include "xla/future.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"

#if TT_IS_INTERNAL_TORCH_TPU
#include "xla/pjrt/c/pjrt_c_api.h"
#include "xla/pjrt/c/pjrt_c_api_execution_graph_extension.h"
#include "xla/pjrt/c/pjrt_c_api_helpers.h"
#include "xla/pjrt/c/pjrt_c_api_status_utils.h"
#include "xla/pjrt/c_api_client/pjrt_c_api_client.h"
#include "xla/primitive_util.h"
#endif

namespace torch_tpu {
namespace {

#if TT_IS_INTERNAL_TORCH_TPU

struct ExecutionGraphExtensionContext {
  absl_nonnull std::shared_ptr<xla::PjRtClient> shared_client;
  xla::PjRtCApiClient* absl_nonnull capi_client;
  const PJRT_Api* absl_nonnull c_api;
  const PJRT_ExecutionGraph_Extension* absl_nonnull extension;
};

bool HasRequiredEntryPoints(const PJRT_ExecutionGraph_Extension& ext) {
  return ext.base.struct_size >= PJRT_ExecutionGraph_Extension_STRUCT_SIZE &&
         ext.is_executable_supported != nullptr &&
         ext.builder_create != nullptr && ext.builder_destroy != nullptr &&
         ext.builder_create_queue != nullptr &&
         ext.builder_create_sync_event != nullptr &&
         ext.builder_record_sync_event != nullptr &&
         ext.builder_wait_sync_event != nullptr &&
         ext.builder_add_executable_node != nullptr &&
         ext.builder_add_host_to_device_copy_node != nullptr &&
         ext.builder_add_device_to_device_copy_node != nullptr &&
         ext.builder_build != nullptr && ext.update_node_buffers != nullptr &&
         ext.execute != nullptr && ext.destroy != nullptr;
}

absl::StatusOr<ExecutionGraphExtensionContext> GetExtensionContext() {
  TT_ASSIGN_OR_RETURN(std::shared_ptr<xla::PjRtClient> absl_nullable raw_client,
                      PjrtBackend::GetInstance().GetSharedClient());
  if (raw_client == nullptr) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Internal C++ PJRT wrapper.
               error::kUnavailable)
           << "PjRt client is not initialized";
  }
  auto* const capi_client =
      dynamic_cast<xla::PjRtCApiClient*>(raw_client.get());
  const PJRT_Api* const c_api =
      capi_client != nullptr ? capi_client->pjrt_c_api() : nullptr;
  if (capi_client == nullptr || c_api == nullptr ||
      capi_client->pjrt_c_client() == nullptr) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Internal C++ PJRT wrapper.
               error::kUnavailable)
           << "PjRt execution graph extension requires a PjRtCApiClient";
  }
  const auto* const extension =
      capi_client->FindExtension<PJRT_ExecutionGraph_Extension>(
          PJRT_Extension_Type_ExecutionGraph);
  if (extension == nullptr || !HasRequiredEntryPoints(*extension)) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Internal C++ PJRT wrapper.
               error::kUnavailable)
           << "PjRt execution graph extension is not available in this plugin";
  }
  return ExecutionGraphExtensionContext{
      .shared_client = std::move(raw_client),
      .capi_client = capi_client,
      .c_api = c_api,
      .extension = extension,
  };
}

xla::Future<void> ConvertOptionalCEventToFuture(
    PJRT_Event* absl_nullable event, const PJRT_Api* absl_nonnull c_api) {
  if (event == nullptr) {
    return xla::Future<void>(absl::OkStatus());
  }
  return pjrt::ConvertCEventToCppFuture(event, c_api);
}

using OwnershipFlagVector = absl::InlinedVector<bool, 16>;

absl::StatusOr<PJRT_Buffer* absl_nonnull> ExtractCApiBuffer(
    xla::PjRtBuffer* absl_nullable buffer,
    const xla::PjRtClient* absl_nullable expected_client) {
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Internal C++ PJRT wrapper.
      buffer != nullptr, error::kInvalidArgument)
      << "buffer must not be null";
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=PjRt C API backend invariant
      buffer->client() == expected_client, error::kInvalidArgument)
      << "buffer does not belong to the execution graph's PJRT client";
  const auto* const capi_buffer =
      dynamic_cast<const xla::PjRtCApiBuffer*>(buffer);
  PJRT_Buffer* const c_buffer =
      capi_buffer != nullptr ? capi_buffer->c_buffer() : nullptr;
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=PjRt C API backend invariant
      c_buffer != nullptr, error::kInvalidArgument)
      << "buffer must be a PjRtCApiBuffer backed by a non-null PJRT_Buffer";
  return c_buffer;
}

PJRT_GraphCoreTarget ToPjRtGraphCoreTarget(const CorePinningMode mode) {
  switch (mode) {
    case CorePinningMode::kUnpinned:
      return PJRT_GraphCoreTarget_Default;
    case CorePinningMode::kTensorCore:
      return PJRT_GraphCoreTarget_TensorCore;
    case CorePinningMode::kSparseCore:
      return PJRT_GraphCoreTarget_SparseCore;
  }
  return PJRT_GraphCoreTarget_Default;
}

absl::StatusOr<OwnershipFlagVector> ConvertOwnershipFlags(
    const absl::Span<const GraphBufferOwnership> ownerships,
    const size_t expected_count) {
  OwnershipFlagVector out_flags;
  if (ownerships.empty()) {
    return out_flags;
  }
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Internal C++ PJRT wrapper.
      ownerships.size() == expected_count, error::kInvalidArgument)
      << "expected " << expected_count << " buffer ownership flags, got "
      << ownerships.size();
  out_flags.reserve(ownerships.size());
  for (const GraphBufferOwnership ownership : ownerships) {
    out_flags.push_back(ownership == GraphBufferOwnership::kInternalScratch);
  }
  return out_flags;
}

#endif  // TT_IS_INTERNAL_TORCH_TPU

}  // namespace

struct PjRtExecutionGraph::Impl {
#if TT_IS_INTERNAL_TORCH_TPU
  // Declared first so `client` outlives `~Impl()`'s `destroy(graph)` call.
  absl_nonnull std::shared_ptr<xla::PjRtClient> client;
  const PJRT_Api* absl_nonnull c_api;
  const PJRT_ExecutionGraph_Extension* absl_nonnull extension;
  PJRT_ExecutionGraph* absl_nullable graph = nullptr;

  Impl(absl_nonnull std::shared_ptr<xla::PjRtClient> shared_client,
       const PJRT_Api* absl_nonnull api,
       const PJRT_ExecutionGraph_Extension* absl_nonnull ext,
       PJRT_ExecutionGraph* absl_nonnull built_graph)
      : client(std::move(shared_client)),
        c_api(api),
        extension(ext),
        graph(built_graph) {}

  Impl(const Impl&) = delete;
  Impl& operator=(const Impl&) = delete;

  ~Impl() {
    if (graph != nullptr) {
      PJRT_ExecutionGraph_Destroy_Args args;
      args.struct_size = PJRT_ExecutionGraph_Destroy_Args_STRUCT_SIZE;
      args.extension_start = nullptr;
      args.graph = graph;
      pjrt::LogFatalIfPjrtError(extension->destroy(&args), c_api);
    }
  }
#endif
};

struct PjRtExecutionGraphBuilder::Impl {
#if TT_IS_INTERNAL_TORCH_TPU
  // Declared first so `client` outlives `~Impl()`'s `builder_destroy(builder)`
  // call if the builder was abandoned or failed `Build()`.
  absl_nonnull std::shared_ptr<xla::PjRtClient> client;
  const PJRT_Api* absl_nonnull c_api;
  const PJRT_ExecutionGraph_Extension* absl_nonnull extension;
  PJRT_ExecutionGraphBuilder* absl_nullable builder = nullptr;

  Impl(absl_nonnull std::shared_ptr<xla::PjRtClient> shared_client,
       const PJRT_Api* absl_nonnull api,
       const PJRT_ExecutionGraph_Extension* absl_nonnull ext,
       PJRT_ExecutionGraphBuilder* absl_nonnull created_builder)
      : client(std::move(shared_client)),
        c_api(api),
        extension(ext),
        builder(created_builder) {}

  Impl(const Impl&) = delete;
  Impl& operator=(const Impl&) = delete;

  ~Impl() {
    if (builder != nullptr) {
      PJRT_ExecutionGraph_Builder_Destroy_Args args;
      args.struct_size = PJRT_ExecutionGraph_Builder_Destroy_Args_STRUCT_SIZE;
      args.extension_start = nullptr;
      args.builder = builder;
      pjrt::LogFatalIfPjrtError(extension->builder_destroy(&args), c_api);
    }
  }
#endif
};

bool IsExecutionGraphExtensionAvailable() {
#if TT_IS_INTERNAL_TORCH_TPU
  return GetExtensionContext().ok();
#else
  return false;
#endif
}

ExecutableGraphSupport QueryExecutableGraphSupport(
    [[maybe_unused]] const xla::PjRtLoadedExecutable& executable) {
#if TT_IS_INTERNAL_TORCH_TPU
  const absl::StatusOr<ExecutionGraphExtensionContext> ctx =
      GetExtensionContext();
  if (!ctx.ok()) {
    return ExecutableGraphSupport{
        .is_supported = false,
        .unsupported_reason = std::string(ctx.status().message()),
    };
  }
  if (executable.client() != ctx->shared_client.get()) {
    return ExecutableGraphSupport{
        .is_supported = false,
        .unsupported_reason =
            "executable does not belong to the active PJRT client",
    };
  }
  const auto* const capi_executable =
      dynamic_cast<const xla::PjRtCApiLoadedExecutable*>(&executable);
  if (capi_executable == nullptr ||
      capi_executable->c_loaded_executable() == nullptr) {
    return ExecutableGraphSupport{
        .is_supported = false,
        .unsupported_reason = "executable is not a PjRtCApiLoadedExecutable",
    };
  }

  PJRT_ExecutionGraph_IsExecutableSupported_Args args;
  args.struct_size = PJRT_ExecutionGraph_IsExecutableSupported_Args_STRUCT_SIZE;
  args.extension_start = nullptr;
  args.client = ctx->capi_client->pjrt_c_client();
  args.executable = capi_executable->c_loaded_executable();
  args.is_supported = false;
  args.unsupported_reason = nullptr;
  args.unsupported_reason_size = 0;

  if (PJRT_Error* const err = ctx->extension->is_executable_supported(&args);
      err != nullptr) {
    const absl::Status status = PjRtErrorToStatusWithContext(
        err, ctx->c_api, "failed to query executable graph support");
    return ExecutableGraphSupport{
        .is_supported = false,
        .unsupported_reason = std::string(status.message()),
    };
  }
  std::string reason;
  if (!args.is_supported && args.unsupported_reason != nullptr &&
      args.unsupported_reason_size > 0) {
    reason.assign(args.unsupported_reason, args.unsupported_reason_size);
  }
  return ExecutableGraphSupport{
      .is_supported = args.is_supported,
      .unsupported_reason = std::move(reason),
  };
#else
  return ExecutableGraphSupport{
      .is_supported = false,
      .unsupported_reason =
          "PjRt execution graph extension is not enabled in this build",
  };
#endif
}

absl::StatusOr<absl_nonnull std::unique_ptr<xla::PjRtBuffer>>
CreateUninitializedPjRtBuffer(const xla::Shape& on_device_shape) {
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Internal C++ PJRT wrapper.
      on_device_shape.IsArray(), error::kInvalidArgument)
      << "uninitialized device buffer requires an array shape";
  TT_ASSIGN_OR_RETURN(xla::PjRtDevice* const device,
                      PjrtBackend::GetInstance().GetDevice());
  TT_ASSIGN_OR_RETURN(xla::PjRtMemorySpace* const memory_space,
                      GetDefaultMemorySpace(device));
  TT_ASSIGN_OR_RETURN(
      std::unique_ptr<xla::PjRtBuffer> buffer,
      WrapXlaError(device->client()->CreateUninitializedBuffer(on_device_shape,
                                                               memory_space),
                   "failed to allocate uninitialized device buffer"));
  ABSL_CHECK(buffer != nullptr)  // CRASH_OK
      << "PjRtClient::CreateUninitializedBuffer returned null. This is a "
         "TorchTPU bug.";
  absl_nonnull std::unique_ptr<xla::PjRtBuffer> nonnull_buffer =
      std::move(buffer);
  return nonnull_buffer;
}

absl::StatusOr<absl_nonnull std::unique_ptr<xla::PjRtBuffer>>
CreateUninitializedPjRtBufferWithDefaultLayout(
    const xla::PrimitiveType element_type,
    const absl::Span<const int64_t> dimensions) {
  TT_ASSIGN_OR_RETURN(
      xla::Shape shape,
      WrapXlaError(xla::ShapeUtil::MakeValidatedShape(element_type, dimensions),
                   "invalid uninitialized device buffer shape"));
  shape.clear_layout();
  return CreateUninitializedPjRtBuffer(shape);
}

PjRtExecutionGraph::PjRtExecutionGraph(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

PjRtExecutionGraph::PjRtExecutionGraph(PjRtExecutionGraph&&) noexcept = default;
PjRtExecutionGraph& PjRtExecutionGraph::operator=(
    PjRtExecutionGraph&&) noexcept = default;
PjRtExecutionGraph::~PjRtExecutionGraph() = default;

absl::StatusOr<xla::Future<void>> PjRtExecutionGraph::UpdateNodeBuffers(
    [[maybe_unused]] const absl::Span<const PjRtGraphBufferPatch>
        buffer_patches,
    [[maybe_unused]] const absl::Span<const PjRtGraphHostPointerPatch>
        host_pointer_patches) {
#if TT_IS_INTERNAL_TORCH_TPU
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Internal C++ PJRT wrapper.
      impl_ != nullptr && impl_->graph != nullptr, error::kFailedPrecondition)
      << "cannot update buffers on an empty PjRtExecutionGraph";

  absl::InlinedVector<PJRT_ExecutionGraph_BufferPatch, 8> c_buffer_patches;
  c_buffer_patches.reserve(buffer_patches.size());
  for (const PjRtGraphBufferPatch& patch : buffer_patches) {
    TT_ASSIGN_OR_RETURN(
        PJRT_Buffer* const c_buffer,
        ExtractCApiBuffer(patch.new_buffer, impl_->client.get()));
    PJRT_ExecutionGraph_BufferPatch c_patch;
    c_patch.struct_size = PJRT_ExecutionGraph_BufferPatch_STRUCT_SIZE;
    c_patch.extension_start = nullptr;
    c_patch.node_id = patch.node_id;
    c_patch.is_output = (patch.slot_kind == GraphBufferSlotKind::kOutput);
    c_patch.slot_index = patch.slot_index;
    c_patch.new_buffer = c_buffer;
    c_buffer_patches.push_back(c_patch);
  }

  absl::InlinedVector<PJRT_ExecutionGraph_HostPointerPatch, 4> c_host_patches;
  c_host_patches.reserve(host_pointer_patches.size());
  for (const PjRtGraphHostPointerPatch& host_patch : host_pointer_patches) {
    TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Internal C++ PJRT wrapper.
        host_patch.new_host_ptr != nullptr, error::kInvalidArgument)
        << "host pointer must not be null for host-to-device copy patch";
    PJRT_ExecutionGraph_HostPointerPatch c_host_patch;
    c_host_patch.struct_size = PJRT_ExecutionGraph_HostPointerPatch_STRUCT_SIZE;
    c_host_patch.extension_start = nullptr;
    c_host_patch.node_id = host_patch.node_id;
    c_host_patch.new_host_ptr = host_patch.new_host_ptr;
    c_host_patches.push_back(c_host_patch);
  }

  PJRT_ExecutionGraph_UpdateNodeBuffers_Args args;
  args.struct_size = PJRT_ExecutionGraph_UpdateNodeBuffers_Args_STRUCT_SIZE;
  args.extension_start = nullptr;
  args.graph = impl_->graph;
  args.patches = c_buffer_patches.empty() ? nullptr : c_buffer_patches.data();
  args.num_patches = c_buffer_patches.size();
  args.host_patches = c_host_patches.empty() ? nullptr : c_host_patches.data();
  args.num_host_patches = c_host_patches.size();
  args.update_done_event = nullptr;

  TT_RETURN_IF_ERROR(PjRtErrorToStatusWithContext(
      impl_->extension->update_node_buffers(&args), impl_->c_api,
      "failed to update PjRt execution graph node buffers"));
  return ConvertOptionalCEventToFuture(args.update_done_event, impl_->c_api);
#else
  return TT_ERROR(  // ERROR_COV_INFEASIBLE=Internal C++ PJRT wrapper.
             error::kUnavailable)
         << "PjRt execution graph extension is not enabled in this build";
#endif
}

absl::StatusOr<PjRtGraphExecuteResult> PjRtExecutionGraph::Execute(
    [[maybe_unused]] const PjRtGraphExecuteOptions& options) {
#if TT_IS_INTERNAL_TORCH_TPU
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Internal C++ PJRT wrapper.
      impl_ != nullptr && impl_->graph != nullptr, error::kFailedPrecondition)
      << "cannot execute an empty PjRtExecutionGraph";

  absl::InlinedVector<PJRT_Event*, 4> raw_exported_events(
      options.exported_sync_event_ids.size(), nullptr);

  PJRT_ExecutionGraph_Execute_Args args;
  args.struct_size = PJRT_ExecutionGraph_Execute_Args_STRUCT_SIZE;
  args.extension_start = nullptr;
  args.graph = impl_->graph;
  args.context = nullptr;
  args.wait_events = nullptr;
  args.num_wait_events = 0;
  args.launch_id = options.launch_id;
  args.rng_seed = options.rng_seed;
  args.exported_sync_event_ids = options.exported_sync_event_ids.empty()
                                     ? nullptr
                                     : options.exported_sync_event_ids.data();
  args.num_exported_sync_events = options.exported_sync_event_ids.size();
  args.exported_events =
      raw_exported_events.empty() ? nullptr : raw_exported_events.data();
  args.done_event = nullptr;

  TT_RETURN_IF_ERROR(PjRtErrorToStatusWithContext(
      impl_->extension->execute(&args), impl_->c_api,
      "failed to execute PjRt execution graph"));

  PjRtGraphExecuteResult result;
  result.done_future =
      ConvertOptionalCEventToFuture(args.done_event, impl_->c_api);
  result.exported_event_futures.reserve(raw_exported_events.size());
  for (PJRT_Event* const exported_event : raw_exported_events) {
    result.exported_event_futures.push_back(
        ConvertOptionalCEventToFuture(exported_event, impl_->c_api));
  }
  return result;
#else
  return TT_ERROR(  // ERROR_COV_INFEASIBLE=Internal C++ PJRT wrapper.
             error::kUnavailable)
         << "PjRt execution graph extension is not enabled in this build";
#endif
}

PjRtExecutionGraphBuilder::PjRtExecutionGraphBuilder(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

PjRtExecutionGraphBuilder::PjRtExecutionGraphBuilder(
    PjRtExecutionGraphBuilder&&) noexcept = default;
PjRtExecutionGraphBuilder& PjRtExecutionGraphBuilder::operator=(
    PjRtExecutionGraphBuilder&&) noexcept = default;
PjRtExecutionGraphBuilder::~PjRtExecutionGraphBuilder() = default;

absl::StatusOr<PjRtExecutionGraphBuilder> PjRtExecutionGraphBuilder::Create() {
#if TT_IS_INTERNAL_TORCH_TPU
  TT_ASSIGN_OR_RETURN(ExecutionGraphExtensionContext ctx,
                      GetExtensionContext());
  TT_ASSIGN_OR_RETURN(xla::PjRtDevice* const device,
                      PjrtBackend::GetInstance().GetDevice());
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Internal C++ PJRT wrapper.
      device->client() == ctx.shared_client.get(), error::kUnavailable)
      << "PjRt client changed while creating PjRtExecutionGraphBuilder";
  const auto* const capi_device =
      dynamic_cast<const xla::PjRtCApiDevice*>(device);
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=PjRt C API backend invariant
      capi_device != nullptr && capi_device->c_device() != nullptr,
      error::kInvalidArgument)
      << "device must be a PjRtCApiDevice backed by a non-null PJRT_Device";

  PJRT_ExecutionGraph_Builder_Create_Args args;
  args.struct_size = PJRT_ExecutionGraph_Builder_Create_Args_STRUCT_SIZE;
  args.extension_start = nullptr;
  args.client = ctx.capi_client->pjrt_c_client();
  args.device = capi_device->c_device();
  args.builder = nullptr;

  TT_RETURN_IF_ERROR(PjRtErrorToStatusWithContext(
      ctx.extension->builder_create(&args), ctx.c_api,
      "failed to create PjRt execution graph builder"));
  ABSL_CHECK(args.builder != nullptr)  // CRASH_OK
      << "PJRT_ExecutionGraph_Builder_Create returned null builder. This is a "
         "TorchTPU bug.";

  return PjRtExecutionGraphBuilder(std::make_unique<Impl>(
      std::move(ctx.shared_client), ctx.c_api, ctx.extension, args.builder));
#else
  return TT_ERROR(  // ERROR_COV_INFEASIBLE=Internal C++ PJRT wrapper.
             error::kUnavailable)
         << "PjRt execution graph extension is not enabled in this build";
#endif
}

absl::StatusOr<uint32_t> PjRtExecutionGraphBuilder::CreateQueue(
    [[maybe_unused]] const CorePinningMode core_pinning_mode) {
#if TT_IS_INTERNAL_TORCH_TPU
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Internal C++ PJRT wrapper.
      impl_ != nullptr && impl_->builder != nullptr, error::kFailedPrecondition)
      << "cannot create a queue on a consumed PjRtExecutionGraphBuilder";

  PJRT_ExecutionGraph_Builder_CreateQueue_Args args;
  args.struct_size = PJRT_ExecutionGraph_Builder_CreateQueue_Args_STRUCT_SIZE;
  args.extension_start = nullptr;
  args.builder = impl_->builder;
  args.core_target = ToPjRtGraphCoreTarget(core_pinning_mode);
  args.queue_id = 0;

  TT_RETURN_IF_ERROR(PjRtErrorToStatusWithContext(
      impl_->extension->builder_create_queue(&args), impl_->c_api,
      "failed to create PjRt execution graph queue"));
  return args.queue_id;
#else
  return TT_ERROR(  // ERROR_COV_INFEASIBLE=Internal C++ PJRT wrapper.
             error::kUnavailable)
         << "PjRt execution graph extension is not enabled in this build";
#endif
}

absl::StatusOr<uint32_t> PjRtExecutionGraphBuilder::CreateSyncEvent(
    [[maybe_unused]] const GraphSyncEventScope scope) {
#if TT_IS_INTERNAL_TORCH_TPU
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Internal C++ PJRT wrapper.
      impl_ != nullptr && impl_->builder != nullptr, error::kFailedPrecondition)
      << "cannot create a sync event on a consumed PjRtExecutionGraphBuilder";

  PJRT_ExecutionGraph_Builder_CreateSyncEvent_Args args;
  args.struct_size =
      PJRT_ExecutionGraph_Builder_CreateSyncEvent_Args_STRUCT_SIZE;
  args.extension_start = nullptr;
  args.builder = impl_->builder;
  args.is_external = (scope == GraphSyncEventScope::kExternal);
  args.sync_event_id = 0;

  TT_RETURN_IF_ERROR(PjRtErrorToStatusWithContext(
      impl_->extension->builder_create_sync_event(&args), impl_->c_api,
      "failed to create PjRt execution graph sync event"));
  return args.sync_event_id;
#else
  return TT_ERROR(  // ERROR_COV_INFEASIBLE=Internal C++ PJRT wrapper.
             error::kUnavailable)
         << "PjRt execution graph extension is not enabled in this build";
#endif
}

absl::Status PjRtExecutionGraphBuilder::RecordSyncEvent(
    [[maybe_unused]] const uint32_t queue_id,
    [[maybe_unused]] const uint32_t sync_event_id) {
#if TT_IS_INTERNAL_TORCH_TPU
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Internal C++ PJRT wrapper.
      impl_ != nullptr && impl_->builder != nullptr, error::kFailedPrecondition)
      << "cannot record a sync event on a consumed PjRtExecutionGraphBuilder";

  PJRT_ExecutionGraph_Builder_RecordSyncEvent_Args args;
  args.struct_size =
      PJRT_ExecutionGraph_Builder_RecordSyncEvent_Args_STRUCT_SIZE;
  args.extension_start = nullptr;
  args.builder = impl_->builder;
  args.queue_id = queue_id;
  args.sync_event_id = sync_event_id;

  return PjRtErrorToStatusWithContext(
      impl_->extension->builder_record_sync_event(&args), impl_->c_api,
      "failed to record PjRt execution graph sync event");
#else
  return TT_ERROR(  // ERROR_COV_INFEASIBLE=Internal C++ PJRT wrapper.
             error::kUnavailable)
         << "PjRt execution graph extension is not enabled in this build";
#endif
}

absl::Status PjRtExecutionGraphBuilder::WaitSyncEvent(
    [[maybe_unused]] const uint32_t queue_id,
    [[maybe_unused]] const uint32_t sync_event_id) {
#if TT_IS_INTERNAL_TORCH_TPU
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Internal C++ PJRT wrapper.
      impl_ != nullptr && impl_->builder != nullptr, error::kFailedPrecondition)
      << "cannot wait on a sync event on a consumed PjRtExecutionGraphBuilder";

  PJRT_ExecutionGraph_Builder_WaitSyncEvent_Args args;
  args.struct_size = PJRT_ExecutionGraph_Builder_WaitSyncEvent_Args_STRUCT_SIZE;
  args.extension_start = nullptr;
  args.builder = impl_->builder;
  args.queue_id = queue_id;
  args.sync_event_id = sync_event_id;

  return PjRtErrorToStatusWithContext(
      impl_->extension->builder_wait_sync_event(&args), impl_->c_api,
      "failed to enqueue wait on PjRt execution graph sync event");
#else
  return TT_ERROR(  // ERROR_COV_INFEASIBLE=Internal C++ PJRT wrapper.
             error::kUnavailable)
         << "PjRt execution graph extension is not enabled in this build";
#endif
}

absl::StatusOr<uint32_t> PjRtExecutionGraphBuilder::AddExecutableNode(
    [[maybe_unused]] const ExecutableNodeSpec& spec) {
#if TT_IS_INTERNAL_TORCH_TPU
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Internal C++ PJRT wrapper.
      impl_ != nullptr && impl_->builder != nullptr, error::kFailedPrecondition)
      << "cannot add a node to a consumed PjRtExecutionGraphBuilder";
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Internal C++ PJRT wrapper.
      spec.executable != nullptr, error::kInvalidArgument)
      << "executable must not be null for AddExecutableNode";
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=PjRt C API backend invariant
      spec.executable->client() == impl_->client.get(), error::kInvalidArgument)
      << "executable does not belong to the execution graph's PJRT client";
  const auto* const capi_executable =
      dynamic_cast<const xla::PjRtCApiLoadedExecutable*>(spec.executable);
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=PjRt C API backend invariant
      capi_executable != nullptr &&
          capi_executable->c_loaded_executable() != nullptr,
      error::kInvalidArgument)
      << "executable must be a PjRtCApiLoadedExecutable backed by a non-null "
         "PJRT_LoadedExecutable";

  absl::InlinedVector<PJRT_Buffer*, 16> c_inputs;
  c_inputs.reserve(spec.inputs.size());
  for (xla::PjRtBuffer* const input : spec.inputs) {
    TT_ASSIGN_OR_RETURN(PJRT_Buffer* const c_input,
                        ExtractCApiBuffer(input, impl_->client.get()));
    c_inputs.push_back(c_input);
  }

  absl::InlinedVector<PJRT_Buffer*, 16> c_outputs;
  c_outputs.reserve(spec.outputs.size());
  for (xla::PjRtBuffer* const output : spec.outputs) {
    TT_ASSIGN_OR_RETURN(PJRT_Buffer* const c_output,
                        ExtractCApiBuffer(output, impl_->client.get()));
    c_outputs.push_back(c_output);
  }

  TT_ASSIGN_OR_RETURN(
      const OwnershipFlagVector is_internal_input,
      ConvertOwnershipFlags(spec.input_ownerships, c_inputs.size()));
  TT_ASSIGN_OR_RETURN(
      const OwnershipFlagVector is_internal_output,
      ConvertOwnershipFlags(spec.output_ownerships, c_outputs.size()));

  PJRT_ExecutionGraph_Builder_AddExecutableNode_Args args;
  args.struct_size =
      PJRT_ExecutionGraph_Builder_AddExecutableNode_Args_STRUCT_SIZE;
  args.extension_start = nullptr;
  args.builder = impl_->builder;
  args.queue_id = spec.queue_id;
  args.executable = capi_executable->c_loaded_executable();
  args.inputs = c_inputs.empty() ? nullptr : c_inputs.data();
  args.num_inputs = c_inputs.size();
  args.outputs = c_outputs.empty() ? nullptr : c_outputs.data();
  args.num_outputs = c_outputs.size();
  args.is_internal_input =
      is_internal_input.empty() ? nullptr : is_internal_input.data();
  args.is_internal_output =
      is_internal_output.empty() ? nullptr : is_internal_output.data();
  args.wait_sync_events =
      spec.wait_sync_events.empty() ? nullptr : spec.wait_sync_events.data();
  args.num_wait_sync_events = spec.wait_sync_events.size();
  args.signal_sync_events = spec.signal_sync_events.empty()
                                ? nullptr
                                : spec.signal_sync_events.data();
  args.num_signal_sync_events = spec.signal_sync_events.size();
  args.launch_id = spec.launch_id;
  args.node_id = 0;

  TT_RETURN_IF_ERROR(PjRtErrorToStatusWithContext(
      impl_->extension->builder_add_executable_node(&args), impl_->c_api,
      "failed to add executable node to PjRt execution graph"));
  return args.node_id;
#else
  return TT_ERROR(  // ERROR_COV_INFEASIBLE=Internal C++ PJRT wrapper.
             error::kUnavailable)
         << "PjRt execution graph extension is not enabled in this build";
#endif
}

absl::StatusOr<uint32_t> PjRtExecutionGraphBuilder::AddHostToDeviceCopyNode(
    [[maybe_unused]] const HostToDeviceCopyNodeSpec& spec) {
#if TT_IS_INTERNAL_TORCH_TPU
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Internal C++ PJRT wrapper.
      impl_ != nullptr && impl_->builder != nullptr, error::kFailedPrecondition)
      << "cannot add a node to a consumed PjRtExecutionGraphBuilder";
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Internal C++ PJRT wrapper.
      spec.src_host_ptr != nullptr, error::kInvalidArgument)
      << "host pointer must not be null for AddHostToDeviceCopyNode";
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Internal C++ PJRT wrapper.
      spec.element_type == xla::PRIMITIVE_TYPE_INVALID ||
          xla::primitive_util::IsArrayType(spec.element_type),
      error::kInvalidArgument)
      << "unsupported host buffer element type in AddHostToDeviceCopyNode";
  TT_ASSIGN_OR_RETURN(PJRT_Buffer* const c_dst,
                      ExtractCApiBuffer(spec.dst_buffer, impl_->client.get()));

  PJRT_ExecutionGraph_Builder_AddHostToDeviceCopyNode_Args args;
  args.struct_size =
      PJRT_ExecutionGraph_Builder_AddHostToDeviceCopyNode_Args_STRUCT_SIZE;
  args.extension_start = nullptr;
  args.builder = impl_->builder;
  args.queue_id = spec.queue_id;
  args.src_host_ptr = spec.src_host_ptr;
  args.type = spec.element_type == xla::PRIMITIVE_TYPE_INVALID
                  ? PJRT_Buffer_Type_INVALID
                  : pjrt::ConvertToPjRtBufferType(spec.element_type);
  args.dims = spec.dimensions.empty() ? nullptr : spec.dimensions.data();
  args.num_dims = spec.dimensions.size();
  args.byte_strides =
      spec.byte_strides.empty() ? nullptr : spec.byte_strides.data();
  args.num_byte_strides = spec.byte_strides.size();
  args.dst_buffer = c_dst;
  args.is_internal_output =
      (spec.dst_ownership == GraphBufferOwnership::kInternalScratch);
  args.wait_sync_events =
      spec.wait_sync_events.empty() ? nullptr : spec.wait_sync_events.data();
  args.num_wait_sync_events = spec.wait_sync_events.size();
  args.signal_sync_events = spec.signal_sync_events.empty()
                                ? nullptr
                                : spec.signal_sync_events.data();
  args.num_signal_sync_events = spec.signal_sync_events.size();
  args.node_id = 0;

  TT_RETURN_IF_ERROR(PjRtErrorToStatusWithContext(
      impl_->extension->builder_add_host_to_device_copy_node(&args),
      impl_->c_api,
      "failed to add host-to-device copy node to PjRt execution graph"));
  return args.node_id;
#else
  return TT_ERROR(  // ERROR_COV_INFEASIBLE=Internal C++ PJRT wrapper.
             error::kUnavailable)
         << "PjRt execution graph extension is not enabled in this build";
#endif
}

absl::StatusOr<uint32_t> PjRtExecutionGraphBuilder::AddDeviceToDeviceCopyNode(
    [[maybe_unused]] const DeviceToDeviceCopyNodeSpec& spec) {
#if TT_IS_INTERNAL_TORCH_TPU
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Internal C++ PJRT wrapper.
      impl_ != nullptr && impl_->builder != nullptr, error::kFailedPrecondition)
      << "cannot add a node to a consumed PjRtExecutionGraphBuilder";
  TT_ASSIGN_OR_RETURN(PJRT_Buffer* const c_src,
                      ExtractCApiBuffer(spec.src_buffer, impl_->client.get()));
  TT_ASSIGN_OR_RETURN(PJRT_Buffer* const c_dst,
                      ExtractCApiBuffer(spec.dst_buffer, impl_->client.get()));

  PJRT_ExecutionGraph_Builder_AddDeviceToDeviceCopyNode_Args args;
  args.struct_size =
      PJRT_ExecutionGraph_Builder_AddDeviceToDeviceCopyNode_Args_STRUCT_SIZE;
  args.extension_start = nullptr;
  args.builder = impl_->builder;
  args.queue_id = spec.queue_id;
  args.src_buffer = c_src;
  args.is_internal_input =
      (spec.src_ownership == GraphBufferOwnership::kInternalScratch);
  args.dst_buffer = c_dst;
  args.is_internal_output =
      (spec.dst_ownership == GraphBufferOwnership::kInternalScratch);
  args.wait_sync_events =
      spec.wait_sync_events.empty() ? nullptr : spec.wait_sync_events.data();
  args.num_wait_sync_events = spec.wait_sync_events.size();
  args.signal_sync_events = spec.signal_sync_events.empty()
                                ? nullptr
                                : spec.signal_sync_events.data();
  args.num_signal_sync_events = spec.signal_sync_events.size();
  args.node_id = 0;

  TT_RETURN_IF_ERROR(PjRtErrorToStatusWithContext(
      impl_->extension->builder_add_device_to_device_copy_node(&args),
      impl_->c_api,
      "failed to add device-to-device copy node to PjRt execution graph"));
  return args.node_id;
#else
  return TT_ERROR(  // ERROR_COV_INFEASIBLE=Internal C++ PJRT wrapper.
             error::kUnavailable)
         << "PjRt execution graph extension is not enabled in this build";
#endif
}

absl::StatusOr<BuiltExecutionGraph> PjRtExecutionGraphBuilder::Build() && {
#if TT_IS_INTERNAL_TORCH_TPU
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Internal C++ PJRT wrapper.
      impl_ != nullptr && impl_->builder != nullptr, error::kFailedPrecondition)
      << "cannot build a consumed PjRtExecutionGraphBuilder";

  PJRT_ExecutionGraph_Builder_Build_Args args;
  args.struct_size = PJRT_ExecutionGraph_Builder_Build_Args_STRUCT_SIZE;
  args.extension_start = nullptr;
  args.builder = impl_->builder;
  args.graph = nullptr;
  args.ready_event = nullptr;

  if (PJRT_Error* const err = impl_->extension->builder_build(&args);
      err != nullptr) {
    absl::Status status = PjRtErrorToStatusWithContext(
        err, impl_->c_api, "failed to build PjRt execution graph");
    // Per `pjrt_c_api_execution_graph_extension.h`, a failed `builder_build`
    // poisons the C builder so it cannot be reused and must be freed via
    // `builder_destroy`; reset `impl_` so subsequent calls see a consumed
    // builder.
    impl_.reset();
    return status;
  }
  // `builder_build` consumed and freed `impl_->builder` on success.
  impl_->builder = nullptr;
  ABSL_CHECK(args.graph != nullptr)  // CRASH_OK
      << "PJRT_ExecutionGraph_Builder_Build returned null graph. This is a "
         "TorchTPU bug.";

  xla::Future<void> ready_future =
      ConvertOptionalCEventToFuture(args.ready_event, impl_->c_api);
  auto graph_impl = std::make_unique<PjRtExecutionGraph::Impl>(
      std::move(impl_->client), impl_->c_api, impl_->extension, args.graph);
  impl_.reset();
  return BuiltExecutionGraph{
      .graph = std::unique_ptr<PjRtExecutionGraph>(
          new PjRtExecutionGraph(std::move(graph_impl))),
      .ready_future = std::move(ready_future),
  };
#else
  return TT_ERROR(  // ERROR_COV_INFEASIBLE=Internal C++ PJRT wrapper.
             error::kUnavailable)
         << "PjRt execution graph extension is not enabled in this build";
#endif
}

}  // namespace torch_tpu
