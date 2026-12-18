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

#include "csrc/pjrt/pjrt_execute.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/base/call_once.h"
#include "absl/base/no_destructor.h"
#include "absl/base/nullability.h"
#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/absl_check.h"
#include "absl/log/absl_log.h"
#include "absl/log/absl_vlog_is_on.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "csrc/common/compilation.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/dtype.h"
#include "csrc/common/env_vars.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/shape.h"
#include "csrc/pjrt/pjrt_state.h"
#include "csrc/pjrt/pjrt_utils.h"
#include "llvm/ADT/ArrayRef.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "tsl/profiler/lib/traceme.h"
#include "xla/future.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/layout.h"
#include "xla/pjrt/maybe_owning_mlir_module.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/pjrt/pjrt_layout.h"
#include "xla/service/collective_ops_utils.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"

namespace torch_tpu {
namespace {

xla::Shape MakeXlaShape(const Shape& shape, const xla::Layout& layout) {
  const xla::PrimitiveType xla_type =
      ConvertTo<xla::PrimitiveType>(shape.dtype());
  xla::Shape xla_shape =
      xla::ShapeUtil::MakeShape(xla_type, shape.dimensions());
  *xla_shape.mutable_layout() = layout;
  return xla_shape;
}

// Creates a 1D S32[rank] PjRtBuffer containing the concrete runtime dimension
// sizes of `dimensions` as int32_t values, suitable for passing as a disjoint
// runtime shape metadata parameter (operand_to_metadata) to unbounded-dynamic
// executables.
absl::StatusOr<std::unique_ptr<xla::PjRtBuffer>>
CreateRuntimeShapeMetadataBuffer(
    absl::Span<const int64_t> dimensions, const xla::Layout& layout,
    xla::PjRtClient* absl_nonnull client,
    xla::PjRtMemorySpace* absl_nonnull memory_space) {
  absl::InlinedVector<int32_t, 8> s32_dims;
  s32_dims.reserve(dimensions.size());
  for (const int64_t d : dimensions) {
    if (static_cast<int32_t>(d) != d) {
      return TT_ERROR(  // ERROR_COV_INFEASIBLE=Requires an unbounded-dynamic
                        // kernel with an on-device dimension > INT32_MAX,
                        // exceeding TPU HBM or precompiled kernel limits.
                 error::kInvalidArgument)
             << "Dimension " << d << " exceeds the maximum value for int32_t";
    }
    s32_dims.push_back(d);
  }

  const int64_t rank = s32_dims.size();
  return WrapXlaError(
      client->BufferFromHostBuffer(
          s32_dims.data(), xla::S32, /*dims=*/{rank},
          /*byte_strides=*/std::nullopt,
          xla::PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*on_done_with_host_buffer=*/nullptr, memory_space, &layout),
      /* context= */ "failed to create runtime shape metadata S32 buffer");
}

// Holds the full physical argument pointer list and any newly allocated
// ephemeral device buffers (pre-allocated donated dynamic output buffers and
// disjoint S32[rank] runtime shape metadata buffers) whose lifetimes must span
// device execution.
struct DynamicExecutionArguments {
  std::vector<xla::PjRtBuffer* absl_nullable> full_args;
  std::vector<std::shared_ptr<xla::PjRtBuffer>> ephemeral_buffers;
};

// Routes logical argument buffers, pre-allocated donated dynamic output
// buffers, and disjoint S32[rank] runtime shape metadata buffers into their
// physical PjRt parameter positions according to `meta`. A donated output
// buffer is allocated in the shape its `physical_shape_fn` hook returns, if
// set, and each metadata buffer reports the on-device shape of the payload
// routed to the parameter it describes.
absl::StatusOr<DynamicExecutionArguments> PrepareDynamicExecutionArguments(
    const UnboundedDynamicExecutionMetadata& meta,
    absl::Span<xla::PjRtBuffer* const> argument_buffers,
    absl::Span<const Shape> logical_output_shapes) {
  PjrtBackend& backend = PjrtBackend::GetInstance();
  TT_ASSIGN_OR_RETURN(xla::PjRtClient* const client, backend.GetClient());
  TT_ASSIGN_OR_RETURN(xla::PjRtDevice* const device, backend.GetDevice());
  TT_ASSIGN_OR_RETURN(xla::PjRtMemorySpace * memory_space,
                      GetDefaultMemorySpace(device));

  DynamicExecutionArguments result;
  result.full_args.assign(meta.pjrt_param_shapes.size(), nullptr);

  // Meta will be checked that it is self-consistent on kernel load. We
  // therefore do not need to check it here, but we should add a DCHECK when the
  // check is implemented.
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=enforced by high level contract.
      meta.logical_input_to_pjrt_param.size() == argument_buffers.size(),
      error::kInternal)
      << "Mismatch between number of logical inputs in "
         "UnboundedDynamicExecutionMetadata and number of argument "
         "buffers provided.";

  // 1. Route logical input payload buffers.
  for (size_t i = 0; i < argument_buffers.size(); ++i) {
    const int64_t param_idx = meta.logical_input_to_pjrt_param[i];
    result.full_args[param_idx] = argument_buffers[i];
  }

  // 2. Pre-allocate and route donated dynamic output buffers.
  for (const auto& donated_spec : meta.donated_output_params) {
    const Shape& out_shape =
        logical_output_shapes[donated_spec.logical_output_idx];
    const xla::Layout& layout =
        meta.pjrt_param_shapes[donated_spec.pjrt_param_idx].layout();

    xla::Shape xla_out_shape;
    if (donated_spec.physical_shape_fn) {
      TT_ASSIGN_OR_RETURN(xla_out_shape,
                          (*donated_spec.physical_shape_fn)(out_shape, layout));
    } else {
      xla_out_shape = MakeXlaShape(out_shape, layout);
    }
    TT_ASSIGN_OR_RETURN(
        std::unique_ptr<xla::PjRtBuffer> donated_buf,
        WrapXlaError(
            client->CreateUninitializedBuffer(xla_out_shape, memory_space),
            /* context= */ "failed to allocate donated dynamic output buffer"));
    result.full_args[donated_spec.pjrt_param_idx] = donated_buf.get();
    result.ephemeral_buffers.push_back(std::move(donated_buf));
  }

  // 3. Create and route disjoint S32[rank] runtime shape metadata buffers.
  // Steps 1 and 2 have routed every payload, so each buffer already carries the
  // physical shape the executable will see.
  for (int i = 0; i < meta.metadata_params.size(); ++i) {
    const auto& binding = meta.metadata_params[i];
    xla::PjRtBuffer* const payload = result.full_args[binding.buffer_pjrt_idx];
    TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=enforced by high level contract.
        payload != nullptr, error::kInternal)
        << "Metadata parameter at idx " << i << " describes PjRt parameter "
        << binding.buffer_pjrt_idx << ", which no payload was routed to.";
    const absl::Span<const int64_t> dims =
        payload->on_device_shape().dimensions();

    const xla::Layout& layout =
        meta.pjrt_param_shapes[binding.shape_pjrt_idx].layout();
    TT_ASSIGN_OR_RETURN(
        std::unique_ptr<xla::PjRtBuffer> meta_buf,
        CreateRuntimeShapeMetadataBuffer(dims, layout, client, memory_space));
    result.full_args[binding.shape_pjrt_idx] = meta_buf.get();
    result.ephemeral_buffers.push_back(std::move(meta_buf));
  }

  return result;
}

bool HloModuleContainsCollective(const xla::HloModule* hlo_module) {
  for (const xla::HloComputation* computation : hlo_module->computations()) {
    for (const xla::HloInstruction* instruction : computation->instructions()) {
      if (xla::IsCollective(instruction)) {
        return true;
      }
    }
  }
  return false;
}

// Bounded, thread-safe cache of 1-op portable XLA copy executables keyed by
// `(client, src_shape, dst_shape)`. Cleared via a PjrtBackend pre-shutdown hook
// before `PjrtBackend::Shutdown()` destroys the PjRt client.
class ArgumentRelayoutCache {
 public:
  static constexpr int64_t kMaxEntries = 1024;

  static ArgumentRelayoutCache& GetInstance() {
    static absl::NoDestructor<ArgumentRelayoutCache> instance;
    return *instance;
  }

  absl::StatusOr<std::shared_ptr<xla::PjRtLoadedExecutable>> GetOrCompile(
      xla::PjRtClient* absl_nonnull client, const xla::Shape& src_shape,
      const xla::Shape& dst_shape) ABSL_LOCKS_EXCLUDED(mu_) {
    const Key key{client, src_shape, dst_shape};
    {
      absl::ReaderMutexLock lock(mu_);
      if (const auto it = cache_.find(key); it != cache_.end()) {
        return it->second;
      }
    }

    tsl::profiler::TraceMe trace("CompileArgumentRelayoutExecutable");
    // Build a 1-op MLIR identity module with explicit `mhlo.layout_mode`
    // annotations on the argument and result. Using MLIR `mhlo.layout_mode`
    // (rather than `CompileOptions::argument_layouts` on XlaComputation)
    // ensures XLA:TPU preserves custom tile layouts such as `T(2,128)`.
    std::unique_ptr<mlir::MLIRContext> mlir_ctx = MakeMlirContext();
    mlir::OpBuilder op_builder(mlir_ctx.get());
    const mlir::Location loc = op_builder.getUnknownLoc();
    mlir::OwningOpRef<mlir::ModuleOp> module = mlir::ModuleOp::create(loc);

    TT_ASSIGN_OR_RETURN(const mlir::ElementType elem_type,
                        ConvertTo<mlir::ElementType>(src_shape.element_type()));
    const absl::Span<const int64_t> dims = src_shape.dimensions();
    const mlir::RankedTensorType tensor_type = mlir::makeTensorType(
        *mlir_ctx, llvm::ArrayRef<int64_t>(dims.data(), dims.size()),
        elem_type);
    const mlir::FunctionType func_type =
        op_builder.getFunctionType({tensor_type}, {tensor_type});

    op_builder.setInsertionPointToEnd(module->getBody());
    auto func = mlir::func::FuncOp::create(op_builder, loc, "main", func_type);
    func.setArgAttr(0, "mhlo.layout_mode",
                    op_builder.getStringAttr(src_shape.layout().ToString()));
    func.setResultAttr(0, "mhlo.layout_mode",
                       op_builder.getStringAttr(dst_shape.layout().ToString()));
    mlir::Block* const entry = func.addEntryBlock();
    op_builder.setInsertionPointToEnd(entry);
    mlir::func::ReturnOp::create(op_builder, loc, entry->getArgument(0));

    xla::CompileOptions compile_options;
    compile_options.compile_portable_executable = true;
    compile_options.allow_in_place_mlir_modification = true;

    TT_ASSIGN_OR_RETURN(
        std::unique_ptr<xla::PjRtLoadedExecutable> compiled,
        CompileAndLoadMlirModule(
            *client,
            xla::MaybeOwningMlirModule(std::move(mlir_ctx), std::move(module)),
            std::move(compile_options)));

    // Verify the compiled executable actually honors the requested source and
    // destination layouts (both minor_to_major and tiles) before caching or
    // executing it.
    TT_ASSIGN_OR_RETURN(
        const std::vector<std::shared_ptr<const xla::PjRtLayout>> param_layouts,
        WrapXlaError(
            compiled->GetParameterLayouts(),
            /* context= */ "failed to query relayout parameter layouts"));
    TT_ASSIGN_OR_RETURN(
        const std::vector<std::shared_ptr<const xla::PjRtLayout>>
            output_layouts,
        WrapXlaError(compiled->GetOutputLayouts(),
                     /* context= */ "failed to query relayout output layouts"));
    TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=XLA contracts guarantee a single
                   // parameter and output layout for a 1-arg 1-result module.
        param_layouts.size() == 1 && param_layouts[0] != nullptr &&
            output_layouts.size() == 1 && output_layouts[0] != nullptr,
        error::kInternal)
        << "relayout executable did not report single parameter and output "
           "layouts";
    const xla::Layout& compiled_src = param_layouts[0]->xla_layout();
    const xla::Layout& compiled_dst = output_layouts[0]->xla_layout();
    TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=guarded by mhlo.layout_mode above;
                   // defensive backstop against XLA overriding custom tiles.
        compiled_src.minor_to_major() == src_shape.layout().minor_to_major() &&
            compiled_src.tiles() == src_shape.layout().tiles() &&
            compiled_dst.minor_to_major() ==
                dst_shape.layout().minor_to_major() &&
            compiled_dst.tiles() == dst_shape.layout().tiles(),
        error::kInvalidArgument)
        << "relayout executable compiled for unexpected layouts (got "
        << compiled_src.ToString() << " -> " << compiled_dst.ToString()
        << ", expected " << src_shape.layout().ToString() << " -> "
        << dst_shape.layout().ToString() << ")";

    std::shared_ptr<xla::PjRtLoadedExecutable> shared_exec(std::move(compiled));

    // Register shutdown cleanup before holding a client-owned executable.
    absl::call_once(register_shutdown_hook_once_, []() {
      PjrtBackend::GetInstance().RegisterPreShutdownHook(
          &ClearArgumentRelayoutCache);
    });

    absl::MutexLock lock(mu_);
    if (const auto it = cache_.find(key); it != cache_.end()) {
      return it->second;
    }
    if (static_cast<int64_t>(cache_.size()) >= kMaxEntries) {
      cache_.clear();
    }
    auto [it, inserted] = cache_.emplace(key, std::move(shared_exec));
    return it->second;
  }

  int64_t Size() const ABSL_LOCKS_EXCLUDED(mu_) {
    absl::ReaderMutexLock lock(mu_);
    return static_cast<int64_t>(cache_.size());
  }

  void Clear() ABSL_LOCKS_EXCLUDED(mu_) {
    absl::MutexLock lock(mu_);
    cache_.clear();
  }

 private:
  struct Key {
    const xla::PjRtClient* client;
    xla::Shape src_shape;
    xla::Shape dst_shape;

    bool operator==(const Key& other) const {
      return client == other.client && src_shape == other.src_shape &&
             dst_shape == other.dst_shape;
    }

    template <typename H>
    friend H AbslHashValue(H h, const Key& key) {
      return H::combine(std::move(h), key.client, key.src_shape, key.dst_shape);
    }
  };

  absl::once_flag register_shutdown_hook_once_;
  mutable absl::Mutex mu_;
  absl::flat_hash_map<Key, std::shared_ptr<xla::PjRtLoadedExecutable>> cache_
      ABSL_GUARDED_BY(mu_);
};

std::atomic<int64_t> g_argument_relayout_fallback_count{0};

bool IsArgumentRelayoutFallbackDisabled() {
  return GetBooleanEnvOnce<
             kTorchTpuInternalDisableArgumentRelayoutFallbackEnvVar>()
      .value_or(false);
}

// Returns false for SparseCore 1D-tiled layouts on rank >= 2 arrays (e.g.
// `T(8)` embedding tables): XLA's TensorCore copy DMA cannot safely read
// 1D-tiled 2D+ HBM buffers, and SparseCore embedding tables must not be
// silently copied when mismatched.
bool HasTensorCoreCompatibleTiling(const xla::Shape& shape) {
  if (shape.dimensions().size() < 2 || shape.layout().tiles().empty()) {
    return true;
  }
  return shape.layout().tiles()[0].dimensions().size() >= 2;
}

absl::Status MakeArgumentLayoutMismatchError(const size_t arg_index,
                                             const xla::Shape& expected,
                                             const xla::Shape& actual) {
  return TT_ERROR(error::kInvalidArgument)
         << "expected argument " << arg_index << " to have on-device layout "
         << expected.layout().ToString()
         << ", which the program was compiled for, got "
         << actual.layout().ToString()
         << " (a tensor's layout can change after compilation, e.g. "
            "through copy_())";
}

absl::StatusOr<std::shared_ptr<xla::PjRtBuffer>> RelayoutArgumentBuffer(
    xla::PjRtBuffer* absl_nonnull buf, const xla::Shape& actual,
    const xla::Shape& expected) {
  tsl::profiler::TraceMe trace("RelayoutMismatchedArgument");
  xla::PjRtClient* const client = buf->client();
  xla::PjRtDevice* const device = buf->device();
  TT_ASSIGN_OR_RETURN(
      const std::shared_ptr<xla::PjRtLoadedExecutable> relayout_exec,
      ArgumentRelayoutCache::GetInstance().GetOrCompile(client, actual,
                                                        expected));

  xla::ExecuteOptions relayout_options;
  relayout_options.strict_shape_checking = true;
  // The caller retains ownership of `buf`; never donate it during the copy.
  relayout_options.non_donatable_input_indices.insert(0);
  std::optional<xla::Future<>> unused_future;
  const std::array<xla::PjRtBuffer*, 1> relayout_args = {buf};
  TT_ASSIGN_OR_RETURN(
      std::vector<std::unique_ptr<xla::PjRtBuffer>> relayout_outputs,
      WrapXlaError(relayout_exec->ExecutePortable(
                       relayout_args, device, relayout_options, unused_future,
                       /*fill_future=*/false),
                   /* context= */ "failed to relayout mismatched argument"));
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=XLA execution contracts guarantee a
                 // single non-null output for the 1-op copy executable.
      relayout_outputs.size() == 1 && relayout_outputs[0] != nullptr,
      error::kInternal)
      << "argument relayout executable returned " << relayout_outputs.size()
      << " outputs, expected 1";
  g_argument_relayout_fallback_count.fetch_add(1, std::memory_order_relaxed);
  return std::shared_ptr<xla::PjRtBuffer>(std::move(relayout_outputs[0]));
}

// Validates that each static argument's on-device layout matches the layout
// the executable was compiled for. For static parameters and arguments, PJRT
// only checks an argument's size, so it would silently misread a same-size
// argument with another layout. Each non-null `known_argument_shapes[i]`
// supplies `argument_buffers[i]->on_device_shape()` without querying PJRT.
//
// When `layout_validation == ArgumentLayoutValidation::kValidate` and the
// relayout fallback is not disabled, mismatched static on-device arguments
// (same element type, dimensions, and non-host memory space) are relaid out
// on-device into an ephemeral buffer via a cached 1-op copy executable.
// Deduplicated aliased arguments are marked non-donatable in `execute_options`.
absl::Status ValidateAndRelayoutArguments(
    const LoadedExecutableWithMetadata& executable,
    const ArgumentLayoutValidation layout_validation,
    std::vector<xla::PjRtBuffer* absl_nullable>& argument_buffers,
    const absl::Span<const xla::Shape* absl_nullable const>
        known_argument_shapes,
    std::vector<std::shared_ptr<xla::PjRtBuffer>>& ephemeral_buffers,
    xla::ExecuteOptions& execute_options) {
  struct RelayoutEntry {
    xla::PjRtBuffer* original_buf;
    const xla::Shape* expected_shape;
    xla::PjRtBuffer* relaid_out_buf;
    size_t first_arg_idx;
  };
  absl::InlinedVector<RelayoutEntry, 4> relaid_out_entries;

  const absl::Span<const xla::Shape> parameter_shapes =
      executable.parameter_device_shapes();
  for (size_t i = 0; i < argument_buffers.size() && i < parameter_shapes.size();
       ++i) {
    const xla::Shape& expected = parameter_shapes[i];
    // PJRT checks dynamic and non-array parameters itself.
    if (argument_buffers[i] == nullptr || !expected.IsArray() ||
        !expected.is_static() || !expected.has_layout()) {
      continue;
    }
    const xla::Shape* const known_actual =
        i < known_argument_shapes.size() ? known_argument_shapes[i] : nullptr;
    if (known_actual == &expected) {
      continue;
    }
    const xla::Shape& actual = known_actual != nullptr
                                   ? *known_actual
                                   : argument_buffers[i]->on_device_shape();
    // PJRT checks dynamic and non-array arguments itself.
    if (!actual.IsArray() || !actual.is_static() || !actual.has_layout()) {
      continue;
    }
    // An argument with other dimensions, e.g. a one-element array passed to a
    // scalar parameter, is reinterpreted on purpose. PJRT checks its size.
    if (actual.dimensions() != expected.dimensions()) {
      continue;
    }
    // The dimension order and tiles determine where each element is stored.
    if (actual.layout().minor_to_major() ==
            expected.layout().minor_to_major() &&
        actual.layout().tiles() == expected.layout().tiles()) {
      continue;
    }

    xla::PjRtBuffer* const original_buf = argument_buffers[i];
    const bool can_relayout =
        layout_validation == ArgumentLayoutValidation::kValidate &&
        !IsArgumentRelayoutFallbackDisabled() &&
        actual.element_type() == expected.element_type() &&
        actual.layout().memory_space() == expected.layout().memory_space() &&
        actual.layout().memory_space() != xla::Layout::kHostMemorySpace &&
        HasTensorCoreCompatibleTiling(actual) &&
        HasTensorCoreCompatibleTiling(expected) && !original_buf->IsOnCpu() &&
        original_buf->client() != nullptr && original_buf->device() != nullptr;
    if (!can_relayout) {
      return MakeArgumentLayoutMismatchError(i, expected, actual);
    }

    // Reuse an already relaid-out buffer if the same input buffer appears at
    // multiple argument slots with the same expected layout. Mark both slots
    // non-donatable so PJRT never donates a shared ephemeral buffer twice.
    xla::PjRtBuffer* reused_buf = nullptr;
    for (const RelayoutEntry& entry : relaid_out_entries) {
      if (entry.original_buf == original_buf &&
          *entry.expected_shape == expected) {
        reused_buf = entry.relaid_out_buf;
        execute_options.non_donatable_input_indices.insert(
            static_cast<int>(entry.first_arg_idx));
        execute_options.non_donatable_input_indices.insert(static_cast<int>(i));
        break;
      }
    }
    if (reused_buf != nullptr) {
      argument_buffers[i] = reused_buf;
      continue;
    }

    ABSL_LOG_FIRST_N(WARNING, 10)
        << "Relayout fallback: argument " << i << " has on-device layout "
        << actual.layout().ToString() << ", but the executable expects "
        << expected.layout().ToString() << " (shape " << actual.ToString()
        << "); inserting an on-device copy.";

    TT_ASSIGN_OR_RETURN(std::shared_ptr<xla::PjRtBuffer> relaid_out,
                        RelayoutArgumentBuffer(original_buf, actual, expected));
    xla::PjRtBuffer* const relaid_out_ptr = relaid_out.get();
    ephemeral_buffers.push_back(std::move(relaid_out));
    argument_buffers[i] = relaid_out_ptr;
    relaid_out_entries.push_back(RelayoutEntry{.original_buf = original_buf,
                                               .expected_shape = &expected,
                                               .relaid_out_buf = relaid_out_ptr,
                                               .first_arg_idx = i});
  }
  return absl::OkStatus();
}

// Like `executable.Execute` with one argument list. A portable executable, e.g.
// a precompiled unbounded dynamic kernel, has no device assignment and so no
// addressable devices: it runs on the device of this process.
absl::StatusOr<std::vector<std::vector<std::unique_ptr<xla::PjRtBuffer>>>>
ExecuteOnLocalDevices(
    const xla::PjRtLoadedExecutable& executable,
    const std::vector<xla::PjRtBuffer* absl_nullable>& argument_buffers,
    const xla::ExecuteOptions& options,
    std::optional<std::vector<xla::Future<>>>& returned_futures) {
  if (!executable.addressable_devices().empty()) {
    return WrapXlaError(
        executable.Execute(absl::MakeConstSpan(&argument_buffers, 1), options,
                           returned_futures),
        /* context= */ "failed to run executable");
  }
  TT_ASSIGN_OR_RETURN(xla::PjRtDevice* const device,
                      PjrtBackend::GetInstance().GetDevice());
  std::optional<xla::Future<>> returned_future;
  std::vector<std::vector<std::unique_ptr<xla::PjRtBuffer>>> results(1);
  TT_ASSIGN_OR_RETURN(
      results[0],
      WrapXlaError(executable.ExecutePortable(
                       argument_buffers, device, options, returned_future,
                       /*fill_future=*/returned_futures.has_value()),
                   /* context= */ "failed to run portable executable"));
  if (returned_future.has_value()) {
    returned_futures->push_back(*std::move(returned_future));
  }
  return results;
}

// `AnnotateBufferDonations` emits `jax.buffer_donor` (`kMayAlias`), so marking
// logical inputs non-donatable cleanly suppresses donation at runtime without
// affecting internal adapter buffers.
void SuppressDonation(const std::optional<UnboundedDynamicExecutionMetadata>&
                          unbounded_dynamic_meta,
                      const size_t num_logical_args,
                      xla::ExecuteOptions& execute_options) {
  if (unbounded_dynamic_meta.has_value()) {
    execute_options.non_donatable_input_indices.reserve(
        unbounded_dynamic_meta->logical_input_to_pjrt_param.size());
    for (const int64_t pjrt_idx :
         unbounded_dynamic_meta->logical_input_to_pjrt_param) {
      execute_options.non_donatable_input_indices.insert(
          static_cast<int>(pjrt_idx));
    }
    return;
  }
  execute_options.non_donatable_input_indices.reserve(num_logical_args);
  for (size_t i = 0; i < num_logical_args; ++i) {
    execute_options.non_donatable_input_indices.insert(static_cast<int>(i));
  }
}

}  // namespace

absl::StatusOr<PjRtBufferPointers> Execute(
    const SharedLoadedExecutableWithMetadata& executable,
    std::vector<xla::PjRtBuffer* absl_nullable> argument_buffers,
    absl::Span<const Shape> logical_output_shapes,
    const ArgumentLayoutValidation layout_validation,
    absl::Span<const xla::Shape* absl_nullable const> known_argument_shapes,
    const BufferDonationPolicy donation_policy,
    absl::flat_hash_set<int> non_donatable_parameters) {
  tsl::profiler::TraceMe trace("Execute");
  xla::ExecuteOptions execute_options{.strict_shape_checking = true};

  // Ephemeral buffers created for dynamic execution (pre-allocated donated
  // dynamic output buffers and disjoint S32[rank] runtime shape metadata
  // buffers) must outlive device execution.
  std::vector<std::shared_ptr<xla::PjRtBuffer>> ephemeral_buffers;

  const std::optional<UnboundedDynamicExecutionMetadata>&
      unbounded_dynamic_meta =
          executable->unbounded_dynamic_execution_metadata();
  if (donation_policy == BufferDonationPolicy::kSuppress) {
    SuppressDonation(unbounded_dynamic_meta, argument_buffers.size(),
                     execute_options);
  } else if (!non_donatable_parameters.empty()) {
    if (unbounded_dynamic_meta.has_value()) {
      execute_options.non_donatable_input_indices.reserve(
          non_donatable_parameters.size());
      for (const int logical_idx : non_donatable_parameters) {
        if (logical_idx >= 0 &&
            static_cast<size_t>(logical_idx) <
                unbounded_dynamic_meta->logical_input_to_pjrt_param.size()) {
          execute_options.non_donatable_input_indices.insert(
              static_cast<int>(unbounded_dynamic_meta
                                   ->logical_input_to_pjrt_param[logical_idx]));
        }
      }
    } else {
      execute_options.non_donatable_input_indices =
          std::move(non_donatable_parameters);
    }
  }
  if (unbounded_dynamic_meta) {
    TT_ASSIGN_OR_RETURN(
        DynamicExecutionArguments dynamic_args,
        PrepareDynamicExecutionArguments(
            *unbounded_dynamic_meta, argument_buffers, logical_output_shapes));
    argument_buffers = std::move(dynamic_args.full_args);
    ephemeral_buffers = std::move(dynamic_args.ephemeral_buffers);
    known_argument_shapes = {};
  }
  if (layout_validation != ArgumentLayoutValidation::kSkip) {
    TT_RETURN_IF_ERROR(ValidateAndRelayoutArguments(
        *executable, layout_validation, argument_buffers, known_argument_shapes,
        ephemeral_buffers, execute_options));
  }

  if (ABSL_VLOG_IS_ON(8)) {
    TT_ASSIGN_OR_RETURN(const auto hlo_modules,
                        executable->GetLoadedExecutable()->GetHloModules());
    ABSL_CHECK_EQ(hlo_modules.size(), 1);  // CRASH_OK
    const auto& hlo_module = hlo_modules[0];

    if (HloModuleContainsCollective(hlo_module.get())) {
      TT_ASSIGN_OR_RETURN(const std::string unique_identifier,
                          executable->unique_identifier());
      const std::optional<int> rank = GetIntegerEnvOnce<kRankEnvVar>();
      ABSL_VLOG(8) << "Executable with collectives on rank "
                   << (rank.has_value() ? absl::StrCat(*rank)
                                        : "<unknown_rank>")
                   << " has PjRT executable unique identifier: "
                   << unique_identifier << " and HLO module fingerprint: "
                   << hlo_module->GetFingerprint128();
    }
  }

  std::optional<std::vector<xla::Future<>>> returned_futures;
  if (!ephemeral_buffers.empty()) {
    returned_futures.emplace();
  }

  TT_ASSIGN_OR_RETURN(std::vector<std::vector<std::unique_ptr<xla::PjRtBuffer>>>
                          results_per_device,
                      ExecuteOnLocalDevices(*executable->GetLoadedExecutable(),
                                            argument_buffers, execute_options,
                                            returned_futures));

  if (!ephemeral_buffers.empty()) {
    TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=XLA execution contracts guarantee
                   // non-empty results on successful execution
        returned_futures.has_value() && !returned_futures->empty(),
        error::kInternal)
        << "returned_futures is empty";
    PjrtBackend::GetInstance().RetainUntilReady(
        std::move((*returned_futures)[0]), std::move(ephemeral_buffers));
  }

  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=XLA execution contracts guarantee
                 // non-empty results on successful execution.
      !results_per_device.empty(), error::kInternal)
      << "xla execution did not return any results";

  PjRtBufferPointers result_pointers = std::move(results_per_device[0]);

  if (unbounded_dynamic_meta && unbounded_dynamic_meta->output_transform) {
    TT_ASSIGN_OR_RETURN(result_pointers,
                        (*unbounded_dynamic_meta->output_transform)(
                            std::move(result_pointers), logical_output_shapes));
  }

  return result_pointers;
}

int64_t GetArgumentRelayoutFallbackCount() {
  return g_argument_relayout_fallback_count.load(std::memory_order_relaxed);
}

void ResetArgumentRelayoutFallbackCount() {
  g_argument_relayout_fallback_count.store(0, std::memory_order_relaxed);
}

int64_t GetArgumentRelayoutCacheSize() {
  return ArgumentRelayoutCache::GetInstance().Size();
}

void ClearArgumentRelayoutCache() {
  ArgumentRelayoutCache::GetInstance().Clear();
}

}  // namespace torch_tpu
