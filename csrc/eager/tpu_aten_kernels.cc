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

#include "csrc/eager/tpu_aten_kernels.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "ATen/core/ATen_fwd.h"
#include "ATen/core/TensorBody.h"
#include "ATen/core/dispatch/Dispatcher.h"
#include "ATen/core/enum_tag.h"
#include "ATen/core/stack.h"
#include "ATen/native/CPUFallback.h"
#include "ATen/native/DispatchStub.h"
#include "ATen/native/Resize.h"
#include "ATen/native/transformers/attention.h"
#include "ATen/ops/empty.h"
#include "ATen/ops/empty_like.h"
#include "ATen/ops/empty_strided.h"
#include "ATen/ops/result_type.h"
#include "absl/log/absl_log.h"
#include "absl/log/log.h"
#include "c10/core/ScalarType.h"
#include "c10/core/SymInt.h"
#include "csrc/common/api_error_utils.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/macro_utils.h"
#include "csrc/common/to_string.h"
#include "csrc/common/warnings.h"
#include "csrc/ops/a_min_max/a_min_max_aten_kernels.h"
#include "csrc/ops/addcdiv/addcdiv_aten_kernels.h"
#include "csrc/ops/addcmul/addcmul_aten_kernels.h"
#include "csrc/ops/addmm/addmm_aten_kernels.h"
#include "csrc/ops/addmv/addmv_aten_kernels.h"
#include "csrc/ops/all_any/all_any_aten_kernels.h"
#include "csrc/ops/angle/angle_aten_kernels.h"
#include "csrc/ops/ao/ao_offload_kernels.h"
#include "csrc/ops/arange/arange_aten_kernels.h"
#include "csrc/ops/as_strided/as_strided_aten_kernels.h"
#include "csrc/ops/assertion_aten_kernels.h"
#include "csrc/ops/baddbmm/baddbmm_aten_kernels.h"
#include "csrc/ops/bernoulli/bernoulli_aten_kernels.h"
#include "csrc/ops/binary_aten_kernels.h"  // IWYU pragma: keep for AtenMulTensor, etc
#include "csrc/ops/binary_cross_entropy/binary_cross_entropy_aten_kernels.h"
#include "csrc/ops/bincount/bincount_aten_kernels.h"
#include "csrc/ops/bmm/bmm_aten_kernels.h"
#include "csrc/ops/bucketize/bucketize_aten_kernels.h"
#include "csrc/ops/cat/cat_aten_kernels.h"
#include "csrc/ops/channel_shuffle/channel_shuffle_aten_kernels.h"
#include "csrc/ops/chunk_cat/chunk_cat_aten_kernels.h"
#include "csrc/ops/clamp/clamp_aten_kernels.h"
#include "csrc/ops/col2im/col2im_aten_kernels.h"
#include "csrc/ops/constant_pad/constant_pad_aten_kernels.h"
#include "csrc/ops/convert_indices/convert_indices_aten_kernels.h"
#include "csrc/ops/convolution/convolution_aten_kernels.h"
#include "csrc/ops/copy_from/copy_from_aten_kernels.h"
#include "csrc/ops/count_nonzero/count_nonzero_aten_kernels.h"
#include "csrc/ops/cross_entropy_loss/cross_entropy_loss_aten_kernels.h"
#include "csrc/ops/ctc_loss/ctc_loss_aten_kernels.h"
#include "csrc/ops/cummax/cummax_aten_kernels.h"
#include "csrc/ops/cummin/cummin_aten_kernels.h"
#include "csrc/ops/cumprod/cumprod_aten_kernels.h"
#include "csrc/ops/cumsum/cumsum_aten_kernels.h"
#include "csrc/ops/digamma/digamma_aten_kernels.h"
#include "csrc/ops/distance/dist_aten_kernels.h"
#include "csrc/ops/dot/dot_aten_kernels.h"
#include "csrc/ops/dot/vdot_aten_kernels.h"
#include "csrc/ops/dropout/dropout_aten_kernels.h"
#include "csrc/ops/dynamic/dynamic_arange/dynamic_arange.h"
#include "csrc/ops/dynamic/dynamic_broadcast/dynamic_broadcast.h"
#include "csrc/ops/dynamic/dynamic_reshape/dynamic_reshape.h"
#include "csrc/ops/dynamic/dynamic_slice/dynamic_slice.h"
#include "csrc/ops/dynamic/pad_real_to_static/pad_real_to_static.h"
#include "csrc/ops/dynamic/set_dimension_logical_size/set_dimension_logical_size.h"
#include "csrc/ops/einsum/einsum_aten_kernels.h"
#include "csrc/ops/elu/elu_aten_kernels.h"
#include "csrc/ops/embedding/embedding_aten_kernels.h"
#include "csrc/ops/equal/equal_aten_kernels.h"
#include "csrc/ops/experimental/collectives/collectives_aten_kernels.h"
#include "csrc/ops/experimental/ragged_all_to_all/ragged_all_to_all_aten_kernels.h"
#include "csrc/ops/experimental/ragged_dot/ragged_dot_aten_kernels.h"
#include "csrc/ops/experimental/send_recv/send_recv_kernels.h"
#include "csrc/ops/experimental/sparse_dense_matmul/sparse_dense_matmul_activation_unstack_aten_kernels.h"
#include "csrc/ops/experimental/sparse_dense_matmul/sparse_dense_matmul_aten_kernels.h"
#include "csrc/ops/experimental/sparse_dense_matmul/sparse_dense_matmul_grad_with_adagrad_aten_kernels.h"
#include "csrc/ops/experimental/sparse_dense_matmul/sparse_dense_matmul_grad_with_adam_aten_kernels.h"
#include "csrc/ops/experimental/sparse_dense_matmul/sparse_dense_matmul_grad_with_sgd_aten_kernels.h"
#include "csrc/ops/experimental/sparse_dense_matmul/sparse_dense_matmul_gradient_stack_aten_kernels.h"
#include "csrc/ops/experimental/sparse_gather/sparse_gather_aten_kernels.h"
#include "csrc/ops/experimental/sparse_iota/sparse_iota_aten_kernels.h"
#include "csrc/ops/experimental/sparse_map_row/sparse_map_row_aten_kernels.h"
#include "csrc/ops/exponential/exponential_aten_kernels.h"
#include "csrc/ops/eye/eye_aten_kernels.h"
#include "csrc/ops/fake_quantize/fake_quantize_aten_kernels.h"
#include "csrc/ops/fake_quantize/fused_moving_avg_obs_fq_helper_aten_kernels.h"
#include "csrc/ops/fft/fft_aten_kernels.h"
#include "csrc/ops/fill/fill_aten_kernels.h"
#include "csrc/ops/flex_attention/flex_attention_aten_kernels.h"
#include "csrc/ops/flip/flip_aten_kernels.h"
#include "csrc/ops/fmax/fmax_aten_kernels.h"
#include "csrc/ops/fmin/fmin_aten_kernels.h"
#include "csrc/ops/foreach_aten_kernels.h"
#include "csrc/ops/fused_adagrad/fused_adagrad_aten_kernels.h"
#include "csrc/ops/fused_adam/fused_adam_aten_kernels.h"
#include "csrc/ops/fused_adamw/fused_adamw_aten_kernels.h"
#include "csrc/ops/fused_sgd/fused_sgd_aten_kernels.h"
#include "csrc/ops/gather/gather_aten_kernels.h"
#include "csrc/ops/gcd/gcd_aten_kernels.h"
#include "csrc/ops/gelu/gelu_aten_kernels.h"
#include "csrc/ops/glu/glu_aten_kernels.h"
#include "csrc/ops/grid_sampler/grid_sampler_aten_kernels.h"
#include "csrc/ops/group_norm/group_norm_aten_kernels.h"
#include "csrc/ops/grouped_mm/grouped_mm_aten_kernels.h"
#include "csrc/ops/gru/gru_aten_kernels.h"
#include "csrc/ops/hardsigmoid/hardsigmoid_aten_kernels.h"
#include "csrc/ops/hardswish/hardswish_aten_kernels.h"
#include "csrc/ops/hardtanh/hardtanh_aten_kernels.h"
#include "csrc/ops/has_compatible_shallow_copy_type/has_compatible_shallow_copy_type_aten_kernels.h"
#include "csrc/ops/histc/histc_aten_kernels.h"
#include "csrc/ops/im2col/im2col_aten_kernels.h"
#include "csrc/ops/index/index_aten_kernels.h"
#include "csrc/ops/index_add/index_add_aten_kernels.h"
#include "csrc/ops/index_copy/index_copy_aten_kernels.h"
#include "csrc/ops/index_fill/index_fill_aten_kernels.h"
#include "csrc/ops/index_put/index_put_aten_kernels.h"
#include "csrc/ops/index_reduce/index_reduce_aten_kernels.h"
#include "csrc/ops/index_select/index_select_aten_kernels.h"
#include "csrc/ops/int_mm/int_mm_aten_kernels.h"
#include "csrc/ops/is/is_aten_kernels.h"
#include "csrc/ops/isin/isin_aten_kernels.h"
#include "csrc/ops/jagged/jagged_aten_kernels.h"
#include "csrc/ops/layer_norm/layer_norm_aten_kernels.h"
#include "csrc/ops/lcm/lcm_aten_kernels.h"
#include "csrc/ops/leaky_relu/leaky_relu_aten_kernels.h"
#include "csrc/ops/lerp/lerp_aten_kernels.h"
#include "csrc/ops/linalg/cholesky/linalg_cholesky_kernels.h"
#include "csrc/ops/linalg/cross/linalg_cross_kernels.h"
#include "csrc/ops/linalg/eigh/linalg_eigh_kernels.h"
#include "csrc/ops/linalg/linalg_kernels.h"
#include "csrc/ops/linalg/linalg_svd_kernels.h"
#include "csrc/ops/linalg/lu/linalg_lu_kernels.h"
#include "csrc/ops/linalg/qr/linalg_qr_kernels.h"
#include "csrc/ops/linalg/solve_triangular/linalg_solve_triangular_kernels.h"
#include "csrc/ops/linalg/vector_norm/aten_vector_norm_kernels.h"
#include "csrc/ops/linear/linear_aten_kernels.h"
#include "csrc/ops/linear_cross_entropy/linear_cross_entropy_aten_kernels.h"
#include "csrc/ops/linear_cross_entropy/tpu_linear_cross_entropy_aten_kernels.h"
#include "csrc/ops/linspace/linspace_aten_kernels.h"
#include "csrc/ops/logaddexp/logaddexp_aten_kernels.h"
#include "csrc/ops/logcumsumexp/logcumsumexp_aten_kernels.h"
#include "csrc/ops/logical/logical_aten_kernels.h"
#include "csrc/ops/logit/logit_aten_kernels.h"
#include "csrc/ops/lstm/lstm_aten_kernels.h"
#include "csrc/ops/masked_fill/masked_fill_aten_kernels.h"  // IWYU pragma: keep for AtenMaskedFill
#include "csrc/ops/masked_scatter/masked_scatter_aten_kernels.h"
#include "csrc/ops/masked_select/masked_select_aten_kernels.h"
#include "csrc/ops/median/median_aten_kernels.h"
#include "csrc/ops/min_max/min_max_aten_kernels.h"
#include "csrc/ops/mm/mm_aten_kernels.h"
#include "csrc/ops/mse_loss/mse_loss_aten_kernels.h"
#include "csrc/ops/multinomial/multinomial_aten_kernels.h"
#include "csrc/ops/nan_to_num/nan_to_num_aten_kernels.h"
#include "csrc/ops/native_batch_norm/native_batch_norm_aten_kernels.h"
#include "csrc/ops/native_multi_head_attention/native_multi_head_attention_aten_kernels.h"
#include "csrc/ops/native_norm/native_norm_aten_kernels.h"
#include "csrc/ops/nll_loss/nll_loss_aten_kernels.h"
#include "csrc/ops/nonzero/nonzero_aten_kernels.h"
#include "csrc/ops/norm/norm_aten_kernels.h"
#include "csrc/ops/normal/normal_aten_kernels.h"
#include "csrc/ops/nullary_aten_kernels.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/optimization_barrier/optimization_barrier_kernels.h"
#include "csrc/ops/polygamma/polygamma_aten_kernels.h"
#include "csrc/ops/pooling/adaptive_avg_pool_aten_kernels.h"
#include "csrc/ops/pooling/adaptive_max_pool_aten_kernels.h"
#include "csrc/ops/pooling/avg_pool_aten_kernels.h"
#include "csrc/ops/pooling/max_pool_aten_kernels.h"
#include "csrc/ops/pooling/max_unpool_aten_kernels.h"
#include "csrc/ops/pooling/pooling.h"
#include "csrc/ops/prelu/prelu_aten_kernels.h"
#include "csrc/ops/prod/prod_aten_kernels.h"
#include "csrc/ops/put/put_aten_kernels.h"
#include "csrc/ops/quantize/quantize_aten_kernels.h"
#include "csrc/ops/random/random_aten_kernels.h"
#include "csrc/ops/randperm/randperm_aten_kernels.h"
#include "csrc/ops/record_stream/record_stream_aten_kernels.h"
#include "csrc/ops/reductions/mean_aten_kernels.h"
#include "csrc/ops/reductions/std_aten_kernels.h"
#include "csrc/ops/reductions/sum_aten_kernels.h"
#include "csrc/ops/reductions/var_aten_kernels.h"
#include "csrc/ops/reflection_pad/reflection_pad_aten_kernels.h"
#include "csrc/ops/repeat_interleave/repeat_interleave_aten_kernels.h"
#include "csrc/ops/replication_pad/replication_pad_aten_kernels.h"
#include "csrc/ops/resize/resize_aten_kernels.h"
#include "csrc/ops/rms_norm/rms_norm_aten_kernels.h"
#include "csrc/ops/roll/roll_aten_kernels.h"
#include "csrc/ops/round/round_aten_kernels.h"
#include "csrc/ops/scaled_dot_product_attention/scaled_dot_product_attention_aten_kernels.h"
#include "csrc/ops/scaled_mm/scaled_mm_aten_kernels.h"
#include "csrc/ops/scatter/scatter_aten_kernels.h"
#include "csrc/ops/searchsorted_aten_kernels.h"
#include "csrc/ops/segment_reduce/segment_reduce_aten_kernels.h"
#include "csrc/ops/select_scatter/select_scatter_aten_kernels.h"
#include "csrc/ops/set/set_aten_kernels.h"
#include "csrc/ops/shrink/shrink_aten_kernels.h"
#include "csrc/ops/sigmoid/sigmoid_aten_kernels.h"
#include "csrc/ops/silu/silu_aten_kernels.h"
#include "csrc/ops/slice_backward/slice_backward_aten_kernels.h"
#include "csrc/ops/slice_scatter/slice_scatter_aten_kernels.h"
#include "csrc/ops/softmax/_masked_softmax_aten_kernels.h"
#include "csrc/ops/softmax/softmax_aten_kernels.h"
#include "csrc/ops/softplus/softplus_aten_kernels.h"
#include "csrc/ops/sort/sort_aten_kernels.h"
#include "csrc/ops/sparse_coo/sparse_coo_aten_kernels.h"
#include "csrc/ops/split_with_sizes_copy/split_with_sizes_copy_aten_kernels.h"
#include "csrc/ops/take/take_aten_kernels.h"
#include "csrc/ops/tanh/tanh_aten_kernels.h"
#include "csrc/ops/tensor_factories/tensor_factories_aten_kernels.h"
#include "csrc/ops/thnn_fused_gru_cell/thnn_fused_gru_cell_aten_kernels.h"
#include "csrc/ops/thnn_fused_lstm_cell/thnn_fused_lstm_cell_aten_kernels.h"
#include "csrc/ops/threshold/threshold_aten_kernels.h"
#include "csrc/ops/to_copy/to_copy_aten_kernels.h"
#include "csrc/ops/topk/topk_aten_kernels.h"
#include "csrc/ops/transformer_encoder_layer_fwd/_transformer_encoder_layer_fwd_aten_kernels.h"
#include "csrc/ops/triangular/triangular_aten_kernels.h"
#include "csrc/ops/tril_indices/tril_indices_aten_kernels.h"
#include "csrc/ops/unary_aten_kernels.h"
#include "csrc/ops/unfold/unfold_aten_kernels.h"
#include "csrc/ops/uniform/uniform_aten_kernels.h"
#include "csrc/ops/unique/unique_aten_kernels.h"
#include "csrc/ops/unique_consecutive/unique_consecutive_aten_kernels.h"
#include "csrc/ops/upsample/upsample_aten_kernels.h"
#include "csrc/ops/upsample/upsample_bicubic2d_aa_aten_kernels.h"
#include "csrc/ops/upsample/upsample_bicubic2d_aten_kernels.h"
#include "csrc/ops/upsample/upsample_bilinear2d_aa_aten_kernels.h"
#include "csrc/ops/upsample/upsample_linear1d_aten_kernels.h"
#include "csrc/ops/view/view_aten_kernels.h"
#include "csrc/ops/weight_norm/weight_norm_aten_kernels.h"
#include "csrc/ops/where/where_aten_kernels.h"
#include "csrc/ops/xlogy/xlogy_aten_kernels.h"
#include "torch/library.h"

namespace torch_tpu {
namespace {

// Registers the kernel function for the given op name in the given library.
// Helper to extract the concrete signature of the kernel function.
// This is necessary because torch::Library::impl() needs to inspect the
// signature of the registered callable at compile-time to verify it against
// the operator schema.
//
// If we were to use a generic lambda (e.g., `[](auto&&... args)`), its
// `operator()` would be a template, making the signature uninspectable
// and causing compilation errors in CppFunction template deduction.
//
// ImplWrapperHelper uses template specialization to unpack the
// return type (Ret) and argument types (Args...) of the function pointer,
// allowing us to construct a monomorphic lambda with an explicit signature.
template <typename Func>
struct ImplWrapperHelper;

template <typename Ret, typename... Args>
struct ImplWrapperHelper<Ret (*)(Args...)> {
  // Registers a kernel function with the PyTorch library, injecting a callback
  // to be executed on entry.
  //
  // This helper uses template specialization to unpack the concrete signature
  // of the kernel function pointer, allowing us to construct a monomorphic
  // lambda that PyTorch's m.impl() can inspect at compile-time.
  //
  // @param op_name The OpName of the operator (compile-time template
  // parameter).
  // @param func The concrete kernel function pointer.
  // @param on_entry_fn A callback executed when the operator is invoked.
  template <OpName op_name, typename OnEntryFn>
  static void RegisterOp(torch::Library& m, Ret (*func)(Args...),
                         OnEntryFn on_entry_fn) {
    const std::string_view name = ToString(op_name);
    // Call TranslateTtErrorToC10Error without ScopedPythonContextCapturer:
    // TT_KERNEL already captures the op name, and ops like `std.correction`
    // must not overwrite the user-facing `std()` context. As a consequence,
    // ops on `meta` devices (which don't use TT_KERNEL) don't prepend an
    // "op(): " prefix — this is OK as users typically don't use `meta` devices
    // directly.
    m.impl(  // M_IMPL_OK=implementing Impl*().
        std::string(name).c_str(),
        [func = std::move(func),
         on_entry_fn = std::move(on_entry_fn)](Args... args) -> Ret {
          on_entry_fn();
          return TranslateTtErrorToC10Error(func, std::forward<Args>(args)...);
        });
  }
};

// Registers the kernel function for the given op name in the given library.
//
// Use this on the following cases:
// 1. an aten op,
// 2. an op for the Meta backend, and
// 3. a TPU-specific op that has graduated from "experimental" to "stable".
template <OpName op_name, typename KernelFn>
void ImplStable(torch::Library& m, KernelFn kernel_fn) {
  ImplWrapperHelper<KernelFn>::template RegisterOp<op_name>(
      m, std::move(kernel_fn), []() {});
}

// Registers the kernel function for the given TPU-specific internal op name in
// the given library. Internal ops are implementation details of TorchTPU (e.g.
// ones inserted by TorchTPU's own passes) and are not part of the public API,
// so no stage warning is emitted. Their names must start with `_`.
template <OpName op_name, typename KernelFn>
void ImplInternal(torch::Library& m, KernelFn kernel_fn) {
  static_assert(ToString(op_name).starts_with('_'),
                "The name of an internal op must start with `_`.");
  ImplWrapperHelper<KernelFn>::template RegisterOp<op_name>(
      m, std::move(kernel_fn), []() {});
}

// Registers the kernel function for the given op name in the given library,
// and injects a user-visible warning that the operator is experimental.
//
// NOTE: It is critical that `op_name` is a compile-time template parameter
// rather than a runtime parameter. `TT_WARN_ONCE` dedupes warnings by its
// macro expansion site using a local `static` flag.
//
// If `op_name` were a runtime parameter, the macro would be expanded in a
// single shared helper function. This would result in "once-per-program"
// behavior, meaning only the very first experimental operator called in the
// program would trigger a warning, and all others would remain silent.
//
// By making `op_name` a template parameter, `ImplExperimental<OpName::kFoo>`
// and `ImplExperimental<OpName::kBar>` become distinct function template
// instantiations. This forces the compiler to instantiate a unique lambda and
// a unique `TT_WARN_ONCE` static flag for each operator, achieving the
// desired "once-per-operator" warning semantics with zero runtime overhead
// (no mutexes or registries required).
template <OpName op_name, typename KernelFn>
void ImplExperimental(torch::Library& m, KernelFn kernel_fn) {
  ImplWrapperHelper<KernelFn>::template RegisterOp<op_name>(
      m, std::move(kernel_fn), []() {
        TT_WARN_ONCE(WarningCategory::kExperimentalApi, "operator ",
                     ToString(op_name),
                     " is experimental; its name, signature, and behavior "
                     "may change without notice; use at your own risk");
      });
}

// Registers the kernel function for the given op name in the given library,
// and injects a user-visible warning that the operator is deprecated and will
// be removed in the given TorchTPU version.
//
// NOTE: Like `ImplExperimental`, `op_name` must be a compile-time template
// parameter to ensure `TT_WARN_ONCE` generates a unique static flag per
// operator, guaranteeing correct "once-per-operator" warning semantics.
template <OpName op_name, typename KernelFn>
void ImplDeprecated(torch::Library& m, KernelFn kernel_fn, int major_version,
                    int minor_version) {
  ImplWrapperHelper<KernelFn>::template RegisterOp<op_name>(
      m, std::move(kernel_fn), [major_version, minor_version]() {
        TT_WARN_ONCE(WarningCategory::kDeprecatedApi, "operator ",
                     ToString(op_name),
                     " is deprecated and will be removed in TorchTPU version ",
                     major_version, ".", minor_version);
      });
}

}  // namespace

// Defines how aten ops are dispatched to C++ functions for TPU tensors.
//
// When the dispatch key set is {PrivateUse1} (i.e. for TPU tensors in the
// eager mode), pytorch will try this dispatch table first. If the op is not
// found here, pytorch will then try the (_, PrivateUse1, m) dispatch table
// defined later in this file.
TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
  // All entries should be registered by ImplStable() as we don't want to
  // generate any warning for standard aten ops.
  // go/keep-sorted start
  ImplStable<OpName::kAbsOut>(m, AtenAbsOut);
  ImplStable<OpName::kAcosOut>(m, AtenAcosOut);
  ImplStable<OpName::kAcoshOut>(m, AtenAcoshOut);
  ImplStable<OpName::kAdaptiveAvgPool2d>(m, AtenAdaptiveAvgPool2d);
  ImplStable<OpName::kAdaptiveAvgPool2dBackward>(m,
                                                 AtenAdaptiveAvgPool2dBackward);
  ImplStable<OpName::kAdaptiveAvgPool2dOut>(m, AtenAdaptiveAvgPool2dOut);
  ImplStable<OpName::kAdaptiveAvgPool3d>(m, AtenAdaptiveAvgPool3d);
  ImplStable<OpName::kAdaptiveAvgPool3dBackward>(m,
                                                 AtenAdaptiveAvgPool3dBackward);
  ImplStable<OpName::kAdaptiveAvgPool3dBackwardGradInput>(
      m, AtenAdaptiveAvgPool3dBackwardGradInput);
  ImplStable<OpName::kAdaptiveAvgPool3dOut>(m, AtenAdaptiveAvgPool3dOut);
  ImplStable<OpName::kAdaptiveMaxPool2dOut>(m, AtenAdaptiveMaxPool2dOut);
  ImplStable<OpName::kAddOut>(m, AtenAddOut);
  ImplStable<OpName::kAddReluOut>(m, AtenAddReluOut);
  ImplStable<OpName::kAddReluScalar>(m, AtenAddReluScalar);
  ImplStable<OpName::kAddReluTensor>(m, AtenAddReluTensor);
  ImplStable<OpName::kAddRelu_Scalar>(m, AtenAddRelu_Scalar);
  ImplStable<OpName::kAddRelu_Tensor>(m, AtenAddRelu_Tensor);
  ImplStable<OpName::kAddcdivOut>(m, AtenAddcdivOut);
  ImplStable<OpName::kAddcmulOut>(m, AtenAddcmulOut);
  ImplStable<OpName::kAddmmActivationOut>(m, AtenAddmmActivationOut);
  ImplStable<OpName::kAddmmDtype>(m, AtenAddmmDtype);
  ImplStable<OpName::kAddmmDtypeOut>(m, AtenAddmmDtypeOut);
  ImplStable<OpName::kAddmmOut>(m, AtenAddmmOut);
  ImplStable<OpName::kAddmvOut>(m, AtenAddmvOut);
  ImplStable<OpName::kAllAllOut>(m, AtenAllAllOut);
  ImplStable<OpName::kAllOut>(m, AtenAllOut);
  ImplStable<OpName::kAmaxOut>(m, AtenAmaxOut);
  ImplStable<OpName::kAminOut>(m, AtenAminOut);
  ImplStable<OpName::kAminmaxOut>(m, AtenAminmaxOut);
  ImplStable<OpName::kAngle>(m, AtenAngle);
  ImplStable<OpName::kAngleOut>(m, AtenAngleOut);
  ImplStable<OpName::kAnyAllOut>(m, AtenAnyAllOut);
  ImplStable<OpName::kAnyOut>(m, AtenAnyOut);
  ImplStable<OpName::kArangeStartOut>(m, AtenArangeStartOut);
  ImplStable<OpName::kArgMaxOut>(m, AtenArgmaxOut);
  ImplStable<OpName::kArgMinOut>(m, AtenArgminOut);
  ImplStable<OpName::kAsStrided>(m, AtenAsStrided);
  ImplStable<OpName::kAsinOut>(m, AtenAsinOut);
  ImplStable<OpName::kAsinhOut>(m, AtenAsinhOut);
  ImplStable<OpName::kAssertAsync>(m, AtenAssertAsync);
  ImplStable<OpName::kAssertAsyncMsg>(m, AtenAssertAsyncMsg);
  ImplStable<OpName::kAtan2Out>(m, AtenAtan2Out);
  ImplStable<OpName::kAtanOut>(m, AtenAtanOut);
  ImplStable<OpName::kAtanhOut>(m, AtenAtanhOut);
  ImplStable<OpName::kAvgPool1d>(m, AtenAvgPool1d);
  ImplStable<OpName::kAvgPool1dOut>(m, AtenAvgPool1dOut);
  ImplStable<OpName::kAvgPool2dBackwardGradInput>(
      m, AtenAvgPool2dBackwardGradInput);
  ImplStable<OpName::kAvgPool2dOut>(m, AtenAvgPool2dOut);
  ImplStable<OpName::kAvgPool3dBackwardGradInput>(
      m, AtenAvgPool3dBackwardGradInput);
  ImplStable<OpName::kAvgPool3dOut>(m, AtenAvgPool3dOut);
  ImplStable<OpName::kBaddbmmDtype>(m, AtenBaddbmmDtype);
  ImplStable<OpName::kBaddbmmDtypeOut>(m, AtenBaddbmmDtypeOut);
  ImplStable<OpName::kBaddbmmOut>(m, AtenBaddbmmOut);
  ImplStable<OpName::kBernoulli>(m, AtenBernoulli);
  ImplStable<OpName::kBernoulliOut>(m, AtenBernoulliOut);
  ImplStable<OpName::kBernoulliP>(m, AtenBernoulliP);
  ImplStable<OpName::kBernoulli_Float>(m, AtenBernoulli_Float);
  ImplStable<OpName::kBernoulli_Tensor>(m, AtenBernoulli_Tensor);
  ImplStable<OpName::kBinCount>(m, AtenBinCount);
  ImplStable<OpName::kBinaryCrossEntropy>(m, AtenBinaryCrossEntropy);
  ImplStable<OpName::kBinaryCrossEntropyBackward>(
      m, AtenBinaryCrossEntropyBackward);
  ImplStable<OpName::kBinaryCrossEntropyBackwardGradInput>(
      m, AtenBinaryCrossEntropyBackwardGradInput);
  ImplStable<OpName::kBinaryCrossEntropyOut>(m, AtenBinaryCrossEntropyOut);
  ImplStable<OpName::kBitwiseAndTensorOut>(m, AtenBitwiseAndTensorOut);
  ImplStable<OpName::kBitwiseLeftShiftTensorOut>(m,
                                                 AtenBitwiseLeftShiftTensorOut);
  ImplStable<OpName::kBitwiseNotOut>(m, AtenBitwiseNotOut);
  ImplStable<OpName::kBitwiseOrTensorOut>(m, AtenBitwiseOrTensorOut);
  ImplStable<OpName::kBitwiseRightShiftTensorOut>(
      m, AtenBitwiseRightShiftTensorOut);
  ImplStable<OpName::kBitwiseXorTensorOut>(m, AtenBitwiseXorTensorOut);
  ImplStable<OpName::kBmmDtype>(m, AtenBmmDtype);
  ImplStable<OpName::kBmmDtypeOut>(m, AtenBmmDtypeOut);
  ImplStable<OpName::kBmmOut>(m, AtenBmmOut);
  ImplStable<OpName::kBucketizeScalar>(m, AtenBucketizeScalar);
  ImplStable<OpName::kBucketizeTensor>(m, AtenBucketizeTensor);
  ImplStable<OpName::kBucketizeTensorOut>(m, AtenBucketizeTensorOut);
  ImplStable<OpName::kCatOut>(m, AtenCatOut);
  ImplStable<OpName::kCdistBackward>(m, AtenCdistBackward);
  ImplStable<OpName::kCdistForward>(m, AtenCdistForward);
  ImplStable<OpName::kCeilOut>(m, AtenCeilOut);
  ImplStable<OpName::kChannelShuffle>(m, AtenChannelShuffle);
  ImplStable<OpName::kChunkCatOut>(m, AtenChunkCatOut);
  ImplStable<OpName::kClampMaxOut>(m, AtenClampMaxOut);
  ImplStable<OpName::kClampMaxTensorOut>(m, AtenClampMaxTensorOut);
  ImplStable<OpName::kClampMinOut>(m, AtenClampMinOut);
  ImplStable<OpName::kClampMinTensorOut>(m, AtenClampMinTensorOut);
  ImplStable<OpName::kClampOut>(m, AtenClampOut);
  ImplStable<OpName::kClampTensorOut>(m, AtenClampTensorOut);
  ImplStable<OpName::kCol2Im>(m, AtenCol2Im);
  ImplStable<OpName::kCol2ImOut>(m, AtenCol2ImOut);
  ImplStable<OpName::kComplexOut>(m, AtenComplexOut);
  ImplStable<OpName::kConjPhysicalOut>(m, AtenConjPhysicalOut);
  ImplStable<OpName::kConstantPadNd>(m, AtenConstantPadNd);
  ImplStable<OpName::kConvertIndicesFromCooToCsrOut>(
      m, AtenConvertIndicesFromCooToCsrOut);
  ImplStable<OpName::kConvertIndicesFromCsrToCooOut>(
      m, AtenConvertIndicesFromCsrToCooOut);
  ImplStable<OpName::kConvolution>(m, AtenConvolution);
  ImplStable<OpName::kConvolutionBackward>(m, AtenConvolutionBackward);
  ImplStable<OpName::kConvolutionOut>(m, AtenConvolutionOut);
  ImplStable<OpName::kCopyFrom>(m, AtenCopyFrom);
  // per https://github.com/pytorch/xla/issues/2881, this function was added
  // to fix aten:cpufallback for pytorch_xla in 2021.
  // But it isn't registered for CPU and is not called from copy_ in Python.
  // TODO: Revisit if we can replace it with _copy_from. // NOLINT
  ImplStable<OpName::kCopyFromAndResize>(m, AtenCopyFromAndResize);
  ImplStable<OpName::kCopy_>(m, AtenCopy_);
  ImplStable<OpName::kCosOut>(m, AtenCosOut);
  ImplStable<OpName::kCoshOut>(m, AtenCoshOut);
  ImplStable<OpName::kCountNonzeroDimIntList>(m, AtenCountNonzeroDimIntList);
  ImplStable<OpName::kCrossEntropyLoss>(m, AtenCrossEntropyLoss);
  ImplStable<OpName::kCtcLoss>(m, AtenCtcLoss);
  ImplStable<OpName::kCtcLossBackward>(m, AtenCtcLossBackward);
  ImplStable<OpName::kCtcLossBackwardTensor>(m, AtenCtcLossBackwardTensor);
  // TODO(b/513607161): remove CtcLossPublic overrides once upstream PyTorch bug
  // is fixed.
  // This is a workaround for a bug in PyTorch core's ctc_loss implementation
  // when used in combination with the privateuse1 backend and bf16 dtype. PT's
  // ctc_loss impl attempts to initialize a tensor on CPU with bf16 and triggers
  // a buggy codepath for non cpu/gpu backends. Overriding the "public" variant
  // of ctc_loss (rather than strictly the internal _ctc_loss variant that we
  // already override) is necessary to work around the bug.
  ImplStable<OpName::kCtcLossPublic>(m, AtenCtcLossPublic);
  ImplStable<OpName::kCtcLossPublicTensor>(m, AtenCtcLossPublicTensor);
  ImplStable<OpName::kCtcLossTensor>(m, AtenCtcLossTensor);
  ImplStable<OpName::kCummaxHelper>(m, AtenCummaxHelper);
  ImplStable<OpName::kCumminHelper>(m, AtenCumminHelper);
  ImplStable<OpName::kCumprodOut>(m, AtenCumprodOut);
  ImplStable<OpName::kCumsumOut>(m, AtenCumsumOut);
  ImplStable<OpName::kDigammaOut>(m, AtenDigammaOut);
  ImplStable<OpName::kDivOut>(m, AtenDivOut);
  ImplStable<OpName::kDivOutMode>(m, AtenDivOutMode);
  ImplStable<OpName::kDot>(m, AtenDot);
  ImplStable<OpName::kEfficientZeroTensor>(m, AtenEfficientZeroTensor);
  ImplStable<OpName::kEinsum>(m, AtenEinsum);
  ImplStable<OpName::kEluBackwardGradInput>(m, AtenEluBackwardGradInput);
  ImplStable<OpName::kEluOut>(m, AtenEluOut);
  ImplStable<OpName::kEmbedding>(m, AtenEmbedding);
  ImplStable<OpName::kEmbeddingBackward>(m, AtenEmbeddingBackward);
  ImplStable<OpName::kEmbeddingBag>(m, AtenEmbeddingBag);
  ImplStable<OpName::kEmbeddingBagBackward>(m, AtenEmbeddingBagBackward);
  ImplStable<OpName::kEmbeddingBagDenseBackward>(m,
                                                 AtenEmbeddingBagDenseBackward);
  ImplStable<OpName::kEmbeddingBagForwardOnly>(m, AtenEmbeddingBagForwardOnly);
  ImplStable<OpName::kEmbeddingBagPerSampleWeightsBackward>(
      m, AtenEmbeddingBagPerSampleWeightsBackward);
  ImplStable<OpName::kEmbeddingDenseBackward>(m, AtenEmbeddingDenseBackward);
  ImplStable<OpName::kEmbeddingOut>(m, AtenEmbeddingOut);
  ImplStable<OpName::kEmbeddingRenorm_>(m, AtenEmbeddingRenorm_);
  ImplStable<OpName::kEmbeddingSparseBackward>(m, AtenEmbeddingSparseBackward);
  ImplStable<OpName::kEmptyMemoryFormat>(m, AtenEmptyMemoryFormat);
  ImplStable<OpName::kEmptyStrided>(m, AtenEmptyStrided);
  ImplStable<OpName::kEqScalarOut>(m, AtenEqScalarOut);
  ImplStable<OpName::kEqTensorOut>(m, AtenEqTensorOut);
  ImplStable<OpName::kEqual>(m, AtenEqual);
  ImplStable<OpName::kErfInvOut>(m, AtenErfInvOut);
  ImplStable<OpName::kErfOut>(m, AtenErfOut);
  ImplStable<OpName::kExp2Out>(m, AtenExp2Out);
  ImplStable<OpName::kExpM1Out>(m, AtenExpm1Out);
  ImplStable<OpName::kExpOut>(m, AtenExpOut);
  ImplStable<OpName::kExponential_>(m, AtenExponential_);
  ImplStable<OpName::kEyeMOut>(m, AtenEyeMOut);
  ImplStable<OpName::kEyeOut>(m, AtenEyeOut);
  ImplStable<OpName::kFakeQuantizePerTensorAffineCachemask>(
      m, FakeQuantizePerTensorAffineCachemask);
  ImplStable<OpName::kFftC2c>(m, AtenFftC2c);
  ImplStable<OpName::kFftC2cOut>(m, AtenFftC2cOut);
  ImplStable<OpName::kFftC2r>(m, AtenFftC2r);
  ImplStable<OpName::kFftC2rOut>(m, AtenFftC2rOut);
  ImplStable<OpName::kFftFft>(m, AtenFftFft);
  ImplStable<OpName::kFftFftOut>(m, AtenFftFftOut);
  ImplStable<OpName::kFftIfft>(m, AtenFftIfft);
  ImplStable<OpName::kFftIfftOut>(m, AtenFftIfftOut);
  ImplStable<OpName::kFftIrfft>(m, AtenFftIrfft);
  ImplStable<OpName::kFftIrfftOut>(m, AtenFftIrfftOut);
  ImplStable<OpName::kFftR2c>(m, AtenFftR2c);
  ImplStable<OpName::kFftR2cOut>(m, AtenFftR2cOut);
  ImplStable<OpName::kFftRfft>(m, AtenFftRfft);
  ImplStable<OpName::kFftRfftOut>(m, AtenFftRfftOut);
  ImplStable<OpName::kFill_Scalar>(m, AtenFillScalar_);
  ImplStable<OpName::kFill_Tensor>(m, AtenFillTensor_);
  ImplStable<OpName::kFlip>(m, AtenFlip);
  ImplStable<OpName::kFloorDivide>(m, AtenFloorDivide);
  ImplStable<OpName::kFloorDivideOut>(m, AtenFloorDivideOut);
  ImplStable<OpName::kFloorDivide_Tensor>(m, AtenFloorDivide_Tensor);
  ImplStable<OpName::kFloorOut>(m, AtenFloorOut);
  ImplStable<OpName::kFmaxOut>(m, AtenFmaxOut);
  ImplStable<OpName::kFminOut>(m, AtenFminOut);
  ImplStable<OpName::kFmodTensorOut>(m, AtenFmodTensorOut);
  ImplStable<OpName::kForeachAbs>(m, AtenForeachAbs);
  ImplStable<OpName::kForeachAbs_>(m, AtenForeachAbs_);
  ImplStable<OpName::kForeachAcos>(m, AtenForeachAcos);
  ImplStable<OpName::kForeachAcos_>(m, AtenForeachAcos_);
  ImplStable<OpName::kForeachAddList>(m, AtenForeachAddList);
  ImplStable<OpName::kForeachAddScalar>(m, AtenForeachAddScalar);
  ImplStable<OpName::kForeachAddScalarList>(m, AtenForeachAddScalarList);
  ImplStable<OpName::kForeachAddTensor>(m, AtenForeachAddTensor);
  ImplStable<OpName::kForeachAdd_List>(m, AtenForeachAdd_List);
  ImplStable<OpName::kForeachAdd_Scalar>(m, AtenForeachAdd_Scalar);
  ImplStable<OpName::kForeachAdd_ScalarList>(m, AtenForeachAdd_ScalarList);
  ImplStable<OpName::kForeachAdd_Tensor>(m, AtenForeachAdd_Tensor);
  ImplStable<OpName::kForeachAddcdivScalar>(m, AtenForeachAddcdivScalar);
  ImplStable<OpName::kForeachAddcdivScalarList>(m,
                                                AtenForeachAddcdivScalarList);
  ImplStable<OpName::kForeachAddcdivTensor>(m, AtenForeachAddcdivTensor);
  ImplStable<OpName::kForeachAddcdiv_Scalar>(m, AtenForeachAddcdiv_Scalar);
  ImplStable<OpName::kForeachAddcdiv_ScalarList>(m,
                                                 AtenForeachAddcdiv_ScalarList);
  ImplStable<OpName::kForeachAddcdiv_Tensor>(m, AtenForeachAddcdiv_Tensor);
  ImplStable<OpName::kForeachAddcmulScalar>(m, AtenForeachAddcmulScalar);
  ImplStable<OpName::kForeachAddcmulScalarList>(m,
                                                AtenForeachAddcmulScalarList);
  ImplStable<OpName::kForeachAddcmulTensor>(m, AtenForeachAddcmulTensor);
  ImplStable<OpName::kForeachAddcmul_Scalar>(m, AtenForeachAddcmul_Scalar);
  ImplStable<OpName::kForeachAddcmul_ScalarList>(m,
                                                 AtenForeachAddcmul_ScalarList);
  ImplStable<OpName::kForeachAddcmul_Tensor>(m, AtenForeachAddcmul_Tensor);
  ImplStable<OpName::kForeachAsin>(m, AtenForeachAsin);
  ImplStable<OpName::kForeachAsin_>(m, AtenForeachAsin_);
  ImplStable<OpName::kForeachAtan>(m, AtenForeachAtan);
  ImplStable<OpName::kForeachAtan_>(m, AtenForeachAtan_);
  ImplStable<OpName::kForeachCeil>(m, AtenForeachCeil);
  ImplStable<OpName::kForeachCeil_>(m, AtenForeachCeil_);
  ImplStable<OpName::kForeachClampMaxList>(m, AtenForeachClampMaxList);
  ImplStable<OpName::kForeachClampMaxScalar>(m, AtenForeachClampMaxScalar);
  ImplStable<OpName::kForeachClampMaxScalarList>(m,
                                                 AtenForeachClampMaxScalarList);
  ImplStable<OpName::kForeachClampMax_List>(m, AtenForeachClampMax_List);
  ImplStable<OpName::kForeachClampMax_Scalar>(m, AtenForeachClampMax_Scalar);
  ImplStable<OpName::kForeachClampMax_ScalarList>(
      m, AtenForeachClampMax_ScalarList);
  ImplStable<OpName::kForeachClampMinList>(m, AtenForeachClampMinList);
  ImplStable<OpName::kForeachClampMinScalar>(m, AtenForeachClampMinScalar);
  ImplStable<OpName::kForeachClampMinScalarList>(m,
                                                 AtenForeachClampMinScalarList);
  ImplStable<OpName::kForeachClampMin_List>(m, AtenForeachClampMin_List);
  ImplStable<OpName::kForeachClampMin_Scalar>(m, AtenForeachClampMin_Scalar);
  ImplStable<OpName::kForeachClampMin_ScalarList>(
      m, AtenForeachClampMin_ScalarList);
  ImplStable<OpName::kForeachCopy_>(m, AtenForeachCopy_);
  ImplStable<OpName::kForeachCos>(m, AtenForeachCos);
  ImplStable<OpName::kForeachCos_>(m, AtenForeachCos_);
  ImplStable<OpName::kForeachCosh>(m, AtenForeachCosh);
  ImplStable<OpName::kForeachCosh_>(m, AtenForeachCosh_);
  ImplStable<OpName::kForeachDivList>(m, AtenForeachDivList);
  ImplStable<OpName::kForeachDivScalar>(m, AtenForeachDivScalar);
  ImplStable<OpName::kForeachDivScalarList>(m, AtenForeachDivScalarList);
  ImplStable<OpName::kForeachDivTensor>(m, AtenForeachDivTensor);
  ImplStable<OpName::kForeachDiv_List>(m, AtenForeachDiv_List);
  ImplStable<OpName::kForeachDiv_Scalar>(m, AtenForeachDiv_Scalar);
  ImplStable<OpName::kForeachDiv_ScalarList>(m, AtenForeachDiv_ScalarList);
  ImplStable<OpName::kForeachDiv_Tensor>(m, AtenForeachDiv_Tensor);
  ImplStable<OpName::kForeachErf>(m, AtenForeachErf);
  ImplStable<OpName::kForeachErf_>(m, AtenForeachErf_);
  ImplStable<OpName::kForeachErfc>(m, AtenForeachErfc);
  ImplStable<OpName::kForeachErfc_>(m, AtenForeachErfc_);
  ImplStable<OpName::kForeachExp>(m, AtenForeachExp);
  ImplStable<OpName::kForeachExp_>(m, AtenForeachExp_);
  ImplStable<OpName::kForeachExpm1>(m, AtenForeachExpm1);
  ImplStable<OpName::kForeachExpm1_>(m, AtenForeachExpm1_);
  ImplStable<OpName::kForeachFloor>(m, AtenForeachFloor);
  ImplStable<OpName::kForeachFloor_>(m, AtenForeachFloor_);
  ImplStable<OpName::kForeachFrac>(m, AtenForeachFrac);
  ImplStable<OpName::kForeachFrac_>(m, AtenForeachFrac_);
  ImplStable<OpName::kForeachLerpList>(m, AtenForeachLerpList);
  ImplStable<OpName::kForeachLerpScalar>(m, AtenForeachLerpScalar);
  ImplStable<OpName::kForeachLerpScalarList>(m, AtenForeachLerpScalarList);
  ImplStable<OpName::kForeachLerp_List>(m, AtenForeachLerp_List);
  ImplStable<OpName::kForeachLerp_Scalar>(m, AtenForeachLerp_Scalar);
  ImplStable<OpName::kForeachLerp_ScalarList>(m, AtenForeachLerp_ScalarList);
  ImplStable<OpName::kForeachLgamma>(m, AtenForeachLgamma);
  ImplStable<OpName::kForeachLgamma_>(m, AtenForeachLgamma_);
  ImplStable<OpName::kForeachLog10>(m, AtenForeachLog10);
  ImplStable<OpName::kForeachLog10_>(m, AtenForeachLog10_);
  ImplStable<OpName::kForeachLog1p>(m, AtenForeachLog1p);
  ImplStable<OpName::kForeachLog1p_>(m, AtenForeachLog1p_);
  ImplStable<OpName::kForeachLog2>(m, AtenForeachLog2);
  ImplStable<OpName::kForeachLog2_>(m, AtenForeachLog2_);
  ImplStable<OpName::kForeachLog>(m, AtenForeachLog);
  ImplStable<OpName::kForeachLog_>(m, AtenForeachLog_);
  ImplStable<OpName::kForeachMax>(m, AtenForeachMax);
  ImplStable<OpName::kForeachMaximumList>(m, AtenForeachMaximumList);
  ImplStable<OpName::kForeachMaximumScalar>(m, AtenForeachMaximumScalar);
  ImplStable<OpName::kForeachMaximumScalarList>(m,
                                                AtenForeachMaximumScalarList);
  ImplStable<OpName::kForeachMaximum_List>(m, AtenForeachMaximum_List);
  ImplStable<OpName::kForeachMaximum_Scalar>(m, AtenForeachMaximum_Scalar);
  ImplStable<OpName::kForeachMaximum_ScalarList>(m,
                                                 AtenForeachMaximum_ScalarList);
  ImplStable<OpName::kForeachMinimumList>(m, AtenForeachMinimumList);
  ImplStable<OpName::kForeachMinimumScalar>(m, AtenForeachMinimumScalar);
  ImplStable<OpName::kForeachMinimumScalarList>(m,
                                                AtenForeachMinimumScalarList);
  ImplStable<OpName::kForeachMinimum_List>(m, AtenForeachMinimum_List);
  ImplStable<OpName::kForeachMinimum_Scalar>(m, AtenForeachMinimum_Scalar);
  ImplStable<OpName::kForeachMinimum_ScalarList>(m,
                                                 AtenForeachMinimum_ScalarList);
  ImplStable<OpName::kForeachMulList>(m, AtenForeachMulList);
  ImplStable<OpName::kForeachMulScalar>(m, AtenForeachMulScalar);
  ImplStable<OpName::kForeachMulScalarList>(m, AtenForeachMulScalarList);
  ImplStable<OpName::kForeachMulTensor>(m, AtenForeachMulTensor);
  ImplStable<OpName::kForeachMul_List>(m, AtenForeachMul_List);
  ImplStable<OpName::kForeachMul_Scalar>(m, AtenForeachMul_Scalar);
  ImplStable<OpName::kForeachMul_ScalarList>(m, AtenForeachMul_ScalarList);
  ImplStable<OpName::kForeachMul_Tensor>(m, AtenForeachMul_Tensor);
  ImplStable<OpName::kForeachNeg>(m, AtenForeachNeg);
  ImplStable<OpName::kForeachNeg_>(m, AtenForeachNeg_);
  ImplStable<OpName::kForeachNormScalar>(m, AtenForeachNormScalar);
  ImplStable<OpName::kForeachPowList>(m, AtenForeachPowList);
  ImplStable<OpName::kForeachPowScalar>(m, AtenForeachPowScalar);
  ImplStable<OpName::kForeachPowScalarAndTensor>(m,
                                                 AtenForeachPowScalarAndTensor);
  ImplStable<OpName::kForeachPowScalarList>(m, AtenForeachPowScalarList);
  ImplStable<OpName::kForeachPow_List>(m, AtenForeachPow_List);
  ImplStable<OpName::kForeachPow_Scalar>(m, AtenForeachPow_Scalar);
  ImplStable<OpName::kForeachPow_ScalarList>(m, AtenForeachPow_ScalarList);
  ImplStable<OpName::kForeachReciprocal>(m, AtenForeachReciprocal);
  ImplStable<OpName::kForeachReciprocal_>(m, AtenForeachReciprocal_);
  ImplStable<OpName::kForeachRound>(m, AtenForeachRound);
  ImplStable<OpName::kForeachRound_>(m, AtenForeachRound_);
  ImplStable<OpName::kForeachRsqrt>(m, AtenForeachRsqrt);
  ImplStable<OpName::kForeachRsqrt_>(m, AtenForeachRsqrt_);
  ImplStable<OpName::kForeachSigmoid>(m, AtenForeachSigmoid);
  ImplStable<OpName::kForeachSigmoid_>(m, AtenForeachSigmoid_);
  ImplStable<OpName::kForeachSign>(m, AtenForeachSign);
  ImplStable<OpName::kForeachSign_>(m, AtenForeachSign_);
  ImplStable<OpName::kForeachSin>(m, AtenForeachSin);
  ImplStable<OpName::kForeachSin_>(m, AtenForeachSin_);
  ImplStable<OpName::kForeachSinh>(m, AtenForeachSinh);
  ImplStable<OpName::kForeachSinh_>(m, AtenForeachSinh_);
  ImplStable<OpName::kForeachSqrt>(m, AtenForeachSqrt);
  ImplStable<OpName::kForeachSqrt_>(m, AtenForeachSqrt_);
  ImplStable<OpName::kForeachSubList>(m, AtenForeachSubList);
  ImplStable<OpName::kForeachSubScalar>(m, AtenForeachSubScalar);
  ImplStable<OpName::kForeachSubScalarList>(m, AtenForeachSubScalarList);
  ImplStable<OpName::kForeachSub_List>(m, AtenForeachSub_List);
  ImplStable<OpName::kForeachSub_Scalar>(m, AtenForeachSub_Scalar);
  ImplStable<OpName::kForeachSub_ScalarList>(m, AtenForeachSub_ScalarList);
  ImplStable<OpName::kForeachTan>(m, AtenForeachTan);
  ImplStable<OpName::kForeachTan_>(m, AtenForeachTan_);
  ImplStable<OpName::kForeachTanh>(m, AtenForeachTanh);
  ImplStable<OpName::kForeachTanh_>(m, AtenForeachTanh_);
  ImplStable<OpName::kForeachTrunc>(m, AtenForeachTrunc);
  ImplStable<OpName::kForeachTrunc_>(m, AtenForeachTrunc_);
  ImplStable<OpName::kForeachZero_>(m, AtenForeachZero_);
  ImplStable<OpName::kFracOut>(m, AtenFracOut);
  ImplStable<OpName::kFull>(m, AtenFull);
  ImplStable<OpName::kFullLike>(m, AtenFullLike);
  ImplStable<OpName::kFusedAdagrad>(m, AtenFusedAdagrad);
  ImplStable<OpName::kFusedAdagradTensorLr>(m, AtenFusedAdagradTensorLr);
  ImplStable<OpName::kFusedAdam>(m, AtenFusedAdam);
  ImplStable<OpName::kFusedAdamTensorLr>(m, AtenFusedAdamTensorLr);
  ImplStable<OpName::kFusedAdamw>(m, AtenFusedAdamw);
  ImplStable<OpName::kFusedAdamwTensorLr>(m, AtenFusedAdamwTensorLr);
  ImplStable<OpName::kFusedDropout>(m, AtenFusedDropout);
  ImplStable<OpName::kFusedMovingAvgObsFqHelper>(m, FusedMovingAvgObsFqHelper);
  ImplStable<OpName::kFusedRmsNorm>(m, AtenFusedRmsNorm);
  ImplStable<OpName::kFusedRmsNormBackward>(m, AtenFusedRmsNormBackward);
  ImplStable<OpName::kFusedSdpChoice>(m, AtenFusedSdpChoice);
  ImplStable<OpName::kFusedSgd>(m, AtenFusedSgd);
  ImplStable<OpName::kFusedSgdTensorLr>(m, AtenFusedSgdTensorLr);
  ImplStable<OpName::kGather>(m, AtenGather);
  ImplStable<OpName::kGatherOut>(m, AtenGatherOut);
  ImplStable<OpName::kGcdOut>(m, AtenGcdOut);
  ImplStable<OpName::kGeScalarOut>(m, AtenGeScalarOut);
  ImplStable<OpName::kGeTensorOut>(m, AtenGeTensorOut);
  ImplStable<OpName::kGelu>(m, AtenGelu);
  ImplStable<OpName::kGeluBackwardGradInput>(m, AtenGeluBackwardGradInput);
  ImplStable<OpName::kGeluOut>(m, AtenGeluOut);
  ImplStable<OpName::kGeqrf>(m, AtenGeqrf);
  ImplStable<OpName::kGeqrfA>(m, AtenGeqrfA);
  ImplStable<OpName::kGluBackward>(m, AtenGluBackward);
  ImplStable<OpName::kGluBackwardGradInput>(m, AtenGluBackwardGradInput);
  ImplStable<OpName::kGluOut>(m, AtenGluOut);
  ImplStable<OpName::kGridSampler2d>(m, AtenGridSampler2d);
  ImplStable<OpName::kGridSampler2dBackward>(m, AtenGridSampler2dBackward);
  ImplStable<OpName::kGridSampler3d>(m, AtenGridSampler3d);
  ImplStable<OpName::kGridSampler3dBackward>(m, AtenGridSampler3dBackward);
  ImplStable<OpName::kGroupedMm>(m, AtenGroupedMm);
  ImplStable<OpName::kGruInput>(m, AtenGruInput);
  ImplStable<OpName::kGtScalarOut>(m, AtenGtScalarOut);
  ImplStable<OpName::kGtTensorOut>(m, AtenGtTensorOut);
  ImplStable<OpName::kHardshrinkBackwardGradInput>(
      m, AtenHardshrinkBackwardGradInput);
  ImplStable<OpName::kHardshrinkOut>(m, AtenHardshrinkOut);
  ImplStable<OpName::kHardsigmoidBackwardGradInput>(
      m, AtenHardsigmoidBackwardGradInput);
  ImplStable<OpName::kHardsigmoidOut>(m, AtenHardsigmoidOut);
  ImplStable<OpName::kHardswish>(m, AtenHardswish);
  ImplStable<OpName::kHardswishBackward>(m, AtenHardswishBackward);
  ImplStable<OpName::kHardswishOut>(m, AtenHardswishOut);
  ImplStable<OpName::kHardswish_>(m, AtenHardswish_);
  ImplStable<OpName::kHardtanh>(m, AtenHardtanh);
  ImplStable<OpName::kHardtanhBackward>(m, AtenHardtanhBackward);
  ImplStable<OpName::kHardtanhBackwardGradInput>(m,
                                                 AtenHardtanhBackwardGradInput);
  ImplStable<OpName::kHardtanhOut>(m, AtenHardtanhOut);
  ImplStable<OpName::kHardtanh_>(m, AtenHardtanh_);
  ImplStable<OpName::kHasCompatibleShallowCopyType>(
      m, AtenHasCompatibleShallowCopyType);
  ImplStable<OpName::kHistc>(m, AtenHistc);
  ImplStable<OpName::kHistcOut>(m, AtenHistcOut);
  ImplStable<OpName::kIlshiftScalar>(m, AtenIlshiftScalar);
  ImplStable<OpName::kIlshiftTensor>(m, AtenIlshiftTensor);
  ImplStable<OpName::kIm2Col>(m, AtenIm2Col);
  ImplStable<OpName::kIm2ColOut>(m, AtenIm2ColOut);
  ImplStable<OpName::kIndexAddOut>(m, TpuAtenIndexAddOut);
  ImplStable<OpName::kIndexCopyOut>(m, AtenIndexCopyOut);
  ImplStable<OpName::kIndexFillIntScalar>(m, AtenIndexFillIntScalar_);
  ImplStable<OpName::kIndexFillIntTensor>(m, AtenIndexFillIntTensor_);
  ImplStable<OpName::kIndexPutImpl_>(m, TpuAtenIndexPutImpl_);
  ImplStable<OpName::kIndexReduceOut>(m, TpuAtenIndexReduceOut);
  ImplStable<OpName::kIndexSelect>(m, TpuAtenIndexSelect);
  ImplStable<OpName::kIndexSelectOut>(m, TpuAtenIndexSelectOut);
  ImplStable<OpName::kIndexTensorOut>(m, AtenIndexTensorOut);
  ImplStable<OpName::kIntMm>(m, AtenIntMm);
  ImplStable<OpName::kIntMmOut>(m, AtenIntMmOut);
  ImplStable<OpName::kIrshiftScalar>(m, AtenIrshiftScalar);
  ImplStable<OpName::kIrshiftTensor>(m, AtenIrshiftTensor);
  ImplStable<OpName::kIsInScalarTensorOut>(m, AtenIsInScalarTensorOut);
  ImplStable<OpName::kIsInTensorScalarOut>(m, AtenIsInTensorScalarOut);
  ImplStable<OpName::kIsInTensorTensorOut>(m, AtenIsInTensorTensorOut);
  ImplStable<OpName::kIsNan>(m, AtenIsNan);
  ImplStable<OpName::kIsNegInfOut>(m, AtenIsNegInfOut);
  ImplStable<OpName::kIsPosInfOut>(m, AtenIsPosInfOut);
  ImplStable<OpName::kJaggedToPaddedDenseForward>(
      m, AtenJaggedToPaddedDenseForward);
  ImplStable<OpName::kLcmOut>(m, AtenLcmOut);
  ImplStable<OpName::kLdexpOut>(m, AtenLdexpOut);
  ImplStable<OpName::kLdexpTensor>(m, AtenLdexpTensor);
  ImplStable<OpName::kLdexp_>(m, AtenLdexp_);
  ImplStable<OpName::kLeScalarOut>(m, AtenLeScalarOut);
  ImplStable<OpName::kLeTensorOut>(m, AtenLeTensorOut);
  ImplStable<OpName::kLeakyReluBackward>(m, AtenLeakyReluBackwardGradInput);
  ImplStable<OpName::kLeakyReluOut>(m, AtenLeakyReluOut);
  ImplStable<OpName::kLerpScalarOut>(m, AtenLerpScalarOut);
  ImplStable<OpName::kLerpTensorOut>(m, AtenLerpTensorOut);
  ImplStable<OpName::kLgammaOut>(m, AtenLgammaOut);
  ImplStable<OpName::kLinalgCholeskyExL>(m, AtenLinalgCholeskyExL);
  ImplStable<OpName::kLinalgCrossOut>(m, AtenLinalgCrossOut);
  ImplStable<OpName::kLinalgEighEigenvalues>(m, AtenLinalgEighEigenvalues);
  ImplStable<OpName::kLinalgInvExInverse>(m, AtenLinalgInvExInverse);
  ImplStable<OpName::kLinalgLuFactorExOut>(m, AtenLinalgLuFactorExOut);
  ImplStable<OpName::kLinalgLuOut>(m, AtenLinalgLuOut);
  ImplStable<OpName::kLinalgLuSolveOut>(m, AtenLinalgLuSolveOut);
  ImplStable<OpName::kLinalgQrOut>(m, AtenLinalgQrOut);
  ImplStable<OpName::kLinalgSolveExOut>(m, AtenLinalgSolveExOut);
  ImplStable<OpName::kLinalgSolveTriangular>(m, AtenLinalgSolveTriangular);
  ImplStable<OpName::kLinalgSolveTriangularOut>(m,
                                                AtenLinalgSolveTriangularOut);
  ImplStable<OpName::kLinalgSvd>(m, AtenLinalgSvd);
  ImplStable<OpName::kLinalgSvdU>(m, AtenLinalgSvdU);
  ImplStable<OpName::kLinalgVectorNormOut>(m, AtenLinalgVectorNormOut);
  ImplStable<OpName::kLinear>(m, AtenLinear);
  ImplStable<OpName::kLinearBackward>(m, AtenLinearBackward);
  ImplStable<OpName::kLinearOut>(m, AtenLinearOut);
  ImplStable<OpName::kLinspaceOut>(m, AtenLinspaceOut);
  ImplStable<OpName::kLocalScalarDense>(m, AtenLocalScalarDense);
  ImplStable<OpName::kLog10Out>(m, AtenLog10Out);
  ImplStable<OpName::kLog1pOut>(m, AtenLog1pOut);
  ImplStable<OpName::kLog2Out>(m, AtenLog2Out);
  ImplStable<OpName::kLogOut>(m, AtenLogOut);
  ImplStable<OpName::kLogSigmoidBackward>(m, AtenLogSigmoidBackward);
  ImplStable<OpName::kLogSigmoidBackwardGradInput>(
      m, AtenLogSigmoidBackwardGradInput);
  ImplStable<OpName::kLogSigmoidForward>(m, AtenLogSigmoidForward);
  ImplStable<OpName::kLogSigmoidForwardOut>(m, AtenLogSigmoidForwardOut);
  ImplStable<OpName::kLogSoftmaxBackwardDataOut>(m,
                                                 AtenLogSoftmaxBackwardDataOut);
  ImplStable<OpName::kLogSoftmaxOut>(m, AtenLogSoftmaxOut);
  ImplStable<OpName::kLogaddexpOut>(m, AtenLogaddexpOut);
  ImplStable<OpName::kLogcumsumexp>(m, AtenLogcumsumexp);
  ImplStable<OpName::kLogcumsumexpOut>(m, AtenLogcumsumexpOut);
  ImplStable<OpName::kLogicalAndOut>(m, AtenLogicalAndOut);
  ImplStable<OpName::kLogicalNotOut>(m, AtenLogicalNotOut);
  ImplStable<OpName::kLogicalOrOut>(m, AtenLogicalOrOut);
  ImplStable<OpName::kLogicalXorOut>(m, AtenLogicalXorOut);
  ImplStable<OpName::kLogit>(m, AtenLogit);
  ImplStable<OpName::kLogitBackwardGradInput>(m, AtenLogitBackwardGradInput);
  ImplStable<OpName::kLogitOut>(m, AtenLogitOut);
  ImplStable<OpName::kLogit_>(m, AtenLogit_);
  ImplStable<OpName::kLogspaceOut>(m, AtenLogspaceOut);
  ImplStable<OpName::kLshiftScalar>(m, AtenLshiftScalar);
  ImplStable<OpName::kLshiftTensor>(m, AtenLshiftTensor);
  ImplStable<OpName::kLstmInput>(m, AtenLstmInput);
  ImplStable<OpName::kLtScalarOut>(m, AtenLtScalarOut);
  ImplStable<OpName::kLtTensorOut>(m, AtenLtTensorOut);
  ImplStable<OpName::kLuUnpackOut>(m, AtenLuUnpackOut);
  ImplStable<OpName::kMaskedFillScalar>(m, AtenMaskedFillScalar);
  ImplStable<OpName::kMaskedFillTensor>(m, AtenMaskedFillTensor);
  ImplStable<OpName::kMaskedFill_Scalar>(m, AtenMaskedFill_Scalar);
  ImplStable<OpName::kMaskedFill_Tensor>(m, AtenMaskedFill_Tensor);
  ImplStable<OpName::kMaskedScale>(m, AtenMaskedScale);
  ImplStable<OpName::kMaskedScatter_>(m, AtenMaskedScatter_);
  ImplStable<OpName::kMaskedSelect>(m, AtenMaskedSelect);
  ImplStable<OpName::kMaskedSelectOut>(m, AtenMaskedSelectOut);
  ImplStable<OpName::kMaskedSoftmax>(m, AtenMaskedSoftmax);
  ImplStable<OpName::kMaskedSoftmaxBackward>(m, AtenMaskedSoftmaxBackward);
  ImplStable<OpName::kMaskedSoftmaxBackwardOut>(m,
                                                AtenMaskedSoftmaxBackwardOut);
  ImplStable<OpName::kMaskedSoftmaxOut>(m, AtenMaskedSoftmaxOut);
  ImplStable<OpName::kMax>(m, AtenMax);
  ImplStable<OpName::kMaxDimMax>(m, AtenMaxDimMax);
  ImplStable<OpName::kMaxPool2dWithIndicesBackwardGradInput>(
      m, AtenMaxPool2dWithIndicesBackwardGradInput);
  ImplStable<OpName::kMaxPool2dWithIndicesOut>(m, AtenMaxPool2dWithIndicesOut);
  ImplStable<OpName::kMaxPool3dWithIndices>(m, AtenMaxPool3dWithIndices);
  ImplStable<OpName::kMaxPool3dWithIndicesBackward>(
      m, AtenMaxPool3dWithIndicesBackward);
  ImplStable<OpName::kMaxPool3dWithIndicesBackwardGradInput>(
      m, AtenMaxPool3dWithIndicesBackwardGradInput);
  ImplStable<OpName::kMaxPool3dWithIndicesOut>(m, AtenMaxPool3dWithIndicesOut);
  ImplStable<OpName::kMaxUnaryOut>(m, AtenMaxUnaryOut);
  ImplStable<OpName::kMaxUnpool2d>(m, AtenMaxUnpool2d);
  ImplStable<OpName::kMaxUnpool2dOut>(m, AtenMaxUnpool2dOut);
  ImplStable<OpName::kMaxUnpool3d>(m, AtenMaxUnpool3d);
  ImplStable<OpName::kMaxUnpool3dOut>(m, AtenMaxUnpool3dOut);
  ImplStable<OpName::kMaximumOut>(m, AtenMaximumOut);
  ImplStable<OpName::kMeanOut>(m, AtenMeanOut);
  ImplStable<OpName::kMedian>(m, AtenMedian);
  ImplStable<OpName::kMedianDimValues>(m, AtenMedianDimValues);
  ImplStable<OpName::kMin>(m, AtenMin);
  ImplStable<OpName::kMinDimMin>(m, AtenMinDimMin);
  ImplStable<OpName::kMinUnaryOut>(m, AtenMinUnaryOut);
  ImplStable<OpName::kMinimumOut>(m, AtenMinimumOut);
  ImplStable<OpName::kMmDtype>(m, AtenMmDtype);
  ImplStable<OpName::kMmDtypeOut>(m, AtenMmDtypeOut);
  ImplStable<OpName::kMmOut>(m, AtenMmOut);
  ImplStable<OpName::kMseLossBackward>(m, AtenMseLossBackward);
  ImplStable<OpName::kMseLossBackwardGradInput>(m,
                                                AtenMseLossBackwardGradInput);
  ImplStable<OpName::kMseLossOut>(m, AtenMseLossOut);
  ImplStable<OpName::kMulOut>(m, AtenMulOut);
  ImplStable<OpName::kMultinomial>(m, AtenMultinomial);
  ImplStable<OpName::kMultinomialOut>(m, AtenMultinomialOut);
  ImplStable<OpName::kNanToNumOut>(m, AtenNanToNumOut);
  ImplStable<OpName::kNativeBatchNorm>(m, AtenNativeBatchNorm);
  ImplStable<OpName::kNativeBatchNormBackward>(m, AtenNativeBatchNormBackward);
  ImplStable<OpName::kNativeBatchNormLegit>(m, AtenNativeBatchNormLegit);
  ImplStable<OpName::kNativeBatchNormLegitNoStats>(
      m, AtenNativeBatchNormLegitNoStats);
  ImplStable<OpName::kNativeBatchNormLegitNoStatsOut>(
      m, AtenNativeBatchNormLegitNoStatsOut);
  ImplStable<OpName::kNativeBatchNormLegitOut>(m, AtenNativeBatchNormLegitOut);
  ImplStable<OpName::kNativeBatchNormOut>(m, AtenNativeBatchNormOut);
  ImplStable<OpName::kNativeDropout>(m, AtenDropout);
  ImplStable<OpName::kNativeDropoutBackward>(m, AtenNativeDropoutBackward);
  ImplStable<OpName::kNativeGroupNormBackward>(m, AtenNativeGroupNormBackward);
  ImplStable<OpName::kNativeLayerNorm>(m, AtenNativeLayerNorm);
  ImplStable<OpName::kNativeLayerNormBackward>(m, AtenLayerNormBackward);
  ImplStable<OpName::kNativeMultiHeadAttention>(m,
                                                AtenNativeMultiHeadAttention);
  ImplStable<OpName::kNativeNorm>(m, AtenNativeNormScalar);
  ImplStable<OpName::kNativeNormScalarOptDimDtype>(
      m, AtenNativeNormScalarOptDimDtype);
  ImplStable<OpName::kNeScalarOut>(m, AtenNeScalarOut);
  ImplStable<OpName::kNeTensorOut>(m, AtenNeTensorOut);
  ImplStable<OpName::kNegOut>(m, AtenNegOut);
  ImplStable<OpName::kNestedFromPaddedTensor>(m, AtenNestedFromPaddedTensor);
  ImplStable<OpName::kNestedGetJaggedDummy>(m, AtenNestedGetJaggedDummy);
  ImplStable<OpName::kNestedGetLengths>(m, AtenNestedGetLengths);
  ImplStable<OpName::kNestedGetMaxSeqlen>(m, AtenNestedGetMaxSeqlen);
  ImplStable<OpName::kNestedGetMinSeqlen>(m, AtenNestedGetMinSeqlen);
  ImplStable<OpName::kNestedGetOffsets>(m, AtenNestedGetOffsets);
  ImplStable<OpName::kNestedGetRaggedIdx>(m, AtenNestedGetRaggedIdx);
  ImplStable<OpName::kNestedGetValues>(m, AtenNestedGetValues);
  ImplStable<OpName::kNestedViewFromJagged>(m, AtenNestedViewFromJagged);
  ImplStable<OpName::kNewFull>(m, AtenNewFull);
  ImplStable<OpName::kNewOnes>(m, AtenNewOnes);
  ImplStable<OpName::kNewZeros>(m, AtenNewZeros);
  ImplStable<OpName::kNllLoss2dBackward>(m, AtenNllLoss2dBackward);
  ImplStable<OpName::kNllLoss2dBackwardGradInput>(
      m, AtenNllLoss2dBackwardGradInput);
  ImplStable<OpName::kNllLoss2dForward>(m, AtenNllLoss2dForward);
  ImplStable<OpName::kNllLoss2dForwardOut>(m, AtenNllLoss2dForwardOut);
  ImplStable<OpName::kNllLossBackwardGradInput>(m,
                                                AtenNllLossBackwardGradInput);
  ImplStable<OpName::kNllLossForwardOut>(m, AtenNllLossForwardOut);
  ImplStable<OpName::kNllLossNd>(m, AtenNllLossNd);
  ImplStable<OpName::kNonzero>(m, AtenNonzero);
  ImplStable<OpName::kNonzeroOut>(m, AtenNonzeroOut);
  ImplStable<OpName::kNonzeroStatic>(m, AtenNonzeroStatic);
  ImplStable<OpName::kNonzeroStaticOut>(m, AtenNonzeroStaticOut);
  ImplStable<OpName::kNormDtypeOut>(m, AtenNormDtypeOut);
  ImplStable<OpName::kNormOut>(m, AtenNormOut);
  ImplStable<OpName::kNormalFloatTensor>(m, AtenNormalFloatTensor);
  ImplStable<OpName::kNormalFloatTensorOut>(m, AtenNormalFloatTensorOut);
  ImplStable<OpName::kNormalTensorFloat>(m, AtenNormalTensorFloat);
  ImplStable<OpName::kNormalTensorFloatOut>(m, AtenNormalTensorFloatOut);
  ImplStable<OpName::kNormalTensorTensor>(m, AtenNormalTensorTensor);
  ImplStable<OpName::kNormalTensorTensorOut>(m, AtenNormalTensorTensorOut);
  ImplStable<OpName::kNormal_>(m, AtenNormal_);
  ImplStable<OpName::kOnes>(m, AtenOnes);
  ImplStable<OpName::kOnesLike>(m, AtenOnesLike);
  ImplStable<OpName::kPaddedDenseToJaggedForward>(
      m, AtenPaddedDenseToJaggedForward);
  ImplStable<OpName::kPdistBackward>(m, AtenPdistBackward);
  ImplStable<OpName::kPdistForward>(m, AtenPdistForward);
  ImplStable<OpName::kPolarOut>(m, AtenPolarOut);
  ImplStable<OpName::kPolygammaOut>(m, AtenPolygammaOut);
  ImplStable<OpName::kPowScalarOut>(m, AtenPowScalarOut);
  ImplStable<OpName::kPowTensorScalarOut>(m, AtenPowTensorScalarOut);
  ImplStable<OpName::kPowTensorTensorOut>(m, AtenPowTensorTensorOut);
  ImplStable<OpName::kPreluKernel>(m, AtenPreluKernel);
  ImplStable<OpName::kPreluKernelBackward>(m, AtenPreluKernelBackward);
  ImplStable<OpName::kProd>(m, AtenProd);
  ImplStable<OpName::kProdDimOut>(m, AtenProdDimOut);
  ImplStable<OpName::kPut_>(m, AtenPut_);
  ImplStable<OpName::kRandom_>(m, AtenRandom_);
  ImplStable<OpName::kRandom_From>(m, AtenRandom_From);
  ImplStable<OpName::kRandom_To>(m, AtenRandom_To);
  ImplStable<OpName::kRandpermGeneratorOut>(m, AtenRandpermGeneratorOut);
  ImplStable<OpName::kReciprocalOut>(m, AtenReciprocalOut);
  ImplStable<OpName::kRecordStream>(m, AtenRecordStream);
  ImplStable<OpName::kReflectionPad1dBackwardGradInput>(
      m, AtenReflectionPad1dBackwardGradInput);
  ImplStable<OpName::kReflectionPad1dOut>(m, AtenReflectionPad1dOut);
  ImplStable<OpName::kReflectionPad2d>(m, AtenReflectionPad2d);
  ImplStable<OpName::kReflectionPad2dBackward>(m, AtenReflectionPad2dBackward);
  ImplStable<OpName::kReflectionPad2dBackwardGradInput>(
      m, AtenReflectionPad2dBackwardGradInput);
  ImplStable<OpName::kReflectionPad2dOut>(m, AtenReflectionPad2dOut);
  ImplStable<OpName::kReflectionPad3dBackwardGradInput>(
      m, AtenReflectionPad3dBackwardGradInput);
  ImplStable<OpName::kReflectionPad3dOut>(m, AtenReflectionPad3dOut);
  ImplStable<OpName::kRelu>(m, AtenRelu);
  ImplStable<OpName::kRelu_>(m, AtenRelu_);
  ImplStable<OpName::kRemainderScalarTensor>(m, AtenRemainderScalarTensor);
  ImplStable<OpName::kRemainderTensorOut>(m, AtenRemainderTensorOut);
  ImplStable<OpName::kRepeatInterleaveSelfInt>(m, AtenRepeatInterleaveSelfInt);
  ImplStable<OpName::kRepeatInterleaveSelfTensor>(m, AtenRepeatInterleave);
  ImplStable<OpName::kRepeatInterleaveTensor>(m, AtenRepeatInterleaveTensor);
  ImplStable<OpName::kRepeatInterleaveTensorOut>(m,
                                                 AtenRepeatInterleaveTensorOut);
  ImplStable<OpName::kReplicationPad1dBackwardGradInput>(
      m, AtenReplicationPad1dBackwardGradInput);
  ImplStable<OpName::kReplicationPad1dOut>(m, AtenReplicationPad1dOut);
  ImplStable<OpName::kReplicationPad2dBackward>(m,
                                                AtenReplicationPad2dBackward);
  ImplStable<OpName::kReplicationPad2dBackwardGradInput>(
      m, AtenReplicationPad2dBackwardGradInput);
  ImplStable<OpName::kReplicationPad2dOut>(m, AtenReplicationPad2dOut);
  ImplStable<OpName::kReplicationPad3dBackward>(m,
                                                AtenReplicationPad3dBackward);
  ImplStable<OpName::kReplicationPad3dBackwardGradInput>(
      m, AtenReplicationPad3dBackwardGradInput);
  ImplStable<OpName::kReplicationPad3dOut>(m, AtenReplicationPad3dOut);
  ImplStable<OpName::kReshapeAlias>(m, AtenReshapeAlias);
  ImplStable<OpName::kResize_>(m, AtenResize_);
  ImplStable<OpName::kRmsNorm>(m, AtenRmsNorm);
  ImplStable<OpName::kRoll>(m, AtenRoll);
  ImplStable<OpName::kRoundDecimalsOut>(m, AtenRoundDecimalsOut);
  ImplStable<OpName::kRoundOut>(m, AtenRoundOut);
  ImplStable<OpName::kRshiftScalar>(m, AtenRshiftScalar);
  ImplStable<OpName::kRshiftTensor>(m, AtenRshiftTensor);
  ImplStable<OpName::kRsqrtOut>(m, AtenRsqrtOut);
  ImplStable<OpName::kRsubTensor>(m, AtenRsubTensor);
  ImplStable<OpName::kScaledDotProductFlashAttention>(
      m, AtenScaledDotProductFlashAttention);
  ImplStable<OpName::kScaledDotProductFlashAttentionBackward>(
      m, AtenScaledDotProductFlashAttentionBackward);
  ImplStable<OpName::kScaledDotProductFusedAttentionOverrideable>(
      m, AtenScaledDotProductFusedAttentionOverrideable);
  ImplStable<OpName::kScaledDotProductFusedAttentionOverrideableBackward>(
      m, AtenScaledDotProductFusedAttentionOverrideableBackward);
  ImplStable<OpName::kScaledGroupedMm>(m, AtenScaledGroupedMm);
  ImplStable<OpName::kScaledGroupedMmV2>(m, AtenScaledGroupedMmV2);
  ImplStable<OpName::kScaledMm>(m, AtenScaledMm);
  ImplStable<OpName::kScaledMmOut>(m, AtenScaledMmOut);
  ImplStable<OpName::kScaledMmV2>(m, AtenScaledMmV2);
  ImplStable<OpName::kScaledMmV2Out>(m, AtenScaledMmV2Out);
  ImplStable<OpName::kScatterAddOut>(m, AtenScatterAddOut);
  ImplStable<OpName::kScatterReduceOut>(m, AtenScatterReduceOut);
  ImplStable<OpName::kScatterReduceTwoOut>(m, AtenScatterReduceTwoOut);
  ImplStable<OpName::kScatterSrcOut>(m, AtenScatterSrcOut);
  ImplStable<OpName::kScatterValueOut>(m, AtenScatterValueOut);
  ImplStable<OpName::kScatterValueReduceOut>(m, AtenScatterValueReduceOut);
  ImplStable<OpName::kSearchsortedScalar>(m, AtenSearchsortedScalar);
  ImplStable<OpName::kSearchsortedScalarOut>(m, AtenSearchsortedScalarOut);
  ImplStable<OpName::kSearchsortedTensor>(m, AtenSearchsortedTensor);
  ImplStable<OpName::kSearchsortedTensorOut>(m, AtenSearchsortedTensorOut);
  ImplStable<OpName::kSegmentReduce>(m, AtenSegmentReduce);
  ImplStable<OpName::kSelectBackward>(m, AtenSelectBackward);
  ImplStable<OpName::kSelectScatter>(m, AtenSelectScatter);
  ImplStable<OpName::kSelectScatterOut>(m, AtenSelectScatterOut);
  ImplStable<OpName::kSet_>(m, AtenSet_);
  ImplStable<OpName::kSet_SourceStorage>(m, AtenSet_SourceStorage);
  ImplStable<OpName::kSet_SourceStorageOffset>(m, AtenSet_SourceStorageOffset);
  ImplStable<OpName::kSet_SourceTensor>(m, AtenSet_SourceTensor);
  ImplStable<OpName::kSgnOut>(m, AtenSgnOut);
  ImplStable<OpName::kSigmoidBackwardGradInput>(m,
                                                AtenSigmoidBackwardGradInput);
  ImplStable<OpName::kSigmoidOut>(m, AtenSigmoidOut);
  ImplStable<OpName::kSignOut>(m, AtenSignOut);
  ImplStable<OpName::kSignbitOut>(m, AtenSignbitOut);
  ImplStable<OpName::kSiluBackward>(m, AtenSiluBackward);
  ImplStable<OpName::kSiluBackwardGradInput>(m, AtenSiluBackwardGradInput);
  ImplStable<OpName::kSiluOut>(m, AtenSiluOut);
  ImplStable<OpName::kSinOut>(m, AtenSinOut);
  ImplStable<OpName::kSinhOut>(m, AtenSinhOut);
  ImplStable<OpName::kSliceBackward>(m, AtenSliceBackward);
  ImplStable<OpName::kSliceScatter>(m, AtenSliceScatter);
  ImplStable<OpName::kSliceScatterOut>(m, AtenSliceScatterOut);
  ImplStable<OpName::kSoftmaxBackwardDataOut>(m, AtenSoftmaxBackwardDataOut);
  ImplStable<OpName::kSoftmaxOut>(m, AtenSoftmaxOut);
  ImplStable<OpName::kSoftplusBackwardGradInput>(m,
                                                 AtenSoftplusBackwardGradInput);
  ImplStable<OpName::kSoftplusOut>(m, AtenSoftplusOut);
  ImplStable<OpName::kSoftshrinkBackwardGradInput>(
      m, AtenSoftshrinkBackwardGradInput);
  ImplStable<OpName::kSoftshrinkOut>(m, AtenSoftshrinkOut);
  ImplStable<OpName::kSortValuesStable>(m, AtenSortValuesStable);
  ImplStable<OpName::kSplitWithSizesCopyOut>(m, AtenSplitWithSizesCopyOut);
  ImplStable<OpName::kSqrtOut>(m, AtenSqrtOut);
  ImplStable<OpName::kStack>(m, AtenStack);
  ImplStable<OpName::kStackOut>(m, AtenStackOut);
  ImplStable<OpName::kStdCorrection>(m, AtenStd);
  ImplStable<OpName::kStdCorrectionOut>(m, AtenStdOut);
  ImplStable<OpName::kSubOut>(m, AtenSubOut);
  ImplStable<OpName::kSumIntListOut>(m, AtenSumIntListOut);
  ImplStable<OpName::kTake>(m, AtenTake);
  ImplStable<OpName::kTakeOut>(m, AtenTakeOut);
  ImplStable<OpName::kTanOut>(m, AtenTanOut);
  ImplStable<OpName::kTanhBackwardGradInput>(m, AtenTanhBackwardGradInput);
  ImplStable<OpName::kTanhOut>(m, AtenTanhOut);
  ImplStable<OpName::kThnnFusedGruCell>(m, AtenThnnFusedGruCell);
  ImplStable<OpName::kThnnFusedGruCellBackward>(m,
                                                AtenThnnFusedGruCellBackward);
  ImplStable<OpName::kThnnFusedGruCellOut>(m, AtenThnnFusedGruCellOut);
  ImplStable<OpName::kThnnFusedLstmCell>(m, AtenThnnFusedLstmCell);
  ImplStable<OpName::kThnnFusedLstmCellBackwardImpl>(
      m, AtenThnnFusedLstmCellBackwardImpl);
  ImplStable<OpName::kThnnFusedLstmCellOut>(m, AtenThnnFusedLstmCellOut);
  ImplStable<OpName::kThresholdBackwardGradInput>(
      m, AtenThresholdBackwardGradInput);
  ImplStable<OpName::kThresholdOut>(m, AtenThresholdOut);
  ImplStable<OpName::kToCopy>(m, AtenToCopy);
  ImplStable<OpName::kTopkValues>(m, AtenTopKValues);
  ImplStable<OpName::kTransformerEncoderLayerFwd>(
      m, AtenTransformerEncoderLayerFwd);
  ImplStable<OpName::kTrilIndices>(m, AtenTrilIndices);
  ImplStable<OpName::kTrilOut>(m, AtenTrilOut);
  ImplStable<OpName::kTriuOut>(m, AtenTriuOut);
  ImplStable<OpName::kTruncOut>(m, AtenTruncOut);
  ImplStable<OpName::kUnfold>(m, AtenUnfold);
  ImplStable<OpName::kUnfoldBackward>(m, AtenUnfoldBackward);
  ImplStable<OpName::kUniform_>(m, AtenUniform_);
  ImplStable<OpName::kUnique2>(m, AtenUnique2);
  ImplStable<OpName::kUniqueConsecutive>(m, AtenUniqueConsecutive);
  ImplStable<OpName::kUniqueDim>(m, AtenUniqueDim);
  ImplStable<OpName::kUniqueDimConsecutive>(m, AtenUniqueDimConsecutive);
  ImplStable<OpName::kUpsampleBicubic2dAaOut>(m, AtenUpsampleBicubic2dAaOut);
  ImplStable<OpName::kUpsampleBicubic2dBackwardGradInput>(
      m, AtenUpsampleBicubic2dBackwardGradInput);
  ImplStable<OpName::kUpsampleBicubic2dOut>(m, AtenUpsampleBicubic2dOut);
  ImplStable<OpName::kUpsampleBilinear2dAaOut>(m, AtenUpsampleBilinear2dAaOut);
  ImplStable<OpName::kUpsampleBilinear2dBackwardGradInput>(
      m, AtenUpsampleBilinear2dBackwardGradInput);
  ImplStable<OpName::kUpsampleBilinear2dOut>(m, AtenUpsampleBilinear2dOut);
  ImplStable<OpName::kUpsampleLinear1dBackwardGradInput>(
      m, AtenUpsampleLinear1dBackwardGradInput);
  ImplStable<OpName::kUpsampleLinear1dOut>(m, AtenUpsampleLinear1dOut);
  ImplStable<OpName::kUpsampleNearest1dBackwardGradInput>(
      m, AtenUpsampleNearest1dBackwardGradInput);
  ImplStable<OpName::kUpsampleNearest1dOut>(m, AtenUpsampleNearest1dOut);
  ImplStable<OpName::kUpsampleNearest2dBackwardGradInput>(
      m, AtenUpsampleNearest2dBackwardGradInput);
  ImplStable<OpName::kUpsampleNearest2dOut>(m, AtenUpsampleNearest2dOut);
  ImplStable<OpName::kUpsampleNearest3dBackwardGradInput>(
      m, AtenUpsampleNearest3dBackwardGradInput);
  ImplStable<OpName::kUpsampleNearest3dOut>(m, AtenUpsampleNearest3dOut);
  ImplStable<OpName::kUpsampleNearestExact1dBackwardGradInput>(
      m, AtenUpsampleNearestExact1dBackwardGradInput);
  ImplStable<OpName::kUpsampleNearestExact1dOut>(m,
                                                 AtenUpsampleNearestExact1dOut);
  ImplStable<OpName::kUpsampleNearestExact2dBackwardGradInput>(
      m, AtenUpsampleNearestExact2dBackwardGradInput);
  ImplStable<OpName::kUpsampleNearestExact2dOut>(m,
                                                 AtenUpsampleNearestExact2dOut);
  ImplStable<OpName::kUpsampleNearestExact3dBackwardGradInput>(
      m, AtenUpsampleNearestExact3dBackwardGradInput);
  ImplStable<OpName::kUpsampleNearestExact3dOut>(m,
                                                 AtenUpsampleNearestExact3dOut);
  ImplStable<OpName::kVarCorrection>(m, AtenVar);
  ImplStable<OpName::kVarCorrectionOut>(m, AtenVarOut);
  ImplStable<OpName::kVarMeanCorrection>(m, AtenVarMeanCorrection);
  ImplStable<OpName::kVdot>(m, AtenVdot);
  ImplStable<OpName::kView>(m, AtenView);
  ImplStable<OpName::kViewAsComplex>(m, AtenViewAsComplex);
  ImplStable<OpName::kViewAsReal>(m, AtenViewAsReal);
  ImplStable<OpName::kWeightNormInterface>(m, AtenWeightNormInterface);
  ImplStable<OpName::kWeightNormInterfaceBackward>(
      m, AtenWeightNormInterfaceBackward);
  ImplStable<OpName::kWhereSelf>(m, AtenWhereSelf);
  ImplStable<OpName::kWhereSelfOut>(m, AtenWhereSelfOut);
  ImplStable<OpName::kXlogyOutTensor>(m, AtenXlogyOutTensor);
  ImplStable<OpName::kZero_>(m, AtenZero_);
  ImplStable<OpName::kZeros>(m, AtenZeros);
  ImplStable<OpName::kZerosLike>(m, AtenZerosLike);
  // go/keep-sorted end

  // Version-gated ATen ops (PyTorch 2.12+) live outside the keep-sorted block
  // above so `#if TT_TORCH_VERSION_GE(...)` guards stay intact.
#if TT_TORCH_VERSION_GE(2, 14)
  ImplStable<OpName::kScaledGroupedMmV2Out>(m, AtenScaledGroupedMmV2Out);
#endif  // TT_TORCH_VERSION_GE(2, 14)
#if TT_TORCH_VERSION_GE(2, 16)
  // go/keep-sorted start
  ImplStable<OpName::kQuantizeTensor>(m, AtenQuantizeTensor);
  ImplStable<OpName::kQuantizeTensorDual>(m, AtenQuantizeTensorDual);
  ImplStable<OpName::kScaledAddmm>(m, AtenScaledAddmm);
  ImplStable<OpName::kScaledAddmmOut>(m, AtenScaledAddmmOut);
  ImplStable<OpName::kScaledAddmm_>(m, AtenScaledAddmm_);
  // go/keep-sorted end
#endif  // TT_TORCH_VERSION_GE(2, 16)
}

// Register the cpu_fallback for missing operators. This is mostly for testing
// and debugging. This way, as least we have models running, without being
// blocked by certain missing operators. By default, the fallback is disabled.
//
// To change fallback mode the intended way, use python context manager:
// `with fallback_mode(FallbackMode.ALLOW_FALLBACK):`
//
void TpuMissingOpFallbackImpl(const c10::OperatorHandle& op,
                              torch::jit::Stack* const stack) {
  const auto& op_name = op.schema().operator_name();
  if (!IsCpuFallbackEnabled()) {
    TT_CHECK_THROW(false, error::kPythonNotImplementedError)
        << "operator '" << op_name
        << "' is not implemented for TPU. Please file a feature request";
  } else {
    ABSL_LOG(WARNING) << "operator '" << op_name
                      << "' is not implemented for TPU. Falling back to CPU";
    at::native::cpu_fallback(op, stack);
  }
}

void TpuMissingOpFallback(const c10::OperatorHandle& op,
                          torch::jit::Stack* const stack) {
  TranslateTtErrorToC10Error(TpuMissingOpFallbackImpl, op, stack);
}

// Registers a CPU-fallback for ops not supported on TPU.
TORCH_LIBRARY_IMPL(_, PrivateUse1, m) {
  m.fallback(
      torch::CppFunction::makeFromBoxedFunction<&TpuMissingOpFallback>());
}

void TpuSparseOpFallbackImpl() {
  TT_CHECK_THROW(false, error::kPythonNotImplementedError)
      << "sparse operators are not supported on TPU yet";
}

void TpuSparseOpFallback(const c10::OperatorHandle& op,
                         torch::jit::Stack* const stack) {
  RunWithApiErrorHandling(op.schema().name(), TpuSparseOpFallbackImpl);
}

// Register a fallback for SparsePrivateUse1 operators. SparsePrivateUse1 is
// currently dispatched by either using a sparse tensor type or by calling a
// operation that generates a sparse tensor. More information can be found at
// https://docs.pytorch.org/docs/2.13/sparse.html.
// Examples:
//   torch.sparse_coo_tensor(...)
//   torch.sparse.mm(...)
TORCH_LIBRARY_IMPL(_, SparsePrivateUse1, m) {
  m.fallback(torch::CppFunction::makeFromBoxedFunction<&TpuSparseOpFallback>());
}

// Defines how aten ops are dispatched to C++ functions for sparse COO TPU
// tensors (SparsePrivateUse1).
TORCH_LIBRARY_IMPL(aten, SparsePrivateUse1, m) {
  // All entries should be registered by ImplStable() as we don't want to
  // generate any warning for standard aten ops.
  // go/keep-sorted start
  ImplStable<OpName::kAddOut>(m, AtenAddOutSparse);
  ImplStable<OpName::kAddTensor>(m, AtenAddSparse);
  ImplStable<OpName::kAdd_Tensor>(m, AtenAdd_Sparse);
  ImplStable<OpName::kClone>(m, AtenCloneSparse);
  ImplStable<OpName::kCoalesce>(m, AtenCoalesceSparse);
  ImplStable<OpName::kCoalesced_>(m, AtenCoalesced_Sparse);
  ImplStable<OpName::kCopySparseToSparse_>(m, AtenCopySparseToSparse_);
  ImplStable<OpName::kCopy_>(m, AtenCopy_Sparse);
  ImplStable<OpName::kDenseDim>(m, AtenDenseDimSparse);
  ImplStable<OpName::kDimI>(m, AtenSparseDimSparse);
  ImplStable<OpName::kDimV>(m, AtenDenseDimSparse);
  ImplStable<OpName::kEmptyLike>(m, AtenEmptyLikeSparseCoo);
  ImplStable<OpName::kEmptyMemoryFormat>(m, AtenEmptySparseSymInt);
  ImplStable<OpName::kIndices>(m, AtenIndicesSparse);
  ImplStable<OpName::kIndicesInternal>(m, AtenIndicesInternalSparse);
  ImplStable<OpName::kIsCoalesced>(m, AtenIsCoalescedSparse);
  ImplStable<OpName::kMulOut>(m, AtenMulOutSparse);
  ImplStable<OpName::kMulTensor>(m, AtenMulSparse);
  ImplStable<OpName::kMul_Tensor>(m, AtenMul_Sparse);
  ImplStable<OpName::kNeg>(m, AtenNegSparse);
  ImplStable<OpName::kNegOut>(m, AtenNegOutSparse);
  ImplStable<OpName::kNeg_>(m, AtenNeg_Sparse);
  ImplStable<OpName::kNnz>(m, AtenNnzSparse);
  ImplStable<OpName::kSparseCooTensorWithDims>(m, AtenSparseCooTensorWithDims);
  ImplStable<OpName::kSparseCooTensorWithDimsAndTensors>(
      m, AtenSparseCooTensorWithDimsAndTensors);
  ImplStable<OpName::kSparseDim>(m, AtenSparseDimSparse);
  ImplStable<OpName::kSparseResizeAndClear_>(m, AtenSparseResizeAndClear_);
  ImplStable<OpName::kSparseResize_>(m, AtenSparseResize_);
  ImplStable<OpName::kSubOut>(m, AtenSubOutSparse);
  ImplStable<OpName::kSubTensor>(m, AtenSubSparse);
  ImplStable<OpName::kSub_Tensor>(m, AtenSub_Sparse);
  ImplStable<OpName::kToCopy>(m, AtenToCopySparse);
  ImplStable<OpName::kToDense>(m, AtenToDenseSparse);
  ImplStable<OpName::kValues>(m, AtenValuesSparse);
  ImplStable<OpName::kValuesInternal>(m, AtenValuesInternalSparse);
  ImplStable<OpName::kZero_>(m, AtenZero_Sparse);
  // go/keep-sorted end
}

// TODO: (b/448113143) -- Once TPU is upstreamed, remove this fallthrough
//  and add an AutogradTPU entry to VariableFallbackKernel.cpp.
TORCH_LIBRARY_IMPL(_, AutogradPrivateUse1, m) {
  m.fallback(torch::CppFunction::makeFallthrough());
}

// Registers custom autograd for TPU-supported aten ops.
TORCH_LIBRARY_IMPL(aten, AutogradPrivateUse1, m) {
  // All entries should be registered via ImplStable as we don't want to
  // generate a warning for standard aten ops.
  // go/keep-sorted start
  ImplStable<OpName::kAvgPool1d>(m, AtenAvgPool1dAutograd);
  ImplStable<OpName::kCrossEntropyLoss>(m, AtenCrossEntropyLossAutograd);
  // TODO(b/513607161): remove CtcLossPublic overrides once upstream PyTorch bug
  // is fixed.
  // Because we override the public ctc_loss in PrivateUse1, we bypass its
  // default decomposition into _ctc_loss. Since the public ctc_loss is normally
  // a composite op that relies on this decomposition for autograd, bypassing
  // it means PyTorch's autograd no longer knows how to differentiate it.
  // Therefore, we must explicitly provide this autograd override to map
  // ctc_loss to our custom forward/backward autograd implementation.
  ImplStable<OpName::kCtcLossPublic>(m, AtenCtcLossPublicAutograd);
  ImplStable<OpName::kCtcLossPublicTensor>(m, AtenCtcLossPublicTensorAutograd);
  ImplStable<OpName::kEinsum>(m, AtenEinsumAutograd);
  ImplStable<OpName::kFftFft>(m, AtenFftFft);
  ImplStable<OpName::kFftFftOut>(m, AtenFftFftOut);
  ImplStable<OpName::kFftIfft>(m, AtenFftIfft);
  ImplStable<OpName::kFftIfftOut>(m, AtenFftIfftOut);
  ImplStable<OpName::kFftIrfft>(m, AtenFftIrfft);
  ImplStable<OpName::kFftIrfftOut>(m, AtenFftIrfftOut);
  ImplStable<OpName::kFftRfft>(m, AtenFftRfft);
  ImplStable<OpName::kFftRfftOut>(m, AtenFftRfftOut);
  ImplStable<OpName::kGruInput>(m, AtenGruInputAutogradKernel);
  ImplStable<OpName::kLinear>(m, AtenLinearAutograd);
  ImplStable<OpName::kLstmInput>(m, AtenLstmInputAutogradKernel);
  ImplStable<OpName::kNllLossNd>(m, AtenNllLossNdAutograd);
  ImplStable<OpName::kRepeatInterleaveSelfInt>(
      m, AtenRepeatInterleaveSelfIntAutograd);
  ImplStable<OpName::kRepeatInterleaveSelfTensor>(m,
                                                  AtenRepeatInterleaveAutograd);
  ImplStable<OpName::kRmsNorm>(m, AtenRmsNormAutograd);
  ImplStable<OpName::kSiluBackward>(m, AtenSiluBackwardAutograd);
  // go/keep-sorted end
}

// Signatures of custom ops in torch.ops.tpu. Their C++ bindings are registered
// in TORCH_LIBRARY_IMPL(tpu, PrivateUse1, m) below.
TORCH_LIBRARY(tpu, m) {
  // We don't need to use ImplExperimental/ImplStable/ImplDeprecated here as
  // these are just signatures. The actual stages of the ops are marked in
  // TORCH_LIBRARY_IMPL(tpu, PrivateUse1, m).
  m.def(
      "_gru_input(Tensor input, Tensor hx, Tensor[] params, bool has_biases, "
      "int num_layers, float dropout, bool train, bool bidirectional, "
      "bool batch_first) -> (Tensor, Tensor)",
      {at::Tag::nondeterministic_seeded});
  m.def(
      "_gru_input_forward_cached(Tensor input, Tensor hx, Tensor[] params, "
      "bool has_biases, int num_layers, float dropout, bool train, "
      "bool bidirectional, bool batch_first) -> Tensor[]",
      {at::Tag::nondeterministic_seeded});
  m.def(
      "_gru_input_backward(Tensor grad_output, Tensor grad_hy, Tensor input, "
      "Tensor hx, Tensor[] params, bool has_biases, int num_layers, "
      "float dropout, bool train, bool bidirectional, bool batch_first, "
      "Tensor[] cached_activations) -> Tensor[]");
#if TT_TORCH_VERSION_GE(2, 14)
  m.def(
      "_linear_cross_entropy_batch_chunked_no_reduction_backward("
      "Tensor grad_output, Tensor input, Tensor linear_weight, Tensor target, "
      "Tensor? linear_bias, Tensor? weight, SymInt ignore_index, "
      "SymInt batch_chunk_size, str acc_policy, ScalarType acc_dtype, "
      "bool compute_input_grad, bool compute_linear_weight_grad, "
      "bool compute_linear_bias_grad) -> (Tensor, Tensor, Tensor)");
#endif  // TT_TORCH_VERSION_GE(2, 14)
  m.def(
      "_linear_cross_entropy(Tensor input, Tensor weight, "
      "Tensor target, Tensor? bias, float temperature, float? logit_softcap, "
      "SymInt ignore_index, bool return_entropy, bool return_lse, "
      "SymInt chunk_size, ScalarType acc_dtype) -> (Tensor, Tensor, Tensor)");
  m.def(
      "_linear_cross_entropy_backward(Tensor? grad_loss, "
      "Tensor? grad_entropy, Tensor? grad_lse, Tensor input, Tensor weight, "
      "Tensor target, Tensor? bias, float temperature, float? logit_softcap, "
      "SymInt ignore_index, SymInt chunk_size, ScalarType acc_dtype, "
      "bool compute_input_grad, bool compute_weight_grad, "
      "bool compute_bias_grad) -> (Tensor, Tensor, Tensor)");
  m.def(
      "_lstm_input(Tensor input, Tensor[] hx, Tensor[] params, "
      "bool has_biases, int num_layers, float dropout, bool train, "
      "bool bidirectional, bool batch_first) -> (Tensor, Tensor, Tensor)",
      {at::Tag::nondeterministic_seeded});
  m.def(
      "_lstm_input_forward_cached(Tensor input, Tensor[] hx, Tensor[] params, "
      "bool has_biases, int num_layers, float dropout, bool train, "
      "bool bidirectional, bool batch_first) -> Tensor[]",
      {at::Tag::nondeterministic_seeded});
  m.def(
      "_lstm_input_backward(Tensor grad_output, Tensor grad_hy, "
      "Tensor grad_cy, Tensor input, Tensor[] hx, Tensor[] params, "
      "bool has_biases, int num_layers, float dropout, bool train, "
      "bool bidirectional, bool batch_first, "
      "Tensor[] cached_activations) -> Tensor[]");
  m.def(
      "_max_pool1d(Tensor self, int[] kernel_size, int[] stride, "
      "int[] padding, int[] dilation, bool ceil_mode) -> Tensor");
  m.def(
      "_max_pool1d_backward(Tensor grad_output, Tensor self, "
      "int[] kernel_size, int[] stride, int[] padding, int[] dilation, "
      "bool ceil_mode) -> Tensor");
  m.def(
      "_max_pool2d(Tensor self, int[] kernel_size, int[] stride, "
      "int[] padding, int[] dilation, bool ceil_mode) -> Tensor");
  m.def(
      "_max_pool2d_backward(Tensor grad_output, Tensor self, "
      "int[] kernel_size, int[] stride, int[] padding, int[] dilation, "
      "bool ceil_mode) -> Tensor");
  m.def(
      "_max_pool3d(Tensor self, int[] kernel_size, int[] stride, "
      "int[] padding, int[] dilation, bool ceil_mode) -> Tensor");
  m.def(
      "_max_pool3d_backward(Tensor grad_output, Tensor self, "
      "int[] kernel_size, int[] stride, int[] padding, int[] dilation, "
      "bool ceil_mode) -> Tensor");
  m.def("_ragged_dot(Tensor lhs, Tensor rhs, Tensor group_sizes) -> Tensor");
  m.def(
      "_flex_attention_bwd_dkv(Tensor q, Tensor k, Tensor v, Tensor grad_out, "
      "Tensor lse, Tensor di, Tensor q_num_blocks, Tensor q_indices, "
      "int mask_batch, int mask_heads, int q_block, int kv_block, "
      "float scale, str score_mod_mlir, str mask_mod_mlir, "
      "str score_mod_vjp_mlir) -> (Tensor, Tensor)");
  m.def(
      "_flex_attention_bwd_dq(Tensor q, Tensor k, Tensor v, Tensor grad_out, "
      "Tensor lse, Tensor di, Tensor kv_num_blocks, Tensor kv_indices, "
      "int mask_batch, int mask_heads, int q_block, int kv_block, "
      "float scale, str score_mod_mlir, str mask_mod_mlir, "
      "str score_mod_vjp_mlir) -> Tensor");
  m.def(
      "_flex_attention_fwd(Tensor q, Tensor k, Tensor v, "
      "Tensor kv_num_blocks, Tensor kv_indices, int mask_batch, "
      "int mask_heads, int q_block, int kv_block, float scale, "
      "str score_mod_mlir, str mask_mod_mlir) -> (Tensor, Tensor)");
  m.def(
      "_ragged_dot.out(Tensor lhs, Tensor rhs, Tensor group_sizes, *, "
      "Tensor(a!) out) -> Tensor(a!)");
  m.def(
      "_ragged_dot_weight_grad(Tensor lhs, Tensor grad_output, Tensor "
      "group_sizes) -> Tensor");
  m.def(
      "_ragged_all_to_all(Tensor operand, Tensor output, Tensor "
      "input_offsets, Tensor send_sizes, Tensor output_offsets, Tensor "
      "recv_sizes, str process_group_name) -> "
      "Tensor");
  m.def(
      "_ragged_all_to_all.out(Tensor operand, Tensor output, Tensor "
      "input_offsets, Tensor send_sizes, Tensor output_offsets, Tensor "
      "recv_sizes, str process_group_name, *, "
      "Tensor(a!) out) "
      "-> Tensor(a!)");
  m.def("_optimization_barrier(Tensor[] inputs) -> Tensor[]");
  // This op is a torch_tpu custom op for use in torch.compile() mode to handle
  // dynamic tensor shapes on TPU. It lowers down to
  // stablehlo.set_dimension_size which XLA uses to determine the runtime size
  // of the padded tensor dimension.
  // Args:
  //   input: The input tensor to set the dimension size of.
  //   dim: The padded dimension to set the size of. Must be non-negative and
  //     less than the input tensor's dimension.
  //   size: The size tensor that contains the runtime size of the padded
  //     dimension. Must be a 0-D tensor. The size is a tensor so as to avoid
  //     re-compilation. TODO: Explore changing this to an int and
  //     make the op handle the int to tensor promotion.
  // Returns:
  //   The input tensor with the first `size` elements of the specified
  //   dimension being valid and the rest being undefined.
  m.def(
      "_set_dimension_logical_size(Tensor input, int dim, Tensor size) -> "
      "Tensor");

  // This op is a torch_tpu custom op for use in torch.compile() mode to handle
  // dynamic arange operations on TPU. It generates a sequence of numbers
  // starting from `start`, up to (but not including) `end`, by `step`.
  // Since the length of the sequence can be dynamic, it takes a `max_length`
  // to allocate a static tensor of that size, and then uses
  // `stablehlo.set_dimension_size` (during lowering) to set the runtime size.
  // Args:
  //   start: The starting value of the sequence. Must be a 0-D tensor.
  //   end: The ending value of the sequence. Must be a 0-D tensor.
  //   step: The step size between consecutive elements. Must be a 0-D tensor.
  //   max_length: The maximum possible length of the sequence. This is used for
  //     static allocation.
  //   dtype: The desired data type of the output tensor.
  // Returns:
  //   A 1-D tensor containing the generated sequence, with a physical size of
  //   `max_length` and a logical size determined by `start`, `end`, and `step`.
  m.def(
      "_dynamic_arange(Tensor start, Tensor end, Tensor step, "
      "int max_length, ScalarType dtype) -> Tensor");

  // Broadcasts the input tensor to a dynamic output shape.
  //
  // This operator is used in torch.compile() mode to support broadcasting
  // tensors with bounded dynamism on TPU. It lowers to
  // stablehlo.broadcast_in_dim followed by stablehlo.set_dimension_size for
  // dynamic dimensions.
  //
  // Args:
  //   input: The input tensor to broadcast.
  //   shape: List of 0-D (scalar) int32 tensors containing the runtime sizes of
  //     the output dimensions.
  //   broadcast_dims: Specifies which dimensions of the output correspond to
  //     dimensions of the input.
  //   static_shape: The static upper bound for the output shape. Used for
  //     static allocation.
  //   is_dynamic: List of booleans indicating which output dimensions are
  //     dynamic.
  //
  // Returns:
  //   The broadcasted tensor, bounded to its dynamic shape.
  m.def(
      "_dynamic_broadcast(Tensor input, Tensor[] shape, int[] broadcast_dims, "
      "int[] static_shape, bool[] is_dynamic) -> Tensor");

  // This op is a torch_tpu custom op for use in torch.compile() mode to handle
  // dynamic reshape operations on TPU. It reshapes the input tensor to the
  // specified shape.
  // Args:
  //   input: The input tensor to reshape.
  //   shape: List of 0-D (scalar) int32 tensors containing the runtime sizes of
  //     the output dimensions.
  //   static_shape: The static upper bound for the output shape. Used for
  //     static allocation.
  //   is_dynamic: List of booleans indicating which output dimensions are
  //     dynamic.
  // Returns:
  //   The reshaped tensor, bounded to its dynamic shape.
  m.def(
      "_dynamic_reshape(Tensor input, Tensor[] shape, int[] static_shape, "
      "bool[] is_dynamic) -> Tensor");

  // This op is a torch_tpu custom op for use in torch.compile() mode to handle
  // dynamic slice operations on TPU. It slices the input tensor from the
  // specified start indices with the specified slice sizes.
  // Args:
  //   input: The input tensor to slice.
  //   start_indices: List of 0-D (scalar) tensors containing the runtime
  //     start indices of the slice.
  //   slice_sizes: Integer array containing the slice sizes for each dimension.
  // Returns:
  //   The sliced tensor.
  m.def(
      "_dynamic_slice(Tensor input, Tensor[] start_indices, int[] slice_sizes) "
      "-> Tensor");

  // This op is a torch_tpu custom op for use in torch.compile() mode to pad
  // dynamic tensors as part of the model module itself. For dynamic dimensions,
  // the runtime size would be different from run to run and hence provided as
  // scalar inputs to the op along with size for the static dimensions.
  //
  // Args:
  //   input: The input tensor to pad.
  //   runtime_shape: List of 0-D (scalar) int32 tensors containing the runtime
  //     sizes for each dimension (0 to rank - 1).
  //   static_shape: The static upper bound for the shape.
  //   is_dynamic: List of booleans indicating which dimensions are dynamic.
  // Returns:
  //   The padded tensor, bounded to its dynamic shape.
  m.def(
      "_pad_real_to_static(Tensor input, Tensor[] runtime_shape, int[] "
      "static_shape, bool[] is_dynamic) -> Tensor");

  // Experimental P2P communication ops for ProcessGroupTpu.
  // Isolated from the public torch.distributed API to safely prototype new
  // behaviors.
  m.def("_send(Tensor[] tensors, int dst, int tag) -> Any");
  m.def("_recv(Tensor[] tensors, int src, int tag) -> Any");
  m.def(
      "_all_gather_dim(Tensor input, int dim, int group_size, str "
      "group_name) -> Tensor");
  m.def(
      "_reduce_scatter_dim(Tensor input, str reduce_op, int dim, int "
      "group_size, str group_name) -> Tensor");
  m.def(
      "_sparse_dense_matmul(Tensor row_pointers, Tensor embedding_ids, Tensor "
      "sample_ids, Tensor gains, Tensor embedding_table, int "
      "device_batch_size, int max_ids_per_partition, int "
      "max_unique_ids_per_partition, bool enable_minibatching=False) -> "
      "Tensor");
  m.def(
      "_sparse_dense_matmul_grad_with_adagrad(Tensor row_pointers, Tensor "
      "embedding_ids, Tensor sample_ids, Tensor gains, Tensor embedding_table, "
      "Tensor accumulator, Tensor activations_grad, Tensor learning_rate, "
      "float epsilon, int "
      "device_batch_size, int max_ids_per_partition, int "
      "max_unique_ids_per_partition, str computation_name, bool "
      "enable_minibatching=False) -> (Tensor, "
      "Tensor)");
  m.def(
      "_sparse_dense_matmul_grad_with_sgd(Tensor row_pointers, Tensor "
      "embedding_ids, Tensor sample_ids, Tensor gains, Tensor embedding_table, "
      "Tensor activations_grad, Tensor learning_rate, int device_batch_size, "
      "int max_ids_per_partition, int max_unique_ids_per_partition, str "
      "computation_name, bool enable_minibatching=False) -> Tensor");
  m.def(
      "_sparse_dense_matmul_grad_with_adam(Tensor row_pointers, Tensor "
      "embedding_ids, Tensor sample_ids, Tensor gains, Tensor embedding_table, "
      "Tensor momentum, Tensor velocity, Tensor activations_grad, Tensor "
      "alpha_t, float beta_1, float beta_2, float epsilon, int "
      "device_batch_size, int max_ids_per_partition, int "
      "max_unique_ids_per_partition, str computation_name, bool "
      "enable_minibatching=False) -> (Tensor, Tensor, "
      "Tensor)");
  m.def(
      "_sparse_gather(Tensor row_pointers, Tensor indices, Tensor operand, int "
      "max_non_zeroes_per_row) -> Tensor");
  m.def(
      "_sparse_gather_backward(Tensor grad_output, Tensor indices, Tensor "
      "grad_operand) -> Tensor");
  m.def(
      "_sparse_iota(Tensor row_pointers, int max_non_zeroes, int "
      "max_non_zeroes_per_row) -> Tensor");
  m.def(
      "_sparse_dense_matmul_activation_unstack(Tensor stacked_activations, "
      "int[] "
      "per_feature_batch_sizes, int[] per_feature_dims) -> Tensor[]");
  m.def(
      "_sparse_dense_matmul_gradient_stack(Tensor[] unstacked_gradients, "
      "SymInt stacked_batch_size, SymInt stacked_feature_dim) -> Tensor");
  m.def(
      "_sparse_map_row(Tensor[] csr_tensors, int[] csr_lengths, Tensor[] "
      "dense_args, str body_mlir, Tensor[] dummy_outputs, int "
      "max_non_zeroes_per_row, int pad_value, int max_pad_per_row, float "
      "wait_threshold, int result_row_pointer_op_index) -> Tensor[]");
}

// Registers missing Meta implementations for upstream `aten::` namespace ops
// (`torch.ops.aten.*`). Note: this targets the `aten` library namespace, unlike
// `TORCH_LIBRARY_IMPL(tpu, Meta, m)` below which targets custom `tpu::` ops.
TORCH_LIBRARY_IMPL(aten, Meta, m) {
  ImplStable<OpName::kFusedAdamTensorLr>(m, MetaFusedAdamTensorLr);
  ImplStable<OpName::kFusedAdamFunctionalTensorLr>(
      m, MetaFusedAdamFunctionalTensorLr);
  ImplStable<OpName::kFusedAdamwTensorLr>(m, MetaFusedAdamTensorLr);
  ImplStable<OpName::kFusedAdamwFunctional>(m, MetaFusedAdamFunctional);
  ImplStable<OpName::kFusedAdamwFunctionalTensorLr>(
      m, MetaFusedAdamFunctionalTensorLr);
  ImplStable<OpName::kFusedSgd>(m, MetaFusedSgd);
  ImplStable<OpName::kFusedSgdTensorLr>(m, MetaFusedSgdTensorLr);
  ImplStable<OpName::kFusedSgdFunctional>(m, MetaFusedSgdFunctional);
  ImplStable<OpName::kFusedSgdFunctionalTensorLr>(
      m, MetaFusedSgdFunctionalTensorLr);
  ImplStable<OpName::kFusedAdagrad>(m, MetaFusedAdagrad);
  ImplStable<OpName::kFusedAdagradTensorLr>(m, MetaFusedAdagradTensorLr);
  ImplStable<OpName::kFusedAdagradFunctional>(m, MetaFusedAdagradFunctional);
  ImplStable<OpName::kFusedAdagradFunctionalTensorLr>(
      m, MetaFusedAdagradFunctionalTensorLr);
}

// Registers meta implementations for torch.ops.tpu ops.
TORCH_LIBRARY_IMPL(tpu, Meta, m) {
  // We use ImplStable (or ImplInternal for internal ops) here as these are
  // just meta implementations.
  // The actual stages of the ops are marked in TORCH_LIBRARY_IMPL(tpu,
  // PrivateUse1, m).
  // Decay lambdas to function pointers for ImplWrapperHelper<Ret (*)(Args...)>.
  ImplInternal<OpName::kMaxPool1d>(
      m,
      +[](const at::Tensor& self, at::IntArrayRef kernel_size,
          at::IntArrayRef stride, at::IntArrayRef padding,
          at::IntArrayRef dilation, bool ceil_mode) -> at::Tensor {
        TT_ASSIGN_OR_THROW(
            auto output_size,
            GetPoolingOutputSize(self.sizes(), kernel_size, stride, padding,
                                 dilation, ceil_mode, 1));
        return at::empty(output_size, self.options());
      });
  ImplInternal<OpName::kMaxPool1dBackward>(
      m,
      +[](const at::Tensor& grad_output, const at::Tensor& self,
          at::IntArrayRef kernel_size, at::IntArrayRef stride,
          at::IntArrayRef padding, at::IntArrayRef dilation,
          bool ceil_mode) { return at::empty(self.sizes(), self.options()); });
  ImplInternal<OpName::kMaxPool2d>(
      m,
      +[](const at::Tensor& self, at::IntArrayRef kernel_size,
          at::IntArrayRef stride, at::IntArrayRef padding,
          at::IntArrayRef dilation, bool ceil_mode) -> at::Tensor {
        TT_ASSIGN_OR_THROW(
            auto output_size,
            GetPoolingOutputSize(self.sizes(), kernel_size, stride, padding,
                                 dilation, ceil_mode, 2));
        return at::empty(output_size, self.options());
      });
  ImplInternal<OpName::kMaxPool2dBackward>(
      m,
      +[](const at::Tensor& grad_output, const at::Tensor& self,
          at::IntArrayRef kernel_size, at::IntArrayRef stride,
          at::IntArrayRef padding, at::IntArrayRef dilation,
          bool ceil_mode) { return at::empty(self.sizes(), self.options()); });
  ImplInternal<OpName::kMaxPool3d>(
      m,
      +[](const at::Tensor& self, at::IntArrayRef kernel_size,
          at::IntArrayRef stride, at::IntArrayRef padding,
          at::IntArrayRef dilation, bool ceil_mode) -> at::Tensor {
        TT_ASSIGN_OR_THROW(
            auto output_size,
            GetPoolingOutputSize(self.sizes(), kernel_size, stride, padding,
                                 dilation, ceil_mode, 3));
        return at::empty(output_size, self.options());
      });
  ImplInternal<OpName::kMaxPool3dBackward>(
      m,
      +[](const at::Tensor& grad_output, const at::Tensor& self,
          at::IntArrayRef kernel_size, at::IntArrayRef stride,
          at::IntArrayRef padding, at::IntArrayRef dilation,
          bool ceil_mode) { return at::empty(self.sizes(), self.options()); });
  ImplInternal<OpName::kSparseDenseMatmul>(
      m,
      +[](const at::Tensor& row_pointers, const at::Tensor& embedding_ids,
          const at::Tensor& sample_ids, const at::Tensor& gains,
          const at::Tensor& embedding_table, int64_t device_batch_size,
          int64_t max_ids_per_partition, int64_t max_unique_ids_per_partition,
          bool /*enable_minibatching*/) -> at::Tensor {
        TT_CHECK_THROW(embedding_table.dim() == 2, error::kInvalidArgument)
            << "expected embedding_table to be a 2D tensor, got a "
            << embedding_table.dim() << "D tensor of shape "
            << ToString(embedding_table.sizes());
        return at::empty_symint(
            {c10::SymInt(device_batch_size), embedding_table.sym_size(1)},
            embedding_table.options());
      });
  ImplInternal<OpName::kSparseGather>(
      m,
      +[](const at::Tensor& row_pointers, const at::Tensor& indices,
          const at::Tensor& operand,
          int64_t max_non_zeroes_per_row) -> at::Tensor {
        TT_THROW_IF_ERROR(ValidateSparseGatherInputs(
            row_pointers, indices, operand, max_non_zeroes_per_row));
        return at::empty_symint({indices.sym_size(0), operand.sym_size(1)},
                                operand.options());
      });
  ImplInternal<OpName::kSparseGatherBackward>(
      m,
      +[](const at::Tensor& /*grad_output*/, const at::Tensor& /*indices*/,
          const at::Tensor& grad_operand) -> at::Tensor {
        return at::empty_like(grad_operand);
      });
  ImplInternal<OpName::kSparseIota>(
      m,
      +[](const at::Tensor& row_pointers, int64_t max_non_zeroes,
          int64_t max_non_zeroes_per_row) -> at::Tensor {
        TT_THROW_IF_ERROR(ValidateSparseIotaInputs(row_pointers, max_non_zeroes,
                                                   max_non_zeroes_per_row));
        return at::empty({max_non_zeroes},
                         row_pointers.options().dtype(at::kInt));
      });
  ImplInternal<OpName::kSparseDenseMatmulActivationUnstack>(
      m,
      +[](const at::Tensor& stacked_activations,
          at::IntArrayRef per_feature_batch_sizes,
          at::IntArrayRef per_feature_dims) -> std::vector<at::Tensor> {
        TT_THROW_IF_ERROR(ValidateSparseDenseMatmulActivationUnstackInputs(
            stacked_activations, per_feature_batch_sizes, per_feature_dims));
        std::vector<at::Tensor> outputs;
        outputs.reserve(per_feature_batch_sizes.size());
        for (size_t i = 0; i < per_feature_batch_sizes.size(); ++i) {
          outputs.push_back(
              at::empty({per_feature_batch_sizes[i], per_feature_dims[i]},
                        stacked_activations.options()));
        }
        return outputs;
      });
  ImplInternal<OpName::kSparseDenseMatmulGradientStack>(
      m,
      +[](at::TensorList unstacked_gradients, c10::SymInt stacked_batch_size,
          c10::SymInt stacked_feature_dim) -> at::Tensor {
        TT_THROW_IF_ERROR(ValidateSparseDenseMatmulGradientStackInputs(
            unstacked_gradients, stacked_batch_size, stacked_feature_dim));
        return at::empty_symint({stacked_batch_size, stacked_feature_dim},
                                unstacked_gradients[0].options());
      });
  ImplInternal<OpName::kSparseMapRow>(
      m,
      +[](const std::vector<at::Tensor>& csr_tensors,
          at::IntArrayRef csr_lengths,
          const std::vector<at::Tensor>& dense_args, std::string_view body_mlir,
          const std::vector<at::Tensor>& dummy_outputs,
          int64_t max_non_zeroes_per_row, int64_t /*pad_value*/,
          int64_t /*max_pad_per_row*/, double /*wait_threshold*/,
          int64_t result_row_pointer_op_index) -> std::vector<at::Tensor> {
        TT_THROW_IF_ERROR(ValidateSparseMapRowInputs(
            csr_tensors, csr_lengths, dense_args, body_mlir, dummy_outputs,
            max_non_zeroes_per_row, result_row_pointer_op_index));
        std::vector<at::Tensor> results;
        results.reserve(dummy_outputs.size());
        for (const auto& dummy : dummy_outputs) {
          results.push_back(at::empty_symint(
              dummy.sym_sizes(),
              csr_tensors[0].options().dtype(dummy.scalar_type())));
        }
        return results;
      });
  ImplInternal<OpName::kSparseDenseMatmulGradWithSgd>(
      m,
      +[](const at::Tensor& row_pointers, const at::Tensor& embedding_ids,
          const at::Tensor& sample_ids, const at::Tensor& gains,
          const at::Tensor& embedding_table, const at::Tensor& activations_grad,
          const at::Tensor& learning_rate, int64_t device_batch_size,
          int64_t max_ids_per_partition, int64_t max_unique_ids_per_partition,
          std::string_view computation_name, bool /*enable_minibatching*/) {
        return at::empty_like(embedding_table);
      });
  ImplInternal<OpName::kSparseDenseMatmulGradWithAdagrad>(
      m,
      +[](const at::Tensor& row_pointers, const at::Tensor& embedding_ids,
          const at::Tensor& sample_ids, const at::Tensor& gains,
          const at::Tensor& embedding_table, const at::Tensor& accumulator,
          const at::Tensor& activations_grad, const at::Tensor& learning_rate,
          double epsilon, int64_t device_batch_size,
          int64_t max_ids_per_partition, int64_t max_unique_ids_per_partition,
          std::string_view computation_name, bool /*enable_minibatching*/) {
        return std::make_tuple(at::empty_like(embedding_table),
                               at::empty_like(accumulator));
      });
  ImplInternal<OpName::kSparseDenseMatmulGradWithAdam>(
      m,
      +[](const at::Tensor& row_pointers, const at::Tensor& embedding_ids,
          const at::Tensor& sample_ids, const at::Tensor& gains,
          const at::Tensor& embedding_table, const at::Tensor& momentum,
          const at::Tensor& velocity, const at::Tensor& activations_grad,
          const at::Tensor& alpha_t, double beta_1, double beta_2,
          double epsilon, int64_t device_batch_size,
          int64_t max_ids_per_partition, int64_t max_unique_ids_per_partition,
          std::string_view computation_name, bool /*enable_minibatching*/) {
        return std::make_tuple(at::empty_like(embedding_table),
                               at::empty_like(momentum),
                               at::empty_like(velocity));
      });
  ImplInternal<OpName::kRaggedDot>(
      m, +[](const at::Tensor& lhs, const at::Tensor& rhs,
             const at::Tensor& group_sizes) {
        return at::empty({lhs.size(0), rhs.size(2)},
                         lhs.options().dtype(at::result_type(lhs, rhs)));
      });
  ImplInternal<OpName::kRaggedDotOut>(
      m,
      +[](const at::Tensor& lhs, const at::Tensor& rhs,
          const at::Tensor& group_sizes, at::Tensor& out) -> at::Tensor& {
        at::native::resize_output(out, {lhs.size(0), rhs.size(2)});
        return out;
      });
  ImplInternal<OpName::kRaggedDotWeightGrad>(
      m, +[](const at::Tensor& lhs, const at::Tensor& grad_output,
             const at::Tensor& group_sizes) {
        return at::empty(
            {group_sizes.size(0), lhs.size(1), grad_output.size(1)},
            lhs.options().dtype(at::result_type(lhs, grad_output)));
      });
  ImplInternal<OpName::kRaggedAllToAll>(
      m, +[](const at::Tensor& operand, const at::Tensor& output,
             const at::Tensor& input_offsets, const at::Tensor& send_sizes,
             const at::Tensor& output_offsets, const at::Tensor& recv_sizes,
             std::string_view process_group_name) {
        return at::empty_symint(output.sym_sizes(), output.options());
      });
  ImplInternal<OpName::kRaggedAllToAllOut>(
      m,
      +[](const at::Tensor& operand, const at::Tensor& output,
          const at::Tensor& input_offsets, const at::Tensor& send_sizes,
          const at::Tensor& output_offsets, const at::Tensor& recv_sizes,
          std::string_view process_group_name, at::Tensor& out) -> at::Tensor& {
        at::native::resize_output_symint(out, output.sym_sizes());
        return out;
      });
  ImplInternal<OpName::kTorchTpuOptimizationBarrier>(
      m, +[](at::TensorList self) -> std::vector<at::Tensor> {
        std::vector<at::Tensor> outs;
        outs.reserve(self.size());
        for (const at::Tensor& t : self) {
          outs.push_back(
              at::empty_strided(t.sizes(), t.strides(), t.options()));
        }
        return outs;
      });
  ImplInternal<OpName::kDistributedAllGatherDim>(m, MetaAllGatherDim);
  ImplInternal<OpName::kDistributedReduceScatterDim>(m, MetaReduceScatterDim);
  ImplInternal<OpName::kTpuGruInput>(m, MetaTpuGruInput);
  ImplInternal<OpName::kTpuGruInputForwardCached>(m,
                                                  MetaTpuGruInputForwardCached);
  ImplInternal<OpName::kTpuGruInputBackward>(m, MetaTpuGruInputBackward);
#if TT_TORCH_VERSION_GE(2, 14)
  ImplInternal<OpName::kTpuLinearCrossEntropyBatchChunkedNoReductionBackward>(
      m, MetaTpuLinearCrossEntropyBatchChunkedNoReductionBackward);
#endif  // TT_TORCH_VERSION_GE(2, 14)
  ImplInternal<OpName::kTpuLinearCrossEntropy>(m, MetaTpuLinearCrossEntropy);
  ImplInternal<OpName::kTpuLinearCrossEntropyBackward>(
      m, MetaTpuLinearCrossEntropyBackward);
  ImplInternal<OpName::kTpuLstmInput>(m, MetaTpuLstmInput);
  ImplInternal<OpName::kTpuLstmInputForwardCached>(
      m, MetaTpuLstmInputForwardCached);
  ImplInternal<OpName::kTpuLstmInputBackward>(m, MetaTpuLstmInputBackward);
}

// Registers implementations for torch.ops.tpu ops for TPU tensors.
TORCH_LIBRARY_IMPL(tpu, PrivateUse1, m) {
  // All entries here should be registered via ImplStable, ImplExperimental, or
  // ImplDeprecated to mark their API stages.
  ImplInternal<OpName::kDistributedSend>(m, TorchTpuSend);
  ImplInternal<OpName::kDistributedRecv>(m, TorchTpuRecv);
  ImplInternal<OpName::kFlexAttentionBwdDkv>(m, FlexAttentionBwdDkv);
  ImplInternal<OpName::kFlexAttentionBwdDq>(m, FlexAttentionBwdDq);
  ImplInternal<OpName::kFlexAttentionFwd>(m, FlexAttentionFwd);
  ImplInternal<OpName::kMaxPool1d>(m, TpuMaxPool1d);
  ImplInternal<OpName::kMaxPool1dBackward>(m, TpuMaxPool1dBackward);
  ImplInternal<OpName::kMaxPool2d>(m, TpuMaxPool2d);
  ImplInternal<OpName::kMaxPool2dBackward>(m, TpuMaxPool2dBackward);
  ImplInternal<OpName::kMaxPool3d>(m, TpuMaxPool3d);
  ImplInternal<OpName::kMaxPool3dBackward>(m, TpuMaxPool3dBackward);
  ImplInternal<OpName::kRaggedDot>(m, AtenRaggedDot);
  ImplInternal<OpName::kRaggedDotOut>(m, AtenRaggedDotOut);
  ImplInternal<OpName::kRaggedDotWeightGrad>(m, AtenRaggedDotWeightGrad);
  ImplInternal<OpName::kRaggedAllToAll>(m, AtenRaggedAllToAll);
  ImplInternal<OpName::kRaggedAllToAllOut>(m, AtenRaggedAllToAllOut);
  ImplInternal<OpName::kTorchTpuOptimizationBarrier>(
      m, TorchTpuOptimizationBarrier);
  ImplInternal<OpName::kSetDimensionLogicalSize>(m, SetDimensionLogicalSize);
  ImplInternal<OpName::kDynamicArange>(m, DynamicArange);
  ImplInternal<OpName::kDynamicBroadcast>(m, DynamicBroadcast);
  ImplInternal<OpName::kDynamicReshape>(m, DynamicReshape);
  ImplInternal<OpName::kDynamicSlice>(m, DynamicSliceKernel);
  ImplInternal<OpName::kPadRealToStatic>(m, PadRealToStatic);
  ImplInternal<OpName::kSparseDenseMatmul>(m, AtenSparseDenseMatmul);
  ImplInternal<OpName::kSparseDenseMatmulGradWithSgd>(
      m, AtenSparseDenseMatmulGradWithSgd);
  ImplInternal<OpName::kSparseDenseMatmulGradWithAdagrad>(
      m, AtenSparseDenseMatmulGradWithAdagrad);
  ImplInternal<OpName::kSparseDenseMatmulGradWithAdam>(
      m, AtenSparseDenseMatmulGradWithAdam);
  ImplInternal<OpName::kSparseGather>(m, AtenSparseGather);
  ImplInternal<OpName::kSparseGatherBackward>(m, AtenSparseGatherBackward);
  ImplInternal<OpName::kSparseIota>(m, AtenSparseIota);
  ImplInternal<OpName::kSparseDenseMatmulActivationUnstack>(
      m, AtenSparseDenseMatmulActivationUnstack);
  ImplInternal<OpName::kSparseDenseMatmulGradientStack>(
      m, AtenSparseDenseMatmulGradientStack);
  ImplInternal<OpName::kSparseMapRow>(m, AtenSparseMapRow);
  ImplInternal<OpName::kDistributedAllGatherDim>(m, AllGatherDim);
  ImplInternal<OpName::kDistributedReduceScatterDim>(m, ReduceScatterDim);
  ImplInternal<OpName::kTpuGruInput>(m, TpuGruInput);
  ImplInternal<OpName::kTpuGruInputForwardCached>(m, TpuGruInputForwardCached);
  ImplInternal<OpName::kTpuGruInputBackward>(m, TpuGruInputBackward);
#if TT_TORCH_VERSION_GE(2, 14)
  ImplInternal<OpName::kTpuLinearCrossEntropyBatchChunkedNoReductionBackward>(
      m, TpuLinearCrossEntropyBatchChunkedNoReductionBackward);
#endif  // TT_TORCH_VERSION_GE(2, 14)
  ImplInternal<OpName::kTpuLinearCrossEntropy>(m, TpuLinearCrossEntropy);
  ImplInternal<OpName::kTpuLinearCrossEntropyBackward>(
      m, TpuLinearCrossEntropyBackward);
  ImplInternal<OpName::kTpuLstmInput>(m, TpuLstmInput);
  ImplInternal<OpName::kTpuLstmInputForwardCached>(m,
                                                   TpuLstmInputForwardCached);
  ImplInternal<OpName::kTpuLstmInputBackward>(m, TpuLstmInputBackward);
}

// Registers custom autograd for torch.ops.tpu ops.
TORCH_LIBRARY_IMPL(tpu, AutogradPrivateUse1, m) {
  ImplInternal<OpName::kTpuLinearCrossEntropy>(m,
                                               TpuLinearCrossEntropyAutograd);
  ImplInternal<OpName::kRaggedDot>(
      m, +[](const at::Tensor& lhs, const at::Tensor& rhs,
             const at::Tensor& group_sizes) {
        return AtenRaggedDotAutograd::apply(lhs, rhs, group_sizes);
      });
  ImplInternal<OpName::kRaggedAllToAll>(m, AtenRaggedAllToAllAutograd);
  ImplInternal<OpName::kSparseGather>(
      m, +[](const at::Tensor& row_pointers, const at::Tensor& indices,
             const at::Tensor& operand, int64_t max_non_zeroes_per_row) {
        return AtenSparseGatherAutograd::apply(row_pointers, indices, operand,
                                               max_non_zeroes_per_row);
      });
  ImplInternal<OpName::kSparseDenseMatmulActivationUnstack>(
      m, +[](const at::Tensor& stacked_activations,
             at::IntArrayRef per_feature_batch_sizes,
             at::IntArrayRef per_feature_dims) {
        return AtenSparseDenseMatmulActivationUnstackAutograd::apply(
            stacked_activations, per_feature_batch_sizes, per_feature_dims);
      });
}

// Registers custom autograd for torch.ops.tpu ops whose autograd kernel is
// device-agnostic, so that meta tensors get it too.
TORCH_LIBRARY_IMPL(tpu, Autograd, m) {
  ImplInternal<OpName::kTorchTpuOptimizationBarrier>(
      m, TorchTpuOptimizationBarrierAutograd);
}

// Registers implementations for torch.ops.tpu ops for CPU tensors.
TORCH_LIBRARY_IMPL(tpu, CPU, m) {
  // All entries here should be registered via ImplStable, ImplExperimental, or
  // ImplDeprecated to mark their API stages.
  ImplInternal<OpName::kRaggedAllToAll>(m, AtenRaggedAllToAll);
  ImplInternal<OpName::kRaggedAllToAllOut>(m, AtenRaggedAllToAllOut);
}

TORCH_LIBRARY_IMPL(ao, PrivateUse1, m) {
  ImplStable<OpName::kAoOffload>(m, AtenAoOffload);
  ImplStable<OpName::kAoReload>(m, AtenAoReload);
  ImplStable<OpName::kAoWaitTensor>(m, AtenAoWaitTensor);
}

#if TT_TORCH_VERSION_GE(2, 14)
TORCH_LIBRARY_IMPL(torch_nn, PrivateUse1, m) {
  ImplStable<OpName::kLinearCrossEntropyBatchChunked>(
      m, TorchNnLinearCrossEntropyBatchChunked);
  ImplStable<OpName::kLinearCrossEntropyBatchChunkedNoReduction>(
      m, TorchNnLinearCrossEntropyBatchChunkedNoReduction);
}

TORCH_LIBRARY_IMPL(torch_nn, AutogradPrivateUse1, m) {
  ImplStable<OpName::kLinearCrossEntropyBatchChunkedNoReduction>(
      m, TorchNnLinearCrossEntropyBatchChunkedNoReductionAutograd);
}
#endif  // TT_TORCH_VERSION_GE(2, 14)

// Returns a mutable reference to the global CPU fallback mode (defaulted to
// false).
static std::atomic<bool>& GetMutableGlobalCpuFallbackMode() {
  static std::atomic<bool> cpu_fallback_enabled = false;
  return cpu_fallback_enabled;
}

void EnableCpuFallback(const bool enabled) {
  GetMutableGlobalCpuFallbackMode().store(enabled);
}

bool IsCpuFallbackEnabled() { return GetMutableGlobalCpuFallbackMode().load(); }

}  // namespace torch_tpu

namespace at::native {  // NON_TORCH_TPU_OK=ATen dispatch stub registration
// Per https://github.com/pytorch/pytorch/issues/162989, to override
// _fused_sdp_choice We will need to REGISTER_PRIVATEUSE1_DISPATCH against
// _fused_sdp_choice_stub. See the example here:
// https://github.com/pytorch/pytorch/blob/main/test/cpp_extensions/open_registration_extension/torch_openreg/csrc/aten/OpenRegExtra.cpp
REGISTER_PRIVATEUSE1_DISPATCH(_fused_sdp_choice_stub,
                              &torch_tpu::AtenFusedSdpChoice);
}  // namespace at::native
