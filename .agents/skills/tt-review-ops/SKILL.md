---
name: tt-review-ops
description: >-
  Reviews TorchTPU ATen operator implementations and StableHLO lowerings under
  csrc/ops/ for CUDA parity, eager input validation, compilation cache key
  soundness, buffer donation, MLIR/C++ kernel conventions, and TPU numerical
  precision. Use when reviewing pull requests touching ATen op kernels or
  StableHLO lowerings under csrc/ops/. Don't use for implementing new ops or
  reviewing unrelated tests or public Python APIs.
---

# TorchTPU Operator Implementation Review

Review checklist for ATen operator kernels and StableHLO lowerings under
`csrc/ops/`. Report each issue as a finding anchored to the relevant changed
file and line.

## 1. CUDA Parity & Edge Semantics

*   **Match upstream CUDA**: Check the upstream PyTorch CUDA kernel in the
    [PyTorch source](https://github.com/pytorch/pytorch) (e.g.,
    `aten/src/ATen/native/cuda/`) and verify that the TPU implementation matches
    its supported input dtypes, intermediate computation dtype, output dtype,
    and edge-case behavior (`±inf`, `NaN`, `-0.0`, `numel == 0`).
*   **IEEE-754 edge cases**:
    *   Preserve `-0.0` signbits via `TOTALORDER` comparison or integer bitcast
        sign extraction rather than plain `compare(x, 0.0)` (which treats
        `-0.0 == +0.0`); verify strict `GT` vs `GE` at `0.0` in activation
        backward ops.
    *   Use `Expm1` / `Log1p` near zero instead of `Exp(x) - 1`.
    *   Guard `0 * ±inf -> NaN` and size-0 reduction/batch divisions
        (`0 / 0 -> NaN`).

## 2. Eager Input Validation

*   **Validate before shape checks and shortcuts**: Device and dtype checks
    (e.g., `GetBaseBuffer`, `ConvertTo<mlir::ElementType>`,
    `ValidateNotLowPrecisionFloat`, `ValidateOutDtype`, `TT_CHECK_THROW`,
    `TT_RET_CHECK`) must run *before* shape-mismatch checks, `numel() == 0`
    early-return shortcuts, and op dispatch, matching CUDA error behavior.

## 3. MLIR Builder & Lambda Safety

*   **No `at::Tensor` in MLIR builder lambdas**: Builder methods are deferred;
    capturing an `at::Tensor` can cause deadlocks. Capture only needed fields
    (e.g., `dtype`, `num_dimensions`).
*   **Rely on StableHLO type inference**: Avoid passing explicit shapes unless
    output shapes depend on scalars (e.g., `torch.ones`, reshapes).
*   **Explicit MLIR types over `auto`**: Use concrete `mlir::MlirOp` and
    `mlir::SmallVector<mlir::MlirOp>` declarations instead of `auto` when the
    type is not visible on the right-hand side.
*   **Dtype consistency**: Check for mismatched element types across StableHLO
    op chains.

## 4. Scalar Promotion & Compilation Cache Keys

*   **`PromoteScalar`**: Promote `at::Scalar`, `std::optional<at::Scalar>`, or
    `at::ArrayRef<at::Scalar>` via `PromoteScalar(...)` *before* `TT_KERNEL` on
    branches that actually dispatch tensor computation (debug builds assert
    `.GetTensor()` was called unless `.AvoidPromoting(...)` applies).
*   **`.AvoidPromoting(...)`**: Flag `.AvoidPromoting(ScalarValue::kZero)` or
    similar shortcuts if skipping arithmetic breaks `NaN`, `0 * ±inf -> NaN`, or
    `-0.0` vs `+0.0` semantics when PyTorch/CUDA does not ignore that operand.
*   **`TT_KERNEL` & `param_keys`**: Pass the exact kernel parameter list to
    `TT_KERNEL` and forward `std::move(param_keys)` into `.op_param_cache_keys`.
    Use `_` only when no non-Tensor parameter affects StableHLO; flag
    `(void)param_keys;`.
*   **`IgnoreInCacheKey`**: Allow `IgnoreInCacheKey(arg, "<reason>")` only for
    non-Tensor parameters that cannot change the compiled StableHLO graph
    (`"Unused"`, `"Doesn't affect SHLO"`, or `"Delegates to <Op>"`). Flag any
    use on `at::Tensor`/`TensorList` or on a parameter that affects StableHLO
    ops, attributes, dtypes, or control flow.

## 5. Buffer Donation

*   **`DispatchOpOut` required**: All out-variant (`Aten*Out`) and in-place
    (`Aten*Inplace`) kernels must use `DispatchOpOut<kArity, kNumOutputs>`,
    never `DispatchOp`, and must never call internal buffer donation functions
    manually.

## 6. Kernel Structure, Types & Registration

*   **Keep lowering helpers local**: Put StableHLO helpers in an anonymous
    namespace in the kernel `.cc` unless a second user needs them as a separate
    builder library.
*   **Minimal kernel headers**: `<op>_aten_kernels.h` should declare only
    functions registered in `csrc/eager/tpu_aten_kernels.cc` or called from
    another translation unit, with no unimplemented declarations.
*   **Dimension types & utilities**: Prefer `Dimensions`, `Strides`, and
    `Indices` (`csrc/common/dimension_types.h`) and `CopyIntVector(...)`
    (`csrc/common/utils.h`) over `std::vector<int64_t>` and manual
    `(v.begin(), v.end())` copies.
*   **`InferComputationDtype`**: Use `InferComputationDtype`
    (`csrc/common/aten_utils.h`) rather than upstream `at::toOpMathType` (which
    crashes on unsigned/sub-byte integer types and does not promote FP4 to F32).
*   **Backward kernels**: Verify `output_mask[i]` is checked before computing
    each gradient and `.defined()` is checked on optional `Tensor` inputs.
*   **C++ sink moves, `const`, and switches**: Keep `std::move` on last-use
    `DeviceBufferRef` sink arguments (`MakeTensor`/`MakeStorage`/`MakeDataPtr`),
    pass `absl::Span<const T>` by value, keep `const` on by-value `.cc`
    definitions while omitting top-level `const` on `.h` declarations, and omit
    `default:` on exhaustive enum/`ScalarType` switches.
*   **Registration & `BUILD` hygiene**: For new operators, verify registration
    in `csrc/eager/tpu_aten_kernels.cc`, alphabetical entries in
    `csrc/ops/op_names.h`, updates to `tests/native_functions_data.py`, and
    `BUILD` files with `#` comments and `torch_tpu_package_end()`.

## 7. TPU Efficiency & Precision

*   Flag unnecessary reshapes, intermediate materializations that lose
    precision, and upcasting float host scalars to `float64`.
*   For `Dot`/`DotGeneral`, verify `GetAndAddPrecisionTo(param_keys)` is wired
    and accumulation precision matches TPU/dtype rules (`float32` for
    `fp16`/`bf16`/`fp4`; `int32` or native FP8 scaling rules for quantized
    matmuls).
