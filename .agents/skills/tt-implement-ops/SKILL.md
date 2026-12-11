---
name: tt-implement-ops
description: >-
  Guides the implementation of new ATen operators in TorchTPU, including StableHLO lowering, C++ registration, and testing.
  Use when implementing a new operator, adding support for an existing ATen operator, or writing StableHLO lowerings.
---

# TorchTPU Op Implementation

This skill guides you through the process of implementing a new ATen operator in
TorchTPU.

## Workflow

### 1. Implement Op Lowering

*   Implement the StableHLO lowering in `csrc/ops/` using the `TT_KERNEL` macro.
*   See [Typical File Locations](references/file_locations.md) for files you may
    need to modify.
*   Create a `BUILD` file in the specific operator's directory (e.g.,
    `csrc/ops/{op_name}/BUILD`). See
    [BUILD Template](references/build_template.md) for the required structure.
*   Keep the ATen API minimal. Separate complex StableHLO lowerings in an
    anonymous namespace.
*   Put StableHLO lowering helpers in the anonymous namespace of the kernel
    `.cc` by default. Only factor them into a separate builder library
    (`{op_name}/{op_name}.{h,cc}` with its own `torch_tpu_cc_library`) when a
    second user needs them, such as another op's kernel or builder, a test, or a
    non-eager path.
*   To find available StableHLO and CHLO builder APIs, see
    [StableHLO APIs](references/stablehlo_apis.md).
*   **Crucial Rules**:
    *   **Match CUDA behavior**: Always read the CUDA implementation of the op
        in the [PyTorch source](https://github.com/pytorch/pytorch) (e.g.,
        `aten/src/ATen/native/cuda/`) first and make the TPU implementation
        match its behavior. In particular, check which dtype the CUDA
        implementation uses for computing intermediate results and do the same
        for TPU. Also, ensure that the TPU implementation supports the same
        input dtypes, produces the same result dtype, and matches edge-case
        semantics (`±inf`, `NaN`, `-0.0`, `numel == 0`) as the CUDA
        implementation. When following TDD, check CUDA edge cases first and add
        tests in `tests/ops_unit_test.py` for any gaps not covered by
        `tests/ops_test.py`.
    *   **Validate inputs before dispatching and before shortcuts**: Invalid
        inputs should be caught and reported as informative and readable user
        errors. Validate devices and dtypes (e.g., via `GetBaseBuffer`,
        `ConvertTo<mlir::ElementType>`, `ValidateNotLowPrecisionFloat`,
        `ValidateOutDtype`, or explicit `TT_CHECK_THROW`/`TT_RET_CHECK` checks)
        *before* shape-mismatch checks or `numel() == 0` early-return shortcuts,
        and *before* dispatching the op so that errors fail uniformly regardless
        of shape and reference Python code written by the user. Ensure that the
        op input validation matches the CUDA implementation, and add test cases
        in `tests/errors_test.py` (see
        [tt-write-error-tests](../tt-write-error-tests/SKILL.md)) covering each
        CUDA error case (written first when following TDD).
    *   **Format error messages**: Follow
        [tt-write-error-tests](../tt-write-error-tests/SKILL.md#error-message-format)
        when writing user-facing or internal (`ABSL_CHECK`) error checks.
    *   **No `at::Tensors` in MLIR Builder methods**: Builder methods are
        deferred via lambda capture. Capturing an ATen tensor can cause
        deadlocks. Capture only needed fields (e.g., `dtype`, `num_dimensions`).
    *   **Avoid passing shapes**: Rely on StableHLO type inference. Only pass
        shapes if they depend on scalars (e.g., `torch.ones`, reshapes).
    *   **Watch for dtype mismatches** in StableHLO op chains.
    *   **Spell out concrete MLIR types instead of `auto`**: Use explicit
        `mlir::MlirOp` and `mlir::SmallVector<mlir::MlirOp>` declarations rather
        than `auto` when the type is not visible on the right-hand side. Builder
        helpers return different types (`mlir::MlirOp`,
        `absl::StatusOr<mlir::MlirOp>`, `mlir::Value`,
        `mlir::SmallVector<mlir::MlirOp>`), so explicit types make each
        intermediate value immediately clear.
    *   Follow [dynamism guidelines](../tt-support-dynamism/SKILL.md) for
        bounded dynamism.
    *   **Scalar promotion and compilation cache keys (`PromoteScalar`,
        `param_keys`, `IgnoreInCacheKey`)**:
        *   Promote `at::Scalar`, `std::optional<at::Scalar>`, or
            `at::ArrayRef<at::Scalar>` via `PromoteScalar(...)` *before*
            `TT_KERNEL` so scalar value changes do not trigger recompilation
            (promote only on branches that actually dispatch tensor computation,
            as debug builds assert `.GetTensor()` was called on every
            `PromotedScalar` unless `.AvoidPromoting(...)` applies). Use
            `.AvoidPromoting(...)` sparingly: skipping arithmetic for a special
            scalar value (such as `ScalarValue::kZero`) breaks `NaN` and
            `0 * ±inf -> NaN` propagation unless the PyTorch/CUDA spec
            explicitly ignores that operand (e.g., `beta == 0` in `addmm`).
        *   Pass the exact kernel parameter list to `TT_KERNEL` and forward
            `std::move(param_keys)` into `.op_param_cache_keys`. Pass `_` in
            place of `param_keys` only when no non-Tensor parameter affects
            StableHLO; **do NOT add `(void)param_keys;`** (`TT_KERNEL` handles
            it).
        *   Wrap a non-Tensor parameter in `IgnoreInCacheKey(arg, "<reason>")`
            *only* when it cannot change the compiled StableHLO graph
            (`"Unused"`, `"Doesn't affect SHLO"` for host/memory-only options,
            or `"Delegates to <Op>"` when returning another `Aten*` kernel that
            hashes it). Never wrap `at::Tensor`/`TensorList` (already hashed by
            the dispatcher) or any parameter that alters StableHLO ops,
            attributes, dtypes, or control flow.
    *   **Always use `DispatchOpOut` for out-variant and in-place ops**: out-
        variant (`Aten*Out`) and in-place (`Aten*Inplace`) ops **MUST** use
        `DispatchOpOut<kArity, kNumOutputs>` (defined in
        `csrc/eager/op_dispatcher.h`), never `DispatchOp`, and never call
        internal buffer donation functions manually. `DispatchOpOut`
        automatically verifies and configures buffer donation in eager mode to
        reuse output memory on TPU and avoid allocating unnecessary buffers. It
        supports single-output ops (`kNumOutputs = 1`), fixed multi-output ops
        (`kNumOutputs = N`), and dynamic variadic/foreach ops
        (`kNumOutputs = kDynamicSize`). See the out-variant kernel in
        [Minimal Example](references/example_aten_kernels.cc).
    *   **Use dimension types from `csrc/common/dimension_types.h`**: Prefer
        `Dimensions`, `Strides`, and `Indices` over `std::vector<int64_t>` for
        better efficiency (avoids heap allocation for <= 6 elements). Use
        `CopyIntVector(foo)` from `csrc/common/utils.h` rather than
        `(foo.begin(), foo.end())` when copying an integer range into
        `Dimensions`, `Strides`, `Indices`, or `SmallInt64Vector`. This avoids
        repetitive iterator boilerplate and provides uniform conversion across
        integer range types (`at::IntArrayRef`, `c10::DimVector`, `absl::Span`,
        `llvm::ArrayRef`, `std::vector`).
    *   **Use `InferComputationDtype` from `csrc/common/aten_utils.h`**: Always
        use `InferComputationDtype` instead of upstream `at::toOpMathType` to
        determine the computation (opmath) dtype for an `mlir::ElementType` or
        `at::ScalarType` (including when materializing scalar operands via
        `PromotedScalar::GetTensor`). Upstream `at::toOpMathType` crashes with
        an internal assert on unsigned/sub-byte integer types (`UInt16`,
        `UInt32`, `UInt64`, `Int2`, `Int4`, `UInt2`, `UInt4`) and does not
        promote FP4 to F32 for XLA HLO.
    *   **Keep kernel headers minimal**: The kernel header
        (`<op>_aten_kernels.h`) should declare only functions that are
        registered in `csrc/eager/tpu_aten_kernels.cc` or called from another
        translation unit. Put all other helpers in an anonymous namespace in the
        `.cc`, and don't declare functions you don't define.
    *   **Backward kernels**: Check `output_mask[i]` before computing each
        gradient and check `.defined()` on optional `Tensor` inputs (such as
        `weight` or `bias`).
    *   **C++ sink moves, `const` definitions, and switches**: Keep `std::move`
        on last-use `DeviceBufferRef` sink arguments to `MakeTensor` /
        `MakeStorage` / `MakeDataPtr`, pass read-only `absl::Span<const T>` by
        value, keep `const` on by-value parameters in `.cc` *definitions* while
        omitting top-level `const` on `.h` *declarations*, and omit `default:`
        on exhaustive enum/`ScalarType` switches so new enumerators are caught
        at compile time.
    *   **Proactive Dependency Analysis**: Analyze header files and proactively
        include all necessary dependencies in `BUILD` files before running
        tests. Avoid iterative trial-and-error failures.
    *   **License Headers**: Use the current year in all new file license
        headers. You can find the current year from your environment metadata or
        by running the command `date +%Y`. In copied/moved/edited files,
        preserve the original copyright year.
    *   **Formatting**: Strictly check for extraneous spaces and use
        Python-style comments (`#`) in `BUILD` files (avoid C-style comments).
*   **TPU Efficiency & Precision**:
    *   Verify choice of StableHLO/CHLO ops for efficient TPU performance (avoid
        unnecessary reshapes).
    *   Avoid intermediate materialization that leads to precision loss.
    *   Ensure careful handling of accumulation types and element type
        conversions: never upcast float host scalars to `float64`; for
        `Dot`/`DotGeneral`, wire `GetAndAddPrecisionTo(param_keys)` and account
        for TPU generation precision toggles and StableHLO dot attributes
        (typically `float32` accumulation for `fp16`/`bf16`/`fp4`, whereas
        quantized and low precision integer/FP8 matmuls follow separate rules
        such as `int32` accumulation for `int8` or native FP8 operands with
        explicit scale and dequantization handling).
    *   Preserve IEEE-754 edge semantics: preserve `-0.0` signbits via
        `TOTALORDER` comparison or integer bitcast sign extraction (plain
        `compare(x, 0.0)` treats `-0.0 == +0.0`; check strict `GT` vs `GE` at
        `0.0` in activation backward ops; `EncodeParamCacheKey(double)` in
        `csrc/common/cache_key.h` already distinguishes `-0.0` from `+0.0` in
        `OpParamCacheKeys`, so avoid `.AvoidPromoting(ScalarValue::kZero)` or
        collapsing `0.0` in custom keys when `-0.0` and `+0.0` differ), use
        `Expm1` / `Log1p` near zero instead of `Exp(x) - 1`, and guard `±inf`
        (`0 * inf -> NaN`) and size-0 reduction/batch divisions
        (`0 / 0 -> NaN`).
    *   **Avoid 64-bit (`i64`/`u64`/`f64`/`c128`) X64-rewriter HLO blowup**: TPU
        lacks native 64-bit arithmetic, so XLA's X64 rewriter splits
        `i64`/`u64`/`f64` into `(low, high)` 32-bit pairs (and complex rewriting
        first splits `c128` into two `f64`s) and inlines thousands of flat HLO
        ops for `i64`/`u64` div/rem (~7.3k ops each; ~14.7k for div+rem) and
        `f64` transcendentals (`power` ~2.6k, `atan2` ~1.85k), inflating compile
        time:
        *   **Narrow `i64`/`u64` div/rem to `i32` whenever safe**: For index or
            bin math where values are guaranteed to fit in 32 bits (e.g.,
            `numel <= INT32_MAX` in `UnravelIndices` in
            `csrc/ops/nonzero/nonzero.cc`, `range * bins <= INT32_MAX` in
            `BuildIndices` in `csrc/ops/histc/histc_aten_kernels.cc`), downcast
            to `i32` before dividing and cast back, keeping an `i64` fallback
            only for inputs exceeding `INT32_MAX`. When true 64-bit arithmetic
            is required, prefer `stablehlo.while` loops or bit/algebraic methods
            over general `stablehlo.divide`/`remainder` (e.g., binary GCD +
            64-bit modular inverse in `BuildLcmI64Shlo` in
            `csrc/ops/lcm/lcm_aten_kernels.cc`).
        *   **Avoid general `f64` `stablehlo.power` when a simpler exact
            lowering exists**: Use binary exponentiation (repeated `multiply`)
            for known/small integer exponents (e.g., `BuildZeta` in
            `csrc/ops/polygamma/polygamma_aten_kernels.cc`), and IEEE-754
            exponent bitcasts (`BitcastConvert`) for scaling by powers of 2
            (e.g., `BuildLdexpShlo` in `csrc/ops/binary_aten_kernels.cc`).
        *   **Split monolithic multi-stage `f64` ops**: For large multi-stage
            `f64` ops, factor stages into modular cached `DispatchOp` calls
            (`OpSplitMode::kSplitBoth`) so each stage compiles faster and can be
            reused across shapes (e.g., `DispatchCompleteQrF64` and the `F64`
            stage helpers in `csrc/ops/linalg/linalg_svd_kernels.cc`).

See [Minimal Example](references/example_aten_kernels.cc) for a reference
implementation.

### 2. Register Operator

*   Register the op in `csrc/eager/tpu_aten_kernels.cc`.
*   Update `csrc/ops/op_names.h` and `csrc/ops/op_names.cc` alphabetically.
*   Update `tests/native_functions_data.py`.
*   Run `bazel test //tests:native_functions_test` to verify registration.

### 3. Testing

*   Remove `@op_testing.unimplemented_on_tpu` from the existing `test_<op>` stub
    in `tests/ops_test.py` once the op is implemented, and follow
    [testing skill](../tt-write-tests/SKILL.md) for TDD and test locations.
*   **Run sanitizer tests and monitor for timeouts**: Run targeted tests for new
    ops (and changes touching 64-bit lowerings) under ASAN when available before
    landing to verify they do not time out. Sanitizers amplify host compile time
    ~10×–30×, serving as an early warning signal for hidden HLO blowups.

### 4. PyTorch Multi-Version Compatibility

TorchTPU builds and tests against multiple PyTorch versions in CI (including
mid-cycle nightly builds whose `(major, minor)` version may already match a
release before newer ops land). When implementing an operator introduced or
changed in a newer PyTorch version `(M, m)`:

*   **C++ guards**: Wrap declarations, definitions, and `TORCH_LIBRARY_IMPL`
    registrations in `#if TT_TORCH_VERSION_GE(M, m)` from
    `csrc/common/macro_utils.h`. Place the guard *inside* `#ifndef` include
    guards and keep `namespace torch_tpu { ... }` balanced so older PyTorch
    builds compile cleanly. In `csrc/eager/tpu_aten_kernels.cc` (`PrivateUse1`,
    `AutogradPrivateUse1`, and non-`aten` namespaces) and
    `csrc/eager/amp_policies.cc` (wrapping both the `ATen/ops/*_ops.h` include
    and `TT_AMP_POLICY`), place guarded entries *outside* the sorted
    registration blocks. Non-`aten` C++ `TORCH_LIBRARY_IMPL` blocks for upstream
    Python `custom_op`s (e.g., `torch_nn::*`) must be guarded to the version
    where the schema stabilized; `csrc/ops/op_names.{h,cc}` enums do not need
    guards. Because `tests/error_coverage_lib.py` scans every `.cc` and `.h`
    file standalone without following `#include`, wrap every version-gated error
    macro in `#if TT_TORCH_VERSION_GE(M, m)` directly in the file where it lives
    (guarding only `tpu_aten_kernels.cc` is insufficient).
*   **OpInfo tests (`tests/ops_test.py`, `tests/op_testing.py`)**: Decorate
    newer-op tests with `@op_testing.min_torch_version((M, m), require_attr=...,
    require_opinfo=...)` (for example, `require_attr="ops.aten.<op>.<overload>"`
    or `require_opinfo=("<op>", "<variant>")`) so older releases and mid-cycle
    nightlies skip cleanly across all test modes and inspection tests. When
    adding custom `OpInfo`s to `_ADDITIONAL_TORCH_TPU_OPS`, conditionally
    include them inline (for example,
    `*((OpInfo(...),) if test_utils.has_torch_attr(...) else ())`). When an
    existing 2.11+ op gains a newer `.out` overload or golden recipe, gate
    `supports_out=test_utils.has_torch_attr("ops.aten.<op>.out")` and filter
    newer golden samples with a version-gated `skip_if`.
*   **Unit, error, and dynamism tests (`tests/ops_unit_test.py`,
    `tests/errors_test.py`, `tests/tpu_errors_test.py`, `tests/dynamism/`)**:
    Decorate test classes or methods with
    `@test_utils.skip_if_torch_lt((M, m), require_attr=...)`. On parameterized
    methods, place `@test_utils.skip_if_torch_lt` **below** `@parameterized.*`
    (or on the test class). For lazily-imported Python custom ops (e.g.,
    `torch_nn::*`, which have no dispatcher schema until imported), gate on an
    eager public symbol or submodule path (e.g.,
    `"nn.LinearCrossEntropyOptions"` or
    `"nn.modules.linear_cross_entropy.<sym>"`). Note that `torch.foreach.*`
    landed in PyTorch 2.15 while `torch._foreach_*` ops span 2.11–2.14.
*   **Dynamism deny lists (`tests/dynamism_test_utils.py`,
    `tests/ops_test.py`)**: Gate entries for newer ops with
    `**dynamism_test_utils.if_torch_ge((M, m), {...}, require_attr="...")`. Use
    a trailing dot (`"<op>."`) in `DYNAMISM_DENY_LISTS` /
    `DYNAMISM_NOT_APPLICABLE_OPS` to deny-list only the unnamed base variant of
    an op that also has named variants.
*   **Meta overrides
    (`src/torch_tpu/_internal/compile/meta_registration_overrides.py`,
    `src/torch_tpu/_internal/compile/grouped_mm_meta.py`)**: Register overrides
    through `meta_registration_overrides.register_meta_override(op_name, fn,
    overload=..., namespace=..., tpu_only=...)`, which safely no-ops without
    mutating `torch.ops` when the op or overload is absent in the active PyTorch
    version.
*   **Optional dtypes**: Resolve newer low-precision `torch.<dtype>` attributes
    via `getattr(torch, name, None)` (or check
    `dtype.is_floating_point and dtype.itemsize < 2`) instead of referencing
    them unconditionally at import time.

### 5. Code Health and Formatting

*   Follow [tt-create-change](../tt-create-change/SKILL.md) for formatting
    (`nox -s format`), opening the pull request early, and post-push validation.
