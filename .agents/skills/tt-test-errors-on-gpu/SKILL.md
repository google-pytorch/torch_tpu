---
name: tt-test-errors-on-gpu
description: >-
  Adapts an existing TPU error test method from tpu_errors_test.py to
  errors_test.py and analyzes its GPU behavior to classify cross-device parity.
  Use when investigating whether a specific existing error test in
  tpu_errors_test.py would pass on GPU or can migrate to errors_test.py.
  Don't use for authoring new error tests from scratch, choosing initial test
  placement (errors_test.py vs tpu_errors_test.py), formatting C++ error
  messages or et.assert_raises_message calls (use tt-write-error-tests),
  permanently applying migration edits across test files, or standard unit
  testing (use tt-write-tests).
---

# Test Errors on GPU

This skill evaluates whether an error test currently residing in
`tests/tpu_errors_test.py` (or already moved to `tests/errors_test.py`) can be
permanently moved to `tests/errors_test.py` for cross-device TPU vs. GPU parity
validation.

## Input

*   `<TEST_NAME>` (required): Error test method name (e.g.,
    `test_jagged_offsets_not_int64`).
*   `<OUTPUT_DIR>` (optional): Directory where logs and the analysis report are
    written. If omitted, defaults to `<TEST_NAME>/` inside your agent scratchpad
    directory outside the repository tree (or, if your environment has no
    dedicated scratchpad, allocate an owner-only `0700` directory with
    `mktemp -d "${TMPDIR:-/tmp}/test-errors-on-gpu.XXXXXX"` and use its
    `<TEST_NAME>/` subdirectory, i.e., `test-errors-on-gpu.XXXXXX/<TEST_NAME>`).
    Always report the resolved `<OUTPUT_DIR>` path (and explicitly note when the
    default directory was used) to the user.

## Step-by-Step Workflow

### Step 1: Locate Candidate Test & Check Location

Check where `<TEST_NAME>` is currently defined:

1.  **Search Locations**:
    *   **(a) `tpu_errors_test.py`**: Search for `<TEST_NAME>` in
        `tests/tpu_errors_test.py`.
    *   **(b) `errors_test.py`**: Search for `<TEST_NAME>` in
        `tests/errors_test.py`.
2.  **Branch by Location**:
    *   **If on (a) `tpu_errors_test.py`**: Determine the start and end line
        numbers of the entire test method in `tests/tpu_errors_test.py`
        (including any docstrings or decorators like `@et.why_tpu_only(...)`).
        Proceed to **Step 2** to adapt and move/copy the test to
        `tests/errors_test.py`.
    *   **If on (b) `errors_test.py`**: The test is already present in
        `tests/errors_test.py`. Skip **Step 2** and proceed directly to **Step
        3: Verify on TPU**.

### Step 2: Adapt and Copy Test to `errors_test.py`

Copy and adapt the test method to the bottom of the `TpuVsGpuErrorTest` class in
`tests/errors_test.py`:

1.  **Adapt and Append**:
    *   Copy the test from `tests/tpu_errors_test.py`.
    *   Append it to the bottom of the `TpuVsGpuErrorTest` class in
        `tests/errors_test.py`.
    *   Remove `@et.why_tpu_only(...)`: TPU-only decorators are banned in
        `tests/errors_test.py`.
    *   Make device-agnostic: replace hard-coded `"tpu"` strings with
        `device=et.device()`, replace `torch.tpu` references with
        `torch.get_device_module(device)`, and find an analogous
        `torch.cuda.<CUDAFN>` for any `torch.tpu.<TPUFN>`.
    *   Set `gpu=""` as a temporary placeholder: in each
        `et.assert_raises_message(...)` call, pass `gpu=""` so the test runs on
        GPU and prints the actual GPU error message in `1-output.txt` (TPU and
        GPU error messages are independent; the actual `gpu=` message is
        determined later in Steps 5–8).
2.  **Verify Edit**: Inspect the bottom of `TpuVsGpuErrorTest` in
    `tests/errors_test.py` to ensure clean indentation and syntax.

### Step 3: Verify on TPU

Confirm the adapted test executes and passes on TPU under `opt` compilation mode
(errors must be reproducible in `opt`):

```bash
bazel test --compilation_mode=opt //tests:errors_test_tpu \
  --test_filter="*<TEST_NAME>*" \
  --test_sharding_strategy=disabled
```

*   The Bazel command must return exit code 0.
*   If it fails on TPU, inspect the failure, fix any syntax or parameter issues,
    and re-verify before proceeding.

### Step 4: Run on GPU & Capture Logs

Execute the test against the GPU target under `opt` compilation mode (so
debug-only checks are compiled out) and capture the complete raw log:

1.  **Create output directory**: Create `<OUTPUT_DIR>` if it does not already
    exist (never write inside the repository tree).
2.  **Run with Bazel and capture output**:

    ```bash
    bazel test --config=cuda --compilation_mode=opt //tests:errors_test_gpu \
      --test_filter="*<TEST_NAME>*" \
      --test_sharding_strategy=disabled \
      --test_output=all > "<OUTPUT_DIR>/1-output.txt" 2>&1
    ```
3.  **Wait asynchronously**: Wait for the background task to complete (do not
    busy-poll).

### Step 5: Classify Diagnostic Case

Inspect `<OUTPUT_DIR>/1-output.txt` and identify which diagnostic case occurred
on GPU:

*   **`NoExceptionRaised`**: PyTorch on CUDA executed the operation successfully
    without raising any exception (the op ran to completion).
*   **`ExceptionMismatch`**: GPU raised an exception that did not match `gpu=`
    (including the temporary `gpu=""` placeholder from Step 2).
*   **`PredictableCrash`**: GPU deterministically crashed the process (non-zero
    exit code) or triggered a CUDA device-side assert, such as a fatal abort or
    assertion failure (e.g., `CUDA_KERNEL_ASSERT`, `CUDA_KERNEL_ASSERT_MSG`,
    `abort()`, `std::terminate()`, `LOG(FATAL)`, `ABSL_CHECK*`), integer
    division by zero (`SIGFPE`), or a null-pointer dereference (`SIGSEGV`).
*   **`OOBAccessCrash`**: GPU crashed or faulted due to an out-of-bounds memory
    access or uninitialized memory read (e.g., host OOB array/stride access,
    device OOB access, uninitialized memory read, or non-null `SIGSEGV`).

### Step 6: CUDA Kernel Location

Locate the PyTorch C++ kernel declaration and dispatch implementations for the
op being tested in the PyTorch source repository:

1.  **Kernel function name and available dispatch options**:
    *   Search for the operator in PyTorch's native function registry:
        `aten/src/ATen/native/native_functions.yaml`.
    *   Identify the kernel function name and the dispatch entries registered
        for it (e.g., `CUDA`, `CompositeExplicitAutograd`,
        `CompositeImplicitAutograd`).
2.  **CUDA dispatch implementation**:
    *   If registered for CUDA, find the kernel implementation file (usually
        under `aten/src/ATen/native/cuda/`).
3.  **Composite dispatch implementation**:
    *   If registered as composite, find the dispatch implementation file
        (usually under `aten/src/ATen/native/`).

### Step 7: What's Wrong About the Test Setup, i.e. Inputs?

Analyze the test method and its inputs to answer two questions:

1.  **What is the op supposed to do?**: Understand the op's intended behavior,
    expected tensor arguments, shapes, and data types.
2.  **What's wrong about the inputs? Or, what are we testing?**: Identify the
    specific invalid condition or invariant the test intends to exercise (e.g.,
    mismatched dimensions, out-of-bounds indices, unsupported dtype, negative
    sizes, or invalid stride).

### Step 8: Class-Specific Analysis & Outcome

Perform root cause analysis specific to the diagnostic case identified in Step
5:

#### Class: `NoExceptionRaised`

Analysis should answer:

1.  **Is the current test setup supported by CUDA?**
    *   If so: Look for proof that the test setup is supported by CUDA (e.g.,
        `AT_DISPATCH*` macros, execution paths specific to this case, etc.).
    *   **Outcome**: `Not-Movable`. Proceed to Step 9.
2.  **Otherwise, we assume the input is invalid for the given op**:
    *   **Is it an internal op that assumes its inputs are already validated?**
        (e.g., a specialized version of a public op that uses cuBLAS, which is
        expected to be called only inside the kernel of the public op that will
        dispatch to the appropriate kernel).
    *   **What aspect of the output computation is wrong?** (e.g., out-of-bounds
        reads/writes, silent data corruption, input data left incorrectly
        unused, or wrong output values). Collect code location/snippets as
        proof.
    *   **Outcome**: `Not-Movable`. Proceed to Step 9.

#### Class: `ExceptionMismatch`

Analysis should answer:

1.  **Is the GPU error message related to the TPU one?**
    *   Check if both errors enforce the same invariant (e.g., dimension
        mismatch or unsupported type), whether wording or exception class
        matches or differs slightly.
    *   If so:
        *   **Outcome**: `Movable`. Proceed to Step 9.
2.  **Is it even possible to get a related GPU error calling this op?**
    *   If so:
        *   Find the inputs' characteristics (shapes, dtypes, values, etc.) that
            would be necessary so that execution gets to that error check, and
            that error check condition fails (i.e. triggers).
        *   List all characteristics that the current inputs don't satisfy, and
            the corresponding diff necessary to fix that.
        *   If such a list is satisfiable (i.e., not an impossible condition):
            *   **Outcome**: `MaybeMovable` (modifying inputs for GPU may alter
                or bypass the original TPU error check; downstream verification
                must confirm the same TPU check still triggers). Proceed to
                Step 9.
    *   **Outcome**: `Not-Movable`. Proceed to Step 9.

#### Class: `PredictableCrash`

Analysis should answer:

1.  **Locate the crash site**:
    *   Identify the exact crash site in the CUDA kernel or ATen C++ source
        (file and line) and its mechanism: a fatal abort or assertion failure
        (e.g., `CUDA_KERNEL_ASSERT`, `CUDA_KERNEL_ASSERT_MSG`, `abort()`,
        `std::terminate()`, `LOG(FATAL)`, `ABSL_CHECK*`), integer division by
        zero (`SIGFPE`), or a null-pointer dereference (`SIGSEGV`).
2.  **Outcome**: `Movable` (using `@et.gpu_crashes_or_raises("<reason>")` in
    `errors_test.py` per `tt-write-error-tests`).
    *   Draft a concise technical reason in plain prose (e.g.,
        `"CUDA crashes with SIGFPE when num_heads == 0"`).
    *   Omit `gpu=` in `et.assert_raises_message(...)`: `tests/error_testing.py`
        does not enforce `gpu=` when `@et.gpu_crashes_or_raises(...)` is
        present. If the failure deterministically raises a known Python
        exception message rather than aborting, classify it under
        `ExceptionMismatch` and assert `gpu=` without
        `@et.gpu_crashes_or_raises`.
    *   Proceed to Step 9.

#### Class: `OOBAccessCrash`

Analysis should answer:

1.  **Locate the out-of-bounds or uninitialized-read site**:
    *   Identify the exact out-of-bounds access, uninitialized read, or illegal
        memory access in the CUDA kernel or ATen C++ source (file and line).
2.  **Determine whether the crash (or an exception) is deterministic**:
    *   **Deterministic OOB fault or check on invalid OOB data**: Execution
        reliably faults on GPU (e.g., guaranteed `SIGSEGV` or unmapped OOB
        fault), or accesses out-of-bounds/uninitialized data and uses that
        invalid data in an error-check condition (e.g.,
        `TORCH_CHECK(IsComplex(tlist[size]), ...)` where `tlist[size]` reads OOB
        data and uses it in the condition), **unless** this test was already
        moved back to `tpu_errors_test.py` due to flakiness.
        *   **Outcome**: `Movable` (using
            `@et.gpu_crashes_or_raises("<reason>")` in `errors_test.py` per
            `tt-write-error-tests`, omitting `gpu=`). Draft a concise technical
            reason in plain prose. Proceed to Step 9.
    *   **Non-deterministic OOB UB that can silently complete (or previously
        moved back for flakiness)**: The test was already moved back to
        `tpu_errors_test.py` due to flakiness, or execution performs an
        out-of-bounds read/write or reads uninitialized GPU memory whose garbage
        value can pass subsequent checks if the OOB address happens to be
        mapped, allowing the op to complete without crashing or raising (which
        would flake with `NoExceptionRaisedError` even under
        `@et.gpu_crashes_or_raises`).
        *   **Outcome**: `Not-Movable`. Proceed to Step 9.

### Step 9: Author Report, Clean Up, & Summary of Findings

1.  **Write Report**: Write the findings from the earlier steps to
    `<OUTPUT_DIR>/2-analysis.md` using the structure in
    [Analysis Report Template](assets/analysis_report_template.md).

2.  **Revert Temporary Workspace Edit**: If `<TEST_NAME>` came from
    `tests/tpu_errors_test.py` (Step 1 branch (a)), revert the temporary Step 2
    addition by removing the copied `<TEST_NAME>` test method from
    `tests/errors_test.py` so the repository stays clean and `errors_test_gpu`
    is not broken. If `<TEST_NAME>` was already in `tests/errors_test.py` (Step
    1 branch (b)), leave `tests/errors_test.py` untouched.

#### Summary of Findings to the User

Present a concise final summary to the user:

*   State the test name and source location.
*   State the diagnostic case (`NoExceptionRaised`, `ExceptionMismatch`,
    `PredictableCrash`, or `OOBAccessCrash`).
*   State the classified `Outcome` (`Movable`, `MaybeMovable`, or `Not-Movable`)
    along with a one-sentence core technical justification (and the recommended
    `@et.gpu_crashes_or_raises("<reason>")` reason if applicable).
*   If `Outcome` is `MaybeMovable`, include the proposed input diff and
    explicitly explain that modifying inputs for GPU may alter or bypass the
    original TPU error check, so downstream verification must confirm the same
    TPU check still triggers.
*   Report the resolved `<OUTPUT_DIR>` path (and note if the default directory
    was used) and point the user to `<OUTPUT_DIR>/2-analysis.md` for full
    details.
