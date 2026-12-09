---
name: tt-fix-test-timeouts
description: >-
  Diagnoses and fixes repeatable Bazel test TIMEOUT failures (including
  sanitizer timeouts such as TSAN) in TorchTPU. Verifies active progress in the
  test logs to separate genuine slowness from stalls or deadlocks, explores
  root-cause test fixes first before falling back to the narrowest mitigation
  (`shard_count`, `timeout`, per-method `skip_if_*san`, or sanitizer `tags`),
  and verifies all shards under the failing build config. Use when a TorchTPU
  Bazel test target hits `TIMEOUT` in CI or sanitizer runs. Don't use for test
  OOMs, stalls/deadlocks, or in-test subprocess wait failures with
  `status: "FAILED"`.
---

# TorchTPU Fixing Test Timeouts

Diagnose and fix repeatable Bazel `TIMEOUT` test failures in TorchTPU without
masking deadlocks, stalls, or OOMs.

## 1. Confirm Genuine Slowness in the Test Log

Before changing any `BUILD` attribute or skipping a test, read the timed-out
shard's test log (the GitHub Actions job log, or `bazel-testlogs/<target>/`
locally) to verify the test was actively running cases rather than stalled or
deadlocked:

*   **Stall or deadlock**: stop and treat it as a code bug, not a timeout tuning
    issue.
*   **In-test subprocess wait failure** (e.g. `status: "FAILED"` from a short
    `proc.join(timeout=...)` under `*san` `spawn`): treat it as a code bug.
*   **OOM**: out of scope for this skill; tell the user that OOMs are out of
    scope for timeout fixes, never raise memory limits to work around OOMs, and
    report them instead.

Only proceed when the test log shows steady test-case progress and the timeout
either reproduces locally or occurred on at least two recent runs.

## 2. Explore Proper Fixes First

Before changing `BUILD` attributes or skipping tests, inspect the slow test code
and test-case timings to fix the underlying slowness when practical:

*   **Remove or shrink `sleep` calls**: replace arbitrary `time.sleep(...)`
    waits with condition polling or event synchronization.
*   **Remove redundant tests**: trim duplicate dtype, shape, or parameter
    combinations that exercise the same code path without adding coverage.
*   **Optimize slow test code**: cut unnecessary iterations, oversized tensors,
    or repeated setup and compilation inside test loops.

## 3. Fall Back to the Narrowest Mitigation

Only when proper fixes are not enough or are impractical for the target, pick
the first mitigation that resolves the timeout:

1.  **Raise `shard_count`** when the target has multiple test cases. Set
    `shard_count` to the smallest value that keeps every shard comfortably under
    its timeout, up to `50`.
2.  **Raise `timeout`** up to `"long"`. Never set `timeout = "eternal"` or
    `size = "enormous"`.
3.  **Skip slow methods under `*san`**: if a few slow Python test methods
    dominate a shard, or the target is already at `shard_count = 50` and
    `timeout = "long"`, skip only those methods with
    `@test_utils.skip_if_tsan(...)` (or `skip_if_asan` / `skip_if_msan`), citing
    a tracking GitHub issue or the failing CI run.
4.  **Tag fallback (`notsan` / `noasan` / `nomsan`)**: add `"notsan"`,
    `"noasan"`, or `"nomsan"` to `tags` with a `TODO` only when per-method
    skipping is not possible (such as C++ targets).

## 4. Verify All Shards Locally

Run the full target **without** `--test_filter` or
`--test_sharding_strategy=disabled` under the failing config, e.g.
`--config=ci_cpu`, or for TSAN (per `.github/workflows/tsan.yml`)
`--config=ci_cpu_tsan --config=tsan_cc` for C++ tests and
`--config=ci_cpu_tsan --config=tsan_py --run_under=//ci/configs:tsan_wrapper`
for Python tests (see `.bazelrc` for the CI configs):

```bash
bazel test <target> <failing_config_flags>
```

Confirm every shard passes and finishes comfortably under its timeout.

## 5. Document the Evidence in the Pull Request Description

Link the failing GitHub Actions run and quote the timed-out shard and observed
test durations showing active progress rather than a stall or deadlock.
