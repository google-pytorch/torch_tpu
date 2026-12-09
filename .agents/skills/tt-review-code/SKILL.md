---
name: tt-review-code
description: >-
  Reviews TorchTPU code for architectural complexity, C++ nuances, and readability compliance.
  Similar to a senior engineer review.
  Use when evaluating implementations for unnecessary abstractions, checking for subtle C++ bugs (like lambda capture issues or copies), spotting moved files that were recorded as a delete plus an add instead of a rename, and ensuring style compliance (naming, logs, enums) and documentation quality.
---

# TorchTPU Code Review

This skill provides comprehensive guidance for reviewing code in TorchTPU across
Complexity, C++ Nuances, and Readability (C++ and Python).

## Manual Review Gates

You MUST manually evaluate the following gates.

### 1. Formatting

*   Verify formatting (`nox -s format`) and lint (`nox -s lint`) per
    [tt-create-change](../tt-create-change/SKILL.md).

### 2. Complexity & Performance

*   **StableHLO Lowering Performance**:
    *   Research if a JAX lowering exists, and thoroughly analyze the sequence
        of StableHLO operations to suggest lowering that is more efficient or
        has mathematical expansions that lead to more accurate precision.
    *   Assume JAX lowering as the ground truth for performant code.
*   **Architectural Simplification & Anti-Bloat (Run Before Line-Level
    Checks)**:
    *   **Delete before fixing**: Evaluate whether each new file, mode, flag,
        config struct, or helper needs to exist *before* checking its internal
        edge cases. When a new feature, mode, or helper is speculative or
        unused, ask to delete it rather than asking for validation, error
        handling, or tests on it. Inactive defensive error handling on a live
        call (e.g., checking failures from a third-party API that cannot fail
        today but may in the future) is legitimate to keep or request.
    *   **No single-caller flags or pass-through structs**: Flag CLI flags,
        options dataclasses/builders, and mode switches whose values never vary
        in real repo usage or only ferry arguments between private functions in
        one file. Keep fixed settings as constants until a second real caller or
        concrete operational toggle exists.
    *   **Verify upstream defaults and existing CLIs**: Read the called SDK,
        library, or CLI before approving wrapper code. Flag custom boilerplate
        or subcommands that duplicate defaults or commands the underlying
        dependency already provides.
    *   **Strip inherited scaffolding from adapted code**: When code is adapted
        from a more general neighbor, require deleting every inherited mode,
        flag, or dependency that this package does not use.
    *   For agent skills and tooling, flag scripts or taxonomies that encode
        semantic judgment the calling agent can follow in a few lines of
        `SKILL.md` prose.
    *   Treat whole-change bloat as a blocking issue: if the diff is too large
        to review cleanly, ask to cut low-value or speculative code first and
        split what remains into smaller pull requests.
*   **Conventions**: check the change against the code style rules in
    `AGENTS.md` ("Code Style & Conventions"), in particular `const` correctness
    (on local variables, reference parameters, and by-value parameters in
    function definitions, omitting top-level `const` on by-value parameters in
    `.h` declarations per [Tip of the Week #109](https://abseil.io/tips/109)),
    `[[nodiscard]]` usage, enum-instead-of-`bool` parameters, searchable
    identifiers, fine-grained build rules, no `sys.path` manipulation or
    `ImportError` fallback shims in Python files, and comments that explain
    *why* rather than *how*.
*   **`BUILD` Test Targets & CI Jobs**: When the pull request adds or modifies
    test rules in `BUILD` files or CI job configs in `.bazelrc`, verify
    compliance with
    [tt-write-tests](../tt-write-tests/SKILL.md#ci-jobs--build-test-configuration).
*   **Test Quality, Doubles & Redundancy**: When the pull request adds or
    modifies tests (Python or C++), flag mock overuse, interaction-only
    assertions (call counts or captured arguments, including in hand-written
    fakes), literal-mirroring change-detector tests, and redundant test cases
    per [tt-write-tests](../tt-write-tests/SKILL.md#test-doubles).

### 3. C++ Nuance Review

Check for deep C++ pitfalls and correct library usage:

*   **Avoid Copies**: Prefer passing by `const &` for large inputs. Use
    `std::move` for transferring ownership. Check loop variables.
*   **Lambda Captures**: Verify captures in deferred execution contexts don't
    outlive referenced objects. Be careful with `[&]` and `[this]`.
*   **Null Pointers**: Check for potential dereferences. Use `absl::Status` or
    `absl::StatusOr`.
*   **Logging**: Use `ABSL_LOG` and `ABSL_CHECK` macros. Do NOT use bare `LOG`
    or `CHECK` macros.
*   **Initialization**: Ensure all primitive types and pointers are initialized.
*   **Custom Utilities**: Prefer TorchTPU specific utilities over raw Torch,
    MLIR, `absl`, or other standard library APIs: `csrc/common/aten_utils.h`,
    `csrc/common/error_utils.h`, `csrc/common/to_string.h`,
    `csrc/common/utils.h`, `csrc/ops/op_builder_utils.h`, and
    `csrc/eager/op_dispatcher.h` (`DispatchOpOut`).
*   **Error Messages**: When the change adds or modifies user or internal error
    checks, verify compliance with the error message rules in
    [tt-write-error-tests](../tt-write-error-tests/SKILL.md#error-message-format).
*   **Buffer Donation**:
    *   Verify that all out-variant (`Aten*Out`) and in-place (`Aten*Inplace`)
        ops use `DispatchOpOut` instead of `DispatchOp`.
    *   Confirm that internal buffer donation functions are never called
        manually in op kernels.
    *   Confirm that destination buffers are donated so that TPU memory is
        efficiently reused rather than reallocated.

### 4. Readability & Style Review

While formatting and lint are checked by `nox -s format`, `nox -s lint`, and CI,
you should still verify:

*   **Style Guides**:
    *   Review that the code follows the
        [Google C++ Style Guide](https://google.github.io/styleguide/cppguide.html).
    *   Review that the code follows the
        [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html).
*   **Actionable Feedback**: Provide specific, actionable comments on how to
    improve readability.
*   **Concise Writing**: Write comments per "Concise Writing for Humans" in
    `AGENTS.md`, and ask authors to trim pull request descriptions that violate
    it.

### 5. Documentation & Agent Instructions Review

Verify:

*   The code is adequately commented so that the API contract, code intent, and
    tricky implementation details are clear.
*   The pull request description is clear and summarizes the change well. It
    should clarify the motivation of the change and its impact.
*   The docs under `docs/` are in sync with the code. E.g. if the pull request
    changes a documented feature or environment variable, the page that
    documents it should be updated to reflect the change.
*   Any new or modified TorchTPU API surface conforms to
    `docs/developers/api_design_guide.md` and `docs/developers/api_policy.md`.
*   **Agent Instructions Single Source of Truth**: When the pull request
    modifies `AGENTS.md` or `.agents/skills/*/SKILL.md`, enforce the **Single
    Source of Truth** and **"1-Sentence Trigger + Pointer"** rules in
    `AGENTS.md` ("Writing Agent Instructions"). Multi-step workflows, CLI paths,
    templates, and checklists must live **only** in their canonical file. Flag
    any duplicated procedure in a non-canonical file and require replacing it
    with at most a 1-sentence trigger plus a link to the canonical owner.
*   **Prescriptive Rule & Lint Precision**: When the pull request adds or
    tightens rules in `AGENTS.md`, `.agents/skills/*/SKILL.md`, developer guides
    under `docs/`, or custom lint checks (`ci/tools/custom_linter/`), evaluate
    them as executable constraints from first principles (even if another skill
    uses similar wording):
    *   **Necessity (entailment)**: Flag checklist items or sub-steps that a
        simpler invariant in the same workflow already guarantees; unnecessary
        instructions bloat agent context and dilute load-bearing rules.
    *   **No overbroad bans**: When a rule uses universal prescriptions
        (`Never`, `Avoid`, `Always`, `only`, `rather than`), test it against
        legitimate workflows and existing repo usage (`rg` / `git grep`). If
        valid counterexamples exist, ask to scope the rule to the specific
        anti-pattern rather than banning the mechanism wholesale.
    *   **Self-contained invariants**: State invariants at the complete command
        or contract level rather than naming a partial subset of flags or
        undefined tooling terminology.

### 6. Moved File Review

Files are frequently relocated (e.g. an op kernel moved to another directory, a
test file renamed). A move **MUST** be recorded as a rename in git rather than
done as a delete plus a copy-paste, so that history is preserved and the diff
shows only the delta from the original.

*   **How to verify whether a file is already recorded as moved**:

    *   Run `git diff --find-renames --name-status <base>...HEAD` (e.g. with
        `origin/main` as `<base>`), or check the pull request's "Files changed"
        tab on GitHub:

        *   If the file is listed as renamed (`R<score>` in the output), **the
            move is ALREADY recorded**. Do **NOT** complain, report an
            unrecorded move, or ask the author to redo the move.
        *   A file is an addition only when listed as added (`A`).

*   Only when a file is confirmed to be an addition (`A`, not `R`):

    *   If the pull request deletes a file and adds a similar one at a new path
        as a plain addition, it is an unrecorded move. Require the author to
        record the move with `git mv`, committing the move separately from large
        edits so that git detects the rename (see Step 1 in
        [tt-create-change](../tt-create-change/SKILL.md)), and name the
        suspected source file in your comment.
    *   To locate a plausible source file, scan for structural similarity (same
        boilerplate, license header, includes, class or test-case skeleton,
        near-identical helper functions) and use `rg` or `git grep` on
        distinctive lines.

### 7. Pull request description review

*   Verify that the pull request title, description, and commit messages follow
    the TorchTPU guidelines in [tt-create-change](../tt-create-change/SKILL.md).
*   Validate both the form of the description (the sections of
    `.github/pull_request_template.md`) and the content, making sure that it
    accurately describes the changes legibly for external readers.
*   **The description must not be summary-only.** Below the one-line summary
    (the title), the description must have at least one paragraph saying what
    the change does and why, written for a reader who sees only the pull
    request. Treat this as a binary check rather than a judgement call: if the
    description body is empty, or merely restates the summary, post an
    unresolved comment asking for the motivation and impact.
*   **All links must be accessible to external readers.** A reference or URL in
    the description that they can't open is a blocking finding; ask for it to be
    removed or replaced with a public one (e.g. a GitHub issue).
*   **GitHub issue links**: Require full clickable issue URLs
    (`https://github.com/google-pytorch/torch_tpu/issues/<number>`) with a
    linking verb (`Fixes`, `Closes`, or `Part of`) rather than bare `#<number>`.
*   **High-level style**: Describe what changed, why, and its impact concisely;
    flag verbose line-by-line implementation walkthroughs that repeat the diff.
*   **Don't repeat CI.** Skip anything CI already enforces with an actionable
    error (e.g. formatting or lint). The author sees those failures without a
    review comment.

## Validation

1.  Complete each review gate.
2.  If any of the gates fail:
    -   Create a detailed list of gates that failed for feedback.
    -   Reset your state to step 1 and give feedback to the calling agent.
3.  Your review is complete when you have no additional feedback from the gates.
