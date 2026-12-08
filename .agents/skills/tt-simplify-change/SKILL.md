---
name: tt-simplify-change
description: >-
  Shrinks a finished TorchTPU change by giving its diff to a fresh subagent
  whose only goal is the smallest diff that still meets the requirement and
  passes the same tests, then applying the cuts that hold up. Use once a new
  change's tests pass and before it is sent for review, when a diff exceeds
  its size budget, or when the user or another agent asks to simplify, slim
  down, or de-bloat a change, even one already out for review. Don't use for
  addressing review comments or presubmit failures (change only what they ask)
  or for reviewing someone else's change (use tt-review-code).
---

# Simplifying a Change

The agent that wrote a change is the worst judge of what it can lose: it
remembers why each line seemed useful. This skill gets that judgment from an
agent that never saw the reasoning and is asked to do the opposite of the
author: delete.

## When to Run

*   Once for every new change, after its tests pass and before it is sent for
    review. A change stays new until it is first sent for review: uploading it,
    reworking it, or redesigning it at the user's request doesn't make it an
    existing change, so a change that was uploaded or reworked before being sent
    still needs this step, run on its final diff.
*   Whenever a change's diff exceeds about twice its size budget (see "Write the
    Least Code That Works" in `AGENTS.md`).

Skip it for changes under about 50 changed non-test lines, pure moves or
renames, generated files, and updates that address review comments, unless the
user or another agent explicitly asks to simplify the change.

## Step 1. Gather the Inputs

Collect exactly these, and nothing else:

1.  **Requirement**: the task as the user stated it, quoted verbatim, plus any
    constraints a reviewer or the user added.
2.  **Diff**: the full diff of the change against its parent.
3.  **Tests**: the test commands that verify the change.

Leave out your plan, your reasons for each piece, and your conversation history.
Those are what anchor the author to the current size.

## Step 2. Run the Simplifier

Start a new subagent with **fresh context**: not forked from your conversation,
read-only, with search tools. Give it the inputs and this prompt:

```text
Your only goal is to make this change as small as possible. Assume the author
over-built it. Find the smallest diff that fully meets the requirement and
still passes the tests.

For every hunk, ask in order: Can it be deleted? Can existing code in the
repository or an upstream library (PyTorch, JAX, Abseil, MLIR) replace it? Can
it be inlined? Can it be merged with a sibling (e.g. near-duplicate tests into
one parameterized test)? Apply "Write the Least Code That Works" in
AGENTS.md.

Keep: input validation where input enters the system (public APIs and ATen
kernels, where PyTorch parity requires it), and tests of behavior that the
requirement adds.

Propose only cuts. Don't rename, restyle, or reorder, and don't propose
additions, except a shorter replacement for code you cut.

Reply with a list of cuts. For each: the file and line range, the action
(delete, replace with <code>, inline into <place>, or merge with <place>), the
net lines saved, and why it is safe. End with the estimated changed non-test
lines after all cuts. Reply with an empty list only if no hunk can go.
```

## Step 3. Apply the Cuts

1.  **Apply every cut by default.** Reject a cut only if it would break the
    requirement or a test of required behavior. Don't reject a cut because the
    code "might be useful later". If a test fails only because it tested code
    that was cut, delete the test too.
2.  **Rerun the tests** and fix anything the cuts broke.
3.  **Report** to the user (or the orchestrator) the changed non-test lines
    before and after, and each rejected cut with a one-line reason.

Run one round. Run a second round only if the diff still exceeds about twice its
size budget.
