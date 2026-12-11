# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Target accelerator compatibility and run_on configuration specifications."""

load(
    "//build_files:accelerator_specification_internal.bzl",
    # go/keep-sorted start
    _ALL_TPUS = "ALL_TPUS",
    _ALL_TPU_MODELS = "ALL_TPU_MODELS",
    _ANY_TPU = "ANY_TPU",
    _TPU_GENERATION_TO_MODELS = "TPU_GENERATION_TO_MODELS",
    _TPU_GENERATION_TO_NUMBER = "TPU_GENERATION_TO_NUMBER",
    _TPU_MODELS = "TPU_MODELS",
    _accelerator_config = "accelerator_config",
    _expand_tpu_names = "expand_tpu_names",
    _immutable_workflow_configuration = "immutable_workflow_configuration",
    _validate_workflow_configuration = "validate_workflow_configuration",
    # go/keep-sorted end
)

visibility(
    [
        "//...",
        # Visibility is not ignored for .bzl loads in experimental
        # unlike regular targets.
        # copybara:uncomment "//experimental/users/...",
    ],
)

# Sentinel constants for run_on_config() (e.g. `run_on_config(presubmit = ANY_TPU, ...)`).
# `ANY_TPU`: Run workflow on any one TPU model, the same for every workflow that uses `ANY_TPU`: the
#   preferred TPU model of the first workflow (presubmit, postsubmit, nightly) that lists TPU
#   models, or else the preferred compatible TPU model.
# `ALL_TPUS`: Run workflow on all compatible TPU models.
ANY_TPU = _ANY_TPU
ALL_TPUS = _ALL_TPUS

def tpus(
        *,
        since = None,
        only = None,
        exclude = None,
        min_chips = 1,
        sparsecore = False):
    """Returns a TPU compatibility specification matching the given constraints.

    Called with no arguments, `tpus()` matches every TPU model with `min_chips = 1`,
    and each argument narrows that set further (logical AND).

    Args:
        since: Optional bare TPU generation string (e.g. "v5", "v6", "v7")
            specifying the minimum generation (inclusive). Cannot be combined
            with `only`, and cannot be a specific variant like "v5e".
        only: Optional non-empty list of TPU model or generation names to
            include (e.g. `["v5e", "v7x"]` or `["v5"]`). Cannot be combined
            with `since` or `exclude`.
        exclude: Optional list of TPU model or generation names to exclude
            (e.g. `["v7x"]` or `["v5"]`). Cannot be combined with `only`.
        min_chips: Minimum number of TPU chips required on a single host
            (defaults to 1). Narrows the set to models whose host topology
            supports at least `min_chips` chips (`v5e` and `v6e` support up to
            8 chips; `v5p` and `v7x` support up to 4 chips).
        sparsecore: Whether the test needs SparseCore (defaults to False). If
            True, narrows the set to models that have SparseCore.

    Returns:
        An immutable struct with `models` (non-empty tuple of TPU model strings) and `min_chips`.
    """
    if only != None and (since != None or exclude != None):
        fail("Cannot combine 'only' with 'since' or 'exclude' in tpus().")

    if type(min_chips) != "int" or min_chips < 1:
        fail("'min_chips' in tpus() must be a positive integer, got: %s" % repr(min_chips))

    if type(sparsecore) != "bool":
        fail("'sparsecore' in tpus() must be a boolean, got: %s" % repr(sparsecore))

    models = [m for m in _ALL_TPU_MODELS if _TPU_MODELS[m]["max_chips"] >= min_chips]

    if sparsecore:
        models = [m for m in models if _TPU_MODELS[m]["has_sparsecore"]]

    if since != None:
        if type(since) != "string" or since not in _TPU_GENERATION_TO_NUMBER:
            fail("Invalid 'since' value %s in tpus(). 'since' must be a bare TPU generation (%s), not a variant." % (
                repr(since),
                ", ".join(_TPU_GENERATION_TO_NUMBER.keys()),
            ))
        min_gen = _TPU_GENERATION_TO_NUMBER[since]
        models = [m for m in models if _TPU_MODELS[m]["generation"] >= min_gen]

    if only != None:
        only_set = _expand_tpu_names(only, "only")
        models = [m for m in models if m in only_set]

    if exclude != None:
        exclude_set = _expand_tpu_names(exclude, "exclude")
        models = [m for m in models if m not in exclude_set]

    if not models:
        fail("tpus(since=%s, only=%s, exclude=%s, min_chips=%s, sparsecore=%s) matched no compatible TPU models." % (
            repr(since),
            repr(only),
            repr(exclude),
            repr(min_chips),
            repr(sparsecore),
        ))

    return struct(
        models = tuple(models),
        min_chips = min_chips,
    )

# Shared constant for single-chip tests that require SparseCore.
SPARSECORE_TPUS = tpus(sparsecore = True)

def tpu_config(model):
    """Creates a TPU accelerator configuration for a TPU model or generation.

    Args:
        model: Exact TPU model (e.g. "v5p") or bare generation (e.g. "v5"). If a
            bare generation is specified, it is resolved lazily against
            `compatible_accelerators` by default TPU model priority order into a
            single compatible TPU model.

    Returns:
        An immutable accelerator configuration struct for the TPU model or generation.
    """
    if model in _TPU_MODELS or model in _TPU_GENERATION_TO_MODELS:
        return _accelerator_config(accelerator_type = "tpu", model = model)
    fail("Unknown TPU model or generation %s in tpu_config(). Valid models: %s; valid generations: %s." % (
        repr(model),
        _ALL_TPU_MODELS,
        list(_TPU_GENERATION_TO_NUMBER.keys()),
    ))

def run_on_config(
        *,
        reason = None,
        presubmit = ANY_TPU,
        postsubmit = None,
        nightly = ALL_TPUS):
    """Creates a `run_on` configuration mapping CI workflows to target accelerators.

    A test that passes no `run_on` gets `run_on_config()`.

    Args:
        reason: A string explaining why a non-default `run_on` configuration is
            used, or None when using the default configuration.
        presubmit: Accelerator selection for presubmit (`ANY_TPU`, `ALL_TPUS`,
            or a list of `tpu_config()` values, including `[]`). Defaults to
            `ANY_TPU`.
        postsubmit: Accelerator selection for postsubmit (`ANY_TPU`,
            `ALL_TPUS`, or a list of `tpu_config()` values, including `[]`).
            Defaults to the CI's default postsubmit behavior.
        nightly: Accelerator selection for nightly (`ANY_TPU`, `ALL_TPUS`, or
            a list of `tpu_config()` values, including `[]`). Defaults to
            `ALL_TPUS`. Ignored by a CI that has no nightly workflow.

    Returns:
        An immutable struct with the `run_on` configuration, where each workflow is `ANY_TPU`,
        `ALL_TPUS`, or a tuple of `tpu_config()` values, and `postsubmit` is None when it is left
        to the CI.
    """
    if reason != None and (type(reason) != "string" or not reason):
        fail("'reason' in run_on_config() must be a non-empty string when provided.")
    _validate_workflow_configuration(presubmit, "presubmit")
    if postsubmit != None:
        _validate_workflow_configuration(postsubmit, "postsubmit")
    _validate_workflow_configuration(nightly, "nightly")

    if presubmit == [] and postsubmit == [] and nightly == []:
        fail("At least one workflow in run_on_config() must be non-empty.")

    has_non_default = (
        presubmit != ANY_TPU or
        postsubmit != None or
        nightly != ALL_TPUS
    )
    if has_non_default and not reason:
        fail("A non-empty 'reason' must be provided in run_on_config() when overriding default run_on settings.")

    return struct(
        reason = reason,
        presubmit = _immutable_workflow_configuration(presubmit),
        postsubmit = _immutable_workflow_configuration(postsubmit),
        nightly = _immutable_workflow_configuration(nightly),
    )
