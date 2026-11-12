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
    _ANY_TPU = "ANY_TPU",
    _run_on_config_or_error = "run_on_config_or_error",
    _tpu_config_or_error = "tpu_config_or_error",
    _tpus_or_error = "tpus_or_error",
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
# `ANY_TPU`: Run workflow on one TPU model, the same for every workflow that uses `ANY_TPU`: the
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
    specification, error = _tpus_or_error(
        since = since,
        only = only,
        exclude = exclude,
        min_chips = min_chips,
        sparsecore = sparsecore,
    )
    if error:
        fail(error)
    return specification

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
    configuration, error = _tpu_config_or_error(model)
    if error:
        fail(error)
    return configuration

def run_on_config(
        *,
        reason = None,
        presubmit = ANY_TPU,
        postsubmit = ALL_TPUS,
        nightly = ALL_TPUS):
    """Creates a `run_on` configuration mapping CI workflows to target accelerators.

    A test that passes no `run_on` gets the default of the CI that it runs in,
    which is not always `run_on_config()`.

    Args:
        reason: A string explaining why a non-default `run_on` configuration is
            used, or None when using the default configuration.
        presubmit: Accelerator selection for presubmit (`ANY_TPU`, `ALL_TPUS`,
            or a list of `tpu_config()` values, including `[]`). Defaults to
            `ANY_TPU`.
        postsubmit: Accelerator selection for postsubmit (`ANY_TPU`,
            `ALL_TPUS`, or a list of `tpu_config()` values, including `[]`).
            Defaults to `ALL_TPUS`.
        nightly: Accelerator selection for nightly (`ANY_TPU`, `ALL_TPUS`, or
            a list of `tpu_config()` values, including `[]`). Defaults to
            `ALL_TPUS`. Ignored by a CI that has no nightly workflow.

    Returns:
        An immutable struct with the `run_on` configuration, where each workflow is `ANY_TPU`,
        `ALL_TPUS`, or a tuple of `tpu_config()` values.
    """
    configuration, error = _run_on_config_or_error(
        reason = reason,
        presubmit = presubmit,
        postsubmit = postsubmit,
        nightly = nightly,
    )
    if error:
        fail(error)
    return configuration
