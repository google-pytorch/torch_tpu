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

"""Unit tests for accelerator_specification.bzl."""

load("@rules_testing//lib:test_suite.bzl", "test_suite")
load(
    "//build_files:accelerator_specification.bzl",
    # go/keep-sorted start
    "ALL_TPUS",
    "ANY_TPU",
    "SPARSECORE_TPUS",
    "run_on_config",
    "tpu_config",
    "tpus",
    # go/keep-sorted end
)
load(
    "//build_files:accelerator_specification_internal.bzl",
    # go/keep-sorted start
    "ALL_TPU_MODELS",
    "FAILS_ON_TAGS",
    "OSS_TPU_MODELS",
    "OSS_TPU_RUNNER_CHIPS",
    "TPU_GENERATION_PREFERENCES",
    "TPU_GENERATION_TO_NUMBER",
    "TPU_MODELS",
    "TPU_MODEL_PREFERENCES",
    "TPU_MODEL_TO_GENERATION",
    "add_target_placement_tags",
    "bazel_dispatch_target_placements",
    "run_on_config_or_error",
    "runner_dispatch_target_placements",
    "specification_error",
    "tpu_config_or_error",
    "tpus_or_error",
    # go/keep-sorted end
)
load("//build_files:tpu_tags.bzl", "get_tpu_generation")

visibility("private")

def _test_tpu_catalog_invariants(env):
    """Verifies each TPU model's generation, hardware tags, and derived OSS runner tables."""

    # Expect to be updated when new models are added.
    env.expect.that_collection([
        (
            model,
            info["generation"],
            info["has_sparsecore"],
            info["requires_tag"],
            info["max_chips"],
            info["ok_to_wait_tag"],
            info["ok_to_wait_min_chips"],
        )
        for model, info in TPU_MODELS.items()
    ]).contains_exactly([
        ("v5e", 5, False, "requires-tpu-v5lite", 8, None, None),
        ("v5p", 5, True, "requires-tpu-v5p", 4, "ok-to-wait-for-v5p-in-presubmit", 2),
        ("v6e", 6, True, "requires-tpu-v6e", 8, "ok-to-wait-for-v6e-in-presubmit", 1),
        ("v7x", 7, True, "requires-tpu-v7x", 4, "ok-to-wait-for-v7x-in-presubmit", 1),
    ])
    env.expect.that_collection(TPU_MODEL_PREFERENCES).contains_exactly(
        TPU_MODELS.keys(),
    )

    env.expect.that_dict(OSS_TPU_MODELS).contains_exactly({
        "v5": "v5e",
        "v6": "v6e",
        "v7": "v7x",
    })
    env.expect.that_collection(TPU_GENERATION_PREFERENCES).contains_exactly([
        "v5",
        "v7",
        "v6",
    ]).in_order()
    env.expect.that_dict({
        info["requires_tag"]: get_tpu_generation(info["requires_tag"])
        for info in TPU_MODELS.values()
    }).contains_exactly({
        info["requires_tag"]: TPU_MODEL_TO_GENERATION[model]
        for model, info in TPU_MODELS.items()
    })
    env.expect.that_dict(OSS_TPU_RUNNER_CHIPS).contains_exactly({
        "v5": 8,
        "v6": 8,
        "v7": 4,
    })
    env.expect.that_dict(FAILS_ON_TAGS).contains_exactly({
        "v5": "fails-on-tpu-v5",
        "v6": "fails-on-tpu-v6",
        "v7": "fails-on-tpu-v7",
    })

def _test_tpus_default_returns_all_models_and_min_chips_one(env):
    """Verifies default tpus() returns all registered TPU models and min_chips = 1."""
    result = tpus()

    env.expect.that_collection(result.models).contains_exactly(["v5e", "v5p", "v6e", "v7x"])
    env.expect.that_str(type(result.models)).equals("tuple")
    env.expect.that_int(result.min_chips).equals(1)

def _test_tpus_since_filters_older_generations(env):
    """Verifies tpus(since=...) excludes earlier generations while keeping matching and newer ones."""
    result = tpus(since = "v6")

    # Expect to be updated when new models are added.
    env.expect.that_collection(result.models).contains_exactly(["v6e", "v7x"])
    env.expect.that_int(result.min_chips).equals(1)

def _test_tpus_only_selects_models_and_generations(env):
    """Verifies tpus(only=...) restricts results to the specified models or generations."""
    by_models = tpus(only = ["v5e", "v7x"])
    by_v5 = tpus(only = ["v5"])
    by_v6 = tpus(only = ["v6"])
    by_v7 = tpus(only = ["v7"])

    env.expect.that_collection(by_models.models).contains_exactly(["v5e", "v7x"])
    env.expect.that_collection(by_v5.models).contains_at_least(["v5e", "v5p"])
    env.expect.that_collection(by_v5.models).contains_none_of(["v6e", "v7x"])
    env.expect.that_collection(by_v6.models).contains("v6e")
    env.expect.that_collection(by_v6.models).contains_none_of(["v5e", "v5p", "v7x"])
    env.expect.that_collection(by_v7.models).contains("v7x")
    env.expect.that_collection(by_v7.models).contains_none_of(["v5e", "v5p", "v6e"])

def _test_tpus_exclude_removes_models_and_generations(env):
    """Verifies tpus(exclude=...) omits excluded models or generations without affecting others."""
    without_v7x = tpus(exclude = ["v7x"])
    without_v5 = tpus(exclude = ["v5"])
    since_v6_without_v7x = tpus(since = "v6", exclude = ["v7x"])

    env.expect.that_collection(without_v7x.models).contains_at_least(["v5e", "v5p", "v6e"])
    env.expect.that_collection(without_v7x.models).not_contains("v7x")

    env.expect.that_collection(without_v5.models).contains_at_least(["v6e", "v7x"])
    env.expect.that_collection(without_v5.models).contains_none_of(["v5e", "v5p"])

    env.expect.that_collection(since_v6_without_v7x.models).contains("v6e")
    env.expect.that_collection(since_v6_without_v7x.models).contains_none_of(["v5e", "v5p", "v7x"])

def _test_tpus_min_chips_filters_and_preserves_chip_count(env):
    """Verifies tpus(min_chips=...) filters by host topology and preserves min_chips."""
    eight_chips = tpus(min_chips = 8)
    four_chips = tpus(min_chips = 4)

    env.expect.that_int(eight_chips.min_chips).equals(8)
    env.expect.that_collection(eight_chips.models).contains_at_least(["v5e", "v6e"])
    env.expect.that_collection(eight_chips.models).contains_none_of(["v5p", "v7x"])

    env.expect.that_int(four_chips.min_chips).equals(4)
    env.expect.that_collection(four_chips.models).contains_at_least(
        ["v5e", "v5p", "v6e", "v7x"],
    )

def _test_tpus_sparsecore_selects_sparsecore_models(env):
    """Verifies tpus(sparsecore=True) keeps only TPU models with SparseCore."""
    sparsecore = tpus(sparsecore = True)
    v5_sparsecore = tpus(only = ["v5"], sparsecore = True)

    env.expect.that_collection(sparsecore.models).contains_exactly(["v5p", "v6e", "v7x"])
    env.expect.that_collection(v5_sparsecore.models).contains_exactly(["v5p"])

def _test_sparsecore_tpus_excludes_v5e(env):
    """Verifies SPARSECORE_TPUS is tpus(sparsecore=True) with min_chips = 1."""
    env.expect.that_bool(SPARSECORE_TPUS == tpus(sparsecore = True)).equals(True)
    env.expect.that_collection(SPARSECORE_TPUS.models).not_contains("v5e")
    env.expect.that_int(SPARSECORE_TPUS.min_chips).equals(1)

def _test_tpu_config_stores_model_or_generation(env):
    """Verifies tpu_config stores exact models and bare generations for lazy resolution."""
    exact_v5p = tpu_config("v5p")
    gen_v5 = tpu_config("v5")
    gen_v6 = tpu_config("v6")
    gen_v7 = tpu_config("v7")

    env.expect.that_collection([
        (config.type, config.model)
        for config in [exact_v5p, gen_v5, gen_v6, gen_v7]
    ]).contains_exactly([
        ("tpu", "v5p"),
        ("tpu", "v5"),
        ("tpu", "v6"),
        ("tpu", "v7"),
    ])

_OSS_RUNNER_MODELS = OSS_TPU_MODELS.values()

def _summarize_target_placements(target_placements):
    """Returns `(model, sorted tags, presubmit, postsubmit, nightly)` for each target."""
    return [
        (t.model, sorted(t.tags), t.presubmit, t.postsubmit, t.nightly)
        for t in target_placements
    ]

def _test_run_on_config_defaults_to_all_tpus_after_presubmit(env):
    """Verifies run_on_config() runs presubmit on any TPU and the later workflows on all of them."""
    result = run_on_config()

    env.expect.that_bool(result.reason == None).equals(True)
    env.expect.that_str(result.presubmit).equals(ANY_TPU)
    env.expect.that_str(result.postsubmit).equals(ALL_TPUS)
    env.expect.that_str(result.nightly).equals(ALL_TPUS)

def _test_run_on_config_stores_tpu_lists_as_tuples(env):
    """Verifies run_on_config() stores each list of TPUs as a tuple so that it cannot be changed."""
    result = run_on_config(
        reason = "Presubmit on v5e",
        presubmit = [tpu_config("v5e")],
        nightly = [],
    )

    env.expect.that_bool(result.presubmit == (tpu_config("v5e"),)).equals(True)
    env.expect.that_str(result.postsubmit).equals(ALL_TPUS)
    env.expect.that_bool(result.nightly == ()).equals(True)

def _test_specification_error_reports_tpus_that_are_not_compatible(env):
    """Verifies specification_error names the workflow that asks for an incompatible TPU."""
    v5e_only = tpus(only = ["v5e"])

    env.expect.that_str(specification_error(None, run_on_config())).equals(
        "'run_on' cannot be specified without 'compatible_accelerators'.",
    )
    env.expect.that_str(specification_error(["v5e"], None)).equals(
        "'compatible_accelerators' must be created by tpus().",
    )
    env.expect.that_str(specification_error(v5e_only, {"presubmit": []})).equals(
        "'run_on' must be created by run_on_config().",
    )
    env.expect.that_str(specification_error(
        v5e_only,
        run_on_config(reason = "Nightly on v6e", nightly = [tpu_config("v6e")]),
    )).equals(
        "Requested TPU model \"v6e\" in nightly is not in compatible_accelerators ([\"v5e\"]).",
    )
    env.expect.that_str(specification_error(
        v5e_only,
        run_on_config(reason = "Presubmit on v7", presubmit = [tpu_config("v7")]),
    )).equals(
        "No compatible TPU model found for generation \"v7\" in presubmit ([\"v5e\"]).",
    )
    env.expect.that_bool(specification_error(v5e_only, None) == None).equals(True)
    env.expect.that_bool(specification_error(
        tpus(),
        run_on_config(reason = "Presubmit on v5", presubmit = [tpu_config("v5")]),
    ) == None).equals(True)

def _test_add_target_placement_tags_appends_tags_and_keeps_the_workflows(env):
    """Verifies add_target_placement_tags returns the same target with the extra tags."""
    target_placements, _ = bazel_dispatch_target_placements(
        tpus(only = ["v7x"]),
        run_on_config(reason = "Skip nightly", nightly = []),
        ALL_TPU_MODELS,
    )

    tagged = add_target_placement_tags(target_placements[0], ["ok-to-wait-for-v7x-in-presubmit"])

    env.expect.that_str(tagged.hardware_tag).equals("requires-tpu-v7x")
    env.expect.that_collection(_summarize_target_placements([tagged])).contains_exactly([
        ("v7x", ["ok-to-wait-for-v7x-in-presubmit", "requires-tpu-v7x"], True, True, False),
    ])

def _test_bazel_dispatch_gives_one_target_per_scheduled_model(env):
    """Verifies each TPU model that a workflow lists gets a target tagged for that model only."""
    target_placements, error = bazel_dispatch_target_placements(
        tpus(only = ["v5e", "v6e"]),
        run_on_config(
            reason = "Cover v5e and v6e",
            postsubmit = [tpu_config("v5e"), tpu_config("v6e")],
        ),
        ALL_TPU_MODELS,
    )

    env.expect.that_bool(error == None).equals(True)
    env.expect.that_collection(_summarize_target_placements(target_placements)).contains_exactly([
        ("v5e", ["fails-on-tpu-v6", "fails-on-tpu-v7", "requires-tpu-v5lite"], True, True, True),
        ("v6e", ["fails-on-tpu-v5", "fails-on-tpu-v7", "requires-tpu-v6e"], False, True, True),
    ]).in_order()
    env.expect.that_collection([t.hardware_tag for t in target_placements]).contains_exactly([
        "requires-tpu-v5lite",
        "requires-tpu-v6e",
    ]).in_order()

def _test_bazel_dispatch_any_tpu_postsubmit_follows_single_presubmit_model(env):
    """Verifies postsubmit = ANY_TPU reuses the one presubmit TPU, which keeps a single target."""
    target_placements, error = bazel_dispatch_target_placements(
        tpus(),
        run_on_config(
            reason = "Load balancing onto v7",
            presubmit = [tpu_config("v7")],
            postsubmit = ANY_TPU,
            nightly = [],
        ),
        ALL_TPU_MODELS,
    )

    env.expect.that_bool(error == None).equals(True)
    env.expect.that_collection(_summarize_target_placements(target_placements)).contains_exactly([
        ("v7x", ["requires-tpu-v7x"], True, True, False),
    ])

def _test_bazel_dispatch_all_tpus_gives_one_target_per_compatible_model(env):
    """Verifies postsubmit = ALL_TPUS creates a target for every compatible TPU model."""
    target_placements, error = bazel_dispatch_target_placements(
        SPARSECORE_TPUS,
        run_on_config(
            reason = "Postsubmit across all SparseCore TPUs",
            presubmit = [],
            postsubmit = ALL_TPUS,
            nightly = [],
        ),
        ALL_TPU_MODELS,
    )

    env.expect.that_bool(error == None).equals(True)
    env.expect.that_collection(_summarize_target_placements(target_placements)).contains_exactly([
        ("v5p", ["fails-on-tpu-v6", "fails-on-tpu-v7", "requires-tpu-v5p"], False, True, False),
        ("v6e", ["fails-on-tpu-v5", "fails-on-tpu-v7", "requires-tpu-v6e"], False, True, False),
        ("v7x", ["fails-on-tpu-v5", "fails-on-tpu-v6", "requires-tpu-v7x"], False, True, False),
    ]).in_order()

def _test_bazel_dispatch_multichip_takes_a_full_host(env):
    """Verifies min_chips > 1 asks for every chip of the host and adds no exclusive tag."""
    any_tpu_after_presubmit = run_on_config(
        reason = "One TPU model",
        postsubmit = ANY_TPU,
        nightly = ANY_TPU,
    )

    four_chips, _ = bazel_dispatch_target_placements(tpus(min_chips = 4), any_tpu_after_presubmit, ALL_TPU_MODELS)
    v5p_two_chips, _ = bazel_dispatch_target_placements(
        tpus(only = ["v5p"], min_chips = 2),
        any_tpu_after_presubmit,
        ALL_TPU_MODELS,
    )

    env.expect.that_collection(_summarize_target_placements(four_chips)).contains_exactly([
        ("v5e", ["requires-tpu-v5lite:8"], True, True, True),
    ])
    env.expect.that_collection(_summarize_target_placements(v5p_two_chips)).contains_exactly([
        ("v5p", ["requires-tpu-v5p:4"], True, True, True),
    ])

def _test_bazel_dispatch_nightly_only_model_gets_its_own_target(env):
    """Verifies a TPU model that only nightly lists becomes a target that skips the other workflows."""
    target_placements, error = bazel_dispatch_target_placements(
        tpus(only = ["v5e", "v6e"]),
        run_on_config(
            reason = "v6e only in nightly",
            postsubmit = [tpu_config("v5e")],
            nightly = [tpu_config("v5e"), tpu_config("v6e")],
        ),
        ALL_TPU_MODELS,
    )

    env.expect.that_bool(error == None).equals(True)
    env.expect.that_collection(_summarize_target_placements(target_placements)).contains_exactly([
        ("v5e", ["fails-on-tpu-v6", "fails-on-tpu-v7", "requires-tpu-v5lite"], True, True, True),
        ("v6e", ["fails-on-tpu-v5", "fails-on-tpu-v7", "requires-tpu-v6e"], False, False, True),
    ]).in_order()

def _test_bazel_dispatch_without_hardware_returns_error_and_build_only_target_placement(env):
    """Verifies a test with no available TPU gets an error and one target that skips no workflow."""
    target_placements, error = bazel_dispatch_target_placements(
        tpus(only = ["v5p"], min_chips = 2),
        run_on_config(),
        ["v5e", "v6e", "v7x"],
    )
    _, nothing_scheduled_error = bazel_dispatch_target_placements(
        tpus(),
        struct(reason = "Nothing", presubmit = (), postsubmit = (), nightly = ()),
        ALL_TPU_MODELS,
    )

    env.expect.that_str(error).equals(
        "none of the TPU models in compatible_accelerators (v5p) have hardware in this CI",
    )

    # Returns a single build-only target
    env.expect.that_collection(_summarize_target_placements(target_placements)).contains_exactly([
        ("v5p", ["requires-tpu-v5p:4"], True, True, True),
    ])
    env.expect.that_str(nothing_scheduled_error).equals(
        "at least one workflow in 'run_on' must run on a TPU model",
    )

def _test_runner_dispatch_default_run_on_gives_one_untagged_target(env):
    """Verifies run_on_config() on every TPU is one target that no runner skips."""
    target_placements, error = runner_dispatch_target_placements(tpus(), run_on_config(), _OSS_RUNNER_MODELS)

    env.expect.that_bool(error == None).equals(True)
    env.expect.that_int(len(target_placements)).equals(1)

    # ANY_TPU model so we don't care about the specific model.
    target = target_placements[0]
    env.expect.that_collection(_OSS_RUNNER_MODELS).contains(target.model)
    env.expect.that_collection(target.tags).contains_exactly([target.hardware_tag])
    env.expect.that_bool(target.presubmit).equals(True)
    env.expect.that_bool(target.postsubmit).equals(True)
    env.expect.that_bool(target.nightly).equals(True)

def _test_runner_dispatch_fails_on_generations_that_do_not_run_the_test(env):
    """Verifies fails-on-tpu-* tags for incompatible TPUs, TPUs without a runner and narrowed workflows."""
    no_v7, _ = runner_dispatch_target_placements(tpus(exclude = ["v7"]), run_on_config(), _OSS_RUNNER_MODELS)

    # v5p has no runner, so ANY_TPU falls through to v7x and the v5 runner skips the test.
    sparsecore, _ = runner_dispatch_target_placements(SPARSECORE_TPUS, run_on_config(), _OSS_RUNNER_MODELS)
    one_tpu, _ = runner_dispatch_target_placements(
        tpus(),
        run_on_config(
            reason = "Only one TPU needed in postsubmit and nightly",
            postsubmit = ANY_TPU,
            nightly = ANY_TPU,
        ),
        _OSS_RUNNER_MODELS,
    )

    env.expect.that_collection(_summarize_target_placements(no_v7)).contains_exactly([
        ("v5e", ["fails-on-tpu-v7", "requires-tpu-v5lite"], True, True, True),
    ])
    env.expect.that_collection(_summarize_target_placements(sparsecore)).contains_exactly([
        ("v7x", ["fails-on-tpu-v5", "requires-tpu-v7x"], True, True, True),
    ])
    env.expect.that_collection(_summarize_target_placements(one_tpu)).contains_exactly([
        ("v5e", ["fails-on-tpu-v6", "fails-on-tpu-v7", "requires-tpu-v5lite"], True, True, True),
    ])

def _test_runner_dispatch_explicit_presubmit_model_becomes_the_target_model(env):
    """Verifies naming v7 in presubmit puts the target on v7x and keeps every TPU in postsubmit and nightly."""
    target_placements, error = runner_dispatch_target_placements(
        tpus(),
        run_on_config(reason = "Load balancing onto v7", presubmit = [tpu_config("v7")]),
        _OSS_RUNNER_MODELS,
    )

    env.expect.that_bool(error == None).equals(True)
    env.expect.that_collection(_summarize_target_placements(target_placements)).contains_exactly([
        ("v7x", ["requires-tpu-v7x"], True, True, True),
    ])

def _test_runner_dispatch_multichip_is_exclusive_and_uses_the_runner_slice(env):
    """Verifies min_chips > 1 adds exclusive and asks for the smallest runner slice that fits."""
    four_chips, _ = runner_dispatch_target_placements(tpus(min_chips = 4), run_on_config(), _OSS_RUNNER_MODELS)
    eight_chips, _ = runner_dispatch_target_placements(tpus(min_chips = 8), run_on_config(), _OSS_RUNNER_MODELS)

    env.expect.that_collection(_summarize_target_placements(four_chips)).contains_exactly([
        ("v5e", ["exclusive", "requires-tpu-v5lite:4"], True, True, True),
    ])
    env.expect.that_collection(_summarize_target_placements(eight_chips)).contains_exactly([
        ("v5e", ["exclusive", "fails-on-tpu-v7", "requires-tpu-v5lite:8"], True, True, True),
    ])

def _test_runner_dispatch_empty_workflows_clear_the_workflow_fields(env):
    """Verifies an empty workflow list turns off that workflow on the single target."""
    skip_presubmit_and_nightly, _ = runner_dispatch_target_placements(
        tpus(),
        run_on_config(reason = "Skip presubmit", presubmit = [], nightly = []),
        _OSS_RUNNER_MODELS,
    )
    nightly_only, _ = runner_dispatch_target_placements(
        tpus(),
        run_on_config(reason = "Nightly only", presubmit = [], postsubmit = []),
        _OSS_RUNNER_MODELS,
    )

    env.expect.that_collection(_summarize_target_placements(skip_presubmit_and_nightly)).contains_exactly([
        ("v5e", ["requires-tpu-v5lite"], False, True, False),
    ])
    env.expect.that_collection(_summarize_target_placements(nightly_only)).contains_exactly([
        ("v5e", ["requires-tpu-v5lite"], False, False, True),
    ])

def _test_runner_dispatch_all_tpus_stays_one_target(env):
    """Verifies ALL_TPUS never splits a test, however many TPU models are compatible."""
    target_placements, error = runner_dispatch_target_placements(
        tpus(),
        run_on_config(reason = "v5 in presubmit", presubmit = [tpu_config("v5")]),
        _OSS_RUNNER_MODELS,
    )

    env.expect.that_bool(error == None).equals(True)
    env.expect.that_int(len(target_placements)).equals(1)

def _test_runner_dispatch_postsubmit_list_gives_one_target_per_listed_model(env):
    """Verifies a postsubmit list of several TPU models splits the test only when nightly differs."""
    with_presubmit, error = runner_dispatch_target_placements(
        tpus(),
        run_on_config(
            reason = "Cover v5e and v6e",
            postsubmit = [tpu_config("v5e"), tpu_config("v6e")],
        ),
        _OSS_RUNNER_MODELS,
    )
    without_presubmit, _ = runner_dispatch_target_placements(
        tpus(),
        run_on_config(
            reason = "Postsubmit across v5e and v6e",
            presubmit = [],
            postsubmit = [tpu_config("v5e"), tpu_config("v6e")],
        ),
        _OSS_RUNNER_MODELS,
    )
    same_as_nightly, _ = runner_dispatch_target_placements(
        tpus(only = ["v5e", "v6e"]),
        run_on_config(
            reason = "Cover v5e and v6e",
            postsubmit = [tpu_config("v5e"), tpu_config("v6e")],
        ),
        _OSS_RUNNER_MODELS,
    )

    # `nightly` is `ALL_TPUS` by default, which adds v7x.
    env.expect.that_bool(error == None).equals(True)
    env.expect.that_collection(_summarize_target_placements(with_presubmit)).contains_exactly([
        ("v5e", ["fails-on-tpu-v6", "fails-on-tpu-v7", "requires-tpu-v5lite"], True, True, True),
        ("v6e", ["fails-on-tpu-v5", "fails-on-tpu-v7", "requires-tpu-v6e"], False, True, True),
        ("v7x", ["fails-on-tpu-v5", "fails-on-tpu-v6", "requires-tpu-v7x"], False, False, True),
    ]).in_order()
    env.expect.that_collection(_summarize_target_placements(without_presubmit)).contains_exactly([
        ("v5e", ["fails-on-tpu-v6", "fails-on-tpu-v7", "requires-tpu-v5lite"], False, True, True),
        ("v6e", ["fails-on-tpu-v5", "fails-on-tpu-v7", "requires-tpu-v6e"], False, True, True),
        ("v7x", ["fails-on-tpu-v5", "fails-on-tpu-v6", "requires-tpu-v7x"], False, False, True),
    ]).in_order()

    # With only v5e and v6e compatible, nightly runs on the same TPU models as postsubmit.
    env.expect.that_collection(_summarize_target_placements(same_as_nightly)).contains_exactly([
        ("v5e", ["fails-on-tpu-v7", "requires-tpu-v5lite"], True, True, True),
    ])

def _test_runner_dispatch_nightly_list_gives_a_nightly_only_target(env):
    """Verifies postsubmit and nightly lists that name several TPUs together split the test."""
    target_placements, error = runner_dispatch_target_placements(
        tpus(only = ["v5e", "v6e"]),
        run_on_config(
            reason = "v6e only in nightly",
            postsubmit = [tpu_config("v5e")],
            nightly = [tpu_config("v5e"), tpu_config("v6e")],
        ),
        _OSS_RUNNER_MODELS,
    )

    env.expect.that_bool(error == None).equals(True)
    env.expect.that_collection(_summarize_target_placements(target_placements)).contains_exactly([
        ("v5e", ["fails-on-tpu-v6", "fails-on-tpu-v7", "requires-tpu-v5lite"], True, True, True),
        ("v6e", ["fails-on-tpu-v5", "fails-on-tpu-v7", "requires-tpu-v6e"], False, False, True),
    ]).in_order()

def _test_runner_dispatch_presubmit_list_gives_one_target_per_model(env):
    """Verifies a presubmit list or ALL_TPUS with several TPU models splits the test, like a postsubmit list."""
    target_placements, error = runner_dispatch_target_placements(
        tpus(only = ["v5e", "v6e"]),
        run_on_config(
            reason = "Presubmit on v5e and v6e",
            presubmit = [tpu_config("v5e"), tpu_config("v6e")],
        ),
        _OSS_RUNNER_MODELS,
    )
    all_tpus_target_placements, all_tpus_error = runner_dispatch_target_placements(
        tpus(only = ["v5e", "v6e"]),
        run_on_config(reason = "Presubmit on every TPU", presubmit = ALL_TPUS),
        _OSS_RUNNER_MODELS,
    )
    _, presubmit_only_model = runner_dispatch_target_placements(
        tpus(only = ["v5e", "v6e"]),
        run_on_config(
            reason = "Presubmit on v5e and v6e, postsubmit on v5e",
            presubmit = [tpu_config("v5e"), tpu_config("v6e")],
            postsubmit = [tpu_config("v5e")],
        ),
        _OSS_RUNNER_MODELS,
    )

    env.expect.that_bool(error == None).equals(True)
    env.expect.that_collection(_summarize_target_placements(target_placements)).contains_exactly([
        ("v5e", ["fails-on-tpu-v6", "fails-on-tpu-v7", "requires-tpu-v5lite"], True, True, True),
        ("v6e", ["fails-on-tpu-v5", "fails-on-tpu-v7", "requires-tpu-v6e"], True, True, True),
    ]).in_order()
    env.expect.that_bool(all_tpus_error == None).equals(True)
    env.expect.that_collection(_summarize_target_placements(all_tpus_target_placements)).contains_exactly(
        _summarize_target_placements(target_placements),
    ).in_order()
    env.expect.that_str(presubmit_only_model).equals(
        "v6e runs in presubmit but not in postsubmit; a runner cannot skip postsubmit for a " +
        "target that it runs in presubmit",
    )

def _test_runner_dispatch_rejects_presubmit_without_postsubmit(env):
    """Verifies the error for a TPU model that would run in presubmit but not in postsubmit."""
    _, presubmit_without_postsubmit = runner_dispatch_target_placements(
        tpus(),
        run_on_config(reason = "Skip postsubmit", postsubmit = []),
        _OSS_RUNNER_MODELS,
    )

    # `presubmit` is `ANY_TPU` by default, which picks v5e here.
    env.expect.that_str(presubmit_without_postsubmit).equals(
        "v5e runs in presubmit but not in postsubmit; a runner cannot skip postsubmit for a " +
        "target that it runs in presubmit",
    )

def _test_runner_dispatch_any_tpu_follows_the_first_listed_workflow(env):
    """Verifies `ANY_TPU` is the TPU model of the first workflow that lists TPU models."""
    postsubmit_list, postsubmit_list_error = runner_dispatch_target_placements(
        tpus(),
        run_on_config(
            reason = "Postsubmit and nightly on v6e",
            postsubmit = [tpu_config("v6e")],
            nightly = [tpu_config("v6e")],
        ),
        _OSS_RUNNER_MODELS,
    )
    presubmit_list, presubmit_list_error = runner_dispatch_target_placements(
        tpus(),
        run_on_config(
            reason = "Every workflow on v7x",
            presubmit = [tpu_config("v7x")],
            postsubmit = ANY_TPU,
            nightly = ANY_TPU,
        ),
        _OSS_RUNNER_MODELS,
    )

    # The default `presubmit = ANY_TPU` runs on the postsubmit TPU model, v6e.
    env.expect.that_bool(postsubmit_list_error == None).equals(True)
    env.expect.that_collection(_summarize_target_placements(postsubmit_list)).contains_exactly([
        ("v6e", ["fails-on-tpu-v5", "fails-on-tpu-v7", "requires-tpu-v6e"], True, True, True),
    ])

    env.expect.that_bool(presubmit_list_error == None).equals(True)
    env.expect.that_collection(_summarize_target_placements(presubmit_list)).contains_exactly([
        ("v7x", ["fails-on-tpu-v5", "fails-on-tpu-v6", "requires-tpu-v7x"], True, True, True),
    ])

def _test_runner_dispatch_splits_schedules_that_one_target_cannot_carry(env):
    """Verifies different postsubmit and nightly TPU models give one target per TPU model."""
    postsubmit_list, postsubmit_list_error = runner_dispatch_target_placements(
        tpus(),
        run_on_config(reason = "Postsubmit on v5e", postsubmit = [tpu_config("v5e")]),
        _OSS_RUNNER_MODELS,
    )
    postsubmit_any_tpu, postsubmit_any_tpu_error = runner_dispatch_target_placements(
        tpus(),
        run_on_config(reason = "Postsubmit on one TPU", postsubmit = ANY_TPU),
        _OSS_RUNNER_MODELS,
    )

    # `nightly` is `ALL_TPUS` by default, so it runs on more TPU models than `postsubmit`.
    env.expect.that_bool(postsubmit_list_error == None).equals(True)
    env.expect.that_collection(_summarize_target_placements(postsubmit_list)).contains_exactly([
        ("v5e", ["fails-on-tpu-v6", "fails-on-tpu-v7", "requires-tpu-v5lite"], True, True, True),
        ("v6e", ["fails-on-tpu-v5", "fails-on-tpu-v7", "requires-tpu-v6e"], False, False, True),
        ("v7x", ["fails-on-tpu-v5", "fails-on-tpu-v6", "requires-tpu-v7x"], False, False, True),
    ]).in_order()

    # `postsubmit = ANY_TPU` follows the presubmit TPU model, v5e.
    env.expect.that_bool(postsubmit_any_tpu_error == None).equals(True)
    env.expect.that_collection(_summarize_target_placements(postsubmit_any_tpu)).contains_exactly(
        _summarize_target_placements(postsubmit_list),
    ).in_order()

def _test_runner_dispatch_without_hardware_returns_error_and_build_only_target_placement(env):
    """Verifies a TPU without a runner gives an error and one target that skips no workflow."""
    target_placements, v5p_only = runner_dispatch_target_placements(
        tpus(only = ["v5p"], min_chips = 2),
        run_on_config(),
        _OSS_RUNNER_MODELS,
    )
    _, v5p_presubmit = runner_dispatch_target_placements(
        SPARSECORE_TPUS,
        run_on_config(reason = "Explicit v5p presubmit", presubmit = [tpu_config("v5p")]),
        _OSS_RUNNER_MODELS,
    )
    _, v5_presubmit = runner_dispatch_target_placements(
        SPARSECORE_TPUS,
        run_on_config(reason = "Bare v5 presubmit", presubmit = [tpu_config("v5")]),
        _OSS_RUNNER_MODELS,
    )

    env.expect.that_str(v5p_only).equals(
        "none of the TPU models in compatible_accelerators (v5p) have hardware in this CI",
    )

    # v5p has no runner, this is a build-only target that doesn't run.
    env.expect.that_collection(_summarize_target_placements(target_placements)).contains_exactly([
        ("v5p", ["exclusive", "requires-tpu-v5p:4"], True, True, True),
    ])
    env.expect.that_str(v5p_presubmit).equals(
        "none of the compatible TPU models for \"v5p\" (v5p), requested in presubmit, have hardware in this CI",
    )
    env.expect.that_str(v5_presubmit).equals(
        "none of the compatible TPU models for \"v5\" (v5p), requested in presubmit, have hardware in this CI",
    )

_VALID_TPU_NAMES = "Valid models: %s; valid generations: %s." % (
    ALL_TPU_MODELS,
    list(TPU_GENERATION_TO_NUMBER.keys()),
)

def _expect_rejection(env, result_and_error, expected_error):
    result, error = result_and_error
    env.expect.that_bool(result == None).equals(True)
    env.expect.that_str(error).equals(expected_error)

def _tpus_error(since = None, only = None, exclude = None, min_chips = 1, sparsecore = False):
    return tpus_or_error(
        since = since,
        only = only,
        exclude = exclude,
        min_chips = min_chips,
        sparsecore = sparsecore,
    )

def _run_on_config_error(reason = None, presubmit = ANY_TPU, postsubmit = ALL_TPUS, nightly = ALL_TPUS):
    return run_on_config_or_error(
        reason = reason,
        presubmit = presubmit,
        postsubmit = postsubmit,
        nightly = nightly,
    )

def _test_tpus_or_error_rejects_invalid_arguments(env):
    """Verifies tpus_or_error returns the error that tpus() fails with for each invalid input."""
    env.expect.that_collection(_tpus_error(only = ["v5e"])).contains_exactly([
        struct(models = ("v5e",), min_chips = 1),
        None,
    ]).in_order()

    _expect_rejection(
        env,
        _tpus_error(since = "v6", only = ["v7x"]),
        "Cannot combine 'only' with 'since' or 'exclude' in tpus().",
    )
    _expect_rejection(
        env,
        _tpus_error(min_chips = 0),
        "'min_chips' in tpus() must be a positive integer, got: 0",
    )
    _expect_rejection(
        env,
        _tpus_error(sparsecore = "yes"),
        "'sparsecore' in tpus() must be a boolean, got: \"yes\"",
    )
    _expect_rejection(
        env,
        _tpus_error(since = "v5e"),
        "Invalid 'since' value \"v5e\" in tpus(). 'since' must be a bare TPU generation (%s), not a variant." % (
            ", ".join(TPU_GENERATION_TO_NUMBER.keys())
        ),
    )
    _expect_rejection(
        env,
        _tpus_error(only = "v5e"),
        "'only' in tpus() must be a list of TPU model or generation names, got: string",
    )
    _expect_rejection(
        env,
        _tpus_error(only = []),
        "'only' in tpus() cannot be empty.",
    )
    _expect_rejection(
        env,
        _tpus_error(exclude = ["v4"]),
        "Unknown TPU model or generation \"v4\" in tpus(exclude=...). " + _VALID_TPU_NAMES,
    )
    _expect_rejection(
        env,
        _tpus_error(only = ["v5e"], sparsecore = True),
        "tpus(since=None, only=[\"v5e\"], exclude=None, min_chips=1, sparsecore=True) matched no compatible TPU models.",
    )

def _test_tpu_config_or_error_rejects_unknown_tpus(env):
    """Verifies tpu_config_or_error returns the error that tpu_config() fails with."""
    env.expect.that_collection(tpu_config_or_error("v5")).contains_exactly([
        struct(type = "tpu", model = "v5"),
        None,
    ]).in_order()

    _expect_rejection(
        env,
        tpu_config_or_error("v4"),
        "Unknown TPU model or generation \"v4\" in tpu_config(). " + _VALID_TPU_NAMES,
    )

def _test_run_on_config_or_error_rejects_invalid_arguments(env):
    """Verifies run_on_config_or_error returns the error that run_on_config() fails with for each invalid input."""
    env.expect.that_collection(_run_on_config_error()).contains_exactly([
        struct(
            reason = None,
            presubmit = ANY_TPU,
            postsubmit = ALL_TPUS,
            nightly = ALL_TPUS,
        ),
        None,
    ]).in_order()

    _expect_rejection(
        env,
        _run_on_config_error(reason = ""),
        "'reason' in run_on_config() must be a non-empty string when provided.",
    )
    _expect_rejection(
        env,
        _run_on_config_error(reason = "Presubmit on v5e", presubmit = "v5e"),
        "'presubmit' in run_on_config() must be ANY_TPU, ALL_TPUS, or a list of tpu_config() values, got: \"v5e\"",
    )
    _expect_rejection(
        env,
        _run_on_config_error(reason = "Nightly on v5e", nightly = ["v5e"]),
        "Elements of 'nightly' in run_on_config() must be created via tpu_config(), got: \"v5e\"",
    )
    _expect_rejection(
        env,
        _run_on_config_error(reason = "No CI", presubmit = [], postsubmit = [], nightly = []),
        "At least one workflow in run_on_config() must be non-empty.",
    )
    _expect_rejection(
        env,
        _run_on_config_error(nightly = []),
        "A non-empty 'reason' must be provided in run_on_config() when overriding default run_on settings.",
    )

def accelerator_specification_test_suite(name):
    """Creates a test suite for accelerator_specification.bzl.

    Args:
        name: The name of the test suite.
    """
    test_suite(
        name = name,
        basic_tests = [
            # go/keep-sorted start
            _test_add_target_placement_tags_appends_tags_and_keeps_the_workflows,
            _test_bazel_dispatch_all_tpus_gives_one_target_per_compatible_model,
            _test_bazel_dispatch_any_tpu_postsubmit_follows_single_presubmit_model,
            _test_bazel_dispatch_gives_one_target_per_scheduled_model,
            _test_bazel_dispatch_multichip_takes_a_full_host,
            _test_bazel_dispatch_nightly_only_model_gets_its_own_target,
            _test_bazel_dispatch_without_hardware_returns_error_and_build_only_target_placement,
            _test_run_on_config_defaults_to_all_tpus_after_presubmit,
            _test_run_on_config_or_error_rejects_invalid_arguments,
            _test_run_on_config_stores_tpu_lists_as_tuples,
            _test_runner_dispatch_all_tpus_stays_one_target,
            _test_runner_dispatch_any_tpu_follows_the_first_listed_workflow,
            _test_runner_dispatch_default_run_on_gives_one_untagged_target,
            _test_runner_dispatch_empty_workflows_clear_the_workflow_fields,
            _test_runner_dispatch_explicit_presubmit_model_becomes_the_target_model,
            _test_runner_dispatch_fails_on_generations_that_do_not_run_the_test,
            _test_runner_dispatch_multichip_is_exclusive_and_uses_the_runner_slice,
            _test_runner_dispatch_nightly_list_gives_a_nightly_only_target,
            _test_runner_dispatch_postsubmit_list_gives_one_target_per_listed_model,
            _test_runner_dispatch_presubmit_list_gives_one_target_per_model,
            _test_runner_dispatch_rejects_presubmit_without_postsubmit,
            _test_runner_dispatch_splits_schedules_that_one_target_cannot_carry,
            _test_runner_dispatch_without_hardware_returns_error_and_build_only_target_placement,
            _test_sparsecore_tpus_excludes_v5e,
            _test_specification_error_reports_tpus_that_are_not_compatible,
            _test_tpu_catalog_invariants,
            _test_tpu_config_or_error_rejects_unknown_tpus,
            _test_tpu_config_stores_model_or_generation,
            _test_tpus_default_returns_all_models_and_min_chips_one,
            _test_tpus_exclude_removes_models_and_generations,
            _test_tpus_min_chips_filters_and_preserves_chip_count,
            _test_tpus_only_selects_models_and_generations,
            _test_tpus_or_error_rejects_invalid_arguments,
            _test_tpus_since_filters_older_generations,
            _test_tpus_sparsecore_selects_sparsecore_models,
            # go/keep-sorted end
        ],
    )
