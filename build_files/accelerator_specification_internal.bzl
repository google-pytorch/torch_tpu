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

"""Implementation helpers behind `accelerator_specification.bzl`.

Holds the TPU catalog, the validation of `compatible_accelerators` and `run_on`, and the two
dispatch modes that turn them into target placements: one for each test target to create, with the
TPU model it runs on, its tags and the workflows that run it. BUILD files load
`accelerator_specification.bzl` instead; only it, `build_defs.bzl`, the `build_defs.bzl` shim of
each CI and their tests load this file.
"""

# The second package holds the `build_defs.bzl` shim, which picks the dispatch mode of the CI.
visibility([
    "//build_files",
    "//shims/build_files",
])

# Sentinel constants exported by `accelerator_specification.bzl`, defined here so internal helpers
# can compare against them without creating a load cycle.
ANY_TPU = "any_tpu"
ALL_TPUS = "all_tpus"

# CI workflows that `run_on_config()` schedules.
_WORKFLOWS = ("presubmit", "postsubmit", "nightly")

# Hardware properties of each TPU model. `requires_tag` and `ok_to_wait_tag` are internal tag names
# that Copybara rewrites to the matching OSS tags, so they must stay complete string literals.
TPU_MODELS = {
    # go/keep-sorted start block=yes numeric=yes
    "v5e": {
        # go/keep-sorted start
        "generation": 5,
        "has_sparsecore": False,
        "max_chips": 8,
        "ok_to_wait_min_chips": None,
        "ok_to_wait_tag": None,
        "oss_partial_chips": 4,
        "requires_tag": "requires-tpu-v5lite",
        # go/keep-sorted end
    },
    "v5p": {
        # go/keep-sorted start
        "generation": 5,
        "has_sparsecore": True,
        "max_chips": 4,
        "ok_to_wait_min_chips": 2,
        "ok_to_wait_tag": "ok-to-wait-for-v5p-in-presubmit",
        "oss_partial_chips": None,
        "requires_tag": "requires-tpu-v5p",
        # go/keep-sorted end
    },
    "v6e": {
        # go/keep-sorted start
        "generation": 6,
        "has_sparsecore": True,
        "max_chips": 8,
        "ok_to_wait_min_chips": 1,
        "ok_to_wait_tag": "ok-to-wait-for-v6e-in-presubmit",
        "oss_partial_chips": None,
        "requires_tag": "requires-tpu-v6e",
        # go/keep-sorted end
    },
    "v7x": {
        # go/keep-sorted start
        "generation": 7,
        "has_sparsecore": True,
        "max_chips": 4,
        "ok_to_wait_min_chips": 1,
        "ok_to_wait_tag": "ok-to-wait-for-v7x-in-presubmit",
        "oss_partial_chips": None,
        "requires_tag": "requires-tpu-v7x",
        # go/keep-sorted end
    },
    # go/keep-sorted end
}

# Default ranking of TPU models to prioritize when automatically assigning a
# single runner to a workflow (`ANY_TPU`).
TPU_MODEL_PREFERENCES = ["v5e", "v5p", "v7x", "v6e"]

# TPU model of the OSS CI runners for each TPU generation (each OSS runner VM is a full single-host
# VM of that model). TPU models missing here (e.g. v5p) have no hardware in OSS.
OSS_TPU_MODELS = {
    # go/keep-sorted start numeric=yes
    "v5": "v5e",
    "v6": "v6e",
    "v7": "v7x",
    # go/keep-sorted end
}

def _generation_name(gen_num):
    """Formats an integer TPU generation number (e.g. 5) as a generation name ('v5')."""
    return "v%d" % gen_num

def _build_generation_to_models_mapping():
    """Constructs a dictionary mapping TPU generation names (e.g. 'v5') to lists of TPU model names."""
    gen_to_models = {}
    for model, info in TPU_MODELS.items():
        gen = _generation_name(info["generation"])
        if gen not in gen_to_models:
            gen_to_models[gen] = []
        gen_to_models[gen].append(model)
    return gen_to_models

ALL_TPU_MODELS = list(TPU_MODELS.keys())
TPU_MODEL_TO_GENERATION = {
    model: _generation_name(info["generation"])
    for model, info in TPU_MODELS.items()
}
TPU_GENERATION_TO_NUMBER = {
    _generation_name(info["generation"]): info["generation"]
    for info in TPU_MODELS.values()
}
TPU_GENERATION_TO_MODELS = _build_generation_to_models_mapping()

# `fails-on-tpu-*` tag of each TPU generation. The CI runner of a generation skips the tests that
# carry its tag.
FAILS_ON_TAGS = {
    # go/keep-sorted start numeric=yes
    "v5": "fails-on-tpu-v5",
    "v6": "fails-on-tpu-v6",
    "v7": "fails-on-tpu-v7",
    # go/keep-sorted end
}

# Default ranking of which hardware generations to prioritize when automatically
# assigning an OSS presubmit runner to a test.
TPU_GENERATION_PREFERENCES = list({
    TPU_MODEL_TO_GENERATION[model]: True
    for model in TPU_MODEL_PREFERENCES
    if model in OSS_TPU_MODELS.values()
}.keys())

# Number of TPU chips available on a single OSS CI runner VM per generation.
OSS_TPU_RUNNER_CHIPS = {
    gen: TPU_MODELS[model]["max_chips"]
    for gen, model in OSS_TPU_MODELS.items()
}

def expand_tpu_names(names, arg_name):
    """Validates and expands a list of model or bare generation names into a set of models.

    Args:
        names: List of TPU model or bare generation strings.
        arg_name: Parameter name in `tpus()` ("only" or "exclude") for error messages.

    Returns:
        A tuple `(models, error)`: a dict mapping each expanded TPU model name to `True` and
        `None`, or `None` and an error message.
    """
    if type(names) != "list":
        return None, "'%s' in tpus() must be a list of TPU model or generation names, got: %s" % (
            arg_name,
            type(names),
        )
    if arg_name == "only" and not names:
        return None, "'only' in tpus() cannot be empty."

    expanded = {}
    for item in names:
        if item in TPU_MODELS:
            expanded[item] = True
        elif item in TPU_GENERATION_TO_MODELS:
            for model in TPU_GENERATION_TO_MODELS[item]:
                expanded[model] = True
        else:
            return None, "Unknown TPU model or generation %s in tpus(%s=...). Valid models: %s; valid generations: %s." % (
                repr(item),
                arg_name,
                ALL_TPU_MODELS,
                list(TPU_GENERATION_TO_NUMBER.keys()),
            )
    return expanded, None

def accelerator_config(accelerator_type, model):
    """Creates an accelerator configuration for use in `run_on_config`.

    Args:
        accelerator_type: The general accelerator type (e.g. "tpu").
        model: Specific accelerator model or bare TPU generation (e.g. "v5e", "v5").

    Returns:
        A struct with the `type` and `model` of the accelerator.
    """
    return struct(
        type = accelerator_type,
        model = model,
    )

def workflow_configuration_error(workflow_config, workflow_name):
    """Checks a workflow configuration (presubmit, postsubmit, or nightly).

    Args:
        workflow_config: `ANY_TPU`, `ALL_TPUS`, or a list of `tpu_config()` values.
        workflow_name: Workflow parameter name ("presubmit", "postsubmit", or "nightly").

    Returns:
        An error message, or `None` if the configuration is valid.
    """
    if workflow_config == ANY_TPU or workflow_config == ALL_TPUS:
        return None
    if type(workflow_config) != "list":
        return "'%s' in run_on_config() must be ANY_TPU, ALL_TPUS, or a list of tpu_config() values, got: %s" % (
            workflow_name,
            repr(workflow_config),
        )
    for item in workflow_config:
        if (
            type(item) != "struct" or
            getattr(item, "type", None) != "tpu" or
            (getattr(item, "model", None) not in TPU_MODELS and getattr(item, "model", None) not in TPU_GENERATION_TO_MODELS)
        ):
            return "Elements of '%s' in run_on_config() must be created via tpu_config(), got: %s" % (
                workflow_name,
                repr(item),
            )
    return None

def tpus_or_error(since, only, exclude, min_chips, sparsecore):
    """Builds the TPU compatibility specification that `tpus()` returns.

    Args:
        since: `since` argument of `tpus()`.
        only: `only` argument of `tpus()`.
        exclude: `exclude` argument of `tpus()`.
        min_chips: `min_chips` argument of `tpus()`.
        sparsecore: `sparsecore` argument of `tpus()`.

    Returns:
        A tuple `(specification, error)`: the struct that `tpus()` returns and `None`, or `None` and
        the message that `tpus()` fails with.
    """
    if only != None and (since != None or exclude != None):
        return None, "Cannot combine 'only' with 'since' or 'exclude' in tpus()."

    if type(min_chips) != "int" or min_chips < 1:
        return None, "'min_chips' in tpus() must be a positive integer, got: %s" % repr(min_chips)

    if type(sparsecore) != "bool":
        return None, "'sparsecore' in tpus() must be a boolean, got: %s" % repr(sparsecore)

    models = [m for m in ALL_TPU_MODELS if TPU_MODELS[m]["max_chips"] >= min_chips]

    if sparsecore:
        models = [m for m in models if TPU_MODELS[m]["has_sparsecore"]]

    if since != None:
        if type(since) != "string" or since not in TPU_GENERATION_TO_NUMBER:
            return None, "Invalid 'since' value %s in tpus(). 'since' must be a bare TPU generation (%s), not a variant." % (
                repr(since),
                ", ".join(TPU_GENERATION_TO_NUMBER.keys()),
            )
        min_gen = TPU_GENERATION_TO_NUMBER[since]
        models = [m for m in models if TPU_MODELS[m]["generation"] >= min_gen]

    if only != None:
        only_set, error = expand_tpu_names(only, "only")
        if error:
            return None, error
        models = [m for m in models if m in only_set]

    if exclude != None:
        exclude_set, error = expand_tpu_names(exclude, "exclude")
        if error:
            return None, error
        models = [m for m in models if m not in exclude_set]

    if not models:
        return None, "tpus(since=%s, only=%s, exclude=%s, min_chips=%s, sparsecore=%s) matched no compatible TPU models." % (
            repr(since),
            repr(only),
            repr(exclude),
            repr(min_chips),
            repr(sparsecore),
        )

    return struct(
        models = tuple(models),
        min_chips = min_chips,
    ), None

def tpu_config_or_error(model):
    """Builds the TPU accelerator configuration that `tpu_config()` returns.

    Args:
        model: `model` argument of `tpu_config()`.

    Returns:
        A tuple `(configuration, error)`: the struct that `tpu_config()` returns and `None`, or
        `None` and the message that `tpu_config()` fails with.
    """
    if model in TPU_MODELS or model in TPU_GENERATION_TO_MODELS:
        return accelerator_config(accelerator_type = "tpu", model = model), None
    return None, "Unknown TPU model or generation %s in tpu_config(). Valid models: %s; valid generations: %s." % (
        repr(model),
        ALL_TPU_MODELS,
        list(TPU_GENERATION_TO_NUMBER.keys()),
    )

def _immutable_workflow_configuration(workflow_config):
    """Returns a workflow configuration with its list of `tpu_config()` structs as a tuple."""
    return tuple(workflow_config) if type(workflow_config) == "list" else workflow_config

def run_on_config_or_error(reason, presubmit, postsubmit, nightly):
    """Builds the `run_on` configuration that `run_on_config()` returns.

    Args:
        reason: `reason` argument of `run_on_config()`.
        presubmit: `presubmit` argument of `run_on_config()`.
        postsubmit: `postsubmit` argument of `run_on_config()`.
        nightly: `nightly` argument of `run_on_config()`.

    Returns:
        A tuple `(configuration, error)`: the struct that `run_on_config()` returns and `None`, or
        `None` and the message that `run_on_config()` fails with.
    """
    if reason != None and (type(reason) != "string" or not reason):
        return None, "'reason' in run_on_config() must be a non-empty string when provided."
    for workflow_config, workflow_name in [
        (presubmit, "presubmit"),
        (postsubmit, "postsubmit"),
        (nightly, "nightly"),
    ]:
        error = workflow_configuration_error(workflow_config, workflow_name)
        if error:
            return None, error

    if presubmit == [] and postsubmit == [] and nightly == []:
        return None, "At least one workflow in run_on_config() must be non-empty."

    has_non_default = (
        presubmit != ANY_TPU or
        postsubmit != ALL_TPUS or
        nightly != ALL_TPUS
    )
    if has_non_default and not reason:
        return None, "A non-empty 'reason' must be provided in run_on_config() when overriding default run_on settings."

    return struct(
        reason = reason,
        presubmit = _immutable_workflow_configuration(presubmit),
        postsubmit = _immutable_workflow_configuration(postsubmit),
        nightly = _immutable_workflow_configuration(nightly),
    ), None

def _select_preferred_tpu_model(candidates):
    """Returns the highest-priority model in `TPU_MODEL_PREFERENCES` from `candidates`."""
    for model in TPU_MODEL_PREFERENCES:
        if model in candidates:
            return model
    fail("No preferred TPU model found in %s (expected models from %s)." % (
        candidates,
        ALL_TPU_MODELS,
    ))

def _full_host_requires_tag(model, min_chips):
    """Returns the `requires-*` tag for `min_chips` chips of `model`, a whole host if several."""
    info = TPU_MODELS[model]
    if min_chips == 1:
        return info["requires_tag"]
    return "%s:%d" % (info["requires_tag"], info["max_chips"])

def _runner_requires_tag(model, min_chips):
    """Returns the `requires-*` tag for `min_chips` chips of `model` on a CI runner.

    Unlike `_full_host_requires_tag`, a multi-chip test takes only part of the runner when the
    runner of `model` offers a slice that is large enough.
    """
    info = TPU_MODELS[model]
    partial_chips = info["oss_partial_chips"]
    if min_chips > 1 and partial_chips != None and min_chips <= partial_chips:
        return "%s:%d" % (info["requires_tag"], partial_chips)
    return _full_host_requires_tag(model, min_chips)

def ok_to_wait_tag(model, min_chips):
    """Returns the tag that lets `min_chips` chips of `model` wait for Forge in presubmit.

    Args:
        model: TPU model name from `TPU_MODELS`.
        min_chips: Minimum number of TPU chips that the test needs on a single host.

    Returns:
        The `ok-to-wait-for-*-in-presubmit` tag, or `None` if this hardware needs none.
    """
    info = TPU_MODELS[model]
    if info["ok_to_wait_tag"] != None and min_chips >= info["ok_to_wait_min_chips"]:
        return info["ok_to_wait_tag"]
    return None

def _models_matching(model_or_generation, models):
    """Returns the models in `models` that are `model_or_generation` or belong to that generation."""
    return [
        m
        for m in models
        if m == model_or_generation or TPU_MODEL_TO_GENERATION[m] == model_or_generation
    ]

def specification_error(compatible_accelerators, run_on):
    """Checks `compatible_accelerators` and `run_on` against each other.

    The result is the same in every CI, so that a TPU that `run_on` names by mistake is reported
    even where the workflow that names it does not exist.

    Args:
        compatible_accelerators: Struct created by `tpus()`, or `None`.
        run_on: Struct created by `run_on_config()`, or `None` for the CI's default.

    Returns:
        An error message, or `None` if every TPU that `run_on` names is compatible.
    """
    if compatible_accelerators == None:
        return "'run_on' cannot be specified without 'compatible_accelerators'."
    if (
        type(compatible_accelerators) != "struct" or
        not hasattr(compatible_accelerators, "models") or
        not hasattr(compatible_accelerators, "min_chips")
    ):
        return "'compatible_accelerators' must be created by tpus()."
    if run_on == None:
        return None
    if (
        type(run_on) != "struct" or
        not hasattr(run_on, "reason") or
        not hasattr(run_on, "presubmit") or
        not hasattr(run_on, "postsubmit") or
        not hasattr(run_on, "nightly")
    ):
        return "'run_on' must be created by run_on_config()."

    compat_models = list(compatible_accelerators.models)
    for workflow_name in _WORKFLOWS:
        workflow_config = getattr(run_on, workflow_name)
        if type(workflow_config) != "tuple":
            continue
        for cfg in workflow_config:
            requested = cfg.model
            if _models_matching(requested, compat_models):
                continue
            if requested in TPU_MODELS:
                return "Requested TPU model %s in %s is not in compatible_accelerators (%s)." % (
                    repr(requested),
                    workflow_name,
                    compat_models,
                )
            return "No compatible TPU model found for generation %s in %s (%s)." % (
                repr(requested),
                workflow_name,
                compat_models,
            )
    return None

def _expand_workflow_models(workflow_config, workflow_name, compat_models, usable_models):
    """Returns `(models, error)`: the TPU models that one workflow of `run_on` names.

    `ALL_TPUS` expands to every model in `usable_models`, the non-empty list of compatible models
    that the CI has hardware for. A list expands each TPU model or generation that it names to its
    preferred usable model, or returns an error if none has hardware. `ANY_TPU` is not expanded
    here, since its TPU model depends on the other workflows; see `_run_on_models`.
    """
    if workflow_config == ALL_TPUS:
        return list(usable_models), None

    models = []
    for cfg in workflow_config:
        requested = cfg.model
        matching = _models_matching(requested, usable_models)
        if not matching:
            return None, "none of the compatible TPU models for %s (%s), requested in %s, have hardware in this CI" % (
                repr(requested),
                ", ".join(_models_matching(requested, compat_models)),
                workflow_name,
            )
        model = _select_preferred_tpu_model(matching)
        if model not in models:
            models.append(model)
    return models, None

def _run_on_models(compatible_accelerators, run_on, available_models):
    """Returns `(run_on_models, error)`: the TPU models that each workflow of `run_on` runs on.

    `run_on_models` is a struct with a list of TPU models for `presubmit`, `postsubmit` and
    `nightly`; see `_expand_workflow_models` for one workflow.
    """
    compat_models = list(compatible_accelerators.models)
    usable_models = [m for m in ALL_TPU_MODELS if m in compat_models and m in available_models]
    if not usable_models:
        return None, "none of the TPU models in compatible_accelerators (%s) have hardware in this CI" % (
            ", ".join(compat_models),
        )

    models = {}
    any_tpu_model = None
    for workflow_name in _WORKFLOWS:
        workflow_config = getattr(run_on, workflow_name)
        if workflow_config == ANY_TPU:
            continue
        workflow_models, error = _expand_workflow_models(workflow_config, workflow_name, compat_models, usable_models)
        if error:
            return None, error
        models[workflow_name] = workflow_models
        if any_tpu_model == None and type(workflow_config) == "tuple" and workflow_models:
            any_tpu_model = _select_preferred_tpu_model(workflow_models)

    # `ANY_TPU` is one TPU model for every workflow that uses it, so it never adds a target: the
    # preferred TPU model of the first workflow that lists TPU models, or else the preferred
    # compatible TPU model.
    if any_tpu_model == None:
        any_tpu_model = _select_preferred_tpu_model(usable_models)
    for workflow_name in _WORKFLOWS:
        if getattr(run_on, workflow_name) == ANY_TPU:
            models[workflow_name] = [any_tpu_model]

    if not (models["presubmit"] or models["postsubmit"] or models["nightly"]):
        return None, "at least one workflow in 'run_on' must run on a TPU model"
    return struct(
        presubmit = models["presubmit"],
        postsubmit = models["postsubmit"],
        nightly = models["nightly"],
    ), None

def _union_of_models(run_on_models):
    """Returns each TPU model that a workflow in `run_on_models` runs on, postsubmit's first."""
    models = []
    for model in run_on_models.postsubmit + run_on_models.presubmit + run_on_models.nightly:
        if model not in models:
            models.append(model)
    return models

def _fails_on_tags(models, available_models):
    """Returns the `fails-on-tpu-*` tag of each generation of `available_models` not in `models`."""
    generations = [TPU_MODEL_TO_GENERATION[m] for m in models]
    tags = []
    for model in available_models:
        generation = TPU_MODEL_TO_GENERATION[model]
        if generation not in generations and FAILS_ON_TAGS[generation] not in tags:
            tags.append(FAILS_ON_TAGS[generation])
    return tags

def _create_target_placement(model, hardware_tag, other_tags, presubmit, postsubmit, nightly):
    """Returns the target placement of one test target; see `bazel_dispatch_target_placements`."""
    return struct(
        model = model,
        hardware_tag = hardware_tag,
        tags = tuple([hardware_tag] + other_tags),
        presubmit = presubmit,
        postsubmit = postsubmit,
        nightly = nightly,
    )

def _target_placement_for_model(model, hardware_tag, other_tags, run_on_models):
    """Returns the target placement of `model`, in the workflows that list it in `run_on_models`."""
    return _create_target_placement(
        model,
        hardware_tag,
        other_tags,
        presubmit = model in run_on_models.presubmit,
        postsubmit = model in run_on_models.postsubmit,
        nightly = model in run_on_models.nightly,
    )

def _build_only_target_placement(model, hardware_tag, other_tags):
    """Returns the target placement of a test that the CI cannot schedule.

    No workflow is skipped: only a test that a parameter such as `notap` or `notest_oss` keeps out
    of the CI gets this target placement, and that parameter already decides where it runs.
    """
    return _create_target_placement(
        model,
        hardware_tag,
        other_tags,
        presubmit = True,
        postsubmit = True,
        nightly = True,
    )

def add_target_placement_tags(target_placement, tags):
    """Adds tags to a target placement from a dispatch function.

    Args:
        target_placement: Target placement struct; see `bazel_dispatch_target_placements`.
        tags: List of tags to add.

    Returns:
        The target placement with the tags added. A struct cannot be changed in place.
    """
    return _create_target_placement(
        target_placement.model,
        target_placement.hardware_tag,
        list(target_placement.tags[1:]) + tags,
        presubmit = target_placement.presubmit,
        postsubmit = target_placement.postsubmit,
        nightly = target_placement.nightly,
    )

def bazel_dispatch_target_placements(compatible_accelerators, run_on, available_models):
    """Returns the target placements for a CI where Bazel sends each target to one TPU model.

    A target runs on the TPU model that its hardware tag names, so a test gets one target for each
    TPU model that a workflow of `run_on` runs on.

    Args:
        compatible_accelerators: Struct created by `tpus()`.
        run_on: Struct created by `run_on_config()` that `specification_error` accepts.
        available_models: TPU models that the CI has hardware for.

    Returns:
        A `(target_placements, error)` tuple. Each target placement describes one test target to
        create, as a struct with these fields:
            model: TPU model that the target runs on.
            hardware_tag: `requires-*` tag that selects the hardware.
            tags: Tuple of the tags to add to the target, `hardware_tag` included.
            presubmit: Whether the target runs in presubmit.
            postsubmit: Whether the target runs in postsubmit.
            nightly: Whether the target runs in nightly.
        `error` is `None`, or the reason why the CI cannot schedule the test.
        `target_placements` then holds one target placement to build the test with, for a test
        that a parameter such as `notap` or `notest_oss` keeps out of the CI.
    """
    min_chips = compatible_accelerators.min_chips
    run_on_models, error = _run_on_models(compatible_accelerators, run_on, available_models)
    if error:
        model = _select_preferred_tpu_model(compatible_accelerators.models)
        return [_build_only_target_placement(model, _full_host_requires_tag(model, min_chips), [])], error

    models = _union_of_models(run_on_models)
    target_placements = []
    for model in models:
        # With several targets, each one fails on the other generations, so that a runner that
        # picks tests by tag (see `runner_dispatch_target_placements`) runs only the target of its
        # own TPU.
        other_tags = _fails_on_tags([model], available_models) if len(models) > 1 else []
        target_placements.append(_target_placement_for_model(
            model,
            _full_host_requires_tag(model, min_chips),
            other_tags,
            run_on_models,
        ))
    return target_placements, None

def _fits_single_target(run_on_models):
    """Returns whether one target that runners pick by tag can be used for the schedule in `run_on_models`.

    A runner runs a target in each of its workflows on every TPU model that it doesn't fail on, so
    postsubmit and nightly must run on the same TPU models, and presubmit on at most one of them.
    """
    if len(run_on_models.presubmit) > 1:
        return False
    if run_on_models.postsubmit and run_on_models.nightly:
        if sorted(run_on_models.postsubmit) != sorted(run_on_models.nightly):
            return False
    runner_models = run_on_models.postsubmit or run_on_models.nightly or run_on_models.presubmit

    # A single target can only run in presubmit on a TPU model that it also runs on in postsubmit
    # or nightly.
    return not run_on_models.presubmit or run_on_models.presubmit[0] in runner_models

def runner_dispatch_target_placements(compatible_accelerators, run_on, available_models):
    """Returns the target placements for a CI where each TPU model has a runner that picks tests by tag.

    A runner runs every target that is not tagged as failing on its TPU generation, so one target
    usually covers all the TPU models of a test. A test whose schedule cannot be described by one
    target (see `_fits_single_target`) gets one target for each TPU model that a workflow runs on instead.

    Args:
        compatible_accelerators: Struct created by `tpus()`.
        run_on: Struct created by `run_on_config()` that `specification_error` accepts.
        available_models: TPU models of the runners, one for each TPU generation.

    Returns:
        A `(target_placements, error)` tuple; see `bazel_dispatch_target_placements`.
    """
    min_chips = compatible_accelerators.min_chips

    # A multi-chip test must not share the runner's chips with another test.
    exclusive_tags = ["exclusive"] if min_chips > 1 else []
    fallback_model = _select_preferred_tpu_model(compatible_accelerators.models)
    fallback = [_build_only_target_placement(
        fallback_model,
        _runner_requires_tag(fallback_model, min_chips),
        exclusive_tags,
    )]

    run_on_models, error = _run_on_models(compatible_accelerators, run_on, available_models)
    if error:
        return fallback, error

    if _fits_single_target(run_on_models):
        # Non-empty `postsubmit` and `nightly` are equal here.
        runner_models = run_on_models.postsubmit or run_on_models.nightly
        model = run_on_models.presubmit[0] if run_on_models.presubmit else _select_preferred_tpu_model(runner_models)
        target_placements = [_create_target_placement(
            model,
            _runner_requires_tag(model, min_chips),
            exclusive_tags + _fails_on_tags(runner_models, available_models),
            presubmit = bool(run_on_models.presubmit),
            postsubmit = bool(run_on_models.postsubmit),
            nightly = bool(run_on_models.nightly),
        )]
    else:
        target_placements = [
            _target_placement_for_model(
                model,
                _runner_requires_tag(model, min_chips),
                exclusive_tags + _fails_on_tags([model], available_models),
                run_on_models,
            )
            for model in _union_of_models(run_on_models)
        ]

    for target_placement in target_placements:
        if target_placement.presubmit and not target_placement.postsubmit:
            return fallback, ("%s runs in presubmit but not in postsubmit; a runner cannot skip postsubmit for a " +
                              "target that it runs in presubmit") % target_placement.model
    return target_placements, None
