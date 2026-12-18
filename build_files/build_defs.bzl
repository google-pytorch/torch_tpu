# Copyright 2025 Google LLC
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

"""Common build definitions for torch_tpu."""

load("@bazel_skylib//rules:build_test.bzl", "build_test")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")
load("@rules_shell//shell:sh_test.bzl", "sh_test")
load(
    "@xla//third_party/py/rules_pywrap:pywrap.default.bzl",
    "use_pywrap_rules",
)
load("//bazel:supported_python_versions.bzl", "DEFAULT_PYTHON_VERSION", "SUPPORTED_PYTHON_VERSIONS")
load(
    "//build_files:accelerator_specification_internal.bzl",
    "OSS_TPU_RUNNER_CHIPS",
    "TPU_GENERATION_PREFERENCES",
    "TPU_MODEL_TO_GENERATION",
    "specification_error",
)
load("//build_files:rbe.bzl", "add_rbe_exec_properties", "has_rbe_pool", "select_rbe_shard_count")
load(
    "//build_files:tpu_tags.bzl",
    "get_tpu_chip_count",
    "get_tpu_generation",
    "required_tpu_chip_count",
)
load("//shims/build_cleaner:build_defs.bzl", "register_extension_info")
load(
    "//shims/build_files:build_defs.bzl",
    "get_target_placements",
    "process_accelerator_tags",
)
load("//shims/build_files:torch_version.bzl", "is_backend_dep", "reset_torch_config")
load("//shims/py_platform_test:py_platform_test.bzl", "py_platform_test")
load("//shims/py_rules:py_library.bzl", "py_library")
load("//shims/py_rules:py_test.bzl", "py_test")

# This file is torch_tpu implementation details and should not be imported by
# other projects.
visibility(
    [
        "//...",
        # Visibility is not ignored for .bzl loads in experimental
        # unlike regular targets.
        # copybara:uncomment "//experimental/users/...",
    ],
)

# Default C/C++ build flags for torch_tpu.
_TORCH_TPU_COPTS = [
    "-std=c++20",  # Align with pytorch.
    # Enable exceptions for reporting errors to pytorch. Without this, any
    # C++ exception thrown will immediately crash the process instead of being
    # converted to a Python exception.
    "-fexceptions",
    # Make unused variable a build error.
    "-Werror=unused-variable",
    # Enforce that member variables are initialized in the same order they are declared.
    "-Werror=reorder-ctor",
    # Enforce thread safety analysis.
    "-Werror=thread-safety-precise",
    # Use kineto backend for profiler.
    "-DUSE_KINETO",
    # By default, all compiler warnings in third_party/... headers are suppressed.
    # We must explicitly enable them for TorchTPU headers.
    "--no-system-header-prefix=third_party/py/torch_tpu/",
]

# What an exclusive OSS TPU test asks for in its `resources:tpu` tag. It locks
# every chip on its runner, so it asks for the biggest runner. On a smaller
# runner (e.g. 4-chip v7), Bazel still starts it once no other TPU test holds a
# chip as long as --allow_one_action_on_resource_unavailable is enabled (set on
# ci_tpu_v7 in oss/.bazelrc so a future default flip in b/405364605 won't break
# it).
_OSS_EXCLUSIVE_TEST_TPU_RESOURCES = max(OSS_TPU_RUNNER_CHIPS.values())

# Env for exclusive tests: parallel_accelerator_execute.sh gives a test every
# chip only when this is set.
_EXCLUSIVE_TEST_ENV = {"TORCH_TPU_EXCLUSIVE_TEST": "1"}

# Environment variables for `*_test_cov` targets that collect error coverage.
# Disables addr2line C++ stack trace symbolization to avoid symbolizer overhead
# and multiprocess hangs while still capturing C++ source locations. Also
# enables the error message format checks, which crash TorchTPU on error
# messages that don't follow the error message guidelines, in all builds
# (including OSS). Keep in sync with `COV_ENV` in tests/error_coverage_lib.py.
TEST_COV_ENV = {
    "TORCH_DISABLE_ADDR2LINE": "1",
    "TORCH_SHOW_CPP_STACKTRACES": "1",
    "TORCH_TPU_ENABLE_DEBUG_CHECKS": "1",
    "TORCH_TPU_INTERNAL_CHECK_ERROR_FORMAT": "1",
    "TORCH_TPU_INTERNAL_COLLECT_PY_ERROR_COV": "1",
    "TORCH_TPU_INTERNAL_BLOCK_ON_STREAM_EXIT": "0",
}

def _clamp_shard_count(is_oss, tags, shard_count):
    """Clamps shard_count in OSS to the maximum number of concurrent shards per test.

    In OSS CI, all test shards execute locally on a single runner VM rather than
    across independent Forge hosts:
    - When `"exclusive"` is in `tags`, every shard needs the whole runner (for
      TPU tests, `parallel_accelerator_execute.sh` locks all chips), so shards
      run one at a time and `shard_count` is clamped to 1 to avoid paying
      per-shard startup/teardown overhead N times serially.
    - When a multi-chip tag (`requires-tpu-<version>:<chips>`) is present,
      `shard_count` is clamped to `max(1, runner_chips // required_chips)`.
    In internal Google3 builds (`is_oss = False`), `shard_count` is left
    unchanged so Forge can run shards in parallel across multiple hosts.

    Args:
        is_oss: Whether the build is for OSS.
        tags: The list of tags on the test target.
        shard_count: The configured shard_count (or None).

    Returns:
        The clamped shard_count (or None if shard_count was None).
    """
    if not is_oss or shard_count == None or shard_count <= 1:
        return shard_count

    if "exclusive" in tags:
        return 1

    for tag in tags:
        required_chips = get_tpu_chip_count(tag)
        if required_chips != None and required_chips > 0:
            gen = get_tpu_generation(tag)
            runner_chips = OSS_TPU_RUNNER_CHIPS.get(gen)
            if runner_chips != None:
                available_slots = max(1, runner_chips // required_chips)
                shard_count = min(shard_count, available_slots)

    return shard_count

def tpu_gen(generation, reason = None):
    """Helper to configure explicit TPU generation requirements.

    Args:
        generation: The TPU generation to run on, e.g. "v5", "v6", "v7".
        reason: The reason why a specific generation must be used.

    Returns:
        A dict containing the generation and reason.
    """
    return {"generation": generation, "reason": reason}

_LSAN_SUPPRESSIONS = "//build_files:lsan_suppressions.txt"
_TSAN_SUPPRESSIONS = "//build_files:tsan_suppressions.txt"

def is_oss():
    """Returns whether this is an OSS version of torch_tpu."""

    return True  # copybara:comment(oss-only)
    # copybara:uncomment return False

def if_oss(oss_value, internal_value = None):
    """Returns a value based on whether this is an OSS version of torch_tpu."""
    if is_oss():
        return oss_value
    return internal_value

# Tag for tests that require multiple v5 TPU chips: 4 chips on OSS CI runners
# and 8 chips on internal Forge.
#
# "requires-tpu-v5lite:4" is not a valid internal Forge tag (Forge only supports
# single-chip "requires-tpu-v5lite" and 8-chip "requires-tpu-v5lite:8"), so it
# must only be used in the OSS branch of `if_oss(...)`. We write the internal
# codename here rather than the exported external tag because:
# 1. `tpu_tags.bzl` keys `_TPU_VERSION_TO_GENERATION` on `"requires-tpu-v5lite"`
#    before Copybara export.
# 2. Copybara's reversible `tpu_codenames_to_external` transform rewrites the
#    internal codenames to external tags across all BUILD/.bzl files and fails
#    the reversibility check if the exported tag is present in the internal
#    source of truth.
REQUIRES_V5_MULTI_DEVICE = if_oss(
    "requires-tpu-v5lite:4",
    "requires-tpu-v5lite:8",
)

def oss_target(rule_func, name, **kwargs):
    """Returns a target that is defined only in OSS."""
    if is_oss():
        return rule_func(name = name, **kwargs)
    return None

def internal_target(rule_func, name, **kwargs):
    """Returns a target that is defined only in the internal version of torch_tpu."""
    if not is_oss():
        return rule_func(name = name, **kwargs)
    return None

def adjust_cc_options(copts, features):
    """Adjusts the C/C++ build options for torch_tpu.

    Args:
        copts: The C/C++ compiler options to use.
        features: The blaze features to enable/disable.

    Returns:
        A tuple of the adjusted C/C++ compiler options and blaze features.
    """

    copts = copts or []
    copts += _TORCH_TPU_COPTS
    features = features or []

    # use_header_modules is enabled by default but incompatible with -fexceptions.
    # Therefore we must explicitly disable it here.
    features.append("-use_header_modules")
    return copts, features

def _route_backend_deps_through_fixed(name, deps):
    """Routes external backend deps through the reset_torch_config transition.

    In a wheel build, routes external backend deps through the
    reset_torch_config torch_version-reset transition, so the backend is built
    in a single configuration and pywrap factors it into one shared library
    instead of one copy per PyTorch version. A bazel-only build keeps the deps
    unchanged.
    """
    if type(deps) != "list":
        # A non-list deps value -- a bare select(), or the common
        # `[...] + select({...})` (a SelectorList) -- is opaque to Starlark: it
        # cannot be iterated or decomposed, so a backend @-dep hidden inside it
        # cannot be discovered and routed through reset_torch_config. Passing
        # it through would let such a dep silently escape pinning and fragment
        # the shared XLA base, so refuse the shape outright rather than
        # miscompile. Keep every dep (backend and conditional alike) in a plain
        # list; select() is not supported for torch_tpu_cc_library deps.
        fail(
            ("torch_tpu_cc_library {}: `deps` must be a plain list so backend " +
             "@-deps can be routed to the shared XLA base, but got a select(). " +
             "Backend deps hidden in a select cannot be pinned; keep deps a " +
             "plain list.").format(name),
        )
    pinned = [d for d in deps if is_backend_dep(d)]
    if not pinned:
        return deps
    kept = [d for d in deps if not is_backend_dep(d)]
    wrapped = []
    for i, dep in enumerate(pinned):
        fixed_name = "_{}_backend_fixed_{}".format(name, i)
        reset_torch_config(
            name = fixed_name,
            dep = dep,
            visibility = ["//visibility:private"],
        )
        wrapped.append(":" + fixed_name)
    return kept + select({
        "//:wheel_build_enabled": wrapped,
        "//conditions:default": pinned,
    })

def _get_tpu_version(tag):
    """Extracts the TPU version from a requires- tag, sanitized for target names."""
    return tag[len("requires-"):].replace(":", "_")

def _fail_on_generic_requires_tpu_tag(tags):
    """Fails if the generic 'requires-tpu' is present in the tags."""
    if "requires-tpu" in tags:
        fail(
            "The generic 'requires-tpu' tag is disallowed. Please specify a TPU generation.",
        )

# Exported for build_defs_test.bzl.
is_backend_dep_for_testing = is_backend_dep
get_tpu_version_for_testing = _get_tpu_version
clamp_shard_count_for_testing = _clamp_shard_count

def torch_tpu_cc_library(name, srcs = [], hdrs = [], copts = None, features = None, **kwargs):
    """Creates a C++ library for torch_tpu.

    Also creates a build_test for the library to ensure it is buildable.

    Args:
        name: The name of the library.
        srcs: The source files to compile. Must contain at most one .cc file.
        hdrs: The header files to export by the library. Must contain at most one .h file.
        copts: The C/C++ compiler options to use.
        features: The blaze features to enable/disable.
        **kwargs: Any additional arguments.
    """

    if len(srcs) > 1:
        fail("torch_tpu_cc_library must contain at most one srcs file. This reduces build bloat " +
             "and prevents circular dependencies between files.")
    if len(hdrs) > 1:
        fail("torch_tpu_cc_library must contain at most one hdrs file. This reduces build bloat " +
             "and prevents circular dependencies between files.")

    _fail_on_generic_requires_tpu_tag(kwargs.get("tags", []))

    kwargs["deps"] = _route_backend_deps_through_fixed(name, kwargs.get("deps", []))

    copts, features = adjust_cc_options(copts, features)
    cc_library(
        # ALLOW_CC_TARGETS=Definition of torch_tpu_cc_library
        name = name,
        srcs = srcs,
        hdrs = hdrs,
        copts = copts,
        features = features,
        **kwargs
    )
    build_test(
        name = name + "_build_test",
        targets = [":" + name],
    )

# Enable build_cleaner to clean up deps for torch_tpu_cc_library.
register_extension_info(
    extension = torch_tpu_cc_library,
    label_regex_for_dep = "{extension_name}",
)

def _is_cuda_test(tags):
    """Returns true if the test is a CUDA test."""
    for tag in tags:
        if tag.startswith("requires-gpu-"):
            return True
    return False

def _is_tpu_tag(tag):
    """Returns true if the tag is a TPU accelerator requirement tag."""
    return tag.startswith("requires-tpu") or get_tpu_generation(tag) != None

# build_test targets verify skipped tests still build, thus exclude skip tags
# to ensure they are picked up by build.
_BUILD_TEST_EXCLUDED_TAGS = (
    "notap",  # NOTAP_OK=for implementing notap logic
    "nopresubmit",
    "notest",
    "nonightly",
    "ops-test",
    # A build_test is a no-op, so it doesn't need the machine to itself.
    "exclusive",
)

def _sort_inplace(a_list):
    """Sorts a list in place and returns it."""
    sorted_list = sorted(a_list)
    for i in range(len(a_list)):
        a_list[i] = sorted_list[i]
    return a_list

def _is_errors_test(name):
    """Returns True if the given name is an error test name.

    Equivalent to the regex: .*errors_test.*
    """
    return name.find("errors_test") >= 0

def _target_placement_workflow_overrides(target_placement, is_oss):
    """Translates the workflows of a target placement into tag and build_test overrides.

    Args:
        target_placement: Target placement from `get_target_placements()`, or None.
        is_oss: Whether the build is for an OSS version of torch_tpu.

    Returns:
        A struct with fields:
            tags: Tags that skip the workflows that the target does not run in.
            add_manual: Whether to tag the target "manual".
            needs_build_test: Whether the target needs a build_test to be built in presubmit.
            tpu_generation: The TPU generation of the target in OSS, or None.
    """
    if target_placement == None:
        return struct(tags = [], add_manual = False, needs_build_test = False, tpu_generation = None)
    tags = []
    if not target_placement.presubmit:
        tags.append("nopresubmit")
    if is_oss and not target_placement.nightly:
        tags.append("nonightly")
    return struct(
        tags = tags,
        # OSS postsubmit runs `bazel test //...`, which leaves out "manual" targets. Internally,
        # skipping presubmit also skips local runs, as with `nopresubmit`.
        add_manual = (not target_placement.postsubmit) if is_oss else (not target_placement.presubmit),
        # Presubmit still builds a target that it doesn't run, through the target's build_test.
        needs_build_test = not target_placement.presubmit,
        # In OSS, the TPU generation selects the runner that runs the target in presubmit.
        tpu_generation = TPU_MODEL_TO_GENERATION[target_placement.model] if is_oss else None,
    )

def _check_and_adjust_test_tags(
        name,
        is_oss,
        size,
        timeout,
        nobuild,
        notap,
        nopresubmit,
        nolocal,
        notest_oss,
        nobuild_oss,
        nopresubmit_oss,
        nonightly_oss,
        oss_presubmit_tpu_generation,
        tags,
        shard_count = None,
        target_placement = None):
    """Validates and adjusts the test tags and calculates build test requirements.

    Args:
        name: The name of the test.
        is_oss: Whether the build is for an OSS version of torch_tpu. Normally, this parameter
            will be set to `is_oss()`. However, in tests for this .bzl file it can be set to the
            opposite of `is_oss()` to test the other version. This solves the problem that we
            cannot yet run the .bzl tests in OSS.
        size: The size of the test.
        timeout: The timeout of the test.
        nobuild: If given as a string, will not generate a build_test for the test. This implies
            nobuild_oss.
        notap: If given as a string, the test will be excluded from TAP, the string will be used
            as the reason, and a build_test named `<name>_build_test` will be added for the test
            to ensure it is buildable. This implies notest_oss.
        nopresubmit: If given as a string, the test will be excluded from presubmit, and the
            string will be used as the reason. In internal builds, a build_test named
            `<name>_build_test` will be added for the test to ensure it is buildable in presubmit.
        nolocal: By default, we tag a test as "manual" if either notap or nopresubmit is
            set, so that it is excluded from local `blaze test //src/torch_tpu/...`
            runs. This behavior can be overridden by setting nolocal to a non-empty
            string - that will add a "manual" tag to the test regardless of notap or nopresubmit,
            and the string will be used as the reason.
        notest_oss: If True, the test will not be run in OSS,
            but it will still be built.
        nobuild_oss: If True, the test will not be built nor
            run in OSS. You should strongly prefer notest_oss to
            this!
        nopresubmit_oss: If a string is provided, the test will be built but not run in the
            non-nightly OSS, and it will be built and run in the nightly OSS.
        nonightly_oss: If a string is provided, the test will be built but not run in the nightly
            OSS.
        oss_presubmit_tpu_generation: Optional integer specifying the TPU generation to run this
            test on in OSS presubmit.
        tags: The tags to add to the test.
        shard_count: Optional integer specifying the number of test shards.
        target_placement: Optional target placement from `get_target_placements()`, for a test
            that uses `compatible_accelerators`. The workflows that it does not run in are skipped,
            and its TPU model gives the TPU generation in OSS.

    Returns:
        A struct with fields:
            create_build_test: Boolean, whether to create a build test.
            build_test_tags: List of tags for the build test.
            shard_count: The shard_count after OSS clamping, or None.
            tpu_generation: The TPU generation ("v5", "v6", "v7") in OSS, or None.

    Side effects:
        Updates the `tags` list with desired tags and sorts it. The sorting is just to
        normalize the list for easy testing.
    """

    # Use the nopresubmit parameter instead of tags.
    if "nopresubmit" in tags:
        fail("Please use the `nopresubmit=\"<reason>\"` parameter instead " +
             "of the 'nopresubmit' tag so that you can document the reason.")
    if "postsubmit" in tags:
        fail("Please use the `nopresubmit=\"<reason>\"` parameter instead " +
             "of the 'postsubmit' tag so that you can document the reason.")

    # Error tests should not run in *san builds.
    if _is_errors_test(name) and "nosan" not in tags:  # nosan not used in tags.
        fail(name + " is an error test. Please add a 'nosan' tag " +  # nosan not used in tags.
             "to skip *san builds as they may change some error messages and aren't a set-up " +
             "for TorchTPU users.")

    # Adjust tags for nobuild.
    if nobuild != None:
        # Enforce that nobuild is a non-empty string.
        if type(nobuild) != "string" or not nobuild:
            fail("nobuild must be a non-empty string documenting why the test " +
                 "should be skipped in build.")
        tags.append("nobuild")  # So that we know that this test shouldn't have a build_test.

    if type(notest_oss) != "bool":
        fail("notest_oss must be a Boolean.")
    if type(nobuild_oss) != "bool":
        fail("nobuild_oss must be a Boolean.")

    # Adjust tags for nobuild_oss and notest_oss
    #
    # This must come before the logic adding the build_test
    if nobuild_oss:
        # nobuild_oss should only affect the OSS build.
        if is_oss and "nobuild" not in tags:
            tags.append("nobuild")

        notest_oss = True  # NOTEST_OSS_OK=nobuild_oss implies notest_oss

    if notest_oss:
        # notest_oss should only affect the OSS build.
        if is_oss:
            tags.append("notest")

    if nonightly_oss != None:
        if type(nonightly_oss) != "string" or not nonightly_oss:
            fail("nonightly_oss must be a non-empty string documenting why the test " +
                 "should be skipped in the nightly OSS.")

        # nonightly_oss should only affect the OSS build.
        if is_oss and "nonightly" not in tags:
            tags.append("nonightly")

    if nopresubmit_oss != None:
        if type(nopresubmit_oss) != "string" or not nopresubmit_oss:
            fail("nopresubmit_oss must be a non-empty string documenting why the test " +
                 "should be skipped in the non-nightly OSS.")

        # nopresubmit_oss should only affect the OSS build.
        if is_oss and "nopresubmit" not in tags:
            tags.append("nopresubmit")

    # Adjust tags for notap.
    #
    # Whether to skip the test in local `blaze test //src/torch_tpu/...` runs.
    skip_local = False
    if "notap" in tags:  # NOTAP_OK=for implementing notap logic
        fail("notap must be passed as an argument to torch_tpu_cc_test, not as a tag.")
    if notap != None:
        # Enforce that notap is a non-empty string.
        if type(notap) != "string" or not notap:
            fail("notap must be a non-empty string documenting why the test " +
                 "should be skipped on TAP.")
        tags.append("notap")  # NOTAP_OK=for implementing notap logic
        if "notest" not in tags:
            tags.append("notest")  # notap implies notest_oss.

        if nopresubmit != None:
            fail("notap and nopresubmit cannot both be set.")

        # Skip in local runs as it's unreasonable to ask people to keep a notap test green.
        skip_local = True
    if (size == "enormous" or timeout == "eternal") and not notap:
        fail("Tests with size 'enormous' or timeout 'eternal' are always skipped by TAP. " +
             "Please add a 'notap' argument to torch_tpu_*_test() to make the fact explicit.")

    clamped_shard_count = _clamp_shard_count(
        is_oss = is_oss,
        tags = tags,
        shard_count = shard_count,
    )

    # Adjust tags for nopresubmit.
    # The build_test does not inherit the "nopresubmit" tag since it is in
    # _BUILD_TEST_EXCLUDED_TAGS.
    if nopresubmit != None:
        # Enforce that nopresubmit is a non-empty string.
        if type(nopresubmit) != "string" or not nopresubmit:
            fail("nopresubmit must be a non-empty string documenting why the test " +
                 "should be skipped in presubmit.")

        if "nopresubmit" not in tags:
            # This tag causes the test to be skipped in presubmit.
            tags.append("nopresubmit")

            # Skip in local runs as it's unreasonable to ask people to keep a
            # nopresubmit test green.
            skip_local = True

    # Skip the workflows that `run_on` leaves the accelerator target out of.
    placement = _target_placement_workflow_overrides(target_placement, is_oss)
    for tag in placement.tags:
        if tag not in tags:
            tags.append(tag)
    if placement.add_manual:
        skip_local = True

    # Add a companion _build_test, unless nobuild is set, for tests that would otherwise not be
    # built: notap and nopresubmit tests internally, and notest/nonightly/nopresubmit/ops-test
    # tests in OSS. Internally, this makes sure that e.g. strict deps, visibility and build-action
    # input-limit breakages in skipped tests are caught in presubmit.
    # Targets with notest_oss cannot be built in OSS because flag `--build_tests_only` is active.
    # Instead of removing `--build_tests_only` to include all unused binaries/libraries in OSS
    # builds, we generate a companion _build_test target for notest_oss tests.
    create_build_test = False
    build_test_tags = []
    if is_oss:
        # Only nopresubmit_oss (not nopresubmit) generates a build_test in OSS, and so does an
        # accelerator target that skips presubmit.
        create_build_test = (
            "notest" in tags or
            "nonightly" in tags or
            nopresubmit_oss != None or
            placement.needs_build_test or
            "ops-test" in tags
        ) and "nobuild" not in tags
    else:
        skip_presubmit = "notap" in tags or "nopresubmit" in tags  # NOTAP_OK=for implementing notap logic
        create_build_test = skip_presubmit and "nobuild" not in tags
    if create_build_test:
        # build_test targets only verify compilation and do not execute test logic.
        # 1. Exclude skip tags and CPU reservation tags (cpu:*) to avoid inflating
        #    Forge CPU reservations (go/forge-cpu).
        # 2. Exclude TPU accelerator tags: TPU compilation does not require physical TPU hardware,
        #    and reserving TPUs for a no-op build_test triggers Forge's accelerator watchdog
        #    (go/forge-accel-or-fail).
        # 3. Exclude GPU accelerator tags (requires-gpu*): CUDA build_test targets only verify
        #    compilation under --config=cuda and execute a trivial exit 0 script. Reserving physical
        #    GPUs (especially constrained H100/B200 hardware) exhausts Forge test capacity.
        #    Instead, tag them with "cuda-build-test" so the third_party.py.torch_tpu.cuda TAP
        #    blueprint builds and runs them under --config=cuda on standard CPU test runners.
        build_test_tags = [
            tag
            for tag in tags
            if (
                tag not in _BUILD_TEST_EXCLUDED_TAGS and
                not tag.startswith("cpu:") and
                not _is_tpu_tag(tag) and
                not tag.startswith("fails-on-tpu-") and
                not tag.startswith("ok-to-wait-for-") and
                not tag.startswith("requires-gpu") and
                not tag.startswith("requires-accel-")
            )
        ]
        if _is_cuda_test(tags):
            build_test_tags.append("cuda-build-test")
        _sort_inplace(build_test_tags)

    # Adjust tags for nolocal.
    # Adding "manual" below must come after build_test_tags is computed, so that the build_test
    # does not inherit it and is still built in presubmit.
    if "manual" in tags:
        fail("Do not use the 'manual' tag to exclude the test from matching pattern " +
             "wildcards like //src/torch_tpu/... - notap or nopresubmit already " +
             "implies 'manual'. If you want to force the test to be manual, add a " +
             "'nolocal = \"<reason>\",' argument to torch_tpu_*_test() instead.")
    if nolocal != None:
        # Enforce that nolocal is a non-empty string.
        if type(nolocal) != "string" or not nolocal:
            fail("nolocal must be a non-empty string documenting why the test " +
                 "should be skipped in local runs.")
        skip_local = True
    if skip_local:
        # This tag causes the test to be skipped when a user runs
        # `blaze test //src/torch_tpu/...`, and in OSS postsubmit, which runs
        # `bazel test //...`.
        tags.append("manual")

    if "oss_ready_cpu" in tags or "oss_ready_tpu" in tags:
        fail("The 'oss_ready_cpu' and 'oss_ready_tpu' tags no longer have any " +
             "effect. Tests are enabled by default in OSS.")

    # Ensure requires-gpu-* and TPU requirements are mutually exclusive.
    gpu_tags = [t for t in tags if t.startswith("requires-gpu-")]
    if gpu_tags:
        has_tpu_tag = any([_is_tpu_tag(t) for t in tags])
        if has_tpu_tag or oss_presubmit_tpu_generation != None:
            fail("Test '%s' has both TPU requirements and GPU tags (%s). A test cannot require both TPU and GPU." % (name, gpu_tags))

    tpu_generation = None
    if is_oss:
        if placement.tpu_generation != None:
            tpu_generation = placement.tpu_generation
            tags.append("presubmit-" + tpu_generation)
        elif oss_presubmit_tpu_generation != None:
            if type(oss_presubmit_tpu_generation) != "dict" or "generation" not in oss_presubmit_tpu_generation or "reason" not in oss_presubmit_tpu_generation:
                fail("oss_presubmit_tpu_generation must be a dict generated by tpu_gen().")
            if not oss_presubmit_tpu_generation["reason"]:
                fail("A reason must be provided when explicitly specifying an oss_presubmit_tpu_generation.")
            tpu_generation = oss_presubmit_tpu_generation["generation"]
            if ("fails-on-tpu-" + tpu_generation) in tags:
                fail("Test cannot specify oss_presubmit_tpu_generation generation=\"%s\" and fails-on-tpu-%s." % (tpu_generation, tpu_generation))
            tags.append("presubmit-" + tpu_generation)
        elif any([t.startswith("requires-tpu") for t in tags]):
            for gen in TPU_GENERATION_PREFERENCES:
                if ("fails-on-tpu-" + gen) not in tags:
                    tpu_generation = gen
                    tags.append("presubmit-" + gen)
                    break

            if not tpu_generation:
                fail("TPU tests failing on all generations in OSS should use notest_oss instead.")

    # Bazel forces exclusive tests to run locally, which keeps them off RBE.
    # exclusive-if-local drops that, so every OSS exclusive test (CPU ones too)
    # can run on RBE, but OSS Bazel still runs these tests one at a time there.
    # So TPU tests that run on an RBE pool get neither tag, and their
    # resources:tpu tag below keeps them from sharing chips on local runs. CPU
    # tests keep it, since nothing else keeps them apart on local runs.
    # torch_tpu_py_test and torch_tpu_cc_test set TORCH_TPU_EXCLUSIVE_TEST from
    # the caller's tags, so they still see "exclusive".
    is_exclusive = "exclusive" in tags
    if is_oss and is_exclusive:
        tags.remove("exclusive")
        if tpu_generation == None or not has_rbe_pool(tags, tpu_generation):
            tags.append("exclusive-if-local")

    # .bazelrc sets --local_resources=tpu to the runner's chip count, so Bazel
    # only starts a local TPU test when its chips are free. Remote runs ignore
    # the tag.
    # parallel_accelerator_execute.sh gives a non-exclusive test one chip, so
    # tpu:<chips> over-reserves for a multi-chip test that isn't exclusive.
    # That's safe, and it matches the hardware the test asks for.
    if is_oss and tpu_generation != None:
        tpu_resources = _OSS_EXCLUSIVE_TEST_TPU_RESOURCES if is_exclusive else required_tpu_chip_count(tags)
        tags.append("resources:tpu:%d" % tpu_resources)
    process_accelerator_tags(tags)
    _sort_inplace(tags)

    return struct(
        create_build_test = create_build_test,
        build_test_tags = build_test_tags,
        shard_count = clamped_shard_count,
        tpu_generation = tpu_generation,
    )

def check_and_adjust_test_tags_for_testing(
        is_oss,
        name = "test",
        size = "small",
        timeout = "short",
        nobuild = None,
        notap = None,
        nopresubmit = None,
        nolocal = None,
        notest_oss = False,  # NOTEST_OSS_OK=Default parameter in test helper
        nobuild_oss = False,  # NOBUILD_OSS_OK=Default parameter in test helper
        nopresubmit_oss = None,
        nonightly_oss = None,
        oss_presubmit_tpu_generation = None,
        tags = None,
        shard_count = None,
        target_placement = None):
    """Public wrapper for testing."""
    if tags == None:
        tags = []
    return _check_and_adjust_test_tags(
        name = name,
        is_oss = is_oss,
        size = size,
        timeout = timeout,
        nobuild = nobuild,
        notap = notap,
        nopresubmit = nopresubmit,
        nolocal = nolocal,
        notest_oss = notest_oss,  # NOTEST_OSS_OK=Forwarding parameter in test helper
        nobuild_oss = nobuild_oss,  # NOBUILD_OSS_OK=Forwarding parameter in test helper
        nopresubmit_oss = nopresubmit_oss,
        nonightly_oss = nonightly_oss,
        oss_presubmit_tpu_generation = oss_presubmit_tpu_generation,
        tags = tags,
        shard_count = shard_count,
        target_placement = target_placement,
    )

def _runs_in_ci(is_oss, nobuild, notap, notest_oss, nobuild_oss):
    """Returns whether a test runs in the CI that the build is for.

    `notap` keeps a test out of both CIs. In OSS, `nobuild`, `notest_oss` and `nobuild_oss` keep it
    out too, mirroring `_check_and_adjust_test_tags`, where `nobuild` implies `nobuild_oss`, `notap`
    implies `notest_oss`, and `nobuild_oss` implies `notest_oss`.

    Args:
        is_oss: Whether the build is for OSS. Normally `is_oss()`; tests for this .bzl file pass
            both values.
        nobuild: Optional reason string for `nobuild`.
        notap: Optional reason string for `notap`.
        notest_oss: Whether OSS test execution is disabled.
        nobuild_oss: Whether OSS building is disabled.

    Returns:
        `True` if the test executes in that CI, else `False`.
    """
    if is_oss:
        return not (nobuild or notap or notest_oss or nobuild_oss)
    return notap == None

def _check_compatible_accelerators_tags(tags):
    """Checks whether `tags` directly selects TPU hardware or scheduling.

    Args:
        tags: List of target tag strings.

    Returns:
        An error message string if conflicting TPU tags are present, or `None`.
    """
    conflicting_tags = [
        t
        for t in tags
        if (
            _is_tpu_tag(t) or
            t.startswith("fails-on-tpu-") or
            t.startswith("presubmit-v") or
            t.startswith("ok-to-wait-for-")
        )
    ]
    if not conflicting_tags:
        return None
    return (
        "Do not pass TPU hardware or scheduling tags %s in 'tags' when using " +
        "'compatible_accelerators'; configure compatibility via tpus() and workflow " +
        "selection via 'run_on' instead."
    ) % (conflicting_tags,)

def _accelerator_target_placements(
        *,
        name,
        compatible_accelerators,
        run_on,
        runs_in_ci,
        oss_presubmit_tpu_generation,
        run_on_accelerators,
        tags):
    """Returns the target placements of a test that uses `compatible_accelerators`.

    Args:
        name: Base name of the test target.
        compatible_accelerators: Struct returned by `tpus()`, or `None`.
        run_on: Struct returned by `run_on_config()`, or `None`.
        runs_in_ci: Whether the test runs in the CI that the build is for; see `_runs_in_ci`.
        oss_presubmit_tpu_generation: Legacy `tpu_gen()` dict, or `None`.
        run_on_accelerators: Legacy multi-accelerator tag list, or `None`.
        tags: Existing tag list on the target.

    Returns:
        A list of target placements from `get_target_placements()`, or `None` if the test does
        not use `compatible_accelerators`.
    """
    if compatible_accelerators == None and run_on == None:
        return None

    if run_on_accelerators:
        fail("'compatible_accelerators' and 'run_on_accelerators' are mutually exclusive.")
    if oss_presubmit_tpu_generation != None:
        fail("'compatible_accelerators' and 'oss_presubmit_tpu_generation' are mutually exclusive. " +
             "Configure workflow accelerators via 'run_on' instead.")
    tags_error = _check_compatible_accelerators_tags(tags)
    if tags_error:
        fail(tags_error)
    error = specification_error(compatible_accelerators, run_on)
    if error:
        fail("%s: %s" % (name, error))

    target_placements, error = get_target_placements(compatible_accelerators, run_on)

    # A test that this CI runs must have a specification that this CI can schedule. Any other
    # test is still created and built, from the one target placement returned with the error.
    if error and runs_in_ci:
        fail(("%s: %s. Use if_oss(...) to give each CI its own 'compatible_accelerators' or " +
              "'run_on', or keep the test out of this CI (notap, or notest_oss for OSS only).") % (
            name,
            error,
        ))
    return target_placements

def _target_placement_name(name, target_placements, target_placement):
    """Returns the name of a test target: `name`, or `<name>_<TPU version>` if the test has several."""
    if len(target_placements) == 1:
        return name
    return name + "_" + _get_tpu_version(target_placement.hardware_tag)

# Exported for build_defs_test.bzl.
check_compatible_accelerators_tags_for_testing = _check_compatible_accelerators_tags
runs_in_ci_for_testing = _runs_in_ci

def torch_tpu_cc_test(
        name,
        size = None,
        timeout = None,
        srcs = [],
        copts = None,
        features = None,
        args = None,
        linkstatic = True,
        shuffle_tests = True,
        fail_if_no_test_linked = True,
        nobuild = None,
        notap = None,
        nopresubmit = None,
        nolocal = None,
        notest_oss = False,  # NOTEST_OSS_OK=Default parameter in torch_tpu_cc_test macro
        nobuild_oss = False,  # NOBUILD_OSS_OK=Default parameter in torch_tpu_cc_test macro
        nopresubmit_oss = None,
        nonightly_oss = None,
        oss_presubmit_tpu_generation = None,
        compatible_accelerators = None,
        run_on = None,
        tags = None,
        requires_libtpu = None,
        use_tcmalloc = False,
        **kwargs):
    """Creates a cc_test for torch_tpu.

    Compared to cc_test, this sets default options for best practices.

    Args:
        name: The name of the test.
        size: The size of the test.
        timeout: The timeout of the test.
        srcs: The source files to compile. Must contain at most one .cc file.
        copts: The C/C++ compiler options to use.
        features: The blaze features to enable/disable.
        args: The arguments to pass to the test.
        linkstatic: Whether to link statically. We link statically by default to catch duplicate
            definitions and increase accelerator utilization by reducing test run time.
        shuffle_tests: Whether to shuffle the test cases.
        fail_if_no_test_linked: Whether to fail if no tests are linked.
        nobuild: If given as a string, will not generate a build_test for the test. This implies
            nobuild_oss.
        notap: If given as a string, the test will be excluded from TAP, the string will be used
            as the reason, and a build_test named `<name>_build_test` will be added for the test
            to ensure it is buildable. This implies notest_oss.
        nopresubmit: If given as a string, the test will be excluded from presubmit, and the
            string will be used as the reason. In internal builds, a build_test named
            `<name>_build_test` will be added for the test to ensure it is buildable in presubmit.
        nolocal: By default, we tag a test as "manual" if either notap or nopresubmit is
            set, so that it is excluded from local `blaze test //src/torch_tpu/...`
            runs. This behavior can be overridden by setting nolocal to a non-empty
            string - that will add a "manual" tag to the test regardless of notap or nopresubmit,
            and the string will be used as the reason.
        notest_oss: If True, the test will not be run in OSS,
            but it will still be built.
        nobuild_oss: If True, the test will not be built nor
            run in OSS. You should strongly prefer notest_oss to
            this!
        nopresubmit_oss: If a string is provided, the test will be built but not run in the
            non-nightly OSS, and it will be built and run in the nightly OSS.
        nonightly_oss: If a string is provided, the test will be built but not run in the nightly
            OSS.
        oss_presubmit_tpu_generation: Optional tpu_gen() specifying the TPU generation to run this
            test on in OSS presubmit.
        compatible_accelerators: Optional struct returned by `tpus()` declaring TPU compatibility
            and minimum chip count. Mutually exclusive with TPU hardware or scheduling tags and
            `oss_presubmit_tpu_generation`.
        run_on: Optional struct returned by `run_on_config()` configuring which compatible
            accelerators run across CI workflows. Requires `compatible_accelerators`.
        requires_libtpu: If True, wraps the C++ test inside an sh_test wrapper
            in OSS to load libtpu.so cleanly. If None (default), the value is set
            depending on whether the test is declared as running on TPUs (`True`)
            or CPUs (`False`). Note that requires_libtpu only means the test needs `libtpu` -
            it does NOT imply that the test needs an actual TPU (in fact most such tests run
            on CPU).
        use_tcmalloc: If True, links against @com_google_tcmalloc//tcmalloc in OSS.
        tags: The tags to add to the test.
        **kwargs: Any additional arguments.
    """

    if len(srcs) > 1:
        fail("torch_tpu_cc_test must contain at most one srcs file. This prevents build bloat " +
             "and circular dependencies between files.")

    copts, features = adjust_cc_options(copts, features)

    args = args or []
    if shuffle_tests:
        # Shuffle tests to avoid test ordering dependencies.
        args = args + ["--gtest_shuffle" if is_oss() else "--gunit_shuffle"]
    if fail_if_no_test_linked:
        # Fail if no tests are linked. This is to avoid having a test target that does not run any
        # tests. This can happen if the test's link options are not set correctly.
        args = args + [
            "--gtest_fail_if_no_test_linked" if is_oss() else "--gunit_fail_if_no_test_linked",
        ]

    # Prevent the massive output of per-thread stack traces when a test
    # crashes. Such logs are usually more painful than useful. One can
    # opt out of this behavior by setting `--suppress_failure_output`
    # in a test target's `args` field, or by passing
    # `--test_arg=--nosuppress_failure_output` on the bazel command line.
    #
    # Note that we add this arg before the user-provided args so that the
    # user can override it in the `args` field (the last arg wins).
    if not is_oss():
        args = ["--suppress_failure_output"] + args
    tags = list(tags) if tags else []
    _fail_on_generic_requires_tpu_tag(tags)
    target_placements = _accelerator_target_placements(
        name = name,
        compatible_accelerators = compatible_accelerators,
        run_on = run_on,
        runs_in_ci = _runs_in_ci(
            is_oss = is_oss(),
            nobuild = nobuild,
            notap = notap,
            notest_oss = notest_oss,  # NOTEST_OSS_OK=Forwarding parameter in torch_tpu_cc_test macro
            nobuild_oss = nobuild_oss,  # NOBUILD_OSS_OK=Forwarding parameter in torch_tpu_cc_test macro
        ),
        oss_presubmit_tpu_generation = oss_presubmit_tpu_generation,
        run_on_accelerators = None,
        tags = tags,
    )
    target_placement = None
    if target_placements != None:
        if len(target_placements) > 1:
            fail(("%s: torch_tpu_cc_test creates one target, but 'compatible_accelerators' and " +
                  "'run_on' ask for one on each of %s.") % (
                name,
                [placement.model for placement in target_placements],
            ))
        target_placement = target_placements[0]
        tags = tags + [tag for tag in target_placement.tags if tag not in tags]
    data = list(kwargs.pop("data", []))
    if is_oss():
        data = data + ["@bazel_tools//tools/bash/runfiles"]
    kwargs["data"] = data

    cc_test_name = name
    cc_test_tags = tags
    effective_tags = list(tags)

    raw_shard_count = kwargs.get("shard_count", None)
    result = _check_and_adjust_test_tags(
        name = name,
        is_oss = is_oss(),
        size = size,
        timeout = timeout,
        nobuild = nobuild,
        notap = notap,
        nopresubmit = nopresubmit,
        nolocal = nolocal,
        notest_oss = notest_oss,  # NOTEST_OSS_OK=Forwarding parameter in torch_tpu_cc_test macro
        nobuild_oss = nobuild_oss,  # NOBUILD_OSS_OK=Forwarding parameter in torch_tpu_cc_test macro
        nopresubmit_oss = nopresubmit_oss,
        nonightly_oss = nonightly_oss,
        oss_presubmit_tpu_generation = oss_presubmit_tpu_generation,
        tags = effective_tags,
        shard_count = raw_shard_count,
        target_placement = target_placement,
    )
    if result.shard_count != None:
        kwargs["shard_count"] = select_rbe_shard_count(
            raw_shard_count,
            result.shard_count,
            effective_tags,
            result.tpu_generation,
        )

    if "exclusive" in tags:
        kwargs["env"] = (kwargs.get("env") or {}) | _EXCLUSIVE_TEST_ENV

    if requires_libtpu == None:
        # requires-tpu is a generic tag automatically applied whenever at least
        # one requires-tpu-X tag is present, where X is a TPU generation.
        requires_libtpu = is_oss() and "requires-tpu" in effective_tags

    is_wrapped = is_oss() and requires_libtpu

    # TODO(b/479574836): This is implemented with a hack to set up the libtpu
    # environment; refactor this when libtpu has an API equivalent to the Python
    # initialization logic.
    if is_wrapped:
        cc_test_name = name + "_bin"
        cc_test_tags = list(effective_tags)

        # Tag the C++ binary as manual/notest to prevent direct execution in
        # OSS; it should only run via the sh_test wrapper.
        for t in ["manual", "notest"]:
            if t not in cc_test_tags:
                cc_test_tags.append(t)

        # Define a wrapper around the C++ binary that sets up the libtpu environment
        sh_test_kwargs = {}

        # List of cc attributes we don't want to forward to sh_test.
        _INVALID_SH_TEST_ATTRS = [
            "deps",
            "copts",
            "linkopts",
            "includes",
            "defines",
            "local_defines",
            "linkstatic",
            "malloc",
            "stamp",
            "alwayslink",
            "additional_compiler_inputs",
            "textual_hdrs",
            "exec_properties",  # Handled explicitly below
            "data",  # Passed explicitly below
        ]
        for attr, value in kwargs.items():
            if attr not in _INVALID_SH_TEST_ATTRS:
                sh_test_kwargs[attr] = value

        if "exec_properties" in kwargs and kwargs["exec_properties"]:
            # Filter out C++ execution group properties (e.g. cpp_link, cpp_compile)
            # because sh_test does not have those execution groups.
            filtered_exec_properties = {
                k: v
                for k, v in kwargs["exec_properties"].items()
                if not k.startswith("cpp_link.") and not k.startswith("cpp_compile.")
            }
            if filtered_exec_properties:
                sh_test_kwargs["exec_properties"] = filtered_exec_properties

        add_rbe_exec_properties(sh_test_kwargs, effective_tags, result.tpu_generation)

        sh_test(
            name = name,
            size = size,
            timeout = timeout,
            srcs = ["//ci/tools:run_cc_tpu_test.sh"],
            args = ["$(location :" + cc_test_name + ")"] + args,
            data = [
                ":" + cc_test_name,
                "//shims/libtpu:pypi_libtpu_whl",
            ] + data,
            tags = effective_tags,
            **sh_test_kwargs
        )
    else:
        cc_test_tags = effective_tags
        add_rbe_exec_properties(kwargs, effective_tags, result.tpu_generation)

    if result.create_build_test:
        build_test(
            name = name + "_build_test",
            targets = [":" + name],
            tags = result.build_test_tags,
        )

    # Link Bazel-built tcmalloc into C++ test binaries when explicitly opted in
    # via use_tcmalloc = True (falling back to the default allocator under TSAN
    # to avoid conflicts with ThreadSanitizer's allocator interceptors).
    if is_oss() and use_tcmalloc and "malloc" not in kwargs:
        kwargs["malloc"] = select({
            "//:tsan_build": "@bazel_tools//tools/cpp:malloc",
            "//conditions:default": "@com_google_tcmalloc//tcmalloc",
        })

    # Define the C++ test target (handles compilation, compilation options, and static linking)
    cc_test(
        # ALLOW_CC_TARGETS=Definition of torch_tpu_cc_test
        name = cc_test_name,
        size = size,
        timeout = timeout,
        srcs = srcs,
        copts = copts,
        args = args,
        features = features,
        linkstatic = linkstatic,
        tags = cc_test_tags,
        **kwargs
    )

# Enable build_cleaner to clean up deps for torch_tpu_cc_test.
register_extension_info(
    extension = torch_tpu_cc_test,
    label_regex_for_dep = "{extension_name}",
)

def torch_tpu_py_library(name, srcs = [], allow_multiple_srcs = False, **kwargs):
    """Creates a pytype_strict_library for torch_tpu.

    Also creates a build_test for the library to ensure it is buildable.

    Args:
        name: The name of the library.
        srcs: The source files for the library. Must contain at most one .py file unless allow_multiple_srcs is True.
        allow_multiple_srcs: Whether to allow multiple srcs files.
        **kwargs: Any additional arguments.
    """

    if len(srcs) > 1 and not allow_multiple_srcs:
        fail("torch_tpu_py_library must contain at most one srcs file. This prevents build bloat " +
             "and circular dependencies between files.")

    _fail_on_generic_requires_tpu_tag(kwargs.get("tags", []))

    deps = kwargs.pop("deps", [])
    if not is_oss():
        if type(deps) == "list":
            if "//src/torch_tpu/_internal:testing" not in deps:
                deps = deps + ["//src/torch_tpu/_internal:testing"]
        else:
            deps = deps + ["//src/torch_tpu/_internal:testing"]
    else:
        # In OSS, dynamically route @pypi// dependencies to @pypi_cuda// if --config=cuda is used
        if type(deps) == "list":
            pypi_pkgs = [dep[len("@pypi//"):] for dep in deps if type(dep) == "string" and dep.startswith("@pypi//")]
            other_deps = [dep for dep in deps if not (type(dep) == "string" and dep.startswith("@pypi//"))]
            if pypi_pkgs:
                deps = other_deps + select({
                    "//shims/torch:use_cuda_torch": ["@pypi_cuda//" + pkg for pkg in pypi_pkgs],
                    "//conditions:default": ["@pypi//" + pkg for pkg in pypi_pkgs],
                })

    if "pytype_srcs" in kwargs:
        kwargs["pyi_srcs"] = kwargs.pop("pytype_srcs") or []
    if "pytype_deps" in kwargs:
        kwargs["pyi_deps"] = kwargs.pop("pytype_deps") or []
    kwargs.setdefault("type_checking", True)

    py_library(
        # PY_LIBRARY_OK=for implementing torch_tpu_py_library.
        name = name,
        srcs = srcs,
        deps = deps,
        **kwargs
    )
    build_test(
        name = name + "_build_test",
        targets = [":" + name],
    )

# Enable build_cleaner to clean up deps for torch_tpu_py_library.
register_extension_info(
    extension = torch_tpu_py_library,
    label_regex_for_dep = "{extension_name}",
)

def _prepend_to_env(env, key, value):
    """Prepends a value to an environment variable in a dictionary.

    Args:
        env: The dictionary of environment variables.
        key: The key of the environment variable.
        value: The value to prepend.
    """
    if key in env:
        env[key] = value + ":" + env[key]
    else:
        env[key] = value

def torch_tpu_py_test(
        name,
        srcs = [],
        deps = [],
        args = None,
        shuffle_tests = True,
        autoload = True,
        is_wheel_test = False,
        use_tcmalloc = False,
        extra_pywrap_deps = ["//csrc/common:pywrap_torch_tpu"],
        strict = False,
        size = None,
        timeout = None,
        platform = None,
        nobuild = None,
        notap = None,
        nopresubmit = None,
        nolocal = None,
        notest_oss = False,  # NOTEST_OSS_OK=Default parameter in _torch_tpu_py_test_internal macro
        nobuild_oss = False,  # NOBUILD_OSS_OK=Default parameter in _torch_tpu_py_test_internal macro
        nopresubmit_oss = None,
        nonightly_oss = None,
        oss_presubmit_tpu_generation = None,
        run_on_accelerators = None,
        compatible_accelerators = None,
        run_on = None,
        tags = None,
        **kwargs):
    """Creates a py_test for torch_tpu.

    Compared to py_test, this sets default options for best practices.

    Args:
        name: The name of the test.
        srcs: The source files for the test. Must contain at most one .py file.
        deps: The dependencies to add to the test.
        args: The arguments to pass to the test.
        shuffle_tests: Whether to shuffle the test cases.
        autoload: Enable autoload during the tests.
        is_wheel_test: Whether this test tests built wheel artifacts directly.
            If True, automatically adds :torch_tpu_wheel to data.
        extra_pywrap_deps: Additional pywrap dependencies to add to the test.
        strict: Whether to use pytype.
        size: The size of the test.
        timeout: The timeout of the test.
        platform: The platform to run the test on. Useful for tests on GPU as the
            requires-gpu-* tags are deprecated. If this is set, generates a py_platform_test
            as opposed to a py_test.
        nobuild: If given as a string, will not generate a build_test for the test. This implies
            nobuild_oss.
        notap: If given as a string, the test will be excluded from TAP, the string will be used
            as the reason, and a build_test named `<name>_build_test` will be added for the test
            to ensure it is buildable. This implies notest_oss.
        nopresubmit: If given as a string, the test will be excluded from presubmit, and the
            string will be used as the reason. In internal builds, a build_test named
            `<name>_build_test` will be added for the test to ensure it is buildable in presubmit.
        nolocal: By default, we tag a test as "manual" if either notap or nopresubmit is
            set, so that it is excluded from local `blaze test //src/torch_tpu/...`
            runs. This behavior can be overridden by setting nolocal to a non-empty
            string - that will add a "manual" tag to the test regardless of notap or nopresubmit,
            and the string will be used as the reason.
        notest_oss: If True, the test will not be run in OSS,
            but it will still be built.
        nobuild_oss: If True, the test will not be built nor
            run in OSS. You should strongly prefer notest_oss to
            this!
        nopresubmit_oss: If a string is provided, the test will be built but not run in the
            non-nightly OSS, and it will be built and run in the nightly OSS.
        nonightly_oss: If a string is provided, the test will be built but not run in the nightly
            OSS.
        oss_presubmit_tpu_generation: Optional tpu_gen() naming the TPU generation to run
            this test on in OSS presubmit, overriding the default picked from
            TPU_GENERATION_PREFERENCES. Use it to place a test on a particular runner.
        run_on_accelerators: Optional list of `requires-tpu-<version>` tags to run the test on.
            If this is provided, generate a test target for each element in the list. The name of
            each target will be `<name>_<accelerator>`. For example, if this is set to
            `["requires-tpu-v5lite", "requires-tpu-v6e"]`, two targets will be created:
            `<name>_tpu-v5lite` and `<name>_tpu-v6e`. Each generated target is also tagged with
            `presubmit-v<N>` matching the specified accelerator version, and
            `fails-on-tpu-<other_gen>` tags for all other generations in TPU_GENERATION_PREFERENCES
            to prevent postsubmit runs on mismatched TPU runners. In the targets generated by
            `requires-tpu-v6e` and `requires-tpu-v7x`,
            `nopresubmit = "Avoid long Forge queue."` is automatically set (when `notap` is not
            set) so that the targets are only run in postsubmit builds. This is because:
            1. `requires-tpu-v6e` and `requires-tpu-v7x` chips have longer Forge queues in
               general.
            2. It is rare that a test fails on `requires-tpu-v6e` or `requires-tpu-v7x` but
               succeeds on `requires-tpu-v5lite` or `requires-tpu-v5p`, so it is wasteful to test
               for both in presubmit.
        compatible_accelerators: Optional struct returned by `tpus()` declaring TPU compatibility
            and minimum chip count. Mutually exclusive with TPU hardware or scheduling tags,
            `oss_presubmit_tpu_generation`, `run_on_accelerators`, and `platform`.
        run_on: Optional struct returned by `run_on_config()` configuring which compatible
            accelerators run across CI workflows. Requires `compatible_accelerators`.
        tags: The tags to add to the test.
        use_tcmalloc: Whether to preload hermetic Bazel-built libtcmalloc.so in OSS runs.
        **kwargs: Any additional arguments.
    """

    if len(srcs) > 1:
        fail("torch_tpu_py_test must contain at most one srcs file. This prevents build bloat " +
             "and circular dependencies between files.")

    args = args or []
    if shuffle_tests:
        # Shuffle test cases to avoid test ordering dependencies.
        args = args + ["--test_randomize_ordering_seed=random"]

    # See the comment about suppress_failure_output in torch_tpu_cc_test
    # for more details.
    if not is_oss():
        # Python tests in OSS don't support flags, so we only do this for the
        # internal build.
        args = ["--suppress_failure_output"] + args
    tags = list(tags) if tags else []
    _fail_on_generic_requires_tpu_tag(tags)

    # `py_platform_test` adds its own accelerator tags after the tag checks below have run.
    if platform != None and compatible_accelerators != None:
        fail("'compatible_accelerators' and 'platform' are mutually exclusive.")
    target_placements = _accelerator_target_placements(
        name = name,
        compatible_accelerators = compatible_accelerators,
        run_on = run_on,
        runs_in_ci = _runs_in_ci(
            is_oss = is_oss(),
            nobuild = nobuild,
            notap = notap,
            notest_oss = notest_oss,  # NOTEST_OSS_OK=Forwarding parameter in torch_tpu_py_test macro
            nobuild_oss = nobuild_oss,  # NOBUILD_OSS_OK=Forwarding parameter in torch_tpu_py_test macro
        ),
        oss_presubmit_tpu_generation = oss_presubmit_tpu_generation,
        run_on_accelerators = run_on_accelerators,
        tags = tags,
    )
    data = list(kwargs.pop("data", []))
    if is_wheel_test:
        if ":torch_tpu_wheel" not in data:
            data = data + [":torch_tpu_wheel"]
    if is_oss():
        data = data + ["@bazel_tools//tools/bash/runfiles"]
    kwargs["data"] = data

    # Remove internal-only attributes
    if is_oss():
        kwargs.pop("linking_mode", None)
        kwargs.pop("use_precompile", None)
    kwargs.pop("imports", None)

    existing_env = kwargs.pop("env", None)

    deps_to_add = []

    # For wheel-only tests (is_wheel_test = True), skip enforcing
    # //src/torch_tpu dependency and automatic environment setup.
    is_exclusive = "exclusive" in tags or any([
        "exclusive" in target_placement.tags
        for target_placement in target_placements or []
    ])
    if is_wheel_test:
        test_env = existing_env or {}
        if is_exclusive:
            test_env = test_env | _EXCLUSIVE_TEST_ENV
    else:
        existing_env = dict(existing_env) if existing_env else {}
        if is_exclusive:
            existing_env.update(_EXCLUSIVE_TEST_ENV)

        # Opt-in to autoloading on a per-test basis
        if autoload:
            existing_autoload = existing_env.get("TORCH_DEVICE_BACKEND_AUTOLOAD", None)
            if existing_autoload != None:
                fail("Autoload behavior is intended to be controlled by the" +
                     "autoload parameter rather than setting " +
                     "TORCH_DEVICE_BACKEND_AUTOLOAD directly")
        else:
            existing_env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"

        # Add environment variants for wheel and local-torch testing.
        # We define shared library (LD_LIBRARY_PATH) and Python paths (PYTHONPATH) here.

        # 1. Define sets of paths
        # Standard paths for stable PyPI/wheel mode
        _default_py_version_nodot = DEFAULT_PYTHON_VERSION.replace(".", "")
        std_ld = [
            "../pypi_torch/site-packages/torch/lib",
            "../rules_python++pip+torch_tpu_pypi_{}_torch/site-packages/torch/lib".format(_default_py_version_nodot),
            "../pypi_libtpu/site-packages/libtpu",
            "../rules_python++pip+torch_tpu_pypi_{}_libtpu_nightly/site-packages/libtpu".format(_default_py_version_nodot),
            "../torch_tpu_py_import_unpacked_wheel/torch_tpu/_internal",
            "../torch_tpu_py_import_unpacked_wheel/torch_tpu/csrc/common",
            "torch_tpu_py_import_unpacked_wheel/torch_tpu/csrc/common",
            "../_solib_x86_64",
        ]

        # Extra paths for local development mode
        local_ld = [
            "local_torch/site-packages/torch/lib",
            "../local_torch/site-packages/torch/lib",
            "torch_tpu_py_import_unpacked_wheel/torch/lib",
            "__main__/torch_tpu_py_import_unpacked_wheel/torch/lib",
            "../+_repo_rules+local_torch/site-packages/torch/lib",
        ]

        local_py = [
            "torch_tpu_py_import_unpacked_wheel",
            "../torch_tpu_py_import_unpacked_wheel",
            "local_torch/site-packages",
            "../local_torch/site-packages",
        ]

        # 2. Build environment variants starting from base environment
        base_env = existing_env

        # Apply LeakSanitizer suppressions (propagates to copies)
        lsan_opts = [base_env.get("LSAN_OPTIONS", "")]
        lsan_opts.append("suppressions=$(location %s)" % _LSAN_SUPPRESSIONS)
        base_env["LSAN_OPTIONS"] = " ".join([opt for opt in lsan_opts if opt])

        # Apply ThreadSanitizer suppressions (propagates to copies)
        tsan_opts = [base_env.get("TSAN_OPTIONS", "")]
        tsan_opts.append("suppressions=$(location %s)" % _TSAN_SUPPRESSIONS)
        base_env["TSAN_OPTIONS"] = " ".join([opt for opt in tsan_opts if opt])

        # Apply AddressSanitizer options.
        # Suppress new_delete_type_mismatch caused by an upstream OpenXLA/TSL
        # async_value.h deletion alignment mismatch (not caused by torch_tpu).
        asan_opts = [base_env.get("ASAN_OPTIONS", "")]
        asan_opts.append("new_delete_type_mismatch=0")
        base_env["ASAN_OPTIONS"] = ":".join([opt for opt in asan_opts if opt])

        # Preload hermetic Bazel-built tcmalloc into Python test and benchmark runs
        # when explicitly opted in via use_tcmalloc = True.
        # //:libtcmalloc.so must be in `data` so $(location //:libtcmalloc.so) resolves.
        if is_oss() and use_tcmalloc:
            if "//:libtcmalloc.so" not in data:
                data.append("//:libtcmalloc.so")
            _prepend_to_env(base_env, "LD_PRELOAD", "./$(location //:libtcmalloc.so)")

        # Prepend standard library paths to base env (required for mp.spawn support)
        _prepend_to_env(base_env, "LD_LIBRARY_PATH", ":".join(std_ld))

        env_wheel = dict(base_env)

        env_wheel_versions = {}
        for v in SUPPORTED_PYTHON_VERSIONS:
            env_v = dict(env_wheel)
            v_minor = v.removesuffix("t").replace(".", "")
            std_ld_v = [
                "../pypi_torch_{}/site-packages/torch/lib".format(v_minor),
                "../rules_python++pip+torch_tpu_pypi_{}_torch/site-packages/torch/lib".format(v_minor),
                "../pypi_libtpu_{}/site-packages/libtpu".format(v_minor),
                "../rules_python++pip+torch_tpu_pypi_{}_libtpu_nightly/site-packages/libtpu".format(v_minor),
                "../torch_tpu_py_import_unpacked_wheel/torch_tpu/_internal",
                "../torch_tpu_py_import_unpacked_wheel/torch_tpu/csrc/common",
                "torch_tpu_py_import_unpacked_wheel/torch_tpu/csrc/common",
                "../_solib_x86_64",
            ]
            _prepend_to_env(env_v, "LD_LIBRARY_PATH", ":".join(std_ld_v))
            env_wheel_versions[v.replace(".", "")] = env_v

        env_local = dict(env_wheel)  # Build on top of wheel paths
        _prepend_to_env(env_local, "LD_LIBRARY_PATH", ":".join(local_ld))
        _prepend_to_env(env_local, "PYTHONPATH", ":".join(local_py))

        # 3. Add LSan and TSan suppressions for known third-party leaks/races.
        if _LSAN_SUPPRESSIONS not in data:
            data.append(_LSAN_SUPPRESSIONS)
        if _TSAN_SUPPRESSIONS not in data:
            data.append(_TSAN_SUPPRESSIONS)

        # 4. Use select to swap between environments
        select_dict = {
            "//:wheel_test_with_local_torch": env_local,
            "//shims/torch:use_local_torch": env_local,
        }
        for v in SUPPORTED_PYTHON_VERSIONS:
            select_dict["//:wheel_test_with_local_torch_" + v.replace(".", "_")] = env_local
            select_dict["//:wheel_test_" + v.replace(".", "_")] = env_wheel_versions[v.replace(".", "")]

        # Fallback for default Python if --test_wheel=True is passed without --define PYTHON_VERSION
        select_dict["//:wheel_test_enabled"] = env_wheel_versions[_default_py_version_nodot]
        select_dict["//conditions:default"] = base_env

        test_env = if_oss(select(select_dict), base_env)

        if "//src/torch_tpu" not in deps:
            fail("torch_tpu_py_test must include \"//src/torch_tpu\" in its deps to " +
                 "ensure that torch_tpu is loaded.")

        deps_to_add = []
        if use_pywrap_rules():
            deps_to_add = extra_pywrap_deps

    if not is_oss():
        if type(deps) == "list":
            if "//src/torch_tpu/_internal:testing" not in deps:
                deps = deps + ["//src/torch_tpu/_internal:testing"]
        else:
            deps = deps + ["//src/torch_tpu/_internal:testing"]
        all_deps = deps + deps_to_add
    else:
        # In OSS, dynamically route @pypi// dependencies to @pypi_cuda// if --config=cuda is used.
        if type(deps) == "list":
            pypi_pkgs = [dep[len("@pypi//"):] for dep in deps if type(dep) == "string" and dep.startswith("@pypi//")]
            other_deps = [dep for dep in deps if not (type(dep) == "string" and dep.startswith("@pypi//"))]
            pypi_deps = ["@pypi//" + pkg for pkg in pypi_pkgs]
            pypi_cuda_deps = ["@pypi_cuda//" + pkg for pkg in pypi_pkgs]
            all_deps = select({
                "//:wheel_test_with_cuda_torch": ["//:torch_tpu_py_import"] + other_deps,
                "//:wheel_test_enabled": ["//:torch_tpu_py_import"] + other_deps,
                "//shims/torch:use_cuda_torch": other_deps + pypi_cuda_deps + deps_to_add,
                "//conditions:default": other_deps + pypi_deps + deps_to_add,
            })
        else:
            all_deps = select({
                "//:wheel_test_with_cuda_torch": ["//:torch_tpu_py_import"] + deps,
                "//:wheel_test_enabled": ["//:torch_tpu_py_import"] + deps,
                "//conditions:default": deps + deps_to_add,
            })

    if platform:
        rule = py_platform_test
        kwargs["platform"] = platform
        if not strict and not is_oss():
            kwargs.setdefault("type_checking", False)
    elif strict:
        rule = py_test
        if "pytype_srcs" in kwargs:
            kwargs["pyi_srcs"] = kwargs.pop("pytype_srcs") or []
        if "pytype_deps" in kwargs:
            kwargs["pyi_deps"] = kwargs.pop("pytype_deps") or []
        kwargs.setdefault("type_checking", True)
    else:
        rule = py_test
        if not is_oss():
            kwargs.setdefault("type_checking", False)

    # Each target spec is (name, additional tags, OSS presubmit TPU generation, nopresubmit,
    # target placement).
    run_on_accelerators = run_on_accelerators or []
    if target_placements != None:
        target_specs = [
            (
                _target_placement_name(name, target_placements, target_placement),
                [tag for tag in target_placement.tags if tag not in tags],
                None,
                nopresubmit,
                target_placement,
            )
            for target_placement in target_placements
        ]
    elif run_on_accelerators:
        if oss_presubmit_tpu_generation != None:
            fail("'run_on_accelerators' and 'oss_presubmit_tpu_generation' are mutually exclusive. " +
                 "The TPU generation is derived from each accelerator tag.")

        # Hardware is selected by the `presubmit-v<N>` tag filters in .bazelrc,
        # not by `requires-tpu-<version>`, so each accelerator's target must be
        # given the matching generation.
        target_specs = []
        for requires_acc in run_on_accelerators:
            generation = get_tpu_generation(requires_acc)
            if not generation:
                fail("Unknown accelerator '%s'. Please add it to " % requires_acc +
                     "_TPU_VERSION_TO_GENERATION in tpu_tags.bzl.")

            other_gen_tags = [
                "fails-on-tpu-" + gen
                for gen in TPU_GENERATION_PREFERENCES
                if gen != generation and ("fails-on-tpu-" + gen) not in tags
            ]
            target_nopresubmit = nopresubmit
            if (
                requires_acc.startswith("requires-tpu-v6e") or
                requires_acc.startswith("requires-tpu-v7x")
            ) and not nopresubmit and not notap:
                target_nopresubmit = "Avoid long Forge queue."
            target_specs.append((
                name + "_" + _get_tpu_version(requires_acc),
                [requires_acc] + other_gen_tags,
                tpu_gen(
                    generation,
                    "Requested via run_on_accelerators = [\"%s\"]." % requires_acc,
                ),
                target_nopresubmit,
                None,
            ))
    else:
        target_specs = [(name, [], oss_presubmit_tpu_generation, nopresubmit, None)]

    raw_shard_count = kwargs.get("shard_count", None)
    for target_name, additional_tags, target_tpu_generation, target_nopresubmit, target_placement in target_specs:
        target_tags = tags + additional_tags
        result = _check_and_adjust_test_tags(
            name = target_name,
            is_oss = is_oss(),
            size = size,
            timeout = timeout,
            nobuild = nobuild,
            notap = notap,
            nopresubmit = target_nopresubmit,
            nolocal = nolocal,
            notest_oss = notest_oss,  # NOTEST_OSS_OK=Forwarding parameter in torch_tpu_py_test macro
            nobuild_oss = nobuild_oss,  # NOBUILD_OSS_OK=Forwarding parameter in torch_tpu_py_test macro
            nopresubmit_oss = nopresubmit_oss,
            nonightly_oss = nonightly_oss,
            oss_presubmit_tpu_generation = target_tpu_generation,
            tags = target_tags,
            shard_count = raw_shard_count,
            target_placement = target_placement,
        )
        if result.create_build_test:
            build_test(
                name = target_name + "_build_test",
                targets = [":" + target_name],
                tags = result.build_test_tags,
            )

        target_kwargs = dict(kwargs)

        # A rule infers `main` from the target name, which no longer matches the source file once
        # the name has a TPU suffix.
        if target_name != name and "main" not in target_kwargs:
            if len(srcs) == 1 and type(srcs[0]) == "string" and srcs[0].endswith(".py"):
                target_kwargs["main"] = srcs[0]
            else:
                target_kwargs["main"] = name + ".py"
        if result.shard_count != None:
            target_kwargs["shard_count"] = select_rbe_shard_count(
                raw_shard_count,
                result.shard_count,
                target_tags,
                result.tpu_generation,
            )
        target_kwargs["env"] = test_env
        add_rbe_exec_properties(target_kwargs, target_tags, result.tpu_generation)

        rule(
            name = target_name,
            srcs = srcs,
            args = args,
            size = size,
            timeout = timeout,
            deps = all_deps,
            tags = target_tags,
            **target_kwargs
        )

# Enable build_cleaner to clean up deps for torch_tpu_py_test.
register_extension_info(
    extension = torch_tpu_py_test,
    label_regex_for_dep = "{extension_name}",
)

DEFAULT_TORCH_EXAMPLE_DEPS = [
    "//shims/absl_py:app",
    "//shims/torch:pytorch",
    "//src/torch_tpu",
    "@pypi//torchvision",
]

def torch_tpu_oss_torch_example(
        name,
        torch_example_main,
        srcs = ["//tests:run_upstream_example.py"],
        main = "//tests:run_upstream_example.py",
        torch_example_args = None,
        deps = DEFAULT_TORCH_EXAMPLE_DEPS,
        tags = None,
        **kwargs):
    """Creates an OSS-only PyTorch upstream example integration test target.

    Args:
        name: The name of the test.
        torch_example_main: The path to the example script relative to
            https://github.com/pytorch/examples repo root.
        srcs: List of runner source files (defaults to
            ["//tests:run_upstream_example.py"]).
        main: Main entrypoint script (defaults to
            "//tests:run_upstream_example.py").
        torch_example_args: Optional command line arguments string for the example script.
        deps: Dependencies for the test (defaults to `DEFAULT_TORCH_EXAMPLE_DEPS`).
        tags: Optional additional tags.
        **kwargs: Additional arguments passed to torch_tpu_py_test.

    Returns:
        The instantiated target returned by `oss_target(torch_tpu_py_test, ...)`,
        which creates a `torch_tpu_py_test` target when building in OSS.
    """
    env = {
        "TORCH_TPU_INTERNAL_TORCH_EXAMPLE_PATH": torch_example_main,
    }
    if torch_example_args:
        env["TORCH_TPU_INTERNAL_TORCH_EXAMPLE_ARGS"] = torch_example_args
    env.update(kwargs.pop("env", {}))

    all_tags = [
        "requires-tpu-v5lite",
        "wheel_test_excluded",
    ] + (tags or [])

    return oss_target(
        torch_tpu_py_test,
        name = name,
        srcs = srcs,
        main = main,
        env = env,
        nolocal = "This test requires downloading the raw PyTorch examples tree.",
        nonightly_oss = "Test in development. To be added to nightly once stable.",
        nopresubmit_oss = "This test requires downloading the raw PyTorch examples tree.",
        tags = all_tags,
        deps = deps,
        **kwargs
    )

register_extension_info(
    extension = torch_tpu_oss_torch_example,
    label_regex_for_dep = "{extension_name}",
)

_RUN_DOC_COMMANDS = "//ci/tools:run_doc_commands.py"

def torch_tpu_oss_doc_test(name, doc, deps, data = None, size = "medium", **kwargs):
    """Creates an OSS-only test that a documented direct run of an example works.

    Runs the command block marked with `<!-- doc-test: <name> -->` in `doc`
    from the example's directory, outside of Bazel's import path for
    examples/; see oss/ci/tools/run_doc_commands.py. Only meaningful in OSS,
    where the examples aren't part of the torch_tpu package.

    Args:
        name: The name of the test, which is also the ID of the command block
            in `doc`.
        doc: The markdown file with the marked command block.
        deps: The Python dependencies of the scripts that the commands run,
            including //src/torch_tpu.
        data: Additional data files. All .py files in the package are included.
        size: The size of the test.
        **kwargs: Additional arguments passed to torch_tpu_py_test.

    Returns:
        The test target in OSS, None internally.
    """
    return oss_target(
        torch_tpu_py_test,
        name = name,
        srcs = [_RUN_DOC_COMMANDS],
        main = _RUN_DOC_COMMANDS,
        args = ["$(rootpath %s)" % doc, name],
        data = [doc] + native.glob(["**/*.py"]) + (data or []),
        shuffle_tests = False,
        size = size,
        deps = deps,
        **kwargs
    )

register_extension_info(
    extension = torch_tpu_oss_doc_test,
    label_regex_for_dep = "{extension_name}",
)

def _get_subpackage_targets_named(name):
    """Gets targets with the given name from all direct subpackages.

    Example:
        If the current package is `foo` and it has subpackages `foo/bar`,
        `foo/baz`, and `foo/bar/qux`, calling
        `_get_subpackage_targets_named("my_target")` from the BUILD file in `foo`
        will return:
        `["//foo/bar:my_target", "//foo/baz:my_target"]`, but not
        `//foo/bar/qux:my_target` since it is not a direct subpackage.

    Args:
        name: The name of the target to collect from each subpackage.

    Returns:
        A list of full target labels.
    """
    current_package = native.package_name()
    targets = []
    for subpackage in native.subpackages(
        # Include all direct subpackages.
        include = ["**"],
        # Allow the include matching results to be empty.
        allow_empty = True,
    ):
        target_path = "//{}/{}:{}".format(current_package, subpackage, name)
        targets.append(target_path)
    return targets

def _define_test_suite(name):
    """Collectors all tests in the current package and subpackages recursively.

    Args:
        name: The name of the test suite.
    """

    test_targets = []

    # IMPORTANT: existing_rules() only returns rules in the current package
    # that have been seen SO FAR. Therefore, to collect all existing tests,
    # torch_tpu_package_end() must be called at the END of the BUILD file.
    for rule_name, info in native.existing_rules().items():
        if info["kind"].endswith("_test"):
            test_targets.append(":" + rule_name)

    native.test_suite(
        name = name + "_in_this_lib_",
        tests = test_targets,
        tags = [
            # Exclude the test suite from both local and TAP runs, as it's
            # only meant for collecting test targets for the notap coverage
            # test.
            "manual",
            "notap",  # NOTAP_OK=for collecting test targets only
        ],
    )

    native.test_suite(
        name = name,
        tests = ([":" + name + "_in_this_lib_"] +
                 _get_subpackage_targets_named(name = name)),
        tags = [
            # Exclude the test suite from both local and TAP runs, as it's
            # only meant for collecting test targets for the notap coverage
            # test.
            "manual",
            "notap",  # NOTAP_OK=for collecting test targets only
        ],
        visibility = ["//:__subpackages__"],
    )

def _define_cpp_filegroup_impl(filegroup_name, recursive_name, exclude = []):
    """Defines flat and recursive C++ filegroups with optional exclusions."""
    native.filegroup(
        name = filegroup_name,
        srcs = native.glob(
            [
                "**/*.cc",
                "**/*.h",
            ],
            exclude = exclude,
        ),
        visibility = ["//:__subpackages__"],
        # The no-ide tag prevents IDEs from associating source files with this
        # helper filegroup instead of their actual test/library targets.
        tags = ["no-ide"],
    )
    native.filegroup(
        name = recursive_name,
        srcs = [":" + filegroup_name] + _get_subpackage_targets_named(
            name = recursive_name,
        ),
        visibility = ["//:__subpackages__"],
        # See the comment on no-ide above.
        tags = ["no-ide"],
    )

def _define_cpp_filegroup(name):
    """Defines filegroups for all C++ files in the current package and subpackages.

    The filegroups created are:
    - "all_cpp_files": All C++ files in the current package.
    - "all_cpp_files_recursive": All C++ files in the current package and
    subpackages recursively.

    Args:
        name: The name of the filegroup. It has to be "all_cpp_files_recursive"
            to collect files from subpackages recursively.
    """
    if name != "all_cpp_files_recursive":
        fail("The name must be 'all_cpp_files_recursive' to collect files recursively.")
    _define_cpp_filegroup_impl("all_cpp_files", name)

def _define_non_test_cpp_filegroup(name):
    """Defines filegroups for non-test C++ files in the current package and subpackages.

    The filegroups created are:
    - "non_test_cpp_files": Non-test C++ files in the current package.
    - "non_test_cpp_files_recursive": Non-test C++ files in the current package
      and subpackages recursively.

    Args:
        name: The name of the filegroup. It has to be
            "non_test_cpp_files_recursive" to collect files recursively.
    """
    if name != "non_test_cpp_files_recursive":
        fail("The name must be 'non_test_cpp_files_recursive' to collect files recursively.")
    _define_cpp_filegroup_impl(
        "non_test_cpp_files",
        name,
        exclude = [
            # LINT.IfChange(non_test_cpp_excludes)
            "**/*_test.cc",
            "**/*_test_helper.h",
            # LINT.ThenChange(../tests/error_coverage_lib.py:non_test_cpp_excludes)
        ],
    )

def _define_py_filegroup(name):
    """Defines filegroups for all Python files in the current package and subpackages.

    The filegroups created are:
    - "all_py_files": All Python files in the current package.
    - "all_py_files_recursive": All Python files in the current package and subpackages recursively.

    Args:
        name: The name of the filegroup. It has to be "all_py_files_recursive"
            to collect files from subpackages recursively.
    """
    if name != "all_py_files_recursive":
        fail("The name must be 'all_py_files_recursive' to collect files recursively.")
    native.filegroup(
        name = "all_py_files",
        srcs = native.glob(["**/*.py"]),
        visibility = ["//visibility:public"],
        # See the comment on no-ide above.
        tags = ["no-ide"],
    )
    native.filegroup(
        name = name,
        srcs = [":all_py_files"] + _get_subpackage_targets_named(
            name = name,
        ),
        visibility = ["//visibility:public"],
        # See the comment on no-ide above.
        tags = ["no-ide"],
    )

def _define_py_wheel_test_site_packages(name):
    """Defines filegroups for Python files excluding tests, for wheel tests.

    The filegroups created are:
    - "wheel_test_site_packages": Python files in the current package,
      excluding tests.
    - "wheel_test_site_packages_recursive": Python files in the current
      package and subpackages recursively, excluding tests.

    Args:
        name: The name of the filegroup. It has to be
            "wheel_test_site_packages_recursive" to collect files from
            subpackages recursively.
    """
    if name != "wheel_test_site_packages_recursive":
        fail(
            "The name must be 'wheel_test_site_packages_recursive' to collect " +
            "files recursively.",
        )
    native.filegroup(
        name = "wheel_test_site_packages",
        srcs = native.glob(
            [
                "**/*.py",
                "**/*.pin",
            ],
            exclude = [
                "**/*_test.py",
                "**/*_tests.py",
            ],
        ),
        visibility = ["//visibility:public"],
        # See the comment on no-ide above.
        tags = ["no-ide"],
    )
    native.filegroup(
        name = name,
        srcs = [
            ":wheel_test_site_packages",
        ] + _get_subpackage_targets_named(
            name = name,
        ),
        visibility = ["//visibility:public"],
        # See the comment on no-ide above.
        tags = ["no-ide"],
    )

def _define_ipynb_filegroup(name):
    """Defines filegroups for all Jupyter notebooks in the current package and subpackages.

    The filegroups created are:
    - "all_ipynb_files": All Jupyter notebook files in the current package.
    - "all_ipynb_files_recursive": All Jupyter notebook files in the current package and
      subpackages recursively.

    Args:
        name: The name of the filegroup. It has to be "all_ipynb_files_recursive"
            to collect files from subpackages recursively.
    """
    if name != "all_ipynb_files_recursive":
        fail("The name must be 'all_ipynb_files_recursive' to collect files recursively.")
    native.filegroup(
        name = "all_ipynb_files",
        srcs = native.glob(["**/*.ipynb"]),
        visibility = ["//:__subpackages__"],
        # See the comment on no-ide above.
        tags = ["no-ide"],
    )
    native.filegroup(
        name = name,
        srcs = [":all_ipynb_files"] + _get_subpackage_targets_named(
            name = name,
        ),
        visibility = ["//:__subpackages__"],
        # See the comment on no-ide above.
        tags = ["no-ide"],
    )

def _define_doc_filegroup(name):
    """Defines filegroups for all Markdown and Shell files in the current package and subpackages."""
    if name != "all_doc_files_recursive":
        fail("The name must be 'all_doc_files_recursive' to collect files recursively.")
    native.filegroup(
        name = "all_doc_files",
        srcs = native.glob(["**/*.md", "**/*.sh"]),
        visibility = ["//:__subpackages__"],
        # See the comment on no-ide above.
        tags = ["no-ide"],
    )
    native.filegroup(
        name = name,
        srcs = [":all_doc_files"] + _get_subpackage_targets_named(
            name = name,
        ),
        visibility = ["//:__subpackages__"],
        # See the comment on no-ide above.
        tags = ["no-ide"],
    )

_SKILLS_PACKAGE_PREFIX = (
    "third_party/py/torch_tpu/google/tools/_agent/plugins/coding/skills/"
)

# buildifier: disable=unnamed-macro
def _check_skill_has_eval_suite():
    """Fails if a google3 skill package has no `eval_suite` target."""
    if not native.package_name().startswith(_SKILLS_PACKAGE_PREFIX):
        return
    rules = native.existing_rules().values()
    if not [r for r in rules if r["kind"] == "_agent_skill"]:
        return

    # `eval_suite` generates a py_test whose main is the suite validator.
    for r in rules:
        if r["kind"] == "py_test" and str(r.get("main", "")).endswith(
            "evalin/build_defs:suite_validator.py",
        ):
            return
    fail("""\
TorchTPU skill package //{} has an agent_skill but no eval_suite target.
Add an EVAL.txtpb and an eval_suite target (see
skills/tt_review_ops/BUILD), following
//learning/gemini/agents/skills/eval_creator/SKILL.md.""".format(
        native.package_name(),
    ))

# buildifier: disable=unnamed-macro
def torch_tpu_package_end():
    """Marks the end of a standard package for torch_tpu.

    This macro defines a recursive test suite named "all_tests",
    a recursive Python filegroup named "all_py_files_recursive",
    a recursive Python filegroup of non-test files named
    "wheel_test_site_packages_recursive", a recursive C++ filegroup
    named "all_cpp_files_recursive", and a recursive non-test C++ filegroup
    named "non_test_cpp_files_recursive" for the current package and all
    subpackages. It MUST be used at the END of every BUILD file in
    torch_tpu (or the "all_tests" group may not collect all tests in the
    package).
    """

    _define_cpp_filegroup(name = "all_cpp_files_recursive")
    _define_non_test_cpp_filegroup(name = "non_test_cpp_files_recursive")
    _define_py_filegroup(name = "all_py_files_recursive")
    _define_ipynb_filegroup(name = "all_ipynb_files_recursive")
    _define_doc_filegroup(name = "all_doc_files_recursive")
    _define_py_wheel_test_site_packages(
        name = "wheel_test_site_packages_recursive",
    )
    _define_test_suite(name = "all_tests")
    _check_skill_has_eval_suite()

def if_cuda_dep(dep):
    """Returns the dependency list if building with CUDA, else empty."""
    if is_oss():
        return []
    return select({
        "//shims/gpu_cuda:using_config_cuda": [dep],
        "//conditions:default": [],
    })
