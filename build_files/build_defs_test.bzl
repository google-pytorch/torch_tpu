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

"""Unit tests for build_defs.bzl."""

load("@rules_testing//lib:analysis_test.bzl", "analysis_test")
load("@rules_testing//lib:test_suite.bzl", "test_suite")
load(
    "//build_files:accelerator_specification.bzl",
    # go/keep-sorted start
    "ANY_TPU",
    "SPARSECORE_TPUS",
    "run_on_config",
    "tpu_config",
    "tpus",
    # go/keep-sorted end
)
load(
    "//build_files:build_defs.bzl",
    # go/keep-sorted start
    "check_and_adjust_test_tags_for_testing",
    "check_compatible_accelerators_tags_for_testing",
    "clamp_shard_count_for_testing",
    "get_tpu_version_for_testing",
    "is_backend_dep_for_testing",
    "is_oss",
    "runs_in_ci_for_testing",
    "torch_tpu_cc_test",
    "torch_tpu_py_test",
    "tpu_gen",
    # go/keep-sorted end
)
load(
    "//build_files:rbe.bzl",
    "DEFAULT_RBE_REGION",
    "has_rbe_pool",
    "pool_table_errors_for_testing",
    "rbe_shard_count_for_testing",
    "rbe_tpu_exec_properties_for_testing",
)
load(
    "//build_files:tpu_tags.bzl",
    "get_tpu_chip_count",
    "get_tpu_generation",
    "required_tpu_chip_count",
)

_TagsInfo = provider(
    "Provider for extracting rule attributes during analysis tests.",
    fields = ["tags", "rule_kind", "env", "exec_properties", "shard_count"],
)

def _tags_aspect_impl(_target, ctx):
    return [_TagsInfo(
        tags = ctx.rule.attr.tags,
        rule_kind = ctx.rule.kind,
        env = getattr(ctx.rule.attr, "env", {}),
        exec_properties = getattr(ctx.rule.attr, "exec_properties", {}),
        shard_count = getattr(ctx.rule.attr, "shard_count", -1),
    )]

tags_aspect = aspect(
    implementation = _tags_aspect_impl,
)

def _test_macro_tags_impl(env, targets):
    tags = targets.subject[_TagsInfo].tags
    env.expect.that_collection(tags).contains("nobuild")

def _test_macro_tags(name):
    torch_tpu_cc_test(
        name = name + "_subject",
        srcs = [],
        nobuild = "Analysis test subject",
        nolocal = "Analysis test subject",
        notap = "Analysis test subject",
    )
    analysis_test(
        name = name,
        impl = _test_macro_tags_impl,
        targets = {"subject": name + "_subject"},
        attrs = {"subject": {"aspects": [tags_aspect]}},
    )

def _test_py_test_select_env_impl(env, targets):
    """Verifies that torch_tpu_py_test produces a py_test rule when env uses select()."""
    info = targets.subject[_TagsInfo]
    env.expect.that_str(info.rule_kind).equals("py_test")

def _test_py_test_select_env(name):
    torch_tpu_py_test(
        name = name + "_subject",
        srcs = ["build_defs_test.py"],
        main = "build_defs_test.py",
        is_wheel_test = True,
        env = select({
            "//conditions:default": {"TEST_VAR": "value"},
        }),
        nobuild = "Analysis test subject",
        nolocal = "Analysis test subject",
        notap = "Analysis test subject",
    )
    analysis_test(
        name = name,
        impl = _test_py_test_select_env_impl,
        targets = {"subject": name + "_subject"},
        attrs = {"subject": {"aspects": [tags_aspect]}},
    )

def _test_py_test_exclusive_env_impl(env, targets):
    """Verifies that an exclusive pooled TPU py test keeps TORCH_TPU_EXCLUSIVE_TEST after OSS drops its exclusive tags."""
    info = targets.subject[_TagsInfo]
    env.expect.that_str(info.env.get("TORCH_TPU_EXCLUSIVE_TEST")).equals("1")
    if is_oss():
        env.expect.that_collection(info.tags).contains("resources:tpu:8")
        env.expect.that_collection(info.tags).contains_none_of(["exclusive", "exclusive-if-local"])
    else:
        env.expect.that_collection(info.tags).contains("exclusive")

def _test_py_test_exclusive_env(name):
    # Not a wheel test: wheel tests skip the env setup this checks.
    torch_tpu_py_test(
        name = name + "_subject",
        srcs = ["build_defs_test.py"],
        main = "build_defs_test.py",
        tags = ["exclusive", "requires-tpu-v5lite:4"],
        deps = ["//src/torch_tpu"],
        nobuild = "Analysis test subject",
        nolocal = "Analysis test subject",
        notap = "Analysis test subject",  # NOTAP_OK=Analysis test subject
    )
    analysis_test(
        name = name,
        impl = _test_py_test_exclusive_env_impl,
        targets = {"subject": name + "_subject"},
        attrs = {"subject": {"aspects": [tags_aspect]}},
    )

def _test_py_test_multi_tpu_targets_impl(env, targets):
    """Verifies that torch_tpu_py_test expands multiple requires-TPU tags into per-TPU targets with tag isolation."""
    target_v5_tags = targets.target_v5[_TagsInfo].tags
    target_v6_tags = targets.target_v6[_TagsInfo].tags
    target_v7_tags = targets.target_v7[_TagsInfo].tags

    # Target 1 (v5)
    env.expect.that_collection(target_v5_tags).contains("requires-tpu-v5lite")
    env.expect.that_collection(target_v5_tags).contains("custom_tag")
    env.expect.that_collection(target_v5_tags).not_contains("requires-tpu-v6e")
    env.expect.that_collection(target_v5_tags).not_contains("requires-tpu-v7x")
    env.expect.that_collection(target_v5_tags).not_contains("nopresubmit")

    # Checking fails-on-tpu tags tests an implementation detail rather than the
    # behavior we care about (a blaze query skipping mismatched TPU runners).
    # Update or replace this check if the exclusion mechanism changes.
    env.expect.that_collection(target_v5_tags).contains("fails-on-tpu-v6")
    env.expect.that_collection(target_v5_tags).contains("fails-on-tpu-v7")
    env.expect.that_collection(target_v5_tags).not_contains("fails-on-tpu-v5")

    # Target 2 (v6)
    env.expect.that_collection(target_v6_tags).contains("requires-tpu-v6e")
    env.expect.that_collection(target_v6_tags).contains("custom_tag")
    env.expect.that_collection(target_v6_tags).not_contains("requires-tpu-v5lite")
    env.expect.that_collection(target_v6_tags).not_contains("requires-tpu-v7x")
    env.expect.that_collection(target_v6_tags).contains("nopresubmit")
    env.expect.that_collection(target_v6_tags).contains("fails-on-tpu-v5")
    env.expect.that_collection(target_v6_tags).contains("fails-on-tpu-v7")
    env.expect.that_collection(target_v6_tags).not_contains("fails-on-tpu-v6")

    # Target 3 (v7)
    env.expect.that_collection(target_v7_tags).contains("requires-tpu-v7x")
    env.expect.that_collection(target_v7_tags).contains("custom_tag")
    env.expect.that_collection(target_v7_tags).not_contains("requires-tpu-v5lite")
    env.expect.that_collection(target_v7_tags).not_contains("requires-tpu-v6e")
    env.expect.that_collection(target_v7_tags).contains("nopresubmit")
    env.expect.that_collection(target_v7_tags).contains("fails-on-tpu-v5")
    env.expect.that_collection(target_v7_tags).contains("fails-on-tpu-v6")
    env.expect.that_collection(target_v7_tags).not_contains("fails-on-tpu-v7")

    # In OSS, the presubmit-v<N> tag picks the runner, so each target must have
    # the one matching its accelerator.
    if is_oss():
        env.expect.that_collection(target_v5_tags).contains("presubmit-v5")
        env.expect.that_collection(target_v5_tags).not_contains("presubmit-v6")
        env.expect.that_collection(target_v5_tags).not_contains("presubmit-v7")

        env.expect.that_collection(target_v6_tags).contains("presubmit-v6")
        env.expect.that_collection(target_v6_tags).not_contains("presubmit-v5")
        env.expect.that_collection(target_v6_tags).not_contains("presubmit-v7")

        env.expect.that_collection(target_v7_tags).contains("presubmit-v7")
        env.expect.that_collection(target_v7_tags).not_contains("presubmit-v5")
        env.expect.that_collection(target_v7_tags).not_contains("presubmit-v6")

        env.expect.that_dict(targets.target_v5[_TagsInfo].exec_properties).contains_exactly(
            _V5_RBE_EXEC_PROPERTIES,
        )

        # TODO: b/567928058 - Expect `ci_tpu_v6_full_rbe` and `ci_tpu_v7_full_rbe`
        # once those RBE pools are added to _RBE_TPU_POOLS.
        env.expect.that_dict(targets.target_v6[_TagsInfo].exec_properties).contains_exactly({})
        env.expect.that_dict(targets.target_v7[_TagsInfo].exec_properties).contains_exactly({})

def _test_py_test_multi_tpu_targets(name):
    torch_tpu_py_test(
        name = name + "_subject",
        srcs = ["build_defs_test.py"],
        main = "build_defs_test.py",
        is_wheel_test = True,
        tags = [
            "custom_tag",
            "nofastbuild",
            "noopt",
            "notest",
        ],
        run_on_accelerators = [
            "requires-tpu-v5lite",
            "requires-tpu-v6e",
            "requires-tpu-v7x",
        ],
        nobuild = "Analysis test subject",
        nolocal = "Analysis test subject",
    )
    attr = {"aspects": [tags_aspect]}
    if is_oss():
        # Pin `//:_rbe_region` to its default, which _V5_RBE_EXEC_PROPERTIES
        # assumes, so the expectations hold whatever region CI passes.
        attr["@config_settings"] = {_rbe_region_flag(): DEFAULT_RBE_REGION}
    analysis_test(
        name = name,
        impl = _test_py_test_multi_tpu_targets_impl,
        targets = {
            "target_v5": name + "_subject_" + get_tpu_version_for_testing("requires-tpu-v5lite"),
            "target_v6": name + "_subject_" + get_tpu_version_for_testing("requires-tpu-v6e"),
            "target_v7": name + "_subject_" + get_tpu_version_for_testing("requires-tpu-v7x"),
        },
        attrs = {
            "target_v5": dict(attr),
            "target_v6": dict(attr),
            "target_v7": dict(attr),
        },
    )

def _test_py_test_multi_tpu_targets_existing_fails_on_impl(env, targets):
    """Verifies that pre-existing fails-on-tpu tags are not duplicated when run_on_accelerators expands."""
    target_v5_tags = targets.target_v5[_TagsInfo].tags
    target_v6_tags = targets.target_v6[_TagsInfo].tags

    v7_count_v5 = [t for t in target_v5_tags if t == "fails-on-tpu-v7"]
    env.expect.that_int(len(v7_count_v5)).equals(1)

    v7_count_v6 = [t for t in target_v6_tags if t == "fails-on-tpu-v7"]
    env.expect.that_int(len(v7_count_v6)).equals(1)
    env.expect.that_collection(target_v6_tags).not_contains("nopresubmit")

def _test_py_test_multi_tpu_targets_existing_fails_on(name):
    torch_tpu_py_test(
        name = name + "_subject",
        srcs = ["build_defs_test.py"],
        main = "build_defs_test.py",
        is_wheel_test = True,
        tags = [
            "custom_tag",
            "fails-on-tpu-v7",
        ],
        run_on_accelerators = [
            "requires-tpu-v5lite",
            "requires-tpu-v6e",
        ],
        nobuild = "Analysis test subject",
        nolocal = "Analysis test subject",
        notap = "Analysis test subject",
    )
    analysis_test(
        name = name,
        impl = _test_py_test_multi_tpu_targets_existing_fails_on_impl,
        targets = {
            "target_v5": name + "_subject_" + get_tpu_version_for_testing("requires-tpu-v5lite"),
            "target_v6": name + "_subject_" + get_tpu_version_for_testing("requires-tpu-v6e"),
        },
        attrs = {
            "target_v5": {"aspects": [tags_aspect]},
            "target_v6": {"aspects": [tags_aspect]},
        },
    )

def _test_py_test_single_tpu_target_impl(env, targets):
    """Verifies that torch_tpu_py_test with a single TPU tag creates target with original name."""
    tags = targets.subject[_TagsInfo].tags
    env.expect.that_collection(tags).contains("requires-tpu-v5lite")
    env.expect.that_collection(tags).contains("custom_tag")

def _test_py_test_single_tpu_target(name):
    torch_tpu_py_test(
        name = name + "_subject",
        srcs = ["build_defs_test.py"],
        main = "build_defs_test.py",
        is_wheel_test = True,
        tags = [
            "custom_tag",
            "requires-tpu-v5lite",
        ],
        nobuild = "Analysis test subject",
        nolocal = "Analysis test subject",
        notap = "Analysis test subject",
    )
    analysis_test(
        name = name,
        impl = _test_py_test_single_tpu_target_impl,
        targets = {
            "subject": name + "_subject",
        },
        attrs = {
            "subject": {"aspects": [tags_aspect]},
        },
    )

def _test_py_test_non_tpu_requires_tags_impl(env, targets):
    """Verifies that non-TPU requires-* tags do not trigger multi-target splitting."""
    tags = targets.subject[_TagsInfo].tags
    env.expect.that_collection(tags).contains("requires-net:external")
    env.expect.that_collection(tags).contains("requires-mem:16g")

def _test_py_test_non_tpu_requires_tags(name):
    torch_tpu_py_test(
        name = name + "_subject",
        srcs = ["build_defs_test.py"],
        main = "build_defs_test.py",
        is_wheel_test = True,
        tags = [
            "requires-net:external",
            "requires-mem:16g",
        ],
        nobuild = "Analysis test subject",
        nolocal = "Analysis test subject",
        notap = "Analysis test subject",
    )
    analysis_test(
        name = name,
        impl = _test_py_test_non_tpu_requires_tags_impl,
        targets = {
            "subject": name + "_subject",
        },
        attrs = {
            "subject": {"aspects": [tags_aspect]},
        },
    )

# --- requires_libtpu macro tests ---
#
# When torch_tpu_cc_test is invoked with requires_libtpu = True (or when requires_libtpu is
# omitted and automatically inferred from a "requires-tpu" tag in OSS), the macro wraps the C++
# binary inside an sh_test rule (run_cc_tpu_test.sh) to configure TPU_LIBRARY_PATH in OSS.
# In internal Google3 builds, or when requires_libtpu is explicitly set to False, no sh_test
# wrapper is created, and the top-level rule emitted is directly a cc_test.
#
# We verify this behavior using analysis tests that inspect the target's rule_kind via tags_aspect.

def _test_requires_libtpu_inferred_impl(env, targets):
    """Verifies that requires_libtpu defaults to True in OSS when a TPU tag is present."""

    # In OSS, because the target has 'requires-tpu-*', requires_libtpu is inferred as True,
    # emitting an sh_test top-level rule. In internal builds, it emits a cc_test.
    rule_kind = targets.subject[_TagsInfo].rule_kind
    env.expect.that_str(rule_kind).equals("sh_test" if is_oss() else "cc_test")

def _test_requires_libtpu_inferred(name):
    torch_tpu_cc_test(
        name = name + "_subject",
        srcs = [],
        tags = ["requires-tpu-v5lite"],
        nobuild = "Analysis test subject",
        nolocal = "Analysis test subject",
        notap = "Analysis test subject",
    )
    analysis_test(
        name = name,
        impl = _test_requires_libtpu_inferred_impl,
        targets = {"subject": name + "_subject"},
        attrs = {"subject": {"aspects": [tags_aspect]}},
    )

def _test_requires_libtpu_explicit_true_impl(env, targets):
    """Verifies that explicitly passing requires_libtpu = True wraps the test in OSS and forwards env/exec_properties."""

    # When requires_libtpu = True is explicitly provided, an sh_test wrapper is emitted in OSS
    # even when no 'requires-tpu' hardware tags are present on the target.
    info = targets.subject[_TagsInfo]
    env.expect.that_str(info.rule_kind).equals("sh_test" if is_oss() else "cc_test")
    env.expect.that_dict(info.env).contains_exactly({"TEST_ENV": "1"})

    # In OSS (when rule_kind is sh_test), cpp_link.mem is filtered out from exec_properties
    # so that sh_test does not crash with non-existent exec group errors.
    expected_exec_properties = (
        {"test.pool": "tpu-pool"} if is_oss() else {"cpp_link.mem": "20g", "test.pool": "tpu-pool"}
    )
    env.expect.that_dict(info.exec_properties).contains_exactly(expected_exec_properties)

def _test_requires_libtpu_explicit_true(name):
    torch_tpu_cc_test(
        name = name + "_subject",
        srcs = [],
        requires_libtpu = True,
        env = {"TEST_ENV": "1"},
        exec_properties = {"cpp_link.mem": "20g", "test.pool": "tpu-pool"},
        nobuild = "Analysis test subject",
        nolocal = "Analysis test subject",
        notap = "Analysis test subject",
    )
    analysis_test(
        name = name,
        impl = _test_requires_libtpu_explicit_true_impl,
        targets = {"subject": name + "_subject"},
        attrs = {"subject": {"aspects": [tags_aspect]}},
    )

def _test_requires_libtpu_explicit_false_impl(env, targets):
    """Verifies that explicitly passing requires_libtpu = False disables wrapping even when a TPU tag is present."""

    # When requires_libtpu = False is explicitly passed, it overrides any 'requires-tpu' tag inference,
    # ensuring the top-level rule remains a cc_test across both OSS and internal builds.
    rule_kind = targets.subject[_TagsInfo].rule_kind
    env.expect.that_str(rule_kind).equals("cc_test")

def _test_requires_libtpu_explicit_false(name):
    torch_tpu_cc_test(
        name = name + "_subject",
        srcs = [],
        requires_libtpu = False,
        tags = ["requires-tpu-v5lite"],
        nobuild = "Analysis test subject",
        nolocal = "Analysis test subject",
        notap = "Analysis test subject",
    )
    analysis_test(
        name = name,
        impl = _test_requires_libtpu_explicit_false_impl,
        targets = {"subject": name + "_subject"},
        attrs = {"subject": {"aspects": [tags_aspect]}},
    )

def _test_is_backend_dep(env):
    """Tests classification of version-independent backend deps vs PyTorch/internal deps."""
    if not is_oss():
        return

    # External, non-PyTorch backend deps are pinned to a single config.
    for dep in [
        "@xla//xla:shape_util",
        "@llvm-project//mlir:IR",
        "@stablehlo//:stablehlo_ops",
        "@com_google_absl//absl/status",
        "@eigen_archive//:eigen3",
        "@com_googlesource_code_re2//:re2",
        # Non-torch package in the shared @pypi hub -> still backend, even when
        # its package name starts with "torch".
        "@pypi//numpy:numpy_headers",
        "@pypi//torchax",
        # Classification keys on the known torch sources, not on the substring
        # "torch": a backend repo whose label happens to contain it is not torch.
        "@backend_with_torch_in_name//:lib",
    ]:
        env.expect.where(dep = dep).that_bool(is_backend_dep_for_testing(dep)).equals(True)

    # Our PyTorch sources (which must vary per version) and torch_tpu's own code
    # are not; keep in step with _TORCH_DEP_PREFIXES in build_defs.bzl.
    for dep in [
        "//shims/torch:torch_headers",
        "@local_torch//:libc10",
        "@pypi_torch_2_12_1//torch:libc10",
        "@pypi_cuda//torch:libc10",
        # Split "@" + "pypi//" so Copybara's reversible @pypi// label
        # rewrite does not fail on a raw @pypi// literal in internal sources.
        "@" + "pypi//torch:libtorch_cpu",
        "@" + "pypi//torch",
        "//csrc/common:dtype",
        ":a_local_target",
    ]:
        env.expect.where(dep = dep).that_bool(is_backend_dep_for_testing(dep)).equals(False)

def _test_nobuild(env):
    """Tests the nobuild parameter."""
    tags = []
    result = check_and_adjust_test_tags_for_testing(
        is_oss = False,
        nobuild = "reason",
        tags = tags,
    )

    env.expect.that_collection(tags).contains_exactly(["nobuild"])
    env.expect.that_bool(result.create_build_test).equals(False)

def _test_notap(env):
    """Tests the notap parameter."""
    tags = []
    result = check_and_adjust_test_tags_for_testing(
        is_oss = False,
        notap = "reason",
        tags = tags,
    )

    env.expect.that_collection(tags).contains_exactly(["manual", "notap", "notest"])  # NOTAP_OK=Testing notap tagging
    env.expect.that_bool(result.create_build_test).equals(True)
    env.expect.that_collection(result.build_test_tags).contains_exactly([])

def _test_nopresubmit(env):
    """Tests the nopresubmit parameter."""
    tags = []
    result = check_and_adjust_test_tags_for_testing(
        is_oss = False,
        nopresubmit = "reason",
        tags = tags,
    )

    env.expect.that_collection(tags).contains_exactly(["manual", "nopresubmit"])

    # The build_test must not inherit `manual` or `nopresubmit`, so that the
    # test is at least built in presubmit.
    env.expect.that_bool(result.create_build_test).equals(True)
    env.expect.that_collection(result.build_test_tags).contains_exactly([])

def _test_oss_nopresubmit(env):
    """Tests that the nopresubmit parameter does not generate a build_test in OSS."""
    tags = []
    result = check_and_adjust_test_tags_for_testing(
        is_oss = True,
        nopresubmit = "reason",
        tags = tags,
    )

    env.expect.that_collection(tags).contains_exactly(["manual", "nopresubmit"])
    env.expect.that_bool(result.create_build_test).equals(False)

def _test_nopresubmit_nolocal_build_test_tags(env):
    """Tests that a nopresubmit + nolocal build_test is not manual and keeps tags like nofastbuild."""
    tags = ["custom_tag", "cpu:8", "nofastbuild", "requires-tpu", "requires-tpu-v5lite"]
    result = check_and_adjust_test_tags_for_testing(
        is_oss = False,
        nopresubmit = "reason",
        nolocal = "reason",
        tags = tags,
    )

    env.expect.that_bool(result.create_build_test).equals(True)
    env.expect.that_collection(result.build_test_tags).contains_exactly(["custom_tag", "nofastbuild"])

def _test_internal_nopresubmit_nobuild(env):
    """Tests using both nopresubmit and nobuild in internal builds."""
    tags = []
    result = check_and_adjust_test_tags_for_testing(
        is_oss = False,
        nopresubmit = "reason",
        nobuild = "reason",
        tags = tags,
    )

    env.expect.that_collection(tags).contains_exactly(["manual", "nobuild", "nopresubmit"])
    env.expect.that_bool(result.create_build_test).equals(False)

def _test_nolocal(env):
    """Tests the nolocal parameter."""
    tags = []
    result = check_and_adjust_test_tags_for_testing(
        is_oss = False,
        nolocal = "reason",
        tags = tags,
    )

    env.expect.that_collection(tags).contains_exactly(["manual"])
    env.expect.that_bool(result.create_build_test).equals(False)

def _test_internal_nobuild_oss(env):
    """Tests the nobuild_oss parameter in internal builds."""
    tags = []
    result = check_and_adjust_test_tags_for_testing(
        is_oss = False,
        nobuild_oss = True,  # reason  # NOBUILD_OSS_OK=Testing nobuild_oss in internal builds
        tags = tags,
    )

    # In an internal build, nobuild_oss has no effect and thus does not make
    # it necessary to generate a build_test.
    env.expect.that_collection(tags).contains_exactly([])
    env.expect.that_bool(result.create_build_test).equals(False)

def _test_oss_nobuild_oss(env):
    """Tests the nobuild_oss parameter in OSS."""
    tags = []
    result = check_and_adjust_test_tags_for_testing(
        is_oss = True,
        nobuild_oss = True,  # reason  # NOBUILD_OSS_OK=Testing nobuild_oss in OSS builds
        tags = tags,
    )

    # In an OSS build, nobuild_oss should disable generating the build_test.
    env.expect.that_collection(tags).contains_exactly(["nobuild", "notest"])
    env.expect.that_bool(result.create_build_test).equals(False)

def _test_internal_notest_oss(env):
    """Tests the notest_oss parameter in internal builds."""
    tags = []
    result = check_and_adjust_test_tags_for_testing(
        is_oss = False,
        notest_oss = True,  # reason  # NOTEST_OSS_OK=Testing notest_oss in internal builds
        tags = tags,
    )

    # In an internal build, notest_oss has no effect and thus does not make
    # it necessary to generate a build_test.
    env.expect.that_collection(tags).contains_exactly([])
    env.expect.that_bool(result.create_build_test).equals(False)

def _test_oss_notest_oss(env):
    """Tests the notest_oss parameter in OSS."""
    tags = []
    result = check_and_adjust_test_tags_for_testing(
        is_oss = True,
        notest_oss = True,  # reason  # NOTEST_OSS_OK=Testing notest_oss in OSS builds
        tags = tags,
    )

    # In an OSS build, notest_oss should enable generating the build_test.
    env.expect.that_collection(tags).contains_exactly(["notest"])
    env.expect.that_bool(result.create_build_test).equals(True)
    env.expect.that_collection(result.build_test_tags).contains_exactly([])

def _test_build_test_excludes_cpu_tags(env):
    """Tests that cpu:* reservation tags are excluded from build_test_tags."""
    tags = ["custom_tag", "cpu:8", "cpu:16"]
    result = check_and_adjust_test_tags_for_testing(
        is_oss = False,
        notap = "reason",
        tags = tags,
    )

    env.expect.that_bool(result.create_build_test).equals(True)
    env.expect.that_collection(result.build_test_tags).contains_exactly(["custom_tag"])

def _test_build_test_excludes_tpu_tags(env):
    """Tests that requires-tpu* and TPU generation tags are excluded from build_test_tags."""
    tags = ["custom_tag", "requires-accel-hbm", "requires-tpu", "requires-tpu-v5p:2", "requires-tpu-v5lite"]
    result = check_and_adjust_test_tags_for_testing(
        is_oss = False,
        notap = "reason",
        tags = tags,
    )

    env.expect.that_bool(result.create_build_test).equals(True)
    env.expect.that_collection(result.build_test_tags).contains_exactly(["custom_tag"])

def _test_build_test_excludes_exclusive_tag(env):
    """Tests that build_test_tags drop the exclusive tag."""
    for is_oss_build in [False, True]:
        result = check_and_adjust_test_tags_for_testing(
            is_oss = is_oss_build,
            notap = "reason",
            tags = ["custom_tag", "exclusive"],
        )
        env.expect.where(is_oss = is_oss_build).that_bool(result.create_build_test).equals(True)
        env.expect.where(is_oss = is_oss_build).that_collection(
            result.build_test_tags,
        ).contains_exactly(["custom_tag"])

def _test_ops_test_build_test(env):
    """Tests that ops-test generates a build_test in OSS with ops-test and TPU tags excluded."""
    tags = ["custom_tag", "ops-test", "requires-tpu-v5lite"]
    result = check_and_adjust_test_tags_for_testing(
        is_oss = True,
        tags = tags,
    )

    env.expect.that_bool(result.create_build_test).equals(True)
    env.expect.that_collection(result.build_test_tags).contains_exactly(["custom_tag"])

def _test_cuda_build_test(env):
    """Tests the notap parameter for CUDA tests."""
    tags = ["requires-gpu-sm90"]
    result = check_and_adjust_test_tags_for_testing(
        is_oss = False,
        notap = "reason",
        tags = tags,
    )

    expected_tags = ["manual", "notap", "notest", "requires-gpu", "requires-gpu-sm90"] if is_oss() else ["manual", "notap", "notest", "requires-gpu-sm90"]  # NOTAP_OK=Testing notap tagging
    env.expect.that_collection(tags).contains_exactly(expected_tags)
    env.expect.that_bool(result.create_build_test).equals(True)
    env.expect.that_collection(result.build_test_tags).contains_exactly(["cuda-build-test"])

def _test_cuda_nopresubmit(env):
    """Tests the nopresubmit parameter for CUDA tests."""
    tags = ["requires-gpu-sm90"]
    result = check_and_adjust_test_tags_for_testing(
        is_oss = False,
        nopresubmit = "reason",
        tags = tags,
    )

    expected_tags = ["manual", "nopresubmit", "requires-gpu", "requires-gpu-sm90"] if is_oss() else ["manual", "nopresubmit", "requires-gpu-sm90"]
    env.expect.that_collection(tags).contains_exactly(expected_tags)
    env.expect.that_bool(result.create_build_test).equals(True)
    env.expect.that_collection(result.build_test_tags).contains_exactly(["cuda-build-test"])

def _test_internal_notap_nobuild(env):
    """Tests using both notap and nobuild in internal builds."""
    tags = []
    result = check_and_adjust_test_tags_for_testing(
        is_oss = False,
        notap = "reason",
        nobuild = "reason",
        tags = tags,
    )

    env.expect.that_collection(tags).contains_exactly(["manual", "nobuild", "notap", "notest"])  # NOTAP_OK=Testing notap tagging
    env.expect.that_bool(result.create_build_test).equals(False)

def _test_oss_notest_oss_nobuild_oss(env):
    """Tests using both notest_oss and nobuild_oss in OSS builds."""
    tags = []
    result = check_and_adjust_test_tags_for_testing(
        is_oss = True,
        notest_oss = True,  # reason1  # NOTEST_OSS_OK=Testing combined notest_oss and nobuild_oss in OSS builds
        nobuild_oss = True,  # reason2  # NOBUILD_OSS_OK=Testing combined notest_oss and nobuild_oss in OSS builds
        tags = tags,
    )

    env.expect.that_collection(tags).contains_exactly(["nobuild", "notest"])
    env.expect.that_bool(result.create_build_test).equals(False)

def _test_oss_notap_notest_oss(env):
    """Tests that notest_oss is a no-op on a target that already sets notap."""
    notap_only_tags = []
    notap_only = check_and_adjust_test_tags_for_testing(
        is_oss = True,
        notap = "reason",
        tags = notap_only_tags,
    )

    both_tags = []
    both = check_and_adjust_test_tags_for_testing(
        is_oss = True,
        notap = "reason",
        notest_oss = True,  # NOTEST_OSS_OK=for testing notest_oss
        tags = both_tags,
    )

    # notap already implies notest, so passing notest_oss as well changes
    # nothing. BUILD files should therefore not set both.
    env.expect.that_collection(notap_only_tags).contains_exactly(["manual", "notap", "notest"])  # NOTAP_OK=Testing notap tagging
    env.expect.that_collection(both_tags).contains_exactly(notap_only_tags)
    env.expect.that_bool(both.create_build_test).equals(notap_only.create_build_test)
    env.expect.that_collection(both.build_test_tags).contains_exactly(notap_only.build_test_tags)

def _test_internal_nopresubmit_oss(env):
    """Tests the nopresubmit_oss parameter in internal builds."""
    tags = []
    result = check_and_adjust_test_tags_for_testing(
        is_oss = False,
        nopresubmit_oss = "reason",
        tags = tags,
    )

    env.expect.that_collection(tags).contains_exactly([])
    env.expect.that_bool(result.create_build_test).equals(False)

def _test_oss_nopresubmit_oss(env):
    """Tests the nopresubmit_oss parameter in OSS builds."""
    tags = []
    result = check_and_adjust_test_tags_for_testing(
        is_oss = True,
        nopresubmit_oss = "reason",
        tags = tags,
    )

    env.expect.that_collection(tags).contains_exactly(["nopresubmit"])
    env.expect.that_bool(result.create_build_test).equals(True)

def _test_internal_manual_nopresubmit_oss_tag(env):
    """Tests that the nopresubmit_oss param appends correctly even if 'nopresubmit_oss' is in tags in internal builds."""
    tags = ["nopresubmit_oss"]
    result = check_and_adjust_test_tags_for_testing(
        is_oss = False,
        nopresubmit_oss = "reason",
        tags = tags,
    )

    env.expect.that_collection(tags).contains_exactly(["nopresubmit_oss"])
    env.expect.that_bool(result.create_build_test).equals(False)

def _test_oss_manual_nopresubmit_oss_tag(env):
    """Tests that the nopresubmit_oss param appends correctly even if 'nopresubmit_oss' is in tags in OSS builds."""
    tags = ["nopresubmit_oss"]
    result = check_and_adjust_test_tags_for_testing(
        is_oss = True,
        nopresubmit_oss = "reason",
        tags = tags,
    )

    env.expect.that_collection(tags).contains_exactly(["nopresubmit", "nopresubmit_oss"])
    env.expect.that_bool(result.create_build_test).equals(True)

def _test_internal_nonightly_oss(env):
    """Tests the nonightly_oss parameter in internal builds."""
    tags = []
    result = check_and_adjust_test_tags_for_testing(
        is_oss = False,
        nonightly_oss = "reason",
        tags = tags,
    )

    env.expect.that_collection(tags).contains_exactly([])
    env.expect.that_bool(result.create_build_test).equals(False)

def _test_oss_nonightly_oss(env):
    """Tests the nonightly_oss parameter in OSS builds."""
    tags = []
    result = check_and_adjust_test_tags_for_testing(
        is_oss = True,
        nonightly_oss = "reason",
        tags = tags,
    )

    env.expect.that_collection(tags).contains_exactly(["nonightly"])
    env.expect.that_bool(result.create_build_test).equals(True)

def _test_internal_manual_nonightly_oss_tag(env):
    """Tests that the nonightly_oss param appends correctly even if 'nonightly_oss' is in tags in internal builds."""
    tags = ["nonightly_oss"]
    result = check_and_adjust_test_tags_for_testing(
        is_oss = False,
        nonightly_oss = "reason",
        tags = tags,
    )

    env.expect.that_collection(tags).contains_exactly(["nonightly_oss"])
    env.expect.that_bool(result.create_build_test).equals(False)

def _test_oss_manual_nonightly_oss_tag(env):
    """Tests that the nonightly_oss param appends correctly even if 'nonightly_oss' is in tags in OSS builds."""
    tags = ["nonightly_oss"]
    result = check_and_adjust_test_tags_for_testing(
        is_oss = True,
        nonightly_oss = "reason",
        tags = tags,
    )

    env.expect.that_collection(tags).contains_exactly(["nonightly", "nonightly_oss"])
    env.expect.that_bool(result.create_build_test).equals(True)

def _test_oss_presubmit_tpu_generation_explicit(env):
    tags = []
    result = check_and_adjust_test_tags_for_testing(
        is_oss = True,
        oss_presubmit_tpu_generation = tpu_gen("v7", reason = "Requires specific hardware for feature testing"),
        tags = tags,
    )
    env.expect.that_collection(tags).contains("presubmit-v7")
    env.expect.that_str(result.tpu_generation).equals("v7")

def _test_oss_presubmit_tpu_generation_implicit(env):
    tags = ["requires-tpu", "fails-on-tpu-v5"]
    result = check_and_adjust_test_tags_for_testing(
        is_oss = True,
        tags = tags,
    )
    env.expect.that_collection(tags).contains("presubmit-v7")
    env.expect.that_str(result.tpu_generation).equals("v7")

def _test_oss_presubmit_tpu_generation_implicit_v6(env):
    tags = ["requires-tpu", "fails-on-tpu-v5", "fails-on-tpu-v7"]
    result = check_and_adjust_test_tags_for_testing(
        is_oss = True,
        tags = tags,
    )
    env.expect.that_collection(tags).contains("presubmit-v6")
    env.expect.that_str(result.tpu_generation).equals("v6")

def _test_oss_presubmit_tpu_generation_implicit_default_v5(env):
    tags = ["requires-tpu"]
    result = check_and_adjust_test_tags_for_testing(
        is_oss = True,
        tags = tags,
    )
    env.expect.that_collection(tags).contains("presubmit-v5")
    env.expect.that_str(result.tpu_generation).equals("v5")

def _test_get_tpu_version(env):
    env.expect.that_str(get_tpu_version_for_testing("requires-custom_hw")).equals("custom_hw")
    env.expect.that_str(get_tpu_version_for_testing("requires-custom_hw:8")).equals("custom_hw_8")
    env.expect.that_str(get_tpu_version_for_testing("requires-accelerator-v1:4")).equals("accelerator-v1_4")

def _test_shard_count_clamping(env):
    """Tests that shard_count is automatically clamped in OSS to the maximum concurrent shards per test."""

    # 1. In OSS, exclusive clamps shard_count to 1 and becomes exclusive-if-local so it can run on RBE.
    tags_exclusive = ["exclusive", "requires-tpu-v5lite:8"]
    res_exclusive = check_and_adjust_test_tags_for_testing(
        is_oss = True,
        tags = tags_exclusive,
        shard_count = 8,
    )
    env.expect.that_int(res_exclusive.shard_count).equals(1)
    env.expect.that_collection(tags_exclusive).contains("exclusive-if-local")
    env.expect.that_collection(tags_exclusive).not_contains("exclusive")

    # Internal builds keep exclusive as is.
    tags_exclusive_internal = ["exclusive", "requires-tpu-v5lite:8"]
    check_and_adjust_test_tags_for_testing(
        is_oss = False,
        tags = tags_exclusive_internal,
        shard_count = 8,
    )
    env.expect.that_collection(tags_exclusive_internal).contains("exclusive")
    env.expect.that_collection(tags_exclusive_internal).not_contains("exclusive-if-local")

    # 2. Multi-chip tag on OSS runner without 'exclusive' clamps to runner_chips // required_chips.
    clamped_v5_8chips = clamp_shard_count_for_testing(
        is_oss = True,
        tags = ["requires-tpu-v5lite:8"],
        shard_count = 12,
    )
    env.expect.that_int(clamped_v5_8chips).equals(1)

    clamped_v5_4chips = clamp_shard_count_for_testing(
        is_oss = True,
        tags = ["requires-tpu-v5p:4"],
        shard_count = 6,
    )
    env.expect.that_int(clamped_v5_4chips).equals(2)

    clamped_v7_4chips = clamp_shard_count_for_testing(
        is_oss = True,
        tags = ["requires-tpu-v7x:4"],
        shard_count = 4,
    )
    env.expect.that_int(clamped_v7_4chips).equals(1)

    # 3. Single-chip test in OSS preserves shard_count.
    clamped_single_chip = clamp_shard_count_for_testing(
        is_oss = True,
        tags = ["requires-tpu-v5lite"],
        shard_count = 8,
    )
    env.expect.that_int(clamped_single_chip).equals(8)

    # 4. In internal builds (Forge), shard_count is never clamped.
    clamped_internal_forge = clamp_shard_count_for_testing(
        is_oss = False,
        tags = ["exclusive", "requires-tpu-v5lite:8"],
        shard_count = 12,
    )
    env.expect.that_int(clamped_internal_forge).equals(12)

def _test_tpu_tags(env):
    """Tests the requires-tpu-<version>[:<chips>] tag parsers in tpu_tags.bzl."""
    env.expect.that_str(get_tpu_generation("requires-tpu-v5lite")).equals("v5")
    env.expect.that_str(get_tpu_generation("requires-tpu-v5p:4")).equals("v5")
    env.expect.that_str(get_tpu_generation("requires-tpu-v6e")).equals("v6")
    env.expect.that_str(get_tpu_generation("requires-tpu-v7x:4")).equals("v7")
    env.expect.that_bool(get_tpu_generation("cpu:8") == None).equals(True)

    env.expect.that_int(get_tpu_chip_count("requires-tpu-v5lite:8")).equals(8)
    env.expect.that_int(get_tpu_chip_count("requires-tpu-v7x:4")).equals(4)
    env.expect.that_bool(get_tpu_chip_count("requires-tpu-v5lite") == None).equals(True)
    env.expect.that_bool(get_tpu_chip_count("requires-tpu-v5lite:abc") == None).equals(True)
    env.expect.that_bool(get_tpu_chip_count("cpu:8") == None).equals(True)

    for tags, expected in [
        ([], 1),
        (["requires-tpu-v5lite"], 1),
        (["requires-tpu-v5lite:0"], 1),
        (["cpu:8", "requires-tpu-v5lite:4"], 4),
        (["requires-tpu-v5lite:4", "requires-tpu-v5lite:8"], 8),
    ]:
        env.expect.where(tags = tags).that_int(required_tpu_chip_count(tags)).equals(expected)

# In these tests "requires-tpu" stands in for the requires-tpu-<version> tag
# Copybara exports, which is what makes OSS pick a TPU generation.

def _test_oss_rbe_pooled_tpu_test_drops_exclusive_tags(env):
    """Tests that an exclusive TPU test with an RBE pool gets neither exclusive tag in OSS."""
    for tags in [
        ["exclusive", "requires-tpu", "requires-tpu-v5lite"],
        ["exclusive", "requires-tpu", "requires-tpu-v5lite:4"],
    ]:
        original_tags = list(tags)
        check_and_adjust_test_tags_for_testing(is_oss = True, tags = tags)
        expect = env.expect.where(tags = original_tags).that_collection(tags)
        expect.contains_none_of(["exclusive", "exclusive-if-local"])

def _test_oss_exclusive_non_pooled_test_keeps_exclusive_if_local(env):
    """Tests that exclusive CPU tests and TPU tests without an RBE pool keep exclusive-if-local in OSS."""
    for tags in [
        ["exclusive"],
        ["exclusive", "no-remote-exec"],
        ["exclusive", "requires-tpu", "requires-tpu-v5lite:8"],
        ["exclusive", "ok-to-wait-for-v5p-in-presubmit", "requires-tpu", "requires-tpu-v5p:4"],
        ["exclusive", "no-remote-exec", "requires-tpu", "requires-tpu-v5lite:4"],
        ["exclusive", "fails-on-tpu-v5", "ok-to-wait-for-v7x-in-presubmit", "requires-tpu-v7x", "requires-tpu"],
    ]:
        original_tags = list(tags)
        check_and_adjust_test_tags_for_testing(is_oss = True, tags = tags)
        expect = env.expect.where(tags = original_tags).that_collection(tags)
        expect.contains("exclusive-if-local")
        expect.not_contains("exclusive")

def _test_oss_tpu_resources_tag(env):
    """Tests that OSS TPU tests ask for their chips, or the whole runner if exclusive, with resources:tpu."""
    for tags, expected in [
        (["requires-tpu", "requires-tpu-v5lite"], "resources:tpu:1"),
        (["requires-tpu", "requires-tpu-v5lite:4"], "resources:tpu:4"),
        (["requires-tpu", "requires-tpu-v5lite:8"], "resources:tpu:8"),
        (["ok-to-wait-for-v5p-in-presubmit", "requires-tpu", "requires-tpu-v5p:4"], "resources:tpu:4"),
        (["fails-on-tpu-v5", "ok-to-wait-for-v7x-in-presubmit", "requires-tpu-v7x:4", "requires-tpu"], "resources:tpu:4"),
        (["exclusive", "requires-tpu", "requires-tpu-v5lite"], "resources:tpu:8"),
        (["exclusive", "requires-tpu", "requires-tpu-v5lite:4"], "resources:tpu:8"),
        (["exclusive", "no-remote-exec", "requires-tpu", "requires-tpu-v5lite:4"], "resources:tpu:8"),
        (["exclusive", "fails-on-tpu-v5", "ok-to-wait-for-v7x-in-presubmit", "requires-tpu-v7x:4", "requires-tpu"], "resources:tpu:8"),
    ]:
        original_tags = list(tags)
        check_and_adjust_test_tags_for_testing(is_oss = True, tags = tags)
        env.expect.where(tags = original_tags).that_collection(
            [t for t in tags if t.startswith("resources:")],
        ).contains_exactly([expected])

def _test_tpu_resources_tag_only_on_oss_tpu_tests(env):
    """Tests that CPU tests and internal builds get no resources:tpu tag."""
    for is_oss_build, tags in [
        (True, ["exclusive"]),
        (True, ["no-remote-exec"]),
        (False, ["requires-tpu", "requires-tpu-v5lite:4"]),
        (False, ["exclusive", "requires-tpu", "requires-tpu-v5lite:4"]),
    ]:
        original_tags = list(tags)
        check_and_adjust_test_tags_for_testing(is_oss = is_oss_build, tags = tags)
        env.expect.where(is_oss = is_oss_build, tags = original_tags).that_collection(
            [t for t in tags if t.startswith("resources:")],
        ).contains_exactly([])

def _test_build_test_excludes_tpu_resources_tag(env):
    """Tests that a TPU test's build_test doesn't inherit its resources:tpu tag."""
    tags = ["custom_tag", "requires-tpu", "requires-tpu-v5lite:4"]
    result = check_and_adjust_test_tags_for_testing(
        is_oss = True,
        nopresubmit_oss = "reason",
        tags = tags,
    )
    env.expect.that_collection(tags).contains("resources:tpu:4")
    env.expect.that_bool(result.create_build_test).equals(True)
    env.expect.that_collection(result.build_test_tags).contains_exactly(["custom_tag"])

def _test_build_test_excludes_tpu_scheduling_tags(env):
    """Tests that a build_test doesn't inherit the fails-on-tpu-* and ok-to-wait-* tags of its test."""
    tags = [
        "custom_tag",
        "fails-on-tpu-v7",
        "ok-to-wait-for-v7x-in-presubmit",
        "requires-tpu-v5lite",
    ]
    result = check_and_adjust_test_tags_for_testing(
        is_oss = False,
        nopresubmit = "reason",
        tags = tags,
    )
    env.expect.that_bool(result.create_build_test).equals(True)
    env.expect.that_collection(result.build_test_tags).contains_exactly(["custom_tag"])

# --- OSS RBE routing tests ---

_V5_RBE_TAGS = ["requires-tpu"]
_V5_4CHIP_RBE_TAGS = ["requires-tpu", "requires-tpu-v5lite:4"]
_V5_4CHIP_NO_REMOTE_TAGS = ["no-remote-exec", "requires-tpu", "requires-tpu-v5lite:4"]

def _rbe_region_flag():
    return str(Label("//:_rbe_region"))

# RBE region -> v5e worker pool on that region's RBE instance.
_V5_RBE_POOLS = {
    "asia-southeast1": "ci_tpu_v5_asia_se1_rbe",
    "us-central1": "ci_tpu_v5_central1_rbe",
    "us-east1": "ci_tpu_v5_east1_rbe",
    "us-west1": "ci_tpu_v5_full_rbe",
}

_V5_4CHIP_RBE_POOLS = {
    "us-central1": "ci_tpu_v5_4chip_central1_rbe",
    "us-west1": "ci_tpu_v5_4chip_west1_rbe",
}

def _v5_rbe_exec_properties(pool):
    return {
        "test.Pool": pool,
        "test.dockerPrivileged": "true",
        "test.dockerRunAsRoot": "true",
    }

# What a single-chip or 4-chip v5 test gets in the default region. Analysis
# tests that expect it must pin `//:_rbe_region` to DEFAULT_RBE_REGION, since
# CI passes --//:_rbe_region=<region> for the region it runs in.
_V5_RBE_EXEC_PROPERTIES = _v5_rbe_exec_properties(_V5_RBE_POOLS[DEFAULT_RBE_REGION])
_V5_4CHIP_RBE_EXEC_PROPERTIES = _v5_rbe_exec_properties(_V5_4CHIP_RBE_POOLS[DEFAULT_RBE_REGION])

_V5_RBE_ENV = {
    "TPU_ACCELERATOR_TYPE": "v5e-1",
    "TPU_SKIP_MDS_QUERY": "1",
    "TPU_WORKER_HOSTNAMES": "127.0.0.1",
    "TPU_WORKER_ID": "0",
}

# What exclusive tests add to their env, so parallel_accelerator_execute.sh
# gives them every chip.
_EXCLUSIVE_ENV = {"TORCH_TPU_EXCLUSIVE_TEST": "1"}

_V5_4CHIP_RBE_ENV = _V5_RBE_ENV | {
    "TPU_ACCELERATOR_TYPE": "v5e-4",
}

def _expect_no_rbe_exec_properties(env, tags, tpu_generation, region):
    # None, not {}: it's what makes the macro skip the region select entirely.
    env.expect.where(tags = tags, tpu_generation = tpu_generation, region = region).that_bool(
        rbe_tpu_exec_properties_for_testing(tags, tpu_generation, region) == None,
    ).equals(True)

def _test_rbe_oss_v5_test_gets_pool(env):
    """Tests that a single-chip v5 test goes to the v5e pool of the region it runs in."""
    for region, pool in _V5_RBE_POOLS.items():
        env.expect.where(region = region).that_dict(
            rbe_tpu_exec_properties_for_testing(_V5_RBE_TAGS, "v5", region),
        ).contains_exactly(_v5_rbe_exec_properties(pool))

def _test_rbe_oss_v5_4chip_test_gets_pool(env):
    """Tests that a 4-chip v5 test gets the 4-chip pool in us-west1/us-central1 and None elsewhere."""
    for region, pool in _V5_4CHIP_RBE_POOLS.items():
        env.expect.where(region = region).that_dict(
            rbe_tpu_exec_properties_for_testing(_V5_4CHIP_RBE_TAGS, "v5", region),
        ).contains_exactly(_v5_rbe_exec_properties(pool))
    for region in _V5_RBE_POOLS:
        if region not in _V5_4CHIP_RBE_POOLS:
            _expect_no_rbe_exec_properties(env, _V5_4CHIP_RBE_TAGS, "v5", region)

def _test_rbe_oss_network_tag_sets_docker_network(env):
    """Tests that requires-net:external adds test.dockerNetwork=standard on top of the region's pool."""
    tags = ["requires-net:external", "requires-tpu"]
    for region, pool in _V5_RBE_POOLS.items():
        env.expect.where(region = region).that_dict(
            rbe_tpu_exec_properties_for_testing(tags, "v5", region),
        ).contains_exactly(
            _v5_rbe_exec_properties(pool) | {"test.dockerNetwork": "standard"},
        )
        _expect_no_rbe_exec_properties(env, ["requires-net:external"], None, region)

def _test_rbe_internal_test_gets_nothing(env):
    """Tests that internal builds (tpu_generation = None) never get RBE exec_properties."""
    for region in _V5_RBE_POOLS:
        _expect_no_rbe_exec_properties(env, _V5_RBE_TAGS, None, region)

def _test_rbe_test_without_pool_gets_nothing(env):
    """Tests that CPU, v7, v5p-4, 8-chip v5e, and no-remote-exec tests don't get a TPU pool."""
    for tpu_generation, tags in [
        (None, []),
        # TODO: b/567928058 - Once v7x and 8-chip v5e RBE worker pools are added
        # to _RBE_TPU_POOLS, move these three cases into positive pool tests
        # expecting `_V5_RBE_EXEC_PROPERTIES | {"test.Pool": "ci_tpu_v7_full_rbe"}`
        # and `_V5_RBE_EXEC_PROPERTIES | {"test.Pool": "ci_tpu_v5_8chip_full_rbe"}`.
        ("v7", ["requires-tpu-v7x", "requires-tpu"]),
        ("v5", ["requires-tpu", "requires-tpu-v5lite:8"]),
        ("v5", ["requires-tpu", "requires-tpu-v5lite:4", "requires-tpu-v5lite:8"]),
        # Not v5e, so these must not match the 4-chip v5e pool even with
        # tpu_generation "v5". There is no v5p RBE pool.
        ("v5", ["requires-tpu", "requires-tpu-v5p:4"]),
        ("v5", ["requires-tpu", "requires-tpu-v6e:4"]),
        ("v5", ["requires-tpu", "requires-tpu-v7x:4"]),
        ("v5", _V5_4CHIP_NO_REMOTE_TAGS),
        ("v5", ["no-remote-exec"] + _V5_RBE_TAGS),
    ]:
        for region in _V5_RBE_POOLS:
            _expect_no_rbe_exec_properties(env, tags, tpu_generation, region)

def _test_has_rbe_pool(env):
    """Tests which tests an RBE pool can run."""
    for tags, tpu_generation, expected in [
        ([], None, True),
        (["no-remote-exec"], None, False),
        (_V5_RBE_TAGS, "v5", True),
        (_V5_4CHIP_RBE_TAGS, "v5", True),
        (_V5_4CHIP_NO_REMOTE_TAGS, "v5", False),
        (["requires-tpu", "requires-tpu-v5lite:8"], "v5", False),
        (["requires-tpu", "requires-tpu-v5p:4"], "v5", False),
        (["requires-tpu-v7x", "requires-tpu"], "v7", False),
    ]:
        env.expect.where(tags = tags, tpu_generation = tpu_generation).that_bool(
            has_rbe_pool(tags, tpu_generation),
        ).equals(expected)

def _test_pool_table_errors(env):
    """Tests that rbe.bzl's load-time check catches regions and keys that don't line up."""
    pools = {("v5", 4): {"us-west1": "pool"}}
    regions = ["us-west1"]
    env.expect.that_collection(
        pool_table_errors_for_testing(pools, regions, [{("v5", 4): {}}], [{("v5", 4): 4}]),
    ).contains_exactly([])
    env.expect.that_collection(
        pool_table_errors_for_testing(pools, regions, [{("v5", 4): {}}], [{("v5e", 4): 4}]),
    ).contains_exactly(
        ['RBE pool key ("v5e", 4) is not in _RBE_TPU_POOLS.'],
    )
    env.expect.that_collection(
        pool_table_errors_for_testing(pools, regions, [{}]),
    ).contains_exactly(
        ['RBE pool ("v5", 4) is missing an entry in a required pool table.'],
    )
    env.expect.that_collection(
        pool_table_errors_for_testing(pools, ["us-central1"], [{("v5", 4): {}}]),
    ).contains_exactly(
        ['RBE pool ("v5", 4) region "us-west1" is not in RBE_REGIONS.'],
    )

def _test_rbe_shard_count_capped_per_pool(env):
    """Tests that the RBE shard count is capped at the 4-chip v5e pool's max shards and left alone elsewhere."""
    for raw_shard_count, tags, tpu_generation, expected in [
        (12, _V5_4CHIP_RBE_TAGS, "v5", 4),
        (4, _V5_4CHIP_RBE_TAGS, "v5", 4),
        (2, _V5_4CHIP_RBE_TAGS, "v5", 2),
        (12, _V5_RBE_TAGS, "v5", 12),
        (12, [], None, 12),
    ]:
        env.expect.where(raw_shard_count = raw_shard_count, tags = tags).that_int(
            rbe_shard_count_for_testing(raw_shard_count, tags, tpu_generation),
        ).equals(expected)

def _test_rbe_unknown_region_gets_nothing(env):
    """Tests that a v5 test in a region with no v5 pool gets no exec_properties."""
    _expect_no_rbe_exec_properties(env, _V5_RBE_TAGS, "v5", "europe-west4")

def _test_rbe_macro_exec_properties_impl(env, targets):
    """Verifies exec_properties, env, and shard_count emitted by torch_tpu_py_test and torch_tpu_cc_test."""
    expected_v5 = _V5_RBE_EXEC_PROPERTIES if is_oss() else {}
    expected_v5_4chip = _V5_4CHIP_RBE_EXEC_PROPERTIES if is_oss() else {}
    expected_v5_net = (
        _V5_RBE_EXEC_PROPERTIES | {"test.dockerNetwork": "standard"}
    ) if is_oss() else {}
    expected_override = (
        _V5_RBE_EXEC_PROPERTIES | {"test.Pool": "custom_pool", "test.mem": "32g"}
    ) if is_oss() else {"test.Pool": "custom_pool", "test.mem": "32g"}
    expected_cc_override = (
        _V5_RBE_EXEC_PROPERTIES | {"test.Pool": "custom_pool", "test.mem": "32g"}
    ) if is_oss() else {"cpp_link.mem": "20g", "test.Pool": "custom_pool", "test.mem": "32g"}
    caller_env = {"CUSTOM_VAR": "1", "TPU_ACCELERATOR_TYPE": "custom"}

    env.expect.that_dict(targets.py_v5[_TagsInfo].exec_properties).contains_exactly(expected_v5)
    env.expect.that_dict(targets.py_v5[_TagsInfo].env).contains_exactly(_EXCLUSIVE_ENV)
    env.expect.that_int(targets.py_v5[_TagsInfo].shard_count).equals(1 if is_oss() else 8)

    env.expect.that_dict(targets.py_v5_4chip[_TagsInfo].exec_properties).contains_exactly(expected_v5_4chip)
    env.expect.that_dict(targets.py_v5_4chip[_TagsInfo].env).contains_exactly(_EXCLUSIVE_ENV)
    env.expect.that_int(targets.py_v5_4chip[_TagsInfo].shard_count).equals(1 if is_oss() else 4)

    # Not exclusive, so OSS clamps to OSS_TPU_RUNNER_CHIPS["v5"] // 4.
    env.expect.that_dict(targets.py_v5_4chip_nonexclusive[_TagsInfo].exec_properties).contains_exactly(expected_v5_4chip)
    env.expect.that_int(targets.py_v5_4chip_nonexclusive[_TagsInfo].shard_count).equals(2 if is_oss() else 12)

    for k in ["py_v5p", "py_v5_4chip_no_remote"]:
        info = getattr(targets, k)[_TagsInfo]
        expect = env.expect.where(subject = k)
        expect.that_dict(info.exec_properties).contains_exactly({})
        expect.that_dict(info.env).contains_exactly(_EXCLUSIVE_ENV)
        expect.that_int(info.shard_count).equals(1 if is_oss() else 4)

    # Only exclusive CPU tests and exclusive TPU tests without an RBE pool keep
    # exclusive-if-local.
    for k, tpu_resources, has_exclusive_if_local in [
        ("py_v5", 8, False),
        ("py_v5_4chip", 8, False),
        ("py_v5_4chip_nonexclusive", 4, False),
        ("py_v5p", 8, True),
        ("py_v5_4chip_no_remote", 8, True),
        ("py_multichip", 8, False),
        ("py_v7", 1, False),
        ("py_cpu", None, False),
        ("py_cpu_exclusive", None, True),
        ("cc_v5", 8, False),
    ]:
        tags = getattr(targets, k)[_TagsInfo].tags
        expect = env.expect.where(subject = k)
        expected_resources = ["resources:tpu:%d" % tpu_resources] if is_oss() and tpu_resources else []
        expect.that_collection([t for t in tags if t.startswith("resources:")]).contains_exactly(expected_resources)
        if not is_oss():
            continue
        expect.that_collection(tags).not_contains("exclusive")
        expect.that_bool("exclusive-if-local" in tags).equals(has_exclusive_if_local)

    env.expect.that_dict(targets.py_v5_net[_TagsInfo].exec_properties).contains_exactly(expected_v5_net)

    env.expect.that_dict(targets.py_override[_TagsInfo].exec_properties).contains_exactly(
        expected_override,
    )
    env.expect.that_dict(targets.py_override[_TagsInfo].env).contains_exactly(caller_env)

    env.expect.that_dict(targets.py_cpu[_TagsInfo].exec_properties).contains_exactly({})
    env.expect.that_dict(targets.py_cpu[_TagsInfo].env).contains_exactly({})

    # TODO: b/567928058 - Expect `_V5_RBE_EXEC_PROPERTIES | {"test.Pool": "ci_tpu_v5_8chip_full_rbe"}`
    # in OSS once the 8-chip v5e RBE pool is added to _RBE_TPU_POOLS.
    env.expect.that_dict(targets.py_multichip[_TagsInfo].exec_properties).contains_exactly({})
    env.expect.that_dict(targets.py_multichip[_TagsInfo].env).contains_exactly({})
    env.expect.that_int(targets.py_multichip[_TagsInfo].shard_count).equals(1 if is_oss() else 8)

    # TODO: b/567928058 - Expect `_V5_RBE_EXEC_PROPERTIES | {"test.Pool": "ci_tpu_v7_full_rbe"}`
    # in OSS once the v7x RBE pool is added to _RBE_TPU_POOLS.
    env.expect.that_dict(targets.py_v7[_TagsInfo].exec_properties).contains_exactly({})
    env.expect.that_dict(targets.py_v7[_TagsInfo].env).contains_exactly({})

    env.expect.that_dict(targets.cc_v5[_TagsInfo].exec_properties).contains_exactly(expected_v5)
    env.expect.that_dict(targets.cc_v5[_TagsInfo].env).contains_exactly(_EXCLUSIVE_ENV)
    env.expect.that_int(targets.cc_v5[_TagsInfo].shard_count).equals(1 if is_oss() else 4)

    env.expect.that_dict(targets.cc_override[_TagsInfo].exec_properties).contains_exactly(
        expected_cc_override,
    )
    env.expect.that_dict(targets.cc_override[_TagsInfo].env).contains_exactly(caller_env)

    if not is_oss():
        return

    # Config prefix -> pool a single-chip or 4-chip v5 test on RBE should land
    # in. us-west1 is the default region, so it also covers the
    # `//conditions:default` branch of the macros' region select.
    for prefix, region in [
        ("west1_", "us-west1"),
        ("central1_", "us-central1"),
        ("east1_", "us-east1"),
        ("asia_se1_", "asia-southeast1"),
    ]:
        tpu = _v5_rbe_exec_properties(_V5_RBE_POOLS[region])
        pool_4chip = _V5_4CHIP_RBE_POOLS.get(region)
        tpu_4chip = _v5_rbe_exec_properties(pool_4chip) if pool_4chip != None else {}
        override = tpu | {"test.Pool": "custom_pool", "test.mem": "32g"}
        for k, exec_properties, test_env, shard_count in [
            ("py_v5", tpu, _V5_RBE_ENV | _EXCLUSIVE_ENV, 8),
            ("py_v5_4chip", tpu_4chip, _V5_4CHIP_RBE_ENV | _EXCLUSIVE_ENV, 4),
            ("py_v5_4chip_nonexclusive", tpu_4chip, _V5_4CHIP_RBE_ENV, 4),
            ("py_v5p", {}, _EXCLUSIVE_ENV, 1),
            ("py_v5_4chip_no_remote", {}, _EXCLUSIVE_ENV, 1),
            ("py_v5_net", tpu | {"test.dockerNetwork": "standard"}, _V5_RBE_ENV, None),
            ("py_override", override, _V5_RBE_ENV | caller_env, None),
            ("py_cpu", {}, {}, None),
            ("py_cpu_exclusive", {}, _EXCLUSIVE_ENV, 1),
            ("py_multichip", {}, {}, 1),
            ("py_v7", {}, {}, None),
            ("cc_v5", tpu, _V5_RBE_ENV | _EXCLUSIVE_ENV, 4),
            ("cc_override", override, _V5_RBE_ENV | caller_env, None),
        ]:
            info = getattr(targets, prefix + k)[_TagsInfo]
            expect = env.expect.where(subject = prefix + k)
            expect.that_dict(info.exec_properties).contains_exactly(exec_properties)
            expect.that_dict(info.env).contains_exactly(test_env)
            if shard_count != None:
                expect.that_int(info.shard_count).equals(shard_count)

def _test_rbe_macro_exec_properties(name):
    common_py_kwargs = {
        "srcs": ["build_defs_test.py"],
        "main": "build_defs_test.py",
        "is_wheel_test": True,
        "nobuild": "Analysis test subject",
        "nolocal": "Analysis test subject",
        "notap": "Analysis test subject",  # NOTAP_OK=Analysis test subject
    }
    caller_env = {"CUSTOM_VAR": "1", "TPU_ACCELERATOR_TYPE": "custom"}
    torch_tpu_py_test(
        name = name + "_py_v5",
        tags = ["exclusive", "requires-tpu-v5lite"],
        shard_count = 8,
        **common_py_kwargs
    )
    torch_tpu_py_test(
        name = name + "_py_v5_4chip",
        tags = ["exclusive", "requires-tpu-v5lite:4"],
        shard_count = 4,
        **common_py_kwargs
    )
    torch_tpu_py_test(
        name = name + "_py_v5_4chip_nonexclusive",
        tags = ["requires-tpu-v5lite:4"],
        shard_count = 12,
        **common_py_kwargs
    )
    torch_tpu_py_test(
        name = name + "_py_v5p",
        tags = ["exclusive", "requires-tpu-v5p:4"],
        shard_count = 4,
        **common_py_kwargs
    )
    torch_tpu_py_test(
        name = name + "_py_v5_4chip_no_remote",
        tags = ["exclusive", "no-remote-exec", "requires-tpu-v5lite:4"],
        shard_count = 4,
        **common_py_kwargs
    )
    torch_tpu_py_test(
        name = name + "_py_v5_net",
        tags = ["requires-net:external", "requires-tpu-v5lite"],
        **common_py_kwargs
    )
    torch_tpu_py_test(
        name = name + "_py_override",
        tags = ["requires-tpu-v5lite"],
        env = select({"//conditions:default": caller_env}),
        exec_properties = select({"//conditions:default": {"test.Pool": "custom_pool", "test.mem": "32g"}}),
        **common_py_kwargs
    )
    torch_tpu_py_test(
        name = name + "_py_cpu",
        **common_py_kwargs
    )
    torch_tpu_py_test(
        name = name + "_py_cpu_exclusive",
        tags = ["exclusive"],
        shard_count = 4,
        **common_py_kwargs
    )
    torch_tpu_py_test(
        name = name + "_py_multichip",
        tags = ["requires-tpu-v5lite:8"],
        shard_count = 8,
        **common_py_kwargs
    )
    torch_tpu_py_test(
        name = name + "_py_v7",
        tags = ["requires-tpu-v7x"],
        oss_presubmit_tpu_generation = tpu_gen("v7", reason = "Analysis test subject"),
        **common_py_kwargs
    )
    torch_tpu_cc_test(
        name = name + "_cc_v5",
        srcs = [],
        tags = ["exclusive", "requires-tpu-v5lite"],
        shard_count = 4,
        nobuild = "Analysis test subject",
        nolocal = "Analysis test subject",
        notap = "Analysis test subject",
    )
    torch_tpu_cc_test(
        name = name + "_cc_override",
        srcs = [],
        tags = ["requires-tpu-v5lite"],
        env = caller_env,
        exec_properties = {"cpp_link.mem": "20g", "test.Pool": "custom_pool", "test.mem": "32g"},
        nobuild = "Analysis test subject",
        nolocal = "Analysis test subject",
        notap = "Analysis test subject",
    )
    subject_names = [
        "py_v5",
        "py_v5_4chip",
        "py_v5_4chip_nonexclusive",
        "py_v5p",
        "py_v5_4chip_no_remote",
        "py_v5_net",
        "py_override",
        "py_cpu",
        "py_cpu_exclusive",
        "py_multichip",
        "py_v7",
        "cc_v5",
        "cc_override",
    ]
    targets = {k: name + "_" + k for k in subject_names}
    attrs = {k: {"aspects": [tags_aspect]} for k in subject_names}
    if is_oss():
        rbe_flag = str(Label("//:_rbe_test_execution"))
        region_flag = _rbe_region_flag()
        for k in subject_names:
            # Every subject sets `//:_rbe_region` so the expectations hold
            # whatever region CI passes on the command line.
            attrs[k] = {
                "aspects": [tags_aspect],
                "@config_settings": {rbe_flag: False, region_flag: DEFAULT_RBE_REGION},
            }
            for prefix, config_settings in [
                ("west1_", {rbe_flag: True, region_flag: "us-west1"}),
                ("central1_", {rbe_flag: True, region_flag: "us-central1"}),
                ("east1_", {rbe_flag: True, region_flag: "us-east1"}),
                ("asia_se1_", {rbe_flag: True, region_flag: "asia-southeast1"}),
            ]:
                targets[prefix + k] = name + "_" + k
                attrs[prefix + k] = {
                    "aspects": [tags_aspect],
                    "@config_settings": config_settings,
                }
    analysis_test(
        name = name,
        impl = _test_rbe_macro_exec_properties_impl,
        targets = targets,
        attrs = attrs,
    )

# --- compatible_accelerators / run_on tag-mapping tests ---

def _test_check_compatible_accelerators_tags_rejects_tpu_and_scheduling_tags(env):
    """Verifies hand-written TPU hardware and scheduling tags are rejected alongside compatible_accelerators."""
    for bad_tag in [
        "requires-tpu-v5lite",
        "requires-tpu-v5lite:8",
        "fails-on-tpu-v7",
        "presubmit-v7",
        "ok-to-wait-for-v7x-in-presubmit",
    ]:
        env.expect.where(tag = bad_tag).that_bool(
            check_compatible_accelerators_tags_for_testing([bad_tag]) != None,
        ).equals(True)

    env.expect.that_bool(
        check_compatible_accelerators_tags_for_testing([
            "exclusive",
            "nofastbuild",
            "requires-mem:16g",
            "requires-net:external",
        ]) == None,
    ).equals(True)

def _test_runs_in_ci_helper(env):
    """Verifies notap keeps a test out of both CIs, and nobuild, notest_oss and nobuild_oss out of OSS only."""

    # Arguments: is_oss, nobuild, notap, notest_oss, nobuild_oss.
    env.expect.that_bool(runs_in_ci_for_testing(True, None, None, False, False)).equals(True)
    env.expect.that_bool(runs_in_ci_for_testing(True, "reason", None, False, False)).equals(False)
    env.expect.that_bool(runs_in_ci_for_testing(True, None, "reason", False, False)).equals(False)
    env.expect.that_bool(runs_in_ci_for_testing(True, None, None, True, False)).equals(False)
    env.expect.that_bool(runs_in_ci_for_testing(True, None, None, False, True)).equals(False)

    env.expect.that_bool(runs_in_ci_for_testing(False, None, None, False, False)).equals(True)
    env.expect.that_bool(runs_in_ci_for_testing(False, "reason", None, False, False)).equals(True)
    env.expect.that_bool(runs_in_ci_for_testing(False, None, "reason", False, False)).equals(False)
    env.expect.that_bool(runs_in_ci_for_testing(False, None, None, True, False)).equals(True)
    env.expect.that_bool(runs_in_ci_for_testing(False, None, None, False, True)).equals(True)

# Tags that skip a workflow or local runs. The target placement tests check only these, so that
# tags that other code adds don't break them.
_WORKFLOW_SKIP_TAGS = (
    "manual",
    "nonightly",
    "nopresubmit",
    "notap",  # NOTAP_OK=Tag that the target placement tests check
    "notest",
)

def _workflow_skip_tags(tags):
    """Returns the tags in `tags` that skip a workflow or local runs."""
    return [tag for tag in tags if tag in _WORKFLOW_SKIP_TAGS]

def _target_placement(model, presubmit, postsubmit, nightly):
    """Returns a target placement like the ones that `get_target_placements()` returns."""
    return struct(
        model = model,
        hardware_tag = "requires-tpu-v5lite",
        tags = ("requires-tpu-v5lite",),
        presubmit = presubmit,
        postsubmit = postsubmit,
        nightly = nightly,
    )

def _test_internal_target_placement_without_presubmit(env):
    """Verifies a target placement that skips presubmit is tagged `nopresubmit` internally."""
    tags = ["requires-tpu-v5lite"]

    result = check_and_adjust_test_tags_for_testing(
        is_oss = False,
        tags = tags,
        target_placement = _target_placement("v5e", presubmit = False, postsubmit = True, nightly = True),
    )

    env.expect.that_collection(_workflow_skip_tags(tags)).contains_exactly(["manual", "nopresubmit"])
    env.expect.that_bool(result.create_build_test).equals(True)

def _test_internal_target_placement_without_presubmit_under_notap(env):
    """Verifies a target placement that skips presubmit gets its tag next to the `notap` tags."""
    tags = ["requires-tpu-v5lite"]

    check_and_adjust_test_tags_for_testing(
        is_oss = False,
        notap = "Not ready for TAP.",
        tags = tags,
        target_placement = _target_placement("v5e", presubmit = False, postsubmit = True, nightly = True),
    )

    env.expect.that_collection(_workflow_skip_tags(tags)).contains_exactly([
        "manual",
        "nopresubmit",
        "notap",  # NOTAP_OK=Testing notap coexistence
        "notest",
    ])

def _test_oss_target_placement_without_presubmit_and_nopresubmit(env):
    """Verifies the `nopresubmit` parameter still makes an OSS target "manual" when `run_on` skips presubmit too."""
    tags = ["requires-tpu-v5lite"]

    check_and_adjust_test_tags_for_testing(
        is_oss = True,
        nopresubmit = "Too slow for presubmit.",
        tags = tags,
        target_placement = _target_placement("v5e", presubmit = False, postsubmit = True, nightly = True),
    )

    env.expect.that_collection(_workflow_skip_tags(tags)).contains_exactly(["manual", "nopresubmit"])

def _test_oss_target_placement_without_presubmit(env):
    """Verifies an OSS target that only skips presubmit stays in postsubmit: no "manual" tag."""
    tags = ["requires-tpu-v5lite"]

    result = check_and_adjust_test_tags_for_testing(
        is_oss = True,
        tags = tags,
        target_placement = _target_placement("v5e", presubmit = False, postsubmit = True, nightly = True),
    )

    env.expect.that_collection(_workflow_skip_tags(tags)).contains_exactly(["nopresubmit"])
    env.expect.that_collection(tags).contains("presubmit-v5")
    env.expect.that_bool(result.create_build_test).equals(True)
    env.expect.that_str(result.tpu_generation).equals("v5")

def _test_oss_target_placement_nightly_only(env):
    """Verifies an OSS target that skips presubmit and postsubmit is "manual" and still built in presubmit."""
    tags = ["requires-tpu-v5lite"]

    result = check_and_adjust_test_tags_for_testing(
        is_oss = True,
        tags = tags,
        target_placement = _target_placement("v5e", presubmit = False, postsubmit = False, nightly = True),
    )

    env.expect.that_collection(_workflow_skip_tags(tags)).contains_exactly(["manual", "nopresubmit"])
    env.expect.that_bool(result.create_build_test).equals(True)
    env.expect.that_collection(result.build_test_tags).not_contains("manual")

def _test_oss_target_placement_without_nightly(env):
    """Verifies an OSS target that skips nightly is tagged like `nonightly_oss`."""
    tags = ["requires-tpu-v5lite"]

    result = check_and_adjust_test_tags_for_testing(
        is_oss = True,
        tags = tags,
        target_placement = _target_placement("v5e", presubmit = True, postsubmit = True, nightly = False),
    )

    env.expect.that_collection(_workflow_skip_tags(tags)).contains_exactly(["nonightly"])
    env.expect.that_bool(result.create_build_test).equals(True)

def _test_internal_target_placement_ignores_nightly(env):
    """Verifies the nightly field of a target placement adds no tag internally."""
    tags = ["requires-tpu-v5lite"]

    check_and_adjust_test_tags_for_testing(
        is_oss = False,
        tags = tags,
        target_placement = _target_placement("v5e", presubmit = True, postsubmit = True, nightly = False),
    )

    env.expect.that_collection(_workflow_skip_tags(tags)).contains_exactly([])

def _test_compatible_accelerators_single_target_mapping_impl(env, targets):
    """Verifies compatible_accelerators creates single <name> py_test and cc_test targets."""
    py_default = targets.py_default[_TagsInfo]
    py_sparse = targets.py_sparse[_TagsInfo]
    py_explicit_v7 = targets.py_explicit_v7[_TagsInfo]
    py_multichip = targets.py_multichip[_TagsInfo]
    cc_default = targets.cc_default[_TagsInfo]
    cc_v5p_notest_oss = targets.cc_v5p_notest_oss[_TagsInfo]

    env.expect.that_collection(py_default.tags).contains_at_least(["custom_tag", "requires-tpu-v5lite"])
    env.expect.that_collection(cc_default.tags).contains("requires-tpu-v5lite")
    env.expect.that_collection(cc_v5p_notest_oss.tags).contains("requires-tpu-v5p")

    if is_oss():
        env.expect.that_collection(py_default.tags).contains_at_least([
            "fails-on-tpu-v7",
            "presubmit-v5",
            "requires-tpu",
        ])
        env.expect.that_dict(py_default.exec_properties).contains_exactly(_V5_RBE_EXEC_PROPERTIES)

        env.expect.that_collection(py_sparse.tags).contains_at_least([
            "fails-on-tpu-v5",
            "presubmit-v7",
            "requires-tpu-v7x",
            "requires-tpu",
        ])

        env.expect.that_collection(py_explicit_v7.tags).contains_at_least([
            "presubmit-v7",
            "requires-tpu-v7x",
            "requires-tpu",
        ])

        env.expect.that_collection(py_multichip.tags).contains_at_least([
            "presubmit-v5",
            "requires-tpu",
            "requires-tpu-v5lite:4",
        ])
        env.expect.that_str(py_multichip.env.get("TORCH_TPU_EXCLUSIVE_TEST")).equals("1")
        env.expect.that_int(py_multichip.shard_count).equals(1)

        env.expect.that_str(cc_default.rule_kind).equals("sh_test")
        env.expect.that_collection(cc_default.tags).contains_at_least([
            "fails-on-tpu-v7",
            "presubmit-v5",
            "requires-tpu",
        ])
        env.expect.that_dict(cc_default.exec_properties).contains_exactly(_V5_RBE_EXEC_PROPERTIES)

        env.expect.that_collection(cc_v5p_notest_oss.tags).contains("notest")
    else:
        env.expect.that_collection(py_default.tags).not_contains("fails-on-tpu-v7")
        env.expect.that_collection(py_sparse.tags).contains("requires-tpu-v5p")
        env.expect.that_collection(py_explicit_v7.tags).contains_at_least([
            "ok-to-wait-for-v7x-in-presubmit",
            "requires-tpu-v7x",
        ])
        env.expect.that_collection(py_multichip.tags).contains("requires-tpu-v5lite:8")
        env.expect.that_collection(py_multichip.tags).not_contains("exclusive")
        env.expect.that_int(py_multichip.shard_count).equals(8)
        env.expect.that_str(cc_default.rule_kind).equals("cc_test")

def _test_compatible_accelerators_single_target_mapping(name):
    common_py = {
        "srcs": ["build_defs_test.py"],
        "main": "build_defs_test.py",
        "is_wheel_test": True,
        "nobuild": "Analysis test subject",
        "nolocal": "Analysis test subject",
    }
    torch_tpu_py_test(
        name = name + "_py_default",
        compatible_accelerators = tpus(exclude = ["v7"]),
        tags = ["custom_tag", "nofastbuild", "noopt"],
        **common_py
    )
    torch_tpu_py_test(
        name = name + "_py_sparse",
        compatible_accelerators = SPARSECORE_TPUS,
        tags = ["nofastbuild", "noopt"],
        **common_py
    )
    torch_tpu_py_test(
        name = name + "_py_explicit_v7",
        compatible_accelerators = tpus(),
        run_on = run_on_config(
            reason = "Explicitly test v7 in presubmit",
            presubmit = [tpu_config("v7")],
            # Make sure only one target is created.
            postsubmit = ANY_TPU,
            nightly = [],
        ),
        tags = ["nofastbuild", "noopt"],
        **common_py
    )
    torch_tpu_py_test(
        name = name + "_py_multichip",
        compatible_accelerators = tpus(min_chips = 4),
        shard_count = 8,
        tags = ["nofastbuild", "noopt"],
        **common_py
    )
    torch_tpu_cc_test(
        name = name + "_cc_default",
        srcs = [],
        compatible_accelerators = tpus(exclude = ["v7"]),
        tags = ["nofastbuild", "noopt"],
        nobuild = "Analysis test subject",
        nolocal = "Analysis test subject",
    )
    torch_tpu_cc_test(
        name = name + "_cc_v5p_notest_oss",
        srcs = [],
        compatible_accelerators = tpus(only = ["v5p"]),
        notest_oss = True,  # NOTEST_OSS_OK=Analysis test subject for v5p-only compatibility
        tags = ["nofastbuild", "noopt"],
        nobuild = "Analysis test subject",
        nolocal = "Analysis test subject",
    )

    target_names = [
        "py_default",
        "py_sparse",
        "py_explicit_v7",
        "py_multichip",
        "cc_default",
        "cc_v5p_notest_oss",
    ]
    config_settings = {}
    if is_oss():
        config_settings = {
            str(Label("//:_rbe_test_execution")): False,
            _rbe_region_flag(): DEFAULT_RBE_REGION,
        }
    analysis_test(
        name = name,
        impl = _test_compatible_accelerators_single_target_mapping_impl,
        targets = {k: name + "_" + k for k in target_names},
        config_settings = config_settings,
        extra_target_under_test_aspects = [tags_aspect],
    )

def _test_compatible_accelerators_multi_model_and_empty_workflows_impl(env, targets):
    """Verifies one target per listed TPU model, empty workflows, and `notap` overriding `run_on`."""
    per_tpu_v5_tags = env.expect.that_target(targets.per_tpu_v5).tags()
    per_tpu_v6_tags = env.expect.that_target(targets.per_tpu_v6).tags()
    skip_pre_tags = env.expect.that_target(targets.skip_pre).tags()
    notap_tags = env.expect.that_target(targets.with_notap).tags()

    per_tpu_v5_tags.contains("requires-tpu-v5lite")
    per_tpu_v5_tags.not_contains("nopresubmit")
    per_tpu_v6_tags.contains_at_least(["nopresubmit", "requires-tpu-v6e"])

    # OSS runners pick tests by tag, so each target fails on the other runners' generations.
    # Internally each target goes to the TPU model that its hardware tag names.
    if is_oss():
        per_tpu_v5_tags.contains_at_least(["fails-on-tpu-v6", "fails-on-tpu-v7"])
        per_tpu_v6_tags.contains_at_least(["fails-on-tpu-v5", "fails-on-tpu-v7"])
    else:
        per_tpu_v5_tags.contains_none_of(["fails-on-tpu-v6", "fails-on-tpu-v7"])
        per_tpu_v6_tags.contains_none_of(["fails-on-tpu-v5", "fails-on-tpu-v7"])

    skip_pre_tags.contains("nopresubmit")
    if is_oss():
        skip_pre_tags.contains("nonightly")

    notap_tags.contains("notap")  # NOTAP_OK=Testing notap coexistence

def _test_compatible_accelerators_multi_model_and_empty_workflows(name):
    per_tpu_base = name + "_per_tpu"

    # Leaves out `main`, so these targets only pass analysis if the macro sets a default `main`
    # for targets with a TPU suffix.
    torch_tpu_py_test(
        name = per_tpu_base,
        srcs = ["build_defs_test.py"],
        is_wheel_test = True,
        compatible_accelerators = tpus(only = ["v5e", "v6e"]),
        run_on = run_on_config(
            reason = "Cover v5e and v6e, nightly on v5e",
            postsubmit = [tpu_config("v5e"), tpu_config("v6e")],
            nightly = [tpu_config("v5e")],
        ),
        tags = ["nofastbuild", "noopt"],
        nobuild = "Analysis test subject",
        nolocal = "Analysis test subject",
    )
    torch_tpu_py_test(
        name = name + "_skip_pre",
        srcs = ["build_defs_test.py"],
        main = "build_defs_test.py",
        is_wheel_test = True,
        compatible_accelerators = tpus(),
        run_on = run_on_config(
            reason = "Skip presubmit and nightly",
            presubmit = [],
            # Make sure only one target is created.
            postsubmit = ANY_TPU,
            nightly = [],
        ),
        tags = ["nofastbuild", "noopt"],
        nobuild = "Analysis test subject",
        nolocal = "Analysis test subject",
    )
    torch_tpu_py_test(
        name = name + "_with_notap",
        srcs = ["build_defs_test.py"],
        main = "build_defs_test.py",
        is_wheel_test = True,
        compatible_accelerators = tpus(since = "v7"),
        run_on = run_on_config(
            reason = "Postsubmit only",
            presubmit = [],
            postsubmit = [],
            nightly = [tpu_config("v7")],
        ),
        nobuild = "Analysis test subject",
        notap = "Analysis test subject",
    )
    analysis_test(
        name = name,
        impl = _test_compatible_accelerators_multi_model_and_empty_workflows_impl,
        targets = {
            "per_tpu_v5": per_tpu_base + "_" + get_tpu_version_for_testing("requires-tpu-v5lite"),
            "per_tpu_v6": per_tpu_base + "_" + get_tpu_version_for_testing("requires-tpu-v6e"),
            "skip_pre": name + "_skip_pre",
            "with_notap": name + "_with_notap",
        },
    )

def build_defs_test_suite(name):
    """Creates a test suite for build_defs.bzl, which will run all tests in this file.

    Args:
        name: The name of the test suite. All tests in this suite will be prefixed with this name.
    """
    test_suite(
        name = name + "_rules_testing",
        tests = [
            # go/keep-sorted start
            _test_compatible_accelerators_multi_model_and_empty_workflows,
            _test_compatible_accelerators_single_target_mapping,
            _test_macro_tags,
            _test_py_test_exclusive_env,
            _test_py_test_multi_tpu_targets,
            _test_py_test_multi_tpu_targets_existing_fails_on,
            _test_py_test_non_tpu_requires_tags,
            _test_py_test_select_env,
            _test_py_test_single_tpu_target,
            _test_rbe_macro_exec_properties,
            _test_requires_libtpu_explicit_false,
            _test_requires_libtpu_explicit_true,
            _test_requires_libtpu_inferred,
            # go/keep-sorted end
        ],
        basic_tests = [
            # go/keep-sorted start
            _test_build_test_excludes_cpu_tags,
            _test_build_test_excludes_exclusive_tag,
            _test_build_test_excludes_tpu_resources_tag,
            _test_build_test_excludes_tpu_scheduling_tags,
            _test_build_test_excludes_tpu_tags,
            _test_check_compatible_accelerators_tags_rejects_tpu_and_scheduling_tags,
            _test_cuda_build_test,
            _test_cuda_nopresubmit,
            _test_get_tpu_version,
            _test_has_rbe_pool,
            _test_internal_manual_nonightly_oss_tag,
            _test_internal_manual_nopresubmit_oss_tag,
            _test_internal_nobuild_oss,
            _test_internal_nonightly_oss,
            _test_internal_nopresubmit_nobuild,
            _test_internal_nopresubmit_oss,
            _test_internal_notap_nobuild,
            _test_internal_notest_oss,
            _test_internal_target_placement_ignores_nightly,
            _test_internal_target_placement_without_presubmit,
            _test_internal_target_placement_without_presubmit_under_notap,
            _test_is_backend_dep,
            _test_nobuild,
            _test_nolocal,
            _test_nopresubmit,
            _test_nopresubmit_nolocal_build_test_tags,
            _test_notap,
            _test_ops_test_build_test,
            _test_oss_exclusive_non_pooled_test_keeps_exclusive_if_local,
            _test_oss_manual_nonightly_oss_tag,
            _test_oss_manual_nopresubmit_oss_tag,
            _test_oss_nobuild_oss,
            _test_oss_nonightly_oss,
            _test_oss_nopresubmit,
            _test_oss_nopresubmit_oss,
            _test_oss_notap_notest_oss,
            _test_oss_notest_oss,
            _test_oss_notest_oss_nobuild_oss,
            _test_oss_presubmit_tpu_generation_explicit,
            _test_oss_presubmit_tpu_generation_implicit,
            _test_oss_presubmit_tpu_generation_implicit_default_v5,
            _test_oss_presubmit_tpu_generation_implicit_v6,
            _test_oss_rbe_pooled_tpu_test_drops_exclusive_tags,
            _test_oss_target_placement_nightly_only,
            _test_oss_target_placement_without_nightly,
            _test_oss_target_placement_without_presubmit,
            _test_oss_target_placement_without_presubmit_and_nopresubmit,
            _test_oss_tpu_resources_tag,
            _test_pool_table_errors,
            _test_rbe_internal_test_gets_nothing,
            _test_rbe_oss_network_tag_sets_docker_network,
            _test_rbe_oss_v5_4chip_test_gets_pool,
            _test_rbe_oss_v5_test_gets_pool,
            _test_rbe_shard_count_capped_per_pool,
            _test_rbe_test_without_pool_gets_nothing,
            _test_rbe_unknown_region_gets_nothing,
            _test_runs_in_ci_helper,
            _test_shard_count_clamping,
            _test_tpu_resources_tag_only_on_oss_tpu_tests,
            _test_tpu_tags,
            # go/keep-sorted end
        ],
    )
    native.test_suite(
        name = name,
        tests = [":" + name + "_rules_testing"],
    )
