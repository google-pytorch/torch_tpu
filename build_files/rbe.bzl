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

"""OSS RBE worker pool routing and test environment helpers."""

# TODO: b/567928058 - Move this file under oss/ and leave a google3 stub that
# loads it, since the RBE pools only exist in OSS.

load("//build_files:tpu_tags.bzl", "required_tpu_chip_count")

visibility(["//..."])

# The values of `//:_rbe_region`, which oss/BUILD.bazel loads from here.
RBE_REGIONS = (
    "asia-southeast1",
    "us-central1",
    "us-east1",
    "us-west1",
)

# (TPU generation, chip count) -> RBE region -> OSS RBE pool, and
# (TPU generation, chip count) -> test env.
# TODO: b/567928058 - Add v6e, v7x and 8-chip pools as they come online.
_RBE_TPU_POOLS = {
    ("v5", 1): {
        "asia-southeast1": "ci_tpu_v5_asia_se1_rbe",
        "us-central1": "ci_tpu_v5_central1_rbe",
        "us-east1": "ci_tpu_v5_east1_rbe",
        "us-west1": "ci_tpu_v5_full_rbe",
    },
    ("v5", 4): {
        "us-central1": "ci_tpu_v5_4chip_central1_rbe",
        "us-west1": "ci_tpu_v5_4chip_west1_rbe",
    },
}

def _rbe_tpu_env(accelerator_type):
    return {
        "TPU_ACCELERATOR_TYPE": accelerator_type,
        "TPU_SKIP_MDS_QUERY": "1",
        "TPU_WORKER_HOSTNAMES": "127.0.0.1",
        "TPU_WORKER_ID": "0",
    }

_RBE_TPU_ENV = {
    ("v5", 1): _rbe_tpu_env("v5e-1"),
    ("v5", 4): _rbe_tpu_env("v5e-4"),
}

# Max shards one test runs on RBE, per pool: half the pool's VM count, so two
# such tests can run side by side. Both 4-chip pools target 8 VMs (worker pool
# sizes in the rbe-tpu-oss project).
_RBE_TPU_POOL_MAX_SHARDS = {
    ("v5", 4): 4,
}

# Multi-chip tags whose hardware has no RBE worker pool even when
# tpu_generation is "v5" (e.g. v5p-4 stays on the self-hosted runner).
# A denylist, not an allowlist of accelerator tags: an allowlist would also
# reroute single-chip tests. Single-chip v5p tests are tagged
# fails-on-tpu-v5, so they never get tpu_generation "v5".
_NO_RBE_POOL_TAG_PREFIXES = (
    "requires-tpu-v5p:",
    "requires-tpu-v6e:",
    "requires-tpu-v7x:",
)

# us-west1 is the default so its action keys, and its remote cache, don't change.
DEFAULT_RBE_REGION = "us-west1"

# Single-GPU NVIDIA L4 worker pool in ml-oss-rbe-general.
_RBE_GPU_POOL = "linux-l4-gpu-pool"

def _pool_table_errors(pools, regions, required_tables, optional_tables = ()):
    """Returns why `pools` and the tables keyed like it disagree, if they do.

    Args:
        pools: A dict like _RBE_TPU_POOLS.
        regions: The valid RBE regions.
        required_tables: Dicts whose keys must match `pools` exactly.
        optional_tables: Dicts whose keys must be a subset of `pools`.

    Returns:
        A list of error messages, empty if everything matches.
    """
    errors = []
    for key, pools_by_region in pools.items():
        for region in pools_by_region:
            if region not in regions:
                errors.append("RBE pool %r region %r is not in RBE_REGIONS." % (key, region))
    for table in required_tables:
        for key in pools:
            if key not in table:
                errors.append("RBE pool %r is missing an entry in a required pool table." % (key,))
    for table in list(required_tables) + list(optional_tables):
        for key in table:
            if key not in pools:
                errors.append("RBE pool key %r is not in _RBE_TPU_POOLS." % (key,))
    return errors

def _check_pool_tables():
    errors = _pool_table_errors(
        _RBE_TPU_POOLS,
        RBE_REGIONS,
        required_tables = [_RBE_TPU_ENV],
        optional_tables = [_RBE_TPU_POOL_MAX_SHARDS],
    )
    if errors:
        fail("\n".join(errors))

# Catches typos such as ("v5e", 4) and pools missing _RBE_TPU_ENV entries.
_check_pool_tables()

def _rbe_region_condition(region):
    if region == DEFAULT_RBE_REGION:
        return "//conditions:default"
    return "//:rbe_" + region.replace("-", "_")

def _rbe_tpu_pool_key(tags, tpu_generation):
    """Returns the test's key into _RBE_TPU_POOLS, or None if no TPU pool can run it."""
    if tpu_generation == None or "no-remote-exec" in tags:
        return None
    for tag in tags:
        if tag.startswith(_NO_RBE_POOL_TAG_PREFIXES):
            return None
    key = (tpu_generation, required_tpu_chip_count(tags))
    return key if key in _RBE_TPU_POOLS else None

def _is_gpu_test(tags):
    return any([t == "requires-gpu" or t.startswith("requires-gpu-") for t in tags])

def _has_rbe_gpu_pool(tags):
    """Returns True if the test is a single-GPU test that can run on the L4 RBE pool."""
    return (
        "no-remote-exec" not in tags and
        "requires-gpu-sm90" in tags and
        not any([t.startswith("requires-gpu-") and ":" in t for t in tags])
    )

def has_rbe_pool(tags, tpu_generation):
    """Returns whether some region has an RBE pool that can run the test.

    CPU tests run on the default CPU pool. TPU tests need an RBE TPU pool for
    their hardware. Single-GPU tests run on the ml-oss-rbe-general L4 pool.
    no-remote-exec tests always run locally. Callers must not send a test to a
    region without its pool (see ci_rbe_presubmit).

    Args:
        tags: The list of tags on the test target.
        tpu_generation: The TPU generation string (e.g. "v5"), or None for a
            test that doesn't need a TPU.

    Returns:
        True if an RBE pool can run the test.
    """
    if tpu_generation != None:
        return _rbe_tpu_pool_key(tags, tpu_generation) != None
    if _is_gpu_test(tags):
        return _has_rbe_gpu_pool(tags)
    return "no-remote-exec" not in tags

def _rbe_shard_count(raw_shard_count, tags, tpu_generation):
    """Returns `raw_shard_count` capped by `_RBE_TPU_POOL_MAX_SHARDS`, if any."""
    cap = _RBE_TPU_POOL_MAX_SHARDS.get(_rbe_tpu_pool_key(tags, tpu_generation))
    return raw_shard_count if cap == None else min(raw_shard_count, cap)

def select_rbe_shard_count(raw_shard_count, clamped_shard_count, tags, tpu_generation):
    """Picks the shard_count for a test, which may differ on RBE.

    Tests with an RBE pool get raw_shard_count on RBE, capped by
    _RBE_TPU_POOL_MAX_SHARDS for their pool. Local runs, exclusive-if-local
    tests (which OSS Bazel runs serially even on RBE), and tests with no RBE
    pool keep clamped_shard_count.

    Args:
        raw_shard_count: The shard_count the test asked for.
        clamped_shard_count: The shard_count after `_clamp_shard_count`.
        tags: The list of tags on the test target.
        tpu_generation: The TPU generation string (e.g. "v5"), or None.

    Returns:
        clamped_shard_count, or a select of the RBE shard count on RBE and
        clamped_shard_count elsewhere.
    """
    if "exclusive-if-local" in tags or not has_rbe_pool(tags, tpu_generation):
        return clamped_shard_count
    rbe_shard_count = _rbe_shard_count(raw_shard_count, tags, tpu_generation)
    if rbe_shard_count == clamped_shard_count:
        return clamped_shard_count
    return select({
        "//:rbe_test_execution": rbe_shard_count,
        "//conditions:default": clamped_shard_count,
    })

def _rbe_tpu_exec_properties(tags, tpu_generation, region):
    """Returns the exec_properties for a TPU test on RBE in `region`.

    Returns None if there is no pool for the test there. A TPU test with no
    pool gets nothing, so if the RBE filters let one through it fails on the
    CPU pool instead of running on the wrong TPU.
    """
    pool_key = _rbe_tpu_pool_key(tags, tpu_generation)
    if pool_key == None:
        return None
    pool = _RBE_TPU_POOLS[pool_key].get(region)
    if pool == None:
        return None
    exec_properties = {
        "test.Pool": pool,
        "test.dockerPrivileged": "true",  # The TPU is /dev/vfio.
        # TODO: b/567928058 - Try running tests as a non-root user.
        "test.dockerRunAsRoot": "true",
    }
    if "requires-net:external" in tags:
        exec_properties["test.dockerNetwork"] = "standard"
    return exec_properties

def _rbe_gpu_exec_properties(tags):
    """Returns the exec_properties for a single-GPU test on RBE, or None."""
    if not _has_rbe_gpu_pool(tags):
        return None
    exec_properties = {
        "test.Pool": _RBE_GPU_POOL,
        "test.dockerRuntime": "nvidia",
    }
    if "requires-net:external" in tags:
        exec_properties["test.dockerNetwork"] = "standard"
    return exec_properties

def _merge_exec_properties(kwargs, rbe_exec_properties):
    existing_exec_properties = kwargs.get("exec_properties")
    kwargs["exec_properties"] = (
        rbe_exec_properties | existing_exec_properties
    ) if existing_exec_properties else rbe_exec_properties

def add_rbe_exec_properties(kwargs, tags, tpu_generation):
    """Configures OSS RBE pool and accelerator environment for a TPU or GPU test.

    Must only be called for OSS builds, as it references OSS-only config
    settings (`//:rbe_test_execution` and `//:rbe_<region>`).

    Args:
        kwargs: The rule keyword arguments dict to update in-place.
        tags: The list of tags on the test target.
        tpu_generation: The TPU generation string (e.g. "v5"), or None.
    """
    pool_key = _rbe_tpu_pool_key(tags, tpu_generation)
    if pool_key != None:
        rbe_exec_properties = select({
            _rbe_region_condition(region): (
                _rbe_tpu_exec_properties(tags, tpu_generation, region) or {}
            )
            for region in RBE_REGIONS
        })
        _merge_exec_properties(kwargs, rbe_exec_properties)
        rbe_env = _RBE_TPU_ENV.get(pool_key)
        if rbe_env:
            rbe_env_select = select({
                "//:rbe_test_execution": rbe_env,
                "//conditions:default": {},
            })
            existing_env = kwargs.get("env")
            kwargs["env"] = (rbe_env_select | existing_env) if existing_env else rbe_env_select
        return

    gpu_exec_properties = _rbe_gpu_exec_properties(tags)
    if gpu_exec_properties != None:
        rbe_exec_properties = select({
            "//:rbe_test_execution": gpu_exec_properties,
            "//conditions:default": {},
        })
        _merge_exec_properties(kwargs, rbe_exec_properties)

pool_table_errors_for_testing = _pool_table_errors
rbe_gpu_exec_properties_for_testing = _rbe_gpu_exec_properties
rbe_shard_count_for_testing = _rbe_shard_count
rbe_tpu_exec_properties_for_testing = _rbe_tpu_exec_properties
