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

"""Deterministic ordering seeds and parameterized sharding for perflab runs."""

from collections.abc import Callable, Mapping, Sequence
import enum
import hashlib
import os
from typing import TypeVar

_MAX_ABSLTEST_SEED = 4294967295
_T = TypeVar("_T")


def stable_shard_hash(name: str) -> int:
  """Returns a hash of `name` that never changes across commits or processes."""
  digest = hashlib.sha256(name.encode("utf-8")).digest()
  return int.from_bytes(digest[:8], "big")


def seed_to_int(seed: str) -> int:
  """Converts an arbitrary seed string into a valid positive 32-bit seed."""
  cleaned = seed.strip()
  if not cleaned or cleaned == "0":
    return 0
  if cleaned.isascii() and cleaned.isdigit():
    value = int(cleaned)
    if 1 <= value <= _MAX_ABSLTEST_SEED:
      return value
  digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()
  return 1 + (int(digest, 16) % _MAX_ABSLTEST_SEED)


class ShardingStrategy(enum.Enum):
  """How planned benchmark cases are partitioned across test shards."""

  # Single-device default: hash each `test_benchmark_<case_name>` with SHA-256
  # before dropping skipped cases so auto-bisect keeps every default case in
  # the same shard across commits, while dealing sorted batch-sweep groups
  # round-robin so every group stays together on one shard.
  HASH_PRE_SKIP = "hash_pre_skip"
  # Distributed default: deal runnable cases round-robin after dropping skipped
  # cases so shards receive balanced runnable work.
  ROUND_ROBIN_POST_SKIP = "round_robin_post_skip"


def read_shard_env(env: Mapping[str, str]) -> tuple[int, int]:
  """Returns `(shard_index, total_shards)` parsed from test sharding variables."""
  total_shards = int(env.get("TEST_TOTAL_SHARDS", "1"))
  shard_index = int(env.get("TEST_SHARD_INDEX", "0"))
  if total_shards < 1 or not 0 <= shard_index < total_shards:
    raise ValueError(  # RAW_RAISE_OK=benchmark
        f"TEST_SHARD_INDEX={shard_index} is out of range for"
        f" TEST_TOTAL_SHARDS={total_shards}."
    )
  return shard_index, total_shards


def touch_shard_status_file(env: Mapping[str, str]) -> None:
  """Touches `TEST_SHARD_STATUS_FILE` when set to advertise sharding support."""
  status_file = env.get("TEST_SHARD_STATUS_FILE", "")
  if not status_file:
    return
  parent = os.path.dirname(status_file)
  if parent:
    os.makedirs(parent, exist_ok=True)
  with open(status_file, "a", encoding="utf-8"):
    pass


def resolve_order_seed(env: Mapping[str, str]) -> str:
  """Resolves the hash-ordering seed without mutating `env`."""
  seed = env.get("TORCH_TPU_BENCHMARK_ORDER_SEED", "").strip()
  if seed:
    return seed
  fallback = env.get("TEST_RANDOMIZE_ORDERING_SEED", "").strip()
  if fallback and fallback not in ("0", "random"):
    return fallback
  return ""


def resolve_randomize_seed(
    env: Mapping[str, str], *, flag_seed: str = ""
) -> int:
  """Normalizes an arbitrary string ordering seed into a 32-bit integer.

  Reads `TEST_RANDOMIZE_ORDERING_SEED`, then `TORCH_TPU_BENCHMARK_ORDER_SEED`,
  then `flag_seed` without mutating `env` or global flags. Returns `0` when
  randomization is disabled or set to `'random'`.
  """
  raw_seed = env.get("TEST_RANDOMIZE_ORDERING_SEED", "").strip()
  if not raw_seed:
    raw_seed = env.get("TORCH_TPU_BENCHMARK_ORDER_SEED", "").strip()
  if not raw_seed and flag_seed:
    raw_seed = flag_seed.strip()
  if not raw_seed or raw_seed in ("0", "random"):
    return 0
  return seed_to_int(raw_seed)


def shard_items(
    items: Sequence[_T],
    *,
    shard_index: int,
    total_shards: int,
    strategy: ShardingStrategy,
    test_name_fn: Callable[[_T], str],
    sweep_group_fn: Callable[[_T], str | None],
) -> list[_T]:
  """Returns the subset of `items` assigned to `shard_index`, in order."""
  if total_shards < 1 or not 0 <= shard_index < total_shards:
    raise ValueError(  # RAW_RAISE_OK=benchmark
        f"shard_index={shard_index} is out of range for"
        f" total_shards={total_shards}."
    )
  if not items:
    return []
  if total_shards == 1:
    return list(items)
  if strategy is ShardingStrategy.ROUND_ROBIN_POST_SKIP:
    return list(items[shard_index::total_shards])

  sweep_groups = sorted(
      {group for item in items if (group := sweep_group_fn(item)) is not None}
  )
  group_buckets = {
      group: i % total_shards for i, group in enumerate(sweep_groups)
  }

  def _bucket_of(item: _T) -> int:
    group = sweep_group_fn(item)
    if group is not None:
      return group_buckets[group]
    return stable_shard_hash(test_name_fn(item)) % total_shards

  return [item for item in items if _bucket_of(item) == shard_index]
