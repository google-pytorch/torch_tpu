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

"""Resolver and container runner for manual vllm-torchtpu GitHub Actions runs.

Supports three subcommands:
  - resolve: Expands benchmark names/collections from ci/vllm_benchmarks.json
    (or ad-hoc config:/custom_script overrides), validates all workflow inputs,
    and emits a GitHub Actions dynamic matrix.
  - pin-image: Pins the validated vllm-torchtpu image to the registry digest
    resolved in the resolve job, so every matrix job runs the same image.
  - run: Executes one benchmark spec inside a vllm-torchtpu container on a TPU
    runner, supporting single-arm runs and colocated single-host A/B runs with
    runtime torch_tpu wheel overlays and Markdown summary generation.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import dataclasses
import importlib.metadata
import json
import os
import pathlib
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import tarfile
from typing import Any, Final, TypedDict

ALLOWED_RUNNERS: Final[frozenset[str]] = frozenset({
    "linux-x86-tpu7x-56-1tpu",
    "linux-x86-tpu7x-224-4tpu",
})

DEFAULT_VLLM_IMAGE: Final[str] = "docker.io/vllm/vllm-torchtpu:nightly"

# OCI image path component: lowercase alphanumerics joined by single `.`/`_`,
# double `__`, or runs of `-` (so `..` and empty components never match).
_IMAGE_PATH_COMPONENT: Final[str] = r"[a-z0-9]+(?:(?:[._]|__|-+)[a-z0-9]+)*"
_IMAGE_TAG: Final[str] = r":[A-Za-z0-9_][A-Za-z0-9._-]{0,127}"
_IMAGE_DIGEST: Final[str] = r"@sha256:[0-9a-f]{64}"
# The repository must be exactly docker.io/vllm/vllm-torchtpu (no sibling repos
# such as vllm-torchtpu-other) or live under ml-oss-artifacts-published, and it
# must be followed by an explicit tag and/or a sha256 digest.
ALLOWED_IMAGE_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?P<repo>docker\.io/vllm/vllm-torchtpu"
    r"|us-docker\.pkg\.dev/ml-oss-artifacts-published"
    rf"(?:/{_IMAGE_PATH_COMPONENT})+)"
    rf"(?:(?P<tag>{_IMAGE_TAG})(?P<tag_digest>{_IMAGE_DIGEST})?"
    rf"|(?P<digest>{_IMAGE_DIGEST}))$"
)
IMAGE_DIGEST_RE: Final[re.Pattern[str]] = re.compile(r"^sha256:[0-9a-f]{64}$")

# Only wheels published by TorchTPU CI (build-wheel uploads) or release
# staging may be installed on the self-hosted TPU runners.
ALLOWED_WHEEL_URI_PREFIXES: Final[tuple[str, ...]] = (
    "gs://torch-tpu-ci-transient/artifacts/",
    "gs://torch-tpu-release-artifacts/",
)
# Characters that `gcloud storage` expands as wildcards.
GCS_WILDCARD_CHARS: Final[frozenset[str]] = frozenset("*?[]")
WHEEL_BASENAME_RE: Final[re.Pattern[str]] = re.compile(
    r"^torch_tpu-[A-Za-z0-9_.+-]+\.whl$"
)

SAFE_REL_PATH_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9._/-]+$")
SAFE_ENV_KEY_RE: Final[re.Pattern[str]] = re.compile(
    r"^[A-Za-z_][A-Za-z0-9_]*$"
)
# Benchmark env overrides (catalog `env` and `extra_env_json`) are restricted to
# benchmark/vLLM/TPU/XLA knobs so they cannot inject interpreter or loader
# hooks (BASH_ENV, SHELLOPTS/PS4, LD_PRELOAD, PATH, PYTHONPATH, proxies,
# credentials) into the benchmark process on self-hosted runners.
ALLOWED_ENV_PREFIXES: Final[tuple[str, ...]] = (
    "BENCHMARK_",
    "VLLM_",
    "XLA_",
    "LIBTPU_",
    "TPU_",
    "TORCH_TPU_",
)
ALLOWED_ENV_NAMES: Final[frozenset[str]] = frozenset({
    "CAPTURE_PROFILE",
    "CONCS",
    "EXTRA_SERVE_ARGS",
    "RESULT_DIR",
    "WORKLOADS",
})
# Variables that execute_benchmark_run() sets itself; overrides are rejected.
RUNNER_MANAGED_ENV: Final[frozenset[str]] = frozenset({
    "HF_HOME",
    "HF_HUB_CACHE",
    "RESULTS_DIR",
    "TMPDIR",
    "TORCHINDUCTOR_CACHE_DIR",
    "VLLM_CACHE_ROOT",
    "XDG_CACHE_HOME",
})

DEFAULT_SHM_CACHE_LINK: Final[pathlib.Path] = pathlib.Path(
    "/dev/shm/torch_tpu_cache"
)
DEFAULT_LIBTPU_LOCK_DIR: Final[pathlib.Path] = pathlib.Path("/tmp")
TIMESTAMP_SUFFIX_RE: Final[re.Pattern[str]] = re.compile(
    r"_(?:\d{4}-\d{4}|\d{8}-\d{6})$"
)
# Runs of characters that are unsafe in artifact names and matrix entry names.
UNSAFE_NAME_CHARS_RE: Final[re.Pattern[str]] = re.compile(r"[^A-Za-z0-9._-]+")
PULL_REQUEST_REF_RE: Final[re.Pattern[str]] = re.compile(r"^(?:refs/)?pull/")
# Round result directories are named `<arm>_r<round>`.
ROUND_SUFFIX_RE: Final[re.Pattern[str]] = re.compile(r"_r\d+$")


def sanitize_name(name: str) -> str:
  """Replaces runs of unsafe characters in `name` with `-`."""
  return UNSAFE_NAME_CHARS_RE.sub("-", name)


class CatalogBenchmark(TypedDict):
  """A load_catalog()-normalized benchmark entry (defaults filled in)."""

  runner: str
  script: str
  args: list[str]
  env: dict[str, str]
  result_filename_regex: str
  timeout_minutes: int


class Catalog(TypedDict):
  """The validated ci/vllm_benchmarks.json catalog."""

  default_runner: str
  default_script: str
  default_result_filename_regex: str
  default_timeout_minutes: int
  collections: dict[str, list[str]]
  benchmarks: dict[str, CatalogBenchmark]


class BenchmarkSpec(TypedDict):
  """The `spec_json` payload passed from the resolve job to `run`."""

  name: str
  runner: str
  script: str
  args: list[str]
  env: dict[str, str]
  result_filename_regex: str
  timeout_minutes: int


class MatrixItem(TypedDict):
  """One `strategy.matrix.benchmark` item of the run_vllm_benchmark job."""

  name: str
  artifact_name: str
  runner: str
  timeout_minutes: int
  spec_json: str


class ResolvedMatrix(TypedDict):
  """Output of the resolve subcommand, written to $GITHUB_OUTPUT."""

  matrix: dict[str, list[MatrixItem]]
  ab_mode: bool
  vllm_image: str
  vllm_ref: str
  repeats: int
  need_exp_wheel_build: bool
  need_base_wheel_build: bool
  exp_wheel: str
  base_wheel: str
  baseline_ref: str


SUMMARY_METRICS: Final[tuple[tuple[str, str, str], ...]] = (
    ("output_throughput", "Output tok/s", "higher"),
    ("total_token_throughput", "Total tok/s", "higher"),
    ("request_throughput", "Req/s", "higher"),
    ("median_ttft_ms", "Med TTFT (ms)", "lower"),
    ("median_tpot_ms", "Med TPOT (ms)", "lower"),
    ("p99_itl_ms", "P99 ITL (ms)", "lower"),
    ("completed", "Completed", "higher"),
)


@dataclasses.dataclass(frozen=True)
class ResolveInputs:
  """Raw workflow_dispatch inputs for expanding the benchmark matrix.

  resolve_matrix() validates every field.

  Attributes:
    benchmarks: Comma-separated catalog benchmark names, `collection:<name>` (or
      bare collection names), and `config:<name>` vllm-torchtpu configs. Ignored
      when `custom_script` is set.
    custom_script: Optional script path inside vllm-torchtpu; must start with
      `scripts/`. Produces a single `custom-<stem>` entry.
    custom_args: Shell-quoted args appended to every entry's script args.
    extra_env_json: JSON object of allowlisted env overrides merged on top of
      catalog env.
    runner_override: TPU runner label for every entry; "" or "default" keeps
      each entry's catalog runner.
    vllm_image: Allowlisted vllm-torchtpu image with an explicit tag and/or
      sha256 digest.
    vllm_ref: Optional vllm-torchtpu branch, tag, or commit SHA (no pull-request
      refs); "" uses the scripts bundled in the image.
    repeats: Rounds per arm, between 1 and 5.
    baseline_ref: Optional baseline torch_tpu ref; enables A/B mode.
    torch_tpu_wheel: Experiment wheel ("container" or a trusted gs:// wheel); ""
      builds the experiment ref.
    baseline_torch_tpu_wheel: Baseline wheel ("container" or a trusted gs://
      wheel); enables A/B mode and skips building `baseline_ref`.
  """

  benchmarks: str = "collection:smoke"
  custom_script: str = ""
  custom_args: str = ""
  extra_env_json: str = "{}"
  runner_override: str = ""
  vllm_image: str = DEFAULT_VLLM_IMAGE
  vllm_ref: str = ""
  repeats: int = 1
  baseline_ref: str = ""
  torch_tpu_wheel: str = ""
  baseline_torch_tpu_wheel: str = ""


@dataclasses.dataclass(frozen=True)
class BenchmarkEntry:
  """One resolved benchmark job entry for the GitHub Actions matrix.

  Attributes:
    name: Benchmark name (catalog key, config name, or `custom-<stem>`).
    runner: TPU runner label from ALLOWED_RUNNERS.
    script: Script path relative to the vllm-torchtpu checkout, under
      `scripts/`.
    args: Script arguments; `{results_dir}` is replaced per round.
    env: Allowlisted env overrides; `{results_dir}` is replaced per round.
    result_filename_regex: Regex (full match) selecting measured result JSON
      file names in a round's results dir.
    timeout_minutes: Job timeout for this entry, positive.
  """

  name: str
  runner: str
  script: str
  args: tuple[str, ...]
  env: Mapping[str, str]
  result_filename_regex: str
  timeout_minutes: int

  def to_spec(self) -> BenchmarkSpec:
    """Returns the JSON-serializable spec consumed by the `run` subcommand."""
    return {
        "name": self.name,
        "runner": self.runner,
        "script": self.script,
        "args": list(self.args),
        "env": dict(self.env),
        "result_filename_regex": self.result_filename_regex,
        "timeout_minutes": self.timeout_minutes,
    }

  def to_matrix_dict(self) -> MatrixItem:
    """Serializes the entry into a matrix item JSON object."""
    artifact_name = sanitize_name(self.name).strip("-")
    return {
        "name": self.name,
        "artifact_name": artifact_name or "benchmark",
        "runner": self.runner,
        "timeout_minutes": self.timeout_minutes,
        "spec_json": json.dumps(self.to_spec(), sort_keys=True),
    }

  @classmethod
  def from_spec_dict(cls, data: Mapping[str, Any]) -> BenchmarkEntry:
    """Reconstructs a BenchmarkEntry from an untrusted parsed spec_json."""
    return cls(
        name=str(data["name"]),
        runner=str(data["runner"]),
        script=str(data["script"]),
        args=tuple(str(a) for a in data.get("args", [])),
        env={str(k): str(v) for k, v in data.get("env", {}).items()},
        result_filename_regex=str(data["result_filename_regex"]),
        timeout_minutes=int(data["timeout_minutes"]),
    )


@dataclasses.dataclass(frozen=True)
class RunContext:
  """Runtime settings for executing one benchmark matrix entry.

  Attributes:
    spec: The benchmark entry to run.
    arms: `(arm_name, wheel_spec)` pairs run in order every round, where
      `wheel_spec` is "container" or a trusted gs:// wheel. One arm
      (`experiment`) for single-arm runs; `(baseline, experiment)` for A/B.
    arm_descriptions: Arm name to human-readable description for the report.
    repeats: Number of rounds; each round runs every arm once.
    vllm_dir: vllm-torchtpu checkout containing `scripts/`.
    work_dir: Per-run scratch dir for caches, wheels, and results.
    image: vllm-torchtpu image, for the report only.
    summary_file: File the Markdown report is appended to (e.g.
      $GITHUB_STEP_SUMMARY); None skips it. The report is always written to
      `<work_dir>/results/summary.md`.
    shm_cache_link: Path symlinked to the per-run torch_tpu cache; defaults to
      /dev/shm/torch_tpu_cache. Tests point it into a temp dir.
    libtpu_lock_dir: Dir whose `libtpu_lockfile*` files are removed between
      arms; defaults to /tmp. Tests point it into a temp dir.
  """

  spec: BenchmarkEntry
  arms: tuple[tuple[str, str], ...]
  arm_descriptions: Mapping[str, str]
  repeats: int
  vllm_dir: pathlib.Path
  work_dir: pathlib.Path
  image: str
  summary_file: pathlib.Path | None = None
  shm_cache_link: pathlib.Path = DEFAULT_SHM_CACHE_LINK
  libtpu_lock_dir: pathlib.Path = DEFAULT_LIBTPU_LOCK_DIR


def _reject_newlines(label: str, value: str) -> None:
  if "\n" in value or "\r" in value:
    raise ValueError(f"{label} must be a single line (no newlines allowed).")


def validate_wheel_input(label: str, value: str) -> str:
  """Validates a wheel input as empty, 'container', or a trusted gs:// wheel.

  Spaces are allowed because build-wheel embeds `${{ github.workflow }}` in the
  uploaded object path and the URI is always passed as a single argv element.

  Args:
    label: Input name used in error messages.
    value: Raw input value.

  Returns:
    The stripped value.

  Raises:
    ValueError: If the value is not empty, "container", or a single
      `torch_tpu-*.whl` object under ALLOWED_WHEEL_URI_PREFIXES.
  """
  _reject_newlines(label, value)
  stripped = value.strip()
  if not stripped or stripped == "container":
    return stripped
  if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in stripped):
    raise ValueError(
        f"{label} must not contain control characters (got {value!r})."
    )
  if not stripped.startswith("gs://"):
    raise ValueError(
        f'{label} must be a gs:// URI or "container" (got {value!r}).'
    )
  if not stripped.startswith(ALLOWED_WHEEL_URI_PREFIXES):
    raise ValueError(
        f"{label} must be under one of {list(ALLOWED_WHEEL_URI_PREFIXES)} "
        f"(got {value!r})."
    )
  if any(ch in GCS_WILDCARD_CHARS for ch in stripped):
    raise ValueError(
        f"{label} must not contain gcloud wildcard characters (got {value!r})."
    )
  segments = stripped.removeprefix("gs://").split("/")
  if any(seg in (".", "..") for seg in segments):
    raise ValueError(
        f"{label} must not contain '.' or '..' segments (got {value!r})."
    )
  if not WHEEL_BASENAME_RE.fullmatch(segments[-1]):
    raise ValueError(
        f"{label} must name a single torch_tpu-*.whl file (got {value!r})."
    )
  return stripped


def validate_image(image: str) -> re.Match[str]:
  """Validates a vllm-torchtpu container image reference against the allowlist.

  Args:
    image: Image reference (`<repo>:<tag>`, `<repo>@sha256:<hex>`, or both).

  Returns:
    The ALLOWED_IMAGE_RE match.

  Raises:
    ValueError: If the image is not an allowed repository with an explicit tag
      and/or digest.
  """
  _reject_newlines("vllm_image", image)
  match = ALLOWED_IMAGE_RE.fullmatch(image.strip())
  if match is None or ".." in image:
    raise ValueError(
        f"vllm_image {image!r} is not in an allowed registry "
        "(docker.io/vllm/vllm-torchtpu or "
        "us-docker.pkg.dev/ml-oss-artifacts-published/) with an explicit "
        ":<tag> and/or @sha256:<digest>."
    )
  return match


def pin_image_digest(image: str, digest: str) -> str:
  """Returns `image` pinned to the immutable `digest` resolved for its tag.

  Args:
    image: Allowlisted image reference, as accepted by validate_image().
    digest: The registry digest (`sha256:<64 hex>`) of `image`.

  Returns:
    `<repo>[:<tag>]@<digest>`, which every matrix job pulls identically.

  Raises:
    ValueError: If the image or digest is invalid, or `image` already pins a
      different digest.
  """
  match = validate_image(image)
  cleaned = digest.strip()
  if not IMAGE_DIGEST_RE.fullmatch(cleaned):
    raise ValueError(
        f"Resolved digest for {image!r} must be sha256:<64 hex> "
        f"(got {digest!r})."
    )
  existing = match.group("tag_digest") or match.group("digest") or ""
  existing_digest = existing.removeprefix("@")
  if existing_digest and existing_digest != cleaned:
    raise ValueError(
        f"vllm_image {image!r} pins {existing_digest} but the registry "
        f"resolved {cleaned}."
    )
  repo = match.group("repo")
  tag = match.group("tag") or ""
  return f"{repo}{tag}@{cleaned}"


def validate_relative_path(
    label: str, path_str: str, *, required_prefix: str = ""
) -> str:
  """Validates a safe relative path without traversal segments."""
  _reject_newlines(label, path_str)
  cleaned = path_str.strip()
  if (
      not cleaned
      or cleaned.startswith("/")
      or not SAFE_REL_PATH_RE.fullmatch(cleaned)
  ):
    raise ValueError(
        f"{label} must be a safe relative path (got {path_str!r})."
    )
  parts = pathlib.PurePosixPath(cleaned).parts
  if ".." in parts or "." in parts:
    raise ValueError(
        f"{label} must not contain '.' or '..' segments (got {path_str!r})."
    )
  # Reject trailing or doubled slashes, which PurePosixPath silently
  # normalizes away, so directory-like inputs (e.g. "scripts/") fail in the
  # resolve job instead of after wheel builds on the TPU runner.
  if "" in cleaned.split("/"):
    raise ValueError(
        f"{label} must not contain empty segments or a trailing '/' "
        f"(got {path_str!r})."
    )
  if required_prefix and not cleaned.startswith(required_prefix):
    raise ValueError(
        f"{label} must start with {required_prefix!r} (got {path_str!r})."
    )
  return cleaned


def validate_vllm_ref(ref: str) -> str:
  """Validates an optional vllm-torchtpu git ref.

  The workflow resolves the ref to a commit SHA once in the resolve job and
  every matrix job checks out exactly that SHA. Moving pull-request refs are
  rejected because vllm-torchtpu PRs typically come from forks whose authors
  could push new commits after the run was approved; pass the reviewed commit
  SHA instead.

  Args:
    ref: Raw input value (branch, tag, or commit SHA).

  Returns:
    The stripped ref, or "" when unset.

  Raises:
    ValueError: If the ref is malformed or a pull-request ref.
  """
  _reject_newlines("vllm_ref", ref)
  cleaned = ref.strip()
  if not cleaned:
    return ""
  if (
      cleaned.startswith(("-", "+"))
      or ":" in cleaned
      or "*" in cleaned
      or ".." in cleaned
      or any(ch.isspace() for ch in cleaned)
  ):
    raise ValueError(
        f"vllm_ref must be a single git ref or commit SHA (got {ref!r})."
    )
  if PULL_REQUEST_REF_RE.match(cleaned):
    raise ValueError(
        f"vllm_ref cannot be a moving pull-request ref ({ref!r}); pass the "
        "reviewed 40-char commit SHA instead."
    )
  return cleaned


def validate_env_overrides(
    label: str, env: Mapping[Any, Any]
) -> Mapping[str, str]:
  """Validates benchmark env overrides against the safe-variable allowlist.

  Args:
    label: Source of the overrides, used in error messages.
    env: Mapping of env var names to values.

  Returns:
    A validated string-to-string copy of `env`.

  Raises:
    ValueError: If a name is malformed, runner-managed, or not allowlisted, or
      a value is not a single-line string.
  """
  validated: dict[str, str] = {}
  for key, val in env.items():
    if not isinstance(key, str) or not SAFE_ENV_KEY_RE.fullmatch(key):
      raise ValueError(f"{label} contains invalid env var name: {key!r}.")
    if key in RUNNER_MANAGED_ENV:
      raise ValueError(
          f"{label} must not override runner-managed env var {key!r}."
      )
    if key not in ALLOWED_ENV_NAMES and not key.startswith(
        ALLOWED_ENV_PREFIXES
    ):
      raise ValueError(
          f"{label} env var {key!r} is not allowed; use one of "
          f"{sorted(ALLOWED_ENV_NAMES)} or a name starting with "
          f"{list(ALLOWED_ENV_PREFIXES)}."
      )
    if not isinstance(val, str):
      raise ValueError(
          f"{label} value for {key!r} must be a string (got {val!r})."
      )
    _reject_newlines(f"{label}[{key}]", val)
    validated[key] = val
  return validated


def validate_extra_env(raw_json: str) -> Mapping[str, str]:
  """Parses and validates extra_env_json as an allowlisted env map."""
  text = raw_json.strip()
  if not text:
    return {}
  try:
    parsed = json.loads(text)
  except json.JSONDecodeError as exc:
    raise ValueError(f"extra_env_json is not valid JSON: {exc}") from exc
  if not isinstance(parsed, dict):
    raise ValueError("extra_env_json must be a JSON object.")
  return validate_env_overrides("extra_env_json", parsed)


def _positive_int(label: str, value: Any) -> int:
  if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
    raise ValueError(f"{label} must be a positive integer (got {value!r}).")
  return value


def _compile_regex(label: str, value: Any) -> str:
  if not isinstance(value, str) or not value:
    raise ValueError(f"{label} must be a non-empty regex string.")
  try:
    re.compile(value)
  except re.error as exc:
    raise ValueError(f"{label} is not a valid regex: {exc}") from exc
  return value


def load_catalog(catalog_path: pathlib.Path) -> Catalog:
  """Loads and validates the vllm_benchmarks.json catalog schema.

  Benchmark entries may omit `runner`, `script`, `result_filename_regex`, and
  `timeout_minutes`; the returned catalog fills them in from the catalog-level
  `default_*` values so every returned entry is complete.

  Args:
    catalog_path: Path to the JSON catalog.

  Returns:
    The validated catalog with normalized benchmark entries.

  Raises:
    ValueError: If the catalog does not match the schema.
  """
  data = json.loads(catalog_path.read_text(encoding="utf-8"))
  if not isinstance(data, dict):
    raise ValueError("Catalog root must be a JSON object.")
  benchmarks = data.get("benchmarks")
  collections = data.get("collections")
  if not isinstance(benchmarks, dict) or not benchmarks:
    raise ValueError("Catalog must define a non-empty 'benchmarks' mapping.")
  if not isinstance(collections, dict):
    raise ValueError("Catalog must define a 'collections' mapping.")

  default_runner = str(data.get("default_runner", ""))
  if default_runner not in ALLOWED_RUNNERS:
    raise ValueError(f"Invalid catalog default_runner: {default_runner!r}.")
  default_script = validate_relative_path(
      "default_script",
      str(data.get("default_script", "")),
      required_prefix="scripts/",
  )
  default_regex = _compile_regex(
      "default_result_filename_regex",
      data.get("default_result_filename_regex"),
  )
  default_timeout = _positive_int(
      "default_timeout_minutes", data.get("default_timeout_minutes")
  )

  normalized: dict[str, CatalogBenchmark] = {}
  for name, entry in benchmarks.items():
    if not isinstance(entry, dict):
      raise ValueError(f"Benchmark {name!r} must be a JSON object.")
    runner = str(entry.get("runner", default_runner))
    if runner not in ALLOWED_RUNNERS:
      raise ValueError(f"Benchmark {name!r} uses unknown runner {runner!r}.")
    script = validate_relative_path(
        f"benchmarks[{name}].script",
        str(entry.get("script", default_script)),
        required_prefix="scripts/",
    )
    args = entry.get("args", [])
    if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
      raise ValueError(f"Benchmark {name!r} args must be a list of strings.")
    env = entry.get("env", {})
    if not isinstance(env, dict):
      raise ValueError(
          f"Benchmark {name!r} env must be a string-to-string mapping."
      )
    env = validate_env_overrides(f"benchmarks[{name}].env", env)
    regex = _compile_regex(
        f"benchmarks[{name}].result_filename_regex",
        entry.get("result_filename_regex", default_regex),
    )
    timeout = _positive_int(
        f"benchmarks[{name}].timeout_minutes",
        entry.get("timeout_minutes", default_timeout),
    )
    normalized[str(name)] = {
        "runner": runner,
        "script": script,
        "args": list(args),
        "env": dict(env),
        "result_filename_regex": regex,
        "timeout_minutes": timeout,
    }

  normalized_collections: dict[str, list[str]] = {}
  for coll_name, members in collections.items():
    if not isinstance(members, list) or not members:
      raise ValueError(f"Collection {coll_name!r} must be a non-empty list.")
    for member in members:
      if not isinstance(member, str) or member not in normalized:
        raise ValueError(
            f"Collection {coll_name!r} references unknown benchmark {member!r}."
        )
    normalized_collections[str(coll_name)] = [str(m) for m in members]
  return {
      "default_runner": default_runner,
      "default_script": default_script,
      "default_result_filename_regex": default_regex,
      "default_timeout_minutes": default_timeout,
      "collections": normalized_collections,
      "benchmarks": normalized,
  }


def _build_entry_from_catalog(
    name: str,
    raw: CatalogBenchmark,
    *,
    extra_args: Sequence[str],
    extra_env: Mapping[str, str],
    runner_override: str,
) -> BenchmarkEntry:
  """Builds a matrix entry from a load_catalog()-normalized benchmark entry."""
  merged_env = dict(raw["env"])
  merged_env.update(extra_env)
  merged_args = tuple(raw["args"]) + tuple(extra_args)
  return BenchmarkEntry(
      name=name,
      runner=runner_override or raw["runner"],
      script=raw["script"],
      args=merged_args,
      env=merged_env,
      result_filename_regex=raw["result_filename_regex"],
      timeout_minutes=raw["timeout_minutes"],
  )


def resolve_matrix(catalog: Catalog, inputs: ResolveInputs) -> ResolvedMatrix:
  """Resolves workflow inputs into a validated matrix and run flags.

  The returned wheel and baseline_ref values are normalized (stripped), and the
  workflow uses them instead of the raw inputs so every job agrees on whether
  a wheel was supplied.

  Args:
    catalog: Catalog returned by load_catalog().
    inputs: Raw workflow_dispatch inputs.

  Returns:
    The matrix and run flags written to $GITHUB_OUTPUT.

  Raises:
    ValueError: If any input is invalid.
  """
  _reject_newlines("benchmarks", inputs.benchmarks)
  _reject_newlines("custom_args", inputs.custom_args)
  _reject_newlines("baseline_ref", inputs.baseline_ref)

  vllm_image = inputs.vllm_image.strip()
  validate_image(vllm_image)
  vllm_ref = validate_vllm_ref(inputs.vllm_ref)

  if not 1 <= inputs.repeats <= 5:
    raise ValueError(f"repeats must be between 1 and 5 (got {inputs.repeats}).")

  runner_override = inputs.runner_override.strip()
  if runner_override == "default":
    runner_override = ""
  if runner_override and runner_override not in ALLOWED_RUNNERS:
    raise ValueError(
        f"runner_override {runner_override!r} not in {sorted(ALLOWED_RUNNERS)}."
    )

  exp_wheel = validate_wheel_input("torch_tpu_wheel", inputs.torch_tpu_wheel)
  base_wheel = validate_wheel_input(
      "baseline_torch_tpu_wheel", inputs.baseline_torch_tpu_wheel
  )
  baseline_ref = inputs.baseline_ref.strip()
  if base_wheel and exp_wheel and base_wheel == exp_wheel:
    raise ValueError(
        "baseline_torch_tpu_wheel and torch_tpu_wheel must differ for A/B "
        f"(both set to {exp_wheel!r})."
    )

  extra_env = validate_extra_env(inputs.extra_env_json)
  extra_args = (
      tuple(shlex.split(inputs.custom_args))
      if inputs.custom_args.strip()
      else ()
  )

  entries: list[BenchmarkEntry] = []
  if inputs.custom_script.strip():
    script_path = validate_relative_path(
        "custom_script", inputs.custom_script, required_prefix="scripts/"
    )
    stem = pathlib.PurePosixPath(script_path).stem
    safe_stem = sanitize_name(stem)
    entry_name = f"custom-{safe_stem}"
    entries.append(
        BenchmarkEntry(
            name=entry_name,
            runner=runner_override or catalog["default_runner"],
            script=script_path,
            args=extra_args,
            env=extra_env,
            result_filename_regex=catalog["default_result_filename_regex"],
            timeout_minutes=catalog["default_timeout_minutes"],
        )
    )
  else:
    raw_tokens = [tok.strip() for tok in inputs.benchmarks.split(",")]
    if not inputs.benchmarks.strip() or any(not tok for tok in raw_tokens):
      raise ValueError(
          "benchmarks must be a non-empty comma-separated list of catalog "
          "names, collection:<name>, or config:<name> (or set custom_script)."
      )
    catalog_benchmarks = catalog["benchmarks"]
    catalog_collections = catalog["collections"]
    seen_names: set[str] = set()

    for token in raw_tokens:
      if token.startswith("collection:"):
        coll_name = token.removeprefix("collection:")
        if coll_name not in catalog_collections:
          avail = ", ".join(sorted(catalog_collections))
          raise ValueError(
              f"Unknown collection {coll_name!r}. Available: {avail}."
          )
        for member in catalog_collections[coll_name]:
          if member not in seen_names:
            seen_names.add(member)
            entries.append(
                _build_entry_from_catalog(
                    member,
                    catalog_benchmarks[member],
                    extra_args=extra_args,
                    extra_env=extra_env,
                    runner_override=runner_override,
                )
            )
      elif token.startswith("config:"):
        cfg_name = validate_relative_path(
            "config", token.removeprefix("config:")
        )
        if cfg_name not in seen_names:
          seen_names.add(cfg_name)
          base_env = {"BENCHMARK_WARMUP_RUNS": "1"}
          base_env.update(extra_env)
          entries.append(
              BenchmarkEntry(
                  name=cfg_name,
                  runner=runner_override or catalog["default_runner"],
                  script=catalog["default_script"],
                  args=(
                      "--config",
                      cfg_name,
                      "--results-dir",
                      "{results_dir}",
                  )
                  + extra_args,
                  env=base_env,
                  result_filename_regex=catalog[
                      "default_result_filename_regex"
                  ],
                  timeout_minutes=catalog["default_timeout_minutes"],
              )
          )
      elif token in catalog_benchmarks:
        if token not in seen_names:
          seen_names.add(token)
          entries.append(
              _build_entry_from_catalog(
                  token,
                  catalog_benchmarks[token],
                  extra_args=extra_args,
                  extra_env=extra_env,
                  runner_override=runner_override,
              )
          )
      elif token in catalog_collections:
        for member in catalog_collections[token]:
          if member not in seen_names:
            seen_names.add(member)
            entries.append(
                _build_entry_from_catalog(
                    member,
                    catalog_benchmarks[member],
                    extra_args=extra_args,
                    extra_env=extra_env,
                    runner_override=runner_override,
                )
            )
      else:
        avail_bm = ", ".join(sorted(catalog_benchmarks))
        avail_coll = ", ".join(sorted(catalog_collections))
        raise ValueError(
            f"Unknown benchmark or collection {token!r}. "
            f"Benchmarks: {avail_bm}. Collections: {avail_coll}. "
            "For uncataloged vllm-torchtpu configs, pass config:<name>."
        )

  ab_mode = bool(baseline_ref or base_wheel)
  return {
      "matrix": {"benchmark": [entry.to_matrix_dict() for entry in entries]},
      "ab_mode": ab_mode,
      "vllm_image": vllm_image,
      "vllm_ref": vllm_ref,
      "repeats": inputs.repeats,
      "need_exp_wheel_build": not exp_wheel,
      "need_base_wheel_build": bool(baseline_ref) and not base_wheel,
      "exp_wheel": exp_wheel,
      "base_wheel": base_wheel,
      "baseline_ref": baseline_ref,
  }


def normalize_cell_name(stem: str) -> str:
  """Strips trailing run timestamps so custom scripts align across A/B arms."""
  return TIMESTAMP_SUFFIX_RE.sub("", stem)


def collect_round_results(
    results_root: pathlib.Path, filename_regex: str
) -> Mapping[str, Mapping[str, Any]]:
  """Loads measured JSON result payloads grouped by '<arm>_r<round>'."""
  pattern = re.compile(filename_regex)
  rounds: dict[str, dict[str, Any]] = {}
  if not results_root.is_dir():
    return rounds
  for round_dir in sorted(results_root.iterdir()):
    if not round_dir.is_dir():
      continue
    cells: dict[str, Any] = {}
    for file_path in sorted(round_dir.glob("*.json")):
      if not pattern.fullmatch(file_path.name):
        continue
      cell_key = normalize_cell_name(file_path.stem)
      cells[cell_key] = json.loads(file_path.read_text(encoding="utf-8"))
    rounds[round_dir.name] = cells
  return rounds


def aggregate_arm_results(
    rounds_map: Mapping[str, Mapping[str, Any]],
) -> Mapping[str, Mapping[str, Mapping[str, list[float]]]]:
  """Groups metrics as arm -> cell -> field -> list[float]."""
  agg: dict[str, dict[str, dict[str, list[float]]]] = {}
  for round_key, cells in sorted(rounds_map.items()):
    arm_name = ROUND_SUFFIX_RE.sub("", round_key)
    arm_dict = agg.setdefault(arm_name, {})
    for cell_name, metrics in sorted(cells.items()):
      if not isinstance(metrics, Mapping):
        continue
      cell_dict = arm_dict.setdefault(cell_name, {})
      for field, _, _ in SUMMARY_METRICS:
        val = metrics.get(field)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
          cell_dict.setdefault(field, []).append(float(val))
  return agg


def format_report_markdown(
    ctx: RunContext,
    agg: Mapping[str, Mapping[str, Mapping[str, Sequence[float]]]],
) -> str:
  """Formats single-arm or colocated A/B results as a GitHub Markdown report."""
  is_ab = len(ctx.arms) == 2
  title_kind = "Colocated A/B" if is_ab else "Single-Arm"
  lines = [
      f"## vLLM TorchTPU {title_kind} Benchmark: `{ctx.spec.name}`",
      "",
      f"- **Runner:** `{ctx.spec.runner}`",
      f"- **Image:** `{ctx.image}`",
      f"- **Script:** `{ctx.spec.script}`",
      f"- **Repeats per arm:** {ctx.repeats}",
  ]
  for arm_name, _ in ctx.arms:
    desc = ctx.arm_descriptions.get(arm_name, "")
    lines.append(f"- **Arm `{arm_name}`:** `{desc}`")
  lines.append("")

  if not is_ab:
    arm_name = ctx.arms[0][0]
    cells = agg.get(arm_name, {})
    if not cells:
      lines.append("_No JSON result files matched `result_filename_regex`._")
      return "\n".join(lines) + "\n"
    for cell_name, metrics in sorted(cells.items()):
      lines.extend([
          f"### Cell: `{cell_name}`",
          "",
          "| Metric | Value |",
          "| :--- | ---: |",
      ])
      for field, label, _ in SUMMARY_METRICS:
        vals = metrics.get(field, [])
        val_str = f"{statistics.mean(vals):.2f}" if vals else "n/a"
        lines.append(f"| {label} | {val_str} |")
      lines.append("")
    return "\n".join(lines)

  base_cells = agg.get("baseline", {})
  exp_cells = agg.get("experiment", {})
  all_cells = sorted(set(base_cells) | set(exp_cells))
  if not all_cells:
    lines.append("_No JSON result files matched `result_filename_regex`._")
    return "\n".join(lines) + "\n"

  for cell_name in all_cells:
    lines.extend([
        f"### Cell: `{cell_name}`",
        "",
        "| Metric | Baseline (A) | Experiment (B) | Delta % | Verdict |",
        "| :--- | ---: | ---: | ---: | :--- |",
    ])
    b_m = base_cells.get(cell_name, {})
    e_m = exp_cells.get(cell_name, {})
    for field, label, direction in SUMMARY_METRICS:
      b_vals = b_m.get(field, [])
      e_vals = e_m.get(field, [])
      if b_vals and e_vals:
        b_mean = statistics.mean(b_vals)
        e_mean = statistics.mean(e_vals)
        if b_mean != 0:
          pct = 100.0 * (e_mean - b_mean) / b_mean
          pct_str = f"{pct:+.2f}%"
          if abs(pct) < 1.0:
            verdict = "neutral"
          elif (direction == "higher" and pct > 0) or (
              direction == "lower" and pct < 0
          ):
            verdict = "improved"
          else:
            verdict = "regressed"
        else:
          pct_str = "n/a"
          verdict = "n/a"
        lines.append(
            f"| {label} | {b_mean:.2f} | {e_mean:.2f} | {pct_str} | {verdict} |"
        )
      else:
        b_str = f"{statistics.mean(b_vals):.2f}" if b_vals else "n/a"
        e_str = f"{statistics.mean(e_vals):.2f}" if e_vals else "n/a"
        lines.append(f"| {label} | {b_str} | {e_str} | n/a | incomplete |")
    lines.append("")
  return "\n".join(lines)


def _run_subprocess(
    cmd: Sequence[str],
    *,
    cwd: pathlib.Path | None = None,
    env: Mapping[str, str] | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
  cmd_str = " ".join(cmd)
  print(f"+ {cmd_str}", flush=True)
  return subprocess.run(
      list(cmd),
      cwd=str(cwd) if cwd else None,
      env=dict(env) if env is not None else None,
      text=True,
      check=check,
  )


def python_executable() -> str:
  """Returns the interpreter used for `pip install` of benchmark wheels.

  `sys.executable` can be empty or None in embedded/hermetic interpreters;
  fall back to `python3` on PATH in that case.
  """
  return sys.executable or "python3"


def _locate_torch_tpu_site_packages() -> pathlib.Path | None:
  """Returns the site-packages dir of the installed torch_tpu, if any."""
  try:
    dist = importlib.metadata.distribution("torch_tpu")
  except importlib.metadata.PackageNotFoundError:
    return None
  return pathlib.Path(str(dist.locate_file(""))).resolve()


def _backup_container_torch_tpu(
    backup_tar: pathlib.Path,
) -> pathlib.Path | None:
  """Backs up container-bundled torch_tpu so multi-arm runs can restore it."""
  site_packages = _locate_torch_tpu_site_packages()
  if site_packages is None:
    return None
  targets = sorted(site_packages.glob("torch_tpu*"))
  with tarfile.open(backup_tar, "w") as tf:
    for target in targets:
      tf.add(target, arcname=target.name)
  print(
      f"Backed up container torch_tpu from {site_packages}: "
      f"{[t.name for t in targets]}",
      flush=True,
  )
  return site_packages


def _restore_container_torch_tpu(
    backup_tar: pathlib.Path, site_packages: pathlib.Path | None
) -> None:
  """Replaces any installed torch_tpu with the backed-up container copy."""
  if site_packages is None or not backup_tar.is_file():
    raise FileNotFoundError(
        "Cannot use the container-bundled torch_tpu: the vllm image has no "
        "torch_tpu distribution to back up and restore."
    )
  for path in list(site_packages.glob("torch_tpu*")):
    if path.is_dir() and not path.is_symlink():
      shutil.rmtree(path)
    else:
      path.unlink()
  with tarfile.open(backup_tar, "r") as tf:
    tf.extractall(site_packages, filter="data")


def _cleanup_between_arms(
    vllm_dir: pathlib.Path,
    cache_dirs: Sequence[pathlib.Path],
    libtpu_lock_dir: pathlib.Path,
) -> None:
  """Stops leftover servers and clears compile caches and libtpu lockfiles."""
  cleanup_script = vllm_dir / "scripts/vllm/benchmarking/cleanup_server.sh"
  if cleanup_script.is_file():
    _run_subprocess(["bash", "--", str(cleanup_script)], check=False)
  for cache_dir in cache_dirs:
    if cache_dir.is_dir():
      for child in cache_dir.iterdir():
        if child.is_dir() and not child.is_symlink():
          shutil.rmtree(child, ignore_errors=True)
        else:
          child.unlink(missing_ok=True)
  for lock_path in libtpu_lock_dir.glob("libtpu_lockfile*"):
    lock_path.unlink(missing_ok=True)


def _redirect_shm_cache(
    shm_cache_link: pathlib.Path, torch_tpu_cache: pathlib.Path
) -> None:
  """Points the shared-memory torch_tpu cache at the per-run cache dir."""
  if shm_cache_link.is_symlink():
    shm_cache_link.unlink()
  elif shm_cache_link.is_dir():
    shutil.rmtree(shm_cache_link, ignore_errors=True)
  try:
    shm_cache_link.symlink_to(torch_tpu_cache)
  except OSError as exc:
    # Not fatal: torch_tpu then caches in shared memory, which is only cleared
    # between arms if it was already empty. Surface it so results can be
    # interpreted.
    print(
        f"::warning::Could not symlink {shm_cache_link} -> {torch_tpu_cache}: "
        f"{exc}",
        flush=True,
    )


def _install_arm_wheel(
    arm_name: str,
    wheel_spec: str,
    wheels_dir: pathlib.Path,
    backup_tar: pathlib.Path,
    site_packages: pathlib.Path | None,
) -> None:
  """Installs the torch_tpu wheel (or container copy) for one benchmark arm.

  Args:
    arm_name: Arm name; also the per-arm wheel download subdirectory.
    wheel_spec: "container" or an allowlisted gs:// torch_tpu wheel URI.
    wheels_dir: Directory holding per-arm downloaded wheels (reused across
      rounds).
    backup_tar: Backup of the container-bundled torch_tpu.
    site_packages: site-packages dir the backup was taken from.

  Raises:
    FileNotFoundError: If no wheel was downloaded or there is no container
      torch_tpu to restore.
    RuntimeError: If more than one wheel is present for the arm.
    ValueError: If `wheel_spec` is not an allowed wheel input.
  """
  if wheel_spec == "container":
    print(f"[{arm_name}] Using container-bundled torch_tpu", flush=True)
    _restore_container_torch_tpu(backup_tar, site_packages)
  else:
    validated = validate_wheel_input(f"{arm_name} wheel", wheel_spec)
    if not validated:
      raise ValueError(f"[{arm_name}] wheel must be non-empty.")
    dst = wheels_dir / arm_name
    dst.mkdir(parents=True, exist_ok=True)
    existing = sorted(dst.glob("torch_tpu-*.whl"))
    if not existing:
      print(f"[{arm_name}] Downloading {validated}", flush=True)
      # validate_wheel_input() guarantees a gs:// prefix, so the source can
      # never be parsed as a gcloud flag.
      _run_subprocess(["gcloud", "storage", "cp", validated, f"{dst}/"])
      existing = sorted(dst.glob("torch_tpu-*.whl"))
    if not existing:
      raise FileNotFoundError(
          f"No torch_tpu-*.whl found after downloading {validated} to {dst}"
      )
    if len(existing) != 1:
      raise RuntimeError(
          f"Expected exactly one torch_tpu wheel in {dst}, found "
          f"{[p.name for p in existing]}."
      )
    whl = existing[0]
    print(f"[{arm_name}] Installing {whl}", flush=True)
    _run_subprocess([
        python_executable(),
        "-m",
        "pip",
        "install",
        "--no-cache-dir",
        "--force-reinstall",
        "--no-deps",
        str(whl),
    ])

  versions: dict[str, str] = {}
  for pkg in ("torch", "torch_tpu", "libtpu", "vllm"):
    try:
      versions[pkg] = importlib.metadata.version(pkg)
    except importlib.metadata.PackageNotFoundError:
      versions[pkg] = "not-installed"
  summary_parts = " ".join(f"{k}={v}" for k, v in versions.items())
  print(f"[version_check] ({arm_name}) {summary_parts}", flush=True)


def _resolve_benchmark_script(
    vllm_dir: pathlib.Path, script: str
) -> pathlib.Path:
  """Re-validates `script` and resolves it strictly inside vllm_dir/scripts.

  The spec normally comes from the resolve job, but `run` can be invoked
  directly, so the script path is validated again and symlinks that escape
  `scripts/` are rejected.

  Args:
    vllm_dir: vllm-torchtpu checkout.
    script: Relative script path from the spec.

  Returns:
    The resolved absolute script path.

  Raises:
    FileNotFoundError: If the script does not exist.
    ValueError: If the path is unsafe or resolves outside `scripts/`.
  """
  validated = validate_relative_path(
      "spec.script", script, required_prefix="scripts/"
  )
  scripts_root = (vllm_dir / "scripts").resolve()
  script_path = (vllm_dir / validated).resolve()
  if not script_path.is_relative_to(scripts_root):
    raise ValueError(
        f"Benchmark script {script!r} resolves to {script_path}, outside "
        f"{scripts_root}."
    )
  if not script_path.is_file():
    raise FileNotFoundError(
        f"Benchmark script not found in {vllm_dir}: {script}"
    )
  return script_path


def execute_benchmark_run(ctx: RunContext) -> int:
  """Runs all rounds/arms for one matrix entry and emits summary artifacts."""
  spec_env = validate_env_overrides("spec.env", ctx.spec.env)
  script_path = _resolve_benchmark_script(ctx.vllm_dir, ctx.spec.script)

  ctx.work_dir.mkdir(parents=True, exist_ok=True)
  cache_root = ctx.work_dir / "cache"
  hf_hub_cache = cache_root / "huggingface" / "hub"
  vllm_cache = cache_root / "vllm"
  inductor_cache = cache_root / "torchinductor"
  torch_tpu_cache = cache_root / "torch_tpu_cache"
  tmp_dir = ctx.work_dir / "tmp"
  wheels_dir = ctx.work_dir / "wheels"
  results_root = ctx.work_dir / "results"
  for directory in (
      hf_hub_cache,
      vllm_cache,
      inductor_cache,
      torch_tpu_cache,
      tmp_dir,
      wheels_dir,
      results_root,
  ):
    directory.mkdir(parents=True, exist_ok=True)

  _redirect_shm_cache(ctx.shm_cache_link, torch_tpu_cache)

  backup_tar = ctx.work_dir / "orig_torch_tpu.tar"
  site_packages = _backup_container_torch_tpu(backup_tar)
  compile_caches = (vllm_cache, inductor_cache, torch_tpu_cache)

  for round_idx in range(1, ctx.repeats + 1):
    for arm_name, wheel_spec in ctx.arms:
      print("=" * 60, flush=True)
      print(
          f"=== Running benchmark={ctx.spec.name} arm={arm_name} "
          f"round={round_idx}/{ctx.repeats} ===",
          flush=True,
      )
      print("=" * 60, flush=True)

      _cleanup_between_arms(ctx.vllm_dir, compile_caches, ctx.libtpu_lock_dir)
      _install_arm_wheel(
          arm_name, wheel_spec, wheels_dir, backup_tar, site_packages
      )

      round_results_dir = results_root / f"{arm_name}_r{round_idx}"
      round_results_dir.mkdir(parents=True, exist_ok=True)
      results_dir_str = str(round_results_dir)

      run_env = os.environ.copy()
      for key, val in spec_env.items():
        run_env[key] = val.replace("{results_dir}", results_dir_str)
      # Runner-managed paths are applied last so they always win.
      run_env.update({
          "HF_HOME": str(cache_root / "huggingface"),
          "HF_HUB_CACHE": str(hf_hub_cache),
          "VLLM_CACHE_ROOT": str(vllm_cache),
          "TORCHINDUCTOR_CACHE_DIR": str(inductor_cache),
          "XDG_CACHE_HOME": str(cache_root),
          "TMPDIR": str(tmp_dir),
          "RESULTS_DIR": results_dir_str,
      })

      rendered_args = [
          arg.replace("{results_dir}", results_dir_str) for arg in ctx.spec.args
      ]
      try:
        _run_subprocess(
            ["bash", "--", str(script_path), *rendered_args],
            cwd=ctx.vllm_dir,
            env=run_env,
        )
      finally:
        _cleanup_between_arms(ctx.vllm_dir, compile_caches, ctx.libtpu_lock_dir)

  rounds_payload = collect_round_results(
      results_root, ctx.spec.result_filename_regex
  )
  results_json_path = results_root / "results.json"
  results_json_path.write_text(
      json.dumps(
          {"benchmark": ctx.spec.name, "rounds": rounds_payload}, indent=2
      ),
      encoding="utf-8",
  )

  agg = aggregate_arm_results(rounds_payload)
  report = format_report_markdown(ctx, agg)
  summary_md_path = results_root / "summary.md"
  summary_md_path.write_text(report, encoding="utf-8")
  print(report, flush=True)

  if ctx.summary_file is not None:
    with ctx.summary_file.open("a", encoding="utf-8") as fh:
      fh.write(report)
      fh.write("\n")
  return 0


def _write_github_outputs(
    output_path: pathlib.Path, outputs: Mapping[str, object]
) -> None:
  with output_path.open("a", encoding="utf-8") as fh:
    for key, val in outputs.items():
      if isinstance(val, bool):
        rendered = "true" if val else "false"
      elif isinstance(val, (dict, list)):
        rendered = json.dumps(val, separators=(",", ":"))
      else:
        rendered = str(val)
      fh.write(f"{key}={rendered}\n")


def _build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
      description="Resolve and execute manual vllm-torchtpu GHA benchmarks."
  )
  sub = parser.add_subparsers(dest="command", required=True)

  p_resolve = sub.add_parser("resolve", help="Validate inputs and emit matrix.")
  p_resolve.add_argument("--catalog", type=pathlib.Path, required=True)
  p_resolve.add_argument("--benchmarks", default="collection:smoke")
  p_resolve.add_argument("--custom-script", default="")
  p_resolve.add_argument("--custom-args", default="")
  p_resolve.add_argument("--extra-env-json", default="{}")
  p_resolve.add_argument("--runner-override", default="")
  p_resolve.add_argument("--vllm-image", default=DEFAULT_VLLM_IMAGE)
  p_resolve.add_argument("--vllm-ref", default="")
  p_resolve.add_argument("--repeats", type=int, default=1)
  p_resolve.add_argument("--baseline-ref", default="")
  p_resolve.add_argument("--torch-tpu-wheel", default="")
  p_resolve.add_argument("--baseline-torch-tpu-wheel", default="")
  p_resolve.add_argument("--github-output", type=pathlib.Path, default=None)

  p_pin = sub.add_parser(
      "pin-image", help="Print an allowlisted image pinned to its digest."
  )
  p_pin.add_argument("--image", required=True)
  p_pin.add_argument("--digest", required=True)

  p_run = sub.add_parser("run", help="Execute one resolved benchmark entry.")
  p_run.add_argument("--spec-json", required=True)
  p_run.add_argument("--exp-wheel", required=True)
  p_run.add_argument("--base-wheel", default="")
  p_run.add_argument("--exp-desc", default="")
  p_run.add_argument("--base-desc", default="")
  p_run.add_argument("--repeats", type=int, default=1)
  p_run.add_argument(
      "--vllm-dir",
      type=pathlib.Path,
      default=pathlib.Path("/workspace/vllm-torchtpu"),
  )
  p_run.add_argument("--work-dir", type=pathlib.Path, required=True)
  p_run.add_argument("--image", default=DEFAULT_VLLM_IMAGE)
  p_run.add_argument("--summary-file", type=pathlib.Path, default=None)
  return parser


def main(argv: Sequence[str] | None = None) -> int:
  parser = _build_parser()
  args = parser.parse_args(argv)

  if args.command == "resolve":
    catalog = load_catalog(args.catalog)
    resolved = resolve_matrix(
        catalog,
        ResolveInputs(
            benchmarks=args.benchmarks,
            custom_script=args.custom_script,
            custom_args=args.custom_args,
            extra_env_json=args.extra_env_json,
            runner_override=args.runner_override,
            vllm_image=args.vllm_image,
            vllm_ref=args.vllm_ref,
            repeats=args.repeats,
            baseline_ref=args.baseline_ref,
            torch_tpu_wheel=args.torch_tpu_wheel,
            baseline_torch_tpu_wheel=args.baseline_torch_tpu_wheel,
        ),
    )
    print(json.dumps(resolved, indent=2))
    if args.github_output is not None:
      _write_github_outputs(args.github_output, resolved)
    return 0

  if args.command == "pin-image":
    print(pin_image_digest(args.image, args.digest))
    return 0

  if args.command == "run":
    spec = BenchmarkEntry.from_spec_dict(json.loads(args.spec_json))
    exp_wheel = validate_wheel_input("exp_wheel", args.exp_wheel)
    if not exp_wheel:
      raise ValueError("--exp-wheel must be non-empty.")
    base_wheel = validate_wheel_input("base_wheel", args.base_wheel)
    if base_wheel:
      arms = (("baseline", base_wheel), ("experiment", exp_wheel))
      arm_descs = {
          "baseline": args.base_desc or base_wheel,
          "experiment": args.exp_desc or exp_wheel,
      }
    else:
      arms = (("experiment", exp_wheel),)
      arm_descs = {"experiment": args.exp_desc or exp_wheel}

    summary_file = args.summary_file
    if summary_file is None:
      gh_summary = os.environ.get("GITHUB_STEP_SUMMARY", "").strip()
      if gh_summary:
        summary_file = pathlib.Path(gh_summary)

    ctx = RunContext(
        spec=spec,
        arms=arms,
        arm_descriptions=arm_descs,
        repeats=args.repeats,
        vllm_dir=args.vllm_dir,
        work_dir=args.work_dir,
        image=args.image,
        summary_file=summary_file,
        shm_cache_link=DEFAULT_SHM_CACHE_LINK,
        libtpu_lock_dir=DEFAULT_LIBTPU_LOCK_DIR,
    )
    return execute_benchmark_run(ctx)

  raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
  sys.exit(main())
