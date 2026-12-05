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

Supports two subcommands:
  - resolve: Expands benchmark names/collections from ci/vllm_benchmarks.json
    (or ad-hoc config:/custom_script overrides), validates all workflow inputs,
    and emits a GitHub Actions dynamic matrix.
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
from typing import Any, Final

ALLOWED_RUNNERS: Final[frozenset[str]] = frozenset({
    "linux-x86-tpu7x-56-1tpu",
    "linux-x86-tpu7x-224-4tpu",
})

ALLOWED_IMAGE_RE: Final[re.Pattern[str]] = re.compile(
    r"^(docker\.io/vllm/vllm-torchtpu|"
    r"us-docker\.pkg\.dev/ml-oss-artifacts-published/)"
    r"[A-Za-z0-9._:/@-]+$"
)
SAFE_REL_PATH_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9._/-]+$")
SAFE_ENV_KEY_RE: Final[re.Pattern[str]] = re.compile(
    r"^[A-Za-z_][A-Za-z0-9_]*$"
)
TIMESTAMP_SUFFIX_RE: Final[re.Pattern[str]] = re.compile(
    r"_(?:\d{4}-\d{4}|\d{8}-\d{6})$"
)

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
  """Validated inputs for expanding the vllm-torchtpu benchmark matrix."""

  benchmarks: str = "collection:smoke"
  custom_script: str = ""
  custom_args: str = ""
  extra_env_json: str = "{}"
  runner_override: str = ""
  vllm_image: str = "docker.io/vllm/vllm-torchtpu:nightly"
  vllm_ref: str = ""
  repeats: int = 1
  baseline_ref: str = ""
  torch_tpu_wheel: str = ""
  baseline_torch_tpu_wheel: str = ""


@dataclasses.dataclass(frozen=True)
class BenchmarkEntry:
  """One resolved benchmark job entry for the GitHub Actions matrix."""

  name: str
  runner: str
  script: str
  args: tuple[str, ...]
  env: Mapping[str, str]
  result_filename_regex: str
  timeout_minutes: int

  def to_matrix_dict(self) -> dict[str, Any]:
    """Serializes the entry into a matrix item JSON object."""
    spec = {
        "name": self.name,
        "runner": self.runner,
        "script": self.script,
        "args": list(self.args),
        "env": dict(self.env),
        "result_filename_regex": self.result_filename_regex,
        "timeout_minutes": self.timeout_minutes,
    }
    artifact_name = re.sub(r"[^A-Za-z0-9._-]+", "-", self.name).strip("-")
    return {
        "name": self.name,
        "artifact_name": artifact_name or "benchmark",
        "runner": self.runner,
        "timeout_minutes": self.timeout_minutes,
        "spec_json": json.dumps(spec, sort_keys=True),
    }

  @classmethod
  def from_spec_dict(cls, data: Mapping[str, Any]) -> BenchmarkEntry:
    """Reconstructs a BenchmarkEntry from a parsed spec dictionary."""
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
  """Runtime settings for executing one benchmark matrix entry."""

  spec: BenchmarkEntry
  arms: tuple[tuple[str, str], ...]
  arm_descriptions: Mapping[str, str]
  repeats: int
  vllm_dir: pathlib.Path
  work_dir: pathlib.Path
  image: str
  summary_file: pathlib.Path | None = None


def _reject_newlines(label: str, value: str) -> None:
  if "\n" in value or "\r" in value:
    raise ValueError(f"{label} must be a single line (no newlines allowed).")


def validate_wheel_input(label: str, value: str) -> str:
  """Validates a wheel input as empty, 'container', or a gs:// URI."""
  _reject_newlines(label, value)
  stripped = value.strip()
  if not stripped or stripped == "container":
    return stripped
  if any(ch.isspace() for ch in stripped):
    raise ValueError(f"{label} must not contain whitespace (got {value!r}).")
  if not stripped.startswith("gs://"):
    raise ValueError(
        f'{label} must be a gs:// URI or "container" (got {value!r}).'
    )
  return stripped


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
  if required_prefix and not cleaned.startswith(required_prefix):
    raise ValueError(
        f"{label} must start with {required_prefix!r} (got {path_str!r})."
    )
  return cleaned


def validate_vllm_ref(ref: str) -> str:
  """Validates an optional vllm-torchtpu git ref."""
  _reject_newlines("vllm_ref", ref)
  cleaned = ref.strip()
  if not cleaned:
    return ""
  if (
      cleaned.startswith(("-", "+"))
      or ":" in cleaned
      or "*" in cleaned
      or any(ch.isspace() for ch in cleaned)
  ):
    raise ValueError(
        f"vllm_ref must be a single git ref or commit SHA (got {ref!r})."
    )
  return cleaned


def validate_extra_env(raw_json: str) -> dict[str, str]:
  """Parses and validates extra_env_json as a string-to-string env map."""
  text = raw_json.strip()
  if not text:
    return {}
  try:
    parsed = json.loads(text)
  except json.JSONDecodeError as exc:
    raise ValueError(f"extra_env_json is not valid JSON: {exc}") from exc
  if not isinstance(parsed, dict):
    raise ValueError("extra_env_json must be a JSON object.")
  validated: dict[str, str] = {}
  for key, val in parsed.items():
    if not isinstance(key, str) or not SAFE_ENV_KEY_RE.fullmatch(key):
      raise ValueError(
          f"extra_env_json contains invalid env var name: {key!r}."
      )
    if not isinstance(val, str):
      raise ValueError(
          f"extra_env_json value for {key!r} must be a string (got {val!r})."
      )
    _reject_newlines(f"extra_env_json[{key}]", val)
    validated[key] = val
  return validated


def load_catalog(catalog_path: pathlib.Path) -> dict[str, Any]:
  """Loads and validates the vllm_benchmarks.json catalog schema."""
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
  validate_relative_path(
      "default_script",
      str(data.get("default_script", "")),
      required_prefix="scripts/",
  )
  re.compile(str(data.get("default_result_filename_regex", "")))

  for name, entry in benchmarks.items():
    if not isinstance(entry, dict):
      raise ValueError(f"Benchmark {name!r} must be a JSON object.")
    runner = str(entry.get("runner", default_runner))
    if runner not in ALLOWED_RUNNERS:
      raise ValueError(f"Benchmark {name!r} uses unknown runner {runner!r}.")
    validate_relative_path(
        f"benchmarks[{name}].script",
        str(entry.get("script", "")),
        required_prefix="scripts/",
    )
    args = entry.get("args", [])
    if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
      raise ValueError(f"Benchmark {name!r} args must be a list of strings.")
    env = entry.get("env", {})
    if not isinstance(env, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in env.items()
    ):
      raise ValueError(
          f"Benchmark {name!r} env must be a string-to-string mapping."
      )
    re.compile(str(entry.get("result_filename_regex", "")))
    timeout = int(entry.get("timeout_minutes", 0))
    if timeout <= 0:
      raise ValueError(f"Benchmark {name!r} timeout_minutes must be positive.")

  for coll_name, members in collections.items():
    if not isinstance(members, list) or not members:
      raise ValueError(f"Collection {coll_name!r} must be a non-empty list.")
    for member in members:
      if member not in benchmarks:
        raise ValueError(
            f"Collection {coll_name!r} references unknown benchmark {member!r}."
        )
  return data


def _build_entry_from_catalog(
    name: str,
    raw: Mapping[str, Any],
    *,
    extra_args: Sequence[str],
    extra_env: Mapping[str, str],
    runner_override: str,
) -> BenchmarkEntry:
  merged_env = dict(raw.get("env", {}))
  merged_env.update(extra_env)
  merged_args = tuple(raw.get("args", [])) + tuple(extra_args)
  return BenchmarkEntry(
      name=name,
      runner=runner_override or str(raw["runner"]),
      script=str(raw["script"]),
      args=merged_args,
      env=merged_env,
      result_filename_regex=str(raw["result_filename_regex"]),
      timeout_minutes=int(raw["timeout_minutes"]),
  )


def resolve_matrix(
    catalog: Mapping[str, Any], inputs: ResolveInputs
) -> dict[str, Any]:
  """Resolves workflow inputs into a validated matrix and run flags."""
  _reject_newlines("benchmarks", inputs.benchmarks)
  _reject_newlines("custom_args", inputs.custom_args)
  _reject_newlines("vllm_image", inputs.vllm_image)

  vllm_image = inputs.vllm_image.strip()
  if not ALLOWED_IMAGE_RE.fullmatch(vllm_image):
    raise ValueError(
        f"vllm_image {vllm_image!r} is not in an allowed registry "
        "(docker.io/vllm/vllm-torchtpu or "
        "us-docker.pkg.dev/ml-oss-artifacts-published/)."
    )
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
    safe_stem = re.sub(r"[^a-zA-Z0-9._-]+", "-", stem)
    entry_name = f"custom-{safe_stem}"
    entries.append(
        BenchmarkEntry(
            name=entry_name,
            runner=runner_override or str(catalog["default_runner"]),
            script=script_path,
            args=extra_args,
            env=extra_env,
            result_filename_regex=str(catalog["default_result_filename_regex"]),
            timeout_minutes=int(catalog["default_timeout_minutes"]),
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
                  runner=runner_override or str(catalog["default_runner"]),
                  script=str(catalog["default_script"]),
                  args=(
                      "--config",
                      cfg_name,
                      "--results-dir",
                      "{results_dir}",
                  )
                  + extra_args,
                  env=base_env,
                  result_filename_regex=str(
                      catalog["default_result_filename_regex"]
                  ),
                  timeout_minutes=int(catalog["default_timeout_minutes"]),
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
      "need_exp_wheel_build": not bool(exp_wheel),
      "need_base_wheel_build": bool(baseline_ref) and not bool(base_wheel),
  }


def normalize_cell_name(stem: str) -> str:
  """Strips trailing run timestamps so custom scripts align across A/B arms."""
  return TIMESTAMP_SUFFIX_RE.sub("", stem)


def collect_round_results(
    results_root: pathlib.Path, filename_regex: str
) -> dict[str, dict[str, Any]]:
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
) -> dict[str, dict[str, dict[str, list[float]]]]:
  """Groups metrics as arm -> cell -> field -> list[float]."""
  agg: dict[str, dict[str, dict[str, list[float]]]] = {}
  for round_key, cells in sorted(rounds_map.items()):
    arm_name = re.sub(r"_r\d+$", "", round_key)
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


def _backup_container_torch_tpu(
    backup_tar: pathlib.Path,
) -> pathlib.Path | None:
  """Backs up container-bundled torch_tpu so multi-arm runs can restore it."""
  try:
    dist = importlib.metadata.distribution("torch_tpu")
  except importlib.metadata.PackageNotFoundError:
    return None
  site_packages = pathlib.Path(str(dist.locate_file(""))).resolve()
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
  if site_packages is None or not backup_tar.is_file():
    return
  for path in list(site_packages.glob("torch_tpu*")):
    if path.is_dir():
      shutil.rmtree(path)
    else:
      path.unlink()
  with tarfile.open(backup_tar, "r") as tf:
    tf.extractall(site_packages, filter="data")


def _cleanup_between_arms(
    vllm_dir: pathlib.Path, cache_dirs: Sequence[pathlib.Path]
) -> None:
  cleanup_script = vllm_dir / "scripts/vllm/benchmarking/cleanup_server.sh"
  if cleanup_script.is_file():
    _run_subprocess(["bash", str(cleanup_script)], check=False)
  for cache_dir in cache_dirs:
    if cache_dir.is_dir():
      for child in cache_dir.iterdir():
        if child.is_dir() and not child.is_symlink():
          shutil.rmtree(child, ignore_errors=True)
        else:
          child.unlink(missing_ok=True)
  for lock_path in pathlib.Path("/tmp").glob("libtpu_lockfile*"):
    lock_path.unlink(missing_ok=True)


def _install_arm_wheel(
    arm_name: str,
    wheel_spec: str,
    wheels_dir: pathlib.Path,
    backup_tar: pathlib.Path,
    site_packages: pathlib.Path | None,
) -> None:
  if wheel_spec == "container":
    print(f"[{arm_name}] Using container-bundled torch_tpu", flush=True)
    _restore_container_torch_tpu(backup_tar, site_packages)
  else:
    dst = wheels_dir / arm_name
    dst.mkdir(parents=True, exist_ok=True)
    existing = sorted(dst.glob("torch_tpu-*.whl"))
    if not existing:
      print(f"[{arm_name}] Downloading {wheel_spec}", flush=True)
      _run_subprocess(["gcloud", "storage", "cp", wheel_spec, f"{dst}/"])
      existing = sorted(dst.glob("torch_tpu-*.whl"))
    if not existing:
      raise FileNotFoundError(
          f"No torch_tpu-*.whl found after downloading {wheel_spec} to {dst}"
      )
    whl = existing[0]
    print(f"[{arm_name}] Installing {whl}", flush=True)
    _run_subprocess([
        sys.executable,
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


def execute_benchmark_run(ctx: RunContext) -> int:
  """Runs all rounds/arms for one matrix entry and emits summary artifacts."""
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

  shm_cache = pathlib.Path("/dev/shm/torch_tpu_cache")
  if shm_cache.is_dir() and not shm_cache.is_symlink():
    shutil.rmtree(shm_cache, ignore_errors=True)
  elif shm_cache.is_symlink():
    shm_cache.unlink(missing_ok=True)
  try:
    shm_cache.symlink_to(torch_tpu_cache)
  except OSError:
    pass

  script_path = (ctx.vllm_dir / ctx.spec.script).resolve()
  if not script_path.is_file():
    raise FileNotFoundError(
        f"Benchmark script not found in {ctx.vllm_dir}: {ctx.spec.script}"
    )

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

      _cleanup_between_arms(ctx.vllm_dir, compile_caches)
      _install_arm_wheel(
          arm_name, wheel_spec, wheels_dir, backup_tar, site_packages
      )

      round_results_dir = results_root / f"{arm_name}_r{round_idx}"
      round_results_dir.mkdir(parents=True, exist_ok=True)
      results_dir_str = str(round_results_dir)

      run_env = os.environ.copy()
      run_env.update({
          "HF_HOME": str(cache_root / "huggingface"),
          "HF_HUB_CACHE": str(hf_hub_cache),
          "VLLM_CACHE_ROOT": str(vllm_cache),
          "TORCHINDUCTOR_CACHE_DIR": str(inductor_cache),
          "XDG_CACHE_HOME": str(cache_root),
          "TMPDIR": str(tmp_dir),
          "RESULTS_DIR": results_dir_str,
      })
      for key, val in ctx.spec.env.items():
        run_env[key] = val.replace("{results_dir}", results_dir_str)

      rendered_args = [
          arg.replace("{results_dir}", results_dir_str) for arg in ctx.spec.args
      ]
      try:
        _run_subprocess(
            ["bash", str(script_path), *rendered_args],
            cwd=ctx.vllm_dir,
            env=run_env,
        )
      finally:
        _cleanup_between_arms(ctx.vllm_dir, compile_caches)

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
    output_path: pathlib.Path, outputs: Mapping[str, Any]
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
  p_resolve.add_argument(
      "--vllm-image", default="docker.io/vllm/vllm-torchtpu:nightly"
  )
  p_resolve.add_argument("--vllm-ref", default="")
  p_resolve.add_argument("--repeats", type=int, default=1)
  p_resolve.add_argument("--baseline-ref", default="")
  p_resolve.add_argument("--torch-tpu-wheel", default="")
  p_resolve.add_argument("--baseline-torch-tpu-wheel", default="")
  p_resolve.add_argument("--github-output", type=pathlib.Path, default=None)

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
  p_run.add_argument("--image", default="docker.io/vllm/vllm-torchtpu:nightly")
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
    )
    return execute_benchmark_run(ctx)

  raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
  sys.exit(main())
