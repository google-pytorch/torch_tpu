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

"""Unit tests for vllm_benchmark_runner.py, catalog, and workflow invariants."""

from __future__ import annotations

import dataclasses
import json
import pathlib
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
from typing import Any, Final

import pytest
from ci.tools import vllm_benchmark_runner as runner
from ci.tools.testing import fakes
import yaml

_TOOLS_DIR: Final[pathlib.Path] = pathlib.Path(__file__).absolute().parent
_OSS_ROOT: Final[pathlib.Path] = _TOOLS_DIR.parents[1]

_CATALOG_PATH: Final[pathlib.Path] = _OSS_ROOT / "ci" / "vllm_benchmarks.json"
_WORKFLOW_PATH: Final[pathlib.Path] = (
    _OSS_ROOT / ".github" / "workflows" / "vllm_benchmark.yml"
)
_ACTIONLINT_PATH: Final[pathlib.Path] = (
    _OSS_ROOT / ".github" / "actionlint.yaml"
)

_DIGEST: Final[str] = "sha256:" + "a" * 64
_OTHER_DIGEST: Final[str] = "sha256:" + "b" * 64
_CI_WHEEL_DIR: Final[str] = "gs://torch-tpu-ci-transient/artifacts/"
_EXP_WHEEL: Final[str] = (
    _CI_WHEEL_DIR
    + "Manual vLLM TorchTPU Benchmarks/7/1/"
    + "torch_tpu-2.0.0-cp312-cp312-manylinux_2_28_x86_64.whl"
)
_BASE_WHEEL: Final[str] = (
    "gs://torch-tpu-release-artifacts/0.2.0/rc0/release/"
    "torch_tpu-1.5.0-cp312-cp312-manylinux_2_28_x86_64.whl"
)
_SCRIPT: Final[str] = "scripts/vllm/benchmarking/run_benchmarks.sh"
_CLEANUP_SCRIPT: Final[str] = "scripts/vllm/benchmarking/cleanup_server.sh"
_RESULT_REGEX: Final[str] = r"^isl\d+_osl\d+_c\d+\.json$"
_PIP: Final[tuple[str, ...]] = (runner.python_executable(), "-m", "pip")


def _load_workflow() -> Any:
  # Any: PyYAML 1.1 parses the bare `on:` key as boolean True.
  return yaml.safe_load(_WORKFLOW_PATH.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Catalog and workflow invariants.
# ---------------------------------------------------------------------------


def test_real_catalog_is_valid_and_runners_declared_in_actionlint() -> None:
  catalog = runner.load_catalog(_CATALOG_PATH)
  actionlint_cfg = yaml.safe_load(_ACTIONLINT_PATH.read_text(encoding="utf-8"))
  declared_runners = set(actionlint_cfg["self-hosted-runner"]["labels"])

  assert catalog["default_runner"] in declared_runners
  for name, entry in catalog["benchmarks"].items():
    assert (
        entry["runner"] in declared_runners
    ), f"Runner for {name} is not declared in .github/actionlint.yaml"
  assert "smoke" in catalog["collections"]
  assert "core_4chip" in catalog["collections"]


def test_workflow_is_strictly_manual_workflow_dispatch_only() -> None:
  wf = _load_workflow()
  # PyYAML 1.1 parses bare `on:` as boolean True.
  triggers = wf.get("on", wf.get(True))
  assert isinstance(triggers, dict)
  assert list(triggers.keys()) == [
      "workflow_dispatch"
  ], "vllm_benchmark.yml must only trigger on manual workflow_dispatch"


def _step(job: Any, step_id: str) -> Any:
  return next(s for s in job["steps"] if s.get("id") == step_id)


def _step_index(job: Any, step_id: str) -> int:
  return next(i for i, s in enumerate(job["steps"]) if s.get("id") == step_id)


def test_workflow_pins_image_and_vllm_ref_once_in_resolve_job() -> None:
  wf = _load_workflow()
  assert (
      wf["env"]["VLLM_TORCHTPU_REPO_URL"]
      == "https://github.com/vllm-project/vllm-torchtpu.git"
  )

  resolve = wf["jobs"]["resolve"]
  assert (
      resolve["outputs"]["vllm_image"] == "${{ steps.pin.outputs.vllm_image }}"
  )
  assert resolve["outputs"]["vllm_sha"] == "${{ steps.pin.outputs.vllm_sha }}"
  assert "vllm_ref" not in resolve["outputs"]
  assert _step(resolve, "pin")["env"] == {
      "VLLM_IMAGE": "${{ steps.select.outputs.vllm_image }}",
      "VLLM_REF": "${{ steps.select.outputs.vllm_ref }}",
  }
  assert _step_index(resolve, "select") < _step_index(resolve, "pin")

  run_job = wf["jobs"]["run_vllm_benchmark"]
  assert (
      run_job["container"]["image"] == "${{ needs.resolve.outputs.vllm_image }}"
  )
  assert _step(run_job, "vllm_repo")["env"] == {
      "VLLM_SHA": "${{ needs.resolve.outputs.vllm_sha }}"
  }


def test_workflow_uses_normalized_wheel_inputs_everywhere() -> None:
  wf = _load_workflow()
  resolve = wf["jobs"]["resolve"]
  assert _step_index(resolve, "select") < _step_index(resolve, "commit")
  commit_env = _step(resolve, "commit")["env"]
  assert commit_env["EXP_WHEEL"] == "${{ steps.select.outputs.exp_wheel }}"
  assert commit_env["BASE_WHEEL"] == "${{ steps.select.outputs.base_wheel }}"
  assert (
      commit_env["BASELINE_REF"] == "${{ steps.select.outputs.baseline_ref }}"
  )
  assert (
      resolve["outputs"]["exp_wheel"] == "${{ steps.select.outputs.exp_wheel }}"
  )
  assert (
      resolve["outputs"]["base_wheel"]
      == "${{ steps.select.outputs.base_wheel }}"
  )

  run_step = next(
      s
      for s in wf["jobs"]["run_vllm_benchmark"]["steps"]
      if "vllm_benchmark_runner.py run" in s.get("run", "")
  )
  for key in ("EXP_WHEEL", "BASE_WHEEL", "EXP_DESC", "BASE_DESC"):
    assert "inputs." not in run_step["env"][key], key
  assert run_step["env"]["EXP_WHEEL"].startswith(
      "${{ needs.resolve.outputs.exp_wheel ||"
  )
  assert run_step["env"]["BASE_WHEEL"].startswith(
      "${{ needs.resolve.outputs.base_wheel ||"
  )


def test_workflow_passes_runner_string_options_in_equals_form() -> None:
  # Free-form values such as custom_args="--max-model-len 4096" start with "-";
  # argparse only accepts them as option values in `--flag=value` form.
  wf = _load_workflow()
  runner_steps = [
      step
      for job in wf["jobs"].values()
      for step in job.get("steps", [])
      if "vllm_benchmark_runner.py" in step.get("run", "")
  ]
  assert len(runner_steps) == 3
  for step in runner_steps:
    # Join backslash continuations, then check only runner invocations.
    commands = step["run"].replace("\\\n", " ").splitlines()
    runner_commands = [c for c in commands if "vllm_benchmark_runner.py" in c]
    assert runner_commands, step["name"]
    for command in runner_commands:
      assert not re.search(r"--[a-z][a-z-]*\s+\"\$\{", command), command


def test_build_wheel_gcs_path_for_this_workflow_is_accepted() -> None:
  # build-wheel uploads to .../artifacts/${{ github.workflow }}/..., and the
  # workflow name contains spaces.
  workflow_name = _load_workflow()["name"]
  assert " " in workflow_name
  uri = (
      f"{_CI_WHEEL_DIR}{workflow_name}/12/1/"
      "torch_tpu-0.2.0.dev1231-cp312-cp312-manylinux_2_28_x86_64.whl"
  )
  assert runner.validate_wheel_input("exp_wheel", uri) == uri


# ---------------------------------------------------------------------------
# resolve.
# ---------------------------------------------------------------------------


def test_resolve_collection_and_deduplication() -> None:
  catalog = runner.load_catalog(_CATALOG_PATH)
  resolved = runner.resolve_matrix(
      catalog,
      runner.ResolveInputs(
          benchmarks="collection:smoke,qwen3-0.6b-tp1,qwen3.5",
          extra_env_json=json.dumps({"CAPTURE_PROFILE": "1"}),
          custom_args="--dry-run",
          repeats=2,
          baseline_ref="main",
      ),
  )

  items = resolved["matrix"]["benchmark"]
  assert [item["name"] for item in items] == [
      "qwen3-0.6b-tp1",
      "qwen3.5-35b-fp8-tp4-ep",
      "qwen3.5-35b-fp8-dp4-tp2-ep",
  ]
  assert resolved["ab_mode"] is True
  assert resolved["need_exp_wheel_build"] is True
  assert resolved["need_base_wheel_build"] is True
  assert resolved["repeats"] == 2

  first_spec = json.loads(items[0]["spec_json"])
  assert first_spec["env"]["CAPTURE_PROFILE"] == "1"
  assert first_spec["env"]["BENCHMARK_WARMUP_RUNS"] == "1"
  assert first_spec["args"][-1] == "--dry-run"


def test_resolve_uncataloged_config_and_runner_override() -> None:
  catalog = runner.load_catalog(_CATALOG_PATH)
  resolved = runner.resolve_matrix(
      catalog,
      runner.ResolveInputs(
          benchmarks="config:kimi-k3-megakernel/p1-c1",
          runner_override="linux-x86-tpu7x-56-1tpu",
          torch_tpu_wheel=_EXP_WHEEL,
          baseline_torch_tpu_wheel="container",
      ),
  )

  items = resolved["matrix"]["benchmark"]
  assert len(items) == 1
  assert items[0]["name"] == "kimi-k3-megakernel/p1-c1"
  assert items[0]["artifact_name"] == "kimi-k3-megakernel-p1-c1"
  assert items[0]["runner"] == "linux-x86-tpu7x-56-1tpu"
  assert resolved["ab_mode"] is True
  assert resolved["need_exp_wheel_build"] is False
  assert resolved["need_base_wheel_build"] is False

  spec = json.loads(items[0]["spec_json"])
  assert spec["script"] == _SCRIPT
  assert spec["args"] == [
      "--config",
      "kimi-k3-megakernel/p1-c1",
      "--results-dir",
      "{results_dir}",
  ]


def test_resolve_custom_script_overrides_default_benchmarks() -> None:
  catalog = runner.load_catalog(_CATALOG_PATH)
  resolved = runner.resolve_matrix(
      catalog,
      runner.ResolveInputs(
          benchmarks="collection:smoke",
          custom_script="scripts/vllm/benchmark/inferencex/qwen3.5/sweep.sh",
          custom_args=shlex.join(["--foo", "bar baz"]),
          extra_env_json=json.dumps(
              {"CONCS": "16 32", "RESULT_DIR": "{results_dir}"}
          ),
          runner_override="default",
      ),
  )

  items = resolved["matrix"]["benchmark"]
  assert len(items) == 1
  assert items[0]["name"] == "custom-sweep"
  assert items[0]["runner"] == "linux-x86-tpu7x-224-4tpu"
  spec = json.loads(items[0]["spec_json"])
  assert spec["script"] == "scripts/vllm/benchmark/inferencex/qwen3.5/sweep.sh"
  assert spec["args"] == ["--foo", "bar baz"]
  assert spec["env"] == {"CONCS": "16 32", "RESULT_DIR": "{results_dir}"}
  assert resolved["ab_mode"] is False


def test_resolve_normalizes_whitespace_wheel_and_baseline_inputs() -> None:
  catalog = runner.load_catalog(_CATALOG_PATH)
  resolved = runner.resolve_matrix(
      catalog,
      runner.ResolveInputs(
          benchmarks="qwen3-0.6b-tp1",
          torch_tpu_wheel="   ",
          baseline_torch_tpu_wheel=" ",
          baseline_ref="  ",
      ),
  )

  assert resolved["exp_wheel"] == ""
  assert resolved["base_wheel"] == ""
  assert resolved["baseline_ref"] == ""
  assert resolved["need_exp_wheel_build"] is True
  assert resolved["need_base_wheel_build"] is False
  assert resolved["ab_mode"] is False

  padded = runner.resolve_matrix(
      catalog,
      runner.ResolveInputs(
          benchmarks="qwen3-0.6b-tp1",
          torch_tpu_wheel=f"  {_EXP_WHEEL} ",
          baseline_ref=" main ",
      ),
  )
  assert padded["exp_wheel"] == _EXP_WHEEL
  assert padded["baseline_ref"] == "main"
  assert padded["need_exp_wheel_build"] is False
  assert padded["need_base_wheel_build"] is True


@pytest.mark.parametrize(
    ("bad_inputs", "match"),
    [
        (
            runner.ResolveInputs(vllm_image="evil.example.com/img:latest"),
            "not in an allowed registry",
        ),
        (
            runner.ResolveInputs(custom_script="scripts/../etc/passwd"),
            "must not contain",
        ),
        (
            runner.ResolveInputs(custom_script="bin/evil.sh"),
            "must start with",
        ),
        (
            runner.ResolveInputs(custom_script="scripts/"),
            "trailing '/'",
        ),
        (
            runner.ResolveInputs(custom_script="scripts//run.sh"),
            "empty segments",
        ),
        (
            runner.ResolveInputs(benchmarks="config:foo/"),
            "trailing '/'",
        ),
        (
            runner.ResolveInputs(extra_env_json=json.dumps(["not", "dict"])),
            "must be a JSON object",
        ),
        (
            runner.ResolveInputs(extra_env_json=json.dumps({"BAD-KEY": "1"})),
            "invalid env var name",
        ),
        (
            runner.ResolveInputs(extra_env_json=json.dumps({"VLLM_FOO": 123})),
            "must be a string",
        ),
        (
            runner.ResolveInputs(torch_tpu_wheel="https://example.com/a.whl"),
            "must be a gs:// URI",
        ),
        (
            runner.ResolveInputs(
                torch_tpu_wheel=_EXP_WHEEL,
                baseline_torch_tpu_wheel=_EXP_WHEEL,
            ),
            "must differ for A/B",
        ),
        (
            runner.ResolveInputs(vllm_ref="-malicious"),
            "single git ref",
        ),
        (
            runner.ResolveInputs(vllm_ref="refs/pull/12/head"),
            "moving pull-request ref",
        ),
        (
            runner.ResolveInputs(vllm_ref="pull/12/merge"),
            "moving pull-request ref",
        ),
        (
            runner.ResolveInputs(benchmarks="collection:nonexistent"),
            "Unknown collection",
        ),
        (
            runner.ResolveInputs(runner_override="ubuntu-latest"),
            "runner_override",
        ),
        (
            runner.ResolveInputs(repeats=0),
            "repeats must be between",
        ),
        (
            runner.ResolveInputs(baseline_ref="main\nexp_wheel=gs://x"),
            "single line",
        ),
    ],
)
def test_resolve_rejects_invalid_inputs(
    bad_inputs: runner.ResolveInputs, match: str
) -> None:
  catalog = runner.load_catalog(_CATALOG_PATH)
  with pytest.raises(ValueError, match=match):
    runner.resolve_matrix(catalog, bad_inputs)


@pytest.mark.parametrize(
    "ref", ["main", "v0.1.0", "refs/heads/release-1", "a" * 40]
)
def test_validate_vllm_ref_accepts_branches_tags_and_shas(ref: str) -> None:
  assert runner.validate_vllm_ref(f" {ref} ") == ref


# ---------------------------------------------------------------------------
# Env override allowlist.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "key",
    [
        "BASH_ENV",
        "ENV",
        "SHELLOPTS",
        "PS4",
        "LD_PRELOAD",
        "LD_LIBRARY_PATH",
        "PATH",
        "PYTHONPATH",
        "PYTHONSTARTUP",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "GOOGLE_APPLICATION_CREDENTIALS",
        "HF_TOKEN",
        "CUSTOM_OUT",
    ],
)
def test_extra_env_rejects_non_allowlisted_vars(key: str) -> None:
  with pytest.raises(ValueError, match="is not allowed"):
    runner.validate_extra_env(json.dumps({key: "x"}))


@pytest.mark.parametrize("key", sorted(runner.RUNNER_MANAGED_ENV))
def test_extra_env_rejects_runner_managed_vars(key: str) -> None:
  with pytest.raises(ValueError, match="runner-managed"):
    runner.validate_extra_env(json.dumps({key: "/elsewhere"}))


def test_extra_env_accepts_allowlisted_names_and_prefixes() -> None:
  env = {
      "BENCHMARK_WARMUP_RUNS": "1",
      "VLLM_USE_V1": "1",
      "XLA_FLAGS": "--xla_dump_to=/tmp/x",
      "LIBTPU_INIT_ARGS": "--xla_tpu_foo=true",
      "TPU_VISIBLE_CHIPS": "0,1",
      "TORCH_TPU_LOG_LEVEL": "INFO",
      "EXTRA_SERVE_ARGS": "--block-size 256",
      "CAPTURE_PROFILE": "1",
      "WORKLOADS": "8192:1024",
      "CONCS": "64",
      "RESULT_DIR": "{results_dir}",
  }
  assert runner.validate_extra_env(json.dumps(env)) == env


# ---------------------------------------------------------------------------
# Wheel input validation.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "match"),
    [
        (
            "gs://attacker-bucket/torch_tpu-1.0-py3-none-any.whl",
            "must be under one of",
        ),
        (
            "gs://torch-tpu-ci-transient/other/torch_tpu-1.0-py3-none-any.whl",
            "must be under one of",
        ),
        (_CI_WHEEL_DIR + "x/torch_tpu-*.whl", "wildcard"),
        (_CI_WHEEL_DIR + "x/torch_tpu-[01].whl", "wildcard"),
        (_CI_WHEEL_DIR + "x/torch_tpu-1?.whl", "wildcard"),
        (_CI_WHEEL_DIR + "../evil/torch_tpu-1.0-py3-none-any.whl", "'..'"),
        (_CI_WHEEL_DIR + "x/torch_tpu-1.0.tar.gz", "torch_tpu-\\*.whl"),
        (_CI_WHEEL_DIR + "x/evil-1.0-py3-none-any.whl", "torch_tpu-\\*.whl"),
        (_CI_WHEEL_DIR + "x/", "torch_tpu-\\*.whl"),
        (_CI_WHEEL_DIR + "x\t/torch_tpu-1.0.whl", "control characters"),
        (_CI_WHEEL_DIR + "x/torch_tpu-1.0.whl\nfoo", "single line"),
        ("/local/torch_tpu-1.0.whl", "must be a gs:// URI"),
    ],
)
def test_validate_wheel_input_rejects_untrusted_or_ambiguous_uris(
    value: str, match: str
) -> None:
  with pytest.raises(ValueError, match=match):
    runner.validate_wheel_input("torch_tpu_wheel", value)


@pytest.mark.parametrize(
    "value", ["", "  ", "container", _EXP_WHEEL, _BASE_WHEEL]
)
def test_validate_wheel_input_accepts_trusted_inputs(value: str) -> None:
  assert runner.validate_wheel_input("torch_tpu_wheel", value) == value.strip()


# ---------------------------------------------------------------------------
# Image allowlist and digest pinning.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "image",
    [
        "docker.io/vllm/vllm-torchtpu:nightly",
        f"docker.io/vllm/vllm-torchtpu@{_DIGEST}",
        f"docker.io/vllm/vllm-torchtpu:nightly@{_DIGEST}",
        (
            "us-docker.pkg.dev/ml-oss-artifacts-published/ml-public-container/"
            "vllm-torchtpu:2026-12-01"
        ),
    ],
)
def test_validate_image_accepts_allowlisted_images(image: str) -> None:
  runner.validate_image(image)


@pytest.mark.parametrize(
    "image",
    [
        "docker.io/vllm/vllm-torchtpu-other:latest",
        "docker.io/vllm/vllm-torchtpu",
        "docker.io/vllm/vllm-torchtpu/../evil:latest",
        "docker.io/vllm/vllm-torchtpu@sha256:abc",
        "us-docker.pkg.dev/ml-oss-artifacts-published-evil/x:latest",
        "us-docker.pkg.dev/ml-oss-artifacts-published/../evil/x:latest",
        "us-docker.pkg.dev/ml-oss-artifacts-published:latest",
        "evil.example.com/docker.io/vllm/vllm-torchtpu:nightly",
    ],
)
def test_validate_image_rejects_lookalike_images(image: str) -> None:
  with pytest.raises(ValueError, match="not in an allowed registry"):
    runner.validate_image(image)


def test_pin_image_digest_keeps_tag_and_appends_digest() -> None:
  assert (
      runner.pin_image_digest("docker.io/vllm/vllm-torchtpu:nightly", _DIGEST)
      == f"docker.io/vllm/vllm-torchtpu:nightly@{_DIGEST}"
  )
  assert (
      runner.pin_image_digest(
          f"docker.io/vllm/vllm-torchtpu@{_DIGEST}", f"{_DIGEST}\n"
      )
      == f"docker.io/vllm/vllm-torchtpu@{_DIGEST}"
  )


@pytest.mark.parametrize(
    ("image", "digest", "match"),
    [
        ("docker.io/vllm/vllm-torchtpu:nightly", "null", "sha256:<64 hex>"),
        ("docker.io/vllm/vllm-torchtpu:nightly", "", "sha256:<64 hex>"),
        (
            f"docker.io/vllm/vllm-torchtpu@{_DIGEST}",
            _OTHER_DIGEST,
            "but the registry resolved",
        ),
        ("docker.io/vllm/other:nightly", _DIGEST, "not in an allowed registry"),
    ],
)
def test_pin_image_digest_rejects_bad_inputs(
    image: str, digest: str, match: str
) -> None:
  with pytest.raises(ValueError, match=match):
    runner.pin_image_digest(image, digest)


def test_main_pin_image_prints_pinned_reference(
    capsys: pytest.CaptureFixture[str],
) -> None:
  rc = runner.main([
      "pin-image",
      "--image",
      "docker.io/vllm/vllm-torchtpu:nightly",
      "--digest",
      _DIGEST,
  ])
  assert rc == 0
  assert capsys.readouterr().out.strip() == (
      f"docker.io/vllm/vllm-torchtpu:nightly@{_DIGEST}"
  )


# ---------------------------------------------------------------------------
# Catalog defaults.
# ---------------------------------------------------------------------------


def _write_catalog(
    tmp_path: pathlib.Path, benchmark: dict[str, Any], **overrides: Any
) -> pathlib.Path:
  catalog = {
      "default_runner": "linux-x86-tpu7x-224-4tpu",
      "default_script": _SCRIPT,
      "default_result_filename_regex": _RESULT_REGEX,
      "default_timeout_minutes": 77,
      "collections": {"all": ["bench"]},
      "benchmarks": {"bench": benchmark},
  }
  catalog.update(overrides)
  path = tmp_path / "catalog.json"
  path.write_text(json.dumps(catalog), encoding="utf-8")
  return path


def test_catalog_entries_inherit_catalog_defaults(
    tmp_path: pathlib.Path,
) -> None:
  catalog = runner.load_catalog(
      _write_catalog(tmp_path, {"args": ["--config", "x"]})
  )

  resolved = runner.resolve_matrix(
      catalog, runner.ResolveInputs(benchmarks="bench")
  )

  item = resolved["matrix"]["benchmark"][0]
  assert item["runner"] == "linux-x86-tpu7x-224-4tpu"
  assert item["timeout_minutes"] == 77
  spec = json.loads(item["spec_json"])
  assert spec["script"] == _SCRIPT
  assert spec["result_filename_regex"] == _RESULT_REGEX
  assert spec["env"] == {}


@pytest.mark.parametrize(
    ("benchmark", "overrides", "match"),
    [
        ({}, {"default_timeout_minutes": 0}, "default_timeout_minutes"),
        ({}, {"default_timeout_minutes": "10"}, "default_timeout_minutes"),
        ({}, {"default_result_filename_regex": ""}, "default_result_filename"),
        ({}, {"default_result_filename_regex": "("}, "not a valid regex"),
        ({"timeout_minutes": -1}, {}, "timeout_minutes"),
        ({"env": {"BASH_ENV": "/tmp/x"}}, {}, "is not allowed"),
        ({"env": {"RESULTS_DIR": "/tmp/x"}}, {}, "runner-managed"),
        ({"runner": "ubuntu-latest"}, {}, "unknown runner"),
    ],
)
def test_load_catalog_rejects_invalid_entries_and_defaults(
    tmp_path: pathlib.Path,
    benchmark: dict[str, Any],
    overrides: dict[str, Any],
    match: str,
) -> None:
  with pytest.raises(ValueError, match=match):
    runner.load_catalog(_write_catalog(tmp_path, benchmark, **overrides))


# ---------------------------------------------------------------------------
# Result collection.
# ---------------------------------------------------------------------------


def test_collect_results_filters_warmup_and_normalizes_timestamps(
    tmp_path: pathlib.Path,
) -> None:
  base_r1 = tmp_path / "baseline_r1"
  exp_r1 = tmp_path / "experiment_r1"
  base_r1.mkdir()
  exp_r1.mkdir()

  (base_r1 / "isl1024_osl1024_c8.json").write_text(
      json.dumps({"output_throughput": 100.0, "median_tpot_ms": 4.0}),
      encoding="utf-8",
  )
  (base_r1 / "isl1024_osl1024_c8.warmup1.json").write_text(
      json.dumps({"output_throughput": 10.0}),
      encoding="utf-8",
  )
  (base_r1 / "isl1024_osl1024_c8.profile.json").write_text(
      json.dumps({"output_throughput": 50.0}),
      encoding="utf-8",
  )
  (exp_r1 / "isl1024_osl1024_c8.json").write_text(
      json.dumps({"output_throughput": 110.0, "median_tpot_ms": 3.6}),
      encoding="utf-8",
  )

  rounds = runner.collect_round_results(tmp_path, _RESULT_REGEX)
  assert list(rounds["baseline_r1"].keys()) == ["isl1024_osl1024_c8"]
  assert list(rounds["experiment_r1"].keys()) == ["isl1024_osl1024_c8"]

  assert (
      runner.normalize_cell_name("qwen3.5_isl8192_osl1024_conc64_1201-1330")
      == "qwen3.5_isl8192_osl1024_conc64"
  )


# ---------------------------------------------------------------------------
# run: hermetic fake TPU host.
# ---------------------------------------------------------------------------


def _write_torch_tpu(site: pathlib.Path, *, version: str, marker: str) -> None:
  """Writes a minimal installed torch_tpu distribution into `site`."""
  for path in site.glob("torch_tpu*"):
    if path.is_dir():
      shutil.rmtree(path)
    else:
      path.unlink()
  pkg = site / "torch_tpu"
  pkg.mkdir(parents=True)
  (pkg / "__init__.py").write_text(f"MARKER = {marker!r}\n", encoding="utf-8")
  dist_info = site / f"torch_tpu-{version}.dist-info"
  dist_info.mkdir()
  (dist_info / "METADATA").write_text(
      f"Metadata-Version: 2.1\nName: torch_tpu\nVersion: {version}\n",
      encoding="utf-8",
  )


@dataclasses.dataclass
class _FakeTpuHost:
  """A hermetic stand-in for the vllm-torchtpu container on a TPU runner."""

  tmp_path: pathlib.Path
  site_packages: pathlib.Path
  gcs: fakes.FakeGcs
  shell: fakes.FakeSubprocessRunner
  vllm_dir: pathlib.Path
  work_dir: pathlib.Path
  shm_cache_link: pathlib.Path
  libtpu_lock_dir: pathlib.Path
  benchmark_calls: list[dict[str, Any]] = dataclasses.field(
      default_factory=list
  )

  @property
  def script_path(self) -> pathlib.Path:
    return self.vllm_dir / _SCRIPT

  def installed_marker(self) -> str:
    text = (self.site_packages / "torch_tpu" / "__init__.py").read_text(
        encoding="utf-8"
    )
    return text.split("=", 1)[1].strip().strip("'")

  def run_context(
      self,
      *,
      arms: tuple[tuple[str, str], ...],
      env: dict[str, str] | None = None,
      script: str = _SCRIPT,
      repeats: int = 1,
      summary_file: pathlib.Path | None = None,
  ) -> runner.RunContext:
    spec = runner.BenchmarkEntry(
        name="qwen3-0.6b-tp1",
        runner="linux-x86-tpu7x-56-1tpu",
        script=script,
        args=("--config", "qwen3-0.6b-tp1", "--results-dir", "{results_dir}"),
        env=env if env is not None else {"BENCHMARK_WARMUP_RUNS": "1"},
        result_filename_regex=_RESULT_REGEX,
        timeout_minutes=45,
    )
    return runner.RunContext(
        spec=spec,
        arms=arms,
        arm_descriptions=dict(arms),
        repeats=repeats,
        vllm_dir=self.vllm_dir,
        work_dir=self.work_dir,
        image="docker.io/vllm/vllm-torchtpu:nightly",
        summary_file=summary_file,
        shm_cache_link=self.shm_cache_link,
        libtpu_lock_dir=self.libtpu_lock_dir,
    )


@pytest.fixture(name="tpu_host")
def _tpu_host_fixture(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> _FakeTpuHost:
  site = tmp_path / "site-packages"
  site.mkdir()
  _write_torch_tpu(site, version="1.0.0", marker="container")
  monkeypatch.syspath_prepend(str(site))
  # Guard: everything below mutates only this fake site-packages.
  assert runner._locate_torch_tpu_site_packages() == site.resolve()

  vllm_dir = tmp_path / "vllm-torchtpu"
  for rel in (_SCRIPT, _CLEANUP_SCRIPT):
    (vllm_dir / rel).parent.mkdir(parents=True, exist_ok=True)
    (vllm_dir / rel).write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")

  lock_dir = tmp_path / "host_tmp"
  lock_dir.mkdir()
  shm_dir = tmp_path / "dev_shm"
  shm_dir.mkdir()

  host = _FakeTpuHost(
      tmp_path=tmp_path,
      site_packages=site,
      gcs=fakes.FakeGcs(tmp_path / "gcs"),
      shell=fakes.FakeSubprocessRunner(),
      vllm_dir=vllm_dir,
      work_dir=tmp_path / "work",
      shm_cache_link=shm_dir / "torch_tpu_cache",
      libtpu_lock_dir=lock_dir,
  )
  host.gcs.write(_EXP_WHEEL, b"experiment wheel")
  host.gcs.write(_BASE_WHEEL, b"baseline wheel")

  def gcloud_download(call: fakes.FakeCall) -> fakes.FakeResult:
    src, dst = call.args[3:5]
    if not host.gcs.exists(src):
      return fakes.FakeResult(1, stderr=f"NotFound: {src}\n")
    name = src.rsplit("/", 1)[-1]
    (pathlib.Path(dst) / name).write_bytes(host.gcs.read(src))
    return fakes.FakeResult()

  def pip_install(call: fakes.FakeCall) -> None:
    wheel = pathlib.Path(call.args[-1])
    _write_torch_tpu(site, version=wheel.name.split("-")[1], marker=wheel.name)

  def benchmark_script(call: fakes.FakeCall) -> None:
    res_dir = pathlib.Path(call.args[-1])
    host.benchmark_calls.append({
        "round": res_dir.name,
        "torch_tpu": host.installed_marker(),
        "env": dict(call.env or {}),
        "cwd": call.cwd,
    })
    is_exp = res_dir.name.startswith("experiment")
    payload = {
        "output_throughput": 3100.0 if is_exp else 2900.0,
        "total_token_throughput": 6200.0 if is_exp else 5800.0,
        "request_throughput": 3.0 if is_exp else 2.8,
        "median_ttft_ms": 18.0 if is_exp else 19.0,
        "median_tpot_ms": 2.5 if is_exp else 2.7,
        "p99_itl_ms": 3.3 if is_exp else 3.5,
        "completed": 320,
    }
    (res_dir / "isl1024_osl1024_c8.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )

  host.shell.on(["gcloud", "storage", "cp"], gcloud_download)
  host.shell.on([*_PIP, "install"], pip_install)
  host.shell.on(["bash", "--", str(host.script_path)], benchmark_script)
  host.shell.on(["bash", "--", str(vllm_dir / _CLEANUP_SCRIPT)])
  monkeypatch.setattr(runner.subprocess, "run", host.shell)
  return host


def test_execute_benchmark_run_ab_end_to_end(tpu_host: _FakeTpuHost) -> None:
  summary_file = tpu_host.tmp_path / "gh_summary.md"
  stale_lock = tpu_host.libtpu_lock_dir / "libtpu_lockfile"
  stale_lock.write_text("", encoding="utf-8")
  ctx = tpu_host.run_context(
      arms=(("baseline", "container"), ("experiment", _EXP_WHEEL)),
      env={"BENCHMARK_WARMUP_RUNS": "1", "BENCHMARK_OUT": "{results_dir}"},
      repeats=2,
      summary_file=summary_file,
  )

  rc = runner.execute_benchmark_run(ctx)

  assert rc == 0
  exp_wheel_name = _EXP_WHEEL.rsplit("/", 1)[-1]
  assert [(c["round"], c["torch_tpu"]) for c in tpu_host.benchmark_calls] == [
      ("baseline_r1", "container"),
      ("experiment_r1", exp_wheel_name),
      ("baseline_r2", "container"),
      ("experiment_r2", exp_wheel_name),
  ]
  results_root = tpu_host.work_dir / "results"
  for call in tpu_host.benchmark_calls:
    res_dir = str(results_root / call["round"])
    assert call["env"]["BENCHMARK_OUT"] == res_dir
    assert call["env"]["RESULTS_DIR"] == res_dir
    assert call["env"]["TMPDIR"] == str(tpu_host.work_dir / "tmp")
    assert call["cwd"] == str(tpu_host.vllm_dir)
  # The wheel is downloaded once and reused; it is reinstalled every round.
  assert len(tpu_host.shell.commands("gcloud")) == 1
  assert len(tpu_host.shell.commands(*_PIP)) == 2
  assert (tpu_host.work_dir / "orig_torch_tpu.tar").is_file()
  # Host state is confined to the configured paths.
  assert not stale_lock.exists()
  assert tpu_host.shm_cache_link.is_symlink()
  assert tpu_host.shm_cache_link.readlink() == (
      tpu_host.work_dir / "cache" / "torch_tpu_cache"
  )

  report = summary_file.read_text(encoding="utf-8")
  assert "Colocated A/B Benchmark: `qwen3-0.6b-tp1`" in report
  assert "| Output tok/s | 2900.00 | 3100.00 | +6.90% | improved |" in report
  assert "| Med TPOT (ms) | 2.70 | 2.50 | -7.41% | improved |" in report
  assert (results_root / "results.json").is_file()
  assert (results_root / "summary.md").is_file()


def test_execute_benchmark_run_rejects_disallowed_spec_env(
    tpu_host: _FakeTpuHost,
) -> None:
  ctx = tpu_host.run_context(
      arms=(("experiment", _EXP_WHEEL),), env={"LD_PRELOAD": "/tmp/evil.so"}
  )

  with pytest.raises(ValueError, match="is not allowed"):
    runner.execute_benchmark_run(ctx)
  assert tpu_host.shell.calls == []


@pytest.mark.parametrize(
    ("script", "match"),
    [
        ("scripts/../../outside.sh", "must not contain"),
        ("bin/run.sh", "must start with"),
        ("/abs/scripts/run.sh", "safe relative path"),
        ("scripts/escape.sh", "outside"),
        ("scripts/missing.sh", "not found"),
    ],
)
def test_execute_benchmark_run_confines_script_to_scripts_dir(
    tpu_host: _FakeTpuHost, script: str, match: str
) -> None:
  outside = tpu_host.tmp_path / "outside.sh"
  outside.write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
  (tpu_host.vllm_dir / "scripts" / "escape.sh").symlink_to(outside)
  ctx = tpu_host.run_context(arms=(("experiment", _EXP_WHEEL),), script=script)

  with pytest.raises((ValueError, FileNotFoundError), match=match):
    runner.execute_benchmark_run(ctx)
  assert tpu_host.shell.calls == []


def test_execute_benchmark_run_warns_when_shm_link_fails(
    tpu_host: _FakeTpuHost, capsys: pytest.CaptureFixture[str]
) -> None:
  ctx = dataclasses.replace(
      tpu_host.run_context(arms=(("experiment", "container"),)),
      shm_cache_link=tpu_host.tmp_path / "missing_dir" / "torch_tpu_cache",
  )

  assert runner.execute_benchmark_run(ctx) == 0
  assert "::warning::Could not symlink" in capsys.readouterr().out


def test_main_run_single_arm(
    tpu_host: _FakeTpuHost, monkeypatch: pytest.MonkeyPatch
) -> None:
  monkeypatch.setattr(runner, "DEFAULT_SHM_CACHE_LINK", tpu_host.shm_cache_link)
  monkeypatch.setattr(
      runner, "DEFAULT_LIBTPU_LOCK_DIR", tpu_host.libtpu_lock_dir
  )
  stale_lock = tpu_host.libtpu_lock_dir / "libtpu_lockfile"
  stale_lock.write_text("", encoding="utf-8")
  summary_file = tpu_host.tmp_path / "summary.md"
  spec = tpu_host.run_context(arms=(("experiment", _BASE_WHEEL),)).spec

  rc = runner.main([
      "run",
      "--spec-json",
      spec.to_matrix_dict()["spec_json"],
      "--exp-wheel",
      _BASE_WHEEL,
      "--exp-desc",
      "release rc0",
      "--vllm-dir",
      str(tpu_host.vllm_dir),
      "--work-dir",
      str(tpu_host.work_dir),
      "--summary-file",
      str(summary_file),
  ])

  assert rc == 0
  assert [c["round"] for c in tpu_host.benchmark_calls] == ["experiment_r1"]
  assert tpu_host.shm_cache_link.is_symlink()
  assert not stale_lock.exists()
  report = summary_file.read_text(encoding="utf-8")
  assert "Single-Arm Benchmark: `qwen3-0.6b-tp1`" in report
  assert "- **Arm `experiment`:** `release rc0`" in report
  assert "| Output tok/s | 3100.00 |" in report


def test_main_run_rejects_untrusted_wheel(tpu_host: _FakeTpuHost) -> None:
  spec = tpu_host.run_context(arms=(("experiment", "container"),)).spec

  with pytest.raises(ValueError, match="must be under one of"):
    runner.main([
        "run",
        "--spec-json",
        spec.to_matrix_dict()["spec_json"],
        "--exp-wheel",
        "gs://attacker/torch_tpu-9.9-py3-none-any.whl",
        "--work-dir",
        str(tpu_host.work_dir),
    ])
  assert tpu_host.shell.calls == []


# ---------------------------------------------------------------------------
# Wheel install, backup and restore.
# ---------------------------------------------------------------------------


def test_install_arm_wheel_downloads_then_reuses_cached_wheel(
    tpu_host: _FakeTpuHost,
) -> None:
  wheels_dir = tpu_host.tmp_path / "wheels"
  backup_tar = tpu_host.tmp_path / "backup.tar"

  for _ in range(2):
    runner._install_arm_wheel(
        "experiment", _EXP_WHEEL, wheels_dir, backup_tar, None
    )

  wheel_name = _EXP_WHEEL.rsplit("/", 1)[-1]
  arm_dir = wheels_dir / "experiment"
  assert (arm_dir / wheel_name).read_bytes() == b"experiment wheel"
  assert tpu_host.installed_marker() == wheel_name
  assert tpu_host.shell.commands("gcloud") == [
      ("gcloud", "storage", "cp", _EXP_WHEEL, f"{arm_dir}/")
  ]
  pip_calls = tpu_host.shell.commands(*_PIP)
  assert len(pip_calls) == 2
  assert pip_calls[0][-4:] == (
      "--no-cache-dir",
      "--force-reinstall",
      "--no-deps",
      str(arm_dir / wheel_name),
  )


def test_install_arm_wheel_rejects_untrusted_wheel_before_download(
    tpu_host: _FakeTpuHost,
) -> None:
  with pytest.raises(ValueError, match="must be under one of"):
    runner._install_arm_wheel(
        "experiment",
        "gs://attacker/torch_tpu-9.9-py3-none-any.whl",
        tpu_host.tmp_path / "wheels",
        tpu_host.tmp_path / "backup.tar",
        None,
    )
  assert tpu_host.shell.calls == []


def test_install_arm_wheel_requires_exactly_one_wheel(
    tpu_host: _FakeTpuHost,
) -> None:
  arm_dir = tpu_host.tmp_path / "wheels" / "experiment"
  arm_dir.mkdir(parents=True)
  (arm_dir / "torch_tpu-1.0-py3-none-any.whl").write_bytes(b"a")
  (arm_dir / "torch_tpu-2.0-py3-none-any.whl").write_bytes(b"b")

  with pytest.raises(RuntimeError, match="exactly one torch_tpu wheel"):
    runner._install_arm_wheel(
        "experiment",
        _EXP_WHEEL,
        tpu_host.tmp_path / "wheels",
        tpu_host.tmp_path / "backup.tar",
        None,
    )
  assert tpu_host.shell.commands(_PIP[0]) == []


def test_install_arm_wheel_raises_when_download_yields_no_wheel(
    tpu_host: _FakeTpuHost, monkeypatch: pytest.MonkeyPatch
) -> None:
  # gcloud reports success but copies nothing.
  silent = fakes.FakeSubprocessRunner()
  silent.on(["gcloud", "storage", "cp"])
  monkeypatch.setattr(runner.subprocess, "run", silent)

  with pytest.raises(FileNotFoundError, match="No torch_tpu-\\*.whl found"):
    runner._install_arm_wheel(
        "experiment",
        _EXP_WHEEL,
        tpu_host.tmp_path / "wheels",
        tpu_host.tmp_path / "backup.tar",
        None,
    )
  assert silent.commands(_PIP[0]) == []


def test_install_arm_wheel_propagates_gcloud_failure(
    tpu_host: _FakeTpuHost,
) -> None:
  missing = _CI_WHEEL_DIR + "gone/torch_tpu-3.0-py3-none-any.whl"

  with pytest.raises(subprocess.CalledProcessError):
    runner._install_arm_wheel(
        "experiment",
        missing,
        tpu_host.tmp_path / "wheels",
        tpu_host.tmp_path / "backup.tar",
        None,
    )


def test_backup_and_container_restore_round_trip(
    tpu_host: _FakeTpuHost,
) -> None:
  backup_tar = tpu_host.tmp_path / "backup.tar"
  wheels_dir = tpu_host.tmp_path / "wheels"

  site = runner._backup_container_torch_tpu(backup_tar)
  assert site == tpu_host.site_packages.resolve()
  with tarfile.open(backup_tar) as tf:
    assert {m.name.split("/", 1)[0] for m in tf.getmembers()} == {
        "torch_tpu",
        "torch_tpu-1.0.0.dist-info",
    }

  runner._install_arm_wheel(
      "experiment", _EXP_WHEEL, wheels_dir, backup_tar, site
  )
  assert (tpu_host.site_packages / "torch_tpu-2.0.0.dist-info").is_dir()

  runner._install_arm_wheel(
      "baseline", "container", wheels_dir, backup_tar, site
  )

  assert tpu_host.installed_marker() == "container"
  assert sorted(p.name for p in tpu_host.site_packages.iterdir()) == [
      "torch_tpu",
      "torch_tpu-1.0.0.dist-info",
  ]


def test_container_arm_requires_container_torch_tpu(
    tpu_host: _FakeTpuHost,
) -> None:
  with pytest.raises(FileNotFoundError, match="container-bundled torch_tpu"):
    runner._install_arm_wheel(
        "baseline",
        "container",
        tpu_host.tmp_path / "wheels",
        tpu_host.tmp_path / "backup.tar",
        None,
    )


# ---------------------------------------------------------------------------
# main resolve.
# ---------------------------------------------------------------------------


def test_main_resolve_writes_github_outputs(tmp_path: pathlib.Path) -> None:
  output_path = tmp_path / "github_output"

  rc = runner.main([
      "resolve",
      "--catalog",
      str(_CATALOG_PATH),
      "--benchmarks",
      "qwen3-0.6b-tp1",
      "--vllm-ref",
      "main",
      "--torch-tpu-wheel",
      _EXP_WHEEL,
      "--github-output",
      str(output_path),
  ])

  assert rc == 0
  outputs = dict(
      line.split("=", 1)
      for line in output_path.read_text(encoding="utf-8").splitlines()
  )
  assert outputs["ab_mode"] == "false"
  assert outputs["need_exp_wheel_build"] == "false"
  assert outputs["need_base_wheel_build"] == "false"
  assert outputs["vllm_image"] == "docker.io/vllm/vllm-torchtpu:nightly"
  assert outputs["vllm_ref"] == "main"
  assert outputs["repeats"] == "1"
  assert outputs["exp_wheel"] == _EXP_WHEEL
  assert outputs["base_wheel"] == ""
  assert outputs["baseline_ref"] == ""
  matrix = json.loads(outputs["matrix"])
  assert [b["name"] for b in matrix["benchmark"]] == ["qwen3-0.6b-tp1"]


def test_main_resolve_accepts_dash_prefixed_custom_args(
    tmp_path: pathlib.Path,
) -> None:
  output_path = tmp_path / "github_output"

  rc = runner.main([
      "resolve",
      f"--catalog={_CATALOG_PATH}",
      "--benchmarks=qwen3-0.6b-tp1",
      "--custom-args=--max-model-len 4096",
      '--extra-env-json={"EXTRA_SERVE_ARGS": "--block-size 256"}',
      "--vllm-ref=",
      f"--github-output={output_path}",
  ])

  assert rc == 0
  outputs = dict(
      line.split("=", 1)
      for line in output_path.read_text(encoding="utf-8").splitlines()
  )
  spec = json.loads(json.loads(outputs["matrix"])["benchmark"][0]["spec_json"])
  assert spec["args"][-2:] == ["--max-model-len", "4096"]
  assert spec["env"]["EXTRA_SERVE_ARGS"] == "--block-size 256"


if __name__ == "__main__":
  sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
