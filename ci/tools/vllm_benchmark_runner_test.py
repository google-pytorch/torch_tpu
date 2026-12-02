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

import json
import pathlib
import shlex
import subprocess
import sys
from typing import Final
from unittest import mock

import pytest
from ci.tools import vllm_benchmark_runner as runner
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
  wf = yaml.safe_load(_WORKFLOW_PATH.read_text(encoding="utf-8"))
  # PyYAML 1.1 parses bare `on:` as boolean True.
  triggers = wf.get("on", wf.get(True))
  assert isinstance(triggers, dict)
  assert list(triggers.keys()) == [
      "workflow_dispatch"
  ], "vllm_benchmark.yml must only trigger on manual workflow_dispatch"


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
          torch_tpu_wheel="gs://bucket/exp.whl",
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
  assert spec["script"] == "scripts/vllm/benchmarking/run_benchmarks.sh"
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
            runner.ResolveInputs(extra_env_json=json.dumps(["not", "dict"])),
            "must be a JSON object",
        ),
        (
            runner.ResolveInputs(extra_env_json=json.dumps({"BAD-KEY": "1"})),
            "invalid env var name",
        ),
        (
            runner.ResolveInputs(extra_env_json=json.dumps({"OK": 123})),
            "must be a string",
        ),
        (
            runner.ResolveInputs(torch_tpu_wheel="https://example.com/a.whl"),
            "must be a gs:// URI",
        ),
        (
            runner.ResolveInputs(
                torch_tpu_wheel="gs://b/same.whl",
                baseline_torch_tpu_wheel="gs://b/same.whl",
            ),
            "must differ for A/B",
        ),
        (
            runner.ResolveInputs(vllm_ref="-malicious"),
            "single git ref",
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
    ],
)
def test_resolve_rejects_invalid_inputs(
    bad_inputs: runner.ResolveInputs, match: str
) -> None:
  catalog = runner.load_catalog(_CATALOG_PATH)
  with pytest.raises(ValueError, match=match):
    runner.resolve_matrix(catalog, bad_inputs)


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

  rounds = runner.collect_round_results(tmp_path, r"^isl\d+_osl\d+_c\d+\.json$")
  assert list(rounds["baseline_r1"].keys()) == ["isl1024_osl1024_c8"]
  assert list(rounds["experiment_r1"].keys()) == ["isl1024_osl1024_c8"]

  assert (
      runner.normalize_cell_name("qwen3.5_isl8192_osl1024_conc64_1201-1330")
      == "qwen3.5_isl8192_osl1024_conc64"
  )


def test_execute_benchmark_run_ab_end_to_end(tmp_path: pathlib.Path) -> None:
  vllm_dir = tmp_path / "vllm-torchtpu"
  script_path = vllm_dir / "scripts/vllm/benchmarking/run_benchmarks.sh"
  script_path.parent.mkdir(parents=True)
  script_path.write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")

  work_dir = tmp_path / "work"
  summary_file = tmp_path / "gh_summary.md"

  spec = runner.BenchmarkEntry(
      name="qwen3-0.6b-tp1",
      runner="linux-x86-tpu7x-56-1tpu",
      script="scripts/vllm/benchmarking/run_benchmarks.sh",
      args=("--config", "qwen3-0.6b-tp1", "--results-dir", "{results_dir}"),
      env={"BENCHMARK_WARMUP_RUNS": "1", "CUSTOM_OUT": "{results_dir}"},
      result_filename_regex=r"^isl\d+_osl\d+_c\d+\.json$",
      timeout_minutes=45,
  )
  ctx = runner.RunContext(
      spec=spec,
      arms=(("baseline", "container"), ("experiment", "gs://b/exp.whl")),
      arm_descriptions={
          "baseline": "container",
          "experiment": "gs://b/exp.whl",
      },
      repeats=2,
      vllm_dir=vllm_dir,
      work_dir=work_dir,
      image="docker.io/vllm/vllm-torchtpu:nightly",
      summary_file=summary_file,
  )

  call_order: list[str] = []

  def fake_run_subprocess(cmd, *, cwd=None, env=None, check=True):
    del cwd, check
    if cmd[0] == "bash" and str(script_path) == cmd[1]:
      res_dir = pathlib.Path(cmd[-1])
      assert env is not None
      assert env["CUSTOM_OUT"] == str(res_dir)
      assert env["BENCHMARK_WARMUP_RUNS"] == "1"
      call_order.append(res_dir.name)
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
    return subprocess.CompletedProcess(args=list(cmd), returncode=0)

  with (
      mock.patch.object(
          runner, "_run_subprocess", side_effect=fake_run_subprocess
      ),
      mock.patch.object(runner, "_install_arm_wheel"),
      mock.patch.object(
          runner, "_backup_container_torch_tpu", return_value=None
      ),
  ):
    rc = runner.execute_benchmark_run(ctx)

  assert rc == 0
  assert call_order == [
      "baseline_r1",
      "experiment_r1",
      "baseline_r2",
      "experiment_r2",
  ]
  report = summary_file.read_text(encoding="utf-8")
  assert "Colocated A/B Benchmark: `qwen3-0.6b-tp1`" in report
  assert "| Output tok/s | 2900.00 | 3100.00 | +6.90% | improved |" in report
  assert "| Med TPOT (ms) | 2.70 | 2.50 | -7.41% | improved |" in report
  assert (work_dir / "results" / "results.json").is_file()
  assert (work_dir / "results" / "summary.md").is_file()


if __name__ == "__main__":
  sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
