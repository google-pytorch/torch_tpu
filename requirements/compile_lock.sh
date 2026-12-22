#!/bin/bash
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

# Shared wrapper around `uv pip compile` for locking TorchTPU dependencies
# against PyTorch 2.15+ (e.g. --resolution highest or pinned 2.15+ releases).
# Centralizes the shared platform, override, and per-Python constraint flags so
# release_candidate_tests.yml, nightly_unpinned_deps.yml, and
# lock_environments.sh cannot drift apart. Relative `--output-file` paths are
# resolved against the caller's working directory before `cd` to the repo root.
#
# Usage:
#   ./requirements/compile_lock.sh --python-version 3.14 [--output-file PATH] [uv-pip-compile-args...]

set -euo pipefail

caller_pwd=$(pwd -P)
script_dir=$(dirname "$(readlink -f "$0")")
repo_root=$(readlink -f "$script_dir/..")

PYTHON_PLATFORM="x86_64-manylinux_2_31"
# TODO(b/571957709): Remove --overrides requirements/overrides_3_15.txt once
# the Python 3.15 dependency overrides (tracked by
# ci/tools/check_dependency_caveats.py) are no longer required. Pass
# overrides_3_15.txt so Python 3.15 excludes packages without cp315 wheels and
# all Python versions resolve torchax>=0.0.14.dev20261002 alongside PyTorch >= 2.15
# (torchax<=0.0.13 uses removed aten.prod.dim_Dimname / aten.qr).
SHARED_OVERRIDES="requirements/overrides_3_15.txt"

PYTHON_VERSION=""
OUTPUT_FILE=""
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --python-version)
      if [[ $# -lt 2 ]]; then
        echo "ERROR: --python-version requires a value." >&2
        exit 2
      fi
      PYTHON_VERSION="$2"
      shift 2
      ;;
    --python-version=*)
      PYTHON_VERSION="${1#*=}"
      shift
      ;;
    --output-file)
      if [[ $# -lt 2 ]]; then
        echo "ERROR: --output-file requires a value." >&2
        exit 2
      fi
      OUTPUT_FILE="$2"
      shift 2
      ;;
    --output-file=*)
      OUTPUT_FILE="${1#*=}"
      shift
      ;;
    *)
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ -z "$PYTHON_VERSION" ]]; then
  echo "ERROR: --python-version is required." >&2
  echo "Usage: $0 --python-version <ver> [--output-file <path>] [uv-pip-compile-args...]" >&2
  exit 2
fi

PYTHON_VERSION_UND="${PYTHON_VERSION//./_}"
if [[ -z "$OUTPUT_FILE" ]]; then
  OUTPUT_FILE="requirements/requirements_${PYTHON_VERSION_UND}.txt"
elif [[ "$OUTPUT_FILE" != /* && "$caller_pwd" != "$repo_root" ]]; then
  # Only absolutize relative paths when invoked outside repo_root; keeping
  # repo-root-relative paths avoids embedding developer/CitC paths in
  # `uv pip compile`'s generated lockfile header.
  OUTPUT_FILE="${caller_pwd}/${OUTPUT_FILE}"
fi

cd "$repo_root"

LOCK_ARGS=(--overrides "$SHARED_OVERRIDES")
if [[ -f "requirements/constraints_${PYTHON_VERSION_UND}.txt" ]]; then
  LOCK_ARGS+=(--constraint "requirements/constraints_${PYTHON_VERSION_UND}.txt")
fi

uv pip compile pyproject.toml \
  --all-extras \
  --python-version "$PYTHON_VERSION" \
  --python-platform "$PYTHON_PLATFORM" \
  "${LOCK_ARGS[@]}" \
  "${EXTRA_ARGS[@]}" \
  --generate-hashes \
  --output-file "$OUTPUT_FILE"
