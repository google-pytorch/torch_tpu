#!/bin/bash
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

# This script is used to lock the environments in the torch_tpu repository.
#
# Dependencies are defined in the standard pyproject.toml file. uv allows
# dependencies to be locked in version-specific requirements_3_x.txt formats
# (e.g., requirements_3_12.txt).
#
# Usage:
#   Install uv following the instructions if you haven't already:
#     https://docs.astral.sh/uv/getting-started/installation/
#   Navigate to the directory containing the pyproject.toml file.
#   Run this script.
#     $ ./requirements/lock_environments.sh

set -e

script_dir=$(dirname "$(readlink -f "$0")")
working_dir="$script_dir/.."
cd "$working_dir"

PYTHON_PLATFORM="x86_64-manylinux_2_31"

verify_pinned_torch() {
  local req_file="$1"
  local expected_torch="$2"
  local pinned
  pinned=$(grep -m1 '^torch==' "$req_file" | awk '{print $1}' | cut -d'=' -f3 | cut -d'+' -f1)
  if [ "$pinned" != "$expected_torch" ]; then
    echo "ERROR: $req_file pins torch==$pinned, but expected torch==$expected_torch" >&2
    echo "(from bazel/pytorch_versions.bzl)." >&2
    exit 1
  fi
}

# Capture the pinned transformers version for the benchmark locks before the
# lowest-direct loop below deletes and regenerates requirements_3_14.txt down
# to pyproject.toml's floor.
LATEST_PYTHON_VERSION="3.14"
latest_version_und=$(echo "$LATEST_PYTHON_VERSION" | tr '.' '_')
BENCHMARK_TRANSFORMERS=$(sed -nE 's/^transformers==([^[:space:]\\]+).*/\1/p' "requirements/requirements_${latest_version_und}.txt" | head -n 1)

# Loop over supported Python versions and generate the full-environment locks.
for version in "3.11" "3.12" "3.13" "3.14" "3.15"; do
  version_und=$(echo "$version" | tr '.' '_')
  EXTRA_LOCK_ARGS=()
  if [ -f "requirements/constraints_${version_und}.txt" ]; then
    EXTRA_LOCK_ARGS+=(--constraint "requirements/constraints_${version_und}.txt")
  fi
  if [ -f "requirements/overrides_${version_und}.txt" ]; then
    EXTRA_LOCK_ARGS+=(--overrides "requirements/overrides_${version_und}.txt")
  fi
  EXPECTED_TORCH=$(uv run --no-project bazel/pytorch_versions.py --python-version "$version" DEFAULT_TORCH_VERSION)

  REQUIREMENTS_FILE="requirements/requirements_${version_und}.txt"

  echo "Generating lock file for Python $version -> $REQUIREMENTS_FILE"
  if [ -f "$REQUIREMENTS_FILE" ]; then
    rm "$REQUIREMENTS_FILE"
  fi

  # See https://docs.astral.sh/uv/reference/cli/#uv-pip-compile for more details.
  uv pip compile pyproject.toml \
    --all-extras \
    --python-version "$version" \
    --python-platform "$PYTHON_PLATFORM" \
    --resolution lowest-direct \
    --generate-hashes \
    "${EXTRA_LOCK_ARGS[@]}" \
    --output-file "$REQUIREMENTS_FILE"
  verify_pinned_torch "$REQUIREMENTS_FILE" "$EXPECTED_TORCH"

  REQUIREMENTS_CUDA_FILE="requirements/requirements_cuda_${version_und}.txt"
  echo "Generating CUDA lock file for Python $version -> $REQUIREMENTS_CUDA_FILE"
  if [ -f "$REQUIREMENTS_CUDA_FILE" ]; then
    rm "$REQUIREMENTS_CUDA_FILE"
  fi

  # --no-sources ignores the [tool.uv.sources] pytorch-cpu index pins, so
  # torch resolves as the CUDA build from PyPI instead of the +cpu wheel.
  uv pip compile pyproject.toml \
    --no-sources \
    --all-extras \
    --python-version "$version" \
    --python-platform "$PYTHON_PLATFORM" \
    --resolution lowest-direct \
    --generate-hashes \
    --index-url https://pypi.org/simple \
    "${EXTRA_LOCK_ARGS[@]}" \
    --output-file "$REQUIREMENTS_CUDA_FILE"
  verify_pinned_torch "$REQUIREMENTS_CUDA_FILE" "$EXPECTED_TORCH"
done

# Full-environment lock for DEFAULT_PYTHON_VERSION pinning the upper bound of
# all dependencies. Kept at 3.14 (DEFAULT_PYTHON_VERSION in
# bazel/supported_python_versions.bzl) while Python 3.15 requires package
# exclusions in requirements/overrides_3_15.txt; passes overrides_3_15.txt so
# torchax resolves to the PyTorch-2.15-compatible 0.0.14 pre-release.
REQUIREMENTS_FILE="requirements/requirements_${latest_version_und}_latest.txt"

echo "Generating latest lock file for Python $LATEST_PYTHON_VERSION -> $REQUIREMENTS_FILE"
if [ -f "$REQUIREMENTS_FILE" ]; then
  rm "$REQUIREMENTS_FILE"
fi

uv pip compile pyproject.toml \
  --all-extras \
  --python-version "$LATEST_PYTHON_VERSION" \
  --python-platform "$PYTHON_PLATFORM" \
  --resolution highest \
  --generate-hashes \
  --overrides requirements/overrides_3_15.txt \
  --output-file "$REQUIREMENTS_FILE"

# Benchmark locks (CPU and CUDA) on DEFAULT_PYTHON_VERSION, anchored to
# perflab/benchmark_registry.pbtxt (torch, libtpu) and
# requirements/requirements_3_14.txt (transformers), with all other dependencies
# resolved at --resolution highest against PyPI so CPU and CUDA share identical
# non-CUDA package versions.
REGISTRY_FILE="perflab/benchmark_registry.pbtxt"
[ -f "$REGISTRY_FILE" ] || REGISTRY_FILE="../$REGISTRY_FILE"
if [ ! -f "$REGISTRY_FILE" ]; then
  echo "ERROR: could not find perflab/benchmark_registry.pbtxt." >&2
  exit 1
fi
BENCHMARK_TORCH=$(sed -nE 's/.*key: "torch_spec" value: "torch==([^"]+)".*/\1/p' "$REGISTRY_FILE" | head -n 1)
BENCHMARK_LIBTPU=$(sed -nE 's/.*key: "libtpu_spec" value: "libtpu==([^"]+)".*/\1/p' "$REGISTRY_FILE" | head -n 1)
if [ -z "$BENCHMARK_TORCH" ] || [ -z "$BENCHMARK_LIBTPU" ] || [ -z "$BENCHMARK_TRANSFORMERS" ]; then
  echo "ERROR: failed to extract benchmark pins (torch='$BENCHMARK_TORCH', libtpu='$BENCHMARK_LIBTPU', transformers='$BENCHMARK_TRANSFORMERS')." >&2
  exit 1
fi
BENCHMARK_PINS=$(printf 'torch==%s\nlibtpu==%s\ntransformers==%s\n' \
  "$BENCHMARK_TORCH" "$BENCHMARK_LIBTPU" "$BENCHMARK_TRANSFORMERS")
for prefix in "requirements_benchmark" "requirements_benchmark_cuda"; do
  BENCHMARK_FILE="requirements/${prefix}_${latest_version_und}.txt"
  EXTRA_LOCK_ARGS=()
  if [ "$prefix" = "requirements_benchmark_cuda" ]; then
    EXTRA_LOCK_ARGS=(--no-sources)
  fi
  echo "Generating benchmark lock file -> $BENCHMARK_FILE"
  rm -f "$BENCHMARK_FILE"
  uv pip compile pyproject.toml \
    "${EXTRA_LOCK_ARGS[@]}" \
    --all-extras \
    --python-version "$LATEST_PYTHON_VERSION" \
    --python-platform "$PYTHON_PLATFORM" \
    --resolution highest \
    --generate-hashes \
    --index-url https://pypi.org/simple \
    --custom-compile-command "./requirements/lock_environments.sh" \
    --overrides requirements/overrides_3_15.txt \
    --constraint - \
    --output-file "$BENCHMARK_FILE" <<< "$BENCHMARK_PINS"
done

# Torch-only locks for the extra PyTorch versions the multi-ABI wheel ships a
# glue for. The default version's torch is already pinned by the full locks
# above (it comes from pyproject.toml), so only the extras need a standalone
# lock. The version list is read from the single source of truth in
# //bazel:pytorch_versions.bzl so it stays in step with the pip hubs in
# MODULE.bazel.
for version in $(uv run --no-project bazel/pytorch_versions.py EXTRA_PYTORCH_VERSIONS); do
  version_und=$(echo "$version" | tr '.' '_')
  REQUIREMENTS_FILE="requirements/requirements_torch_${version_und}.txt"

  echo "Generating torch-only lock for PyTorch $version -> $REQUIREMENTS_FILE"
  if [ -f "$REQUIREMENTS_FILE" ]; then
    rm "$REQUIREMENTS_FILE"
  fi

  # Lock torch itself and nothing else: torch's runtime dependencies are
  # ABI-independent and already covered by the full environment locks above, so
  # --no-deps keeps this file to just "torch==<version>+cpu". --universal lists
  # every wheel for the version (all supported Python versions and platforms);
  # pip/rules_python selects the matching wheel at fetch time.
  # --index-strategy unsafe-best-match lets the "+cpu" local build resolve from
  # the PyTorch CPU index while PyPI stays the primary index.
  uv pip compile - \
    --no-deps \
    --index-url https://pypi.org/simple \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    --python-platform "$PYTHON_PLATFORM" \
    --index-strategy unsafe-best-match \
    --generate-hashes \
    --output-file "$REQUIREMENTS_FILE" <<EOF
torch==${version}+cpu
EOF
done

# Torch-only lock for the nightly glue. Unlike the release locks above this is
# not pinned by us: each run re-resolves to the newest dev build on the nightly
# index and pins that, so refreshing the nightly snapshot the glue is built
# against is just re-running this script. The nightly index only carries
# recent snapshots, so this needs re-running periodically anyway.
REQUIREMENTS_FILE="requirements/requirements_torch_nightly.txt"
echo "Generating torch-only lock for PyTorch nightly -> $REQUIREMENTS_FILE"
if [ -f "$REQUIREMENTS_FILE" ]; then
  rm "$REQUIREMENTS_FILE"
fi

uv pip compile - \
  --no-deps \
  --index-url https://pypi.org/simple \
  --extra-index-url https://download.pytorch.org/whl/nightly/cpu \
  --python-platform "$PYTHON_PLATFORM" \
  --index-strategy unsafe-best-match \
  --prerelease allow \
  --generate-hashes \
  --output-file "$REQUIREMENTS_FILE" <<EOF
torch
EOF

# The nightly glue is named by the release its snapshot leads up to
# (NIGHTLY_TORCH_VERSION in bazel/pytorch_versions.bzl, mirrored by hand in
# MODULE.bazel like the version lists). When the fresh pin rolls into a new
# release cycle those constants must roll with it, so fail loudly rather than
# let a stale name ship a glue built against a different ABI.
pinned_snapshot=$(grep -m1 '^torch==' "$REQUIREMENTS_FILE" | cut -d'=' -f3)
pinned_release=$(echo "$pinned_snapshot" | cut -d'+' -f1 | cut -d'.' -f1-3)
declared=$(uv run --no-project bazel/pytorch_versions.py NIGHTLY_TORCH_VERSION)
if [ "$pinned_release" != "$declared" ]; then
  echo "ERROR: the nightly lock now pins torch $pinned_snapshot (release $pinned_release)," >&2
  echo "but NIGHTLY_TORCH_VERSION is $declared. Update it in bazel/pytorch_versions.bzl" >&2
  echo "and MODULE.bazel to $pinned_release." >&2
  exit 1
fi
