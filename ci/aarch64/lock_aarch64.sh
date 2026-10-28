#!/bin/bash
# Regenerates the requirement locks the cp312 wheel build reads, for aarch64 hosts (TPU8i VMs are arm64). The
# checked-in locks are resolved for x86_64-manylinux_2_31 (requirements/lock_environments.sh), so their hashes don't
# cover the aarch64 torch wheels and pip refuses them. Only the files a cp312 wheel build fetches from are rewritten:
# requirements_3_12.txt and the torch-only locks of the extra glue versions.
#
# libtpu has no aarch64 wheel: it is resolved out, and its x86_64 block is appended back unchanged, so the
# torch_tpu_pypi_312_libtpu hub still exists for use_repo(). The wheel build never fetches it; at run time the TPU8
# runtime's libtpu.so is used through TPU_LIBRARY_PATH.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/../.."
PLATFORM="aarch64-manylinux_2_31"
UV="${UV:-uv}"

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
x86_libtpu=$(awk '/^libtpu==/{p=1} p&&/^[a-z0-9]/&&!/^libtpu==/{p=0} p' requirements/requirements_3_12.txt)
cp pyproject.toml "$tmp/pyproject.toml"
sed -i -E '/^\s*"libtpu[^"]*",?\s*$/d' "$tmp/pyproject.toml"
grep -q '"libtpu' "$tmp/pyproject.toml" && { echo "libtpu still in pyproject copy" >&2; exit 1; }
"$UV" pip compile "$tmp/pyproject.toml" --all-extras --python-version 3.12 --python-platform "$PLATFORM" \
  --resolution lowest-direct --generate-hashes --output-file requirements/requirements_3_12.txt
printf '%s\n' "$x86_libtpu" >> requirements/requirements_3_12.txt

for v in 2.12.0 2.13.0 2.14.0; do
  "$UV" pip compile - --no-deps --index-url https://pypi.org/simple \
    --extra-index-url https://download.pytorch.org/whl/cpu --python-platform "$PLATFORM" \
    --index-strategy unsafe-best-match --generate-hashes \
    --output-file "requirements/requirements_torch_${v//./_}.txt" <<<"torch==${v}+cpu"
done
echo "locks regenerated for $PLATFORM"
