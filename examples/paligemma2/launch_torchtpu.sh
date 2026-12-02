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
#
# TorchTPU single-host (2x2x1, 8 TensorCores) and multi-host (2x2x4, 32
# TensorCores) launcher for PaliGemma 2 post-training.

set -euo pipefail

readonly SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

main() {
  # Expose sibling `examples/fsdp` and local `examples/paligemma2` modules on
  # PYTHONPATH when executed directly from a checkout.
  export PYTHONPATH="${SCRIPT_DIR}:${SCRIPT_DIR}/../fsdp:${PYTHONPATH:-}"

  # Populate TORCH_TPU_TOPOLOGY and slice-builder env vars on TPU pods via the
  # public `torch.tpu.distributed` module.
  local tpu_env=""
  if tpu_env="$(python3 -m torch.tpu.distributed 2>/dev/null)"; then
    while IFS= read -r line; do
      if [[ "${line}" =~ ^([A-Z_][A-Z0-9_]*)=(.*)$ ]]; then
        local key="${BASH_REMATCH[1]}"
        local val="${BASH_REMATCH[2]}"
        val="${val#\"}"
        val="${val%\"}"
        export "${key}=${val}"
      fi
    done <<< "${tpu_env}"
  fi

  export TORCH_TPU_DEVICES_PER_HOST="${TORCH_TPU_DEVICES_PER_HOST:-${NPROC_PER_NODE:-8}}"
  export TORCH_TPU_SPMD_HANDSHAKE_STAGE="${TORCH_TPU_SPMD_HANDSHAKE_STAGE:-COMPILE_STAGE}"
  export TORCH_TPU_TIER2_COMPILATION_CACHE="${TORCH_TPU_TIER2_COMPILATION_CACHE:-paligemma2_cache}"
  if [[ -n "${TIER3_CACHE_DIR:-}" ]]; then
    export TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT="${TIER3_CACHE_DIR}"
  fi

  local nnodes="${NNODES:-1}"
  local node_rank="${NODE_RANK:-${JOB_COMPLETION_INDEX:-0}}"
  local nproc_per_node="${NPROC_PER_NODE:-8}"
  local master_addr="${MASTER_ADDR:-127.0.0.1}"
  local master_port="${MASTER_PORT:-29500}"

  exec torchrun \
    --nnodes="${nnodes}" \
    --node_rank="${node_rank}" \
    --nproc_per_node="${nproc_per_node}" \
    --master_addr="${master_addr}" \
    --master_port="${master_port}" \
    "${SCRIPT_DIR}/train_paligemma2_fsdp_torchtpu.py" \
    "$@"
}

main "$@"
