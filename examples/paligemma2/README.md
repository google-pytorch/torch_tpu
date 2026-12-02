# PaliGemma 2 Post-Training on Cloud TPU with TorchTPU

This example demonstrates end-to-end post-training for Hugging Face
`PaliGemmaForConditionalGeneration` (`google/paligemma2-10b-pt-224` default,
plus `3B`, `10B-448`, and `28B` presets) on Cloud TPU v7x (Ironwood) using
native PyTorch, `torch_tpu`, and compile-first `SimpleFSDP`.

## Architecture & Key TPU Optimizations

Compared with a standard eager Hugging Face `Trainer` + DDP loop, this example
applies the following targeted adaptations for static-shape XLA compilation and
TPU HBM efficiency:

1.  **Whole-step `torch.compile(backend="tpu", dynamic=False)` & compiled fused
    `AdamW`**: Eliminates per-op Python dispatch overhead across forward, loss,
    backward, and optimizer steps.
2.  **Compile-first `SimpleFSDP` (`fully_shard` 1D / `hybrid_shard` 2D)**:
    Reuses [`../fsdp/simple_fsdp.py`](../fsdp/simple_fsdp.py) with
    `topology_aware_mesh` and tied-parameter deduplication so `9.66B`
    parameters, gradients, and FP32 AdamW states fit inside `95 GiB`/TensorCore
    with overlapped ICI collectives.
3.  **Static-prefix multimodal fusion (`torch.cat`)**: Replaces Hugging Face's
    data-dependent `aten.nonzero` / `masked_scatter` image-token scatter with a
    static prefix slice + `torch.cat([image_features, text_suffix_embeds])`,
    eliminating XLA graph breaks.
4.  **Tied vocab weights (`model.tie_weights()`)**: Re-ties `lm_head.weight` and
    `embed_tokens.weight` immediately after `model.to(device="tpu")`, preserving
    the true `9.663B` parameter count instead of cloning an extra `0.92B`-param
    (`1.72 GiB`) vocabulary matrix.
5.  **Prefix-sliced Cross-Entropy (`chunked_ce_loss.py`)**: Slices off the `255`
    guaranteed-masked image prefix tokens (`labels == -100`) before the
    `257,216`-vocab LM head and runs a single uncheckpointed chunk when
    `num_tokens <= chunk_size` (e.g., `LOSS_CHUNK_SIZE=1200` for `MBS=24`,
    `S=304`), avoiding multi-chunk backward `dW` buffer spikes while producing
    identical loss and gradients.
6.  **Gemma 2 attention at short sequence lengths
    (`--attn_implementation=eager`)**: For short `S=304` sequences, `eager`
    avoids SDPA block padding (`304 -> 512`) and preserves Gemma 2
    `attn_logit_softcapping=50.0`. Use `sdpa` for longer sequences (e.g.,
    `S=1024`).
7.  **`spawn` DataLoader**: Enforces `multiprocessing_context="spawn"` whenever
    `num_workers > 0` to avoid PjRT lockfile inheritance deadlocks.

## Files

-   `train_paligemma2_fsdp_torchtpu.py`: Main post-training and benchmarking
    entrypoint (supports full fine-tuning, optional LoRA adapters, optional
    vision-tower freezing, synthetic or JSONL multimodal datasets, and XProf
    capture).
-   `chunked_ce_loss.py`: Sequence-chunked
    `LMHead + Gemma 2 softcap + FP32 CrossEntropy` loss.
-   `torchtpu_utils.py`: `tpu_dist` setup, `topology_aware_mesh` 1D/2D builder,
    and per-TensorCore / per-chip MFU accounting.
-   `paligemma2_torchtpu_test.py`: CPU unit tests verifying exact forward and
    backward gradient parity against Hugging Face
    `PaliGemmaForConditionalGeneration`, tied-weight `SimpleFSDP` parity, and
    full/LoRA smoke runs.
-   `launch_torchtpu.sh`: Single-host and multi-host `torchrun` launcher.
-   `jobset_tpu7x_16chip.yaml`: Reference GKE `JobSet` manifest for a 16-chip
    (`v7x-32`, `2x2x4`) slice.

## Prerequisites

Install PyTorch, `torch_tpu`, `absl-py`, and Hugging Face `transformers`:

```bash
pip install absl-py transformers
```

## Quickstart

### Single-Host TPU v7x (`2x2x1`, 4 Chips = 8 TensorCores)

Validated `S=304`, `48 samples/chip` (`MBS=24/TC`, `GA=8`, `GBS=1536`)
configuration:

```bash
bash launch_torchtpu.sh \
  --model_preset=paligemma2_10b_224 \
  --synthetic_init=True \
  --fsdp_mode=fully_shard \
  --attn_implementation=eager \
  --micro_batch_size=24 \
  --grad_accum_steps=8 \
  --max_seq_len=304 \
  --prompt_text_len=16 \
  --loss_chunk_size=1200 \
  --activation_checkpointing=True \
  --use_compile=True
```

For longer `S=1024` sequences (`MBS=4/TC`, `GA=2`):

```bash
bash launch_torchtpu.sh \
  --model_preset=paligemma2_10b_224 \
  --synthetic_init=True \
  --fsdp_mode=fully_shard \
  --attn_implementation=sdpa \
  --micro_batch_size=4 \
  --grad_accum_steps=2 \
  --max_seq_len=1024 \
  --loss_chunk_size=256 \
  --activation_checkpointing=True \
  --use_compile=True
```

### Multi-Host TPU v7x (`2x2x4`, 16 Chips = 32 TensorCores, 2D HSDP)

Update the container image and workspace mount in `jobset_tpu7x_16chip.yaml`,
then apply:

```bash
kubectl apply -f jobset_tpu7x_16chip.yaml
```

### Unit Tests (CPU)

```bash
PYTHONPATH=".:../fsdp" python3 paligemma2_torchtpu_test.py
```

## Reference Measurements (Cloud TPU v7x, Synthetic `S=304`, `GBS=1536`)

Measured steady-state device step time on a single 4-chip TPU v7x host (`2x2x1`,
8 TensorCores, `MBS=24/TC`, `GA=8`, `activation_checkpointing=True`):

<!-- mdformat off -->
| Configuration | Active Params | Mean Step (ms) | Throughput (img/s/chip) | Tied-9.66B MFU | HF-8.74B MFU | OOM Retries |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (`sdpa`, untied vocab, 29-chunk CE) | `10.585B` | `9,431.5` | `40.72` | `30.89%` | `28.14%` | `87` |
| + `tie_weights` + prefix-sliced CE (`chunk=1200`) | `9.663B` | `8,162.5` (`-13.5%`) | `47.05` | `35.70%` | `32.51%` | `0` |
| + Gemma 2 `eager` attention (`softcap=50`) | `9.663B` | `7,707.2` (`-18.3%`) | `49.82` | `37.80%` | `34.43%` | `0` |
<!-- mdformat on -->
