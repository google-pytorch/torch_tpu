# Performance profiling with XProf

Understanding where time is spent is critical for training large models on TPU.
This guide covers how to capture execution traces with the TPU Profiler and
analyze them in TensorBoard.

> **Warning:** **Prerequisite:** TensorBoard requires `setuptools<81`. The
> latest version removes `pkg_resources`, which TensorBoard depends on. Install
> it first:
>
> ```shell
> pip install "setuptools<81"
> pip install xprof tensorboard
> ```

> **Note:** **PyTorch version:** the native `torch.profiler` TPU integration
> requires PyTorch 2.12 or newer.

## 1. The TPU profiler

Standard `torch.profiler` (integrated with `torch_tpu`) provides a **context
manager** interface for tracing both CPU and TPU activities. You wrap the code
you want to profile in a `torch.profiler.profile()` block, and the collected
traces are saved to disk for viewing in TensorBoard.

**Key components:**

<!-- mdformat off(reason: standard GFM table rendering in Critique and Code Search) -->
| Component                                  | Role                            |
| ------------------------------------------ | ------------------------------- |
| `torch.profiler.profile()`                 | Standard context manager that starts/stops <br> trace collection |
| `torch.profiler.ProfilerActivity.CPU`      | Traces CPU-side operations (dispatch, data <br> loading) |
| `torch.profiler.ProfilerActivity.TPU`      | Traces TPU hardware execution (compute, <br> memory, interconnect) |
| `torch.profiler.tensorboard_trace_handler` | Callback that saves traces to a directory for <br> TensorBoard       |
| `TpuProfilerConfig`                        | Helper for custom TPU profiling configuration                   |
<!-- mdformat on -->

```python
import torch
from torch.tpu.profiler import TpuProfilerConfig

device = torch.device("tpu")
```

## 2. Custom profiling configuration (`TpuProfilerConfig`)

Options passed via `TpuProfilerConfig` allow fine-grained control over host and
device tracer levels as well as output directory structures.

### Sanctioned configuration options

<!-- mdformat off(reason: standard GFM table rendering in Critique and Code Search) -->
| Option Key            | Type           | Default | Description               |
| :-------------------- | :------------- | :------ | :------------------------ |
| `host_tracer_level`   | `int`          | `2`     | Controls CPU host tracer verbosity <br> (0=off, 1=critical, 2=all). |
| `device_tracer_level` | `int`          | `1`     | Controls TPU hardware device tracer <br> verbosity (0=off, 1=on). |
| `python_tracer_level` | `int`          | `0`     | Controls Python function tracing <br> level (0=off, 1=on). |
| `run_dir`             | `pathlib.Path` | `None`  | Output directory where TPU hardware trace <br> files (`.xplane.pb`) are saved. |
| `worker_rank`         | `str`          | `None`  | Worker rank appended as a suffix to the <br> XPlane filename (`<hostname>_<rank>.xplane.pb`). |
<!-- mdformat on -->

```python
import pathlib
import torch
from torch.tpu.profiler import TpuProfilerConfig

config = TpuProfilerConfig(
    host_tracer_level=2,
    device_tracer_level=1,
    python_tracer_level=0,
    run_dir=pathlib.Path("./profiler_output"),
    worker_rank="0",
)

with torch.profiler.profile(
    activities=[
        torch.profiler.ProfilerActivity.CPU,
        torch.profiler.ProfilerActivity.TPU,
    ],
    experimental_config=config,
    on_trace_ready=torch.profiler.tensorboard_trace_handler("./profiler_output"),
) as prof:
    model(inputs)
```

## 3. Capturing a profile

The cell below runs a small training loop inside the profiler context. The key
points:

1.  Wrap your training loop inside `torch.profiler.profile()`
2.  Specify activities — `CPU` for host-side ops, `TPU` for hardware execution
3.  Set `on_trace_ready` to save traces to a directory using
    `torch.profiler.tensorboard_trace_handler`
4.  (Optional) Pass `experimental_config` with `TpuProfilerConfig` to control
    tracer levels

> **Important:** The profiler adds overhead. Profile only a representative
> subset of steps (e.g., 100–1000), not your entire training run.

```python
# Build a small model and optimizer
model = (
    torch.nn.Sequential(
        torch.nn.Linear(128, 64), torch.nn.ReLU(), torch.nn.Linear(64, 10)
    )
    .to(device)
    .to(torch.bfloat16)
)

optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
data = torch.randn(32, 128, device=device, dtype=torch.bfloat16)

# Where to save the profiler traces
log_dir = "/tmp/profiler_output"

# Configure TPU-specific tracer levels
config = TpuProfilerConfig(
    host_tracer_level=2,
    device_tracer_level=1,
)

# Profile 100 training steps with native PyTorch profiler
with torch.profiler.profile(
    activities=[
        torch.profiler.ProfilerActivity.CPU,
        torch.profiler.ProfilerActivity.TPU,
    ],
    experimental_config=config,
    on_trace_ready=torch.profiler.tensorboard_trace_handler(log_dir),
) as prof:
  for step in range(100):
    optimizer.zero_grad()
    loss = model(data).sum()
    loss.backward()
    optimizer.step()
    torch.accelerator.synchronize()
    prof.step()

print(f"✅ Profile captured: {100} steps saved to {log_dir}")
```

## 4. Viewing traces in TensorBoard

Run the following commands:

**Step 1:** Install the profiler plugin (required for the dashboard to appear):

```shell
pip install tensorboard-plugin-profile "setuptools<81"
```

**Step 2:** Launch TensorBoard:

```shell
tensorboard --logdir=/tmp/profiler_output --port=6006
```

XProf can also be run as a standalone server.

```shell
xprof --logdir=/tmp/profiler_output --port=6006
```

**Step 3:** Open `http://localhost:6006` in your browser and select the
**"Profile"** tab.

> **Note:** You must run TensorBoard from the VS Code integrated terminal so
> that port forwarding works automatically.

**On GKE:** write the trace directory to a Cloud Storage bucket mounted with the
[Cloud Storage FUSE CSI driver](https://docs.cloud.google.com/kubernetes-engine/docs/how-to/persistent-volumes/cloud-storage-fuse-csi-driver)
so the traces outlive the pod, then open them with `xprof
--logdir=gs://<bucket>/profiler_output`.

<!-- mdformat off(reason: standard GFM table rendering in Critique and Code Search) -->
| View               | What it shows                                          |
| ------------------ | ------------------------------------------------------ |
| **Overview**       | High-level summary: step time, device utilization, top ops |
| **Trace Viewer**   | Timeline of every op on CPU and TPU — look for gaps (idle hardware) |
| **Op Profile**     | Breakdown of time per operation — find the most expensive ops |
| **Memory Profile** | HBM usage over time — detect memory spikes |
<!-- mdformat on -->

## 5. What to look for

### Red flags in traces

<!-- mdformat off(reason: standard GFM table rendering in Critique and Code Search) -->
| Pattern                 | Meaning                 | Fix                      |
| ----------------------- | ----------------------- | ------------------------ |
| Large gaps between TPU ops | Host-side bottleneck <br> (data loading, Python overhead) | Prefetch data, reduce Python logic in the loop |
| Frequent short TPU bursts   | Too many graph breaks → frequent recompilation | Reduce `.item()` / `.cpu()` calls, use `torch.compile` |
| Low MXU utilization | Tensor dimensions not aligned to tile size (128) | Pad dimensions to multiples of 128 |
<!-- mdformat on -->

### The ideal profile

A well-optimized TPU workload shows:

-   **Long, continuous TPU compute blocks** — the compiler fused many ops into
    one execution
-   **Minimal CPU→TPU gaps** — data loading is overlapped with compute
-   **High MXU utilization (>60%)** — tensor shapes are hardware-aligned

## 6. Verifying the traces were captured

The cell below checks that the profiler output directory contains trace files.

```python
import os

trace_files = os.listdir(log_dir)
print(f"Trace directory: {log_dir}")
print(f"Files found: {len(trace_files)}")
for f in sorted(trace_files)[:10]:
  size_kb = os.path.getsize(os.path.join(log_dir, f)) / 1024
  print(f"  {f} ({size_kb:.1f} KB)")

if trace_files:
  print(f"\n✅ Traces ready. View with:")
  print(f"   tensorboard --logdir={log_dir}")
else:
  print("\n❌ No trace files found. Check profiler configuration.")
```

### Compare two ways to gather complete rows

When a cache read dominates a trace, check whether every channel in a row
uses the same index. For a contiguous cache of shape `[batch, time, width]`,
you can express this read with either a broadcast index or a single index
per row. Profile both forms on your target hardware.

```python
import torch


def expanded_gather(cache, positions):
  indices = positions.unsqueeze(-1).expand(-1, -1, cache.shape[-1])
  return cache.gather(1, indices)


def select_rows(cache, positions):
  batch, capacity, width = cache.shape
  offsets = torch.arange(batch, device=positions.device)[:, None] * capacity
  rows = (positions + offsets).flatten()
  return cache.view(-1, width).index_select(0, rows).view(*positions.shape, width)


# Generate identical inputs for both compiled functions.
batch, capacity, width, count = 4, 16384, 512, 2051
rng = torch.Generator().manual_seed(42)
host = torch.randint(-128, 128, (batch, capacity, width), dtype=torch.int8,
                     generator=rng)
positions = torch.randint(capacity, (batch, count), generator=rng)
expected = host[torch.arange(batch)[:, None], positions]
cache, positions = host.to("tpu"), positions.to("tpu")
functions = [torch.compile(fn, backend="tpu", fullgraph=True)
             for fn in (expanded_gather, select_rows)]
for fn in functions:
  torch.testing.assert_close(fn(cache, positions).cpu(), expected)
```

After warmup, capture each function in a separate profile with the same
inputs. Synchronize with `torch.accelerator.synchronize(cache.device)` before
ending each capture. In XProf, inspect the gather fusion's duration, index
shape, and slice sizes. At this shape the expanded expression addresses
4,200,448 elements and the row expression addresses 8,204 rows. The compiler
can transform either expression. The source shapes alone cannot tell you how
many bytes crossed HBM. Check full cache-read latency separately if the
application also gathers scales or dequantizes the selected rows.

This comparison assumes in-range positions and a common index for every
channel. Per-channel positions require different indexing semantics.

## 7. Kernel profiling (Fine-grained performance counters)

Kernel profiling enables the collection of fine-grained hardware performance
counters (e.g., for Pallas kernels) to diagnose performance bottlenecks that are
otherwise invisible in standard event traces.

> **Note:** Fine-grained performance counter sampling is an advanced hardware
> feature available for **Ironwood (TPU v7/TPU7x)** and subsequent TPU
> generations.

### Enabling performance counters

You can enable performance counters by passing the counter configuration via
`experimental_options` in `TpuProfilerConfig`:

```python
from torch.tpu.profiler import TpuProfilerConfig

config = TpuProfilerConfig(
    experimental_options={
        "tpu_enable_periodic_counter_sampling": True,
        "tpu_tc_perf_counter_sampling_options": (
            "interval_us:1 scaling:0 counter_size_bits:1 indices:10"
            " indices:11 indices:56 indices:57 indices:58"
        ),
    }
)
```

For the detailed list of configuration parameters (such as sampling intervals,
scaling, and trigger modes) and instructions on how to determine counter
indices, refer to the official
[OpenXLA Kernel Profiling Guide](https://openxla.org/xprof/kernel-profiling).

## 8. Quick reference

<!-- mdformat off(reason: standard GFM table rendering in Critique and Code Search) -->
Step        | Command / Code
----------- | --------------
**Import**  | `from torch.tpu.profiler import TpuProfilerConfig`
**Profile** | `with torch.profiler.profile(activities=[...], on_trace_ready=...):`
**Save**    | `torch.profiler.tensorboard_trace_handler("/tmp/profiler_output")`
**View**    | `tensorboard --logdir=/tmp/profiler_output`
<!-- mdformat on -->

> **Note:** Profile only 100–1000 steps to keep trace files manageable. The
> profiler adds ~5–10% overhead per step.
