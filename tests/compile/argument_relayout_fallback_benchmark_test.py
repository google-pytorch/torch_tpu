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

"""Benchmark measuring latency and peak HBM of the argument relayout fallback.

Compares three execution modes for a compiled graph warmed up on default-layout
inputs:
  1. Matched layout (happy path): zero relayout overhead.
  2. Cold fallback (first mismatched call): compiles and caches the 1-op copy
     executable, then runs the relayout + compiled graph.
  3. Steady-state fallback (cached copy): reuses the cached 1-op copy executable
     on every call, quantifying per-step latency overhead and peak HBM delta.
"""

import dataclasses
import statistics
import time
from absl import flags
from absl import logging
from absl.testing import absltest
import torch
import torch_tpu  # pylint: disable=unused-import  # noqa: F401
from torch_tpu._internal.compile import tpu_torch_compile
from torch_tpu._internal.utils import test_utils as utils
from tests import seed_test_utils

FLAGS = flags.FLAGS

flags.DEFINE_integer(
    "warmup_iters",
    3,
    "Number of warmup iterations for steady-state timing.",
)
flags.DEFINE_integer(
    "measure_iters",
    15,
    "Number of timed iterations for steady-state latency measurement.",
)
flags.DEFINE_bool(
    "include_whisper_scale",
    False,
    "If true, also benchmarks a Whisper bs128 logits-scale tensor "
    "(128, 448, 51865) bf16 (~5.95 GiB). Requires a high-HBM TPU (e.g."
    " v6e/v7).",
)


@dataclasses.dataclass(frozen=True)
class BenchmarkResult:
  name: str
  shape: tuple[int, ...]
  tensor_mib: float
  matched_median_ms: float
  fallback_cold_ms: float
  fallback_steady_median_ms: float
  delta_ms: float
  effective_copy_gb_s: float
  matched_peak_mib: float
  fallback_peak_mib: float
  peak_delta_mib: float


def _measure_steady_state(fn, x: torch.Tensor, warmup_iters: int, iters: int):
  """Returns (median_ms, peak_mib, last_output)."""
  out = None
  for _ in range(warmup_iters):
    out = fn(x)
    torch.accelerator.synchronize()

  torch.accelerator.reset_peak_memory_stats()
  times_ms = []
  for _ in range(iters):
    out = None
    t0 = time.perf_counter()
    out = fn(x)
    torch.accelerator.synchronize()
    times_ms.append((time.perf_counter() - t0) * 1000.0)
  peak_mib = torch.accelerator.max_memory_allocated() / (1024.0 * 1024.0)
  return statistics.median(times_ms), peak_mib, out


class ArgumentRelayoutFallbackBenchmarkTest(seed_test_utils.RepeatableTest):

  def setUp(self):
    super().setUp()
    torch._dynamo.reset()
    tpu_torch_compile.reset_argument_relayout_fallback_count()

  def _benchmark_shape(
      self,
      name: str,
      shape: tuple[int, ...],
      custom_minor_to_major: list[int],
  ) -> BenchmarkResult:
    dtype = torch.bfloat16
    num_bytes = 2
    for d in shape:
      num_bytes *= d
    tensor_mib = num_bytes / (1024.0 * 1024.0)

    def consumer(x: torch.Tensor) -> torch.Tensor:
      # Lightweight consumer op (scale + relu) so the relayout overhead is
      # clearly isolated and not hidden behind heavy matmul compute.
      return torch.relu(x * 1.25 + 0.5)

    torch._dynamo.reset()
    compiled_consumer = torch.compile(consumer, backend="tpu")

    # Allocate default-layout tensor directly on TPU to avoid host OOM for
    # multi-GiB shapes.
    x_default = (
        torch.arange(shape[-1], dtype=dtype, device="tpu")
        .broadcast_to(shape)
        .contiguous()
    )
    torch.accelerator.synchronize()

    # Warm up and compile `consumer` for the default layout.
    y_warm = compiled_consumer(x_default)
    torch.accelerator.synchronize()
    del y_warm

    tpu_torch_compile.reset_argument_relayout_fallback_count()
    matched_ms, matched_peak_mib, y_matched = _measure_steady_state(
        compiled_consumer, x_default, FLAGS.warmup_iters, FLAGS.measure_iters
    )
    self.assertEqual(
        tpu_torch_compile.get_argument_relayout_fallback_count(), 0
    )

    # Create a same-shape tensor with a non-default on-device layout via host
    # transfer under `LayoutContext`.
    custom_layout = torch.tpu.TpuLayout(minor_to_major=custom_minor_to_major)
    x_cpu = (
        torch.arange(shape[-1], dtype=dtype).broadcast_to(shape).contiguous()
    )
    with torch.tpu.LayoutContext(custom_layout):
      x_custom = x_cpu.to("tpu")
    del x_cpu
    torch.accelerator.synchronize()
    self.assertNotEqual(
        torch.tpu.get_device_layout_if_materialized(x_custom),
        torch.tpu.get_device_layout_if_materialized(x_default),
    )

    # Measure cold fallback (compile 1-op copy + execute).
    tpu_torch_compile.reset_argument_relayout_fallback_count()
    cache_before = tpu_torch_compile.get_argument_relayout_cache_size()
    t0 = time.perf_counter()
    y_cold = compiled_consumer(x_custom)
    torch.accelerator.synchronize()
    fallback_cold_ms = (time.perf_counter() - t0) * 1000.0
    self.assertEqual(
        tpu_torch_compile.get_argument_relayout_fallback_count(), 1
    )
    self.assertGreaterEqual(
        tpu_torch_compile.get_argument_relayout_cache_size(), cache_before + 1
    )

    # Verify numerical equivalence on a small slice so multi-GiB tensors do not
    # copy gigabytes back to CPU.
    sample_idx = tuple(slice(0, min(8, d)) for d in shape)
    utils.assert_close(
        y_cold[sample_idx].cpu(),
        y_matched[sample_idx].cpu(),
        rtol=0.0,
        atol=0.0,
    )
    del y_cold
    del y_matched

    # Free x_default before steady-state fallback peak measurement so both
    # matched and fallback peak HBM reflect a single live input tensor.
    del x_default
    torch.accelerator.synchronize()

    tpu_torch_compile.reset_argument_relayout_fallback_count()
    cache_steady = tpu_torch_compile.get_argument_relayout_cache_size()
    fallback_steady_ms, fallback_peak_mib, y_steady = _measure_steady_state(
        compiled_consumer, x_custom, FLAGS.warmup_iters, FLAGS.measure_iters
    )
    del y_steady
    del x_custom
    torch.accelerator.synchronize()

    self.assertEqual(
        tpu_torch_compile.get_argument_relayout_fallback_count(),
        FLAGS.warmup_iters + FLAGS.measure_iters,
    )
    self.assertEqual(
        tpu_torch_compile.get_argument_relayout_cache_size(), cache_steady
    )

    delta_ms = fallback_steady_ms - matched_ms
    # Relayout reads `num_bytes` and writes `num_bytes` (2x tensor bytes).
    effective_bw = (
        (2.0 * num_bytes / 1e9) / (delta_ms / 1000.0) if delta_ms > 0 else 0.0
    )
    return BenchmarkResult(
        name=name,
        shape=shape,
        tensor_mib=tensor_mib,
        matched_median_ms=matched_ms,
        fallback_cold_ms=fallback_cold_ms,
        fallback_steady_median_ms=fallback_steady_ms,
        delta_ms=delta_ms,
        effective_copy_gb_s=effective_bw,
        matched_peak_mib=matched_peak_mib,
        fallback_peak_mib=fallback_peak_mib,
        peak_delta_mib=fallback_peak_mib - matched_peak_mib,
    )

  def test_benchmark_argument_relayout_fallback(self):
    cases = [
        ("small_32kib", (128, 128), [0, 1]),
        ("medium_2mib", (1024, 1024), [0, 1]),
        ("large_32mib", (4096, 4096), [0, 1]),
        ("xl_512mib", (128, 1024, 2048), [0, 2, 1]),
    ]
    if FLAGS.include_whisper_scale:
      cases.append(("whisper_bs128_5.7gib", (128, 448, 51865), [0, 2, 1]))

    results = []
    for name, shape, minor_to_major in cases:
      results.append(self._benchmark_shape(name, shape, minor_to_major))

    lines = [
        "",
        "=== Argument Relayout Fallback Benchmark Results (bf16) ===",
        (
            "| Case | Shape | Size (MiB) | Matched (ms) | Cold Fallback (ms) | "
            "Steady Fallback (ms) | Delta (ms) | Copy BW (GB/s) | "
            "Matched Peak (MiB) | Fallback Peak (MiB) | Peak Delta (MiB) |"
        ),
        (
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
            " ---: | ---: |"
        ),
    ]
    for r in results:
      lines.append(
          f"| {r.name} | {r.shape} | {r.tensor_mib:.2f} | "
          f"{r.matched_median_ms:.3f} | {r.fallback_cold_ms:.2f} | "
          f"{r.fallback_steady_median_ms:.3f} | {r.delta_ms:+.3f} | "
          f"{r.effective_copy_gb_s:.1f} | {r.matched_peak_mib:.1f} | "
          f"{r.fallback_peak_mib:.1f} | {r.peak_delta_mib:+.1f} |"
      )
    logging.info("\n".join(lines))


if __name__ == "__main__":
  absltest.main()
