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

"""Tests for data-dependent shape (DDS) ops and consumers in torch.compile.

Under `torch.compile(fn, backend="tpu", dynamic=None)` (note: TorchTPU defaults
`backend="tpu"` to `dynamic=False`, which recompiles the post-break consumer
statically for every new DDS output size; `dynamic=None` enables automatic
dynamic shapes):
  1. Data-dependent ops (e.g. `nonzero`, bool-mask `index.Tensor`, `unique`,
     `repeat_interleave`, `bincount`) cause a Dynamo graph break and execute
     in eager mode (recompiling in eager per new output shape, or hitting a
     precompiled dynamic KILN kernel if enabled).
  2. Post-break consumer ops see the eager output tensor as a normal input.
     On call 1 they compile statically; on call 2 (with a different non-0/1
     data-dependent output size) Dynamo's automatic dynamic shapes promotes the
     size to a backed SymInt and compiles via `DynamicCompiler`; on call 3+
     (within the bucket bound) the consumer graph does NOT recompile.
"""

from collections.abc import Callable, Sequence
from typing import Any
import unittest
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch._dynamo import testing as dynamo_testing
import torch.nn.functional as F
from torch_tpu._internal import testing as tt_testing
from torch_tpu._internal.compile import _backend
from torch_tpu._internal.utils import test_utils as utils
from tests import seed_test_utils


def _make_inverted_mask(length: int, true_count: int) -> torch.Tensor:
  """Returns a 1D bool tensor where `~mask` has `true_count` True entries."""
  return torch.arange(length) >= true_count


def _add_inplace(dyn: torch.Tensor) -> torch.Tensor:
  dyn = dyn.clone()
  dyn.add_(1.0)
  return dyn


def _clamp_inplace(dyn: torch.Tensor) -> torch.Tensor:
  dyn = dyn.clone()
  dyn.clamp_(min=-0.5, max=0.5)
  return dyn


class _DataDependentOpsTestBase(seed_test_utils.RepeatableTest):

  def setUp(self):
    super().setUp()
    if not torch.accelerator.is_available():
      self.skipTest("TPU accelerator not available in this test environment.")
    tt_testing.reset_eager_state()
    torch.tpu._clear_cache()  # pylint: disable=protected-access
    self.device = torch.accelerator.current_accelerator()

  def _run_dds_and_assert(
      self,
      fn: Callable[..., Any],
      call_inputs: Sequence[tuple[Any, ...]],
      *,
      rtol: float | None = None,
      atol: float | None = None,
  ) -> None:
    """Runs `fn` in torch.compile across >=3 calls with distinct DDS sizes.

    Asserts:
      1. Numerical parity with CPU eager on every call.
      2. Call 1 triggers a graph break (pre-break + post-break frames).
      3. Call 2 promotes the post-break consumer to DynamicCompiler.
      4. Call 3+ does NOT recompile the consumer (`frame_count` delta == 0),
         while the data-dependent op executes in eager (eager cache requests
         increase, via eager recompilation or dynamic KILN kernel hit).
    """
    self.assertGreaterEqual(len(call_inputs), 3)
    compile_counter = dynamo_testing.CompileCounterWithBackend("tpu")
    compiled = torch.compile(fn, backend=compile_counter, dynamic=None)

    frame_deltas = []
    eager_compiles_per_call = []
    eager_dynamic_hits_per_call = []
    eager_reqs_per_call = []

    with mock.patch.object(
        _backend.dynamic_compiler,
        "DynamicCompiler",
        wraps=_backend.dynamic_compiler.DynamicCompiler,
    ) as mock_dc:
      for inputs in call_inputs:
        cpu_inputs = [
            t.clone() if isinstance(t, torch.Tensor) else t for t in inputs
        ]
        expected = fn(*cpu_inputs)

        tpu_inputs = [
            t.to(self.device) if isinstance(t, torch.Tensor) else t
            for t in inputs
        ]
        frames_before = compile_counter.frame_count
        stats_before = torch.tpu._get_cache_stats()  # pylint: disable=protected-access
        actual = compiled(*tpu_inputs)
        # Materialize result so eager stats are settled.
        if isinstance(actual, tuple):
          actual_cpu = tuple(t.to("cpu") for t in actual)
        else:
          actual_cpu = actual.to("cpu")
        stats_after = torch.tpu._get_cache_stats()  # pylint: disable=protected-access
        frames_after = compile_counter.frame_count

        frame_deltas.append(frames_after - frames_before)
        eager_compiles_per_call.append(
            stats_after.num_compilations - stats_before.num_compilations
        )
        eager_dynamic_hits_per_call.append(
            stats_after.num_unbounded_dynamic_hits
            - stats_before.num_unbounded_dynamic_hits
        )
        eager_reqs_per_call.append(
            stats_after.num_cache_reqs - stats_before.num_cache_reqs
        )

        compare_kwargs = {}
        if rtol is not None:
          compare_kwargs["rtol"] = rtol
        if atol is not None:
          compare_kwargs["atol"] = atol
        if isinstance(expected, tuple):
          for act, exp in zip(actual_cpu, expected, strict=True):
            utils.assert_close(act, exp, **compare_kwargs)
        else:
          utils.assert_close(actual_cpu, expected, **compare_kwargs)

    # Call 1 must have graph-broken (pre-break + post-break >= 2 frames).
    self.assertGreaterEqual(
        frame_deltas[0],
        2,
        msg=f"Expected graph break on call 1, got frame_deltas={frame_deltas}",
    )
    # Call 2 must promote the post-break consumer to DynamicCompiler.
    self.assertGreaterEqual(
        mock_dc.call_count,
        1,
        msg=(
            "Expected DynamicCompiler to compile post-break consumer on call 2;"
            f" frame_deltas={frame_deltas}"
        ),
    )
    # Call 3 (new DDS output size) must NOT recompile the consumer graph.
    self.assertEqual(
        frame_deltas[2],
        0,
        msg=(
            "Expected 0 consumer graph recompilations on call 3, got"
            f" frame_deltas={frame_deltas}"
        ),
    )
    # On call 3, the data-dependent op itself must have executed in eager
    # (either recompiling in eager or hitting a precompiled dynamic kernel).
    self.assertGreater(
        eager_reqs_per_call[2],
        0,
        msg=(
            "Expected data-dependent op to execute in eager on call 3;"
            f" eager_reqs={eager_reqs_per_call},"
            f" eager_compiles={eager_compiles_per_call},"
            f" eager_dynamic_hits={eager_dynamic_hits_per_call}"
        ),
    )
    self.assertGreater(
        eager_compiles_per_call[2] + eager_dynamic_hits_per_call[2],
        0,
        msg=(
            "Expected data-dependent op to recompile in eager or hit a dynamic"
            " KILN kernel on call 3;"
            f" eager_compiles={eager_compiles_per_call},"
            f" eager_dynamic_hits={eager_dynamic_hits_per_call}"
        ),
    )


class DataDependentProducerOpsTest(_DataDependentOpsTestBase):
  """Tests data-dependent producer ops paired with a simple consumer op."""

  def test_nonzero_with_as_tuple(self):
    def fn(x):
      mask = x > 0.0
      idx = torch.nonzero(mask, as_tuple=True)[0]
      return idx + 1

    self._run_dds_and_assert(
        fn,
        [
            (torch.tensor([1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0]),),
            (torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0]),),
            (torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),),
        ],
    )

  def test_nonzero_default(self):
    def fn(x):
      mask = x > 0.0
      idx = torch.nonzero(mask)
      return idx + 1

    self._run_dds_and_assert(
        fn,
        [
            (torch.tensor([1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0]),),
            (torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0]),),
            (torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),),
        ],
    )

  def test_nonzero_dynamic_false_recompiles_consumer(self):
    """Verifies dynamic=False recompiles post-ops on every new DDS size."""

    def fn(x):
      mask = x > 0.0
      idx = torch.nonzero(mask, as_tuple=True)[0]
      return idx + 1

    compile_counter = dynamo_testing.CompileCounterWithBackend("tpu")
    compiled = torch.compile(fn, backend=compile_counter, dynamic=False)
    call_inputs = [
        torch.tensor([1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0]),
        torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0]),
        torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
    ]

    frame_deltas = []
    with mock.patch.object(
        _backend.dynamic_compiler,
        "DynamicCompiler",
        wraps=_backend.dynamic_compiler.DynamicCompiler,
    ) as mock_dc:
      for x_cpu in call_inputs:
        expected = fn(x_cpu)
        frames_before = compile_counter.frame_count
        actual = compiled(x_cpu.to(self.device)).to("cpu")
        frame_deltas.append(compile_counter.frame_count - frames_before)
        utils.assert_close(actual, expected)

    # DynamicCompiler is never used; pre-op compiles once on call 1 and the
    # post-op consumer recompiles statically on every new DDS output size.
    mock_dc.assert_not_called()
    self.assertEqual(frame_deltas, [2, 1, 1])

  def test_bool_mask_index(self):
    def fn(x):
      mask = x > 0.0
      selected = x[mask]
      return selected * 2.0

    self._run_dds_and_assert(
        fn,
        [
            (torch.tensor([1.0, 2.0, 3.0, 4.0, -1.0, -2.0, -3.0, -4.0]),),
            (torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, -1.0, -2.0]),),
            (torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),),
        ],
    )

  def test_masked_select(self):
    def fn(x):
      mask = x > 0.0
      selected = torch.masked_select(x, mask)
      return selected * 2.0

    self._run_dds_and_assert(
        fn,
        [
            (torch.tensor([1.0, 2.0, 3.0, 4.0, -1.0, -2.0, -3.0, -4.0]),),
            (torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, -1.0, -2.0]),),
            (torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),),
        ],
    )

  def test_unique2(self):
    def fn(x):
      y = x + 1
      uniq = torch.unique(y, sorted=True)
      return uniq * 2

    self._run_dds_and_assert(
        fn,
        [
            (torch.tensor([0, 0, 1, 1, 2, 2, 3, 3], dtype=torch.int32),),
            (torch.tensor([0, 1, 2, 3, 4, 5, 5, 5], dtype=torch.int32),),
            (torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.int32),),
        ],
    )

  def test_unique_dim(self):
    def fn(x):
      y = x + 1
      uniq = torch.unique(y, dim=0, sorted=True)
      return uniq * 2

    self._run_dds_and_assert(
        fn,
        [
            (
                torch.tensor(
                    [[0, 1], [0, 1], [1, 2], [1, 2], [2, 3], [3, 4]],
                    dtype=torch.int32,
                ),
            ),
            (
                torch.tensor(
                    [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [4, 5]],
                    dtype=torch.int32,
                ),
            ),
            (
                torch.tensor(
                    [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 6]],
                    dtype=torch.int32,
                ),
            ),
        ],
    )

  def test_unique_consecutive(self):
    def fn(x):
      y = x + 1
      uniq = torch.unique_consecutive(y)
      return uniq * 2

    self._run_dds_and_assert(
        fn,
        [
            (torch.tensor([0, 0, 1, 1, 2, 2, 3, 3], dtype=torch.int32),),
            (torch.tensor([0, 1, 2, 3, 4, 5, 5, 5], dtype=torch.int32),),
            (torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.int32),),
        ],
    )

  def test_unique_dim_consecutive(self):
    def fn(x):
      y = x + 1
      uniq = torch.unique_consecutive(y, dim=0)
      return uniq * 2

    self._run_dds_and_assert(
        fn,
        [
            (
                torch.tensor(
                    [[0, 1], [0, 1], [1, 2], [1, 2], [2, 3], [3, 4]],
                    dtype=torch.int32,
                ),
            ),
            (
                torch.tensor(
                    [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [4, 5]],
                    dtype=torch.int32,
                ),
            ),
            (
                torch.tensor(
                    [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 6]],
                    dtype=torch.int32,
                ),
            ),
        ],
    )

  def test_repeat_interleave_tensor(self):
    def fn(repeats):
      r = repeats + 1
      out = torch.repeat_interleave(r)
      return out + 1

    self._run_dds_and_assert(
        fn,
        [
            (torch.tensor([1, 1, 1, 1], dtype=torch.int32),),
            (torch.tensor([2, 1, 2, 1], dtype=torch.int32),),
            (torch.tensor([2, 2, 2, 2], dtype=torch.int32),),
        ],
    )

  def test_repeat_interleave_self_tensor(self):
    def fn(vals, repeats):
      v = vals + 1.0
      out = torch.repeat_interleave(v, repeats)
      return out * 2.0

    vals = torch.tensor([1.0, 2.0, 3.0, 4.0])
    self._run_dds_and_assert(
        fn,
        [
            (vals, torch.tensor([1, 1, 1, 1], dtype=torch.int32)),
            (vals, torch.tensor([2, 1, 2, 1], dtype=torch.int32)),
            (vals, torch.tensor([2, 2, 2, 2], dtype=torch.int32)),
        ],
    )

  def test_bincount(self):
    def fn(x):
      y = x + 1
      counts = torch.bincount(y)
      return counts + 1

    self._run_dds_and_assert(
        fn,
        [
            (torch.tensor([0, 1, 2, 3, 0, 1], dtype=torch.int32),),
            (torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.int32),),
            (torch.tensor([0, 1, 2, 3, 5, 7], dtype=torch.int32),),
        ],
    )


class DataDependentConsumerOpsTest(_DataDependentOpsTestBase):
  """Tests consumer ops on bounded dynamic tensors from DDS graph breaks."""

  def _make_2d_float_inputs(
      self, rows: int = 16, cols: int = 8, counts: tuple[int, ...] = (4, 6, 8)
  ):
    return [
        (torch.randn(rows, cols), _make_inverted_mask(rows, c)) for c in counts
    ]

  def _make_1d_int_inputs(
      self, length: int = 16, counts: tuple[int, ...] = (4, 6, 8)
  ):
    return [
        (
            torch.arange(1, length + 1, dtype=torch.int32),
            _make_inverted_mask(length, c),
        )
        for c in counts
    ]

  def test_consumer_index_tensor_int(self):
    table = torch.randn(16, 8)

    def fn(x, mask, tbl):
      m = ~mask
      idx = torch.nonzero(m, as_tuple=True)[0]
      return tbl[idx] + x[0]

    self._run_dds_and_assert(
        fn,
        [
            (torch.randn(16, 8), _make_inverted_mask(16, c), table)
            for c in (4, 6, 8)
        ],
    )

  @parameterized.named_parameters(
      ("mul_tensor", lambda dyn: dyn * dyn),
      ("mul_scalar", lambda dyn: dyn * 3.0),
      ("add_tensor", lambda dyn: dyn + dyn),
      ("add_inplace", _add_inplace),
      ("add_scalar", lambda dyn: dyn + 2.5),
      (
          "repeat_interleave_int",
          lambda dyn: torch.repeat_interleave(dyn, 2, dim=0),
      ),
      ("sub_tensor", lambda dyn: dyn - (dyn * 0.5)),
      ("sub_scalar", lambda dyn: dyn - 1.5),
      ("to_copy_cast", lambda dyn: dyn.to(torch.bfloat16)),
      ("cat", lambda dyn: torch.cat([dyn, dyn], dim=0)),
      ("clamp", lambda dyn: dyn.clamp(min=-0.5, max=0.5)),
      ("clamp_inplace", _clamp_inplace),
      ("div_tensor", lambda dyn: dyn / (torch.abs(dyn) + 1.0)),
      ("div_scalar", lambda dyn: dyn / 2.0),
      ("layer_norm", lambda dyn: F.layer_norm(dyn, (8,)), 1e-4, 1e-4),
      ("sum_all", lambda dyn: dyn.sum(), 1e-4, 1e-4),
      ("sum_dim", lambda dyn: dyn.sum(dim=0), 1e-4, 1e-4),
      ("sigmoid", lambda dyn: torch.sigmoid(dyn)),
      ("sort", lambda dyn: torch.sort(dyn, dim=0)[0]),
      ("stack", lambda dyn: torch.stack([dyn, dyn + 1.0], dim=0)),
      ("tanh", lambda dyn: torch.tanh(dyn)),
      ("addcmul", lambda dyn: torch.addcmul(dyn, dyn, dyn)),
      ("all", lambda dyn: (dyn > -10.0).all()),
      ("all_dim", lambda dyn: (dyn > -10.0).all(dim=-1)),
      ("cumsum", lambda dyn: torch.cumsum(dyn, dim=0), 1e-4, 1e-4),
      ("gelu", lambda dyn: F.gelu(dyn), 1e-4, 1e-4),
      ("lt_tensor", lambda dyn: dyn < (dyn + 0.5)),
      ("max_all", lambda dyn: dyn.max()),
      ("max_dim", lambda dyn: dyn.max(dim=0)[0]),
      ("silu", lambda dyn: F.silu(dyn), 1e-4, 1e-4),
  )
  def test_consumer_2d_float_op(
      self,
      op_fn: Callable[[torch.Tensor], torch.Tensor],
      rtol: float | None = None,
      atol: float | None = None,
  ):
    def fn(x, mask):
      m = ~mask
      dyn = x[m]
      return op_fn(dyn)

    self._run_dds_and_assert(
        fn, self._make_2d_float_inputs(), rtol=rtol, atol=atol
    )

  @parameterized.named_parameters(
      (
          "remainder_tensor",
          lambda dyn: torch.remainder(dyn, torch.full_like(dyn, 5)),
      ),
      ("remainder_scalar", lambda dyn: dyn % 5),
      (
          "floor_divide_tensor",
          lambda dyn: torch.floor_divide(dyn, torch.full_like(dyn, 3)),
      ),
      ("floor_divide_scalar", lambda dyn: dyn // 3),
      ("bitwise_and_tensor", lambda dyn: dyn & torch.full_like(dyn, 7)),
      ("bitwise_and_scalar", lambda dyn: dyn & 7),
      ("ne_scalar", lambda dyn: dyn != 0),
  )
  def test_consumer_1d_int_op(
      self, op_fn: Callable[[torch.Tensor], torch.Tensor]
  ):
    def fn(x, mask):
      m = ~mask
      dyn = x[m]
      return op_fn(dyn)

    self._run_dds_and_assert(fn, self._make_1d_int_inputs())

  @unittest.skip(
      "Crashes with SIGABRT: BroadcastIfNeeded CHECK failure on dynamic shaped"
      " input (op_builder_utils.cc:1200)"
  )
  def test_consumer_index_put_int(self):
    def fn(x, mask):
      m = ~mask
      idx = torch.nonzero(m, as_tuple=True)[0]
      dst = torch.zeros_like(x)
      vals = x[idx] * 2.0
      dst[idx] = vals
      return dst

    self._run_dds_and_assert(fn, self._make_2d_float_inputs())

  @unittest.expectedFailure
  def test_consumer_index_put_bool(self):
    # Fails with BackendCompilerFailed / RuntimeError:
    # `index_put_(): cannot materialize a tensor during a stream-isolated copy`
    # because bool-mask index_put_ has static output shape so Dynamo captures
    # it in the graph, where AtenIndexPut_ tries to D2H-materialize the count.
    def fn(x, mask):
      m = ~mask
      dyn = x[m]
      dst = torch.zeros_like(x)
      dst[m] = dyn * 2.0
      return dst

    self._run_dds_and_assert(fn, self._make_2d_float_inputs())

  @unittest.expectedFailure
  def test_consumer_grouped_mm(self):
    # Fails with NotImplementedError: XLA `ragged-dot` does not support
    # propagating a dynamic dimension from `pad_real_to_static`.
    w = torch.randn(2, 8, 8, dtype=torch.bfloat16)

    def fn(x, mask, weight, counts):
      m = ~mask
      dyn = x[m]
      offs = torch.cumsum(counts, dim=0, dtype=torch.int32)
      return torch._grouped_mm(dyn, weight, offs=offs)

    self._run_dds_and_assert(
        fn,
        [
            (
                torch.randn(16, 8, dtype=torch.bfloat16),
                _make_inverted_mask(16, c),
                w,
                torch.tensor([c // 2, c - c // 2], dtype=torch.int32),
            )
            for c in (4, 6, 8)
        ],
        rtol=2e-2,
        atol=2e-2,
    )

  def test_consumer_linear(self):
    w = torch.randn(4, 8)
    b = torch.randn(4)

    def fn(x, mask, weight, bias):
      m = ~mask
      dyn = x[m]
      return F.linear(dyn, weight, bias)

    self._run_dds_and_assert(
        fn,
        [
            (torch.randn(16, 8), _make_inverted_mask(16, c), w, b)
            for c in (4, 6, 8)
        ],
        rtol=2e-2,
        atol=2e-2,
    )

  def test_consumer_mm(self):
    w = torch.randn(8, 4)

    def fn(x, mask, weight):
      m = ~mask
      dyn = x[m]
      return torch.mm(dyn, weight)

    self._run_dds_and_assert(
        fn,
        [
            (torch.randn(16, 8), _make_inverted_mask(16, c), w)
            for c in (4, 6, 8)
        ],
        rtol=2e-2,
        atol=2e-2,
    )

  def test_consumer_addmm(self):
    b = torch.randn(4)
    w = torch.randn(8, 4)

    def fn(x, mask, bias, weight):
      m = ~mask
      dyn = x[m]
      return torch.addmm(bias, dyn, weight)

    self._run_dds_and_assert(
        fn,
        [
            (torch.randn(16, 8), _make_inverted_mask(16, c), b, w)
            for c in (4, 6, 8)
        ],
        rtol=2e-2,
        atol=2e-2,
    )

  @unittest.expectedFailure
  def test_consumer_copy_slice(self):
    # Fails during dynamic MLIR lowering:
    # `local_scalar_dense(): cannot Materialize() a placeholder tensor`
    # on partial-slice `buf[:dyn.size(0)].copy_(dyn)`.
    def fn(x, mask):
      m = ~mask
      dyn = x[m]
      buf = torch.zeros_like(x)
      buf[: dyn.size(0)].copy_(dyn)
      return buf

    self._run_dds_and_assert(fn, self._make_2d_float_inputs())

  @unittest.skip(
      "Crashes with SIGABRT in mlir::RankedTensorType::get"
      " (StorageUniquerSupport.h:180)"
  )
  def test_consumer_index_select(self):
    table = torch.randn(16, 8)

    def fn(mask, tbl):
      m = ~mask
      idx = torch.nonzero(m, as_tuple=True)[0]
      return tbl.index_select(0, idx)

    self._run_dds_and_assert(
        fn, [(_make_inverted_mask(16, c), table) for c in (4, 6, 8)]
    )

  def test_consumer_argsort(self):
    def fn(x, mask):
      m = ~mask
      dyn = x[m]
      return torch.argsort(dyn, dim=0)

    # Use distinct values per column so argsort order is unique.
    self._run_dds_and_assert(
        fn,
        [
            (
                torch.arange(16 * 8, dtype=torch.float32).reshape(16, 8),
                _make_inverted_mask(16, c),
            )
            for c in (4, 6, 8)
        ],
    )

  def test_consumer_embedding(self):
    weight = torch.randn(32, 8)

    def fn(x, mask, w):
      m = ~mask
      idx = x[m]
      return F.embedding(idx, w)

    self._run_dds_and_assert(
        fn,
        [
            (
                torch.arange(16, dtype=torch.int32),
                _make_inverted_mask(16, c),
                weight,
            )
            for c in (4, 6, 8)
        ],
    )

  @unittest.skip(
      "Crashes with SIGABRT in MLIR RankedTensorType::getNumElements() on"
      " dynamic shaped type"
  )
  def test_consumer_masked_scatter(self):
    def fn(x, mask):
      m = ~mask
      dyn = x[m]
      dst = torch.zeros_like(x)
      return dst.masked_scatter(m.unsqueeze(1).expand_as(dst), dyn * 2.0)

    self._run_dds_and_assert(fn, self._make_2d_float_inputs())

  @unittest.skip(
      "Crashes with SIGABRT in MLIR RankedTensorType::getNumElements() on"
      " dynamic shaped type"
  )
  def test_consumer_masked_scatter_inplace(self):
    def fn(x, mask):
      m = ~mask
      dyn = x[m]
      dst = torch.zeros_like(x)
      dst.masked_scatter_(m.unsqueeze(1).expand_as(dst), dyn * 2.0)
      return dst

    self._run_dds_and_assert(fn, self._make_2d_float_inputs())

  def test_consumer_scatter_add_inplace(self):
    def fn(x, mask):
      m = ~mask
      idx = torch.nonzero(m, as_tuple=True)[0]
      src = x[idx] * 2.0
      dst = torch.zeros_like(x)
      dst.scatter_add_(0, idx.unsqueeze(1).expand_as(src), src)
      return dst

    self._run_dds_and_assert(fn, self._make_2d_float_inputs())

  def test_consumer_cat_distinct_dynamic_dims(self):
    """Tests cat of two independently dynamic slices with a static tail."""
    tail = torch.randn(2, 8)

    def fn(x1, mask1, x2, mask2, static_tail):
      m1 = ~mask1
      m2 = ~mask2
      dyn1 = x1[m1]
      dyn2 = x2[m2]
      return torch.cat([dyn1, dyn2, static_tail], dim=0)

    self._run_dds_and_assert(
        fn,
        [
            (
                torch.randn(16, 8),
                _make_inverted_mask(16, c1),
                torch.randn(16, 8),
                _make_inverted_mask(16, c2),
                tail,
            )
            for c1, c2 in ((3, 5), (5, 7), (7, 4))
        ],
    )

  def test_consumer_lt_and_bitwise_and_2d_bool_broadcast(self):
    """Realistic lt + bitwise_and: 2D broadcast producing bool[K_dyn, 32]."""

    def fn(q_lens):
      lens = q_lens + 1
      row_lens = torch.repeat_interleave(lens, lens)
      cols = torch.arange(32, device=row_lens.device)
      mask = cols < row_lens.unsqueeze(1)
      return mask & (cols <= (row_lens - 1).unsqueeze(1))

    self._run_dds_and_assert(
        fn,
        [
            (torch.tensor([1, 1, 1, 1], dtype=torch.int32),),
            (torch.tensor([2, 1, 2, 1], dtype=torch.int32),),
            (torch.tensor([2, 2, 2, 1], dtype=torch.int32),),
        ],
    )

  def test_consumer_embedding_2d_dynamic_dim1(self):
    """Realistic embedding: 2D indices [4, K_dyn] with dynamic dim 1."""
    weight = torch.randn(32, 8)

    def fn(x, mask, w):
      m = ~mask
      idx = x[m]
      indices_2d = torch.stack([idx, idx + 1, idx + 2, idx + 3], dim=0)
      return F.embedding(indices_2d, w)

    self._run_dds_and_assert(
        fn,
        [
            (
                torch.arange(16, dtype=torch.int32),
                _make_inverted_mask(16, c),
                weight,
            )
            for c in (4, 6, 8)
        ],
    )

  def test_consumer_argsort_stable_1d_int(self):
    """Realistic argsort: 1D dynamic int tensor with stable=True."""

    def fn(x, mask):
      m = ~mask
      dyn = x[m]
      return torch.argsort(dyn, stable=True)

    self._run_dds_and_assert(
        fn,
        [
            (
                torch.tensor(
                    [3, 1, 2, 1, 0, 3, 2, 0, 1, 2, 3, 0, 1, 0, 2, 3],
                    dtype=torch.int32,
                ),
                _make_inverted_mask(16, c),
            )
            for c in (4, 6, 8)
        ],
    )


class DataDependentMultiHopTest(_DataDependentOpsTestBase):
  """Realistic multi-hop and composite-tower tests after a DDS graph break."""

  def test_qwen3_vl_pos_embed_chain(self):
    """Tests repeat_interleave -> coord math -> stack -> embedding -> sum."""
    pos_embed = torch.randn(64, 8)
    widths = torch.tensor([4, 4, 4], dtype=torch.int32)
    corner_weights = torch.tensor([0.25, 0.25, 0.25, 0.25]).view(4, 1, 1)

    def fn(hw, w, emb, weights):
      hw_t = hw + 1
      img_ids = torch.arange(3, dtype=torch.int32, device=hw_t.device)
      image_id = torch.repeat_interleave(img_ids, hw_t)
      offsets = torch.cumsum(hw_t, dim=0) - hw_t
      local = (
          torch.arange(
              image_id.shape[0], dtype=torch.int32, device=image_id.device
          )
          - offsets[image_id]
      )
      row = (local // w[image_id]).clamp(max=6)
      col = (local % w[image_id]).clamp(max=6)
      corners = torch.stack(
          [
              row * 8 + col,
              row * 8 + col + 1,
              (row + 1) * 8 + col,
              (row + 1) * 8 + col + 1,
          ],
          dim=0,
      )
      return (F.embedding(corners, emb) * weights).sum(dim=0)

    self._run_dds_and_assert(
        fn,
        [
            (
                torch.tensor([1, 1, 2], dtype=torch.int32),
                widths,
                pos_embed,
                corner_weights,
            ),
            (
                torch.tensor([2, 2, 2], dtype=torch.int32),
                widths,
                pos_embed,
                corner_weights,
            ),
            (
                torch.tensor([3, 2, 3], dtype=torch.int32),
                widths,
                pos_embed,
                corner_weights,
            ),
        ],
        rtol=1e-4,
        atol=1e-4,
    )

  def test_vlm_pad_drop_transformer_tower(self):
    """Tests bool-mask pad drop -> LayerNorm -> SDPA -> SwiGLU MLP tower."""
    dim = 16
    num_heads = 2
    head_dim = dim // num_heads
    wq = torch.randn(dim, dim) * 0.2
    wk = torch.randn(dim, dim) * 0.2
    wv = torch.randn(dim, dim) * 0.2
    wo = torch.randn(dim, dim) * 0.2
    w_gate = torch.randn(32, dim) * 0.2
    w_up = torch.randn(32, dim) * 0.2
    w_down = torch.randn(dim, 32) * 0.2

    def fn(x, mask, q_w, k_w, v_w, o_w, gate_w, up_w, down_w):
      m = ~mask
      tokens = x[m]
      h = F.layer_norm(tokens, (dim,))
      q = F.linear(h, q_w).view(1, -1, num_heads, head_dim).transpose(1, 2)
      k = F.linear(h, k_w).view(1, -1, num_heads, head_dim).transpose(1, 2)
      v = F.linear(h, v_w).view(1, -1, num_heads, head_dim).transpose(1, 2)
      attn = (
          F.scaled_dot_product_attention(q, k, v)
          .transpose(1, 2)
          .reshape(-1, dim)
      )
      tokens = tokens + F.linear(attn, o_w)
      h2 = F.layer_norm(tokens, (dim,))
      mlp = F.linear(F.silu(F.linear(h2, gate_w)) * F.linear(h2, up_w), down_w)
      return tokens + mlp

    self._run_dds_and_assert(
        fn,
        [
            (
                torch.randn(16, dim),
                _make_inverted_mask(16, c),
                wq,
                wk,
                wv,
                wo,
                w_gate,
                w_up,
                w_down,
            )
            for c in (4, 6, 8)
        ],
        rtol=2e-2,
        atol=2e-2,
    )

  def test_modality_split_router_mlp_scatter_sink(self):
    """Tests nonzero -> gather -> fp32 router -> MLP -> scatter_add_ sink."""
    dim = 16
    w_router = torch.randn(4, dim) * 0.2
    w1 = torch.randn(32, dim) * 0.2
    w2 = torch.randn(dim, 32) * 0.2

    def fn(x, mask, router_w, fc1_w, fc2_w):
      m = ~mask
      idx = torch.nonzero(m, as_tuple=True)[0]
      selected = x[idx]
      router_probs = F.softmax(
          F.linear(selected.to(torch.float32), router_w), dim=-1
      )
      expert_out = F.linear(
          F.gelu(F.linear(selected, fc1_w)), fc2_w
      ) * router_probs[:, :1].to(selected.dtype)
      out = torch.zeros_like(x)
      out.scatter_add_(0, idx.unsqueeze(1).expand_as(expert_out), expert_out)
      return out

    self._run_dds_and_assert(
        fn,
        [
            (
                torch.randn(16, dim),
                _make_inverted_mask(16, c),
                w_router,
                w1,
                w2,
            )
            for c in (4, 6, 8)
        ],
        rtol=2e-2,
        atol=2e-2,
    )


if __name__ == "__main__":
  absltest.main()
