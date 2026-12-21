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

"""Test demonstrating dynamic execution through torch.compile() with input/output as dynamic views."""

from collections.abc import Callable, Sequence
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch._dynamo import testing as dynamo_testing
from torch_tpu._internal import testing as tt_testing
from torch_tpu._internal.compile.dynamic import view_decomposition
from torch_tpu._internal.utils import test_utils as utils
from tests import seed_test_utils


def _add_one(x: torch.Tensor) -> torch.Tensor:
  return x + 1.0


def _make_broadcast_2d_inputs(
    n: int, device: torch.device
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
  base_cpu = torch.randn(1, 8)
  return (base_cpu.expand(n, 8),), (base_cpu.to(device).expand(n, 8),)


def _make_broadcast_4d_inputs(
    n: int, device: torch.device
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
  base_cpu = torch.randn(2, 1, n, 8)
  return (base_cpu.expand(2, 4, n, 8),), (
      base_cpu.to(device).expand(2, 4, n, 8),
  )


def _make_unaligned_flat_inputs(
    seq_len: int, device: torch.device, transpose: bool = False
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
  flat_cpu = torch.arange(20000, dtype=torch.float32)
  view_cpu = flat_cpu[4103 : 4103 + seq_len * 64].view(seq_len, 64)
  view_tpu = flat_cpu.to(device)[4103 : 4103 + seq_len * 64].view(seq_len, 64)
  if transpose:
    view_cpu, view_tpu = view_cpu.t(), view_tpu.t()
  return (view_cpu,), (view_tpu,)


def _make_scalar_offset_inputs(
    seq_len: int, device: torch.device
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
  scalar_buf_cpu = torch.arange(20, dtype=torch.float32)
  x_cpu = torch.arange(seq_len * 8, dtype=torch.float32).reshape(seq_len, 8)
  return (x_cpu, scalar_buf_cpu[17]), (
      x_cpu.to(device),
      scalar_buf_cpu.to(device)[17],
  )


def _make_qkv_split_inputs(
    seq_len: int, device: torch.device
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
  qkv_cpu = torch.arange(2 * 3 * seq_len * 4, dtype=torch.float32).reshape(
      2, 3 * seq_len, 4
  )
  return qkv_cpu.split(seq_len, dim=1), qkv_cpu.to(device).split(seq_len, dim=1)


def _make_single_k_split_input(
    seq_len: int, device: torch.device
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
  qkv_cpu = torch.arange(2 * 3 * seq_len * 4, dtype=torch.float32).reshape(
      2, 3 * seq_len, 4
  )
  _, k_cpu, _ = qkv_cpu.split(seq_len, dim=1)
  _, k_tpu, _ = qkv_cpu.to(device).split(seq_len, dim=1)
  return (k_cpu,), (k_tpu,)


def _make_sliding_window_input(
    batch_and_seq: tuple[int, int], device: torch.device
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
  batch, seq_len = batch_and_seq
  cache_cpu = torch.arange(batch * seq_len * 8, dtype=torch.float32).reshape(
      batch, seq_len, 8
  )
  return (cache_cpu[:, -4:, :],), (cache_cpu.to(device)[:, -4:, :],)


def _make_rope_select_inputs(
    seq_len: int, device: torch.device
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
  rope_cpu = torch.arange(seq_len * 32 * 2, dtype=torch.float32).reshape(
      seq_len, 32, 2
  )
  return (rope_cpu[..., 1],), (rope_cpu.to(device)[..., 1],)


def _make_strided_view_inputs(
    base_shape: tuple[int, ...],
    dyn_dim: int,
    n: int,
    view_fn: Callable[[torch.Tensor], torch.Tensor],
    device: torch.device,
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
  shape = list(base_shape)
  shape[dyn_dim] = n
  base_cpu = torch.arange(
      torch.Size(shape).numel(), dtype=torch.float32
  ).reshape(shape)
  return (view_fn(base_cpu),), (view_fn(base_cpu.to(device)),)


class DynamicViewTest(seed_test_utils.RepeatableTest):

  def setUp(self):
    super().setUp()
    if not torch.accelerator.is_available():
      self.skipTest("TPU accelerator not available in this test environment.")
    tt_testing.reset_eager_state()
    self.device = torch.accelerator.current_accelerator()

  def test_static_size_dynamic_stride_input(self):
    class SlidingWindowCacheUpdate(torch.nn.Module):

      def __init__(self, sliding_window=128):
        super().__init__()
        self.sliding_window = sliding_window

      def forward(self, new_k, past_k=None):
        if past_k is not None:
          full_k = torch.cat([past_k, new_k], dim=2)
        else:
          full_k = new_k

        # Only retain the last sliding_window - 1 tokens in the returned cache.
        next_past_k = full_k[:, :, -self.sliding_window + 1 :, :]
        return next_past_k

    model_cpu = SlidingWindowCacheUpdate(sliding_window=128)
    model_tpu = SlidingWindowCacheUpdate(sliding_window=128)
    compiled_model = torch.compile(model_tpu, backend="tpu", dynamic=None)

    with torch.no_grad():
      # Prefill (seq_len = 256 >= sliding_window 128):
      # Model returns past_k_1 of length sliding_window - 1 = 127.
      new_k_prefill_cpu = torch.arange(
          16 * 8 * 256 * 8, dtype=torch.int32
      ).reshape(16, 8, 256, 8)
      new_k_prefill_tpu = new_k_prefill_cpu.to(self.device)
      past_k_1_cpu = model_cpu(new_k_prefill_cpu, None)
      past_k_1_tpu = compiled_model(new_k_prefill_tpu, None)
      utils.assert_close(past_k_1_tpu.cpu(), past_k_1_cpu)

      # Decode Step 1 (past_k length 127 -> full_k length 128 -> past_k_2 length 127):
      # Compiles static decode frame for past_k size 127.
      new_k_token_1_cpu = torch.arange(
          16 * 8 * 1 * 8, dtype=torch.int32
      ).reshape(16, 8, 1, 8)
      new_k_token_1_tpu = new_k_token_1_cpu.to(self.device)
      past_k_2_cpu = model_cpu(new_k_token_1_cpu, past_k_1_cpu)
      past_k_2_tpu = compiled_model(new_k_token_1_tpu, past_k_1_tpu)
      utils.assert_close(past_k_2_tpu.cpu(), past_k_2_cpu)

      # Decode Step 2 (past_k length 127 -> full_k length 128 -> dynamic frame):
      # past_k_2 was produced by model's slice from dynamic full_k_1.
      # When past_k_2 enters compiled_model as an input argument:
      #   - Size is static: torch.Size([16, 8, 127, 8]) (because length is always 127)
      #   - Stride is dynamic: (8*s0, s0, 8, 1) (inherited from the dynamic full_k buffer)
      new_k_token_2_cpu = torch.arange(
          16 * 8 * 1 * 8, dtype=torch.int32
      ).reshape(16, 8, 1, 8)
      new_k_token_2_tpu = new_k_token_2_cpu.to(self.device)
      past_k_3_cpu = model_cpu(new_k_token_2_cpu, past_k_2_cpu)
      past_k_3_tpu = compiled_model(new_k_token_2_tpu, past_k_2_tpu)
      utils.assert_close(past_k_3_tpu.cpu(), past_k_3_cpu)

      # Decode Step 3 (past_k length 127 -> full_k length 128 -> dynamic frame):
      # past_k_2 was produced by model's slice from dynamic full_k_1.
      # When past_k_2 enters compiled_model as an input argument:
      #   - Size is static: torch.Size([16, 8, 127, 8]) (because length is always 127)
      #   - Stride is dynamic: (8*s0, s0, 8, 1) (inherited from the dynamic full_k buffer)
      new_k_token_3_cpu = torch.arange(
          16 * 8 * 1 * 8, dtype=torch.int32
      ).reshape(16, 8, 1, 8)
      new_k_token_3_tpu = new_k_token_3_cpu.to(self.device)
      past_k_4_cpu = model_cpu(new_k_token_3_cpu, past_k_3_cpu)
      past_k_4_tpu = compiled_model(new_k_token_3_tpu, past_k_3_tpu)
      utils.assert_close(past_k_4_tpu.cpu(), past_k_4_cpu)

  def test_dynamic_size_dynamic_stride_input(self):
    class DynamicViewModule(torch.nn.Module):

      def forward(self, x):
        # Operates on an input tensor that is a dynamic non-contiguous view
        return x + 1

    model_cpu = DynamicViewModule()
    model_tpu = DynamicViewModule()
    compiled_model = torch.compile(model_tpu, backend="tpu", dynamic=None)

    with torch.no_grad():
      # Step 1: Pass a dynamic non-contiguous view (transpose on dynamic seq_len)
      base_1_cpu = torch.arange(16 * 8 * 20 * 64, dtype=torch.int32).reshape(
          16, 8, 20, 64
      )
      view_1_cpu = base_1_cpu.transpose(
          1, 2
      )  # shape [16, 20, 8, 64], non-contiguous
      view_1_tpu = base_1_cpu.to(self.device).transpose(1, 2)
      out_1_cpu = model_cpu(view_1_cpu)
      out_1_tpu = compiled_model(view_1_tpu)
      utils.assert_close(out_1_tpu.cpu(), out_1_cpu)

      # Step 2: Pass a different dynamic seq_len with the same dynamic non-contiguous view
      base_2_cpu = torch.arange(16 * 8 * 30 * 64, dtype=torch.int32).reshape(
          16, 8, 30, 64
      )
      view_2_cpu = base_2_cpu.transpose(
          1, 2
      )  # shape [16, 30, 8, 64], non-contiguous
      view_2_tpu = base_2_cpu.to(self.device).transpose(1, 2)
      out_2_cpu = model_cpu(view_2_cpu)
      out_2_tpu = compiled_model(view_2_tpu)
      utils.assert_close(out_2_tpu.cpu(), out_2_cpu)

      # Step 3: Pass a different dynamic seq_len with the same dynamic non-contiguous view
      base_3_cpu = torch.arange(16 * 8 * 40 * 64, dtype=torch.int32).reshape(
          16, 8, 40, 64
      )
      view_3_cpu = base_3_cpu.transpose(
          1, 2
      )  # shape [16, 40, 8, 64], non-contiguous
      view_3_tpu = base_3_cpu.to(self.device).transpose(1, 2)
      out_3_cpu = model_cpu(view_3_cpu)
      out_3_tpu = compiled_model(view_3_tpu)
      utils.assert_close(out_3_tpu.cpu(), out_3_cpu)

  def test_unit_dim_arbitrary_stride_state_input(self):
    """Tests a state input whose size-1 batch dim has an arbitrary stride.

    torch.zeros_like() copies such strides verbatim (e.g. HF linear-attention
    recurrent states). The input is contiguous and must not be reconstructed
    as a view with a larger base than its storage.
    """

    class RecurrentStateUpdate(torch.nn.Module):

      def forward(self, x, state):
        # x: [1, seq, 64], state: [1, 8, 4, 64] (updated in place).
        new_state = state * 0.5 + x.sum(dim=1)[:, None, None, :]
        state.copy_(new_state)
        return x + new_state.mean(dim=(1, 2)).unsqueeze(1)

    model_cpu = RecurrentStateUpdate()
    compiled_model = torch.compile(
        RecurrentStateUpdate(),
        backend="tpu",
        dynamic=None,
    )

    shape, stride = (1, 8, 4, 64), (4096, 256, 64, 1)
    state_cpu = torch.empty_strided(shape, stride).copy_(torch.randn(shape))
    state_tpu = torch.empty_strided(shape, stride, device=self.device)
    state_tpu.copy_(state_cpu.to(self.device))
    self.assertEqual(state_tpu.stride(), stride)
    # The reconstructed base must cover exactly the state's storage.
    self.assertEqual(
        view_decomposition.get_base_tensor(state_tpu).numel(),
        _storage_numel(state_tpu),
    )

    with torch.no_grad():
      # The second and third steps run the bounded-dynamic executable.
      for seq_len in (5, 9, 13):
        x_cpu = torch.randn(1, seq_len, 64)
        out_cpu = model_cpu(x_cpu, state_cpu)
        out_tpu = compiled_model(x_cpu.to(self.device), state_tpu)
        utils.assert_close(out_tpu.cpu(), out_cpu)
        utils.assert_close(state_tpu.cpu(), state_cpu)

  def test_unit_dim_arbitrary_stride_transposed_state_input(self):
    """Tests a transposed view of a state whose size-1 dim has a bogus stride."""

    class TransposedStateRead(torch.nn.Module):

      def forward(self, x, state_t):
        # x: [1, seq, 64], state_t: [1, 4, 8, 64] (transposed view).
        return x + state_t.amax(dim=2).sum(dim=1, keepdim=True)

    model_cpu = TransposedStateRead()
    compiled_model = torch.compile(
        TransposedStateRead(),
        backend="tpu",
        dynamic=None,
    )

    shape, stride = (1, 8, 4, 64), (4096, 256, 64, 1)
    state_cpu = torch.empty_strided(shape, stride).copy_(torch.randn(shape))
    state_tpu = torch.empty_strided(shape, stride, device=self.device)
    state_tpu.copy_(state_cpu.to(self.device))
    state_t_cpu = state_cpu.transpose(1, 2)
    state_t_tpu = state_tpu.transpose(1, 2)
    # The reconstructed base must not exceed the state's storage.
    self.assertLessEqual(
        view_decomposition.get_base_tensor(state_t_tpu).numel(),
        _storage_numel(state_t_tpu),
    )

    with torch.no_grad():
      # The second and third steps run the bounded-dynamic executable.
      for seq_len in (5, 9, 13):
        x_cpu = torch.randn(1, seq_len, 64)
        out_cpu = model_cpu(x_cpu, state_t_cpu)
        out_tpu = compiled_model(x_cpu.to(self.device), state_t_tpu)
        utils.assert_close(out_tpu.cpu(), out_cpu)

  def _check_dynamic_unit_slice_input(
      self,
      base_shape: tuple[int, ...],
      seq_dim: int,
      view_fn: Callable[[torch.Tensor], torch.Tensor],
      slice_dim: int,
  ) -> None:
    """Runs a size-1 slice of a growing base, which has dynamic strides.

    The decomposition must rebuild the original base dims with a single slice
    (no permute or flattened dims).

    Args:
      base_shape: Shape of the sliced base; `seq_dim` grows across steps.
      seq_dim: Dimension of the base that grows across steps.
      view_fn: Takes the base and returns the size-1 slice passed as input.
      slice_dim: Base dimension sliced by `view_fn`.
    """

    class AddOne(torch.nn.Module):

      def forward(self, x):
        return x + 1

    torch._dynamo.reset()
    model_cpu = AddOne()
    compiled_model = torch.compile(AddOne(), backend="tpu", dynamic=None)

    with torch.no_grad():
      # The second and third steps run the bounded-dynamic executable.
      for seq_len in (20, 30, 40):
        shape = list(base_shape)
        shape[seq_dim] = seq_len
        base_cpu = torch.randn(shape)
        view_cpu = view_fn(base_cpu)
        view_tpu = view_fn(base_cpu.to(self.device))

        decomp = view_decomposition.decompose_into_view_sequence(view_tpu)
        self.assertIsNotNone(decomp)
        decomp_base_shape, view_ops = decomp
        self.assertEqual(decomp_base_shape, shape)
        self.assertLen(view_ops, 1)
        self.assertEqual(view_ops[0][0], "slice")
        self.assertEqual(view_ops[0][1][0], slice_dim)
        base_tpu = view_decomposition.get_base_tensor(view_tpu)
        self.assertEqual(list(base_tpu.shape), shape)

        out_tpu = compiled_model(view_tpu)
        utils.assert_close(out_tpu.cpu(), model_cpu(view_cpu))

  def test_dynamic_last_token_slice_input(self):
    """Tests `hidden[:, -1:, :]` for batch sizes 1 and 2."""
    for batch in (1, 2):
      with self.subTest(batch=batch):
        self._check_dynamic_unit_slice_input(
            (batch, 20, 64), 1, lambda x: x[:, -1:, :], slice_dim=1
        )

  def test_dynamic_last_input_id_slice_input(self):
    """Tests `input_ids[:, -1:]`, where every dim has size 1."""
    self._check_dynamic_unit_slice_input(
        (1, 20), 1, lambda x: x[:, -1:], slice_dim=1
    )

  def test_dynamic_middle_token_slice_input(self):
    """Tests `hidden[:, 3:4, :]` with batch size 1 (constant storage offset)."""
    self._check_dynamic_unit_slice_input(
        (1, 20, 64), 1, lambda x: x[:, 3:4, :], slice_dim=1
    )

  def test_dynamic_last_position_slice_input(self):
    """Tests `cache[:, :, -1:, :]`."""
    self._check_dynamic_unit_slice_input(
        (2, 4, 20, 8), 2, lambda x: x[:, :, -1:, :], slice_dim=2
    )

  def test_dynamic_first_position_slice_input(self):
    """Tests `cache[:, :, :1, :]` with batch size 1 (zero storage offset)."""
    self._check_dynamic_unit_slice_input(
        (1, 4, 20, 8), 2, lambda x: x[:, :, :1, :], slice_dim=2
    )

  def _check_dynamic_multi_op_view_input(
      self,
      base_shape: tuple[int, ...],
      seq_dim: int,
      view_fn: Callable[[torch.Tensor], torch.Tensor],
      expected_view_ops: list[str],
  ) -> None:
    """Runs a view of a growing base that decomposes into several view ops.

    Every inserted view op, not only the last one, must carry the metadata
    that the dynamism passes read.

    Args:
      base_shape: Shape of the viewed base; `seq_dim` grows across steps.
      seq_dim: Dimension of the base that grows across steps.
      view_fn: Takes the base and returns the view passed as input.
      expected_view_ops: Expected kinds of the decomposed view ops in order.
    """

    class AddOne(torch.nn.Module):

      def forward(self, x):
        return x + 1

    torch._dynamo.reset()
    model_cpu = AddOne()
    compiled_model = torch.compile(AddOne(), backend="tpu", dynamic=None)

    with torch.no_grad():
      # The second and third steps run the bounded-dynamic executable.
      for seq_len in (20, 30, 40):
        shape = list(base_shape)
        shape[seq_dim] = seq_len
        base_cpu = torch.randn(shape)
        view_cpu = view_fn(base_cpu)
        view_tpu = view_fn(base_cpu.to(self.device))

        decomp = view_decomposition.decompose_into_view_sequence(view_tpu)
        self.assertIsNotNone(decomp)
        _, view_ops = decomp
        self.assertEqual([op for op, _ in view_ops], expected_view_ops)

        out_tpu = compiled_model(view_tpu)
        utils.assert_close(out_tpu.cpu(), model_cpu(view_cpu))

  def test_dynamic_transposed_slice_input(self):
    """Tests `k.transpose(1, 2)[:, :4]` (slice, then permute)."""
    self._check_dynamic_multi_op_view_input(
        (2, 3, 20, 8),
        2,
        lambda x: x.transpose(1, 2)[:, :4],
        ["slice", "permute"],
    )

  def test_dynamic_two_dim_slice_input(self):
    """Tests `hidden[:, 1:3, 2:6]` (two slices)."""
    self._check_dynamic_multi_op_view_input(
        (2, 20, 8), 1, lambda x: x[:, 1:3, 2:6], ["slice", "slice"]
    )

  def _assert_view_input_compiles(
      self,
      fn: Callable[..., torch.Tensor],
      step_args: Sequence[Any],
      make_inputs_fn: Callable[
          [Any, torch.device],
          tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]],
      ],
      expected_compiles: Sequence[int],
  ) -> None:
    torch._dynamo.reset()
    counter = dynamo_testing.CompileCounterWithBackend("tpu")
    fn_tpu = torch.compile(fn, backend=counter, dynamic=None)
    compilations: list[int] = []
    with torch.no_grad():
      for step_arg in step_args:
        cpu_args, tpu_args = make_inputs_fn(step_arg, self.device)
        before = counter.frame_count
        out_tpu = fn_tpu(*tpu_args)
        compilations.append(counter.frame_count - before)
        utils.assert_close(out_tpu.cpu(), fn(*cpu_args))
    self.assertSequenceEqual(compilations, expected_compiles)

  @parameterized.named_parameters(
      ("broadcast_2d", _add_one, (10, 15, 20, 25), _make_broadcast_2d_inputs),
      ("broadcast_4d", _add_one, (10, 15, 20, 25), _make_broadcast_4d_inputs),
      (
          "unaligned_1d_flat_2d",
          _add_one,
          (8, 12, 16, 20),
          _make_unaligned_flat_inputs,
      ),
      (
          "unaligned_1d_flat_2d_t",
          _add_one,
          (8, 12, 16, 20),
          lambda s, dev: _make_unaligned_flat_inputs(s, dev, transpose=True),
      ),
      (
          "zero_dim_scalar",
          lambda x, scalar: x + scalar,
          (10, 11, 15, 20),
          _make_scalar_offset_inputs,
      ),
      (
          "qkv_split_aliased_inputs",
          lambda q, k, v: q + k * 2.0 + v * 3.0,
          (8, 12, 14, 16),
          _make_qkv_split_inputs,
      ),
      (
          "single_split_slice",
          _add_one,
          (8, 12, 16, 20),
          _make_single_k_split_input,
      ),
      (
          "sliding_window_dynamic_batch",
          _add_one,
          ((2, 18), (3, 22), (4, 26), (5, 30)),
          _make_sliding_window_input,
      ),
  )
  @absltest.skip("TODO(b/582377587): Enable with general view decomposition.")
  def test_general_view_input_no_recompile(
      self,
      fn: Callable[..., torch.Tensor],
      step_args: Sequence[Any],
      make_inputs_fn: Callable[
          [Any, torch.device],
          tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]],
      ],
  ) -> None:
    self._assert_view_input_compiles(
        fn, step_args, make_inputs_fn, [1, 1, 0, 0]
    )

  @parameterized.named_parameters(
      (
          "rope_cache_select",
          (10, 11, 15, 20),
          _make_rope_select_inputs,
      ),
      (
          "slice_mid_step2",
          (10, 11, 12, 13, 15, 16),
          lambda n, dev: _make_strided_view_inputs(
              (2, 10, 4), 1, n, lambda b: b[:, ::2, :], dev
          ),
      ),
      (
          "transpose_slice_step2",
          (10, 11, 12, 13, 15, 16),
          lambda n, dev: _make_strided_view_inputs(
              (2, 8, 10, 4),
              2,
              n,
              lambda b: b.transpose(1, 2)[:, :, ::2, :],
              dev,
          ),
      ),
      (
          "transpose_slice_dyn_step2",
          (10, 11, 12, 13, 15, 16),
          lambda n, dev: _make_strided_view_inputs(
              (2, 4, 10), 2, n, lambda b: b.transpose(1, 2)[:, ::2, :], dev
          ),
      ),
      (
          "slice_mid_step3",
          (8, 11, 12, 13, 14, 15),
          lambda n, dev: _make_strided_view_inputs(
              (2, 8, 4), 1, n, lambda b: b[:, 1::3, :], dev
          ),
      ),
  )
  @absltest.skip("TODO(b/582377587): Enable with strided dynamic view support.")
  def test_strided_view_input_no_recompile(
      self,
      step_args: Sequence[int],
      make_inputs_fn: Callable[
          [int, torch.device],
          tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]],
      ],
  ) -> None:
    expected_compiles = [1, 1] + [0] * (len(step_args) - 2)
    self._assert_view_input_compiles(
        _add_one, step_args, make_inputs_fn, expected_compiles
    )

  @parameterized.named_parameters(
      (
          "prefix_slice",
          lambda n: (2, 64, 4),
          lambda base, n: base[:, :n, :],
      ),
      (
          "transposed",
          lambda n: (2, 4, n),
          lambda base, n: base.transpose(1, 2),
      ),
      (
          "strided_slice",
          lambda n: (2, n, 4),
          lambda base, n: base[:, ::2, :],
      ),
  )
  @absltest.skip("TODO(b/582377587): Enable with strided dynamic view support.")
  def test_inplace_mutation_on_dynamic_view_input_no_recompile(
      self,
      shape_fn: Callable[[int], tuple[int, ...]],
      view_fn: Callable[[torch.Tensor, int], torch.Tensor],
  ):
    def mutate_view(v: torch.Tensor) -> torch.Tensor:
      v.add_(1.0)
      return v * 2.0

    torch._dynamo.reset()
    counter = dynamo_testing.CompileCounterWithBackend("tpu")
    fn_tpu = torch.compile(mutate_view, backend=counter, dynamic=None)
    compilations: list[int] = []
    with torch.no_grad():
      for n in (20, 31, 40, 51):
        base_cpu = torch.arange(
            torch.Size(shape_fn(n)).numel(), dtype=torch.float32
        ).reshape(shape_fn(n))
        base_tpu = base_cpu.clone().to(self.device)
        view_cpu = view_fn(base_cpu, n)
        view_tpu = view_fn(base_tpu, n)
        before = counter.frame_count
        out_tpu = fn_tpu(view_tpu)
        compilations.append(counter.frame_count - before)
        out_cpu = mutate_view(view_cpu)
        utils.assert_close(out_tpu.cpu(), out_cpu)
        utils.assert_close(view_tpu.cpu(), view_cpu)
        utils.assert_close(base_tpu.cpu(), base_cpu)
    self.assertEqual(compilations, [1, 1, 0, 0])

  @absltest.skip("TODO(b/582377587): Enable with general view decomposition.")
  def test_static_view_varying_storage_offset_recompiles(self):
    # When every dim of the view is static (2, 4, 8), Dynamo forces a static
    # storage_offset; _guard_input_storage_offsets must recompile rather than
    # silently reading the stale trace-time offset.
    torch._dynamo.reset()
    static_counter = dynamo_testing.CompileCounterWithBackend("tpu")
    fn_static_win = torch.compile(
        _add_one, backend=static_counter, dynamic=None
    )
    with torch.no_grad():
      for seq_len in (18, 22, 26):
        cache_cpu = torch.arange(2 * seq_len * 8, dtype=torch.float32).reshape(
            2, seq_len, 8
        )
        win_cpu = cache_cpu[:, -4:, :]
        win_tpu = cache_cpu.to(self.device)[:, -4:, :]
        utils.assert_close(fn_static_win(win_tpu).cpu(), win_cpu + 1.0)
    self.assertEqual(static_counter.frame_count, 3)

  @parameterized.named_parameters(
      (
          "unaligned_nd_packed_buffer",
          (8, 12),
          lambda step_size, dev: torch.arange(
              2 * (1 + step_size * 64), dtype=torch.float32, device=dev
          )
          .reshape(2, 1 + step_size * 64)[:, 1:]
          .view(2, step_size, 64),
      ),
      (
          "overlapping_unfold",
          (10, 14),
          lambda step_size, dev: torch.arange(
              step_size, dtype=torch.float32, device=dev
          ).unfold(0, 4, 1),
      ),
      # Reachable via standard slice + view (PyTorch test_as_strided.py):
      # shape (2, s, 2), strides (2*s + 1, 2, 1), where the outer stride is not
      # divisible by the inner contiguous block stride 2.
      (
          "reachable_non_multiple_3d_slice_view",
          (4, 6),
          lambda step_size, dev: torch.arange(
              2 * (2 * step_size + 1), dtype=torch.float32, device=dev
          )
          .reshape(2, 2 * step_size + 1)[:, : 2 * step_size]
          .view(2, step_size, 2),
      ),
  )
  def test_unsupported_graph_input_view_raises(
      self,
      step_sizes: Sequence[int],
      make_view: Callable[[int, torch.device], torch.Tensor],
  ) -> None:
    torch._dynamo.reset()
    fn_tpu = torch.compile(_add_one, backend="tpu", dynamic=None)
    with torch.no_grad():
      first_view = make_view(step_sizes[0], self.device)
      utils.assert_close(fn_tpu(first_view).cpu(), _add_one(first_view.cpu()))
      with self.assertRaises(  # ASSERT_RAISES_OK=Negative contract test.
          torch._dynamo.exc.BackendCompilerFailed
      ) as cm:
        for step_size in step_sizes[1:]:
          fn_tpu(make_view(step_size, self.device))
    self.assertIsInstance(cm.exception.inner_exception, NotImplementedError)
    self.assertIn(
        "Unsupported view decomposition", str(cm.exception.inner_exception)
    )

  def test_cross_rank_unit_dim_view_dynamic_broadcast(self):
    """Tests broadcasting a view that moves a size-1 dim across a dynamic dim."""

    class Model(torch.nn.Module):

      def forward(self, x):
        # [4, seq, 1, 32] -> [4, 1, 1, seq, 32] -> [4, 1, 2, seq, 32].
        return x.transpose(1, 2).unsqueeze(2).expand(-1, -1, 2, -1, -1) + 1.0

    model_cpu = Model()
    torch._dynamo.reset()  # pylint: disable=protected-access
    compiled_model = torch.compile(Model(), backend="tpu", dynamic=None)

    with torch.no_grad():
      for seq_len in (12, 20, 16):
        x_cpu = torch.randn(4, seq_len, 1, 32)
        x_tpu = x_cpu.to(self.device)
        torch._dynamo.mark_dynamic(x_tpu, 1, min=4, max=32)  # pylint: disable=protected-access
        out_tpu = compiled_model(x_tpu)
        utils.assert_close(out_tpu.cpu(), model_cpu(x_cpu))

  # TODO(b/582377587): Remove or convert to a positive test when enabling
  # test_disjoint_aliased_inputs_mutation (synthetic base support).
  def test_overlapping_aliased_inputs_mutation_raises(self):
    """Pins current fail-fast error on mutating overlapping aliased inputs."""

    def mutate_aliased(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
      a.add_(1.0)
      return a + b

    torch._dynamo.reset()
    fn_tpu = torch.compile(mutate_aliased, backend="tpu", dynamic=None)
    with torch.no_grad():
      base_tpu = torch.arange(
          4 * 32, dtype=torch.float32, device=self.device
      ).reshape(4, 32)
      a_tpu = base_tpu[:, :6]
      b_tpu = base_tpu[:, 2:8]
      torch._dynamo.mark_dynamic(a_tpu, 1, min=4, max=16)
      torch._dynamo.mark_dynamic(b_tpu, 1, min=4, max=16)
      with self.assertRaises(  # ASSERT_RAISES_OK=Negative contract test.
          torch._dynamo.exc.BackendCompilerFailed
      ) as cm:
        fn_tpu(a_tpu, b_tpu)
    self.assertIsInstance(cm.exception.inner_exception, NotImplementedError)
    self.assertIn("unhandled SymInt usage", str(cm.exception.inner_exception))

  @absltest.skip(
      "TODO(b/582377587): Enable once disjoint aliased input mutation"
      " (synthetic base) is supported."
  )
  def test_disjoint_aliased_inputs_mutation(self):
    """Tests mutating one of two disjoint split views of a dynamic base."""

    def mutate_first_split(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
      q.add_(1.0)
      return q + k

    torch._dynamo.reset()
    counter = dynamo_testing.CompileCounterWithBackend("tpu")
    fn_tpu = torch.compile(mutate_first_split, backend=counter, dynamic=None)
    with torch.no_grad():
      for seq_len in (8, 12, 16, 20):
        qkv_cpu = torch.arange(
            2 * 3 * seq_len * 4, dtype=torch.float32
        ).reshape(2, 3 * seq_len, 4)
        qkv_tpu = qkv_cpu.clone().to(self.device)
        q_cpu, k_cpu, _ = qkv_cpu.split(seq_len, dim=1)
        q_tpu, k_tpu, _ = qkv_tpu.split(seq_len, dim=1)
        out_tpu = fn_tpu(q_tpu, k_tpu)
        out_cpu = mutate_first_split(q_cpu, k_cpu)
        utils.assert_close(out_tpu.cpu(), out_cpu)
        utils.assert_close(qkv_tpu.cpu(), qkv_cpu)
    self.assertEqual(counter.frame_count, 2)

  @absltest.skip("TODO(b/582377587): Enable with general view decomposition.")
  def test_broadcast_view_input_inplace_mutation_raises(self):
    """Tests that in-place write-back to a dynamic stride-0 broadcast raises."""

    def mutate_broadcast(v: torch.Tensor) -> torch.Tensor:
      v.add_(1.0)
      return v

    torch._dynamo.reset()
    fn_tpu = torch.compile(mutate_broadcast, backend="tpu", dynamic=None)
    with torch.no_grad():
      base_tpu = torch.arange(8, dtype=torch.float32, device=self.device).view(
          1, 8
      )
      v_tpu = base_tpu.expand(6, 8)
      torch._dynamo.mark_dynamic(v_tpu, 0, min=2, max=32)
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Negative contract test.
          RuntimeError,
          "inplace writes to overlapping views are undefined behavior",
      ):
        fn_tpu(v_tpu)

  def test_contiguity_flip_same_shape_unit_slice(self):
    """Tests inputs flipping between contiguous and sliced non-contiguous."""

    def make_inputs(cols: int, dev: torch.device):
      base = torch.arange(4 * cols, dtype=torch.float32).reshape(4, cols)
      return (base[:, :8],), (base.to(dev)[:, :8],)

    # Same shape (4, 8): contiguous stride (8, 1) vs sliced stride (16, 1) each
    # compile once, then reuse without recompiling.
    self._assert_view_input_compiles(
        _add_one, (8, 16, 8, 16), make_inputs, [1, 1, 0, 0]
    )

  @absltest.skip("TODO(b/582377587): Enable with strided dynamic view support.")
  def test_contiguity_flip_1d_dynamic_strided(self):
    """Tests 1-D dynamic input flipping between stride 1 and stride 2."""
    torch._dynamo.reset()
    counter = dynamo_testing.CompileCounterWithBackend("tpu")
    fn_tpu = torch.compile(_add_one, backend=counter, dynamic=None)
    with torch.no_grad():
      # Base lengths alternate even/odd (20, 21, 28, 29), producing both even
      # and odd slice lengths (10, 11, 14, 15) across both stride-1 and
      # stride-2 inputs.
      for base_len in (20, 21, 28, 29):
        n = (base_len + 1) // 2
        base_cpu = torch.arange(base_len, dtype=torch.float32)
        base_tpu = base_cpu.to(self.device)
        contig_cpu, contig_tpu = base_cpu[:n], base_tpu[:n]
        strided_cpu, strided_tpu = base_cpu[::2], base_tpu[::2]
        torch._dynamo.mark_dynamic(contig_tpu, 0, min=4, max=32)
        torch._dynamo.mark_dynamic(strided_tpu, 0, min=4, max=32)
        utils.assert_close(fn_tpu(contig_tpu).cpu(), _add_one(contig_cpu))
        utils.assert_close(fn_tpu(strided_tpu).cpu(), _add_one(strided_cpu))
    # One dynamic compilation for stride-1 and one for stride-2, then reuse.
    self.assertEqual(counter.frame_count, 2)

  @parameterized.named_parameters(
      (
          "view_split_contiguous_dim",
          lambda x, n: x.expand(n, 4).view(n, 2, 2) + 1.0,
      ),
      (
          "reshape_across_broadcast_dim",
          lambda x, n: x.expand(n, 4).reshape(2 * n, 2) + 1.0,
      ),
  )
  def test_expand_then_view_or_reshape_dynamic(
      self,
      op_fn: Callable[[torch.Tensor, int | torch.SymInt], torch.Tensor],
  ):
    """Tests in-graph expand followed by view/reshape on a dynamic dim."""
    x_cpu = torch.arange(4, dtype=torch.float32).view(1, 4)
    x_tpu = x_cpu.to(self.device)

    def make_inputs(n: int, dev: torch.device):
      ref_cpu = torch.ones(n)
      ref_tpu = ref_cpu.to(dev)
      torch._dynamo.mark_dynamic(ref_tpu, 0, min=2, max=32)
      return (x_cpu, ref_cpu), (x_tpu, ref_tpu)

    self._assert_view_input_compiles(
        lambda x, ref: op_fn(x, ref.shape[0]),
        (4, 7, 10, 13),
        make_inputs,
        [1, 0, 0, 0],
    )

  def test_out_variant_transposed_view(self):
    """Tests `out=` writing into a transposed view with dynamic shapes."""

    def add_out(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
      return torch.add(x, 1.0, out=y.T)

    torch._dynamo.reset()
    counter = dynamo_testing.CompileCounterWithBackend("tpu")
    fn_tpu = torch.compile(add_out, backend=counter, dynamic=None)
    with torch.no_grad():
      for n in (4, 7, 10):
        x_cpu = torch.arange(n * 6, dtype=torch.float32).reshape(n, 6)
        y_cpu = torch.zeros(6, n, dtype=torch.float32)
        y_tpu = y_cpu.clone().to(self.device)
        x_tpu = x_cpu.to(self.device)
        torch._dynamo.mark_dynamic(x_tpu, 0, min=2, max=32)
        torch._dynamo.mark_dynamic(y_tpu, 1, min=2, max=32)
        out_tpu = fn_tpu(x_tpu, y_tpu)
        out_cpu = add_out(x_cpu, y_cpu)
        utils.assert_close(out_tpu.cpu(), out_cpu)
        utils.assert_close(y_tpu.cpu(), y_cpu)
    self.assertEqual(counter.frame_count, 1)

  @absltest.skip(
      "TODO(b/582377587): Enable with SplitCompiler dynamic backward output"
      " normalization."
  )
  def test_saved_noncontiguous_activation_symbolic_stride_backward(self):
    """Tests backward with a saved permuted activation of symbolic stride."""

    def fwd(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
      h = torch.tanh(x).permute(0, 2, 1)
      return h @ w

    torch._dynamo.reset()
    counter = dynamo_testing.CompileCounterWithBackend("tpu")
    fwd_tpu = torch.compile(fwd, backend=counter, dynamic=None)
    for n in (10, 14, 18):
      x_base = torch.randn(2, n, 12)
      w_base = torch.randn(2, n, 8)
      x_cpu = x_base.clone().requires_grad_(True)
      w_cpu = w_base.clone().requires_grad_(True)
      out_cpu = fwd(x_cpu, w_cpu)
      out_cpu.sum().backward()

      x_tpu = x_base.clone().to(self.device).requires_grad_(True)
      w_tpu = w_base.clone().to(self.device).requires_grad_(True)
      torch._dynamo.mark_dynamic(x_tpu, 1, min=4, max=32)
      torch._dynamo.mark_dynamic(w_tpu, 1, min=4, max=32)
      out_tpu = fwd_tpu(x_tpu, w_tpu)
      utils.assert_close(
          out_tpu.detach().cpu(), out_cpu.detach(), rtol=3e-2, atol=3e-2
      )
      out_tpu.sum().backward()
      utils.assert_close(x_tpu.grad.cpu(), x_cpu.grad, rtol=3e-2, atol=3e-2)
      utils.assert_close(w_tpu.grad.cpu(), w_cpu.grad, rtol=3e-2, atol=3e-2)
    self.assertEqual(counter.frame_count, 1)


def _storage_numel(tensor: torch.Tensor) -> int:
  return tensor.untyped_storage().nbytes() // tensor.element_size()


if __name__ == "__main__":
  absltest.main()
