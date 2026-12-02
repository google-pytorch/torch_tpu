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


def _make_qkv_split_inputs(
    seq_len: int, device: torch.device
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
  qkv_cpu = torch.arange(2 * 3 * seq_len * 4, dtype=torch.float32).reshape(
      2, 3 * seq_len, 4
  )
  qkv_tpu = qkv_cpu.to(device)
  return qkv_cpu.split(seq_len, dim=1), qkv_tpu.split(seq_len, dim=1)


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
  win_cpu = cache_cpu[:, -4:, :]
  win_tpu = cache_cpu.to(device)[:, -4:, :]
  return (win_cpu,), (win_tpu,)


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

  @parameterized.named_parameters(
      ("2d_expand", lambda b, n: b.expand(n, 8), (1, 8)),
      ("4d_expand", lambda b, n: b.expand(2, 4, n, 8), (2, 1, None, 8)),
  )
  def test_broadcast_view_input_2d_and_4d_no_recompile(
      self,
      view_fn: Callable[[torch.Tensor, int], torch.Tensor],
      template: tuple[int | None, ...],
  ):
    """Tests 2D and 4D broadcast views (`expand`) as compiled graph inputs."""
    torch._dynamo.reset()
    counter = dynamo_testing.CompileCounterWithBackend("tpu")
    fn_tpu = torch.compile(lambda v: v + 1.0, backend=counter, dynamic=None)
    compilations: list[int] = []
    with torch.no_grad():
      for n in (10, 15, 20, 25):
        base_shape = [n if d is None else d for d in template]
        base_cpu = torch.randn(base_shape)
        view_cpu = view_fn(base_cpu, n)
        view_tpu = view_fn(base_cpu.to(self.device), n)
        before = counter.frame_count
        out_tpu = fn_tpu(view_tpu)
        compilations.append(counter.frame_count - before)
        utils.assert_close(out_tpu.cpu(), view_cpu + 1.0)
    self.assertEqual(compilations, [1, 1, 0, 0])

  @parameterized.named_parameters(
      ("unaligned_2d", lambda buf, s: buf[4103 : 4103 + s * 64].view(s, 64)),
      (
          "unaligned_2d_t",
          lambda buf, s: buf[4103 : 4103 + s * 64].view(s, 64).t(),
      ),
  )
  def test_unaligned_flat_buffer_view_input_no_recompile(
      self,
      view_fn: Callable[[torch.Tensor, int], torch.Tensor],
  ):
    """Tests unaligned 1D buffer slices reshaped into compiled graph inputs."""
    flat_cpu = torch.arange(20000, dtype=torch.float32)
    flat_tpu = flat_cpu.to(self.device)
    torch._dynamo.reset()
    counter = dynamo_testing.CompileCounterWithBackend("tpu")
    fn_tpu = torch.compile(lambda w: w + 1.0, backend=counter, dynamic=None)
    compilations: list[int] = []
    with torch.no_grad():
      for s in (8, 12, 16, 20):
        w_cpu = view_fn(flat_cpu, s)
        w_tpu = view_fn(flat_tpu, s)
        before = counter.frame_count
        out_tpu = fn_tpu(w_tpu)
        compilations.append(counter.frame_count - before)
        utils.assert_close(out_tpu.cpu(), w_cpu + 1.0)
    self.assertEqual(compilations, [1, 1, 0, 0])

  def test_zero_dim_scalar_view_input_no_recompile(self):
    """Tests offset 0-d scalar tensor view input without recompilation."""
    torch._dynamo.reset()
    counter = dynamo_testing.CompileCounterWithBackend("tpu")
    fn_tpu = torch.compile(
        lambda x, scalar: x + scalar, backend=counter, dynamic=None
    )
    compilations: list[int] = []
    scalar_buf_cpu = torch.arange(20, dtype=torch.float32)
    scalar_buf_tpu = scalar_buf_cpu.to(self.device)
    scalar_cpu = scalar_buf_cpu[17]
    scalar_tpu = scalar_buf_tpu[17]
    with torch.no_grad():
      for seq_len in (10, 11, 15, 20):
        x_cpu = torch.arange(seq_len * 8, dtype=torch.float32).reshape(
            seq_len, 8
        )
        x_tpu = x_cpu.to(self.device)
        before = counter.frame_count
        out_tpu = fn_tpu(x_tpu, scalar_tpu)
        compilations.append(counter.frame_count - before)
        utils.assert_close(out_tpu.cpu(), x_cpu + scalar_cpu)
    self.assertEqual(compilations, [1, 1, 0, 0])

  @absltest.skip("TODO(b/582377587): Enable with strided dynamic view support.")
  def test_rope_cache_select_view_input_no_recompile(self):
    """Tests innermost stride != 1 RoPE select view input without recompile."""
    torch._dynamo.reset()
    counter = dynamo_testing.CompileCounterWithBackend("tpu")
    fn_tpu = torch.compile(lambda r: r + 1.0, backend=counter, dynamic=None)
    compilations: list[int] = []
    with torch.no_grad():
      for seq_len in (10, 11, 15, 20):
        rope_cpu = torch.arange(seq_len * 32 * 2, dtype=torch.float32).reshape(
            seq_len, 32, 2
        )
        rope_tpu = rope_cpu.to(self.device)
        view_cpu = rope_cpu[..., 1]
        view_tpu = rope_tpu[..., 1]
        before = counter.frame_count
        out_tpu = fn_tpu(view_tpu)
        compilations.append(counter.frame_count - before)
        utils.assert_close(out_tpu.cpu(), view_cpu + 1.0)
    self.assertEqual(compilations, [1, 1, 0, 0])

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
    """Tests in-place mutation write-back on dynamic non-contiguous views."""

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

  @parameterized.named_parameters(
      # q, k, v = qkv.split(s, dim=1) passed together as 3 aliased views.
      (
          "qkv_split_aliased_inputs",
          lambda q, k, v: q + k * 2.0 + v * 3.0,
          (8, 12, 14, 16),
          _make_qkv_split_inputs,
      ),
      # Single split slice with symbolic storage_offset = s * D.
      (
          "single_split_slice",
          lambda k: k + 1.0,
          (8, 12, 16, 20),
          _make_single_k_split_input,
      ),
      # Sliding window suffix cache[:, -4:, :] with growing storage_offset and
      # dynamic batch (so Dynamo tracks storage_offset symbolically instead of
      # forcing DimDynamic.STATIC when all view dimensions are static).
      (
          "sliding_window_dynamic_batch",
          lambda w: w + 1.0,
          ((2, 18), (3, 22), (4, 26), (5, 30)),
          _make_sliding_window_input,
      ),
  )
  def test_dynamic_storage_offset_views_no_recompile(
      self,
      fn: Callable[..., torch.Tensor],
      step_args: Sequence[Any],
      make_inputs_fn: Callable[
          [Any, torch.device],
          tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]],
      ],
  ):
    """Tests dynamic storage_offset views across split and sliding windows."""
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
    self.assertEqual(compilations, [1, 1, 0, 0])

  def test_static_view_varying_storage_offset_recompiles(self):
    """Tests static-shape sliding window recompiles on varying offset."""
    # When every dim of the view is static (2, 4, 8), Dynamo forces a static
    # storage_offset; _guard_input_storage_offsets must recompile rather than
    # silently reading the stale trace-time offset.
    torch._dynamo.reset()
    static_counter = dynamo_testing.CompileCounterWithBackend("tpu")
    fn_static_win = torch.compile(
        lambda w: w + 1.0, backend=static_counter, dynamic=None
    )
    with torch.no_grad():
      for s in (18, 22, 26):
        cache_cpu = torch.arange(2 * s * 8, dtype=torch.float32).reshape(
            2, s, 8
        )
        win_cpu = cache_cpu[:, -4:, :]
        win_tpu = cache_cpu.to(self.device)[:, -4:, :]
        utils.assert_close(fn_static_win(win_tpu).cpu(), win_cpu + 1.0)
    self.assertEqual(static_counter.frame_count, 3)

  @parameterized.named_parameters(
      (
          "col_select_2d",
          lambda s: (4, s),
          lambda b, j: b[:, j],
          ((8, 2), (11, 2), (16, 2), (21, 2)),
      ),
      (
          "col_select_3d_transposed",
          lambda s: (2, 4, s),
          lambda b, j: b[:, :, j].transpose(0, 1),
          ((8, 1), (11, 1), (16, 1), (21, 1)),
      ),
      (
          "col_select_2d_dynamic_index",
          lambda k, s: (k, s),
          lambda b, j: b[:, j],
          ((4, 8, 1), (5, 11, 3), (6, 16, 5), (7, 21, 7)),
      ),
  )
  def test_dynamic_column_select_view_input_no_recompile(
      self,
      shape_fn: Callable[..., tuple[int, ...]],
      view_fn: Callable[[torch.Tensor, int], torch.Tensor],
      step_args: Sequence[tuple[int, ...]],
  ):
    """Tests M[:, j] dynamic-stride view inputs compile once for dynamic s."""
    torch._dynamo.reset()
    counter = dynamo_testing.CompileCounterWithBackend("tpu")
    fn_tpu = torch.compile(lambda v: v + 1.0, backend=counter, dynamic=None)
    compilations: list[int] = []
    with torch.no_grad():
      for *shape_args, j in step_args:
        shape = shape_fn(*shape_args)
        base_cpu = torch.arange(
            torch.Size(shape).numel(), dtype=torch.float32
        ).reshape(shape)
        view_cpu = view_fn(base_cpu, j)
        view_tpu = view_fn(base_cpu.to(self.device), j)
        before = counter.frame_count
        out_tpu = fn_tpu(view_tpu)
        compilations.append(counter.frame_count - before)
        utils.assert_close(out_tpu.cpu(), view_cpu + 1.0)
    self.assertEqual(compilations, [1, 1, 0, 0])

  def test_saved_sliced_activation_backward_matches_eager(self):
    """Tests backward saved TPU slice activations match eager values."""
    torch._dynamo.reset()

    def fn(inp: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
      sliced = inp[3:]
      return (sliced @ weight).sum()

    counter = dynamo_testing.CompileCounterWithBackend("tpu")
    fn_tpu = torch.compile(fn, backend=counter, dynamic=None)
    weight_cpu = (
        torch.arange(12, dtype=torch.float32)
        .reshape(4, 3)
        .mul(0.25)
        .requires_grad_(True)
    )
    weight_tpu = weight_cpu.detach().to(self.device).requires_grad_(True)

    for seq_len in (5, 7, 10):
      inp_base = (
          torch.arange(seq_len * 4, dtype=torch.float32)
          .reshape(seq_len, 4)
          .mul(0.1)
      )
      inp_cpu = inp_base.clone().requires_grad_(True)
      inp_eager = inp_base.to(self.device).detach().requires_grad_(True)
      weight_eager = weight_cpu.detach().to(self.device).requires_grad_(True)
      inp_tpu = inp_base.to(self.device).detach().requires_grad_(True)
      torch._dynamo.mark_dynamic(inp_tpu, 0, min=5, max=16)

      weight_cpu.grad = None
      weight_tpu.grad = None
      out_cpu = fn(inp_cpu, weight_cpu)
      out_cpu.backward()
      out_eager = fn(inp_eager, weight_eager)
      out_eager.backward()
      out_tpu = fn_tpu(inp_tpu, weight_tpu)
      out_tpu.backward()

      utils.assert_close(out_tpu.cpu(), out_eager.cpu())
      utils.assert_close(weight_tpu.grad.cpu(), weight_eager.grad.cpu())
      utils.assert_close(inp_tpu.grad.cpu(), inp_eager.grad.cpu())
      utils.assert_close(out_tpu.cpu(), out_cpu, rtol=1e-2, atol=1e-2)
      utils.assert_close(
          weight_tpu.grad.cpu(), weight_cpu.grad, rtol=1e-2, atol=1e-2
      )
      utils.assert_close(inp_tpu.grad.cpu(), inp_cpu.grad, rtol=1e-2, atol=1e-2)
    self.assertEqual(counter.frame_count, 1)

  def test_saved_broadcast_dynamic_activation_backward_matches_eager(self):
    """Tests backward with a saved/returned broadcast dynamic view."""
    torch._dynamo.reset()

    def fn(inp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
      expanded = inp.unsqueeze(1).expand(inp.shape[0], 4, inp.shape[1])
      return (torch.sin(expanded) * expanded).sum(), expanded

    counter = dynamo_testing.CompileCounterWithBackend("tpu")
    fn_tpu = torch.compile(fn, backend=counter, dynamic=None)

    for seq_len in (5, 7, 10):
      inp_base = (
          torch.arange(seq_len * 3, dtype=torch.float32)
          .reshape(seq_len, 3)
          .mul(0.1)
      )
      inp_cpu = inp_base.clone().requires_grad_(True)
      inp_eager = inp_base.to(self.device).detach().requires_grad_(True)
      inp_tpu = inp_base.to(self.device).detach().requires_grad_(True)
      torch._dynamo.mark_dynamic(inp_tpu, 0, min=4, max=16)

      out_cpu, exp_cpu = fn(inp_cpu)
      out_cpu.backward()
      out_eager, exp_eager = fn(inp_eager)
      out_eager.backward()
      out_tpu, exp_tpu = fn_tpu(inp_tpu)
      out_tpu.backward()

      utils.assert_close(out_tpu.cpu(), out_eager.cpu())
      utils.assert_close(exp_tpu.cpu(), exp_eager.cpu())
      utils.assert_close(inp_tpu.grad.cpu(), inp_eager.grad.cpu())
      utils.assert_close(out_tpu.cpu(), out_cpu, rtol=1e-2, atol=1e-2)
      utils.assert_close(exp_tpu.cpu(), exp_cpu, rtol=1e-2, atol=1e-2)
      utils.assert_close(inp_tpu.grad.cpu(), inp_cpu.grad, rtol=1e-2, atol=1e-2)
    self.assertEqual(counter.frame_count, 1)

  @parameterized.named_parameters(
      (
          "row_major_slice",
          (2, 4),
          lambda sliced, weight: (sliced * weight + torch.sin(weight)).sum(),
      ),
      (
          "transposed_matmul_slice",
          (4, 3),
          lambda sliced, weight: torch.sin(sliced @ weight).sum(),
      ),
  )
  def test_saved_static_dynamic_offset_slice_backward_matches_eager(
      self,
      weight_shape: tuple[int, int],
      loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
  ):
    """Tests backward saving a static-shaped dynamic-offset TPU slice."""
    torch._dynamo.reset()

    def fn(inp: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
      act = torch.relu(inp)
      sliced = act[-2:]
      return loss_fn(sliced, weight)

    counter = dynamo_testing.CompileCounterWithBackend("tpu")
    fn_tpu = torch.compile(fn, backend=counter, dynamic=None)
    weight_cpu = (
        torch.arange(weight_shape[0] * weight_shape[1], dtype=torch.float32)
        .reshape(weight_shape)
        .mul(0.25)
        .requires_grad_(True)
    )
    weight_tpu = weight_cpu.detach().to(self.device).requires_grad_(True)

    for seq_len in (6, 8, 10):
      inp_base = (
          torch.arange(seq_len * 4, dtype=torch.float32)
          .reshape(seq_len, 4)
          .sub(seq_len * 2)
          .mul(0.1)
      )
      inp_cpu = inp_base.clone()
      inp_eager = inp_base.to(self.device)
      weight_eager = weight_cpu.detach().to(self.device).requires_grad_(True)
      inp_tpu = inp_base.to(self.device)
      torch._dynamo.mark_dynamic(inp_tpu, 0, min=4, max=16)

      weight_cpu.grad = None
      weight_tpu.grad = None
      out_cpu = fn(inp_cpu, weight_cpu)
      out_cpu.backward()
      out_eager = fn(inp_eager, weight_eager)
      out_eager.backward()
      out_tpu = fn_tpu(inp_tpu, weight_tpu)
      out_tpu.backward()

      utils.assert_close(out_tpu.cpu(), out_eager.cpu())
      utils.assert_close(weight_tpu.grad.cpu(), weight_eager.grad.cpu())
      utils.assert_close(out_tpu.cpu(), out_cpu, rtol=1e-2, atol=1e-2)
      utils.assert_close(
          weight_tpu.grad.cpu(), weight_cpu.grad, rtol=1e-2, atol=1e-2
      )
    self.assertEqual(counter.frame_count, 1)


def _storage_numel(tensor: torch.Tensor) -> int:
  return tensor.untyped_storage().nbytes() // tensor.element_size()


if __name__ == "__main__":
  absltest.main()
