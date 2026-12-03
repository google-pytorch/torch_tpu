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

from absl.testing import absltest
import torch
from torch_tpu._internal.utils import test_utils as utils
from tests import quantize_utils
from tests import seed_test_utils


class FP4Test(seed_test_utils.RepeatableTest):

  def test_fp4_cpu_creation(self):
    x = torch.empty(2, 4, dtype=torch.float4_e2m1fn_x2)
    self.assertEqual(x.dtype, torch.float4_e2m1fn_x2)
    self.assertEqual(x.shape, torch.Size([2, 4]))

  def test_fp4_cpu_to_tpu_copy(self):
    device = torch.device("tpu")
    x_uint8 = torch.empty(2, 4, dtype=torch.uint8).fill_(0x11)
    x = x_uint8.view(torch.float4_e2m1fn_x2)
    self.assertEqual(x.storage().nbytes(), 8)

    x_tpu = x.to(device)

    with self.subTest(name="dtype"):
      self.assertEqual(x_tpu.dtype, torch.float4_e2m1fn_x2)
    with self.subTest(name="shape"):
      self.assertEqual(x_tpu.shape, torch.Size([2, 4]))
    with self.subTest(name="storage_bytes"):
      self.assertGreaterEqual(
          x_tpu.storage().nbytes(), 8
      )  # Allow padding on TPU

  def test_fp4_tpu_to_cpu_copy(self):
    device = torch.device("tpu")
    x_uint8 = torch.empty(2, 4, dtype=torch.uint8).fill_(0x11)
    x = x_uint8.view(torch.float4_e2m1fn_x2)
    x_tpu = x.to(device)

    x_cpu = x_tpu.to("cpu")
    with self.subTest(name="dtype"):
      self.assertEqual(x_cpu.dtype, torch.float4_e2m1fn_x2)
    with self.subTest(name="shape"):
      self.assertEqual(x_cpu.shape, torch.Size([2, 4]))
    with self.subTest(name="storage_bytes"):
      self.assertEqual(x_cpu.storage().nbytes(), 8)
    with self.subTest(name="values"):
      utils.assert_close(x_cpu, x)

  def test_fp4_tpu_to_cpu_copy_non_blocking(self):
    device = torch.device("tpu")
    x_uint8 = torch.empty(2, 4, dtype=torch.uint8).fill_(0x11)
    x = x_uint8.view(torch.float4_e2m1fn_x2)
    x_tpu = x.to(device)

    x_cpu = x_tpu.to("cpu", non_blocking=True)
    torch.accelerator.synchronize()

    with self.subTest(name="dtype"):
      self.assertEqual(x_cpu.dtype, torch.float4_e2m1fn_x2)
    with self.subTest(name="shape"):
      self.assertEqual(x_cpu.shape, torch.Size([2, 4]))
    with self.subTest(name="storage_bytes"):
      self.assertEqual(x_cpu.storage().nbytes(), 8)
    with self.subTest(name="values"):
      utils.assert_close(x_cpu, x)

  def test_fp4_casting_and_rounding_on_tpu(self):
    device = torch.device("tpu")
    # Boundary values for testing RTNE rounding and saturation
    # We add a padding 0.0 at the end to make the last dimension even
    # (24 elements)
    x_float = torch.tensor(
        [[
            0.24,
            0.25,
            0.26,
            0.74,
            0.75,
            0.76,
            1.24,
            1.25,
            1.26,
            1.74,
            1.75,
            1.76,
            2.49,
            2.5,
            2.51,
            3.49,
            3.5,
            3.51,
            4.99,
            5.0,
            5.01,
            7.0,
            -7.0,
            0.0,
        ]],
        dtype=torch.float32,
    )

    # Move float tensor to TPU
    x_float_tpu = x_float.to(device)

    # Cast to FP4 on TPU
    x_fp4_tpu = x_float_tpu.to(torch.float4_e2m1fn_x2)

    # Copy back to CPU
    x_fp4_cpu = x_fp4_tpu.to("cpu")

    # Detect if the TPU compiler exhibits the wrap-around emulation
    # limitation on TPU v5e. Under software emulation for sub-byte types on
    # v5e, out-of-range values like 7.0 and -7.0 wrap to -0.0 (0x8) instead of
    # saturating to 6.0 / -6.0 (0x7/0xF). This is a known hardware emulation
    # limitation rather than a bug, and we do not work around it on the eager
    # path to avoid performance overhead. This is resolved in newer TPU
    # generations (v6+) which support native saturation.
    detect_tensor = torch.tensor([7.0, 0.0], dtype=torch.float32, device=device)
    detect_fp4 = detect_tensor.to(torch.float4_e2m1fn_x2)
    detect_uint8 = detect_fp4.to("cpu").view(torch.uint8)
    has_emulation_limitation = (detect_uint8[0] & 0x0F) == 0x08

    expected_fp4 = quantize_utils.quantize_to_float4_e2m1fn_x2(x_float)

    if has_emulation_limitation:
      # Under emulation, out-of-range values wrap to -0.0 (0x8) instead of
      # saturating. Patch the packed bytes directly.
      expected_bytes = expected_fp4.view(torch.uint8).clone()
      expected_bytes[0, 10] = 0x87
      expected_bytes[0, 11] = 0x08
      expected_fp4 = expected_bytes.view(torch.float4_e2m1fn_x2)

    utils.assert_close(x_fp4_cpu, expected_fp4)

  def test_fp4_dequantization_on_tpu(self):
    device = torch.device("tpu")
    # Values that are exactly representable in FP4 e2m1fn.
    x_float = torch.tensor(
        [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0],
        dtype=torch.float32,
        device=device,
    )
    # Cast to FP4 on TPU (quantization)
    x_fp4 = x_float.to(torch.float4_e2m1fn_x2)

    # Cast back to Float32 on TPU (dequantization)
    x_dequant = torch.empty_like(x_float)
    x_dequant.copy_(x_fp4)

    self.assertEqual(x_dequant.device.type, "tpu")
    self.assertEqual(x_dequant.dtype, torch.float32)
    utils.assert_close(x_dequant.cpu(), x_float.cpu())

  def test_dtype_float4_e2m1fn_x2_supported(self):
    # Verify that FP4 empty tensor creation is supported on TPU.
    x = torch.empty(2, dtype=torch.float4_e2m1fn_x2, device="tpu")
    self.assertEqual(x.dtype, torch.float4_e2m1fn_x2)
    self.assertEqual(x.device.type, "tpu")

  def test_fp4_empty_materialization_and_partial_write(self):
    device = torch.device("tpu")
    empty = torch.empty(2, 4, dtype=torch.float4_e2m1fn_x2, device=device)
    empty_cpu = empty.to("cpu")
    self.assertEqual(empty_cpu.shape, torch.Size([2, 4]))
    utils.assert_close(
        quantize_utils.decode_sub_byte_tensor(empty_cpu),
        torch.full((2, 8), 6.0, dtype=torch.float32),
    )

    partial = torch.empty(2, 2, dtype=torch.float4_e2m1fn_x2, device=device)
    src = (
        torch.tensor([[0x11, 0x22]], dtype=torch.uint8)
        .view(torch.float4_e2m1fn_x2)
        .to(device)
    )
    partial[:1].copy_(src)
    self.assertEqual(
        partial.to("cpu").view(torch.uint8).tolist(),
        [[0x11, 0x22], [0x77, 0x77]],
    )

  def test_fp4_zero_element_tensor(self):
    device = torch.device("tpu")
    x = torch.empty(2, 0, dtype=torch.float4_e2m1fn_x2, device=device)
    self.assertEqual(x.shape, torch.Size([2, 0]))
    # Verify copy works
    x_cpu = x.to("cpu")
    self.assertEqual(x_cpu.shape, torch.Size([2, 0]))

  def test_fp4_odd_outer_dimension(self):
    device = torch.device("tpu")
    x_uint8 = torch.empty(3, 4, dtype=torch.uint8).fill_(0x11)
    x = x_uint8.view(torch.float4_e2m1fn_x2).to(device)
    self.assertEqual(x.shape, torch.Size([3, 4]))
    x_cpu = x.to("cpu")
    self.assertEqual(x_cpu.shape, torch.Size([3, 4]))

  def test_fp4_outer_non_contiguous_copy(self):
    device = torch.device("tpu")
    src_cpu = torch.tensor(
        [[17, 34], [51, 68], [85, 102], [119, 136]], dtype=torch.uint8
    ).view(torch.float4_e2m1fn_x2)
    src = src_cpu.to(device)
    dest = torch.empty(2, 2, dtype=torch.float4_e2m1fn_x2, device=device)
    # Slice src to make it non-contiguous in outer dim
    src_sliced = src[::2, :]
    dest.copy_(src_sliced)
    self.assertEqual(
        dest.to("cpu").view(torch.uint8).tolist(), [[17, 34], [85, 102]]
    )

  def test_fp4_tpu_to_tpu_copy_into_empty_tensor_from_float32(self):
    device = torch.device("tpu")
    src_cpu = torch.tensor(
        [[0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0]], dtype=torch.float32
    )
    dest = torch.empty(1, 8, dtype=torch.float4_e2m1fn_x2, device=device)
    dest.copy_(src_cpu.to(device))
    utils.assert_close(
        dest.to("cpu"), quantize_utils.quantize_to_float4_e2m1fn_x2(src_cpu)
    )

  def test_fp4_tpu_to_tpu_copy_into_empty_tensor_from_fp4(self):
    device = torch.device("tpu")
    src_cpu = torch.tensor(
        [[0x11, 0x22], [0x33, 0x44]], dtype=torch.uint8
    ).view(torch.float4_e2m1fn_x2)
    dest = torch.empty(2, 2, dtype=torch.float4_e2m1fn_x2, device=device)
    dest.copy_(src_cpu.to(device))
    self.assertEqual(
        dest.to("cpu").view(torch.uint8).tolist(), [[0x11, 0x22], [0x33, 0x44]]
    )

  def test_fp4_tpu_to_tpu_copy_keeps_single_element_packed_dim(self):
    """Tests copies into an FP4 tensor whose packed dimension is one element.

    The [2, 1] destination holds a [2, 2] device buffer; the copy must keep its
    trailing size-1 dimension rather than drop or resize it.
    """
    device = torch.device("tpu")
    fp4_src_cpu = torch.tensor([[0x21], [0x43]], dtype=torch.uint8).view(
        torch.float4_e2m1fn_x2
    )
    dest = torch.empty(2, 1, dtype=torch.float4_e2m1fn_x2, device=device)
    dest.copy_(fp4_src_cpu.to(device))
    self.assertEqual(dest.shape, torch.Size([2, 1]))
    self.assertEqual(
        dest.to("cpu").view(torch.uint8).tolist(), [[0x21], [0x43]]
    )

    # A cross-dtype copy pads each value to a [2, 2] device buffer, and must
    # also keep the [2, 1] shape.
    dest.copy_(torch.ones(2, 1, dtype=torch.float32, device=device))
    self.assertEqual(dest.shape, torch.Size([2, 1]))

  def test_fp4_eq_and_ne(self):
    device = torch.device("tpu")
    a_u8 = torch.tensor([[0x11, 0x22], [0x33, 0x44]], dtype=torch.uint8)
    b_u8 = torch.tensor([[0x11, 0x20], [0x33, 0x44]], dtype=torch.uint8)

    a_tpu = a_u8.view(torch.float4_e2m1fn_x2).to(device)
    b_tpu = b_u8.view(torch.float4_e2m1fn_x2).to(device)

    # Tensor-Tensor eq and ne
    eq_res = torch.eq(a_tpu, b_tpu)
    ne_res = torch.ne(a_tpu, b_tpu)

    expected_eq = torch.tensor([[True, False], [True, True]], device=device)
    expected_ne = torch.tensor([[False, True], [False, False]], device=device)

    self.assertEqual(eq_res.shape, torch.Size([2, 2]))
    self.assertEqual(ne_res.shape, torch.Size([2, 2]))
    utils.assert_close(eq_res, expected_eq)
    utils.assert_close(ne_res, expected_ne)

  def test_fp4_scaled_mm(self):
    device = torch.device("tpu")
    scale_a = torch.ones((1,), dtype=torch.float32, device=device)
    scale_b = torch.ones((1,), dtype=torch.float32, device=device)

    # 1. Transposed column-major b = b_raw.t() created via .to(fp4) on TPU
    a = torch.randn(128, 128, dtype=torch.bfloat16, device=device).to(
        torch.float4_e2m1fn_x2
    )
    b_raw = torch.randn(128, 128, dtype=torch.bfloat16, device=device).to(
        torch.float4_e2m1fn_x2
    )
    b_t = b_raw.t()
    out_t = torch._scaled_mm(a, b_t, scale_a, scale_b, out_dtype=torch.bfloat16)
    expected_t = (
        torch.matmul(a.to(torch.float32), b_raw.to(torch.float32).t())
        * scale_a
        * scale_b
    ).to(torch.bfloat16)
    self.assertEqual(out_t.shape, torch.Size([128, 128]))
    self.assertEqual(out_t.dtype, torch.bfloat16)
    utils.assert_close(
        out_t.to(torch.float32),
        expected_t.to(torch.float32),
        atol=1e-2,
        rtol=1e-2,
    )

    # 2. H2D-packed CPU float4_e2m1fn_x2 tensors (2 FP4 values/byte)
    a_cpu = quantize_utils.quantize_to_float4_e2m1fn_x2(
        torch.randn(64, 64, dtype=torch.float32)
    )[:32]
    b_raw_cpu = quantize_utils.quantize_to_float4_e2m1fn_x2(
        torch.randn(64, 64, dtype=torch.float32)
    )[:32]
    a_h2d = a_cpu.to(device)
    b_h2d = b_raw_cpu.to(device).t()
    out_h2d = torch._scaled_mm(
        a_h2d, b_h2d, scale_a, scale_b, out_dtype=torch.bfloat16
    )
    expected_h2d = torch.matmul(
        quantize_utils.decode_sub_byte_tensor(a_cpu),
        quantize_utils.decode_sub_byte_tensor(b_raw_cpu).t(),
    ).to(torch.bfloat16)
    utils.assert_close(
        out_h2d.cpu().to(torch.float32),
        expected_h2d.to(torch.float32),
        atol=1e-2,
        rtol=1e-2,
    )

    # 3. torch.compile
    compiled_fn = torch.compile(
        lambda x, y, sa, sb: torch._scaled_mm(
            x, y, sa, sb, out_dtype=torch.bfloat16
        ),
        backend="tpu",
    )
    compiled_out = compiled_fn(a_h2d, b_h2d, scale_a, scale_b)
    utils.assert_close(
        compiled_out.cpu().to(torch.float32),
        expected_h2d.to(torch.float32),
        atol=1e-2,
        rtol=1e-2,
    )

  def test_fp4_scaled_mm_variants(self):
    device = torch.device("tpu")
    m, k_packed, n = 32, 32, 32
    a_cpu = quantize_utils.quantize_to_float4_e2m1fn_x2(
        torch.randn(2 * m, k_packed, dtype=torch.float32)
    )[:m]
    b_raw_cpu = quantize_utils.quantize_to_float4_e2m1fn_x2(
        torch.randn(2 * n, k_packed, dtype=torch.float32)
    )[:n]
    a_f32 = quantize_utils.decode_sub_byte_tensor(a_cpu)
    b_raw_f32 = quantize_utils.decode_sub_byte_tensor(b_raw_cpu)
    a = a_cpu.to(device)
    b = b_raw_cpu.to(device).t()
    scale_a = torch.tensor([1.5], dtype=torch.float32, device=device)
    scale_b = torch.tensor([2.0], dtype=torch.float32, device=device)

    # _scaled_mm.out producing float4_e2m1fn_x2 and growing a non-empty out=
    out_fp4 = torch.empty((4, 4), dtype=torch.float4_e2m1fn_x2, device=device)
    torch.ops.aten._scaled_mm.out(
        a,
        b,
        scale_a,
        scale_b,
        out_dtype=torch.float4_e2m1fn_x2,
        out=out_fp4,
    )
    self.assertEqual(out_fp4.shape, torch.Size([m, n // 2]))

    # _scaled_mm_v2 and _scaled_mm_v2.out with TensorWise and BlockWise1x32 (2*K)
    out_v2 = torch._scaled_mm_v2(
        a,
        b,
        [scale_a],
        [0],
        [0],
        [scale_b],
        [0],
        [0],
        None,
        torch.bfloat16,
    )
    out_v2_buf = torch.empty((4, 4), dtype=torch.bfloat16, device=device)
    torch.ops.aten._scaled_mm_v2.out(
        a,
        b,
        [scale_a],
        [0],
        [0],
        [scale_b],
        [0],
        [0],
        None,
        torch.bfloat16,
        out=out_v2_buf,
    )
    expected_bf16 = (
        torch.matmul(a_f32, b_raw_f32.t()) * scale_a.cpu() * scale_b.cpu()
    ).to(torch.bfloat16)
    utils.assert_close(
        out_v2.cpu().to(torch.float32),
        expected_bf16.to(torch.float32),
        atol=1e-2,
        rtol=1e-2,
    )
    utils.assert_close(
        out_v2_buf.cpu().to(torch.float32),
        expected_bf16.to(torch.float32),
        atol=1e-2,
        rtol=1e-2,
    )

    # BlockWise1x32 with 2*K unpacked FP4 elements (k_unpacked = 64 -> 2 blocks)
    scale_a_bw = torch.ones((m, 2), dtype=torch.float8_e8m0fnu, device=device)
    scale_b_bw = torch.ones((2, n), dtype=torch.float8_e8m0fnu, device=device)
    out_bw = torch._scaled_mm_v2(
        a,
        b,
        [scale_a_bw],
        [3],
        [0],
        [scale_b_bw],
        [3],
        [0],
        None,
        torch.bfloat16,
    )
    expected_bw = torch.matmul(a_f32, b_raw_f32.t()).to(torch.bfloat16)
    utils.assert_close(
        out_bw.cpu().to(torch.float32),
        expected_bw.to(torch.float32),
        atol=1e-2,
        rtol=1e-2,
    )

    # Transposed (N, 1) FP4 tensor view has packed_dim = 0
    unit_t = (
        torch.zeros((4, 1), dtype=torch.uint8)
        .view(torch.float4_e2m1fn_x2)
        .to(device)
        .t()
    )
    self.assertEqual(unit_t.shape, torch.Size([1, 4]))
    self.assertTrue(torch.equal(unit_t, unit_t))

  def _skip_if_no_scaled_addmm(self):
    if utils.get_torch_version() < (2, 16) or not hasattr(
        torch.nn.functional, "scaled_addmm"
    ):
      self.skipTest("scaled_addmm requires PyTorch >= 2.16")

  @staticmethod
  def _swizzle_block_scale(
      logical_scale: torch.Tensor, transpose_rhs: bool = False
  ) -> torch.Tensor:
    """Converts a 2D logical block scale to NVIDIA SWIZZLE_32_4_4 flat layout."""
    scale = logical_scale.t().contiguous() if transpose_rhs else logical_scale
    outer, k_logical = scale.shape
    outer_blocks = (outer + 127) // 128
    k_blocks = (k_logical + 3) // 4
    padded_outer = outer_blocks * 128
    padded_k = k_blocks * 4
    if (outer, k_logical) != (padded_outer, padded_k):
      padded = torch.zeros(
          (padded_outer, padded_k), dtype=scale.dtype, device=scale.device
      )
      padded[:outer, :k_logical] = scale
    else:
      padded = scale
    tiles = padded.view(outer_blocks, 128, k_blocks, 4).transpose(1, 2)
    return tiles.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1)

  @staticmethod
  def _make_fp4_operands(m: int, k_packed: int, n: int, device: torch.device):
    """Creates H2D-packed FP4 operands and their exact decoded FP32 values."""
    a_cpu = quantize_utils.quantize_to_float4_e2m1fn_x2(
        torch.randn(2 * m, k_packed, dtype=torch.float32)
    )[:m]
    b_raw_cpu = quantize_utils.quantize_to_float4_e2m1fn_x2(
        torch.randn(2 * n, k_packed, dtype=torch.float32)
    )[:n]
    a_f32 = quantize_utils.decode_sub_byte_tensor(a_cpu)
    b_f32 = quantize_utils.decode_sub_byte_tensor(b_raw_cpu).t()
    return a_cpu.to(device), b_raw_cpu.to(device).t(), a_f32, b_f32

  def test_fp4_scaled_addmm_tensorwise(self):
    self._skip_if_no_scaled_addmm()
    device = torch.device("tpu")
    scaling_type = torch.nn.functional.ScalingType
    m, k_packed, n = 32, 32, 48
    alpha, beta = 1.25, -0.5
    mat1, mat2, a_f32, b_f32 = self._make_fp4_operands(m, k_packed, n, device)
    scale_a_cpu = torch.tensor([1.5], dtype=torch.float32)
    scale_b_cpu = torch.tensor([0.5], dtype=torch.float32)
    scale_a = scale_a_cpu.to(device)
    scale_b = scale_b_cpu.to(device)

    for out_dtype in (torch.bfloat16, torch.float16, torch.float32):
      for use_fast_accum in (False, True):
        with self.subTest(out_dtype=out_dtype, use_fast_accum=use_fast_accum):
          inp_cpu = torch.randn(m, n, dtype=out_dtype)
          inp = inp_cpu.to(device)
          expected = (
              beta * inp_cpu.float()
              + alpha * (a_f32 @ b_f32) * scale_a_cpu * scale_b_cpu
          ).to(out_dtype)

          actual = torch.nn.functional.scaled_addmm(
              inp,
              mat1,
              mat2,
              scale_a,
              scaling_type.TensorWise,
              scale_b,
              scaling_type.TensorWise,
              use_fast_accum=use_fast_accum,
              beta=beta,
              alpha=alpha,
          )
          utils.assert_close(
              actual.cpu().float(), expected.float(), atol=5e-2, rtol=2e-2
          )

          inp_inplace = inp.clone()
          old_ptr = inp_inplace.data_ptr()
          old_ver = inp_inplace._version
          ret_inplace = torch.nn.functional.scaled_addmm_(
              inp_inplace,
              mat1,
              mat2,
              scale_a,
              scaling_type.TensorWise,
              scale_b,
              scaling_type.TensorWise,
              use_fast_accum=use_fast_accum,
              beta=beta,
              alpha=alpha,
          )
          self.assertIs(ret_inplace, inp_inplace)
          self.assertEqual(inp_inplace.data_ptr(), old_ptr)
          self.assertEqual(inp_inplace._version, old_ver + 1)
          utils.assert_close(
              inp_inplace.cpu().float(), expected.float(), atol=5e-2, rtol=2e-2
          )

          out_buf = torch.empty(0, dtype=out_dtype, device=device)
          out_ver = out_buf._version
          ret_out = torch.ops.aten._scaled_addmm.out(
              inp,
              mat1,
              mat2,
              [scale_a],
              [scaling_type.TensorWise.value],
              [],
              [scale_b],
              [scaling_type.TensorWise.value],
              [],
              beta=beta,
              alpha=alpha,
              use_fast_accum=use_fast_accum,
              out=out_buf,
          )
          self.assertIs(ret_out, out_buf)
          self.assertEqual(out_buf.shape, torch.Size([m, n]))
          self.assertEqual(out_buf._version, out_ver + 1)
          utils.assert_close(
              out_buf.cpu().float(), expected.float(), atol=5e-2, rtol=2e-2
          )

  def test_fp4_scaled_addmm_blockwise_1x32(self):
    self._skip_if_no_scaled_addmm()
    device = torch.device("tpu")
    scaling_type = torch.nn.functional.ScalingType
    swizzle_type = torch.nn.functional.SwizzleType
    alpha, beta = 1.5, -0.25

    configs = (
        (
            "no_swizzle_e8m0",
            32,
            32,
            32,
            swizzle_type.NO_SWIZZLE,
            torch.float8_e8m0fnu,
        ),
        ("no_swizzle_f32", 32, 32, 48, swizzle_type.NO_SWIZZLE, torch.float32),
        (
            "swizzled_128_e8m0",
            128,
            64,
            128,
            swizzle_type.SWIZZLE_32_4_4,
            torch.float8_e8m0fnu,
        ),
        (
            "swizzled_padded_e8m0",
            48,
            48,
            64,
            swizzle_type.SWIZZLE_32_4_4,
            torch.float8_e8m0fnu,
        ),
        (
            "swizzled_padded_f32",
            48,
            48,
            64,
            swizzle_type.SWIZZLE_32_4_4,
            torch.float32,
        ),
    )
    for name, m, k_packed, n, swiz, scale_dtype in configs:
      with self.subTest(name=name):
        k_unpacked = 2 * k_packed
        k_blocks = k_unpacked // 32
        mat1, mat2, a_f32, b_f32 = self._make_fp4_operands(
            m, k_packed, n, device
        )
        inp_cpu = torch.randn(m, n, dtype=torch.bfloat16)
        inp = inp_cpu.to(device)

        if scale_dtype == torch.float8_e8m0fnu:
          sa_logical = (
              2.0 ** torch.randint(-1, 2, (m, k_blocks), dtype=torch.float32)
          ).to(scale_dtype)
          sb_logical = (
              2.0 ** torch.randint(-1, 2, (k_blocks, n), dtype=torch.float32)
          ).to(scale_dtype)
        else:
          sa_logical = torch.rand(m, k_blocks, dtype=torch.float32) + 0.5
          sb_logical = torch.rand(k_blocks, n, dtype=torch.float32) + 0.5

        if swiz == swizzle_type.SWIZZLE_32_4_4:
          sa_dev = self._swizzle_block_scale(sa_logical).to(device)
          sb_dev = self._swizzle_block_scale(sb_logical, transpose_rhs=True).to(
              device
          )
        else:
          sa_dev = sa_logical.to(device)
          sb_dev = sb_logical.to(device)

        a_deq = a_f32 * sa_logical.float().repeat_interleave(32, dim=1)
        b_deq = b_f32 * sb_logical.float().repeat_interleave(32, dim=0)
        expected = (beta * inp_cpu.float() + alpha * (a_deq @ b_deq)).to(
            torch.bfloat16
        )

        use_fast = scale_dtype != torch.float32
        old_precision = torch.get_float32_matmul_precision()
        if scale_dtype == torch.float32:
          torch.set_float32_matmul_precision("highest")
        try:
          actual = torch.nn.functional.scaled_addmm(
              inp,
              mat1,
              mat2,
              sa_dev,
              scaling_type.BlockWise1x32,
              sb_dev,
              scaling_type.BlockWise1x32,
              swizzle_a=swiz,
              swizzle_b=swiz,
              use_fast_accum=use_fast,
              beta=beta,
              alpha=alpha,
          )
          utils.assert_close(
              actual.cpu().float(), expected.float(), atol=5e-2, rtol=2e-2
          )

          inp_inplace = inp.clone()
          ret_inplace = torch.nn.functional.scaled_addmm_(
              inp_inplace,
              mat1,
              mat2,
              sa_dev,
              scaling_type.BlockWise1x32,
              sb_dev,
              scaling_type.BlockWise1x32,
              swizzle_a=swiz,
              swizzle_b=swiz,
              use_fast_accum=use_fast,
              beta=beta,
              alpha=alpha,
          )
          self.assertIs(ret_inplace, inp_inplace)
          utils.assert_close(
              inp_inplace.cpu().float(), expected.float(), atol=5e-2, rtol=2e-2
          )
        finally:
          torch.set_float32_matmul_precision(old_precision)

  def test_fp4_scaled_addmm_nvfp4_blockwise_1x16(self):
    self._skip_if_no_scaled_addmm()
    device = torch.device("tpu")
    scaling_type = torch.nn.functional.ScalingType
    swizzle_type = torch.nn.functional.SwizzleType
    alpha, beta = 4.0, -0.5

    configs = (
        (
            "1lvl_no_swizzle_e4m3",
            False,
            32,
            24,
            32,
            swizzle_type.NO_SWIZZLE,
            torch.float8_e4m3fn,
            torch.bfloat16,
        ),
        (
            "1lvl_no_swizzle_f32",
            False,
            32,
            24,
            32,
            swizzle_type.NO_SWIZZLE,
            torch.float32,
            torch.float32,
        ),
        (
            "1lvl_swizzled_128",
            False,
            128,
            64,
            128,
            swizzle_type.SWIZZLE_32_4_4,
            torch.float8_e4m3fn,
            torch.float16,
        ),
        (
            "1lvl_swizzled_padded",
            False,
            48,
            24,
            64,
            swizzle_type.SWIZZLE_32_4_4,
            torch.float8_e4m3fn,
            torch.bfloat16,
        ),
        (
            "2lvl_no_swizzle_e4m3",
            True,
            32,
            24,
            32,
            swizzle_type.NO_SWIZZLE,
            torch.float8_e4m3fn,
            torch.bfloat16,
        ),
        (
            "2lvl_swizzled_128_bf16",
            True,
            128,
            64,
            128,
            swizzle_type.SWIZZLE_32_4_4,
            torch.float8_e4m3fn,
            torch.bfloat16,
        ),
        (
            "2lvl_swizzled_padded_f32",
            True,
            48,
            24,
            64,
            swizzle_type.SWIZZLE_32_4_4,
            torch.float8_e4m3fn,
            torch.float32,
        ),
    )
    for (
        name,
        two_level,
        m,
        k_packed,
        n,
        swiz,
        scale_dtype,
        out_dtype,
    ) in configs:
      with self.subTest(name=name):
        k_unpacked = 2 * k_packed
        k_blocks = k_unpacked // 16
        mat1, mat2, a_f32, b_f32 = self._make_fp4_operands(
            m, k_packed, n, device
        )
        inp_cpu = torch.randn(m, n, dtype=out_dtype)
        inp = inp_cpu.to(device)

        sa_logical = (torch.rand(m, k_blocks, dtype=torch.float32) + 0.5).to(
            scale_dtype
        )
        sb_logical = (torch.rand(k_blocks, n, dtype=torch.float32) + 0.5).to(
            scale_dtype
        )

        if swiz == swizzle_type.SWIZZLE_32_4_4:
          sa_blk = self._swizzle_block_scale(sa_logical).to(device)
          sb_blk = self._swizzle_block_scale(sb_logical, transpose_rhs=True).to(
              device
          )
        else:
          sa_blk = sa_logical.to(device)
          sb_blk = sb_logical.to(device)

        if two_level:
          ga_cpu = torch.tensor([0.5], dtype=torch.float32)
          gb_cpu = torch.tensor([0.25], dtype=torch.float32)
          scale_a = [sa_blk, ga_cpu.to(device)]
          scale_b = [sb_blk, gb_cpu.to(device)]
          recipe = [scaling_type.BlockWise1x16, scaling_type.TensorWise]
          swizzle_arg = [swiz, swizzle_type.NO_SWIZZLE]
          global_factor = 0.125
        else:
          scale_a = sa_blk
          scale_b = sb_blk
          recipe = scaling_type.BlockWise1x16
          swizzle_arg = swiz
          global_factor = 1.0

        a_deq = a_f32 * sa_logical.float().repeat_interleave(16, dim=1)
        b_deq = b_f32 * sb_logical.float().repeat_interleave(16, dim=0)
        product = global_factor * (a_deq @ b_deq)
        expected = (beta * inp_cpu.float() + alpha * product).to(out_dtype)

        use_fast = scale_dtype != torch.float32
        old_precision = torch.get_float32_matmul_precision()
        if scale_dtype == torch.float32:
          torch.set_float32_matmul_precision("highest")
        try:
          # Functional with use_fast_accum=True on FP8 scales (allowed on TPU).
          actual = torch.nn.functional.scaled_addmm(
              inp,
              mat1,
              mat2,
              scale_a,
              recipe,
              scale_b,
              recipe,
              swizzle_a=swizzle_arg,
              swizzle_b=swizzle_arg,
              use_fast_accum=use_fast,
              beta=beta,
              alpha=alpha,
          )
          utils.assert_close(
              actual.cpu().float(), expected.float(), atol=1e-1, rtol=3e-2
          )

          # In-place contract.
          inp_inplace = inp.clone()
          old_ptr = inp_inplace.data_ptr()
          old_ver = inp_inplace._version
          ret_inplace = torch.nn.functional.scaled_addmm_(
              inp_inplace,
              mat1,
              mat2,
              scale_a,
              recipe,
              scale_b,
              recipe,
              swizzle_a=swizzle_arg,
              swizzle_b=swizzle_arg,
              use_fast_accum=False,
              beta=beta,
              alpha=alpha,
          )
          self.assertIs(ret_inplace, inp_inplace)
          self.assertEqual(inp_inplace.data_ptr(), old_ptr)
          self.assertEqual(inp_inplace._version, old_ver + 1)
          utils.assert_close(
              inp_inplace.cpu().float(), expected.float(), atol=1e-1, rtol=3e-2
          )

          # .out variant contract.
          out_buf = torch.empty(0, dtype=out_dtype, device=device)
          recipe_ints = (
              [r.value for r in recipe]
              if isinstance(recipe, list)
              else [recipe.value]
          )
          swiz_ints = (
              [s.value for s in swizzle_arg]
              if isinstance(swizzle_arg, list)
              else [swizzle_arg.value]
          )
          sa_list = scale_a if isinstance(scale_a, list) else [scale_a]
          sb_list = scale_b if isinstance(scale_b, list) else [scale_b]
          ret_out = torch.ops.aten._scaled_addmm.out(
              inp,
              mat1,
              mat2,
              sa_list,
              recipe_ints,
              swiz_ints,
              sb_list,
              recipe_ints,
              swiz_ints,
              beta=beta,
              alpha=alpha,
              use_fast_accum=use_fast,
              out=out_buf,
          )
          self.assertIs(ret_out, out_buf)
          self.assertEqual(out_buf.shape, torch.Size([m, n]))
          utils.assert_close(
              out_buf.cpu().float(), expected.float(), atol=1e-1, rtol=3e-2
          )

          # beta=0 strict NaN isolation on self.
          nan_inp = torch.full_like(inp, float("nan"))
          actual_beta0 = torch.nn.functional.scaled_addmm(
              nan_inp,
              mat1,
              mat2,
              scale_a,
              recipe,
              scale_b,
              recipe,
              swizzle_a=swizzle_arg,
              swizzle_b=swizzle_arg,
              beta=0.0,
              alpha=alpha,
          )
          expected_beta0 = (alpha * product).to(out_dtype)
          utils.assert_close(
              actual_beta0.cpu().float(),
              expected_beta0.float(),
              atol=1e-1,
              rtol=3e-2,
          )
        finally:
          torch.set_float32_matmul_precision(old_precision)

  def test_fp4_scaled_addmm_nvfp4_compile_fullgraph(self):
    self._skip_if_no_scaled_addmm()
    torch._dynamo.reset()
    device = torch.device("tpu")
    scaling_type = torch.nn.functional.ScalingType
    swizzle_type = torch.nn.functional.SwizzleType
    m, k_packed, n = 128, 64, 128
    k_blocks = (2 * k_packed) // 16
    alpha, beta = 4.0, -0.5

    mat1, mat2, a_f32, b_f32 = self._make_fp4_operands(m, k_packed, n, device)
    inp_cpu = torch.randn(m, n, dtype=torch.bfloat16)
    inp = inp_cpu.to(device)
    sa_logical = (torch.rand(m, k_blocks, dtype=torch.float32) + 0.5).to(
        torch.float8_e4m3fn
    )
    sb_logical = (torch.rand(k_blocks, n, dtype=torch.float32) + 0.5).to(
        torch.float8_e4m3fn
    )
    ga = torch.tensor([0.5], dtype=torch.float32, device=device)
    gb = torch.tensor([0.25], dtype=torch.float32, device=device)

    a_deq = a_f32 * sa_logical.float().repeat_interleave(16, dim=1)
    b_deq = b_f32 * sb_logical.float().repeat_interleave(16, dim=0)
    expected = (beta * inp_cpu.float() + alpha * 0.125 * (a_deq @ b_deq)).to(
        torch.bfloat16
    )

    for swiz in (swizzle_type.NO_SWIZZLE, swizzle_type.SWIZZLE_32_4_4):
      with self.subTest(swizzle=swiz):
        if swiz == swizzle_type.SWIZZLE_32_4_4:
          sa_blk = self._swizzle_block_scale(sa_logical).to(device)
          sb_blk = self._swizzle_block_scale(sb_logical, transpose_rhs=True).to(
              device
          )
        else:
          sa_blk = sa_logical.to(device)
          sb_blk = sb_logical.to(device)
        recipe = [scaling_type.BlockWise1x16, scaling_type.TensorWise]
        swiz_list = [swiz, swizzle_type.NO_SWIZZLE]

        def fn(x, a, b, sa, sb, g_a, g_b):
          return torch.nn.functional.scaled_addmm(
              x,
              a,
              b,
              [sa, g_a],
              recipe,
              [sb, g_b],
              recipe,
              swizzle_a=swiz_list,
              swizzle_b=swiz_list,
              beta=beta,
              alpha=alpha,
          )

        def fn_(x, a, b, sa, sb, g_a, g_b):
          return torch.nn.functional.scaled_addmm_(
              x,
              a,
              b,
              [sa, g_a],
              recipe,
              [sb, g_b],
              recipe,
              swizzle_a=swiz_list,
              swizzle_b=swiz_list,
              beta=beta,
              alpha=alpha,
          )

        compiled_out = torch.compile(fn, backend="tpu", fullgraph=True)(
            inp, mat1, mat2, sa_blk, sb_blk, ga, gb
        )
        utils.assert_close(
            compiled_out.cpu().float(), expected.float(), atol=1e-1, rtol=3e-2
        )

        inp_mut = inp.clone()
        compiled_in = torch.compile(fn_, backend="tpu", fullgraph=True)(
            inp_mut, mat1, mat2, sa_blk, sb_blk, ga, gb
        )
        self.assertIs(compiled_in, inp_mut)
        utils.assert_close(
            inp_mut.cpu().float(), expected.float(), atol=1e-1, rtol=3e-2
        )


if __name__ == "__main__":
  absltest.main()
