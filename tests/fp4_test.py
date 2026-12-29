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
from absl.testing import parameterized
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

  def test_fp4_foreach_copy_into_tiled_views(self):
    # FP4 takes _foreach_copy_'s per-tensor path, which handles its packing,
    # even when the destinations tile a whole storage or a range of one.
    device = torch.device("tpu")
    src_bytes = torch.arange(1, 11, dtype=torch.uint8).reshape(5, 2)
    srcs = [
        b.view(torch.float4_e2m1fn_x2).to(device)
        for b in src_bytes.split([2, 3])
    ]
    full = torch.empty(5, 2, dtype=torch.float4_e2m1fn_x2, device=device)
    partial = torch.empty(7, 2, dtype=torch.float4_e2m1fn_x2, device=device)
    torch._foreach_copy_(list(full.split([2, 3])), srcs)
    torch._foreach_copy_(list(partial[1:6].split([2, 3])), srcs)
    self.assertEqual(full.cpu().view(torch.uint8).tolist(), src_bytes.tolist())
    self.assertEqual(
        partial[1:6].cpu().view(torch.uint8).tolist(), src_bytes.tolist()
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

  @utils.skip_if_torch_lt((2, 16), require_attr="nn.functional.scaled_addmm")
  def test_fp4_scaled_addmm_tensorwise(self):
    device = torch.device("tpu")
    scaling_type = torch.nn.functional.ScalingType
    m, k_packed, n = 32, 32, 48
    alpha, beta = 1.25, -0.5
    mat1, mat2, a_f32, b_f32 = self._make_fp4_operands(m, k_packed, n, device)
    scale_a_cpu = torch.tensor([1.5], dtype=torch.float32)
    scale_b_cpu = torch.tensor([0.5], dtype=torch.float32)
    scale_a, scale_b = scale_a_cpu.to(device), scale_b_cpu.to(device)

    for out_dtype, use_fast_accum in (
        (torch.bfloat16, False),
        (torch.float16, True),
        (torch.float32, False),
    ):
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
        if out_dtype == torch.bfloat16:
          inp_inplace = inp.clone()
          old_ptr, old_ver = inp_inplace.data_ptr(), inp_inplace._version
          ret = torch.nn.functional.scaled_addmm_(
              inp_inplace,
              mat1,
              mat2,
              scale_a,
              scaling_type.TensorWise,
              scale_b,
              scaling_type.TensorWise,
              beta=beta,
              alpha=alpha,
          )
          self.assertIs(ret, inp_inplace)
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
              out=out_buf,
          )
          self.assertIs(ret_out, out_buf)
          self.assertEqual(out_buf.shape, torch.Size([m, n]))
          self.assertEqual(out_buf._version, out_ver + 1)
          utils.assert_close(
              out_buf.cpu().float(), expected.float(), atol=5e-2, rtol=2e-2
          )

  @parameterized.named_parameters(
      (
          "mxfp4_no_swiz_e8m0",
          32,
          False,
          32,
          32,
          32,
          False,
          "float8_e8m0fnu",
          "bfloat16",
      ),
      (
          "mxfp4_swiz_pad_f32",
          32,
          False,
          48,
          48,
          64,
          True,
          "float32",
          "bfloat16",
      ),
      (
          "nvfp4_1lvl_no_swiz",
          16,
          False,
          32,
          24,
          32,
          False,
          "float8_e4m3fn",
          "bfloat16",
      ),
      (
          "nvfp4_2lvl_swiz_128",
          16,
          True,
          128,
          64,
          128,
          True,
          "float8_e4m3fn",
          "bfloat16",
      ),
      (
          "nvfp4_2lvl_swiz_pad_f32",
          16,
          True,
          48,
          24,
          64,
          True,
          "float8_e4m3fn",
          "float32",
      ),
  )
  @utils.skip_if_torch_lt((2, 16), require_attr="nn.functional.scaled_addmm")
  def test_fp4_scaled_addmm_blockwise(
      self,
      block_size: int,
      two_level: bool,
      m: int,
      k_packed: int,
      n: int,
      swizzled: bool,
      scale_dtype_name: str,
      out_dtype_name: str,
  ):
    device = torch.device("tpu")
    scaling_type = torch.nn.functional.ScalingType
    swizzle_type = torch.nn.functional.SwizzleType
    swiz = swizzle_type.SWIZZLE_32_4_4 if swizzled else swizzle_type.NO_SWIZZLE
    scale_dtype = getattr(torch, scale_dtype_name)
    out_dtype = getattr(torch, out_dtype_name)
    alpha, beta = (4.0, -0.5) if block_size == 16 else (1.5, -0.25)

    k_blocks = (2 * k_packed) // block_size
    mat1, mat2, a_f32, b_f32 = self._make_fp4_operands(m, k_packed, n, device)
    inp_cpu = torch.randn(m, n, dtype=out_dtype)
    inp = inp_cpu.to(device)
    if scale_dtype == torch.float8_e8m0fnu:
      sa_logical = (
          2.0 ** torch.randint(-1, 2, (m, k_blocks), dtype=torch.float32)
      ).to(scale_dtype)
      sb_logical = (
          2.0 ** torch.randint(-1, 2, (k_blocks, n), dtype=torch.float32)
      ).to(scale_dtype)
    else:
      sa_logical = (torch.rand(m, k_blocks, dtype=torch.float32) + 0.5).to(
          scale_dtype
      )
      sb_logical = (torch.rand(k_blocks, n, dtype=torch.float32) + 0.5).to(
          scale_dtype
      )

    sa_blk = (
        quantize_utils.swizzle_block_scale(sa_logical)
        if swizzled
        else sa_logical
    ).to(device)
    sb_blk = (
        quantize_utils.swizzle_block_scale(sb_logical, transpose_rhs=True)
        if swizzled
        else sb_logical
    ).to(device)
    base_recipe = (
        scaling_type.BlockWise1x32
        if block_size == 32
        else scaling_type.BlockWise1x16
    )
    if two_level:
      ga = torch.tensor([0.5], dtype=torch.float32, device=device)
      gb = torch.tensor([0.25], dtype=torch.float32, device=device)
      scale_a, scale_b = [sa_blk, ga], [sb_blk, gb]
      recipe = [base_recipe, scaling_type.TensorWise]
      swiz_arg = [swiz, swizzle_type.NO_SWIZZLE]
      global_factor = 0.125
    else:
      scale_a, scale_b, recipe, swiz_arg, global_factor = (
          sa_blk,
          sb_blk,
          base_recipe,
          swiz,
          1.0,
      )

    a_deq = a_f32 * sa_logical.float().repeat_interleave(block_size, dim=1)
    b_deq = b_f32 * sb_logical.float().repeat_interleave(block_size, dim=0)
    product = global_factor * (a_deq @ b_deq)
    expected = (beta * inp_cpu.float() + alpha * product).to(out_dtype)

    use_fast = scale_dtype != torch.float32
    old_precision = torch.get_float32_matmul_precision()
    if scale_dtype == torch.float32:
      torch.set_float32_matmul_precision("highest")
    try:
      actual = torch.nn.functional.scaled_addmm(
          inp,
          mat1,
          mat2,
          scale_a,
          recipe,
          scale_b,
          recipe,
          swizzle_a=swiz_arg,
          swizzle_b=swiz_arg,
          use_fast_accum=use_fast,
          beta=beta,
          alpha=alpha,
      )
      utils.assert_close(
          actual.cpu().float(), expected.float(), atol=1e-1, rtol=3e-2
      )

      inp_inplace = inp.clone()
      ret = torch.nn.functional.scaled_addmm_(
          inp_inplace,
          mat1,
          mat2,
          scale_a,
          recipe,
          scale_b,
          recipe,
          swizzle_a=swiz_arg,
          swizzle_b=swiz_arg,
          use_fast_accum=False,
          beta=beta,
          alpha=alpha,
      )
      self.assertIs(ret, inp_inplace)
      utils.assert_close(
          inp_inplace.cpu().float(), expected.float(), atol=1e-1, rtol=3e-2
      )

      if two_level and m == 128:
        out_buf = torch.empty(0, dtype=out_dtype, device=device)
        r_ints = [r.value for r in recipe]
        sw_ints = [s.value for s in swiz_arg]
        ret_out = torch.ops.aten._scaled_addmm.out(
            inp,
            mat1,
            mat2,
            scale_a,
            r_ints,
            sw_ints,
            scale_b,
            r_ints,
            sw_ints,
            beta=beta,
            alpha=alpha,
            use_fast_accum=use_fast,
            out=out_buf,
        )
        self.assertIs(ret_out, out_buf)
        utils.assert_close(
            out_buf.cpu().float(), expected.float(), atol=1e-1, rtol=3e-2
        )
        nan_out = torch.nn.functional.scaled_addmm(
            torch.full_like(inp, float("nan")),
            mat1,
            mat2,
            scale_a,
            recipe,
            scale_b,
            recipe,
            swizzle_a=swiz_arg,
            swizzle_b=swiz_arg,
            beta=0.0,
            alpha=alpha,
        )
        utils.assert_close(
            nan_out.cpu().float(),
            (alpha * product).to(out_dtype).float(),
            atol=1e-1,
            rtol=3e-2,
        )
    finally:
      torch.set_float32_matmul_precision(old_precision)

  @utils.skip_if_torch_lt((2, 16), require_attr="nn.functional.scaled_addmm")
  def test_fp4_scaled_addmm_nvfp4_compile_fullgraph(self):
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
    expected = (
        beta * inp_cpu.float()
        + alpha
        * 0.125
        * (
            (a_f32 * sa_logical.float().repeat_interleave(16, dim=1))
            @ (b_f32 * sb_logical.float().repeat_interleave(16, dim=0))
        )
    ).to(torch.bfloat16)

    recipe = [scaling_type.BlockWise1x16, scaling_type.TensorWise]
    for swiz in (swizzle_type.NO_SWIZZLE, swizzle_type.SWIZZLE_32_4_4):
      with self.subTest(swizzle=swiz):
        sa_blk = (
            quantize_utils.swizzle_block_scale(sa_logical)
            if swiz == swizzle_type.SWIZZLE_32_4_4
            else sa_logical
        ).to(device)
        sb_blk = (
            quantize_utils.swizzle_block_scale(sb_logical, transpose_rhs=True)
            if swiz == swizzle_type.SWIZZLE_32_4_4
            else sb_logical
        ).to(device)
        swiz_list = [swiz, swizzle_type.NO_SWIZZLE]
        for op, x_in in (
            (torch.nn.functional.scaled_addmm, inp),
            (torch.nn.functional.scaled_addmm_, inp.clone()),
        ):

          def fn(x, a, b, sa, sb, g_a, g_b, op=op, sw=swiz_list):
            return op(
                x,
                a,
                b,
                [sa, g_a],
                recipe,
                [sb, g_b],
                recipe,
                swizzle_a=sw,
                swizzle_b=sw,
                beta=beta,
                alpha=alpha,
            )

          actual = torch.compile(fn, backend="tpu", fullgraph=True)(
              x_in, mat1, mat2, sa_blk, sb_blk, ga, gb
          )
          if op is torch.nn.functional.scaled_addmm_:
            self.assertIs(actual, x_in)
          utils.assert_close(
              actual.cpu().float(), expected.float(), atol=1e-1, rtol=3e-2
          )

  def test_fp4_scaled_mm_v2_empty_shapes(self):
    device = torch.device("tpu")
    scale_a = [torch.ones(1, dtype=torch.float32, device=device)]
    scale_b = [torch.ones(1, dtype=torch.float32, device=device)]

    def _fp4_zeros(shape, transpose=False):
      t = torch.zeros(shape, dtype=torch.uint8, device=device).view(
          torch.float4_e2m1fn_x2
      )
      return t.t() if transpose else t

    cases = (
        (
            "k0_row_major_mat2",
            _fp4_zeros((16, 0)),
            _fp4_zeros((0, 16)),
            (16, 16),
        ),
        (
            "k0_transposed_mat2",
            _fp4_zeros((16, 0)),
            _fp4_zeros((16, 0), True),
            (16, 16),
        ),
        ("m0", _fp4_zeros((0, 16)), _fp4_zeros((16, 16), True), (0, 16)),
        (
            "n0_transposed_mat2",
            _fp4_zeros((16, 16)),
            _fp4_zeros((0, 16), True),
            (16, 0),
        ),
    )
    for name, mat1, mat2, expected_shape in cases:
      with self.subTest(name=name):
        out = torch._scaled_mm_v2(
            mat1,
            mat2,
            scale_a,
            [0],
            [0],
            scale_b,
            [0],
            [0],
            None,
            torch.bfloat16,
        )
        self.assertEqual(out.shape, torch.Size(expected_shape))
        utils.assert_close(
            out.cpu(), torch.zeros(expected_shape, dtype=torch.bfloat16)
        )
        bias_cpu = torch.randn(expected_shape[1], dtype=torch.bfloat16)
        out_bias = torch._scaled_mm_v2(
            mat1,
            mat2,
            scale_a,
            [0],
            [0],
            scale_b,
            [0],
            [0],
            bias_cpu.to(device),
            torch.bfloat16,
        )
        self.assertEqual(out_bias.shape, torch.Size(expected_shape))
        utils.assert_close(
            out_bias.cpu(),
            bias_cpu.unsqueeze(0).expand(expected_shape).contiguous(),
        )

  def test_fp4_cat(self):
    device = torch.device("tpu")

    # 1D concatenation (packed dim is also dim 0).
    a_1d = torch.tensor([0x12, 0x34, 0x56], dtype=torch.uint8).view(
        torch.float4_e2m1fn_x2
    )
    b_1d = torch.tensor([0x78, 0x9A], dtype=torch.uint8).view(
        torch.float4_e2m1fn_x2
    )
    res_1d = torch.cat([a_1d.to(device), b_1d.to(device)], dim=0)
    self.assertEqual(res_1d.dtype, torch.float4_e2m1fn_x2)
    self.assertEqual(res_1d.shape, torch.Size([5]))
    self.assertEqual(
        res_1d.cpu().view(torch.uint8).tolist(),
        torch.cat(
            [a_1d.view(torch.uint8), b_1d.view(torch.uint8)], dim=0
        ).tolist(),
    )

    # 3D concatenation along outer, middle, and trailing (packed) dimensions.
    a_3d = (
        torch.arange(2 * 3 * 4, dtype=torch.uint8)
        .reshape(2, 3, 4)
        .view(torch.float4_e2m1fn_x2)
    )
    b_3d = (
        (torch.arange(2 * 3 * 4, dtype=torch.uint8) + 64)
        .reshape(2, 3, 4)
        .view(torch.float4_e2m1fn_x2)
    )
    a_3d_tpu = a_3d.to(device)
    b_3d_tpu = b_3d.to(device)
    for dim in (0, 1, 2, -1):
      with self.subTest(dim=dim):
        res = torch.cat([a_3d_tpu, b_3d_tpu], dim=dim)
        expected_u8 = torch.cat(
            [a_3d.view(torch.uint8), b_3d.view(torch.uint8)], dim=dim
        )
        self.assertEqual(res.dtype, torch.float4_e2m1fn_x2)
        self.assertEqual(res.shape, expected_u8.shape)
        self.assertEqual(
            res.cpu().view(torch.uint8).tolist(), expected_u8.tolist()
        )

  def test_fp4_cat_out(self):
    device = torch.device("tpu")
    lhs = torch.tensor([[0x11, 0x22], [0x33, 0x44]], dtype=torch.uint8).view(
        torch.float4_e2m1fn_x2
    )
    rhs = torch.tensor([[0x55, 0x66]], dtype=torch.uint8).view(
        torch.float4_e2m1fn_x2
    )
    expected_u8 = torch.cat(
        [lhs.view(torch.uint8), rhs.view(torch.uint8)], dim=0
    ).tolist()

    # Pre-allocated matching shape.
    out_match = torch.empty((3, 2), dtype=torch.float4_e2m1fn_x2, device=device)
    out_match_version_before = out_match._version
    torch.cat([lhs.to(device), rhs.to(device)], dim=0, out=out_match)
    expected_version_delta = out_match._version - out_match_version_before
    self.assertEqual(out_match.shape, torch.Size([3, 2]))
    self.assertEqual(out_match.cpu().view(torch.uint8).tolist(), expected_u8)

    # Pre-allocated smaller shape (triggers resize).
    out_small = torch.empty((1, 1), dtype=torch.float4_e2m1fn_x2, device=device)
    torch.cat([lhs.to(device), rhs.to(device)], dim=0, out=out_small)
    self.assertEqual(out_small.shape, torch.Size([3, 2]))
    self.assertEqual(out_small.cpu().view(torch.uint8).tolist(), expected_u8)

    # Pre-allocated larger shape (shrinks view within existing storage).
    out_large = torch.empty(
        (10, 2), dtype=torch.float4_e2m1fn_x2, device=device
    )
    torch.cat([lhs.to(device), rhs.to(device)], dim=0, out=out_large)
    self.assertEqual(out_large.shape, torch.Size([3, 2]))
    self.assertEqual(out_large.cpu().view(torch.uint8).tolist(), expected_u8)

    # Partial view output (inverse-view write-back).
    dest = (
        torch.full((4, 2), 0x77, dtype=torch.uint8)
        .view(torch.float4_e2m1fn_x2)
        .to(device)
    )
    torch.cat([lhs.to(device), rhs.to(device)], dim=0, out=dest[:3])
    self.assertEqual(
        dest.cpu().view(torch.uint8).tolist(),
        expected_u8 + [[0x77, 0x77]],
    )

    # Transposed non-contiguous out= view whose packed dim is dim 0, not last.
    a_asym = torch.tensor([[0x12, 0x34], [0x56, 0x78]], dtype=torch.uint8).view(
        torch.float4_e2m1fn_x2
    )
    b_asym = torch.tensor([[0x9A, 0xBC]], dtype=torch.uint8).view(
        torch.float4_e2m1fn_x2
    )
    expected_asym_u8 = torch.cat(
        [a_asym.view(torch.uint8), b_asym.view(torch.uint8)], dim=0
    ).tolist()
    dest_t_base = (
        torch.full((2, 3), 0x77, dtype=torch.uint8)
        .view(torch.float4_e2m1fn_x2)
        .to(device)
    )
    out_t = dest_t_base.t()
    version_before = out_t._version
    torch.cat([a_asym.to(device), b_asym.to(device)], dim=0, out=out_t)
    self.assertEqual(out_t._version - version_before, expected_version_delta)
    self.assertEqual(out_t.cpu().view(torch.uint8).tolist(), expected_asym_u8)
    self.assertEqual(
        dest_t_base.cpu().view(torch.uint8).tolist(),
        torch.tensor(expected_asym_u8, dtype=torch.uint8).t().tolist(),
    )

    # Strided out= view along the packed trailing dimension.
    dest_strided = (
        torch.full((3, 4), 0x77, dtype=torch.uint8)
        .view(torch.float4_e2m1fn_x2)
        .to(device)
    )
    out_strided = dest_strided[:, ::2]
    torch.cat([a_asym.to(device), b_asym.to(device)], dim=0, out=out_strided)
    self.assertEqual(
        out_strided.view(torch.uint8).cpu().tolist(), expected_asym_u8
    )
    expected_full_u8 = torch.full((3, 4), 0x77, dtype=torch.uint8)
    expected_full_u8[:, ::2] = torch.tensor(expected_asym_u8, dtype=torch.uint8)
    self.assertEqual(
        dest_strided.cpu().view(torch.uint8).tolist(),
        expected_full_u8.tolist(),
    )

    # Transposed (N, 1) -> (1, N) out= view (full and partial) where packed dim
    # is dim 0.
    col_base = (
        torch.full((4, 1), 0x77, dtype=torch.uint8)
        .view(torch.float4_e2m1fn_x2)
        .to(device)
    )
    out_col_t = col_base.t()
    row_a = torch.tensor([[0x12, 0x34]], dtype=torch.uint8).view(
        torch.float4_e2m1fn_x2
    )
    row_b = torch.tensor([[0x56, 0x78]], dtype=torch.uint8).view(
        torch.float4_e2m1fn_x2
    )
    torch.cat([row_a.to(device), row_b.to(device)], dim=1, out=out_col_t)
    self.assertEqual(
        out_col_t.view(torch.uint8).cpu().tolist(),
        [[0x12, 0x34, 0x56, 0x78]],
    )
    self.assertEqual(
        col_base.cpu().view(torch.uint8).tolist(),
        [[0x12], [0x34], [0x56], [0x78]],
    )

    col_partial = (
        torch.full((6, 1), 0x77, dtype=torch.uint8)
        .view(torch.float4_e2m1fn_x2)
        .to(device)
    )
    torch.cat(
        [row_a.to(device), row_b.to(device)], dim=1, out=col_partial[:4].t()
    )
    self.assertEqual(
        col_partial.cpu().view(torch.uint8).tolist(),
        [[0x12], [0x34], [0x56], [0x78], [0x77], [0x77]],
    )

    # Zero-element strided out= view whose packed dim has stride > 1.
    empty_dest = torch.empty(
        (0, 4), dtype=torch.float4_e2m1fn_x2, device=device
    )
    empty_in = torch.empty((0, 2), dtype=torch.float4_e2m1fn_x2, device=device)
    torch.cat([empty_in], dim=0, out=empty_dest[:, ::2])
    self.assertEqual(empty_dest[:, ::2].shape, torch.Size([0, 2]))

  def test_fp4_cat_empty(self):
    device = torch.device("tpu")
    empty_1d = torch.empty((0,), dtype=torch.float4_e2m1fn_x2, device=device)
    non_empty = torch.tensor([[0x12, 0x34, 0x56]], dtype=torch.uint8).view(
        torch.float4_e2m1fn_x2
    )
    non_empty_tpu = non_empty.to(device)

    # Skipping 1D (0,) tensors when concatenating with higher-rank tensors.
    res_skip = torch.cat([empty_1d, non_empty_tpu, empty_1d], dim=0)
    self.assertEqual(res_skip.shape, torch.Size([1, 3]))
    self.assertEqual(
        res_skip.cpu().view(torch.uint8).tolist(),
        non_empty.view(torch.uint8).tolist(),
    )

    # Zero-element output preserves packed FP4 shape invariant (odd last dim).
    z_rows = torch.empty((0, 3), dtype=torch.float4_e2m1fn_x2, device=device)
    res_z_rows = torch.cat([z_rows, z_rows], dim=0)
    self.assertEqual(res_z_rows.shape, torch.Size([0, 3]))
    self.assertEqual(res_z_rows.cpu().shape, torch.Size([0, 3]))
    res_z_rows.resize_((2, 3))
    self.assertEqual(res_z_rows.shape, torch.Size([2, 3]))

    # Zero-sized trailing dim concatenated with non-empty tensor along dim -1.
    z_cols = torch.empty((1, 0), dtype=torch.float4_e2m1fn_x2, device=device)
    res_z_cols = torch.cat([z_cols, non_empty_tpu], dim=1)
    self.assertEqual(res_z_cols.shape, torch.Size([1, 3]))
    self.assertEqual(
        res_z_cols.cpu().view(torch.uint8).tolist(),
        non_empty.view(torch.uint8).tolist(),
    )

  def test_fp4_cat_non_contiguous(self):
    device = torch.device("tpu")
    base_a_u8 = torch.arange(1, 13, dtype=torch.uint8).reshape(4, 3)
    base_b_u8 = torch.arange(21, 33, dtype=torch.uint8).reshape(3, 4)
    base_a = base_a_u8.view(torch.float4_e2m1fn_x2).to(device)
    base_b = base_b_u8.view(torch.float4_e2m1fn_x2).to(device)

    # Outer and inner contiguous slices (packed dim stays last).
    res_slice = torch.cat([base_a[::2, 1:], base_a[1::2, 1:]], dim=0)
    expected_slice = torch.cat([base_a_u8[::2, 1:], base_a_u8[1::2, 1:]], dim=0)
    self.assertEqual(
        res_slice.cpu().view(torch.uint8).tolist(), expected_slice.tolist()
    )

    # Transposed FP4 input (packed dim is dim 0, not last dim) with contiguous
    # FP4 input along both dim=0 and dim=1.
    for dim in (0, 1):
      with self.subTest(case="transposed_and_contiguous", dim=dim):
        res_t = torch.cat([base_a.t(), base_b], dim=dim)
        expected_t = torch.cat([base_a_u8.t(), base_b_u8], dim=dim)
        self.assertEqual(res_t.shape, expected_t.shape)
        self.assertEqual(
            res_t.cpu().view(torch.uint8).tolist(), expected_t.tolist()
        )

    # Strided along the packed last dimension.
    res_strided = torch.cat([base_b[:, ::2], base_b[:, 1::2]], dim=1)
    expected_strided = torch.cat([base_b_u8[:, ::2], base_b_u8[:, 1::2]], dim=1)
    self.assertEqual(
        res_strided.cpu().view(torch.uint8).tolist(), expected_strided.tolist()
    )

    # Transposed (N, 1) view (shape (1, N), strides (1, 1), packed_dim = 0).
    col_u8 = torch.tensor([[0x12], [0x34], [0x56], [0x78]], dtype=torch.uint8)
    row_u8 = torch.tensor([[0x9A, 0xBC, 0xDE, 0xF0]], dtype=torch.uint8)
    col_t = col_u8.view(torch.float4_e2m1fn_x2).to(device).t()
    row = row_u8.view(torch.float4_e2m1fn_x2).to(device)
    res_unit = torch.cat([col_t, row], dim=0)
    self.assertEqual(
        res_unit.cpu().view(torch.uint8).tolist(),
        torch.cat([col_u8.t(), row_u8], dim=0).tolist(),
    )

  def test_fp4_cat_compile(self):
    device = torch.device("tpu")
    a_u8 = torch.arange(1, 13, dtype=torch.uint8).reshape(3, 4)
    b_u8 = torch.arange(21, 33, dtype=torch.uint8).reshape(3, 4)
    a_tpu = a_u8.view(torch.float4_e2m1fn_x2).to(device)
    b_tpu = b_u8.view(torch.float4_e2m1fn_x2).to(device)

    for dim in (0, 1):
      with self.subTest(dim=dim):

        @torch.compile(backend="tpu", fullgraph=True)
        def fn(lhs, rhs):
          return torch.cat([lhs, rhs], dim=dim)

        res = fn(a_tpu, b_tpu)
        expected = torch.cat([a_u8, b_u8], dim=dim)
        self.assertEqual(res.dtype, torch.float4_e2m1fn_x2)
        self.assertEqual(res.shape, expected.shape)
        self.assertEqual(
            res.cpu().view(torch.uint8).tolist(), expected.tolist()
        )

    # Transposed and strided inputs (packed-byte BitcastConvert path).
    sq_a_u8 = torch.arange(1, 13, dtype=torch.uint8).reshape(4, 3)
    sq_b_u8 = torch.arange(21, 33, dtype=torch.uint8).reshape(3, 4)
    sq_a_tpu = sq_a_u8.view(torch.float4_e2m1fn_x2).to(device)
    sq_b_tpu = sq_b_u8.view(torch.float4_e2m1fn_x2).to(device)

    for dim in (0, 1):
      with self.subTest(case="transposed", dim=dim):

        @torch.compile(backend="tpu", fullgraph=True)
        def fn_t(lhs, rhs):
          return torch.cat([lhs.t(), rhs], dim=dim)

        res_t = fn_t(sq_a_tpu, sq_b_tpu)
        expected_t = torch.cat([sq_a_u8.t(), sq_b_u8], dim=dim)
        self.assertEqual(res_t.dtype, torch.float4_e2m1fn_x2)
        self.assertEqual(res_t.shape, expected_t.shape)
        self.assertEqual(
            res_t.cpu().view(torch.uint8).tolist(), expected_t.tolist()
        )

    with self.subTest(case="strided"):

      @torch.compile(backend="tpu", fullgraph=True)
      def fn_strided(tensor):
        return torch.cat([tensor[:, ::2], tensor[:, 1::2]], dim=1)

      res_strided = fn_strided(sq_b_tpu)
      expected_strided = torch.cat([sq_b_u8[:, ::2], sq_b_u8[:, 1::2]], dim=1)
      self.assertEqual(res_strided.dtype, torch.float4_e2m1fn_x2)
      self.assertEqual(
          res_strided.cpu().view(torch.uint8).tolist(),
          expected_strided.tolist(),
      )

    # Compiled out= with transposed input (Dynamo rejects non-contiguous out=).
    with self.subTest(case="out_contiguous"):

      @torch.compile(backend="tpu", fullgraph=True)
      def fn_out(lhs, rhs, out):
        return torch.cat([lhs.t(), rhs], dim=0, out=out)

      out_contig = (
          torch.zeros(6, 4, dtype=torch.uint8)
          .view(torch.float4_e2m1fn_x2)
          .to(device)
      )
      res_out = fn_out(sq_a_tpu, sq_b_tpu, out_contig)
      expected_out = torch.cat([sq_a_u8.t(), sq_b_u8], dim=0)
      self.assertEqual(
          res_out.cpu().view(torch.uint8).tolist(), expected_out.tolist()
      )
      self.assertEqual(
          out_contig.cpu().view(torch.uint8).tolist(), expected_out.tolist()
      )

  def test_fp4_scaled_mm_v2_mxfp4_blockwise(self):
    """Tests non-square MXFP4 BlockWise1x32 eager and compiled with swizzling."""
    device = torch.device("tpu")
    m, k_packed, n = 128, 128, 256
    k_unpacked = 2 * k_packed  # 256 -> k_logical = 8 blocks of 32
    k_logical = k_unpacked // 32

    a_cpu = torch.randint(0, 256, (m, k_packed), dtype=torch.uint8).view(
        torch.float4_e2m1fn_x2
    )
    b_raw_cpu = torch.randint(0, 256, (n, k_packed), dtype=torch.uint8).view(
        torch.float4_e2m1fn_x2
    )
    a_f32 = quantize_utils.decode_sub_byte_tensor(a_cpu)
    b_f32 = quantize_utils.decode_sub_byte_tensor(b_raw_cpu).t()

    # Use float8_e8m0fnu block scales (exact powers of two).
    scale_a_logical = (torch.rand(m, k_logical, dtype=torch.float32) + 0.5).to(
        torch.float8_e8m0fnu
    )
    scale_b_logical = (torch.rand(k_logical, n, dtype=torch.float32) + 0.5).to(
        torch.float8_e8m0fnu
    )

    scale_a_swiz = quantize_utils.swizzle_block_scale(scale_a_logical)
    scale_b_swiz = quantize_utils.swizzle_block_scale(
        scale_b_logical, transpose_rhs=True
    )

    sa_exp = (
        scale_a_logical.float()
        .unsqueeze(-1)
        .expand(m, k_logical, 32)
        .reshape(m, k_unpacked)
    )
    sb_exp = (
        scale_b_logical.float()
        .unsqueeze(1)
        .expand(k_logical, 32, n)
        .reshape(k_unpacked, n)
    )
    expected = torch.matmul(a_f32 * sa_exp, b_f32 * sb_exp).to(torch.bfloat16)

    a_tpu = a_cpu.to(device)
    b_tpu = b_raw_cpu.to(device).t()

    for swizzle, sa_cpu, sb_cpu in (
        (0, scale_a_logical, scale_b_logical),
        (1, scale_a_swiz, scale_b_swiz),
    ):
      sa_tpu = sa_cpu.to(device)
      sb_tpu = sb_cpu.to(device)

      def run_mxfp4(x, y, sa, sb, swiz=swizzle):
        # Call the ATen op directly so PyTorch 2.11 Dynamo (which omits
        # `torch._scaled_mm_v2` from `trace_rules`) traces it with
        # `fullgraph=True`.
        return torch.ops.aten._scaled_mm_v2.default(
            x,
            y,
            [sa],
            [3],  # BlockWise1x32
            [swiz],
            [sb],
            [3],  # BlockWise1x32
            [swiz],
            None,
            torch.bfloat16,
        )

      with self.subTest(swizzle=swizzle, compiled=False):
        out_eager = run_mxfp4(a_tpu, b_tpu, sa_tpu, sb_tpu)
        self.assertEqual(out_eager.shape, torch.Size([m, n]))
        utils.assert_close(
            out_eager.cpu().float(), expected.float(), atol=2e-1, rtol=2e-2
        )

      with self.subTest(swizzle=swizzle, compiled=True):
        torch._dynamo.reset()
        compiled_fn = torch.compile(run_mxfp4, backend="tpu", fullgraph=True)
        out_compiled = compiled_fn(a_tpu, b_tpu, sa_tpu, sb_tpu)
        self.assertEqual(out_compiled.shape, torch.Size([m, n]))
        utils.assert_close(
            out_compiled.cpu().float(), expected.float(), atol=2e-1, rtol=2e-2
        )

  def test_fp4_optimization_barrier_eager(self):
    """Tests optimization_barrier on contiguous, transposed, and strided FP4."""
    device = torch.device("tpu")

    def make_fp4(shape):
      raw = torch.randint(1, 256, shape, dtype=torch.uint8)
      return raw, raw.view(torch.float4_e2m1fn_x2).to(device)

    a_even_u8, a_even = make_fp4((16, 8))
    a_odd_u8, a_odd = make_fp4((16, 3))
    b_even_u8, b_even = make_fp4((16, 8))
    b_odd_u8, b_odd = make_fp4((5, 3))
    row_unit_u8, row_unit = make_fp4((1, 3))
    col_unit_u8, col_unit = make_fp4((4, 1))
    bcast_t_u8, bcast_t = make_fp4((1, 3))
    overlap_u8, overlap = make_fp4((6,))

    cases = [
        ("contiguous_odd", a_odd, a_odd_u8, False),
        ("transposed_odd", b_odd.t(), b_odd_u8.t(), False),
        ("trailing_unit_transposed", row_unit.t(), row_unit_u8.t(), False),
        # (4, 1).t() has shape (1, 4), strides (1, 1), packed_dim=0; verify via
        # .t().cpu() so D2H packs along the last dimension.
        ("leading_unit_transposed", col_unit.t(), col_unit_u8, True),
        (
            "transposed_sliced_offset",
            b_even.t()[1:4, 2:6],
            b_even_u8.t()[1:4, 2:6],
            False,
        ),
        (
            "broadcast_transposed",
            bcast_t.expand(4, 3).t(),
            bcast_t_u8.expand(4, 3).t(),
            False,
        ),
        (
            "overlapping_window",
            overlap.as_strided((3, 4), (1, 1), 0),
            overlap_u8.as_strided((3, 4), (1, 1), 0),
            False,
        ),
    ]

    for name, x_tpu, expected_u8, transpose_for_d2h in cases:
      with self.subTest(case=name):
        (y_tpu,) = torch.tpu.ops.optimization_barrier([x_tpu])
        self.assertEqual(y_tpu.dtype, torch.float4_e2m1fn_x2)
        self.assertEqual(y_tpu.shape, x_tpu.shape)
        self.assertEqual(y_tpu.stride(), x_tpu.stride())
        self.assertEqual(y_tpu.storage_offset(), x_tpu.storage_offset())
        self.assertNotEqual(y_tpu.data_ptr(), x_tpu.data_ptr())
        actual = y_tpu.t() if transpose_for_d2h else y_tpu
        self.assertEqual(
            actual.cpu().view(torch.uint8).tolist(), expected_u8.tolist()
        )

    with self.subTest(case="empty_transposed"):
      x_empty = torch.empty(
          (0, 3), dtype=torch.float4_e2m1fn_x2, device=device
      ).t()
      (y_empty,) = torch.tpu.ops.optimization_barrier([x_empty])
      self.assertEqual(y_empty.dtype, torch.float4_e2m1fn_x2)
      self.assertEqual(y_empty.shape, x_empty.shape)
      self.assertEqual(y_empty.stride(), x_empty.stride())
      self.assertEqual(y_empty.storage_offset(), x_empty.storage_offset())
      self.assertEqual(y_empty.cpu().shape, x_empty.shape)

      # Empty 3D view with odd trailing dim must still have an even-last-dim
      # base buffer so downstream ops like resize_() do not abort.
      x_empty_odd = torch.empty(
          (0, 3, 5), dtype=torch.float4_e2m1fn_x2, device=device
      ).transpose(1, 2)
      (y_empty_odd,) = torch.tpu.ops.optimization_barrier([x_empty_odd])
      self.assertEqual(y_empty_odd.shape, x_empty_odd.shape)
      self.assertEqual(y_empty_odd.stride(), x_empty_odd.stride())
      y_empty_odd.resize_(2, 4)
      self.assertEqual(y_empty_odd.shape, torch.Size([2, 4]))

    # Trigger a kDeferAndFuse loop-detection graph break on the first window
    # inside GetNonOverlappingWindows to verify contiguous_buffer stays pinned.
    with self.subTest(case="overlapping_mid_window_graph_break"):
      overlap_view = overlap.as_strided((3, 4), (1, 1), 0)
      expected_overlap = overlap_u8.as_strided((3, 4), (1, 1), 0)
      torch.accelerator.synchronize()
      c_3x4 = overlap_view.contiguous()
      (b0,) = torch.tpu.ops.optimization_barrier([c_3x4])
      _ = b0[0:1, :].contiguous()
      (y_gb,) = torch.tpu.ops.optimization_barrier([overlap_view])
      self.assertEqual(
          y_gb.cpu().view(torch.uint8).tolist(), expected_overlap.tolist()
      )

    # Repeated multi-output mixed-dtype barrier (exercises kDeferAndFuse loop
    # detection + PinnedDeviceBufferRef + even (16, 8) / (16, 8).t() shapes).
    with self.subTest(case="repeated_mixed_list"):
      cur_a, cur_b = a_even, b_even.t()
      cur_g = torch.ones((4, 4), dtype=torch.bfloat16, device=device)
      for _ in range(12):
        cur_b, cur_a, cur_g = torch.tpu.ops.optimization_barrier(
            [cur_b, cur_a, cur_g + 1.0]
        )
      self.assertEqual(
          cur_a.cpu().view(torch.uint8).tolist(), a_even_u8.tolist()
      )
      self.assertEqual(
          cur_b.cpu().view(torch.uint8).tolist(), b_even_u8.t().tolist()
      )
      utils.assert_close(
          cur_g.cpu(), torch.full((4, 4), 13.0, dtype=torch.bfloat16)
      )

  def test_fp4_optimization_barrier_compiled_fenced_scaled_mm(self):
    """Tests torch.compile fullgraph fenced FP4 _scaled_mm_v2 loop."""
    device = torch.device("tpu")
    m, k_packed, n = 32, 32, 32
    chunk_iters = 4
    k_unpacked = 2 * k_packed

    a_cpu = torch.randint(0, 256, (m, k_packed), dtype=torch.uint8).view(
        torch.float4_e2m1fn_x2
    )
    b_raw_cpu = torch.randint(0, 256, (n, k_packed), dtype=torch.uint8).view(
        torch.float4_e2m1fn_x2
    )
    a_f32 = quantize_utils.decode_sub_byte_tensor(a_cpu)
    b_f32 = quantize_utils.decode_sub_byte_tensor(b_raw_cpu).t()

    a_tpu = a_cpu.to(device)
    b_tpu = b_raw_cpu.to(device).t()
    scale_a_tw = torch.tensor([1.5], dtype=torch.float32, device=device)
    scale_b_tw = torch.tensor([2.0], dtype=torch.float32, device=device)
    expected_tw = (
        torch.matmul(a_f32, b_f32) * scale_a_tw.cpu() * scale_b_tw.cpu()
    ).to(torch.bfloat16)

    def fenced_tw(a, b, sa, sb):
      out = None
      for _ in range(chunk_iters):
        out = torch.ops.aten._scaled_mm_v2.default(
            a, b, [sa], [0], [0], [sb], [0], [0], None, torch.bfloat16
        )
        a, b, out = torch.tpu.ops.optimization_barrier([a, b, out])
      return out

    with self.subTest(case="compiled_fenced_tensorwise"):
      torch._dynamo.reset()
      debugs = []
      compiled_tw = torch.compile(
          fenced_tw,
          backend="tpu",
          fullgraph=True,
          options={"debug_callback": debugs.append},
      )
      out_tw = compiled_tw(a_tpu, b_tpu, scale_a_tw, scale_b_tw)
      self.assertEqual(out_tw.shape, torch.Size([m, n]))
      utils.assert_close(
          out_tw.cpu().float(), expected_tw.float(), atol=2e-1, rtol=2e-2
      )
      self.assertLen(debugs, 1)
      mlir_text = debugs[0].stablehlo_forward_text[0]
      self.assertEqual(
          mlir_text.count("stablehlo.optimization_barrier"), chunk_iters
      )
      self.assertIn(f"tensor<{m}x{k_unpacked}xf4E2M1FN>", mlir_text)
      self.assertIn(f"tensor<{k_unpacked}x{n}xf4E2M1FN>", mlir_text)

    with self.subTest(case="compiled_contiguous_fp4_odd"):
      torch._dynamo.reset()
      raw = torch.arange(1, 13, dtype=torch.uint8).reshape(4, 3)
      x = raw.view(torch.float4_e2m1fn_x2).to(device)

      @torch.compile(backend="tpu", fullgraph=True)
      def passthrough(t):
        (out,) = torch.tpu.ops.optimization_barrier([t])
        return out

      y = passthrough(x)
      self.assertEqual(y.dtype, torch.float4_e2m1fn_x2)
      self.assertEqual(y.shape, x.shape)
      self.assertEqual(y.stride(), x.stride())
      self.assertEqual(y.cpu().view(torch.uint8).tolist(), raw.tolist())


if __name__ == "__main__":
  absltest.main()
