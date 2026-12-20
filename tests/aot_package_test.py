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

"""End-to-end TPU tests for `torch.tpu.compiler.aot_compile_and_package`."""

import json
import os
import pathlib
import tempfile
from unittest import mock
import zipfile

from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch._inductor import package as torch_inductor_package
import torch_tpu  # noqa: F401
from torch_tpu._internal.utils import test_utils as utils
from tests import seed_test_utils

_SUPPORTS_AOTI_ZIP_LOAD = utils.get_torch_version() >= (2, 12)
_SUPPORTS_AOTI_DIR_LOAD = utils.get_torch_version() >= (2, 13)
_SUPPORTS_AOTI_CPU_WEIGHT_UPDATE = utils.get_torch_version() >= (2, 13)


class _TwoLayerMlp(torch.nn.Module):
  """Simple two-layer MLP with bias and GELU nonlinearity."""

  def __init__(self, hidden: int = 8, dtype: torch.dtype = torch.float32):
    super().__init__()
    self.fc1 = torch.nn.Linear(hidden, hidden * 2, dtype=dtype)
    self.fc2 = torch.nn.Linear(hidden * 2, hidden, dtype=dtype)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.fc2(torch.nn.functional.gelu(self.fc1(x)))


class _TiedWeightsModel(torch.nn.Module):
  """Module reusing a single weight tensor across two linear projections."""

  def __init__(self):
    super().__init__()
    self.proj = torch.nn.Linear(4, 4, bias=False)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    h = torch.relu(torch.matmul(x, self.proj.weight.t()))
    return torch.matmul(h, self.proj.weight.t())


class _StatefulBufferModel(torch.nn.Module):
  """Module mutating a persistent TPU buffer (`BUFFER_MUTATION`)."""

  def __init__(self):
    super().__init__()
    self.register_buffer("step_count", torch.zeros(4, dtype=torch.float32))
    self.weight = torch.nn.Parameter(torch.tensor([1.0, 2.0, 3.0, 4.0]))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    self.step_count.add_(1.0)
    return x + self.weight + self.step_count


class _UserInputMutationAndAliasesModel(torch.nn.Module):
  """Module mutating a user input and returning aliased/sliced views."""

  def forward(
      self, x: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    x.add_(1.0)
    t = x.t()
    return t, t, x[:, ::2], x + 2.0


class _StochasticModel(torch.nn.Module):
  """Module using TPU's implicit default RNG generator."""

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return x + torch.randn_like(x)


class _ZeroConstantModel(torch.nn.Module):
  """Pure functional module with zero parameters, buffers, or constants."""

  def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return x * 2.0 + y


class _ZeroElementConstantModel(torch.nn.Module):
  """Module whose parameters all have zero elements (`blob_nbytes == 0`)."""

  def __init__(self):
    super().__init__()
    self.empty_weight = torch.nn.Parameter(
        torch.empty(0, 4, dtype=torch.float32)
    )

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return torch.cat([x, self.empty_weight], dim=0) + 1.0


class _TypedConstantRoundtripModel(torch.nn.Module):
  """Module returning a lifted buffer alongside a user input."""

  def __init__(self, buf: torch.Tensor):
    super().__init__()
    self.register_buffer("buf", buf)

  def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return self.buf.clone(), x.clone()


class _ScalarZeroDimModel(torch.nn.Module):
  """Module operating on 0-D scalar inputs and outputs."""

  def __init__(self):
    super().__init__()
    self.scale = torch.nn.Parameter(torch.tensor(3.0, dtype=torch.float32))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return x * self.scale + 1.0


def _make_sample_tensor(dtype: torch.dtype, offset: int = 0) -> torch.Tensor:
  """Builds deterministic CPU test data for any supported AOT dtype."""
  if dtype == torch.bool:
    vals = [(i + offset) % 2 == 0 for i in range(4)]
    return torch.tensor(vals, dtype=torch.bool)
  if dtype == torch.float4_e2m1fn_x2:
    raw = torch.tensor(
        [(0x12 + 0x11 * (i + offset)) & 0x77 for i in range(4)],
        dtype=torch.uint8,
    )
    return raw.view(torch.float4_e2m1fn_x2)
  if dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
    return torch.tensor(
        [0.5 + offset, -1.0 - offset, 1.5 + offset, -2.0 - offset],
        dtype=torch.float32,
    ).to(dtype)
  if dtype.is_complex:
    real = torch.tensor(
        [1.0 + offset, 2.0 + offset, 3.0 + offset, 4.0 + offset],
        dtype=torch.float32,
    )
    imag = torch.tensor(
        [0.5 + offset, -1.5 - offset, 2.5 + offset, -3.5 - offset],
        dtype=torch.float32,
    )
    return torch.complex(real, imag).to(dtype)
  if dtype.is_floating_point:
    return torch.tensor(
        [1.25 + offset, -2.5 - offset, 3.75 + offset, -4.0 - offset],
        dtype=dtype,
    )
  return torch.tensor(
      [1 + offset, 2 + offset, 3 + offset, 4 + offset], dtype=dtype
  )


class AotPackageTest(seed_test_utils.RepeatableTest):
  """E2E tests for AOTI-compatible compilation, `.pt2` packaging, and load."""

  @parameterized.named_parameters(
      dict(testcase_name="float32_pt2", dtype=torch.float32),
      dict(testcase_name="bfloat16_pt2", dtype=torch.bfloat16),
  )
  def test_mlp_roundtrip_and_weight_reload(self, dtype: torch.dtype):
    device = torch.device("tpu:0")
    model = _TwoLayerMlp(hidden=8, dtype=dtype).to(device).eval()
    x = torch.randn(3, 8, dtype=dtype, device=device)

    with torch.no_grad():
      expected = model(x)
    exported = torch.export.export(model, (x,))

    with tempfile.TemporaryDirectory() as tmpdir:
      pkg_path = pathlib.Path(tmpdir) / "mlp.pt2"
      out_path = torch.tpu.compiler.aot_compile_and_package(
          exported,
          package_path=pkg_path,
          options={"metadata": {"author": "unit_test"}},
      )
      self.assertEqual(out_path, str(pkg_path))

      with zipfile.ZipFile(pkg_path, "r") as zf:
        names = zf.namelist()
      self.assertTrue(any(n.endswith("model.pjrt") for n in names))
      self.assertTrue(any(n.endswith("tpu_manifest.json") for n in names))
      self.assertFalse(any(n.endswith(".stablehlo.mlirbc") for n in names))

      if not _SUPPORTS_AOTI_ZIP_LOAD:
        return

      compiled = torch._inductor.aoti_load_package(str(pkg_path))
      self.assertEqual(compiled.get_metadata()["AOTI_DEVICE_KEY"], "tpu")
      self.assertEqual(compiled.get_metadata()["author"], "unit_test")
      self.assertCountEqual(
          compiled.get_constant_fqns(),
          ["fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias"],
      )

      actual = compiled(x)
      utils.assert_close(actual.cpu(), expected.cpu())

      # Reload updated weights (`allow_h2d_copy=True` requires PyTorch >= 2.13).
      new_model = _TwoLayerMlp(hidden=8, dtype=dtype).to(device).eval()
      with torch.no_grad():
        new_expected = new_model(x)
      if _SUPPORTS_AOTI_CPU_WEIGHT_UPDATE:
        cpu_state = {
            k: v.detach().cpu() for k, v in new_model.state_dict().items()
        }
        compiled.load_constants(
            cpu_state, check_full_update=True, allow_h2d_copy=True
        )
      else:
        tpu_state = {k: v.detach() for k, v in new_model.state_dict().items()}
        compiled.load_constants(tpu_state, check_full_update=True)
      utils.assert_close(compiled(x).cpu(), new_expected.cpu())

  @parameterized.named_parameters(
      dict(testcase_name="bool", dtype=torch.bool),
      dict(testcase_name="int8", dtype=torch.int8),
      dict(testcase_name="uint8", dtype=torch.uint8),
      dict(testcase_name="int64", dtype=torch.int64),
      dict(testcase_name="float16", dtype=torch.float16),
      dict(testcase_name="bfloat16", dtype=torch.bfloat16),
      dict(testcase_name="float32", dtype=torch.float32),
      dict(testcase_name="float64", dtype=torch.float64),
      dict(testcase_name="complex64", dtype=torch.complex64),
      dict(testcase_name="float8_e4m3fn", dtype=torch.float8_e4m3fn),
      dict(testcase_name="float8_e5m2", dtype=torch.float8_e5m2),
      dict(testcase_name="float4_e2m1fn_x2", dtype=torch.float4_e2m1fn_x2),
  )
  def test_dtype_constant_blob_and_cpu_reload_roundtrip(
      self, dtype: torch.dtype
  ):
    device = torch.device("tpu:0")
    buf1_cpu = _make_sample_tensor(dtype, offset=0)
    buf2_cpu = _make_sample_tensor(dtype, offset=1)
    x_cpu = _make_sample_tensor(dtype, offset=2)

    model = _TypedConstantRoundtripModel(buf1_cpu.clone()).eval()
    exported = torch.export.export(model, (x_cpu,))

    with tempfile.TemporaryDirectory() as tmpdir:
      pt2_path = pathlib.Path(tmpdir) / "typed.pt2"
      torch.tpu.compiler.aot_compile_and_package(
          exported, package_path=pt2_path
      )
      if not _SUPPORTS_AOTI_ZIP_LOAD:
        return
      compiled = torch._inductor.aoti_load_package(str(pt2_path))

      x_tpu = x_cpu.to(device)
      out_buf, out_x = compiled(x_tpu)
      self.assertEqual(out_buf.dtype, dtype)
      self.assertEqual(out_x.dtype, dtype)
      self.assertTrue(
          torch.equal(
              out_buf.cpu().view(torch.uint8), buf1_cpu.view(torch.uint8)
          )
      )
      self.assertTrue(
          torch.equal(out_x.cpu().view(torch.uint8), x_cpu.view(torch.uint8))
      )

      # Reload updated buffer (`allow_h2d_copy=True` requires PyTorch >= 2.13).
      if _SUPPORTS_AOTI_CPU_WEIGHT_UPDATE:
        compiled.load_constants(
            {"buf": buf2_cpu}, check_full_update=True, allow_h2d_copy=True
        )
      else:
        compiled.load_constants(
            {"buf": buf2_cpu.to(device)}, check_full_update=True
        )
      out_buf2, _ = compiled(x_tpu)
      self.assertTrue(
          torch.equal(
              out_buf2.cpu().view(torch.uint8), buf2_cpu.view(torch.uint8)
          )
      )

  def test_conj_and_neg_view_cpu_constants_resolve_before_serialization(self):
    device = torch.device("tpu:0")
    base_complex = torch.complex(
        torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32),
        torch.tensor([5.0, -6.0, 7.0, -8.0], dtype=torch.float32),
    )
    conj_view = base_complex.conj()
    self.assertTrue(conj_view.is_conj())
    self.assertTrue(conj_view.is_contiguous())

    base_real = torch.tensor([1.0, -2.0, 3.0, -4.0], dtype=torch.float32)
    neg_view = torch._neg_view(base_real)
    self.assertTrue(neg_view.is_neg())
    self.assertTrue(neg_view.is_contiguous())

    class _ViewBitsModel(torch.nn.Module):

      def __init__(self, c: torch.Tensor, r: torch.Tensor):
        super().__init__()
        self.register_buffer("c_buf", c)
        self.register_buffer("r_buf", r)

      def forward(
          self, x: torch.Tensor
      ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.c_buf.clone(), self.r_buf.clone(), x + 1.0

    x = torch.ones(4, dtype=torch.float32)
    ep = torch.export.export(
        _ViewBitsModel(base_complex, base_real).eval(), (x,)
    )
    # Inject contiguous CPU tensors with Conjugate / Negative view bits into the
    # ExportedProgram state_dict to verify `_write_weights_blob_file` resolves
    # them rather than reading untransformed raw storage bytes.
    ep.state_dict["c_buf"] = conj_view
    ep.state_dict["r_buf"] = neg_view

    with tempfile.TemporaryDirectory() as tmpdir:
      pt2_path = pathlib.Path(tmpdir) / "view_bits.pt2"
      torch.tpu.compiler.aot_compile_and_package(ep, package_path=pt2_path)
      if not _SUPPORTS_AOTI_ZIP_LOAD:
        return
      compiled = torch._inductor.aoti_load_package(str(pt2_path))

      out_c, out_r, _ = compiled(x.to(device))
      utils.assert_close(out_c.cpu(), conj_view.resolve_conj())
      utils.assert_close(out_r.cpu(), neg_view.resolve_neg())

      # Also verify `load_constants(..., allow_h2d_copy=True)` resolves conj/neg
      # view bits in `UploadCpuTensorToTpu` on PyTorch >= 2.13.
      if _SUPPORTS_AOTI_CPU_WEIGHT_UPDATE:
        c2 = torch.complex(
            torch.tensor([10.0, 20.0, 30.0, 40.0], dtype=torch.float32),
            torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32),
        ).conj()
        r2 = torch._neg_view(
            torch.tensor([5.0, 6.0, 7.0, 8.0], dtype=torch.float32)
        )
        compiled.load_constants(
            {"c_buf": c2, "r_buf": r2},
            check_full_update=True,
            allow_h2d_copy=True,
        )
        out_c2, out_r2, _ = compiled(x.to(device))
        utils.assert_close(out_c2.cpu(), c2.resolve_conj())
        utils.assert_close(out_r2.cpu(), r2.resolve_neg())

  def test_zero_dim_scalar_input_and_output(self):
    device = torch.device("tpu:0")
    model = _ScalarZeroDimModel().to(device).eval()
    x = torch.tensor(2.5, dtype=torch.float32, device=device)
    exported = torch.export.export(model, (x,))

    with tempfile.TemporaryDirectory() as tmpdir:
      pt2_path = pathlib.Path(tmpdir) / "scalar0d.pt2"
      torch.tpu.compiler.aot_compile_and_package(
          exported, package_path=pt2_path
      )
      if not _SUPPORTS_AOTI_ZIP_LOAD:
        return
      compiled = torch._inductor.aoti_load_package(str(pt2_path))
      out = compiled(x)
      self.assertEqual(out.shape, ())
      utils.assert_close(out.cpu(), torch.tensor(8.5, dtype=torch.float32))

  def test_tied_weights_and_buffer_mutation(self):
    device = torch.device("tpu:0")
    x = torch.ones(2, 4, device=device)

    tied_model = _TiedWeightsModel().to(device).eval()
    tied_ep = torch.export.export(tied_model, (x,))
    buf_model = _StatefulBufferModel().to(device).eval()
    buf_x = torch.tensor([10.0, 20.0, 30.0, 40.0], device=device)
    buf_ep = torch.export.export(buf_model, (buf_x,))

    with tempfile.TemporaryDirectory() as tmpdir:
      tied_pt2 = pathlib.Path(tmpdir) / "tied.pt2"
      torch.tpu.compiler.aot_compile_and_package(
          tied_ep, package_path=tied_pt2, model_name="tied"
      )
      if not _SUPPORTS_AOTI_ZIP_LOAD:
        return
      # Non-default `model_name` requires specifying `model_name` explicitly on
      # `load_package` / `AOTIModelPackageLoader` (`aoti_load_package` selects
      # the default `"model"`).
      tied_compiled = torch_inductor_package.load_package(
          str(tied_pt2), model_name="tied"
      )
      self.assertEqual(tied_compiled.get_constant_fqns(), ["proj.weight"])
      utils.assert_close(tied_compiled(x).cpu(), tied_model(x).cpu())
      explicit_loader = torch._C._aoti.AOTIModelPackageLoader(
          str(tied_pt2), "tied"
      )
      utils.assert_close(explicit_loader.run([x])[0].cpu(), tied_model(x).cpu())

      buf_pt2 = pathlib.Path(tmpdir) / "buf.pt2"
      torch.tpu.compiler.aot_compile_and_package(buf_ep, package_path=buf_pt2)
      buf_compiled = torch._inductor.aoti_load_package(str(buf_pt2))
      first = buf_compiled(buf_x).cpu()
      second = buf_compiled(buf_x).cpu()
      utils.assert_close(
          first, torch.tensor([12.0, 23.0, 34.0, 45.0], dtype=torch.float32)
      )
      utils.assert_close(
          second, torch.tensor([13.0, 24.0, 35.0, 46.0], dtype=torch.float32)
      )

      # Verify user_managed=True stateful buffer mutation updates caller buffer.
      um_step = torch.zeros(4, dtype=torch.float32, device=device)
      um_weight = torch.tensor([1.0, 2.0, 3.0, 4.0], device=device)
      buf_compiled.load_constants(
          {"step_count": um_step, "weight": um_weight},
          check_full_update=True,
          user_managed=True,
      )
      um_out = buf_compiled(buf_x).cpu()
      utils.assert_close(
          um_out, torch.tensor([12.0, 23.0, 34.0, 45.0], dtype=torch.float32)
      )
      utils.assert_close(um_step.cpu(), torch.ones(4, dtype=torch.float32))
      um_out2 = buf_compiled(buf_x).cpu()
      utils.assert_close(
          um_out2, torch.tensor([13.0, 24.0, 35.0, 46.0], dtype=torch.float32)
      )
      utils.assert_close(um_step.cpu(), torch.full((4,), 2.0))

  def test_user_input_mutation_aliases_and_transposed_views(self):
    device = torch.device("tpu:0")
    model = _UserInputMutationAndAliasesModel().to(device).eval()
    x_init = torch.arange(6, dtype=torch.float32, device=device).reshape(2, 3)
    ep = torch.export.export(model, (x_init.clone(),))

    with tempfile.TemporaryDirectory() as tmpdir:
      pkg_dir = pathlib.Path(tmpdir) / "mut_alias_unpacked"
      torch.tpu.compiler.aot_compile_and_package(
          ep, package_path=pkg_dir, options={"unpacked": True}
      )
      manifest = json.loads(
          (
              pkg_dir / "data" / "aotinductor" / "model" / "tpu_manifest.json"
          ).read_text()
      )
      self.assertEqual(
          len(manifest["user_input_mutations"]),
          1,
          msg=(
              f"output_specs={ep.graph_signature.output_specs},"
              f" manifest={manifest}"
          ),
      )
      if not _SUPPORTS_AOTI_DIR_LOAD:
        return
      compiled = torch._inductor.aoti_load_package(str(pkg_dir))

      # Running with a leaf tensor having requires_grad=True must succeed under
      # the runner's NoGradGuard (matching upstream AOTI).
      x_grad = x_init.clone().requires_grad_(True)
      g_t0, g_t1, g_slice, g_plus2 = compiled(x_grad)
      expected_x = x_init.cpu() + 1.0
      utils.assert_close(x_grad.detach().cpu(), expected_x)
      utils.assert_close(g_t0.detach().cpu(), expected_x.t())
      utils.assert_close(g_t1.detach().cpu(), expected_x.t())
      utils.assert_close(g_slice.detach().cpu(), expected_x[:, ::2])
      utils.assert_close(g_plus2.detach().cpu(), expected_x + 2.0)

      # Compare outputs and alias mutation behavior against the reference
      # exported module under `torch.no_grad()`.
      ref_x = x_init.clone()
      x_run = x_init.clone()
      with torch.no_grad():
        ref_t0, ref_t1, ref_slice, ref_plus2 = ep.module()(ref_x)
        t0, t1, strided_slice, plus2 = compiled(x_run)
      utils.assert_close(x_run.cpu(), ref_x.cpu())
      utils.assert_close(t0.cpu(), ref_t0.cpu())
      utils.assert_close(t1.cpu(), ref_t1.cpu())
      utils.assert_close(strided_slice.cpu(), ref_slice.cpu())
      utils.assert_close(plus2.cpu(), ref_plus2.cpu())
      self.assertEqual(t0.stride(), (1, 3))
      self.assertEqual(t1.stride(), (1, 3))
      self.assertEqual(strided_slice.stride(), (3, 2))

      # Transposed and sliced outputs share storage with the mutated user input
      # and with each other (matching exported module semantics).
      self.assertEqual(
          t0.untyped_storage().data_ptr(), x_run.untyped_storage().data_ptr()
      )
      self.assertEqual(
          t0.untyped_storage().data_ptr(), t1.untyped_storage().data_ptr()
      )
      self.assertEqual(
          t0.untyped_storage().data_ptr(),
          strided_slice.untyped_storage().data_ptr(),
      )
      with torch.no_grad():
        t0.add_(50.0)
        ref_t0.add_(50.0)
      utils.assert_close(t1.cpu(), ref_t1.cpu())
      utils.assert_close(x_run.cpu(), expected_x + 50.0)
      utils.assert_close(strided_slice.cpu(), (expected_x + 50.0)[:, ::2])
      utils.assert_close(plus2.cpu(), expected_x + 2.0)

  def test_shared_storage_intermediate_views_and_mutated_buffer_isolation(self):
    device = torch.device("tpu:0")
    x_init = torch.arange(6, dtype=torch.float32, device=device).reshape(2, 3)

    class _IntermediateAliasModel(torch.nn.Module):

      def forward(
          self, x: torch.Tensor
      ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        y = x + 1.0
        return y, y.t(), y[:, ::2]

    class _MutatedBufferAliasModel(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.register_buffer(
            "state",
            torch.arange(6, dtype=torch.float32).reshape(2, 3),
        )

      def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self.state.add_(x)
        return self.state.t(), self.state[:, ::2]

    class _CrossDtypeAliasModel(torch.nn.Module):

      def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        y = x + 1.0
        return y, y.view(torch.int32)

    inter_ep = torch.export.export(
        _IntermediateAliasModel().to(device).eval(), (x_init,)
    )
    buf_ep = torch.export.export(
        _MutatedBufferAliasModel().to(device).eval(),
        (torch.ones(2, 3, dtype=torch.float32, device=device),),
    )
    cross_dtype_ep = torch.export.export(
        _CrossDtypeAliasModel().to(device).eval(), (x_init,)
    )

    with tempfile.TemporaryDirectory() as tmpdir:
      # Cross-dtype shared-storage output alias is rejected rather than silently
      # returning unaliased tensors.
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=paired contract check; covered in tpu_errors_test.py.
          ValueError, "cross-dtype shared-storage output alias"
      ):
        torch.tpu.compiler.aot_compile_and_package(
            cross_dtype_ep, package_path=pathlib.Path(tmpdir) / "cross.pt2"
        )

      inter_pt2 = pathlib.Path(tmpdir) / "inter.pt2"
      torch.tpu.compiler.aot_compile_and_package(
          inter_ep, package_path=inter_pt2
      )
      buf_pt2 = pathlib.Path(tmpdir) / "buf_alias.pt2"
      torch.tpu.compiler.aot_compile_and_package(buf_ep, package_path=buf_pt2)
      if not _SUPPORTS_AOTI_ZIP_LOAD:
        return

      inter_compiled = torch._inductor.aoti_load_package(str(inter_pt2))
      with torch.no_grad():
        ref_y, ref_yt, ref_ys = inter_ep.module()(x_init)
        y, yt, ys = inter_compiled(x_init)
        self.assertEqual(
            y.untyped_storage().data_ptr(), yt.untyped_storage().data_ptr()
        )
        self.assertEqual(
            y.untyped_storage().data_ptr(), ys.untyped_storage().data_ptr()
        )
        yt.add_(100.0)
        ref_yt.add_(100.0)
      utils.assert_close(y.cpu(), ref_y.cpu())
      utils.assert_close(ys.cpu(), ref_ys.cpu())

      # Mutated model buffer views share storage with each other while isolating
      # the model's internal buffer state from caller mutations.
      buf_compiled = torch._inductor.aoti_load_package(str(buf_pt2))
      ones = torch.ones(2, 3, dtype=torch.float32, device=device)
      bt1, bs1 = buf_compiled(ones)
      self.assertEqual(
          bt1.untyped_storage().data_ptr(), bs1.untyped_storage().data_ptr()
      )
      bt1.add_(500.0)
      utils.assert_close(bs1.cpu(), (x_init.cpu() + 1.0 + 500.0)[:, ::2])
      # Next run observes step 2 (`x_init + 2`), uncorrupted by `+500.0`.
      bt2, bs2 = buf_compiled(ones)
      utils.assert_close(bt2.cpu(), (x_init.cpu() + 2.0).t())
      utils.assert_close(bs2.cpu(), (x_init.cpu() + 2.0)[:, ::2])

  def test_storage_sensitive_ops_layout_contract(self):
    device = torch.device("tpu:0")

    class _AsStridedInputModel(torch.nn.Module):

      def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.as_strided(x, (3,), (1,), 0) + 1.0

    class _AsStridedBufferModel(torch.nn.Module):

      def __init__(self, buf: torch.Tensor):
        super().__init__()
        self.register_buffer("buf", buf)

      def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.as_strided(self.buf, (3,), (1,), 0) + x

    class _ValueOnlyModel(torch.nn.Module):

      def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 1.0

    base = torch.arange(9, dtype=torch.float32, device=device).reshape(3, 3)
    x_transposed = base.t()
    x_offset = torch.arange(12, dtype=torch.float32, device=device).reshape(
        4, 3
    )[1:]
    self.assertTrue(x_offset.is_contiguous())
    self.assertEqual(x_offset.storage_offset(), 3)

    ep_transposed = torch.export.export(
        _AsStridedInputModel().eval(), (x_transposed,)
    )
    ep_buf_transposed = torch.export.export(
        _AsStridedBufferModel(x_transposed).eval(),
        (torch.ones(3, dtype=torch.float32, device=device),),
    )
    ep_offset = torch.export.export(_AsStridedInputModel().eval(), (x_offset,))
    ep_contig = torch.export.export(_AsStridedInputModel().eval(), (base,))
    ep_val_noncontig = torch.export.export(
        _ValueOnlyModel().eval(), (x_transposed,)
    )

    with tempfile.TemporaryDirectory() as tmpdir:
      # Transposed input, transposed lifted buffer, and nonzero-offset input
      # read original storage order in the exported reference (`[1, 2, 3]`) and
      # must be rejected rather than silently compacted.
      utils.assert_close(
          ep_transposed.module()(x_transposed).cpu(),
          torch.tensor([1.0, 2.0, 3.0]),
      )
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=paired contract check; covered in tpu_errors_test.py.
          ValueError, "storage-sensitive op"
      ):
        torch.tpu.compiler.aot_compile_and_package(
            ep_transposed, package_path=pathlib.Path(tmpdir) / "t.pt2"
        )
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=paired buffer-layout check alongside positive case.
          ValueError, "storage-sensitive op"
      ):
        torch.tpu.compiler.aot_compile_and_package(
            ep_buf_transposed, package_path=pathlib.Path(tmpdir) / "bt.pt2"
        )
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=paired offset-layout check alongside positive case.
          ValueError, "storage-sensitive op"
      ):
        torch.tpu.compiler.aot_compile_and_package(
            ep_offset, package_path=pathlib.Path(tmpdir) / "off.pt2"
        )

      # Contiguous offset-0 `as_strided` and non-contiguous value-only models
      # remain supported and match the exported reference.
      contig_pt2 = pathlib.Path(tmpdir) / "contig.pt2"
      torch.tpu.compiler.aot_compile_and_package(
          ep_contig, package_path=contig_pt2
      )
      val_pt2 = pathlib.Path(tmpdir) / "val_noncontig.pt2"
      torch.tpu.compiler.aot_compile_and_package(
          ep_val_noncontig, package_path=val_pt2
      )
      if not _SUPPORTS_AOTI_ZIP_LOAD:
        return

      contig_compiled = torch._inductor.aoti_load_package(str(contig_pt2))
      utils.assert_close(
          contig_compiled(base).cpu(), ep_contig.module()(base).cpu()
      )
      val_compiled = torch._inductor.aoti_load_package(str(val_pt2))
      utils.assert_close(
          val_compiled(x_transposed).cpu(),
          ep_val_noncontig.module()(x_transposed).cpu(),
      )

  def test_fp4_packed_axis_layout_producer_validation(self):
    device = torch.device("tpu:0")

    class _Fp4BadStrideModel(torch.nn.Module):

      def forward(self, x: torch.Tensor) -> torch.Tensor:
        # `(4, 1)` transposed -> `(1, 4)` with stride `(1, 1)` (packed axis 0
        # disagrees with contiguous packed axis 1).
        return x.t()

    class _Fp4ValidSizeOneStrideModel(torch.nn.Module):

      def forward(self, x: torch.Tensor) -> torch.Tensor:
        # `(2, 4)[::2]` -> `(1, 4)` with stride `(8, 1)` (size-1 dim 0, packed
        # axis remains dim 1).
        return x[::2]

    bad_in = (
        torch.tensor([[0x12], [0x34], [0x56], [0x70]], dtype=torch.uint8)
        .view(torch.float4_e2m1fn_x2)
        .to(device)
    )
    valid_in = (
        torch.tensor(
            [[0x12, 0x34, 0x56, 0x70], [0x21, 0x43, 0x65, 0x07]],
            dtype=torch.uint8,
        )
        .view(torch.float4_e2m1fn_x2)
        .to(device)
    )

    bad_ep = torch.export.export(_Fp4BadStrideModel().eval(), (bad_in,))
    valid_ep = torch.export.export(
        _Fp4ValidSizeOneStrideModel().eval(), (valid_in,)
    )
    with tempfile.TemporaryDirectory() as tmpdir:
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=paired FP4 check; covered in tpu_errors_test.py.
          ValueError,
          "non-contiguous or offset float4_e2m1fn_x2.*not supported",
      ):
        torch.tpu.compiler.aot_compile_and_package(
            bad_ep, package_path=pathlib.Path(tmpdir) / "bad_fp4.pt2"
        )

      valid_pt2 = pathlib.Path(tmpdir) / "valid_fp4.pt2"
      torch.tpu.compiler.aot_compile_and_package(
          valid_ep, package_path=valid_pt2
      )
      if not _SUPPORTS_AOTI_ZIP_LOAD:
        return
      compiled = torch._inductor.aoti_load_package(str(valid_pt2))
      out = compiled(valid_in)
      self.assertEqual(out.shape, (1, 4))
      self.assertEqual(out.stride(), (8, 1))
      self.assertTrue(
          torch.equal(
              out.cpu().view(torch.uint8),
              valid_in[::2].cpu().view(torch.uint8),
          )
      )

  def test_implicit_rng_state_updates_across_calls(self):
    device = torch.device("tpu:0")
    model = _StochasticModel().to(device).eval()
    x = torch.zeros(4, 4, dtype=torch.float32, device=device)
    ep = torch.export.export(model, (x,))

    with tempfile.TemporaryDirectory() as tmpdir:
      pt2_path = pathlib.Path(tmpdir) / "rng.pt2"
      torch.tpu.compiler.aot_compile_and_package(ep, package_path=pt2_path)
      if not _SUPPORTS_AOTI_ZIP_LOAD:
        return
      compiled = torch._inductor.aoti_load_package(str(pt2_path))
      y1 = compiled(x).cpu()
      y2 = compiled(x).cpu()
      self.assertGreater((y1 - y2).abs().max().item(), 0.0)

  def test_zero_constant_model_omits_blob(self):
    device = torch.device("tpu:0")
    model = _ZeroConstantModel().to(device).eval()
    x = torch.tensor([1.0, 2.0], device=device)
    y = torch.tensor([3.0, 4.0], device=device)
    ep = torch.export.export(model, (x, y))

    with tempfile.TemporaryDirectory() as tmpdir:
      pt2_path = pathlib.Path(tmpdir) / "zero_const.pt2"
      torch.tpu.compiler.aot_compile_and_package(ep, package_path=pt2_path)
      with zipfile.ZipFile(pt2_path, "r") as zf:
        self.assertFalse(any(n.endswith(".blob") for n in zf.namelist()))
      if not _SUPPORTS_AOTI_ZIP_LOAD:
        return
      compiled = torch._inductor.aoti_load_package(str(pt2_path))
      self.assertEqual(compiled.get_constant_fqns(), [])
      utils.assert_close(compiled(x, y).cpu(), torch.tensor([5.0, 8.0]))

  def test_zero_element_constant_model_omits_blob(self):
    device = torch.device("tpu:0")
    model = _ZeroElementConstantModel().to(device).eval()
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0]], device=device)
    ep = torch.export.export(model, (x,))

    with tempfile.TemporaryDirectory() as tmpdir:
      pt2_path = pathlib.Path(tmpdir) / "zero_elem_const.pt2"
      torch.tpu.compiler.aot_compile_and_package(ep, package_path=pt2_path)
      with zipfile.ZipFile(pt2_path, "r") as zf:
        self.assertFalse(any(n.endswith(".blob") for n in zf.namelist()))
      if not _SUPPORTS_AOTI_ZIP_LOAD:
        return
      compiled = torch._inductor.aoti_load_package(str(pt2_path))
      self.assertEqual(compiled.get_constant_fqns(), ["empty_weight"])
      utils.assert_close(
          compiled(x).cpu(), torch.tensor([[2.0, 3.0, 4.0, 5.0]])
      )

  def test_recompile_from_stablehlo_fallback_on_compat_mismatch(self):
    device = torch.device("tpu:0")
    model = _ZeroConstantModel().to(device).eval()
    x = torch.tensor([2.0, 5.0], device=device)
    y = torch.tensor([1.0, 3.0], device=device)
    ep = torch.export.export(model, (x, y))

    with tempfile.TemporaryDirectory() as tmpdir:
      pkg_dir = pathlib.Path(tmpdir) / "unpacked_recompile"
      torch.tpu.compiler.aot_compile_and_package(
          ep,
          package_path=pkg_dir,
          options={
              "compat_policy": "recompile_from_stablehlo",
              "unpacked": True,
          },
      )
      model_dir = pkg_dir / "data" / "aotinductor" / "model"
      manifest_path = model_dir / "tpu_manifest.json"
      manifest = json.loads(manifest_path.read_text())
      manifest["compatibility"]["pjrt_version"] = "TAMPERED_VERSION"
      manifest_path.write_text(json.dumps(manifest))
      (model_dir / "model.pjrt").write_bytes(b"CORRUPT_UNUSED_PJRT")

      if not _SUPPORTS_AOTI_DIR_LOAD:
        return
      compiled = torch._inductor.aoti_load_package(str(pkg_dir))
      utils.assert_close(compiled(x, y).cpu(), torch.tensor([5.0, 13.0]))

  def test_unpacked_overwrite_weighted_with_stateless_removes_stale_blob(self):
    device = torch.device("tpu:0")
    x = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32, device=device)

    class _Weighted(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.full((4,), 2.0, device=device))

      def forward(self, inp: torch.Tensor) -> torch.Tensor:
        return inp * self.w

    class _Stateless(torch.nn.Module):

      def forward(self, inp: torch.Tensor) -> torch.Tensor:
        return inp + 3.0

    with tempfile.TemporaryDirectory() as tmpdir:
      pkg_dir = pathlib.Path(tmpdir) / "unpacked_overwrite"
      torch.tpu.compiler.aot_compile_and_package(
          torch.export.export(_Weighted().eval(), (x,)),
          package_path=pkg_dir,
          options={"unpacked": True, "embed_stablehlo": True},
      )
      model_dir = pkg_dir / "data" / "aotinductor" / "model"
      self.assertTrue((model_dir / "model_weights.blob").exists())
      self.assertTrue((model_dir / "model.stablehlo.mlirbc").exists())
      # Unrelated non-manifest files must not be deleted on overwrite.
      unrelated_note = model_dir / "user_notes.txt"
      unrelated_note.write_text("keep")

      # An interrupted overwrite must leave the prior valid generation intact.
      with mock.patch.object(
          os,
          "replace",
          autospec=True,
          side_effect=OSError("simulated disk full"),
      ):
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=mocked filesystem fault-injection rollback test.
            OSError, "simulated disk full"
        ):
          torch.tpu.compiler.aot_compile_and_package(
              torch.export.export(_Stateless().eval(), (x,)),
              package_path=pkg_dir,
              options={"unpacked": True, "embed_stablehlo": False},
          )
      self.assertTrue((model_dir / "model_weights.blob").exists())
      if _SUPPORTS_AOTI_DIR_LOAD:
        prior_compiled = torch._inductor.aoti_load_package(str(pkg_dir))
        utils.assert_close(prior_compiled(x).cpu(), x.cpu() * 2.0)

      # Overwriting the same unpacked directory with a zero-weight model without
      # StableHLO must clean obsolete manifest-owned artifacts so loading works.
      torch.tpu.compiler.aot_compile_and_package(
          torch.export.export(_Stateless().eval(), (x,)),
          package_path=pkg_dir,
          options={"unpacked": True, "embed_stablehlo": False},
      )
      self.assertFalse((model_dir / "model_weights.blob").exists())
      self.assertFalse((model_dir / "model.stablehlo.mlirbc").exists())
      self.assertTrue(unrelated_note.exists())
      if not _SUPPORTS_AOTI_DIR_LOAD:
        return
      compiled = torch._inductor.aoti_load_package(str(pkg_dir))
      utils.assert_close(compiled(x).cpu(), x.cpu() + 3.0)

  def test_unpacked_overwrite_ignores_unsafe_paths_in_stale_manifest(self):
    device = torch.device("tpu:0")
    x = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32, device=device)

    class _Stateless(torch.nn.Module):

      def forward(self, inp: torch.Tensor) -> torch.Tensor:
        return inp + 3.0

    with tempfile.TemporaryDirectory() as tmpdir:
      pkg_dir = pathlib.Path(tmpdir) / "unpacked_unsafe"
      ep = torch.export.export(_Stateless().eval(), (x,))
      torch.tpu.compiler.aot_compile_and_package(
          ep,
          package_path=pkg_dir,
          options={"unpacked": True},
      )
      model_dir = pkg_dir / "data" / "aotinductor" / "model"
      outside_parent = model_dir.parent / "outside_escape.txt"
      outside_parent.write_text("keep-parent")
      outside_root = pathlib.Path(tmpdir) / "outside_root.txt"
      outside_root.write_text("keep-root")

      manifest_path = model_dir / "tpu_manifest.json"
      manifest = json.loads(manifest_path.read_text())
      manifest["weights_blob_file"] = "../outside_escape.txt"
      manifest["stablehlo_file"] = "../../../../outside_root.txt"
      manifest["executable_file"] = "/tmp/nonexistent_abs_exec.pjrt"
      manifest["spmd"] = {
          "world_size": 10**9,
          "rank_weights_file_template": "../outside_shard_{rank}.bin",
      }
      manifest["buckets"] = [
          {"executable_file": "../outside_escape.txt"},
          {"stablehlo_file": "../../../../outside_root.txt"},
      ]
      manifest_path.write_text(json.dumps(manifest))

      torch.tpu.compiler.aot_compile_and_package(
          ep,
          package_path=pkg_dir,
          options={"unpacked": True},
      )
      self.assertTrue(outside_parent.exists())
      self.assertEqual(outside_parent.read_text(), "keep-parent")
      self.assertTrue(outside_root.exists())
      self.assertEqual(outside_root.read_text(), "keep-root")

  def test_cond_subgraph_rejects_as_strided_on_noncontiguous_input(self):
    device = torch.device("tpu:0")

    class _CondAsStridedModel(torch.nn.Module):

      def forward(self, pred: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        def true_fn(v: torch.Tensor) -> torch.Tensor:
          return torch.as_strided(v, (3,), (1,), 0) + 1.0

        def false_fn(v: torch.Tensor) -> torch.Tensor:
          return v.sum(dim=0) + 2.0

        return torch.cond(pred, true_fn, false_fn, (x,))

    pred = torch.tensor(True, device=device)
    x_transposed = (
        torch.arange(9, dtype=torch.float32, device=device).reshape(3, 3).t()
    )
    ep = torch.export.export(_CondAsStridedModel().eval(), (pred, x_transposed))
    with tempfile.TemporaryDirectory() as tmpdir:
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=tests HOP subgraph propagation in package.py.
          ValueError, "storage-sensitive op"
      ):
        torch.tpu.compiler.aot_compile_and_package(
            ep, package_path=pathlib.Path(tmpdir) / "cond_noncontig.pt2"
        )

  @parameterized.named_parameters(
      dict(testcase_name="live_tpu", deviceless=False),
      dict(testcase_name="deviceless_meta", deviceless=True),
  )
  def test_multi_bucket_dynamic_reshape_and_weight_hotswap(
      self, deviceless: bool
  ):
    class _DynamicReshapeMlp(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.fc1 = torch.nn.Linear(8, 16)
        self.fc2 = torch.nn.Linear(16, 8)

      def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.nn.functional.gelu(self.fc1(x))
        return self.fc2(h).reshape(x.size(0), 2, 4)

    device = torch.device("tpu:0")
    batch = torch.export.Dim("batch", min=1, max=16)
    if deviceless:
      with torch.device("meta"):
        meta_model = _DynamicReshapeMlp().eval()
        exported = torch.export.export(
            meta_model,
            (torch.empty(2, 8, dtype=torch.float32),),
            dynamic_shapes={"x": {0: batch}},
        )
      model = _DynamicReshapeMlp().to(device).eval()
    else:
      model = _DynamicReshapeMlp().to(device).eval()
      exported = torch.export.export(
          model,
          (torch.randn(2, 8, device=device),),
          dynamic_shapes={"x": {0: batch}},
      )

    bucket_shapes = [(1, 8), (4, 8)]
    options: dict[str, object] = {
        "shape_buckets": bucket_shapes,
        "weights_mode": "external",
    }
    if deviceless:
      props = torch.tpu.get_device_properties()
      dims = "1x1x1x1" if props.devices_per_chip > 1 else "1x1"
      options["target_topology"] = f"{props.name}:{dims}"

    with tempfile.TemporaryDirectory() as tmpdir:
      pt2_path = pathlib.Path(tmpdir) / "dyn_reshape.pt2"
      torch.tpu.compiler.aot_compile_and_package(
          exported,
          package_path=pt2_path,
          options=options,
      )
      with zipfile.ZipFile(pt2_path, "r") as zf:
        names = set(zf.namelist())
        manifest_entry = next(
            n for n in names if n.endswith("tpu_manifest.json")
        )
        manifest = json.loads(zf.read(manifest_entry).decode("utf-8"))
        self.assertEqual(len(manifest["buckets"]), 2)
        for idx, b in enumerate(manifest["buckets"]):
          self.assertEqual(b["executable_file"], f"model_b{idx}.pjrt")
          self.assertEqual(
              b["user_inputs"][0]["shape"], list(bucket_shapes[idx])
          )
          self.assertIn(
              f"dyn_reshape/data/aotinductor/model/model_b{idx}.pjrt",
              names,
          )

      if _SUPPORTS_AOTI_ZIP_LOAD:
        compiled = torch._inductor.aoti_load_package(str(pt2_path))
        compiled.load_constants(
            {k: v.detach() for k, v in model.state_dict().items()},
            check_full_update=True,
            user_managed=False,
        )
        for shape in bucket_shapes:
          inp = torch.randn(*shape, device=device)
          with torch.no_grad():
            expected = model(inp)
          utils.assert_close(compiled(inp).cpu(), expected.cpu())

        # Hot-swap a parameter once and verify all buckets see updated weights.
        new_weight = torch.randn_like(model.fc2.weight)
        with torch.no_grad():
          model.fc2.weight.copy_(new_weight)
        compiled.load_constants(
            {"fc2.weight": new_weight},
            check_full_update=False,
            user_managed=False,
        )
        for shape in bucket_shapes:
          inp = torch.randn(*shape, device=device)
          with torch.no_grad():
            expected = model(inp)
          utils.assert_close(compiled(inp).cpu(), expected.cpu())

  def test_multi_bucket_multi_input_stateful_and_stablehlo_fallback(self):
    class _MultiInputStatefulModel(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.register_buffer("step_buf", torch.ones(1, 4, dtype=torch.float32))
        self.scale = torch.nn.Parameter(
            torch.full((1, 4), 2.0, dtype=torch.float32)
        )

      def forward(self, x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        self.step_buf.add_(1.0)
        return (x * self.scale + bias + self.step_buf).t()

    device = torch.device("tpu:0")
    model = _MultiInputStatefulModel().to(device).eval()
    x0 = torch.randn(2, 4, device=device)
    b0 = torch.randn(2, 1, device=device)
    batch = torch.export.Dim("batch", min=1, max=8)
    exported = torch.export.export(
        model,
        (x0, b0),
        dynamic_shapes={"x": {0: batch}, "bias": {0: batch}},
    )

    with tempfile.TemporaryDirectory() as tmpdir:
      pkg_dir = pathlib.Path(tmpdir) / "multi_bucket_unpacked"
      torch.tpu.compiler.aot_compile_and_package(
          exported,
          package_path=pkg_dir,
          options={
              "shape_buckets": [((1, 4), (1, 1)), ((3, 4), (3, 1))],
              "compat_policy": "recompile_from_stablehlo",
              "unpacked": True,
          },
      )
      model_dir = pkg_dir / "data" / "aotinductor" / "model"
      manifest_path = model_dir / "tpu_manifest.json"
      manifest = json.loads(manifest_path.read_text())
      manifest["compatibility"]["pjrt_version"] = "TAMPERED_BUCKET_PJRT"
      manifest_path.write_text(json.dumps(manifest))
      (model_dir / "model_b0.pjrt").write_bytes(b"CORRUPT_0")
      (model_dir / "model_b1.pjrt").write_bytes(b"CORRUPT_1")

      if _SUPPORTS_AOTI_DIR_LOAD:
        compiled = torch._inductor.aoti_load_package(str(pkg_dir))
        # First call routes to bucket 0 -> step_buf transitions 1 -> 2.
        x_1 = torch.ones(1, 4, device=device)
        b_1 = torch.full((1, 1), 0.5, device=device)
        out_1 = compiled(x_1, b_1)
        self.assertEqual(out_1.stride(), (1, 4))
        utils.assert_close(out_1.cpu(), torch.full((4, 1), 4.5))

        # Second call routes to bucket 1 -> observes shared step_buf == 2 -> 3!
        x_3 = torch.ones(3, 4, device=device)
        b_3 = torch.full((3, 1), 0.5, device=device)
        out_3 = compiled(x_3, b_3)
        self.assertEqual(out_3.stride(), (1, 4))
        utils.assert_close(out_3.cpu(), torch.full((4, 3), 5.5))

  def test_multi_bucket_non_contiguous_user_input_mutation(self):
    class _DynInplaceMutateModel(torch.nn.Module):

      def forward(self, x: torch.Tensor) -> torch.Tensor:
        x.add_(2.0)
        return x * 3.0

    device = torch.device("tpu:0")
    batch = torch.export.Dim("batch", min=1, max=8)
    sample_x = torch.randn(2, 4, device=device)
    exported = torch.export.export(
        _DynInplaceMutateModel().eval(),
        (sample_x,),
        dynamic_shapes={"x": {0: batch}},
    )
    with tempfile.TemporaryDirectory() as tmpdir:
      pt2_path = pathlib.Path(tmpdir) / "dyn_inplace.pt2"
      torch.tpu.compiler.aot_compile_and_package(
          exported,
          package_path=pt2_path,
          options={"shape_buckets": [(1, 4), (3, 4)]},
      )
      if _SUPPORTS_AOTI_ZIP_LOAD:
        compiled = torch._inductor.aoti_load_package(str(pt2_path))
        for rows in (1, 3):
          base = torch.arange(
              rows * 8, dtype=torch.float32, device=device
          ).reshape(rows, 8)
          x_view = base[:, ::2]
          self.assertFalse(x_view.is_contiguous())
          orig_even = base.cpu().clone()[:, ::2]
          orig_odd = base.cpu().clone()[:, 1::2]
          out = compiled(x_view)
          utils.assert_close(x_view.cpu(), orig_even + 2.0)
          utils.assert_close(base[:, 1::2].cpu(), orig_odd)
          utils.assert_close(out.cpu(), (orig_even + 2.0) * 3.0)

  def test_unpacked_overwrite_cleans_obsolete_bucket_artifacts(self):
    class _DynAddModel(torch.nn.Module):

      def __init__(self, delta: float):
        super().__init__()
        self._delta = delta

      def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self._delta

    device = torch.device("tpu:0")
    batch = torch.export.Dim("batch", min=1, max=8)
    sample_x = torch.randn(2, 4, device=device)
    ep_gen1 = torch.export.export(
        _DynAddModel(1.0).eval(), (sample_x,), dynamic_shapes={"x": {0: batch}}
    )
    ep_gen2 = torch.export.export(
        _DynAddModel(2.0).eval(), (sample_x,), dynamic_shapes={"x": {0: batch}}
    )
    ep_gen3 = torch.export.export(_DynAddModel(3.0).eval(), (sample_x,))

    with tempfile.TemporaryDirectory() as tmpdir:
      pkg_dir = pathlib.Path(tmpdir) / "bucket_cleanup_pkg"
      model_dir = pkg_dir / "data" / "aotinductor" / "model"

      # Gen 1: 2 buckets with embedded StableHLO.
      torch.tpu.compiler.aot_compile_and_package(
          ep_gen1,
          package_path=pkg_dir,
          options={
              "unpacked": True,
              "embed_stablehlo": True,
              "shape_buckets": [(1, 4), (3, 4)],
          },
      )
      self.assertTrue((model_dir / "model_b0.pjrt").is_file())
      self.assertTrue((model_dir / "model_b1.pjrt").is_file())
      self.assertTrue((model_dir / "model_b0.stablehlo.mlirbc").is_file())
      self.assertTrue((model_dir / "model_b1.stablehlo.mlirbc").is_file())

      # Gen 2: 1 bucket without StableHLO -> removes b1.pjrt and both mlirbc.
      torch.tpu.compiler.aot_compile_and_package(
          ep_gen2,
          package_path=pkg_dir,
          options={
              "unpacked": True,
              "embed_stablehlo": False,
              "shape_buckets": [(1, 4)],
          },
      )
      self.assertTrue((model_dir / "model_b0.pjrt").is_file())
      self.assertFalse((model_dir / "model_b1.pjrt").exists())
      self.assertEmpty(list(model_dir.glob("*.stablehlo.mlirbc")))
      if _SUPPORTS_AOTI_DIR_LOAD:
        loaded2 = torch._inductor.aoti_load_package(str(pkg_dir))
        inp1 = torch.ones(1, 4, device=device)
        utils.assert_close(loaded2(inp1).cpu(), torch.full((1, 4), 3.0))

      # Gen 3: static single executable -> removes model_b0.pjrt.
      torch.tpu.compiler.aot_compile_and_package(
          ep_gen3,
          package_path=pkg_dir,
          options={"unpacked": True},
      )
      self.assertTrue((model_dir / "model.pjrt").is_file())
      self.assertFalse((model_dir / "model_b0.pjrt").exists())
      if _SUPPORTS_AOTI_DIR_LOAD:
        loaded3 = torch._inductor.aoti_load_package(str(pkg_dir))
        inp2 = torch.ones(2, 4, device=device)
        utils.assert_close(loaded3(inp2).cpu(), torch.full((2, 4), 4.0))


if __name__ == "__main__":
  absltest.main()
