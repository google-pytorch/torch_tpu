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

import math
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch._subclasses import fake_tensor
from torch_tpu._internal import execution_mode
from torch_tpu._internal.compile import tpu_torch_compile
from torch_tpu._internal.device import _device_ops_backend
from torch_tpu._internal.device_utils import annotations as layout_annotations
from torch_tpu._internal.utils import annotations
from torch_tpu._internal.utils import test_utils as utils
from tests import seed_test_utils


def setUpModule():
  # Test internal torch.tpu RNG APIs that PyTorch uses, e.g. in
  # `torch.utils.checkpoint`.
  annotations._internal_apis_allowed_for_testing = True  # pylint: disable=protected-access


class RngTest(seed_test_utils.RepeatableTest):

  def test_get_rng_state_raises_when_internal_apis_disallowed(self):
    if annotations.get_torch_version() < (2, 14):
      self.skipTest(
          "torch.accelerator.random.get_rng_state requires PyTorch 2.14+."
      )
    expected_message = (
        "get_rng_state is internal to TorchTPU and can only be called by"
        " the PyTorch framework (torch and torch_tpu). Use"
        " torch.accelerator.random.get_rng_state instead."
    )
    with mock.patch.object(
        annotations, "_internal_apis_allowed_for_testing", False
    ):
      with self.assertRaises(  # ASSERT_RAISES_OK=Python API guard check
          RuntimeError
      ) as cm:
        torch.tpu.get_rng_state(torch.device("tpu"))
      self.assertEqual(str(cm.exception), expected_message)

  def test_get_rng_state_metadata(self):
    device = torch.device("tpu")
    state = torch.tpu.get_rng_state(device)
    self.assertEqual(state.device.type, "cpu")
    self.assertEqual(state.dtype, torch.uint8)
    self.assertEqual(state.shape, (16,))

  def test_set_rng_state(self):
    device = torch.device("tpu")
    initial_state = torch.tpu.get_rng_state(device)

    # Change the state by generating some random numbers.
    torch.randn(10, device=device)
    new_state = torch.tpu.get_rng_state(device)
    self.assertFalse(torch.equal(initial_state, new_state))

    # Restore the initial state and verify.
    torch.tpu.set_rng_state(initial_state, device)
    restored_state = torch.tpu.get_rng_state(device)
    self.assertTrue(torch.equal(initial_state, restored_state))

  def test_get_set_rng_state_in_torch_compile(self):
    device = torch.device("tpu")

    def fn(x):
      y = x + 1
      saved = torch.tpu.get_rng_state(device)
      first = y + torch.randn_like(y)
      torch.tpu.set_rng_state(saved, device)
      second = y + torch.randn_like(y)
      return first, second

    x = torch.zeros(16, device=device)
    explanation = torch._dynamo.explain(fn)(x)
    self.assertLen(explanation.break_reasons, 2)
    self.assertIn("torch.compiler.disable", str(explanation.break_reasons[0]))
    self.assertIn("get_rng_state", str(explanation.break_reasons[0]))
    self.assertIn("torch.compiler.disable", str(explanation.break_reasons[1]))
    self.assertIn("set_rng_state", str(explanation.break_reasons[1]))

    cnt = torch._dynamo.testing.CompileCounterWithBackend("tpu")
    first, second = torch.compile(fn, backend=cnt)(x)
    self.assertEqual(cnt.frame_count, 3)
    self.assertTrue(torch.equal(first, second))

  def test_manual_seed(self):
    device = torch.device("tpu")
    torch.tpu.manual_seed_all(42)
    state1 = torch.tpu.get_rng_state(device)

    torch.tpu.manual_seed_all(42)
    state2 = torch.tpu.get_rng_state(device)
    self.assertTrue(torch.equal(state1, state2))

    torch.tpu.manual_seed_all(123)
    state3 = torch.tpu.get_rng_state(device)
    self.assertFalse(torch.equal(state1, state3))

  def test_generator_metadata(self):
    g = torch.Generator(device=torch.device("tpu"))
    g.manual_seed(42)
    state = g.get_state()
    self.assertEqual(state.device.type, "cpu")
    self.assertEqual(state.dtype, torch.uint8)
    self.assertEqual(state.shape, (16,))

  def test_generator_set_get_state(self):
    device = torch.device("tpu")
    g = torch.Generator(device=device)
    g.manual_seed(42)
    state1 = g.get_state()

    # Generating random numbers should change the state.
    torch.randn(10, generator=g, device=device)
    state2 = g.get_state()
    self.assertFalse(torch.equal(state1, state2))

    # Setting the state back should restore it.
    g.set_state(state1)
    state3 = g.get_state()
    self.assertTrue(torch.equal(state1, state3))

  def test_generator_manual_seed(self):
    device = torch.device("tpu")
    g = torch.Generator(device=device)

    g.manual_seed(42)
    val1 = torch.randn(10, generator=g, device=device)
    g.manual_seed(42)
    val2 = torch.randn(10, generator=g, device=device)
    self.assertTrue(torch.equal(val1, val2))

  def test_set_rng_state_error_tpu(self):
    device = torch.device("tpu")
    state = torch.tpu.get_rng_state(device).to(device)
    with self.assertRaisesRegex(
        RuntimeError,
        r"set_rng_state\(\): expected rng state to be a CPU ByteTensor",
    ):
      torch.tpu.set_rng_state(state, device)

  def test_generator_set_state_error_tpu(self):
    device = torch.device("tpu")
    g = torch.Generator(device=device)
    state = g.get_state().to(device)
    with self.assertRaisesRegex(
        RuntimeError,
        r"set_state\(\): expected rng state to be a CPU ByteTensor",
    ):
      g.set_state(state)

  def test_get_rng_state_in_fake_tensor_mode(self):
    device = torch.device("tpu")
    with fake_tensor.FakeTensorMode(allow_non_fake_inputs=False):
      state = torch.tpu.get_rng_state(device)
      self.assertEqual(state.dtype, torch.uint8)
      self.assertEqual(state.shape, (16,))

  def test_generator_get_state_in_fake_tensor_mode(self):
    device = torch.device("tpu")
    with fake_tensor.FakeTensorMode(allow_non_fake_inputs=False):
      g = torch.Generator(device=device)
      g.manual_seed(42)
      state = g.get_state()
      self.assertEqual(state.dtype, torch.uint8)
      self.assertEqual(state.shape, (16,))

  def test_generator_clone_in_fake_tensor_mode(self):
    device = torch.device("tpu")
    with fake_tensor.FakeTensorMode(allow_non_fake_inputs=False):
      g = torch.Generator(device=device)
      g.manual_seed(42)
      g2 = g.clone_state()
      state = g2.get_state()
      self.assertEqual(state.dtype, torch.uint8)
      self.assertEqual(state.shape, (16,))

  def test_generator_set_state_in_fake_tensor_mode(self):
    device = torch.device("tpu")
    g = torch.Generator(device=device)
    g.manual_seed(42)
    state = g.get_state()
    with fake_tensor.FakeTensorMode(allow_non_fake_inputs=False):
      g.set_state(state)
      state2 = g.get_state()
      self.assertEqual(state2.dtype, torch.uint8)
      self.assertEqual(state2.shape, (16,))

  def test_generator_set_state_unaligned_slice_and_layout_context(self):
    device = torch.device("tpu")
    g = torch.Generator(device=device)
    g.manual_seed(42)
    g.set_offset(128)
    state = g.get_state()

    # Slice starting at byte offset 1 is contiguous but not 8-byte aligned.
    padded = torch.zeros(17, dtype=torch.uint8)
    padded[1:].copy_(state)
    unaligned_state = padded[1:]

    # Setting state, seeding, or constructing a generator inside a 2D
    # LayoutContext must ignore the ambient layout for the internal 1D RNG state
    # tensor.
    col_major_2d = layout_annotations.TpuLayout(minor_to_major=[0, 1])
    with layout_annotations.LayoutContext(col_major_2d):
      g2 = torch.Generator(device=device)
      g2.manual_seed(7)
      g2.set_state(unaligned_state)
    self.assertEqual(g2.initial_seed(), 42)
    self.assertEqual(g2.get_offset(), 128)
    self.assertTrue(torch.equal(g2.get_state(), state))

  def test_generator_created_and_cloned_in_inference_mode(self):
    device = torch.device("tpu")
    with torch.inference_mode():
      g = torch.Generator(device=device)
      g.manual_seed(42)
      g_clone = g.clone_state()

    self.assertFalse(
        tpu_torch_compile.get_device_state_tensor(g).is_inference()
    )
    self.assertFalse(
        tpu_torch_compile.get_device_state_tensor(g_clone).is_inference()
    )
    a = torch.randn(8, device=device, generator=g)
    b = torch.randn(8, device=device, generator=g_clone)
    utils.assert_close(a.cpu(), b.cpu())
    g.manual_seed(99)
    g_clone.manual_seed(99)
    self.assertEqual(g.initial_seed(), 99)
    self.assertEqual(g_clone.initial_seed(), 99)

  def test_generator_graphsafe_get_set_state(self):
    device = torch.device("tpu")
    g = torch.Generator(device=device)
    g.manual_seed(42)

    g2 = g.graphsafe_get_state()

    # Generating random numbers with g should change the state of both g and g2.
    torch.randn(10, generator=g, device=device)

    # Since g2 shares the state intrusive pointer, its state matches g's new
    # state.
    self.assertTrue(torch.equal(g.get_state(), g2.get_state()))

    # Now set the state of g to another generator's state
    g3 = torch.Generator(device=device)
    g3.manual_seed(123)

    g.graphsafe_set_state(g3)

    # g's state is now changed to g3's state
    self.assertTrue(torch.equal(g.get_state(), g3.get_state()))

  def test_generator_graphsafe_get_state_in_fake_tensor_mode(self):
    device = torch.device("tpu")
    with fake_tensor.FakeTensorMode(allow_non_fake_inputs=False):
      g = torch.Generator(device=device)
      g.manual_seed(42)
      g2 = g.graphsafe_get_state()
      self.assertIsNotNone(g2)

  def test_default_generators_is_tuple(self):
    self.assertIsInstance(torch.tpu.default_generators, tuple)
    self.assertGreater(torch.accelerator.device_count(), 0)
    # Generators exist only for addressable devices, which can be fewer than
    # the visible ones.
    self.assertLen(
        torch.tpu.default_generators,
        _device_ops_backend.get_addressable_device_count(),
    )
    self.assertIsInstance(torch.tpu.default_generators[0], torch.Generator)

  @parameterized.named_parameters(
      dict(
          testcase_name="inference_mode",
          p=0.5,
          train=False,
          advances=False,
      ),
      dict(
          testcase_name="p_zero",
          p=0.0,
          train=True,
          advances=False,
      ),
      dict(
          testcase_name="p_one",
          p=1.0,
          train=True,
          advances=False,
      ),
      dict(
          testcase_name="training_mode",
          p=0.5,
          train=True,
          advances=True,
      ),
  )
  def test_dropout_rng_advances(self, p, train, advances):
    device = torch.accelerator.current_accelerator()
    x = torch.ones(10, device=device)
    initial_state = torch.tpu.get_rng_state(device)

    out, _ = torch.native_dropout(x, p=p, train=train)
    out.cpu()

    new_state = torch.tpu.get_rng_state(device)
    if advances:
      self.assertFalse(torch.equal(initial_state, new_state))
    else:
      self.assertTrue(torch.equal(initial_state, new_state))

  @parameterized.named_parameters(
      dict(testcase_name="float32", dtype=torch.float32),
      dict(testcase_name="bfloat16", dtype=torch.bfloat16),
      dict(testcase_name="complex64", dtype=torch.complex64),
  )
  def test_normal_distinct_mean_std_reuses_single_compilation(
      self, dtype: torch.dtype
  ):
    device = torch.device("tpu")
    torch.manual_seed(0)
    buf = torch.empty(4096, dtype=dtype, device=device)
    params = [(0.0, 0.5), (0.0, 1.5), (2.0, 0.25), (-1.5, 2.0), (5.0, 0.0)]
    buf.normal_(mean=params[0][0], std=params[0][1])
    samples = [buf.cpu()]
    torch.accelerator.synchronize()

    with utils.count_tpu_compilations(clear_cache=False) as compilations:
      for mean, std in params[1:]:
        buf.normal_(mean=mean, std=std)
        samples.append(buf.cpu())

    for (mean, std), sample in zip(params, samples, strict=True):
      if std == 0.0:
        expected_val = complex(mean, mean) if dtype.is_complex else mean
        self.assertTrue(
            torch.equal(sample, torch.full((4096,), expected_val, dtype=dtype))
        )
      elif dtype.is_complex:
        real_imag = torch.view_as_real(sample).float()
        expected_std = std / math.sqrt(2.0)
        self.assertAlmostEqual(
            real_imag.mean().item(), mean, delta=max(0.05, 0.1 * expected_std)
        )
        self.assertAlmostEqual(
            real_imag.std().item(), expected_std, delta=0.15 * expected_std
        )
      else:
        vals = sample.float()
        self.assertAlmostEqual(
            vals.mean().item(), mean, delta=max(0.05, 0.1 * std)
        )
        self.assertAlmostEqual(vals.std().item(), std, delta=0.15 * std)
    self.assertEqual(compilations.count, 0)

  @parameterized.named_parameters(
      dict(
          testcase_name="float_tensor",
          scalar_arg="mean",
          use_out=False,
          out_dtype=torch.float32,
      ),
      dict(
          testcase_name="float_tensor_out",
          scalar_arg="mean",
          use_out=True,
          out_dtype=torch.float32,
      ),
      dict(
          testcase_name="float_tensor_out_complex",
          scalar_arg="mean",
          use_out=True,
          out_dtype=torch.complex64,
      ),
      dict(
          testcase_name="tensor_float",
          scalar_arg="std",
          use_out=False,
          out_dtype=torch.float32,
      ),
      dict(
          testcase_name="tensor_float_out",
          scalar_arg="std",
          use_out=True,
          out_dtype=torch.float32,
      ),
  )
  def test_normal_scalar_overloads_reuse_single_compilation(
      self, scalar_arg: str, use_out: bool, out_dtype: torch.dtype
  ):
    device = torch.device("tpu")
    torch.manual_seed(0)
    shape = (4096,)
    out = (
        torch.empty(shape, dtype=out_dtype, device=device) if use_out else None
    )

    if scalar_arg == "mean":
      std_val = 0.0 if out_dtype.is_complex else 0.5
      tensor_arg = torch.full(
          shape, std_val, dtype=torch.float32, device=device
      )
      scalars = [1.0, 2.5, -3.0, 5.0]
    else:
      tensor_arg = torch.full(shape, 1.0, dtype=torch.float32, device=device)
      scalars = [0.5, 1.5, 0.25, 0.0]

    def run(val: float) -> torch.Tensor:
      args = (val, tensor_arg) if scalar_arg == "mean" else (tensor_arg, val)
      if out is not None:
        torch.normal(*args, out=out)
        return out.cpu()
      return torch.normal(*args).cpu()

    samples = [run(scalars[0])]
    torch.accelerator.synchronize()

    with utils.count_tpu_compilations(clear_cache=False) as compilations:
      for val in scalars[1:]:
        samples.append(run(val))

    for val, sample in zip(scalars, samples, strict=True):
      if out_dtype.is_complex:
        self.assertTrue(
            torch.equal(
                sample, torch.full(shape, complex(val, 0.0), dtype=out_dtype)
            )
        )
      elif scalar_arg == "mean":
        self.assertAlmostEqual(sample.mean().item(), val, delta=0.1)
        self.assertAlmostEqual(sample.std().item(), 0.5, delta=0.1)
      elif val == 0.0:
        self.assertTrue(torch.equal(sample, torch.full(shape, 1.0)))
      else:
        self.assertAlmostEqual(
            sample.mean().item(), 1.0, delta=max(0.05, 0.1 * val)
        )
        self.assertAlmostEqual(sample.std().item(), val, delta=0.15 * val)
    self.assertEqual(compilations.count, 0)

  @parameterized.named_parameters(
      dict(testcase_name="float32", dtype=torch.float32),
      dict(testcase_name="bfloat16", dtype=torch.bfloat16),
      dict(testcase_name="complex64", dtype=torch.complex64),
  )
  def test_normal_zero_std_special_values_and_compile(self, dtype: torch.dtype):
    device = torch.device("tpu")

    zero = torch.empty(8, dtype=dtype, device=device).normal_(0.0, 0.0).cpu()
    self.assertTrue(torch.equal(zero, torch.zeros(8, dtype=dtype)))

    inf_t = (
        torch.empty(8, dtype=dtype, device=device)
        .normal_(float("inf"), 0.0)
        .cpu()
    )
    if dtype.is_complex:
      self.assertTrue(torch.isposinf(inf_t.real).all())
      self.assertTrue(torch.isposinf(inf_t.imag).all())
    else:
      self.assertTrue(torch.isposinf(inf_t).all())

    nan_t = (
        torch.empty(8, dtype=dtype, device=device)
        .normal_(float("nan"), 0.0)
        .cpu()
    )
    self.assertTrue(torch.isnan(nan_t).all())

    compiled_inplace = torch.compile(
        lambda t: t.normal_(3.0, 0.0), backend="tpu", fullgraph=True
    )
    out = compiled_inplace(torch.empty(8, dtype=dtype, device=device)).cpu()
    expected_val = complex(3.0, 3.0) if dtype.is_complex else 3.0
    self.assertTrue(
        torch.equal(out, torch.full((8,), expected_val, dtype=dtype))
    )

  def test_normal_empty_and_partial_view_inplace(self):
    device = torch.device("tpu")

    empty = torch.empty(0, dtype=torch.float32, device=device).normal_(1.0, 2.0)
    self.assertEqual(empty.shape, (0,))

    # Materialize base first so write-back buffer donation is exercised.
    base = torch.zeros(16, dtype=torch.float32, device=device)
    _ = base.cpu()
    base[4:12].normal_(5.0, 0.0)
    base_cpu = base.cpu()
    self.assertTrue(torch.equal(base_cpu[:4], torch.zeros(4)))
    self.assertTrue(torch.equal(base_cpu[4:12], torch.full((8,), 5.0)))
    self.assertTrue(torch.equal(base_cpu[12:], torch.zeros(4)))

  def test_export_mode_generator_scope(self):
    outer_gen = _device_ops_backend.make_export_mode_placeholder_generator(0)
    inner_gen = _device_ops_backend.make_export_mode_placeholder_generator(0)
    outer_ptr = tpu_torch_compile.get_device_state_tensor(outer_gen).data_ptr()
    inner_ptr = tpu_torch_compile.get_device_state_tensor(inner_gen).data_ptr()

    try:
      with execution_mode.set_eager_mode(
          execution_mode.EagerMode._INTERNAL_COMPILE_FX_GRAPH  # pylint: disable=protected-access
      ):
        # Empty entry clears any override installed inside the scope on exit.
        with tpu_torch_compile.ExportModeGeneratorScope():
          tpu_torch_compile.set_export_mode_default_device_generator(
              inner_gen, 0
          )
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=validation
            RuntimeError, "expected export mode default generator to be set"
        ):
          _ = _device_ops_backend.get_default_generator(0)

        # Nested scopes clear on entry and restore each outer level on normal
        # exit and on exception exit.
        tpu_torch_compile.set_export_mode_default_device_generator(outer_gen, 0)
        with tpu_torch_compile.ExportModeGeneratorScope():
          with self.assertRaisesRegex(  # ASSERT_RAISES_OK=validation
              RuntimeError, "expected export mode default generator to be set"
          ):
            _ = _device_ops_backend.get_default_generator(0)
          tpu_torch_compile.set_export_mode_default_device_generator(
              inner_gen, 0
          )

          with self.assertRaisesRegex(  # ASSERT_RAISES_OK=validation
              ValueError, "boom"
          ):
            with tpu_torch_compile.ExportModeGeneratorScope():
              with self.assertRaisesRegex(  # ASSERT_RAISES_OK=validation
                  RuntimeError,
                  "expected export mode default generator to be set",
              ):
                _ = _device_ops_backend.get_default_generator(0)
              raise ValueError("boom")

          self.assertEqual(
              tpu_torch_compile.get_device_state_tensor(
                  _device_ops_backend.get_default_generator(0)
              ).data_ptr(),
              inner_ptr,
          )

        self.assertEqual(
            tpu_torch_compile.get_device_state_tensor(
                _device_ops_backend.get_default_generator(0)
            ).data_ptr(),
            outer_ptr,
        )
    finally:
      tpu_torch_compile.clear_export_mode_default_device_generators()


if __name__ == "__main__":
  absltest.main()
