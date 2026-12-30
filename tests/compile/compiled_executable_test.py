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

"""Unit tests for the C++ `tpu_torch_compile.CompiledExecutable` handle."""

from collections.abc import Callable, Sequence
import copy
import pickle
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch._subclasses import fake_tensor
from torch.utils import _python_dispatch
from torch_tpu._internal import execution_mode
from torch_tpu._internal.compile import tpu_torch_compile
from torch_tpu._internal.utils import test_utils
from tests import seed_test_utils


class _DispatchRecorder(_python_dispatch.TorchDispatchMode):
  """Records ATen ops dispatched through PyTorch while active."""

  def __init__(self):
    super().__init__()
    self.ops: list[str] = []

  def __torch_dispatch__(self, func, types, args=(), kwargs=None):
    self.ops.append(func.overloadpacket.__name__)
    return func(*args, **(kwargs or {}))


class _CustomSequence(Sequence):
  """Minimal `Sequence` subclass (neither `list` nor `tuple`)."""

  def __init__(self, items: Sequence[Any]) -> None:
    self._items = tuple(items)

  def __getitem__(self, index: Any) -> Any:
    return self._items[index]

  def __len__(self) -> int:
    return len(self._items)


def _compile_add_one(
    shape: Sequence[int] = (2, 2),
    *,
    dtype: torch.dtype = torch.float32,
    donated_inputs: Sequence[int] = (),
    rebind_inputs: Sequence[tuple[int, int]] | None = None,
) -> tpu_torch_compile.CompiledExecutable:
  """Compiles `x -> [x + 1.0]` as a C++ `CompiledExecutable`."""
  with execution_mode.set_eager_mode(
      execution_mode.EagerMode._INTERNAL_COMPILE_FX_GRAPH
  ):
    ph = tpu_torch_compile.placeholder(list(shape), dtype)
    result = tpu_torch_compile.traverse_and_compile(
        result_tensors=[ph + 1.0],
        argument_tensors=[ph],
        donated_inputs=list(donated_inputs),
    )
  return tpu_torch_compile.make_compiled_executable(
      result.executable, rebind_inputs=rebind_inputs
  )


def _compile_rng_add(
    shape: Sequence[int] = (4, 4),
) -> tuple[tpu_torch_compile.CompiledExecutable, list[Any]]:
  """Compiles `(x, rng_in) -> [x + rand, rng_out]` with `uses_rng=True`."""
  with (
      tpu_torch_compile.ExportModeGeneratorScope(),
      execution_mode.set_eager_mode(
          execution_mode.EagerMode._INTERNAL_COMPILE_FX_GRAPH
      ),
  ):
    ph = tpu_torch_compile.placeholder(list(shape), torch.float32)
    gen = torch.tpu.default_generators[0]
    rng_in = tpu_torch_compile.get_device_state_tensor(gen)
    out = ph + torch.rand(list(shape), device="tpu", dtype=torch.float32)
    rng_out = tpu_torch_compile.get_device_state_tensor(gen)
    result = tpu_torch_compile.traverse_and_compile(
        result_tensors=[out, rng_out],
        argument_tensors=[ph, rng_in],
    )
  raw_layouts = result.executable.get_parameter_layouts()
  exe = tpu_torch_compile.make_compiled_executable(
      result.executable, uses_rng=True
  )
  return exe, raw_layouts


class CompiledExecutableTest(seed_test_utils.RepeatableTest):

  @parameterized.named_parameters(
      ("list", list),
      ("tuple", tuple),
      ("custom_sequence", _CustomSequence),
  )
  def test_call_sequence_types(self, container_fn):
    exe = _compile_add_one()
    x = torch.arange(4, dtype=torch.float32, device="tpu").reshape(2, 2)
    (out,) = exe(container_fn([x]))
    test_utils.assert_close(out.cpu(), x.cpu() + 1.0)

  def test_multiple_inputs_and_outputs(self):
    with execution_mode.set_eager_mode(
        execution_mode.EagerMode._INTERNAL_COMPILE_FX_GRAPH
    ):
      ph_a = tpu_torch_compile.placeholder([2, 3], torch.float32)
      ph_b = tpu_torch_compile.placeholder([2, 3], torch.float32)
      result = tpu_torch_compile.traverse_and_compile(
          result_tensors=[ph_a + ph_b, ph_a - ph_b],
          argument_tensors=[ph_a, ph_b],
      )
    exe = tpu_torch_compile.make_compiled_executable(result.executable)
    a = torch.full((2, 3), 5.0, device="tpu")
    b = torch.full((2, 3), 2.0, device="tpu")
    out_sum, out_diff = exe([a, b])
    test_utils.assert_close(out_sum.cpu(), torch.full((2, 3), 7.0))
    test_utils.assert_close(out_diff.cpu(), torch.full((2, 3), 3.0))

  def test_zero_inputs(self):
    with execution_mode.set_eager_mode(
        execution_mode.EagerMode._INTERNAL_COMPILE_FX_GRAPH
    ):
      out = torch.full((2, 2), 3.0, dtype=torch.float32, device="tpu")
      result = tpu_torch_compile.traverse_and_compile(
          result_tensors=[out],
          argument_tensors=[],
      )
    exe = tpu_torch_compile.make_compiled_executable(result.executable)
    (res,) = exe([])
    test_utils.assert_close(res.cpu(), torch.full((2, 2), 3.0))
    self.assertEmpty(exe.input_layouts)

  def test_input_layouts_expands_aliased_inputs(self):
    with execution_mode.set_eager_mode(
        execution_mode.EagerMode._INTERNAL_COMPILE_FX_GRAPH
    ):
      ph = tpu_torch_compile.placeholder([2, 2], torch.float32)
      result = tpu_torch_compile.traverse_and_compile(
          result_tensors=[ph + ph],
          argument_tensors=[ph, ph],
      )
    raw_layouts = result.executable.get_parameter_layouts()
    self.assertLen(raw_layouts, 1)
    self.assertIsNotNone(raw_layouts[0])
    exe = tpu_torch_compile.make_compiled_executable(result.executable)
    self.assertEqual(exe.input_layouts, [raw_layouts[0], raw_layouts[0]])

  def test_metadata_and_serialize_roundtrip(self):
    self.assertEqual(
        tpu_torch_compile.CompiledExecutable.__module__,
        "torch_tpu._internal.compile.tpu_torch_compile",
    )
    exe = _compile_add_one()
    self.assertFalse(exe.uses_rng)
    self.assertEqual(exe.rebind_inputs, [])
    self.assertIsNone(exe.subslice_origin)
    self.assertIsInstance(exe.fingerprint, str)
    self.assertNotEmpty(exe.fingerprint)
    self.assertIsInstance(exe.input_layouts, list)
    self.assertLen(exe.input_layouts, 1)

    # Distinct graphs produce distinct fingerprints.
    with execution_mode.set_eager_mode(
        execution_mode.EagerMode._INTERNAL_COMPILE_FX_GRAPH
    ):
      ph = tpu_torch_compile.placeholder([2, 2], torch.float32)
      other_result = tpu_torch_compile.traverse_and_compile(
          result_tensors=[ph * 3.0],
          argument_tensors=[ph],
      )
    other_exe = tpu_torch_compile.make_compiled_executable(
        other_result.executable
    )
    self.assertNotEqual(exe.fingerprint, other_exe.fingerprint)

    raw = exe.serialize()
    self.assertIsInstance(raw, bytes)
    self.assertNotEmpty(raw)

    reloaded = tpu_torch_compile.CompiledExecutable.deserialize(
        raw,
        uses_rng=exe.uses_rng,
        subslice_origin=exe.subslice_origin,
    )
    self.assertFalse(reloaded.uses_rng)
    self.assertEqual(reloaded.subslice_origin, exe.subslice_origin)
    self.assertEqual(reloaded.fingerprint, exe.fingerprint)
    self.assertEqual(reloaded.input_layouts, exe.input_layouts)

    x = torch.ones(2, 2, dtype=torch.float32, device="tpu")
    (out,) = reloaded([x])
    test_utils.assert_close(out.cpu(), torch.full((2, 2), 2.0))

    reloaded_with_origin = tpu_torch_compile.CompiledExecutable.deserialize(
        raw, subslice_origin=[0, 0, 0]
    )
    self.assertEqual(reloaded_with_origin.subslice_origin, [0, 0, 0])
    (out_with_origin,) = reloaded_with_origin([x])
    test_utils.assert_close(out_with_origin.cpu(), torch.full((2, 2), 2.0))

  def test_uses_rng_advances_state_and_roundtrips(self):
    exe, raw_layouts = _compile_rng_add()
    self.assertTrue(exe.uses_rng)
    # `input_layouts` strips the trailing implicit RNG state parameter.
    self.assertLen(raw_layouts, 2)
    self.assertIsNotNone(raw_layouts[0])
    self.assertEqual(exe.input_layouts, raw_layouts[:-1])

    x = torch.zeros(4, 4, dtype=torch.float32, device="tpu")
    torch.tpu.manual_seed(1234)
    (out1,) = exe([x])
    (out2,) = exe([x])
    self.assertFalse(torch.equal(out1.cpu(), out2.cpu()))

    reloaded = tpu_torch_compile.CompiledExecutable.deserialize(
        exe.serialize(), uses_rng=True
    )
    self.assertTrue(reloaded.uses_rng)
    self.assertEqual(reloaded.input_layouts, raw_layouts[:-1])

    torch.tpu.manual_seed(1234)
    (reloaded_out1,) = reloaded([x])
    (reloaded_out2,) = reloaded([x])
    test_utils.assert_close(reloaded_out1.cpu(), out1.cpu())
    test_utils.assert_close(reloaded_out2.cpu(), out2.cpu())

  def test_uses_rng_with_aliased_user_inputs(self):
    with (
        tpu_torch_compile.ExportModeGeneratorScope(),
        execution_mode.set_eager_mode(
            execution_mode.EagerMode._INTERNAL_COMPILE_FX_GRAPH
        ),
    ):
      ph = tpu_torch_compile.placeholder([4, 4], torch.float32)
      gen = torch.tpu.default_generators[0]
      rng_in = tpu_torch_compile.get_device_state_tensor(gen)
      out = ph + ph + torch.rand([4, 4], device="tpu", dtype=torch.float32)
      rng_out = tpu_torch_compile.get_device_state_tensor(gen)
      result = tpu_torch_compile.traverse_and_compile(
          result_tensors=[out, rng_out],
          argument_tensors=[ph, ph, rng_in],
      )
    raw_layouts = result.executable.get_parameter_layouts()
    self.assertLen(raw_layouts, 2)
    self.assertIsNotNone(raw_layouts[0])
    exe = tpu_torch_compile.make_compiled_executable(
        result.executable, uses_rng=True
    )
    self.assertTrue(exe.uses_rng)
    # `input_layouts` expands the two aliased user inputs and drops the
    # trailing implicit RNG state parameter.
    self.assertEqual(exe.input_layouts, [raw_layouts[0], raw_layouts[0]])

    x = torch.ones(4, 4, dtype=torch.float32, device="tpu")
    torch.tpu.manual_seed(4321)
    (out1,) = exe([x, x])
    (out2,) = exe([x, x])
    self.assertFalse(torch.equal(out1.cpu(), out2.cpu()))
    self.assertTrue(torch.all(out1.cpu() >= 2.0).item())
    self.assertTrue(torch.all(out1.cpu() <= 3.0).item())

  def test_rebind_inputs_executes_without_dispatch_and_roundtrips(self):
    with execution_mode.set_eager_mode(
        execution_mode.EagerMode._INTERNAL_COMPILE_FX_GRAPH
    ):
      x = tpu_torch_compile.placeholder([2, 3], torch.float32)
      s0 = tpu_torch_compile.placeholder([2, 3], torch.float32)
      s1 = tpu_torch_compile.placeholder([2, 3], torch.float32)
      new_s0 = s0 + x
      new_s1 = s1 + new_s0
      out = new_s0 + new_s1
      result = tpu_torch_compile.traverse_and_compile(
          result_tensors=[out, new_s0, new_s1],
          argument_tensors=[x, s0, s1],
          donated_inputs=[1, 2],
      )
    exe = tpu_torch_compile.make_compiled_executable(
        result.executable, rebind_inputs=[(1, 1), (2, 2)]
    )
    self.assertEqual(exe.rebind_inputs, [(1, 1), (2, 2)])

    x_live = torch.ones(2, 3, device="tpu")
    s0_live = torch.full((2, 3), 2.0, device="tpu")
    s1_live = torch.full((2, 3), 5.0, device="tpu")
    s0_view = s0_live[1:]
    v0_before = s0_live._version
    v1_before = s1_live._version
    _ = (x_live.cpu(), s0_live.cpu(), s1_live.cpu())

    for step in range(1, 3):
      with _DispatchRecorder() as recorder:
        outputs = exe([x_live, s0_live, s1_live])
      self.assertEmpty(recorder.ops)
      self.assertLen(outputs, 1)
      expected_s0 = torch.full((2, 3), 2.0 + step)
      expected_s1 = torch.full(
          (2, 3), 5.0 + sum(2.0 + k for k in range(1, step + 1))
      )
      test_utils.assert_close(s0_live.cpu(), expected_s0)
      test_utils.assert_close(s1_live.cpu(), expected_s1)
      test_utils.assert_close(outputs[0].cpu(), expected_s0 + expected_s1)
      # Pre-existing views sharing storage must observe the rebound buffer.
      test_utils.assert_close(s0_view.cpu(), expected_s0[1:])

    self.assertGreater(s0_live._version, v0_before)
    self.assertGreater(s1_live._version, v1_before)

    reloaded = tpu_torch_compile.CompiledExecutable.deserialize(
        exe.serialize(), rebind_inputs=exe.rebind_inputs
    )
    self.assertEqual(reloaded.rebind_inputs, [(1, 1), (2, 2)])
    with _DispatchRecorder() as recorder:
      outputs = reloaded([x_live, s0_live, s1_live])
    self.assertEmpty(recorder.ops)
    self.assertLen(outputs, 1)
    test_utils.assert_close(s0_live.cpu(), torch.full((2, 3), 5.0))
    test_utils.assert_close(s1_live.cpu(), torch.full((2, 3), 17.0))
    test_utils.assert_close(outputs[0].cpu(), torch.full((2, 3), 22.0))

  def test_rebind_inside_inference_mode_preserves_flag_without_dispatch(self):
    exe = _compile_add_one([4], donated_inputs=(0,), rebind_inputs=[(0, 0)])

    # Non-inference live tensor rebound while inside inference_mode: fast path
    # swaps the storage slot without flipping is_inference().
    live = torch.zeros(4, device="tpu")
    _ = live.cpu()
    with torch.inference_mode():
      with _DispatchRecorder() as recorder:
        outputs = exe([live])
    self.assertEmpty(recorder.ops)
    self.assertEmpty(outputs)
    self.assertFalse(live.is_inference())
    test_utils.assert_close(live.cpu(), torch.ones(4))

    # Inference tensor rebound while inside inference_mode also takes fast path.
    with torch.inference_mode():
      inf = torch.zeros(4, device="tpu")
      _ = inf.cpu()
      with _DispatchRecorder() as recorder:
        outputs = exe([inf])
    self.assertEmpty(recorder.ops)
    self.assertEmpty(outputs)
    self.assertTrue(inf.is_inference())
    test_utils.assert_close(inf.cpu(), torch.ones(4))

    # Mutating an inference tensor outside inference_mode fails before
    # execution/donation, leaving the tensor intact and readable.
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=inference-mode guard
        RuntimeError, "cannot rebind inference tensor outside InferenceMode"
    ):
      exe([inf])
    test_utils.assert_close(inf.cpu(), torch.ones(4))

  @parameterized.named_parameters(
      ("clone", lambda t: t.clone()),
      ("lazy_clone", torch._lazy_clone),
  )
  def test_rebind_shared_and_cow_buffers_keep_clones_intact(
      self, make_clone: Callable[[torch.Tensor], torch.Tensor]
  ):
    exe = _compile_add_one([4], donated_inputs=(0,), rebind_inputs=[(0, 0)])
    x = torch.arange(4, dtype=torch.float32, device="tpu")
    orig = x.cpu().clone()
    clone = make_clone(x)

    outputs = exe([x])
    self.assertEmpty(outputs)
    test_utils.assert_close(x.cpu(), orig + 1.0)
    test_utils.assert_close(clone.cpu(), orig)

  def test_rebind_shared_output_index_and_aliased_inputs(self):
    # Two inputs rebound to the same output index.
    with execution_mode.set_eager_mode(
        execution_mode.EagerMode._INTERNAL_COMPILE_FX_GRAPH
    ):
      a = tpu_torch_compile.placeholder([4], torch.float32)
      b = tpu_torch_compile.placeholder([4], torch.float32)
      s = a + b
      res = tpu_torch_compile.traverse_and_compile([s], [a, b])
    exe_shared = tpu_torch_compile.make_compiled_executable(
        res.executable, rebind_inputs=[(0, 0), (1, 0)]
    )
    a_live = torch.ones(4, device="tpu")
    b_live = torch.full((4,), 2.0, device="tpu")
    outputs = exe_shared([a_live, b_live])
    self.assertEmpty(outputs)
    test_utils.assert_close(a_live.cpu(), torch.full((4,), 3.0))
    test_utils.assert_close(b_live.cpu(), torch.full((4,), 3.0))

    # Same full-storage tensor passed for two rebound inputs preserves
    # `rebind_inputs` order (later entry wins) and suppresses donation.
    with execution_mode.set_eager_mode(
        execution_mode.EagerMode._INTERNAL_COMPILE_FX_GRAPH
    ):
      p0 = tpu_torch_compile.placeholder([4], torch.float32)
      p1 = tpu_torch_compile.placeholder([4], torch.float32)
      res_alias = tpu_torch_compile.traverse_and_compile(
          [p0 + 10.0, p1 + 20.0], [p0, p1], donated_inputs=[0, 1]
      )
    exe_alias = tpu_torch_compile.make_compiled_executable(
        res_alias.executable, rebind_inputs=[(0, 0), (1, 1)]
    )
    x = torch.zeros(4, device="tpu")
    outputs = exe_alias([x, x])
    self.assertEmpty(outputs)
    test_utils.assert_close(x.cpu(), torch.full((4,), 20.0))

    # Pre-execution validation failure on a view must not donate/corrupt the
    # backing buffer.
    exe_donated = _compile_add_one(
        [4], donated_inputs=(0,), rebind_inputs=[(0, 0)]
    )
    base = torch.arange(6, dtype=torch.float32, device="tpu")
    for view in (base[2:], base[:4]):
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=verify buffer intact
          RuntimeError, "full-storage base tensor"
      ):
        exe_donated([view])
      test_utils.assert_close(base.cpu(), torch.arange(6, dtype=torch.float32))

  def test_rebind_inputs_with_uses_rng(self):
    with (
        tpu_torch_compile.ExportModeGeneratorScope(),
        execution_mode.set_eager_mode(
            execution_mode.EagerMode._INTERNAL_COMPILE_FX_GRAPH
        ),
    ):
      state = tpu_torch_compile.placeholder([4], torch.float32)
      gen = torch.tpu.default_generators[0]
      rng_in = tpu_torch_compile.get_device_state_tensor(gen)
      r = torch.rand([4], device="tpu", dtype=torch.float32)
      new_state = state + r
      rng_out = tpu_torch_compile.get_device_state_tensor(gen)
      result = tpu_torch_compile.traverse_and_compile(
          result_tensors=[r, new_state, rng_out],
          argument_tensors=[state, rng_in],
          donated_inputs=[0],
      )
    exe = tpu_torch_compile.make_compiled_executable(
        result.executable, uses_rng=True, rebind_inputs=[(0, 1)]
    )
    self.assertTrue(exe.uses_rng)
    self.assertEqual(exe.rebind_inputs, [(0, 1)])

    state_a = torch.zeros(4, device="tpu")
    _ = state_a.cpu()
    torch.tpu.manual_seed(9876)
    with _DispatchRecorder() as recorder:
      (r1,) = exe([state_a])
      (r2,) = exe([state_a])
    self.assertEmpty(recorder.ops)
    self.assertFalse(torch.equal(r1.cpu(), r2.cpu()))
    test_utils.assert_close(state_a.cpu(), r1.cpu() + r2.cpu())

  def test_deepcopy_returns_self(self):
    exe = _compile_add_one()
    self.assertIs(copy.deepcopy(exe), exe)

  def test_not_picklable_or_directly_constructible(self):
    exe = _compile_add_one()
    with self.assertRaises(TypeError):  # ASSERT_RAISES_OK=Python pickle error
      pickle.dumps(exe)
    with self.assertRaises(TypeError):  # ASSERT_RAISES_OK=pybind11 ctor guard
      tpu_torch_compile.CompiledExecutable()  # pytype: disable=not-instantiable

  def test_rejects_cpu_and_fake_tensor_inputs(self):
    exe = _compile_add_one()
    cpu_tensor = torch.ones(2, 2)
    tpu_tensor = torch.ones(2, 2, device="tpu")
    with fake_tensor.FakeTensorMode() as fake_mode:
      fake_tpu_tensor = fake_mode.from_tensor(tpu_tensor)
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=TorchTPU NullDataPtrFakeTensorError
        NotImplementedError, "FakeTensor"
    ):
      exe([fake_tpu_tensor])
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=device validation
        RuntimeError, "PrivateUse1|TPU|tpu"
    ):
      exe([cpu_tensor])


if __name__ == "__main__":
  absltest.main()
