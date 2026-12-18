# Copyright 2025 Google LLC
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

"""Unit tests for C++ FxOutputReconstructor."""

import collections
from collections.abc import Callable, Sequence
import pickle
import textwrap

from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch.utils import _pytree as pytree
import torch_tpu._internal.compile.tpu_torch_compile as tpu_torch_compile
from torch_tpu._internal.export import export as torch_tpu_export
from tests import seed_test_utils


def _compile_double_executable(shape: Sequence[int]):
  """Compiles a PJRT executable computing `2 * x` for a float32 `shape`."""
  tensor_type = f"tensor<{'x'.join(map(str, shape))}xf32>"
  module = tpu_torch_compile.parse_mlir_text(f"""
module {{
  func.func @main(%arg0: {tensor_type}) -> {tensor_type} {{
    %two = stablehlo.constant dense<2.0> : {tensor_type}
    %0 = stablehlo.multiply %arg0, %two : {tensor_type}
    return %0 : {tensor_type}
  }}
}}
""")
  return tpu_torch_compile.compile_mlir(module)


class FxOutputReconstructorTest(seed_test_utils.RepeatableTest):
  """Unit tests for C++ FxOutputReconstructor verifying parity with Python."""

  def _make_layout(
      self,
      dtype=torch.float32,
      shape=(4,),
      stride=(1,),
      storage_offset=0,
  ):
    return torch_tpu_export._TensorLayout(  # pylint: disable=protected-access
        dtype=dtype,
        shape=torch.Size(shape),
        stride=stride,
        storage_offset=storage_offset,
    )

  def test_leaf_output_and_pickle(self):
    t0 = torch.tensor([1.0, 2.0, 3.0, 4.0])
    _, spec = pytree.tree_flatten(t0)
    output_map = [
        torch_tpu_export._DedupedTensorOutput(tensor_idx=0)  # pylint: disable=protected-access
    ]
    layouts = [self._make_layout()]

    reconstructor = tpu_torch_compile.FxOutputReconstructor(
        output_map, layouts, spec
    )
    # Verify pickle serialization round-trip (__reduce__).
    restored = pickle.loads(pickle.dumps(reconstructor))

    out = restored(inputs=[], deduped_outputs=[t0])
    self.assertIsInstance(out, torch.Tensor)
    self.assertTrue(torch.equal(out, t0))

  def test_flat_tuple_duplicate_cloning(self):
    t0 = torch.tensor([1.0, 2.0, 3.0, 4.0])
    _, spec = pytree.tree_flatten((t0, t0))
    output_map = [
        torch_tpu_export._DedupedTensorOutput(tensor_idx=0),  # pylint: disable=protected-access
        torch_tpu_export._DedupedTensorOutput(tensor_idx=0),  # pylint: disable=protected-access
    ]
    layouts = [self._make_layout()]

    reconstructor = tpu_torch_compile.FxOutputReconstructor(
        output_map, layouts, spec
    )
    out0, out1 = reconstructor(inputs=[], deduped_outputs=[t0])

    # First occurrence reuses t0; second occurrence must be cloned so in-place
    # mutation of one does not affect the other.
    self.assertIs(out0, t0)
    self.assertIsNot(out1, t0)
    self.assertTrue(torch.equal(out0, out1))
    out1.add_(10.0)
    self.assertFalse(torch.equal(out0, out1))

  def test_flat_list_with_none_and_passthrough(self):
    t0 = torch.tensor([1.0, 2.0, 3.0, 4.0])
    passthrough_obj = "passthrough_metadata"
    _, spec = pytree.tree_flatten([t0, None, passthrough_obj])
    output_map = [
        torch_tpu_export._DedupedTensorOutput(tensor_idx=0),  # pylint: disable=protected-access
        None,
        torch_tpu_export._NonTensorPassthrough(input_idx=1),  # pylint: disable=protected-access
    ]
    layouts = [self._make_layout()]

    reconstructor = tpu_torch_compile.FxOutputReconstructor(
        output_map, layouts, spec
    )
    out = reconstructor(
        inputs=["unused_arg0", passthrough_obj], deduped_outputs=[t0]
    )

    self.assertIsInstance(out, list)
    self.assertLen(out, 3)
    self.assertTrue(torch.equal(out[0], t0))
    self.assertIsNone(out[1])
    self.assertEqual(out[2], passthrough_obj)

  def test_general_nested_pytree(self):
    t0 = torch.tensor([1.0, 2.0, 3.0, 4.0])
    t1 = torch.tensor([5.0, 6.0, 7.0, 8.0])
    nested_structure = {
        "first": (t0, None),
        "second": [t1, t0, "meta_val"],
    }
    _, spec = pytree.tree_flatten(nested_structure)
    output_map = [
        torch_tpu_export._DedupedTensorOutput(tensor_idx=0),  # pylint: disable=protected-access
        None,
        torch_tpu_export._DedupedTensorOutput(tensor_idx=1),  # pylint: disable=protected-access
        torch_tpu_export._DedupedTensorOutput(tensor_idx=0),  # pylint: disable=protected-access
        torch_tpu_export._NonTensorPassthrough(input_idx=0),  # pylint: disable=protected-access
    ]
    layouts = [self._make_layout(), self._make_layout()]

    reconstructor = tpu_torch_compile.FxOutputReconstructor(
        output_map, layouts, spec
    )
    out = reconstructor(inputs=["meta_val"], deduped_outputs=[t0, t1])

    self.assertEqual(set(out.keys()), {"first", "second"})
    self.assertIsNone(out["first"][1])
    self.assertTrue(torch.equal(out["first"][0], t0))
    self.assertTrue(torch.equal(out["second"][0], t1))
    self.assertTrue(torch.equal(out["second"][1], t0))
    # Verify duplicate tensor in nested structure was cloned.
    self.assertIsNot(out["first"][0], out["second"][1])
    self.assertEqual(out["second"][2], "meta_val")

  def test_non_contiguous_stride_forcing_and_dynamic_bypass(self):
    base = torch.arange(6, dtype=torch.float32).reshape(3, 2).to("tpu")
    _, spec = pytree.tree_flatten(base)
    output_map = [
        torch_tpu_export._DedupedTensorOutput(tensor_idx=0)  # pylint: disable=protected-access
    ]
    # Expect a (3, 2) view with transposed non-contiguous stride (1, 3).
    expected_layout = self._make_layout(
        dtype=torch.float32, shape=(3, 2), stride=(1, 3), storage_offset=0
    )

    # Static output (is_dynamic=False): should force target strides & offset.
    static_reconstructor = tpu_torch_compile.FxOutputReconstructor(
        output_map, [expected_layout], spec, dynamic_outputs=[False]
    )
    static_out = static_reconstructor(inputs=[], deduped_outputs=[base])
    self.assertEqual(static_out.shape, torch.Size([3, 2]))
    self.assertEqual(static_out.stride(), (1, 3))
    self.assertEqual(static_out.storage_offset(), 0)

    # Dynamic output (is_dynamic=True): should bypass stride forcing.
    dynamic_reconstructor = tpu_torch_compile.FxOutputReconstructor(
        output_map, [expected_layout], spec, dynamic_outputs=[True]
    )
    dynamic_out = dynamic_reconstructor(inputs=[], deduped_outputs=[base])
    self.assertEqual(dynamic_out.shape, base.shape)
    self.assertEqual(dynamic_out.stride(), base.stride())
    self.assertEqual(dynamic_out.storage_offset(), base.storage_offset())

  def test_size_one_dimension_stride_fast_path(self):
    # Shape (1, 4, 8) where standard contiguous strides are (32, 8, 1),
    # but FX graph expects stride (8, 8, 1) along the leading size-1 dimension.
    base = torch.arange(32, dtype=torch.float32).reshape(1, 4, 8).to("tpu")
    _, spec = pytree.tree_flatten(base)
    output_map = [
        torch_tpu_export._DedupedTensorOutput(tensor_idx=0)  # pylint: disable=protected-access
    ]
    expected_layout = self._make_layout(
        dtype=torch.float32, shape=(1, 4, 8), stride=(8, 8, 1), storage_offset=0
    )
    reconstructor = tpu_torch_compile.FxOutputReconstructor(
        output_map, [expected_layout], spec, dynamic_outputs=[False]
    )
    out = reconstructor(inputs=[], deduped_outputs=[base])
    self.assertEqual(out.shape, torch.Size([1, 4, 8]))
    self.assertEqual(out.stride(), (8, 8, 1))
    self.assertEqual(out.storage_offset(), 0)
    self.assertTrue(torch.equal(out.cpu(), base.cpu()))

  @parameterized.named_parameters(
      ("cpu_trailing_zero", "cpu", lambda x: x[:, ::2][:, :0]),
      ("cpu_leading_zero", "cpu", lambda x: x[:, ::2][:0, :]),
      ("tpu_trailing_zero", "tpu", lambda x: x[:, ::2][:, :0]),
      ("tpu_leading_zero", "tpu", lambda x: x[:, ::2][:0, :]),
  )
  def test_zero_size_dimension_stride_fast_path(
      self,
      device: str,
      slice_fn,
  ):
    # Slicing every 2nd column gives shape (4, 3) with stride (6, 2); taking an
    # empty slice along dim 0 or dim 1 produces a 0-element view of shape (0, 3)
    # or (4, 0) that retains the non-standard stride (6, 2). Testing on CPU also
    # verifies that ForceStrides takes the metadata-only fast path rather than
    # falling through to TPU-only ContiguousToView.
    full = torch.empty((4, 6), dtype=torch.float32, device=device)
    expected_view = slice_fn(full)
    base = torch.empty_like(
        expected_view, memory_format=torch.contiguous_format
    )
    _, spec = pytree.tree_flatten(expected_view)
    output_map = [
        torch_tpu_export._DedupedTensorOutput(tensor_idx=0)  # pylint: disable=protected-access
    ]
    expected_layout = self._make_layout(
        dtype=expected_view.dtype,
        shape=expected_view.shape,
        stride=expected_view.stride(),
        storage_offset=expected_view.storage_offset(),
    )
    reconstructor = tpu_torch_compile.FxOutputReconstructor(
        output_map, [expected_layout], spec, dynamic_outputs=[False]
    )
    out = reconstructor(inputs=[], deduped_outputs=[base])
    self.assertEqual(out.shape, expected_view.shape)
    self.assertEqual(out.stride(), expected_view.stride())
    self.assertEqual(out.storage_offset(), 0)

  @parameterized.named_parameters(
      (
          "namedtuple",
          collections.namedtuple("Inputs", ["first", "second"])("a", "meta"),
      ),
      ("user_list", collections.UserList(["a", "meta"])),
  )
  def test_passthrough_from_non_exact_sequence(self, inputs):
    t0 = torch.tensor([1.0, 2.0, 3.0, 4.0])
    _, spec = pytree.tree_flatten([t0, "meta"])
    reconstructor = tpu_torch_compile.FxOutputReconstructor(
        [
            torch_tpu_export._DedupedTensorOutput(tensor_idx=0),  # pylint: disable=protected-access
            torch_tpu_export._NonTensorPassthrough(input_idx=1),  # pylint: disable=protected-access
        ],
        [self._make_layout()],
        spec,
    )

    out = reconstructor(inputs=inputs, deduped_outputs=[t0])

    self.assertIsInstance(out, list)
    self.assertLen(out, 2)
    self.assertIs(out[0], t0)
    self.assertEqual(out[1], "meta")

  @parameterized.named_parameters(
      (
          "namedtuple",
          collections.namedtuple("Inputs", ["x", "y"]),
      ),
      ("generator_of_views", lambda x, y: (t.detach() for t in (x, y))),
  )
  def test_compiled_runner_unpacks_non_exact_sequence_inputs(self, make_inputs):
    module = tpu_torch_compile.parse_mlir_text("""
module {
  func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> {
    return %arg0 : tensor<4xf32>
  }
}
""")
    executable = tpu_torch_compile.compile_mlir(module)
    runner = tpu_torch_compile.make_compiled_runner(executable)

    x = torch.arange(4, dtype=torch.float32, device="tpu")
    y = torch.ones(4, dtype=torch.float32, device="tpu")
    outputs = runner(make_inputs(x, y))

    self.assertLen(outputs, 1)
    self.assertTrue(torch.equal(outputs[0].cpu(), x.cpu()))

  def test_compiled_runner_without_reconstruct_fn_returns_output_list(self):
    x = torch.randn(4, 4, device="tpu")
    runner = tpu_torch_compile.make_compiled_runner(
        _compile_double_executable(x.shape)
    )

    outputs = runner([x])

    self.assertIsInstance(outputs, list)
    self.assertLen(outputs, 1)
    self.assertTrue(torch.equal(outputs[0].cpu(), (x * 2.0).cpu()))

  @parameterized.named_parameters(
      ("list", list),
      ("tuple", tuple),
      ("generic_sequence", collections.UserList),
  )
  def test_compiled_runner_does_not_unbox_single_tensor_argument(
      self,
      make_args: Callable[[Sequence[torch.Tensor]], Sequence[torch.Tensor]],
  ):
    x = torch.randn(4, 4, device="tpu")
    runner = tpu_torch_compile.make_compiled_runner(
        _compile_double_executable(x.shape)
    )

    # The sole element is a tensor argument rather than a boxed argument list,
    # so the 1-element sequence itself holds the arguments.
    (out,) = runner(make_args([x]))

    self.assertTrue(torch.equal(out.cpu(), (x * 2.0).cpu()))

  def test_compiled_runner_reconstructs_duplicate_size_one_strided_outputs(
      self,
  ):
    x = torch.randn(1, 4, 4, device="tpu")
    _, spec = pytree.tree_flatten((x, x))
    reconstructor = tpu_torch_compile.FxOutputReconstructor(
        [
            torch_tpu_export._DedupedTensorOutput(tensor_idx=0),  # pylint: disable=protected-access
            torch_tpu_export._DedupedTensorOutput(tensor_idx=0),  # pylint: disable=protected-access
        ],
        [self._make_layout(shape=(1, 4, 4), stride=(4, 4, 1))],
        spec,
    )
    runner = tpu_torch_compile.make_compiled_runner(
        _compile_double_executable(x.shape), reconstruct_fn=reconstructor
    )

    out0, out1 = runner([x])

    expected = (x * 2.0).cpu()
    for out in (out0, out1):
      self.assertEqual(out.shape, torch.Size((1, 4, 4)))
      self.assertEqual(out.stride(), (4, 4, 1))
      self.assertTrue(torch.equal(out.cpu(), expected))
    # The duplicate output must be cloned so in-place mutation of one does not
    # affect the other.
    self.assertIsNot(out0, out1)
    out1.add_(10.0)
    self.assertTrue(torch.equal(out0.cpu(), expected))

  def test_compiled_runner_fp4_packed_axis_restride_rules(self):
    # Compile a fresh PJRT identity executable for packed FP4 shape (1, 4)
    # (unpacked tensor<1x8xf4E2M1FN>).
    module = tpu_torch_compile.parse_mlir_text(textwrap.dedent("""\
        module {
          func.func @main(%arg0: tensor<1x8xf4E2M1FN>) -> tensor<1x8xf4E2M1FN> {
            return %arg0 : tensor<1x8xf4E2M1FN>
          }
        }
    """))
    executable = tpu_torch_compile.compile_mlir(module)
    x_cpu = torch.tensor([[0x12, 0x34, 0x56, 0x78]], dtype=torch.uint8).view(
        torch.float4_e2m1fn_x2
    )
    x = x_cpu.to("tpu")

    # Positive control: size-1 stride (8, 1) preserves packed dim 1 on both
    # fresh single-output and duplicate-output paths.
    _, single_spec = pytree.tree_flatten(x)
    valid_layout = self._make_layout(
        dtype=torch.float4_e2m1fn_x2, shape=(1, 4), stride=(8, 1)
    )
    valid_single_runner = tpu_torch_compile.make_compiled_runner(
        executable,
        reconstruct_fn=tpu_torch_compile.FxOutputReconstructor(
            [torch_tpu_export._DedupedTensorOutput(tensor_idx=0)],  # pylint: disable=protected-access
            [valid_layout],
            single_spec,
        ),
    )
    valid_out = valid_single_runner([x])
    self.assertEqual(valid_out.shape, torch.Size((1, 4)))
    self.assertEqual(valid_out.stride(), (8, 1))
    self.assertTrue(
        torch.equal(valid_out.cpu().view(torch.uint8), x_cpu.view(torch.uint8))
    )

    _, dup_spec = pytree.tree_flatten((x, x))
    valid_dup_runner = tpu_torch_compile.make_compiled_runner(
        executable,
        reconstruct_fn=tpu_torch_compile.FxOutputReconstructor(
            [
                torch_tpu_export._DedupedTensorOutput(tensor_idx=0),  # pylint: disable=protected-access
                torch_tpu_export._DedupedTensorOutput(tensor_idx=0),  # pylint: disable=protected-access
            ],
            [valid_layout],
            dup_spec,
        ),
    )
    dup0, dup1 = valid_dup_runner([x])
    for out in (dup0, dup1):
      self.assertEqual(out.shape, torch.Size((1, 4)))
      self.assertEqual(out.stride(), (8, 1))
      self.assertTrue(
          torch.equal(out.cpu().view(torch.uint8), x_cpu.view(torch.uint8))
      )

    # Negative case: stride (1, 1) changes packed dim from 1 to 0, so both
    # fresh single-output (movable fast path) and duplicate-output paths must
    # reject it instead of mutating TensorImpl strides in place.
    invalid_layout = self._make_layout(
        dtype=torch.float4_e2m1fn_x2, shape=(1, 4), stride=(1, 1)
    )
    invalid_single_runner = tpu_torch_compile.make_compiled_runner(
        executable,
        reconstruct_fn=tpu_torch_compile.FxOutputReconstructor(
            [torch_tpu_export._DedupedTensorOutput(tensor_idx=0)],  # pylint: disable=protected-access
            [invalid_layout],
            single_spec,
        ),
    )
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=verify FP4 packed-axis rejection
        NotImplementedError,
        r"non-contiguous or offset strided view reconstruction is not "
        r"supported for float4_e2m1fn_x2",
    ):
      invalid_single_runner([x])

    invalid_dup_runner = tpu_torch_compile.make_compiled_runner(
        executable,
        reconstruct_fn=tpu_torch_compile.FxOutputReconstructor(
            [
                torch_tpu_export._DedupedTensorOutput(tensor_idx=0),  # pylint: disable=protected-access
                torch_tpu_export._DedupedTensorOutput(tensor_idx=0),  # pylint: disable=protected-access
            ],
            [invalid_layout],
            dup_spec,
        ),
    )
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=verify FP4 packed-axis rejection
        NotImplementedError,
        r"non-contiguous or offset strided view reconstruction is not "
        r"supported for float4_e2m1fn_x2",
    ):
      invalid_dup_runner([x])

    # Safety regression: when ExpectedTensorLayout disagrees on dtype (e.g.
    # non-FP4 dtype on an FP4 output) or shape, the metadata-only fast path
    # must NOT call set_sizes_and_strides and must fall back to ForceStrides.
    mismatched_dtype_layout = self._make_layout(
        dtype=torch.float32, shape=(1, 4), stride=(1, 1)
    )
    mismatched_dtype_runner = tpu_torch_compile.make_compiled_runner(
        executable,
        reconstruct_fn=tpu_torch_compile.FxOutputReconstructor(
            [torch_tpu_export._DedupedTensorOutput(tensor_idx=0)],  # pylint: disable=protected-access
            [mismatched_dtype_layout],
            single_spec,
        ),
    )
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=verify dtype mismatch skips fast path
        NotImplementedError,
        r"non-contiguous or offset strided view reconstruction is not "
        r"supported for float4_e2m1fn_x2",
    ):
      mismatched_dtype_runner([x])

    mismatched_shape_layout = self._make_layout(
        dtype=torch.float4_e2m1fn_x2, shape=(1, 1000), stride=(2000, 1)
    )
    mismatched_shape_runner = tpu_torch_compile.make_compiled_runner(
        executable,
        reconstruct_fn=tpu_torch_compile.FxOutputReconstructor(
            [torch_tpu_export._DedupedTensorOutput(tensor_idx=0)],  # pylint: disable=protected-access
            [mismatched_shape_layout],
            single_spec,
        ),
    )
    mismatched_shape_out = mismatched_shape_runner([x])
    self.assertEqual(mismatched_shape_out.shape, torch.Size((1, 4)))
    self.assertEqual(mismatched_shape_out.stride(), (2000, 1))

    mismatched_rank_layout = self._make_layout(
        dtype=torch.float4_e2m1fn_x2, shape=(1, 1, 4), stride=(8, 8, 1)
    )
    mismatched_rank_runner = tpu_torch_compile.make_compiled_runner(
        executable,
        reconstruct_fn=tpu_torch_compile.FxOutputReconstructor(
            [torch_tpu_export._DedupedTensorOutput(tensor_idx=0)],  # pylint: disable=protected-access
            [mismatched_rank_layout],
            single_spec,
        ),
    )
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=verify shape mismatch skips set_sizes_and_strides
        RuntimeError,
        r"expected target strides to have the same number of dimensions as the"
        r" tensor, got 3 vs 2",
    ):
      mismatched_rank_runner([x])

  def test_write_back_inputs_validation_errors(self):
    t0 = torch.randn(2, 3, device="tpu")
    _, spec = pytree.tree_flatten((t0,))
    output_map = [torch_tpu_export._DedupedTensorOutput(tensor_idx=0)]  # pylint: disable=protected-access
    layouts = [self._make_layout()]

    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=verify negative output_idx
        IndexError, r"expected write-back output index >= 0, got -1"
    ):
      tpu_torch_compile.FxOutputReconstructor(
          output_map, layouts, spec, write_back_inputs=[(0, -1)]
      )

    reconstructor = tpu_torch_compile.FxOutputReconstructor(
        output_map, layouts, spec, write_back_inputs=[(0, 1)]
    )
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=verify too few outputs
        IndexError,
        r"expected the number of output tensors to be at least 2, got 1",
    ):
      reconstructor(inputs=[t0], deduped_outputs=[t0])

    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=verify non-tensor input
        RuntimeError, r"expected tensor at mutated input index 0, got str"
    ):
      reconstructor(inputs=["not_a_tensor"], deduped_outputs=[t0, t0])

    for bad_input_idx in (-1, 1):
      bad_reconstructor = tpu_torch_compile.FxOutputReconstructor(
          output_map, layouts, spec, write_back_inputs=[(bad_input_idx, 1)]
      )
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=verify input_idx bounds
          IndexError,
          rf"expected input index to be in \[0, 1\), got {bad_input_idx}",
      ):
        bad_reconstructor(inputs=[t0], deduped_outputs=[t0, t0])


if __name__ == "__main__":
  absltest.main()
