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

"""Tests that view ops return layout information that is consistent with CPU."""

from collections.abc import Callable, Sequence
import dataclasses
import gc
import time

from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch_tpu._internal import compile as compile_lib
from torch_tpu._internal import execution_mode
from torch_tpu._internal import testing as tt_testing
from torch_tpu._internal.utils import test_utils as utils
from tests import seed_test_utils

EagerMode = execution_mode.EagerMode


def setUpModule():
  # Initialize seed with the current system time
  torch.manual_seed(time.time())
  # Uncomment to set a specific seed value.
  #  torch.manual_seed(1234)
  print(f"Torch initial seed: {torch.initial_seed()}")


# TPU emulates float64 with a pair of float32 values, which can't hold every
# float64 bit pattern. These components are exactly representable that way and
# still have nonzero bits in both 32-bit halves and in the low 16 bits, so views
# of complex128 as narrower dtypes compare nonzero data.
_COMPLEX128_VALUES = (
    complex(1 + 2**-25 + 2**-40, 2 + 2**-24 + 2**-39),
    complex(3 + 2**-24 + 2**-38, 4 + 2**-23 + 2**-37),
)

# When complex64 is bitcast to float64 or complex128 on TPU v5e, XLA's DF64
# emulation splits each 64-bit float into a pair of float32 limbs. Real parts
# in [2.0, 4.0) have binary32 exponent 128 (zero low exponent bits), which
# keeps the reinterpreted float64's lower 29 mantissa bits within 23
# significant bits so every element round-trips bit-exactly in both current
# DF64 emulation and libtpu 0.0.50's BitcastI64ToF64 while keeping every byte
# nonzero.
_COMPLEX64_FOR_F64_VALUES = (
    2.13 + 2.45j,
    2.23 + 3.45j,
    2.33 + 4.56j,
    2.43 + 5.67j,
    2.53 + 6.78j,
    2.63 + 7.89j,
    2.73 + 8.91j,
    2.83 + 9.12j,
)


@dataclasses.dataclass(frozen=True)
class TensorLayout:
  """Represents the view-specific layout of a strided tensor."""

  strides: tuple[int, ...]
  dtype: torch.dtype
  # Offset is returned in terms of elements, NOT bytes.
  storage_offset: int
  storage_nbytes: int

  @classmethod
  def from_tensor(cls, tensor: torch.Tensor) -> "TensorLayout":
    """Returns the layout of a strided tensor, with validity checks."""
    shape = tensor.shape
    print(f"tensor.shape: {shape}")
    strides = tensor.stride()
    print(f"tensor.stride(): {strides}")
    if len(shape) != len(strides):
      raise ValueError(
          f"Tensor has different rank in sizes and strides: {shape} vs"
          f" {strides}"
      )

    storage_offset = tensor.storage_offset()
    print(f"tensor.storage_offset(): {storage_offset}")
    if storage_offset < 0:
      raise ValueError(f"Tensor has negative storage offset: {storage_offset}")

    # NB: "storage()"" returns a TypedStorage, which is deprecated
    # https://docs.pytorch.org/docs/stable/storage.html#legacy-typed-storage
    # untyped_storage() returns a Storage (untyped) instead.
    storage_nbytes = tensor.untyped_storage().nbytes()
    if storage_nbytes < 0:
      raise ValueError(f"Tensor has negative storage nbytes: {storage_nbytes}")

    # Check that addressable elements are within the storage's bytes boundaries.
    elements_span = storage_offset
    if not strides:
      # Scalars have one element
      elements_span += 1
    else:
      for size, stride in zip(tensor.shape, strides):
        if size < 0:
          raise ValueError(f"Tensor has negative size: {size}")
        if size == 0:
          elements_span = storage_offset
          break
        elements_span += (size - 1) * stride
    bytes_span = elements_span * tensor.dtype.itemsize
    if bytes_span > storage_nbytes:
      raise ValueError(
          "Tensor spans wider than storage bytes allow: "
          f"{bytes_span} > {storage_nbytes}"
      )

    return cls(
        strides=strides,
        dtype=tensor.dtype,
        storage_offset=storage_offset,
        storage_nbytes=storage_nbytes,
    )


# Base class with functionality for testing.
class LayoutTest(seed_test_utils.RepeatableTest):

  def setUp(self):
    super().setUp()
    tt_testing.reset_eager_state()
    self.tpu_device = torch.device("tpu")

  def _assert_same_layout(
      self, tensor_cpu: torch.Tensor, tensor_tpu: torch.Tensor
  ):
    layout_cpu = TensorLayout.from_tensor(tensor_cpu)
    print(f"layout_cpu: {layout_cpu}")
    layout_tpu = TensorLayout.from_tensor(tensor_tpu)
    print(f"layout_tpu: {layout_tpu}")
    self.assertEqual(layout_cpu.dtype, layout_tpu.dtype)
    self.assertEqual(layout_cpu.strides, layout_tpu.strides)
    self.assertEqual(layout_cpu.storage_offset, layout_tpu.storage_offset)
    self.assertEqual(layout_cpu.storage_nbytes, layout_tpu.storage_nbytes)

  def _assert_same_layout_tpu_vs_cpu(
      self, tensor_from_device: Callable[[torch.device], torch.Tensor]
  ):
    cpu_result = tensor_from_device(torch.device("cpu"))
    tpu_result = tensor_from_device(self.tpu_device)
    if isinstance(cpu_result, tuple):
      for cpu_result_i, tpu_result_i in zip(cpu_result, tpu_result):
        self._assert_same_layout(cpu_result_i, tpu_result_i)

  def _assert_same_mutation_from_base(
      self,
      base_shape: tuple[int, ...],
      view_operation: Callable[
          [torch.Tensor], torch.Tensor | Sequence[torch.Tensor]
      ],
  ):
    # Ensure every element in the base tensor is unique using arange
    numel = 1
    for dim in base_shape:
      numel *= dim
    base_cpu = (
        torch.arange(numel, dtype=torch.int32, device=torch.device("cpu"))
        .view(*base_shape)
        .clone()
    )
    base_tpu = base_cpu.to(self.tpu_device)

    view_cpu = view_operation(base_cpu)
    view_tpu = view_operation(base_tpu)

    # Mutate the base tensors in a way that still preserves element uniqueness.
    base_cpu.mul_(-1)
    base_tpu.mul_(-1)

    # Check that the layouts and values match after the mutation.
    if isinstance(view_cpu, Sequence):
      self.assertLen(view_tpu, len(view_cpu))
      for view_cpu_i, view_tpu_i in zip(view_cpu, view_tpu):
        self._assert_same_layout(view_cpu_i, view_tpu_i)
        utils.assert_close(view_tpu_i.cpu(), view_cpu_i)
    else:
      self._assert_same_layout(view_cpu, view_tpu)
      utils.assert_close(view_tpu.cpu(), view_cpu)

  def _assert_no_mutation_from_base(
      self,
      base_shape: Sequence[int],
      non_view_operation: Callable[[torch.Tensor], torch.Tensor],
  ):
    # Use zeros to easily identify if any elements are mutated
    numel = 1
    for dim in base_shape:
      numel *= dim
    base_cpu = (
        torch.zeros(numel, dtype=torch.int32, device=torch.device("cpu"))
        .view(*base_shape)
        .clone()
    )
    base_tpu = base_cpu.to(self.tpu_device)

    non_view_cpu = non_view_operation(base_cpu)
    non_view_tpu = non_view_operation(base_tpu)

    # Mutate the base tensors and check that the non-views don't change.
    base_cpu.add_(1)
    base_tpu.add_(1)

    expected = torch.zeros_like(non_view_cpu)
    utils.assert_close(non_view_cpu, expected)
    utils.assert_close(non_view_tpu.cpu(), expected)

  def _assert_same_mutation_from_view(
      self,
      base_shape: Sequence[int],
      view_operation: Callable[
          [torch.Tensor], torch.Tensor | Sequence[torch.Tensor]
      ],
  ):
    # Ensure every element in the base tensor is unique using arange
    numel = 1
    for dim in base_shape:
      numel *= dim
    base_cpu = (
        torch.arange(numel, dtype=torch.int32, device=torch.device("cpu"))
        .view(*base_shape)
        .clone()
    )
    base_tpu = base_cpu.to(self.tpu_device)

    view_cpu = view_operation(base_cpu)
    view_tpu = view_operation(base_tpu)

    # Mutate the view tensors in a way that still preserves element uniqueness.
    if isinstance(view_cpu, Sequence):
      self.assertLen(view_tpu, len(view_cpu))
      for view_cpu_i, view_tpu_i in zip(view_cpu, view_tpu):
        view_cpu_i.mul_(-1)
        view_tpu_i.mul_(-1)

    # Check that the base layouts and values match after the mutation.
    self._assert_same_layout(base_cpu, base_tpu)
    utils.assert_close(base_tpu.cpu(), base_cpu)


# Tests aten view ops t, t_, transpose.int, transpose_, permute.
# These are all implemented by stablehlo.transpose.
class TransposeTest(LayoutTest):

  def test_t(self):
    self._assert_same_layout_tpu_vs_cpu(
        lambda device: torch.randn(2, 3, device=device).t()
    )

  def test_t_mutate_base(self):
    self._assert_same_mutation_from_base(
        (2, 3),
        lambda tensor: tensor.t(),
    )

  def test_t_mutate_view(self):
    self._assert_same_mutation_from_view(
        (2, 3),
        lambda tensor: tensor.t(),
    )

  def test_t_inplace(self):
    self._assert_same_layout_tpu_vs_cpu(
        lambda device: torch.randn(2, 3, device=device).t_()
    )

  def test_transpose(self):
    self._assert_same_layout_tpu_vs_cpu(
        lambda device: torch.randn(2, 3, 4, device=device).transpose(0, 2)
    )

  def test_transpose_mutate_base(self):
    self._assert_same_mutation_from_base(
        (2, 3, 4),
        lambda tensor: tensor.transpose(0, 2),
    )

  def test_transpose_mutate_view(self):
    self._assert_same_mutation_from_view(
        (2, 3, 4),
        lambda tensor: tensor.transpose(0, 2),
    )

  def test_transpose_inplace(self):
    self._assert_same_layout_tpu_vs_cpu(
        lambda device: torch.randn(2, 3, 4, device=device).transpose_(0, 2)
    )

  def test_permute(self):
    self._assert_same_layout_tpu_vs_cpu(
        lambda device: torch.randn(2, 3, 4, 5, device=device).permute(
            3, 2, 0, 1
        )
    )

  def test_permute_mutate_base(self):
    self._assert_same_mutation_from_base(
        (2, 3, 4, 5),
        lambda tensor: tensor.permute(3, 2, 0, 1),
    )

  def test_permute_mutate_view(self):
    self._assert_same_mutation_from_view(
        (2, 3, 4, 5),
        lambda tensor: tensor.permute(3, 2, 0, 1),
    )


class DetachTest(LayoutTest):

  def test_detached_tensor(self):
    """Detaching a tensor does not change their layout."""
    tensor = torch.randn(2, 3, device=self.tpu_device)
    detached = tensor.detach()
    self._assert_same_layout(tensor, detached)

  def test_detached_tensor_no_grad(self):
    """Detached tensors have requires_grad=False."""
    x = torch.randn(3, 2, requires_grad=True, device=self.tpu_device)
    y = x.detach()
    self.assertTrue(x.requires_grad)
    self.assertFalse(y.requires_grad)

  def test_inplace_detach_no_grad(self):
    x = torch.randn(3, 2, device=self.tpu_device, requires_grad=True)
    y = x * 2.0
    self.assertTrue(y.requires_grad)
    self.assertIsNotNone(y.grad_fn)
    y.detach_()
    self.assertFalse(y.requires_grad)
    self.assertIsNone(y.grad_fn)

  def test_inplace_detach_fails_with_view(self):
    x = torch.randn(3, 2, device=self.tpu_device, requires_grad=True)
    y = x.view(-1)
    with self.assertRaises(RuntimeError) as cm:
      y.detach_()
      y.to("cpu")

    self.assertIn("Can't detach views in-place", str(cm.exception))

  def test_detached_tensor_skips_grad(self):
    """A detached tensor is not included in the backwards pass."""
    x = torch.randn(3, 2, device=self.tpu_device, requires_grad=True)
    # First check the typical case -- the gradient of x + x is 2.
    (x + x).sum().backward()
    expected_grad = torch.full_like(x, fill_value=2.0, device="cpu")
    utils.assert_close(x.grad.to("cpu"), expected_grad)

    # The gradient of x + x.detach() is 1 because the detached tensor
    # does not contribute.
    x = torch.randn(3, 2, device=self.tpu_device, requires_grad=True)
    (x + x.detach()).sum().backward()
    expected_grad = torch.full_like(x, fill_value=1.0, device="cpu")
    utils.assert_close(x.grad.to("cpu"), expected_grad)


class FlattenTest(LayoutTest):

  def test_flatten_middle_dims(self):
    self._assert_same_layout_tpu_vs_cpu(
        lambda device: torch.randn(2, 3, 4, 5, device=device).flatten(1, 2)
    )

  def test_flatten_suffix_dims(self):
    self._assert_same_layout_tpu_vs_cpu(
        lambda device: torch.randn(2, 3, 4, 5, device=device).flatten(2, 3)
    )

  def test_flatten_prefix_dims(self):
    self._assert_same_layout_tpu_vs_cpu(
        lambda device: torch.randn(2, 3, 4, 5, device=device).flatten(0, 1)
    )

  def test_flatten_all_dims(self):
    self._assert_same_layout_tpu_vs_cpu(
        lambda device: torch.randn(2, 3, 4, 5, device=device).flatten()
    )

  def test_flatten_view_mutate_base(self):
    self._assert_same_mutation_from_base(
        (2, 3, 4, 5),
        lambda tensor: tensor.flatten(),
    )

  def test_flatten_view_mutate_view(self):
    self._assert_same_mutation_from_view(
        (2, 3, 4, 5),
        lambda tensor: tensor.flatten(),
    )

  def test_flatten_with_copy(self):
    self._assert_same_layout_tpu_vs_cpu(
        lambda device: torch.randn(2, 3, 4, 5, device=device)
        .permute(1, 0, 3, 2)
        .flatten(0, 3)
    )

  def test_flatten_with_copy_no_mutation_from_base(self):
    self._assert_no_mutation_from_base(
        (2, 3, 4, 5),
        lambda tensor: tensor.permute(1, 0, 3, 2).flatten(0, 3),
    )


class ReshapeTest(LayoutTest):

  def test_reshape_tensor_to_scalar(self):
    self._assert_same_layout_tpu_vs_cpu(
        lambda device: torch.randn(1, 1, 1, 1, device=device).reshape(shape=[])
    )

  def test_reshape_as_tensor_to_scalar(self):
    def _test_fn(device):
      a = torch.randn(1, 1, 1, 1, device=device)
      b = torch.scalar_tensor(1.0, dtype=torch.float32, device=device)
      return a.reshape_as(b)

    self._assert_same_layout_tpu_vs_cpu(_test_fn)

  def test_reshape_scalar_to_tensor(self):
    self._assert_same_layout_tpu_vs_cpu(
        lambda device: torch.scalar_tensor(
            1.0, dtype=torch.float32, device=device
        ).reshape(1, 1, 1, 1)
    )

  def test_reshape_as_scalar_to_tensor(self):
    def _test_fn(device):
      a = torch.scalar_tensor(1.0, dtype=torch.float32, device=device)
      b = torch.randn(1, 1, 1, 1, device=device)
      return a.reshape_as(b)

    self._assert_same_layout_tpu_vs_cpu(_test_fn)

  def test_reshape_no_copy(self):
    self._assert_same_layout_tpu_vs_cpu(
        lambda device: torch.randn(2, 3, 4, 5, device=device).reshape(6, 20)
    )

  def test_reshape_no_copy_mutate_base(self):
    self._assert_same_mutation_from_base(
        (2, 3, 4, 5),
        lambda tensor: tensor.reshape(6, 20),
    )

  def test_reshape_no_copy_mutate_view(self):
    self._assert_same_mutation_from_view(
        (2, 3, 4, 5),
        lambda tensor: tensor.reshape(6, 20),
    )

  def test_reshape_as_no_copy(self):
    def _test_fn(device):
      a = torch.randn(2, 3, 4, 5, device=device)
      b = torch.randn(6, 20, device=device)
      return a.reshape_as(b)

    self._assert_same_layout_tpu_vs_cpu(_test_fn)

  def test_reshape_with_copy(self):
    self._assert_same_layout_tpu_vs_cpu(
        lambda device: torch.randn(2, 3, 4, 5, device=device)
        .permute(1, 0, 3, 2)
        .reshape(3, 10, 4)
    )

  def test_reshape_with_copy_no_mutation_from_base(self):
    self._assert_no_mutation_from_base(
        (2, 3, 4, 5),
        lambda tensor: tensor.permute(1, 0, 3, 2).reshape(3, 10, 4),
    )

  def test_reshape_as_with_copy(self):
    def _test_fn(device):
      a = torch.randn(2, 3, 4, 5, device=device)
      b = torch.randn(3, 10, 4, device=device)
      return a.permute(1, 0, 3, 2).reshape_as(b)

    self._assert_same_layout_tpu_vs_cpu(_test_fn)


# Specifically testing view() and view_as() here.
class ViewTest(LayoutTest):

  def test_view_tensor_to_scalar(self):
    self._assert_same_layout_tpu_vs_cpu(
        lambda device: torch.randn(
            1, 1, 1, 1, dtype=torch.float32, device=device
        ).view(size=tuple())
    )

  def test_view_as_tensor_to_scalar(self):
    def _test_fn(device):
      a = torch.randn(1, 1, 1, 1, device=device)
      b = torch.scalar_tensor(1.0, dtype=torch.float32, device=device)
      return a.view_as(b)

    self._assert_same_layout_tpu_vs_cpu(_test_fn)

  def test_view_scalar_to_tensor(self):
    self._assert_same_layout_tpu_vs_cpu(
        lambda device: torch.scalar_tensor(
            1.0, dtype=torch.float32, device=device
        ).view(1, 1, 1, 1)
    )

  def test_view_as_scalar_to_tensor(self):
    def _test_fn(device):
      a = torch.scalar_tensor(1.0, dtype=torch.float32, device=device)
      b = torch.randn(1, 1, 1, 1, device=device)
      return a.view_as(b)

    self._assert_same_layout_tpu_vs_cpu(_test_fn)

  def test_view(self):
    self._assert_same_layout_tpu_vs_cpu(
        lambda device: torch.randn(2, 3, 4, 5, device=device).view(6, 20)
    )

  def test_view_mutate_base(self):
    self._assert_same_mutation_from_base(
        (2, 3, 4, 5),
        lambda tensor: tensor.view(6, 20),
    )

  def test_view_mutate_view(self):
    self._assert_same_mutation_from_view(
        (2, 3, 4, 5),
        lambda tensor: tensor.view(6, 20),
    )

  def test_view_as(self):
    def _test_fn(device):
      a = torch.randn(2, 3, 4, 5, device=device)
      b = torch.randn(6, 20, device=device)
      return a.reshape_as(b)

    self._assert_same_layout_tpu_vs_cpu(_test_fn)


class SliceTest(LayoutTest):

  def test_slice_no_offset_or_step(self):
    self._assert_same_layout_tpu_vs_cpu(
        lambda device: torch.randn(10, device=device)[:5]
    )

  def test_slice_offset(self):
    self._assert_same_layout_tpu_vs_cpu(
        lambda device: torch.randn(10, device=device)[1:6]
    )

  def test_slice_step(self):
    self._assert_same_layout_tpu_vs_cpu(
        lambda device: torch.randn(10, device=device)[::2]
    )

  def test_slice_middle_dim(self):
    self._assert_same_layout_tpu_vs_cpu(
        lambda device: torch.randn(2, 4, 2, device=device)[:, 1:3, :]
    )

  def test_slice_no_op(self):
    self._assert_same_layout_tpu_vs_cpu(
        lambda device: torch.randn(2, 3, 4, device=device)[0:2:1, 0:3:1, 0:4:1]
    )

  def test_slice_start_equals_end(self):
    self._assert_same_layout_tpu_vs_cpu(
        lambda device: torch.randn(10, device=device)[5:5]
    )

  def test_slice_start_greater_than_end(self):
    self._assert_same_layout_tpu_vs_cpu(
        lambda device: torch.randn(10, device=device)[5:4]
    )

  def test_slice_negative_start(self):
    self._assert_same_layout_tpu_vs_cpu(
        lambda device: torch.randn(10, device=device)[-5:]
    )

  def test_slice_negative_end(self):
    self._assert_same_layout_tpu_vs_cpu(
        lambda device: torch.randn(10, device=device)[:-5]
    )

  def test_slice_negative_start_and_end(self):
    self._assert_same_layout_tpu_vs_cpu(
        lambda device: torch.randn(10, device=device)[-5:-3]
    )

  def test_slice_mutate_base(self):
    self._assert_same_mutation_from_base(
        (10, 10),
        lambda tensor: tensor[1:99, ::2],
    )

  def test_slice_mutate_view(self):
    self._assert_same_mutation_from_view(
        (10, 10),
        lambda tensor: tensor[1:99, ::2],
    )

  @parameterized.parameters(
      # The view decomposition must not turn x.view(2, 8)[:, :3] of an (8, 2)
      # tensor x into x[0:6, 0:1].view(2, 3), which has the same first and
      # last elements but strides (6, 2) instead of (8, 1).
      ((8, 2), (2, 8), (slice(None), slice(None, 3))),
      ((8, 2), (2, 8), (slice(None), slice(1, 4))),
      ((5, 2), (2, 5), (slice(None), slice(None, 2))),
      # Control: the same view of a (9, 2) tensor was already right.
      ((9, 2), (2, 9), (slice(None), slice(None, 3))),
  )
  def test_slice_after_view(self, base_shape, view_shape, index):
    base_cpu = torch.arange(
        torch.Size(base_shape).numel(), dtype=torch.float32
    ).reshape(base_shape)
    base_tpu = base_cpu.to(self.tpu_device)
    utils.assert_close(
        base_tpu.view(view_shape)[index].cpu(),
        base_cpu.view(view_shape)[index],
    )

    base_cpu.view(view_shape)[index] = -1.0
    base_tpu.view(view_shape)[index] = -1.0
    utils.assert_close(base_tpu.cpu(), base_cpu)


class SelectTest(LayoutTest, seed_test_utils.RepeatableTest):
  # Slice performs a select in cases where it changes the number of dimensions.

  def test_select_as_slice(self):
    self._assert_same_layout_tpu_vs_cpu(
        lambda device: torch.randn((10, 10), device=device)[:, 1]
    )

  def test_select_standard_case(self):
    self.do_test_select(0, 1)

  def test_select_negative_index(self):
    self.do_test_select(0, -1)

  def test_select_negative_dim(self):
    self.do_test_select(-1, 0)

  def test_select_negative_dim_index(self):
    self.do_test_select(-1, -1)

  def do_test_select(self, index1, index2):
    self._assert_same_layout_tpu_vs_cpu(
        lambda device: torch.randn((10, 10), device=device).select(
            index1, index2
        )
    )

  def test_select_to_scalar(self):
    self._assert_same_layout_tpu_vs_cpu(
        lambda device: torch.randn(3, device=device).select(0, 0)
    )

  def test_select_mutate_base(self):
    self._assert_same_mutation_from_base((3, 3), lambda tensor: tensor[:, 1])

  def test_select_mutate_view(self):
    self._assert_same_mutation_from_view((3, 3), lambda tensor: tensor[:, 1])


class ResizeTest(LayoutTest):

  def test_resize_no_op(self):
    def _test_fn(device):
      a = torch.randn(2, 3, 4, device=device)
      a.resize_(2, 3, 4)
      return a

    self._assert_same_layout_tpu_vs_cpu(_test_fn)

  def test_resize_as_view(self):
    def _test_fn(device):
      a = torch.randn(2, 3, 4, 5, device=device)
      a.resize_(6, 20)
      return a

    self._assert_same_layout_tpu_vs_cpu(_test_fn)

  def test_resize_as_view_mutate_base(self):
    self._assert_same_mutation_from_base(
        (2, 3, 4, 5),
        lambda tensor: tensor.resize_(6, 20),
    )

  def test_resize_as_view_mutate_view(self):
    self._assert_same_mutation_from_view(
        (2, 3, 4, 5),
        lambda tensor: tensor.resize_(6, 20),
    )

  def test_resize_shrink(self):
    def _test_fn(device):
      a = torch.randn(100, device=device)
      a.resize_(99)
      return a

    self._assert_same_layout_tpu_vs_cpu(_test_fn)

  def test_aminmax_out_resize(self):
    def _test_fn(device):
      x = torch.randn(4, 4, device=device)
      min_out = torch.empty(2, 2, device=device)
      max_out = torch.empty(2, 2, device=device)
      torch.aminmax(x, out=(min_out, max_out))
      return min_out, max_out

    self._assert_same_layout_tpu_vs_cpu(_test_fn)

  def test_resize_shrink_mutate_base(self):
    self._assert_same_mutation_from_base(
        (100,),
        lambda tensor: tensor.resize_(99),
    )

  def test_resize_shrink_mutate_view(self):
    self._assert_same_mutation_from_view(
        (100,),
        lambda tensor: tensor.resize_(99),
    )

  def test_resize_non_contiguous_non_view(self):
    def _test_fn(device):
      a = torch.empty_strided((2, 3), (1, 2), device=device)
      a.resize_(6)
      return a

    self._assert_same_layout_tpu_vs_cpu(_test_fn)

  def test_resize_non_contiguous_view(self):
    # Test with transpose view (size 6, storage 6)
    # Resize to 7 (requires storage resize)
    a_cpu = torch.randn(2, 3, device="cpu")
    b_cpu = a_cpu.t()
    b_cpu.resize_(7)

    a_tpu = a_cpu.to(self.tpu_device)
    b_tpu = a_tpu.t()
    b_tpu.resize_(7)

    self._assert_same_layout(b_cpu, b_tpu)
    self._assert_same_layout(a_cpu, a_tpu)
    utils.assert_close(b_tpu.cpu()[:6], b_cpu[:6])

    # Test with slice view (size 5, storage 10)
    # Resize to 11 (requires storage resize)
    x_cpu = torch.randn(10, device="cpu")
    y_cpu = x_cpu[::2]
    y_cpu.resize_(11)

    x_tpu = x_cpu.to(self.tpu_device)
    y_tpu = x_tpu[::2]
    y_tpu.resize_(11)

    self._assert_same_layout(y_cpu, y_tpu)
    self._assert_same_layout(x_cpu, x_tpu)
    utils.assert_close(y_tpu.cpu()[:10], y_cpu[:10])

  def test_resize_grow(self):
    def _test_fn(device):
      a = torch.randn(100, device=device)
      a.resize_(101)
      return a

    self._assert_same_layout_tpu_vs_cpu(_test_fn)

  def test_resize_grow_preserves_values(self):
    tensor_cpu = torch.arange(100, dtype=torch.int32, device="cpu")
    tensor_tpu = tensor_cpu.to(self.tpu_device)

    tensor_cpu.resize_(101)
    tensor_tpu.resize_(101)

    expected = torch.arange(100, dtype=torch.int32, device="cpu")
    utils.assert_close(tensor_cpu[:100], expected)

    utils.assert_close(tensor_tpu[:100].cpu(), expected)

  def test_resize_grow_mutate_base(self):
    base_cpu = torch.arange(100, dtype=torch.int32, device="cpu")
    base_tpu = base_cpu.to(self.tpu_device)

    view_cpu = base_cpu[:50]
    view_tpu = base_tpu[:50]

    base_cpu.resize_(101)
    base_cpu[100] = 100
    base_cpu.mul_(-1)

    base_tpu.resize_(101)
    base_tpu[100] = 100
    base_tpu.mul_(-1)

    self._assert_same_layout(view_cpu, view_tpu)
    utils.assert_close(view_tpu.cpu(), view_cpu)

  def test_resize_grow_mutate_view(self):
    base_cpu = torch.arange(100, dtype=torch.int32, device="cpu")
    base_tpu = base_cpu.to(self.tpu_device)

    view_cpu = base_cpu[:50]
    view_tpu = base_tpu[:50]

    base_cpu.resize_(101)
    base_cpu[100] = 100

    base_tpu.resize_(101)
    base_tpu[100] = 100

    view_cpu.mul_(-1)
    view_tpu.mul_(-1)

    self._assert_same_layout(base_cpu, base_tpu)
    utils.assert_close(base_tpu.cpu(), base_cpu)

  def test_resize_view_different_dtype_false_grow(self):
    x_cpu = torch.randint(0, 100, (7,), dtype=torch.uint32, device="cpu")
    x_tpu = x_cpu.to(self.tpu_device)
    y_cpu = x_cpu.view(torch.bool)
    y_tpu = x_tpu.view(torch.bool)

    y_cpu.resize_(28)
    y_tpu.resize_(28)

    self._assert_same_layout(y_cpu, y_tpu)
    utils.assert_close(y_cpu, y_tpu.cpu())

  def test_resize_view_different_dtype_true_grow(self):
    x_cpu = torch.randint(0, 100, (7,), dtype=torch.uint32, device="cpu")
    x_tpu = x_cpu.to(self.tpu_device)
    y_cpu = x_cpu.view(torch.bool)
    y_tpu = x_tpu.view(torch.bool)

    y_cpu.resize_(29)
    y_tpu.resize_(29)

    self.assertEqual(y_cpu.size(), y_tpu.size())
    self.assertEqual(y_cpu.dtype, y_tpu.dtype)
    utils.assert_close(y_cpu[:28], y_tpu[:28].cpu())

  @parameterized.named_parameters(
      dict(
          testcase_name="same_numel_diff_shape",
          new_shape=(2, 5),
          check_len=10,
      ),
      dict(
          testcase_name="shrink",
          new_shape=(6,),
          check_len=6,
      ),
      dict(
          testcase_name="grow_within_capacity",
          new_shape=(12,),
          check_len=10,
      ),
  )
  def test_resize_view_nonzero_offset_same_and_shrink_and_fit_grow(
      self, new_shape, check_len
  ):
    base_cpu = torch.arange(20, dtype=torch.int32, device="cpu")
    base_tpu = base_cpu.to(self.tpu_device)

    view_cpu = base_cpu[5:15]
    view_tpu = base_tpu[5:15]

    view_cpu.resize_(*new_shape)
    view_tpu.resize_(*new_shape)

    self._assert_same_layout(view_cpu, view_tpu)
    self._assert_same_layout(base_cpu, base_tpu)
    self.assertEqual(view_tpu.storage_offset(), 5)
    utils.assert_close(
        view_tpu.reshape(-1)[:check_len].cpu(),
        view_cpu.reshape(-1)[:check_len],
    )
    utils.assert_close(base_tpu.cpu(), base_cpu)

  @parameterized.named_parameters(
      dict(
          testcase_name="grow_exceeds_base_numel",
          init_slice=slice(5, 15),
          new_size=30,
          preserved_len=15,
      ),
      dict(
          testcase_name="grow_exceeds_capacity_due_to_offset",
          init_slice=slice(10, 14),
          new_size=14,
          preserved_len=10,
      ),
  )
  def test_resize_view_nonzero_offset_grow_preserves_storage(
      self, init_slice, new_size, preserved_len
  ):
    # Upstream PyTorch test_resize_view_preserves_storage pattern, plus a case
    # where new_numel < base.numel() (14 < 20) still requires storage growth
    # because storage_offset + new_numel exceeds capacity (10 + 14 > 20).
    base_cpu = torch.arange(20, dtype=torch.int32, device="cpu")
    expected = base_cpu.clone()
    base_tpu = base_cpu.to(self.tpu_device)

    view_cpu = base_cpu[init_slice]
    view_tpu = base_tpu[init_slice]

    view_cpu.resize_(new_size)
    view_tpu.resize_(new_size)

    self._assert_same_layout(view_cpu, view_tpu)
    self._assert_same_layout(base_cpu, base_tpu)
    offset = init_slice.start
    utils.assert_close(
        view_tpu[:preserved_len].cpu(),
        expected[offset : offset + preserved_len],
    )
    utils.assert_close(base_tpu.cpu(), expected)

  def test_resize_view_nonzero_offset_zero_elements_no_growth(self):
    base_cpu = torch.arange(20, dtype=torch.float32, device="cpu")
    base_tpu = base_cpu.to(self.tpu_device)

    view_cpu = base_cpu[5:15]
    view_tpu = base_tpu[5:15]
    view_cpu.resize_(0)
    view_tpu.resize_(0)

    self._assert_same_layout(view_cpu, view_tpu)
    self._assert_same_layout(base_cpu, base_tpu)

    # Zero-element strided view with offset far beyond current storage: PyTorch
    # bails before storage growth when numel == 0.
    far_empty_cpu = base_cpu.as_strided((0,), (1,), storage_offset=100)
    far_empty_tpu = base_tpu.as_strided((0,), (1,), storage_offset=100)
    far_empty_cpu.resize_(0, 2)
    far_empty_tpu.resize_(0, 2)
    self.assertEqual(far_empty_tpu.size(), far_empty_cpu.size())
    self.assertEqual(far_empty_tpu.stride(), far_empty_cpu.stride())
    self.assertEqual(far_empty_tpu.storage_offset(), 100)
    self.assertEqual(
        far_empty_tpu.untyped_storage().nbytes(),
        base_cpu.untyped_storage().nbytes(),
    )
    utils.assert_close(base_tpu.cpu(), base_cpu)

  def test_resize_view_nonzero_offset_dtype_punned_grow(self):
    # Narrower view on wider base: uint8 slice on uint32 base with offset > 0.
    base32_cpu = torch.arange(1, 8, dtype=torch.int32, device="cpu").to(
        torch.uint32
    )
    base32_tpu = base32_cpu.to(self.tpu_device)
    view8_cpu = base32_cpu.view(torch.uint8)[6:14]
    view8_tpu = base32_tpu.view(torch.uint8)[6:14]

    view8_cpu.resize_(25)
    view8_tpu.resize_(25)

    # TorchTPU rounds storage growth up to the base buffer element size
    # (uint32 = 4 bytes), giving 32 bytes instead of CPU's 31 bytes.
    self.assertEqual(view8_tpu.size(), view8_cpu.size())
    self.assertEqual(view8_tpu.stride(), view8_cpu.stride())
    self.assertEqual(view8_tpu.dtype, view8_cpu.dtype)
    self.assertEqual(view8_tpu.storage_offset(), view8_cpu.storage_offset())
    self.assertEqual(view8_tpu.untyped_storage().nbytes(), 32)
    self.assertEqual(base32_tpu.size(), base32_cpu.size())
    self.assertEqual(base32_tpu.stride(), base32_cpu.stride())
    self.assertEqual(base32_tpu.storage_offset(), base32_cpu.storage_offset())
    self.assertEqual(base32_tpu.untyped_storage().nbytes(), 32)
    utils.assert_close(view8_tpu[:22].cpu(), view8_cpu[:22])
    utils.assert_close(base32_tpu.cpu(), base32_cpu)

    # Wider view on narrower base: int32 slice on uint8 base with offset > 0.
    base8_cpu = torch.arange(1, 21, dtype=torch.uint8, device="cpu")
    base8_tpu = base8_cpu.to(self.tpu_device)
    view32_cpu = base8_cpu[4:].view(torch.int32)[1:3]
    view32_tpu = base8_tpu[4:].view(torch.int32)[1:3]

    view32_cpu.resize_(5)
    view32_tpu.resize_(5)

    self._assert_same_layout(view32_cpu, view32_tpu)
    self._assert_same_layout(base8_cpu, base8_tpu)
    utils.assert_close(view32_tpu[:3].cpu(), view32_cpu[:3])
    utils.assert_close(base8_tpu.cpu(), base8_cpu)

  @parameterized.named_parameters(
      dict(testcase_name="fits_within_capacity", new_len=4),
      dict(testcase_name="grows_storage", new_len=8),
  )
  def test_out_op_resize_view_nonzero_offset(self, new_len):
    base_cpu = torch.arange(10, dtype=torch.float32, device="cpu")
    base_tpu = base_cpu.to(self.tpu_device)
    out_cpu = base_cpu[5:8]
    out_tpu = base_tpu[5:8]

    src_cpu = torch.arange(100, 100 + new_len, dtype=torch.float32)
    src_tpu = src_cpu.to(self.tpu_device)

    torch.add(src_cpu, 1.0, out=out_cpu)
    torch.add(src_tpu, 1.0, out=out_tpu)

    self._assert_same_layout(out_cpu, out_tpu)
    self._assert_same_layout(base_cpu, base_tpu)
    self.assertEqual(out_tpu.storage_offset(), 5)
    utils.assert_close(out_tpu.cpu(), out_cpu)
    utils.assert_close(base_tpu.cpu(), base_cpu)

  def test_resize_same_shape_preserves_non_contiguous_strides(self):
    base_cpu = torch.arange(12, dtype=torch.float32, device="cpu").reshape(3, 4)
    base_tpu = base_cpu.to(self.tpu_device)

    transposed_cpu = base_cpu.t()
    transposed_tpu = base_tpu.t()
    transposed_cpu.resize_(transposed_cpu.size())
    transposed_tpu.resize_(transposed_tpu.size())

    self._assert_same_layout(transposed_cpu, transposed_tpu)
    utils.assert_close(transposed_tpu.cpu(), transposed_cpu)

    strided_offset_cpu = base_cpu[:, 1:]
    strided_offset_tpu = base_tpu[:, 1:]
    strided_offset_cpu.resize_(strided_offset_cpu.size())
    strided_offset_tpu.resize_(strided_offset_tpu.size())

    self._assert_same_layout(strided_offset_cpu, strided_offset_tpu)
    utils.assert_close(strided_offset_tpu.cpu(), strided_offset_cpu)

  def test_resize_same_shape_contiguous_format_restrides_preserving_offset(
      self,
  ):
    base_cpu = torch.arange(12, dtype=torch.float32, device="cpu").reshape(3, 4)
    base_tpu = base_cpu.to(self.tpu_device)

    view_cpu = base_cpu[:, 1:]
    view_tpu = base_tpu[:, 1:]
    view_cpu.resize_(view_cpu.size(), memory_format=torch.contiguous_format)
    view_tpu.resize_(view_tpu.size(), memory_format=torch.contiguous_format)

    self._assert_same_layout(view_cpu, view_tpu)
    self.assertEqual(view_tpu.stride(), (3, 1))
    self.assertEqual(view_tpu.storage_offset(), 1)
    self.assertTrue(view_tpu.is_contiguous())
    utils.assert_close(view_tpu.cpu(), view_cpu)
    utils.assert_close(base_tpu.cpu(), base_cpu)

  def test_log_sigmoid_forward_out_preserves_view_layout(self):
    base_cpu = torch.zeros(2, 4, dtype=torch.float32, device="cpu")
    buf_base_cpu = torch.zeros(2, 4, dtype=torch.float32, device="cpu")
    base_tpu = base_cpu.to(self.tpu_device)
    buf_base_tpu = buf_base_cpu.to(self.tpu_device)

    out_cpu = base_cpu[:, 1:3]
    buf_cpu = buf_base_cpu[:, 1:3]
    out_tpu = base_tpu[:, 1:3]
    buf_tpu = buf_base_tpu[:, 1:3]

    x_cpu = torch.tensor([[-1.0, 0.5], [2.0, -3.0]], dtype=torch.float32)
    x_tpu = x_cpu.to(self.tpu_device)

    torch.ops.aten.log_sigmoid_forward.output(
        x_cpu, output=out_cpu, buffer=buf_cpu
    )
    torch.ops.aten.log_sigmoid_forward.output(
        x_tpu, output=out_tpu, buffer=buf_tpu
    )

    self._assert_same_layout(out_cpu, out_tpu)
    # CPU's log_sigmoid_forward_out_cpu explicitly restrides `buffer` to
    # MemoryFormat::Contiguous, whereas CUDA's log_sigmoid_forward_out_cuda
    # ignores `buffer` entirely, so keeping `buf_tpu`'s view layout intact via
    # ResizeTensorIfShapeDiffers is acceptable.
    self.assertEqual(buf_tpu.storage_offset(), 1)
    self.assertEqual(buf_tpu.stride(), (4, 1))
    utils.assert_close(base_tpu.cpu(), base_cpu)
    utils.assert_close(buf_base_tpu[:, 1:3].cpu(), buf_cpu)


class SqueezeTest(LayoutTest):

  def test_squeeze(self):
    self._assert_same_layout_tpu_vs_cpu(
        lambda device: torch.randn(
            1, 2, 1, 3, 1, 4, 1, 5, 1, device=device
        ).squeeze()
    )

  def test_squeeze_inplace(self):
    def _test_fn(device):
      a = torch.randn(1, 2, 1, 3, 1, 4, 1, 5, 1, device=device)
      a.squeeze_()
      return a

    self._assert_same_layout_tpu_vs_cpu(_test_fn)

  def test_squeeze_dims(self):
    self._assert_same_layout_tpu_vs_cpu(
        lambda device: torch.randn(
            1, 2, 1, 3, 1, 4, 1, 5, 1, device=device
        ).squeeze(0, 4, -1)
    )

  def test_squeeze_dims_inplace(self):
    def _test_fn(device):
      a = torch.randn(1, 2, 1, 3, 1, 4, 1, 5, 1, device=device)
      a.squeeze_(0, 4, -1)
      return a

    self._assert_same_layout_tpu_vs_cpu(_test_fn)

  def test_squeeze_dim(self):
    self._assert_same_layout_tpu_vs_cpu(
        lambda device: torch.randn(
            1, 2, 1, 3, 1, 4, 1, 5, 1, device=device
        ).squeeze(4)
    )

  def test_squeeze_dim_inplace(self):
    def _test_fn(device):
      a = torch.randn(1, 2, 1, 3, 1, 4, 1, 5, 1, device=device)
      a.squeeze_(4)
      return a

    self._assert_same_layout_tpu_vs_cpu(_test_fn)

  def test_squeeze_mutate_base(self):
    self._assert_same_mutation_from_base(
        (1, 2, 1, 3, 1, 4, 1, 5, 1),
        lambda tensor: tensor.squeeze(),
    )

  def test_squeeze_mutate_view(self):
    self._assert_same_mutation_from_view(
        (1, 2, 1, 3, 1, 4, 1, 5, 1),
        lambda tensor: tensor.squeeze(),
    )

  def test_squeeze_copy(self):
    def _test_fn(device):
      a = torch.randn(1, 2, 1, 3, 1, 4, 1, 5, 1, device=device)
      return torch.squeeze_copy(a)

    self._assert_same_layout_tpu_vs_cpu(_test_fn)

  def test_squeeze_copy_out(self):
    def _test_fn(device):
      a = torch.randn(1, 2, 1, 3, 1, 4, 1, 5, 1, device=device)
      out = torch.empty(2, 3, 4, 5, device=device)
      torch.squeeze_copy(a, out=out)
      return out

    self._assert_same_layout_tpu_vs_cpu(_test_fn)

  def test_squeeze_copy_dims(self):
    def _test_fn(device):
      a = torch.randn(1, 2, 1, 3, 1, 4, 1, 5, 1, device=device)
      return torch.squeeze_copy(a, (0, 4, -1))

    self._assert_same_layout_tpu_vs_cpu(_test_fn)

  def test_squeeze_copy_dims_out(self):
    def _test_fn(device):
      a = torch.randn(1, 2, 1, 3, 1, 4, 1, 5, 1, device=device)
      out = torch.empty(2, 1, 3, 4, 1, 5, device=device)
      torch.squeeze_copy(a, (0, 4, -1), out=out)
      return out

    self._assert_same_layout_tpu_vs_cpu(_test_fn)

  def test_squeeze_copy_dim(self):
    def _test_fn(device):
      a = torch.randn(1, 2, 1, 3, 1, 4, 1, 5, 1, device=device)
      return torch.squeeze_copy(a, 4)

    self._assert_same_layout_tpu_vs_cpu(_test_fn)

  def test_squeeze_copy_dim_out(self):
    def _test_fn(device):
      a = torch.randn(1, 2, 1, 3, 1, 4, 1, 5, 1, device=device)
      out = torch.empty(1, 2, 1, 3, 4, 1, 5, 1, device=device)
      torch.squeeze_copy(a, 4, out=out)
      return out

    self._assert_same_layout_tpu_vs_cpu(_test_fn)

  def test_squeeze_copy_no_mutation_from_base(self):
    self._assert_no_mutation_from_base(
        (1, 2, 1, 3, 1, 4, 1, 5, 1),
        torch.squeeze_copy,
    )


class UnsqueezeTest(LayoutTest):

  def test_unsqueeze(self):
    self._assert_same_layout_tpu_vs_cpu(
        lambda device: torch.randn(2, 3, 4, 5, device=device).unsqueeze(2)
    )

  def test_unsqueeze_negative_index(self):
    self._assert_same_layout_tpu_vs_cpu(
        lambda device: torch.randn(2, 3, 4, 5, device=device).unsqueeze(-2)
    )

  def test_unsqueeze_inplace(self):
    def _test_fn(device):
      a = torch.randn(2, 3, 4, 5, device=device)
      a.unsqueeze_(2)
      return a

    self._assert_same_layout_tpu_vs_cpu(_test_fn)

  def test_unsqueeze_mutate_base(self):
    self._assert_same_mutation_from_base(
        (2, 3, 4, 5),
        lambda tensor: tensor.unsqueeze(2),
    )

  def test_unsqueeze_mutate_view(self):
    self._assert_same_mutation_from_view(
        (2, 3, 4, 5),
        lambda tensor: tensor.unsqueeze(2),
    )

  def test_unsqueeze_copy(self):
    def _test_fn(device):
      a = torch.randn(2, 3, 4, 5, device=device).permute(3, 2, 1, 0)
      return torch.unsqueeze_copy(a, 2)

    self._assert_same_layout_tpu_vs_cpu(_test_fn)

  def test_unsqueeze_copy_out(self):
    def _test_fn(device):
      a = torch.randn(2, 3, 4, 5, device=device).permute(3, 2, 1, 0)
      out = torch.empty(5, 4, 1, 3, 2, device=device)
      return torch.unsqueeze_copy(a, 2, out=out)

    self._assert_same_layout_tpu_vs_cpu(_test_fn)

  def test_unsqueeze_copy_no_mutation_from_base(self):
    self._assert_no_mutation_from_base(
        (2, 3, 4, 5),
        lambda tensor: torch.unsqueeze_copy(tensor, 2),
    )


# There's no torch.alias() function, but we can get to it this way.
alias = torch.ops.aten.alias


class AliasTest(LayoutTest):

  def check_alias(self, a: torch.Tensor, b: torch.Tensor) -> None:
    """Checks that a and b are aliases of each other."""

    assert a is not b, "a and b must not be the same object"
    utils.assert_close(a, b)
    self._assert_same_layout(a, b)
    # TODO(bawilson): check that mutating a affects b and vice versa.

  def test_alias_scalar(self):
    a = torch.scalar_tensor(1.0, dtype=torch.float32, device="tpu")
    self.check_alias(a, alias(a))

  def test_alias_contiguous_tensor(self):
    a = torch.randn(2, 3, 4, 5, device="tpu")
    self.check_alias(a, alias(a))

  def test_alias_noncontiguous_tensor(self):
    a = torch.randn(2, 3, 4, 5, device="tpu").permute(3, 1, 2, 0)
    self.check_alias(a, alias(a))

  def test_alias_mutate_base(self):
    self._assert_same_mutation_from_base(
        (2, 3, 4, 5),
        alias,
    )

  def test_alias_mutate_view(self):
    self._assert_same_mutation_from_view(
        (2, 3, 4, 5),
        alias,
    )


class UnbindTest(LayoutTest):

  def test_unbind_default_dim(self):
    a_tpu = torch.randn((2, 3, 4), device="tpu").unbind()
    a_cpu = torch.randn((2, 3, 4), device="tpu").unbind()
    for t1, t2 in zip(a_cpu, a_tpu):
      self._assert_same_layout(t1, t2)

  def test_unbind_dim_1(self):
    a_tpu = torch.randn((2, 3, 4), device="tpu").unbind(1)
    a_cpu = torch.randn((2, 3, 4), device="tpu").unbind(1)
    for t1, t2 in zip(a_cpu, a_tpu):
      self._assert_same_layout(t1, t2)

  def test_unbind_dim_2(self):
    a_tpu = torch.randn((2, 3, 4), device="tpu").unbind(2)
    a_cpu = torch.randn((2, 3, 4), device="tpu").unbind(2)
    for t1, t2 in zip(a_cpu, a_tpu):
      self._assert_same_layout(t1, t2)

  def test_unbind_mutate_base(self):
    self._assert_same_mutation_from_base(
        (2, 3, 4),
        lambda tensor: tensor.unbind(),
    )

  def test_unbind_mutate_from_view(self):
    self._assert_same_mutation_from_view(
        (2, 3, 4),
        lambda tensor: tensor.unbind()[0],
    )


class ExpandTest(LayoutTest):

  def test_expand_1d(self):
    self._assert_same_layout_tpu_vs_cpu(
        lambda device: torch.randn(1, device=device).expand(999)
    )

  def test_expand_2d_all_dims(self):
    self._assert_same_layout_tpu_vs_cpu(
        lambda device: torch.randn(1, 1, device=device).expand(999, 999)
    )

  def test_expand_2d_one_dim(self):
    self._assert_same_layout_tpu_vs_cpu(
        lambda device: torch.randn(1, 999, device=device).expand(999, 999)
    )

  def test_expand_mutate_base(self):
    self._assert_same_mutation_from_base(
        (1, 1),
        lambda tensor: tensor.expand(999, 999),
    )

  def test_expand_mutate_view_fails(self):
    base = torch.zeros(1, device=self.tpu_device)
    view = base.expand(1000)
    with self.assertRaisesWithLiteralMatch(
        RuntimeError,
        # This error message is generated by PyTorch before our kernel is
        # called.
        "unsupported operation: more than one element of the written-to tensor"
        " refers to a single memory location. Please clone() the tensor before"
        " performing the operation.",
    ):
      view.add_(1.0)


class SplitTest(LayoutTest):

  def test_split_default_dim(self):
    self._assert_same_layout_tpu_vs_cpu(
        lambda device: torch.randn(10, 20, device=device).split(2)
    )

  def test_split_with_dim(self):
    self._assert_same_layout_tpu_vs_cpu(
        lambda device: torch.randn(10, 20, device=device).split(2, dim=1)
    )

  def test_split_with_sizes_default_dim(self):
    self._assert_same_layout_tpu_vs_cpu(
        lambda device: torch.randn(10, 20, device=device).split_with_sizes(
            [1, 2, 3, 4]
        )
    )

  def test_split_with_sizes_and_dim(self):
    self._assert_same_layout_tpu_vs_cpu(
        lambda device: torch.randn(10, 20, device=device).split_with_sizes(
            [2, 4, 6, 8], dim=1
        )
    )

  def test_split_mutate_base(self):
    self._assert_same_mutation_from_base(
        (10, 20),
        lambda tensor: tensor.split(2),
    )

  def test_split_mutate_view(self):
    self._assert_same_mutation_from_view(
        (10, 20),
        lambda tensor: tensor.split(2)[0],
    )

  def test_split_with_sizes_mutate_base(self):
    self._assert_same_mutation_from_base(
        (10, 20),
        lambda tensor: tensor.split_with_sizes([1, 2, 3, 4]),
    )

  def test_split_with_sizes_mutate_view(self):
    self._assert_same_mutation_from_view(
        (10, 20),
        lambda tensor: tensor.split_with_sizes([1, 2, 3, 4])[1],
    )


class ViewDtypeTest(LayoutTest):

  def _assert_bitcast_layout_and_values(
      self,
      base_shape: torch.Size,
      base_int_type: torch.dtype,
      view_int_dtype: torch.dtype,
  ):
    # Generate the base as random integers.
    base_iinfo = torch.iinfo(base_int_type)
    x_cpu = torch.randint(
        low=base_iinfo.min,
        high=base_iinfo.max,
        size=base_shape,
        dtype=base_int_type,
    )
    x_tpu = x_cpu.to(self.tpu_device)

    # Cast to the view type and check that they match.
    y_cpu = x_cpu.view(view_int_dtype)
    y_tpu = x_tpu.view(view_int_dtype)
    self._assert_same_layout(y_cpu, y_tpu)
    utils.assert_close(y_cpu, y_tpu.cpu())

    # Mutate the base and check that the view is updated.
    x_cpu.bitwise_xor_(base_iinfo.max)
    x_tpu.bitwise_xor_(base_iinfo.max)
    self._assert_same_layout(y_cpu, y_tpu)
    utils.assert_close(y_cpu, y_tpu.cpu())

    # Mutate the view and check that the base is updated.
    y_cpu.bitwise_and_(0)
    y_tpu.bitwise_and_(0)
    self._assert_same_layout(x_cpu, x_tpu)
    utils.assert_close(x_cpu, x_tpu.cpu())

  def test_real_to_real_same_size(self):
    self._assert_bitcast_layout_and_values(
        base_shape=(17,),
        base_int_type=torch.uint32,
        view_int_dtype=torch.int32,
    )

  def test_real_to_real_larger_size(self):
    self._assert_bitcast_layout_and_values(
        base_shape=(34,),
        base_int_type=torch.uint32,
        view_int_dtype=torch.uint64,
    )

  def test_real_to_real_smaller_size(self):
    self._assert_bitcast_layout_and_values(
        base_shape=(17,),
        base_int_type=torch.uint32,
        view_int_dtype=torch.uint16,
    )

  def test_strided_view_of_smaller_size(self):
    # The bfloat16 elements of the float32 base are 0, 1, ..., 17. The view
    # reads [0, 1, 2] and [8, 9, 10].
    base_cpu = torch.arange(18, dtype=torch.bfloat16).view(torch.float32)
    base_tpu = base_cpu.to(self.tpu_device)
    view_cpu = base_cpu.view(torch.bfloat16).as_strided((2, 3), (8, 1))
    view_tpu = base_tpu.view(torch.bfloat16).as_strided((2, 3), (8, 1))
    utils.assert_close(view_tpu.cpu(), view_cpu)

    view_cpu.fill_(-1.0)
    view_tpu.fill_(-1.0)
    utils.assert_close(
        base_tpu.view(torch.bfloat16).cpu(), base_cpu.view(torch.bfloat16)
    )

  def test_bool_to_real(self):
    # Generating bool values is a bit trickier than ordinary uints.
    # Need to use bernoulli rather than randint because torch.iinfo does not
    # support bool.
    x_cpu = torch.bernoulli(
        torch.full(size=(28,), fill_value=0.5, dtype=torch.float32),
        out=torch.empty(28, dtype=torch.bool),
    )
    x_tpu = x_cpu.to(self.tpu_device)

    y_cpu = x_cpu.view(torch.uint32)
    y_tpu = x_tpu.view(torch.uint32)
    self._assert_same_layout(y_cpu, y_tpu)
    utils.assert_close(y_cpu, y_tpu.cpu())

    # Mutate the base and check that the view is updated.
    x_cpu.logical_not_()
    x_tpu.logical_not_()
    self._assert_same_layout(y_cpu, y_tpu)
    utils.assert_close(y_cpu, y_tpu.cpu())

    # Mutate the view and check that the base is updated.
    y_cpu.mul_(2)
    y_tpu.mul_(2)
    self._assert_same_layout(x_cpu, x_tpu)
    utils.assert_close(x_cpu, x_tpu.cpu())

  def test_real_to_bool(self):
    base_shape = (7,)
    base_int_type = torch.uint32
    # Generate the base as random integers.
    base_iinfo = torch.iinfo(base_int_type)
    x_cpu = torch.randint(
        low=base_iinfo.min,
        high=base_iinfo.max,
        size=base_shape,
        dtype=base_int_type,
    )
    x_tpu = x_cpu.to(self.tpu_device)

    # Cast to the view type and check that they match.
    y_cpu = x_cpu.view(torch.bool)
    y_tpu = x_tpu.view(torch.bool)
    self._assert_same_layout(y_cpu, y_tpu)
    utils.assert_close(y_cpu, y_tpu.cpu())

    # Mutate the base and check that the view is updated.
    x_cpu.bitwise_xor_(base_iinfo.max)
    x_tpu.bitwise_xor_(base_iinfo.max)
    self._assert_same_layout(y_cpu, y_tpu)
    utils.assert_close(y_cpu, y_tpu.cpu())

    # Mutate the view and check that the base is updated.
    y_cpu.logical_not_()
    y_tpu.logical_not_()
    self._assert_same_layout(x_cpu, x_tpu)
    utils.assert_close(x_cpu, x_tpu.cpu())


class ComplexViewsTest(LayoutTest):

  def test_view_as_real(self):
    x_cpu = torch.view_as_complex(
        torch.randn(17, 2, device="cpu", dtype=torch.float32)
    ).clone()
    x_tpu = x_cpu.to(self.tpu_device)

    y_cpu = torch.view_as_real(x_cpu)
    y_tpu = torch.view_as_real(x_tpu)
    self._assert_same_layout(y_cpu, y_tpu)
    utils.assert_close(y_cpu, y_tpu.cpu())

    x_cpu.mul_(2.0)
    x_tpu.mul_(2.0)
    self._assert_same_layout(y_cpu, y_tpu)
    utils.assert_close(y_cpu, y_tpu.cpu())

    y_cpu.mul_(2.0)
    y_tpu.mul_(2.0)
    self._assert_same_layout(x_cpu, x_tpu)
    utils.assert_close(x_cpu, x_tpu.cpu())

  def test_real_half(self):
    x_cpu = torch.view_as_complex(
        torch.randn(17, 2, device="cpu", dtype=torch.float32)
    ).clone()
    x_tpu = x_cpu.to(self.tpu_device)

    y_cpu = torch.real(x_cpu)
    y_tpu = torch.real(x_tpu)
    self._assert_same_layout(y_cpu, y_tpu)
    utils.assert_close(y_cpu, y_tpu.cpu())

    x_cpu.mul_(2.0)
    x_tpu.mul_(2.0)
    self._assert_same_layout(y_cpu, y_tpu)
    utils.assert_close(y_cpu, y_tpu.cpu())

    y_cpu.mul_(2.0)
    y_tpu.mul_(2.0)
    self._assert_same_layout(x_cpu, x_tpu)
    utils.assert_close(x_cpu, x_tpu.cpu())

  def test_imag_half(self):
    x_cpu = torch.view_as_complex(
        torch.randn(17, 2, device="cpu", dtype=torch.float32)
    ).clone()
    x_tpu = x_cpu.to(self.tpu_device)

    y_cpu = torch.imag(x_cpu)
    y_tpu = torch.imag(x_tpu)
    self._assert_same_layout(y_cpu, y_tpu)
    utils.assert_close(y_cpu, y_tpu.cpu())

    x_cpu.mul_(2.0)
    x_tpu.mul_(2.0)
    self._assert_same_layout(y_cpu, y_tpu)
    utils.assert_close(y_cpu, y_tpu.cpu())

    y_cpu.mul_(2.0)
    y_tpu.mul_(2.0)
    self._assert_same_layout(x_cpu, x_tpu)
    utils.assert_close(x_cpu, x_tpu.cpu())

  def test_view_as_complex(self):
    x_cpu = torch.randn(17, 2, device="cpu", dtype=torch.float32)
    x_tpu = x_cpu.to(self.tpu_device)

    y_cpu = torch.view_as_complex(x_cpu)
    y_tpu = torch.view_as_complex(x_tpu)
    self._assert_same_layout(y_cpu, y_tpu)
    utils.assert_close(y_cpu, y_tpu.cpu())

    x_cpu.mul_(2.0)
    x_tpu.mul_(2.0)
    self._assert_same_layout(y_cpu, y_tpu)
    utils.assert_close(y_cpu, y_tpu.cpu())

    y_cpu.mul_(2.0)
    y_tpu.mul_(2.0)
    self._assert_same_layout(x_cpu, x_tpu)
    utils.assert_close(x_cpu, x_tpu.cpu())

  @parameterized.named_parameters(
      dict(
          testcase_name="complex64_slice_0_to_int64",
          base_values=[1.23 + 2.45j, 3.67 + 4.89j],
          base_dtype=torch.complex64,
          view_fn=lambda t: t[:1].view(torch.int64),
      ),
      dict(
          testcase_name="complex64_slice_1_to_int64",
          base_values=[1.23 + 2.45j, 3.67 + 4.89j],
          base_dtype=torch.complex64,
          view_fn=lambda t: t[1:2].view(torch.int64),
      ),
      dict(
          testcase_name="complex64_single_elem_to_int64",
          base_values=[1.23 + 2.45j],
          base_dtype=torch.complex64,
          view_fn=lambda t: t.view(torch.int64),
      ),
      dict(
          testcase_name="complex64_scalar_to_int64",
          base_values=1.23 + 2.45j,
          base_dtype=torch.complex64,
          view_fn=lambda t: t.view(torch.int64),
      ),
      dict(
          testcase_name="complex64_even_stride_to_int64",
          base_values=[1.23 + 2.45j, 3.67 + 4.89j, 5.12 + 6.34j, 7.56 + 8.78j],
          base_dtype=torch.complex64,
          view_fn=lambda t: t.view(torch.int64)[::2],
      ),
      dict(
          testcase_name="complex64_even_stride_offset1_to_int64",
          base_values=[1.23 + 2.45j, 3.67 + 4.89j, 5.12 + 6.34j, 7.56 + 8.78j],
          base_dtype=torch.complex64,
          view_fn=lambda t: t.view(torch.int64)[1::2],
      ),
      dict(
          testcase_name="complex64_slice_to_float64",
          base_values=list(_COMPLEX64_FOR_F64_VALUES[:2]),
          base_dtype=torch.complex64,
          view_fn=lambda t: t[:1].view(torch.float64),
      ),
      dict(
          testcase_name="complex64_single_elem_to_float64",
          base_values=list(_COMPLEX64_FOR_F64_VALUES[:1]),
          base_dtype=torch.complex64,
          view_fn=lambda t: t.view(torch.float64),
      ),
      dict(
          testcase_name="complex64_even_stride_to_float64",
          base_values=list(_COMPLEX64_FOR_F64_VALUES[:4]),
          base_dtype=torch.complex64,
          view_fn=lambda t: t.view(torch.float64)[::2],
      ),
      dict(
          testcase_name="complex64_even_stride_to_int16",
          base_values=[1.23 + 2.45j, 3.67 + 4.89j],
          base_dtype=torch.complex64,
          view_fn=lambda t: t.view(torch.int16)[::2],
      ),
      dict(
          testcase_name="complex64_single_elem_even_stride_to_int16",
          base_values=[1.23 + 2.45j],
          base_dtype=torch.complex64,
          view_fn=lambda t: t.view(torch.int16)[::2],
      ),
      dict(
          testcase_name="complex64_single_elem_slice_to_int16",
          base_values=[1.23 + 2.45j],
          base_dtype=torch.complex64,
          view_fn=lambda t: t.view(torch.int16)[:1],
      ),
      dict(
          testcase_name="complex64_single_elem_even_stride_to_int8",
          base_values=[1.23 + 2.45j],
          base_dtype=torch.complex64,
          view_fn=lambda t: t.view(torch.int8)[::2],
      ),
      dict(
          testcase_name="complex64_single_elem_even_stride_to_bool",
          base_values=[1.23 + 2.45j],
          base_dtype=torch.complex64,
          view_fn=lambda t: t.view(torch.bool)[::2],
      ),
      dict(
          testcase_name="complex64_to_complex128_single_elem",
          base_values=list(_COMPLEX64_FOR_F64_VALUES[:2]),
          base_dtype=torch.complex64,
          view_fn=lambda t: t.view(torch.complex128),
      ),
      dict(
          testcase_name="complex64_to_complex128_even_stride",
          base_values=list(_COMPLEX64_FOR_F64_VALUES),
          base_dtype=torch.complex64,
          view_fn=lambda t: t.view(torch.complex128)[::2],
      ),
      dict(
          testcase_name="complex64_to_float32_full",
          base_values=[1.23 + 2.45j, 3.67 + 4.89j],
          base_dtype=torch.complex64,
          view_fn=lambda t: t.view(torch.float32),
      ),
      dict(
          testcase_name="complex64_to_float32_real_half",
          base_values=[1.23 + 2.45j, 3.67 + 4.89j],
          base_dtype=torch.complex64,
          view_fn=lambda t: t.view(torch.float32)[::2],
      ),
      dict(
          testcase_name="complex64_to_float32_imag_half",
          base_values=[1.23 + 2.45j, 3.67 + 4.89j],
          base_dtype=torch.complex64,
          view_fn=lambda t: t.view(torch.float32)[1::2],
      ),
      dict(
          testcase_name="complex64_to_int32_full",
          base_values=[1.23 + 2.45j, 3.67 + 4.89j],
          base_dtype=torch.complex64,
          view_fn=lambda t: t.view(torch.int32),
      ),
      dict(
          testcase_name="complex64_to_int32_real_half",
          base_values=[1.23 + 2.45j, 3.67 + 4.89j],
          base_dtype=torch.complex64,
          view_fn=lambda t: t.view(torch.int32)[::2],
      ),
      dict(
          testcase_name="complex64_to_int32_imag_half",
          base_values=[1.23 + 2.45j, 3.67 + 4.89j],
          base_dtype=torch.complex64,
          view_fn=lambda t: t.view(torch.int32)[1::2],
      ),
      dict(
          testcase_name="complex128_to_complex64_slice_0",
          base_values=[_COMPLEX128_VALUES[0], _COMPLEX128_VALUES[1]],
          base_dtype=torch.complex128,
          view_fn=lambda t: t.view(torch.complex64)[:1],
      ),
      dict(
          testcase_name="complex128_to_complex64_even_stride",
          base_values=[_COMPLEX128_VALUES[0], _COMPLEX128_VALUES[1]],
          base_dtype=torch.complex128,
          view_fn=lambda t: t.view(torch.complex64)[::2],
      ),
      dict(
          testcase_name="complex128_to_complex64_even_stride_offset1",
          base_values=[_COMPLEX128_VALUES[0], _COMPLEX128_VALUES[1]],
          base_dtype=torch.complex128,
          view_fn=lambda t: t.view(torch.complex64)[1::2],
      ),
      dict(
          testcase_name="complex128_to_float64_real_half",
          base_values=[_COMPLEX128_VALUES[0], _COMPLEX128_VALUES[1]],
          base_dtype=torch.complex128,
          view_fn=lambda t: t.view(torch.float64)[::2],
      ),
      dict(
          testcase_name="complex128_to_int64_imag_half",
          base_values=[_COMPLEX128_VALUES[0], _COMPLEX128_VALUES[1]],
          base_dtype=torch.complex128,
          view_fn=lambda t: t.view(torch.int64)[1::2],
      ),
      dict(
          testcase_name="complex128_even_stride_to_float32",
          base_values=[_COMPLEX128_VALUES[0], _COMPLEX128_VALUES[1]],
          base_dtype=torch.complex128,
          view_fn=lambda t: t.view(torch.float32)[::2],
      ),
      dict(
          testcase_name="complex128_single_elem_even_stride_to_int32",
          base_values=[_COMPLEX128_VALUES[0]],
          base_dtype=torch.complex128,
          view_fn=lambda t: t.view(torch.int32)[::2],
      ),
      dict(
          testcase_name="complex64_slice_0_to_int64_expand",
          base_values=[1.23 + 2.45j, 3.67 + 4.89j],
          base_dtype=torch.complex64,
          view_fn=lambda t: t[:1].view(torch.int64).expand(4),
      ),
      dict(
          testcase_name="complex64_to_float32_slice_0",
          base_values=[1.23 + 2.45j, 3.67 + 4.89j],
          base_dtype=torch.complex64,
          view_fn=lambda t: t.view(torch.float32)[:1],
      ),
      dict(
          testcase_name="complex64_to_float32_slice_1",
          base_values=[1.23 + 2.45j, 3.67 + 4.89j],
          base_dtype=torch.complex64,
          view_fn=lambda t: t.view(torch.float32)[1:2],
      ),
      dict(
          testcase_name="complex128_single_elem_even_stride_to_int16",
          base_values=[_COMPLEX128_VALUES[0]],
          base_dtype=torch.complex128,
          view_fn=lambda t: t.view(torch.int16)[::2],
      ),
  )
  def test_complex_view_dtype_bitcast(self, base_values, base_dtype, view_fn):
    x_cpu = torch.tensor(base_values, dtype=base_dtype, device="cpu")
    y_cpu = view_fn(x_cpu)
    if (
        base_dtype == torch.complex128
        and y_cpu.dtype != torch.float64
        and (ver := utils.libtpu_version()) is not None
        and ver < (0, 0, 51)
    ):
      self.skipTest(
          "complex128 bitcast to non-float64 requires libtpu >= 0.0.51"
      )

    x_tpu = x_cpu.to(self.tpu_device)
    y_tpu = view_fn(x_tpu)

    self._assert_same_layout(y_cpu, y_tpu)
    utils.assert_close(y_tpu.cpu(), y_cpu, rtol=0, atol=0)
    utils.assert_close(y_tpu.clone().cpu(), y_cpu, rtol=0, atol=0)

  def test_complex64_view_int64_mutations(self):
    x_cpu = torch.tensor([1.0 + 2.0j, 3.0 + 4.0j], dtype=torch.complex64)
    x_tpu = x_cpu.to(self.tpu_device)

    y_cpu = x_cpu[:1].view(torch.int64)
    y_tpu = x_tpu[:1].view(torch.int64)
    self._assert_same_layout(y_cpu, y_tpu)
    utils.assert_close(y_tpu.cpu(), y_cpu, rtol=0, atol=0)

    x_cpu.mul_(2.0)
    x_tpu.mul_(2.0)
    self._assert_same_layout(y_cpu, y_tpu)
    utils.assert_close(y_tpu.cpu(), y_cpu, rtol=0, atol=0)

    y_cpu.add_(1)
    y_tpu.add_(1)
    self._assert_same_layout(x_cpu, x_tpu)
    utils.assert_close(x_tpu.cpu(), x_cpu, rtol=0, atol=0)


class UnfoldTest(LayoutTest):

  def test_unfold(self):
    self._assert_same_layout_tpu_vs_cpu(
        lambda device: torch.randn(1024, 128, device=device).unfold(
            dimension=1, size=127, step=1
        )
    )

  def test_unfold_of_slice_mutate_base(self):
    # The view has strides (5, 3, 1) and storage offset 1 in a (6, 2) storage.
    self._assert_same_mutation_from_base(
        (6, 2),
        lambda tensor: tensor.view(-1)[1:11].view(2, 5).unfold(1, 2, 3),
    )

  def test_unfold_of_slice_mutate_view(self):
    # The windows don't overlap, so the view can be written.
    base_cpu = torch.arange(12, dtype=torch.float32).reshape(6, 2)
    base_tpu = base_cpu.to(self.tpu_device)
    for base in (base_cpu, base_tpu):
      base.view(-1)[1:11].view(2, 5).unfold(1, 2, 3).mul_(-1)
    utils.assert_close(base_tpu.cpu(), base_cpu)

  def test_unfold_mutate_base(self):
    self._assert_same_mutation_from_base(
        (1024, 128),
        lambda tensor: tensor.unfold(dimension=1, size=127, step=1),
    )

  def test_unfold_mutate_view_fails(self):
    base = torch.zeros(1024, 128, device=self.tpu_device)
    view = base.unfold(dimension=1, size=127, step=1)
    with self.assertRaisesRegex(
        RuntimeError,
        "inplace writes to overlapping views are undefined behavior and"
        " are not supported",
    ):
      view.add_(1.0)


class SymbolicViewsTest(LayoutTest):
  """Tests to ensure no false cache hits for symbolic views."""

  def test_transpose(self):
    self._assert_same_mutation_from_base(
        (2, 3),
        lambda tensor: tensor.transpose(1, 0),
    )
    self._assert_same_mutation_from_base(
        (2, 4),
        lambda tensor: tensor.transpose(1, 0),
    )

  def test_reshape(self):
    self._assert_same_mutation_from_base(
        (2, 3, 4),
        lambda tensor: tensor.reshape(6, 4),
    )
    self._assert_same_mutation_from_base(
        (2, 4, 4),
        lambda tensor: tensor.reshape(8, 4),
    )

  def test_multiple_view_ops(self):
    self._assert_same_mutation_from_base(
        (2, 3, 4),
        lambda tensor: tensor.transpose(1, 0).reshape(6, 4),
    )
    self._assert_same_mutation_from_base(
        (2, 4, 4),
        lambda tensor: tensor.transpose(1, 0).reshape(8, 4),
    )

  def test_multiple_view_ops_different_chain(self):
    self._assert_same_mutation_from_base(
        (2, 3, 4),
        lambda tensor: tensor.transpose(2, 0).reshape(12, 2).transpose(1, 0),
    )
    self._assert_same_mutation_from_base(
        (2, 3, 4),
        lambda tensor: tensor.transpose(1, 0).reshape(6, 4).transpose(1, 0),
    )


class StridedSliceViewTest(LayoutTest):

  def test_view_assignment(self):
    # Simulates the mrope interleaved assignment from vLLM.
    # Mrope_section = [11, 11, 10], rotary_dim // 2 = 32.
    x = torch.arange(
        3 * 10 * 32, dtype=torch.float32, device=self.tpu_device
    ).reshape(3, 10, 32)
    x_t = x[0].clone()
    x_t[..., 1:33:3] = x[1, ..., 1:33:3]
    x_t[..., 2:30:3] = x[2, ..., 2:30:3]

    x_cpu = x.cpu()
    x_t_cpu = x_cpu[0].clone()
    x_t_cpu[..., 1:33:3] = x_cpu[1, ..., 1:33:3]
    x_t_cpu[..., 2:30:3] = x_cpu[2, ..., 2:30:3]

    utils.assert_close(x_t.cpu(), x_t_cpu)

  @parameterized.product(
      view_case=[
          # The size of the middle dimension is not a multiple of the step.
          dict(base_shape=(2, 3, 4), index=(slice(None), slice(None, None, 2))),
          dict(base_shape=(12, 4, 8, 1), index=(slice(None), slice(0, 4, 3))),
          dict(base_shape=(12, 5, 8), index=(slice(None), slice(1, 5, 3))),
          # The size of the middle dimension is a multiple of the step.
          dict(base_shape=(2, 4, 4), index=(slice(None), slice(None, None, 2))),
      ],
      write=[
          "setitem_scalar",
          "setitem_tensor",
          "fill_",
          "copy_",
          "add_",
          "mul_",
      ],
  )
  def test_write_to_strided_middle_dimension(self, view_case, write):
    base_shape = view_case["base_shape"]
    index = view_case["index"]
    base_cpu = torch.arange(
        torch.Size(base_shape).numel(), dtype=torch.float32
    ).reshape(base_shape)
    base_tpu = base_cpu.to(self.tpu_device)
    view_shape = base_cpu[index].shape
    src_cpu = -1.0 - torch.arange(
        view_shape.numel(), dtype=torch.float32
    ).reshape(view_shape)
    src_tpu = src_cpu.to(self.tpu_device)

    for base, src in ((base_cpu, src_cpu), (base_tpu, src_tpu)):
      if write == "setitem_scalar":
        base[index] = -1.0
      elif write == "setitem_tensor":
        base[index] = src
      elif write == "fill_":
        base[index].fill_(-1.0)
      elif write == "copy_":
        base[index].copy_(src)
      elif write == "add_":
        base[index].add_(src)
      else:
        base[index].mul_(src)

    utils.assert_close(base_tpu.cpu(), base_cpu)

  def test_strided_slice_of_2d_base(self):
    # x[2::2, 2] has stride 8 and storage offset 10 in a (5, 4) storage.
    base_cpu = torch.arange(20, dtype=torch.float32).reshape(5, 4)
    base_tpu = base_cpu.to(self.tpu_device)
    utils.assert_close(base_tpu[2::2, 2].cpu(), base_cpu[2::2, 2])

    base_cpu[2::2, 2] = -1.0
    base_tpu[2::2, 2] = -1.0
    utils.assert_close(base_tpu.cpu(), base_cpu)


class CompileTest(LayoutTest):

  def setUp(self):
    super().setUp()
    torch._dynamo.reset()

  @parameterized.product(
      view_case=[
          # The size of the middle dimension is not a multiple of the step.
          dict(base_shape=(2, 3, 4), view_fn=lambda t: t[:, ::2]),
          dict(base_shape=(12, 4, 8, 1), view_fn=lambda t: t[:, 0:4:3]),
          dict(base_shape=(12, 5, 8), view_fn=lambda t: t[:, 1:5:3]),
          # A view of an intermediate rather than of the input, so the output
          # goes through ForceStrides.
          dict(base_shape=(12, 4, 8, 1), view_fn=lambda t: (t * 2)[:, 0:4:3]),
      ],
      requires_grad=[False, True],
  )
  def test_strided_middle_dimension_output(self, view_case, requires_grad):
    x_cpu = torch.randn(*view_case["base_shape"], requires_grad=requires_grad)
    x_tpu = x_cpu.detach().to(self.tpu_device).requires_grad_(requires_grad)
    view_fn = view_case["view_fn"]

    out_expected = view_fn(x_cpu)
    compiled_fn = torch.compile(
        view_fn, backend=compile_lib.TpuBackend(), fullgraph=True
    )
    out_compiled = compiled_fn(x_tpu)
    self.assertEqual(out_compiled.shape, out_expected.shape)
    self.assertEqual(out_compiled.stride(), out_expected.stride())
    utils.assert_close(out_compiled.detach().cpu(), out_expected.detach())

    if requires_grad:
      grad_out = torch.randn(out_expected.shape)
      (grad_expected,) = torch.autograd.grad(out_expected, x_cpu, grad_out)
      (grad_compiled,) = torch.autograd.grad(
          out_compiled, x_tpu, grad_out.to(self.tpu_device)
      )
      utils.assert_close(grad_compiled.cpu(), grad_expected)

  @parameterized.product(
      input_case=[
          # Branch 1 inputs (when preserve_strides): already non-overlapping and
          # dense -> output keeps exact input strides.
          dict(
              case_name="contiguous",
              base_shape=(2, 3, 4, 8),
              view_fn=lambda t: t,
              expected_is_contiguous=True,
              expected_is_non_overlapping_and_dense=True,
          ),
          dict(
              case_name="contiguous_permuted_size1_dim",
              base_shape=(2, 4, 1, 8),
              view_fn=lambda t: t.transpose(1, 2),
              expected_is_contiguous=True,
              expected_is_non_overlapping_and_dense=True,
          ),
          dict(
              case_name="non_contiguous_dense_transposed",
              base_shape=(2, 3, 4, 8),
              view_fn=lambda t: t.transpose(1, 2),
              expected_is_contiguous=False,
              expected_is_non_overlapping_and_dense=True,
          ),
          # Branch 2 inputs (when preserve_strides): non-dense (gaps from slice
          # or unbind) or overlapping (stride=0 from expand) -> output becomes
          # non-overlapping and dense while preserving dimension permutation.
          dict(
              case_name="non_dense_sliced_row_major",
              base_shape=(2, 6, 4, 8),
              view_fn=lambda t: t[:, :3, :, :],
              expected_is_contiguous=False,
              expected_is_non_overlapping_and_dense=False,
          ),
          dict(
              case_name="non_dense_unbound_transposed",
              base_shape=(2, 4, 3, 6, 8),
              view_fn=lambda t: t.unbind(dim=-3)[0].transpose(1, 2),
              expected_is_contiguous=False,
              expected_is_non_overlapping_and_dense=False,
          ),
          dict(
              case_name="overlapping_expanded_transposed",
              base_shape=(2, 1, 4, 8),
              view_fn=lambda t: t.expand(2, 3, 4, 8).transpose(1, 2),
              expected_is_contiguous=False,
              expected_is_non_overlapping_and_dense=False,
          ),
      ],
      # None / preserve_format hit Branch 1 or 2; contiguous_format /
      # channels_last hit Branch 3 (allocate with explicit memory format).
      memory_format=[
          None,
          torch.preserve_format,
          torch.contiguous_format,
          torch.channels_last,
      ],
  )
  def test_to_copy_branches_and_layouts_table(self, input_case, memory_format):
    x_cpu = torch.randn(
        *input_case["base_shape"], dtype=torch.bfloat16, device="cpu"
    )
    x_tpu = x_cpu.to(self.tpu_device)

    view_fn = input_case["view_fn"]
    inp_cpu = view_fn(x_cpu)
    inp_tpu = view_fn(x_tpu)

    self.assertEqual(
        inp_cpu.is_contiguous(), input_case["expected_is_contiguous"]
    )
    self.assertEqual(
        inp_tpu.is_contiguous(), input_case["expected_is_contiguous"]
    )
    self.assertEqual(
        torch.ops.aten.is_non_overlapping_and_dense.default(inp_cpu),
        input_case["expected_is_non_overlapping_and_dense"],
    )
    self.assertEqual(
        torch.ops.aten.is_non_overlapping_and_dense.default(inp_tpu),
        input_case["expected_is_non_overlapping_and_dense"],
    )

    # 1. Eager layout and value parity between CPU and TPU for _to_copy.
    y_cpu = inp_cpu.to(dtype=torch.float32, memory_format=memory_format)
    y_tpu = inp_tpu.to(dtype=torch.float32, memory_format=memory_format)
    self._assert_same_layout(y_cpu, y_tpu)
    utils.assert_close(y_tpu.cpu(), y_cpu)

    # 2. Compiled parity when _to_copy is followed by transpose + contiguous +
    # reshape (which lowers to aten.view when FakeTensor sees a contiguous
    # tensor).
    def fn(t):
      v = view_fn(t)
      v = v.to(dtype=torch.float32, memory_format=memory_format)
      v = v.to(dtype=torch.bfloat16, memory_format=memory_format)
      return v.transpose(1, 2).contiguous().reshape(v.shape[0], -1)

    out_expected = fn(x_cpu)
    with torch._dynamo.config.patch(fail_on_recompile_limit_hit=True):
      compiled_fn = torch.compile(
          fn, backend=compile_lib.TpuBackend(), fullgraph=True
      )
      out_compiled = compiled_fn(x_tpu)
    self.assertEqual(out_compiled.shape, out_expected.shape)
    utils.assert_close(out_compiled.cpu(), out_expected)


class ContiguousWindowWriteMemoryTest(seed_test_utils.RepeatableTest):
  """Checks that writes into a contiguous window of a buffer are O(window)."""

  _SHAPES = [(1024,), (1408, 1024), (1024, 3, 2, 16, 16), (1024,)]

  def setUp(self):
    super().setUp()
    tt_testing.reset_eager_state()
    self.device = torch.device("tpu")
    gc.collect()
    torch.accelerator.synchronize()

  def tearDown(self):
    super().tearDown()
    gc.collect()
    torch.accelerator.synchronize()

  def _write_all(self, flat, updates):
    offset = 0
    for update in updates:
      flat[offset : offset + update.numel()].view(update.shape).copy_(update)
      offset += update.numel()
    flat.sum().item()
    torch.accelerator.synchronize()

  @parameterized.named_parameters(
      ("defer_and_fuse", EagerMode.DEFER_AND_FUSE),
      ("defer_never", EagerMode.DEFER_NEVER),
  )
  def test_peak_memory_of_view_writes(self, mode):
    with execution_mode.set_eager_mode(mode):
      # 1.91 GiB of bf16, not a multiple of the views' trailing dimensions.
      flat = torch.zeros(
          1024 * 1_000_000 + 128, dtype=torch.bfloat16, device=self.device
      )
      updates = [
          torch.randn(s, dtype=torch.bfloat16, device=self.device)
          for s in self._SHAPES
      ]
      # Warm up so that compilation and runtime initialization aren't counted.
      self._write_all(flat, updates)
      gc.collect()

      torch.accelerator.reset_peak_memory_stats()
      base_mem = torch.accelerator.memory_allocated()
      self._write_all(flat, updates)
      extra_mem = torch.accelerator.max_memory_allocated() - base_mem

      buffer_bytes = flat.numel() * flat.element_size()
      print(f"extra peak memory: {extra_mem / buffer_bytes:.2f}x buffer")
      # A write can't donate the base buffer yet, so the old and new versions
      # briefly coexist: about 1x the buffer.
      self.assertLess(extra_mem, 1.5 * buffer_bytes)


if __name__ == "__main__":
  absltest.main()
