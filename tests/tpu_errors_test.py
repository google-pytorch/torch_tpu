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

"""Tests error handling on TPU only.

Tests for ensuring the quality of TorchTPU error messages for behaviors and
constraints that only apply to TPU (with no GPU counterpart). They should
internally call `et.assert_raises_message()`, specifying the expected TPU error
message.

Tests that belong in this file should have all of the following properties:

- It tests the quality of a user-facing error message.
- It tests an error condition that only occurs or is only relevant on TPU
  (e.g. unsupported TPU operations, TorchTPU-specific API calls, etc).
- It must be decorated with `@et.why_tpu_only("reason")` explaining why the test
  only applies to TPU and cannot be verified on GPU.

Tests that don't belong in this file:

- Errors that crash or raise on GPU.
- Framework mechanism and execution flow tests (e.g. compilation caching) where
  error raising is incidental.
- Internal utility or test harness tests.
- Anything whose main focus isn't the actual error message contract.
"""

import collections
from collections.abc import Callable, Mapping, Sequence
import contextlib
import inspect
import json
import os
import pathlib
import re
import shutil
import tempfile
import threading
import time
import types
from typing import Any, Final, TypeAlias
from unittest import mock
from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch._subclasses import fake_tensor
import torch.distributed as dist
import torch.export
from torch.fx.experimental.proxy_tensor import make_fx
import torch.multiprocessing as mp
from torch.nn.attention import flex_attention
from torch.testing._internal.distributed import fake_pg
from torch.tpu import distributed  # pyrefly: ignore[missing-import]
from torch.utils import _pytree as pytree
from torch.utils import checkpoint
from torch_tpu._internal import batch_transfer
from torch_tpu._internal import dynamism
from torch_tpu._internal import env
from torch_tpu._internal import env_utils
from torch_tpu._internal import execution_mode
from torch_tpu._internal import pallas
from torch_tpu._internal import testing as tt_testing
from torch_tpu._internal.compile import flex_attention as tpu_flex_attention
from torch_tpu._internal.compile import split_compiler
from torch_tpu._internal.compile import tpu_torch_compile
from torch_tpu._internal.compile.compiler import StaticCompiler
from torch_tpu._internal.device import _device_ops_backend
from torch_tpu._internal.distributed import collective_ops
from torch_tpu._internal.distributed import distributed as internal_distributed
from torch_tpu._internal.distributed import spmd_util
from torch_tpu._internal.export import export as torch_tpu_export
from torch_tpu._internal.pallas import tpu_torch_pallas
from torch_tpu._internal.sync import sync
from torch_tpu._internal.utils import hardware
from torch_tpu._internal.utils import test_utils as utils
from torch_tpu._internal.distributed import multiprocessing
from tests import error_testing as et
from tests.distributed import distributed_utils

EagerMode: TypeAlias = execution_mode.EagerMode
_EagerMode: TypeAlias = execution_mode._EagerMode


def setUpModule():
  """Called by absltest after flags are parsed and before tests are run."""
  et.set_up_module()


def _ensure_ao_ops_registered() -> None:
  """Ensures activation offload ops are registered, skipping test if unavailable."""
  try:
    # pylint: disable=g-import-not-at-top
    from torch._functorch._activation_offloading import offload_ops
    # Reference offload_ops to prevent a lint warning. The import is required
    # to register the offload custom ops.
    _ = offload_ops
  except ImportError:
    raise absltest.SkipTest(
        "torch._functorch._activation_offloading.offload_ops is not available"
        " in this PyTorch version"
    )


def _call_fused_optimizer(
    op_kind: str,
    params: list[torch.Tensor],
    grads: list[torch.Tensor],
    state1: list[torch.Tensor],
    state2: list[torch.Tensor],
    steps: list[torch.Tensor],
    lr: float | torch.Tensor | None = None,
    **kwargs: Any,
) -> None:
  """Calls an in-place fused optimizer op with default hyperparameters.

  Args:
    op_kind: One of "adam", "adamw", "adagrad", or "sgd".
    params: The parameters to update.
    grads: The gradients of `params`.
    state1: The first state buffers: `exp_avgs` for Adam and AdamW, `state_sums`
      for Adagrad. Unused by SGD.
    state2: The `exp_avg_sqs` buffers of Adam and AdamW. Unused otherwise.
    steps: The `state_steps` tensors. Unused by SGD.
    lr: The learning rate. A tensor selects the `tensor_lr` overload. Defaults
      to the learning rate that the optimizer's Python class defaults to.
    **kwargs: Other arguments to forward, such as `grad_scale` and `found_inf`.
  """
  overload = "tensor_lr" if isinstance(lr, torch.Tensor) else "default"
  if op_kind in ("adam", "adamw"):
    getattr(getattr(torch.ops.aten, f"_fused_{op_kind}_"), overload)(
        params,
        grads,
        state1,
        state2,
        [],
        steps,
        lr=1e-3 if lr is None else lr,
        beta1=0.9,
        beta2=0.999,
        weight_decay=0.0,
        eps=1e-8,
        amsgrad=False,
        maximize=False,
        **kwargs,
    )
  elif op_kind == "adagrad":
    getattr(torch.ops.aten._fused_adagrad_, overload)(
        params,
        grads,
        state1,
        steps,
        lr=0.1 if lr is None else lr,
        lr_decay=0.0,
        weight_decay=0.0,
        eps=1e-10,
        maximize=False,
        **kwargs,
    )
  else:
    getattr(torch.ops.aten._fused_sgd_, overload)(
        params,
        grads,
        [],
        weight_decay=0.0,
        momentum=0.0,
        lr=0.1 if lr is None else lr,
        dampening=0.0,
        nesterov=False,
        maximize=False,
        is_first_step=False,
        **kwargs,
    )


class TpuOnlyErrorTest(et.TpuOnlyErrorTestBase):
  """Tests error messages on TPU."""

  @et.why_tpu_only("StaticCompiler buffer donation is TPU-specific.")
  def test_static_compiler_buffer_donation_runtime_error(self):
    def double(x):
      return x * 2

    x = torch.randn(3, 5, device=et.device())
    executable = StaticCompiler()(make_fx(double)(x), [x], donated_inputs=[0])
    # Because executable execution is asynchronous on TPU, querying the
    # donated input buffer immediately after invocation without synchronizing
    # the output resulted in a race condition where the input buffer had not
    # yet been donated on device. Therefore we synchronize to host here.
    out = executable(x)
    out.cpu()

    with et.assert_raises_message(
        RuntimeError,
        tpu=re.compile(
            r"to_copy\(\): cannot start a device to host copy from a donated or"
            r" deleted buffer",
            re.DOTALL,
        ),
    ):
      x.cpu()

  @et.why_tpu_only(
      "TPU stores float4_e2m1fn_x2 with its last dimension unpacked."
  )
  def test_chunk_cat_float4(self):
    t = torch.empty(4, 2, dtype=torch.float4_e2m1fn_x2, device=et.device())
    out = torch.empty(2, 4, dtype=torch.float4_e2m1fn_x2, device=et.device())
    with et.assert_raises_message(
        NotImplementedError,
        tpu="""chunk_cat(): not implemented for float4_e2m1fn_x2""",
    ):
      torch._chunk_cat([t], 0, 2, out=out)

  @et.why_tpu_only("Bounded dynamism is a TorchTPU feature.")
  def test_chunk_cat_dynamic_input(self):
    t = torch.zeros(8, 4, device=et.device())
    dynamism.mark_dynamic(t, 0, 2, 8)
    out = torch.empty(0, device=et.device())
    with et.assert_raises_message(
        NotImplementedError,
        tpu="""chunk_cat(): not implemented for inputs with dynamic dimensions""",
    ):
      torch._chunk_cat([t], 0, 2, out=out)

  @et.why_tpu_only("Bounded dynamism is a TorchTPU feature.")
  def test_chunk_cat_deferred_dynamic_input(self):
    with execution_mode.set_eager_mode(EagerMode.DEFER_AND_FUSE):
      t = torch.zeros(8, 4, device=et.device())
      dynamism.mark_dynamic(t, 0, 2, 8)
      out = torch.empty(0, device=et.device())
      with et.assert_raises_message(
          NotImplementedError,
          tpu="""chunk_cat(): not implemented for inputs with dynamic dimensions""",
      ):
        # t + 1 is not materialized yet, so the op builder sees its dynamic
        # dimension; cpu() triggers the build.
        torch._chunk_cat([t + 1], 0, 2, out=out)
        out.cpu()

  @et.why_tpu_only("On-device layouts only exist for TPU tensors.")
  def test_compiled_program_rejects_input_in_another_layout(self):
    @torch.compile(backend="tpu", fullgraph=True)
    def add_one(x):
      return x + 1.0

    t = torch.ones(128, 128)
    # The first call compiles the program for the default row-major layout.
    add_one(t.to(et.device())).cpu()

    # Column-major, which takes as many bytes as the default layout.
    layout = torch.tpu.TpuLayout(minor_to_major=[0, 1], tiles=[[8, 128]])
    with torch.tpu.LayoutContext(layout):
      x = t.to(et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""failed to enqueue execution for task_name=anonymous: expected argument 0 to have on-device layout {1,0:T(8,128)}, which the program was compiled for, got {0,1:T(8,128)} (a tensor's layout can change after compilation, e.g. through copy_())""",
    ):
      add_one(x).cpu()

  @parameterized.named_parameters(
      (
          "minor_to_major_too_short",
          (128, 128),
          [0],
          [[8, 128]],
          0,
          """to_copy(): expected minor_to_major of the TpuLayout to be a permutation of the dimensions of the 2D tensor, got [0]""",
      ),
      (
          "minor_to_major_duplicate",
          (128, 128),
          [0, 0],
          [[8, 128]],
          0,
          """to_copy(): expected minor_to_major of the TpuLayout to be a permutation of the dimensions of the 2D tensor, got [0, 0]""",
      ),
      (
          "minor_to_major_out_of_range",
          (128, 128),
          [2, 0],
          [[8, 128]],
          0,
          """to_copy(): expected minor_to_major of the TpuLayout to be a permutation of the dimensions of the 2D tensor, got [2, 0]""",
      ),
      (
          "tile_rank_too_large_0d",
          (),
          [],
          [[8, 128]],
          0,
          """to_copy(): expected tile of the TpuLayout to have 1 dimension, got tile [8, 128]""",
      ),
      (
          "tile_rank_too_large_1d",
          (128,),
          [0],
          [[8, 128]],
          0,
          """to_copy(): expected tile of the TpuLayout to have 1 dimension, got tile [8, 128]""",
      ),
      (
          "tile_rank_too_large_1d_nested",
          (1024,),
          [0],
          [[128], [2, 1, 1]],
          0,
          """to_copy(): expected tile of the TpuLayout to have between 1 and 2 dimensions, got tile [2, 1, 1]""",
      ),
      (
          "tile_rank_too_large",
          (128, 128),
          [1, 0],
          [[8, 128, 2]],
          0,
          """to_copy(): expected tile of the TpuLayout to have between 1 and 2 dimensions, got tile [8, 128, 2]""",
      ),
      (
          "tile_empty",
          (128, 128),
          [1, 0],
          [[]],
          0,
          """to_copy(): expected tile of the TpuLayout to have between 1 and 2 dimensions, got tile []""",
      ),
      (
          "tile_dimension_not_positive",
          (128, 128),
          [1, 0],
          [[0, 128]],
          0,
          """to_copy(): expected tile dimensions of the TpuLayout to be > 0, got tile [0, 128]""",
      ),
      (
          "element_size_in_bits_negative",
          (128, 128),
          [1, 0],
          [[8, 128]],
          -1,
          """to_copy(): expected element_size_in_bits of the TpuLayout to be >= 0, got -1""",
      ),
  )
  @et.why_tpu_only("TpuLayout and LayoutContext are TPU-specific APIs.")
  def test_layout_context_invalid_layout(
      self, shape, minor_to_major, tiles, element_size_in_bits, message
  ):
    t = torch.ones(shape)
    layout = torch.tpu.TpuLayout(
        minor_to_major=minor_to_major,
        tiles=tiles,
        element_size_in_bits=element_size_in_bits,
    )
    with et.assert_raises_message(RuntimeError, tpu=message):
      with torch.tpu.LayoutContext(layout):
        t.to(et.device())

  @parameterized.named_parameters(
      ("float64", torch.float64, "float64"),
      ("complex128", torch.complex128, "complex128"),
  )
  @et.why_tpu_only("The TPU Eigh solver is limited to single precision.")
  def test_linalg_eigh_double_precision(self, dtype, dtype_name):
    matrix = torch.empty((2, 2), dtype=dtype, device=et.device())

    with et.assert_raises_message(
        NotImplementedError,
        tpu=f"""linalg_eigh(): expected the input dtype to be float32 or complex64, got {dtype_name}""",
    ):
      torch.linalg.eigh(matrix)

  @et.why_tpu_only(
      "TPU masked_scatter uses int32 source offsets. GPU supports larger"
      " offsets."
  )
  def test_masked_scatter_input_too_large(self):
    """Tests masked_scatter_ rejects an input larger than int32."""
    t = torch.empty(2**31, device=et.device(), dtype=torch.float32)
    mask = torch.zeros(1, device=et.device(), dtype=torch.bool)
    source = torch.ones(1, device=et.device(), dtype=torch.float32)

    with et.assert_raises_message(
        RuntimeError,
        tpu="""masked_scatter_(): expected the input to contain at most 2147483647 elements because masked_scatter_ uses int32 source offsets, got 2147483648""",
    ):
      torch.masked_scatter(t, mask, source)

  @et.why_tpu_only("For testing TPU op dispatching.")
  def test_prod_with_op_dispatch_failure(self):
    """Tests that prod() bubbles up errors in op dispatching."""

    tt_testing.set_op_dispatch_failure("prod", "my error")
    t1 = torch.ones(2, 3, device=et.device(), dtype=torch.float32)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""prod(): my error""",
    ):
      torch.prod(t1).to("cpu")

  @et.why_tpu_only("Can only test op dispatch failure in a TPU test.")
  def test_prod_out_with_op_dispatch_failure(self):
    """Tests that prod() bubbles up errors in op dispatching."""

    tt_testing.set_op_dispatch_failure("prod", "my error")
    t1 = torch.ones(2, 3, device=et.device(), dtype=torch.float32)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""prod(): my error""",
    ):
      torch.prod(t1, dim=1, out=torch.zeros_like(t1)).to("cpu")

  @et.why_tpu_only("Can only test op dispatch failure in a TPU test.")
  def test_nonzero_with_op_dispatch_failure(self):
    """Tests that nonzero() bubbles up errors in op dispatching."""

    tt_testing.set_op_dispatch_failure("nonzero", "my error")
    t1 = torch.ones(2, 3, device="tpu")
    with et.assert_raises_message(
        RuntimeError,
        tpu="""nonzero(): my error""",
    ):
      out = torch.nonzero(t1)
      out.to("cpu")

  @et.why_tpu_only("Can only test op dispatch failure in a TPU test.")
  def test_nonzero_out_with_op_dispatch_failure(self):
    """Tests that nonzero() bubbles up errors in op dispatching."""

    tt_testing.set_op_dispatch_failure("nonzero", "my error")
    t1 = torch.ones(2, 3, device="tpu")
    with et.assert_raises_message(
        RuntimeError,
        tpu="""nonzero(): my error""",
    ):
      out = torch.zeros(1, 3, device="tpu", dtype=torch.long)
      torch.nonzero(t1, out=out)
      out.to("cpu")

  @et.why_tpu_only("Can only test op dispatch failure in a TPU test.")
  def test_nonzero_size_with_op_dispatch_failure(self):
    """Tests that nonzero_size() bubbles up errors in op dispatching."""

    tt_testing.set_op_dispatch_failure("nonzero_size", "my error")
    t1 = torch.ones(2, 3, device="tpu")
    with et.assert_raises_message(
        RuntimeError,
        tpu="""nonzero(): my error""",
    ):
      out = torch.nonzero(t1)
      out.to("cpu")

  @et.why_tpu_only("Can only test op dispatch failure in a TPU test.")
  def test_nonzero_out_size_with_op_dispatch_failure(self):
    """Tests that nonzero_size() bubbles up errors in op dispatching."""

    tt_testing.set_op_dispatch_failure("nonzero_size", "my error")
    t1 = torch.ones(2, 3, device="tpu")
    with et.assert_raises_message(
        RuntimeError,
        tpu="""nonzero(): my error""",
    ):
      out = torch.zeros(1, 3, device="tpu", dtype=torch.long)
      torch.nonzero(t1, out=out)
      out.to("cpu")

  @et.why_tpu_only("Can only test op dispatch failure in a TPU test.")
  def test_topk_with_op_dispatch_failure(self):
    """Tests that topk() bubbles up errors in op dispatching."""

    tt_testing.set_op_dispatch_failure("topk", "my error")
    t1 = torch.ones(2, 3, device=et.device(), dtype=torch.float32)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""topk(): my error""",
    ):
      values, indices = torch.topk(t1, 2)
      values.to("cpu")
      indices.to("cpu")

  @et.why_tpu_only("TODO: support _unique2(sorted=False) on TPU.")
  def test_unique2_unsupported_sorted(self):
    """Tests unique2 fails if sorted=False."""
    t = torch.ones(2, 3, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""unique2(): sorted=False is not yet supported""",
    ):
      torch.ops.aten._unique2(
          t, sorted=False, return_inverse=True, return_counts=True
      ).to("cpu")

  @et.why_tpu_only("Can only test op dispatch failure in a TPU test.")
  def test_index_put_with_op_dispatch_failure(self):
    """Tests that index_put() bubbles up errors in op dispatching."""

    tt_testing.set_op_dispatch_failure("index_put_", "my error")
    t = torch.tensor([0, 1], device="tpu")
    with et.assert_raises_message(
        RuntimeError,
        tpu="""index_put_(): my error""",
    ):
      torch.index_put_(
          t,
          (torch.tensor([0], device="tpu"),),
          torch.tensor([0], device="tpu"),
      )
      t.to("cpu")

  @et.why_tpu_only("Can only test op dispatch failure in a TPU test.")
  def test_index_put_bool_mask_with_op_dispatch_failure(self):
    """Tests that index_put() bubbles up errors in op dispatching."""

    tt_testing.set_op_dispatch_failure("index_put_", "my error")
    t = torch.tensor([0, 1], device="tpu")
    with et.assert_raises_message(
        RuntimeError,
        tpu="""index_put_(): my error""",
    ):
      torch.index_put_(
          t,
          (torch.tensor([True, False], device="tpu"),),
          torch.tensor(1, device="tpu"),
      )
      t.to("cpu")

  @parameterized.parameters("cpu", "tpu")
  @et.why_tpu_only(
      "PyTorch still accepts uint8 indices as a deprecated mask, while TorchTPU"
      " rejects them like masked_fill, masked_select and masked_scatter."
  )
  def test_index_uint8_indices(self, index_device):
    """Tests that index() rejects uint8 index tensors."""
    x = torch.zeros(4, 3, device="tpu")
    index = torch.tensor([1, 0, 1, 1], dtype=torch.uint8, device=index_device)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""index(): expected index tensors to have dtype bool, int32, or int64, got uint8 at index 0; indexing with uint8 tensors is deprecated in PyTorch and not supported in TorchTPU, use bool tensors instead""",
    ):
      x[index].to("cpu")

  @parameterized.parameters("cpu", "tpu")
  @et.why_tpu_only(
      "PyTorch still accepts uint8 indices as a deprecated mask, while TorchTPU"
      " rejects them like masked_fill, masked_select and masked_scatter."
  )
  def test_index_put_uint8_indices(self, index_device):
    """Tests that index_put_() rejects uint8 index tensors."""
    x = torch.zeros(4, 3, device="tpu")
    index = torch.tensor([1, 0, 1, 1], dtype=torch.uint8, device=index_device)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""index_put_(): expected index tensors to have dtype bool, int32, or int64, got uint8 at index 0; indexing with uint8 tensors is deprecated in PyTorch and not supported in TorchTPU, use bool tensors instead""",
    ):
      x.index_put_([index], torch.ones(3, 3, device="tpu"))
      x.to("cpu")

  @et.why_tpu_only(
      "Deliberate divergence: PyTorch accepts a trailing `:` past the last"
      " dimension for a single-element CPU value with accumulate=False through"
      " its masked_fill fast path, while TorchTPU rejects it consistently."
  )
  def test_index_put_trailing_slice_exceeds_dims_with_cpu_scalar_value(self):
    """Tests index_put_() with a trailing `:` and a single-element CPU value."""
    with et.assert_raises_message(
        IndexError,
        tpu="""index_put_(): too many indices for tensor of dimension 3""",
    ):
      torch.ops.aten.index_put_(
          torch.zeros(2, 3, 4, device="tpu"),
          [None, torch.ones(3, 4, dtype=torch.bool, device="tpu"), None],
          torch.tensor(1.0),
          False,
      )

  @et.why_tpu_only("The behavior is undefined on CPU.")
  def test_index_put_with_assign_buffer_to_at_tensor_failure(self):
    """Tests that index_put() bubbles up the error from AssignBufferToAtTensor.

    The test uses overlapping views to trigger the error. The tensor 't' below
    has overlapping views. This test passes on CPU but is undefined behavior.
    On TPU, an error is raised.
    """

    t = torch.arange(5.0, device=et.device()).as_strided((3, 3), (1, 1))
    with et.assert_raises_message(
        RuntimeError,
        tpu="""index_put_(): inplace writes to overlapping views are undefined behavior and are not supported.
Because multiple logical tensor indices point to the same buffer elements, writes from multiple indices may overwrite each other.
Please use clone() or contiguous() to copy the tensor before writing""",
    ):
      torch.index_put_(
          t,
          (
              torch.tensor([0], device=et.device(), dtype=torch.long),
              torch.tensor([0], device=et.device(), dtype=torch.long),
          ),
          torch.tensor(0.0, device=et.device()),
      )

  @et.why_tpu_only("The behavior is undefined on CPU.")
  def test_index_copy_with_assign_buffer_to_at_tensor_failure(self):
    """Tests that index_copy() bubbles up the error from AssignBufferToAtTensor.

    The test uses overlapping views to trigger the error. The tensor 't' below
    has overlapping views. This test passes on CPU but is undefined behavior.
    On TPU, an error is raised.
    """

    t = torch.arange(5.0, device=et.device()).as_strided((3, 3), (1, 1))
    self_tensor = torch.zeros(3, 3, device=et.device())
    index = torch.tensor([0], device=et.device(), dtype=torch.long)
    source = torch.ones(1, 3, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""index_copy(): inplace writes to overlapping views are undefined behavior and are not supported.
Because multiple logical tensor indices point to the same buffer elements, writes from multiple indices may overwrite each other.
Please use clone() or contiguous() to copy the tensor before writing""",
    ):
      torch.index_copy(self_tensor, 0, index, source, out=t)

  @et.why_tpu_only("TODO: support complex32 on TPU.")
  def test_dtype_complex32_unsupported(self):
    with et.assert_raises_message(
        RuntimeError,
        tpu="""empty(): TorchTPU does not yet support dtype complex32""",
    ):
      torch.empty(2, dtype=torch.complex32, device="tpu")

  @et.why_tpu_only("TODO: support complex32 on TPU.")
  def test_empty_strided(self):
    with et.assert_raises_message(
        RuntimeError,
        tpu="""empty_strided(): TorchTPU does not yet support dtype complex32""",
    ):
      torch.empty_strided((2,), (1,), dtype=torch.complex32, device="tpu")

  @et.why_tpu_only("TODO: support complex32 on TPU.")
  def test_tensor_factories_complex32_unsupported(self):
    t = torch.empty((2, 3), dtype=torch.float32, device=et.device())
    for op_name, fn in (
        (
            "zeros",
            lambda: torch.zeros(
                (2, 3), dtype=torch.complex32, device=et.device()
            ),
        ),
        (
            "ones",
            lambda: torch.ones(
                (2, 3), dtype=torch.complex32, device=et.device()
            ),
        ),
        (
            "full",
            lambda: torch.full(
                (2, 3), 1.0, dtype=torch.complex32, device=et.device()
            ),
        ),
        ("zeros_like", lambda: torch.zeros_like(t, dtype=torch.complex32)),
        ("ones_like", lambda: torch.ones_like(t, dtype=torch.complex32)),
        ("full_like", lambda: torch.full_like(t, 1.0, dtype=torch.complex32)),
        ("new_zeros", lambda: t.new_zeros((2, 3), dtype=torch.complex32)),
        ("new_ones", lambda: t.new_ones((2, 3), dtype=torch.complex32)),
        ("new_full", lambda: t.new_full((2, 3), 1.0, dtype=torch.complex32)),
    ):
      with et.assert_raises_message(
          NotImplementedError,
          tpu=f"""{op_name}(): TorchTPU does not yet support dtype complex32""",
      ):
        fn()

  @et.why_tpu_only(
      "TPU stores each float4_e2m1fn_x2 element as two unpacked values along"
      " a packed dimension, so it needs at least one dimension; GPU stores the"
      " packed bytes."
  )
  def test_empty_float4_0d(self):
    """Tests that creating a 0D float4_e2m1fn_x2 tensor fails."""
    with et.assert_raises_message(
        RuntimeError,
        tpu="""empty(): expected float4_e2m1fn_x2 tensors to be at least 1D, got 0D""",
    ):
      torch.empty((), dtype=torch.float4_e2m1fn_x2, device=et.device())

  @et.why_tpu_only(
      "ResolveTpuLayout packed-dimension contiguity check is TPU-specific."
  )
  def test_fp4_non_contiguous_packed_dim_view_raises(self):
    """Tests that a float4_e2m1fn_x2 view with non-contiguous packed dim fails."""
    x = torch.empty((2, 4), dtype=torch.float4_e2m1fn_x2, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""to_copy(): expected packed dimension to be contiguous (stride 1) for float4_e2m1fn_x2 view, got strides [4, 2]""",
    ):
      x[:, ::2].cpu()

  @parameterized.named_parameters(
      ("bool_bool", False, True, "bool", "bool"),
      ("int_bool", 0, True, "int64", "bool"),
      ("bool_float", False, 1.5, "bool", "float64"),
  )
  @et.why_tpu_only("TODO: investigate why this is TPU-only.")
  def test_histc_bounds_unsupported_dtype(
      self, min_val, max_val, min_type, max_type
  ):
    """Tests that torch.histc() fails when the bounds have an unsupported dtype."""
    t = torch.tensor([0, 0], device=et.device(), dtype=torch.float32)
    with et.assert_raises_message(
        RuntimeError,
        tpu=f"""histc(): expected min and max to be float or int type, got {min_type} and {max_type}""",
    ):
      torch.histc(t, min=min_val, max=max_val)

  @et.why_tpu_only("TODO: investigate why this is TPU-only.")
  def test_dynamic_arange_unsupported_dtype(self):
    """Tests that torch.ops.tpu._dynamic_arange() fails with bool."""
    device = et.device()
    start = torch.tensor(0, device=device, dtype=torch.int32)
    end = torch.tensor(5, device=device, dtype=torch.int32)
    step = torch.tensor(1, device=device, dtype=torch.int32)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""dynamic_arange(): expected float or int dtype, got bool""",
    ):
      torch.ops.tpu._dynamic_arange(start, end, step, 5, torch.bool)

  @et.why_tpu_only("TODO: investigate why this is TPU-only.")
  def test_dynamic_arange_invalid_start_dim(self):
    """Tests that torch.ops.tpu._dynamic_arange() fails if start is 1D."""
    device = et.device()
    start = torch.tensor([0], device=device, dtype=torch.int32)
    end = torch.tensor(5, device=device, dtype=torch.int32)
    step = torch.tensor(1, device=device, dtype=torch.int32)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""dynamic_arange(): expected a 0D tensor for start, got 1D tensor""",
    ):
      torch.ops.tpu._dynamic_arange(start, end, step, 5, torch.int32)

  @et.why_tpu_only("TODO: investigate why this is TPU-only.")
  def test_dynamic_arange_invalid_end_dim(self):
    """Tests that torch.ops.tpu._dynamic_arange() fails if end is 1D."""
    device = et.device()
    start = torch.tensor(0, device=device, dtype=torch.int32)
    end = torch.tensor([5], device=device, dtype=torch.int32)
    step = torch.tensor(1, device=device, dtype=torch.int32)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""dynamic_arange(): expected a 0D tensor for end, got 1D tensor""",
    ):
      torch.ops.tpu._dynamic_arange(start, end, step, 5, torch.int32)

  @et.why_tpu_only("TODO: investigate why this is TPU-only.")
  def test_dynamic_arange_invalid_step_dim(self):
    """Tests that torch.ops.tpu._dynamic_arange() fails if step is 1D."""
    device = et.device()
    start = torch.tensor(0, device=device, dtype=torch.int32)
    end = torch.tensor(5, device=device, dtype=torch.int32)
    step = torch.tensor([1], device=device, dtype=torch.int32)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""dynamic_arange(): expected a 0D tensor for step, got 1D tensor""",
    ):
      torch.ops.tpu._dynamic_arange(start, end, step, 5, torch.int32)

  @et.why_tpu_only(
      "The op dynamic_broadcast is TPU only for internal use in"
      " torch.compile()."
  )
  def test_dynamic_broadcast_shape_size_mismatch(self):
    device = et.device()
    x = torch.tensor([1.0, 2.0], device=device)
    shape = [torch.tensor(3, device=device, dtype=torch.int32)]
    broadcast_dims = [1]
    static_shape = [3, 2]
    is_dynamic = [True, False]
    with et.assert_raises_message(
        RuntimeError,
        tpu="""dynamic_broadcast(): expected shape list size to match static_shape size, got shape list size 1 and static_shape size 2""",
    ):
      torch.ops.tpu._dynamic_broadcast(
          x, shape, broadcast_dims, static_shape, is_dynamic
      )

  @et.why_tpu_only(
      "The op dynamic_broadcast is TPU only for internal use in"
      " torch.compile()."
  )
  def test_dynamic_broadcast_is_dynamic_size_mismatch(self):
    device = et.device()
    x = torch.tensor([1.0, 2.0], device=device)
    shape = [
        torch.tensor(3, device=device, dtype=torch.int32),
        torch.tensor(2, device=device, dtype=torch.int32),
    ]
    broadcast_dims = [1]
    static_shape = [3, 2]
    is_dynamic = [True]
    with et.assert_raises_message(
        RuntimeError,
        tpu="""dynamic_broadcast(): expected is_dynamic size to match static_shape size, got is_dynamic size 1 and static_shape size 2""",
    ):
      torch.ops.tpu._dynamic_broadcast(
          x, shape, broadcast_dims, static_shape, is_dynamic
      )

  @et.why_tpu_only(
      "The op dynamic_broadcast is TPU only for internal use in"
      " torch.compile()."
  )
  def test_dynamic_broadcast_shape_not_0d(self):
    device = et.device()
    x = torch.tensor([1.0, 2.0], device=device)
    shape = [
        torch.tensor([3], device=device, dtype=torch.int32),
        torch.tensor(2, device=device, dtype=torch.int32),
    ]
    broadcast_dims = [1]
    static_shape = [3, 2]
    is_dynamic = [True, False]
    with et.assert_raises_message(
        RuntimeError,
        tpu="""dynamic_broadcast(): expected shape tensor at index 0 to be a 0D (scalar) tensor, got 1D tensor""",
    ):
      torch.ops.tpu._dynamic_broadcast(
          x, shape, broadcast_dims, static_shape, is_dynamic
      )

  @et.why_tpu_only(
      "The op dynamic_broadcast is TPU only for internal use in"
      " torch.compile()."
  )
  def test_dynamic_broadcast_shape_not_int32(self):
    device = et.device()
    x = torch.tensor([1.0, 2.0], device=device)
    shape = [
        torch.tensor(3.0, device=device, dtype=torch.float32),
        torch.tensor(2, device=device, dtype=torch.int32),
    ]
    broadcast_dims = [1]
    static_shape = [3, 2]
    is_dynamic = [True, False]
    with et.assert_raises_message(
        RuntimeError,
        tpu="""dynamic_broadcast(): expected shape to be a list of int32 tensors, got float32 tensor at index 0""",
    ):
      torch.ops.tpu._dynamic_broadcast(
          x, shape, broadcast_dims, static_shape, is_dynamic
      )

  @et.why_tpu_only(
      "The op dynamic_broadcast is TPU only for internal use in"
      " torch.compile()."
  )
  def test_dynamic_broadcast_broadcast_dims_size_mismatch(self):
    device = et.device()
    x = torch.tensor([1.0, 2.0], device=device)
    shape = [
        torch.tensor(3, device=device, dtype=torch.int32),
        torch.tensor(2, device=device, dtype=torch.int32),
    ]
    broadcast_dims = [1, 0]
    static_shape = [3, 2]
    is_dynamic = [True, False]
    with et.assert_raises_message(
        RuntimeError,
        tpu="""dynamic_broadcast(): expected broadcast_dims size to match input rank, got broadcast_dims size 2 and input rank 1""",
    ):
      torch.ops.tpu._dynamic_broadcast(
          x, shape, broadcast_dims, static_shape, is_dynamic
      )

  @et.why_tpu_only(
      "The op dynamic_broadcast is TPU only for internal use in"
      " torch.compile()."
  )
  def test_dynamic_broadcast_broadcast_dims_out_of_range(self):
    device = et.device()
    x = torch.tensor([1.0, 2.0], device=device)
    shape = [
        torch.tensor(3, device=device, dtype=torch.int32),
        torch.tensor(2, device=device, dtype=torch.int32),
    ]
    broadcast_dims = [2]
    static_shape = [3, 2]
    is_dynamic = [True, False]
    with et.assert_raises_message(
        RuntimeError,
        tpu="""dynamic_broadcast(): expected broadcast_dims to be in range [0, 2), got 2 for broadcast dim at index 0""",
    ):
      torch.ops.tpu._dynamic_broadcast(
          x, shape, broadcast_dims, static_shape, is_dynamic
      )

  @et.why_tpu_only(
      "The op dynamic_slice is TPU only for internal use in torch.compile()."
  )
  def test_dynamic_slice_start_indices_size_mismatch(self):
    device = et.device()
    x = torch.ones((2, 3), device=device)
    start_indices = [torch.tensor(0, device=device, dtype=torch.int32)]
    slice_sizes = [1, 2]
    with et.assert_raises_message(
        RuntimeError,
        tpu="""dynamic_slice(): expected start_indices list size to match input number of dimensions, got start_indices size 1 and input number of dimensions 2""",
    ):
      torch.ops.tpu._dynamic_slice(x, start_indices, slice_sizes)

  @et.why_tpu_only(
      "The op dynamic_slice is TPU only for internal use in torch.compile()."
  )
  def test_dynamic_slice_slice_sizes_size_mismatch(self):
    device = et.device()
    x = torch.ones((2, 3), device=device)
    start_indices = [
        torch.tensor(0, device=device, dtype=torch.int32),
        torch.tensor(0, device=device, dtype=torch.int32),
    ]
    slice_sizes = [1]
    with et.assert_raises_message(
        RuntimeError,
        tpu="""dynamic_slice(): expected slice_sizes size to match input number of dimensions, got slice_sizes size 1 and input number of dimensions 2""",
    ):
      torch.ops.tpu._dynamic_slice(x, start_indices, slice_sizes)

  @et.why_tpu_only(
      "The op dynamic_slice is TPU only for internal use in torch.compile()."
  )
  def test_dynamic_slice_start_indices_not_0d(self):
    device = et.device()
    x = torch.ones((2, 3), device=device)
    start_indices = [
        torch.tensor([0], device=device, dtype=torch.int32),
        torch.tensor(0, device=device, dtype=torch.int32),
    ]
    slice_sizes = [1, 2]
    with et.assert_raises_message(
        RuntimeError,
        tpu="""dynamic_slice(): expected start_indices tensor at index 0 to be a 0D (scalar) tensor, got 1D tensor""",
    ):
      torch.ops.tpu._dynamic_slice(x, start_indices, slice_sizes)

  @et.why_tpu_only(
      "The op dynamic_slice is TPU only for internal use in torch.compile()."
  )
  def test_dynamic_slice_start_indices_not_int32_or_int64(self):
    device = et.device()
    x = torch.ones((2, 3), device=device)
    start_indices = [
        torch.tensor(0.0, device=device, dtype=torch.float32),
        torch.tensor(0, device=device, dtype=torch.int32),
    ]
    slice_sizes = [1, 2]
    with et.assert_raises_message(
        RuntimeError,
        tpu="""dynamic_slice(): expected start_indices to be a list of int32 or int64 tensors, got float32 tensor at index 0""",
    ):
      torch.ops.tpu._dynamic_slice(x, start_indices, slice_sizes)

  @et.why_tpu_only(
      "The op dynamic_slice is TPU only for internal use in torch.compile()."
  )
  def test_dynamic_slice_start_indices_mixed_dtypes(self):
    device = et.device()
    x = torch.ones((2, 3), device=device)
    start_indices = [
        torch.tensor(0, device=device, dtype=torch.int32),
        torch.tensor(0, device=device, dtype=torch.int64),
    ]
    slice_sizes = [1, 2]
    with et.assert_raises_message(
        RuntimeError,
        tpu="""dynamic_slice(): expected all start_indices to have the same dtype, got int32 at index 0 but int64 at index 1""",
    ):
      torch.ops.tpu._dynamic_slice(x, start_indices, slice_sizes)

  @et.why_tpu_only(
      "The op dynamic_slice is TPU only for internal use in torch.compile()."
  )
  def test_dynamic_slice_slice_sizes_negative(self):
    device = et.device()
    x = torch.ones((2, 3), device=device)
    start_indices = [
        torch.tensor(0, device=device, dtype=torch.int32),
        torch.tensor(0, device=device, dtype=torch.int32),
    ]
    slice_sizes = [-1, 2]
    with et.assert_raises_message(
        RuntimeError,
        tpu="""dynamic_slice(): expected slice_sizes at index 0 to be in range [0, 2], got -1""",
    ):
      torch.ops.tpu._dynamic_slice(x, start_indices, slice_sizes)

  @et.why_tpu_only(
      "The op dynamic_slice is TPU only for internal use in torch.compile()."
  )
  def test_dynamic_slice_slice_sizes_exceeds_input_size(self):
    device = et.device()
    x = torch.ones((2, 3), device=device)
    start_indices = [
        torch.tensor(0, device=device, dtype=torch.int32),
        torch.tensor(0, device=device, dtype=torch.int32),
    ]
    slice_sizes = [5, 2]
    with et.assert_raises_message(
        RuntimeError,
        tpu="""dynamic_slice(): expected slice_sizes at index 0 to be in range [0, 2], got 5""",
    ):
      torch.ops.tpu._dynamic_slice(x, start_indices, slice_sizes)

  @et.why_tpu_only("TODO: investigate why this is TPU-only.")
  def test_set_invalid_metadata(self):
    t = torch.zeros(1, device="tpu", dtype=torch.float32)
    source = torch.arange(8, device="tpu", dtype=torch.float32)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""set_(): expected the number of bytes required by the given arguments to be <= 32 (actual storage size), got 64""",
    ):
      t.set_(source.untyped_storage(), storage_offset=0, size=[16], stride=[1])

  @et.why_tpu_only(
      "CPU sometimes allows OOB access (undefined behavior but no exception)"
  )
  def test_resize_materialization_error(self):
    """Materializing a tensor that has been resized down throws an error."""
    # This is not a supported operation on CPU either, but if and what message
    # gets thrown depends on how the elements are accessed.
    tensor = torch.arange(8, dtype=torch.float32, device="tpu")
    nbytes = tensor.untyped_storage().nbytes()
    tensor.untyped_storage().resize_(nbytes // 2)
    with et.assert_raises_message(
        IndexError,
        tpu="""add(): cannot read 32 bytes (8 elements of type float32 with an offset of 0 elements) from a storage buffer with 16 bytes""",
    ):
      (tensor + 1).cpu()

  @et.why_tpu_only(
      "CUDA set_.source_Tensor resizes shared untyped byte storage when sizes"
      " change instead of checking dtype"
  )
  def test_set_source_tensor_different_dtype_empty_self(self):
    dst = torch.empty(0, device=et.device(), dtype=torch.float32)
    source = torch.ones(4, device=et.device(), dtype=torch.int8)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""set_(): expected self and source to have the same dtype, got float32 and int8""",
    ):
      torch.ops.aten.set_.source_Tensor(dst, source)

  @parameterized.named_parameters(
      dict(
          testcase_name="float32",
          shape=(4,),
          dtype=torch.float32,
          required_bytes=16,
      ),
      dict(
          testcase_name="float4_e2m1fn_x2",
          shape=(3, 4),
          dtype=torch.float4_e2m1fn_x2,
          required_bytes=12,
      ),
  )
  @et.why_tpu_only(
      "CUDA set_.source_Tensor omits storage bounds validation when setting"
      " from a Tensor"
  )
  def test_set_tensor_storage_out_of_bounds(
      self,
      shape: tuple[int, ...],
      dtype: torch.dtype,
      required_bytes: int,
  ):
    dst_shape = (1, 2) if len(shape) == 2 else (2,)
    dst = torch.empty(dst_shape, device=et.device(), dtype=dtype)
    orig_stride = dst.stride()
    orig_ptr = dst.data_ptr()
    source = torch.empty(shape, device=et.device(), dtype=dtype)
    source.untyped_storage().resize_(0)
    with et.assert_raises_message(
        RuntimeError,
        tpu=f"""set_(): expected the number of bytes required by the given arguments to be <= 0 (actual storage size), got {required_bytes}""",
    ):
      dst.set_(source)
    self.assertEqual(dst.size(), dst_shape)
    self.assertEqual(dst.stride(), orig_stride)
    self.assertEqual(dst.dtype, dtype)
    self.assertEqual(dst.data_ptr(), orig_ptr)

  # Confirmed this test does NOT fail on cpu.
  @et.why_tpu_only("TODO: support complex dtypes in addmm on TPU.")
  def test_addmm_on_complex_input(self):
    complex_val = torch.complex(torch.tensor(1.0), torch.tensor(1.0))
    complex_val = complex_val.tile((2, 2))
    complex_val = complex_val.to(et.device())

    input_ = complex_val.clone()
    mat1 = complex_val.clone()
    mat2 = complex_val.clone()
    with et.assert_raises_message(
        NotImplementedError,
        tpu="""addmm(): complex dtypes are not yet supported""",
    ):
      torch.addmm(input_, mat1, mat2)

  @et.why_tpu_only(
      "TPU cummax uses int32 for the indices output. GPU supports larger"
      " indices."
  )
  def test_cummax_dimension_size_limit(self):
    """Tests cummax fails if dimension size has > 2^31-1 elements."""
    # Create an empty tensor with shape 2**31
    t = torch.empty(2**31, dtype=torch.float32, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""cummax_helper(): expected dimension size to be less than or equal to 2147483647, got 2147483648""",
    ):
      y, _ = torch.cummax(t, dim=0)
      y.cpu()

  @et.why_tpu_only(
      "TPU cummix uses int32 for the indices output. GPU supports larger"
      " indices."
  )
  def test_cummin_dimension_size_limit(self):
    """Tests cummin fails if dimension size has > 2^31-1 elements."""
    # Create an empty tensor with shape 2**31
    t = torch.empty(2**31, dtype=torch.float32, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""cummin_helper(): expected dimension size to be less than or equal to 2147483647, got 2147483648""",
    ):
      y, _ = torch.cummin(t, dim=0)
      y.cpu()

  @et.why_tpu_only("The behavior is undefined on CPU.")
  def test_index_add_with_assign_buffer_to_at_tensor_failure(self):
    """Tests that index_add() bubbles up the error from AssignBufferToAtTensor.

    The test uses overlapping views to trigger the error. The tensor 't' below
    has overlapping views. This test passes on CPU but is undefined behavior.
    On TPU, an error is raised.
    """

    t = torch.arange(5.0, device=et.device()).as_strided((3, 3), (1, 1))
    self_tensor = torch.zeros(3, 3, device=et.device())
    index = torch.tensor([0], device=et.device(), dtype=torch.long)
    source = torch.ones(1, 3, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""index_add(): inplace writes to overlapping views are undefined behavior and are not supported.
Because multiple logical tensor indices point to the same buffer elements, writes from multiple indices may overwrite each other.
Please use clone() or contiguous() to copy the tensor before writing""",
    ):
      torch.index_add(self_tensor, 0, index, source, out=t)

  @et.why_tpu_only("TODO: lift int32 index limit on TPU.")
  def test_max_pool2d_with_indices_input_too_large(self):
    """Tests max_pool2d_with_indices fails if input has > 2^31-1 elements."""
    # h * w = 2^15 * 2^16 = 2^31, exceeding the ui32 index limit 2^31 - 1
    t = torch.empty(1, 1, 2**15, 2**16, dtype=torch.float32, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu=re.compile(
            r""".*expected max_pool2d_with_indices input to have at most 2147483647 spatial elements due to int32 indices limitation \(for now\), got 2147483648.*""",
            re.DOTALL,
        ),
    ):
      y, _ = torch.nn.functional.max_pool2d(
          t,
          kernel_size=1,
          stride=1,
          padding=0,
          dilation=1,
          return_indices=True,
      )
      y.cpu()

  @et.why_tpu_only("TODO: support complex128 alpha in add on TPU.")
  def test_add_complex_alpha(self):
    """Tests add with an alpha of complex dtype."""
    device = et.device()
    t = torch.ones(4, device=device, dtype=torch.complex64)
    s = torch.ones(4, device=device, dtype=torch.complex64)
    with et.assert_raises_message(
        NotImplementedError,
        tpu="""add(): complex128 alpha value is not yet supported""",
    ):
      torch.add(t, s, alpha=1j)

  @et.why_tpu_only("GPU has no implementation for _add_relu() op.")
  def test__add_relu_Scalar_complex_alpha(self):
    """Tests _add_relu.Scalar with an alpha of complex type."""
    device = et.device()
    t = torch.ones(4, device=device, dtype=torch.float32)
    with et.assert_raises_message(
        NotImplementedError,
        tpu="""add_relu(): complex128 alpha value is not yet supported""",
    ):
      torch.ops.aten._add_relu.Scalar(t, 2.0, 1j)

  @et.why_tpu_only("GPU has no implementation for _add_relu() op.")
  def test__add_relu_Tensor_complex_alpha(self):
    """Tests _add_relu.Tensor with an alpha of complex type."""
    device = et.device()
    t = torch.ones(4, device=device, dtype=torch.float32)
    s = torch.ones(4, device=device, dtype=torch.float32)
    with et.assert_raises_message(
        NotImplementedError,
        tpu="""add_relu(): complex128 alpha value is not yet supported""",
    ):
      torch.ops.aten._add_relu.Tensor(t, s, alpha=1j)

  @et.why_tpu_only("GPU has no implementation for _add_relu() op.")
  def test__add_relu_out_complex_alpha(self):
    """Tests _add_relu.out with an alpha of complex type."""
    device = et.device()
    t = torch.ones(4, device=device, dtype=torch.float32)
    s = torch.ones(4, device=device, dtype=torch.float32)
    out = torch.ones(4, device=device, dtype=torch.float32)
    with et.assert_raises_message(
        NotImplementedError,
        tpu="""add_relu(): complex128 alpha value is not yet supported""",
    ):
      torch.ops.aten._add_relu.out(t, s, alpha=1j, out=out)

  @et.why_tpu_only("GPU has no implementation for _add_relu() op.")
  def test__add_relu__Scalar_complex_alpha(self):
    """Tests _add_relu_.Scalar with an alpha of complex type."""
    device = et.device()
    t = torch.ones(4, device=device, dtype=torch.float32)
    with et.assert_raises_message(
        NotImplementedError,
        tpu="""add_relu_(): complex128 alpha value is not yet supported""",
    ):
      torch.ops.aten._add_relu_.Scalar(t, 2.0, alpha=1j)

  @et.why_tpu_only("GPU has no implementation for _add_relu() op.")
  def test__add_relu__Tensor_complex_alpha(self):
    """Tests _add_relu_.Tensor with an alpha of complex type."""
    device = et.device()
    t = torch.ones(4, device=device, dtype=torch.float32)
    s = torch.ones(4, device=device, dtype=torch.float32)
    with et.assert_raises_message(
        NotImplementedError,
        tpu="""add_relu_(): complex128 alpha value is not yet supported""",
    ):
      torch.ops.aten._add_relu_.Tensor(t, s, alpha=1j)

  @et.why_tpu_only("TODO: investigate why this is TPU-only.")
  def test_index_multiple_bool_indices(self):
    inp = torch.ones(2, 2, device=et.device())
    indices = [
        torch.tensor([True, False], device=et.device()),
        torch.tensor([False, True], device=et.device()),
    ]

    with et.assert_raises_message(
        NotImplementedError,
        tpu="""index(): indexing with more than one bool tensor is not yet supported""",
    ):
      torch.ops.aten.index(inp, indices)

  @et.why_tpu_only("TODO: support sparse_grad in gather() on TPU.")
  def test_gather_with_sparse_grad(self):
    inp = torch.ones(2, 3, 4, device=et.device())
    dim = 0
    index = torch.ones(2, 3, 4, device=et.device(), dtype=torch.int64)

    with et.assert_raises_message(
        NotImplementedError,
        tpu="""gather(): sparse_grad is not yet supported""",
    ):
      torch.gather(inp, dim, index, sparse_grad=True)

  @et.why_tpu_only("Can only test device mismatch on TPU.")
  def test_copy_from_other_device_inputs(self):
    dk = torch._C._parse_dispatch_key("PrivateUse1")
    t_src = torch.ones(5, device="cpu")
    t_tgt = torch.zeros(5, device="cpu")

    with et.assert_raises_message(
        RuntimeError,
        tpu="""copy_from(): expected at least one of the inputs to be on 'tpu' device, got 'cpu' (source) and 'cpu' (destination)""",
    ):
      # Dispatch to `_copy_from()` TPU kernel with CPU inputs.
      # Otherwise, can't reach the error.
      torch.ops.aten._copy_from.default.redispatch(
          torch._C.DispatchKeySet(dk), t_src, t_tgt
      )

  @et.why_tpu_only("TODO: make the behavior consistent between TPU and CPU.")
  def test_local_scalar_dense_too_many_elements(self):
    inp = torch.ones(2, device=et.device())

    with et.assert_raises_message(
        RuntimeError,
        tpu="""local_scalar_dense(): expected the input tensor to have 1 element, got 2""",
    ):
      torch.ops.aten._local_scalar_dense(inp)

  @et.why_tpu_only("Custom kernel is a TPU-specific feature.")
  def test_custom_kernel_not_registered(self):
    name = "not_registered_kernel_name"
    kernel_key = "some_kernel_key"

    inputs = [torch.ones(2, device=et.device())]
    output_shapes = [torch.ones(2, device=et.device())]

    # TODO: Error eagerly, i.e. without having to call the op builder.
    with et.assert_raises_message(
        RuntimeError,
        tpu="""call_custom_kernel(): unknown custom kernel "not_registered_kernel_name" with key "some_kernel_key"; call torch_tpu._internal.pallas.tpu_torch_pallas.register_custom_kernel() to register the kernel before calling it""",
    ):
      outputs = tpu_torch_pallas.call_custom_kernel(
          name, kernel_key, inputs=inputs, output_shapes=output_shapes
      )

      # cpu() is needed because the error is triggered inside the op builder.
      outputs[0].cpu()

  @et.why_tpu_only("Bounded dynamism is a TPU-specific feature.")
  def test_bernoulli_bounded_p_not_broadcastable_to_static_self(self):
    with execution_mode.set_eager_mode(EagerMode.DEFER_AND_FUSE):
      t = torch.zeros((4, 3), device=et.device())
      p = torch.ones((3, 3), device=et.device())
      dynamism.mark_dynamic(p, 0, 2, 8)

      with et.assert_raises_message(
          RuntimeError,
          tpu="""bernoulli_(): expected p to be broadcastable to self shape, got [3, 3] vs [4, 3]""",
      ):
        t.bernoulli_(p)

  @et.why_tpu_only("Bounded dynamism is a TPU-specific feature.")
  def test_bernoulli_bounded_p_static_self(self):
    with execution_mode.set_eager_mode(EagerMode.DEFER_AND_FUSE):
      t = torch.zeros((4, 3), device=et.device())
      p = torch.ones((4, 3), device=et.device())
      dynamism.mark_dynamic(p, 0, 2, 8)

      with et.assert_raises_message(
          RuntimeError,
          tpu="""bernoulli_(): failed to broadcast tensor -- the XLA compiler failed with: <unknown>:0: error: Cannot broadcast input: 'tensor<?x3xf32, #stablehlo.bounds<8, ?>>' to target shape tensor<4x3>""",
      ):
        t.bernoulli_(p)
        # cpu() is needed because the error is triggered inside the op builder.
        t.cpu()

  @et.why_tpu_only("Bounded dynamism is a TPU-specific feature.")
  def test_bernoulli_static_p_bounded_self(self):
    with execution_mode.set_eager_mode(EagerMode.DEFER_AND_FUSE):
      t = torch.zeros((4, 3), device=et.device())
      p = torch.ones((4, 3), device=et.device())
      dynamism.mark_dynamic(t, 0, 2, 8)

      with et.assert_raises_message(
          RuntimeError,
          tpu="""bernoulli_(): failed to broadcast tensor -- the XLA compiler failed with: <unknown>:0: error: Cannot broadcast input: 'tensor<4x3xf32>' to target shape tensor<b8x3>""",
      ):
        t.bernoulli_(p)
        # cpu() is needed because the error is triggered inside the op builder.
        t.cpu()

  @et.why_tpu_only(
      "CUDA supports cross-device bernoulli probabilities/out via implicit"
      " .to(device) copy."
  )
  def test_bernoulli_device_mismatch(self):
    device = et.device()
    t_tpu = torch.full((2, 2), 0.5, device=device, dtype=torch.float32)
    t_cpu = torch.full((2, 2), 0.5, device="cpu", dtype=torch.float32)
    out_tpu = torch.empty((2, 2), device=device, dtype=torch.float32)
    out_cpu = torch.empty((2, 2), device="cpu", dtype=torch.float32)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""bernoulli(): expected the output tensor to be on tpu, got cpu""",
    ):
      torch.bernoulli(t_tpu, out=out_cpu)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""bernoulli(): expected probabilities tensor to be on tpu, got cpu""",
    ):
      torch.bernoulli(t_cpu, out=out_tpu)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""bernoulli_(): expected probabilities tensor to be on tpu, got cpu""",
    ):
      t_tpu.bernoulli_(t_cpu)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""bernoulli_(): expected the input tensor to be on tpu, got cpu""",
    ):
      t_cpu.bernoulli_(t_tpu)
    # Empty tensors skip sampling but not device validation.
    empty_tpu = torch.empty((0,), device=device, dtype=torch.float32)
    empty_cpu = torch.empty((0,), device="cpu", dtype=torch.float32)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""bernoulli(): expected probabilities tensor to be on tpu, got cpu""",
    ):
      torch.bernoulli(empty_cpu, out=out_tpu)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""bernoulli_(): expected probabilities tensor to be on tpu, got cpu""",
    ):
      empty_tpu.bernoulli_(empty_cpu)

  @et.why_tpu_only(
      "CUDA casts float8 probabilities tensor p to float32 before sampling."
  )
  def test_bernoulli_low_precision_float_p_dtype(self):
    device = et.device()
    p_fp8 = torch.zeros((2, 2), device=device, dtype=torch.float8_e4m3fn)
    t_f32 = torch.zeros((2, 2), device=device, dtype=torch.float32)
    out_f32 = torch.empty((2, 2), device=device, dtype=torch.float32)
    with et.assert_raises_message(
        NotImplementedError,
        tpu="""bernoulli(): not implemented for float8_e4m3fn""",
    ):
      torch.bernoulli(p_fp8, out=out_f32)
    with et.assert_raises_message(
        NotImplementedError,
        tpu="""bernoulli_(): not implemented for float8_e4m3fn""",
    ):
      t_f32.bernoulli_(p_fp8)

  @et.why_tpu_only("Bounded dynamism is a TPU-specific feature.")
  def test_convolution_dynamic_kernel(self):
    with execution_mode.set_eager_mode(EagerMode.DEFER_AND_FUSE):
      inp = torch.ones(1, 2, 8, device=et.device())
      weight = torch.ones(3, 2, 4, device=et.device())

      # Mark the kernel spatial dimension of `weight` as dynamic.
      dynamism.mark_dynamic(weight, 2, 2, 6)

      with et.assert_raises_message(
          NotImplementedError,
          tpu="""convolution(): expected static spatial dimensions of the rhs operand of a convolution, got a bounded dynamic size in dimension 2 of the rhs operand of type tensor<3x2x?xf32, #stablehlo.bounds<?, ?, 6>>; only the batch and spatial dimensions of the input (and of grad_output in convolution_backward) may be bounded dynamic""",
      ):
        # cpu() is needed because the error is triggered inside the op builder.
        torch.nn.functional.conv1d(inp, weight).cpu()

  @et.why_tpu_only("Bounded dynamism is a TPU-specific feature.")
  def test_convolution_dynamic_out_channels(self):
    with execution_mode.set_eager_mode(EagerMode.DEFER_AND_FUSE):
      inp = torch.ones(1, 2, 8, device=et.device())
      weight = torch.ones(3, 2, 4, device=et.device())

      # Mark the output channel dimension of `weight` as dynamic.
      dynamism.mark_dynamic(weight, 0, 2, 6)

      with et.assert_raises_message(
          NotImplementedError,
          tpu="""convolution(): expected a static size in the output feature dimension 0 of the rhs operand of a convolution, got rhs type tensor<?x2x4xf32, #stablehlo.bounds<6, ?, ?>>; only the batch and spatial dimensions of the input (and of grad_output in convolution_backward) may be bounded dynamic""",
      ):
        # cpu() is needed because the error is triggered inside the op builder.
        torch.nn.functional.conv1d(inp, weight).cpu()

  @et.why_tpu_only("Bounded dynamism is a TPU-specific feature.")
  def test_fused_moving_avg_obs_fq_helper_dynamic_channels_static_buffers(
      self,
  ):
    with execution_mode.set_eager_mode(EagerMode.DEFER_AND_FUSE):
      inp = torch.ones(3, 4, device=et.device())
      observer_on = torch.ones(1, dtype=torch.int64, device=et.device())
      fake_quant_on = torch.ones(1, dtype=torch.int64, device=et.device())
      running_min = torch.zeros(3, device=et.device())
      running_max = torch.ones(3, device=et.device())
      scale = torch.ones(3, device=et.device())
      zero_point = torch.zeros(3, dtype=torch.int32, device=et.device())

      # Mark the channel dimension of `inp` as dynamic, but not the buffers.
      dynamism.mark_dynamic(inp, 0, 2, 6)

      with et.assert_raises_message(
          NotImplementedError,
          tpu="""fused_moving_avg_obs_fq_helper(): expected running_min to have the size and bounded dynamism of dimension 0 of self, got self type tensor<?x4xf32, #stablehlo.bounds<6, ?>> and running_min type tensor<3xf32>""",
      ):
        out, _ = torch._fused_moving_avg_obs_fq_helper(
            inp,
            observer_on,
            fake_quant_on,
            running_min,
            running_max,
            scale,
            zero_point,
            0.01,
            0,
            255,
            0,
            True,
            False,
        )
        # cpu() is needed because the error is triggered inside the op builder.
        out.cpu()

  @parameterized.named_parameters(
      dict(
          testcase_name="4d_dynamic_height", shape=(2, 3, 5, 5), dynamic_dim=2
      ),
      dict(testcase_name="4d_dynamic_width", shape=(2, 3, 5, 5), dynamic_dim=3),
      dict(testcase_name="3d_dynamic_height", shape=(3, 5, 5), dynamic_dim=1),
  )
  @et.why_tpu_only("Bounded dynamism is a TPU-specific feature.")
  def test_adaptive_max_pool2d_dynamic_spatial_dim(
      self, shape: tuple[int, ...], dynamic_dim: int
  ):
    with execution_mode.set_eager_mode(EagerMode.DEFER_AND_FUSE):
      inp = torch.randn(shape, device=et.device())
      dynamism.mark_dynamic(inp, dynamic_dim, 2, 10)
      with et.assert_raises_message(
          NotImplementedError,
          tpu="""adaptive_max_pool2d(): expected spatial dimensions of input to have static sizes, got dynamic size""",
      ):
        out = torch.nn.functional.adaptive_max_pool2d(inp, (2, 2))
        # cpu() is needed because the error is triggered inside the op builder.
        out.cpu()

  @parameterized.named_parameters(
      dict(
          testcase_name="2d_4d_non_divisible_h",
          pool_fn=torch.nn.functional.adaptive_avg_pool2d,
          op_name="adaptive_avg_pool2d",
          shape=(2, 3, 5, 5),
          output_size=(2, 2),
          dynamic_dim=2,
      ),
      dict(
          testcase_name="2d_4d_divisible_w",
          pool_fn=torch.nn.functional.adaptive_avg_pool2d,
          op_name="adaptive_avg_pool2d",
          shape=(2, 3, 4, 4),
          output_size=(2, 2),
          dynamic_dim=3,
      ),
      dict(
          testcase_name="2d_3d_unbatched_h",
          pool_fn=torch.nn.functional.adaptive_avg_pool2d,
          op_name="adaptive_avg_pool2d",
          shape=(3, 5, 5),
          output_size=(2, 2),
          dynamic_dim=1,
      ),
      dict(
          testcase_name="3d_5d_non_divisible_d",
          pool_fn=torch.nn.functional.adaptive_avg_pool3d,
          op_name="adaptive_avg_pool3d",
          shape=(2, 3, 5, 5, 5),
          output_size=(2, 2, 2),
          dynamic_dim=2,
      ),
      dict(
          testcase_name="3d_5d_divisible_h",
          pool_fn=torch.nn.functional.adaptive_avg_pool3d,
          op_name="adaptive_avg_pool3d",
          shape=(2, 3, 4, 4, 4),
          output_size=(2, 2, 2),
          dynamic_dim=3,
      ),
      dict(
          testcase_name="3d_4d_unbatched_w",
          pool_fn=torch.nn.functional.adaptive_avg_pool3d,
          op_name="adaptive_avg_pool3d",
          shape=(3, 5, 5, 5),
          output_size=(2, 2, 2),
          dynamic_dim=3,
      ),
  )
  @et.why_tpu_only("Bounded dynamism is a TPU-specific feature.")
  def test_adaptive_avg_pool_dynamic_spatial_dim(
      self,
      pool_fn,
      op_name: str,
      shape: tuple[int, ...],
      output_size: tuple[int, ...],
      dynamic_dim: int,
  ):
    with execution_mode.set_eager_mode(EagerMode.DEFER_AND_FUSE):
      inp = torch.randn(shape, device=et.device())
      dynamism.mark_dynamic(inp, dynamic_dim, 2, 10)
      with et.assert_raises_message(
          NotImplementedError,
          tpu=f"""{op_name}(): expected spatial dimensions of input to have static sizes, got dynamic size""",
      ):
        out = pool_fn(inp, output_size)
        # cpu() is needed because the error is triggered inside the op builder.
        out.cpu()

  @parameterized.named_parameters(
      dict(
          testcase_name="2d_non_divisible_input",
          bwd_op=torch.ops.aten._adaptive_avg_pool2d_backward,
          op_name="adaptive_avg_pool2d_backward",
          inp_shape=(2, 3, 5, 5),
          grad_shape=(2, 3, 2, 2),
          mark_grad=False,
      ),
      dict(
          testcase_name="2d_non_divisible_grad_output",
          bwd_op=torch.ops.aten._adaptive_avg_pool2d_backward,
          op_name="adaptive_avg_pool2d_backward",
          inp_shape=(2, 3, 5, 5),
          grad_shape=(2, 3, 2, 2),
          mark_grad=True,
      ),
      dict(
          testcase_name="2d_divisible_input",
          bwd_op=torch.ops.aten._adaptive_avg_pool2d_backward,
          op_name="adaptive_avg_pool2d_backward",
          inp_shape=(2, 3, 4, 4),
          grad_shape=(2, 3, 2, 2),
          mark_grad=False,
      ),
      dict(
          testcase_name="3d_non_divisible_input",
          bwd_op=torch.ops.aten._adaptive_avg_pool3d_backward,
          op_name="adaptive_avg_pool3d_backward",
          inp_shape=(2, 3, 5, 5, 5),
          grad_shape=(2, 3, 2, 2, 2),
          mark_grad=False,
      ),
      dict(
          testcase_name="3d_non_divisible_grad_output",
          bwd_op=torch.ops.aten._adaptive_avg_pool3d_backward,
          op_name="adaptive_avg_pool3d_backward",
          inp_shape=(2, 3, 5, 5, 5),
          grad_shape=(2, 3, 2, 2, 2),
          mark_grad=True,
      ),
      dict(
          testcase_name="3d_divisible_grad_output",
          bwd_op=torch.ops.aten._adaptive_avg_pool3d_backward,
          op_name="adaptive_avg_pool3d_backward",
          inp_shape=(2, 3, 4, 4, 4),
          grad_shape=(2, 3, 2, 2, 2),
          mark_grad=True,
      ),
  )
  @et.why_tpu_only("Bounded dynamism is a TPU-specific feature.")
  def test_adaptive_avg_pool_backward_dynamic_spatial_dim(
      self,
      bwd_op,
      op_name: str,
      inp_shape: tuple[int, ...],
      grad_shape: tuple[int, ...],
      mark_grad: bool,
  ):
    with execution_mode.set_eager_mode(EagerMode.DEFER_AND_FUSE):
      inp = torch.randn(inp_shape, device=et.device())
      grad_out = torch.randn(grad_shape, device=et.device())
      if mark_grad:
        dynamism.mark_dynamic(grad_out, 2, 2, 10)
        tensor_name = "grad_output"
      else:
        dynamism.mark_dynamic(inp, 2, 2, 10)
        tensor_name = "input"
      with et.assert_raises_message(
          NotImplementedError,
          tpu=f"""{op_name}(): expected spatial dimensions of {tensor_name} to have static sizes, got dynamic size""",
      ):
        grad_inp = bwd_op(grad_out, inp)
        # cpu() is needed because the error is triggered inside the op builder.
        grad_inp.cpu()

  @et.why_tpu_only("Bounded dynamism is a TPU-specific feature.")
  def test_convolution_backward_dynamic_channel_dimension(self):
    with execution_mode.set_eager_mode(EagerMode.DEFER_AND_FUSE):
      grad_output = torch.ones(1, 3, 6, device=et.device())
      inp = torch.ones(1, 2, 8, device=et.device())
      weight = torch.ones(3, 2, 3, device=et.device())

      # Mark the channel dimension of `grad_output` as dynamic.
      dynamism.mark_dynamic(grad_output, 1, 2, 6)

      with et.assert_raises_message(
          NotImplementedError,
          tpu="""convolution_backward(): expected the contracted feature dimensions of a convolution to be both static or both bounded dynamic, got dimension 1 of the lhs operand of type tensor<1x?x6xf32, #stablehlo.bounds<?, 6, ?>> and dimension 0 of the rhs operand of type tensor<3x2x3xf32>; only the batch and spatial dimensions of the input (and of grad_output in convolution_backward) may be bounded dynamic""",
      ):
        grad_input, _, _ = torch.ops.aten.convolution_backward(
            grad_output,
            inp,
            weight,
            bias_sizes=None,
            stride=[1],
            padding=[0],
            dilation=[1],
            transposed=False,
            output_padding=[0],
            groups=1,
            output_mask=[True, True, False],
        )
        # cpu() is needed because the error is triggered inside the op builder.
        grad_input.cpu()

  @et.why_tpu_only("Bounded dynamism is a TPU-specific feature.")
  def test_convolution_backward_dynamic_kernel(self):
    with execution_mode.set_eager_mode(EagerMode.DEFER_AND_FUSE):
      grad_output = torch.ones(1, 3, 6, device=et.device())
      inp = torch.ones(1, 2, 8, device=et.device())
      weight = torch.ones(3, 2, 3, device=et.device())

      # Mark the kernel spatial dimension of `weight` as dynamic.
      dynamism.mark_dynamic(weight, 2, 2, 6)

      with et.assert_raises_message(
          NotImplementedError,
          tpu="""convolution_backward(): expected a weight with static shape, got bounded dynamic weight of type tensor<3x2x?xf32, #stablehlo.bounds<?, ?, 6>>; only the batch and spatial dimensions of the input and grad_output may be bounded dynamic""",
      ):
        grad_input, _, _ = torch.ops.aten.convolution_backward(
            grad_output,
            inp,
            weight,
            bias_sizes=None,
            stride=[1],
            padding=[0],
            dilation=[1],
            transposed=False,
            output_padding=[0],
            groups=1,
            output_mask=[True, True, False],
        )
        # cpu() is needed because the error is triggered inside the op builder.
        grad_input.cpu()

  @et.why_tpu_only("Bounded dynamism is a TPU-specific feature.")
  def test_convolution_backward_grouped_dynamic_channel_dimension(self):
    with execution_mode.set_eager_mode(EagerMode.DEFER_AND_FUSE):
      grad_output = torch.ones(1, 4, 6, device=et.device())
      inp = torch.ones(1, 2, 8, device=et.device())
      weight = torch.ones(4, 1, 3, device=et.device())

      # Mark the channel dimension of `inp` as dynamic, which the weight
      # gradient of a grouped convolution contracts in batch groups.
      dynamism.mark_dynamic(inp, 1, 2, 6)

      with et.assert_raises_message(
          NotImplementedError,
          tpu="""convolution_backward(): expected a static size in dimension 1 of the lhs operand of a convolution with batch_group_count 2, got lhs type tensor<1x?x8xf32, #stablehlo.bounds<?, 6, ?>>; only the batch and spatial dimensions of the input (and of grad_output in convolution_backward) may be bounded dynamic""",
      ):
        _, grad_weight, _ = torch.ops.aten.convolution_backward(
            grad_output,
            inp,
            weight,
            bias_sizes=None,
            stride=[1],
            padding=[0],
            dilation=[1],
            transposed=False,
            output_padding=[0],
            groups=2,
            output_mask=[False, True, False],
        )
        # cpu() is needed because the error is triggered inside the op builder.
        grad_weight.cpu()

  @et.why_tpu_only("Bounded dynamism is a TPU-specific feature.")
  def test_convolution_backward_different_batch_bounds(self):
    with execution_mode.set_eager_mode(EagerMode.DEFER_AND_FUSE):
      grad_output = torch.ones(2, 3, 6, device=et.device())
      inp = torch.ones(2, 2, 8, device=et.device())
      weight = torch.ones(3, 2, 3, device=et.device())

      # Mark the batch dimensions of `inp` and `grad_output` as dynamic with
      # different upper bounds. The weight gradient contracts them.
      dynamism.mark_dynamic(inp, 0, 2, 5)
      dynamism.mark_dynamic(grad_output, 0, 2, 4)

      with et.assert_raises_message(
          NotImplementedError,
          tpu="""convolution_backward(): expected the bounded dynamic contracted feature dimensions of a convolution to have equal upper bounds and feature_group_count 1, got upper bound 5 in dimension 0 of the lhs operand of type tensor<?x2x8xf32, #stablehlo.bounds<5, ?, ?>>, upper bound 4 in dimension 0 of the rhs operand of type tensor<?x3x6xf32, #stablehlo.bounds<4, ?, ?>> and feature_group_count 1; only the batch and spatial dimensions of the input (and of grad_output in convolution_backward) may be bounded dynamic""",
      ):
        _, grad_weight, _ = torch.ops.aten.convolution_backward(
            grad_output,
            inp,
            weight,
            bias_sizes=None,
            stride=[1],
            padding=[0],
            dilation=[1],
            transposed=False,
            output_padding=[0],
            groups=1,
            output_mask=[False, True, False],
        )
        # cpu() is needed because the error is triggered inside the op builder.
        grad_weight.cpu()

  @et.why_tpu_only("Bounded dynamism is a TPU-specific feature.")
  def test_convolution_backward_dynamic_input_channel_dimension(self):
    with execution_mode.set_eager_mode(EagerMode.DEFER_AND_FUSE):
      grad_output = torch.ones(1, 3, 6, device=et.device())
      inp = torch.ones(1, 2, 8, device=et.device())
      weight = torch.ones(3, 2, 3, device=et.device())

      # Mark the channel dimension of `inp` as dynamic, which the static
      # weight gradient can't follow.
      dynamism.mark_dynamic(inp, 1, 2, 6)

      with et.assert_raises_message(
          NotImplementedError,
          tpu="""convolution_backward(): expected the convolution result shape inferred at the upper bounds of the lhs operand of a float32 tensor with shape [1, 6, 8] and the rhs operand of a float32 tensor with shape [1, 3, 6] to be [3, 2, 3], got [3, 6, 3]; only the batch and spatial dimensions of the input (and of grad_output in convolution_backward) may be bounded dynamic""",
      ):
        _, grad_weight, _ = torch.ops.aten.convolution_backward(
            grad_output,
            inp,
            weight,
            bias_sizes=None,
            stride=[1],
            padding=[0],
            dilation=[1],
            transposed=False,
            output_padding=[0],
            groups=1,
            output_mask=[False, True, False],
        )
        # cpu() is needed because the error is triggered inside the op builder.
        grad_weight.cpu()

  @et.why_tpu_only("Bounded dynamism is a TPU-specific feature.")
  def test_embedding_bag_dynamic_shape_arg(self):
    with self.subTest(arg="indices"):
      indices = torch.ones(10, 10, device=et.device())
      weight = torch.ones(10, 10, device=et.device())

      # Mark dimension 1 of `indices` as dynamic.
      dynamism.mark_dynamic(indices, 1, 5, 20)

      with et.assert_raises_message(
          RuntimeError,
          tpu="""embedding_bag_forward_only(): expected all dimensions of the indices tensor to be static, got 1 dynamic dimension in the underlying tensor behind a view of shape [100]""",
      ):
        torch.nn.functional.embedding_bag(indices, weight)

    with self.subTest(arg="weight"):
      indices = torch.ones(10, 10, device=et.device())
      weight = torch.ones(10, 10, device=et.device())

      # Mark the dimension 1 of `weight` as dynamic.
      dynamism.mark_dynamic(weight, 1, 5, 20)

      with et.assert_raises_message(
          RuntimeError,
          tpu="""embedding_bag_forward_only(): expected all dimensions of the weight tensor to be static, got 1 dynamic dimension within shape [10, 10 (up to 20)]""",
      ):
        torch.nn.functional.embedding_bag(indices, weight)

    with self.subTest(arg="offsets"):
      indices = torch.ones(10 * 10, device=et.device())
      weight = torch.ones(10, 10, device=et.device())
      offsets = torch.arange(0, 100, 10, device=et.device(), dtype=torch.int64)

      # Mark the dimension 1 of `offsets` as dynamic.
      dynamism.mark_dynamic(offsets, 0, 5, 20)

      with et.assert_raises_message(
          RuntimeError,
          tpu="""embedding_bag_forward_only(): expected all dimensions of the offsets tensor to be static, got 1 dynamic dimension within shape [10 (up to 20)]""",
      ):
        torch.nn.functional.embedding_bag(indices, weight, offsets)

  @parameterized.named_parameters(
      ("dense", "embedding_dense_backward"),
      ("sparse", "embedding_sparse_backward"),
  )
  @et.why_tpu_only("Bounded dynamism is a TPU-specific feature.")
  def test_embedding_backward_dynamic_shape_arg(self, op_name):
    op_fn = getattr(torch.ops.aten, op_name)
    with self.subTest(arg="grad_output"):
      grad_output = torch.ones(4, 8, dtype=torch.float32, device=et.device())
      indices = torch.zeros(4, dtype=torch.int64, device=et.device())
      dynamism.mark_dynamic(grad_output, 0, 2, 8)
      with et.assert_raises_message(
          RuntimeError,
          tpu=f"""{op_name}(): expected all dimensions of the grad_output tensor to be static, got 1 dynamic dimension within shape [4 (up to 8), 8]""",
      ):
        op_fn(grad_output, indices, 10, -1, False)

    with self.subTest(arg="indices"):
      grad_output = torch.ones(4, 8, dtype=torch.float32, device=et.device())
      indices = torch.zeros(4, dtype=torch.int64, device=et.device())
      dynamism.mark_dynamic(indices, 0, 2, 8)
      with et.assert_raises_message(
          RuntimeError,
          tpu=f"""{op_name}(): expected all dimensions of the indices tensor to be static, got 1 dynamic dimension within shape [4 (up to 8)]""",
      ):
        op_fn(grad_output, indices, 10, -1, False)

  @parameterized.named_parameters(
      ("self", "self", "[4 (up to 8), 3]"),
      ("indices", "indices", "[4 (up to 8)]"),
  )
  @et.why_tpu_only("Bounded dynamism is a TPU-specific feature.")
  def test_embedding_renorm_dynamic_shape_arg(self, arg_name, shape_str):
    weight = torch.ones(4, 3, dtype=torch.float32, device=et.device())
    indices = torch.zeros(4, dtype=torch.int64, device=et.device())
    if arg_name == "self":
      dynamism.mark_dynamic(weight, 0, 2, 8)
    else:
      dynamism.mark_dynamic(indices, 0, 2, 8)
    with et.assert_raises_message(
        RuntimeError,
        tpu=f"""embedding_renorm_(): expected all dimensions of the {arg_name} tensor to be static, got 1 dynamic dimension within shape {shape_str}""",
    ):
      torch.ops.aten.embedding_renorm_(weight, indices, 1.0, 2.0)

  @et.why_tpu_only("Bounded dynamism is a TPU-specific feature.")
  def test_glu_dynamic_split_dim(self):
    with execution_mode.set_eager_mode(EagerMode.DEFER_AND_FUSE):
      x = torch.ones(2, 4, device=et.device())
      dim = 1
      dynamism.mark_dynamic(x, dim, 2, 8)

      with et.assert_raises_message(
          NotImplementedError,
          tpu="""glu(): expected dimension 1 of input to have a static size, got dynamic size""",
      ):
        # cpu() is needed because the error is triggered inside the op builder.
        torch.nn.functional.glu(x, dim=dim).cpu()

  @et.why_tpu_only("Bounded dynamism is a TPU-specific feature.")
  def test_linalg_solve_triangular_mismatched_square_upper_bounds(self):
    with execution_mode.set_eager_mode(EagerMode.DEFER_AND_FUSE):
      a = torch.eye(4, device=et.device())
      b = torch.ones(4, 2, device=et.device())
      # Bounding only the rows of `a` makes its upper-bound matrix 8x4.
      dynamism.mark_dynamic(a, 0, 2, 8)
      dynamism.mark_dynamic(b, 0, 2, 8)

      with et.assert_raises_message(
          RuntimeError,
          tpu="""linalg_solve_triangular(): expected square upper-bound matrix in triangular solve, got 8 and 4""",
      ):
        # cpu() is needed because the error is triggered inside the op builder.
        torch.linalg.solve_triangular(a, b, upper=True).cpu()

  @et.why_tpu_only("Bounded dynamism is a TPU-specific feature.")
  def test_lu_unpack_mismatched_pivots_batch_upper_bounds(self):
    with execution_mode.set_eager_mode(EagerMode.DEFER_AND_FUSE):
      data = torch.eye(4, device=et.device()).unsqueeze(0).repeat(3, 1, 1)
      pivots = torch.ones(3, 4, dtype=torch.int32, device=et.device())
      # `data` stays static so the permutation matrix built from it has a
      # static batch of 3, which mismatches the bounded `pivots` batch.
      dynamism.mark_dynamic(pivots, 0, 2, 6)

      with et.assert_raises_message(
          RuntimeError,
          tpu="""lu_unpack(): expected input and pivots to have matching batch upper bounds at dimension 0, got 3 and 6""",
      ):
        # cpu() is needed because the error is triggered inside the op builder.
        torch.lu_unpack(data, pivots)[0].cpu()

  @et.why_tpu_only("Bounded dynamism is a TPU-specific feature.")
  def test_linalg_solve_triangular_mismatched_shared_matrix_upper_bounds(self):
    with execution_mode.set_eager_mode(EagerMode.DEFER_AND_FUSE):
      a = torch.eye(4, device=et.device())
      b = torch.ones(4, 2, device=et.device())
      # `a` stays static (4x4) while the rows of `b` are bounded by 8.
      dynamism.mark_dynamic(b, 0, 2, 8)

      with et.assert_raises_message(
          RuntimeError,
          tpu="""linalg_solve_triangular(): expected the upper bounds of the shared matrix dimension in triangular solve to match, got 4 and 8""",
      ):
        # cpu() is needed because the error is triggered inside the op builder.
        torch.linalg.solve_triangular(a, b, upper=True).cpu()

  @et.why_tpu_only("Bounded dynamism is a TPU-specific feature.")
  def test_linalg_solve_triangular_mismatched_batch_upper_bounds(self):
    with execution_mode.set_eager_mode(EagerMode.DEFER_AND_FUSE):
      a = torch.ones(4, 4, 4, device=et.device())
      b = torch.ones(4, 4, 2, device=et.device())
      dynamism.mark_dynamic(a, 0, 2, 8)
      dynamism.mark_dynamic(b, 0, 2, 6)

      with et.assert_raises_message(
          RuntimeError,
          tpu="""linalg_solve_triangular(): expected compatible shapes for broadcasting, got 8 and 6""",
      ):
        # cpu() is needed because the error is triggered inside the op builder.
        torch.linalg.solve_triangular(a, b, upper=True).cpu()

  @et.why_tpu_only("Bounded dynamism is a TPU-specific feature.")
  def test_linalg_solve_triangular_mixed_static_and_bounded_batch_dims(self):
    with execution_mode.set_eager_mode(EagerMode.DEFER_AND_FUSE):
      a = torch.ones(6, 4, 4, device=et.device())
      b = torch.ones(6, 4, 2, device=et.device())
      dynamism.mark_dynamic(b, 0, 2, 6)

      with et.assert_raises_message(
          RuntimeError,
          tpu="""linalg_solve_triangular(): cannot mix bounded and static dimensions in broadcast at output dimension 0: lhs dimension 0 is static (size 6) and rhs dimension 0 is bounded (size 6)""",
      ):
        # cpu() is needed because the error is triggered inside the op builder.
        torch.linalg.solve_triangular(a, b, upper=True).cpu()

  @et.why_tpu_only("Bounded dynamism is a TPU-specific feature.")
  def test_scaled_grouped_mm_dynamic_rowwise_scales(self):
    with execution_mode.set_eager_mode(EagerMode.DEFER_AND_FUSE):
      a = torch.ones(8, 4, device=et.device())
      b = torch.ones(2, 4, 6, device=et.device())
      scale_a = torch.ones(8, device=et.device())
      scale_b = torch.ones(2, 6, device=et.device())
      offs = torch.tensor([4, 8], dtype=torch.int32, device=et.device())
      dynamism.mark_dynamic(a, 0, 2, 16)

      with et.assert_raises_message(
          NotImplementedError,
          tpu="""scaled_grouped_mm(): expected static shapes with rowwise scales, got bounded dynamic self of type tensor<?x4xf32, #stablehlo.bounds<16, ?>>""",
      ):
        torch._scaled_grouped_mm(a, b, scale_a, scale_b, offs=offs).cpu()

  @et.why_tpu_only(
      "aten.linear_backward is only registered for TPU (PrivateUse1), not"
      " CPU/CUDA."
  )
  def test_linear_backward_errors(self):
    with self.subTest("grad_output_shape_mismatch"):
      inp = torch.ones(2, 4, dtype=torch.float32, device=et.device())
      weight = torch.ones(3, 4, dtype=torch.float32, device=et.device())
      grad_out = torch.ones(2, 4, dtype=torch.float32, device=et.device())
      with et.assert_raises_message(
          RuntimeError,
          tpu="""linear_backward(): expected the grad_output tensor to have shape [2, 3], got [2, 4]""",
      ):
        torch.ops.aten.linear_backward(
            inp, grad_out, weight, [True, True, True]
        )

    with self.subTest("grad_output_dtype_mismatch"):
      inp = torch.ones(2, 4, dtype=torch.float32, device=et.device())
      weight = torch.ones(3, 4, dtype=torch.float32, device=et.device())
      grad_out = torch.ones(2, 3, dtype=torch.float64, device=et.device())
      with et.assert_raises_message(
          RuntimeError,
          tpu="""linear_backward(): expected the grad_output tensor to have dtype float32, got float64""",
      ):
        torch.ops.aten.linear_backward(
            inp, grad_out, weight, [True, True, True]
        )

  @parameterized.named_parameters(
      dict(
          testcase_name="float8_e4m3fn",
          dtype=torch.float8_e4m3fn,
          dtype_str="float8_e4m3fn",
      ),
      dict(
          testcase_name="float8_e5m2",
          dtype=torch.float8_e5m2,
          dtype_str="float8_e5m2",
      ),
  )
  @et.why_tpu_only(
      "aten.linear_backward is only registered for TPU (PrivateUse1), not"
      " CPU/CUDA."
  )
  def test_linear_backward_float8_not_implemented(
      self, dtype: torch.dtype, dtype_str: str
  ):
    inp = torch.empty((2, 4), dtype=dtype, device=et.device())
    weight = torch.empty((3, 4), dtype=dtype, device=et.device())
    grad_out = torch.empty((2, 3), dtype=dtype, device=et.device())
    with et.assert_raises_message(
        NotImplementedError,
        tpu=f"""linear_backward(): not implemented for {dtype_str}""",
    ):
      torch.ops.aten.linear_backward(inp, grad_out, weight, [True, True, True])

  @et.why_tpu_only(
      "Calling aten.einsum with an empty tensor list requires PrivateUse1"
      " redispatch to reach the TPU kernel."
  )
  def test_einsum_no_operands_error(self):
    dk = torch._C._parse_dispatch_key("PrivateUse1")
    with et.assert_raises_message(
        RuntimeError,
        tpu="""einsum(): expected at least one operand, got 0""",
    ):
      torch.ops.aten.einsum.default.redispatch(
          torch._C.DispatchKeySet(dk), "ij->ij", []
      )

  @et.why_tpu_only(
      "Packed sub-byte float4_e2m1fn_x2 tensors cannot be transposed across"
      " dimensions on TPU, so einsum rejects them upfront."
  )
  def test_einsum_float4_non_reducing_error(self):
    x = torch.zeros((2, 4), dtype=torch.uint8, device=et.device()).view(
        torch.float4_e2m1fn_x2
    )
    with et.assert_raises_message(
        NotImplementedError,
        tpu="""einsum(): not implemented for float4_e2m1fn_x2""",
    ):
      torch.einsum("ij->ji", x)

  @et.why_tpu_only(
      "GPU grid_sampler does not validate interpolation_mode on host."
  )
  def test_grid_sampler_2d_invalid_interpolation_mode(self):
    inp = torch.ones(1, 1, 2, 2, device=et.device())
    grid = torch.zeros(1, 2, 2, 2, device=et.device())

    with et.assert_raises_message(
        NotImplementedError,
        tpu="""grid_sampler_2d(): expected the interpolation mode to be 0 (bilinear), 1 (nearest), or 2 (bicubic), got 3""",
    ):
      interpolation_mode = 3
      torch.grid_sampler(inp, grid, interpolation_mode, 0, False)

    inp_backward = torch.randn(
        2, 3, 4, 4, device=et.device(), dtype=torch.float32
    )
    grid_backward = torch.randn(
        2, 5, 5, 2, device=et.device(), dtype=torch.float32
    )
    grad_output = torch.randn(
        2, 3, 5, 5, device=et.device(), dtype=torch.float32
    )

    with et.assert_raises_message(
        RuntimeError,
        tpu="""grid_sampler_2d_backward(): expected the interpolation mode to be 0 (bilinear), 1 (nearest), or 2 (bicubic), got 3""",
    ):
      interpolation_mode = 3
      torch.ops.aten.grid_sampler_2d_backward(
          grad_output,
          inp_backward,
          grid_backward,
          interpolation_mode,
          0,
          False,
          [True, True],
      )

  @et.why_tpu_only("Bounded dynamism is a TPU-specific feature.")
  def test_fft_r2c_dynamic_shape(self):
    inp = torch.ones(10, device=et.device(), dtype=torch.float32)

    # Mark the dimension 0 as dynamic.
    dynamism.mark_dynamic(inp, 0, 5, 20)

    with et.assert_raises_message(
        RuntimeError,
        tpu="""fft_r2c(): expected all dimensions of the input tensor to be static, got 1 dynamic dimension within shape [10 (up to 20)]""",
    ):
      torch.fft.rfftn(inp)

  @parameterized.named_parameters(
      ("head_count", 1, "tensor<2x?x16x32xf32, #stablehlo.bounds<?, 4, ?, ?>>"),
      ("head_dim", 3, "tensor<2x4x16x?xf32, #stablehlo.bounds<?, ?, ?, 32>>"),
  )
  @et.why_tpu_only("Bounded dynamism is a TPU-specific feature.")
  def test_scaled_dot_product_attention_dynamic_head_dim(
      self, dynamic_dim, query_type
  ):
    with execution_mode.set_eager_mode(EagerMode.DEFER_AND_FUSE):
      query = torch.ones(2, 4, 16, 32, device=et.device())
      key = torch.ones(2, 4, 16, 32, device=et.device())
      value = torch.ones(2, 4, 16, 32, device=et.device())

      # Mark the head count (dim 1) or head dim (dim 3) as dynamic.
      for t in (query, key, value):
        dynamism.mark_dynamic(t, dynamic_dim, 2, t.size(dynamic_dim))

      with et.assert_raises_message(
          RuntimeError,
          tpu=f"""scaled_dot_product_fused_attention_overrideable(): expected a static head count (dim -3) and head dim (dim -1), got type {query_type}""",
      ):
        # cpu() is needed because the error is triggered inside the op builder.
        torch.nn.functional.scaled_dot_product_attention(
            query, key, value
        ).cpu()

  @et.why_tpu_only("Bounded dynamism is a TPU-specific feature.")
  def test_scaled_dot_product_attention_dynamic_multiple_batch_dims(self):
    with execution_mode.set_eager_mode(EagerMode.DEFER_AND_FUSE):
      query = torch.ones(2, 3, 4, 16, 32, device=et.device())
      key = torch.ones(2, 3, 4, 16, 32, device=et.device())
      value = torch.ones(2, 3, 4, 16, 32, device=et.device())

      # Mark the first of two non-1 batch dims as dynamic.
      for t in (query, key, value):
        dynamism.mark_dynamic(t, 0, 2, 4)

      with et.assert_raises_message(
          RuntimeError,
          tpu="""scaled_dot_product_fused_attention_overrideable(): expected at most one batch dim not equal to 1 when a batch dim is dynamic, got shape [4, 3, 4, 16, 32]""",
      ):
        # cpu() is needed because the error is triggered inside the op builder.
        torch.ops.aten._scaled_dot_product_fused_attention_overrideable(
            query, key, value
        )[0].cpu()

  @et.why_tpu_only(
      "Tests TorchTPU bounded-dynamism SDPA batch dimension validation."
  )
  def test_scaled_dot_product_attention_mismatched_dynamic_batch_dim(self):
    with execution_mode.set_eager_mode(EagerMode.DEFER_AND_FUSE):
      query = torch.ones(2, 4, 16, 32, device=et.device())
      key = torch.ones(2, 4, 16, 32, device=et.device())
      value = torch.ones(2, 4, 16, 32, device=et.device())
      dynamism.mark_dynamic(query, 0, 2, 4)

      with et.assert_raises_message(
          RuntimeError,
          tpu="""scaled_dot_product_fused_attention_overrideable(): expected 4D SDPA operands to have matching batch dimension dynamicness and size/bound, got tensor<2x4x16x32xf32> vs target batch size/bound 4 (dynamic)""",
      ):
        # cpu() is needed because the error is triggered inside the op builder.
        torch.nn.functional.scaled_dot_product_attention(
            query, key, value
        ).cpu()

  @et.why_tpu_only(
      "Tests internal _scaled_dot_product_fused_attention_overrideable 5D"
      " bounded-dynamism batch validation."
  )
  def test_scaled_dot_product_fused_attention_overrideable_5d_mismatched_dynamic_batch(
      self,
  ):
    with execution_mode.set_eager_mode(EagerMode.DEFER_AND_FUSE):
      query = torch.ones(2, 1, 4, 16, 32, device=et.device())
      key = torch.ones(2, 1, 4, 16, 32, device=et.device())
      value = torch.ones(2, 1, 4, 16, 32, device=et.device())
      dynamism.mark_dynamic(query, 0, 2, 4)

      with et.assert_raises_message(
          RuntimeError,
          tpu="""scaled_dot_product_fused_attention_overrideable(): expected SDPA operands with rank != 4 to have matching batch dimensions and bounds, got tensor<?x1x4x16x32xf32, #stablehlo.bounds<4, ?, ?, ?, ?>>, tensor<2x1x4x16x32xf32> and tensor<2x1x4x16x32xf32>""",
      ):
        # cpu() is needed because the error is triggered inside the op builder.
        torch.ops.aten._scaled_dot_product_fused_attention_overrideable(
            query, key, value
        )[0].cpu()

  @et.why_tpu_only(
      "Tests internal _scaled_dot_product_fused_attention_overrideable SHLO"
      " validation."
  )
  def test_scaled_dot_product_fused_attention_overrideable_mismatched_rank(
      self,
  ):
    query = torch.ones(2, 3, 4, 16, 32, device=et.device())
    key = torch.ones(3, 4, 16, 32, device=et.device())
    value = torch.ones(2, 3, 4, 16, 32, device=et.device())

    with et.assert_raises_message(
        RuntimeError,
        tpu="""scaled_dot_product_fused_attention_overrideable(): expected query, key and value to have matching batch dims with rank >= 3 or broadcastable 3D/4D ranks, got 5, 4 and 5""",
    ):
      # cpu() is needed because the error is triggered inside the op builder.
      torch.ops.aten._scaled_dot_product_fused_attention_overrideable(
          query, key, value
      )[0].cpu()

  @et.why_tpu_only(
      "Tests internal _scaled_dot_product_fused_attention_overrideable SHLO"
      " validation."
  )
  def test_scaled_dot_product_fused_attention_overrideable_indivisible_heads(
      self,
  ):
    query = torch.ones(2, 5, 16, 32, device=et.device())
    key = torch.ones(2, 2, 16, 32, device=et.device())
    value = torch.ones(2, 2, 16, 32, device=et.device())

    with et.assert_raises_message(
        RuntimeError,
        tpu="""scaled_dot_product_fused_attention_overrideable(): num_head_q must be divisible by num_head_kv""",
    ):
      # cpu() is needed because the error is triggered inside the op builder.
      torch.ops.aten._scaled_dot_product_fused_attention_overrideable(
          query, key, value
      )[0].cpu()

  @et.why_tpu_only(
      "Tests internal _scaled_dot_product_fused_attention_overrideable SHLO"
      " validation."
  )
  def test_scaled_dot_product_fused_attention_overrideable_boolean_mask(self):
    query = torch.ones(2, 4, 16, 32, device=et.device())
    key = torch.ones(2, 4, 16, 32, device=et.device())
    value = torch.ones(2, 4, 16, 32, device=et.device())
    attn_bias = torch.ones(2, 4, 16, 16, dtype=torch.bool, device=et.device())

    with et.assert_raises_message(
        RuntimeError,
        tpu="""scaled_dot_product_fused_attention_overrideable(): boolean mask is not supported""",
    ):
      # cpu() is needed because the error is triggered inside the op builder.
      torch.ops.aten._scaled_dot_product_fused_attention_overrideable(
          query, key, value, attn_bias=attn_bias
      )[0].cpu()

  @et.why_tpu_only("Bounded dynamism is a TPU-specific feature.")
  def test_mark_dynamic_multiple_dimensions_failure(self):
    inp = torch.ones(10, 10, device=et.device(), dtype=torch.float32)

    # Mark the dimension 0 as dynamic.
    dynamism.mark_dynamic(inp, 0, 5, 20)

    with et.assert_raises_message(
        RuntimeError,
        tpu="""mark_dynamic(): cannot mark dimension 1 as dynamic, because dimension 0 is already marked as dynamic (multiple dynamic dimensions in one tensor is not yet supported)""",
    ):
      # Try to mark dimension 1 as dynamic too.
      dynamism.mark_dynamic(inp, 1, 5, 20)

  @et.why_tpu_only("Bounded dynamism is a TPU-specific feature.")
  def test_mark_dynamic_invalid_dim(self):
    x = torch.ones(10, device=et.device())

    with et.assert_raises_message(
        IndexError,
        tpu="""mark_dynamic(): expected dimension to be >= 0, got -1""",
    ):
      dynamism.mark_dynamic(x, -1, 2, 10)

    with et.assert_raises_message(
        IndexError,
        tpu="""mark_dynamic(): expected dimension to be < 1 (the tensor's number of dimensions), got 3""",
    ):
      dynamism.mark_dynamic(x, 3, 2, 10)

  @et.why_tpu_only("Bounded dynamism is a TPU-specific feature.")
  def test_mark_dynamic_invalid_lower_bound(self):
    x = torch.ones(10, device=et.device())

    with et.assert_raises_message(
        RuntimeError,
        tpu="""mark_dynamic(): expected lower_bound to be >= 2 as 0/1-sized dimensions are processed with particular assumptions (e.g. no-data, broadcastable), got 1""",
    ):
      dynamism.mark_dynamic(x, 0, 1, 10)

  @et.why_tpu_only("Bounded dynamism is a TPU-specific feature.")
  def test_mark_dynamic_invalid_bounds(self):
    x = torch.ones(10, device=et.device())

    with et.assert_raises_message(
        RuntimeError,
        tpu="""mark_dynamic(): expected lower_bound <= upper_bound, got 2 vs 1""",
    ):
      dynamism.mark_dynamic(x, 0, 2, 1)

  @et.why_tpu_only("Bounded dynamism is a TPU-specific feature.")
  def test_mark_dynamic_size_not_in_bounds(self):
    x = torch.ones(10, device=et.device())

    with et.assert_raises_message(
        IndexError,
        tpu="""mark_dynamic(): expected the size range [lower, upper] for dimension 0 to contain its size (10), got [2, 9]""",
    ):
      dynamism.mark_dynamic(x, 0, 2, 9)

  @et.why_tpu_only("Bounded dynamism is a TPU-specific feature.")
  def test_slice_dynamic_dim_on_dynamic_tensor_error(self):
    inp = torch.ones(5, 2, device=et.device())

    # Mark dimension 0 of `inp` as dynamic.
    dynamism.mark_dynamic(inp, 0, 4, 10)

    with et.assert_raises_message(
        RuntimeError,
        tpu=re.compile(
            r".*slicing dynamic dimension 0 for input .* is not supported"
        ),
    ):
      out = inp[1:]
      out.cpu()

  # PyTorch `native_group_norm_backward` implementation doesn't check the
  # dimensions of `grad` and `inp`.
  @et.why_tpu_only("TODO: make the behavior consistent between TPU and CPU.")
  def test_native_group_norm_backward_mismatch_grad_shape(self):
    n = 5
    c = 5
    h_w = 5
    group = 5

    grad_out = torch.ones(n * c * h_w, device=et.device())
    inp = torch.ones(n, c, h_w, device=et.device())
    mean = torch.ones(n, group, device=et.device())
    rstd = torch.ones(n, group, device=et.device())
    weight = torch.ones(c, device=et.device())

    output_mask = [True, True, True]

    with et.assert_raises_message(
        RuntimeError,
        tpu="""native_group_norm_backward(): expected grad_out and input to have the same dimensions, got grad_out size [125], input size [5, 5, 5]""",
    ):
      torch.ops.aten.native_group_norm_backward(
          grad_out, inp, mean, rstd, weight, n, c, h_w, group, output_mask
      )

  # PyTorch implementation promotes `input` and `target` dtypes, instead of
  # raising an error.
  @et.why_tpu_only("TODO: make the behavior consistent between TPU and CPU.")
  def test_mse_loss_dtype_mismatch(self):
    inp = torch.ones(2, 2, device=et.device(), dtype=torch.float32)
    target = torch.ones(2, 2, device=et.device(), dtype=torch.float64)

    with et.assert_raises_message(
        RuntimeError,
        tpu="""mse_loss(): expected input and target to have the same dtype, got float32 and float64""",
    ):
      torch.nn.functional.mse_loss(inp, target)

  @et.why_tpu_only("TODO: support more memory formats in resize_() on TPU.")
  def test_resize_unsupported_memory_format(self):
    t = torch.ones(1, 2, 3, 4, device=et.device())

    with et.assert_raises_message(
        RuntimeError,
        tpu="""resize_(): non-contiguous memory formats are not yet supported""",
    ):
      t.resize_((1, 2, 3, 4), memory_format=torch.channels_last)

  @et.why_tpu_only("TODO: make the behavior consistent between TPU and CPU.")
  def test_threshold_backward_unsupported_dtype_bool(self):
    grad_output = torch.ones(2, device=et.device())
    self_tensor = torch.tensor([True, False], device=et.device())

    with et.assert_raises_message(
        NotImplementedError,
        tpu="""threshold_backward(): expected the input dtype to be non-bool and non-complex, got bool""",
    ):
      torch.ops.aten.threshold_backward(grad_output, self_tensor, 0.5)

  @et.why_tpu_only("TODO: investigate why this is TPU-only.")
  def test_set_dimension_logical_size_size_not_0d(self):
    inp = torch.ones(2, 2, device=et.device())
    size = torch.tensor([5], device=et.device(), dtype=torch.int32)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""set_dimension_logical_size(): expected a 0D tensor for size, got 1D tensor""",
    ):
      torch.ops.tpu._set_dimension_logical_size(inp, 0, size)

  @et.why_tpu_only("TODO: investigate why this is TPU-only.")
  def test_set_dimension_logical_size_size_not_int(self):
    inp = torch.ones(2, 2, device=et.device())
    size = torch.tensor(5.0, device=et.device(), dtype=torch.float32)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""set_dimension_logical_size(): expected an int32 tensor for size, got float32""",
    ):
      torch.ops.tpu._set_dimension_logical_size(inp, 0, size)

  @et.why_tpu_only(
      "The op dynamic_reshape is TPU only for internal use in torch.compile()."
  )
  def test_dynamic_reshape_shape_size_mismatch(self):
    inp = torch.ones(2, 2, device=et.device())
    shape = [torch.tensor(2, device=et.device(), dtype=torch.int32)]
    static_shape = [2, 2]
    is_dynamic = [False, False]
    with et.assert_raises_message(
        RuntimeError,
        tpu="""dynamic_reshape(): expected shape list size to match static_shape size, got shape list size 1 and static_shape size 2""",
    ):
      torch.ops.tpu._dynamic_reshape(inp, shape, static_shape, is_dynamic)

  @et.why_tpu_only(
      "The op dynamic_reshape is TPU only for internal use in torch.compile()."
  )
  def test_dynamic_reshape_is_dynamic_size_mismatch(self):
    inp = torch.ones(2, 2, device=et.device())
    shape = [
        torch.tensor(2, device=et.device(), dtype=torch.int32),
        torch.tensor(2, device=et.device(), dtype=torch.int32),
    ]
    static_shape = [2, 2]
    is_dynamic = [False]
    with et.assert_raises_message(
        RuntimeError,
        tpu="""dynamic_reshape(): expected is_dynamic size to match static_shape size, got is_dynamic size 1 and static_shape size 2""",
    ):
      torch.ops.tpu._dynamic_reshape(inp, shape, static_shape, is_dynamic)

  @et.why_tpu_only(
      "The op dynamic_reshape is TPU only for internal use in torch.compile()."
  )
  def test_dynamic_reshape_shape_not_0d(self):
    inp = torch.ones(2, 2, device=et.device())
    shape = [
        torch.tensor([2], device=et.device(), dtype=torch.int32),
        torch.tensor(2, device=et.device(), dtype=torch.int32),
    ]
    static_shape = [2, 2]
    is_dynamic = [False, False]
    with et.assert_raises_message(
        RuntimeError,
        tpu="""dynamic_reshape(): expected shape tensor at index 0 to be a 0D (scalar) tensor, got 1D tensor""",
    ):
      torch.ops.tpu._dynamic_reshape(inp, shape, static_shape, is_dynamic)

  @et.why_tpu_only(
      "The op dynamic_reshape is TPU only for internal use in torch.compile()."
  )
  def test_dynamic_reshape_shape_not_int32(self):
    inp = torch.ones(2, 2, device=et.device())
    shape = [
        torch.tensor(2.0, device=et.device(), dtype=torch.float32),
        torch.tensor(2, device=et.device(), dtype=torch.int32),
    ]
    static_shape = [2, 2]
    is_dynamic = [False, False]
    with et.assert_raises_message(
        RuntimeError,
        tpu="""dynamic_reshape(): expected shape to be a list of int32 tensors, got float32 tensor at index 0""",
    ):
      torch.ops.tpu._dynamic_reshape(inp, shape, static_shape, is_dynamic)

  @et.why_tpu_only("The op pad_real_to_static is TPU only for internal use.")
  def test_pad_real_to_static_input_rank_mismatch(self):
    inp = torch.ones(2, 2, 2, device=et.device())
    runtime_shape = [
        torch.tensor(2, device=et.device(), dtype=torch.int32),
        torch.tensor(2, device=et.device(), dtype=torch.int32),
    ]
    static_shape = [2, 2]
    is_dynamic = [False, False]
    with et.assert_raises_message(
        RuntimeError,
        tpu="""pad_real_to_static(): expected input rank to match static_shape size, got input rank 3 and static_shape size 2""",
    ):
      torch.ops.tpu._pad_real_to_static(
          inp, runtime_shape, static_shape, is_dynamic
      )

  @et.why_tpu_only("The op pad_real_to_static is TPU only for internal use.")
  def test_pad_real_to_static_runtime_shape_size_mismatch(self):
    inp = torch.ones(2, 2, device=et.device())
    runtime_shape = [torch.tensor(2, device=et.device(), dtype=torch.int32)]
    static_shape = [2, 2]
    is_dynamic = [False, False]
    with et.assert_raises_message(
        RuntimeError,
        tpu="""pad_real_to_static(): expected runtime_shape list size to match static_shape size, got runtime_shape list size 1 and static_shape size 2""",
    ):
      torch.ops.tpu._pad_real_to_static(
          inp, runtime_shape, static_shape, is_dynamic
      )

  @et.why_tpu_only("The op pad_real_to_static is TPU only for internal use.")
  def test_pad_real_to_static_is_dynamic_size_mismatch(self):
    inp = torch.ones(2, 2, device=et.device())
    runtime_shape = [
        torch.tensor(2, device=et.device(), dtype=torch.int32),
        torch.tensor(2, device=et.device(), dtype=torch.int32),
    ]
    static_shape = [2, 2]
    is_dynamic = [False]
    with et.assert_raises_message(
        RuntimeError,
        tpu="""pad_real_to_static(): expected is_dynamic size to match static_shape size, got is_dynamic size 1 and static_shape size 2""",
    ):
      torch.ops.tpu._pad_real_to_static(
          inp, runtime_shape, static_shape, is_dynamic
      )

  @et.why_tpu_only("The op pad_real_to_static is TPU only for internal use.")
  def test_pad_real_to_static_runtime_shape_not_0d(self):
    inp = torch.ones(2, 2, device=et.device())
    runtime_shape = [
        torch.tensor([2], device=et.device(), dtype=torch.int32),
        torch.tensor(2, device=et.device(), dtype=torch.int32),
    ]
    static_shape = [2, 2]
    is_dynamic = [False, False]
    with et.assert_raises_message(
        RuntimeError,
        tpu="""pad_real_to_static(): expected runtime_shape tensor at index 0 to be a 0D (scalar) tensor, got 1D tensor""",
    ):
      torch.ops.tpu._pad_real_to_static(
          inp, runtime_shape, static_shape, is_dynamic
      )

  @et.why_tpu_only("The op pad_real_to_static is TPU only for internal use.")
  def test_pad_real_to_static_runtime_shape_not_int32(self):
    inp = torch.ones(2, 2, device=et.device())
    runtime_shape = [
        torch.tensor(2.0, device=et.device(), dtype=torch.float32),
        torch.tensor(2, device=et.device(), dtype=torch.int32),
    ]
    static_shape = [2, 2]
    is_dynamic = [False, False]
    with et.assert_raises_message(
        RuntimeError,
        tpu="""pad_real_to_static(): expected runtime_shape to be a list of int32 tensors, got float32 tensor at index 0""",
    ):
      torch.ops.tpu._pad_real_to_static(
          inp, runtime_shape, static_shape, is_dynamic
      )

  @et.why_tpu_only(
      "TODO: support float16 dtype for `view_as_complex()` on TPU."
  )
  def test_view_as_complex_unsupported_dtypes_float16(self):
    t1 = torch.ones(2, 3, 2, device=et.device(), dtype=torch.float16)

    with et.assert_raises_message(
        RuntimeError,
        tpu="""view_as_complex(): float16 dtype is not yet supported""",
    ):
      torch.view_as_complex(t1)

  @et.why_tpu_only("TODO: investigate why this is TPU-only.")
  def test_get_or_compile_pad_module_invalid_bounds(self):
    tensor_info = [([1, 4], torch.int64)]
    bounds_list = [([1], [8, 16])]

    with et.assert_raises_message(
        RuntimeError,
        tpu="""get_or_compile_pad_module(): expected dimension indices and upper bounds to have the same size, got 1 and 2""",
    ):
      tpu_torch_compile.get_or_compile_pad_module(
          tensor_info,
          bounds_list,
      )

  @et.why_tpu_only("TODO: investigate why this is TPU-only.")
  def test_get_or_compile_pad_module_dim_out_of_bounds(self):
    tensor_info = [([1, 4], torch.int64)]
    bounds_list = [([2], [8])]

    with et.assert_raises_message(
        RuntimeError,
        tpu="""get_or_compile_pad_module(): expected dimension index to be within bounds [0, 1], got 2 for input tensor 0 with shape [1, 4]""",
    ):
      tpu_torch_compile.get_or_compile_pad_module(
          tensor_info,
          bounds_list,
      )

  @et.why_tpu_only("TODO: investigate why this is TPU-only.")
  def test_get_or_compile_pad_module_invalid_upper_bound(self):
    tensor_info = [([1, 4], torch.int64)]
    bounds_list = [([1], [2])]

    with et.assert_raises_message(
        RuntimeError,
        tpu="""get_or_compile_pad_module(): expected upper bound to be >= the static shape's dimension size, got upper bound 2 for dimension 1 for input tensor 0 with shape [1, 4]""",
    ):
      tpu_torch_compile.get_or_compile_pad_module(
          tensor_info,
          bounds_list,
      )

  @et.why_tpu_only("Dynamic compilation is TPU-only.")
  def test_get_dynamic_pad_module_empty_shapes(self):
    with et.assert_raises_message(
        RuntimeError,
        tpu="""get_dynamic_pad_module(): failed to build MLIR module: expected at least one shape, got 0""",
    ):
      tpu_torch_compile.get_dynamic_pad_module([], [])

  @et.why_tpu_only(
      "tpu_torch_compile.get_default_layout is a TPU-specific compile API."
  )
  def test_get_default_layout_0d_fp4(self):
    with et.assert_raises_message(
        RuntimeError,
        tpu="""get_default_layout(): expected tensors of float4_e2m1fn_x2 dtype to have at least 1 dimension, got 0""",
    ):
      tpu_torch_compile.get_default_layout(torch.float4_e2m1fn_x2, [])

  @parameterized.named_parameters(
      dict(
          testcase_name="mismatched_padded_shapes_size",
          target_shapes=[[1, 4]],
          padded_shapes=[[1, 8], [1, 16]],
          input_scalar_types=[torch.float32],
          expected_error_message=(
              "get_or_compile_slice_module(): expected target shapes and padded"
              " shapes to have the same size, got 1 and 2"
          ),
      ),
      dict(
          testcase_name="mismatched_input_scalar_types_size",
          target_shapes=[[1, 4]],
          padded_shapes=[[1, 8]],
          input_scalar_types=[torch.float32, torch.float32],
          expected_error_message=(
              "get_or_compile_slice_module(): expected target shapes and input"
              " scalar types to have the same size, got 1 and 2"
          ),
      ),
      dict(
          testcase_name="empty_target_shapes",
          target_shapes=[],
          padded_shapes=[],
          input_scalar_types=[],
          expected_error_message=(
              "get_or_compile_slice_module(): expected at least one target"
              " shape, got none"
          ),
      ),
      dict(
          testcase_name="mismatched_dimensions_size",
          target_shapes=[[1, 4]],
          padded_shapes=[[1, 8, 16]],
          input_scalar_types=[torch.float32],
          expected_error_message=(
              "get_or_compile_slice_module(): expected target shape and padded"
              " shape to have the same number of dimensions, got 2 and 3 for"
              " tensor index 0"
          ),
      ),
      dict(
          testcase_name="invalid_padded_shape_bound",
          target_shapes=[[1, 4]],
          padded_shapes=[[1, 2]],
          input_scalar_types=[torch.float32],
          expected_error_message=(
              "get_or_compile_slice_module(): expected padded shape dimension"
              " sizes to be >= target shape dimension"
              " sizes, got padded shape [1, 2] and target shape [1, 4] for"
              " tensor index 0"
          ),
      ),
  )
  @et.why_tpu_only("TODO: investigate why this is TPU-only.")
  def test_get_or_compile_slice_module_error_conditions(
      self,
      target_shapes,
      padded_shapes,
      input_scalar_types,
      expected_error_message,
  ):
    with et.assert_raises_message(
        RuntimeError,
        tpu=expected_error_message,
    ):
      tpu_torch_compile.get_or_compile_slice_module(
          target_shapes,
          padded_shapes,
          input_scalar_types,
          build_mlir_module=True,
      )

  @et.why_tpu_only("TODO: investigate why this is TPU-only.")
  def test_execute_output_shapes_too_many(self):
    with execution_mode.set_eager_mode(EagerMode._INTERNAL_COMPILE_FX_GRAPH):
      x = torch.ones(10, device="cpu").to(device=et.device())
      y = torch.ones(10, device="cpu").to(device=et.device())
      z = x + y

    mlir = tpu_torch_compile.build_mlir([z], [x, y])
    executable = tpu_torch_compile.compile_mlir(mlir)

    with et.assert_raises_message(
        RuntimeError,
        tpu="""execute(): expected output shapes to be specified for all outputs or none, got 2 output shapes for 1 output tensors""",
    ):
      tpu_torch_compile.execute(
          executable,
          [x, y],
          [
              tpu_torch_compile.OutputShape([5]),
              tpu_torch_compile.OutputShape([5]),
          ],
      )

  @et.why_tpu_only("For testing compiled mode argument count validation.")
  def test_execute_argument_count_mismatch(self):
    with execution_mode.set_eager_mode(EagerMode._INTERNAL_COMPILE_FX_GRAPH):
      x = torch.ones(10, device="cpu").to(device=et.device())
      z = x + x

    compile_result = tpu_torch_compile.traverse_and_compile([z], [x, x])
    with et.assert_raises_message(
        RuntimeError,
        tpu="""execute(): failed to prepare compiled mode arguments: number of argument tensors (1) does not match compiled argument indices (2)""",
    ):
      tpu_torch_compile.execute(compile_result.executable, [x])

  @et.why_tpu_only("For testing compiled runner argument unpacking.")
  def test_compiled_runner_non_sequence_argument(self):
    with execution_mode.set_eager_mode(EagerMode._INTERNAL_COMPILE_FX_GRAPH):
      x = torch.ones(10, device="cpu").to(device=et.device())
      z = x + x

    compile_result = tpu_torch_compile.traverse_and_compile([z], [x])
    runner = tpu_torch_compile.make_compiled_runner(compile_result.executable)
    with et.assert_raises_message(
        TypeError,
        tpu="""expected a sequence""",
    ):
      runner(None)

  @et.why_tpu_only("For testing compiled runner generator output validation.")
  def test_compiled_runner_insufficient_generator_outputs(self):
    with execution_mode.set_eager_mode(EagerMode._INTERNAL_COMPILE_FX_GRAPH):
      g0 = tpu_torch_compile.placeholder([2], torch.uint64)
      g1 = tpu_torch_compile.placeholder([2], torch.uint64)
      out = g0 + g1

    compile_result = tpu_torch_compile.traverse_and_compile([out], [g0, g1])
    runner = tpu_torch_compile.make_compiled_runner(compile_result.executable)
    gen = torch.Generator(device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""execute(): expected compiled executable to return at least 2 generator state outputs, got 1""",
    ):
      runner([gen, gen])

  def _make_fx_output_reconstructor(
      self, input_idx: int
  ) -> tpu_torch_compile.FxOutputReconstructor:
    """Returns a reconstructor of `[output_tensor, inputs[input_idx]]`."""
    _, spec = pytree.tree_flatten([0, "meta"])
    return tpu_torch_compile.FxOutputReconstructor(
        [
            torch_tpu_export._DedupedTensorOutput(tensor_idx=0),  # pylint: disable=protected-access
            torch_tpu_export._NonTensorPassthrough(input_idx=input_idx),  # pylint: disable=protected-access
        ],
        [
            torch_tpu_export._TensorLayout(  # pylint: disable=protected-access
                dtype=torch.float32,
                shape=torch.Size((4,)),
                stride=(1,),
                storage_offset=0,
            )
        ],
        spec,
    )

  @parameterized.named_parameters(
      ("too_large", 1),
      ("negative", -1),
  )
  @et.why_tpu_only("For testing FxOutputReconstructor output validation.")
  def test_fx_output_reconstructor_tensor_index_out_of_bounds(
      self, tensor_idx: int
  ):
    _, spec = pytree.tree_flatten(0)

    with et.assert_raises_message(
        IndexError,
        tpu=f"""expected output tensor index to be in [0, 1), got {tensor_idx}""",
    ):
      tpu_torch_compile.FxOutputReconstructor(
          [torch_tpu_export._DedupedTensorOutput(tensor_idx=tensor_idx)],  # pylint: disable=protected-access
          [
              torch_tpu_export._TensorLayout(  # pylint: disable=protected-access
                  dtype=torch.float32,
                  shape=torch.Size((4,)),
                  stride=(1,),
                  storage_offset=0,
              )
          ],
          spec,
      )

  @et.why_tpu_only("For testing FxOutputReconstructor output validation.")
  def test_fx_output_reconstructor_too_few_output_tensors(self):
    reconstructor = self._make_fx_output_reconstructor(input_idx=0)

    with et.assert_raises_message(
        IndexError,
        tpu="""FxOutputReconstructor.__call__(): expected the number of output tensors to be at least 1, got 0""",
    ):
      reconstructor(inputs=["a"], deduped_outputs=[])

  @parameterized.named_parameters(
      ("list_too_large", ["a", "b"], 2),
      ("list_negative", ["a", "b"], -1),
      ("tuple_too_large", ("a", "b"), 2),
      ("tuple_negative", ("a", "b"), -1),
      ("user_list_too_large", collections.UserList(["a", "b"]), 2),
      ("user_list_negative", collections.UserList(["a", "b"]), -1),
  )
  @et.why_tpu_only("For testing FxOutputReconstructor passthrough validation.")
  def test_fx_output_reconstructor_passthrough_index_out_of_bounds(
      self, inputs: Any, input_idx: int
  ):
    reconstructor = self._make_fx_output_reconstructor(input_idx)

    with et.assert_raises_message(
        IndexError,
        tpu=f"""FxOutputReconstructor.__call__(): expected input index to be in [0, 2), got {input_idx}""",
    ):
      reconstructor(
          inputs=inputs, deduped_outputs=[torch.ones(4, device=et.device())]
      )

  @et.why_tpu_only("For testing FxOutputReconstructor write-back validation.")
  def test_fx_output_reconstructor_write_back_non_tensor_input(self):
    reconstructor = self._make_fx_output_reconstructor(
        0
    ).with_write_back_inputs([(0, 0)])
    deduped_outputs = [torch.ones(4, device=et.device())]

    with et.assert_raises_message(
        RuntimeError,
        tpu="""FxOutputReconstructor.__call__(): expected tensor at mutated input index 0, got str""",
    ):
      reconstructor(
          inputs=["not_a_tensor"],
          deduped_outputs=deduped_outputs,
      )

  @et.why_tpu_only("build_mlir() input validation is TPU-only.")
  def test_build_mlir_duplicate_input(self):
    with execution_mode.set_eager_mode(EagerMode._INTERNAL_COMPILE_FX_GRAPH):
      x = torch.ones(2, 3, device="cpu").to(device=et.device())
      z = x + x

    with et.assert_raises_message(
        RuntimeError,
        tpu="""build_mlir(): failed to validate and reorder inputs: identified a duplicate input: 2x3xfloat32""",
    ):
      tpu_torch_compile.build_mlir([z], [x, x])

  @et.why_tpu_only("build_mlir() input validation is TPU-only.")
  def test_build_mlir_missing_input(self):
    with execution_mode.set_eager_mode(EagerMode._INTERNAL_COMPILE_FX_GRAPH):
      x = torch.ones(2, 3, device="cpu").to(device=et.device())
      y = torch.ones(2, 3, device="cpu").to(device=et.device())
      z = x + y

    with et.assert_raises_message(
        RuntimeError,
        tpu="""build_mlir(): failed to validate and reorder inputs: identified an argument that was not provided: 2x3xfloat32""",
    ):
      tpu_torch_compile.build_mlir([z], [x])

  @et.why_tpu_only(
      "Verifies that attempting to materialize a tensor depending on a"
      " placeholder fails gracefully instead of crashing."
  )
  def test_materialize_tensor_depending_on_placeholder(self):
    with execution_mode.set_eager_mode(EagerMode._INTERNAL_COMPILE_FX_GRAPH):
      x = tpu_torch_compile.placeholder([4, 4], torch.float32, False)
    with et.assert_raises_message(
        RuntimeError,
        tpu=re.compile(
            r".*(materialize was called on a placeholder tensor|materialization"
            r" failed for node).*",
            re.DOTALL,
        ),
    ):
      _ = (x + 1.0).cpu()

  @et.why_tpu_only(
      "Verifies that attempting to materialize a placeholder tensor directly"
      " fails gracefully."
  )
  def test_materialize_placeholder_directly(self):
    with execution_mode.set_eager_mode(EagerMode._INTERNAL_COMPILE_FX_GRAPH):
      x = tpu_torch_compile.placeholder([4, 4], torch.float32, False)
    with et.assert_raises_message(
        RuntimeError,
        tpu=re.compile(
            r".*cannot Materialize\(\) a placeholder tensor.*",
            re.DOTALL,
        ),
    ):
      x.cpu()

  @et.why_tpu_only(
      "Verifies that graphs with mixed real and placeholder arguments fail"
      " gracefully when materialization is attempted."
  )
  def test_materialize_mixed_real_and_placeholder(self):
    with execution_mode.set_eager_mode(EagerMode._INTERNAL_COMPILE_FX_GRAPH):
      x = tpu_torch_compile.placeholder([4, 4], torch.float32, False)
    real = torch.ones(4, 4, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu=re.compile(
            r".*(materialize was called on a placeholder tensor|materialization"
            r" failed for node).*",
            re.DOTALL,
        ),
    ):
      _ = (real + x).cpu()

  @et.why_tpu_only("Verifies execute() rejects placeholder arguments.")
  def test_execute_placeholder_argument(self):
    with execution_mode.set_eager_mode(EagerMode._INTERNAL_COMPILE_FX_GRAPH):
      x = torch.ones(4, 4, device="cpu").to(device=et.device())
      z = x + x
      ph = tpu_torch_compile.placeholder([4, 4], torch.float32, False)

    compile_result = tpu_torch_compile.traverse_and_compile([z], [x])
    with et.assert_raises_message(
        RuntimeError,
        tpu=re.compile(
            r".*cannot Materialize\(\) a placeholder tensor.*",
            re.DOTALL,
        ),
    ):
      tpu_torch_compile.execute(compile_result.executable, [ph])

  @et.why_tpu_only("Compiled TPU programs only take TPU tensors.")
  def test_execute_cpu_argument(self):
    with execution_mode.set_eager_mode(EagerMode._INTERNAL_COMPILE_FX_GRAPH):
      x = torch.ones(2, 3, device="cpu").to(device=et.device())
      z = x + x
    compile_result = tpu_torch_compile.traverse_and_compile([z], [x])
    cpu_argument = torch.ones(2, 3)

    with et.assert_raises_message(
        RuntimeError,
        tpu="""execute(): failed to prepare compiled mode arguments: failed to get buffer from argument tensor (shape=[2, 3], strides=[3, 1], numel=6, dtype=float32, device=cpu, is_contiguous=1, is_cpu=1, is_cuda=0, is_meta=0, has_storage=1, storage_offset=0): expected tensor to be on tpu, got cpu""",
    ):
      tpu_torch_compile.execute(compile_result.executable, [cpu_argument])

  @et.why_tpu_only("CUDA errors synchronously due to CUDA_LAUNCH_BLOCKING=1.")
  def test_accelerator_synchronize_surfaces_async_assertion(self):
    false_cond = torch.tensor(False, device=et.device())
    torch.ops.aten._assert_async.msg(false_cond, "async assertion failure")
    with et.assert_raises_message(
        RuntimeError,
        tpu=re.compile(r".*async assertion failure.*", re.DOTALL),
    ):
      torch.accelerator.synchronize()

  @parameterized.named_parameters(
      ("host_read", lambda cond: cond.cpu()),
      (
          "stream_synchronize",
          lambda cond: torch.tpu.default_stream().synchronize(),
      ),
      ("device_synchronize", lambda cond: torch.accelerator.synchronize()),
  )
  @et.why_tpu_only("CUDA errors synchronously due to CUDA_LAUNCH_BLOCKING=1.")
  def test_async_assertion_message_is_raised_as_written(self, surface: Any):
    false_cond = torch.tensor(False, device=et.device())
    torch.ops.aten._assert_async.msg(false_cond, "Value must be positive.")

    with et.assert_raises_message(
        RuntimeError,
        tpu="""Value must be positive.""",
    ):
      surface(false_cond)

  @et.why_tpu_only("CUDA errors synchronously due to CUDA_LAUNCH_BLOCKING=1.")
  def test_launch_blocking_op_raises_async_assertion_message_as_written(self):
    x = torch.ones(2, device=et.device())
    false_cond = torch.tensor(False, device=et.device())
    with execution_mode.set_eager_mode(
        EagerMode.DEFER_NEVER_AND_LAUNCH_BLOCKING
    ):
      torch.ops.aten._assert_async.msg(false_cond, "Value must be positive.")

      with et.assert_raises_message(
          RuntimeError,
          tpu=re.compile(r".*Value must be positive\.", re.DOTALL),
      ):
        # In launch-blocking mode the next op reports the failure.
        x.to(torch.int32)

  @et.why_tpu_only("Sync materialization status checks are TPU-specific.")
  def test_is_materializing_tensor_not_on_tpu(self):
    """Tests is_materializing throws on a tensor not on PrivateUse1."""
    x = torch.ones(10, device="cpu")
    with et.assert_raises_message(
        RuntimeError,
        tpu="""is_materializing(): tensor is not on the PrivateUse1 device""",
    ):
      sync.is_materializing(x)

  @et.why_tpu_only("Sync materialization status checks are TPU-specific.")
  def test_is_materialized_tensor_not_on_tpu(self):
    """Tests is_materialized throws on a tensor not on PrivateUse1."""
    x = torch.ones(10, device="cpu")
    with et.assert_raises_message(
        RuntimeError,
        tpu="""is_materialized(): tensor is not on the PrivateUse1 device""",
    ):
      sync.is_materialized(x)

  @et.why_tpu_only("Sync computation graph queries are TPU-specific.")
  def test_computation_mlir_empty_tensors(self):
    """Tests computation_mlir throws when tensors list is empty."""
    with et.assert_raises_message(
        RuntimeError,
        tpu="""_get_computation_mlir(): the tensor list must not be empty""",
    ):
      sync.computation_mlir()

  @et.why_tpu_only("Sync computation graph queries are TPU-specific.")
  def test_computation_graphviz_empty_tensors(self):
    """Tests computation_graphviz throws when tensors list is empty."""
    with et.assert_raises_message(
        RuntimeError,
        tpu="""_get_computation_graphviz(): the tensor list must not be empty""",
    ):
      sync.computation_graphviz()

  @et.why_tpu_only("Sync computation graph queries are TPU-specific.")
  def test_computation_mlir_placeholder_tensor(self):
    """Tests computation_mlir throws on a placeholder tensor."""
    with execution_mode.set_eager_mode(EagerMode._INTERNAL_COMPILE_FX_GRAPH):
      x = tpu_torch_compile.placeholder([4, 4], torch.float32, False)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""_get_computation_mlir(): the tensors must not be placeholders""",
    ):
      sync.computation_mlir(x)

  @et.why_tpu_only("Sync computation graph queries are TPU-specific.")
  def test_computation_graphviz_placeholder_tensor(self):
    """Tests computation_graphviz throws on a placeholder tensor."""
    with execution_mode.set_eager_mode(EagerMode._INTERNAL_COMPILE_FX_GRAPH):
      x = tpu_torch_compile.placeholder([4, 4], torch.float32, False)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""_get_computation_graphviz(): the tensors must not be placeholders""",
    ):
      sync.computation_graphviz(x)

  @et.why_tpu_only("TODO: investigate why this is TPU-only.")
  def test_execute_output_shapes_rank_mismatch(self):
    with execution_mode.set_eager_mode(EagerMode._INTERNAL_COMPILE_FX_GRAPH):
      x = torch.ones(10, device="cpu").to(device=et.device())
      y = torch.ones(10, device="cpu").to(device=et.device())
      z = x + y

    mlir = tpu_torch_compile.build_mlir([z], [x, y])
    executable = tpu_torch_compile.compile_mlir(mlir)

    with et.assert_raises_message(
        RuntimeError,
        tpu="""execute(): expected output shape number of dimensions to match the statically inferred dimensions, got output shape dimensions 2 and inferred dimensions 1 for output tensor 0""",
    ):
      tpu_torch_compile.execute(
          executable, [x, y], [tpu_torch_compile.OutputShape([5, 2])]
      )

  @et.why_tpu_only("TODO: investigate why this is TPU-only.")
  def test_execute_output_shapes_exceeds_bound(self):
    with execution_mode.set_eager_mode(_EagerMode.INTERNAL_DEFER_ALL):
      x = torch.ones(10, device="cpu").to(device=et.device())
      y = torch.ones(10, device="cpu").to(device=et.device())
      z = x + y

    mlir = tpu_torch_compile.build_mlir([z], [x, y])
    executable = tpu_torch_compile.compile_mlir(mlir)

    with et.assert_raises_message(
        RuntimeError,
        tpu="""execute(): expected output shape dimension not to exceed the statically inferred bound, got output shape [15] and inferred shape [10]""",
    ):
      tpu_torch_compile.execute(
          executable, [x, y], [tpu_torch_compile.OutputShape([15])]
      )

  @et.why_tpu_only("For testing TPU compile API validation.")
  def test_traverse_and_compile_invalid_layout_size(self):
    with execution_mode.set_eager_mode(_EagerMode.INTERNAL_DEFER_ALL):
      x = torch.ones(2, 3, device="cpu").to(device=et.device())
      z = x + x

    # 1 argument, but 2 layouts provided. Should fail.
    with et.assert_raises_message(
        RuntimeError,
        tpu="""traverse_and_compile(): expected number of argument_layouts to match the number of argument_tensors, got number of argument_layouts 2 and number of argument_tensors 1""",
    ):
      tpu_torch_compile.traverse_and_compile(
          [z], [x], argument_layouts=[[1, 0], [0, 1]]
      )

  @et.why_tpu_only("For testing TPU compile API validation.")
  def test_traverse_and_compile_invalid_layout_values(self):
    with execution_mode.set_eager_mode(_EagerMode.INTERNAL_DEFER_ALL):
      x = torch.ones(2, 3, device="cpu").to(device=et.device())
      z = x + x

    # Rank mismatch: shape [2, 3] (rank 2), layout [0] (rank 1)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""traverse_and_compile(): expected valid layout for argument 0, got layout [0] for shape [2, 3]""",
    ):
      tpu_torch_compile.traverse_and_compile([z], [x], argument_layouts=[[0]])

    # Out of bounds index: shape [2, 3], layout [2, 0]
    with et.assert_raises_message(
        RuntimeError,
        tpu="""traverse_and_compile(): expected valid layout for argument 0, got layout [2, 0] for shape [2, 3]""",
    ):
      tpu_torch_compile.traverse_and_compile(
          [z], [x], argument_layouts=[[2, 0]]
      )

    # Duplicate index: shape [2, 3], layout [0, 0]
    with et.assert_raises_message(
        RuntimeError,
        tpu="""traverse_and_compile(): expected valid layout for argument 0, got layout [0, 0] for shape [2, 3]""",
    ):
      tpu_torch_compile.traverse_and_compile(
          [z], [x], argument_layouts=[[0, 0]]
      )

  @et.why_tpu_only("For testing TPU compile API validation.")
  def test_traverse_and_compile_view_layout_validated_against_base(self):
    x = torch.ones(2, 3, device=et.device())
    torch.accelerator.synchronize()
    x_row = x[0]
    with execution_mode.set_eager_mode(EagerMode._INTERNAL_COMPILE_FX_GRAPH):
      z = x_row + x_row

    # `x_row` is 1D, but its layout applies to the 2D base buffer of `x`.
    with et.assert_raises_message(
        RuntimeError,
        tpu="""traverse_and_compile(): expected valid layout for argument 0, got layout [0] for shape [2, 3]""",
    ):
      tpu_torch_compile.traverse_and_compile(
          [z], [x_row], argument_layouts=[[0]]
      )

  @parameterized.named_parameters(
      (
          "empty_minor_to_major_with_tiles",
          ([], [[8, 128]], 0),
          """traverse_and_compile(): expected valid layout for argument 0, got layout [] for shape [4, 8]""",
      ),
      (
          "tile_rank_too_large",
          ([1, 0], [[8, 128, 2]], 0),
          """traverse_and_compile(): expected tile of the TpuLayout to have between 1 and 2 dimensions, got tile [8, 128, 2]""",
      ),
      (
          "tile_dimension_not_positive",
          ([1, 0], [[0, 128]], 0),
          """traverse_and_compile(): expected tile dimensions of the TpuLayout to be > 0, got tile [0, 128]""",
      ),
      (
          "element_size_in_bits_negative",
          ([1, 0], [], -1),
          """traverse_and_compile(): expected element_size_in_bits of the TpuLayout to be >= 0, got -1""",
      ),
  )
  @et.why_tpu_only("For testing TPU compile API validation.")
  def test_traverse_and_compile_invalid_tiles_and_element_size(
      self, layout, message
  ):
    x = torch.ones(4, 8, device=et.device())
    with execution_mode.set_eager_mode(EagerMode._INTERNAL_COMPILE_FX_GRAPH):
      z = x + 1.0
    with et.assert_raises_message(RuntimeError, tpu=message):
      tpu_torch_compile.traverse_and_compile(
          [z], [x], argument_layouts=[layout]
      )

  @et.why_tpu_only("For testing TPU compile API validation.")
  def test_missing_input_to_traverse_and_compile(self):
    with execution_mode.set_eager_mode(_EagerMode.INTERNAL_DEFER_ALL):
      x = torch.ones(10, device="cpu").to(device=et.device())
      y = torch.ones(10, device="cpu").to(device=et.device())
      z = x + y
    result_tensors = [z]
    argument_tensors = [x]
    with et.assert_raises_message(
        RuntimeError,
        tpu="""traverse_and_compile(): failed to validate and reorder traversal inputs: identified an argument that was not provided: 10xfloat32""",
    ):
      tpu_torch_compile.traverse_and_compile(result_tensors, argument_tensors)

  @et.why_tpu_only("For testing TPU compile API validation.")
  def test_scan_with_unlifted_buffer_in_graph_module(self):
    class CombineWithBuffer(torch.nn.Module):

      def __init__(self, bias: torch.Tensor):
        super().__init__()
        self.register_buffer("bias", bias)

      def forward(self, carry: torch.Tensor, x: torch.Tensor):
        return carry + x + self.bias, carry + x

    device = et.device()
    gm = torch.fx.symbolic_trace(
        CombineWithBuffer(torch.ones(10, device="cpu").to(device=device))
    )
    init = torch.ones(10, device="cpu").to(device=device)
    xs = torch.ones((4, 10), device="cpu").to(device=device)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""build_mlir(): failed to validate and reorder inputs: identified an argument that was not provided: 10xfloat32""",
    ):
      with execution_mode.set_eager_mode(EagerMode.DEFER_AND_FUSE):
        torch.ops.higher_order.scan(gm, [init], [xs], [])

  @et.why_tpu_only(
      "TPU scan uses an int32 loop counter and rejects static scan dims >"
      " INT32_MAX."
  )
  def test_scan_static_dim_exceeds_int32_max(self):
    """Tests higher_order.scan rejects a static scan dim exceeding INT32_MAX."""

    class Step(torch.nn.Module):

      def forward(self, carry: torch.Tensor, x: torch.Tensor):
        return carry + x, carry - x

    device = et.device()
    gm = torch.fx.symbolic_trace(Step())
    init = torch.zeros((1,), dtype=torch.int8, device=device)
    xs = torch.empty((2**31, 1), dtype=torch.int8, device=device)
    with et.assert_raises_message(
        NotImplementedError,
        tpu="""create_scan_op(): expected scan dimension size to be <= 2147483647, got 2147483648""",
    ):
      with execution_mode.set_eager_mode(EagerMode.DEFER_AND_FUSE):
        carry, _ = torch.ops.higher_order.scan(gm, [init], [xs], [])
        carry.cpu()

  @et.why_tpu_only("TPU while_loop v1 does not support RNG inside cond_fn.")
  def test_while_loop_rng_in_cond_fn(self):
    step = torch.tensor(0, dtype=torch.int32, device=et.device())
    x = torch.ones((2,), device=et.device())
    expected = (
        """torch.while_loop(): random number generation inside cond_fn is not"""
        """ supported on TPU"""
    )
    with et.assert_raises_message(RuntimeError, tpu=expected):
      torch.ops.higher_order.while_loop(
          lambda s, a: (torch.rand((), device=a.device) > 0.5) & (s < 3),
          lambda s, a: (s + 1, a + 1.0),
          (step, x),
          (),
      )

    def cond_with_zero_elem_normal(s, a):
      z = torch.normal(torch.zeros((0,), device=a.device), 1.0)
      return (s < 3) & (z.sum() == 0)

    with et.assert_raises_message(RuntimeError, tpu=expected):
      torch.ops.higher_order.while_loop(
          cond_with_zero_elem_normal,
          lambda s, a: (s + 1, a + 1.0),
          (step, x),
          (),
      )

  @et.why_tpu_only(
      "TPU while_loop tracing installs an export-mode placeholder generator"
      " that rejects eager RNG state accessors."
  )
  def test_while_loop_rng_state_accessor_unsupported(self):
    step = torch.tensor(0, dtype=torch.int32, device=et.device())
    x = torch.ones((2,), device=et.device())

    def body_with_accessor(s, a):
      _ = torch.tpu.default_generators[0].get_state()
      return s + 1, a + 1.0

    with et.assert_raises_message(
        RuntimeError,
        tpu="""get_state(): not supported on an export-mode TPU generator because RNG state is symbolic during graph capture; move RNG seed or state access outside the tracing context""",
    ):
      torch.ops.higher_order.while_loop(
          lambda s, a: s < 2,
          body_with_accessor,
          (step, x),
          (),
      )

  @et.why_tpu_only(
      "TPU while_loop v1 does not support mutating captured tensors or buffers"
      " (mutated_arg_indices)."
  )
  def test_while_loop_mutated_arg_indices_unsupported(self):
    if (
        "mutated_arg_indices" not in inspect.signature(
            type(torch.ops.higher_order.while_loop).__call__
        ).parameters
    ):
      self.skipTest("PyTorch WhileLoopOp does not accept mutated_arg_indices")
    step = torch.tensor(0, dtype=torch.int32, device=et.device())
    x = torch.ones((2,), device=et.device())
    expected = (
        """torch.while_loop(): in-place mutation of captured tensors or"""
        """ buffers inside cond_fn/body_fn is not supported on TPU"""
    )
    with et.assert_raises_message(NotImplementedError, tpu=expected):
      torch.ops.higher_order.while_loop(
          lambda s, a: s < 2,
          lambda s, a: (s + 1, a + 1.0),
          (step, x),
          (),
          mutated_arg_indices="1",
      )

    # Also exercise the public `torch.while_loop` path under `torch.no_grad()`
    # where mutating a captured tensor populates `mutated_arg_indices`.
    buf = torch.zeros((2,), device=et.device())

    def loop_mutating_captured(s0, a0):
      def body(s, a):
        buf.add_(1.0)
        return s + 1, a + buf

      return torch.while_loop(lambda s, a: s < 2, body, (s0, a0))

    with torch.no_grad():
      with et.assert_raises_message(NotImplementedError, tpu=expected):
        loop_mutating_captured(step, x)

  @et.why_tpu_only(
      "TPU while_loop_stack_output and nested while_loop autograd cannot be"
      " traced inside a compiled TPU region."
  )
  def test_while_loop_stack_output_nested_tracing_unsupported(self):
    step = torch.tensor(0, dtype=torch.int32, device=et.device())
    x = torch.ones((2,), device=et.device(), requires_grad=True)

    def inner_loop(s_in, a_in):
      _, out_inner = torch.ops.higher_order.while_loop(
          lambda si, ai: si < 2,
          lambda si, ai: (si + 1, ai + 1.0),
          (s_in, a_in),
          (),
      )
      return out_inner

    _, out_outer = torch.ops.higher_order.while_loop(
        lambda s, a: s < 2,
        lambda s, a: (s + 1, inner_loop(torch.zeros_like(s), a)),
        (step, x),
        (),
    )
    with et.assert_raises_message(
        NotImplementedError,
        tpu=re.compile(
            r"torch\.while_loop\(\): while_loop_stack_output and nested"
            r" while_loop autograd cannot run inside a compiled TPU region.*",
            re.DOTALL,
        ),
    ):
      out_outer.sum().backward()

  @parameterized.named_parameters(
      ("non_scalar_int", lambda: torch.zeros((2,), dtype=torch.int64)),
      ("scalar_float", lambda: torch.tensor(0.0, dtype=torch.float32)),
      ("non_scalar_bool", lambda: torch.zeros((2,), dtype=torch.bool)),
  )
  @et.why_tpu_only(
      "TPU while_loop only promotes 0D integer or bool CPU carries outside"
      " compiled tracing; non-scalar or floating CPU carries are rejected."
  )
  def test_while_loop_cpu_carry_unsupported(self, make_carry):
    bad_carry = make_carry()
    x = torch.ones((2,), device=et.device())
    expected = """torch.while_loop(): expected carried_inputs leaf 0 to be on tpu, got cpu"""

    def loop_fn(c, a):
      return torch.ops.higher_order.while_loop(
          lambda ci, ai: ai.sum() < 5,
          lambda ci, ai: (
              torch.logical_not(ci) if ci.dtype == torch.bool else ci + 1,
              ai + 1.0,
          ),
          (c, a),
          (),
      )

    with et.assert_raises_message(ValueError, tpu=expected):
      loop_fn(bad_carry, x)

    compiled_loop = torch.compile(
        loop_fn, backend="tpu", fullgraph=True, dynamic=False
    )
    with et.assert_raises_message(ValueError, tpu=expected):
      compiled_loop(bad_carry, x)

    def compiled_const_loop(a):
      return loop_fn(bad_carry, a)

    with et.assert_raises_message(ValueError, tpu=expected):
      torch.compile(
          compiled_const_loop, backend="tpu", fullgraph=True, dynamic=False
      )(x)

    def compiled_inline_loop(a):
      return loop_fn(make_carry(), a)

    with et.assert_raises_message(ValueError, tpu=expected):
      torch.compile(
          compiled_inline_loop, backend="tpu", fullgraph=True, dynamic=False
      )(x)

  # TODO(b/597446891): Support autograd (`requires_grad=True`) with CPU
  # floating-point `additional_inputs`.
  @et.why_tpu_only(
      "TPU while_loop autograd backward rejects non-integer CPU carries"
      " allocated for floating-point additional_inputs."
  )
  def test_while_loop_compiled_autograd_cpu_additional_input_unsupported(self):
    cpu_w = torch.tensor(0.5, dtype=torch.float32, requires_grad=True)
    step = torch.tensor(0, dtype=torch.int32, device=et.device())
    x_grad = torch.ones((2,), dtype=torch.float32, device=et.device())

    def autograd_fn(s0, a0, w):
      return torch.while_loop(
          lambda si, ai: si < 2, lambda si, ai: (si + 1, ai * w), (s0, a0)
      )

    _, out_x = torch.compile(
        autograd_fn, backend="tpu", fullgraph=True, dynamic=False
    )(step, x_grad, cpu_w)
    with et.assert_raises_message(
        ValueError,
        tpu="""torch.while_loop(): expected carried_inputs leaf 2 to be on tpu, got cpu""",
    ):
      out_x.sum().backward()

  @et.why_tpu_only(
      "TPU while_loop rejects 0D integer CPU carries during compiled graph"
      " tracing."
  )
  def test_while_loop_traced_cpu_scalar_carry_unsupported(self):
    cpu_zero = torch.zeros((), dtype=torch.int64, device="cpu")
    with execution_mode.set_eager_mode(
        execution_mode.EagerMode._INTERNAL_COMPILE_FX_GRAPH
    ):
      ph_x = tpu_torch_compile.placeholder([2], torch.float32)
      with et.assert_raises_message(
          ValueError,
          tpu="""torch.while_loop(): expected carried_inputs leaf 0 to be on tpu, got cpu""",
      ):
        torch.ops.higher_order.while_loop(
            lambda c, a: c < 2,
            lambda c, a: (c + 1, a + 1.0),
            (cpu_zero, ph_x),
            (),
        )

  @et.why_tpu_only(
      "TPU while_loop v1 requires tensor carries (Python int carries are not"
      " supported)."
  )
  def test_while_loop_int_carry_unsupported(self):
    x = torch.ones((2,), device=et.device())
    with et.assert_raises_message(
        NotImplementedError,
        tpu="""torch.while_loop(): expected carried_inputs leaf 0 to be a tensor, got int""",
    ):
      torch.ops.higher_order.while_loop(
          lambda s, a: s < 2,
          lambda s, a: (s + 1, a + 1.0),
          (0, x),
          (),
      )

  @et.why_tpu_only("TPU while_loop v1 does not support bounded dynamic shapes.")
  def test_while_loop_dynamic_carry_unsupported(self):
    step = torch.tensor(0, dtype=torch.int32, device=et.device())
    x = torch.ones((4,), device=et.device())
    dynamism.mark_dynamic(x, 0, 2, 8)
    expected = (
        """torch.while_loop(): dynamic shapes are not supported for"""
        """ carried_inputs leaf 1"""
    )
    for op in (
        torch.ops.higher_order.while_loop,
        torch.ops.higher_order.while_loop_stack_output,
    ):
      with et.assert_raises_message(NotImplementedError, tpu=expected):
        op(
            lambda s, a: s < 2,
            lambda s, a: (s + 1, a + 1.0),
            (step, x),
            (),
        )

    # Also cover a tensor whose device buffer carries dynamic shape metadata
    # without Python `dynamism.mark_dynamic` annotations.
    pad_res = tpu_torch_compile.get_dynamic_pad_module(
        [([1, 4], torch.float32)], [([1], [8])]
    )
    (dyn_device_x,) = tpu_torch_compile.execute(
        pad_res.executable,
        [torch.ones((1, 4), dtype=torch.float32, device=et.device())],
        output_shapes=[tpu_torch_compile.OutputShape(is_dynamic=True)],
    )
    self.assertFalse(bool(dynamism.get_dynamism_info(dyn_device_x)))
    self.assertTrue(tpu_torch_compile.is_device_shape_dynamic(dyn_device_x))
    # Views of a dynamic tensor are checked through their base buffer rather
    # than through a static view op.
    for dyn_input in (dyn_device_x, dyn_device_x.t(), dyn_device_x.view(-1)):
      with et.assert_raises_message(NotImplementedError, tpu=expected):
        torch.ops.higher_order.while_loop(
            lambda s, a: s < 2,
            lambda s, a: (s + 1, a + 1.0),
            (step, dyn_input),
            (),
        )

    # An async `DEFER_NEVER` `_set_dimension_logical_size` output must also be
    # rejected even before synchronizing or completing execution.
    static_x = torch.ones((4,), device=et.device())
    size = torch.tensor(2, dtype=torch.int32, device=et.device())
    with execution_mode.set_eager_mode(execution_mode.EagerMode.DEFER_NEVER):
      pending_dyn_x = torch.ops.tpu._set_dimension_logical_size(
          static_x, 0, size
      )
      with et.assert_raises_message(NotImplementedError, tpu=expected):
        torch.ops.higher_order.while_loop(
            lambda s, a: s < 2,
            lambda s, a: (s + 1, a + 1.0),
            (step, pending_dyn_x),
            (),
        )

    # Un-synchronized outputs from compiled executables whose HLO result is
    # bounded-dynamic (via either `tpu_torch_compile.execute` with inferred
    # shapes or explicit static `OutputShape` metadata) must also be rejected
    # synchronously before worker completion or during capture.
    pad_in = torch.ones((1, 4), dtype=torch.float32, device=et.device())
    with execution_mode.set_eager_mode(execution_mode.EagerMode.DEFER_NEVER):
      (pending_inferred_dyn,) = tpu_torch_compile.execute(
          pad_res.executable, [pad_in]
      )
      with et.assert_raises_message(NotImplementedError, tpu=expected):
        torch.ops.higher_order.while_loop(
            lambda s, a: s < 2,
            lambda s, a: (s + 1, a + 1.0),
            (step, pending_inferred_dyn),
            (),
        )
      (pending_static_spec_dyn,) = tpu_torch_compile.execute(
          pad_res.executable,
          [pad_in],
          output_shapes=[tpu_torch_compile.OutputShape(is_dynamic=False)],
      )
      with et.assert_raises_message(NotImplementedError, tpu=expected):
        torch.ops.higher_order.while_loop(
            lambda s, a: s < 2,
            lambda s, a: (s + 1, a + 1.0),
            (step, pending_static_spec_dyn),
            (),
        )

    # Inside graph capture, compiled `kPendingExecution` buffers never execute
    # during capture and permanently have `known_device_shape() == nullptr`.
    if utils.get_torch_version() >= (2, 12):
      stream = torch.Stream(device=step.device)
      graph = torch.accelerator.Graph()
      try:
        with stream, graph:
          (captured_inferred_dyn,) = tpu_torch_compile.execute(
              pad_res.executable, [pad_in]
          )
          with et.assert_raises_message(NotImplementedError, tpu=expected):
            torch.ops.higher_order.while_loop(
                lambda s, a: s < 2,
                lambda s, a: (s + 1, a + 1.0),
                (step, captured_inferred_dyn),
                (),
            )
          (captured_static_spec_dyn,) = tpu_torch_compile.execute(
              pad_res.executable,
              [pad_in],
              output_shapes=[tpu_torch_compile.OutputShape(is_dynamic=False)],
          )
          with et.assert_raises_message(NotImplementedError, tpu=expected):
            torch.ops.higher_order.while_loop(
                lambda s, a: s < 2,
                lambda s, a: (s + 1, a + 1.0),
                (step, captured_static_spec_dyn),
                (),
            )
      finally:
        graph.reset()

    # A materialized `_set_dimension_logical_size` output reports its dynamic
    # shape only through `known_device_shape()`.
    with execution_mode.set_eager_mode(execution_mode.EagerMode.DEFER_NEVER):
      known_dyn_x = torch.ops.tpu._set_dimension_logical_size(static_x, 0, size)
      torch.accelerator.synchronize()
    with et.assert_raises_message(NotImplementedError, tpu=expected):
      torch.ops.higher_order.while_loop(
          lambda s, a: s < 2,
          lambda s, a: (s + 1, a + 1.0),
          (step, known_dyn_x),
          (),
      )

    # Deferred ops that lower to bounded dynamic tensors are detected through
    # downstream deferred ops without materializing them, even when all their
    # inputs are static.
    start = torch.tensor(0.0, device=et.device())
    end = torch.tensor(2.0, device=et.device())
    step_size = torch.tensor(1.0, device=et.device())
    full_size = torch.tensor(4, dtype=torch.int32, device=et.device())
    with execution_mode.set_eager_mode(execution_mode.EagerMode.DEFER_AND_FUSE):
      for deferred_dyn_x in (
          torch.ops.tpu._set_dimension_logical_size(static_x, 0, size) * 2.0,
          torch.ops.tpu._pad_real_to_static(static_x, [size], [4], [True]),
          torch.ops.tpu._dynamic_arange(
              start, end, step_size, 4, torch.float32
          ),
          torch.ops.tpu._dynamic_broadcast(step_size, [size], [], [4], [True]),
          torch.ops.tpu._dynamic_reshape(static_x, [full_size], [4], [True]),
      ):
        with et.assert_raises_message(NotImplementedError, tpu=expected):
          torch.ops.higher_order.while_loop(
              lambda s, a: s < 2,
              lambda s, a: (s + 1, a + 1.0),
              (step, deferred_dyn_x),
              (),
          )
      stack_dyn_x = (
          torch.ops.tpu._set_dimension_logical_size(static_x, 0, size) * 2.0
      )
      with et.assert_raises_message(NotImplementedError, tpu=expected):
        torch.ops.higher_order.while_loop_stack_output(
            lambda s, a: s < 2,
            lambda s, a: (s + 1, a + 1.0),
            (step, stack_dyn_x),
            (),
        )

    # Bounded-dynamic `additional_inputs` must also be rejected cleanly.
    with et.assert_raises_message(
        NotImplementedError,
        tpu="""torch.while_loop(): dynamic shapes are not supported for additional_inputs leaf 0""",
    ):
      torch.ops.higher_order.while_loop(
          lambda s, a, extra: s < 2,
          lambda s, a, extra: (s + 1, a + 1.0),
          (step, static_x),
          (dyn_device_x,),
      )

    # The TPU backend rejects bounded dynamic `torch.compile` inputs before
    # they reach `while_loop`, which receives their symbolic sizes as inputs.
    def compiled_loop(s0, a0):
      return torch.while_loop(
          lambda s, a: s < 2, lambda s, a: (s + 1, a + 1.0), (s0, a0)
      )

    dyn_compile_x = torch.ones((4, 8), device=et.device())
    torch._dynamo.mark_dynamic(dyn_compile_x, 0, min=2, max=16)
    compiled = torch.compile(compiled_loop, backend="tpu", fullgraph=True)
    with et.assert_raises_message(
        RuntimeError,
        tpu=re.compile(
            r".*NotImplementedError: Detected following unhandled SymInt"
            r" usage\(s\) in FX graph\..*Node 'while_loop'.*",
            re.DOTALL,
        ),
    ):
      compiled(step, dyn_compile_x)

    # A compiled dynamic prefix before `while_loop_stack_output` produces a
    # bounded-dynamic carry tensor at runtime, which `_validate_inputs` rejects.
    def compiled_stack_prefix_loop(s0, a0):
      return torch.ops.higher_order.while_loop_stack_output(
          lambda s, a: s < 2,
          lambda s, a: (s + 1, a + 1.0),
          (s0, a0 * 2.0),
          (),
      )

    dyn_stack_x = torch.ones((4, 8), device=et.device())
    torch._dynamo.mark_dynamic(dyn_stack_x, 0, min=2, max=16)
    compiled_stack = torch.compile(
        compiled_stack_prefix_loop,
        backend="tpu",
        fullgraph=True,
        dynamic=None,
    )
    with et.assert_raises_message(NotImplementedError, tpu=expected):
      compiled_stack(step, dyn_stack_x)

  @et.why_tpu_only(
      "GPU eager while_loop does not require unused additional_inputs to live"
      " on the accelerator."
  )
  def test_while_loop_cpu_additional_input(self):
    step = torch.tensor(0, dtype=torch.int32, device=et.device())
    x = torch.tensor([1.0, 2.0], dtype=torch.float32, device=et.device())
    cpu_t = torch.tensor([1.0, 2.0], dtype=torch.float32, device="cpu")
    with et.assert_raises_message(
        ValueError,
        tpu="""torch.while_loop(): expected additional_inputs leaf 0 to be on tpu, got cpu""",
    ):
      torch.ops.higher_order.while_loop(
          lambda s, a, c: s < 1,
          lambda s, a, c: (s + 1, a),
          (step, x),
          (cpu_t,),
      )

  @et.why_tpu_only(
      "TPU traces body_fn statically even when cond_fn returns False, whereas"
      " GPU eager skips body_fn."
  )
  def test_while_loop_body_fn_wrong_output_count(self):
    step = torch.tensor(0, dtype=torch.int32, device=et.device())
    x = torch.tensor([1.0, 2.0], dtype=torch.float32, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""torch.while_loop(): expected body_fn to return 2 outputs, got 1""",
    ):
      torch.ops.higher_order.while_loop(
          lambda s, a: False,
          lambda s, a: (s + 1,),
          (step, x),
          (),
      )

  @et.why_tpu_only(
      "GPU eager while_loop permits non-tensor body_fn outputs, whereas TPU"
      " requires tensors."
  )
  def test_while_loop_body_fn_non_tensor_output(self):
    step = torch.tensor(0, dtype=torch.int32, device=et.device())
    x = torch.tensor([1.0, 2.0], dtype=torch.float32, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""torch.while_loop(): expected body_fn output 1 to be a tensor, got int""",
    ):
      torch.ops.higher_order.while_loop(
          lambda s, a: s < 1,
          lambda s, a: (s + 1, 42),
          (step, x),
          (),
      )

  @et.why_tpu_only(
      "GPU eager while_loop does not validate that body_fn outputs match carry"
      " shape and dtype."
  )
  def test_while_loop_body_fn_dtype_mismatch(self):
    step = torch.tensor(0, dtype=torch.int32, device=et.device())
    x = torch.tensor([1.0, 2.0], dtype=torch.float32, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""torch.while_loop(): expected body_fn output 1 to have shape [2] and dtype float32, got shape [2] and dtype int64""",
    ):
      torch.ops.higher_order.while_loop(
          lambda s, a: s < 1,
          lambda s, a: (s + 1, a.to(torch.int64)),
          (step, x),
          (),
      )
    with et.assert_raises_message(
        RuntimeError,
        tpu="""torch.while_loop(): expected body_fn output 1 to have shape [2] and dtype float32, got shape [1, 2] and dtype float32""",
    ):
      torch.ops.higher_order.while_loop(
          lambda s, a: s < 1,
          lambda s, a: (s + 1, a.unsqueeze(0)),
          (step, x),
          (),
      )

  @et.why_tpu_only(
      "TPU requires cond_fn to return a 0D bool tensor on the same TPU device"
      " as the loop inputs."
  )
  def test_while_loop_cond_fn_wrong_device(self):
    step = torch.tensor(0, dtype=torch.int32, device=et.device())
    x = torch.tensor([1.0, 2.0], dtype=torch.float32, device=et.device())
    # Device mismatch only (0D bool on cpu).
    with et.assert_raises_message(
        RuntimeError,
        tpu="""torch.while_loop(): expected cond_fn to return a 0D bool tensor on tpu:0 or a bool, got 0D bool tensor on cpu""",
    ):
      torch.ops.higher_order.while_loop(
          lambda s, a: torch.tensor(True, dtype=torch.bool, device="cpu"),
          lambda s, a: (s + 1, a),
          (step, x),
          (),
      )

  @et.why_tpu_only(
      "TPU preserves the torch.while_loop(): prefix under synchronous"
      " torch.compile tracing."
  )
  def test_while_loop_error_prefix_under_compile(self):
    step = torch.tensor(0, dtype=torch.int32, device=et.device())
    x = torch.ones((2,), device=et.device())

    def compiled_cond_rng(s0, a0):
      return torch.while_loop(
          lambda s, a: (torch.rand((), device=a.device) > 0.5) & (s < 3),
          lambda s, a: (s + 1, a + 1.0),
          (s0, a0),
      )

    compiled = torch.compile(
        compiled_cond_rng, backend="tpu", fullgraph=True, dynamic=False
    )
    with et.assert_raises_message(
        RuntimeError,
        tpu=re.compile(
            r".*RuntimeError: torch\.while_loop\(\): random number generation"
            r" inside cond_fn is not supported on TPU.*",
            re.DOTALL,
        ),
    ):
      compiled(step, x)

  @et.why_tpu_only(
      "GPU eager while_loop executes 0-carry loops without requiring a TPU"
      " dispatch target, whereas TPU requires at least 1 carry tensor."
  )
  def test_while_loop_empty_carries(self):
    extra = torch.ones((2,), device=et.device())
    with et.assert_raises_message(
        ValueError,
        tpu="""torch.while_loop(): expected at least 1 carry tensor, got 0""",
    ):
      torch.ops.higher_order.while_loop(
          lambda e: False,
          lambda e: (),
          (),
          (extra,),
      )

  @et.why_tpu_only(
      "GPU eager while_loop allows Python closures to capture external tensors"
      " without passing them via additional_inputs."
  )
  def test_while_loop_captured_external_tensor(self):
    step = torch.tensor(0, dtype=torch.int32, device=et.device())
    x = torch.ones((2,), device=et.device())
    captured = torch.full((2,), 3.0, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""torch.while_loop(): body_fn captured an external tensor; pass captured tensors via additional_inputs""",
    ):
      torch.ops.higher_order.while_loop(
          lambda s, a: s < 2,
          lambda s, a: (s + 1, a + captured),
          (step, x),
          (),
      )
    captured_limit = torch.tensor(2, dtype=torch.int32, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""torch.while_loop(): cond_fn captured an external tensor; pass captured tensors via additional_inputs""",
    ):
      torch.ops.higher_order.while_loop(
          lambda s, a: s < captured_limit,
          lambda s, a: (s + 1, a + 1.0),
          (step, x),
          (),
      )
    # Returning a captured tensor directly reaches `build_mlir` as an
    # already-materialized result rather than as an unprovided argument.
    with et.assert_raises_message(
        RuntimeError,
        tpu="""torch.while_loop(): body_fn captured an external tensor; pass captured tensors via additional_inputs""",
    ):
      torch.ops.higher_order.while_loop(
          lambda s, a: s < 2,
          lambda s, a: (s + 1, captured),
          (step, x),
          (),
      )
    captured_pred = torch.tensor(True, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""torch.while_loop(): cond_fn captured an external tensor; pass captured tensors via additional_inputs""",
    ):
      torch.ops.higher_order.while_loop(
          lambda s, a: captured_pred,
          lambda s, a: (s + 1, a + 1.0),
          (step, x),
          (),
      )

  @et.why_tpu_only(
      "TPU while_loop v1 does not lift ExportedProgram parameters/buffers into"
      " subgraph arguments."
  )
  def test_while_loop_stateful_exported_program_unsupported(self):
    class StatefulBody(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.full((2,), 2.0, device=et.device())
        )

      def forward(self, s, a):
        return s + 1, a * self.weight

    class BufferOnlyBody(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.register_buffer("bias", torch.full((2,), 0.5, device=et.device()))

      def forward(self, s, a):
        return s + 1, a + self.bias

    class ConstantOnlyBody(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.const = torch.full((2,), 3.0, device=et.device())

      def forward(self, s, a):
        return s + 1, a + self.const

    step = torch.tensor(0, dtype=torch.int32, device=et.device())
    x = torch.ones((2,), device=et.device())
    with torch.no_grad():
      body_ep = torch.export.export(StatefulBody(), (step, x))
      buf_ep = torch.export.export(BufferOnlyBody(), (step, x))
      const_ep = torch.export.export(ConstantOnlyBody(), (step, x))
    self.assertNotEmpty(body_ep.graph_signature.parameters)
    self.assertEmpty(buf_ep.graph_signature.parameters)
    self.assertNotEmpty(buf_ep.graph_signature.buffers)
    self.assertEmpty(const_ep.graph_signature.parameters)
    self.assertEmpty(const_ep.graph_signature.buffers)
    self.assertNotEmpty(
        getattr(const_ep.graph_signature, "lifted_tensor_constants", ())
    )
    expected = (
        """torch.while_loop(): stateful ExportedProgram subgraphs (with"""
        """ parameters or buffers) are not supported on TPU"""
    )
    for stateful_ep in (body_ep, buf_ep, const_ep):
      with et.assert_raises_message(NotImplementedError, tpu=expected):
        torch.ops.higher_order.while_loop(
            lambda s, a: s < 2, stateful_ep, (step, x), ()
        )
    with execution_mode.set_eager_mode(_EagerMode.INTERNAL_COMPILE_FX_GRAPH):
      ph_step = tpu_torch_compile.placeholder([], torch.int32)
      ph_x = tpu_torch_compile.placeholder([2], torch.float32)
      with et.assert_raises_message(NotImplementedError, tpu=expected):
        torch.ops.higher_order.while_loop(
            lambda s, a: s < 2, body_ep, (ph_step, ph_x), ()
        )

  @parameterized.product(
      use_buffer=[True, False],
      stack_output=[False, True],
  )
  @et.why_tpu_only(
      "TPU while_loop traces a user GraphModule without mutating its tensor"
      " attributes into constants, so captured module buffers and plain"
      " attributes surface as external tensors."
  )
  def test_while_loop_user_graph_module_not_mutated(
      self, use_buffer: bool, stack_output: bool
  ):
    class BodyWithAttr(torch.nn.Module):

      def __init__(self):
        super().__init__()
        bias = torch.full((2,), 2.0, device=et.device())
        if use_buffer:
          self.register_buffer("bias", bias)
        else:
          self.bias = bias

      def forward(self, s, a):
        return s + 1, a + self.bias

    step = torch.tensor(0, dtype=torch.int32, device=et.device())
    x = torch.ones((2,), device=et.device())
    body_gm = torch.fx.symbolic_trace(BodyWithAttr())
    orig_bias = body_gm.bias
    loop_op = (
        torch.ops.higher_order.while_loop_stack_output
        if stack_output
        else torch.ops.higher_order.while_loop
    )
    with et.assert_raises_message(
        RuntimeError,
        tpu="""torch.while_loop(): body_fn captured an external tensor; pass captured tensors via additional_inputs""",
    ):
      loop_op(
          lambda s, a: s < 2,
          body_gm,
          (step, x),
          (),
      )
    self.assertIs(body_gm.bias, orig_bias)
    self.assertFalse(tpu_torch_compile.is_constant_tensor(body_gm.bias))

  @et.why_tpu_only(
      "GPU eager while_loop supports explicit torch.Generator instances inside"
      " body_fn and cond_fn."
  )
  def test_while_loop_explicit_generator_unsupported(self):
    step = torch.tensor(0, dtype=torch.int32, device=et.device())
    x = torch.ones((2,), device=et.device())
    gen = torch.Generator(device=et.device())
    gen.manual_seed(42)
    offset_before = gen.get_offset()
    expected_msg = (
        """uniform_(): explicit TPU generator is not supported during graph"""
        """ tracing (e.g. inside torch.while_loop or torch.compile)"""
    )
    with et.assert_raises_message(NotImplementedError, tpu=expected_msg):
      torch.ops.higher_order.while_loop(
          lambda s, a: s < 2,
          lambda s, a: (
              s + 1,
              a + torch.rand((2,), generator=gen, device=a.device),
          ),
          (step, x),
          (),
      )
    self.assertEqual(gen.get_offset(), offset_before)

    def cond_with_unused_draw(s, a):
      _ = torch.rand((2,), generator=gen, device=a.device)
      return s < 2

    with et.assert_raises_message(NotImplementedError, tpu=expected_msg):
      torch.ops.higher_order.while_loop(
          cond_with_unused_draw,
          lambda s, a: (s + 1, a + 1.0),
          (step, x),
          (),
      )
    self.assertEqual(gen.get_offset(), offset_before)

    # Also verify non-export rejection fires cleanly under export tracing even
    # when no export-mode default generator override is installed.
    tpu_torch_compile.clear_export_mode_default_device_generators()
    with execution_mode.set_eager_mode(_EagerMode.INTERNAL_COMPILE_FX_GRAPH):
      with et.assert_raises_message(NotImplementedError, tpu=expected_msg):
        _ = torch.rand((2,), generator=gen, device=et.device())
    self.assertEqual(gen.get_offset(), offset_before)

  @et.why_tpu_only(
      "Export-mode graph tracing without an active export generator is a"
      " TPU-internal tracing state."
  )
  def test_while_loop_nested_rng_without_export_generator(self):
    tpu_torch_compile.clear_export_mode_default_device_generators()
    with execution_mode.set_eager_mode(_EagerMode.INTERNAL_COMPILE_FX_GRAPH):
      step = tpu_torch_compile.placeholder([], torch.int32)
      x = tpu_torch_compile.placeholder([2], torch.float32)
      with et.assert_raises_message(
          RuntimeError,
          tpu="""torch.while_loop(): random number generation inside a nested trace without an active export generator is not supported on TPU""",
      ):
        torch.ops.higher_order.while_loop(
            lambda s, a: s < 2,
            lambda s, a: (s + 1, a + torch.rand_like(a)),
            (step, x),
            (),
        )
      # Cleanup must leave no export-mode generator override behind.
      with et.assert_raises_message(
          RuntimeError,
          tpu="""get_default_generator(): expected export mode default generator to be set for device 0, got none""",
      ):
        _ = _device_ops_backend.get_default_generator(0)

  @et.why_tpu_only(
      "GPU eager while_loop does not require body_fn outputs to remain on the"
      " accelerator."
  )
  def test_while_loop_body_fn_cpu_output(self):
    step = torch.tensor(0, dtype=torch.int32, device=et.device())
    x = torch.ones((2,), device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""torch.while_loop(): expected body_fn output 1 to be on tpu:0, got cpu""",
    ):
      torch.ops.higher_order.while_loop(
          lambda s, a: s < 2,
          lambda s, a: (s + 1, torch.ones((2,), device="cpu")),
          (step, x),
          (),
      )

  @et.why_tpu_only(
      "TPU while_loop lowers packed float4_e2m1fn_x2 tensors only when they"
      " are packed along their last dimension."
  )
  def test_while_loop_packed_sub_byte_layout_unsupported(self):
    step = torch.tensor(0, dtype=torch.int32, device=et.device())
    fp4 = torch.empty((2, 4), dtype=torch.float4_e2m1fn_x2, device=et.device())
    fp4_slice = fp4[:, 1:3]
    self.assertFalse(fp4_slice.is_contiguous())
    with et.assert_raises_message(
        NotImplementedError,
        tpu="""torch.while_loop(): non-contiguous float4_e2m1fn_x2 tensors are not supported for carried_inputs leaf 1""",
    ):
      torch.ops.higher_order.while_loop(
          lambda s, a: s < 2,
          lambda s, a: (s + 1, a),
          (step, fp4_slice),
          (),
      )
    with et.assert_raises_message(
        NotImplementedError,
        tpu="""torch.while_loop(): non-contiguous float4_e2m1fn_x2 tensors are not supported for additional_inputs leaf 0""",
    ):
      torch.ops.higher_order.while_loop(
          lambda s, a, extra: s < 2,
          lambda s, a, extra: (s + 1, a),
          (step, fp4),
          (fp4_slice,),
      )

    square = torch.empty(
        (2, 2), dtype=torch.float4_e2m1fn_x2, device=et.device()
    )
    with et.assert_raises_message(
        NotImplementedError,
        tpu="""torch.while_loop(): non-contiguous float4_e2m1fn_x2 tensors are not supported for body_fn output 1""",
    ):
      torch.ops.higher_order.while_loop(
          lambda s, a: s < 2,
          lambda s, a: (s + 1, a.t()),
          (step, square),
          (),
      )

    # A contiguous view with a size-1 last dimension can be packed along dim 0,
    # which the traced `@main` arguments cannot express.
    dim0_packed = torch.empty(
        (3, 1), dtype=torch.float4_e2m1fn_x2, device=et.device()
    ).t()
    self.assertTrue(dim0_packed.is_contiguous())
    dim0_packed_msg = """create_while_loop_op(): packed sub-byte input 1 must be packed along the last dimension; got buffer shape [2, 3] for input shape [1, 3]"""
    with et.assert_raises_message(NotImplementedError, tpu=dim0_packed_msg):
      torch.ops.higher_order.while_loop(
          lambda s, a: s < 2,
          lambda s, a: (s + 1, a),
          (step, dim0_packed),
          (),
      )
    with et.assert_raises_message(NotImplementedError, tpu=dim0_packed_msg):
      torch.ops.higher_order.while_loop(
          lambda s, extra: s < 2,
          lambda s, extra: (s + 1,),
          (step,),
          (dim0_packed,),
      )
    # A contiguous `body_fn` output can likewise be packed along dim 0, which
    # changes its traced `@main` result type.
    fp4_row = torch.empty(
        (1, 3), dtype=torch.float4_e2m1fn_x2, device=et.device()
    )
    with et.assert_raises_message(
        RuntimeError,
        tpu="""create_while_loop_op(): expected body_module @main result 1 to be 2D float4_e2m1fn_x2 tensor with shape [1, 6], got 2D float4_e2m1fn_x2 tensor with shape [2, 3]""",
    ):
      torch.ops.higher_order.while_loop(
          lambda s, a: s < 2,
          lambda s, a: (s + 1, a.reshape(3, 1).t()),
          (step, fp4_row),
          (),
      )

  @et.why_tpu_only(
      "TPU pinned-host activation offloading (torch.ops.ao.offload) is a"
      " TPU-specific tensor representation."
  )
  def test_while_loop_pinned_host_tensor_unsupported(self):
    _ensure_ao_ops_registered()
    step = torch.tensor(0, dtype=torch.int32, device=et.device())
    x = torch.ones((2,), device=et.device())
    offloaded = torch.ops.ao.offload(x)
    for pinned_carry in (offloaded, offloaded[1:]):
      with et.assert_raises_message(
          NotImplementedError,
          tpu="""torch.while_loop(): pinned host tensors are not supported for carried_inputs leaf 1""",
      ):
        torch.ops.higher_order.while_loop(
            lambda s, a: s < 2,
            lambda s, a: (s + 1, a + 1.0),
            (step, pinned_carry),
            (),
        )
    with et.assert_raises_message(
        NotImplementedError,
        tpu="""torch.while_loop(): pinned host tensors are not supported for additional_inputs leaf 0""",
    ):
      torch.ops.higher_order.while_loop(
          lambda s, a, extra: s < 2,
          lambda s, a, extra: (s + 1, a + 1.0),
          (step, x),
          (offloaded,),
      )
    with et.assert_raises_message(
        NotImplementedError,
        tpu="""torch.while_loop(): pinned host tensors are not supported for body_fn output 1""",
    ):
      torch.ops.higher_order.while_loop(
          lambda s, a: s < 2,
          lambda s, a: (s + 1, torch.ops.ao.offload(a + 1.0)),
          (step, x),
          (),
      )
    with et.assert_raises_message(
        NotImplementedError,
        tpu="""torch.while_loop(): pinned host tensors are not supported for cond_fn output""",
    ):
      torch.ops.higher_order.while_loop(
          lambda s, a: torch.ops.ao.offload(s < 2),
          lambda s, a: (s + 1, a + 1.0),
          (step, x),
          (),
      )

  @et.why_tpu_only("For testing TPU compile API validation.")
  def test_missing_input_to_build_mlir(self):
    with execution_mode.set_eager_mode(_EagerMode.INTERNAL_DEFER_ALL):
      x = torch.ones(10, device="cpu").to(device=et.device())
      y = torch.ones(10, device="cpu").to(device=et.device())
      z = x + y
    result_tensors = [z]
    argument_tensors = [x]
    with et.assert_raises_message(
        RuntimeError,
        tpu="""build_mlir(): failed to validate and reorder inputs: identified an argument that was not provided: 10xfloat32""",
    ):
      tpu_torch_compile.build_mlir(result_tensors, argument_tensors)

  @et.why_tpu_only("For testing TPU compile API validation.")
  def test_compile_mlir_invalid_layout_size(self):
    with execution_mode.set_eager_mode(_EagerMode.INTERNAL_DEFER_ALL):
      x = torch.ones(2, 3, device="cpu").to(device=et.device())
      z = x + x
    mlir = tpu_torch_compile.build_mlir([z], [x])

    # 1 argument, but 2 layouts provided. Should fail.
    with et.assert_raises_message(
        RuntimeError,
        tpu="""compile_mlir(): number of argument layouts (2) does not match number of arguments in MLIR main function (1)""",
    ):
      tpu_torch_compile.compile_mlir(mlir, argument_layouts=[[1, 0], [0, 1]])

  @et.why_tpu_only("For testing TPU compile API validation.")
  def test_compile_mlir_invalid_layout_values(self):
    with execution_mode.set_eager_mode(_EagerMode.INTERNAL_DEFER_ALL):
      x = torch.ones(2, 3, device="cpu").to(device=et.device())
      z = x + x
    mlir = tpu_torch_compile.build_mlir([z], [x])

    # Rank mismatch: shape [2, 3] (rank 2), layout [0] (rank 1)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""compile_mlir(): expected valid layout for argument 0, got layout [0] for shape [2, 3]""",
    ):
      tpu_torch_compile.compile_mlir(mlir, argument_layouts=[[0]])

    # Out of bounds index: shape [2, 3], layout [2, 0]
    with et.assert_raises_message(
        RuntimeError,
        tpu="""compile_mlir(): expected valid layout for argument 0, got layout [2, 0] for shape [2, 3]""",
    ):
      tpu_torch_compile.compile_mlir(mlir, argument_layouts=[[2, 0]])

    # Duplicate index: shape [2, 3], layout [0, 0]
    with et.assert_raises_message(
        RuntimeError,
        tpu="""compile_mlir(): expected valid layout for argument 0, got layout [0, 0] for shape [2, 3]""",
    ):
      tpu_torch_compile.compile_mlir(mlir, argument_layouts=[[0, 0]])

  @et.why_tpu_only("For testing TPU compile API validation.")
  def test_compile_mlir_missing_main(self):
    mlir_text = """
module {
  func.func @not_main(%arg0: tensor<2x3xf32>) -> tensor<2x3xf32> {
    return %arg0 : tensor<2x3xf32>
  }
}
"""
    module = tpu_torch_compile.parse_mlir_text(mlir_text)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""compile_mlir(): could not find 'main' function in MLIR module""",
    ):
      tpu_torch_compile.compile_mlir(module, argument_layouts=[[1, 0]])

  @et.why_tpu_only("For testing TPU compile API validation.")
  def test_compile_mlir_invalid_argument_type(self):
    mlir_text = """
module {
  func.func @main(%arg0: tensor<2x3xi17>) {
    return
  }
}
"""
    module = tpu_torch_compile.parse_mlir_text(mlir_text)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""compile_mlir(): failed to convert MLIR type to XLA shape""",
    ):
      tpu_torch_compile.compile_mlir(module, argument_layouts=[[1, 0]])

  # PyTorch CPU does not raise an error when 1D g size does not match the size
  # of weight in the normalization dimension. TPU validates this strictly to
  # avoid division shape mismatches during StableHLO compilation.
  @et.why_tpu_only(
      "TPU enforces strict shape validation to avoid StableHLO compilation"
      " failures, whereas CPU/CUDA behavior is unsafe or undefined."
  )
  def test_weight_norm_interface_g_size_mismatch(self):
    v = torch.ones(2, 3, device=et.device(), dtype=torch.float32)
    g = torch.ones(3, device=et.device(), dtype=torch.float32)

    with et.assert_raises_message(
        RuntimeError,
        tpu="""weight_norm_interface(): expected weight magnitude (g) size 0 to match weight size 2 at dimension 0, got 3""",
    ):
      torch._weight_norm(v, g, 0)

  # PyTorch CPU does not raise an error when g has invalid shape for same rank
  # (the CPU fused kernel silently ignores extra elements). However, TPU must
  # validate this strictly because incompatible shapes will cause division and
  # broadcasting failures during StableHLO compilation.
  @et.why_tpu_only(
      "TPU enforces strict shape validation to avoid StableHLO compilation"
      " failures, whereas CPU/CUDA behavior is unsafe or undefined."
  )
  def test_weight_norm_interface_g_shape_mismatch_same_rank(self):
    v = torch.ones(2, 3, device=et.device(), dtype=torch.float32)
    g = torch.ones(3, 3, device=et.device(), dtype=torch.float32)

    with et.assert_raises_message(
        RuntimeError,
        tpu="""weight_norm_interface(): expected the size of the weight magnitude (g) at dimension 0 to be 1, got 3""",
    ):
      torch._weight_norm(v, g, 1)

  @et.why_tpu_only(
      "TPU enforces strict shape validation to avoid StableHLO compilation"
      " failures, whereas CPU/CUDA behavior is unsafe or undefined."
  )
  def test_weight_norm_interface_g_rank_mismatch(self):
    v = torch.ones(2, 3, 4, device=et.device(), dtype=torch.float32)
    g = torch.ones(2, 3, device=et.device(), dtype=torch.float32)

    with et.assert_raises_message(
        RuntimeError,
        tpu="""weight_norm_interface(): expected the weight magnitude (g) to be a scalar, a 1D tensor, or have the same rank as v, got a tensor of shape [2, 3]""",
    ):
      torch._weight_norm(v, g, 0)

  @et.why_tpu_only(
      "TPU enforces strict shape validation to avoid StableHLO compilation"
      " failures, whereas CPU/CUDA behavior is unsafe or undefined."
  )
  def test_weight_norm_interface_g_shape_mismatch_norm_dim(self):
    v = torch.ones(2, 3, device=et.device(), dtype=torch.float32)
    g = torch.ones(1, 2, device=et.device(), dtype=torch.float32)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""weight_norm_interface(): expected the size of the weight magnitude (g) at dimension 1 to be 3, got 2""",
    ):
      torch._weight_norm(v, g, 1)

  @et.why_tpu_only("Bounded dynamism is a TPU-specific feature.")
  def test_bitcast_dynamic_shape(self):
    inp = torch.ones(5, 2, device=et.device(), dtype=torch.int32)

    # Mark dimension 0 of `inp` as dynamic.
    dynamism.mark_dynamic(inp, 0, 4, 10)

    # TODO: Error eagerly, i.e. without having to call the op builder.
    with et.assert_raises_message(
        RuntimeError,
        tpu="""copy_(): expected all dimensions of the bitcast input tensor to be static, got 1 dynamic dimension within shape [dyn, 2]; calling ViewPrimitiveShlo() with input shape=[dyn, 2] and primitive=bitcast(from_type=int32, to_type=int64)""",
    ):
      # clone to force the bitcast to happen on TPU and not on CPU
      out = inp.view(torch.int64).clone()
      out.cpu()

  @et.why_tpu_only("TODO: investigate why this is TPU-only.")
  def test_ctc_loss_backward_targets_1d_or_2d(self):
    log_probs = torch.randn(5, 2, 3, device=et.device())
    targets = torch.randint(
        1, 3, (2, 3, 4), dtype=torch.int32, device=et.device()
    )
    input_lengths = torch.tensor([5, 5], dtype=torch.int32, device=et.device())
    target_lengths = torch.tensor([3, 3], dtype=torch.int32, device=et.device())
    neg_log_likelihood = torch.randn(2, device=et.device())
    log_alpha = torch.randn(2, 5, 7, device=et.device())
    grad_out = torch.randn(2, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""ctc_loss_backward(): expected targets to be 1D or 2D, got 3D""",
    ):
      torch.ops.aten._ctc_loss_backward.Tensor(
          grad_out,
          log_probs,
          targets,
          input_lengths,
          target_lengths,
          neg_log_likelihood,
          log_alpha,
          0,
          False,
      )

  @et.why_tpu_only("TODO: investigate why this is TPU-only.")
  def test_ctc_loss_backward_input_lengths_size_match_batch_size(self):
    grad_out = torch.randn(2, device=et.device())
    log_probs = torch.randn(5, 2, 3, device=et.device())
    targets = torch.randint(1, 3, (2, 3), dtype=torch.int32, device=et.device())
    input_lengths = torch.tensor(
        [5, 5, 5], dtype=torch.int32, device=et.device()
    )
    target_lengths = torch.tensor([3, 3], dtype=torch.int32, device=et.device())
    neg_log_likelihood = torch.randn(2, device=et.device())
    log_alpha = torch.randn(2, 5, 7, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""ctc_loss_backward(): expected input_lengths to have batch_size (2) elements, got 3""",
    ):
      torch.ops.aten._ctc_loss_backward.Tensor(
          grad_out,
          log_probs,
          targets,
          input_lengths,
          target_lengths,
          neg_log_likelihood,
          log_alpha,
          0,
          False,
      )

  @et.why_tpu_only("TODO: investigate why this is TPU-only.")
  def test_ctc_loss_backward_target_lengths_size_match_batch_size(self):
    grad_out = torch.randn(2, device=et.device())
    log_probs = torch.randn(5, 2, 3, device=et.device())
    targets = torch.randint(1, 3, (2, 3), dtype=torch.int32, device=et.device())
    input_lengths = torch.tensor([5, 5], dtype=torch.int32, device=et.device())
    target_lengths = torch.tensor(
        [3, 3, 3], dtype=torch.int32, device=et.device()
    )
    neg_log_likelihood = torch.randn(2, device=et.device())
    log_alpha = torch.randn(2, 5, 7, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""ctc_loss_backward(): expected target_lengths to have batch_size (2) elements, got 3""",
    ):
      torch.ops.aten._ctc_loss_backward.Tensor(
          grad_out,
          log_probs,
          targets,
          input_lengths,
          target_lengths,
          neg_log_likelihood,
          log_alpha,
          0,
          False,
      )

  @et.why_tpu_only("TODO: investigate why this is TPU-only.")
  def test_rng_validate_device_index_error(self):
    self.assertEqual(torch.accelerator.current_device_index(), 0)

    with et.assert_raises_message(
        ValueError,
        tpu="""expected local device index 0, got 1: accessing RNG state of a non-current TPU device is not supported""",
    ):
      torch.tpu.set_rng_state(torch.zeros(16, dtype=torch.uint8), 1)

  @et.why_tpu_only("TODO: make the behavior consistent with CPU.")
  def test_pdist_backward_negative_p(self):
    grad = torch.randn(1, device=et.device())
    self_tensor = torch.randn(2, 2, device=et.device())
    pdist = torch.randn(1, device=et.device())

    # CPU does not perform a negative p check (relies on forward validation)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""pdist_backward(): expected the p value to be >= 0, got -1""",
    ):
      torch.ops.aten._pdist_backward(grad, self_tensor, -1.0, pdist)

  @et.why_tpu_only("Testing TPU device generator initialization failure.")
  def test_default_generator_init_failure(self):
    tt_testing.reset_default_device_generators()
    tt_testing.set_init_default_generator_failure("simulated init failure")
    try:
      # The first call to default_generators[] should fail.
      with et.assert_raises_message(
          RuntimeError,
          tpu="""get_default_generator(): simulated init failure""",
      ):
        _ = torch.tpu.default_generators[0]
      # Subsequent calls to default_generators[] should fail too.
      with et.assert_raises_message(
          RuntimeError,
          tpu="""get_default_generator(): simulated init failure""",
      ):
        _ = torch.tpu.default_generators[0]
    finally:
      tt_testing.set_init_default_generator_failure("")
      tt_testing.reset_default_device_generators()

  @et.why_tpu_only(
      "GPU missing check: undefined behavior (out-of-bounds read) does not"
      " consistently crash and leads to flakiness."
  )
  def test_fused_adamw_mismatched_grads_size(self):
    device = et.device()
    p1 = torch.tensor([1.0], dtype=torch.float32, device=device)
    p2 = torch.tensor([2.0], dtype=torch.float32, device=device)
    g1 = torch.tensor([0.1], dtype=torch.float32, device=device)
    ea1 = torch.tensor([0.0], dtype=torch.float32, device=device)
    eas1 = torch.tensor([0.0], dtype=torch.float32, device=device)
    step1 = torch.tensor(1.0, dtype=torch.float32, device=device)

    with et.assert_raises_message(
        RuntimeError,
        tpu="""fused_adamw_(): expected grads to have the same number of tensors as self, got 1""",
    ):
      torch.ops.aten._fused_adamw_.default(
          [p1, p2],
          [g1],
          [ea1, ea1],
          [eas1, eas1],
          [],
          [step1, step1],
          lr=0.001,
          beta1=0.9,
          beta2=0.999,
          weight_decay=0.01,
          eps=1e-8,
          amsgrad=False,
          maximize=False,
      )

  @et.why_tpu_only(
      "GPU missing check: undefined behavior (out-of-bounds read) does not"
      " consistently crash and leads to flakiness."
  )
  def test_fused_adamw_mismatched_exp_avgs_size(self):
    device = et.device()
    p1 = torch.tensor([1.0], dtype=torch.float32, device=device)
    p2 = torch.tensor([2.0], dtype=torch.float32, device=device)
    g1 = torch.tensor([0.1], dtype=torch.float32, device=device)
    ea1 = torch.tensor([0.0], dtype=torch.float32, device=device)
    eas1 = torch.tensor([0.0], dtype=torch.float32, device=device)
    step1 = torch.tensor(1.0, dtype=torch.float32, device=device)

    with et.assert_raises_message(
        RuntimeError,
        tpu="""fused_adamw_(): expected exp_avgs to have the same number of tensors as self, got 1""",
    ):
      torch.ops.aten._fused_adamw_.default(
          [p1, p2],
          [g1, g1],
          [ea1],
          [eas1, eas1],
          [],
          [step1, step1],
          lr=0.001,
          beta1=0.9,
          beta2=0.999,
          weight_decay=0.01,
          eps=1e-8,
          amsgrad=False,
          maximize=False,
      )

  @et.why_tpu_only(
      "GPU missing check: undefined behavior (out-of-bounds read) does not"
      " consistently crash and leads to flakiness."
  )
  def test_fused_adamw_mismatched_exp_avg_sqs_size(self):
    device = et.device()
    p1 = torch.tensor([1.0], dtype=torch.float32, device=device)
    p2 = torch.tensor([2.0], dtype=torch.float32, device=device)
    g1 = torch.tensor([0.1], dtype=torch.float32, device=device)
    ea1 = torch.tensor([0.0], dtype=torch.float32, device=device)
    eas1 = torch.tensor([0.0], dtype=torch.float32, device=device)
    step1 = torch.tensor(1.0, dtype=torch.float32, device=device)

    with et.assert_raises_message(
        RuntimeError,
        tpu="""fused_adamw_(): expected exp_avg_sqs to have the same number of tensors as self, got 1""",
    ):
      torch.ops.aten._fused_adamw_.default(
          [p1, p2],
          [g1, g1],
          [ea1, ea1],
          [eas1],
          [],
          [step1, step1],
          lr=0.001,
          beta1=0.9,
          beta2=0.999,
          weight_decay=0.01,
          eps=1e-8,
          amsgrad=False,
          maximize=False,
      )

  @et.why_tpu_only(
      "GPU missing check: undefined behavior (out-of-bounds read) does not"
      " consistently crash and leads to flakiness."
  )
  def test_fused_adamw_mismatched_max_exp_avg_sqs_size(self):
    device = et.device()
    p1 = torch.tensor([1.0], dtype=torch.float32, device=device)
    p2 = torch.tensor([2.0], dtype=torch.float32, device=device)
    g1 = torch.tensor([0.1], dtype=torch.float32, device=device)
    ea1 = torch.tensor([0.0], dtype=torch.float32, device=device)
    eas1 = torch.tensor([0.0], dtype=torch.float32, device=device)
    step1 = torch.tensor(1.0, dtype=torch.float32, device=device)

    with et.assert_raises_message(
        RuntimeError,
        tpu="""fused_adamw_(): expected max_exp_avg_sqs to have the same number of tensors as self, got 1""",
    ):
      torch.ops.aten._fused_adamw_.default(
          [p1, p2],
          [g1, g1],
          [ea1, ea1],
          [eas1, eas1],
          [eas1],
          [step1, step1],
          lr=0.001,
          beta1=0.9,
          beta2=0.999,
          weight_decay=0.01,
          eps=1e-8,
          amsgrad=True,
          maximize=False,
      )

  @et.why_tpu_only(
      "GPU missing check: undefined behavior (out-of-bounds read) does not"
      " consistently crash and leads to flakiness."
  )
  def test_fused_adam_mismatched_grads_size(self):
    device = et.device()
    p1 = torch.tensor([1.0], dtype=torch.float32, device=device)
    p2 = torch.tensor([2.0], dtype=torch.float32, device=device)
    g1 = torch.tensor([0.1], dtype=torch.float32, device=device)
    ea1 = torch.tensor([0.0], dtype=torch.float32, device=device)
    eas1 = torch.tensor([0.0], dtype=torch.float32, device=device)
    step1 = torch.tensor(1.0, dtype=torch.float32, device=device)

    with et.assert_raises_message(
        RuntimeError,
        tpu="""fused_adam_(): expected grads to have the same number of tensors as self, got 1""",
    ):
      torch.ops.aten._fused_adam_.default(
          [p1, p2],
          [g1],
          [ea1, ea1],
          [eas1, eas1],
          [],
          [step1, step1],
          lr=0.001,
          beta1=0.9,
          beta2=0.999,
          weight_decay=0.01,
          eps=1e-8,
          amsgrad=False,
          maximize=False,
      )

  @et.why_tpu_only(
      "GPU missing check: undefined behavior (out-of-bounds read) does not"
      " consistently crash and leads to flakiness."
  )
  def test_fused_adam_mismatched_exp_avgs_size(self):
    device = et.device()
    p1 = torch.tensor([1.0], dtype=torch.float32, device=device)
    p2 = torch.tensor([2.0], dtype=torch.float32, device=device)
    g1 = torch.tensor([0.1], dtype=torch.float32, device=device)
    ea1 = torch.tensor([0.0], dtype=torch.float32, device=device)
    eas1 = torch.tensor([0.0], dtype=torch.float32, device=device)
    step1 = torch.tensor(1.0, dtype=torch.float32, device=device)

    with et.assert_raises_message(
        RuntimeError,
        tpu="""fused_adam_(): expected exp_avgs to have the same number of tensors as self, got 1""",
    ):
      torch.ops.aten._fused_adam_.default(
          [p1, p2],
          [g1, g1],
          [ea1],
          [eas1, eas1],
          [],
          [step1, step1],
          lr=0.001,
          beta1=0.9,
          beta2=0.999,
          weight_decay=0.01,
          eps=1e-8,
          amsgrad=False,
          maximize=False,
      )

  @et.why_tpu_only(
      "GPU missing check: undefined behavior (out-of-bounds read) does not"
      " consistently crash and leads to flakiness."
  )
  def test_fused_adam_mismatched_exp_avg_sqs_size(self):
    device = et.device()
    p1 = torch.tensor([1.0], dtype=torch.float32, device=device)
    p2 = torch.tensor([2.0], dtype=torch.float32, device=device)
    g1 = torch.tensor([0.1], dtype=torch.float32, device=device)
    ea1 = torch.tensor([0.0], dtype=torch.float32, device=device)
    eas1 = torch.tensor([0.0], dtype=torch.float32, device=device)
    step1 = torch.tensor(1.0, dtype=torch.float32, device=device)

    with et.assert_raises_message(
        RuntimeError,
        tpu="""fused_adam_(): expected exp_avg_sqs to have the same number of tensors as self, got 1""",
    ):
      torch.ops.aten._fused_adam_.default(
          [p1, p2],
          [g1, g1],
          [ea1, ea1],
          [eas1],
          [],
          [step1, step1],
          lr=0.001,
          beta1=0.9,
          beta2=0.999,
          weight_decay=0.01,
          eps=1e-8,
          amsgrad=False,
          maximize=False,
      )

  @et.why_tpu_only(
      "GPU missing check: undefined behavior (out-of-bounds read) does not"
      " consistently crash and leads to flakiness."
  )
  def test_fused_adam_mismatched_max_exp_avg_sqs_size(self):
    device = et.device()
    p1 = torch.tensor([1.0], dtype=torch.float32, device=device)
    p2 = torch.tensor([2.0], dtype=torch.float32, device=device)
    g1 = torch.tensor([0.1], dtype=torch.float32, device=device)
    ea1 = torch.tensor([0.0], dtype=torch.float32, device=device)
    eas1 = torch.tensor([0.0], dtype=torch.float32, device=device)
    step1 = torch.tensor(1.0, dtype=torch.float32, device=device)

    with et.assert_raises_message(
        RuntimeError,
        tpu="""fused_adam_(): expected max_exp_avg_sqs to have the same number of tensors as self, got 1""",
    ):
      torch.ops.aten._fused_adam_.default(
          [p1, p2],
          [g1, g1],
          [ea1, ea1],
          [eas1, eas1],
          [eas1],
          [step1, step1],
          lr=0.001,
          beta1=0.9,
          beta2=0.999,
          weight_decay=0.01,
          eps=1e-8,
          amsgrad=True,
          maximize=False,
      )

  @et.why_tpu_only("GPU missing check: out-of-bounds read corrupts computation")
  def test_fused_adamw_mismatched_state_steps_size(self):
    device = et.device()
    p1 = torch.tensor([1.0], dtype=torch.float32, device=device)
    p2 = torch.tensor([2.0], dtype=torch.float32, device=device)
    g1 = torch.tensor([0.1], dtype=torch.float32, device=device)
    ea1 = torch.tensor([0.0], dtype=torch.float32, device=device)
    eas1 = torch.tensor([0.0], dtype=torch.float32, device=device)
    step1 = torch.tensor(1.0, dtype=torch.float32, device=device)

    with et.assert_raises_message(
        RuntimeError,
        tpu="""fused_adamw_(): expected state_steps to have the same number of tensors as self, got 1""",
    ):
      torch.ops.aten._fused_adamw_.default(
          [p1, p2],
          [g1, g1],
          [ea1, ea1],
          [eas1, eas1],
          [],
          [step1],
          lr=0.001,
          beta1=0.9,
          beta2=0.999,
          weight_decay=0.01,
          eps=1e-8,
          amsgrad=False,
          maximize=False,
      )

  @et.why_tpu_only("GPU missing check: out-of-bounds read corrupts computation")
  def test_fused_adam_mismatched_state_steps_size(self):
    device = et.device()
    p1 = torch.tensor([1.0], dtype=torch.float32, device=device)
    p2 = torch.tensor([2.0], dtype=torch.float32, device=device)
    g1 = torch.tensor([0.1], dtype=torch.float32, device=device)
    ea1 = torch.tensor([0.0], dtype=torch.float32, device=device)
    eas1 = torch.tensor([0.0], dtype=torch.float32, device=device)
    step1 = torch.tensor(1.0, dtype=torch.float32, device=device)

    with et.assert_raises_message(
        RuntimeError,
        tpu="""fused_adam_(): expected state_steps to have the same number of tensors as self, got 1""",
    ):
      torch.ops.aten._fused_adam_.default(
          [p1, p2],
          [g1, g1],
          [ea1, ea1],
          [eas1, eas1],
          [],
          [step1],
          lr=0.001,
          beta1=0.9,
          beta2=0.999,
          weight_decay=0.01,
          eps=1e-8,
          amsgrad=False,
          maximize=False,
      )

  @et.why_tpu_only("GPU missing check: out-of-bounds read corrupts computation")
  def test_fused_adagrad_mismatched_state_steps_size(self):
    device = et.device()
    p = [
        torch.tensor([1.0], dtype=torch.float32, device=device),
        torch.tensor([2.0], dtype=torch.float32, device=device),
    ]
    g = [
        torch.tensor([0.1], dtype=torch.float32, device=device),
        torch.tensor([0.2], dtype=torch.float32, device=device),
    ]
    v = [
        torch.tensor([0.0], dtype=torch.float32, device=device),
        torch.tensor([0.0], dtype=torch.float32, device=device),
    ]
    s = [torch.tensor([1.0], dtype=torch.float32, device=device)]

    with et.assert_raises_message(
        RuntimeError,
        tpu="""fused_adagrad_(): expected state_steps to have size 2, got 1""",
    ):
      torch.ops.aten._fused_adagrad_.default(
          p,
          g,
          v,
          s,
          lr=0.1,
          lr_decay=0.0,
          weight_decay=0.01,
          eps=1e-10,
          maximize=False,
      )

  @et.why_tpu_only("GPU missing check: out-of-bounds read corrupts computation")
  def test_fused_adagrad_tensor_lr_mismatched_state_steps_size(self):
    device = et.device()
    p = [
        torch.tensor([1.0], dtype=torch.float32, device=device),
        torch.tensor([2.0], dtype=torch.float32, device=device),
    ]
    g = [
        torch.tensor([0.1], dtype=torch.float32, device=device),
        torch.tensor([0.2], dtype=torch.float32, device=device),
    ]
    v = [
        torch.tensor([0.0], dtype=torch.float32, device=device),
        torch.tensor([0.0], dtype=torch.float32, device=device),
    ]
    s = [torch.tensor([1.0], dtype=torch.float32, device=device)]
    lr = torch.tensor(0.1, dtype=torch.float32, device=device)

    with et.assert_raises_message(
        RuntimeError,
        tpu="""fused_adagrad_(): expected state_steps to have size 2, got 1""",
    ):
      torch.ops.aten._fused_adagrad_.tensor_lr(
          p,
          g,
          v,
          s,
          lr=lr,
          lr_decay=0.0,
          weight_decay=0.01,
          eps=1e-10,
          maximize=False,
      )

  @parameterized.named_parameters(
      dict(
          testcase_name="default_grads",
          num_params=4,
          num_grads=1,
          num_state_sums=4,
          use_tensor_lr=False,
          expected_msg="""fused_adagrad_(): expected grads to have size 4, got 1""",
      ),
      dict(
          testcase_name="tensor_lr_grads",
          num_params=2,
          num_grads=1,
          num_state_sums=2,
          use_tensor_lr=True,
          expected_msg="""fused_adagrad_(): expected grads to have size 2, got 1""",
      ),
      dict(
          testcase_name="default_state_sums",
          num_params=2,
          num_grads=2,
          num_state_sums=1,
          use_tensor_lr=False,
          expected_msg="""fused_adagrad_(): expected state_sums to have size 2, got 1""",
      ),
      dict(
          testcase_name="tensor_lr_state_sums",
          num_params=2,
          num_grads=2,
          num_state_sums=1,
          use_tensor_lr=True,
          expected_msg="""fused_adagrad_(): expected state_sums to have size 2, got 1""",
      ),
  )
  @et.why_tpu_only(
      "GPU missing check: undefined behavior (out-of-bounds read) does not"
      " consistently crash and leads to flakiness."
  )
  def test_fused_adagrad_mismatched_list_size(
      self, num_params, num_grads, num_state_sums, use_tensor_lr, expected_msg
  ):
    device = et.device()
    params = [
        torch.tensor([val], dtype=torch.float32, device=device)
        for val in (1.0, 2.0, 2.0, 2.0)[:num_params]
    ]
    grads = [
        torch.tensor([val], dtype=torch.float32, device=device)
        for val in (0.1, 0.2)[:num_grads]
    ]
    state_sums = [
        torch.tensor([0.0], dtype=torch.float32, device=device)
        for _ in range(num_state_sums)
    ]
    state_steps = [
        torch.tensor([val], dtype=torch.float32, device=device)
        for val in (1.0, 2.0, 2.0, 2.0)[:num_params]
    ]
    if use_tensor_lr:
      op = torch.ops.aten._fused_adagrad_.tensor_lr
      lr = torch.tensor(0.1, dtype=torch.float32, device=device)
    else:
      op = torch.ops.aten._fused_adagrad_.default
      lr = 0.1

    with et.assert_raises_message(RuntimeError, tpu=expected_msg):
      op(
          params,
          grads,
          state_sums,
          state_steps,
          lr=lr,
          lr_decay=0.0,
          weight_decay=0.01,
          eps=1e-10,
          maximize=False,
      )

  @parameterized.named_parameters(
      dict(
          testcase_name="grads",
          num_grads=1,
          num_momentum_buffers=2,
          expected_msg="""fused_sgd_(): expected grads to have the same number of tensors as self, got 1""",
      ),
      dict(
          testcase_name="momentum_buffer_list",
          num_grads=2,
          num_momentum_buffers=1,
          expected_msg="""fused_sgd_(): expected momentum_buffer_list to have the same number of tensors as self, got 1""",
      ),
  )
  @et.why_tpu_only(
      "GPU missing check: undefined behavior (out-of-bounds read) does not"
      " consistently crash and leads to flakiness."
  )
  def test_fused_sgd_mismatched_list_size(
      self, num_grads, num_momentum_buffers, expected_msg
  ):
    device = et.device()
    params = [
        torch.tensor([val], dtype=torch.float32, device=device)
        for val in (1.0, 2.0)
    ]
    grads = [
        torch.tensor([val], dtype=torch.float32, device=device)
        for val in (0.1, 0.2)[:num_grads]
    ]
    momentum_buffers = [
        torch.tensor([0.0], dtype=torch.float32, device=device)
        for _ in range(num_momentum_buffers)
    ]

    with et.assert_raises_message(RuntimeError, tpu=expected_msg):
      torch.ops.aten._fused_sgd_.default(
          params,
          grads,
          momentum_buffers,
          weight_decay=0.01,
          momentum=0.9,
          lr=0.1,
          dampening=0.0,
          nesterov=False,
          maximize=False,
          is_first_step=False,
      )

  @parameterized.named_parameters(
      dict(
          testcase_name="adam_state_steps",
          op_kind="adam",
          arg_name="state_steps",
      ),
      dict(testcase_name="adam_lr", op_kind="adam", arg_name="lr"),
      dict(
          testcase_name="adam_grad_scale", op_kind="adam", arg_name="grad_scale"
      ),
      dict(
          testcase_name="adam_found_inf", op_kind="adam", arg_name="found_inf"
      ),
      dict(
          testcase_name="adamw_state_steps",
          op_kind="adamw",
          arg_name="state_steps",
      ),
      dict(testcase_name="adamw_lr", op_kind="adamw", arg_name="lr"),
      dict(
          testcase_name="adamw_grad_scale",
          op_kind="adamw",
          arg_name="grad_scale",
      ),
      dict(
          testcase_name="adamw_found_inf", op_kind="adamw", arg_name="found_inf"
      ),
      dict(
          testcase_name="adagrad_state_steps",
          op_kind="adagrad",
          arg_name="state_steps",
      ),
      dict(testcase_name="adagrad_lr", op_kind="adagrad", arg_name="lr"),
      dict(
          testcase_name="adagrad_grad_scale",
          op_kind="adagrad",
          arg_name="grad_scale",
      ),
      dict(
          testcase_name="adagrad_found_inf",
          op_kind="adagrad",
          arg_name="found_inf",
      ),
      dict(testcase_name="sgd_lr", op_kind="sgd", arg_name="lr"),
      dict(
          testcase_name="sgd_grad_scale", op_kind="sgd", arg_name="grad_scale"
      ),
      dict(testcase_name="sgd_found_inf", op_kind="sgd", arg_name="found_inf"),
  )
  @et.why_tpu_only(
      "GPU does not validate that state_steps, lr, grad_scale, or found_inf "
      "have numel == 1 and silently reads element 0."
  )
  def test_fused_optimizer_non_scalar_step_or_scale(self, op_kind, arg_name):
    device = et.device()
    params = [torch.ones(4, dtype=torch.float32, device=device)]
    grads = [torch.ones(4, dtype=torch.float32, device=device)]
    state1 = [torch.zeros(4, dtype=torch.float32, device=device)]
    state2 = [torch.zeros(4, dtype=torch.float32, device=device)]
    bad_scalar = torch.ones(2, dtype=torch.float32, device=device)
    steps = [
        bad_scalar
        if arg_name == "state_steps"
        else torch.tensor(1.0, dtype=torch.float32, device=device)
    ]
    grad_scale = bad_scalar if arg_name == "grad_scale" else None
    found_inf = bad_scalar if arg_name == "found_inf" else None
    target_name = "state_steps[0]" if arg_name == "state_steps" else arg_name

    with et.assert_raises_message(
        RuntimeError,
        tpu=f"""fused_{op_kind}_(): expected {target_name} to be a 1-element tensor, got shape [2]""",
    ):
      _call_fused_optimizer(
          op_kind,
          params,
          grads,
          state1,
          state2,
          steps,
          lr=bad_scalar if arg_name == "lr" else None,
          grad_scale=grad_scale,
          found_inf=found_inf,
      )

  @parameterized.named_parameters(
      dict(testcase_name="adam", op_kind="adam"),
      dict(testcase_name="adamw", op_kind="adamw"),
      dict(testcase_name="adagrad", op_kind="adagrad"),
  )
  @et.why_tpu_only(
      "GPU reinterprets state_steps bytes as float* without validating dtype."
  )
  def test_fused_optimizer_complex_state_steps(self, op_kind):
    device = et.device()
    params = [torch.ones(4, dtype=torch.float32, device=device)]
    grads = [torch.ones(4, dtype=torch.float32, device=device)]
    state1 = [torch.zeros(4, dtype=torch.float32, device=device)]
    state2 = [torch.zeros(4, dtype=torch.float32, device=device)]
    steps = [torch.tensor(1.0 + 0.0j, dtype=torch.complex64, device=device)]

    with et.assert_raises_message(
        RuntimeError,
        tpu=f"""fused_{op_kind}_(): expected state_steps[0] to have a real numeric dtype, got complex64""",
    ):
      _call_fused_optimizer(op_kind, params, grads, state1, state2, steps)

  @et.why_tpu_only(
      "Custom op sparse_dense_matmul_grad_with_adagrad is TPU only."
  )
  def test_sparse_dense_matmul_grad_with_adagrad_invalid_accumulator_dim(self):
    device = et.device()
    row_pointers = torch.tensor([0, 1], dtype=torch.int32, device=device)
    embedding_ids = torch.tensor([0], dtype=torch.int32, device=device)
    sample_ids = torch.tensor([0], dtype=torch.int32, device=device)
    gains = torch.tensor([1.0], dtype=torch.float32, device=device)
    embedding_table = torch.ones(10, 8, dtype=torch.float32, device=device)
    accumulator_3d = torch.ones(10, 8, 1, dtype=torch.float32, device=device)
    activations_grad = torch.ones(1, 8, dtype=torch.float32, device=device)
    learning_rate = torch.tensor(0.01, dtype=torch.float32, device=device)
    epsilon = torch.tensor(1e-10, dtype=torch.float32, device=device)

    with et.assert_raises_message(
        RuntimeError,
        tpu="""sparse_dense_matmul_grad_with_adagrad(): expected accumulator to be 1D (row-wise) or 2D (standard), got 3D""",
    ):
      with execution_mode.set_eager_mode(
          EagerMode.DEFER_NEVER_AND_LAUNCH_BLOCKING
      ):
        torch.tpu.ops.sparse_dense_matmul_grad_with_adagrad(
            row_pointers,
            embedding_ids,
            sample_ids,
            gains,
            embedding_table,
            accumulator_3d,
            activations_grad,
            learning_rate,
            epsilon,
            device_batch_size=1,
            max_ids_per_partition=1,
            max_unique_ids_per_partition=1,
            computation_name="test_acc_3d",
        )

    accumulator_wrong_dim = torch.ones(
        10, 4, dtype=torch.float32, device=device
    )
    with et.assert_raises_message(
        RuntimeError,
        tpu="""sparse_dense_matmul_grad_with_adagrad(): expected accumulator dimension 1 to match embedding dimension (8), got 4""",
    ):
      with execution_mode.set_eager_mode(
          EagerMode.DEFER_NEVER_AND_LAUNCH_BLOCKING
      ):
        torch.tpu.ops.sparse_dense_matmul_grad_with_adagrad(
            row_pointers,
            embedding_ids,
            sample_ids,
            gains,
            embedding_table,
            accumulator_wrong_dim,
            activations_grad,
            learning_rate,
            epsilon,
            device_batch_size=1,
            max_ids_per_partition=1,
            max_unique_ids_per_partition=1,
            computation_name="test_acc_dim",
        )

  @et.why_tpu_only(
      "sparse_dense_matmul_grad_with_adam is a TPU specific Custom Op"
  )
  def test_sparse_dense_matmul_grad_with_adam_velocity_shape(self):
    device = "tpu"
    vocab_size = 10
    embedding_dim = 8

    row_pointers = torch.zeros(vocab_size + 1, dtype=torch.int32, device=device)
    col_indices = torch.zeros(10, dtype=torch.int32, device=device)
    values = torch.ones(10, dtype=torch.float32, device=device)
    gains = torch.ones(10, dtype=torch.float32, device=device)

    embedding_table = torch.ones(
        vocab_size, embedding_dim, dtype=torch.float32, device=device
    )
    momentum = torch.ones(
        vocab_size, embedding_dim, dtype=torch.float32, device=device
    )

    activations_grad = torch.zeros(
        vocab_size, dtype=torch.float32, device=device
    )
    alpha_t = torch.tensor(0.1, dtype=torch.float32, device=device)
    beta_1 = 0.9
    beta_2 = 0.999
    epsilon = 1e-8

    device_batch_size = 1
    max_ids_per_partition = 1
    max_unique_ids_per_partition = 1
    computation_name = "test"

    # 3D velocity - should trigger Line 91
    velocity_3d = torch.ones(
        vocab_size, embedding_dim, 2, dtype=torch.float32, device=device
    )

    with et.assert_raises_message(
        RuntimeError,
        tpu="""sparse_dense_matmul_grad_with_adam(): expected velocity tensor to be 1D or 2D, got rank 3""",
    ):
      with execution_mode.set_eager_mode(
          EagerMode.DEFER_NEVER_AND_LAUNCH_BLOCKING
      ):
        torch.tpu.ops.sparse_dense_matmul_grad_with_adam(
            row_pointers,
            col_indices,
            values,
            gains,
            embedding_table,
            momentum,
            velocity_3d,
            activations_grad,
            alpha_t,
            beta_1,
            beta_2,
            epsilon,
            device_batch_size,
            max_ids_per_partition,
            max_unique_ids_per_partition,
            computation_name,
        )

    # 2D velocity with wrong embedding dim - should trigger Line 94
    velocity_wrong_dim = torch.ones(
        vocab_size, embedding_dim + 1, dtype=torch.float32, device=device
    )

    with et.assert_raises_message(
        RuntimeError,
        tpu="""sparse_dense_matmul_grad_with_adam(): expected velocity tensor dimension 1 to be 8, got 9""",
    ):
      with execution_mode.set_eager_mode(
          EagerMode.DEFER_NEVER_AND_LAUNCH_BLOCKING
      ):
        torch.tpu.ops.sparse_dense_matmul_grad_with_adam(
            row_pointers,
            col_indices,
            values,
            gains,
            embedding_table,
            momentum,
            velocity_wrong_dim,
            activations_grad,
            alpha_t,
            beta_1,
            beta_2,
            epsilon,
            device_batch_size,
            max_ids_per_partition,
            max_unique_ids_per_partition,
            computation_name,
        )

  @et.why_tpu_only("Custom op sparse_gather is TPU only.")
  def test_sparse_gather_invalid_row_pointers_dim(self):
    device = et.device()
    row_pointers_2d = torch.tensor([[0, 8]], dtype=torch.int32, device=device)
    indices = torch.tensor([0] * 8, dtype=torch.int32, device=device)
    operand = torch.ones(10, 8, dtype=torch.float32, device=device)

    with et.assert_raises_message(
        RuntimeError,
        tpu="""sparse_gather(): expected row_pointers to be a 1D tensor, got a 2D tensor of shape [1, 2]""",
    ):
      torch.tpu.ops.sparse_gather(row_pointers_2d, indices, operand, 8)

  @et.why_tpu_only("Custom op sparse_gather is TPU only.")
  def test_sparse_gather_invalid_indices_dim(self):
    device = et.device()
    row_pointers = torch.tensor([0, 8], dtype=torch.int32, device=device)
    indices_2d = torch.tensor([[0] * 8], dtype=torch.int32, device=device)
    operand = torch.ones(10, 8, dtype=torch.float32, device=device)

    with et.assert_raises_message(
        RuntimeError,
        tpu="""sparse_gather(): expected indices to be a 1D tensor, got a 2D tensor of shape [1, 8]""",
    ):
      torch.tpu.ops.sparse_gather(row_pointers, indices_2d, operand, 8)

  @et.why_tpu_only("Custom op sparse_gather is TPU only.")
  def test_sparse_gather_invalid_operand_dim(self):
    device = et.device()
    row_pointers = torch.tensor([0, 8], dtype=torch.int32, device=device)
    indices = torch.tensor([0] * 8, dtype=torch.int32, device=device)
    operand_1d = torch.ones(10, dtype=torch.float32, device=device)

    with et.assert_raises_message(
        RuntimeError,
        tpu="""sparse_gather(): expected operand to be a 2D tensor, got a 1D tensor of shape [10]""",
    ):
      torch.tpu.ops.sparse_gather(row_pointers, indices, operand_1d, 8)

  @et.why_tpu_only("Custom op sparse_gather is TPU only.")
  def test_sparse_gather_invalid_indices_length(self):
    device = et.device()
    row_pointers = torch.tensor([0, 8], dtype=torch.int32, device=device)
    indices_wrong_len = torch.tensor([0] * 7, dtype=torch.int32, device=device)
    operand = torch.ones(10, 8, dtype=torch.float32, device=device)

    with et.assert_raises_message(
        RuntimeError,
        tpu="""sparse_gather(): expected indices length to match the maximum number of non-zeroes, i.e. row_pointers length * maximum number of non-zeroes per row (2 * 8 = 16), got 7""",
    ):
      torch.tpu.ops.sparse_gather(row_pointers, indices_wrong_len, operand, 8)

  def _skip_unless_tpu_without_sparse_cores(self) -> None:
    # `torch.tpu.get_device_properties()` raises without TPU devices. Checking
    # the accelerator type first keeps e.g. the GPUs of a GPU run from counting
    # as TPU devices.
    accelerator = torch.accelerator.current_accelerator()
    if (
        accelerator is None
        or accelerator.type != "tpu"
        or not torch.accelerator.is_available()
        or torch.tpu.get_device_properties().sparse_cores_per_device > 0
    ):
      self.skipTest("Requires a supported TPU generation without SparseCores.")

  @et.why_tpu_only("Custom op sparse_gather is TPU only.")
  def test_sparse_gather_unsupported_device_without_sparse_core(self):
    # TODO(b/563396617): Pin tpu_errors_test to TPU v5 in OSS CI or isolate
    # SparseCore-unsupported error tests to prevent test coverage loss.
    self._skip_unless_tpu_without_sparse_cores()
    device = et.device()
    row_pointers = torch.tensor([0, 8], dtype=torch.int32, device=device)
    indices = torch.tensor([0] * 16, dtype=torch.int32, device=device)
    operand = torch.ones(10, 8, dtype=torch.float32, device=device)

    # Valid inputs executed on a TPU device without SparseCore support
    # (e.g., TPU v5 lite) should raise an error.
    with et.assert_raises_message(
        RuntimeError,
        tpu="""sparse_gather(): sparse_gather requires a TPU device with SparseCore support""",
    ):
      torch.tpu.ops.sparse_gather(row_pointers, indices, operand, 8)

  @et.why_tpu_only("Custom op sparse_gather_backward is TPU only.")
  def test_sparse_gather_backward_invalid_grad_output_dim(self):
    device = et.device()
    grad_output_1d = torch.ones(8, dtype=torch.float32, device=device)
    indices = torch.tensor([0] * 8, dtype=torch.int32, device=device)
    grad_operand = torch.zeros(10, 8, dtype=torch.float32, device=device)

    with et.assert_raises_message(
        RuntimeError,
        tpu="""sparse_gather_backward(): expected grad_output to be a 2D tensor, got a 1D tensor of shape [8]""",
    ):
      torch.tpu.ops.sparse_gather_backward(
          grad_output_1d, indices, grad_operand
      )

  @et.why_tpu_only("Custom op sparse_gather_backward is TPU only.")
  def test_sparse_gather_backward_invalid_indices_dim(self):
    device = et.device()
    grad_output = torch.ones(8, 8, dtype=torch.float32, device=device)
    indices_2d = torch.tensor([[0] * 8], dtype=torch.int32, device=device)
    grad_operand = torch.zeros(10, 8, dtype=torch.float32, device=device)

    with et.assert_raises_message(
        RuntimeError,
        tpu="""sparse_gather_backward(): expected indices to be a 1D tensor, got a 2D tensor of shape [1, 8]""",
    ):
      torch.tpu.ops.sparse_gather_backward(
          grad_output, indices_2d, grad_operand
      )

  @et.why_tpu_only("Custom op sparse_gather_backward is TPU only.")
  def test_sparse_gather_backward_invalid_grad_operand_dim(self):
    device = et.device()
    grad_output = torch.ones(8, 8, dtype=torch.float32, device=device)
    indices = torch.tensor([0] * 8, dtype=torch.int32, device=device)
    grad_operand_1d = torch.zeros(10, dtype=torch.float32, device=device)

    with et.assert_raises_message(
        RuntimeError,
        tpu="""sparse_gather_backward(): expected grad_operand to be a 2D tensor, got a 1D tensor of shape [10]""",
    ):
      torch.tpu.ops.sparse_gather_backward(
          grad_output, indices, grad_operand_1d
      )

  @et.why_tpu_only("Custom op sparse_gather_backward is TPU only.")
  def test_sparse_gather_backward_invalid_batch_size(self):
    device = et.device()
    grad_output = torch.ones(7, 8, dtype=torch.float32, device=device)
    indices = torch.tensor([0] * 8, dtype=torch.int32, device=device)
    grad_operand = torch.zeros(10, 8, dtype=torch.float32, device=device)

    with et.assert_raises_message(
        RuntimeError,
        tpu="""sparse_gather_backward(): expected indices length (8) to match grad_output batch size, got 7""",
    ):
      torch.tpu.ops.sparse_gather_backward(grad_output, indices, grad_operand)

  @et.why_tpu_only("Custom op sparse_gather_backward is TPU only.")
  def test_sparse_gather_backward_invalid_embedding_dim(self):
    device = et.device()
    grad_output = torch.ones(8, 4, dtype=torch.float32, device=device)
    indices = torch.tensor([0] * 8, dtype=torch.int32, device=device)
    grad_operand = torch.zeros(10, 8, dtype=torch.float32, device=device)

    with et.assert_raises_message(
        RuntimeError,
        tpu="""sparse_gather_backward(): expected embedding dimension to match (8), got 4""",
    ):
      torch.tpu.ops.sparse_gather_backward(grad_output, indices, grad_operand)

  @et.why_tpu_only("Custom op sparse_iota is TPU only.")
  def test_sparse_iota_invalid_row_pointers_dim(self):
    device = et.device()
    row_pointers_2d = torch.tensor([[0, 8]], dtype=torch.int32, device=device)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""sparse_iota(): expected row_pointers to be a 1D tensor, got a 2D tensor of shape [1, 2]""",
    ):
      torch.tpu.ops.sparse_iota(row_pointers_2d, 2048, 256)

  @et.why_tpu_only("Custom op sparse_iota is TPU only.")
  def test_sparse_iota_invalid_row_pointers_dtype(self):
    device = et.device()
    row_pointers_float = torch.tensor(
        [0, 8], dtype=torch.float32, device=device
    )
    with et.assert_raises_message(
        RuntimeError,
        tpu="""sparse_iota(): expected row_pointers dtype to be int32, got float32""",
    ):
      torch.tpu.ops.sparse_iota(row_pointers_float, 2048, 256)

  @et.why_tpu_only("Custom op sparse_iota is TPU only.")
  def test_sparse_iota_invalid_max_non_zeroes(self):
    device = et.device()
    row_pointers = torch.tensor([0, 8], dtype=torch.int32, device=device)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""sparse_iota(): expected max_non_zeroes to be positive, got 0""",
    ):
      torch.tpu.ops.sparse_iota(row_pointers, 0, 256)

  @et.why_tpu_only("Custom op sparse_iota is TPU only.")
  def test_sparse_iota_invalid_max_non_zeroes_per_row(self):
    device = et.device()
    row_pointers = torch.tensor([0, 8], dtype=torch.int32, device=device)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""sparse_iota(): expected max_non_zeroes_per_row to be positive, got 0""",
    ):
      torch.tpu.ops.sparse_iota(row_pointers, 2048, 0)

  @et.why_tpu_only("Custom op sparse_gather is TPU only.")
  def test_sparse_gather_meta_invalid_row_pointers_dim(self):
    row_pointers_2d = torch.tensor([[0, 8]], dtype=torch.int32, device="meta")
    indices = torch.tensor([0] * 8, dtype=torch.int32, device="meta")
    operand = torch.ones(10, 8, dtype=torch.float32, device="meta")

    with et.assert_raises_message(
        RuntimeError,
        # No "sparse_gather(): " prefix because the device is "meta".
        tpu="""expected row_pointers to be a 1D tensor, got a 2D tensor of shape [1, 2]""",
    ):
      torch.tpu.ops.sparse_gather(row_pointers_2d, indices, operand, 8)

  @et.why_tpu_only("Custom op sparse_gather is TPU only.")
  def test_sparse_gather_meta_invalid_indices_dim(self):
    row_pointers = torch.tensor([0, 8], dtype=torch.int32, device="meta")
    indices_2d = torch.tensor([[0] * 8], dtype=torch.int32, device="meta")
    operand = torch.ones(10, 8, dtype=torch.float32, device="meta")

    with et.assert_raises_message(
        RuntimeError,
        # No "sparse_gather(): " prefix because the device is "meta".
        tpu="""expected indices to be a 1D tensor, got a 2D tensor of shape [1, 8]""",
    ):
      torch.tpu.ops.sparse_gather(row_pointers, indices_2d, operand, 8)

  @et.why_tpu_only("Custom op sparse_gather is TPU only.")
  def test_sparse_gather_meta_invalid_operand_dim(self):
    row_pointers = torch.tensor([0, 8], dtype=torch.int32, device="meta")
    indices = torch.tensor([0] * 8, dtype=torch.int32, device="meta")
    operand_1d = torch.ones(10, dtype=torch.float32, device="meta")

    with et.assert_raises_message(
        RuntimeError,
        # No "sparse_gather(): " prefix because the device is "meta".
        tpu="""expected operand to be a 2D tensor, got a 1D tensor of shape [10]""",
    ):
      torch.tpu.ops.sparse_gather(row_pointers, indices, operand_1d, 8)

  @et.why_tpu_only("Custom op sparse_gather is TPU only.")
  def test_sparse_gather_meta_invalid_indices_length(self):
    row_pointers = torch.tensor([0, 8], dtype=torch.int32, device="meta")
    indices_wrong_len = torch.tensor([0] * 7, dtype=torch.int32, device="meta")
    operand = torch.ones(10, 8, dtype=torch.float32, device="meta")

    with et.assert_raises_message(
        RuntimeError,
        # No "sparse_gather(): " prefix because the device is "meta".
        tpu="""expected indices length to match the maximum number of non-zeroes, i.e. row_pointers length * maximum number of non-zeroes per row (2 * 8 = 16), got 7""",
    ):
      torch.tpu.ops.sparse_gather(row_pointers, indices_wrong_len, operand, 8)

  @et.why_tpu_only("Custom op sparse_iota is TPU only.")
  def test_sparse_iota_meta_invalid_row_pointers_dim(self):
    row_pointers_2d = torch.tensor([[0, 8]], dtype=torch.int32, device="meta")
    with et.assert_raises_message(
        RuntimeError,
        # No "sparse_iota(): " prefix because the device is "meta".
        tpu="""expected row_pointers to be a 1D tensor, got a 2D tensor of shape [1, 2]""",
    ):
      torch.tpu.ops.sparse_iota(row_pointers_2d, 2048, 256)

  @et.why_tpu_only("Custom op sparse_iota is TPU only.")
  def test_sparse_iota_meta_invalid_row_pointers_dtype(self):
    row_pointers_float = torch.tensor(
        [0, 8], dtype=torch.float32, device="meta"
    )
    with et.assert_raises_message(
        RuntimeError,
        # No "sparse_iota(): " prefix because the device is "meta".
        tpu="""expected row_pointers dtype to be int32, got float32""",
    ):
      torch.tpu.ops.sparse_iota(row_pointers_float, 2048, 256)

  @et.why_tpu_only("Custom op sparse_iota is TPU only.")
  def test_sparse_iota_meta_invalid_max_non_zeroes(self):
    row_pointers = torch.tensor([0, 8], dtype=torch.int32, device="meta")
    with et.assert_raises_message(
        RuntimeError,
        # No "sparse_iota(): " prefix because the device is "meta".
        tpu="""expected max_non_zeroes to be positive, got 0""",
    ):
      torch.tpu.ops.sparse_iota(row_pointers, 0, 256)

  @et.why_tpu_only("Custom op sparse_iota is TPU only.")
  def test_sparse_iota_meta_invalid_max_non_zeroes_per_row(self):
    row_pointers = torch.tensor([0, 8], dtype=torch.int32, device="meta")
    with et.assert_raises_message(
        RuntimeError,
        # No "sparse_iota(): " prefix because the device is "meta".
        tpu="""expected max_non_zeroes_per_row to be positive, got 0""",
    ):
      torch.tpu.ops.sparse_iota(row_pointers, 2048, 0)

  @et.why_tpu_only(
      "Custom op sparse_dense_matmul_activation_unstack is TPU only."
  )
  def test_sparse_dense_matmul_activation_unstack_meta_invalid_dim(self):
    stacked_1d = torch.empty(64, device="meta", dtype=torch.float32)
    with et.assert_raises_message(
        RuntimeError,
        # No "sparse_dense_matmul_activation_unstack(): " prefix because the device is "meta".
        tpu="""expected stacked_activations to be a 2D tensor, got a 1D tensor of shape [64]""",
    ):
      torch.tpu.ops.sparse_dense_matmul_activation_unstack(
          stacked_1d, [32, 32], [16, 32]
      )

  @et.why_tpu_only(
      "Custom op sparse_dense_matmul_activation_unstack is TPU only."
  )
  def test_sparse_dense_matmul_activation_unstack_meta_invalid_dtype(self):
    stacked_int = torch.empty(64, 32, device="meta", dtype=torch.int32)
    with et.assert_raises_message(
        RuntimeError,
        # No "sparse_dense_matmul_activation_unstack(): " prefix because the device is "meta".
        tpu="""expected stacked_activations to have float32 dtype, got int32""",
    ):
      torch.tpu.ops.sparse_dense_matmul_activation_unstack(
          stacked_int, [32, 32], [16, 32]
      )

  @et.why_tpu_only(
      "Custom op sparse_dense_matmul_activation_unstack is TPU only."
  )
  def test_sparse_dense_matmul_activation_unstack_meta_empty_features(self):
    stacked_2d = torch.empty(64, 32, device="meta", dtype=torch.float32)
    with et.assert_raises_message(
        RuntimeError,
        # No "sparse_dense_matmul_activation_unstack(): " prefix because the device is "meta".
        tpu="""expected at least one feature in per_feature_batch_sizes, got 0""",
    ):
      torch.tpu.ops.sparse_dense_matmul_activation_unstack(stacked_2d, [], [])

  @et.why_tpu_only(
      "Custom op sparse_dense_matmul_activation_unstack is TPU only."
  )
  def test_sparse_dense_matmul_activation_unstack_meta_mismatched_feature_dims_size(
      self,
  ):
    stacked_2d = torch.empty(64, 32, device="meta", dtype=torch.float32)
    with et.assert_raises_message(
        RuntimeError,
        # No "sparse_dense_matmul_activation_unstack(): " prefix because the device is "meta".
        tpu="""expected per_feature_batch_sizes and per_feature_dims to have the same size, got 1 and 2""",
    ):
      torch.tpu.ops.sparse_dense_matmul_activation_unstack(
          stacked_2d, [32], [16, 32]
      )

  @et.why_tpu_only(
      "Custom op sparse_dense_matmul_activation_unstack is TPU only."
  )
  def test_sparse_dense_matmul_activation_unstack_meta_nonpositive_batch_size(
      self,
  ):
    stacked_2d = torch.empty(64, 32, device="meta", dtype=torch.float32)
    with et.assert_raises_message(
        RuntimeError,
        # No "sparse_dense_matmul_activation_unstack(): " prefix because the device is "meta".
        tpu="""expected per_feature_batch_sizes[1] to be positive, got 0""",
    ):
      torch.tpu.ops.sparse_dense_matmul_activation_unstack(
          stacked_2d, [64, 0], [16, 32]
      )

  @et.why_tpu_only(
      "Custom op sparse_dense_matmul_activation_unstack is TPU only."
  )
  def test_sparse_dense_matmul_activation_unstack_meta_nonpositive_dim(self):
    stacked_2d = torch.empty(64, 32, device="meta", dtype=torch.float32)
    with et.assert_raises_message(
        RuntimeError,
        # No "sparse_dense_matmul_activation_unstack(): " prefix because the device is "meta".
        tpu="""expected per_feature_dims[0] to be positive, got 0""",
    ):
      torch.tpu.ops.sparse_dense_matmul_activation_unstack(
          stacked_2d, [32, 32], [0, 32]
      )

  @et.why_tpu_only(
      "Custom op sparse_dense_matmul_activation_unstack is TPU only."
  )
  def test_sparse_dense_matmul_activation_unstack_meta_batch_size_mismatch(
      self,
  ):
    stacked_2d = torch.empty(64, 32, device="meta", dtype=torch.float32)
    with et.assert_raises_message(
        RuntimeError,
        # No "sparse_dense_matmul_activation_unstack(): " prefix because the device is "meta".
        tpu="""expected stacked_activations dim 0 to match total stacked batch size (48), got 64""",
    ):
      torch.tpu.ops.sparse_dense_matmul_activation_unstack(
          stacked_2d, [32, 16], [16, 32]
      )

  @et.why_tpu_only(
      "Custom op sparse_dense_matmul_activation_unstack is TPU only."
  )
  def test_sparse_dense_matmul_activation_unstack_meta_feature_dim_mismatch(
      self,
  ):
    stacked_2d = torch.empty(64, 32, device="meta", dtype=torch.float32)
    with et.assert_raises_message(
        RuntimeError,
        # No "sparse_dense_matmul_activation_unstack(): " prefix because the device is "meta".
        tpu="""expected per_feature_dims[1] to be at most stacked_embedding_dim (32), got 48""",
    ):
      torch.tpu.ops.sparse_dense_matmul_activation_unstack(
          stacked_2d, [32, 32], [16, 48]
      )

  @et.why_tpu_only("Custom op sparse_dense_matmul_gradient_stack is TPU only.")
  def test_sparse_dense_matmul_gradient_stack_meta_invalid_dim(self):
    g_1d = torch.empty(32, device="meta", dtype=torch.float32)
    with et.assert_raises_message(
        RuntimeError,
        # No "sparse_dense_matmul_gradient_stack(): " prefix because the device is "meta".
        tpu="""expected unstacked_gradients[0] to be a 2D tensor, got a 1D tensor of shape [32]""",
    ):
      torch.tpu.ops.sparse_dense_matmul_gradient_stack([g_1d], 32, 32)

  @et.why_tpu_only("Custom op sparse_dense_matmul_gradient_stack is TPU only.")
  def test_sparse_dense_matmul_gradient_stack_meta_invalid_dtype(self):
    g1 = torch.empty(32, 16, device="meta", dtype=torch.float32)
    g2_int = torch.empty(32, 32, device="meta", dtype=torch.int32)
    with et.assert_raises_message(
        RuntimeError,
        # No "sparse_dense_matmul_gradient_stack(): " prefix because the device is "meta".
        tpu="""expected unstacked_gradients[1] to have float32 dtype, got int32""",
    ):
      torch.tpu.ops.sparse_dense_matmul_gradient_stack([g1, g2_int], 64, 32)

  @et.why_tpu_only("Custom op sparse_dense_matmul_gradient_stack is TPU only.")
  def test_sparse_dense_matmul_gradient_stack_meta_nonpositive_batch_size(self):
    g1 = torch.empty(32, 16, device="meta", dtype=torch.float32)
    g2 = torch.empty(32, 32, device="meta", dtype=torch.float32)
    with et.assert_raises_message(
        RuntimeError,
        # No "sparse_dense_matmul_gradient_stack(): " prefix because the device is "meta".
        tpu="""expected stacked_batch_size to be positive, got 0""",
    ):
      torch.tpu.ops.sparse_dense_matmul_gradient_stack([g1, g2], 0, 32)

  @et.why_tpu_only("Custom op sparse_dense_matmul_gradient_stack is TPU only.")
  def test_sparse_dense_matmul_gradient_stack_meta_nonpositive_feature_dim(
      self,
  ):
    g1 = torch.empty(32, 16, device="meta", dtype=torch.float32)
    g2 = torch.empty(32, 32, device="meta", dtype=torch.float32)
    with et.assert_raises_message(
        RuntimeError,
        # No "sparse_dense_matmul_gradient_stack(): " prefix because the device is "meta".
        tpu="""expected stacked_feature_dim to be positive, got 0""",
    ):
      torch.tpu.ops.sparse_dense_matmul_gradient_stack([g1, g2], 64, 0)

  @et.why_tpu_only("Custom op sparse_dense_matmul_gradient_stack is TPU only.")
  def test_sparse_dense_matmul_gradient_stack_meta_batch_size_mismatch(self):
    g1 = torch.empty(32, 16, device="meta", dtype=torch.float32)
    g2 = torch.empty(32, 32, device="meta", dtype=torch.float32)
    with et.assert_raises_message(
        RuntimeError,
        # No "sparse_dense_matmul_gradient_stack(): " prefix because the device is "meta".
        tpu="""expected sum of unstacked gradient batch sizes to match stacked_batch_size (60), got 64""",
    ):
      torch.tpu.ops.sparse_dense_matmul_gradient_stack([g1, g2], 60, 32)

  @et.why_tpu_only("Custom op sparse_dense_matmul_gradient_stack is TPU only.")
  def test_sparse_dense_matmul_gradient_stack_meta_feature_dim_mismatch(self):
    g1 = torch.empty(32, 16, device="meta", dtype=torch.float32)
    g2 = torch.empty(32, 32, device="meta", dtype=torch.float32)
    with et.assert_raises_message(
        RuntimeError,
        # No "sparse_dense_matmul_gradient_stack(): " prefix because the device is "meta".
        tpu="""expected unstacked_gradients[1] dim 1 to be at most stacked_feature_dim (24), got 32""",
    ):
      torch.tpu.ops.sparse_dense_matmul_gradient_stack([g1, g2], 64, 24)

  @et.why_tpu_only("Custom op sparse_map_row is TPU only.")
  def test_sparse_map_row_no_csr_tensors(self):
    device = et.device()
    dummy = torch.empty(8, dtype=torch.int32, device=device)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""sparse_map_row(): expected at least 1 CSR tensor, got 0""",
    ):
      torch.tpu.ops.sparse_map_row(
          [], [], [], "mlir", [dummy], 16, 0, 8, 0.5, 0
      )

  @et.why_tpu_only("Custom op sparse_map_row is TPU only.")
  def test_sparse_map_row_no_csr_lengths(self):
    device = et.device()
    dummy = torch.empty(8, dtype=torch.int32, device=device)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""sparse_map_row(): expected at least 1 entry in csr_lengths, got 0""",
    ):
      torch.tpu.ops.sparse_map_row(
          [dummy], [], [], "mlir", [dummy], 16, 0, 8, 0.5, 0
      )

  @et.why_tpu_only("Custom op sparse_map_row is TPU only.")
  def test_sparse_map_row_csr_lengths_sum_mismatch(self):
    device = et.device()
    dummy = torch.empty(8, dtype=torch.int32, device=device)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""sparse_map_row(): expected the sum of csr_lengths (2) to equal the number of CSR tensors, got 1""",
    ):
      torch.tpu.ops.sparse_map_row(
          [dummy], [2], [], "mlir", [dummy], 16, 0, 8, 0.5, 0
      )

  @et.why_tpu_only("Custom op sparse_map_row is TPU only.")
  def test_sparse_map_row_invalid_result_row_pointer_op_index(self):
    device = et.device()
    dummy = torch.empty(8, dtype=torch.int32, device=device)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""sparse_map_row(): expected result_row_pointer_op_index to be between 0 and 0, got 1""",
    ):
      torch.tpu.ops.sparse_map_row(
          [dummy], [1], [], "mlir", [dummy], 16, 0, 8, 0.5, 1
      )

  @et.why_tpu_only("Custom op sparse_map_row is TPU only.")
  def test_sparse_map_row_invalid_max_non_zeroes_per_row(self):
    device = et.device()
    dummy = torch.empty(8, dtype=torch.int32, device=device)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""sparse_map_row(): expected max_non_zeroes_per_row to be greater than 0, got 0""",
    ):
      torch.tpu.ops.sparse_map_row(
          [dummy], [1], [], "mlir", [dummy], 0, 0, 8, 0.5, 0
      )

  @et.why_tpu_only("Custom op sparse_map_row is TPU only.")
  def test_sparse_map_row_empty_body_mlir(self):
    device = et.device()
    dummy = torch.empty(8, dtype=torch.int32, device=device)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""sparse_map_row(): expected a non-empty body MLIR module, got an empty string""",
    ):
      torch.tpu.ops.sparse_map_row(
          [dummy], [1], [], "", [dummy], 16, 0, 8, 0.5, 0
      )

  @et.why_tpu_only("Custom op sparse_map_row is TPU only.")
  def test_sparse_map_row_no_dummy_outputs(self):
    device = et.device()
    dummy = torch.empty(8, dtype=torch.int32, device=device)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""sparse_map_row(): expected at least 1 dummy output tensor, got 0""",
    ):
      torch.tpu.ops.sparse_map_row(
          [dummy], [1], [], "mlir", [], 16, 0, 8, 0.5, 0
      )

  @et.why_tpu_only("Custom op sparse_map_row is TPU only.")
  def test_sparse_map_row_unsupported_device_without_sparse_core(self):
    # TODO(b/563396617): Pin tpu_errors_test to TPU v5 in OSS CI or isolate
    # SparseCore-unsupported error tests to prevent test coverage loss.
    self._skip_unless_tpu_without_sparse_cores()
    device = et.device()
    dummy = torch.empty(8, dtype=torch.int32, device=device)

    # Valid inputs executed on a TPU device without SparseCore support
    # (e.g., TPU v5 lite) should raise an error.
    with et.assert_raises_message(
        RuntimeError,
        tpu="""sparse_map_row(): sparse_map_row requires a TPU device with SparseCore support""",
    ):
      torch.tpu.ops.sparse_map_row(
          [dummy], [1], [], "mlir", [dummy], 16, 0, 8, 0.5, 0
      )

  @et.why_tpu_only(
      "PyTorch GPU sparse add_ and add.out do not run alpha_check for boolean"
      " alpha on float tensors."
  )
  def test_sparse_coo_add_bool_alpha_inplace_and_out(self):
    indices = torch.tensor([[0, 1], [1, 2]], device="tpu")
    values = torch.tensor([1.0, 2.0], device="tpu")
    sp = torch.sparse_coo_tensor(indices, values, (2, 3), device="tpu")

    with self.subTest("add_inplace_float_bool_alpha"):
      with et.assert_raises_message(
          RuntimeError,
          tpu="""add_(): boolean alpha only supported for boolean results""",
      ):
        sp.clone().add_(sp, alpha=True)

    with self.subTest("add_out_float_bool_alpha"):
      out_sp = torch.empty_like(sp)
      with et.assert_raises_message(
          RuntimeError,
          tpu="""add(): boolean alpha only supported for boolean results""",
      ):
        torch.add(sp, sp, alpha=True, out=out_sp)

  @et.why_tpu_only("Sparse operations fallback to SparsePrivateUse1 on TPU.")
  def test_sparse_ops_not_supported(self):
    indices = torch.tensor([[0, 1], [1, 2]], device="tpu")
    values = torch.tensor([1.0, 2.0], device="tpu")
    sp = torch.sparse_coo_tensor(indices, values, (2, 3), device="tpu")
    dense = torch.ones(2, 3, device="tpu")
    # TODO(b/540532086): Update the error message once issue is resolved.
    with self.subTest("fallback_op"):
      with et.assert_raises_message(
          RuntimeError,
          tpu="""aten::sparse_mask(): sparse operators are not supported on TPU yet""",
      ):
        torch.ops.aten.sparse_mask(dense, sp)

    with self.subTest("add_sparse_dense"):
      with et.assert_raises_message(
          RuntimeError,
          tpu="""add(): add(sparse, dense) is not supported; use add(dense, sparse) instead""",
      ):
        torch.add(sp, dense, out=sp)

    with self.subTest("mul_sparse_non_scalar"):
      with et.assert_raises_message(
          RuntimeError,
          tpu="""mul(): only multiplication of a sparse tensor with a 0D scalar tensor is supported on TPU""",
      ):
        torch.mul(sp, dense)

    with self.subTest("add_dense_sparse_out_sparse"):
      with et.assert_raises_message(
          RuntimeError,
          tpu="""add(): expected dense output tensor when adding dense and sparse tensors, got sparse""",
      ):
        torch.add(dense, sp, out=sp)

    sp_wrong = torch.sparse_coo_tensor(
        torch.tensor([[0], [0]], device="tpu"),
        torch.tensor([1.0], device="tpu"),
        (3, 3),
    )
    with self.subTest("add_dense_sparse_size_mismatch"):
      with et.assert_raises_message(
          RuntimeError,
          tpu="""add(): expected 'self' and 'other' to have same size, got [2, 3] and [3, 3]""",
      ):
        torch.add(dense, sp_wrong, out=dense)

    with self.subTest("add_sparse_sparse_out_dense"):
      with et.assert_raises_message(
          RuntimeError,
          tpu="""add(): expected sparse output tensor when adding two sparse tensors, got dense""",
      ):
        torch.add(sp, sp, out=dense)

    with self.subTest("add_sparse_sparse_size_mismatch"):
      with et.assert_raises_message(
          RuntimeError,
          tpu="""add(): expected 'self' and 'other' to have same size, got [2, 3] and [3, 3]""",
      ):
        torch.add(sp, sp_wrong, out=sp)

    sp_1d = torch.sparse_coo_tensor(
        torch.tensor([[0]], device="tpu"),
        torch.tensor([[1.0, 2.0, 3.0]], device="tpu"),
        (2, 3),
    )
    with self.subTest("add_sparse_sparse_dim_mismatch"):
      with et.assert_raises_message(
          RuntimeError,
          tpu="""add(): expected matching sparse_dim and dense_dim, got (2, 0) and (1, 1)""",
      ):
        torch.add(sp, sp_1d, out=sp)

    dense_i32 = torch.zeros(2, 3, dtype=torch.int32, device="tpu")
    sp_i32 = torch.sparse_coo_tensor(
        indices,
        torch.tensor([1, 2], dtype=torch.int32, device="tpu"),
        (2, 3),
        device="tpu",
    )
    with self.subTest("add_dense_sparse_out_dtype_cast"):
      with et.assert_raises_message(
          RuntimeError,
          tpu="""add(): expected result dtype to be castable to 'out' dtype, got float32 and int32""",
      ):
        torch.add(dense, sp, out=dense_i32)

    with self.subTest("add_sparse_sparse_out_dtype_cast"):
      with et.assert_raises_message(
          RuntimeError,
          tpu="""add(): expected result dtype to be castable to 'out' dtype, got float32 and int32""",
      ):
        torch.add(sp, sp, out=sp_i32)

    with self.subTest("clone_sparse_memory_format"):
      with et.assert_raises_message(
          RuntimeError,
          tpu="""clone(): unsupported memory format option for sparse tensor""",
      ):
        sp.clone(memory_format=torch.channels_last)

    with self.subTest("mul_sparse_out_dtype_cast"):
      with et.assert_raises_message(
          RuntimeError,
          tpu="""mul(): expected result dtype to be castable to 'out' dtype, got float32 and int32""",
      ):
        torch.mul(sp, torch.tensor(2.0, device="tpu"), out=sp_i32)

    sp_bool = torch.sparse_coo_tensor(
        indices,
        torch.tensor([True, False], device="tpu"),
        (2, 3),
        device="tpu",
    )
    with self.subTest("neg_sparse_bool"):
      with et.assert_raises_message(
          RuntimeError,
          tpu="""neg(): expected non-bool tensor for negation, got bool""",
      ):
        torch.neg(sp_bool)

    with self.subTest("neg_sparse_out_dtype_cast"):
      with et.assert_raises_message(
          RuntimeError,
          tpu="""neg(): expected result dtype to be castable to 'out' dtype, got float32 and int32""",
      ):
        torch.neg(sp, out=sp_i32)

    with self.subTest("to_dense_sparse_dtype"):
      with et.assert_raises_message(
          RuntimeError,
          tpu="""to_dense(): dtype argument is not supported by sparse_to_dense""",
      ):
        sp.to_dense(dtype=torch.float64)

    with self.subTest("copy_sparse_dense"):
      with et.assert_raises_message(
          RuntimeError,
          tpu="""copy_(): copying between dense and sparse tensors is not implemented""",
      ):
        sp.copy_(dense)

    sp_uncoalesced = torch.sparse_coo_tensor(
        torch.tensor([[0, 0], [1, 1]], device="tpu"),
        values,
        (2, 3),
        device="tpu",
    )
    with self.subTest("indices_uncoalesced"):
      with et.assert_raises_message(
          RuntimeError,
          tpu="""indices(): cannot get indices on an uncoalesced tensor, please call .coalesce() first""",
      ):
        sp_uncoalesced.indices()

    with self.subTest("values_uncoalesced"):
      with et.assert_raises_message(
          RuntimeError,
          tpu="""values(): cannot get values on an uncoalesced tensor, please call .coalesce() first""",
      ):
        sp_uncoalesced.values()

    with self.subTest("embedding_sparse_backward_scale_grad_by_freq"):
      with et.assert_raises_message(
          RuntimeError,
          tpu="""embedding_sparse_backward(): scale_grad_by_freq not supported with sparse gradients""",
      ):
        torch.ops.aten.embedding_sparse_backward(
            torch.ones(2, 3, device="tpu"),
            torch.tensor([0, 1], dtype=torch.long, device="tpu"),
            5,
            -1,
            True,
        )

    with self.subTest("embedding_sparse_backward_invalid_indices_dtype"):
      with et.assert_raises_message(
          RuntimeError,
          tpu="""embedding_sparse_backward(): expected indices to be int64 or int32, got float32""",
      ):
        torch.ops.aten.embedding_sparse_backward(
            torch.ones(2, 3, device="tpu"),
            torch.tensor([0.0, 1.0], dtype=torch.float32, device="tpu"),
            5,
            -1,
            False,
        )

    with self.subTest("embedding_sparse_backward_float8_grad_output"):
      with et.assert_raises_message(
          NotImplementedError,
          tpu="""embedding_sparse_backward(): not implemented for float8_e4m3fn""",
      ):
        torch.ops.aten.embedding_sparse_backward(
            torch.ones(2, 3, device="tpu").to(torch.float8_e4m3fn),
            torch.tensor([0, 1], dtype=torch.long, device="tpu"),
            5,
            -1,
            False,
        )

    with self.subTest("embedding_sparse_backward_0d_grad_output"):
      with et.assert_raises_message(
          IndexError,
          tpu="""embedding_sparse_backward(): expected grad_output to have at least 1 dimension, got 0D""",
      ):
        torch.ops.aten.embedding_sparse_backward(
            torch.tensor(1.0, device="tpu"),
            torch.tensor(0, dtype=torch.long, device="tpu"),
            5,
            -1,
            False,
        )

    with self.subTest("embedding_sparse_backward_negative_num_weights"):
      with et.assert_raises_message(
          RuntimeError,
          tpu="""embedding_sparse_backward(): expected num_weights to be >= 0, got -1""",
      ):
        torch.ops.aten.embedding_sparse_backward(
            torch.ones(2, 3, device="tpu"),
            torch.tensor([0, 1], dtype=torch.long, device="tpu"),
            -1,
            -1,
            False,
        )

    with self.subTest("embedding_sparse_backward_grad_shape_mismatch"):
      with et.assert_raises_message(
          RuntimeError,
          tpu="""embedding_sparse_backward(): expected grad_output leading dimensions to have 2 elements matching indices shape [2], got grad_output shape [3, 3]""",
      ):
        torch.ops.aten.embedding_sparse_backward(
            torch.ones(3, 3, device="tpu"),
            torch.tensor([0, 1], dtype=torch.long, device="tpu"),
            5,
            -1,
            False,
        )

    with self.subTest("embedding_sparse_backward_cpu_indices"):
      with et.assert_raises_message(
          RuntimeError,
          tpu="""embedding_sparse_backward(): expected tensor to be on tpu, got cpu""",
      ):
        torch.ops.aten.embedding_sparse_backward(
            torch.ones(2, 3, device="tpu"),
            torch.tensor([0, 1], dtype=torch.long, device="cpu"),
            5,
            -1,
            False,
        )

    with self.subTest("embedding_bag_backward_sparse_scale_grad_by_freq"):
      with et.assert_raises_message(
          RuntimeError,
          tpu="""embedding_bag_backward(): scale_grad_by_freq not supported with sparse gradients""",
      ):
        empty = torch.empty(0, dtype=torch.long, device="tpu")
        torch.ops.aten._embedding_bag_backward(
            torch.ones(1, 3, device="tpu"),
            torch.tensor([0, 1], dtype=torch.long, device="tpu"),
            torch.tensor([0], dtype=torch.long, device="tpu"),
            empty,
            empty,
            empty,
            5,
            True,
            0,
            True,
            None,
            -1,
        )

    with self.subTest("embedding_bag_backward_sparse_invalid_indices_dtype"):
      with et.assert_raises_message(
          RuntimeError,
          tpu="""embedding_bag_backward(): expected indices to be int64 or int32, got float32""",
      ):
        empty = torch.empty(0, dtype=torch.long, device="tpu")
        torch.ops.aten._embedding_bag_backward(
            torch.ones(1, 3, device="tpu"),
            torch.tensor([0.0, 1.0], dtype=torch.float32, device="tpu"),
            torch.tensor([0], dtype=torch.long, device="tpu"),
            empty,
            empty,
            empty,
            5,
            False,
            0,
            True,
            None,
            -1,
        )

    with self.subTest("embedding_bag_backward_sparse_invalid_mode"):
      with et.assert_raises_message(
          RuntimeError,
          tpu="""embedding_bag_backward(): expected mode to be sum (0) or mean (1) for sparse embedding_bag_backward, got 2""",
      ):
        empty = torch.empty(0, dtype=torch.long, device="tpu")
        torch.ops.aten._embedding_bag_backward(
            torch.ones(1, 3, device="tpu"),
            torch.tensor([0, 1], dtype=torch.long, device="tpu"),
            torch.tensor([0], dtype=torch.long, device="tpu"),
            empty,
            empty,
            empty,
            5,
            False,
            2,
            True,
            None,
            -1,
        )

    with self.subTest("embedding_bag_backward_sparse_psw_invalid_mode"):
      with et.assert_raises_message(
          RuntimeError,
          tpu="""embedding_bag_backward(): per_sample_weights only supported for mode='sum'""",
      ):
        empty = torch.empty(0, dtype=torch.long, device="tpu")
        torch.ops.aten._embedding_bag_backward(
            torch.ones(1, 3, device="tpu"),
            torch.tensor([0, 1], dtype=torch.long, device="tpu"),
            torch.tensor([0], dtype=torch.long, device="tpu"),
            empty,
            empty,
            empty,
            5,
            False,
            1,
            True,
            torch.ones(2, device="tpu"),
            -1,
        )

  @et.why_tpu_only(
      "CUDA reads grad/offset2bag as flat pointers without rank checks and does"
      " not recompute empty offset2bag from offsets; TPU validates tensor ranks"
      " and offsets length."
  )
  def test_embedding_bag_backward_tpu_shape_checks(self):
    grad = torch.randn(2, 3, device="tpu")
    weight = torch.randn(5, 3, device="tpu")
    indices = torch.tensor([0, 1], dtype=torch.long, device="tpu")
    offsets = torch.tensor([0, 1], dtype=torch.long, device="tpu")
    o2b = torch.tensor([0, 1], dtype=torch.long, device="tpu")
    o2b_2d = torch.tensor([[0, 1]], dtype=torch.long, device="tpu")
    bs = torch.tensor([1, 1], dtype=torch.long, device="tpu")
    maxi = torch.tensor([0, 1], dtype=torch.long, device="tpu")

    with self.subTest("dense_backward_grad_not_2d"):
      grad_1d = torch.randn(3, device="tpu")
      with et.assert_raises_message(
          RuntimeError,
          tpu="""embedding_bag_dense_backward(): expected grad to be 2D, got 1D""",
      ):
        torch.ops.aten._embedding_bag_dense_backward(
            grad_1d, indices, o2b, bs, maxi, 5, False, 0, None, -1
        )

    with self.subTest("dense_backward_offset2bag_not_1d"):
      with et.assert_raises_message(
          RuntimeError,
          tpu="""embedding_bag_dense_backward(): expected offset2bag to be 1D, got 2D""",
      ):
        torch.ops.aten._embedding_bag_dense_backward(
            grad, indices, o2b_2d, bs, maxi, 5, False, 0, None, -1
        )

    with self.subTest("psw_backward_offset2bag_not_1d"):
      with et.assert_raises_message(
          RuntimeError,
          tpu="""embedding_bag_per_sample_weights_backward(): expected offset2bag to be 1D, got 2D""",
      ):
        torch.ops.aten._embedding_bag_per_sample_weights_backward(
            grad, weight, indices, offsets, o2b_2d, 0, -1
        )

    with self.subTest("psw_backward_empty_o2b_offsets_not_1d"):
      empty_o2b = torch.empty(0, dtype=torch.long, device="tpu")
      offsets_2d = torch.tensor([[0, 1]], dtype=torch.long, device="tpu")
      with et.assert_raises_message(
          RuntimeError,
          tpu="""embedding_bag_per_sample_weights_backward(): expected offsets to be 1D, got 2D""",
      ):
        torch.ops.aten._embedding_bag_per_sample_weights_backward(
            grad, weight, indices, offsets_2d, empty_o2b, 0, -1
        )

    with self.subTest("psw_backward_empty_o2b_offsets_too_short"):
      empty_o2b = torch.empty(0, dtype=torch.long, device="tpu")
      short_offsets = torch.tensor([0], dtype=torch.long, device="tpu")
      with et.assert_raises_message(
          RuntimeError,
          tpu="""embedding_bag_per_sample_weights_backward(): expected offsets length >= batch size (2), got 1""",
      ):
        torch.ops.aten._embedding_bag_per_sample_weights_backward(
            grad, weight, indices, short_offsets, empty_o2b, 0, -1
        )

  @et.why_tpu_only("PReLU weight shape broadcastability check on TPU.")
  def test_prelu_kernel_weight_shape_not_broadcastable(self):
    self_tensor = torch.ones(2, 3, device=et.device(), dtype=torch.float32)
    weight = torch.ones(1, 2, 3, device=et.device(), dtype=torch.float32)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""prelu_kernel(): expected weight tensor shape to be broadcastable to self shape [2, 3], got [1, 2, 3]""",
    ):
      torch.ops.aten._prelu_kernel(self_tensor, weight)

  @et.why_tpu_only("PReLU backward weight shape broadcastability check on TPU.")
  def test_prelu_kernel_backward_weight_shape_not_broadcastable(self):
    self_tensor = torch.ones(2, 3, device=et.device(), dtype=torch.float32)
    grad_output = torch.ones(2, 3, device=et.device(), dtype=torch.float32)
    weight = torch.ones(1, 2, 3, device=et.device(), dtype=torch.float32)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""prelu_kernel_backward(): expected weight tensor shape to be broadcastable to self shape [2, 3], got [1, 2, 3]""",
    ):
      torch.ops.aten._prelu_kernel_backward(grad_output, self_tensor, weight)

  @et.why_tpu_only("torch._scaled_grouped_mm is not supported on GPU.")
  def test_scaled_grouped_mm_invalid_bias_dim(self):
    a = torch.randn(3, 4, device=et.device())
    b = torch.randn(3, 4, 8, device=et.device())
    scale_a = torch.tensor(1.0, device=et.device())
    scale_b = torch.tensor(1.0, device=et.device())
    bias = torch.randn(2, 2, device=et.device())
    offs = torch.tensor([1, 2, 3], dtype=torch.int32, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""scaled_grouped_mm(): expected bias to be 1D or scalar, got 2D""",
    ):
      torch._scaled_grouped_mm(a, b, scale_a, scale_b, bias=bias, offs=offs)

  @et.why_tpu_only("torch._scaled_grouped_mm is not supported on GPU.")
  def test_scaled_grouped_mm_invalid_scale_result_dim(self):
    a = torch.randn(3, 4, device=et.device())
    b = torch.randn(3, 4, 8, device=et.device())
    scale_a = torch.tensor(1.0, device=et.device())
    scale_b = torch.tensor(1.0, device=et.device())
    scale_result = torch.randn(2, 2, device=et.device())
    offs = torch.tensor([1, 2, 3], dtype=torch.int32, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""scaled_grouped_mm(): expected scale_result to be 1D or scalar, got 2D""",
    ):
      torch._scaled_grouped_mm(
          a, b, scale_a, scale_b, scale_result=scale_result, offs=offs
      )

  @et.why_tpu_only(
      "GPU supports BlockWise1x32 (3) and BlockWise1x16 (2) scaling recipes."
      " TPU only supports TensorWise (0) and RowWise (1)."
  )
  def test_scaled_grouped_mm_v2_blockwise_recipe(self):
    # GPU mxfp8_mxfp8 recipe.
    # BlockWise1x32 (repr: 3) and SWIZZLE_32_4_4 (repr: 1).
    dtype = torch.float8_e4m3fn
    scale_dtype = torch.float8_e8m0fnu

    a = torch.randn(16, 32, device=et.device()).to(dtype)
    b = torch.randn(2, 128, 32, device=et.device()).to(dtype).transpose(-2, -1)
    scale_a = [torch.ones(128, 4, dtype=scale_dtype, device=et.device())]
    recipe_a = [3]
    swizzle_a = [1]
    scale_b = [torch.ones(2, 512, dtype=scale_dtype, device=et.device())]
    recipe_b = [3]
    swizzle_b = [1]
    offs = torch.tensor([8, 16], dtype=torch.int32, device=et.device())

    with et.assert_raises_message(
        NotImplementedError,
        tpu="""scaled_grouped_mm_v2(): expected scaling recipe for scale_a to be TensorWise or RowWise, got 3""",
    ):
      torch.ops.aten._scaled_grouped_mm_v2(
          a,
          b,
          scale_a,
          recipe_a,
          swizzle_a,
          scale_b,
          recipe_b,
          swizzle_b,
          offs=offs,
      )

  @parameterized.named_parameters(
      dict(testcase_name="a", swizzle_arg="swizzle_a"),
      dict(testcase_name="b", swizzle_arg="swizzle_b"),
  )
  @et.why_tpu_only(
      "GPU ignores swizzle list length under row-wise scaling. TPU requires"
      " swizzle list size <= 1."
  )
  def test_scaled_grouped_mm_v2_rowwise_rowwise_swizzle_size(
      self, swizzle_arg: str
  ):
    # [0, 0] has 2 elements instead of <= 1; ignored by GPU RowWise.
    inputs = et.get_scaled_grouped_mm_v2_rowwise_rowwise_inputs()
    inputs[swizzle_arg] = [0, 0]

    with et.assert_raises_message(
        RuntimeError,
        tpu=f"""scaled_grouped_mm_v2(): expected {swizzle_arg} list to contain at most 1 swizzle mode, got 2""",
    ):
      torch.ops.aten._scaled_grouped_mm_v2(*inputs.values())

  @parameterized.named_parameters(
      dict(testcase_name="a", swizzle_arg="swizzle_a"),
      dict(testcase_name="b", swizzle_arg="swizzle_b"),
  )
  @et.why_tpu_only(
      "GPU supports SWIZZLE_32_4_4 (1) and other swizzle modes. TPU only"
      " supports NO_SWIZZLE (0)."
  )
  def test_scaled_grouped_mm_v2_rowwise_rowwise_swizzle(self, swizzle_arg: str):
    # [1] (SWIZZLE_32_4_4) instead of [0] (NO_SWIZZLE); ignored by GPU RowWise.
    inputs = et.get_scaled_grouped_mm_v2_rowwise_rowwise_inputs()
    inputs[swizzle_arg] = [1]

    with et.assert_raises_message(
        NotImplementedError,
        tpu=f"""scaled_grouped_mm_v2(): expected {swizzle_arg} to be NO_SWIZZLE, got 1""",
    ):
      torch.ops.aten._scaled_grouped_mm_v2(*inputs.values())

  @et.why_tpu_only("GPU linear allows broadcastable 2-D bias.")
  def test_native_multi_head_attention_invalid_proj_bias_dim(self):
    query = torch.ones(2, 4, 8, device=et.device())
    key = torch.ones(2, 4, 8, device=et.device())
    value = torch.ones(2, 4, 8, device=et.device())
    qkv_weight = torch.ones(24, 8, device=et.device())
    qkv_bias = torch.ones(24, device=et.device())
    proj_weight = torch.ones(8, 8, device=et.device())
    proj_bias = torch.ones(8, 1, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""native_multi_head_attention(): expected 1D proj_bias, got 2D tensor""",
    ):
      torch.ops.aten._native_multi_head_attention(
          query, key, value, 8, 2, qkv_weight, qkv_bias, proj_weight, proj_bias
      )

  @et.why_tpu_only("Optimization Barrier requires non-empty list input")
  def test_optimization_barrier_empty_list_fails(self):
    with et.assert_raises_message(
        RuntimeError,
        tpu=re.compile(
            r"""There were no tensor arguments to this function(.|\n)*"""
        ),
    ):
      torch.tpu.ops.optimization_barrier([])

  @et.why_tpu_only(
      "Native PyTorch accepts 2-D proj_bias without throwing an error."
  )
  def test_transformer_encoder_layer_fwd_invalid_proj_bias_dim(self):
    embed_dim = 16
    num_heads = 4
    d_ff = 32
    device = et.device()
    src = torch.randn(2, 8, 16, device=device)
    qkv_w = torch.randn(3 * embed_dim, embed_dim, device=device)
    qkv_b = torch.randn(3 * embed_dim, device=device)
    proj_w = torch.randn(embed_dim, embed_dim, device=device)
    proj_b = torch.randn(16, 1, device=device)
    norm_w1 = torch.ones(embed_dim, device=device)
    norm_b1 = torch.zeros(embed_dim, device=device)
    norm_w2 = torch.ones(embed_dim, device=device)
    norm_b2 = torch.zeros(embed_dim, device=device)
    ffn_w1 = torch.randn(d_ff, embed_dim, device=device)
    ffn_b1 = torch.randn(d_ff, device=device)
    ffn_w2 = torch.randn(embed_dim, d_ff, device=device)
    ffn_b2 = torch.randn(embed_dim, device=device)

    with et.assert_raises_message(
        RuntimeError,
        tpu="""transformer_encoder_layer_fwd(): expected 1D proj_bias, got 2D tensor""",
    ):
      torch._transformer_encoder_layer_fwd(
          src,
          embed_dim,
          num_heads,
          qkv_w,
          qkv_b,
          proj_w,
          proj_b,
          True,
          True,
          1e-5,
          norm_w1,
          norm_b1,
          norm_w2,
          norm_b2,
          ffn_w1,
          ffn_b1,
          ffn_w2,
          ffn_b2,
      )

  @et.why_tpu_only("Custom eager input validation in TorchTPU jagged kernels")
  def test_jagged_offsets_2d(self):
    values = torch.randn(5, 4, device=et.device())
    offsets = torch.tensor([[0, 2, 5]], dtype=torch.int64, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""jagged_to_padded_dense_forward(): expected offsets to have only 1 dimension, got 2""",
    ):
      torch.ops.aten._jagged_to_padded_dense_forward(
          values, [offsets], [3], 0.0
      )

  @et.why_tpu_only("Custom eager input validation in TorchTPU jagged kernels")
  def test_jagged_offsets_not_int64(self):
    values = torch.randn(5, 4, device=et.device())
    offsets = torch.tensor([0, 2, 5], dtype=torch.int32, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""jagged_to_padded_dense_forward(): expected offsets to be of dtype int64, got int32""",
    ):
      torch.ops.aten._jagged_to_padded_dense_forward(
          values, [offsets], [3], 0.0
      )

  @et.why_tpu_only("Custom eager input validation in TorchTPU jagged kernels")
  def test_jagged_offsets_non_zero_start(self):
    values = torch.randn(5, 4, device=et.device())
    offsets = torch.tensor([1, 3, 5], dtype=torch.int64, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""jagged_to_padded_dense_forward(): expected the first offset to be 0, got 1""",
    ):
      torch.ops.aten._jagged_to_padded_dense_forward(
          values, [offsets], [3], 0.0
      )

  @et.why_tpu_only("Custom eager input validation in TorchTPU jagged kernels")
  def test_jagged_offsets_decreasing(self):
    values = torch.randn(5, 4, device=et.device())
    offsets = torch.tensor([0, 3, 2], dtype=torch.int64, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""jagged_to_padded_dense_forward(): expected offsets to be non-decreasing, got offsets[1] (3) > offsets[2] (2)""",
    ):
      torch.ops.aten._jagged_to_padded_dense_forward(
          values, [offsets], [3], 0.0
      )

  @et.why_tpu_only("Custom eager input validation in TorchTPU jagged kernels")
  def test_jagged_to_padded_offsets_out_of_bounds(self):
    values = torch.randn(3, 4, device=et.device())
    offsets = torch.tensor([0, 2, 5], dtype=torch.int64, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""jagged_to_padded_dense_forward(): expected the last offset to be <= the number of values (3), got 5""",
    ):
      torch.ops.aten._jagged_to_padded_dense_forward(
          values, [offsets], [3], 0.0
      )

  @et.why_tpu_only("Custom eager input validation in TorchTPU jagged kernels")
  def test_padded_to_jagged_segment_exceeds_max_length(self):
    dense = torch.randn(2, 4, 4, device=et.device())
    offsets = torch.tensor([0, 5, 7], dtype=torch.int64, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""padded_dense_to_jagged_forward(): expected all batch items to have length <= 4 (max length specified by padded input), got 5""",
    ):
      torch.ops.aten._padded_dense_to_jagged_forward(dense, [offsets], 7)

  @et.why_tpu_only("WindowTPU DMA striping configuration is TPU-specific")
  def test_window_num_stripes_non_positive(self):
    with et.assert_raises_message(
        RuntimeError,
        tpu="""_set_window_num_stripes(): expected window_num_stripes to be > 0, got 0""",
    ):
      torch.tpu.distributed.window_num_stripes = 0

  @et.why_tpu_only("WindowTPU DMA striping configuration is TPU-specific")
  def test_window_num_stripes_negative(self):
    with et.assert_raises_message(
        RuntimeError,
        tpu="""_set_window_num_stripes(): expected window_num_stripes to be > 0, got -1""",
    ):
      torch.tpu.distributed.window_num_stripes = -1

  @et.why_tpu_only("WindowTPU DMA striping configuration is TPU-specific")
  def test_window_stripe_chunk_mb_non_positive(self):
    with et.assert_raises_message(
        RuntimeError,
        tpu="""_set_window_stripe_chunk_mb(): expected window_stripe_chunk_mb to be > 0, got 0""",
    ):
      torch.tpu.distributed.window_stripe_chunk_mb = 0

  @et.why_tpu_only("WindowTPU DMA striping configuration is TPU-specific")
  def test_window_stripe_chunk_mb_negative(self):
    with et.assert_raises_message(
        RuntimeError,
        tpu="""_set_window_stripe_chunk_mb(): expected window_stripe_chunk_mb to be > 0, got -1""",
    ):
      torch.tpu.distributed.window_stripe_chunk_mb = -1

  @et.why_tpu_only(
      "GPU supports all drivers. TPU only supports the default driver (gesvd)."
  )
  def test_linalg_svd_unsupported_driver(self):
    t = torch.randn(5, 3, device=et.device(), dtype=torch.float32)
    with et.assert_raises_message(
        NotImplementedError,
        tpu="""linalg_svd(): expected default driver ('gesvd'), got 'gesvdj'""",
    ):
      torch.linalg.svd(t, driver="gesvdj")

  @parameterized.named_parameters(
      dict(
          testcase_name="invalid_lhs_shape",
          lhs_arg=(2,),
          rhs_arg=(2, 2),
          group_sizes_arg=[1, 1],
          expected_error="""ragged_dot(): expected lhs to be 2D, got dim: 1""",
      ),
      dict(
          testcase_name="invalid_rhs_shape",
          lhs_arg=(3, 2),
          rhs_arg=(2, 2),
          group_sizes_arg=[1, 1],
          expected_error="""ragged_dot(): expected rhs to be 3D, got dim: 2""",
      ),
      dict(
          testcase_name="invalid_group_sizes_shape",
          lhs_arg=(3, 2),
          rhs_arg=(2, 2, 2),
          group_sizes_arg=[[1, 1]],
          expected_error="""ragged_dot(): expected group_sizes to be 1D, got dim: 2""",
      ),
      dict(
          testcase_name="mismatched_contracting_dims",
          lhs_arg=(3, 2),
          rhs_arg=(2, 3, 2),
          group_sizes_arg=[1, 1],
          expected_error="""ragged_dot(): expected contracting dimension to be the same, got 2 vs 3""",
      ),
      dict(
          testcase_name="mismatched_group_dims",
          lhs_arg=(3, 2),
          rhs_arg=(2, 2, 2),
          group_sizes_arg=[1, 1, 1],
          expected_error="""ragged_dot(): expected lhs and group_sizes to have the same number of groups, got 2 vs 3""",
      ),
  )
  @et.why_tpu_only("torch.tpu.ops.ragged_dot is a TPU-specific op")
  def test_ragged_dot(self, lhs_arg, rhs_arg, group_sizes_arg, expected_error):
    """Tests that tpu.ragged_dot fails with expected errors.

    This test checks various error conditions for the `tpu.ragged_dot`
    operation, such as invalid input shapes, mismatched dimensions, and
    incorrect group sizes.

    Args:
      lhs_arg: The shape argument for the left-hand side tensor.
      rhs_arg: The shape argument for the right-hand side tensor.
      group_sizes_arg: The argument for the group sizes tensor.
      expected_error: The expected error message substring.
    """
    lhs = torch.ones(*lhs_arg, dtype=torch.float32, device=et.device())
    rhs = torch.ones(*rhs_arg, dtype=torch.float32, device=et.device())
    group_sizes = torch.tensor(
        group_sizes_arg, dtype=torch.int32, device=et.device()
    )
    with et.assert_raises_message(
        RuntimeError,
        tpu=expected_error,
    ):
      torch.tpu.ops.ragged_dot(lhs, rhs, group_sizes)

  @parameterized.named_parameters(
      # Tests that non-2D lhs tensors are rejected.
      dict(
          testcase_name="invalid_lhs_shape",
          lhs_arg=(2,),
          grad_output_arg=(2, 2),
          group_sizes_arg=[1, 1],
          expected_error="""ragged_dot_weight_grad(): expected lhs to be 2D, got dim: 1""",
      ),
      # Tests that non-2D grad_output tensors are rejected.
      dict(
          testcase_name="invalid_grad_output_shape",
          lhs_arg=(3, 2),
          grad_output_arg=(2,),
          group_sizes_arg=[1, 1],
          expected_error="""ragged_dot_weight_grad(): expected grad_output to be 2D, got dim: 1""",
      ),
      # Tests that non-1D group_sizes tensors are rejected.
      dict(
          testcase_name="invalid_group_sizes_shape",
          lhs_arg=(3, 2),
          grad_output_arg=(3, 2),
          group_sizes_arg=[[1, 1]],
          expected_error="""ragged_dot_weight_grad(): expected group_sizes to be 1D, got dim: 2""",
      ),
      # Tests that mismatched batch dimensions between lhs and grad_output are rejected.
      dict(
          testcase_name="mismatched_batch_dim",
          lhs_arg=(3, 2),
          grad_output_arg=(4, 2),
          group_sizes_arg=[1, 1],
          expected_error="""ragged_dot_weight_grad(): expected lhs and grad_output to have the same batch dimension, got 3 vs 4""",
      ),
  )
  @et.why_tpu_only("torch.tpu.ops.ragged_dot_weight_grad is a TPU-specific op")
  def test_ragged_dot_weight_grad(
      self, lhs_arg, grad_output_arg, group_sizes_arg, expected_error
  ):
    """Verifies that tpu.ragged_dot_weight_grad enforces shape validation.

    Ensures that invalid input dimensions (lhs not 2D, grad_output not 2D,
    group_sizes not 1D) or batch size mismatches (lhs.size(0) !=
    grad_output.size(0))
    raise a RuntimeError with the expected descriptive error message.
    """
    lhs = torch.ones(*lhs_arg, dtype=torch.float32, device=et.device())
    grad_output = torch.ones(
        *grad_output_arg, dtype=torch.float32, device=et.device()
    )
    group_sizes = torch.tensor(
        group_sizes_arg, dtype=torch.int32, device=et.device()
    )
    with et.assert_raises_message(
        RuntimeError,
        tpu=expected_error,
    ):
      torch.tpu.ops.ragged_dot_weight_grad(lhs, grad_output, group_sizes)

  @et.why_tpu_only("ao.reload is implemented for device=tpu.")
  def test_reload_cpu_tensor(self):
    _ensure_ao_ops_registered()
    x = torch.tensor([1.0, 2.0], device="cpu", dtype=torch.float32)
    with self.assertRaises(RuntimeError):
      torch.ops.ao.reload(x, torch.device("tpu"))

  @et.why_tpu_only("ao.reload is implemented for device=tpu.")
  def test_reload_mismatched_device_index(self):
    _ensure_ao_ops_registered()
    x = torch.arange(5, device=torch.device("tpu", 0), dtype=torch.float32)
    y = torch.ops.ao.offload(x)

    with et.assert_raises_message(
        RuntimeError,
        tpu="""reload(): expected reload device 'tpu:0', got 'tpu:1'""",
    ):
      torch.ops.ao.reload(y, torch.device("tpu", 1))

  def _reset_libtpu_version_for_test(self) -> None:
    original_version = env.get_libtpu_version()
    # Cleanups run LIFO: reset to unset first, then restore original_version.
    if original_version is not None:
      self.addCleanup(env.set_libtpu_version, original_version)
    self.addCleanup(env.reset_libtpu_version_for_testing)
    env.reset_libtpu_version_for_testing()

  @parameterized.named_parameters(
      ("non_numeric", "not_a_version"),
      ("double_dot", "1..2"),
      ("invalid_suffix", "1.0.0-invalid"),
  )
  @et.why_tpu_only("libtpu only present for TPU devices.")
  def test_invalid_libtpu_version(self, version: str):
    self._reset_libtpu_version_for_test()

    with et.assert_raises_message(
        RuntimeError,
        tpu=f"""set_libtpu_version(): expected a valid PEP 440 version string, got '{version}'""",
    ):
      env.set_libtpu_version(version)

  @parameterized.named_parameters(
      ("release_component", "99999999999.0.0", "99999999999"),
      (
          "dev_component",
          "0.0.50.dev99999999999999999999",
          "99999999999999999999",
      ),
  )
  @et.why_tpu_only("libtpu only present for TPU devices.")
  def test_overflowing_libtpu_version(self, version: str, component: str):
    self._reset_libtpu_version_for_test()

    with et.assert_raises_message(
        RuntimeError,
        tpu=f"""set_libtpu_version(): version component '{component}' overflows in '{version}'""",
    ):
      env.set_libtpu_version(version)

  @et.why_tpu_only("libtpu only present for TPU devices.")
  def test_reset_different_libtpu_version(self):
    self._reset_libtpu_version_for_test()

    env.set_libtpu_version("0.1.0")
    with et.assert_raises_message(
        RuntimeError,
        tpu="""set_libtpu_version(): expected libtpu version to match previously set version '0.1.0', got '0.2.0'""",
    ):
      env.set_libtpu_version("0.2.0")

  @et.why_tpu_only(
      "CUDAHooks::getNewGenerator does not validate device_index on GPU."
  )
  def test_generator_invalid_device(self):
    expected_msg = re.compile(
        r"expected device_index between 0 and \d+, got 100"
    )
    with et.assert_raises_message(
        RuntimeError,
        tpu=expected_msg,
    ):
      torch.Generator(device="tpu:100")

  @et.why_tpu_only("TorchTPU specific export mode generator error.")
  def test_set_export_mode_default_device_generator_invalid_device(self):
    expected_msg = re.compile(
        r"set_export_mode_default_device_generator\(\): expected device_index"
        r" between 0 and \d+, got 100"
    )
    with et.assert_raises_message(
        RuntimeError,
        tpu=expected_msg,
    ):
      tpu_torch_compile.set_export_mode_default_device_generator(None, 100)

  @et.why_tpu_only("TorchTPU specific export mode generator missing error.")
  def test_export_mode_missing_default_generator(self):
    tpu_torch_compile.clear_export_mode_default_device_generators()
    with et.assert_raises_message(
        RuntimeError,
        tpu="""uniform_(): expected export mode default generator to be set for device 0, got none""",
    ):
      with execution_mode.set_eager_mode(EagerMode._INTERNAL_COMPILE_FX_GRAPH):
        torch.rand(1, device="tpu")

  @et.why_tpu_only("TorchTPU specific eager mode generator error.")
  def test_eager_generator_seed_during_fx_trace(self):
    with et.assert_raises_message(
        RuntimeError,
        tpu="""manual_seed_all(): cannot initialize or seed a TPU generator inside `set_eager_mode(EagerMode._INTERNAL_COMPILE_FX_GRAPH)`; move generator creation or seeding outside this context""",
    ):
      with execution_mode.set_eager_mode(EagerMode._INTERNAL_COMPILE_FX_GRAPH):
        torch.manual_seed(42)

  @et.why_tpu_only("Export-mode generators are TPU-specific.")
  def test_graphsafe_set_state_rejects_export_mode_generator(self):
    local_gen = torch.Generator(device="tpu")
    local_gen.manual_seed(1234)
    alias_gen = local_gen.graphsafe_get_state()
    state_before = local_gen.get_state()
    placeholder_gen = (
        _device_ops_backend.make_export_mode_placeholder_generator(
            local_gen.device.index
        )
    )
    with et.assert_raises_message(
        RuntimeError,
        tpu="""graphsafe_set_state(): cannot set an eager TPU generator to an export-mode generator state""",
    ):
      local_gen.graphsafe_set_state(placeholder_gen)
    self.assertTrue(torch.equal(local_gen.get_state(), state_before))
    self.assertTrue(torch.equal(alias_gen.get_state(), state_before))

  @parameterized.named_parameters(
      ("zero_bytes", 0, 0),
      ("truncated_bytes", 8, 0),
      ("offset_exceeds_storage", 16, 8),
  )
  @et.why_tpu_only(
      "CUDA generator set_state() omits backing storage bounds validation."
  )
  def test_generator_set_state_storage_out_of_bounds(
      self, resized_nbytes: int, offset: int
  ):
    gen = torch.Generator(device="tpu")
    state_before = gen.get_state()
    bad_state = torch.zeros(32, dtype=torch.uint8)[offset : offset + 16]
    bad_state.untyped_storage().resize_(resized_nbytes)

    with et.assert_raises_message(
        RuntimeError,
        tpu=f"""set_state(): expected rng state storage to hold at least 16 bytes at offset {offset}, got {resized_nbytes} bytes""",
    ):
      gen.set_state(bad_state)
    self.assertTrue(torch.equal(gen.get_state(), state_before))

  @et.why_tpu_only("TorchTPU specific eager mode")
  def test_record_event_during_fx_trace(self):
    with et.assert_raises_message(
        RuntimeError,
        tpu="""cannot record EventSnapshot during an FX trace""",
    ):
      with execution_mode.set_eager_mode(EagerMode._INTERNAL_COMPILE_FX_GRAPH):
        _ = torch.Event(device="tpu").record()

  @et.why_tpu_only("TorchTPU specific eager mode")
  def test_data_dependent_op_during_fx_trace(self):
    x = torch.arange(4, device="tpu")
    mask = torch.tensor(
        [True, False, True, False], dtype=torch.bool, device="tpu"
    )
    with et.assert_raises_message(
        RuntimeError,
        tpu="""masked_select(): cannot materialize a tensor during a stream-isolated copy, materialization requires an active stream""",
    ):
      with execution_mode.set_eager_mode(EagerMode._INTERNAL_COMPILE_FX_GRAPH):
        _ = torch.masked_select(x, mask)

  @et.why_tpu_only(
      "PyTorch CUDA nll_loss_forward does not validate integer reduction"
      " values."
  )
  def test_nll_loss_invalid_integer_reduction(self):
    t = torch.ones(3, 5, device=et.device(), dtype=torch.float32)
    target = torch.tensor([1, 0, 4], device=et.device(), dtype=torch.long)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""nll_loss_nd(): expected reduction to be one of ['none', 'mean', 'sum'], got 3""",
    ):
      torch.ops.aten.nll_loss_nd(t, target, None, 3, -100)

  @et.why_tpu_only("torch.tpu.allow_excess_precision is TPU-specific.")
  def test_allow_excess_precision_after_compilation(self):
    # Run an op to initialize the TPU device and compilation context.
    _ = torch.ones(1, device=et.device())
    current = torch.tpu.allow_excess_precision
    # Setting to the same value is a no-op and succeeds.
    torch.tpu.allow_excess_precision = current
    # Changing to a different value raises RuntimeError.
    with et.assert_raises_message(
        RuntimeError,
        tpu="""_set_allow_excess_precision(): cannot change allow_excess_precision after XLA compilation has already started""",
    ):
      torch.tpu.allow_excess_precision = not current

  @et.why_tpu_only("TPU fallback mechanism when CPU fallback is disabled.")
  def test_unimplemented_op_cpu_fallback_disabled(self):
    """Tests that missing ops raise RuntimeError when CPU fallback is disabled."""
    x = torch.randn(2, 2, device=et.device())
    orig = execution_mode.enable_cpu_fallback
    try:
      execution_mode.enable_cpu_fallback = False
      with et.assert_raises_message(
          RuntimeError,
          tpu="""operator 'aten::linalg_matrix_exp' is not implemented for TPU. Please file a feature request""",
      ):
        torch.ops.aten.matrix_exp(x)
    finally:
      execution_mode.enable_cpu_fallback = orig

  @et.why_tpu_only(
      "TPU _sparse_dense_matmul Meta kernel embedding_table 2D shape check."
  )
  def test_sparse_dense_matmul_embedding_table_not_2d(self):
    """Tests that _sparse_dense_matmul validates embedding_table dimension."""
    row_pointers = torch.empty(2, dtype=torch.int32, device="meta")
    embedding_ids = torch.empty(2, dtype=torch.int32, device="meta")
    sample_ids = torch.empty(2, dtype=torch.int32, device="meta")
    gains = torch.empty(2, dtype=torch.float32, device="meta")
    embedding_table = torch.empty(16, dtype=torch.float32, device="meta")
    with et.assert_raises_message(
        RuntimeError,
        # No "_sparse_dense_matmul(): " prefix because the device is "meta".
        tpu="""expected embedding_table to be a 2D tensor, got a 1D tensor of shape [16]""",
    ):
      torch.ops.tpu._sparse_dense_matmul(
          row_pointers,
          embedding_ids,
          sample_ids,
          gains,
          embedding_table,
          16,
          16,
          16,
      )

  @et.why_tpu_only(
      "CUDA nonzero.out omits assert_no_overlap(out, self) and silently"
      " produces garbage, whereas CPU and TPU enforce it."
  )
  def test_nonzero_out_input_memory_overlap(self):
    t = torch.tensor([[1, 0], [0, 2]], device=et.device(), dtype=torch.int64)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""unsupported operation: some elements of the input tensor and the written-to tensor refer to a single memory location. Please clone() the tensor before performing the operation.""",
    ):
      torch.nonzero(t, out=t)

  @et.why_tpu_only(
      "CUDA nonzero_static.out omits assert_no_overlap(out, self) and silently"
      " produces garbage, whereas CPU and TPU enforce it."
  )
  def test_nonzero_static_out_input_memory_overlap(self):
    t = torch.tensor([[1, 0], [0, 2]], device=et.device(), dtype=torch.int64)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""unsupported operation: some elements of the input tensor and the written-to tensor refer to a single memory location. Please clone() the tensor before performing the operation.""",
    ):
      torch.nonzero_static(t, size=2, out=t)

  @et.why_tpu_only(
      "CUDA masked_select.out expands broadcast inputs before index_out,"
      " missing overlap on broadcasted self or mask, whereas CPU and TPU"
      " check before broadcasting."
  )
  def test_masked_select_out_broadcast_memory_overlap(self):
    t = torch.tensor([2.0], device=et.device())
    mask = torch.tensor([True, False, True, False], device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""unsupported operation: some elements of the input tensor and the written-to tensor refer to a single memory location. Please clone() the tensor before performing the operation.""",
    ):
      torch.masked_select(t, mask, out=t)

    t_bool = torch.tensor([True, False, True, True], device=et.device())
    mask_scalar = torch.tensor([True], device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""unsupported operation: some elements of the input tensor and the written-to tensor refer to a single memory location. Please clone() the tensor before performing the operation.""",
    ):
      torch.masked_select(t_bool, mask_scalar, out=mask_scalar)

  @et.why_tpu_only(
      "Tensor repeats validates output_size against the host-synchronized sum"
      " of repeats synchronously on TPU."
  )
  def test_repeat_interleave_single_element_tensor_invalid_output_size(self):
    for repeats_val in ([2], [1, 2, 3]):
      repeats = torch.tensor(repeats_val, device=et.device())
      for requires_grad in (False, True):
        with self.subTest(repeats=repeats_val, requires_grad=requires_grad):
          t = torch.tensor(
              [1.0, 2.0, 3.0], device=et.device(), requires_grad=requires_grad
          )
          with et.assert_raises_message(
              RuntimeError,
              tpu="""repeat_interleave(): expected output_size to equal 6, got 9""",
          ):
            torch.repeat_interleave(t, repeats, dim=0, output_size=9)

    repeats_only = torch.tensor([1, 2, 3], device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""repeat_interleave(): expected output_size to equal 6, got 9""",
    ):
      torch.repeat_interleave(repeats_only, output_size=9)

  @et.why_tpu_only(
      "Single-element tensor repeats under torch.compile validates output_size"
      " in TryExtractScalarRepeatCount before decomposing."
  )
  def test_repeat_interleave_compiled_single_element_tensor_negative_output_size(
      self,
  ):
    with torch._subclasses.fake_tensor.FakeTensorMode():
      fake_t = torch.empty(2, device=et.device())
      fake_repeats = torch.empty(1, dtype=torch.int64, device=et.device())
      with et.assert_raises_message(
          RuntimeError,
          tpu="""repeat_interleave(): expected output_size to be greater than or equal to zero, got -1""",
      ):
        torch.repeat_interleave(fake_t, fake_repeats, dim=0, output_size=-1)

    @torch.compile(backend="tpu", fullgraph=True)
    def fn(x, r):
      return torch.repeat_interleave(x, r, dim=0, output_size=-1)

    t = torch.tensor([1.0, 2.0], device=et.device())
    repeats = torch.tensor([1], device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu=re.compile(
            r".*repeat_interleave\(\): expected output_size to be greater than"
            r" or equal to zero, got -1.*",
            re.DOTALL,
        ),
    ):
      fn(t, repeats)

  @et.why_tpu_only(
      "TPU guards update_from against INT64_MAX overflow and validates dtype on"
      " empty tensors in random_()."
  )
  def test_random_from_overflow_and_empty_unsupported_dtype(self):
    t = torch.ones(5, dtype=torch.float32, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""random_(): expected 'from' casted to dtype to be less than or equal to 'to_inc' casted to dtype, got from=9223372036854775807 > to_inc=16777216""",
    ):
      t.random_(2**63 - 1, None)

    with et.assert_raises_message(
        RuntimeError,
        tpu="""random_(): expected 'from' casted to dtype to be less than or equal to 'to_inc' casted to dtype, got from=9223372036854775308 > to_inc=16777216""",
    ):
      t.random_(2**63 - 500, None)

    with et.assert_raises_message(
        RuntimeError,
        tpu="""random_(): expected 'from' casted to dtype to be less than 'to' casted to dtype, got from=9223372036854775807 >= to=9223371487098961920""",
    ):
      t.random_(2**63 - 1000, 2**63 - 1)

    with et.assert_raises_message(
        RuntimeError,
        tpu="""random_(): expected 'from' casted to dtype to be less than 'to' casted to dtype, got from=9223372036854775807 >= to=9223371761976868864""",
    ):
      t.random_(2**63 - 2**39 + 1, 2**63 - 2**38)

    empty_complex = torch.empty(0, dtype=torch.complex64, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""random_(): expected the input dtype to be integral, floating point, or bool, got complex64""",
    ):
      empty_complex.random_()

  @parameterized.named_parameters(
      ("negative_p", -0.5),
      ("p_greater_than_one", 1.5),
  )
  @et.why_tpu_only(
      "Testing TPU Meta _fused_dropout probability range validation."
  )
  def test_fused_dropout_meta_invalid_p(self, p: float):
    with fake_tensor.FakeTensorMode():
      x = torch.empty((2, 3), device=et.device(), dtype=torch.float32)
      with et.assert_raises_message(
          RuntimeError,
          tpu=f"""fused_dropout(): expected p to be in the range [0, 1], got {p}""",
      ):
        torch.ops.aten._fused_dropout(x, p=p)

  @parameterized.named_parameters(
      ("int32", torch.int32, "int32"),
      ("bool", torch.bool, "bool"),
      ("float8_e4m3fn", torch.float8_e4m3fn, "float8_e4m3fn"),
  )
  @et.why_tpu_only(
      "Testing TPU Meta _fused_dropout unsupported input dtype validation."
  )
  def test_fused_dropout_meta_unsupported_dtype(
      self, dtype: torch.dtype, expected_dtype: str
  ):
    with fake_tensor.FakeTensorMode():
      x = torch.empty((2, 3), device=et.device(), dtype=dtype)
      with et.assert_raises_message(
          RuntimeError,
          tpu=f"""fused_dropout(): expected input to be floating point or complex, got {expected_dtype}""",
      ):
        torch.ops.aten._fused_dropout(x, p=0.5)

  @parameterized.named_parameters(
      ("p_zero", (2, 3), 0.0),
      ("p_one", (2, 3), 1.0),
      ("empty", (0, 3), 0.5),
  )
  @et.why_tpu_only(
      "Testing TPU _fused_dropout generator device validation before"
      " short-circuit returns."
  )
  def test_fused_dropout_wrong_device_generator_short_circuits(
      self, shape: tuple[int, ...], p: float
  ):
    x = torch.empty(shape, device=et.device(), dtype=torch.float32)
    cpu_gen = torch.Generator(device="cpu")
    with et.assert_raises_message(
        RuntimeError,
        tpu="""Expected a 'tpu' device type for generator but found 'cpu'""",
    ):
      torch.ops.aten._fused_dropout(x, p=p, generator=cpu_gen)

  @et.why_tpu_only("PyTorch CUDA _cdist_backward does not validate negative p.")
  def test_cdist_backward_negative_p(self):
    grad = torch.ones(2, 2, device=et.device())
    x1 = torch.ones(2, 2, device=et.device())
    x2 = torch.ones(2, 2, device=et.device())
    cdist = torch.ones(2, 2, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""cdist_backward(): expected p to be >= 0, got -1""",
    ):
      torch.ops.aten._cdist_backward(grad, x1, x2, -1.0, cdist)

  @et.why_tpu_only("batch_transfer is a TPU-specific internal DMA API.")
  def test_batch_transfer_d2h_mismatched_lengths(self):
    tpu_t = torch.ones(4, dtype=torch.float32, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""batch_transfer_d2h(): expected src_arrs and dst_arrs to have the same length, got 1 vs 0""",
    ):
      batch_transfer.batch_transfer_d2h([tpu_t], [])

  @et.why_tpu_only("batch_transfer is a TPU-specific internal DMA API.")
  def test_batch_transfer_h2d_mismatched_lengths(self):
    cpu_t = torch.ones(4, dtype=torch.float32)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""batch_transfer_h2d(): expected src_arrs and dst_arrs to have the same length, got 1 vs 0""",
    ):
      batch_transfer.batch_transfer_h2d([cpu_t], [])

  @et.why_tpu_only("batch_transfer is a TPU-specific internal DMA API.")
  def test_batch_transfer_d2h_partial_spec_mismatch(self):
    tpu_t = torch.ones((2, 128, 128), dtype=torch.float32, device=et.device())
    cpu_t = torch.empty((2, 128, 128), dtype=torch.float32, pin_memory=True)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""batch_transfer_d2h(): expected src_offsets_major_dim, dst_offsets_major_dim, and copy_sizes_major_dim to have the same size, got 1, 1, and 0""",
    ):
      batch_transfer.batch_transfer_d2h(
          [tpu_t],
          [cpu_t],
          src_offsets_major_dim=[0],
          dst_offsets_major_dim=[0],
          copy_sizes_major_dim=[],
      )

  @et.why_tpu_only("batch_transfer is a TPU-specific internal DMA API.")
  def test_batch_transfer_d2h_src_not_tpu(self):
    cpu_src = torch.ones(4, dtype=torch.float32)
    cpu_dst = torch.empty(4096 * 2, dtype=torch.float32, pin_memory=True)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""batch_transfer_d2h(): expected TPU tensor, got CPU""",
    ):
      batch_transfer.batch_transfer_d2h([cpu_src], [cpu_dst])

  @et.why_tpu_only("batch_transfer is a TPU-specific internal DMA API.")
  def test_batch_transfer_d2h_dst_not_cpu(self):
    tpu_src = torch.ones(4, dtype=torch.float32, device=et.device())
    tpu_dst = torch.empty(4096 * 2, dtype=torch.float32, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""batch_transfer_d2h(): expected destination to be on CPU, got TPU""",
    ):
      batch_transfer.batch_transfer_d2h([tpu_src], [tpu_dst])

  @et.why_tpu_only("batch_transfer is a TPU-specific internal DMA API.")
  def test_batch_transfer_d2h_partial_rank_lt_3(self):
    tpu_t = torch.ones((8, 128), dtype=torch.float32, device=et.device())
    cpu_t = torch.empty((8, 128), dtype=torch.float32, pin_memory=True)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""batch_transfer_d2h(): expected tensor to have at least 3 dimensions for partial copies, got 2 (shape [8, 128])""",
    ):
      batch_transfer.batch_transfer_d2h(
          [tpu_t],
          [cpu_t],
          src_offsets_major_dim=[0],
          dst_offsets_major_dim=[0],
          copy_sizes_major_dim=[1],
      )

  @et.why_tpu_only("batch_transfer is a TPU-specific internal DMA API.")
  def test_batch_transfer_d2h_partial_unaligned_stride(self):
    tpu_t = torch.ones((4, 4, 4), dtype=torch.float32, device=et.device())
    cpu_t = torch.empty((4, 4, 4), dtype=torch.float32, pin_memory=True)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""batch_transfer_d2h(): expected the product of non-major dimensions in bytes to be a multiple of tile size (4096 bytes) for partial copies, got shape [4, 4, 4] whose non-major dimensions [4, 4] total 64 bytes""",
    ):
      batch_transfer.batch_transfer_d2h(
          [tpu_t],
          [cpu_t],
          src_offsets_major_dim=[0],
          dst_offsets_major_dim=[0],
          copy_sizes_major_dim=[1],
      )

  @et.why_tpu_only("batch_transfer is a TPU-specific internal DMA API.")
  def test_batch_transfer_d2h_mismatched_shapes_in_batch(self):
    tpu_t1 = torch.ones((128, 128), dtype=torch.float32, device=et.device())
    tpu_t2 = torch.ones((128, 256), dtype=torch.float32, device=et.device())
    cpu_t1 = torch.empty((128, 128), dtype=torch.float32, pin_memory=True)
    cpu_t2 = torch.empty((128, 256), dtype=torch.float32, pin_memory=True)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""batch_transfer_d2h(): expected tensor at index 1 to have shape [128, 128], dtype float32, and on-device layout {1,0:T(8,128)}, got shape [128, 256], dtype float32, and on-device layout {1,0:T(8,128)}""",
    ):
      batch_transfer.batch_transfer_d2h([tpu_t1, tpu_t2], [cpu_t1, cpu_t2])

  @et.why_tpu_only("batch_transfer is a TPU-specific internal DMA API.")
  def test_batch_transfer_d2h_mismatched_layouts_in_batch(self):
    t = torch.ones((128, 128), dtype=torch.float32)
    tpu_t1 = t.to(et.device())
    alt_layout = torch.tpu.TpuLayout(minor_to_major=[0, 1], tiles=[[8, 128]])
    with torch.tpu.LayoutContext(alt_layout):
      tpu_t2 = t.to(et.device())
    cpu_t1 = torch.empty((128, 128), dtype=torch.float32, pin_memory=True)
    cpu_t2 = torch.empty((128, 128), dtype=torch.float32, pin_memory=True)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""batch_transfer_d2h(): expected tensor at index 1 to have shape [128, 128], dtype float32, and on-device layout {1,0:T(8,128)}, got shape [128, 128], dtype float32, and on-device layout {0,1:T(8,128)}""",
    ):
      batch_transfer.batch_transfer_d2h([tpu_t1, tpu_t2], [cpu_t1, cpu_t2])

  @et.why_tpu_only("batch_transfer is a TPU-specific internal DMA API.")
  def test_batch_transfer_d2h_dst_buffer_too_small(self):
    tpu_t = torch.ones(4, dtype=torch.float32, device=et.device())
    cpu_t = torch.empty(4, dtype=torch.float32, pin_memory=True)
    # Padded PJRT raw buffer size varies by TPU generation (e.g. 512 vs 4096 bytes).
    with et.assert_raises_message(
        RuntimeError,
        tpu=re.compile(
            r"batch_transfer_d2h\(\): expected destination buffer size to be at"
            r" least \d+ bytes for raw copy, got 16 bytes"
        ),
    ):
      batch_transfer.batch_transfer_d2h([tpu_t], [cpu_t])

  @et.why_tpu_only("batch_transfer is a TPU-specific internal DMA API.")
  def test_batch_transfer_d2h_partial_src_out_of_bounds(self):
    tpu_t = torch.ones((8, 128, 128), dtype=torch.float32, device=et.device())
    cpu_t = torch.empty((4, 128, 128), dtype=torch.float32, pin_memory=True)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""batch_transfer_d2h(): expected copy end offset to be <= source buffer size (524288 bytes), got 655360 bytes (offset 393216, size 262144)""",
    ):
      batch_transfer.batch_transfer_d2h(
          [tpu_t],
          [cpu_t],
          src_offsets_major_dim=[6],
          dst_offsets_major_dim=[0],
          copy_sizes_major_dim=[4],
      )

  @et.why_tpu_only("batch_transfer is a TPU-specific internal DMA API.")
  def test_batch_transfer_d2h_partial_dst_out_of_bounds(self):
    tpu_t = torch.ones((8, 128, 128), dtype=torch.float32, device=et.device())
    cpu_t = torch.empty((2, 128, 128), dtype=torch.float32, pin_memory=True)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""batch_transfer_d2h(): expected copy end offset to be <= destination buffer size (131072 bytes), got 196608 bytes (offset 65536, size 131072)""",
    ):
      batch_transfer.batch_transfer_d2h(
          [tpu_t],
          [cpu_t],
          src_offsets_major_dim=[0],
          dst_offsets_major_dim=[1],
          copy_sizes_major_dim=[2],
      )

  @parameterized.named_parameters(
      (
          "non_contiguous_transpose",
          lambda: torch.ones(
              (8, 4), dtype=torch.float32, device=et.device()
          ).t(),
          "non-contiguous tensor, view shape [4, 8] != base shape [8, 4]",
      ),
      (
          "sliced_storage_offset",
          lambda: torch.ones(20, dtype=torch.float32, device=et.device())[2:12],
          "storage_offset 2, view shape [10] != base shape [20]",
      ),
      (
          "view_dtype_mismatch",
          lambda: (
              torch.ones((4, 8), dtype=torch.float32, device=et.device()).view(
                  torch.int32
              )
          ),
          "view dtype int32 != base dtype float32",
      ),
  )
  @et.why_tpu_only("batch_transfer is a TPU-specific internal DMA API.")
  def test_batch_transfer_h2d_non_contiguous_dst(
      self,
      make_dst: Callable[[], torch.Tensor],
      expected_detail: str,
  ):
    cpu_t = torch.ones((4, 8), dtype=torch.float32, pin_memory=True)
    tpu_t = make_dst()
    with et.assert_raises_message(
        RuntimeError,
        tpu=f"""batch_transfer_h2d(): expected destination TPU tensor to be a contiguous base tensor (non-base views are not supported), got {expected_detail}""",
    ):
      batch_transfer.batch_transfer_h2d([cpu_t], [tpu_t])

  @et.why_tpu_only("batch_transfer is a TPU-specific internal DMA API.")
  def test_batch_transfer_h2d_partial_rank_lt_3(self):
    cpu_t = torch.ones((8, 128), dtype=torch.float32, pin_memory=True)
    tpu_t = torch.empty((8, 128), dtype=torch.float32, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""batch_transfer_h2d(): expected tensor to have at least 3 dimensions for partial copies, got 2 (shape [8, 128])""",
    ):
      batch_transfer.batch_transfer_h2d(
          [cpu_t],
          [tpu_t],
          src_offsets_major_dim=[0],
          dst_offsets_major_dim=[0],
          copy_sizes_major_dim=[1],
      )

  @et.why_tpu_only("batch_transfer is a TPU-specific internal DMA API.")
  def test_batch_transfer_h2d_partial_unaligned_stride(self):
    cpu_t = torch.ones((4, 4, 4), dtype=torch.float32, pin_memory=True)
    tpu_t = torch.empty((4, 4, 4), dtype=torch.float32, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""batch_transfer_h2d(): expected the product of non-major dimensions in bytes to be a multiple of tile size (4096 bytes) for partial copies, got shape [4, 4, 4] whose non-major dimensions [4, 4] total 64 bytes""",
    ):
      batch_transfer.batch_transfer_h2d(
          [cpu_t],
          [tpu_t],
          src_offsets_major_dim=[0],
          dst_offsets_major_dim=[0],
          copy_sizes_major_dim=[1],
      )

  @et.why_tpu_only("batch_transfer is a TPU-specific internal DMA API.")
  def test_batch_transfer_h2d_src_not_cpu(self):
    tpu_src = torch.ones(4, dtype=torch.float32, device=et.device())
    tpu_dst = torch.empty(4, dtype=torch.float32, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""batch_transfer_h2d(): expected source to be on CPU, got TPU""",
    ):
      batch_transfer.batch_transfer_h2d([tpu_src], [tpu_dst])

  @et.why_tpu_only("batch_transfer is a TPU-specific internal DMA API.")
  def test_batch_transfer_h2d_mismatched_shapes_in_batch(self):
    cpu_t1 = torch.empty((128, 128), dtype=torch.float32, pin_memory=True)
    cpu_t2 = torch.empty((128, 256), dtype=torch.float32, pin_memory=True)
    tpu_t1 = torch.empty((128, 128), dtype=torch.float32, device=et.device())
    tpu_t2 = torch.empty((128, 256), dtype=torch.float32, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""batch_transfer_h2d(): expected tensor at index 1 to have shape [128, 128], dtype float32, and on-device layout {1,0:T(8,128)}, got shape [128, 256], dtype float32, and on-device layout {1,0:T(8,128)}""",
    ):
      batch_transfer.batch_transfer_h2d([cpu_t1, cpu_t2], [tpu_t1, tpu_t2])

  @et.why_tpu_only("batch_transfer is a TPU-specific internal DMA API.")
  def test_batch_transfer_h2d_mismatched_layouts_in_batch(self):
    t = torch.ones((128, 128), dtype=torch.float32)
    tpu_t1 = t.to(et.device())
    alt_layout = torch.tpu.TpuLayout(minor_to_major=[0, 1], tiles=[[8, 128]])
    with torch.tpu.LayoutContext(alt_layout):
      tpu_t2 = t.to(et.device())
    cpu_t1 = torch.empty((128, 128), dtype=torch.float32, pin_memory=True)
    cpu_t2 = torch.empty((128, 128), dtype=torch.float32, pin_memory=True)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""batch_transfer_h2d(): expected tensor at index 1 to have shape [128, 128], dtype float32, and on-device layout {1,0:T(8,128)}, got shape [128, 128], dtype float32, and on-device layout {0,1:T(8,128)}""",
    ):
      batch_transfer.batch_transfer_h2d([cpu_t1, cpu_t2], [tpu_t1, tpu_t2])

  @et.why_tpu_only("batch_transfer is a TPU-specific internal DMA API.")
  def test_batch_transfer_h2d_src_buffer_too_small(self):
    cpu_t = torch.ones(4, dtype=torch.float32, pin_memory=True)
    tpu_t = torch.empty(4, dtype=torch.float32, device=et.device())
    # Padded PJRT raw buffer size varies by TPU generation (e.g. 512 vs 4096 bytes).
    with et.assert_raises_message(
        RuntimeError,
        tpu=re.compile(
            r"batch_transfer_h2d\(\): expected source buffer size to be at"
            r" least \d+ bytes for raw copy, got 16 bytes"
        ),
    ):
      batch_transfer.batch_transfer_h2d([cpu_t], [tpu_t])

  @et.why_tpu_only("batch_transfer is a TPU-specific internal DMA API.")
  def test_batch_transfer_h2d_partial_src_out_of_bounds(self):
    cpu_t = torch.ones((2, 128, 128), dtype=torch.float32, pin_memory=True)
    tpu_t = torch.empty((8, 128, 128), dtype=torch.float32, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""batch_transfer_h2d(): expected copy end offset to be <= source buffer size (131072 bytes), got 196608 bytes (offset 65536, size 131072)""",
    ):
      batch_transfer.batch_transfer_h2d(
          [cpu_t],
          [tpu_t],
          src_offsets_major_dim=[1],
          dst_offsets_major_dim=[0],
          copy_sizes_major_dim=[2],
      )

  @et.why_tpu_only("batch_transfer is a TPU-specific internal DMA API.")
  def test_batch_transfer_h2d_partial_dst_out_of_bounds(self):
    cpu_t = torch.ones((4, 128, 128), dtype=torch.float32, pin_memory=True)
    tpu_t = torch.empty((8, 128, 128), dtype=torch.float32, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""batch_transfer_h2d(): expected copy end offset to be <= destination buffer size (524288 bytes), got 655360 bytes (offset 393216, size 262144)""",
    ):
      batch_transfer.batch_transfer_h2d(
          [cpu_t],
          [tpu_t],
          src_offsets_major_dim=[0],
          dst_offsets_major_dim=[6],
          copy_sizes_major_dim=[4],
      )

  @parameterized.named_parameters(
      dict(
          testcase_name="excess_windows",
          grad_shape=(5, 2),
          input_sizes=[4],
          size=2,
          step=1,
          tpu_msg="""unfold_backward(): expected grad_in shape [3, 2], got [5, 2]""",
      ),
      dict(
          testcase_name="size_too_large_overlapping",
          grad_shape=(1, 5),
          input_sizes=[4],
          size=5,
          step=1,
          tpu_msg="""unfold_backward(): expected size <= dimension size (4), got 5""",
      ),
  )
  @et.why_tpu_only(
      "CUDA's overlapping unfold_backward kernel (step < size) does not"
      " validate canonical unfolded grad_in shape or size <= max_size,"
      " whereas TorchTPU validates them before lowering to StableHLO."
  )
  def test_unfold_backward_overlapping_validation(
      self, grad_shape, input_sizes, size, step, tpu_msg
  ):
    """Unfold backward rejects invalid overlapping shapes/sizes cleanly."""
    grad_in = torch.ones(grad_shape, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu=tpu_msg,
    ):
      torch.ops.aten.unfold_backward(grad_in, input_sizes, 0, size, step)

  @et.why_tpu_only(
      "PyTorch CUDA allows cross-device copy_() between CPU and CUDA tensors in"
      " select_scatter."
  )
  def test_select_scatter_mixed_device_errors(self):
    self_empty_tpu = torch.empty(0, 3, dtype=torch.float32, device=et.device())
    src_empty_cpu = torch.empty(0, dtype=torch.float32, device="cpu")
    with et.assert_raises_message(
        RuntimeError,
        tpu="""select_scatter(): expected src to be on tpu, got cpu""",
    ):
      torch.select_scatter(self_empty_tpu, src_empty_cpu, dim=1, index=0)

    self_empty_cpu = torch.empty(0, 3, dtype=torch.float32, device="cpu")
    src_empty_tpu = torch.empty(0, dtype=torch.float32, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""select_scatter(): expected self to be on tpu, got cpu""",
    ):
      torch.select_scatter(self_empty_cpu, src_empty_tpu, dim=1, index=0)

  @et.why_tpu_only(
      "PyTorch CUDA allows cross-device copy_() between CPU and CUDA tensors in"
      " slice_scatter."
  )
  def test_slice_scatter_mixed_device_errors(self):
    self_tpu = torch.zeros(4, 3, dtype=torch.float32, device=et.device())
    src_empty_slice_cpu = torch.zeros(0, 3, dtype=torch.float32, device="cpu")
    with et.assert_raises_message(
        RuntimeError,
        tpu="""slice_scatter(): expected src to be on tpu, got cpu""",
    ):
      torch.slice_scatter(
          self_tpu, src_empty_slice_cpu, dim=0, start=2, end=2, step=1
      )

    self_empty_cpu = torch.zeros(0, 3, dtype=torch.float32, device="cpu")
    src_empty_tpu = torch.zeros(0, 2, dtype=torch.float32, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""slice_scatter(): expected self to be on tpu, got cpu""",
    ):
      torch.slice_scatter(
          self_empty_cpu, src_empty_tpu, dim=1, start=0, end=2, step=1
      )

  @et.why_tpu_only("Bounded dynamism is TPU-specific.")
  def test_slice_scatter_dynamic_src_strided_unsupported(self):
    with execution_mode.set_eager_mode(EagerMode.DEFER_AND_FUSE):
      self_tpu = torch.zeros(10, 3, dtype=torch.float32, device=et.device())
      src_tpu = torch.ones(4, 3, dtype=torch.float32, device=et.device())
      dynamism.mark_dynamic(src_tpu, 0, 2, 8)
      with et.assert_raises_message(
          NotImplementedError,
          tpu="""slice_scatter(): dynamic slice dimension 0 with step > 1 is not supported""",
      ):
        torch.slice_scatter(
            self_tpu, src_tpu, dim=0, start=0, end=8, step=2
        ).cpu()

      self_dyn = torch.zeros(10, 3, dtype=torch.float32, device=et.device())
      src_static = torch.ones(2, 3, dtype=torch.float32, device=et.device())
      dynamism.mark_dynamic(self_dyn, 0, 6, 12)
      with et.assert_raises_message(
          NotImplementedError,
          tpu="""slice_scatter(): dynamic slice dimension 0 with negative start and step > 1 is not supported""",
      ):
        torch.slice_scatter(
            self_dyn, src_static, dim=0, start=-4, end=None, step=2
        ).cpu()

  @parameterized.named_parameters(
      ("linspace", "linspace"),
      ("logspace", "logspace"),
  )
  @et.why_tpu_only(
      "TorchTPU expands packed float4_e2m1fn_x2 dimensions by 2 on device and"
      " rejects int64 overflow in SafeMultiply, whereas CUDA does not pack"
      " device dimensions by 2x."
  )
  def test_range_float4_zero_sized_out_packed_dim_overflow(self, op_name):
    out = (
        torch.empty((0,), dtype=torch.uint8, device=et.device())
        .view(torch.float4_e2m1fn_x2)
        .as_strided((0, 5_000_000_000_000_000_000), (1, 1))
    )
    with et.assert_raises_message(
        RuntimeError,
        tpu=f"""{op_name}(): product of 5000000000000000000 and 2 overflows as int64""",
    ):
      if op_name == "logspace":
        torch.logspace(0, 1, steps=0, out=out)
      else:
        torch.linspace(0, 1, steps=0, out=out)


class PyBindErrorUtilsErrorsTest(et.TpuOnlyErrorTestBase):

  @et.why_tpu_only("Testing PyBind error translation on TPU.")
  def test_free_function_translation(self):
    # kInvalidArgument should translate to RuntimeError (c10::Error)
    # And the message should contain the calling API prefix:
    # "throw_tterror_in_free_function():"
    with et.assert_raises_message(
        RuntimeError,
        tpu="""throw_tterror_in_free_function(): throwing invalid argument""",
    ):
      tt_testing.throw_tterror_in_free_function()

  @et.why_tpu_only("Testing PyBind error translation on TPU.")
  def test_index_error_translation(self):
    # kPythonIndexError should translate to IndexError (c10::IndexError)
    with et.assert_raises_message(
        IndexError,
        tpu="""throw_tterror_index_error(): throwing index error""",
    ):
      tt_testing.throw_tterror_index_error()

  @et.why_tpu_only("Testing PyBind error translation on TPU.")
  def test_class_method_translation(self):
    # custom name "TestErrorClass.throw_tterror_in_member_function" should be
    # prepended
    obj = tt_testing.TestErrorClass()

    with et.assert_raises_message(
        RuntimeError,
        tpu="""TestErrorClass.throw_tterror_in_member_function(): class throwing invalid argument""",
    ):
      obj.throw_tterror_in_member_function()

  @et.why_tpu_only("Pallas mesh validation is TPU-specific.")
  def test_pallas_mesh_invariants_errors(self):
    with mock.patch.object(
        dist, "is_initialized", return_value=True
    ), mock.patch.object(dist, "get_world_size", return_value=8):
      # Non-spanning mesh (volume 4 != process group size 8)
      with et.assert_raises_message(
          ValueError,
          tpu=re.compile(
              r".*Pallas mesh shape \(4,\) product \(4\) must match the"
              r" process group size \(8\)\..*",
              re.DOTALL,
          ),
      ):
        torch.tpu.pallas.get_pallas_mesh(axis_names=("rank",), mesh_shape=(4,))

      # Non-spanning multi-dimensional mesh (2 * 2 != process group size 8)
      with et.assert_raises_message(
          ValueError,
          tpu=re.compile(
              r".*Pallas mesh shape \(2, 2\) product \(4\) must match the"
              r" process group size \(8\)\..*",
              re.DOTALL,
          ),
      ):
        torch.tpu.pallas.get_pallas_mesh(
            axis_names=("dp", "tp"), mesh_shape=(2, 2)
        )

      # Kernel mesh smaller than world_size (a subgroup mesh) is accepted.
      # Only `mesh.size` and `mesh.devices.flat` are read by the validation, so
      # a mock avoids initializing a JAX backend.
      subgroup_kernel_mesh = mock.MagicMock(size=4)
      pallas.pallas._validate_pallas_mesh_size(mesh=subgroup_kernel_mesh)  # pylint: disable=protected-access
      pallas.custom_jax_kernel(lambda x: x, mesh=subgroup_kernel_mesh)

      # Subgroup process group (size < world_size) is accepted, and the mesh
      # spans the subgroup's devices.
      subgroup = mock.MagicMock(spec=dist.ProcessGroup)
      with mock.patch.object(
          dist,
          "get_world_size",
          side_effect=lambda pg=None: 4 if pg is subgroup else 8,
      ):
        subgroup_mesh = torch.tpu.pallas.get_pallas_mesh(
            axis_names=("rank",), process_group=subgroup
        )
        self.assertEqual(subgroup_mesh.axis_names, ("rank",))
        self.assertEqual(len(subgroup_mesh.devices.flat), 4)

      # Custom process group with size == world_size is accepted
      custom_pg = mock.MagicMock(spec=dist.ProcessGroup)
      custom_mesh = torch.tpu.pallas.get_pallas_mesh(
          axis_names=("rank",), process_group=custom_pg
      )
      self.assertEqual(custom_mesh.axis_names, ("rank",))
      self.assertEqual(len(custom_mesh.devices.flat), 8)

      # Missing mesh_shape for multi-dimensional mesh
      with et.assert_raises_message(
          ValueError,
          tpu=re.compile(r".*must be explicitly specified.*", re.DOTALL),
      ):
        torch.tpu.pallas.get_pallas_mesh(axis_names=("data", "model"))

      # Length mismatch between mesh_shape and axis_names
      with et.assert_raises_message(
          ValueError, tpu=re.compile(r".*does not match length.*", re.DOTALL)
      ):
        torch.tpu.pallas.get_pallas_mesh(
            axis_names=("data", "model"), mesh_shape=(2, 2, 2)
        )

    # Distributed not initialized raises RuntimeError
    with mock.patch.object(dist, "is_initialized", return_value=False):
      with et.assert_raises_message(
          RuntimeError,
          tpu=re.compile(r".*dist\.init_process_group.*", re.DOTALL),
      ):
        pallas.get_default_pallas_mesh()

    # Device attributes exception scoping
    for exc in [AttributeError("No TPU module"), RuntimeError("PJRT not init")]:
      with self.subTest(exc=type(exc).__name__):
        with mock.patch.object(
            dist, "is_initialized", return_value=True
        ), mock.patch.object(
            dist, "get_world_size", return_value=2
        ), mock.patch(
            "torch_tpu._internal.device._device_ops_backend._get_local_device_attributes",
            side_effect=exc,
        ):
          with self.assertRaises(type(exc)):
            pallas.get_default_pallas_mesh()

  @et.why_tpu_only(
      "Upstream CUDA _fused_rms_norm skips dtype validation when M == 0."
  )
  def test_rms_norm_empty_input_weight_int(self):
    x_empty = torch.empty(0, 8, dtype=torch.float32, device=et.device())
    w_int = torch.ones(8, dtype=torch.int32, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""rms_norm(): expected the weight dtype to be floating point, got int32""",
    ):
      torch.nn.functional.rms_norm(x_empty, (8,), weight=w_int, eps=1e-5)

  @et.why_tpu_only(
      "Upstream CUDA _fused_rms_norm_backward only checks rstd.numel() == M and"
      " accepts flattened 1D rstd."
  )
  def test_rms_norm_backward_rstd_wrong_rank(self):
    inp = torch.randn(2, 4, device=et.device())
    grad_out = torch.randn(2, 4, device=et.device())
    rstd_1d = torch.ones(2, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""fused_rms_norm_backward(): expected rstd to have shape [2, 1], got [2]""",
    ):
      torch.ops.aten._fused_rms_norm_backward(
          grad_out, inp, [4], rstd_1d, None, [True, False]
      )


def _tensor_too_large_for_the_device() -> torch.Tensor:
  """Returns a tensor that runs out of memory when it is materialized."""
  return torch.ones(1024, 1024, 1024, 1024, 1024, device=et.device())


def _glu_with_dynamic_split_dimension() -> torch.Tensor:
  """Returns an op result whose lowering fails when materialized."""
  x = torch.ones(2, 4, device=et.device())
  dynamism.mark_dynamic(x, 1, 2, 8)
  return torch.nn.functional.glu(x, dim=1)


class DeviceGuardErrorsTest(et.TpuOnlyErrorTestBase):
  """Tests the error types raised through torch.accelerator, Stream and Event.

  PyTorch calls the TPU device guard directly for these APIs.
  """

  @et.why_tpu_only("CUDA runs out of memory when the tensor is allocated.")
  def test_failed_event_raises_out_of_memory_error(self):
    # Deferred, so that the events are recorded before the failure is known.
    with execution_mode.set_eager_mode(EagerMode.DEFER_AND_FUSE):
      too_large = _tensor_too_large_for_the_device()
      start = torch.Event(device=et.device(), enable_timing=True)
      start.record()
      end = torch.Event(device=et.device(), enable_timing=True)
      end.record()

    # Synchronizing goes first: it waits until the failure is known.
    with self.subTest("synchronize"):
      with et.assert_raises_message(
          torch.OutOfMemoryError,
          tpu="""the TPU ran out of memory while allocating tensor float32[1024, 1024, 1024, 1024, 1024]""",
      ):
        start.synchronize()
    with self.subTest("query"):
      with et.assert_raises_message(
          torch.OutOfMemoryError,
          tpu="""the TPU ran out of memory while allocating tensor float32[1024, 1024, 1024, 1024, 1024]""",
      ):
        start.query()
    with self.subTest("elapsed_time"):
      with et.assert_raises_message(
          torch.OutOfMemoryError,
          tpu="""the TPU ran out of memory while allocating tensor float32[1024, 1024, 1024, 1024, 1024]""",
      ):
        start.elapsed_time(end)
    del too_large

  @et.why_tpu_only("Bounded dynamism is a TPU-specific feature.")
  def test_accelerator_synchronize_raises_not_implemented_error(self):
    with execution_mode.set_eager_mode(EagerMode.DEFER_AND_FUSE):
      unsupported = _glu_with_dynamic_split_dimension()

      with et.assert_raises_message(
          NotImplementedError,
          tpu="""glu(): expected dimension 1 of input to have a static size, got dynamic size""",
      ):
        torch.accelerator.synchronize()
    del unsupported

  @et.why_tpu_only("Bounded dynamism is a TPU-specific feature.")
  def test_event_record_raises_not_implemented_error(self):
    with execution_mode.set_eager_mode(EagerMode.DEFER_AND_FUSE):
      unsupported = _glu_with_dynamic_split_dimension()
      event = torch.Event(device=et.device())

      # Recording materializes the deferred ops of the stream but the error
      # is raised later, when the event is synchronized (or queried late enough)
      event.record()

      with et.assert_raises_message(
          NotImplementedError,
          tpu="""glu(): expected dimension 1 of input to have a static size, got dynamic size""",
      ):
        event.synchronize()
    del unsupported

  @et.why_tpu_only("Bounded dynamism is a TPU-specific feature.")
  def test_set_stream_raises_not_implemented_error(self):
    default_stream = torch.accelerator.current_stream()
    self.addCleanup(torch.accelerator.set_stream, default_stream)
    with execution_mode.set_eager_mode(EagerMode.DEFER_AND_FUSE):
      side_stream = torch.tpu.Stream()
      torch.accelerator.set_stream(side_stream)
      unsupported = _glu_with_dynamic_split_dimension()

      # Leaving a stream materializes its deferred ops but the error
      # is raised later, when the stream is synchronized
      torch.accelerator.set_stream(default_stream)

      with et.assert_raises_message(
          NotImplementedError,
          tpu="""glu(): expected dimension 1 of input to have a static size, got dynamic size""",
      ):
        side_stream.synchronize()
    del unsupported


# Environment variables that `distributed.set_tpu_launch_env` reads or writes,
# directly or through `torch_tpu._internal.env`.
_LAUNCH_ENV_VARS = (
    "JOB_COMPLETION_INDEX",
    "MASTER_ADDR",
    "MASTER_PORT",
    "NNODES",
    "NODE_RANK",
    "TORCH_TPU_BASE_PORT",
    "TORCH_TPU_DEVICES_PER_HOST",
    "TORCH_TPU_SLICEBUILDER_ADDRESSES",
    "TORCH_TPU_TOPOLOGY",
    "TORCH_TPU_XPROF_SESSION_ID",
    "TPU_WORKER_HOSTNAMES",
)


def _set_env_var(name: str, value: str) -> None:
  """Sets `name` to `value` in `os.environ`."""
  os.environ[name] = value


def _unset_env_var(name: str) -> None:
  """Unsets `name` in `os.environ`."""
  os.environ.pop(name, None)


@contextlib.contextmanager
def _patch_env_vars(names: Sequence[str], values: Mapping[str, str]):
  """Sets `names` in `os.environ` to their entries in `values`, or unsets them.

  Only the variables in `names` are touched, and only the ones whose value
  actually changes, so the C-level environment is mutated as little as
  possible. The original values are restored on exit.
  """

  def apply(target: Mapping[str, str | None]) -> None:
    for name, value in target.items():
      # Skip no-op writes: each putenv/unsetenv can race with getenv() on
      # libtpu threads, which is what this helper exists to avoid.
      if os.environ.get(name) == value:
        continue
      if value is None:
        _unset_env_var(name)
      else:
        _set_env_var(name, value)

  saved = {name: os.environ.get(name) for name in names}
  try:
    apply({name: values.get(name) for name in names})
    yield
  finally:
    apply(saved)


@contextlib.contextmanager
def _mock_launch_env(values: Mapping[str, str]):
  """Makes the environment look like `values` to `distributed.set_tpu_launch_env`.

  Reads through `torch_tpu._internal.env` are redirected to `values`. In
  `os.environ`, only the variables `set_tpu_launch_env` reads or writes
  directly are replaced; the rest of the process environment is left alone.
  `mock.patch.dict(os.environ, ..., clear=True)` would instead unset and re-add
  every variable on entry and exit, which races with `getenv()` on libtpu's
  background threads and can crash the process (SIGSEGV in `getenv`).
  """

  def get_str_env_once(name, default_value=None):
    return values.get(name, default_value)

  def get_int_env_once(name, default_value=None):
    return int(values[name]) if name in values else default_value

  with contextlib.ExitStack() as stack:
    stack.enter_context(_patch_env_vars(_LAUNCH_ENV_VARS, values))
    stack.enter_context(
        mock.patch.dict(env_utils._resolved_values, {}, clear=True)  # pylint: disable=protected-access
    )
    stack.enter_context(
        mock.patch.object(env, "get_str_env_once", side_effect=get_str_env_once)
    )
    stack.enter_context(
        mock.patch.object(env, "get_int_env_once", side_effect=get_int_env_once)
    )
    yield


class EnvironmentErrorsTest(et.TpuOnlyErrorTestBase):

  @et.why_tpu_only("Testing TPU distributed launcher environment validation.")
  def test_nnodes_and_worker_hostnames_mismatch_raises(self):
    with _mock_launch_env(
        {"TPU_WORKER_HOSTNAMES": "host1,host2", "JOB_COMPLETION_INDEX": "0"}
    ):
      with et.assert_raises_message(
          ValueError,
          tpu="""set_tpu_launch_env(): expected nnodes to match the number of hosts in environment variable TPU_WORKER_HOSTNAMES (2: "host1,host2"), got 1""",
      ):
        distributed.set_tpu_launch_env(nnodes=1)
      with et.assert_raises_message(
          ValueError,
          tpu="""set_tpu_launch_env(): expected nnodes to match the number of hosts in environment variable TPU_WORKER_HOSTNAMES (2: "host1,host2"), got 3""",
      ):
        distributed.set_tpu_launch_env(nnodes=3)

    with _mock_launch_env({"TPU_WORKER_HOSTNAMES": "host1"}):
      with et.assert_raises_message(
          ValueError,
          tpu="""set_tpu_launch_env(): expected nnodes to match the number of hosts in environment variable TPU_WORKER_HOSTNAMES (1: "host1"), got 2""",
      ):
        distributed.set_tpu_launch_env(nnodes=2)

  @et.why_tpu_only("Testing TPU distributed launcher environment validation.")
  def test_multihost_missing_worker_hostnames_raises(self):
    with _mock_launch_env({"JOB_COMPLETION_INDEX": "0"}):
      with et.assert_raises_message(
          ValueError,
          tpu="""set_tpu_launch_env(): expected environment variable TPU_WORKER_HOSTNAMES to be a comma-separated list of worker hostnames or IP addresses, got it as unset""",
      ):
        distributed.set_tpu_launch_env(nnodes=2)

  @et.why_tpu_only("Testing TPU distributed launcher environment validation.")
  def test_multihost_missing_node_rank_source_raises(self):
    with _mock_launch_env({"TPU_WORKER_HOSTNAMES": "host1,host2"}):
      with et.assert_raises_message(
          ValueError,
          tpu="""set_tpu_launch_env(): expected either TPU device coordinates together with environment variable TORCH_TPU_TOPOLOGY, or environment variable JOB_COMPLETION_INDEX to be a 0-based index of this host (Kubernetes Indexed Jobs set this automatically), to determine NODE_RANK, got neither""",
      ):
        distributed.set_tpu_launch_env()

  @et.why_tpu_only("Testing TPU distributed launcher environment validation.")
  def test_multihost_empty_coords_and_missing_completion_index_raises(self):
    with _mock_launch_env({
        "TPU_WORKER_HOSTNAMES": "host1,host2",
        "TORCH_TPU_TOPOLOGY": "4x4x4",
    }):
      with mock.patch.object(
          internal_distributed, "_query_local_device_coords", return_value=[]
      ):
        with et.assert_raises_message(
            ValueError,
            tpu="""set_tpu_launch_env(): expected either TPU device coordinates together with environment variable TORCH_TPU_TOPOLOGY, or environment variable JOB_COMPLETION_INDEX to be a 0-based index of this host (Kubernetes Indexed Jobs set this automatically), to determine NODE_RANK, got neither""",
        ):
          distributed.set_tpu_launch_env()

  @et.why_tpu_only("Testing TPU distributed launcher environment validation.")
  def test_multihost_out_of_bounds_coords_and_missing_completion_index_raises(
      self,
  ):
    with _mock_launch_env({
        "TPU_WORKER_HOSTNAMES": "host1,host2",
        "TORCH_TPU_TOPOLOGY": "4x4x4",
    }):
      with mock.patch.object(
          internal_distributed,
          "_query_local_device_coords",
          return_value=[10, 0, 0],
      ):
        with et.assert_raises_message(
            ValueError,
            tpu="""set_tpu_launch_env(): expected TPU device coordinates within the slice described by environment variable TORCH_TPU_TOPOLOGY ("4x4x4"), got [10, 0, 0]""",
        ):
          distributed.set_tpu_launch_env()

  @et.why_tpu_only("Testing TPU distributed launcher environment validation.")
  def test_multihost_invalid_topology_and_missing_completion_index_raises(
      self,
  ):
    with _mock_launch_env({
        "TPU_WORKER_HOSTNAMES": "host1,host2",
        "TORCH_TPU_TOPOLOGY": "4x4xfour",
    }):
      with mock.patch.object(
          internal_distributed,
          "_query_local_device_coords",
          return_value=[0, 0, 0],
      ):
        with et.assert_raises_message(
            ValueError,
            tpu="""set_tpu_launch_env(): expected environment variable TORCH_TPU_TOPOLOGY to be integer mesh dimensions separated by 'x' or ',', e.g. '4x4x4' or '2,2,1', got '4x4xfour'""",
        ):
          distributed.set_tpu_launch_env()

  @et.why_tpu_only("Testing TPU distributed launcher environment validation.")
  def test_parse_topology_invalid_raises(self):
    for topology in ["", ",", "4x4xfour"]:
      with self.subTest(topology=topology):
        with et.assert_raises_message(
            ValueError,
            tpu=f"""set_tpu_launch_env(): expected environment variable TORCH_TPU_TOPOLOGY to be integer mesh dimensions separated by 'x' or ',', e.g. '4x4x4' or '2,2,1', got '{topology}'""",
        ):
          internal_distributed._parse_topology(topology)  # pylint: disable=protected-access

  @et.why_tpu_only("Testing TPU distributed launcher environment validation.")
  def test_calculate_topological_node_rank_without_coords_or_fallback_raises(
      self,
  ):
    for coords, topology in [
        (None, None),
        ([], "4x4x4"),
        ([0, 0, 0], ""),
    ]:
      with self.subTest(coords=coords, topology=topology):
        with et.assert_raises_message(
            ValueError,
            tpu="""set_tpu_launch_env(): expected either TPU device coordinates together with environment variable TORCH_TPU_TOPOLOGY, or environment variable JOB_COMPLETION_INDEX to be a 0-based index of this host (Kubernetes Indexed Jobs set this automatically), to determine NODE_RANK, got neither""",
        ):
          internal_distributed._calculate_topological_node_rank(coords, topology)  # pylint: disable=protected-access

  @et.why_tpu_only("Testing TPU distributed launcher environment validation.")
  def test_calculate_topological_node_rank_out_of_bounds_raises(self):
    for coords in [[10, 0, 0], [-1, 0, 0]]:
      with self.subTest(coords=coords):
        with et.assert_raises_message(
            ValueError,
            tpu=f"""set_tpu_launch_env(): expected TPU device coordinates within the slice described by environment variable TORCH_TPU_TOPOLOGY ("4x4x4"), got {coords}""",
        ):
          internal_distributed._calculate_topological_node_rank(  # pylint: disable=protected-access
              coords, "4x4x4", fallback_index=None
          )

  @et.why_tpu_only("Testing TPU distributed launcher environment validation.")
  def test_singlehost_no_tpu_devices_raises(self):
    with _mock_launch_env({}):
      with (
          mock.patch.object(
              internal_distributed, "_has_tpu_devices", return_value=False
          ),
          mock.patch.object(hardware, "get_tpu_device_count", return_value=0),
      ):
        with et.assert_raises_message(
            ValueError,
            tpu="""set_tpu_launch_env(): expected TPU devices, got none""",
        ):
          distributed.set_tpu_launch_env()

  @et.why_tpu_only("dist_run sets up the TPU launch environment.")
  def test_dist_run_does_not_retry_unrelated_failures(self):
    mock_spawn = mock.Mock(
        side_effect=mp.ProcessRaisedException(
            msg="RuntimeError: unrelated worker failure",
            error_index=0,
            error_pid=12345,
        )
    )
    # `dist_run` and `set_tpu_launch_env` export launch variables (e.g.
    # `TORCH_TPU_SLICEBUILDER_ADDRESSES`); keep them from leaking into other
    # tests.
    with (
        mock.patch.dict(os.environ, {"TORCH_TPU_TOPOLOGY": "1,1,1"}),
        mock.patch.dict(env_utils._resolved_values),  # pylint: disable=protected-access
        mock.patch.object(mp, "spawn", mock_spawn),
    ):
      with et.assert_raises_message(
          mp.ProcessRaisedException,
          tpu="""RuntimeError: unrelated worker failure""",
      ):
        distributed_utils.dist_run(1, lambda: None, max_retries=3)

    mock_spawn.assert_called_once()


_SEED_FNS = {
    "torch.manual_seed": lambda seed: torch.manual_seed(seed),
    "torch.tpu.manual_seed": lambda seed: torch.tpu.manual_seed(seed),
    "torch.tpu.manual_seed_all": lambda seed: torch.tpu.manual_seed_all(seed),
}


def _seed_in_fresh_process(local_rank: int, seed_fn_name: str) -> None:
  """Worker that only seeds through `seed_fn_name`."""
  del local_rank  # Unused.
  multiprocessing.parse_absl_flags()
  _SEED_FNS[seed_fn_name](0)


def _seed_then_use_tpu_in_fresh_process(
    local_rank: int, seed_fn_name: str
) -> None:
  """Worker that seeds through `seed_fn_name`, then uses the TPU."""
  del local_rank  # Unused.
  multiprocessing.parse_absl_flags()
  _SEED_FNS[seed_fn_name](0)
  torch.ones(1, device="tpu").cpu()


def _init_process_group_in_fresh_process(local_rank: int) -> None:
  """Worker that constructs `ProcessGroupTpu` as the first TPU access."""
  multiprocessing.parse_absl_flags()
  dist.init_process_group(
      backend="tpu", store=dist.HashStore(), rank=local_rank, world_size=1
  )


_SPAWN_CLEANUP_TIMEOUT_S = 10.0


@contextlib.contextmanager
def _spawn_contexts():
  """Tracks `mp.ProcessContext`s and guarantees bounded cleanup on exit."""
  contexts: list[mp.ProcessContext] = []

  def spawn(
      fn: Callable[..., None],
      *,
      args: tuple[Any, ...] = (),
  ) -> mp.ProcessContext:
    ctx = mp.spawn(fn, args=args, nprocs=1, join=False)
    contexts.append(ctx)
    return ctx

  try:
    yield spawn
  finally:
    for ctx in contexts:
      for process in ctx.processes:
        if process.is_alive():
          process.terminate()
    deadline = time.monotonic() + _SPAWN_CLEANUP_TIMEOUT_S
    for ctx in contexts:
      for process in ctx.processes:
        remaining = max(0.0, deadline - time.monotonic())
        process.join(timeout=remaining)
        if process.is_alive():
          process.kill()
          process.join()


class InitializationErrorsTest(et.TpuOnlyErrorTestBase):
  """Tests that a failed TPU initialization is surfaced rather than swallowed.

  TPU initialization runs at most once per process and its status is sticky,
  so each test runs its TPU access in a freshly spawned worker. This process
  holds the TPU devices, so the worker cannot acquire them and its TPU
  initialization fails. Seeding skips over the failure, so it is only raised
  once the worker uses the TPU.
  """

  def setUp(self):
    super().setUp()
    # Initialize the TPU in this process, so that it holds the devices.
    torch.ones(1, device="tpu").cpu()

  @et.why_tpu_only("TPU initialization can only fail on a TPU host.")
  def test_tpu_use_after_manual_seed_and_process_group_raise_tpu_init_failure(
      self,
  ):
    with _spawn_contexts() as spawn:
      spawns: list[tuple[str, mp.ProcessContext]] = [
          (
              seed_fn_name,
              spawn(_seed_then_use_tpu_in_fresh_process, args=(seed_fn_name,)),
          )
          for seed_fn_name in _SEED_FNS
      ]
      spawns.append((
          "process_group",
          spawn(_init_process_group_in_fresh_process),
      ))
      for case_name, ctx in spawns:
        with self.subTest(case=case_name):
          # The rest of the message names the device node and the colliding
          # process, both of which vary from host to host and run to run.
          with et.assert_subprocess_raises_message(
              RuntimeError, """[TorchTPU] Failed to acquire a TPU device node"""
          ):
            while not ctx.join():
              pass

  @et.why_tpu_only("TPU initialization can only fail on a TPU host.")
  def test_manual_seed_succeeds_while_tpu_is_held(self):
    # Seeding must not fail in a process that never uses the TPU, even if
    # another process holds the TPU devices.
    with _spawn_contexts() as spawn:
      spawns = [
          (
              seed_fn_name,
              spawn(_seed_in_fresh_process, args=(seed_fn_name,)),
          )
          for seed_fn_name in _SEED_FNS
      ]
      for seed_fn_name, ctx in spawns:
        with self.subTest(seed_fn=seed_fn_name):
          while not ctx.join():
            pass


def _create_compilation_cache_in_fresh_process(local_rank: int) -> None:
  """Worker that creates the compilation cache."""
  del local_rank  # Unused.
  torch.tpu._get_cache_stats()


class CompilationCacheErrorsTest(et.TpuOnlyErrorTestBase):

  @et.why_tpu_only("The env var only configures TorchTPU's compilation cache.")
  def test_invalid_unbounded_dynamic_kernels_env_var_crashes(self):
    name = "TORCH_TPU_INTERNAL_USE_UNBOUNDED_DYNAMIC_KERNELS"
    # The env var is read once per process, so a fresh worker inherits the
    # invalid value, and the stderr file that captures its crash message.
    stderr_fd = os.dup(2)
    with tempfile.TemporaryFile("w+") as stderr:
      os.dup2(stderr.fileno(), 2)
      try:
        with _patch_env_vars((name,), {name: "bogus"}):
          with self.assertRaises(mp.ProcessExitedException):
            mp.spawn(_create_compilation_cache_in_fresh_process)
      finally:
        os.dup2(stderr_fd, 2)
        os.close(stderr_fd)
      stderr.seek(0)
      # The coverage tool looks for "Covered file:line"; the crash message
      # holds "cpp_error_trace='file:line: Function()...'".
      for loc in re.findall(r"cpp_error_trace='([/\w\.]+:\d+)", stderr.read()):
        print(f"\nCovered {loc}")

  @parameterized.named_parameters(
      dict(
          testcase_name="unknown_effort_level",
          options={"xla_optimization_level": "bogus"},
          expected_msg="unknown XLA compiler effort level: bogus",
      ),
      dict(
          testcase_name="empty_option_name",
          options={"": "bogus"},
          expected_msg="XLA compiler option name must not be empty",
      ),
  )
  @et.why_tpu_only(
      "torch.tpu.compiler.custom_compiler_options is a TPU-specific API."
  )
  def test_custom_compiler_options_invalid(
      self, options: dict[str, str], expected_msg: str
  ):
    with et.assert_raises_message(
        RuntimeError, tpu=f"push_compiler_options(): {expected_msg}"
    ):
      with torch.tpu.compiler.custom_compiler_options(options):
        pass


class ForkErrorsTest(et.TpuOnlyErrorTestBase):

  @et.why_tpu_only("Testing bad fork fail-fast RuntimeError on TPU.")
  def test_bad_fork_lazy_init_error(self):
    msg = (
        "cannot access or re-initialize TPU in a forked subprocess. To use"
        " TPU with multiprocessing, you must use the 'spawn' start method"
    )
    self.assertFalse(torch.tpu._is_in_bad_fork())
    with mock.patch.object(torch.tpu, "_is_in_bad_fork", return_value=True):
      self.assertTrue(torch.tpu._is_in_bad_fork())
      self.assertFalse(torch.tpu.is_initialized())
      # In PyTorch, torch.manual_seed() calls _is_in_bad_fork() and skips
      # TPU device seeding when in a bad fork (resolving DataLoader deadlock).
      torch.manual_seed(42)
      with et.assert_raises_message(RuntimeError, tpu=msg):
        torch.tpu._lazy_init()
      with et.assert_raises_message(RuntimeError, tpu=msg):
        torch.tpu._init_runtime_options()
      torch.tpu._shutdown_runtime()
    self.assertFalse(torch.tpu._is_in_bad_fork())


class FlexAttentionErrorsTest(et.TpuOnlyErrorTestBase):
  """Tests the input checks of the flex_attention kernel wrapper."""

  def _inputs(self, seq):
    return (torch.randn(1, 1, seq, 128, device=et.device()) for _ in range(3))

  @et.why_tpu_only("The flex_attention Kiln kernel only exists on TPU.")
  def test_non_tile_aligned_sequence(self):
    q, k, v = self._inputs(1024)
    block_mask = self._causal_mask()
    with et.assert_raises_message(
        RuntimeError,
        tpu="""flex_attention_fwd(): sequence lengths must be multiples of the block sizes (got q_len=1000, kv_len=1024, q_block=128, kv_block=1024)""",
    ):
      tpu_flex_attention.flex_attention_fwd(q[:, :, :1000], k, v, block_mask)

  def _fwd(self, q_shape=(1, 1, 256, 128), k_shape=None, **overrides):
    """Calls the op directly with valid arguments, except for `overrides`."""
    q = torch.randn(q_shape, device=et.device())
    k = torch.randn(k_shape or q_shape, device=et.device())
    args = dict(
        q=q,
        k=k,
        v=torch.randn(k_shape or q_shape, device=et.device()),
        kv_num_blocks=torch.ones(2, dtype=torch.int32, device=et.device()),
        kv_indices=torch.zeros(4, dtype=torch.int32, device=et.device()),
        mask_batch=1,
        mask_heads=1,
        q_block=128,
        kv_block=128,
        scale=1.0,
        score_mod_mlir="",
        mask_mod_mlir="",
    )
    args.update(overrides)
    return torch.ops.tpu._flex_attention_fwd(*args.values())

  @et.why_tpu_only("The flex_attention Kiln kernel only exists on TPU.")
  def test_inputs_must_be_4d(self):
    with et.assert_raises_message(
        RuntimeError,
        tpu="""flex_attention_fwd(): expected 4D q, k and v, got 3D, 3D and 3D""",
    ):
      self._fwd(q_shape=(1, 256, 128))

  @et.why_tpu_only("The flex_attention Kiln kernel only exists on TPU.")
  def test_inputs_must_share_a_dtype(self):
    with et.assert_raises_message(
        RuntimeError,
        tpu="""flex_attention_fwd(): expected q, k and v to share a dtype, got float32, float32 and bfloat16""",
    ):
      self._fwd(
          v=torch.randn(
              1, 1, 256, 128, dtype=torch.bfloat16, device=et.device()
          )
      )

  @et.why_tpu_only("The flex_attention Kiln kernel only exists on TPU.")
  def test_inconsistent_shapes(self):
    with et.assert_raises_message(
        RuntimeError,
        tpu="""flex_attention_fwd(): expected consistent q, k and v shapes, got [1, 1, 256, 128], [1, 1, 256, 64] and [1, 1, 256, 64]""",
    ):
      self._fwd(k_shape=(1, 1, 256, 64))

  @et.why_tpu_only("The flex_attention Kiln kernel only exists on TPU.")
  def test_q_heads_must_be_a_multiple_of_kv_heads(self):
    with et.assert_raises_message(
        RuntimeError,
        tpu="""flex_attention_fwd(): q_heads must be a multiple of kv_heads""",
    ):
      self._fwd(q_shape=(1, 3, 256, 128), k_shape=(1, 2, 256, 128))

  @et.why_tpu_only("The flex_attention Kiln kernel only exists on TPU.")
  def test_block_mask_dims_must_match_q(self):
    with et.assert_raises_message(
        RuntimeError,
        tpu="""flex_attention_fwd(): block mask batch/head dims must be 1 or match q""",
    ):
      self._fwd(mask_batch=2)

  @et.why_tpu_only("The flex_attention Kiln kernel only exists on TPU.")
  def test_unsupported_dtype(self):
    with et.assert_raises_message(
        NotImplementedError,
        tpu="""flex_attention_fwd(): expected bfloat16 or float32 inputs, got float16""",
    ):
      self._fwd(**{
          name: torch.randn(1, 1, 256, 128, device=et.device()).half()
          for name in ("q", "k", "v")
      })

  @et.why_tpu_only("The flex_attention Kiln kernel only exists on TPU.")
  def test_block_tables_must_be_int32(self):
    with et.assert_raises_message(
        RuntimeError,
        tpu="""flex_attention_fwd(): block mask tables must be int32""",
    ):
      self._fwd(
          kv_num_blocks=torch.ones(2, dtype=torch.int64, device=et.device())
      )

  @et.why_tpu_only("The flex_attention Kiln kernel only exists on TPU.")
  def test_kv_num_blocks_size(self):
    with et.assert_raises_message(
        RuntimeError,
        tpu="""flex_attention_fwd(): expected kv_num_blocks to be 1D with 2 entries, got [3]""",
    ):
      self._fwd(
          kv_num_blocks=torch.ones(3, dtype=torch.int32, device=et.device())
      )

  @et.why_tpu_only("The flex_attention Kiln kernel only exists on TPU.")
  def test_kv_indices_size(self):
    with et.assert_raises_message(
        RuntimeError,
        tpu="""flex_attention_fwd(): expected kv_indices to be 1D with 4 entries, got [3]""",
    ):
      self._fwd(
          kv_indices=torch.zeros(3, dtype=torch.int32, device=et.device())
      )

  def _causal_mask(self):
    return flex_attention.create_block_mask(
        lambda b, h, q_idx, kv_idx: q_idx >= kv_idx, 1, 1, 1024, 1024, "cpu"
    )

  @et.why_tpu_only("The flex_attention Kiln kernel only exists on TPU.")
  def test_mask_mod_must_return_bool(self):
    q, k, v = self._inputs(1024)
    block_mask = self._causal_mask()
    block_mask.mask_mod = lambda b, h, q_idx, kv_idx: q_idx - kv_idx
    with et.assert_raises_message(
        TypeError,
        tpu="""expected mask_mod to return torch.bool, got torch.int32""",
    ):
      tpu_flex_attention.flex_attention_fwd(q, k, v, block_mask)

  @et.why_tpu_only("The flex_attention Kiln kernel only exists on TPU.")
  def test_score_mod_must_keep_the_tile_shape(self):
    q, k, v = self._inputs(1024)
    with et.assert_raises_message(
        ValueError,
        tpu="""expected score_mod to return shape [1024, 1024], got [1024]""",
    ):
      tpu_flex_attention.flex_attention_fwd(
          q,
          k,
          v,
          self._causal_mask(),
          score_mod=lambda score, b, h, q_idx, kv_idx: score.sum(-1),
      )

  def _bwd_dkv(self, **overrides):
    """Calls the dK / dV op directly with valid arguments except `overrides`."""
    shape = (1, 1, 256, 128)
    args = dict(
        q=torch.randn(shape, device=et.device()),
        k=torch.randn(shape, device=et.device()),
        v=torch.randn(shape, device=et.device()),
        grad_out=torch.randn(shape, device=et.device()),
        lse=torch.zeros(1, 1, 1, 256, device=et.device()),
        di=torch.zeros(1, 1, 1, 256, device=et.device()),
        q_num_blocks=torch.ones(2, dtype=torch.int32, device=et.device()),
        q_indices=torch.zeros(4, dtype=torch.int32, device=et.device()),
        mask_batch=1,
        mask_heads=1,
        q_block=128,
        kv_block=128,
        scale=1.0,
        score_mod_mlir="",
        mask_mod_mlir="",
        score_mod_vjp_mlir="",
    )
    args.update(overrides)
    return torch.ops.tpu._flex_attention_bwd_dkv(*args.values())

  @et.why_tpu_only("The flex_attention Kiln kernel only exists on TPU.")
  def test_bwd_grad_out_must_match_the_output(self):
    with et.assert_raises_message(
        RuntimeError,
        tpu="""flex_attention_bwd_dkv(): expected grad_out of shape [1, 1, 256, 128] and dtype float32, got [1, 1, 256, 64] and float32""",
    ):
      self._bwd_dkv(grad_out=torch.randn(1, 1, 256, 64, device=et.device()))

  @et.why_tpu_only("The flex_attention Kiln kernel only exists on TPU.")
  def test_bwd_score_mod_needs_its_vjp(self):
    with et.assert_raises_message(
        RuntimeError,
        tpu="""flex_attention_bwd_dkv(): expected score_mod_mlir and score_mod_vjp_mlir to be both empty or both set, got only score_mod_vjp_mlir""",
    ):
      self._bwd_dkv(score_mod_vjp_mlir="module {}")


class SpmdSafeCompileErrorsTest(et.TpuOnlyErrorTestBase):
  """Tests error messages for partially `spmd_safe` compiled graphs."""

  @et.why_tpu_only("`spmd_safe` only exists on TPU.")
  def test_partially_spmd_safe_tensor_indexing(self):
    """Verifies unannotated tensor indexing (`operator.getitem`) is rejected."""

    @distributed.spmd_safe
    def safe_fn(t):
      return t * 2 + 1

    compiled_index = torch.compile(lambda t: safe_fn(t[0]), backend="tpu")
    compiled_ckpt_index = torch.compile(
        lambda t: checkpoint.checkpoint(safe_fn, t, use_reentrant=False)[0],
        backend="tpu",
    )
    x = torch.ones((2, 2), device=et.device())
    x_grad = torch.ones((2, 2), device=et.device(), requires_grad=True)
    expected = re.compile(
        r".*ValueError: The graph is partially annotated with `spmd_safe`: 1 of"
        r" 3 ops are not `spmd_safe`, e\.g\. \['(?:getitem|getitem_1):"
        r" operator\.getitem \([^']*tpu_errors_test\.py:\d+\)'\]\..*",
        re.DOTALL,
    )
    with et.assert_raises_message(
        torch._dynamo.exc.BackendCompilerFailed,  # pylint: disable=protected-access
        tpu=expected,
    ):
      compiled_index(x)
    with et.assert_raises_message(
        torch._dynamo.exc.BackendCompilerFailed,  # pylint: disable=protected-access
        tpu=expected,
    ):
      compiled_ckpt_index(x_grad)

  @et.why_tpu_only("`spmd_safe` only exists on TPU.")
  def test_partially_spmd_safe_checkpoint_subgraph(self):
    """Verifies unannotated ops inside a `checkpoint` subgraph are rejected."""

    @distributed.spmd_safe
    def safe_fn(t):
      return t * 2 + 1

    compiled_fn = torch.compile(
        lambda t: checkpoint.checkpoint(
            lambda y: torch.neg(safe_fn(y)), t, use_reentrant=False
        ),
        backend="tpu",
    )
    x = torch.ones((2, 2), device=et.device(), requires_grad=True)
    with et.assert_raises_message(
        torch._dynamo.exc.BackendCompilerFailed,  # pylint: disable=protected-access
        tpu=re.compile(
            r".*ValueError: The graph is partially annotated with `spmd_safe`:"
            r" 1 of 3 ops are not `spmd_safe`, e\.g\. \['neg: torch\.neg"
            r" \([^']*tpu_errors_test\.py:\d+\)'\]\..*",
            re.DOTALL,
        ),
    ):
      compiled_fn(x)

  @et.why_tpu_only("`spmd_safe` only exists on TPU.")
  def test_partially_spmd_safe_bodyless_higher_order_op(self):
    """Verifies unannotated higher-order ops without a subgraph are rejected."""

    @distributed.spmd_safe
    def safe_fn(t):
      return t + 1

    def fn(t):
      y = torch.ops.higher_order.out_dtype(
          torch.ops.aten.mul.Scalar, torch.float32, t, 2.0
      )
      return safe_fn(y)

    compiled_fn = torch.compile(fn, backend="tpu")
    x = torch.ones((2, 2), device=et.device())
    with et.assert_raises_message(
        torch._dynamo.exc.BackendCompilerFailed,  # pylint: disable=protected-access
        tpu=re.compile(
            r".*ValueError: The graph is partially annotated with `spmd_safe`:"
            r" 1 of 2 ops are not `spmd_safe`, e\.g\. \['y:"
            r" torch\.ops\.higher_order\.out_dtype"
            r" \([^']*tpu_errors_test\.py:\d+\)'\]\..*",
            re.DOTALL,
        ),
    ):
      compiled_fn(x)

  @et.why_tpu_only("`spmd_safe` only exists on TPU.")
  def test_partially_spmd_safe_error_formatting(self):
    """Verifies node formatting without stack traces and 3-op truncation."""
    no_trace_gm = torch.fx.symbolic_trace(lambda x: torch.neg(x) + 1)
    neg_node, add_node = (
        n for n in no_trace_gm.graph.nodes if n.op == "call_function"
    )
    neg_node.meta["custom"] = {spmd_util.SPMD_SAFE_METADATA_KEY: True}
    self.assertIsNone(add_node.stack_trace)
    with et.assert_raises_message(
        ValueError,
        tpu="""The graph is partially annotated with `spmd_safe`: 1 of 2 ops are not `spmd_safe`, e.g. ['add: operator.add']. Under `torch.compile`, `spmd_safe` must cover the whole compiled function: either compile the `spmd_safe` function directly, or decorate the whole compiled function with `spmd_safe`.""",
    ):
      split_compiler._is_fully_spmd_safe(no_trace_gm)  # pylint: disable=protected-access

    @distributed.spmd_safe
    def safe_fn(t):
      return t * 2 + 1

    compiled_fn = torch.compile(
        lambda t: safe_fn(torch.neg(torch.abs(torch.sin(torch.cos(t))))),
        backend="tpu",
    )
    x = torch.ones((2, 2), device=et.device())
    with et.assert_raises_message(
        torch._dynamo.exc.BackendCompilerFailed,  # pylint: disable=protected-access
        tpu=re.compile(
            r".*ValueError: The graph is partially annotated with `spmd_safe`:"
            r" 4 of 6 ops are not `spmd_safe`, e\.g\. \['cos: torch\.cos"
            r" \([^']*tpu_errors_test\.py:\d+\)', 'sin: torch\.sin"
            r" \([^']*tpu_errors_test\.py:\d+\)', 'abs_1: torch\.abs"
            r" \([^']*tpu_errors_test\.py:\d+\)'\]\. Under `torch\.compile`,"
            r" `spmd_safe` must cover the whole compiled function: either"
            r" compile the `spmd_safe` function directly, or decorate the"
            r" whole compiled function with `spmd_safe`\..*",
            re.DOTALL,
        ),
    ):
      compiled_fn(x)

  @et.why_tpu_only("`_BroadcastRemapMode` is part of TPU `spmd_safe` tracing.")
  def test_spmd_safe_broadcast_remap_errors(self):
    """Tests unsupported `dist.broadcast` kwargs during `spmd_safe` tracing."""

    class AsyncBroadcastModel(torch.nn.Module):

      @distributed.spmd_safe
      def forward(self, t: torch.Tensor) -> torch.Tensor:
        dist.broadcast(t, src=0, async_op=True)
        return t

    class ConfigBroadcastModel(torch.nn.Module):

      @distributed.spmd_safe
      def forward(self, t: torch.Tensor) -> torch.Tensor:
        dist.broadcast(t, src=0, config=object())
        return t

    x = torch.ones((2, 2), device=et.device())
    with et.assert_raises_message(
        ValueError,
        tpu="""spmd_safe(): tracing dist.broadcast(..., async_op=True) is not supported""",
    ):
      torch.export.export(AsyncBroadcastModel(), (x,), strict=False)

    if "config" in inspect.signature(dist.broadcast).parameters:
      with et.assert_raises_message(
          ValueError,
          tpu="""spmd_safe(): tracing dist.broadcast(..., config=...) is not supported""",
      ):
        torch.export.export(ConfigBroadcastModel(), (x,), strict=False)


class DevicelessTracingErrorsTest(et.TpuOnlyErrorTestBase):
  """Tests deviceless FX tracing placeholder error messages on TPU."""

  @et.why_tpu_only("Tests TPU deviceless placeholder generator bounds check.")
  def test_deviceless_placeholder_generator_negative_device_index(self):
    with (
        execution_mode.set_eager_mode(EagerMode._INTERNAL_COMPILE_FX_GRAPH),
        torch_tpu_export.deviceless_tracing(),
    ):
      with et.assert_raises_message(
          RuntimeError,
          tpu="""make_export_mode_placeholder_generator(): expected device_index >= 0, got -2""",
      ):
        tpu_torch_compile.make_export_mode_placeholder_generator(-2)

  @et.why_tpu_only(
      "Tests TPU deviceless placeholder generator device index mismatch."
  )
  def test_deviceless_placeholder_generator_device_index_mismatch(self):
    with (
        execution_mode.set_eager_mode(EagerMode._INTERNAL_COMPILE_FX_GRAPH),
        torch_tpu_export.deviceless_tracing(),
    ):
      gen = tpu_torch_compile.make_export_mode_placeholder_generator(0)
      with et.assert_raises_message(
          RuntimeError,
          tpu="""set_export_mode_default_device_generator(): generator device index (0) does not match target device index (1)""",
      ):
        tpu_torch_compile.set_export_mode_default_device_generator(gen, 1)


class DimensionalCollectivesErrorTest(et.TpuOnlyErrorTestBase):
  """Tests dimensional collective error handling on TPU."""

  def setUp(self):
    super().setUp()
    dist.init_process_group(
        f"{et.device().type}:fake",
        store=fake_pg.FakeStore(),
        rank=0,
        world_size=2,
    )

  def tearDown(self):
    if dist.is_initialized():
      dist.destroy_process_group()
    super().tearDown()

  @et.why_tpu_only(
      "GPU collective kernels can't be invoked without the ProcessGroup API;"
      " using FakeProcessGroup does not execute actual GPU kernel"
      " implementation."
  )
  def test_all_gather_dim_scalar(self):
    x = torch.ones((), dtype=torch.float32, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""all_gather_dim(): expected input to have at least 1 dimension, got 0""",
    ):
      torch.ops.tpu._all_gather_dim(x, 0, 2, "0")

  @et.why_tpu_only(
      "GPU collective kernels can't be invoked without the ProcessGroup API;"
      " using FakeProcessGroup does not execute actual GPU kernel"
      " implementation."
  )
  def test_all_gather_dim_out_of_range(self):
    x = torch.ones((2, 4), dtype=torch.float32, device=et.device())
    with et.assert_raises_message(
        IndexError,
        tpu="""all_gather_dim(): expected dimension to be in range [-2, 1], got 2""",
    ):
      torch.ops.tpu._all_gather_dim(x, 2, 2, "0")

  @et.why_tpu_only(
      "GPU collective kernels can't be invoked without the ProcessGroup API;"
      " using FakeProcessGroup does not execute actual GPU kernel"
      " implementation."
  )
  def test_all_gather_dim_nonpositive_group_size(self):
    x = torch.ones((2, 4), dtype=torch.float32, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""all_gather_dim(): expected group_size to be > 0, got 0""",
    ):
      torch.ops.tpu._all_gather_dim(x, 0, 0, "0")

  @et.why_tpu_only(
      "GPU collective kernels can't be invoked without the ProcessGroup API;"
      " using FakeProcessGroup does not execute actual GPU kernel"
      " implementation."
  )
  def test_all_gather_dim_group_size_mismatch(self):
    x = torch.ones((2, 4), dtype=torch.float32, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""all_gather_dim(): expected group_size to match process group size, got 3 vs 2""",
    ):
      torch.ops.tpu._all_gather_dim(x, 0, 3, "0")

  @et.why_tpu_only(
      "GPU collective kernels can't be invoked without the ProcessGroup API;"
      " using FakeProcessGroup does not execute actual GPU kernel"
      " implementation."
  )
  def test_reduce_scatter_dim_not_divisible(self):
    x = torch.ones((2, 3), dtype=torch.float32, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""reduce_scatter_dim(): expected the size of dim 1 to be divisible by group_size 2, got 3""",
    ):
      torch.ops.tpu._reduce_scatter_dim(x, "sum", -1, 2, "0")

  @et.why_tpu_only(
      "GPU collective kernels can't be invoked without the ProcessGroup API;"
      " using FakeProcessGroup does not execute actual GPU kernel"
      " implementation."
  )
  def test_reduce_scatter_dim_unknown_reduce_op(self):
    x = torch.ones((2, 4), dtype=torch.float32, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""reduce_scatter_dim(): expected reduce_op to be one of sum, avg, product, min, max, band, bor, bxor, got premul_sum""",
    ):
      torch.ops.tpu._reduce_scatter_dim(x, "premul_sum", 0, 2, "0")

  @et.why_tpu_only(
      "GPU collective kernels can't be invoked without the ProcessGroup API;"
      " using FakeProcessGroup does not execute actual GPU kernel"
      " implementation."
  )
  def test_reduce_scatter_dim_bitwise_float(self):
    x = torch.ones((2, 4), dtype=torch.float32, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""reduce_scatter_dim(): expected the tensors dtype to be integer on bitwise reduction ops (BAND, BOR, BXOR), got float32""",
    ):
      torch.ops.tpu._reduce_scatter_dim(x, "band", 0, 2, "0")

  @et.why_tpu_only(
      "GPU collective kernels can't be invoked without the ProcessGroup API;"
      " using FakeProcessGroup does not execute actual GPU kernel"
      " implementation."
  )
  def test_reduce_scatter_dim_64bit_non_sum(self):
    x = torch.ones((2, 4), dtype=torch.int64, device=et.device())
    with et.assert_raises_message(
        NotImplementedError,
        tpu="""reduce_scatter_dim(): reduce op min is not supported for int64 tensors; only sum and avg are supported for 64-bit dtypes""",
    ):
      torch.ops.tpu._reduce_scatter_dim(x, "min", 0, 2, "0")

  @et.why_tpu_only(
      "GPU collective kernels can't be invoked without the ProcessGroup API;"
      " using FakeProcessGroup does not execute actual GPU kernel"
      " implementation."
  )
  def test_reduce_scatter_dim_non_tpu_backend(self):
    x = torch.ones((2, 4), dtype=torch.float32, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""reduce_scatter_dim(): expected the TPU backend of process group 0 to be an unwrapped ProcessGroupTpu, got a wrapped or non-TPU backend""",
    ):
      torch.ops.tpu._reduce_scatter_dim(x, "sum", 0, 2, "0")

  @et.why_tpu_only("collective_ops P2P FX classifier is TPU-specific.")
  def test_mixed_p2p_and_collective_wait_tensors_error(self):
    # pylint: disable=protected-access
    isend_op = getattr(torch.ops._c10d_functional, "isend", None)
    wait_tensors_op = getattr(torch.ops._c10d_functional, "wait_tensors", None)
    if isend_op is None or wait_tensors_op is None:
      self.skipTest(
          "torch.ops._c10d_functional.isend and wait_tensors are required"
      )
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    send_node = graph.call_function(isend_op, (x, 1, 0, "0"))
    ar_node = graph.call_function(
        torch.ops._c10d_functional.all_reduce, (x, "sum", "0")
    )
    mixed_wait = graph.call_function(wait_tensors_op, ([send_node, ar_node],))
    # pylint: enable=protected-access
    with et.assert_raises_message(
        ValueError,
        tpu="""is_p2p_wait_node(): mixed P2P and non-P2P wait_tensors is not supported""",
    ):
      collective_ops.is_p2p_wait_node(mixed_wait)


class MaxPoolErrorsTest(et.TpuOnlyErrorTestBase):

  @et.why_tpu_only("torch.tpu.ops.max_pool2d_backward is a TPU-specific API.")
  def test_max_pool2d_backward_non_trivial_dilation(self):
    grad_output = torch.ones(
        (1, 1, 2, 2), dtype=torch.float32, device=et.device()
    )
    x = torch.ones((1, 1, 4, 4), dtype=torch.float32, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""max_pool2d_backward(): expected all dilation values to be 1, got [2, 2]""",
    ):
      torch.tpu.ops.max_pool2d_backward(
          grad_output, x, [2, 2], [1, 1], [0, 0], [2, 2], False
      ).cpu()

  @et.why_tpu_only("torch.tpu.ops.max_pool2d_backward is a TPU-specific API.")
  def test_max_pool2d_backward_param_overflow(self):
    grad_output = torch.ones(
        (1, 1, 2, 2), dtype=torch.float32, device=et.device()
    )
    x = torch.ones((1, 1, 4, 4), dtype=torch.float32, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""max_pool2d_backward(): expected padding element to fit in the int32 range [-2147483648, 2147483647], got 9223372036854775807 (value cannot be converted to type int without overflow)""",
    ):
      torch.tpu.ops.max_pool2d_backward(
          grad_output, x, [2, 2], [1, 1], [0, 2**63 - 1], [1, 1], False
      ).cpu()
    with et.assert_raises_message(
        RuntimeError,
        tpu="""max_pool2d_backward(): expected kernel_size to have size 1 or 2, got 0""",
    ):
      torch.tpu.ops.max_pool2d_backward(
          grad_output, x, [], [1, 1], [0, 0], [1, 1], False
      ).cpu()


class ProfilerErrorsTest(et.TpuOnlyErrorTestBase):

  @et.why_tpu_only("The custom profiler config is parsed by the TPU profiler.")
  def test_invalid_custom_profiler_config(self):
    activities = [
        torch.profiler.ProfilerActivity.CPU,
        torch.profiler.ProfilerActivity.TPU,  # type: ignore
    ]
    bad_config = torch.profiler._ExperimentalConfig(
        custom_profiler_config="invalid_option_missing_colon"
    )
    with et.assert_raises_message(
        RuntimeError,
        tpu="""configure(): expected the config item to be in the 'key:value' format, got 'invalid_option_missing_colon'""",
    ):
      with torch.profiler.profile(
          activities=activities, experimental_config=bad_config
      ):
        pass

    # The failed start must not leave profiler state behind on this thread.
    # `custom_compiler_options` pushes thread-local debug info on top of any
    # leaked profiler state, which made the next profile fail with "Expected
    # debug info of type PROFILER_STATE".
    self.assertFalse(torch.autograd._profiler_enabled())
    with torch.tpu.compiler.custom_compiler_options(
        {"xla_enable_custom_call_region_trace": "true"}
    ):
      with torch.profiler.profile(activities=activities):
        c = torch.ones((16, 16), device="tpu") @ torch.ones(
            (16, 16), device="tpu"
        )
        sync.synchronize(c)


class InternalApiTpuErrorsTest(et.TpuOnlyErrorTestBase):
  """Tests TPU-only error handling for internal compile, dynamism, and profiler APIs."""

  @et.why_tpu_only("Bounded dynamism is a TPU-specific feature.")
  def test_mark_dynamic_non_tpu_tensor(self):
    x = torch.ones(2)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""mark_dynamic(): expected tensor to be on TPU, got CPU""",
    ):
      dynamism.mark_dynamic(x, 0, 2, 4)

  @et.why_tpu_only("Bounded dynamism is a TPU-specific feature.")
  def test_get_dynamism_info_non_tpu_tensor(self):
    x = torch.ones(2)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""get_dynamism_info(): expected tensor to be on TPU, got CPU""",
    ):
      dynamism.get_dynamism_info(x)

  @et.why_tpu_only("Dynamic compilation is TPU-only.")
  def test_get_or_compile_pad_module_empty_shapes(self):
    with et.assert_raises_message(
        RuntimeError,
        tpu="""get_or_compile_pad_module(): expected at least one shape, got 0""",
    ):
      tpu_torch_compile.get_or_compile_pad_module([], [])

  @et.why_tpu_only("tpu_torch_compile.placeholder is a TPU-only compile API.")
  def test_placeholder_0d_fp4(self):
    with et.assert_raises_message(
        RuntimeError,
        tpu="""placeholder(): failed to create placeholder tensor: expected tensors of float4_e2m1fn_x2 dtype to have at least 1 dimension, got 0""",
    ):
      tpu_torch_compile.placeholder([], torch.float4_e2m1fn_x2, False)

  @et.why_tpu_only("tpu_torch_compile.build_mlir is a TPU-only compile API.")
  def test_build_mlir_empty_results(self):
    with et.assert_raises_message(
        RuntimeError,
        tpu="""build_mlir(): no result tensors provided""",
    ):
      tpu_torch_compile.build_mlir([], [])

  @et.why_tpu_only("tpu_torch_compile.build_mlir is a TPU-only compile API.")
  def test_build_mlir_deferred_argument(self):
    x = tpu_torch_compile.placeholder([2], torch.float32, False)
    with execution_mode.set_eager_mode(
        EagerMode._INTERNAL_COMPILE_FX_GRAPH  # pylint: disable=protected-access
    ):
      y = x + 1
      with et.assert_raises_message(
          RuntimeError,
          tpu="""build_mlir(): argument tensor has deferred ops: shape=[2], strides=[1], numel=2, dtype=float32, device=tpu:0, is_contiguous=1, is_cpu=0, is_cuda=0, is_meta=0, has_storage=1, storage_offset=0""",
      ):
        tpu_torch_compile.build_mlir([y], [y])

  @et.why_tpu_only("tpu_torch_compile.build_mlir is a TPU-only compile API.")
  def test_build_mlir_materializing_result(self):
    x = torch.ones(2, device=et.device())
    _ = x.cpu()
    with et.assert_raises_message(
        RuntimeError,
        tpu="""build_mlir(): result tensor is already materializing: shape=[2], strides=[1], numel=2, dtype=float32, device=tpu:0, is_contiguous=1, is_cpu=0, is_cuda=0, is_meta=0, has_storage=1, storage_offset=0""",
    ):
      tpu_torch_compile.build_mlir([x], [x])

  @et.why_tpu_only(
      "tpu_torch_compile.traverse_and_compile is a TPU-only compile API."
  )
  def test_traverse_and_compile_empty_results(self):
    with et.assert_raises_message(
        RuntimeError,
        tpu="""traverse_and_compile(): no result tensors provided""",
    ):
      tpu_torch_compile.traverse_and_compile([], [])

  @et.why_tpu_only(
      "tpu_torch_compile.traverse_and_compile is a TPU-only compile API."
  )
  def test_traverse_and_compile_deferred_argument(self):
    x = tpu_torch_compile.placeholder([2], torch.float32, False)
    with execution_mode.set_eager_mode(
        EagerMode._INTERNAL_COMPILE_FX_GRAPH  # pylint: disable=protected-access
    ):
      y = x + 1
      with et.assert_raises_message(
          RuntimeError,
          tpu="""traverse_and_compile(): argument tensor has deferred ops: shape=[2], strides=[1], numel=2, dtype=float32, device=tpu:0, is_contiguous=1, is_cpu=0, is_cuda=0, is_meta=0, has_storage=1, storage_offset=0""",
      ):
        tpu_torch_compile.traverse_and_compile([y], [y])

  @et.why_tpu_only(
      "tpu_torch_compile.traverse_and_compile is a TPU-only compile API."
  )
  def test_traverse_and_compile_materializing_result(self):
    x = torch.ones(2, device=et.device())
    _ = x.cpu()
    with et.assert_raises_message(
        RuntimeError,
        tpu="""traverse_and_compile(): result tensor is already materializing: shape=[2], strides=[1], numel=2, dtype=float32, device=tpu:0, is_contiguous=1, is_cpu=0, is_cuda=0, is_meta=0, has_storage=1, storage_offset=0""",
    ):
      tpu_torch_compile.traverse_and_compile([x], [x])

  @et.why_tpu_only(
      "tpu_torch_compile.traverse_and_compile is a TPU-only compile API."
  )
  def test_traverse_and_compile_non_tpu_result(self):
    x = torch.ones(2)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""traverse_and_compile(): failed to get buffer from result tensor (shape=[2], strides=[1], numel=2, dtype=float32, device=cpu, is_contiguous=1, is_cpu=1, is_cuda=0, is_meta=0, has_storage=1, storage_offset=0): expected tensor to be on tpu, got cpu""",
    ):
      tpu_torch_compile.traverse_and_compile([x], [])

  @parameterized.named_parameters(
      ("get_offset", "get_offset", lambda gen: gen.get_offset()),
      ("current_seed", "current_seed", lambda gen: gen.initial_seed()),
      ("seed", "seed", lambda gen: gen.seed()),
      ("get_state", "get_state", lambda gen: gen.get_state()),
      ("set_current_seed", "set_current_seed", lambda gen: gen.manual_seed(0)),
      ("set_offset", "set_offset", lambda gen: gen.set_offset(0)),
      (
          "set_state",
          "set_state",
          lambda gen: gen.set_state(torch.empty(16, dtype=torch.uint8)),
      ),
  )
  @et.why_tpu_only("Export-mode TPU RNG generators are TPU-only.")
  def test_export_mode_generator_unsupported_method(self, api_name, call_fn):
    orig_gen = torch.tpu.default_generators[0]
    export_gen = tpu_torch_compile.make_export_mode_device_generator(orig_gen)
    with et.assert_raises_message(
        RuntimeError,
        tpu=f"""{api_name}(): not supported on an export-mode TPU generator because RNG state is symbolic during graph capture; move RNG seed or state access outside the tracing context""",
    ):
      call_fn(export_gen)

  @et.why_tpu_only("tpu_torch_compile.make_constant_tensor is a TPU-only API.")
  def test_make_constant_tensor_non_cpu(self):
    x = torch.ones(2, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""make_constant_tensor(): expected CPU tensor, got TPU""",
    ):
      tpu_torch_compile.make_constant_tensor(x)

  @et.why_tpu_only("tpu_torch_compile.make_constant_tensor is a TPU-only API.")
  def test_make_constant_tensor_0d_fp4(self):
    x = torch.empty((), dtype=torch.float4_e2m1fn_x2)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""make_constant_tensor(): expected tensors of float4_e2m1fn_x2 dtype to have at least 1 dimension, got 0""",
    ):
      tpu_torch_compile.make_constant_tensor(x)

  @et.why_tpu_only(
      "tpu_torch_compile.assign_constant_tensor is a TPU-only API."
  )
  def test_assign_constant_tensor_non_cpu_src(self):
    src = torch.ones(2, device=et.device())
    dst = torch.ones(2, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""assign_constant_tensor(): expected cpu_src_tensor to be on CPU, got TPU""",
    ):
      tpu_torch_compile.assign_constant_tensor(src, dst)

  @et.why_tpu_only(
      "tpu_torch_compile.assign_constant_tensor is a TPU-only API."
  )
  def test_assign_constant_tensor_shape_mismatch(self):
    src = torch.ones(2)
    dst = torch.ones(3, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""assign_constant_tensor(): expected cpu_src_tensor and tpu_dst_tensor to have the same shape, got [2] vs [3]""",
    ):
      tpu_torch_compile.assign_constant_tensor(src, dst)

  @et.why_tpu_only(
      "tpu_torch_compile.assign_constant_tensor is a TPU-only API."
  )
  def test_assign_constant_tensor_dtype_mismatch(self):
    src = torch.ones(2, dtype=torch.float32)
    dst = torch.ones(2, dtype=torch.int32, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""assign_constant_tensor(): expected cpu_src_tensor and tpu_dst_tensor to have the same dtype, got float32 vs int32""",
    ):
      tpu_torch_compile.assign_constant_tensor(src, dst)

  @et.why_tpu_only("tpu_torch_compile.force_strides is a TPU-only API.")
  def test_force_strides_rank_mismatch(self):
    x = torch.ones(2, 3, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""force_strides(): expected target strides to have the same number of dimensions as the tensor, got 1 vs 2""",
    ):
      tpu_torch_compile.force_strides(x, [1], 0)

  @et.why_tpu_only("tpu_torch_compile.force_strides is a TPU-only API.")
  def test_force_strides_negative_offset(self):
    x = torch.ones(2, 3, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""force_strides(): expected target_storage_offset to be >= 0, got -1""",
    ):
      tpu_torch_compile.force_strides(x, [3, 1], -1)

  @et.why_tpu_only("tpu_torch_compile.force_strides is a TPU-only API.")
  def test_force_strides_negative_stride(self):
    x = torch.empty((1, 2), device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""force_strides(): expected target_strides to be >= 0, got [-1, 1]""",
    ):
      tpu_torch_compile.force_strides(x, [-1, 1], 0)

  @et.why_tpu_only("tpu_torch_compile.force_strides is a TPU-only API.")
  def test_force_strides_float4_non_contiguous(self):
    fp4_tpu = torch.empty(
        (4, 2), dtype=torch.float4_e2m1fn_x2, device=et.device()
    )
    with et.assert_raises_message(
        NotImplementedError,
        tpu="""force_strides(): non-contiguous or offset strided view reconstruction is not supported for float4_e2m1fn_x2""",
    ):
      tpu_torch_compile.force_strides(fp4_tpu, [2, 1], 1)

  @parameterized.named_parameters(
      ("no_stride_1_dim", (1, 1), [2, 2]),
      ("empty_no_stride_1_dim", (0, 4), [4, 2]),
      ("changes_packed_dim", (1, 4), [1, 1]),
  )
  @et.why_tpu_only("tpu_torch_compile.force_strides is a TPU-only API.")
  def test_force_strides_float4_invalid_alias_packed_dim(
      self, shape: tuple[int, ...], target_strides: list[int]
  ):
    fp4_tpu = torch.empty(
        shape, dtype=torch.float4_e2m1fn_x2, device=et.device()
    )
    with et.assert_raises_message(
        NotImplementedError,
        tpu="""force_strides(): non-contiguous or offset strided view reconstruction is not supported for float4_e2m1fn_x2""",
    ):
      tpu_torch_compile.force_strides(fp4_tpu, target_strides, 0)

  @parameterized.named_parameters(
      dict(
          testcase_name="non_int_tracer_level",
          custom_config="host_tracer_level:abc",
          expected_msg=(
              "configure(): expected the value of parameter host_tracer_level"
              " to be an integer, got 'abc'"
          ),
      ),
      dict(
          testcase_name="invalid_escape_sequence",
          custom_config='foo:"\\a"',
          expected_msg=(
              r"configure(): invalid escape sequence: \a (only \\ and \" are"
              r" supported)"
          ),
      ),
      dict(
          testcase_name="trailing_backslash",
          custom_config='foo:"abc\\"',
          expected_msg="configure(): trailing backslash in string",
      ),
      dict(
          testcase_name="invalid_advanced_option",
          custom_config="foo:bar",
          expected_msg=(
              "configure(): expected the advanced option 'foo' to be a quoted"
              " string, Boolean (true/false), or integer, got 'bar'"
          ),
      ),
      dict(
          testcase_name="non_ascii_config",
          custom_config="foo:ü",
          expected_msg=(
              "configure(): expected custom_config to contain only ASCII"
              " characters, got 'foo:ü' where 'ü' is not ASCII"
          ),
      ),
  )
  @et.why_tpu_only("TPU Kineto profiler plugin only runs for TPU activity.")
  def test_tpu_profiler_plugin_invalid_custom_config(
      self, custom_config, expected_msg
  ):
    config = torch.profiler._ExperimentalConfig(  # pylint: disable=protected-access
        custom_profiler_config=custom_config
    )
    with et.assert_raises_message(RuntimeError, tpu=expected_msg):
      with torch.profiler.profile(
          activities=[
              torch.profiler.ProfilerActivity.CPU,
              torch.profiler.ProfilerActivity.TPU,  # pytype: disable=attribute-error
          ],
          experimental_config=config,
      ):
        pass


class OpsTpuOnlyErrorCoverageTest(et.TpuOnlyErrorTestBase):
  """Tests TPU-only error messages for ops."""

  @et.why_tpu_only("torch.ops.tpu._send is a TPU-specific distributed op.")
  def test_experimental_send_fake_tpu_backend(self):
    x = torch.ones((2, 2), device=et.device())
    dist.init_process_group(
        f"{et.device().type}:fake",
        store=fake_pg.FakeStore(),
        rank=0,
        world_size=2,
    )
    try:
      with et.assert_raises_message(
          RuntimeError,
          tpu="""send(): expected default process group TPU backend to be a TPU process group, got a non-TPU backend""",
      ):
        torch.ops.tpu._send([x], 0, 0)
    finally:
      dist.destroy_process_group()

  @et.why_tpu_only("GPU grid_sampler does not validate padding_mode on host.")
  def test_grid_sampler_2d_invalid_padding_mode(self):
    inp = torch.ones((1, 1, 2, 2), device=et.device())
    grid = torch.zeros((1, 2, 2, 2), device=et.device())
    with et.assert_raises_message(
        NotImplementedError,
        tpu="""grid_sampler_2d(): expected the padding mode to be 0 (zeros), 1 (border), or 2 (reflection), got 3""",
    ):
      torch.ops.aten.grid_sampler_2d(inp, grid, 0, 3, False)

  @et.why_tpu_only(
      "GPU missing check: undefined behavior (out-of-bounds read) does not"
      " consistently crash and leads to flakiness."
  )
  def test_reflection_pad2d_backward_invalid_padding_len(self):
    inp = torch.randn(1, 1, 4, 4, device=et.device())
    grad_output = torch.randn(1, 1, 6, 6, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""reflection_pad2d_backward(): expected padding to have 4 elements, got 2 elements""",
    ):
      torch.ops.aten.reflection_pad2d_backward(grad_output, inp, [1, 1])

  @et.why_tpu_only(
      "GPU supports 3D bicubic interpolation (interpolation_mode=2), whereas"
      " TPU grid_sampler_3d only supports bilinear and nearest."
  )
  def test_grid_sampler_3d_invalid_interpolation_mode(self):
    inp = torch.ones((1, 1, 2, 2, 2), device=et.device())
    grid = torch.zeros((1, 2, 2, 2, 3), device=et.device())
    with et.assert_raises_message(
        NotImplementedError,
        tpu="""grid_sampler_3d(): expected the interpolation mode to be 0 (bilinear) or 1 (nearest), got 2""",
    ):
      torch.ops.aten.grid_sampler_3d(inp, grid, 2, 0, False)

  @et.why_tpu_only(
      "SDPA custom kernel on TPU does not support causal mask with attn_bias;"
      " GPU supports it."
  )
  def test_sdpa_cudnn_causal_and_attn_bias_mutually_exclusive(self):
    q = torch.ones((1, 2, 4, 8), dtype=torch.bfloat16, device=et.device())
    k = torch.ones((1, 2, 4, 8), dtype=torch.bfloat16, device=et.device())
    v = torch.ones((1, 2, 4, 8), dtype=torch.bfloat16, device=et.device())
    bias = torch.zeros((1, 2, 4, 4), dtype=torch.bfloat16, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""scaled_dot_product_cudnn_attention(): causal mask and attention bias are mutually exclusive""",
    ):
      torch.ops.aten._scaled_dot_product_cudnn_attention(
          q, k, v, bias, False, 0.0, True, False, scale=None
      )[0].cpu()

  @parameterized.named_parameters(
      dict(
          testcase_name="expand_ambiguous",
          input_shape=(6, 4),
          dynamic_dim=0,
          target_shape=(2, 3, 4),
          expected_msg=(
              "add(): cannot infer which output dimension should be bounded"
              " dynamic when reshaping from [6, 4] to [2, 3, 4]: bounded input"
              " dimension 0 splits into multiple non-unit output dimensions"
              " [0, 1]"
          ),
      ),
      dict(
          testcase_name="same_rank_mismatch",
          input_shape=(2, 6),
          dynamic_dim=1,
          target_shape=(3, 4),
          expected_msg=(
              "add(): reshape reassociation not supported for same sized"
              " reshapes: from [2, 6] to [3, 4]"
          ),
      ),
      dict(
          testcase_name="no_reassociation",
          input_shape=(2, 3, 4),
          dynamic_dim=1,
          target_shape=(4, 6),
          expected_msg=(
              "add(): unable to determine reassociation indices from [2, 3, 4]"
              " to [4, 6]"
          ),
      ),
  )
  @et.why_tpu_only("Bounded dynamic reshape checks are TPU-specific.")
  def test_dynamic_reshape_error(
      self, input_shape, dynamic_dim, target_shape, expected_msg
  ):
    with execution_mode.set_eager_mode(EagerMode.DEFER_AND_FUSE):
      x = torch.ones(input_shape, device=et.device())
      dynamism.mark_dynamic(x, dynamic_dim, 2, 8)
      with et.assert_raises_message(RuntimeError, tpu=expected_msg):
        (x.reshape(*target_shape) + 1.0).cpu()

  @et.why_tpu_only(
      "CUDA embedding_backward returns early when indices are empty."
  )
  def test_embedding_dense_backward_empty_indices_nonempty_grad(self):
    grad_output = torch.ones((5, 8), dtype=torch.float32, device=et.device())
    indices = torch.zeros((0,), dtype=torch.int64, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""embedding_dense_backward(): expected grad_output leading dimensions to have 0 elements matching indices shape [0], got grad_output shape [5, 8]""",
    ):
      torch.ops.aten.embedding_dense_backward(
          grad_output, indices, 10, -1, False
      )


def _trigger_discovery_in_fresh_process(
    local_rank: int, env_overrides: Mapping[str, str | None]
) -> None:
  """Worker that configures distributed env vars and initializes the TPU."""
  del local_rank  # Unused.
  for key, val in env_overrides.items():
    if val is None:
      os.environ.pop(key, None)
    else:
      os.environ[key] = val
  torch.ones(1, device="tpu")


class SlicebuilderDiscoveryErrorsTest(et.TpuOnlyErrorTestBase):
  """Tests distributed worker discovery environment validation errors."""

  _BASE_ENV: Final[Mapping[str, str | None]] = types.MappingProxyType({
      "RANK": "0",
      "LOCAL_RANK": "0",
      "WORLD_SIZE": "2",
      "MASTER_ADDR": "localhost",
      "MASTER_PORT": "12345",
      "TORCH_TPU_SLICEBUILDER_ADDRESSES": "localhost:54321,localhost:54322",
      "TORCH_TPU_TOPOLOGY": "1x1x1",
  })

  _DISCOVERY_ERROR_CASES: tuple[
      tuple[str, Mapping[str, str | None], str], ...
  ] = (
      (
          "missing_required_distributed_env_vars",
          types.MappingProxyType({
              "TORCH_TPU_SLICEBUILDER_ADDRESSES": None,
              "TORCH_TPU_TOPOLOGY": None,
          }),
          """missing or invalid required environment variables for distributed training: TORCH_TPU_SLICEBUILDER_ADDRESSES, TORCH_TPU_TOPOLOGY; please call torch.tpu.distributed.set_tpu_launch_env() before spawning workers or export eval "$(python3 -m torch.tpu.distributed)" before launching""",
      ),
      (
          "empty_slicebuilder_addresses",
          types.MappingProxyType({"TORCH_TPU_SLICEBUILDER_ADDRESSES": ""}),
          """the TORCH_TPU_SLICEBUILDER_ADDRESSES environment variable must not be empty""",
      ),
      (
          "negative_rank",
          types.MappingProxyType({"RANK": "-1"}),
          """expected environment variable RANK to be >= 0, got -1""",
      ),
      (
          "invalid_slicebuilder_address_format",
          types.MappingProxyType(
              {"TORCH_TPU_SLICEBUILDER_ADDRESSES": "invalid_address"}
          ),
          """expected the TORCH_TPU_SLICEBUILDER_ADDRESSES environment variable to be in the '<host>:<port>' or '[<ipv6>]:<port>' format for rank 0, got 'invalid_address'""",
      ),
  )

  @et.why_tpu_only("Slicebuilder distributed worker discovery is TPU-specific.")
  def test_discovery_errors(self):
    with _spawn_contexts() as spawn:
      spawns: list[tuple[str, mp.ProcessContext, str]] = []
      for case_name, overrides, expected_msg in self._DISCOVERY_ERROR_CASES:
        env_overrides = dict(self._BASE_ENV)
        env_overrides.update(overrides)
        ctx = spawn(_trigger_discovery_in_fresh_process, args=(env_overrides,))
        spawns.append((case_name, ctx, expected_msg))

      for case_name, ctx, expected_msg in spawns:
        with self.subTest(case=case_name):
          with et.assert_raises_message(
              RuntimeError,
              tpu=re.compile(
                  r".*" + re.escape(expected_msg) + r".*", re.DOTALL
              ),
          ):
            try:
              while not ctx.join():
                pass
            except mp.ProcessRaisedException as e:
              raise RuntimeError(str(e)) from e


class NativeBatchNormErrorsTest(et.TpuOnlyErrorTestBase):

  @parameterized.named_parameters(
      (
          "weight_wrong_size",
          "weight",
          (5,),
          True,
          "native_batch_norm(): expected weight to have shape [3], got [5]",
      ),
      (
          "bias_wrong_size",
          "bias",
          (5,),
          True,
          "native_batch_norm(): expected bias to have shape [3], got [5]",
      ),
      (
          "running_var_wrong_size_eval",
          "running_var",
          (5,),
          False,
          (
              "native_batch_norm(): expected running_var to have shape [3],"
              " got [5]"
          ),
      ),
  )
  @et.why_tpu_only(
      "CUDA's raw aten::native_batch_norm kernel does not validate 1D"
      " parameter lengths when size > C and silently reads the first C"
      " elements, whereas TPU validates strictly to prevent StableHLO"
      " verification failures."
  )
  def test_native_batch_norm_invalid_param_1d_shape(
      self, bad_arg, bad_shape, training, tpu_msg
  ):
    inp = torch.ones((2, 3, 4, 4), device=et.device())
    params = {
        "weight": torch.ones((3,), device=et.device()),
        "bias": torch.zeros((3,), device=et.device()),
        "running_mean": torch.zeros((3,), device=et.device()),
        "running_var": torch.ones((3,), device=et.device()),
    }
    params[bad_arg] = torch.ones(bad_shape, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu=tpu_msg,
    ):
      torch.ops.aten.native_batch_norm(
          inp,
          params["weight"],
          params["bias"],
          params["running_mean"],
          params["running_var"],
          training,
          0.1,
          1e-5,
      )

  @parameterized.named_parameters(
      (
          "native_batch_norm_out",
          "native_batch_norm_out",
          "native_batch_norm(): expected weight to have shape [3], got [5]",
      ),
      (
          "legit",
          "legit",
          (
              "native_batch_norm_legit(): expected weight to have shape [3],"
              " got [5]"
          ),
      ),
      (
          "legit_no_stats",
          "legit_no_stats",
          (
              "native_batch_norm_legit(): expected weight to have shape [3],"
              " got [5]"
          ),
      ),
      (
          "legit_out",
          "legit_out",
          (
              "native_batch_norm_legit(): expected weight to have shape [3],"
              " got [5]"
          ),
      ),
      (
          "legit_no_stats_out",
          "legit_no_stats_out",
          (
              "native_batch_norm_legit(): expected weight to have shape [3],"
              " got [5]"
          ),
      ),
  )
  @et.why_tpu_only(
      "CUDA's raw aten::native_batch_norm* kernels do not validate 1D"
      " parameter lengths when size > C, whereas TPU validates strictly."
  )
  def test_native_batch_norm_variant_invalid_weight_shape(
      self, variant, tpu_msg
  ):
    inp = torch.ones((2, 3, 4, 4), device=et.device())
    bad_weight = torch.ones((5,), device=et.device())
    bias = torch.zeros((3,), device=et.device())
    running_mean = torch.zeros((3,), device=et.device())
    running_var = torch.ones((3,), device=et.device())
    out = torch.empty(0, device=et.device())
    save_mean = torch.empty(0, device=et.device())
    save_invstd = torch.empty(0, device=et.device())

    with et.assert_raises_message(
        RuntimeError,
        tpu=tpu_msg,
    ):
      if variant == "native_batch_norm_out":
        torch.ops.aten.native_batch_norm.out(
            inp,
            bad_weight,
            bias,
            running_mean,
            running_var,
            True,
            0.1,
            1e-5,
            out=out,
            save_mean=save_mean,
            save_invstd=save_invstd,
        )
      elif variant == "legit":
        torch.ops.aten._native_batch_norm_legit(
            inp, bad_weight, bias, running_mean, running_var, True, 0.1, 1e-5
        )
      elif variant == "legit_no_stats":
        torch.ops.aten._native_batch_norm_legit.no_stats(
            inp, bad_weight, bias, True, 0.1, 1e-5
        )
      elif variant == "legit_out":
        torch.ops.aten._native_batch_norm_legit.out(
            inp,
            bad_weight,
            bias,
            running_mean,
            running_var,
            True,
            0.1,
            1e-5,
            out=out,
            save_mean=save_mean,
            save_invstd=save_invstd,
        )
      else:
        torch.ops.aten._native_batch_norm_legit.no_stats_out(
            inp,
            bad_weight,
            bias,
            True,
            0.1,
            1e-5,
            out=out,
            save_mean=save_mean,
            save_invstd=save_invstd,
        )

  @et.why_tpu_only(
      "CUDA's training batch_norm_update_stats_and_invert only dispatches on"
      " running_mean's dtype and silently accepts complex64 running_var,"
      " whereas TPU validates all parameter dtypes."
  )
  def test_native_batch_norm_training_non_floating_running_var(self):
    inp = torch.ones((2, 3, 4, 4), device=et.device())
    weight = torch.ones((3,), device=et.device())
    bias = torch.zeros((3,), device=et.device())
    running_mean = torch.zeros((3,), device=et.device())
    running_var = torch.ones((3,), dtype=torch.complex64, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""native_batch_norm(): expected running_var to be floating point, got complex64""",
    ):
      torch.ops.aten.native_batch_norm(
          inp, weight, bias, running_mean, running_var, True, 0.1, 1e-5
      )

  @parameterized.named_parameters(
      (
          "weight_wrong_size",
          "weight",
          (5,),
          True,
          (
              "native_batch_norm_backward(): expected weight to have shape [3],"
              " got [5]"
          ),
      ),
      (
          "running_mean_wrong_size",
          "running_mean",
          (5,),
          False,
          (
              "native_batch_norm_backward(): expected running_mean to have"
              " shape [3], got [5]"
          ),
      ),
      (
          "save_mean_wrong_size",
          "save_mean",
          (5,),
          True,
          (
              "native_batch_norm_backward(): expected save_mean to have shape"
              " [3], got [5]"
          ),
      ),
      (
          "save_invstd_wrong_size",
          "save_invstd",
          (5,),
          True,
          (
              "native_batch_norm_backward(): expected save_invstd to have shape"
              " [3], got [5]"
          ),
      ),
      (
          "save_mean_wrong_size_eval",
          "save_mean",
          (5,),
          False,
          (
              "native_batch_norm_backward(): expected save_mean to have shape"
              " [3], got [5]"
          ),
      ),
  )
  @et.why_tpu_only(
      "CUDA's raw aten::native_batch_norm_backward kernel does not validate 1D"
      " parameter lengths when size > C and silently reads the first C"
      " elements, whereas TPU validates strictly."
  )
  def test_native_batch_norm_backward_invalid_param_1d_shape(
      self, bad_arg, bad_shape, training, tpu_msg
  ):
    inp = torch.ones((2, 3, 4, 4), device=et.device())
    grad_out = torch.ones((2, 3, 4, 4), device=et.device())
    params = {
        "weight": torch.ones((3,), device=et.device()),
        "running_mean": torch.zeros((3,), device=et.device()),
        "running_var": torch.ones((3,), device=et.device()),
        "save_mean": torch.zeros((3,), device=et.device()),
        "save_invstd": torch.ones((3,), device=et.device()),
    }
    params[bad_arg] = torch.ones(bad_shape, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu=tpu_msg,
    ):
      torch.ops.aten.native_batch_norm_backward(
          grad_out,
          inp,
          params["weight"],
          params["running_mean"],
          params["running_var"],
          params["save_mean"],
          params["save_invstd"],
          training,
          1e-5,
          [True, True, True],
      )

  @et.why_tpu_only(
      "CUDA reshapes grad_out to [N, C, H*W] without validating individual"
      " spatial dims when numel matches, whereas TPU validates"
      " grad_out.sizes() == input.sizes()."
  )
  def test_native_batch_norm_backward_mismatched_spatial_grad_out_shape(self):
    inp = torch.ones((2, 3, 4, 4), device=et.device())
    grad_out = torch.ones((2, 3, 2, 8), device=et.device())
    weight = torch.ones((3,), device=et.device())
    running_mean = torch.zeros((3,), device=et.device())
    running_var = torch.ones((3,), device=et.device())
    save_mean = torch.zeros((3,), device=et.device())
    save_invstd = torch.ones((3,), device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu="""native_batch_norm_backward(): expected grad_out to have shape [2, 3, 4, 4], got [2, 3, 2, 8]""",
    ):
      torch.ops.aten.native_batch_norm_backward(
          grad_out,
          inp,
          weight,
          running_mean,
          running_var,
          save_mean,
          save_invstd,
          True,
          1e-5,
          [True, True, True],
      )


class ThnnFusedRnnCellErrorsTest(et.TpuOnlyErrorTestBase):

  @et.why_tpu_only(
      "CUDA _thnn_fused_gru_cell only checks `if (input_bias->defined())` and"
      " silently ignores `hidden_bias` when `input_bias` is None; TPU rejects"
      " mismatched bias presence instead of silently dropping `hidden_bias`."
  )
  def test_thnn_fused_gru_cell_only_hidden_bias(self):
    device = et.device()
    ig = torch.randn(2, 12, device=device)
    hg = torch.randn(2, 12, device=device)
    hx = torch.randn(2, 4, device=device)
    hb = torch.randn(12, device=device)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""thnn_fused_gru_cell(): expected 'input_bias' and 'hidden_bias' to both be provided or both be None, got input_bias: None, hidden_bias: Tensor""",
    ):
      torch.ops.aten._thnn_fused_gru_cell(ig, hg, hx, None, hb)

  @et.why_tpu_only(
      "CUDA _thnn_fused_lstm_cell only checks `if (input_bias->defined())` and"
      " silently ignores `hidden_bias` when `input_bias` is None; TPU rejects"
      " mismatched bias presence instead of silently dropping `hidden_bias`."
  )
  def test_thnn_fused_lstm_cell_only_hidden_bias(self):
    device = et.device()
    ig = torch.randn(2, 16, device=device)
    hg = torch.randn(2, 16, device=device)
    cx = torch.randn(2, 4, device=device)
    hb = torch.randn(16, device=device)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""thnn_fused_lstm_cell(): expected 'input_bias' and 'hidden_bias' to both be provided or both be None, got input_bias: None, hidden_bias: Tensor""",
    ):
      torch.ops.aten._thnn_fused_lstm_cell(ig, hg, cx, None, hb)


class ConvertIndicesTpuErrorTest(et.TpuOnlyErrorTestBase):
  """TPU-only overlap checks for index conversion out kernels."""

  @et.why_tpu_only(
      "PyTorch's structured _convert_indices_from_coo_to_csr.out kernel uses"
      " set_output_raw_strided without memory overlap checks on CPU/CUDA,"
      " whereas TorchTPU validates out= overlap explicitly."
  )
  def test_convert_indices_from_coo_to_csr_out_overlap(self):
    row_indices = torch.tensor([0, 1], dtype=torch.int64, device=et.device())
    input_overlap_msg = """convert_indices_from_coo_to_csr(): unsupported operation: some elements of the input tensor and the written-to tensor refer to a single memory location"""
    with et.assert_raises_message(
        RuntimeError,
        tpu=input_overlap_msg,
    ):
      torch._convert_indices_from_coo_to_csr(
          row_indices, size=2, out=row_indices
      )

    base = torch.zeros((4,), dtype=torch.int64, device=et.device())
    with et.assert_raises_message(
        RuntimeError,
        tpu=input_overlap_msg,
    ):
      torch._convert_indices_from_coo_to_csr(base[:2], size=2, out=base[1:])

    expanded = torch.zeros((1,), dtype=torch.int64, device=et.device()).expand(
        3
    )
    with et.assert_raises_message(
        RuntimeError,
        tpu="""convert_indices_from_coo_to_csr(): unsupported operation: more than one element of the written-to tensor refers to a single memory location""",
    ):
      torch._convert_indices_from_coo_to_csr(row_indices, size=2, out=expanded)

  @et.why_tpu_only(
      "PyTorch's structured _convert_indices_from_csr_to_coo.out kernel uses"
      " set_output_raw_strided without memory overlap checks on CPU/CUDA,"
      " whereas TorchTPU validates out= overlap explicitly."
  )
  def test_convert_indices_from_csr_to_coo_out_overlap(self):
    crow = torch.tensor([0, 2], dtype=torch.int64, device=et.device())
    col = torch.tensor([0, 1], dtype=torch.int64, device=et.device())
    input_overlap_msg = """convert_indices_from_csr_to_coo(): unsupported operation: some elements of the input tensor and the written-to tensor refer to a single memory location"""
    with et.assert_raises_message(
        RuntimeError,
        tpu=input_overlap_msg,
    ):
      torch._convert_indices_from_csr_to_coo(crow, col, out=crow)

    with et.assert_raises_message(
        RuntimeError,
        tpu=input_overlap_msg,
    ):
      torch._convert_indices_from_csr_to_coo(crow, col, out=col)

    expanded = torch.zeros((1,), dtype=torch.int64, device=et.device()).expand(
        2, 2
    )
    with et.assert_raises_message(
        RuntimeError,
        tpu="""convert_indices_from_csr_to_coo(): unsupported operation: more than one element of the written-to tensor refers to a single memory location""",
    ):
      torch._convert_indices_from_csr_to_coo(crow, col, out=expanded)

  @parameterized.named_parameters(
      ("total_nnz_zero", [0, 0], (0,)),
      ("nrows_zero", [0], (1,)),
  )
  @et.why_tpu_only(
      "CPU/CUDA return early on total_nnz == 0 or nrows == 0 before invoking"
      " copy_ on col_indices, whereas TorchTPU uniformly rejects shell"
      " col_indices up front."
  )
  def test_convert_indices_from_csr_to_coo_empty_shell_col_dtype(
      self, crow_vals, col_shape
  ):
    crow = torch.tensor(crow_vals, dtype=torch.int64, device=et.device())
    col = torch.zeros(col_shape, dtype=torch.uint8, device=et.device()).view(
        torch.float4_e2m1fn_x2
    )
    with et.assert_raises_message(
        NotImplementedError,
        tpu="""convert_indices_from_csr_to_coo(): not implemented for float4_e2m1fn_x2""",
    ):
      torch._convert_indices_from_csr_to_coo(crow, col)

  @et.why_tpu_only("Bounded dynamism is a TorchTPU feature.")
  def test_convert_indices_from_coo_to_csr_dynamic_bound_exceeds_int32(self):
    self_ph = tpu_torch_compile.dynamic_placeholder(
        [2], torch.int32, tpu_torch_compile.TensorBounds(([0], [1 << 31]))
    )
    with execution_mode.set_eager_mode(EagerMode._INTERNAL_COMPILE_FX_GRAPH):
      out_ph = torch._convert_indices_from_coo_to_csr(self_ph, size=4)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""convert_indices_from_coo_to_csr(): bounded dynamic dimension 0 upper bound 2147483648 exceeds int32 maximum""",
    ):
      tpu_torch_compile.build_mlir(
          [out_ph], [self_ph], use_stablehlo_bounds=True
      )

  @et.why_tpu_only("Bounded dynamism is a TorchTPU feature.")
  def test_convert_indices_from_csr_to_coo_dynamic_bounds_errors(self):
    crow_ph = tpu_torch_compile.dynamic_placeholder(
        [2], torch.int32, tpu_torch_compile.TensorBounds(([0], [1 << 31]))
    )
    col_ph = tpu_torch_compile.placeholder([2], torch.int32, False)
    with execution_mode.set_eager_mode(EagerMode._INTERNAL_COMPILE_FX_GRAPH):
      out_ph = torch._convert_indices_from_csr_to_coo(crow_ph, col_ph)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""convert_indices_from_csr_to_coo(): bounded dynamic dimension 0 upper bound 2147483648 exceeds int32 maximum""",
    ):
      tpu_torch_compile.build_mlir(
          [out_ph], [crow_ph, col_ph], use_stablehlo_bounds=True
      )

    crow_static_ph = tpu_torch_compile.placeholder([3], torch.int32, False)
    col_over_ph = tpu_torch_compile.dynamic_placeholder(
        [2], torch.int32, tpu_torch_compile.TensorBounds(([0], [1 << 31]))
    )
    with execution_mode.set_eager_mode(EagerMode._INTERNAL_COMPILE_FX_GRAPH):
      out_col_over_ph = torch._convert_indices_from_csr_to_coo(
          crow_static_ph, col_over_ph
      )
    with et.assert_raises_message(
        RuntimeError,
        tpu="""convert_indices_from_csr_to_coo(): bounded dynamic dimension 0 upper bound 2147483648 exceeds int32 maximum""",
    ):
      tpu_torch_compile.build_mlir(
          [out_col_over_ph],
          [crow_static_ph, col_over_ph],
          use_stablehlo_bounds=True,
      )

    crow_batch_ph = tpu_torch_compile.dynamic_placeholder(
        [2, 3], torch.int32, tpu_torch_compile.TensorBounds(([0], [1 << 30]))
    )
    col_batch_ph = tpu_torch_compile.dynamic_placeholder(
        [2, 2],
        torch.int32,
        tpu_torch_compile.TensorBounds(([0, 1], [1 << 30, 1 << 35])),
    )
    with execution_mode.set_eager_mode(EagerMode._INTERNAL_COMPILE_FX_GRAPH):
      out_overflow_ph = torch._convert_indices_from_csr_to_coo(
          crow_batch_ph, col_batch_ph
      )
    with et.assert_raises_message(
        RuntimeError,
        tpu="""convert_indices_from_csr_to_coo(): product of dimension sizes [1073741824, 34359738368] overflows as int64""",
    ):
      tpu_torch_compile.build_mlir(
          [out_overflow_ph],
          [crow_batch_ph, col_batch_ph],
          use_stablehlo_bounds=True,
      )


def _run_in_other_thread(fn):
  """Runs `fn` on a worker thread and re-raises any exception it produces."""
  other_error = []

  def worker():
    try:
      fn()
    except BaseException as exc:  # pylint: disable=broad-exception-caught
      # Propagate any worker-thread failure back to the test thread.
      other_error.append(exc)

  t = threading.Thread(target=worker)
  t.start()
  t.join()
  if other_error:
    raise other_error[0]


@absltest.skipIf(
    utils.get_torch_version() < (2, 12),
    "torch.accelerator.Graph requires PyTorch >= 2.12.",
)
class TpuGraphErrorsTest(et.TpuOnlyErrorTestBase):
  """Tests error messages for torch.accelerator.Graph on TPU."""

  def _device(self) -> torch.device:
    return torch.device("tpu", torch.accelerator.current_device_index())

  @parameterized.named_parameters(
      ("int64", torch.int64),
      ("uint8", torch.uint8),
  )
  @et.why_tpu_only("CUDA does not implement torch.accelerator.Graph.")
  def test_bincount_during_capture_error(self, dtype: torch.dtype):
    device = self._device()
    stream = torch.Stream(device=device)
    x = torch.tensor([0, 1], device=device, dtype=dtype)
    g = torch.accelerator.Graph()
    with stream, g:
      with et.assert_raises_message(
          RuntimeError,
          tpu="""bincount(): cannot run while capturing a graph because output size depends on tensor values""",
      ):
        x.bincount()
      # Must not invalidate capture (unlike CUDA for uint8 via `.item()`).
      y = x.to(torch.float32) + 1.0
    g.replay()
    utils.assert_close(y.cpu(), torch.tensor([1.0, 2.0]))

  @et.why_tpu_only("CUDA does not implement torch.accelerator.Graph.")
  def test_graph_errors_before_capture(self):
    device = self._device()
    stream = torch.Stream(device=device)
    g = torch.accelerator.Graph()

    with et.assert_raises_message(
        RuntimeError,
        tpu="""graphs must be captured on a non-default stream (after capture, they can be replayed on the default stream)""",
    ):
      g.capture_begin()

    with et.assert_raises_message(
        RuntimeError,
        tpu="""cannot call capture_end() without a matching capture_begin()""",
    ):
      g.capture_end()

    with et.assert_raises_message(
        RuntimeError,
        tpu="""cannot call instantiate() before capture_end()""",
    ):
      g.instantiate()

    with et.assert_raises_message(
        RuntimeError,
        tpu="""cannot replay a graph without a preceding successful capture""",
    ):
      g.replay()

    with et.assert_raises_message(
        RuntimeError,
        tpu="""cannot call pool() without a preceding successful capture""",
    ):
      g.pool()

    with et.assert_raises_message(
        RuntimeError,
        tpu="""cannot call debug_dump() without a preceding successful capture""",
    ):
      g.debug_dump("unused.mlir")

    with (
        stream,
        execution_mode.set_eager_mode(
            execution_mode.EagerMode._INTERNAL_COMPILE_FX_GRAPH
        ),
    ):
      with et.assert_raises_message(
          RuntimeError,
          tpu="""cannot capture a graph while tracing an FX graph""",
      ):
        g.capture_begin()

  @et.why_tpu_only("CUDA does not implement torch.accelerator.Graph.")
  def test_graph_errors_during_capture(self):
    device = self._device()
    stream = torch.Stream(device=device)
    other_stream = torch.Stream(device=device)
    x = torch.tensor([1.0, 2.0], device=device)

    g = torch.accelerator.Graph()
    with stream:
      g.capture_begin()
      try:
        with et.assert_raises_message(
            RuntimeError,
            tpu="""graph capture is already in progress""",
        ):
          g.capture_begin()
        with et.assert_raises_message(
            RuntimeError,
            tpu="""cannot begin a graph capture while another graph capture is in progress""",
        ):
          torch.accelerator.Graph().capture_begin()
        with other_stream:
          with et.assert_raises_message(
              RuntimeError,
              tpu="""capture must end on the same device and stream it began on""",
          ):
            g.capture_end()
          with et.assert_raises_message(
              NotImplementedError,
              tpu=f"""add(): multi-stream graph capture is not yet implemented; capture began on (device {device.index}, stream {stream.stream_id}), but an operation ran on device {device.index}, stream {other_stream.stream_id}""",
          ):
            x.add_(1.0)

        other_thread_error: list[BaseException] = []

        def end_on_other_thread():
          try:
            g.capture_end()
          except BaseException as exc:  # pylint: disable=broad-exception-caught
            other_thread_error.append(exc)

        t = threading.Thread(target=end_on_other_thread)
        t.start()
        t.join()
        self.assertLen(other_thread_error, 1)
        with et.assert_raises_message(
            RuntimeError,
            tpu="""capture must end on the same thread it began on""",
        ):
          raise other_thread_error[0]

        other_thread_reset_error: list[BaseException] = []

        def reset_on_other_thread():
          try:
            g.reset()
          # Capture any worker exception so the test thread can assert on it.
          except BaseException as exc:  # pylint: disable=broad-exception-caught
            other_thread_reset_error.append(exc)

        t_reset = threading.Thread(target=reset_on_other_thread)
        t_reset.start()
        t_reset.join()
        self.assertLen(other_thread_reset_error, 1)
        with et.assert_raises_message(
            RuntimeError,
            tpu="""cannot reset a graph being captured on another thread""",
        ):
          raise other_thread_reset_error[0]

        _ = x + 1.0
      finally:
        g.capture_end()

  @et.why_tpu_only("CUDA does not implement torch.accelerator.Graph.")
  def test_graph_errors_after_capture(self):
    device = self._device()
    stream = torch.Stream(device=device)
    x = torch.tensor([1.0, 2.0], device=device)

    g = torch.accelerator.Graph()
    with stream, g:
      _ = x + 1.0

    with stream:
      with et.assert_raises_message(
          RuntimeError,
          tpu="""this Graph instance already owns a captured graph; call reset() or create a new Graph instance before capturing again""",
      ):
        g.capture_begin()

    with et.assert_raises_message(
        RuntimeError,
        tpu="""cannot call instantiate() explicitly because the captured graph was already instantiated and discarded (pass keep_graph=True or call enable_debug_mode() before capture_end())""",
    ):
      g.instantiate()

    g.enable_debug_mode()
    with et.assert_raises_message(
        RuntimeError,
        tpu="""cannot call instantiate() explicitly because the captured graph was already instantiated and discarded (pass keep_graph=True or call enable_debug_mode() before capture_end())""",
    ):
      g.instantiate()

    with execution_mode.set_eager_mode(
        execution_mode.EagerMode._INTERNAL_COMPILE_FX_GRAPH
    ):
      with et.assert_raises_message(
          RuntimeError,
          tpu="""cannot replay a graph while tracing an FX graph""",
      ):
        g.replay()

    kept_graph = torch.accelerator.Graph(keep_graph=True)
    with stream, kept_graph:
      _ = x + 1.0
    bad_path = os.path.join(
        self.create_tempdir().full_path, "missing_dir", "dump.mlir"
    )
    for invalid_path in (bad_path, "", os.path.join(bad_path, "")):
      with self.subTest(invalid_path=invalid_path):
        with et.assert_raises_message(
            RuntimeError,
            tpu=re.compile(
                r"^cannot write debug_dump\(\) path"
                rf" '{re.escape(invalid_path)}': .+"
            ),
        ):
          kept_graph.debug_dump(invalid_path)

    with et.assert_raises_message(
        RuntimeError,
        tpu=re.compile(r"^cannot write debug_dump\(\) path '/dev/full': .+"),
    ):
      kept_graph.debug_dump("/dev/full")

    host_abort = torch.tensor([1.0, 2.0]).pin_memory()

    g_abort = torch.accelerator.Graph()
    with stream:
      g_abort.capture_begin()
      aborted_y = x + 1.0
      aborted_host_w = host_abort.to(device, non_blocking=True)
      g_abort.reset()
    with et.assert_raises_message(
        RuntimeError,
        tpu="""cannot use a tensor created during an aborted graph capture""",
    ):
      _ = aborted_y.cpu()
    with et.assert_raises_message(
        RuntimeError,
        tpu="""cannot use a tensor created during an aborted graph capture""",
    ):
      _ = aborted_host_w.cpu()

    _ensure_ao_ops_registered()
    x_pin = torch.tensor([1.0, 2.0], device=device)
    g_pin = torch.accelerator.Graph()
    with stream, g_pin:
      _ = x_pin + 1.0
    x_pin.copy_(torch.ops.ao.offload(x_pin))
    with et.assert_raises_message(
        RuntimeError,
        tpu="""cannot replay a graph because an input tensor's host-pinning placement changed after capture""",
    ):
      g_pin.replay()

    x_layout = torch.ones((128, 128), device=device)
    g_layout = torch.accelerator.Graph()
    with stream, g_layout:
      y_layout = x_layout + 1.0
    g_layout.replay()
    col_major = torch.tpu.TpuLayout(minor_to_major=[0, 1], tiles=[[8, 128]])
    with torch.tpu.LayoutContext(col_major):
      x_col = torch.full((128, 128), 3.0).to(device)
    x_layout.copy_(x_col)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""cannot replay a graph because an input tensor's on-device layout changed after capture""",
    ):
      g_layout.replay()
    # A failed replay must leave previously replayed output values intact.
    self.assertEqual(y_layout[0, 0].item(), 2.0)

  @et.why_tpu_only("CUDA does not implement torch.accelerator.Graph.")
  def test_replay_storage_resized_errors(self):
    device = self._device()
    stream = torch.Stream(device=device)

    x_in = torch.tensor([1.0, 2.0], device=device)
    g_in = torch.accelerator.Graph()
    with stream, g_in:
      _ = x_in + 1.0
    x_in.resize_(4)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""cannot replay a graph because an input tensor storage was resized from 8 to 16 bytes after capture""",
    ):
      g_in.replay()

    x_out = torch.tensor([1.0, 2.0], device=device)
    g_out = torch.accelerator.Graph()
    with stream, g_out:
      y_out = x_out + 1.0
    y_out.resize_(4)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""cannot replay a graph because an output tensor storage was resized from 8 to 16 bytes after capture""",
    ):
      g_out.replay()

    # Use pin_memory=True so the pinned storage is resizable (tensor.pin_memory()
    # creates a non-resizable storage).
    host = torch.ones(4, pin_memory=True)
    x_host = torch.zeros(4, device=device)
    g_host = torch.accelerator.Graph()
    with stream, g_host:
      x_host.copy_(host, non_blocking=True)
    # The replay would read 16 bytes from the storage of `host`.
    host.untyped_storage().resize_(8)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""cannot replay a graph because the storage of a pinned CPU tensor that capture copied to the device was resized to 8 bytes after capture, but the copy reads 16 bytes""",
    ):
      g_host.replay()

    host_shared = torch.ones(4).pin_memory()
    x_shared = torch.zeros(4, device=device)
    g_shared = torch.accelerator.Graph()
    with stream, g_shared:
      x_shared.copy_(host_shared, non_blocking=True)
    host_shared.share_memory_()
    with et.assert_raises_message(
        RuntimeError,
        tpu="""cannot replay a graph because a CPU tensor that capture copied to the device is no longer pinned""",
    ):
      g_shared.replay()

  @et.why_tpu_only("CUDA does not implement torch.accelerator.Graph.")
  def test_invalidating_operations_during_capture(self):
    device = self._device()
    stream = torch.Stream(device=device)
    x = torch.tensor([1.0, 2.0], device=device)
    scalar = torch.tensor(1.0, device=device)
    mask = torch.tensor([True, False], device=device)
    pinned = torch.zeros(2).pin_memory()
    event = torch.Event(device=device, enable_timing=True)
    event.record()
    event2 = torch.Event(device=device, enable_timing=True)
    event2.record()

    other_graph = torch.accelerator.Graph()
    with stream, other_graph:
      _ = x * 2.0

    cases = (
        (
            torch.accelerator.synchronize,
            (
                "cannot materialize tensors or synchronize streams while"
                " capturing a graph"
            ),
            (
                "cannot materialize tensors or synchronize streams while"
                " capturing a graph"
            ),
        ),
        (
            scalar.item,
            (
                "local_scalar_dense(): cannot read the value of a tensor while"
                " capturing a graph"
            ),
            "cannot read the value of a tensor while capturing a graph",
        ),
        (
            lambda: torch.unique(x),
            (
                "unique2(): cannot materialize tensors or synchronize streams"
                " while capturing a graph"
            ),
            (
                "cannot materialize tensors or synchronize streams while"
                " capturing a graph"
            ),
        ),
        (
            lambda: x.masked_fill(mask, scalar),
            (
                "masked_fill(): cannot materialize tensors or synchronize"
                " streams while capturing a graph"
            ),
            (
                "cannot materialize tensors or synchronize streams while"
                " capturing a graph"
            ),
        ),
        (
            other_graph.replay,
            "cannot replay a graph while capturing a graph",
            "cannot replay a graph while capturing a graph",
        ),
        (
            event.query,
            "cannot query events while capturing a graph",
            "cannot query events while capturing a graph",
        ),
        (
            lambda: _run_in_other_thread(event.query),
            "cannot query events while capturing a graph",
            "cannot query events while capturing a graph",
        ),
        (
            lambda: event.elapsed_time(event2),
            "cannot query events while capturing a graph",
            "cannot query events while capturing a graph",
        ),
        (
            stream.query,
            "cannot query streams while capturing a graph",
            "cannot query streams while capturing a graph",
        ),
        (
            event.synchronize,
            "cannot synchronize events while capturing a graph",
            "cannot synchronize events while capturing a graph",
        ),
        (
            lambda: x.copy_(pinned),
            (
                "copy_(): cannot copy a CPU tensor to a TPU tensor"
                " synchronously while capturing a graph; use non_blocking=True"
            ),
            (
                "cannot copy a CPU tensor to a TPU tensor synchronously while"
                " capturing a graph; use non_blocking=True"
            ),
        ),
        (
            lambda: pinned.copy_(x),
            (
                "copy_(): cannot copy a TPU tensor to a CPU tensor"
                " synchronously while capturing a graph"
            ),
            (
                "cannot copy a TPU tensor to a CPU tensor synchronously while"
                " capturing a graph"
            ),
        ),
    )

    for call, call_msg, cause_msg in cases:
      with self.subTest(call_msg=call_msg):
        g = torch.accelerator.Graph()
        with stream:
          g.capture_begin()
          try:
            with et.assert_raises_message(RuntimeError, tpu=call_msg):
              call()
            with et.assert_raises_message(
                RuntimeError,
                tpu=f"""graph capture failed because of an earlier error during capture: {cause_msg}""",
            ):
              g.capture_end()
          finally:
            g.reset()

    g_wait = torch.accelerator.Graph()
    with stream:
      g_wait.capture_begin()
      try:
        with et.assert_raises_message(
            NotImplementedError,
            tpu="""cross-stream waits in captured graphs are not supported yet""",
        ):
          stream.wait_event(event)
        with et.assert_raises_message(
            RuntimeError,
            tpu="""graph capture failed because of an earlier error during capture: cross-stream waits in captured graphs are not supported yet""",
        ):
          g_wait.capture_end()
      finally:
        g_wait.reset()

  @et.why_tpu_only("CUDA does not implement torch.accelerator.Graph.")
  def test_non_invalidating_and_cow_errors_during_capture(self):
    device = self._device()
    device_idx = torch.accelerator.current_device_index()
    stream = torch.Stream(device=device)
    other_stream = torch.Stream(device=device)
    x = torch.ones(2, device=device)
    pinned = torch.zeros(2).pin_memory()
    pinned_scalar = torch.zeros(1).pin_memory()

    torch.manual_seed(1234)
    generator = torch.tpu.default_generators[device_idx]
    offset_before = generator.get_offset()
    rng_state = generator.get_state()

    cow_base = torch.tensor([1.0, 2.0], device=device)
    lazy = torch._lazy_clone(cow_base)
    recorded_event = torch.Event(device=device)
    recorded_event.record(stream)

    dynamic_x = torch.ones(4, device=device)
    dynamism.mark_dynamic(dynamic_x, 0, 2, 8)

    @torch.compile(backend="tpu", fullgraph=True)
    def compiled_fn(t):
      return t + 1.0

    @torch.compile(backend="tpu", fullgraph=True)
    def compiled_const():
      return torch.ones(2, device=device)

    _ = compiled_fn(x)
    _ = compiled_const()
    torch.accelerator.synchronize()
    g = torch.accelerator.Graph()
    with stream, g:
      with et.assert_raises_message(
          NotImplementedError,
          tpu="""add(): cannot read a copy-on-write tensor storage while capturing a graph""",
      ):
        _ = lazy + 1.0

      with et.assert_raises_message(
          NotImplementedError,
          tpu="""fill_(): cannot write to a copy-on-write tensor storage while capturing a graph""",
      ):
        lazy.fill_(3.0)

      with et.assert_raises_message(
          NotImplementedError,
          tpu="""recording events while capturing a graph is not supported yet""",
      ):
        recorded_event.record(stream)

      with et.assert_raises_message(
          NotImplementedError,
          tpu="""recording events while capturing a graph is not supported yet""",
      ):
        stream.wait_stream(other_stream)

      with et.assert_raises_message(
          NotImplementedError,
          tpu="""recording events while capturing a graph is not supported yet""",
      ):
        other_stream.wait_stream(stream)

      with et.assert_raises_message(
          RuntimeError,
          tpu="""storage(): cannot allocate an untyped storage while capturing a graph""",
      ):
        torch.UntypedStorage(16, device=device)

      with et.assert_raises_message(
          RuntimeError,
          tpu="""resize_(): cannot resize a tensor storage created before graph capture while capturing a graph""",
      ):
        x.resize_(4)

      with et.assert_raises_message(
          RuntimeError,
          tpu="""untyped_storage_resize_(): cannot resize a tensor storage created before graph capture while capturing a graph""",
      ):
        x.untyped_storage().resize_(16)

      with et.assert_raises_message(
          RuntimeError,
          tpu="""mark_dynamic(): cannot mark a tensor dynamic while capturing a graph""",
      ):
        dynamism.mark_dynamic(x, 0, 2, 4)

      with et.assert_raises_message(
          NotImplementedError,
          tpu="""add(): cannot capture a graph over a tensor with a dynamic shape""",
      ):
        _ = dynamic_x + 1.0

      y = x + 1.0
      with other_stream:
        with et.assert_raises_message(
            NotImplementedError,
            tpu=f"""empty(): multi-stream graph capture is not yet implemented; capture began on (device {stream.device_index}, stream {stream.stream_id}), but an operation ran on device {other_stream.device_index}, stream {other_stream.stream_id}""",
        ):
          _ = x.neg()
        with et.assert_raises_message(
            NotImplementedError,
            tpu=f"""copy_(): multi-stream graph capture is not yet implemented; capture began on (device {stream.device_index}, stream {stream.stream_id}), but an operation ran on device {other_stream.device_index}, stream {other_stream.stream_id}""",
        ):
          x.copy_(y)
        with et.assert_raises_message(
            NotImplementedError,
            tpu=f"""copy_(): multi-stream graph capture is not yet implemented; capture began on (device {stream.device_index}, stream {stream.stream_id}), but an operation ran on device {other_stream.device_index}, stream {other_stream.stream_id}""",
        ):
          x.copy_(pinned, non_blocking=True)
        with et.assert_raises_message(
            NotImplementedError,
            tpu=f"""execute(): failed to prepare compiled mode arguments: failed to get buffer from argument tensor (shape=[2], strides=[1], numel=2, dtype=float32, device={device}, is_contiguous=1, is_cpu=0, is_cuda=0, is_meta=0, has_storage=1, storage_offset=0): multi-stream graph capture is not yet implemented; capture began on (device {stream.device_index}, stream {stream.stream_id}), but an operation ran on device {other_stream.device_index}, stream {other_stream.stream_id}""",
        ):
          _ = compiled_fn(x)
        with et.assert_raises_message(
            NotImplementedError,
            tpu=f"""execute(): multi-stream graph capture is not yet implemented; capture began on (device {stream.device_index}, stream {stream.stream_id}), but an operation ran on device {other_stream.device_index}, stream {other_stream.stream_id}""",
        ):
          _ = compiled_const()

      with et.assert_raises_message(
          RuntimeError,
          tpu="""copy_(): cannot copy a CPU tensor to a TPU tensor while capturing a graph unless the CPU tensor is pinned; use tensor.pin_memory()""",
      ):
        x.copy_(torch.zeros(2), non_blocking=True)

      with et.assert_raises_message(
          RuntimeError,
          tpu="""copy_(): cannot copy a pinned CPU tensor to a TPU tensor while capturing a graph if the copy broadcasts it, it is not contiguous, or a blocking copy converts its dtype, as the copy then transfers a temporary CPU tensor that is not pinned""",
      ):
        x.copy_(pinned_scalar, non_blocking=True)

      with et.assert_raises_message(
          RuntimeError,
          tpu="""copy_(): copying a TPU tensor to a pinned CPU tensor without blocking while capturing a graph is not supported""",
      ):
        pinned.copy_(x, non_blocking=True)

      with et.assert_raises_message(
          RuntimeError,
          tpu="""to_copy(): cannot copy a TPU tensor to a CPU tensor while capturing a graph when the copy transfers unpinned memory""",
      ):
        _run_in_other_thread(x.cpu)

      with et.assert_raises_message(
          RuntimeError,
          tpu="""cannot construct a new generator while capturing a graph""",
      ):
        torch.Generator(device=device)

      with et.assert_raises_message(
          RuntimeError,
          tpu="""set_current_seed(): cannot set the seed of a generator while capturing a graph, except to its current seed""",
      ):
        generator.manual_seed(4321)

      with et.assert_raises_message(
          RuntimeError,
          tpu="""set_offset(): cannot set the offset of a generator while capturing a graph""",
      ):
        generator.set_offset(0)

      with et.assert_raises_message(
          RuntimeError,
          tpu="""clone_state(): cannot clone a generator while capturing a graph""",
      ):
        _ = generator.clone_state()

      with et.assert_raises_message(
          RuntimeError,
          tpu="""get_offset(): cannot read the offset of a generator while capturing a graph""",
      ):
        generator.get_offset()

      with et.assert_raises_message(
          RuntimeError,
          tpu="""seed(): cannot seed a generator randomly while capturing a graph""",
      ):
        generator.seed()

      with et.assert_raises_message(
          RuntimeError,
          tpu="""get_state(): cannot read the state of a generator while capturing a graph""",
      ):
        generator.get_state()

      with et.assert_raises_message(
          RuntimeError,
          tpu="""set_state(): cannot set the state of a generator while capturing a graph""",
      ):
        generator.set_state(rng_state)

      with execution_mode.set_eager_mode(EagerMode._INTERNAL_COMPILE_FX_GRAPH):
        with et.assert_raises_message(
            RuntimeError,
            tpu="""cannot use a tensor accessed by a graph capture in progress""",
        ):
          _ = x.cpu()

      _ = x + 1.0

    # Rejected ops must leave tensor contents and generator state untouched.
    utils.assert_close(x.cpu(), torch.ones(2))
    self.assertEqual(generator.get_offset(), offset_before)
    self.assertTrue(torch.equal(generator.get_state(), rng_state))

    # Re-recording an existing event during capture must not free its snapshot.
    recorded_event.synchronize()

    try:
      g_gen = torch.accelerator.Graph()
      with stream, g_gen:
        # capture_begin() pre-initializes default generators; reset them during
        # capture to verify uninitialized capture access raises cleanly.
        tt_testing.reset_default_device_generators()
        with et.assert_raises_message(
            RuntimeError,
            tpu="""manual_seed(): cannot initialize the default generator while capturing a graph""",
        ):
          torch.tpu.manual_seed(4321)
    finally:
      tt_testing.reset_default_device_generators()

  @parameterized.named_parameters(
      ("keep_created", False),
      ("delete_created", True),
  )
  @et.why_tpu_only("CUDA does not implement torch.accelerator.Graph.")
  def test_lazy_clone_created_tensor_during_capture_error(
      self, delete_created: bool
  ):
    device = self._device()
    stream = torch.Stream(device=device)
    x = torch.ones(2, device=device)

    # Lazily cloning a tensor created during capture fails at capture_end() and
    # poisons both tensors' shared slot (including when the original created
    # tensor is deleted before capture_end() so only the COW alias remains).
    g_lazy = torch.accelerator.Graph()
    with stream:
      g_lazy.capture_begin()
      created = x + 1.0
      cloned = torch._lazy_clone(created)
      if delete_created:
        del created
      with et.assert_raises_message(
          NotImplementedError,
          tpu="""cannot capture a graph that lazily clones a tensor""",
      ):
        g_lazy.capture_end()
    with et.assert_raises_message(
        RuntimeError,
        tpu="""cannot use a tensor created during an aborted graph capture""",
    ):
      _ = cloned.cpu()

  @et.why_tpu_only("CUDA does not implement torch.accelerator.Graph.")
  def test_lazy_clone_read_only_input_during_capture_error(self):
    device = self._device()
    stream = torch.Stream(device=device)

    # Lazily cloning a read-only pre-existing tensor during capture is also
    # rejected at capture_end().
    read_only_input = torch.tensor([1.0, 2.0], device=device)
    g_lazy_input = torch.accelerator.Graph()
    with stream:
      g_lazy_input.capture_begin()
      _ = read_only_input + 1.0
      cloned_input = torch._lazy_clone(read_only_input)
      with et.assert_raises_message(
          NotImplementedError,
          tpu="""cannot capture a graph that lazily clones a tensor""",
      ):
        g_lazy_input.capture_end()
    self.assertEqual(read_only_input.cpu().tolist(), [1.0, 2.0])
    self.assertEqual(cloned_input.cpu().tolist(), [1.0, 2.0])
    read_only_input.fill_(5.0)
    self.assertEqual(cloned_input.cpu().tolist(), [1.0, 2.0])
    del cloned_input

  @et.why_tpu_only("CUDA does not implement torch.accelerator.Graph.")
  def test_tpu_stream_query_errors(self):
    device = self._device()
    tpu_stream = torch.tpu.Stream(device=device)
    g = torch.accelerator.Graph()
    with tpu_stream:
      g.capture_begin()
      ended = False
      try:
        with et.assert_raises_message(
            RuntimeError,
            tpu="""cannot query streams while capturing a graph""",
        ):
          tpu_stream.query()
        with et.assert_raises_message(
            RuntimeError,
            tpu="""graph capture failed because of an earlier error during capture: cannot query streams while capturing a graph""",
        ):
          g.capture_end()
        ended = True
      finally:
        if not ended:
          g.reset()


class TpuProfilerConfigErrorsTest(et.TpuOnlyErrorTestBase):

  @et.why_tpu_only("TpuProfilerConfig is a TPU-specific profiler config.")
  def test_tpu_profiler_config_worker_rank_not_str(self):
    bad_rank: Any = 3
    with et.assert_raises_message(
        TypeError,
        tpu="""TpuProfilerConfig(): expected worker_rank to be a str, got int""",
    ):
      torch.tpu.profiler.TpuProfilerConfig(worker_rank=bad_rank)

  @parameterized.named_parameters(
      dict(testcase_name="colon", worker_rank="worker:1"),
      dict(testcase_name="comma", worker_rank="worker,1"),
  )
  @et.why_tpu_only("TpuProfilerConfig is a TPU-specific profiler config.")
  def test_tpu_profiler_config_worker_rank_invalid_characters(
      self, worker_rank
  ):
    with et.assert_raises_message(
        ValueError,
        tpu=f"""TpuProfilerConfig(): expected worker_rank to contain no ':' or ',', got '{worker_rank}'""",
    ):
      torch.tpu.profiler.TpuProfilerConfig(worker_rank=worker_rank)

  @et.why_tpu_only("TpuProfilerConfig is a TPU-specific profiler config.")
  def test_tpu_profiler_config_experimental_option_clashes_with_stable(self):
    with et.assert_raises_message(
        ValueError,
        tpu="""TpuProfilerConfig(): expected experimental option key to not clash with a stable option, got 'run_dir'""",
    ):
      torch.tpu.profiler.TpuProfilerConfig(
          experimental_options={"run_dir": "/tmp"}
      )

  @parameterized.named_parameters(
      dict(testcase_name="colon", key="invalid:key"),
      dict(testcase_name="comma", key="invalid,key"),
  )
  @et.why_tpu_only("TpuProfilerConfig is a TPU-specific profiler config.")
  def test_tpu_profiler_config_experimental_option_invalid_characters(
      self, key
  ):
    with et.assert_raises_message(
        ValueError,
        tpu=f"""TpuProfilerConfig(): expected experimental option key to contain no ':' or ',', got '{key}'""",
    ):
      torch.tpu.profiler.TpuProfilerConfig(experimental_options={key: "value"})


@utils.skip_if_torch_lt((2, 16), require_attr="nn.functional.quantize_tensor")
class QuantizeTensorTpuErrorsTest(et.TpuOnlyErrorTestBase):
  """TPU-only bounded-dynamism error tests for aten::_quantize_tensor."""

  @parameterized.named_parameters(
      dict(
          testcase_name="dynamic_quantized_dim",
          shape=(64, 2, 32),
          mark_dim=1,
          min_val=2,
          max_val=4,
          reshape_2d=True,
          swizzle_name="NO_SWIZZLE",
          expected_tpu="""quantize_tensor(): failed to compile traversal: expected quantized dimension 1 to be static, got dynamic""",
      ),
      dict(
          testcase_name="dynamic_swizzled_matrix_dim",
          shape=(64, 64),
          mark_dim=0,
          min_val=32,
          max_val=128,
          reshape_2d=False,
          swizzle_name="SWIZZLE_32_4_4",
          expected_tpu="""quantize_tensor(): failed to compile traversal: expected swizzled scale tensor to have static matrix dimensions, got dynamic""",
      ),
  )
  @et.why_tpu_only("Bounded dynamism is a TorchTPU feature.")
  def test_quantize_tensor_dynamic_unsupported(
      self,
      shape: tuple[int, ...],
      mark_dim: int,
      min_val: int,
      max_val: int,
      reshape_2d: bool,
      swizzle_name: str,
      expected_tpu: str,
  ):
    nn_functional = torch.nn.functional
    x = torch.randn(shape, dtype=torch.bfloat16, device=et.device())
    torch._dynamo.mark_dynamic(x, mark_dim, min=min_val, max=max_val)

    def fn(tensor):
      t = tensor.reshape(64, -1) if reshape_2d else tensor
      return nn_functional.quantize_tensor(
          t,
          dim=(-2, -1),
          scaling_type=nn_functional.ScalingType.BlockWise1x32,
          qdata_dtype=torch.float8_e4m3fn,
          scaling_algorithm=nn_functional.ScalingAlgorithm.MXFP_E8M0_RU,
          swizzle_type=getattr(nn_functional.SwizzleType, swizzle_name),
      )

    compiled = torch.compile(fn, backend="tpu", dynamic=None)
    with et.assert_raises_message(NotImplementedError, tpu=expected_tpu):
      compiled(x)


class ScaledMmV2TpuOnlyErrorTest(et.TpuOnlyErrorTestBase):

  @et.why_tpu_only(
      "CUDA requires SWIZZLE_32_4_4 for blockwise scaling; NO_SWIZZLE"
      " contraction-dimension divisibility checks are TPU-specific."
  )
  def test_scaled_mm_v2_non_divisible_k_blockwise(self):
    dev = et.device()
    mat1_16 = torch.randn(16, 16, device=dev).to(torch.float8_e4m3fn)
    mat2_16 = torch.randn(16, 16, device=dev).to(torch.float8_e4m3fn)
    sa = [torch.ones(16, 1, dtype=torch.float32, device=dev)]
    sb = [torch.ones(1, 16, dtype=torch.float32, device=dev)]
    with et.assert_raises_message(
        NotImplementedError,
        tpu="""scaled_mm_v2(): expected unpacked contraction dimension to be divisible by 32, got 16""",
    ):
      torch._scaled_mm_v2(
          mat1_16, mat2_16, sa, [3], [0], sb, [3], [0], None, None
      )

  @et.why_tpu_only(
      "CUDA requires SWIZZLE_32_4_4 for blockwise scaling; NO_SWIZZLE exact 2D"
      " scale orientation checks ([M, K/B] and [K/B, N]) are TPU-specific."
  )
  def test_scaled_mm_v2_no_swizzle_blockwise_wrong_2d_shape(self):
    dev = et.device()
    m, k, n = 16, 64, 32
    mat1 = torch.randn(m, k, device=dev).to(torch.float8_e4m3fn)
    mat2 = torch.randn(k, n, device=dev).to(torch.float8_e4m3fn)
    sa_bad = [torch.ones(k // 32, m, dtype=torch.float32, device=dev)]
    sb_ok = [torch.ones(k // 32, n, dtype=torch.float32, device=dev)]
    with et.assert_raises_message(
        RuntimeError,
        tpu="""scaled_mm_v2(): expected scale_a to have shape [16, 2], got [2, 16]""",
    ):
      torch._scaled_mm_v2(
          mat1, mat2, sa_bad, [3], [0], sb_ok, [3], [0], None, None
      )

  @et.why_tpu_only(
      "CUDA ignores swizzle_a/swizzle_b for TensorWise and RowWise recipes,"
      " whereas TPU validates them strictly."
  )
  def test_scaled_mm_v2_swizzle_on_non_blockwise(self):
    dev = et.device()
    mat1 = torch.randn(16, 16, device=dev).to(torch.float8_e4m3fn)
    mat2 = torch.randn(16, 16, device=dev).to(torch.float8_e4m3fn)
    sa = [torch.ones(1, dtype=torch.float32, device=dev)]
    sb = [torch.ones(1, dtype=torch.float32, device=dev)]
    with et.assert_raises_message(
        RuntimeError,
        tpu="""scaled_mm_v2(): swizzle type SWIZZLE_32_4_4 is only supported with BlockWise1x32 or BlockWise1x16""",
    ):
      torch._scaled_mm_v2(mat1, mat2, sa, [0], [1], sb, [0], [0], None, None)

  @et.why_tpu_only(
      "CUDA ignores the secondary swizzle entry for two-level NVFP4 scaling,"
      " whereas TPU requires it to be NO_SWIZZLE."
  )
  def test_scaled_mm_v2_invalid_secondary_swizzle(self):
    dev = et.device()
    mat1 = torch.zeros((128, 64), dtype=torch.uint8, device=dev).view(
        torch.float4_e2m1fn_x2
    )
    mat2 = (
        torch.zeros((128, 64), dtype=torch.uint8, device=dev)
        .view(torch.float4_e2m1fn_x2)
        .t()
    )
    sa_blk = torch.ones(1024, dtype=torch.float8_e4m3fn, device=dev)
    sb_blk = torch.ones(1024, dtype=torch.float8_e4m3fn, device=dev)
    g = torch.ones(1, dtype=torch.float32, device=dev)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""scaled_mm_v2(): expected secondary swizzle for scale_a to be NO_SWIZZLE, got 1""",
    ):
      torch._scaled_mm_v2(
          mat1,
          mat2,
          [sa_blk, g],
          [2, 0],
          [1, 1],
          [sb_blk, g],
          [2, 0],
          [1, 0],
          None,
          torch.bfloat16,
      )

  @et.why_tpu_only(
      "TPU supports TensorWise FP4 and validates FP4/FP8 operand pairing"
      " upfront; CUDA check_tensorwise_recipe rejects all TensorWise FP4 inputs"
      " unconditionally (even valid FP4xFP4), and CUDA FP4 blockwise requires"
      " SM100."
  )
  def test_scaled_mm_v2_mixed_fp4_fp8(self):
    dev = et.device()
    mat1_fp4 = torch.zeros((16, 16), dtype=torch.uint8, device=dev).view(
        torch.float4_e2m1fn_x2
    )
    mat2_fp8 = torch.randn(16, 16, device=dev).to(torch.float8_e4m3fn)
    sa = [torch.ones(1, dtype=torch.float32, device=dev)]
    sb = [torch.ones(1, dtype=torch.float32, device=dev)]
    with et.assert_raises_message(
        RuntimeError,
        tpu="""scaled_mm_v2(): expected self and mat2 to both be float4_e2m1fn_x2 or both be float8, got float4_e2m1fn_x2 and float8_e4m3fn""",
    ):
      torch._scaled_mm_v2(
          mat1_fp4, mat2_fp8, sa, [0], [0], sb, [0], [0], None, None
      )

  @et.why_tpu_only(
      "TPU supports TensorWise FP4 and rejects omitted out_dtype for"
      " float4_e2m1fn_x2 upfront (packed FP4 outputs are unsupported); CUDA"
      " rejects TensorWise FP4 unconditionally regardless of out_dtype."
  )
  def test_scaled_mm_v2_fp4_omitted_out_dtype(self):
    dev = et.device()
    mat1 = torch.zeros((16, 16), dtype=torch.uint8, device=dev).view(
        torch.float4_e2m1fn_x2
    )
    mat2 = (
        torch.zeros((15, 16), dtype=torch.uint8, device=dev)
        .view(torch.float4_e2m1fn_x2)
        .t()
    )
    sa = [torch.ones(1, dtype=torch.float32, device=dev)]
    sb = [torch.ones(1, dtype=torch.float32, device=dev)]
    with et.assert_raises_message(
        RuntimeError,
        tpu="""scaled_mm_v2(): expected out dtype to be float32, bfloat16, or float16, got float4_e2m1fn_x2""",
    ):
      torch._scaled_mm_v2(mat1, mat2, sa, [0], [0], sb, [0], [0], None, None)

  @et.why_tpu_only(
      "TPU supports TensorWise FP4 and unpacks float4_e2m1fn_x2 along the"
      " stride-1 dimension via ResolveTpuLayout, validating K-axis packing"
      " upfront; CUDA rejects TensorWise FP4 unconditionally regardless of"
      " strides and requires SM100 for blockwise FP4."
  )
  def test_scaled_mm_v2_fp4_non_k_packed(self):
    dev = et.device()
    mat1_ok = torch.zeros((16, 16), dtype=torch.uint8, device=dev).view(
        torch.float4_e2m1fn_x2
    )
    mat1_bad = mat1_ok.t()
    mat2_ok = (
        torch.zeros((16, 16), dtype=torch.uint8, device=dev)
        .view(torch.float4_e2m1fn_x2)
        .t()
    )
    sa = [torch.ones(1, dtype=torch.float32, device=dev)]
    sb = [torch.ones(1, dtype=torch.float32, device=dev)]
    with et.assert_raises_message(
        RuntimeError,
        tpu="""scaled_mm_v2(): expected float4_e2m1fn_x2 self to be packed along contraction dimension 1 (unpacked shape [16, 32]), got [32, 16]""",
    ):
      torch._scaled_mm_v2(
          mat1_bad, mat2_ok, sa, [0], [0], sb, [0], [0], None, None
      )

  @et.why_tpu_only("Bounded dynamism is TPU-specific.")
  def test_scaled_mm_v2_dynamic_k_blockwise(self):
    with execution_mode.set_eager_mode(EagerMode.DEFER_AND_FUSE):
      dev = et.device()
      mat1 = torch.randn(16, 64, device=dev).to(torch.float8_e4m3fn)
      mat2 = torch.randn(64, 16, device=dev).to(torch.float8_e4m3fn)
      sa = [torch.ones(16, 2, dtype=torch.float32, device=dev)]
      sb = [torch.ones(2, 16, dtype=torch.float32, device=dev)]
      dynamism.mark_dynamic(mat1, 1, 32, 128)
      dynamism.mark_dynamic(mat2, 0, 32, 128)
      with et.assert_raises_message(
          NotImplementedError,
          tpu="""scaled_mm_v2(): dynamic dimension 1 is not supported for blockwise scaling""",
      ):
        torch._scaled_mm_v2(
            mat1, mat2, sa, [3], [0], sb, [3], [0], None, None
        ).cpu()

  @et.why_tpu_only(
      "CUDA rejects non-contiguous zero-stride expanded inputs before computing"
      " swizzled scale element counts; TPU computes the exact 128-bit expected"
      " element count without signed int64 overflow."
  )
  def test_scaled_mm_v2_swizzled_scale_large_expanded_no_overflow(self):
    dev = et.device()
    k = (1 << 63) - 16
    mat1 = torch.empty((1, 1), dtype=torch.float8_e4m3fn, device=dev).expand(
        1, k
    )
    mat2 = torch.empty((1, 1), dtype=torch.float8_e4m3fn, device=dev).expand(
        k, 1
    )
    # Previously, SwizzledScaleNumel(1, (2^59 - 1)) = 2^66 wrapped to 0 in
    # signed int64_t, which would have matched a 0-element scale_a.
    sa = [torch.empty(0, dtype=torch.float32, device=dev)]
    sb = [torch.empty(0, dtype=torch.float32, device=dev)]
    with et.assert_raises_message(
        RuntimeError,
        tpu="""scaled_mm_v2(): expected swizzled scale_a to have 73786976294838206464 elements, got 0""",
    ):
      torch._scaled_mm_v2(mat1, mat2, sa, [2], [1], sb, [2], [1], None, None)

  @et.why_tpu_only("Bounded dynamism is TPU-specific.")
  def test_scaled_mm_v2_dynamic_swizzled_scale(self):
    with execution_mode.set_eager_mode(EagerMode.DEFER_AND_FUSE):
      dev = et.device()
      mat1 = torch.randn(128, 128, device=dev).to(torch.float8_e4m3fn)
      mat2 = torch.randn(128, 128, device=dev).to(torch.float8_e4m3fn)
      sa = torch.ones(512, dtype=torch.float8_e8m0fnu, device=dev)
      sb = torch.ones(512, dtype=torch.float8_e8m0fnu, device=dev)
      dynamism.mark_dynamic(sa, 0, 512, 1024)
      with et.assert_raises_message(
          NotImplementedError,
          tpu="""scaled_mm_v2(): dynamic swizzled scale tensor is not supported""",
      ):
        torch._scaled_mm_v2(
            mat1, mat2, [sa], [3], [1], [sb], [3], [1], None, None
        ).cpu()


class MedianTpuErrorTest(et.TpuOnlyErrorTestBase):
  """TPU-only error tests for median."""

  @parameterized.named_parameters(
      ("global", torch.median),
      ("dim", lambda x: torch.median(x, dim=0)[0]),
  )
  @et.why_tpu_only("Bounded dynamism is a TorchTPU feature.")
  def test_median_dynamic_bound_exceeds_int32(self, fn):
    ph = tpu_torch_compile.dynamic_placeholder(
        [2], torch.float32, tpu_torch_compile.TensorBounds(([0], [1 << 31]))
    )
    with execution_mode.set_eager_mode(EagerMode._INTERNAL_COMPILE_FX_GRAPH):
      out = fn(ph)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""median(): bounded dynamic dimension 0 upper bound 2147483648 exceeds int32 maximum""",
    ):
      tpu_torch_compile.build_mlir([out], [ph], use_stablehlo_bounds=True)


@utils.skip_if_torch_lt((2, 14), require_attr="nn.LinearCrossEntropyOptions")
class LinearCrossEntropyTpuErrorsTest(et.TpuOnlyErrorTestBase):
  """TPU-only bounded-dynamism error tests for chunked linear_cross_entropy."""

  @parameterized.named_parameters(
      dict(
          testcase_name="static_batch_mismatch_with_dynamic_d",
          x_shape=(6, 8),
          w_shape=(10, 8),
          t_shape=(4,),
          cw_shape=None,
          marks={"x": (1, 2, 16), "w": (1, 2, 16)},
          expected_tpu="""Failed to lower FX graph with dynamic shapes to MLIR with error: linear_cross_entropy_batch_chunked(): failed to compile traversal: expected matching static batch dimensions, got 6 and 4. Please set torch.compile(..., dynamic=False, ...) and try again.""",
      ),
      dict(
          testcase_name="static_class_weight_mismatch_with_dynamic_d",
          x_shape=(6, 8),
          w_shape=(10, 8),
          t_shape=(6,),
          cw_shape=(5,),
          marks={"x": (1, 2, 16), "w": (1, 2, 16)},
          expected_tpu="""Failed to lower FX graph with dynamic shapes to MLIR with error: linear_cross_entropy_batch_chunked(): failed to compile traversal: expected matching static num_classes dimensions, got 10 and 5. Please set torch.compile(..., dynamic=False, ...) and try again.""",
      ),
      dict(
          testcase_name="static_batch_exceeds_dynamic_bound",
          x_shape=(6, 8),
          w_shape=(10, 8),
          t_shape=(20,),
          cw_shape=None,
          marks={"x": (0, 2, 12)},
          expected_tpu="""Failed to lower FX graph with dynamic shapes to MLIR with error: linear_cross_entropy_batch_chunked(): failed to compile traversal: expected static batch dimension <= 12 (dynamic upper bound), got 20. Please set torch.compile(..., dynamic=False, ...) and try again.""",
      ),
      dict(
          testcase_name="static_class_weight_exceeds_dynamic_bound",
          x_shape=(6, 8),
          w_shape=(6, 8),
          t_shape=(6,),
          cw_shape=(16,),
          marks={"w": (0, 2, 10)},
          expected_tpu="""Failed to lower FX graph with dynamic shapes to MLIR with error: linear_cross_entropy_batch_chunked(): failed to compile traversal: expected static num_classes dimension <= 10 (dynamic upper bound), got 16. Please set torch.compile(..., dynamic=False, ...) and try again.""",
      ),
  )
  @et.why_tpu_only("Bounded dynamism is a TorchTPU feature.")
  def test_linear_cross_entropy_dynamic_incompatible_axis_bounds(
      self,
      x_shape: tuple[int, int],
      w_shape: tuple[int, int],
      t_shape: tuple[int, ...],
      cw_shape: tuple[int, ...] | None,
      marks: Mapping[str, tuple[int, int, int]],
      expected_tpu: str,
  ):
    dev = et.device()
    x = torch.randn(x_shape, dtype=torch.float32, device=dev)
    w = torch.randn(w_shape, dtype=torch.float32, device=dev)
    t = torch.zeros(t_shape, dtype=torch.int64, device=dev)
    cw = (
        torch.ones(cw_shape, dtype=torch.float32, device=dev)
        if cw_shape is not None
        else None
    )
    tensors = {"x": x, "w": w, "t": t}
    for name, (dim, min_val, max_val) in marks.items():
      torch._dynamo.mark_dynamic(tensors[name], dim, min=min_val, max=max_val)
    options = torch.nn.LinearCrossEntropyOptions(
        batch_chunk_size=4, allow_retain_graph=True
    )

    def fn(inp, weight, target, class_weight):
      return torch.nn.functional.linear_cross_entropy(
          inp, weight, target, weight=class_weight, options=options
      )

    compiled = torch.compile(fn, backend="tpu", fullgraph=True, dynamic=None)
    with et.assert_raises_message(NotImplementedError, tpu=expected_tpu):
      compiled(x, w, t, cw)

  @parameterized.named_parameters(
      dict(
          testcase_name="static_batch_exceeds_int32",
          n=1 << 31,
          batch_chunk_size=4,
          expected_tpu="""linear_cross_entropy_batch_chunked(): expected padded batch size (batch size 2147483648 rounded up to a multiple of chunk size 4) to be <= 2147483647, got 2147483648""",
      ),
      dict(
          testcase_name="padded_batch_rounds_past_int32",
          n=(1 << 31) - 1,
          batch_chunk_size=1000,
          expected_tpu="""linear_cross_entropy_batch_chunked(): expected padded batch size (batch size 2147483647 rounded up to a multiple of chunk size 1000) to be <= 2147483647, got 2147484000""",
      ),
  )
  @et.why_tpu_only(
      "TPU chunked linear_cross_entropy uses int32 chunk offsets and row-index"
      " masks."
  )
  def test_linear_cross_entropy_padded_batch_exceeds_int32(
      self, n: int, batch_chunk_size: int, expected_tpu: str
  ):
    dev = et.device()
    x = torch.empty((n, 0), dtype=torch.float32, device=dev)
    w = torch.empty((2, 0), dtype=torch.float32, device=dev)
    t = torch.zeros(1, dtype=torch.int64, device=dev).expand(n)
    options = torch.nn.LinearCrossEntropyOptions(
        batch_chunk_size=batch_chunk_size, allow_retain_graph=True
    )
    with et.assert_raises_message(RuntimeError, tpu=expected_tpu):
      torch.nn.functional.linear_cross_entropy(x, w, t, options=options)


class AotCompileAndPackageErrorsTest(et.TpuOnlyErrorTestBase):

  _shared_tmpdir: tempfile.TemporaryDirectory[str] | None = None
  _simple_ep: torch.export.ExportedProgram | None = None
  _simple_x: torch.Tensor | None = None
  _simple_pkg_dir: pathlib.Path | None = None
  _recompile_pkg_dir: pathlib.Path | None = None

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    device = torch.device("tpu:0")

    class _SimpleModel(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.register_buffer("buf", torch.ones(4, dtype=torch.float32))
        self.weight = torch.nn.Parameter(torch.ones(4, dtype=torch.float32))
        self.weight2 = torch.nn.Parameter(torch.ones(4, dtype=torch.float32))

      def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.weight + self.weight2 + self.buf

    model = _SimpleModel().to(device).eval()
    x = torch.ones(4, dtype=torch.float32, device=device)
    cls._simple_x = x
    cls._simple_ep = torch.export.export(model, (x,))
    cls._shared_tmpdir = tempfile.TemporaryDirectory()
    cls._simple_pkg_dir = (
        pathlib.Path(cls._shared_tmpdir.name) / "simple_unpacked"
    )
    torch.tpu.compiler.aot_compile_and_package(
        cls._simple_ep,
        package_path=cls._simple_pkg_dir,
        options={"unpacked": True},
    )
    cls._recompile_pkg_dir = (
        pathlib.Path(cls._shared_tmpdir.name) / "recompile_unpacked"
    )
    torch.tpu.compiler.aot_compile_and_package(
        cls._simple_ep,
        package_path=cls._recompile_pkg_dir,
        options={"compat_policy": "recompile_from_stablehlo", "unpacked": True},
    )

  @classmethod
  def tearDownClass(cls):
    if cls._shared_tmpdir is not None:
      cls._shared_tmpdir.cleanup()
      cls._shared_tmpdir = None
    super().tearDownClass()

  def _copy_pkg(self, src_dir: pathlib.Path, name: str) -> pathlib.Path:
    dst = pathlib.Path(self.create_tempdir().full_path) / name
    shutil.copytree(src_dir, dst)
    return dst

  @parameterized.named_parameters(
      dict(
          testcase_name="bad_exported_program",
          use_bad_ep=True,
          model_name="model",
          package_path="bad.pt2",
          options=None,
          exc_type=TypeError,
          expected=(
              "aot_compile_and_package(): expected exported_program to be a"
              " torch.export.ExportedProgram, got int"
          ),
      ),
      dict(
          testcase_name="bad_model_name",
          use_bad_ep=False,
          model_name="bad/name",
          package_path="bad.pt2",
          options=None,
          exc_type=ValueError,
          expected=(
              "aot_compile_and_package(): expected model_name to be a non-empty"
              " identifier without path separators, got 'bad/name'"
          ),
      ),
      dict(
          testcase_name="non_mapping_options",
          use_bad_ep=False,
          model_name="model",
          package_path="bad.pt2",
          options=[1, 2],
          exc_type=TypeError,
          expected=(
              "aot_compile_and_package(): expected options to be a mapping or"
              " None, got list"
          ),
      ),
      dict(
          testcase_name="unknown_option_key",
          use_bad_ep=False,
          model_name="model",
          package_path="bad.pt2",
          options={"unknown_flag": True},
          exc_type=ValueError,
          expected=(
              "aot_compile_and_package(): unsupported AOT packaging options:"
              " unknown_flag"
          ),
      ),
      dict(
          testcase_name="invalid_compat_policy",
          use_bad_ep=False,
          model_name="model",
          package_path="bad.pt2",
          options={"compat_policy": "invalid"},
          exc_type=ValueError,
          expected=(
              "aot_compile_and_package(): expected compat_policy to be"
              " 'fail_closed' or 'recompile_from_stablehlo', got 'invalid'"
          ),
      ),
      dict(
          testcase_name="non_bool_embed_stablehlo",
          use_bad_ep=False,
          model_name="model",
          package_path="bad.pt2",
          options={"embed_stablehlo": "false"},
          exc_type=TypeError,
          expected=(
              "aot_compile_and_package(): expected embed_stablehlo to be a"
              " bool, got str"
          ),
      ),
      dict(
          testcase_name="recompile_requires_embed_stablehlo",
          use_bad_ep=False,
          model_name="model",
          package_path="bad.pt2",
          options={
              "compat_policy": "recompile_from_stablehlo",
              "embed_stablehlo": False,
          },
          exc_type=ValueError,
          expected=(
              "aot_compile_and_package(): compat_policy"
              " 'recompile_from_stablehlo' requires embed_stablehlo to be True"
          ),
      ),
      dict(
          testcase_name="non_bool_unpacked",
          use_bad_ep=False,
          model_name="model",
          package_path="bad.pt2",
          options={"unpacked": "false"},
          exc_type=TypeError,
          expected=(
              "aot_compile_and_package(): expected unpacked to be a bool, got"
              " str"
          ),
      ),
      dict(
          testcase_name="non_string_metadata_value",
          use_bad_ep=False,
          model_name="model",
          package_path="bad.pt2",
          options={"metadata": {"num": 1}},
          exc_type=TypeError,
          expected=(
              "aot_compile_and_package(): expected metadata to be a mapping of"
              " string keys and string values, got dict"
          ),
      ),
      dict(
          testcase_name="non_path_package_path",
          use_bad_ep=False,
          model_name="model",
          package_path=42,
          options=None,
          exc_type=TypeError,
          expected=(
              "aot_compile_and_package(): expected package_path to be a str or"
              " os.PathLike, got int"
          ),
      ),
      dict(
          testcase_name="empty_package_path",
          use_bad_ep=False,
          model_name="model",
          package_path="",
          options=None,
          exc_type=ValueError,
          expected=(
              "aot_compile_and_package(): expected package_path to be"
              " non-empty, got ''"
          ),
      ),
      dict(
          testcase_name="missing_pt2_extension",
          use_bad_ep=False,
          model_name="model",
          package_path="missing_ext",
          options=None,
          exc_type=ValueError,
          expected=(
              "aot_compile_and_package(): expected package_path to end with"
              " '.pt2' when unpacked is False, got 'missing_ext'"
          ),
      ),
      dict(
          testcase_name="dot_model_name",
          use_bad_ep=False,
          model_name=".",
          package_path="out.pt2",
          options=None,
          exc_type=ValueError,
          expected=(
              "aot_compile_and_package(): expected model_name to be a non-empty"
              " identifier without path separators, got '.'"
          ),
      ),
      dict(
          testcase_name="nul_model_name",
          use_bad_ep=False,
          model_name="a\0b",
          package_path="out.pt2",
          options=None,
          exc_type=ValueError,
          expected=(
              "aot_compile_and_package(): expected model_name to be a non-empty"
              " identifier without path separators, got 'a\\x00b'"
          ),
      ),
      dict(
          testcase_name="invalid_weights_mode",
          use_bad_ep=False,
          model_name="model",
          package_path="bad.pt2",
          options={"weights_mode": "bogus"},
          exc_type=ValueError,
          expected=(
              "aot_compile_and_package(): expected weights_mode to be"
              " 'embedded', 'external', or 'sharded', got 'bogus'"
          ),
      ),
      dict(
          testcase_name="invalid_weights_mode_dtype_token",
          use_bad_ep=False,
          model_name="model",
          package_path="bad.pt2",
          options={"weights_mode": "bf16"},
          exc_type=ValueError,
          expected=(
              "aot_compile_and_package(): expected weights_mode to be"
              " 'embedded', 'external', or 'sharded', got 'bf16'"
          ),
      ),
      dict(
          testcase_name="sharded_requires_unpacked",
          use_bad_ep=False,
          model_name="model",
          package_path="bad.pt2",
          options={"weights_mode": "sharded"},
          exc_type=ValueError,
          expected=(
              "aot_compile_and_package(): weights_mode 'sharded' requires"
              " unpacked to be True"
          ),
      ),
      dict(
          testcase_name="weights_path_requires_external",
          use_bad_ep=False,
          model_name="model",
          package_path="bad.pt2",
          options={"weights_path": "w.bin"},
          exc_type=ValueError,
          expected=(
              "aot_compile_and_package(): expected weights_path only when"
              " weights_mode is 'external', got 'embedded'"
          ),
      ),
      dict(
          testcase_name="non_path_weights_path",
          use_bad_ep=False,
          model_name="model",
          package_path="bad.pt2",
          options={"weights_mode": "external", "weights_path": 99},
          exc_type=TypeError,
          expected=(
              "aot_compile_and_package(): expected weights_path to be a str or"
              " os.PathLike, got int"
          ),
      ),
      dict(
          testcase_name="empty_weights_path",
          use_bad_ep=False,
          model_name="model",
          package_path="bad.pt2",
          options={"weights_mode": "external", "weights_path": ""},
          exc_type=ValueError,
          expected=(
              "aot_compile_and_package(): expected weights_path to be"
              " non-empty, got ''"
          ),
      ),
      dict(
          testcase_name="sharded_requires_multi_rank_dist",
          use_bad_ep=False,
          model_name="model",
          package_path="sharded_dir",
          options={"unpacked": True, "weights_mode": "sharded"},
          exc_type=ValueError,
          expected=(
              "aot_compile_and_package(): expected an initialized distributed"
              " process group with world_size > 1 matching runtime num_devices"
              " (1) for weights_mode 'sharded', got dist_initialized=False,"
              " dist_world_size=0"
          ),
      ),
      dict(
          testcase_name="non_str_target_topology",
          use_bad_ep=False,
          model_name="model",
          package_path="bad.pt2",
          options={"target_topology": 123},
          exc_type=TypeError,
          expected=(
              "aot_compile_and_package(): expected target_topology to be a str"
              " or None, got int"
          ),
      ),
      dict(
          testcase_name="empty_target_topology",
          use_bad_ep=False,
          model_name="model",
          package_path="bad.pt2",
          options={"target_topology": ""},
          exc_type=ValueError,
          expected=(
              "aot_compile_and_package(): expected target_topology to be"
              " non-empty, got ''"
          ),
      ),
      dict(
          testcase_name="invalid_target_topology_format",
          use_bad_ep=False,
          model_name="model",
          package_path="bad.pt2",
          options={"target_topology": "not-a-valid-topology"},
          exc_type=ValueError,
          expected=(
              "aot_compile_and_package(): expected target_topology to match"
              " '<platform>:<dims>' (e.g. 'TPU v5 lite:1x1' or 'TPU v5"
              " lite:2x4') with positive dimensions, got"
              " 'not-a-valid-topology'"
          ),
      ),
      dict(
          testcase_name="sharded_with_target_topology",
          use_bad_ep=False,
          model_name="model",
          package_path="sharded_dir",
          options={
              "target_topology": "TPU v5 lite:1x1",
              "weights_mode": "sharded",
              "unpacked": True,
          },
          exc_type=ValueError,
          expected=(
              "aot_compile_and_package(): weights_mode 'sharded' is not"
              " supported with deviceless target_topology; use 'external' or"
              " 'embedded'"
          ),
      ),
  )
  @et.why_tpu_only("torch.tpu.compiler.aot_compile_and_package is TPU-only.")
  def test_aot_compile_and_package_option_errors(
      self,
      use_bad_ep: bool,
      model_name: str,
      package_path: Any,
      options: Any,
      exc_type: type[Exception],
      expected: str,
  ):
    ep: Any = 123 if use_bad_ep else self._simple_ep
    if isinstance(package_path, str) and (
        package_path.endswith(".pt2") or package_path == "sharded_dir"
    ):
      package_path = str(
          pathlib.Path(self.create_tempdir().full_path) / package_path
      )
    with et.assert_raises_message(exc_type, tpu=expected):
      torch.tpu.compiler.aot_compile_and_package(
          ep,
          package_path=package_path,
          model_name=model_name,
          options=options,
      )

  @et.why_tpu_only("torch.tpu.compiler.aot_compile_and_package is TPU-only.")
  def test_aot_compile_and_package_meta_tensor_errors(self):
    tmpdir = pathlib.Path(self.create_tempdir().full_path)

    class _MetaWeightModel(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(4, device="meta"))

      def forward(self, inp: torch.Tensor) -> torch.Tensor:
        return inp + self.weight

    with torch.device("meta"):
      meta_ep = torch.export.export(
          _MetaWeightModel().eval(), (torch.empty(4),)
      )
    with et.assert_raises_message(
        ValueError,
        tpu="""aot_compile_and_package(): cannot materialize meta tensor weights for 'weight'; use weights_mode='external' without weights_path""",
    ):
      torch.tpu.compiler.aot_compile_and_package(
          meta_ep,
          package_path=tmpdir / "meta_bad.pt2",
          options={"target_topology": "TPU v5 lite:1x1"},
      )

    class _MetaConstantTensorModel(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.lifted = torch.ones(4, device="meta")

      def forward(self, inp: torch.Tensor) -> torch.Tensor:
        return inp + self.lifted

    with torch.device("meta"):
      meta_const_ep = torch.export.export(
          _MetaConstantTensorModel().eval(), (torch.empty(4),)
      )
    with et.assert_raises_message(
        ValueError,
        tpu="""aot_compile_and_package(): cannot AOT-package meta constant tensor 'lifted'; materialize lifted constant tensors on CPU before export""",
    ):
      torch.tpu.compiler.aot_compile_and_package(
          meta_const_ep,
          package_path=tmpdir / "meta_const_bad.pt2",
          options={
              "target_topology": "TPU v5 lite:1x1",
              "weights_mode": "external",
          },
      )

  @et.why_tpu_only("torch.tpu.compiler.aot_compile_and_package is TPU-only.")
  def test_aot_compile_and_package_deviceless_world_size_mismatch(self):
    class _SpmdMod(torch.nn.Module):

      @torch.tpu.distributed.spmd_safe
      def forward(self, inp: torch.Tensor) -> torch.Tensor:
        dist.all_reduce(inp)
        return inp

    dist.init_process_group(
        backend="fake", store=dist.HashStore(), rank=0, world_size=2
    )
    try:
      ep = torch.export.export(_SpmdMod().eval(), (torch.empty(4),))
      with et.assert_raises_message(
          ValueError,
          tpu="""aot_compile_and_package(): expected distributed world_size to match target_topology 'TPU v5 lite:2x4' device count (8), got 2""",
      ):
        torch.tpu.compiler.aot_compile_and_package(
            ep,
            package_path=pathlib.Path(self.create_tempdir().full_path)
            / "bad_spmd_world_size.pt2",
            options={
                "target_topology": "TPU v5 lite:2x4",
                "weights_mode": "external",
            },
        )
    finally:
      dist.destroy_process_group()

  @et.why_tpu_only("torch.tpu.compiler.aot_compile_and_package is TPU-only.")
  def test_aot_compile_and_package_graph_errors(self):
    device = torch.device("tpu:0")
    x = torch.ones(2, 4, dtype=torch.float32, device=device)
    tmpdir = pathlib.Path(self.create_tempdir().full_path)

    class _DynamicInputModel(torch.nn.Module):

      def forward(self, inp: torch.Tensor) -> torch.Tensor:
        return inp + 1.0

    batch = torch.export.Dim("batch", min=1, max=4)
    dyn_ep = torch.export.export(
        _DynamicInputModel(), (x,), dynamic_shapes={"inp": {0: batch}}
    )
    with et.assert_raises_message(
        ValueError,
        tpu=re.compile(
            r"aot_compile_and_package\(\): expected static integer"
            r" dimensions for"
            r" 'inp', got \[.*\]"
        ),
    ):
      torch.tpu.compiler.aot_compile_and_package(
          dyn_ep, package_path=tmpdir / "dyn.pt2"
      )

    class _UnsupportedDtypeModel(torch.nn.Module):

      def forward(self, inp: torch.Tensor) -> torch.Tensor:
        return inp

    c32 = torch.zeros(2, dtype=torch.complex32)
    c32_ep = torch.export.export(_UnsupportedDtypeModel(), (c32,))
    with et.assert_raises_message(
        TypeError,
        tpu="""aot_compile_and_package(): unsupported tensor dtype complex32 for AOT packaging""",
    ):
      torch.tpu.compiler.aot_compile_and_package(
          c32_ep, package_path=tmpdir / "c32.pt2"
      )

    class _ScalarInputModel(torch.nn.Module):

      def forward(self, inp: torch.Tensor, scale: int) -> torch.Tensor:
        return inp * scale

    scalar_ep = torch.export.export(_ScalarInputModel(), (x, 2))
    with et.assert_raises_message(
        ValueError,
        tpu="""aot_compile_and_package(): unsupported non-tensor user input 'scale' for AOT packaging""",
    ):
      torch.tpu.compiler.aot_compile_and_package(
          scalar_ep, package_path=tmpdir / "scalar.pt2"
      )

    class _NoOpModel(torch.nn.Module):

      def forward(self, inp: torch.Tensor):
        return ()

    noop_ep = torch.export.export(_NoOpModel(), (x,))
    with et.assert_raises_message(
        ValueError,
        tpu="""aot_compile_and_package(): cannot AOT-package a no-op exported program with zero tensor outputs""",
    ):
      torch.tpu.compiler.aot_compile_and_package(
          noop_ep, package_path=tmpdir / "noop.pt2"
      )

    class _TupleWithNoneModel(torch.nn.Module):

      def forward(self, inp: torch.Tensor):
        return inp + 1.0, None

    none_out_ep = torch.export.export(_TupleWithNoneModel(), (x,))
    with et.assert_raises_message(
        ValueError,
        tpu="""aot_compile_and_package(): unsupported non-tensor output spec USER_OUTPUT for AOT packaging""",
    ):
      torch.tpu.compiler.aot_compile_and_package(
          none_out_ep, package_path=tmpdir / "none_out.pt2"
      )

    class _TokenInputModel(torch.nn.Module):

      def forward(self, inp: torch.Tensor) -> torch.Tensor:
        torch._higher_order_ops.print("x={}", inp)
        return inp + 1.0

    token_ep = torch.export.export(_TokenInputModel(), (x,))
    with et.assert_raises_message(
        ValueError,
        tpu="""aot_compile_and_package(): unsupported input spec TOKEN for AOT packaging""",
    ):
      torch.tpu.compiler.aot_compile_and_package(
          token_ep, package_path=tmpdir / "token.pt2"
      )

    # In-place mutation of an nn.Parameter lowers to OutputKind.PARAMETER_MUTATION.
    class _MutateParamModel(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(
            torch.ones(4, device=device), requires_grad=False
        )

      def forward(self, inp: torch.Tensor) -> torch.Tensor:
        self.w.add_(1.0)
        return inp + self.w

    param_mut_ep = torch.export.export(_MutateParamModel(), (x,))
    with et.assert_raises_message(
        ValueError,
        tpu="""aot_compile_and_package(): unsupported output spec PARAMETER_MUTATION for AOT packaging""",
    ):
      torch.tpu.compiler.aot_compile_and_package(
          param_mut_ep, package_path=tmpdir / "param_mut.pt2"
      )

    # User-authored paths containing StableHLO-like tokens (e.g. /bf16/) must
    # not trip ErrorFormatChecker.
    with et.assert_raises_message(
        ValueError,
        tpu="""aot_compile_and_package(): expected package_path to end with '.pt2' when unpacked is False, got '/tmp/bf16/pred.bin'""",
    ):
      torch.tpu.compiler.aot_compile_and_package(
          param_mut_ep, package_path="/tmp/bf16/pred.bin"
      )

    # Non-tensor user input with an ErrorFormatChecker-sensitive parameter name
    # must still raise ValueError cleanly (is_user_message=True).
    class _NonTensorNamedInputModel(torch.nn.Module):

      def forward(self, inp: torch.Tensor, bf16: int) -> torch.Tensor:
        return inp + bf16

    non_tensor_named_ep = torch.export.export(
        _NonTensorNamedInputModel(), (x, 2)
    )
    with et.assert_raises_message(
        ValueError,
        tpu="""aot_compile_and_package(): unsupported non-tensor user input 'bf16' for AOT packaging""",
    ):
      torch.tpu.compiler.aot_compile_and_package(
          non_tensor_named_ep, package_path=tmpdir / "non_tensor_bf16.pt2"
      )

    # Non-contiguous/offset float4_e2m1fn_x2 output fails cleanly both in
    # ForceStrides and during AOT packaging.
    fp4_tpu = torch.empty((4, 2), dtype=torch.float4_e2m1fn_x2, device=device)
    with et.assert_raises_message(
        NotImplementedError,
        tpu="""force_strides(): non-contiguous or offset strided view reconstruction is not supported for float4_e2m1fn_x2""",
    ):
      tpu_torch_compile.force_strides(fp4_tpu, [2, 1], 1)

    bad_strides_tpu = torch.empty((1, 2), device=device)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""force_strides(): expected target_strides to be >= 0, got [-1, 1]""",
    ):
      tpu_torch_compile.force_strides(bad_strides_tpu, [-1, 1], 0)

    class _OffsetFp4Model(torch.nn.Module):

      def forward(self, inp: torch.Tensor) -> torch.Tensor:
        return inp[1:, :]

    offset_fp4_ep = torch.export.export(_OffsetFp4Model(), (fp4_tpu,))
    with et.assert_raises_message(
        ValueError,
        tpu="""aot_compile_and_package(): non-contiguous or offset float4_e2m1fn_x2 user output layout is not supported for AOT packaging""",
    ):
      torch.tpu.compiler.aot_compile_and_package(
          offset_fp4_ep, package_path=tmpdir / "offset_fp4.pt2"
      )

    # Non-aliased non-contiguous float4_e2m1fn_x2 output fails cleanly as well.
    class _TransposedFreshFp4Model(torch.nn.Module):

      def forward(self, inp: torch.Tensor) -> torch.Tensor:
        return (
            torch.zeros((4, 2), dtype=torch.uint8, device=inp.device)
            .view(torch.float4_e2m1fn_x2)
            .t()
        )

    fresh_fp4_ep = torch.export.export(_TransposedFreshFp4Model(), (x,))
    with et.assert_raises_message(
        ValueError,
        tpu="""aot_compile_and_package(): non-contiguous or offset float4_e2m1fn_x2 user output layout is not supported for AOT packaging""",
    ):
      torch.tpu.compiler.aot_compile_and_package(
          fresh_fp4_ep, package_path=tmpdir / "fresh_fp4.pt2"
      )

    # Cross-dtype view alias of a user input is rejected.
    class _CrossDtypeAliasModel(torch.nn.Module):

      def forward(self, inp: torch.Tensor) -> torch.Tensor:
        return inp.view(torch.int32)

    cross_dtype_ep = torch.export.export(_CrossDtypeAliasModel(), (x,))
    with et.assert_raises_message(
        ValueError,
        tpu="""aot_compile_and_package(): cross-dtype shared-storage output alias is not supported for AOT packaging""",
    ):
      torch.tpu.compiler.aot_compile_and_package(
          cross_dtype_ep, package_path=tmpdir / "cross_dtype_alias.pt2"
      )

    # Storage-sensitive `as_strided` on non-contiguous input and out-of-bounds
    # logical storage access are rejected before compilation.
    class _AsStridedNonContigModel(torch.nn.Module):

      def forward(self, inp: torch.Tensor) -> torch.Tensor:
        return torch.as_strided(inp, (2, 2), (2, 1))

    noncontig_x = torch.zeros((4, 4), device=device).t()
    noncontig_strided_ep = torch.export.export(
        _AsStridedNonContigModel(), (noncontig_x,)
    )
    with et.assert_raises_message(
        ValueError,
        tpu="""aot_compile_and_package(): storage-sensitive op aten.as_strided on non-contiguous or nonzero-offset user input 'inp' is not supported for AOT packaging""",
    ):
      torch.tpu.compiler.aot_compile_and_package(
          noncontig_strided_ep, package_path=tmpdir / "as_strided_noncontig.pt2"
      )

    class _AsStridedOobModel(torch.nn.Module):

      def forward(self, inp: torch.Tensor) -> torch.Tensor:
        return torch.as_strided(inp, (6,), (1,), 0)

    oob_slice_x = torch.zeros(8, device=device)[:4]
    oob_strided_ep = torch.export.export(_AsStridedOobModel(), (oob_slice_x,))
    with et.assert_raises_message(
        ValueError,
        tpu="""aot_compile_and_package(): storage-sensitive op aten.as_strided accesses storage outside logical bounds of user input 'inp', which is not supported for AOT packaging""",
    ):
      torch.tpu.compiler.aot_compile_and_package(
          oob_strided_ep, package_path=tmpdir / "as_strided_oob.pt2"
      )

  @utils.skip_if_torch_lt((2, 13))
  @et.why_tpu_only("torch.tpu.compiler.aot_compile_and_package is TPU-only.")
  def test_aot_runner_runtime_input_and_constant_errors(self):
    device = torch.device("tpu:0")
    x = self._simple_x
    simple_pkg_dir = self._simple_pkg_dir
    self.assertIsNotNone(x)
    self.assertIsNotNone(simple_pkg_dir)
    compiled = torch._inductor.aoti_load_package(str(simple_pkg_dir))

    with et.assert_raises_message(
        RuntimeError,
        tpu="""expected 1 user input tensors, got 2""",
    ):
      compiled(x, x)

    wrong_dtype = torch.ones(4, dtype=torch.int32, device=device)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""expected dtype float32 for x, got int32""",
    ):
      compiled(wrong_dtype)

    wrong_shape = torch.ones(2, 2, dtype=torch.float32, device=device)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""expected shape [4] for x, got [2, 2]""",
    ):
      compiled(wrong_shape)

    cpu_x = torch.ones(4, dtype=torch.float32)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""expected user input 0 on TPU device tpu:0, got cpu""",
    ):
      compiled(cpu_x)

    with et.assert_raises_message(
        RuntimeError,
        tpu="""expected TPU device index 0, got 1""",
    ):
      torch._inductor.aoti_load_package(str(simple_pkg_dir), device_index=1)

  @et.why_tpu_only("torch.tpu.compiler.aot_compile_and_package is TPU-only.")
  def test_aot_compile_and_package_collective_and_path_errors(self):
    # Collective validation and output-path ownership errors (producer-only,
    # runs on all PyTorch versions including 2.11/2.12).
    device = torch.device("tpu:0")
    x = torch.ones(4, dtype=torch.float32, device=device)
    tmpdir = pathlib.Path(self.create_tempdir().full_path)

    # Colliding external weights_path and package_path rejected before writing.
    colliding_pt2 = tmpdir / "same_dest.pt2"
    with et.assert_raises_message(
        ValueError,
        tpu=re.compile(
            r"aot_compile_and_package\(\): external weights_path '.*same_dest"
            r"\.pt2' collides with package_path '.*same_dest\.pt2'; choose"
            r" separate destinations"
        ),
    ):
      torch.tpu.compiler.aot_compile_and_package(
          self._simple_ep,
          package_path=colliding_pt2,
          options={
              "weights_mode": "external",
              "weights_path": colliding_pt2,
          },
      )
    self.assertFalse(colliding_pt2.exists())

    unpacked_dir = tmpdir / "unpacked_dest"
    nested_weights = unpacked_dir / "data" / "aotinductor" / "model" / "w.bin"
    with et.assert_raises_message(
        ValueError,
        tpu=re.compile(
            r"aot_compile_and_package\(\): external weights_path '.*w\.bin'"
            r" collides with package_path '.*unpacked_dest'; choose separate"
            r" destinations"
        ),
    ):
      torch.tpu.compiler.aot_compile_and_package(
          self._simple_ep,
          package_path=unpacked_dir,
          options={
              "unpacked": True,
              "weights_mode": "external",
              "weights_path": nested_weights,
          },
      )
    self.assertFalse(nested_weights.exists())

    class _UnannotatedCollectiveModel(torch.nn.Module):

      def forward(self, inp: torch.Tensor) -> torch.Tensor:
        y = inp + 1.0
        dist.all_reduce(y)
        return y

    class _PartialSpmdModel(torch.nn.Module):

      @distributed.spmd_safe
      def part(self, inp: torch.Tensor) -> torch.Tensor:
        return inp + 1.0

      def forward(self, inp: torch.Tensor) -> torch.Tensor:
        return self.part(inp) * 2.0

    partial_ep = torch.export.export(_PartialSpmdModel().eval(), (x,))
    with et.assert_raises_message(
        ValueError,
        tpu=re.compile(
            r"aot_compile_and_package\(\): graph is partially annotated with"
            r" spmd_safe: 1 of 2 ops are not spmd_safe.*"
        ),
    ):
      torch.tpu.compiler.aot_compile_and_package(
          partial_ep, package_path=tmpdir / "partial_spmd.pt2"
      )

    dist.init_process_group(
        backend="tpu_dist", store=dist.HashStore(), rank=0, world_size=1
    )
    try:
      unann_ep = torch.export.export(_UnannotatedCollectiveModel().eval(), (x,))
    finally:
      dist.destroy_process_group()

    with et.assert_raises_message(
        RuntimeError,
        tpu="""aot_compile_and_package(): distributed process group must be initialized before AOT packaging a graph containing collectives""",
    ):
      torch.tpu.compiler.aot_compile_and_package(
          unann_ep, package_path=tmpdir / "uninit_pg.pt2"
      )

    dist.init_process_group(
        backend="tpu_dist", store=dist.HashStore(), rank=0, world_size=1
    )
    try:
      with et.assert_raises_message(
          ValueError,
          tpu="""aot_compile_and_package(): cannot AOT-package graph containing collectives without full @torch.tpu.distributed.spmd_safe coverage; decorate the exported function or forward method with @torch.tpu.distributed.spmd_safe""",
      ):
        torch.tpu.compiler.aot_compile_and_package(
            unann_ep, package_path=tmpdir / "unann_pg.pt2"
        )
    finally:
      dist.destroy_process_group()

  @utils.skip_if_torch_lt((2, 13))
  @et.why_tpu_only("torch.tpu.compiler.aot_compile_and_package is TPU-only.")
  def test_aot_runner_constant_update_errors(self):
    device = torch.device("tpu:0")
    simple_pkg_dir = self._simple_pkg_dir
    self.assertIsNotNone(simple_pkg_dir)
    compiled = torch._inductor.aoti_load_package(str(simple_pkg_dir))

    tpu_ones = torch.ones(4, device=device)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""constant not found in model manifest: 'pred.bf16_key'""",
    ):
      compiled.loader.update_constant_buffer(
          {"pred.bf16_key": tpu_ones},
          use_inactive=False,
          validate_full_updates=False,
          user_managed=False,
      )

    with et.assert_raises_message(
        RuntimeError,
        tpu="""missing required constant in full update: 'weight2'""",
    ):
      compiled.load_constants({"weight": tpu_ones}, check_full_update=True)

    cpu_ones = torch.ones(4, dtype=torch.float32)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""expected TPU tensor for constant 'weight' when allow_h2d_copy is false, got cpu""",
    ):
      compiled.load_constants(
          {"weight": cpu_ones},
          check_full_update=False,
      )

    meta_empty = torch.empty(4, dtype=torch.float32, device="meta")
    with et.assert_raises_message(
        RuntimeError,
        tpu="""expected constant 'weight' on tpu:0, got meta""",
    ):
      compiled.load_constants(
          {"weight": meta_empty},
          check_full_update=False,
      )

    non_contig = torch.ones(8, dtype=torch.float32, device=device)[::2]
    with et.assert_raises_message(
        RuntimeError,
        tpu="""user_managed constant 'weight' must be contiguous with storage_offset 0""",
    ):
      compiled.load_constants(
          {"weight": non_contig},
          check_full_update=False,
          user_managed=True,
      )

  @utils.skip_if_torch_lt((2, 13))
  @et.why_tpu_only("torch.tpu.compiler.aot_compile_and_package is TPU-only.")
  def test_aot_runner_package_corruption_errors(self):
    simple_pkg_dir = self._simple_pkg_dir
    recompile_pkg_dir = self._recompile_pkg_dir
    simple_x = self._simple_x
    self.assertIsNotNone(simple_pkg_dir)
    self.assertIsNotNone(recompile_pkg_dir)
    self.assertIsNotNone(simple_x)

    # 1. Missing tpu_manifest.json.
    missing_manifest_pkg = self._copy_pkg(simple_pkg_dir, "missing_manifest")
    (
        missing_manifest_pkg
        / "data"
        / "aotinductor"
        / "model"
        / "tpu_manifest.json"
    ).unlink()
    with et.assert_raises_message(
        RuntimeError,
        tpu=re.compile(r"failed to open tpu_manifest\.json at '.*'"),
    ):
      torch._inductor.aoti_load_package(str(missing_manifest_pkg))

    # 2. Invalid JSON in tpu_manifest.json.
    bad_json_pkg = self._copy_pkg(simple_pkg_dir, "bad_json")
    (
        bad_json_pkg / "data" / "aotinductor" / "model" / "tpu_manifest.json"
    ).write_text("{not valid json")
    with et.assert_raises_message(
        RuntimeError,
        tpu="""invalid JSON syntax in tpu_manifest.json""",
    ):
      torch._inductor.aoti_load_package(str(bad_json_pkg))

    # 3. Escaping executable_file path.
    escape_pkg = self._copy_pkg(simple_pkg_dir, "escape_path")
    escape_manifest_path = (
        escape_pkg / "data" / "aotinductor" / "model" / "tpu_manifest.json"
    )
    escape_manifest = json.loads(escape_manifest_path.read_text())
    escape_manifest["executable_file"] = "../escape.pjrt"
    escape_manifest_path.write_text(json.dumps(escape_manifest))
    with et.assert_raises_message(
        RuntimeError,
        tpu="""artifact path escapes package directory: '../escape.pjrt'""",
    ):
      torch._inductor.aoti_load_package(str(escape_pkg))

    # 4. Missing .pjrt executable file.
    missing_pjrt_pkg = self._copy_pkg(simple_pkg_dir, "missing_pjrt")
    (
        missing_pjrt_pkg / "data" / "aotinductor" / "model" / "model.pjrt"
    ).unlink()
    with et.assert_raises_message(
        RuntimeError,
        tpu=re.compile(r"failed to open artifact file '.*model\.pjrt'"),
    ):
      torch._inductor.aoti_load_package(str(missing_pjrt_pkg))

    # 5. Missing weights blob file.
    missing_blob_pkg = self._copy_pkg(simple_pkg_dir, "missing_blob")
    (
        missing_blob_pkg
        / "data"
        / "aotinductor"
        / "model"
        / "model_weights.blob"
    ).unlink()
    with et.assert_raises_message(
        RuntimeError,
        tpu=re.compile(
            r"weights blob file '.*model_weights\.blob' not found or unreadable"
        ),
    ):
      torch._inductor.aoti_load_package(str(missing_blob_pkg))

    # 6. Truncated weights blob file.
    trunc_blob_pkg = self._copy_pkg(simple_pkg_dir, "trunc_blob")
    (
        trunc_blob_pkg / "data" / "aotinductor" / "model" / "model_weights.blob"
    ).write_bytes(b"\x00" * 4)
    with et.assert_raises_message(
        RuntimeError,
        tpu=re.compile(
            r"expected weights blob file 'model_weights\.blob' to have at least"
            r" \d+ bytes, got 4"
        ),
    ):
      torch._inductor.aoti_load_package(str(trunc_blob_pkg))

    # 7. Shadowing second .blob file.
    shadow_blob_pkg = self._copy_pkg(simple_pkg_dir, "shadow_blob")
    (
        shadow_blob_pkg / "data" / "aotinductor" / "model" / "zzz_extra.blob"
    ).write_bytes(b"\x00" * 4)
    with et.assert_raises_message(
        RuntimeError,
        tpu="""expected at most 1 weights blob file in package, got 2""",
    ):
      torch._inductor.aoti_load_package(str(shadow_blob_pkg))

    # 8. Unexpected .blob file when manifest weights_blob_file is empty
    #    (both when weights_blob_size > 0 and when weights_blob_size == 0).
    stray_blob_pkg = self._copy_pkg(simple_pkg_dir, "stray_blob")
    stray_manifest_path = (
        stray_blob_pkg / "data" / "aotinductor" / "model" / "tpu_manifest.json"
    )
    stray_manifest = json.loads(stray_manifest_path.read_text())
    stray_manifest["weights_blob_file"] = ""
    stray_manifest_path.write_text(json.dumps(stray_manifest))
    with et.assert_raises_message(
        RuntimeError,
        tpu="""unexpected weights blob file in package when manifest weights_blob_file is empty""",
    ):
      torch._inductor.aoti_load_package(str(stray_blob_pkg))

    zero_blob_stray_pkg = self._copy_pkg(simple_pkg_dir, "zero_blob_stray")
    zero_manifest_path = (
        zero_blob_stray_pkg
        / "data"
        / "aotinductor"
        / "model"
        / "tpu_manifest.json"
    )
    zero_manifest = json.loads(zero_manifest_path.read_text())
    zero_manifest["weights_blob_file"] = ""
    zero_manifest["weights_blob_size"] = 0
    zero_manifest["constants"] = []
    zero_manifest["pjrt_inputs"] = [{"kind": "user_input", "index": 0}]
    zero_manifest_path.write_text(json.dumps(zero_manifest))
    with et.assert_raises_message(
        RuntimeError,
        tpu="""unexpected weights blob file in package when manifest weights_blob_file is empty""",
    ):
      torch._inductor.aoti_load_package(str(zero_blob_stray_pkg))

    # 9. External weights package run before load_constants.
    unloaded_pkg = self._copy_pkg(simple_pkg_dir, "unloaded_constants")
    unloaded_model_dir = unloaded_pkg / "data" / "aotinductor" / "model"
    (unloaded_model_dir / "model_weights.blob").unlink()
    unloaded_manifest = json.loads(
        (unloaded_model_dir / "tpu_manifest.json").read_text()
    )
    unloaded_manifest["weights_blob_file"] = ""
    (unloaded_model_dir / "tpu_manifest.json").write_text(
        json.dumps(unloaded_manifest)
    )
    unloaded_compiled = torch._inductor.aoti_load_package(str(unloaded_pkg))
    with et.assert_raises_message(
        RuntimeError,
        tpu="""constant 'weight' is not loaded""",
    ):
      unloaded_compiled(simple_x)

    # 10. Tampered executable signature checks (output count, input count,
    # output dtype, output shape).
    bad_out_cnt_pkg = self._copy_pkg(simple_pkg_dir, "bad_out_cnt")
    m_path = (
        bad_out_cnt_pkg / "data" / "aotinductor" / "model" / "tpu_manifest.json"
    )
    m = json.loads(m_path.read_text())
    m["mlir_output_count"] = 2
    m_path.write_text(json.dumps(m))
    with et.assert_raises_message(
        RuntimeError,
        tpu="""expected 2 executable outputs, got 1""",
    ):
      torch._inductor.aoti_load_package(str(bad_out_cnt_pkg))

    bad_in_cnt_pkg = self._copy_pkg(simple_pkg_dir, "bad_in_cnt")
    m_path = (
        bad_in_cnt_pkg / "data" / "aotinductor" / "model" / "tpu_manifest.json"
    )
    m = json.loads(m_path.read_text())
    m["pjrt_inputs"].pop()
    m_path.write_text(json.dumps(m))
    with et.assert_raises_message(
        RuntimeError,
        tpu="""expected 3 executable inputs, got 4""",
    ):
      torch._inductor.aoti_load_package(str(bad_in_cnt_pkg))

    bad_out_dtype_pkg = self._copy_pkg(simple_pkg_dir, "bad_out_dtype")
    m_path = (
        bad_out_dtype_pkg
        / "data"
        / "aotinductor"
        / "model"
        / "tpu_manifest.json"
    )
    m = json.loads(m_path.read_text())
    m["user_outputs"][0]["dtype"] = "int32"
    m_path.write_text(json.dumps(m))
    with et.assert_raises_message(
        RuntimeError,
        tpu="""expected executable dtype int32 for output 0, got float32""",
    ):
      torch._inductor.aoti_load_package(str(bad_out_dtype_pkg))

    bad_out_shape_pkg = self._copy_pkg(simple_pkg_dir, "bad_out_shape")
    m_path = (
        bad_out_shape_pkg
        / "data"
        / "aotinductor"
        / "model"
        / "tpu_manifest.json"
    )
    m = json.loads(m_path.read_text())
    m["user_outputs"][0]["shape"] = [2, 2]
    m["user_outputs"][0]["stride"] = [2, 1]
    m_path.write_text(json.dumps(m))
    with et.assert_raises_message(
        RuntimeError,
        tpu="""expected executable shape [2, 2] for output 0, got [4]""",
    ):
      torch._inductor.aoti_load_package(str(bad_out_shape_pkg))

    # 11. Tampered compatibility fail_closed error.
    compat_pkg = self._copy_pkg(simple_pkg_dir, "compat_mismatch")
    m_path = compat_pkg / "data" / "aotinductor" / "model" / "tpu_manifest.json"
    m = json.loads(m_path.read_text())
    m["compatibility"]["pjrt_version"] = "TAMPERED_PJRT_VERSION"
    m_path.write_text(json.dumps(m))
    with et.assert_raises_message(
        RuntimeError,
        tpu=re.compile(
            r"cannot load AOT package due to runtime compatibility mismatch:"
            r" pjrt_version compiled='TAMPERED_PJRT_VERSION' runtime=.*",
            re.DOTALL,
        ),
    ):
      torch._inductor.aoti_load_package(str(compat_pkg))

    # 12. Corrupt StableHLO bytecode on recompile_from_stablehlo fallback.
    corrupt_shlo_pkg = self._copy_pkg(recompile_pkg_dir, "corrupt_stablehlo")
    model_dir = corrupt_shlo_pkg / "data" / "aotinductor" / "model"
    m_path = model_dir / "tpu_manifest.json"
    m = json.loads(m_path.read_text())
    m["compatibility"]["pjrt_version"] = "TAMPERED_PJRT_VERSION"
    m_path.write_text(json.dumps(m))
    (model_dir / "model.stablehlo.mlirbc").write_bytes(b"NOT_VALID_MLIRBC")
    with et.assert_raises_message(
        RuntimeError,
        tpu=re.compile(r"failed to deserialize StableHLO module.*", re.DOTALL),
    ):
      torch._inductor.aoti_load_package(str(corrupt_shlo_pkg))

  @utils.skip_if_torch_lt((2, 13))
  @et.why_tpu_only("torch.tpu.compiler.aot_compile_and_package is TPU-only.")
  def test_aot_runner_spmd_errors(self):
    self.assertIsNotNone(self._simple_ep)
    self.assertIsNotNone(self._simple_x)
    tmpdir = pathlib.Path(self.create_tempdir().full_path)
    ext_dir = tmpdir / "pkg_ext"
    torch.tpu.compiler.aot_compile_and_package(
        self._simple_ep,
        package_path=ext_dir,
        options={"unpacked": True, "weights_mode": "external"},
    )
    ext_compiled = torch._inductor.aoti_load_package(str(ext_dir))
    with et.assert_raises_message(
        RuntimeError,
        tpu="""constant 'weight' is not loaded""",
    ):
      ext_compiled(self._simple_x)

    ext_model_dir = ext_dir / "data" / "aotinductor" / "model"
    ext_manifest_path = ext_model_dir / "tpu_manifest.json"
    base_manifest = json.loads(ext_manifest_path.read_text())

    def _write_spmd(spmd_obj, *, num_devices: int = 1):
      m = json.loads(json.dumps(base_manifest))
      m["compatibility"]["num_devices"] = num_devices
      m["spmd"] = spmd_obj
      ext_manifest_path.write_text(json.dumps(m))

    # Missing world rank when loading sharded weights without a live TPU PG.
    _write_spmd({
        "world_size": 1,
        "num_partitions": 1,
        "rank_weights_file_template": "model_weights_rank_{rank}.bin",
        "process_groups": [],
    })
    with et.assert_raises_message(
        RuntimeError,
        tpu="""expected world rank in [0, 1) for sharded weights, got -1""",
    ):
      torch._inductor.aoti_load_package(str(ext_dir))

    # Missing live world rank-to-device mapping when partition_world_ranks is set.
    _write_spmd(
        {
            "world_size": 2,
            "num_partitions": 2,
            "is_subslice": False,
            "partition_world_ranks": [0, 1],
            "process_groups": [],
        },
        num_devices=2,
    )
    with et.assert_raises_message(
        RuntimeError,
        tpu="""expected live world rank-to-device mapping of size 2, got 0""",
    ):
      torch._inductor.aoti_load_package(str(ext_dir))

    _write_spmd({
        "world_size": 1,
        "num_partitions": 1,
        "process_groups": [{"group_name": "missing_pg", "group_size": 1}],
    })
    with et.assert_raises_message(
        RuntimeError,
        tpu="""required SPMD process group 'missing_pg' is not registered in c10d; initialize distributed process groups before loading this AOT package""",
    ):
      torch._inductor.aoti_load_package(str(ext_dir))

    dist.init_process_group(
        backend="gloo", store=dist.HashStore(), rank=0, world_size=1
    )
    try:
      _write_spmd({
          "world_size": 1,
          "num_partitions": 1,
          "process_groups": [{"group_name": "0", "group_size": 1}],
      })
      with et.assert_raises_message(
          RuntimeError,
          tpu="""process group '0' does not have a TPU backend registered""",
      ):
        torch._inductor.aoti_load_package(str(ext_dir))
    finally:
      dist.destroy_process_group()

    dist.init_process_group(
        backend="tpu_dist", store=dist.HashStore(), rank=0, world_size=1
    )
    try:
      _write_spmd(
          {
              "world_size": 8,
              "num_partitions": 8,
              "process_groups": [{"group_name": "0", "group_size": 8}],
          },
          num_devices=8,
      )
      with et.assert_raises_message(
          RuntimeError,
          tpu="""expected process group '0' to have size 8, got 1""",
      ):
        torch._inductor.aoti_load_package(str(ext_dir))

      _write_spmd(
          {
              "world_size": 2,
              "num_partitions": 2,
              "process_groups": [{"group_name": "0", "group_size": 1}],
          },
          num_devices=2,
      )
      with et.assert_raises_message(
          RuntimeError,
          tpu="""expected resolved process group device assignment to have 2 partitions, got 1""",
      ):
        torch._inductor.aoti_load_package(str(ext_dir))

      _write_spmd({
          "world_size": 1,
          "num_partitions": 1,
          "device_assignment": [99],
          "process_groups": [{"group_name": "0", "group_size": 1}],
      })
      with et.assert_raises_message(
          RuntimeError,
          tpu=re.compile(
              r"cannot load SPMD AOT package due to device_assignment"
              r" mismatch: compiled=\[99\] runtime=\[.*\]"
          ),
      ):
        torch._inductor.aoti_load_package(str(ext_dir))

      # Missing shard file and truncated shard file errors.
      _write_spmd({
          "world_size": 1,
          "num_partitions": 1,
          "rank_weights_file_template": "model_weights_rank_{rank}.bin",
          "process_groups": [{"group_name": "0", "group_size": 1}],
      })
      with et.assert_raises_message(
          RuntimeError,
          tpu=re.compile(
              r"cannot read rank weight shard file"
              r" '.*model_weights_rank_0\.bin'"
          ),
      ):
        torch._inductor.aoti_load_package(str(ext_dir))

      (ext_model_dir / "model_weights_rank_0.bin").write_bytes(b"short")
      with et.assert_raises_message(
          RuntimeError,
          tpu=re.compile(r"expected rank weight shard size \d+, got 5"),
      ):
        torch._inductor.aoti_load_package(str(ext_dir))
    finally:
      dist.destroy_process_group()

  @et.why_tpu_only("torch.tpu.compiler.aot_compile_and_package is TPU-only.")
  def test_spmd_deviceless_errors(self):
    tmpdir = pathlib.Path(self.create_tempdir().full_path)
    dist.init_process_group(
        backend="fake", store=dist.HashStore(), rank=0, world_size=8
    )
    try:
      odd_group = dist.new_group(ranks=[0, 1, 2])

      class _OddGroupModel(torch.nn.Module):

        @torch.tpu.distributed.spmd_safe
        def forward(self, x):
          dist.all_reduce(x, group=odd_group)
          return x

      class _UnevenAllToAllModel(torch.nn.Module):

        @torch.tpu.distributed.spmd_safe
        def forward(self, x):
          out = torch.empty_like(x)
          dist.all_to_all_single(
              out,
              x,
              output_split_sizes=[2, 0, 1, 1, 1, 1, 1, 1],
              input_split_sizes=[1, 1, 1, 1, 1, 1, 1, 1],
          )
          return out

      with torch.device("meta"):
        odd_ep = torch.export.export(
            _OddGroupModel().eval(), (torch.empty((2, 4)),)
        )
      with et.assert_raises_message(
          ValueError,
          tpu="""aot_compile_and_package(): expected process group size to divide world_size (8), got 3""",
      ):
        torch.tpu.compiler.aot_compile_and_package(
            odd_ep,
            package_path=tmpdir / "odd.pt2",
            options={"target_topology": "TPU v5 lite:2x4"},
        )

      with torch.device("meta"):
        a2a_ep = torch.export.export(
            _UnevenAllToAllModel().eval(), (torch.empty((8, 4)),)
        )
      with et.assert_raises_message(
          RuntimeError,
          tpu=re.compile(
              r"distributed\.all_to_all_single\(\): uneven splits"
              r" are not supported during deviceless compilation\n\n"
              r"While executing %all_to_all_single.*",
              re.DOTALL,
          ),
      ):
        torch.tpu.compiler.aot_compile_and_package(
            a2a_ep,
            package_path=tmpdir / "uneven_a2a.pt2",
            options={"target_topology": "TPU v5 lite:2x4"},
        )

      # Non-tilable deviceless subgroup [0, 3] on world_size=8 is rejected.
      non_tilable_group = dist.new_group(ranks=[0, 3])

      class _NonTilableModel(torch.nn.Module):

        @torch.tpu.distributed.spmd_safe
        def forward(self, x):
          dist.all_reduce(x, group=non_tilable_group)
          return x

      with torch.device("meta"):
        nt_ep = torch.export.export(
            _NonTilableModel().eval(), (torch.empty((2, 4)),)
        )
      with et.assert_raises_message(
          ValueError,
          tpu="""aot_compile_and_package(): cannot tile process group members [0, 3] into disjoint subgroups covering world_size 8""",
      ):
        torch.tpu.compiler.aot_compile_and_package(
            nt_ep,
            package_path=tmpdir / "non_tilable.pt2",
            options={"target_topology": "TPU v5 lite:2x4"},
        )

      # Deviceless ProcessGroupTpu rejects P2P send/recv and barrier up front.
      deviceless_pg_name = "deviceless_pg_error_test"
      tpu_x = torch.ones((2, 4), dtype=torch.float32, device="tpu:0")
      scoped_pg = tpu_torch_compile.ScopedDevicelessProcessGroups(
          "TPU v5 lite:2x4",
          [(deviceless_pg_name, list(range(8)), [list(range(8))])],
      )
      with scoped_pg as public_to_private:
        with et.assert_raises_message(
            RuntimeError,
            tpu="""ScopedDevicelessProcessGroups.__enter__(): re-entering ScopedDevicelessProcessGroups is not allowed""",
        ):
          with scoped_pg:
            pass
        pg = dist.distributed_c10d._resolve_process_group(  # pylint: disable=protected-access
            dist.distributed_c10d.GroupName(
                public_to_private[deviceless_pg_name]
            )
        )
        with et.assert_raises_message(
            RuntimeError,
            tpu="""send(): point-to-point send is not supported on deviceless process groups""",
        ):
          pg.send([tpu_x], 1, 0)
        with et.assert_raises_message(
            RuntimeError,
            tpu="""recv(): point-to-point recv is not supported on deviceless process groups""",
        ):
          pg.recv([tpu_x], 1, 0)
        backend = pg._get_backend(torch.device("tpu:0"))  # pylint: disable=protected-access
        with et.assert_raises_message(
            RuntimeError,
            tpu="""distributed.barrier(): not supported during deviceless compilation""",
        ):
          backend.barrier(dist.BarrierOptions())
    finally:
      dist.destroy_process_group()

  @et.why_tpu_only("torch.tpu.compiler.aot_compile_and_package is TPU-only.")
  def test_shape_buckets_packaging_errors(self):
    batch = torch.export.Dim("batch", min=1, max=8)
    batch_min4 = torch.export.Dim("batch_min4", min=4, max=8)
    batch_half = torch.export.Dim("batch_half", min=1, max=4)

    class _DynamicSingleInputModel(torch.nn.Module):

      def forward(self, inp: torch.Tensor) -> torch.Tensor:
        return inp + 1.0

    class _DynamicTwoInputModel(torch.nn.Module):

      def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return x + y

    class _ZeroInputModel(torch.nn.Module):

      def forward(self) -> torch.Tensor:
        return torch.empty((2,))

    with torch.device("meta"):
      x = torch.empty((2, 4), dtype=torch.float32)
      x4 = torch.empty((4, 4), dtype=torch.float32)
      x5 = torch.empty((5, 4), dtype=torch.float32)
      y = torch.empty((2, 1), dtype=torch.float32)
      dyn_ep = torch.export.export(
          _DynamicSingleInputModel(), (x,), dynamic_shapes={"inp": {0: batch}}
      )
      min4_ep = torch.export.export(
          _DynamicSingleInputModel(),
          (x4,),
          dynamic_shapes={"inp": {0: batch_min4}},
      )
      derived_ep = torch.export.export(
          _DynamicSingleInputModel(),
          (x4,),
          dynamic_shapes={"inp": {0: 2 * batch_half}},
      )
      shifted_ep = torch.export.export(
          _DynamicSingleInputModel(),
          (x4,),
          dynamic_shapes={"inp": {0: batch_half + 1}},
      )
      shifted_min4_ep = torch.export.export(
          _DynamicSingleInputModel(),
          (x5,),
          dynamic_shapes={"inp": {0: batch_min4 + 1}},
      )
      dyn_two_ep = torch.export.export(
          _DynamicTwoInputModel(),
          (x, y),
          dynamic_shapes={"x": {0: batch}, "y": {0: batch}},
      )
      zero_in_ep = torch.export.export(_ZeroInputModel(), ())

    with tempfile.TemporaryDirectory() as tmpdir:
      out_path = pathlib.Path(tmpdir) / "bucket_err.pt2"
      for ep, opts, exc_type, msg in (
          (
              dyn_ep,
              {"shape_buckets": "1,4"},
              TypeError,
              """aot_compile_and_package(): expected shape_buckets to be a sequence of bucket shapes or None, got str""",
          ),
          (
              dyn_ep,
              {"shape_buckets": []},
              ValueError,
              """aot_compile_and_package(): expected shape_buckets to be non-empty, got []""",
          ),
          (
              zero_in_ep,
              {"shape_buckets": [(1,)]},
              ValueError,
              """aot_compile_and_package(): shape_buckets requires at least one user input tensor""",
          ),
          (
              dyn_ep,
              {"shape_buckets": [123]},
              TypeError,
              """aot_compile_and_package(): expected each entry in shape_buckets to be a shape or sequence of shapes, got int""",
          ),
          (
              dyn_ep,
              {"shape_buckets": [((1, 4), (2, 4))]},
              ValueError,
              """aot_compile_and_package(): expected 1 shape per bucket, got 2""",
          ),
          (
              dyn_two_ep,
              {"shape_buckets": [((1, 4),)]},
              ValueError,
              """aot_compile_and_package(): expected 2 shapes per bucket, got 1""",
          ),
          (
              dyn_two_ep,
              {"shape_buckets": [()]},
              ValueError,
              """aot_compile_and_package(): expected 2 shapes per bucket, got 0""",
          ),
          (
              dyn_two_ep,
              {"shape_buckets": [(1, 4)]},
              TypeError,
              """aot_compile_and_package(): expected each shape in shape_buckets to be a sequence of integers, got int""",
          ),
          (
              dyn_ep,
              {"shape_buckets": [(True, 4)]},
              TypeError,
              """aot_compile_and_package(): expected integer dimensions in shape_buckets, got bool""",
          ),
          (
              dyn_ep,
              {"shape_buckets": [(-1, 4)]},
              ValueError,
              """aot_compile_and_package(): expected shape_buckets dimension to be >= 0, got -1""",
          ),
          (
              dyn_ep,
              {"shape_buckets": [(2, 4), [2, 4]]},
              ValueError,
              """aot_compile_and_package(): duplicate shape bucket [[2, 4]]""",
          ),
          (
              dyn_ep,
              {"shape_buckets": [()]},
              ValueError,
              """aot_compile_and_package(): expected shape bucket input 'inp' to be 2D, got 0D""",
          ),
          (
              dyn_ep,
              {"shape_buckets": [(2, 5)]},
              ValueError,
              """aot_compile_and_package(): expected shape bucket input 'inp' dim 1 to be 4, got 5""",
          ),
          (
              dyn_two_ep,
              {"shape_buckets": [((2, 4), (3, 1))]},
              ValueError,
              """aot_compile_and_package(): expected shape bucket input 'y' dim 0 to match symbolic dim 2, got 3""",
          ),
          (
              derived_ep,
              {"shape_buckets": [(3, 4)]},
              ValueError,
              re.compile(
                  r"aot_compile_and_package\(\): expected shape bucket input"
                  r" 'inp' dim 0 to satisfy symbolic expression .*, got 3"
              ),
          ),
          (
              shifted_ep,
              {"shape_buckets": [(0, 4)]},
              ValueError,
              re.compile(
                  r"aot_compile_and_package\(\): expected shape bucket input"
                  r" 'inp' dim 0 to satisfy symbolic expression .*, got 0"
              ),
          ),
          (
              shifted_min4_ep,
              {"shape_buckets": [(3, 4)]},
              ValueError,
              """aot_compile_and_package(): expected shape bucket input 'inp' dim 0 to be >= 5, got 3""",
          ),
          (
              min4_ep,
              {"shape_buckets": [(3, 4)]},
              ValueError,
              """aot_compile_and_package(): expected shape bucket input 'inp' dim 0 to be >= 4, got 3""",
          ),
          (
              dyn_ep,
              {"shape_buckets": [(16, 4)]},
              ValueError,
              """aot_compile_and_package(): expected shape bucket input 'inp' dim 0 to be <= 8, got 16""",
          ),
      ):
        with self.subTest(expected_msg=msg):
          with et.assert_raises_message(exc_type, tpu=msg):
            torch.tpu.compiler.aot_compile_and_package(
                ep, package_path=out_path, options=opts
            )

      class _BranchModel(torch.nn.Module):

        def forward(self, inp: torch.Tensor) -> torch.Tensor:
          if inp.size(0) < inp.size(1):
            return inp + 1.0
          return inp * 2.0

      branch_ep = torch.export.export(
          _BranchModel(),
          (torch.empty((4, 8), dtype=torch.float32, device="meta"),),
          dynamic_shapes={
              "inp": {0: torch.export.Dim.AUTO, 1: torch.export.Dim.AUTO}
          },
      )
      with et.assert_raises_message(
          ValueError,
          tpu=re.compile(
              r"aot_compile_and_package\(\): shape bucket \[\[8, 4\]\]"
              r" violates exported program guard:.*"
          ),
      ):
        torch.tpu.compiler.aot_compile_and_package(
            branch_ep,
            package_path=out_path,
            options={"shape_buckets": [(2, 6), (8, 4)]},
        )

      branch_ep_no_examples = torch.export.export(
          _BranchModel(),
          (torch.empty((4, 8), dtype=torch.float32, device="meta"),),
          dynamic_shapes={
              "inp": {0: torch.export.Dim.AUTO, 1: torch.export.Dim.AUTO}
          },
      )
      branch_ep_no_examples._example_inputs = None  # pylint: disable=protected-access
      with et.assert_raises_message(
          ValueError,
          tpu="""aot_compile_and_package(): cannot validate shape_buckets against residual export guards because ExportedProgram has no guard evaluator (missing example_inputs or incompatible placeholder signature)""",
      ):
        torch.tpu.compiler.aot_compile_and_package(
            branch_ep_no_examples,
            package_path=out_path,
            options={"shape_buckets": [(2, 6)]},
        )

  @et.why_tpu_only("torch.tpu.compiler.aot_compile_and_package is TPU-only.")
  def test_shape_buckets_runner_errors(self):
    device = torch.device("tpu:0")
    x = torch.ones((2, 4), dtype=torch.float32, device=device)
    batch = torch.export.Dim("batch", min=1, max=8)

    class _DynamicSingleInputModel(torch.nn.Module):

      def forward(self, inp: torch.Tensor) -> torch.Tensor:
        return inp + 1.0

    dyn_ep = torch.export.export(
        _DynamicSingleInputModel(), (x,), dynamic_shapes={"inp": {0: batch}}
    )
    wrong_dtype = torch.ones((1, 4), dtype=torch.int32, device=device)
    unknown_shape = torch.ones((3, 4), dtype=torch.float32, device=device)

    with tempfile.TemporaryDirectory() as tmpdir:
      bucket_pkg = pathlib.Path(tmpdir) / "valid_buckets.pt2"
      torch.tpu.compiler.aot_compile_and_package(
          dyn_ep,
          package_path=bucket_pkg,
          options={"shape_buckets": [(1, 4), (4, 4)]},
      )
      if utils.get_torch_version() < (2, 13):
        return
      compiled = torch._inductor.aoti_load_package(str(bucket_pkg))

      with et.assert_raises_message(
          RuntimeError,
          tpu="""expected dtype float32 for inp, got int32""",
      ):
        compiled(wrong_dtype)

      with et.assert_raises_message(
          RuntimeError,
          tpu="""no compiled shape bucket matches input shapes [[3, 4]]; supported buckets: [[1, 4]], [[4, 4]]""",
      ):
        compiled(unknown_shape)


if __name__ == "__main__":
  multiprocessing.handle_test_main(absltest.main)
