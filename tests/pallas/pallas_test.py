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

"""Tests for Pallas custom kernels."""

from collections.abc import Sequence
import enum
import functools
import os
import pathlib
import re
import sys
from typing import TypeAlias
from unittest import mock
import warnings
from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.interpreters.mlir import ir
import jax.numpy as jnp
import numpy as np
from packaging import version
import torch
import torch._library.custom_ops as torch_custom_ops
import torch.distributed as dist
from torch_tpu._internal import compile as tpu_compile
from torch_tpu._internal import execution_mode
from torch_tpu._internal import pallas
from torch_tpu._internal import testing as tt_testing
from torch_tpu._internal.compile import nested_compile_region
from torch_tpu._internal.export import export as tpu_export
from torch_tpu._internal.ops import splash_attention
from torch_tpu._internal.pallas import _compat
from torch_tpu._internal.profiler import named_scope
from torch_tpu._internal.utils import test_utils
from torch_tpu._internal.utils import utils
from tests import seed_test_utils

EagerMode: TypeAlias = execution_mode.EagerMode
_EagerMode: TypeAlias = execution_mode._EagerMode


def _is_deferred_mode():
  return execution_mode.eager_mode in (
      EagerMode.DEFER_AND_FUSE,
      _EagerMode.INTERNAL_DEFER_ALL,
      EagerMode._INTERNAL_COMPILE_FX_GRAPH,
  )


def _mlir_op_scopes(mlir_text: str) -> list[str]:
  """Returns the composed name scopes of operations in `@main`."""
  with jax.interpreters.mlir.make_ir_context() as ctx:
    module = ir.Module.parse(mlir_text, context=ctx)
    main_block = module.body.operations[0].regions[0].blocks[0]
    scopes = []
    for op in main_block.operations:
      loc = op.location
      if isinstance(loc, ir.NameLoc):
        scopes.append(loc.name_str)
      elif (
          isinstance(loc, ir.CallSiteLoc)
          and isinstance(loc.caller, ir.NameLoc)
          and isinstance(loc.callee, ir.NameLoc)
      ):
        scopes.append(f"{loc.caller.name_str}/{loc.callee.name_str}")
    return scopes


def add_vectors_kernel_body(x_ref, y_ref, o_ref):
  x, y = x_ref[...], y_ref[...]
  o_ref[...] = x + y


def add_vectors_jax(x: jax.Array, y: jax.Array) -> jax.Array:
  dt = jax.ShapeDtypeStruct(x.shape, x.dtype)
  pallas_call = pl.pallas_call(add_vectors_kernel_body, out_shape=dt)
  return pallas_call(x, y)


@pallas.jax_op("pallas::add_vectors")
def add_vectors(x: jax.Array, y: jax.Array) -> jax.Array:
  return add_vectors_jax(x, y)


class _Block(torch.nn.Module):

  def __init__(self, kernel_fn=add_vectors):
    super().__init__()
    self._kernel_fn = kernel_fn

  def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    x = x * y
    with named_scope.named_scope("pallas_phase"):
      return self._kernel_fn(x, y)


class _Model(torch.nn.Module):

  def __init__(self, kernel_fn=add_vectors, num_layers: int = 2):
    super().__init__()
    self.layers = torch.nn.ModuleList(
        [_Block(kernel_fn) for _ in range(num_layers)]
    )

  def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    for layer in self.layers:
      x = layer(x, y)
    return x


def add_subtract_vectors_kernel(x_ref, y_ref, oadd_ref, osub_ref):
  x, y = x_ref[...], y_ref[...]
  oadd_ref[...] = x + y
  osub_ref[...] = x - y


@pallas.jax_op("pallas::add_subtract_vectors")
def add_subtract_vectors(
    x: jax.Array, y: jax.Array
) -> tuple[jax.Array, jax.Array]:
  dt = jax.ShapeDtypeStruct(x.shape, x.dtype)
  return pl.pallas_call(add_subtract_vectors_kernel, out_shape=(dt, dt))(x, y)


def subtract_vectors_kernel(x_ref, y_ref, o_ref):
  x, y = x_ref[...], y_ref[...]
  o_ref[...] = x - y


@pallas.jax_op("pallas::subtract_vectors")
def subtract_vectors(x: jax.Array, y: jax.Array) -> jax.Array:
  return pl.pallas_call(
      subtract_vectors_kernel, out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype)
  )(x, y)


@pallas.jax_op("pallas::pass_through")
def pass_through(x: jax.Array) -> jax.Array:
  return x


def jax_add_or_subtract_vectors_wrapper(
    mode: str, x: jax.Array, y: jax.Array
) -> jax.Array:
  """Emulate kernel lib like tokamax with thin JAX wrapper around pallas.

  TorchTPU custom kernel calls require that all input and output arguments are
  tensor (or None) types, so a function like this must be further wrapped before
  use, i.e. `functools.partial(jax_add_or_subtract_vectors_wrapper, "add")`.

  This constraint can be changed but should be revisited once use cases and
  usability requirements are more concrete.

  Args:
    mode: The mode to use, either "add" or "sub".
    x: The first input tensor.
    y: The second input tensor.

  Returns:
    The result of the addition or subtraction.
  """

  @functools.partial(jax.jit, static_argnums=(0,))
  def _add_or_subtract_vectors_kernel(mode, x_ref, y_ref, o_ref):
    x, y = x_ref[...], y_ref[...]
    if mode == "add":
      o_ref[...] = x + y
    else:
      o_ref[...] = x - y

  out_shape = jax.ShapeDtypeStruct(x.shape, x.dtype)
  wrapped = functools.partial(_add_or_subtract_vectors_kernel, mode)
  return pl.pallas_call(wrapped, out_shape=out_shape)(x, y)


def _donate_kernel(
    x: jax.Array, kv: jax.Array, scale: int, *, mode: str = "a"
) -> tuple[jax.Array, jax.Array]:
  del mode  # Unused.
  return x * scale, kv


class TestPallasKernels(seed_test_utils.RepeatableTest):

  def setUp(self):
    super().setUp()
    tt_testing.reset_eager_state()
    self.device = torch.device("tpu")

  def _assert_donated(self, x: torch.Tensor):
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=verify buffer donation
        RuntimeError,
        re.compile(
            r".*(Buffer has been deleted or donated|cannot start a device to"
            r" host copy from a donated or deleted buffer).*"
        ),
    ):
      x.cpu()

  def test_kernel_single_output_decorator(self):
    x = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32, device=self.device)
    y = torch.tensor([0.4, 0.5, 0.6], dtype=torch.float32, device=self.device)
    expected = torch.add(x, y).to("cpu")
    actual = add_vectors(x, y).to("cpu")
    test_utils.assert_close(actual, expected)

  def test_kernel_multiple_outputs(self):
    x = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32, device=self.device)
    y = torch.tensor([0.4, 0.5, 0.6], dtype=torch.float32, device=self.device)
    expected_add = torch.add(x, y).to("cpu")
    expected_sub = torch.sub(x, y).to("cpu")
    actual_add, actual_sub = add_subtract_vectors(x, y)
    test_utils.assert_close(actual_add.to("cpu"), expected_add)
    test_utils.assert_close(actual_sub.to("cpu"), expected_sub)

  def test_kernel_called_twice_same_shapes(self):
    x = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32, device=self.device)
    y = torch.tensor([0.4, 0.5, 0.6], dtype=torch.float32, device=self.device)
    z = torch.tensor([0.7, 0.8, 0.9], dtype=torch.float32, device=self.device)
    expected = torch.add(torch.add(x, y), z).to("cpu")
    actual = add_vectors(add_vectors(x, y), z).to("cpu")
    test_utils.assert_close(actual, expected)

  def test_kernel_called_twice_different_shapes(self):
    x = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32, device=self.device)
    y = torch.tensor([0.4, 0.5, 0.6], dtype=torch.float32, device=self.device)
    z = torch.tensor([0.7, 0.8], dtype=torch.float32, device=self.device)
    w = torch.tensor([0.9, 1.0], dtype=torch.float32, device=self.device)
    expected = torch.cat([torch.add(x, y), torch.add(z, w)]).to("cpu")
    actual = torch.cat([add_vectors(x, y), add_vectors(z, w)]).to("cpu")
    test_utils.assert_close(actual, expected)

  def test_two_different_kernels(self):
    x = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32, device=self.device)
    y = torch.tensor([0.4, 0.5, 0.6], dtype=torch.float32, device=self.device)
    z = torch.tensor([0.7, 0.8, 0.9], dtype=torch.float32, device=self.device)
    expected = torch.sub(torch.add(x, y), z).to("cpu")
    actual = subtract_vectors(add_vectors(x, y), z).to("cpu")
    test_utils.assert_close(actual, expected)

  def test_two_kernels_same_name_different_kwargs(self):

    def add_vectors_with_metadata_jax(x: jax.Array, y: jax.Array) -> jax.Array:
      return pl.pallas_call(
          add_vectors_kernel_body,
          out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
          debug=True,
          metadata={"foo": "bar"},
      )(x, y)

    add_vectors_with_metadata = pallas.jax_op(
        "pallas::add_vectors_with_metadata", add_vectors_with_metadata_jax
    )

    x = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32, device=self.device)
    y = torch.tensor([0.4, 0.5, 0.6], dtype=torch.float32, device=self.device)
    expected = torch.add(x, y).to("cpu")
    actual_no_metadata = add_vectors(x, y).to("cpu")
    actual_with_metadata = add_vectors_with_metadata(x, y).to("cpu")
    test_utils.assert_close(actual_no_metadata, expected)
    test_utils.assert_close(actual_with_metadata, expected)

  @absltest.skip(
      "This is expected to fail now that we wrap in"
      " torch.library.custom_ops (see cl/892251072)."
  )
  def test_two_kernels_same_name_different_func(self):
    """Test two different kernels registered with the same name.

    The explicit name of a kernel is used for debuggability. The function ID
    should be used to distinguish different python kernels.
    """

    def sub_vectors_kernel(x_ref, y_ref, o_ref):
      x, y = x_ref[...], y_ref[...]
      o_ref[...] = x - y

    def sub_vectors_jax(x: jax.Array, y: jax.Array) -> jax.Array:
      return pl.pallas_call(
          sub_vectors_kernel, out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype)
      )(x, y)

    add_vectors_fn = pallas.jax_op("pallas::math_kernel", add_vectors_jax)
    sub_vectors_fn = pallas.jax_op("pallas::math_kernel", sub_vectors_jax)

    x = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32, device=self.device)
    y = torch.tensor([0.4, 0.5, 0.6], dtype=torch.float32, device=self.device)
    expected_add = torch.add(x, y).to("cpu")
    expected_sub = torch.sub(x, y).to("cpu")
    actual_add = add_vectors_fn(x, y).to("cpu")
    actual_sub = sub_vectors_fn(x, y).to("cpu")
    test_utils.assert_close(actual_add, expected_add)
    test_utils.assert_close(actual_sub, expected_sub)

  def test_kernel_donating(self):

    donating_add_vectors = pallas.jax_op(
        "pallas::donating_add_vectors",
        add_vectors_jax,
        donate_argnums=(0,),
    )
    x = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32, device=self.device)
    y = torch.tensor([0.4, 0.5, 0.6], dtype=torch.float32, device=self.device)
    expected = torch.add(x, y).to("cpu")
    actual = donating_add_vectors(x, y).to("cpu")
    test_utils.assert_close(actual, expected)
    # x should be donated by the output
    self._assert_donated(x)
    # y should not be donated
    expected_y = torch.tensor(
        [0.4, 0.5, 0.6], dtype=torch.float32, device="cpu"
    )
    test_utils.assert_close(y.to("cpu"), expected_y)

  def test_kernel_donation_inplace(self):

    donating_add_vectors = pallas.jax_op(
        "pallas::donating_add_vectors",
        add_vectors_jax,
        donate_argnums=(0,),
    )

    def add_vectors_inplace(x: torch.Tensor, y: torch.Tensor) -> None:
      result = donating_add_vectors(x, y)
      x.set_(result)

    x = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32, device=self.device)
    y = torch.tensor([0.4, 0.5, 0.6], dtype=torch.float32, device=self.device)
    expected = torch.add(x, y).to("cpu")
    add_vectors_inplace(x, y)
    test_utils.assert_close(x, expected)
    expected_y = torch.tensor([0.4, 0.5, 0.6], dtype=torch.float32)
    test_utils.assert_close(y.to("cpu"), expected_y)

  def test_kernel_donation_invalidates_deferred_op(self):

    donating_add_vectors = pallas.jax_op(
        "pallas::donating_add_vectors",
        add_vectors_jax,
        donate_argnums=(0,),
    )
    x = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32, device=self.device)
    y = torch.tensor([0.4, 0.5, 0.6], dtype=torch.float32, device=self.device)

    # Run the donating operation, consuming the pre-donation value of x.
    z = donating_add_vectors(x, y)
    z.cpu()  # force execution

    self._assert_donated(x)

  def test_pallas_kernel_compiled_mode(self):

    def add_vectors_backward_kernel(g_ref, o_x_ref, o_y_ref):
      g = g_ref[...]
      o_x_ref[...] = g
      o_y_ref[...] = g

    @pallas.jax_op("pallas::add_vectors_backward")
    def add_vectors_backward(g: jax.Array) -> tuple[jax.Array, jax.Array]:
      dt = jax.ShapeDtypeStruct(g.shape, g.dtype)
      return pl.pallas_call(add_vectors_backward_kernel, out_shape=(dt, dt))(g)

    add_vectors_op = pallas.jax_op(
        "pallas::add_vectors_with_autograd",
        add_vectors_jax,
    )

    add_vectors_op.register_autograd(
        lambda ctx, grad: add_vectors_backward(grad)
    )

    @torch.compile(
        fullgraph=True, dynamic=False, backend=tpu_compile.TpuBackend()
    )
    def add_vectors_sum(x, y):
      return add_vectors_op(x, y).sum()

    x = torch.tensor(
        [0.1, 0.2, 0.3], dtype=torch.float32, device=self.device
    ).requires_grad_(True)
    y = torch.tensor(
        [0.4, 0.5, 0.6], dtype=torch.float32, device=self.device
    ).requires_grad_(True)

    # Do the forward pass.
    expected_forward = torch.add(x, y).sum()
    actual_forward = add_vectors_sum(x, y)
    test_utils.assert_close(
        actual_forward.detach().to("cpu"), expected_forward.detach().to("cpu")
    )

    # Do the backward pass for the non-compiled run.
    expected_forward.backward()
    x_grad_expected = x.grad.to("cpu")
    y_grad_expected = y.grad.to("cpu")
    x.grad = None
    y.grad = None

    # Do the backward pass for the compiled run.
    actual_forward.backward()
    x_grad_actual = x.grad.to("cpu")
    y_grad_actual = y.grad.to("cpu")
    test_utils.assert_close(x_grad_actual, x_grad_expected)
    test_utils.assert_close(y_grad_actual, y_grad_expected)

  def test_kernel_donating_compiled_mode(self):

    torch_donating_add_vectors = pallas.jax_op(
        "pallas::add_vectors_donated",
        add_vectors_jax,
        donate_argnums=(0,),
    )

    x = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32, device=self.device)
    y = torch.tensor([0.4, 0.5, 0.6], dtype=torch.float32, device=self.device)

    @torch.compile(
        fullgraph=True, dynamic=False, backend=tpu_compile.TpuBackend()
    )
    def donated_add_vectors_sum(x, y):
      return torch_donating_add_vectors(x, y).sum()

    expected_updated_x = torch.add(
        torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32, device="cpu"),
        torch.tensor([0.4, 0.5, 0.6], dtype=torch.float32, device="cpu"),
    )
    expected_sum = expected_updated_x.sum()

    actual_sum = donated_add_vectors_sum(x, y)
    test_utils.assert_close(actual_sum.to("cpu"), expected_sum)
    self._assert_donated(x)

  def test_kernel_donation_inplace_compiled_mode(self):

    donating_add_vectors = pallas.jax_op(
        "pallas::donating_add_vectors",
        add_vectors_jax,
        donate_argnums=(0,),
    )

    @torch.compile(
        fullgraph=True, dynamic=False, backend=tpu_compile.TpuBackend()
    )
    def add_vectors_inplace(x: torch.Tensor, y: torch.Tensor) -> None:
      result = donating_add_vectors(x, y)
      x.copy_(result)

    x = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32, device=self.device)
    y = torch.tensor([0.4, 0.5, 0.6], dtype=torch.float32, device=self.device)
    expected = torch.add(x, y).to("cpu")
    add_vectors_inplace(x, y)
    test_utils.assert_close(x, expected)
    expected_y = torch.tensor([0.4, 0.5, 0.6], dtype=torch.float32)
    test_utils.assert_close(y.to("cpu"), expected_y)

  def test_kernel_compiled_mode_donation_invalidates_deferred_op(self):

    donating_add_vectors = pallas.jax_op(
        "pallas::donating_add_vectors",
        add_vectors_jax,
        donate_argnums=(0,),
    )

    # These tensors are intentionally 2D as it triggers the flatten -> unflatten
    # behaviour (b/479542146).
    x = torch.tensor([[0.1, 0.2, 0.3]], dtype=torch.float32, device=self.device)
    y = torch.tensor([[0.4, 0.5, 0.6]], dtype=torch.float32, device=self.device)

    # Create a deferred op that depends on the pre-donation value of x.
    pre_x_sum = x.sum()

    debugs: list[tpu_compile.TpuCompileDebug] = []

    # Run a donating compiled operation.
    @torch.compile(
        fullgraph=True,
        dynamic=False,
        backend=tpu_compile.TpuBackend(),
        options={"debug_callback": debugs.append},
    )
    def donated_add_vectors_sum(x, y):
      return donating_add_vectors(x, y).sum()

    _ = donated_add_vectors_sum(x, y)

    self.assertLen(debugs, 1)
    executables = debugs[0].compiled_executables
    self.assertLen(executables, 1)
    self.assertIn(
        "jax.buffer_donor",
        debugs[0].stablehlo_forward_text[0],
    )

    # The pre-donation value of x can no longer be used if we are in deferred
    # mode.
    if _is_deferred_mode():
      self._assert_donated(pre_x_sum)
    else:
      pre_x_sum.cpu()

  def test_kernel_compile_both_donated_and_non_donated_ops(self):

    donating_add_vectors = pallas.jax_op(
        "pallas::add_vectors_donated",
        add_vectors_jax,
        donate_argnums=(0,),
    )

    x = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32, device=self.device)
    y = torch.tensor([0.4, 0.5, 0.6], dtype=torch.float32, device=self.device)

    @torch.compile(
        fullgraph=True, dynamic=False, backend=tpu_compile.TpuBackend()
    )
    def x_used_and_donated(x, y):
      # This op uses x but does not donate it.
      x_sum = x.sum()
      # This op donates x.
      z = donating_add_vectors(x, y)

      return x_sum, z

    # This operation executes successfully, because both uses of x are provided
    # to XLA; it inserts defensive copies as needed.
    x_sum, z = x_used_and_donated(x, y)
    test_utils.assert_close(x_sum.cpu(), torch.tensor(0.6, dtype=torch.float32))
    test_utils.assert_close(
        z.cpu(), torch.tensor([0.5, 0.7, 0.9], dtype=torch.float32)
    )

  def test_jax_kernel_wrapper_simple(self):
    """Test a kernel wrapper that is a simple passthrough to a JAX kernel."""

    @pallas.jax_op("pallas::simple_add_fn")
    def add_fn(x: jax.Array, y: jax.Array) -> jax.Array:
      return jax.numpy.add(x, y)

    x = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32, device=self.device)
    y = torch.tensor([0.4, 0.5, 0.6], dtype=torch.float32, device=self.device)
    expected = torch.add(x, y).to("cpu")
    actual = add_fn(x, y).to("cpu")
    test_utils.assert_close(actual, expected)

  def test_jax_kernel_wrapper_with_donation(self):
    """Test a kernel wrapper with a donated argument."""

    @pallas.jax_op("pallas::add_fn", donate_argnums=(0,))
    def add_fn(x: jax.Array, y: jax.Array) -> jax.Array:
      return jax.numpy.add(x, y)

    x = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32, device=self.device)
    y = torch.tensor([0.4, 0.5, 0.6], dtype=torch.float32, device=self.device)
    expected = torch.add(x, y).to("cpu")
    actual = add_fn(x, y)
    test_utils.assert_close(actual.cpu(), expected)
    # x should be donated by the output.
    self._assert_donated(x)

  def test_jax_kernel_with_trace_time_conditional(self):
    """Test a kernel wrapper that has a trace time conditional.

    This is a common requirement for kernel libraries like Tokamax, where
    different kernels are selected at call time based on compile time constants.

    Today TorchTPU requires all kernels to resolve their trace time args with
    a wrapper function, i.e. `functools.partial`. This can be revisited once
    use cases and usability requirements are more concrete.
    """
    add_fn = functools.partial(jax_add_or_subtract_vectors_wrapper, "add")
    sub_fn = functools.partial(jax_add_or_subtract_vectors_wrapper, "sub")

    add_kernel = pallas.jax_op("pallas::add_fn", add_fn)
    sub_kernel = pallas.jax_op("pallas::sub_fn", sub_fn)

    x = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32, device=self.device)
    y = torch.tensor([0.4, 0.5, 0.6], dtype=torch.float32, device=self.device)
    add_expected = torch.add(x, y).to("cpu")
    sub_expected = torch.sub(x, y).to("cpu")
    actual_add = add_kernel(x, y).to("cpu")
    actual_sub = sub_kernel(x, y).to("cpu")
    test_utils.assert_close(actual_add, add_expected)
    test_utils.assert_close(actual_sub, sub_expected)

  def test_jax_kernel_retains_unused_operands(self):
    """jax_op retains operands the traced function does not use.

    A JAX function that does not reference one of its tensor arguments would
    normally have that argument dead-code-eliminated by jax.jit, leaving the
    exported kernel with fewer operands than the torch wrapper passes (which
    then fails to specialize). jax_op always builds the kernel with
    keep_unused so the operand is retained.
    """

    def ignore_second(x: jax.Array, y: jax.Array) -> jax.Array:  # pylint: disable=unused-argument
      # y is intentionally unused; it must not be pruned from the kernel.
      return jax.numpy.multiply(x, 2.0)

    op = pallas.jax_op("keep_unused_test::ignore_second", ignore_second)
    x = torch.ones((16, 8), dtype=torch.float32, device=self.device)
    y = torch.ones((16, 8), dtype=torch.float32, device=self.device)
    expected = (x * 2).to("cpu")
    actual = op(x, y).to("cpu")
    test_utils.assert_close(actual, expected)

  def test_jax_kernel_with_static_argnums(self):
    """Test custom_jax_kernel with static_argnums."""
    kernel = pallas.jax_op(
        "pallas::jax_test", jax_add_or_subtract_vectors_wrapper
    )

    x = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32, device=self.device)
    y = torch.tensor([0.4, 0.5, 0.6], dtype=torch.float32, device=self.device)
    add_expected = torch.add(x, y).to("cpu")
    sub_expected = torch.sub(x, y).to("cpu")
    actual_add = kernel("add", x, y).to("cpu")
    actual_sub = kernel("sub", x, y).to("cpu")
    test_utils.assert_close(actual_add, add_expected)
    test_utils.assert_close(actual_sub, sub_expected)

  def test_kernel_wrapper_with_none_return(self):
    """Simulate kernel libraries like tokamax that wrap pallas kernels."""

    @pallas.jax_op("pallas::jax_test")
    def wrapper() -> None:
      return None

    none = wrapper()
    self.assertIsNone(none)

  def test_kernel_wrapper_with_none_input(self):
    """Simulate kernel libraries like tokamax that wrap pallas kernels."""

    @pallas.jax_op("pallas::jax_test")
    def wrapper(x: jax.Array, y: jax.Array | None) -> jax.Array:
      if y is None:
        return x
      return jax.numpy.add(x, y)

    x = torch.tensor([1.0, 2.0, 3.0], device=self.device)
    z = wrapper(x, None)
    test_utils.assert_close(z.cpu(), x.cpu())

  def test_kernel_wrapper_with_none_input_new_syntax(self):
    """Simulate kernel libraries like tokamax that wrap pallas kernels."""

    @pallas.jax_op("pallas::jax_test")
    def wrapper(x: jax.Array, y: jax.Array | None) -> jax.Array:
      if y is None:
        return x
      return jax.numpy.add(x, y)

    x = torch.tensor([1.0, 2.0, 3.0], device=self.device)
    z = wrapper(x, None)
    test_utils.assert_close(z.cpu(), x.cpu())

  def test_jax_op_with_defaulted_int(self):
    """Check that we can bind torch support-types to the kernel."""

    def bias_add_kernel(x: jax.Array, bias: int = 1) -> jax.Array:
      return x + bias

    bias_add_op = pallas.jax_op("pallas::bias_add_kernel", bias_add_kernel)

    x = torch.tensor([1.0, 2.0, 3.0], device=self.device)
    x_plus_one = bias_add_op(x)
    test_utils.assert_close(x_plus_one.cpu(), x.cpu() + 1)

    # Check that we can override the default value with a positional argument.
    x_plus_two = bias_add_op(x, 2)
    test_utils.assert_close(x_plus_two.cpu(), x.cpu() + 2)

    # Check that we can override the default value with a keyword argument.
    x_plus_two = bias_add_op(x, bias=3)
    test_utils.assert_close(x_plus_two.cpu(), x.cpu() + 3)

  def test_jax_op_with_bound_mesh(self):
    """Simulate distributed kernels.

    Including pretty much any kernel that takes a non-torch types.
    """

    def kernel(x: jax.Array, mesh: jax.sharding.Mesh) -> jax.Array:
      del mesh
      return x + 1

    x = torch.tensor([1.0, 2.0, 3.0], device=self.device)
    mesh = jax.sharding.Mesh(jax.numpy.arange(8), "x")

    kernel_op = pallas.jax_op(
        "pallas::jax_test", functools.partial(kernel, mesh=mesh)
    )
    z = kernel_op(x)
    test_utils.assert_close(z.cpu(), x.cpu() + 1)

  def test_symbolic_shape_raises_error(self):
    symbolic_shape = torch.fx.experimental.symbolic_shapes
    shape_env = symbolic_shape.ShapeEnv()

    x = torch.randn(5, device=self.device)
    with torch._subclasses.FakeTensorMode(shape_env=shape_env) as mode:
      fake_x = mode.from_tensor(
          x,
          symbolic_context=symbolic_shape.StatelessSymbolicContext(
              dynamic_sizes=[symbolic_shape.DimDynamic.DYNAMIC]
          ),
      )
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=verify symbolic shape
          RuntimeError, "Symbolic dimensions are not supported"
      ):
        pass_through(fake_x)

  def test_fake_tensor_on_tpu(self):
    x = torch.randn(5, device="tpu")
    with torch._subclasses.FakeTensorMode() as mode:
      fake_x = mode.from_tensor(x)
      y = pass_through(fake_x)
      self.assertEqual(y.device, x.device)

  # The following aliasing tests are for the deprecated input_output_aliases
  # so are not comprehensive.
  def test_kernel_input_output_aliases(self):

    alised_add_vectors = pallas.custom_jax_kernel(
        add_vectors_jax,
        input_output_aliases={0: 0},
    )
    x = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32, device=self.device)
    y = torch.tensor([0.4, 0.5, 0.6], dtype=torch.float32, device=self.device)
    expected_x = torch.add(x, y).to("cpu")
    actual_x = alised_add_vectors(x, y).to("cpu")
    test_utils.assert_close(actual_x, expected_x)
    test_utils.assert_close(x.to("cpu"), expected_x)

  def test_kernel_input_output_aliasing_compiled_mode(self):

    aliasing_add_vectors = pallas.custom_jax_kernel(
        add_vectors_jax,
        name="add_vectors",
        input_output_aliases={0: 0},
    )

    torch_aliasing_add_vectors = torch.library.custom_op(
        "pallas::aliasing_add_vectors",
        lambda x, y: aliasing_add_vectors(x, y).clone(),
        mutates_args=("x",),
        schema="(Tensor(a!) x, Tensor y) -> Tensor",
        device_types=["tpu"],
    )
    torch_aliasing_add_vectors.register_fake(lambda x, _: torch.empty_like(x))

    x = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32, device=self.device)
    y = torch.tensor([0.4, 0.5, 0.6], dtype=torch.float32, device=self.device)

    @torch.compile(
        fullgraph=True, dynamic=False, backend=tpu_compile.TpuBackend()
    )
    def aliased_add_vectors_sum(x, y):
      return torch_aliasing_add_vectors(x, y).sum()

    expected_updated_x = torch.add(
        torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32, device="cpu"),
        torch.tensor([0.4, 0.5, 0.6], dtype=torch.float32, device="cpu"),
    )
    expected_sum = expected_updated_x.sum()

    actual_sum = aliased_add_vectors_sum(x, y)
    test_utils.assert_close(actual_sum.to("cpu"), expected_sum)
    test_utils.assert_close(x.to("cpu"), expected_updated_x)

  def test_inconsistent_donate_and_aliases_raises_error(self):
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=no jax in errors tests
        ValueError,
        "donate_argnums must be None or the same as the keys of"
        " input_output_aliases.",
    ):
      pallas.custom_jax_kernel(
          add_vectors_jax,
          name="add_vectors",
          input_output_aliases={0: 0},
          donate_argnums=(1,),
      )

  def test_jax_dot_grad_for_backwards(self):
    """Test usage of jax.grad to generate a backwards function.

    The pullback returned from VJP is not fully parameterized.
    Although strictly "purely functional",
    it is a closure that bakes in the inputs and is intended to be disposable.

    We need to match the PyTorch
    torch._library.custom_ops.CustomOpDef.register_autograd()
    expectation of a fully parameterized, reusable, non-disposable
    backward function.

    The math trick to do this is to multiply the outputs by their grad
    and sum them, or f(x) * grad_output. Then use jax.grad.

    The math there is that the upstream grads are a "linear model"
    of every single op that comes after this, by definition, since
    grad_output = d_L / d_output. But it gets treated as a constant
    by jax.grad. So when jax.grad calculates g'(x) where g(x) = f(x) * grad_y,
    g'(x) == f'(x) * grad_y. The first term is the Jacobian. The second
    op is the Product. And the final term is the vector of grads. Hence,
    we have created a Vector Jacobian Product function, fully parameterized.
    """

    # Create the kernel in JAX. Do not jax.jit this, jax_op will do it later.
    def mul_and_add_scalars_jax_kernel(
        x: jax.Array, y: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
      if x.ndim != 0 or y.ndim != 0:
        raise ValueError("Only scalars are supported.")
      return jax.numpy.multiply(x, y), jax.numpy.add(x, y)

    # Employ the scalar surrogate trick to make jax.grad
    # create the backward. We don't want to write it ourselves.
    # Do not jax.jit this, jax_op will do it later.
    # This trick will recalculate forward in cases where
    # the grad function inherently contains the forward, such as
    # the canonical example of exp(x). Advanced cases can
    # write the backward in math, or, for lax ops, attempt to
    # extract them from jax._src.interpreters.ad.primitive_jvps
    def mul_and_add_scalars_backward_jax_kernel(
        x: jax.Array, y: jax.Array, d_mul: jax.Array, d_add: jax.Array
    ) -> tuple[jax.Array, jax.Array]:

      def scalar_surrogate(x_local: jax.Array, y_local: jax.Array):
        output_mul, output_add = mul_and_add_scalars_jax_kernel(
            x_local, y_local
        )
        return output_mul * d_mul + output_add * d_add

      dx, dy = jax.grad(fun=scalar_surrogate, argnums=(0, 1))(x, y)

      return dx, dy

    # Register the forward and backwards as PyTorch custom ops.
    # This is consistent with `torch.library.triton_op`:
    # "If you want the backward to call Triton kernels,
    # then those must be wrapped in triton_op as well"
    # https://docs.pytorch.org/tutorials/recipes/torch_compile_user_defined_triton_kernel_tutorial.html
    mul_and_add_scalars: torch._library.custom_ops.CustomOpDef = pallas.jax_op(
        "test::mul_and_add_scalars", mul_and_add_scalars_jax_kernel
    )
    mul_and_add_scalars_backward: torch._library.custom_ops.CustomOpDef = (
        pallas.jax_op(
            "test::mul_and_add_scalars_backward",
            mul_and_add_scalars_backward_jax_kernel,
        )
    )

    # We have the ops registered with PyTorch,
    # but now we need to register the second op
    # as the autograd for the first op.
    def setup_context(ctx, inputs, output):
      del output  # Unused
      ctx.save_for_backward(*inputs)

    def backward(ctx, d_mul, d_add):
      x, y = ctx.saved_tensors
      return mul_and_add_scalars_backward(x, y, d_mul, d_add)

    mul_and_add_scalars.register_autograd(backward, setup_context=setup_context)

    # We are done! We have a custom op implemented in JAX
    # with its own backward implemented in JAX, fully
    # registered with torch.library for composability with
    # torch.compile and autograd.

    # Arrange - Create input
    x = torch.tensor(2.0, requires_grad=True, device=self.device)
    y = torch.tensor(7.0, requires_grad=True, device=self.device)

    with self.subTest("test mul, dL/dout = 11.0"):
      # Act - Forward
      output_mul, output_add = mul_and_add_scalars(x, y)

      # Assert - Forward output
      # No need for test_utils.assert_close - these are integer-valued outputs.
      self.assertEqual(output_mul.item(), 14.0)
      self.assertEqual(output_add.item(), 9.0)

      # Act - backward on d_mul.
      output_mul.backward(
          torch.tensor(11.0, device=self.device), retain_graph=True
      )

      # Assert - backward on d_mul
      expected_dx = 7.0 * 11.0
      expected_dy = 2.0 * 11.0
      self.assertEqual(x.grad.item(), expected_dx)
      self.assertEqual(y.grad.item(), expected_dy)

    with self.subTest("test mul, dL/dout = -13.0"):
      # Arrange - clear grads on graph
      x.grad = None
      y.grad = None

      # Act - backward on d_mul again.
      output_mul.backward(
          torch.tensor(-13.0, device=self.device), retain_graph=True
      )

      # Assert - backward on d_mul again.
      expected_dx = 7.0 * -13.0
      expected_dy = 2.0 * -13.0
      self.assertEqual(x.grad.item(), expected_dx)
      self.assertEqual(y.grad.item(), expected_dy)

    with self.subTest("test add, dL/dout = 17.0"):
      # Arrange - clear grads on graph
      x.grad = None
      y.grad = None

      # Act - backward on d_add.
      output_add.backward(torch.tensor(17.0, device=self.device))

      # Assert - backward on d_add
      self.assertEqual(x.grad.item(), 17.0)
      self.assertEqual(y.grad.item(), 17.0)

    with self.subTest("no graph break"):
      # Arrange
      # @torch.compile(
      #     backend="tpu",
      #     fullgraph=True,
      # )
      def step(a, b):
        out_mul, out_add = mul_and_add_scalars(a, b)
        x = out_mul + out_add + a.cos()
        loss = -((x - 10.0) ** 2)
        loss.backward()
        return loss, a.grad, b.grad

      # Act
      print(utils.format_model(step, x, y, shlo=True))
      del step

      # Assert
      # Machine validation of the MLIR is beyond the scope of a unit test,
      # but we can manually inspect the above print to see that
      # the jax kernels are called, and per discussions with xla experts,
      # a call is ultimately inlined and flattened.
      # pylint: disable=line-too-long
      #
      # module @tt_jit_export_L175C0_dispatch_fx_node_neg {
      #   func.func private @"test::mul_and_add_scalars_backward_0x728519e39ec5d7ce"(%arg0: tensor<f32> {mhlo.sharding = "{replicated}"}, %arg1: tensor<f32> {mhlo.sharding = "{replicated}"}, %arg2: tensor<f32> {mhlo.sharding = "{replicated}"}, %arg3: tensor<f32> {mhlo.sharding = "{replicated}"}) -> (tensor<f32>, tensor<f32>) {  # ruff: ignore[line-too-long]
      #     %0 = stablehlo.multiply %arg2, %arg1 : tensor<f32>
      #     %1 = stablehlo.add %arg3, %0 : tensor<f32>
      #     %2 = stablehlo.multiply %arg0, %arg2 : tensor<f32>
      #     %3 = stablehlo.add %arg3, %2 : tensor<f32>
      #     return %1, %3 : tensor<f32>, tensor<f32>
      #   }
      #   func.func private @"test::mul_and_add_scalars_0x5affe934a9008caa"(%arg0: tensor<f32> {mhlo.sharding = "{replicated}"}, %arg1: tensor<f32> {mhlo.sharding = "{replicated}"}) -> (tensor<f32>, tensor<f32>) {  # ruff: ignore[line-too-long]
      #     %0 = stablehlo.multiply %arg0, %arg1 : tensor<f32>
      #     %1 = stablehlo.add %arg0, %arg1 : tensor<f32>
      #     return %0, %1 : tensor<f32>, tensor<f32>
      #   }
      #   func.func @main(%arg0: tensor<f32>, %arg1: tensor<f32>) -> (tensor<f32>, tensor<f32>, tensor<f32>) {  # ruff: ignore[line-too-long]
      #     %cst = stablehlo.constant dense<2.000000e+00> : tensor<f64>
      #     %cst_0 = stablehlo.constant dense<1.000000e+00> : tensor<f32>
      #     %cst_1 = stablehlo.constant dense<1.000000e+01> : tensor<f64>
      #     %0 = stablehlo.cosine %arg0 : tensor<f32>
      #     %1:2 = call @"test::mul_and_add_scalars_0x5affe934a9008caa"(%arg0, %arg1) : (tensor<f32>, tensor<f32>) -> (tensor<f32>, tensor<f32>)  # ruff: ignore[line-too-long]
      #     %2 = stablehlo.add %1#0, %1#1 : tensor<f32>
      #     %3 = stablehlo.add %2, %0 : tensor<f32>
      #     %4 = stablehlo.convert %3 : (tensor<f32>) -> tensor<f64>
      #     %cst_2 = stablehlo.constant dense<-1.000000e+00> : tensor<f64>
      #     %5 = stablehlo.multiply %cst_1, %cst_2 : tensor<f64>
      #     %6 = stablehlo.add %4, %5 : tensor<f64>
      #     %7 = stablehlo.convert %6 : (tensor<f64>) -> tensor<f32>
      #     %8 = stablehlo.power %7, %cst_0 : tensor<f32>
      #     %9 = stablehlo.convert %8 : (tensor<f32>) -> tensor<f64>
      #     %10 = stablehlo.multiply %9, %cst : tensor<f64>
      #     %11 = stablehlo.convert %10 : (tensor<f64>) -> tensor<f32>
      #     %cst_3 = stablehlo.constant dense<1.000000e+00> : tensor<f32>
      #     %12 = stablehlo.negate %cst_3 : tensor<f32>
      #     %13 = stablehlo.multiply %12, %11 : tensor<f32>
      #     %14:2 = call @"test::mul_and_add_scalars_backward_0x728519e39ec5d7ce"(%arg0, %arg1, %13, %13) : (tensor<f32>, tensor<f32>, tensor<f32>, tensor<f32>) -> (tensor<f32>, tensor<f32>)  # ruff: ignore[line-too-long]
      #     %15 = stablehlo.sine %arg0 : tensor<f32>
      #     %16 = stablehlo.negate %15 : tensor<f32>
      #     %17 = stablehlo.multiply %13, %16 : tensor<f32>
      #     %18 = stablehlo.add %17, %14#0 : tensor<f32>
      #     %cst_4 = stablehlo.constant dense<2.000000e+00> : tensor<f32>
      #     %19 = stablehlo.power %7, %cst_4 : tensor<f32>
      #     %20 = stablehlo.negate %19 : tensor<f32>
      #     return %20, %18, %14#1 : tensor<f32>, tensor<f32>, tensor<f32>
      #   }
      # }
      # pylint: enable=line-too-long

    with self.subTest("composable_with_compile"):
      # Arrange - setup compiled function
      @torch.compile(backend="tpu")
      def step2(x_local, y_local):
        mul_out, add_out = mul_and_add_scalars(x_local, y_local)
        # This means grad_mul_out = 2, grad_add_out = -3.
        mul_out.backward(
            torch.tensor(2.0, device=x_local.device), retain_graph=True
        )
        add_out.backward(torch.tensor(-3.0, device=x_local.device))
        return mul_out, add_out, x_local.grad, y_local.grad

      # Step 1: Arrange
      x.grad = None
      y.grad = None
      x = torch.tensor(4.0, requires_grad=True, device=self.device)
      y = torch.tensor(-5.0, requires_grad=True, device=self.device)

      # Step 1: Act
      mul_out, add_out, grad_x, grad_y = step2(x, y)

      # Step 1: Assert
      self.assertEqual(mul_out.item(), 4.0 * -5.0)
      self.assertEqual(add_out.item(), 4.0 + -5.0)
      # grad_x = grad_mul * y + grad_add (passes straight through)
      self.assertEqual(grad_x.item(), 2.0 * -5.0 - 3.0)
      # grad_y = grad_mul * x + grad_add (passes straight through)
      self.assertEqual(grad_y.item(), 2.0 * 4.0 - 3.0)

      # Step 2: Arrange
      x.grad = None
      y.grad = None
      x = torch.tensor(-4.0, requires_grad=True, device=self.device)
      y = torch.tensor(-37.0, requires_grad=True, device=self.device)

      # Step 2: Act
      mul_out, add_out, grad_x, grad_y = step2(x, y)

      # Step 2: Assert
      self.assertEqual(mul_out.item(), -4.0 * -37.0)
      self.assertEqual(add_out.item(), -4.0 + -37.0)
      # grad_x = grad_mul * y + grad_add (passes straight through)
      self.assertEqual(grad_x.item(), 2.0 * -37.0 - 3.0)
      # grad_y = grad_mul * x + grad_add (passes straight through)
      self.assertEqual(grad_y.item(), 2.0 * -4.0 - 3.0)

  def test_custom_call(self):
    is_oss = os.getenv("IS_OSS", "0") == "1"
    jax_version = version.Version(jax.__version__)
    if is_oss and jax_version < version.Version("0.10.3"):
      self.skipTest("Jax version doesn't support custom_call export.")

    def custom_call_fn(x: jax.Array) -> jax.Array:
      return jax.ffi.ffi_call(
          "test_custom_call", jax.ShapeDtypeStruct(x.shape, x.dtype)
      )(x)

    custom_call_op = pallas.jax_op("test::custom_call", custom_call_fn)

    # Check that it successfully reaches XLA and raises an error.
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=no jax in errors tests
        RuntimeError,
        expected_regex="""failed to compile MLIR module -- the XLA compiler failed with: Custom emitter for test_custom_call not found""",
    ):
      x = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32, device=self.device)
      y = custom_call_op(x)
      y.cpu()
    tt_testing.reset_eager_state()

  def test_wrapper_tensor_support(self):

    class MockWrapperTensor(torch.Tensor):

      @staticmethod
      def __new__(cls, elem, env):
        return torch.Tensor._make_wrapper_subclass(
            cls,
            elem.shape,
            dtype=torch.float32,
            device="meta",
        )

      def __init__(self, elem, env):
        super().__init__()
        self._elem = elem
        self._env = env

      @classmethod
      def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        func_name = func.name()
        if "::" in func_name:
          qualname = func_name
        else:
          qualname = f"{func.namespace}::{func_name}"

        if "." in qualname:
          qualname = qualname.split(".")[0]

        if qualname in torch_custom_ops.OPDEFS:
          custom_op_def = torch_custom_ops.OPDEFS[qualname]
          impl_fn = custom_op_def._init_fn
          return impl_fn(*args, **kwargs)

        return NotImplemented

    x_elem = jax.device_put(
        jax.numpy.array([1.0, 2.0, 3.0], dtype=jax.numpy.float32)
    )
    y_elem = jax.device_put(
        jax.numpy.array([4.0, 5.0, 6.0], dtype=jax.numpy.float32)
    )
    x = MockWrapperTensor(x_elem, "mock_env")
    y = MockWrapperTensor(y_elem, "mock_env")

    res = add_vectors(x, y)
    self.assertIsInstance(res, MockWrapperTensor)
    self.assertEqual(res._env, "mock_env")
    self.assertTrue(
        jax.numpy.allclose(
            res._elem,
            jax.numpy.array([5.0, 7.0, 9.0], dtype=jax.numpy.float32),
        )
    )

  def test_wrapper_tensor_support_kwargs(self):

    class MockWrapperTensor(torch.Tensor):

      @staticmethod
      def __new__(cls, elem, env):
        return torch.Tensor._make_wrapper_subclass(
            cls,
            elem.shape,
            dtype=torch.float32,
            device="meta",
        )

      def __init__(self, elem, env):
        super().__init__()
        self._elem = elem
        self._env = env

      @classmethod
      def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        func_name = func.name()
        if "::" in func_name:
          qualname = func_name
        else:
          qualname = f"{func.namespace}::{func_name}"

        if "." in qualname:
          qualname = qualname.split(".")[0]

        if qualname in torch_custom_ops.OPDEFS:
          custom_op_def = torch_custom_ops.OPDEFS[qualname]
          impl_fn = custom_op_def._init_fn
          return impl_fn(*args, **kwargs)

        return NotImplemented

    @pallas.jax_op("pallas::wrapper_tensor_kwargs")
    def kwarg_add(x: jax.Array, y: jax.Array) -> jax.Array:
      return x + y

    x_elem = jax.device_put(
        jax.numpy.array([1.0, 2.0, 3.0], dtype=jax.numpy.float32)
    )
    y_elem = jax.device_put(
        jax.numpy.array([4.0, 5.0, 6.0], dtype=jax.numpy.float32)
    )
    x = MockWrapperTensor(x_elem, "mock_env")
    y = MockWrapperTensor(y_elem, "mock_env")

    res = kwarg_add(x, y=y)
    self.assertIsInstance(res, MockWrapperTensor)
    self.assertEqual(res._env, "mock_env")
    self.assertTrue(
        jax.numpy.allclose(
            res._elem,
            jax.numpy.array([5.0, 7.0, 9.0], dtype=jax.numpy.float32),
        )
    )

  def test_wrapper_tensor_support_pytree(self):

    class MockWrapperTensor(torch.Tensor):

      @staticmethod
      def __new__(cls, elem, env):
        return torch.Tensor._make_wrapper_subclass(
            cls,
            elem.shape,
            dtype=torch.float32,
            device="meta",
        )

      def __init__(self, elem, env):
        super().__init__()
        self._elem = elem
        self._env = env

      @classmethod
      def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        func_name = func.name()
        if "::" in func_name:
          qualname = func_name
        else:
          qualname = f"{func.namespace}::{func_name}"

        if "." in qualname:
          qualname = qualname.split(".")[0]

        if qualname in torch_custom_ops.OPDEFS:
          custom_op_def = torch_custom_ops.OPDEFS[qualname]
          impl_fn = custom_op_def._init_fn
          return impl_fn(*args, **kwargs)

        return NotImplemented

    @pallas.jax_op("pallas::wrapper_tensor_pytree")
    def pytree_fn(x: jax.Array, y: jax.Array) -> list[jax.Array]:
      return [x + y, x - y]

    x_elem = jax.device_put(
        jax.numpy.array([1.0, 2.0, 3.0], dtype=jax.numpy.float32)
    )
    y_elem = jax.device_put(
        jax.numpy.array([4.0, 5.0, 6.0], dtype=jax.numpy.float32)
    )
    x = MockWrapperTensor(x_elem, "mock_env")
    y = MockWrapperTensor(y_elem, "mock_env")

    res = pytree_fn(x, y)
    self.assertIsInstance(res, list)
    self.assertIsInstance(res[0], MockWrapperTensor)
    self.assertEqual(res[0]._env, "mock_env")
    self.assertTrue(
        jax.numpy.allclose(
            res[0]._elem,
            jax.numpy.array([5.0, 7.0, 9.0], dtype=jax.numpy.float32),
        )
    )
    self.assertIsInstance(res[1], MockWrapperTensor)
    self.assertEqual(res[1]._env, "mock_env")
    self.assertTrue(
        jax.numpy.allclose(
            res[1]._elem,
            jax.numpy.array([-3.0, -3.0, -3.0], dtype=jax.numpy.float32),
        )
    )

  def test_pallas_kernel_name_scopes_in_compiled_mlir(self):
    """Verifies Pallas ops carry caller module/named scopes and kernel name."""
    debugs = []
    compiled_model = torch.compile(
        _Model().to(self.device),
        backend="tpu",
        options={"debug_callback": debugs.append},
    )
    x = torch.ones((8, 128), dtype=torch.float32, device=self.device)
    y = torch.ones((8, 128), dtype=torch.float32, device=self.device)
    out = compiled_model(x, y)
    test_utils.assert_close(out.cpu(), torch.full((8, 128), 3.0))

    self.assertLen(debugs, 1)
    forward_mlir = "\n".join(debugs[0].stablehlo_forward_text)
    self.assertEqual(
        _mlir_op_scopes(forward_mlir),
        [
            "layers.0[_Block]/mul/mul",
            (
                "layers.0[_Block]/pallas_phase/call_custom_kernel/"
                "custom_kernel/pallas_add_vectors/jit(add_vectors)/pallas_call"
            ),
            "layers.1[_Block]/mul/mul",
            (
                "layers.1[_Block]/pallas_phase/call_custom_kernel/"
                "custom_kernel/pallas_add_vectors/jit(add_vectors)/pallas_call"
            ),
        ],
    )

  def test_pallas_kernel_name_scopes_in_exported_mlir(self):
    """Verifies torch.export Pallas ops carry caller module and named scopes."""
    x = torch.ones((8, 128), dtype=torch.float32, device=self.device)
    y = torch.ones((8, 128), dtype=torch.float32, device=self.device)
    exported = torch.export.export(_Model().to(self.device), (x, y))
    mlir_text = tpu_export.exported_to_mlir(exported).serialize_text(
        enable_debug_info=True
    )
    self.assertEqual(
        _mlir_op_scopes(mlir_text),
        [
            "layers.0[_Block]/mul/mul",
            (
                "layers.0[_Block]/pallas_phase/call_custom_kernel/"
                "custom_kernel/pallas_add_vectors/jit(add_vectors)/pallas_call"
            ),
            "layers.1[_Block]/mul/mul",
            (
                "layers.1[_Block]/pallas_phase/call_custom_kernel/"
                "custom_kernel/pallas_add_vectors/jit(add_vectors)/pallas_call"
            ),
        ],
    )

  def test_pallas_kernel_backward_preserves_forward_scopes(self):
    """Verifies backward Pallas kernels inherit forward module/named scopes."""

    def scoped_add_bwd_jax(grad_out: jax.Array) -> tuple[jax.Array, jax.Array]:
      dt = jax.ShapeDtypeStruct(grad_out.shape, grad_out.dtype)
      dx = pl.pallas_call(add_vectors_kernel_body, out_shape=dt)(
          grad_out, jnp.zeros_like(grad_out)
      )
      return dx, dx

    scoped_add_fwd = pallas.jax_op("pallas::scoped_add_fwd", add_vectors_jax)
    scoped_add_bwd = pallas.jax_op("pallas::scoped_add_bwd", scoped_add_bwd_jax)

    def setup_context(ctx, inputs, output):
      del ctx, inputs, output

    def backward(ctx, grad_out):
      del ctx
      return scoped_add_bwd(grad_out)

    scoped_add_fwd.register_autograd(backward, setup_context=setup_context)

    debugs = []
    compiled_model = torch.compile(
        _Model(scoped_add_fwd, num_layers=1).to(self.device),
        backend="tpu",
        options={"debug_callback": debugs.append},
    )
    x = torch.ones(
        (8, 128), dtype=torch.float32, device=self.device, requires_grad=True
    )
    y = torch.ones(
        (8, 128), dtype=torch.float32, device=self.device, requires_grad=True
    )
    out = compiled_model(x, y)
    out.sum().backward()
    test_utils.assert_close(x.grad.cpu(), torch.ones((8, 128)))

    self.assertLen(debugs, 1)
    forward_mlir = "\n".join(debugs[0].stablehlo_forward_text)
    backward_mlir = "\n".join(debugs[0].stablehlo_backward_text)
    self.assertEqual(
        _mlir_op_scopes(forward_mlir),
        [
            "layers.0[_Block]/mul/mul",
            (
                "layers.0[_Block]/pallas_phase/call_custom_kernel/"
                "custom_kernel/pallas_scoped_add_fwd/jit(add_vectors_jax)/"
                "pallas_call"
            ),
        ],
    )
    self.assertEqual(
        _mlir_op_scopes(backward_mlir),
        [
            (
                "layers.0[_Block]/pallas_phase/call_custom_kernel/"
                "custom_kernel/pallas_scoped_add_bwd/jit(scoped_add_bwd_jax)/"
                "broadcast_in_dim"
            ),
            (
                "layers.0[_Block]/pallas_phase/call_custom_kernel/"
                "custom_kernel/pallas_scoped_add_bwd/jit(scoped_add_bwd_jax)/"
                "pallas_call"
            ),
            "layers.0[_Block]/mul/mul",
            "layers.0[_Block]/mul/mul",
            "add/add",
        ],
    )

  def test_nested_jax_jit_in_pallas_kernel_preserves_outer_jit_scope(self):
    """Verifies nested @jax.jit helpers in a jax_op keep outer jit scopes."""

    @jax.jit
    def inner_pallas_add(x: jax.Array, y: jax.Array) -> jax.Array:
      return pl.pallas_call(
          add_vectors_kernel_body,
          out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
      )(x, y)

    @jax.jit
    def mid_pallas_add(x: jax.Array, y: jax.Array) -> jax.Array:
      with jax.named_scope("first_call"):
        z = inner_pallas_add(x, y)
      with jax.named_scope("second_call"):
        return inner_pallas_add(z, y)

    def outer_add(x: jax.Array, y: jax.Array) -> jax.Array:
      return mid_pallas_add(x, y)

    torch_outer_add = pallas.jax_op("pallas::outer_add", outer_add)

    debugs = []
    compiled_model = torch.compile(
        _Model(torch_outer_add, num_layers=1).to(self.device),
        backend="tpu",
        options={"debug_callback": debugs.append},
    )
    x = torch.ones((8, 128), dtype=torch.float32, device=self.device)
    y = torch.ones((8, 128), dtype=torch.float32, device=self.device)
    out = compiled_model(x, y)
    test_utils.assert_close(out.cpu(), torch.full((8, 128), 3.0))

    self.assertLen(debugs, 1)
    forward_mlir = "\n".join(debugs[0].stablehlo_forward_text)
    self.assertEqual(
        _mlir_op_scopes(forward_mlir),
        [
            "layers.0[_Block]/mul/mul",
            (
                "layers.0[_Block]/pallas_phase/call_custom_kernel/"
                "custom_kernel/pallas_outer_add/jit(outer_add)/"
                "jit(mid_pallas_add)/first_call/"
                "jit(inner_pallas_add)/pallas_call"
            ),
            (
                "layers.0[_Block]/pallas_phase/call_custom_kernel/"
                "custom_kernel/pallas_outer_add/jit(outer_add)/"
                "jit(mid_pallas_add)/second_call/"
                "jit(inner_pallas_add)/pallas_call"
            ),
        ],
    )

  @absltest.skipIf(
      utils.get_torch_version() < (2, 12),
      "torch.accelerator.Graph requires PyTorch >= 2.12.",
  )
  def test_side_effecting_pallas_kernel_retained_while_pure_pruned_in_graph(
      self,
  ):
    @pallas.jax_op("pallas::effectful_add_vectors")
    def effectful_add_vectors(x: jax.Array, y: jax.Array) -> jax.Array:
      dt = jax.ShapeDtypeStruct(x.shape, x.dtype)
      return pl.pallas_call(
          add_vectors_kernel_body,
          out_shape=dt,
          compiler_params=pltpu.CompilerParams(has_side_effects=True),
      )(x, y)

    pure_x = torch.ones((16, 128), dtype=torch.float32, device=self.device)
    pure_y = torch.ones((16, 128), dtype=torch.float32, device=self.device)
    eff_x = torch.ones((8, 128), dtype=torch.float32, device=self.device)
    eff_y = torch.ones((8, 128), dtype=torch.float32, device=self.device)
    live_x = torch.full((4, 128), 2.0, dtype=torch.float32, device=self.device)
    live_y = torch.full((4, 128), 3.0, dtype=torch.float32, device=self.device)
    live_out = torch.empty((4, 128), dtype=torch.float32, device=self.device)

    # Warm up custom kernel lowering/output-shape caches before graph capture
    # so cached placeholder allocations happen outside the captured pool.
    _ = add_vectors(pure_x, pure_y)
    _ = effectful_add_vectors(eff_x, eff_y)
    torch.accelerator.synchronize()

    device = torch.device("tpu", torch.accelerator.current_device_index())
    stream = torch.Stream(device=device)
    graph = torch.accelerator.Graph(keep_graph=True)
    with stream, graph:
      pure_unused = add_vectors(pure_x, pure_y)
      eff_unused = effectful_add_vectors(eff_x, eff_y)
      del pure_unused, eff_unused
      live_out.copy_(live_x + live_y)

    graph.instantiate()
    dump_path = os.path.join(self.create_tempdir().full_path, "pallas.mlir")
    graph.debug_dump(dump_path)
    dump_text = pathlib.Path(dump_path).read_text(encoding="utf-8")
    self.assertNotIn("16x128xf32", dump_text)
    self.assertIn("8x128xf32", dump_text)
    self.assertEqual(dump_text.count("@tpu_custom_call"), 1)

    graph.replay()
    test_utils.assert_close(live_out.cpu(), torch.full((4, 128), 5.0))

  @absltest.skipIf(
      utils.get_torch_version() < (2, 12),
      "torch.accelerator.Graph requires PyTorch >= 2.12.",
  )
  def test_nested_compile_region_retains_side_effecting_subgraph(self):
    @pallas.jax_op("pallas::nested_effectful_add_vectors")
    def effectful_add_vectors(x: jax.Array, y: jax.Array) -> jax.Array:
      dt = jax.ShapeDtypeStruct(x.shape, x.dtype)
      return pl.pallas_call(
          add_vectors_kernel_body,
          out_shape=dt,
          compiler_params=pltpu.CompilerParams(has_side_effects=True),
      )(x, y)

    def make_subgraph(fn, node_name):
      def _call(x, y):
        return fn(x, y)

      _call.__name__ = node_name
      g = torch.fx.Graph()
      gx = g.placeholder("x")
      gy = g.placeholder("y")
      g.output(g.call_function(_call, (gx, gy)))
      return torch.fx.GraphModule({}, g)

    pure_gm = make_subgraph(add_vectors, "pure_call")
    eff_gm = make_subgraph(effectful_add_vectors, "eff_call")

    pure_x = torch.ones((16, 128), dtype=torch.float32, device=self.device)
    pure_y = torch.ones((16, 128), dtype=torch.float32, device=self.device)
    eff_x = torch.ones((8, 128), dtype=torch.float32, device=self.device)
    eff_y = torch.ones((8, 128), dtype=torch.float32, device=self.device)
    live_x = torch.full((4, 128), 2.0, dtype=torch.float32, device=self.device)
    live_y = torch.full((4, 128), 3.0, dtype=torch.float32, device=self.device)
    live_out = torch.empty((4, 128), dtype=torch.float32, device=self.device)

    nested_compile_region.clear_cache()
    # Populate _NESTED_REGION_COMPILE_CACHE before graph capture so the
    # capture exercises the cached custom-kernel path.
    _ = nested_compile_region.handle_invoke_subgraph(
        pure_gm, "pure_nested_side_effect_test", pure_x, pure_y
    )
    _ = nested_compile_region.handle_invoke_subgraph(
        eff_gm, "eff_nested_side_effect_test", eff_x, eff_y
    )
    torch.accelerator.synchronize()
    self.assertLen(nested_compile_region._NESTED_REGION_COMPILE_CACHE, 2)

    # Cache hit during graph capture still detects side effects from the
    # registered MLIR so the effectful nested region is retained while the
    # pure nested region is pruned.
    device = torch.device("tpu", torch.accelerator.current_device_index())
    stream = torch.Stream(device=device)
    graph = torch.accelerator.Graph(keep_graph=True)
    with stream, graph:
      pure_unused = nested_compile_region.handle_invoke_subgraph(
          pure_gm, "pure_nested_side_effect_test", pure_x, pure_y
      )
      eff_unused = nested_compile_region.handle_invoke_subgraph(
          eff_gm, "eff_nested_side_effect_test", eff_x, eff_y
      )
      del pure_unused, eff_unused
      live_out.copy_(live_x + live_y)

    graph.instantiate()
    dump_path = os.path.join(self.create_tempdir().full_path, "nested.mlir")
    graph.debug_dump(dump_path)
    dump_text = pathlib.Path(dump_path).read_text(encoding="utf-8")
    self.assertNotIn("16x128xf32", dump_text)
    self.assertIn("8x128xf32", dump_text)
    self.assertEqual(dump_text.count("@tpu_custom_call"), 1)

    graph.replay()
    test_utils.assert_close(live_out.cpu(), torch.full((4, 128), 5.0))

  @absltest.skipIf(
      utils.get_torch_version() < (2, 12),
      "torch.accelerator.Graph requires PyTorch >= 2.12.",
  )
  def test_register_custom_kernel_explicit_side_effects_retained(self):
    pure_mlir = """
module @explicit_effect_pure_ir {
  func.func public @main(%arg0: tensor<8xf32>, %arg1: tensor<8xf32>) -> (tensor<8xf32>) {
    %0 = stablehlo.add %arg0, %arg1 : tensor<8xf32>
    return %0 : tensor<8xf32>
  }
}
"""
    effectful_mlir = """
module @explicit_effect_pure_ir_effectful {
  func.func public @main(%arg0: tensor<6xf32>, %arg1: tensor<6xf32>) -> (tensor<6xf32>) {
    %0 = stablehlo.add %arg0, %arg1 : tensor<6xf32>
    return %0 : tensor<6xf32>
  }
}
"""
    pallas.tpu_torch_pallas.register_custom_kernel(
        "explicit_pure_sibling", "k1", serialized_mlir_module=pure_mlir
    )
    pallas.tpu_torch_pallas.register_custom_kernel(
        "explicit_eff_kernel",
        "k1",
        serialized_mlir_module=effectful_mlir,
        has_side_effects=True,
    )

    pure_x = torch.ones(8, dtype=torch.float32, device=self.device)
    eff_x = torch.ones(6, dtype=torch.float32, device=self.device)
    live_x = torch.full((4,), 2.0, dtype=torch.float32, device=self.device)
    live_y = torch.full((4,), 3.0, dtype=torch.float32, device=self.device)
    live_out = torch.empty(4, dtype=torch.float32, device=self.device)

    device = torch.device("tpu", torch.accelerator.current_device_index())
    stream = torch.Stream(device=device)
    graph = torch.accelerator.Graph(keep_graph=True)
    with stream, graph:
      pure_unused = pallas.tpu_torch_pallas.call_custom_kernel(
          "explicit_pure_sibling",
          "k1",
          inputs=[pure_x, pure_x],
          output_shapes=[pure_x],
      )[0]
      eff_unused = pallas.tpu_torch_pallas.call_custom_kernel(
          "explicit_eff_kernel",
          "k1",
          inputs=[eff_x, eff_x],
          output_shapes=[eff_x],
      )[0]
      del pure_unused, eff_unused
      live_out.copy_(live_x + live_y)

    graph.instantiate()
    dump_path = os.path.join(
        self.create_tempdir().full_path, "explicit_effect.mlir"
    )
    graph.debug_dump(dump_path)
    dump_text = pathlib.Path(dump_path).read_text(encoding="utf-8")
    self.assertNotIn("tensor<8xf32>", dump_text)
    self.assertIn("tensor<6xf32>", dump_text)

    graph.replay()
    test_utils.assert_close(live_out.cpu(), torch.full((4,), 5.0))


class TestPallasCompat(seed_test_utils.RepeatableTest):

  def _assert_donated(self, x: torch.Tensor):
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=verify buffer donation
        RuntimeError,
        re.compile(
            r".*(Buffer has been deleted or donated|cannot start a device to"
            r" host copy from a donated or deleted buffer).*"
        ),
    ):
      x.cpu()

  def _skip_if_fp4_unsupported(self) -> None:
    """Skips the test without TPU devices, e.g. on TPU v4 and older generations.

    TorchTPU only supports TPU v5e and newer generations, which all support
    FP4, so it has no TPU devices on older TPUs, as on hosts without a TPU.
    Checking the accelerator type first keeps e.g. the GPUs of a GPU run from
    counting as TPU devices.
    """
    accelerator = torch.accelerator.current_accelerator()
    if (
        accelerator is None
        or accelerator.type != "tpu"
        or not torch.accelerator.is_available()
    ):
      self.skipTest("FP4 requires a TPU generation supported by TorchTPU")

  def test_warn_deprecation_with_skip(self):
    if sys.version_info >= (3, 12):
      with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        _compat.warn_deprecation_with_skip(
            "test message",
            pathlib.Path(_compat.__file__).parent,
        )
        self.assertLen(w, 1)
        self.assertTrue(issubclass(w[0].category, DeprecationWarning))
        self.assertEqual(
            str(w[0].message),
            "//TorchTpu/ApiStage/DeprecatedApi// test message",
        )
        self.assertIn("pallas_test.py", w[0].filename)
    else:

      def helper():
        _compat.warn_deprecation_with_skip(
            "test message",
            pathlib.Path(_compat.__file__).parent,
        )

      with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        helper()
        self.assertLen(w, 1)
        self.assertTrue(issubclass(w[0].category, DeprecationWarning))
        self.assertEqual(
            str(w[0].message),
            "//TorchTpu/ApiStage/DeprecatedApi// test message",
        )
        self.assertIn("pallas_test.py", w[0].filename)

  def test_pallas_jax_op_stablehlo(self):
    def inc_kernel(x_ref, o_ref):
      o_ref[...] = x_ref[...] + 1.0

    def jax_fn(x: jax.Array) -> jax.Array:
      return pl.pallas_call(
          inc_kernel, out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype)
      )(x)

    op = pallas.jax_op("test::pallas_inc", jax_fn)

    x = torch.ones(128, dtype=torch.bfloat16, device="tpu")
    out = op(x)
    test_utils.assert_close(out, x + 1.0)

  def test_fp4_pallas(self):

    # Check hardware support
    self._skip_if_fp4_unsupported()

    def copy_kernel(x_ref, o_ref):
      o_ref[...] = x_ref[...]

    x_pt = torch.tensor(
        [[17, 34], [51, 68]], dtype=torch.uint8, device="tpu"
    ).view(torch.float4_e2m1fn_x2)

    @pallas.jax_op("custom::test_fp4_pallas_op")
    def copy_op(x: jax.Array) -> jax.Array:
      return pl.pallas_call(
          copy_kernel,
          out_shape=jax.ShapeDtypeStruct((2, 4), jax.numpy.float4_e2m1fn),
      )(x)

    out = copy_op(x_pt)
    self.assertEqual(out.shape, x_pt.shape)
    self.assertEqual(out.dtype, x_pt.dtype)
    self.assertEqual(out.view(torch.uint8).cpu().tolist(), [[17, 34], [51, 68]])

  def test_fp4_unpack_repro(self):

    self._skip_if_fp4_unsupported()

    def fn_unpack(u8: jax.Array) -> jax.Array:
      f = jax.lax.bitcast_convert_type(u8, jax.numpy.float4_e2m1fn)
      return jax.numpy.reshape(f, f.shape[:-2] + (-1,))

    u8_t = torch.zeros((8, 256), dtype=torch.uint8, device="tpu")

    # B1: uint8 in -> fp4 out
    op = pallas.jax_op("repro::unpack", fn_unpack)
    out = op(u8_t)

    self.assertEqual(out.dtype, torch.float4_e2m1fn_x2)
    self.assertEqual(out.shape, (8, 256))  # PyTorch represents packed shape

  def test_fp4_identity_repro(self):

    self._skip_if_fp4_unsupported()

    def fn_identity(x: jax.Array) -> jax.Array:
      return x

    u8_t = torch.zeros((8, 256), dtype=torch.uint8)
    fp4_t = u8_t.view(torch.float4_e2m1fn_x2).to("tpu")

    # B2: fp4 in -> fp4 out
    op = pallas.jax_op("repro::identity", fn_identity)
    out = op(fp4_t)

    self.assertEqual(out.dtype, torch.float4_e2m1fn_x2)
    self.assertEqual(out.shape, fp4_t.shape)

  def test_fp4_non_contiguous_error(self):

    u8_t = torch.zeros((8, 256), dtype=torch.uint8)
    fp4_t = u8_t.view(torch.float4_e2m1fn_x2).to("tpu")

    # Transpose to make it non-contiguous
    fp4_t_transposed = fp4_t.t()
    self.assertFalse(fp4_t_transposed.is_contiguous())

    def fn_identity(x: jax.Array) -> jax.Array:
      return x

    op = pallas.jax_op("repro::identity_error", fn_identity)

    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=no jax in errors tests
        ValueError,
        "expected packed dimension of float4_e2m1fn_x2 tensor to be "
        "contiguous \\(stride 1\\)",
    ):
      op(fp4_t_transposed)

  def test_fp4_outer_non_contiguous_supported(self):

    self._skip_if_fp4_unsupported()

    u8_t = torch.zeros((8, 256), dtype=torch.uint8)
    fp4_t = u8_t.view(torch.float4_e2m1fn_x2).to("tpu")

    # Slice to make it non-contiguous in outer dimensions, but stride(-1) is
    # still 1
    fp4_t_sliced = fp4_t[::2, :]
    self.assertFalse(fp4_t_sliced.is_contiguous())
    self.assertEqual(fp4_t_sliced.stride(-1), 1)

    def fn_identity(x: jax.Array) -> jax.Array:
      return x

    op = pallas.jax_op("repro::identity_sliced", fn_identity)
    out = op(fp4_t_sliced)

    self.assertEqual(out.dtype, torch.float4_e2m1fn_x2)
    self.assertEqual(out.shape, fp4_t_sliced.shape)

  def test_fp4_compile_doubling_repro(self):
    """Verifies that JAX tracing sees the correct logical shape of FP4 tensors.

    Specifically, it ensures that a float4_e2m1fn_x2 tensor (which is packed
    2-to-a-byte) exposes its logical shape (e.g. doubled last dimension relative
    to the container) to JAX during tracing, rather than the physical container
    shape, so that shape invariants with other tensors (like scales) hold.
    """
    self._skip_if_fp4_unsupported()

    def probe(w: jax.Array, s: jax.Array) -> jax.Array:
      # gmm_v2-style invariant: the fp4 weight's LOGICAL last-dim must equal the
      # per-logical-channel scale's last-dim. This assert runs during tracing.
      self.assertEqual(
          w.shape[-1],
          s.shape[-1],
          f"FP4SHAPE w.shape[-1]={w.shape[-1]} != s.shape[-1]={s.shape[-1]}",
      )
      # Use the arguments so they are not optimized away by JAX.
      w_f = w.astype(jnp.float32)
      s_f = s.astype(jnp.float32)
      dummy = jnp.sum(w_f) + jnp.sum(s_f)
      return jnp.zeros((1, 4), dtype=jnp.bfloat16) + dummy.astype(jnp.bfloat16)

    op = pallas.jax_op("repro::fp4_shape_probe", probe)

    w = (
        torch.zeros((4, 8), dtype=torch.uint8)
        .view(torch.float4_e2m1fn_x2)
        .to("tpu")
    )
    s = torch.zeros((16,), dtype=torch.float32).to("tpu")

    # Eager should pass
    op(w, s)

    # Compiled should also pass!
    @torch.compile(backend="tpu")
    def f(a, b):
      return op(a, b)

    f(w, s)

  def test_container_enum_and_dtype_contract(self):
    """Tests jax_op with container, enum, and dtype arguments under eager and torch.compile."""

    class ExecutionMode(enum.StrEnum):
      FAST = "FAST"
      ACCURATE = "ACCURATE"

    def custom_fused_kernel(
        x: jax.Array,
        y: jax.Array,
        bias: jax.Array | None = None,
        *,
        out_dtype: jnp.dtype = jnp.float32,
        window_sizes: tuple[int, int] = (64, 64),
        strides: Sequence[int] = (128, 128, 128),
        mode: ExecutionMode | str = ExecutionMode.FAST,
        return_aux: bool = False,
    ) -> tuple[jax.Array, jax.Array | None]:
      self.assertIsInstance(window_sizes, tuple)
      self.assertIsInstance(strides, tuple)
      self.assertIsInstance(mode, ExecutionMode)
      scale = float(window_sizes[0] + strides[0])
      if mode == ExecutionMode.ACCURATE:
        scale *= 2.0
      out = (x + y) * scale
      if bias is not None:
        out = out + bias
      out = out.astype(out_dtype)
      aux = jnp.sum(out, axis=-1) if return_aux else None
      return out, aux

    op = pallas.jax_op("test::custom_fused_kernel", custom_fused_kernel)

    x = torch.ones((4, 8), dtype=torch.bfloat16, device="tpu")
    y = torch.full((4, 8), 2.0, dtype=torch.bfloat16, device="tpu")

    # 1. Eager invocation with tuple, list, StrEnum, jnp.dtype, and return_aux=False
    out_eager, aux_eager = op(
        x,
        y,
        None,
        out_dtype=jnp.float32,
        window_sizes=(16, 32),
        strides=[64, 64, 64],
        mode=ExecutionMode.ACCURATE,
        return_aux=False,
    )
    self.assertEqual(out_eager.dtype, torch.float32)
    self.assertIsNone(aux_eager)
    # scale = (16 + 64) * 2 = 160; (1 + 2) * 160 = 480
    test_utils.assert_close(
        out_eager.cpu(), torch.full((4, 8), 480.0, dtype=torch.float32)
    )

    # 2. Positional static arguments passed by keyword in eager mode
    out_kwargs, _ = op(
        x,
        y,
        out_dtype=jnp.float32,
        window_sizes=(16, 32),
        strides=(64, 64, 64),
        mode=ExecutionMode.ACCURATE,
        return_aux=False,
    )
    test_utils.assert_close(out_kwargs.cpu(), out_eager.cpu())

    # 3. Keyword tensor argument passing (bias as kwarg)
    bias = torch.full((4, 8), 16.0, dtype=torch.bfloat16, device="tpu")
    out_bias, _ = op(
        x,
        y,
        bias=bias,
        out_dtype=jnp.float32,
        window_sizes=(16, 32),
        strides=[64, 64, 64],
        mode=ExecutionMode.ACCURATE,
        return_aux=False,
    )
    test_utils.assert_close(
        out_bias.cpu(), torch.full((4, 8), 496.0, dtype=torch.float32)
    )

    # 4. Invalid enum value rejection
    with self.assertRaises(  # ASSERT_RAISES_OK=Testing enum validation
        ValueError
    ):
      op(
          x,
          y,
          mode="INVALID_MODE",
      )

    # 5. Fullgraph torch.compile invocation with return_aux=True and torch.dtype
    @torch.compile(backend="tpu", fullgraph=True)
    def compiled_fn(a, b):
      return op(
          a,
          b,
          None,
          out_dtype=torch.float32,
          window_sizes=(16, 32),
          strides=(64, 64, 64),
          mode="ACCURATE",
          return_aux=True,
      )

    out_compiled, aux_compiled = compiled_fn(x, y)
    self.assertEqual(out_compiled.dtype, torch.float32)
    self.assertIsNotNone(aux_compiled)
    test_utils.assert_close(out_compiled.cpu(), out_eager.cpu())
    test_utils.assert_close(
        aux_compiled.cpu(), torch.full((4,), 480.0 * 8, dtype=torch.float32)
    )

    # 6. Fullgraph torch.compile invocation with return_aux=False
    @torch.compile(backend="tpu", fullgraph=True)
    def compiled_fn_no_aux(a, b):
      return op(
          a,
          b,
          None,
          out_dtype=torch.float32,
          window_sizes=(16, 32),
          strides=(64, 64, 64),
          mode="ACCURATE",
          return_aux=False,
      )

    out_compiled_no_aux, aux_compiled_no_aux = compiled_fn_no_aux(x, y)
    self.assertEqual(out_compiled_no_aux.dtype, torch.float32)
    self.assertIsNone(aux_compiled_no_aux)
    test_utils.assert_close(out_compiled_no_aux.cpu(), out_eager.cpu())

    # 7. Omitted container default arguments: should use default window_sizes=(64, 64) and strides=(128, 128, 128)
    out_default, aux_default = op(x, y)
    self.assertEqual(out_default.dtype, torch.float32)
    self.assertIsNone(aux_default)
    test_utils.assert_close(
        out_default.cpu(), torch.full((4, 8), 576.0, dtype=torch.float32)
    )

  def test_keyword_tensor_arguments_permutation_order(self):
    """Verifies that passing keyword tensor arguments in permuted order does not swap inputs."""

    def sub_kernel(a: jax.Array, b: jax.Array) -> jax.Array:
      return a - b

    sub_op = pallas.jax_op("test::sub_kernel", sub_kernel)
    t1 = torch.tensor([10.0, 20.0], device="tpu")
    t2 = torch.tensor([1.0, 2.0], device="tpu")

    res_pos = sub_op(t1, t2)
    res_kw1 = sub_op(a=t1, b=t2)
    res_kw2 = sub_op(b=t2, a=t1)

    test_utils.assert_close(res_pos.cpu(), torch.tensor([9.0, 18.0]))
    test_utils.assert_close(res_kw1.cpu(), torch.tensor([9.0, 18.0]))
    test_utils.assert_close(res_kw2.cpu(), torch.tensor([9.0, 18.0]))

    # Test direct JaxCallable invocation with permuted keyword arguments
    custom_sub = pallas.custom_jax_kernel(sub_kernel)
    res_custom_kw2 = custom_sub(b=t2, a=t1)
    test_utils.assert_close(res_custom_kw2.cpu(), torch.tensor([9.0, 18.0]))

    # Test unannotated function with custom_jax_kernel
    def unannotated_sub(a, b):
      return a - b

    custom_unannotated_sub = pallas.custom_jax_kernel(unannotated_sub)
    res_unannotated = custom_unannotated_sub(t1, t2)
    test_utils.assert_close(res_unannotated.cpu(), torch.tensor([9.0, 18.0]))

  def test_omitted_positional_container_default(self):
    """Verifies that omitting container default arguments works in eager and compile."""

    def kernel_with_default(
        x: jax.Array,
        window_sizes: tuple[int, int] = (64, 64),
    ) -> jax.Array:
      self.assertEqual(window_sizes, (64, 64))
      return x * float(window_sizes[0])

    op = pallas.jax_op("test::kernel_with_default", kernel_with_default)
    t = torch.ones((2, 2), dtype=torch.float32, device="tpu")

    # Eager invocation with omitted default
    res = op(t)
    test_utils.assert_close(res.cpu(), torch.full((2, 2), 64.0))

    # Eager invocation with explicit None for non-optional container default
    res_none = op(t, None)
    test_utils.assert_close(res_none.cpu(), torch.full((2, 2), 64.0))

    # Eager invocation with keyword None for non-optional container default
    res_kw_none = op(t, window_sizes=None)
    test_utils.assert_close(res_kw_none.cpu(), torch.full((2, 2), 64.0))

    # torch.compile invocation with omitted default
    @torch.compile(backend="tpu", fullgraph=True)
    def compiled_fn(x):
      return op(x, None)

    res_compiled = compiled_fn(t)
    test_utils.assert_close(res_compiled.cpu(), torch.full((2, 2), 64.0))

  def test_donate_argnums_with_static_arguments(self):
    """Verifies donate_argnums properly maps when static arguments precede tensors."""

    def kernel_donate_with_static(
        scale: int,
        x: jax.Array,
        y: jax.Array,
    ) -> jax.Array:
      return (x + y) * scale

    op = pallas.jax_op(
        "test::kernel_donate_with_static",
        kernel_donate_with_static,
        donate_argnums=(
            2,
        ),  # donate y (argument 2 in signature, index 1 in tensors)
    )
    t1 = torch.ones((2, 2), dtype=torch.float32, device="tpu")
    t2 = torch.full((2, 2), 2.0, dtype=torch.float32, device="tpu")
    res = op(3, t1, t2)
    test_utils.assert_close(res.cpu(), torch.full((2, 2), 9.0))
    self._assert_donated(t2)

  def test_donate_argnums_with_optional_and_sequence_tensors(self):
    """Verifies donate_argnums and input_output_aliases with optional None and sequence tensors."""

    # 1. Optional tensor passed as None or Tensor preceding a donated tensor
    def kernel_donate_with_optional(
        opt: jax.Array | None,
        x: jax.Array,
    ) -> jax.Array:
      return x * 2.0 if opt is None else x + opt

    op_opt = pallas.jax_op(
        "test::kernel_donate_with_optional",
        kernel_donate_with_optional,
        donate_argnums=(1,),
    )
    t_donated_none = torch.full((2, 2), 3.0, dtype=torch.float32, device="tpu")
    res_none = op_opt(None, t_donated_none)
    test_utils.assert_close(res_none.cpu(), torch.full((2, 2), 6.0))
    self._assert_donated(t_donated_none)

    t_opt = torch.ones((2, 2), dtype=torch.float32, device="tpu")
    t_donated_some = torch.full((2, 2), 3.0, dtype=torch.float32, device="tpu")
    res_some = op_opt(t_opt, t_donated_some)
    test_utils.assert_close(res_some.cpu(), torch.full((2, 2), 4.0))
    test_utils.assert_close(t_opt.cpu(), torch.ones((2, 2)))
    self._assert_donated(t_donated_some)

    # 2. Sequence of tensors preceding a donated tensor
    def kernel_donate_after_seq(
        xs: Sequence[jax.Array],
        y: jax.Array,
    ) -> jax.Array:
      return xs[0] + xs[1] + y

    op_seq_after = pallas.jax_op(
        "test::kernel_donate_after_seq",
        kernel_donate_after_seq,
        donate_argnums=(1,),
    )
    s0 = torch.ones((2, 2), dtype=torch.float32, device="tpu")
    s1 = torch.full((2, 2), 2.0, dtype=torch.float32, device="tpu")
    y_donated = torch.full((2, 2), 4.0, dtype=torch.float32, device="tpu")
    res_seq_after = op_seq_after([s0, s1], y_donated)
    test_utils.assert_close(res_seq_after.cpu(), torch.full((2, 2), 7.0))
    test_utils.assert_close(s0.cpu(), torch.ones((2, 2)))
    test_utils.assert_close(s1.cpu(), torch.full((2, 2), 2.0))
    self._assert_donated(y_donated)

    # 3. Donating a sequence of tensors itself (requires matching output buffers for XLA aliasing)
    def kernel_donate_seq(
        xs: Sequence[jax.Array],
        y: jax.Array,
    ) -> list[jax.Array]:
      return [xs[0] + y, xs[1] * y]

    op_seq_donate = pallas.jax_op(
        "test::kernel_donate_seq",
        kernel_donate_seq,
        donate_argnums=(0,),
    )
    d0 = torch.ones((2, 2), dtype=torch.float32, device="tpu")
    d1 = torch.full((2, 2), 2.0, dtype=torch.float32, device="tpu")
    y_kept = torch.full((2, 2), 4.0, dtype=torch.float32, device="tpu")
    res_seq_donate = op_seq_donate([d0, d1], y_kept)
    test_utils.assert_close(res_seq_donate[0].cpu(), torch.full((2, 2), 5.0))
    test_utils.assert_close(res_seq_donate[1].cpu(), torch.full((2, 2), 8.0))
    test_utils.assert_close(y_kept.cpu(), torch.full((2, 2), 4.0))
    self._assert_donated(d0)
    self._assert_donated(d1)

    # 4. input_output_aliases when an optional None tensor precedes the aliased tensor
    aliased_opt_kernel = pallas.custom_jax_kernel(
        kernel_donate_with_optional,
        input_output_aliases={1: 0},
    )
    t_aliased = torch.full((2, 2), 5.0, dtype=torch.float32, device="tpu")
    res_aliased = aliased_opt_kernel(None, t_aliased)
    test_utils.assert_close(res_aliased.cpu(), torch.full((2, 2), 10.0))
    test_utils.assert_close(t_aliased.cpu(), torch.full((2, 2), 10.0))

  def test_custom_jax_kernel_donates_keyword_arguments_by_name(self):
    """Verifies custom_jax_kernel donates keyword arguments by name on TPU."""

    def kernel_donate_kwonly_tensor(
        x: jax.Array, kv: jax.Array, *, extra: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
      return x * 3, kv, extra

    # `x` is donated at the position jax.jit inferred from its name, and the
    # keyword-only `extra` by name.
    kernel = pallas.custom_jax_kernel(
        kernel_donate_kwonly_tensor,
        donate_argnames=("x", "extra"),
        warn_deprecated=False,
    )
    t_x = torch.ones((2, 2), dtype=torch.float32, device="tpu")
    t_kv = torch.full((2, 2), 2.0, dtype=torch.float32, device="tpu")
    t_extra = torch.full((2, 2), 4.0, dtype=torch.float32, device="tpu")
    out_x, out_kv, out_extra = kernel(t_x, t_kv, extra=t_extra)
    test_utils.assert_close(out_x.cpu(), torch.full((2, 2), 3.0))
    test_utils.assert_close(out_kv.cpu(), torch.full((2, 2), 2.0))
    test_utils.assert_close(out_extra.cpu(), torch.full((2, 2), 4.0))
    self._assert_donated(t_x)
    self._assert_donated(t_extra)
    test_utils.assert_close(t_kv.cpu(), torch.full((2, 2), 2.0))

  @parameterized.named_parameters(
      ("positional", lambda op, x, kv: op(x, kv, 3)),
      ("keyword", lambda op, x, kv: op(x, kv=kv, scale=3)),
  )
  def test_donate_argnames(self, call_op):
    """Verifies jax_op donates only the named tensor, however it's passed."""
    op = pallas.jax_op(
        f"test::{self._testMethodName}", _donate_kernel, donate_argnames="kv"
    )
    t_x = torch.ones((2, 2), dtype=torch.float32, device="tpu")
    t_kv = torch.full((2, 2), 2.0, dtype=torch.float32, device="tpu")
    out_x, out_kv = call_op(op, t_x, t_kv)
    test_utils.assert_close(out_x.cpu(), torch.full((2, 2), 3.0))
    test_utils.assert_close(out_kv.cpu(), torch.full((2, 2), 2.0))
    test_utils.assert_close(t_x.cpu(), torch.ones((2, 2)))
    self._assert_donated(t_kv)

  def test_donate_argnames_sequence(self):
    """Verifies jax_op donates every tensor of a sequence donated by name."""

    def kernel_donate_seq_by_name(
        opt: jax.Array | None,
        xs: Sequence[jax.Array],
        kv: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
      base = xs[0] if opt is None else xs[0] + opt
      return base, xs[1], kv

    op_seq = pallas.jax_op(
        "test::kernel_donate_seq_by_name",
        kernel_donate_seq_by_name,
        donate_argnames=("xs",),
    )
    d0 = torch.ones((2, 2), dtype=torch.float32, device="tpu")
    d1 = torch.full((2, 2), 2.0, dtype=torch.float32, device="tpu")
    kv_kept = torch.full((2, 2), 4.0, dtype=torch.float32, device="tpu")
    r0, r1, r_kv = op_seq(None, [d0, d1], kv_kept)
    test_utils.assert_close(r0.cpu(), torch.ones((2, 2)))
    test_utils.assert_close(r1.cpu(), torch.full((2, 2), 2.0))
    test_utils.assert_close(r_kv.cpu(), torch.full((2, 2), 4.0))
    self._assert_donated(d0)
    self._assert_donated(d1)
    test_utils.assert_close(kv_kept.cpu(), torch.full((2, 2), 4.0))

  def test_donate_argnames_partial(self):
    """Verifies jax_op donates by name through `functools.partial`."""
    op_partial = pallas.jax_op(
        "test::kernel_donate_partial",
        functools.partial(_donate_kernel, scale=3),
        donate_argnames=("kv",),
    )
    t_x = torch.ones((2, 2), dtype=torch.float32, device="tpu")
    t_kv = torch.full((2, 2), 2.0, dtype=torch.float32, device="tpu")
    out_x, out_kv = op_partial(t_x, t_kv)
    test_utils.assert_close(out_x.cpu(), torch.full((2, 2), 3.0))
    test_utils.assert_close(out_kv.cpu(), torch.full((2, 2), 2.0))
    test_utils.assert_close(t_x.cpu(), torch.ones((2, 2)))
    self._assert_donated(t_kv)

  def test_negative_donate_argnums_skip_keyword_only_parameters(self):
    """Verifies negative donate_argnums count only positional parameters."""
    if jax.__version_info__ < (0, 12, 0):
      self.skipTest("jax.jit ignores negative donate_argnums before JAX 0.12.")

    def kernel_donate_before_kwonly(
        x: jax.Array,
        y: jax.Array,
        z: jax.Array,
        *,
        scale: int = 1,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
      return x * scale, y, z

    # As in jax.jit, -2 is `y`; the keyword-only `scale` is not counted.
    op = pallas.jax_op(
        "test::kernel_donate_before_kwonly",
        kernel_donate_before_kwonly,
        donate_argnums=(-2,),
    )
    t_x = torch.ones((2, 2), dtype=torch.float32, device="tpu")
    t_y = torch.full((2, 2), 2.0, dtype=torch.float32, device="tpu")
    t_z = torch.full((2, 2), 3.0, dtype=torch.float32, device="tpu")
    out_x, out_y, out_z = op(t_x, t_y, t_z, scale=4)
    test_utils.assert_close(out_x.cpu(), torch.full((2, 2), 4.0))
    test_utils.assert_close(out_y.cpu(), torch.full((2, 2), 2.0))
    test_utils.assert_close(out_z.cpu(), torch.full((2, 2), 3.0))
    test_utils.assert_close(t_x.cpu(), torch.ones((2, 2)))
    self._assert_donated(t_y)
    test_utils.assert_close(t_z.cpu(), torch.full((2, 2), 3.0))

  def test_jax_placeholders_mesh_tensor_sequence(self):
    """Verifies jax_placeholders does not crash when called with a mesh and tensor sequence."""
    mesh = jax.sharding.Mesh(jax.numpy.arange(1), "x")
    tensors = [torch.zeros((2, 2)), torch.ones((2, 2))]
    phs = pallas.pallas.jax_placeholders(tensors, mesh=mesh)
    self.assertEqual(len(phs), 2)


class TestPallasMesh(seed_test_utils.RepeatableTest):

  def test_get_default_pallas_mesh_initialized(self):
    with mock.patch.object(
        dist, "is_initialized", return_value=True
    ), mock.patch.object(dist, "get_world_size", return_value=2):
      mesh = pallas.get_default_pallas_mesh()
      self.assertIsInstance(mesh, jax.sharding.Mesh)
      self.assertEqual(mesh.devices.flat[0].id, 0)
      self.assertEqual(mesh.devices.flat[1].id, 1)
      self.assertEqual(mesh.axis_names, ("rank",))

  def test_get_pallas_mesh_1d_model_mesh(self):
    with mock.patch.object(
        dist, "is_initialized", return_value=True
    ), mock.patch.object(dist, "get_world_size", return_value=4):
      mesh = torch.tpu.pallas.get_pallas_mesh(axis_names=("model",))
      self.assertIsInstance(mesh, jax.sharding.Mesh)
      self.assertEqual(mesh.axis_names, ("model",))
      self.assertEqual(mesh.devices.shape, (4,))
      self.assertEqual(len(mesh.devices.flat), 4)

  def test_get_pallas_mesh_2d_sequence_parallel(self):
    with mock.patch.object(
        dist, "is_initialized", return_value=True
    ), mock.patch.object(dist, "get_world_size", return_value=8):
      mesh = torch.tpu.pallas.get_pallas_mesh(
          axis_names=("dp", "tp"), mesh_shape=(1, 8)
      )
      self.assertIsInstance(mesh, jax.sharding.Mesh)
      self.assertEqual(mesh.axis_names, ("dp", "tp"))
      self.assertEqual(mesh.devices.shape, (1, 8))
      self.assertEqual(len(mesh.devices.flat), 8)

  def test_get_pallas_mesh_3d_attn_dp(self):
    with mock.patch.object(
        dist, "is_initialized", return_value=True
    ), mock.patch.object(dist, "get_world_size", return_value=8):
      mesh = torch.tpu.pallas.get_pallas_mesh(
          axis_names=("data", "attn_dp", "model"), mesh_shape=(2, 2, 2)
      )
      self.assertIsInstance(mesh, jax.sharding.Mesh)
      self.assertEqual(mesh.axis_names, ("data", "attn_dp", "model"))
      self.assertEqual(mesh.devices.shape, (2, 2, 2))
      self.assertEqual(len(mesh.devices.flat), 8)

  def test_get_pallas_mesh_custom_process_group_world_size(self):
    custom_pg = mock.MagicMock(spec=dist.ProcessGroup)
    with mock.patch.object(
        dist, "is_initialized", return_value=True
    ), mock.patch.object(dist, "get_world_size", return_value=8):
      mesh = torch.tpu.pallas.get_pallas_mesh(
          axis_names=("rank",), process_group=custom_pg
      )
      self.assertIsInstance(mesh, jax.sharding.Mesh)
      self.assertEqual(mesh.axis_names, ("rank",))
      self.assertEqual(mesh.devices.shape, (8,))
      self.assertEqual(len(mesh.devices.flat), 8)

  def test_deprecated_get_pallas_mesh_alias_matches_and_warns(self):
    with mock.patch.object(
        dist, "is_initialized", return_value=True
    ), mock.patch.object(dist, "get_world_size", return_value=4):
      expected = torch.tpu.pallas.get_pallas_mesh(axis_names=("model",))
      with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        actual = pallas.get_pallas_mesh(axis_names=("model",))

    self.assertEqual(actual.axis_names, expected.axis_names)
    self.assertEqual(
        [d.id for d in actual.devices.flat],
        [d.id for d in expected.devices.flat],
    )
    deprecations = [
        item for item in w if issubclass(item.category, DeprecationWarning)
    ]
    self.assertLen(deprecations, 1)
    self.assertIn(
        "get_pallas_mesh is deprecated as of TorchTPU 0.2.0",
        str(deprecations[0].message),
    )
    self.assertIn(
        "Use torch.tpu.pallas.get_pallas_mesh instead.",
        str(deprecations[0].message),
    )


class TestSplashAttention(seed_test_utils.RepeatableTest):

  def _assert_host_numpy_mask_info(self, mask_info):
    self.assertIsNotNone(mask_info)
    for field in (
        mask_info.data_next,
        mask_info.mask_next,
        mask_info.block_mask,
        mask_info.partial_mask_blocks,
        mask_info.q_sequence,
    ):
      if field is not None:
        self.assertIsInstance(field, np.ndarray)
        self.assertNotIsInstance(field, jax.Array)

  def test_make_splash_attention_fn_uses_host_numpy_masks(self):
    """Mask creation stays on host NumPy without eager JAX TPU staging."""
    kernel_lib = splash_attention.splash_attention_kernel
    mask_lib = splash_attention.splash_attention_mask
    block_sizes = kernel_lib.BlockSizes(
        block_q=128,
        block_kv=128,
        block_kv_compute=128,
        block_q_dkv=128,
        block_kv_dkv=128,
        block_kv_dkv_compute=128,
        block_q_dq=128,
        block_kv_dq=128,
        use_fused_bwd_kernel=False,
    )
    local_mask = mask_lib.MultiHeadMask(
        masks=(
            mask_lib.LocalMask(shape=(256, 256), window_size=(64, 0), offset=0),
        )
        * 4
    )
    # Create a dense mask with mixed True/False tiles so partial_mask_blocks
    # is populated and downcast to int8 on host.
    q_idx = np.arange(256)[:, None]
    kv_idx = np.arange(256)[None, :]
    dense_bool = (q_idx >= kv_idx) & ((q_idx - kv_idx) <= 48)
    numpy_mask = mask_lib.MultiHeadMask(
        masks=(mask_lib.NumpyMask(dense_bool),) * 4
    )

    with mock.patch.object(
        jnp,
        "array",
        side_effect=AssertionError("eager jnp.array should not run"),
    ):
      fwd_info, dq_info, dkv_info, mask_fn = (
          splash_attention._make_numpy_splash_mask_infos(
              local_mask, block_sizes
          )
      )
      self.assertIsNotNone(mask_fn)
      self._assert_host_numpy_mask_info(fwd_info)
      self._assert_host_numpy_mask_info(dq_info)
      self._assert_host_numpy_mask_info(dkv_info)

      np_fwd, np_dq, np_dkv, np_mask_fn = (
          splash_attention._make_numpy_splash_mask_infos(
              numpy_mask, block_sizes
          )
      )
      self.assertIsNone(np_mask_fn)
      self._assert_host_numpy_mask_info(np_fwd)
      self._assert_host_numpy_mask_info(np_dq)
      self._assert_host_numpy_mask_info(np_dkv)
      self.assertIsNotNone(np_fwd.partial_mask_blocks)
      self.assertEqual(np_fwd.partial_mask_blocks.dtype, np.int8)

    for kwargs in (
        dict(
            seq_len=256,
            n_heads=4,
            n_kv_heads=4,
            local_window_size=64,
            use_fused_bwd_kernel=False,
            block_q=128,
            block_kv=128,
            block_kv_compute=128,
            block_q_dkv=128,
            block_kv_dkv=128,
            block_kv_dkv_compute=128,
            block_q_dq=128,
            block_kv_dq=128,
        ),
        dict(
            seq_len=256,
            n_heads=4,
            n_kv_heads=1,
            is_causal=True,
            use_fused_bwd_kernel=True,
            block_q=128,
            block_kv=128,
            block_kv_compute=128,
            block_q_dkv=128,
            block_kv_dkv=128,
            block_kv_dkv_compute=128,
        ),
        dict(
            seq_len=256,
            n_heads=4,
            n_kv_heads=4,
            is_causal=False,
            use_fused_bwd_kernel=True,
            block_q=128,
            block_kv=128,
            block_kv_compute=128,
            block_q_dkv=128,
            block_kv_dkv=128,
            block_kv_dkv_compute=128,
        ),
    ):
      q_spec = jax.ShapeDtypeStruct((2, 4, 256, 128), jnp.float32)
      kv_shape = (
          (2, 256, 128)
          if kwargs["n_kv_heads"] == 1
          else (2, kwargs["n_kv_heads"], 256, 128)
      )
      kv_spec = jax.ShapeDtypeStruct(kv_shape, jnp.float32)
      lse_spec = jax.ShapeDtypeStruct((2, 4, 256), jnp.float32)
      with jax.transfer_guard("disallow"):
        fwd_fn, bwd_fn = splash_attention._make_splash_attention_fn(**kwargs)
        fwd_exp = jax.export.export(fwd_fn, platforms=["tpu"])(
            q_spec, kv_spec, kv_spec
        )
        bwd_exp = jax.export.export(bwd_fn, platforms=["tpu"])(
            q_spec, kv_spec, kv_spec, q_spec, lse_spec, q_spec
        )
      self.assertEqual(
          [a.shape for a in fwd_exp.out_avals], [q_spec.shape, lse_spec.shape]
      )
      self.assertEqual(
          [a.shape for a in bwd_exp.out_avals],
          [q_spec.shape, kv_spec.shape, kv_spec.shape],
      )

  def test_splash_sdpa_concurrent_with_async_tpu_ops(self):
    """Uncached splash_sdpa fwd+bwd succeeds alongside async PyTorch TPU ops."""
    bsz, n_heads, seq_len, head_dim = 2, 4, 256, 128
    window_size = 64

    q_cpu = torch.randn(bsz, n_heads, seq_len, head_dim, dtype=torch.float32)
    k_cpu = torch.randn(bsz, n_heads, seq_len, head_dim, dtype=torch.float32)
    v_cpu = torch.randn(bsz, n_heads, seq_len, head_dim, dtype=torch.float32)

    q_ref = q_cpu.clone().requires_grad_(True)
    k_ref = k_cpu.clone().requires_grad_(True)
    v_ref = v_cpu.clone().requires_grad_(True)
    idx = torch.arange(seq_len)
    attn_mask = (idx[:, None] >= idx[None, :]) & (
        (idx[:, None] - idx[None, :]) <= window_size
    )
    out_ref = torch.nn.functional.scaled_dot_product_attention(
        q_ref, k_ref, v_ref, attn_mask=attn_mask
    )
    out_ref.sum().backward()

    q_tpu = q_cpu.to("tpu").detach().requires_grad_(True)
    k_tpu = k_cpu.to("tpu").detach().requires_grad_(True)
    v_tpu = v_cpu.to("tpu").detach().requires_grad_(True)

    # Enqueue unsynchronized PyTorch TPU ops immediately before uncached
    # splash_sdpa lowering + jax.export runs.
    bg = torch.ones((512, 512), dtype=torch.float32, device="tpu")
    for _ in range(8):
      bg = bg + 1.0

    out_tpu = torch.tpu.ops.splash_sdpa(
        q_tpu,
        k_tpu,
        v_tpu,
        is_causal=True,
        local_window_size=window_size,
        block_q=128,
        block_kv=128,
        block_dkv=128,
        block_kv_compute=128,
        block_q_dkv=128,
        block_kv_dkv=128,
        block_kv_dkv_compute=128,
        use_fused_bwd_kernel=False,
    )
    out_tpu.sum().backward()

    test_utils.assert_close(bg.cpu(), torch.full((512, 512), 9.0))
    test_utils.assert_close(out_tpu.cpu(), out_ref, rtol=1e-2, atol=1e-2)
    self.assertIsNotNone(q_tpu.grad)
    self.assertIsNotNone(k_tpu.grad)
    self.assertIsNotNone(v_tpu.grad)
    test_utils.assert_close(q_tpu.grad.cpu(), q_ref.grad, rtol=1e-2, atol=1e-2)
    test_utils.assert_close(k_tpu.grad.cpu(), k_ref.grad, rtol=1e-2, atol=1e-2)
    test_utils.assert_close(v_tpu.grad.cpu(), v_ref.grad, rtol=1e-2, atol=1e-2)

  def test_make_splash_attention_fn_rectangular_export(self):
    kernel_lib = splash_attention.splash_attention_kernel
    mask_lib = splash_attention.splash_attention_mask
    block_sizes = kernel_lib.BlockSizes(
        block_q=128,
        block_kv=128,
        block_kv_compute=128,
        block_q_dkv=128,
        block_kv_dkv=128,
        block_kv_dkv_compute=128,
        block_q_dq=128,
        block_kv_dq=128,
        use_fused_bwd_kernel=False,
    )
    rect_mask = mask_lib.MultiHeadMask(
        masks=(mask_lib.CausalMask(shape=(256, 512)),) * 4
    )
    with jax.transfer_guard("disallow"):
      fwd_info, dq_info, dkv_info, _ = (
          splash_attention._make_numpy_splash_mask_infos(rect_mask, block_sizes)
      )
    self._assert_host_numpy_mask_info(fwd_info)
    self._assert_host_numpy_mask_info(dq_info)
    self._assert_host_numpy_mask_info(dkv_info)

    for kwargs in (
        dict(
            seq_len=256,
            kv_seq_len=512,
            n_heads=4,
            n_kv_heads=4,
            is_causal=False,
            use_fused_bwd_kernel=True,
            block_q=128,
            block_kv=256,
            block_kv_compute=256,
            block_q_dkv=128,
            block_kv_dkv=256,
            block_kv_dkv_compute=256,
        ),
        dict(
            seq_len=512,
            kv_seq_len=256,
            n_heads=4,
            n_kv_heads=2,
            is_causal=False,
            use_fused_bwd_kernel=False,
            block_q=256,
            block_kv=128,
            block_kv_compute=128,
            block_q_dkv=256,
            block_kv_dkv=128,
            block_kv_dkv_compute=128,
            block_q_dq=256,
            block_kv_dq=128,
        ),
        dict(
            seq_len=256,
            kv_seq_len=512,
            n_heads=4,
            n_kv_heads=1,
            is_causal=True,
            use_fused_bwd_kernel=True,
            block_q=128,
            block_kv=128,
            block_kv_compute=128,
            block_q_dkv=128,
            block_kv_dkv=128,
            block_kv_dkv_compute=128,
        ),
    ):
      q_len = kwargs["seq_len"]
      kv_len = kwargs["kv_seq_len"]
      q_spec = jax.ShapeDtypeStruct((2, 4, q_len, 128), jnp.float32)
      kv_shape = (
          (2, kv_len, 128)
          if kwargs["n_kv_heads"] == 1
          else (2, kwargs["n_kv_heads"], kv_len, 128)
      )
      kv_spec = jax.ShapeDtypeStruct(kv_shape, jnp.float32)
      lse_spec = jax.ShapeDtypeStruct((2, 4, q_len), jnp.float32)
      with jax.transfer_guard("disallow"):
        fwd_fn, bwd_fn = splash_attention._make_splash_attention_fn(**kwargs)
        fwd_exp = jax.export.export(fwd_fn, platforms=["tpu"])(
            q_spec, kv_spec, kv_spec
        )
        bwd_exp = jax.export.export(bwd_fn, platforms=["tpu"])(
            q_spec, kv_spec, kv_spec, q_spec, lse_spec, q_spec
        )
      self.assertEqual(
          [a.shape for a in fwd_exp.out_avals], [q_spec.shape, lse_spec.shape]
      )
      self.assertEqual(
          [a.shape for a in bwd_exp.out_avals],
          [q_spec.shape, kv_spec.shape, kv_spec.shape],
      )

  def test_get_splash_op_names_separates_kv_seq_len(self):
    base = dict(
        n_heads=4,
        n_kv_heads=2,
        is_causal=False,
        block_q=128,
        block_kv=128,
        block_kv_compute=128,
        block_q_dkv=128,
        block_kv_dkv=128,
        block_kv_dkv_compute=128,
    )
    ops_default = splash_attention._get_splash_op_names(seq_len=256, **base)
    ops_256_256 = splash_attention._get_splash_op_names(
        seq_len=256, kv_seq_len=256, **base
    )
    ops_256_512 = splash_attention._get_splash_op_names(
        seq_len=256, kv_seq_len=512, **base
    )
    ops_512_256 = splash_attention._get_splash_op_names(
        seq_len=512, kv_seq_len=256, **base
    )
    self.assertEqual(ops_default, ops_256_256)
    self.assertNotEqual(ops_256_256, ops_256_512)
    self.assertNotEqual(ops_256_512, ops_512_256)
    self.assertNotEqual(ops_256_256, ops_512_256)

    with torch._subclasses.FakeTensorMode():
      q = torch.randn(
          2, 256, 4, 128, dtype=torch.bfloat16, requires_grad=True
      ).transpose(1, 2)
      k = torch.randn(
          2, 512, 2, 128, dtype=torch.bfloat16, requires_grad=True
      ).transpose(1, 2)
      v = torch.randn(
          2, 512, 2, 128, dtype=torch.bfloat16, requires_grad=True
      ).transpose(1, 2)
      q.retain_grad()
      k.retain_grad()
      v.retain_grad()
      out = splash_attention.splash_sdpa(
          q, k, v, is_causal=False, enable_gqa=True
      )
      out.sum().backward()
      self.assertEqual(out.shape, (2, 4, 256, 128))
      self.assertTrue(out.is_contiguous())
      self.assertIsNotNone(q.grad)
      self.assertIsNotNone(k.grad)
      self.assertIsNotNone(v.grad)
      self.assertEqual(q.grad.shape, (2, 4, 256, 128))
      self.assertEqual(k.grad.shape, (2, 2, 512, 128))
      self.assertEqual(v.grad.shape, (2, 2, 512, 128))
      self.assertTrue(q.grad.is_contiguous())
      self.assertTrue(k.grad.is_contiguous())
      self.assertTrue(v.grad.is_contiguous())

  def test_splash_sdpa_cross_attention_fwd_bwd(self):
    bsz, n_heads, head_dim = 2, 4, 128
    torch.manual_seed(42)
    cases = (
        (256, 512, 4, False, True, True, 128, 128),
        (512, 256, 2, False, False, True, None, None),
        (256, 512, 1, True, True, False, None, None),
    )
    for (
        q_len,
        kv_len,
        n_kv_heads,
        is_causal,
        use_fused_bwd,
        use_vmap_bwd,
        block_q,
        block_kv,
    ) in cases:
      enable_gqa = n_heads != n_kv_heads
      q_cpu = torch.randn(bsz, n_heads, q_len, head_dim, dtype=torch.float32)
      k_cpu = torch.randn(
          bsz, n_kv_heads, kv_len, head_dim, dtype=torch.float32
      )
      v_cpu = torch.randn(
          bsz, n_kv_heads, kv_len, head_dim, dtype=torch.float32
      )
      dy_cpu = torch.randn(bsz, n_heads, q_len, head_dim, dtype=torch.float32)

      q_ref = q_cpu.clone().requires_grad_(True)
      k_ref = k_cpu.clone().requires_grad_(True)
      v_ref = v_cpu.clone().requires_grad_(True)
      out_ref = torch.nn.functional.scaled_dot_product_attention(
          q_ref,
          k_ref,
          v_ref,
          is_causal=is_causal,
          enable_gqa=enable_gqa,
      )
      out_ref.backward(dy_cpu)

      q_tpu = q_cpu.to("tpu").detach().requires_grad_(True)
      k_tpu = k_cpu.to("tpu").detach().requires_grad_(True)
      v_tpu = v_cpu.to("tpu").detach().requires_grad_(True)
      out_tpu = torch.tpu.ops.splash_sdpa(
          q_tpu,
          k_tpu,
          v_tpu,
          is_causal=is_causal,
          enable_gqa=enable_gqa,
          block_q=block_q,
          block_kv=block_kv,
          use_fused_bwd_kernel=use_fused_bwd,
          use_vmap_bwd=use_vmap_bwd,
      )
      out_tpu.backward(dy_cpu.to("tpu"))

      self.assertEqual(out_tpu.shape, (bsz, n_heads, q_len, head_dim))
      self.assertIsNotNone(q_tpu.grad)
      self.assertIsNotNone(k_tpu.grad)
      self.assertIsNotNone(v_tpu.grad)
      self.assertEqual(k_tpu.grad.shape, (bsz, n_kv_heads, kv_len, head_dim))
      self.assertEqual(v_tpu.grad.shape, (bsz, n_kv_heads, kv_len, head_dim))
      test_utils.assert_close(out_tpu.cpu(), out_ref, rtol=2e-2, atol=2e-2)
      test_utils.assert_close(
          q_tpu.grad.cpu(), q_ref.grad, rtol=3e-2, atol=3e-2
      )
      test_utils.assert_close(
          k_tpu.grad.cpu(), k_ref.grad, rtol=3e-2, atol=3e-2
      )
      test_utils.assert_close(
          v_tpu.grad.cpu(), v_ref.grad, rtol=3e-2, atol=3e-2
      )

  def test_splash_sdpa_cross_attention_invalid_inputs(self):
    q = torch.zeros(2, 4, 256, 128, dtype=torch.bfloat16)
    k_valid = torch.zeros(2, 4, 512, 128, dtype=torch.bfloat16)
    v_valid = torch.zeros(2, 4, 512, 128, dtype=torch.bfloat16)
    k_unaligned = torch.zeros(2, 4, 300, 128, dtype=torch.bfloat16)
    v_unaligned = torch.zeros(2, 4, 300, 128, dtype=torch.bfloat16)
    v_mismatched = torch.zeros(2, 4, 256, 128, dtype=torch.bfloat16)
    k_bad_batch = torch.zeros(1, 4, 512, 128, dtype=torch.bfloat16)
    v_bad_batch = torch.zeros(1, 4, 512, 128, dtype=torch.bfloat16)
    seg_ids = torch.zeros(2, 256, dtype=torch.int32)

    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=no jax in errors tests
        ValueError, r"kv_seq_len \(300\) must be a positive multiple of 128"
    ):
      splash_attention.splash_sdpa(q, k_unaligned, v_unaligned, is_causal=False)

    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=no jax in errors tests
        ValueError, r"kv_seq_len \(300\) must be a positive multiple of 128"
    ):
      splash_attention.splash_sdpa(
          q, k_unaligned, v_unaligned, is_causal=False, block_kv=128
      )

    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=no jax in errors tests
        ValueError, r"Expected k and v leading dimensions \(2, 4, 512\)"
    ):
      splash_attention.splash_sdpa(q, k_valid, v_mismatched, is_causal=False)

    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=no jax in errors tests
        ValueError, r"Expected k and v leading dimensions \(2, 4, 512\)"
    ):
      splash_attention.splash_sdpa(q, k_bad_batch, v_bad_batch, is_causal=False)

    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=no jax in errors tests
        ValueError,
        r"segment_ids requires matching query and key/value sequence lengths",
    ):
      splash_attention.splash_sdpa(
          q, k_valid, v_valid, is_causal=False, segment_ids=seg_ids
      )

    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=no jax in errors tests
        ValueError,
        r"local_window_size requires matching query and key/value sequence"
        r" lengths",
    ):
      splash_attention.splash_sdpa(
          q, k_valid, v_valid, is_causal=True, local_window_size=128
      )


if __name__ == "__main__":
  absltest.main()
