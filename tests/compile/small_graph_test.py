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

"""Small graph test for TPU backend."""

from collections.abc import Sequence
import contextlib
import copy
import os
import pickle
import re
import types
from unittest import mock
import warnings

from absl.testing import absltest
import torch
from torch.utils import checkpoint
import torch.utils._pytree as pytree
from torch_tpu._internal import compile as compile_lib
from torch_tpu._internal import execution_mode
from torch_tpu._internal import testing as tt_testing
from torch_tpu._internal.compile import _backend
from torch_tpu._internal.compile import compiler
from torch_tpu._internal.compile import nested_compile_region
from torch_tpu._internal.compile import tpu_torch_compile
from torch_tpu._internal.compile.torch_tpu_compiled_executable import NoOpCompiledArtifact
from torch_tpu._internal.utils import test_utils as utils
from tests import seed_test_utils

# `torch.compile(..., name=...)` is only forwarded to custom backends from
# PyTorch 2.15 onwards. Older releases either reject the kwarg or drop it before
# it reaches the TPU backend.
_requires_compile_name_support = absltest.skipIf(
    utils.get_torch_version() < (2, 15),
    "torch.compile(name=...) requires PyTorch >= 2.15.",
)


@contextlib.contextmanager
def _patch_inline_subgraph():
  """Disables Dynamo inlining of invoke_subgraph higher-order operators.

  In PyTorch (starting with PR #180674), Dynamo introduced a pass that inlines
  single-use `invoke_subgraph` HOPs back into the root graph by default
  (`inline_single_use_invoke_subgraph = True`), which prevents testing regional
  compilation handlers and custom MLIR kernel emission. Setting this flag to
  False preserves the `invoke_subgraph` nodes for the backend compiler.

  In older PyTorch versions (such as PyTorch 2.11 in OSS), these configuration
  attributes do not exist, and Dynamo did not automatically inline single-use
  subgraphs by default, so invoke_subgraph nodes are naturally preserved and
  these config options do not need to be patched.
  """
  kwargs = {}
  # TODO: b/585211199 - Patch `inline_single_use_invoke_subgraph`
  # unconditionally once minimum OSS PyTorch is >= 2.13.0.
  if hasattr(torch._dynamo.config, "inline_single_use_invoke_subgraph"):
    kwargs["inline_single_use_invoke_subgraph"] = False
  # TODO: b/576283069 - Patch `inline_invoke_subgraph` unconditionally once
  # minimum OSS PyTorch is >= 2.12.0.
  if hasattr(torch._dynamo.config, "inline_invoke_subgraph"):
    kwargs["inline_invoke_subgraph"] = False
  if kwargs:
    with torch._dynamo.config.patch(**kwargs):
      yield
  else:
    yield


class FunctionTest(seed_test_utils.RepeatableTest):

  def setUp(self):
    super().setUp()
    tt_testing.reset_eager_state()
    os.environ["TORCHDYNAMO_VERBOSE"] = "1"
    os.environ["TORCH_LOGS"] = "+dynamo"

  def _run_and_compare(
      self,
      func,
      inputs: list[torch.Tensor],
      serializable: bool = False,
  ) -> list[compile_lib.TpuCompileDebug]:
    """Runs the given function on CPU, TPU eager mode, and TPU compiled mode and compares the results.

    Args:
      func: The function to test.
      inputs: A list of tensor inputs for the function.
      serializable: Controls caching behavior. Use False to force the compiler
        to generate fresh code.

    Returns:
      The list of debug objects captured during compilation.
    """
    # CPU
    result_cpu = func(*inputs)

    # TPU eager
    inputs_tpu = _backend.to_device(inputs, torch.device("tpu"))
    tpu_eager_result = _backend.to_device(func(*inputs_tpu), "cpu")
    if isinstance(result_cpu, torch.Tensor):
      assert isinstance(tpu_eager_result, torch.Tensor)
      utils.assert_close(tpu_eager_result, result_cpu)
    elif isinstance(result_cpu, tuple):
      assert len(result_cpu) == len(tpu_eager_result)
      for result_cpu_value, tpu_eager_result_value in zip(
          result_cpu, tpu_eager_result
      ):
        if isinstance(result_cpu_value, torch.Tensor):
          assert isinstance(tpu_eager_result_value, torch.Tensor)
          utils.assert_close(tpu_eager_result_value, result_cpu_value)
    else:
      raise ValueError(f"Unsupported result type: {type(result_cpu)}")

    # TPU compiled
    debugs: list[compile_lib.TpuCompileDebug] = []
    compiled = torch.compile(
        func,
        backend="tpu",
        options={
            "serializable": serializable,
            "debug_callback": debugs.append,
        },
    )
    tpu_compiled_result = _backend.to_device(compiled(*inputs_tpu), "cpu")
    if isinstance(result_cpu, torch.Tensor):
      assert isinstance(tpu_compiled_result, torch.Tensor)
      utils.assert_close(tpu_compiled_result, result_cpu)
    elif isinstance(result_cpu, tuple):
      assert len(result_cpu) == len(tpu_compiled_result)
      for result_cpu_value, tpu_compiled_result_value in zip(
          result_cpu, tpu_compiled_result
      ):
        if isinstance(result_cpu_value, torch.Tensor):
          assert isinstance(tpu_compiled_result_value, torch.Tensor)
          utils.assert_close(tpu_compiled_result_value, result_cpu_value)
    else:
      raise ValueError(f"Unsupported result type: {type(result_cpu)}")

    return debugs

  def test_trace_artifacts_logged_when_tracing_enabled(self):
    def simple(x, y):
      return x + y

    inputs = [
        torch.tensor([0.1, 0.2]),
        torch.tensor([0.4, 0.5]),
    ]
    with utils.capture_trace_artifacts() as artifacts:
      self._run_and_compare(simple, inputs)

    payloads = {a.name: a.payload for a in artifacts}
    self.assertIn("add", payloads["torchtpu_fx_graph"])  # simple() does x + y
    self.assertIn("module", payloads["torchtpu_stablehlo_graph"])
    self.assertIn("stablehlo.add", payloads["torchtpu_stablehlo_graph"])

  def test_super_simple(self):
    def simple(x, y):
      a = 0.3 * x + 0.5 * y
      return a

    inputs_val = [
        torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5]),
        torch.tensor([0.4, 0.5, 0.6, 0.7, 0.6]),
    ]
    self._run_and_compare(simple, inputs_val)

  def test_lerp_scalar_weight_does_not_promote_to_float64(self):
    def fn(a, b):
      return torch.lerp(a, b, 0.1)

    for dtype in (torch.bfloat16, torch.float16, torch.float32):
      with self.subTest(dtype=dtype):
        a = torch.randn(8, 8, dtype=dtype)
        b = torch.randn(8, 8, dtype=dtype)
        debugs = self._run_and_compare(fn, [a, b])
        self.assertLen(debugs, 1)
        self.assertNotEmpty(debugs[0].stablehlo_forward_text)
        self.assertNotIn("f64", debugs[0].stablehlo_forward_text[0])

  def test_compiled_fn_reused_across_views_with_different_offsets(self):
    # https://github.com/google-pytorch/torch_tpu/issues/4409: one executable is
    # reused for views of the same base at different storage offsets, so its
    # parameter shape must not depend on the offset.
    def fn(z):
      return (z * 2.0 + 1.0).sin() * z

    compiled = torch.compile(fn, backend="tpu", fullgraph=True)
    for requires_grad in (False, True):
      with self.subTest(requires_grad=requires_grad):
        base_cpu = torch.randn(96, 64, requires_grad=requires_grad)
        base_tpu = base_cpu.detach().to("tpu").requires_grad_(requires_grad)
        for i in range(3):
          out_cpu = fn(base_cpu[i * 32 : (i + 1) * 32])
          out_tpu = compiled(base_tpu[i * 32 : (i + 1) * 32])
          utils.assert_close(out_tpu.detach().cpu(), out_cpu.detach())
          if requires_grad:
            out_cpu.sum().backward()
            out_tpu.sum().backward()
        if requires_grad:
          utils.assert_close(base_tpu.grad.cpu(), base_cpu.grad)

  @absltest.skip("b/546708345")
  def test_cpu_tensor_copy_to_tpu(self):
    def fn(x):
      cpu_tensor = torch.zeros((1, 10), dtype=x.dtype)
      tpu_tensor = cpu_tensor.to(x.device)
      return x + tpu_tensor

    x = torch.randn(1, 10, dtype=torch.float32)
    self._run_and_compare(fn, [x])

  @absltest.skip("b/546708345")
  def test_swin_cpu_attention_mask_pattern(self):
    def fn(x):
      mask = torch.zeros((1, 4, 4, 1), dtype=x.dtype)
      mask[:, :2, :2, :] = 1.0
      mask = mask.view(-1, 16)
      attn_mask = mask.unsqueeze(1) - mask.unsqueeze(2)
      attn_mask = attn_mask.masked_fill(attn_mask != 0, -100.0).masked_fill(
          attn_mask == 0, 0.0
      )
      attn_mask = attn_mask.to(x.device)
      return x + attn_mask

    x = torch.randn(1, 16, 16, dtype=torch.float32)
    self._run_and_compare(fn, [x])

  def test_to_copy(self):
    """Test that we can handle to_copy ops in compiled mode.

    Unclear why this is inserting a new op in the deferred graph, but
    generally ops that take in explicit devices have caused problems in
    compile. _to_copy should be a no-op in this case is both args are on
    the same device.

    Note: The test requires both (1) embedded constant and (2) to_copy op to
    exercise the issue.
    """

    def simple(x):
      c = torch.tensor([1, 2, 3, 4, 5], device=x.device)
      c_copy = torch.ops.aten._to_copy.default(c, device=x.device)
      return c_copy + x

    x = torch.tensor([1, 2, 3, 4, 5], device=torch.device("tpu"))
    self._run_and_compare(simple, [x], serializable=False)

  def test_simple_handle_input_flip(self):
    # Without CL/794139909, the eager model will follow the invoke order
    # and flip the input from x, y to y, x. See this doc for more details:
    # https://docs.google.com/document/d/1D-Ltx94oZRwxnNvajME2c5CCtPJAle_WV1tU8p4sly0/edit?tab=t.0
    def simple(x, y):
      a = x + 0.5 * y
      return a

    inputs_val = [
        torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5]),
        torch.tensor([0.4, 0.5, 0.6, 0.7, 0.6]),
    ]
    self._run_and_compare(simple, inputs_val)

  def test_mlir_generates_one_more_input(self):
    # torch.ones_likes(x) used to introduce a phantom input to the MLIRgraph.
    # This test is to ensure it does not happen again.
    def func(x, y):
      a = 0.3 * x
      b = a + 0.5 * y
      c = torch.ones_like(x) + b
      return c

    inputs_val = [
        torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5]),
        torch.tensor([0.4, 0.5, 0.6, 0.7, 0.6]),
    ]
    self._run_and_compare(func, inputs_val)

  def test_compile_duplicate_inputs(self):
    def func(x, y):
      a = 0.3 * x
      b = a + 0.5 * y
      c = torch.ones_like(x) + b
      return c

    # Call with repeated and different inputs to ensure no torch_tpu caching
    # gets in the way.
    input_a = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5]).to(torch.device("tpu"))
    input_b = torch.tensor([0.5, 0.4, 0.3, 0.2, 0.1]).to(torch.device("tpu"))
    compiled = torch.compile(
        func,
        backend="tpu",
        options={"serializable": False},
    )
    res_a = compiled(input_a, input_a).to("cpu")
    res_ab = compiled(input_a, input_b).to("cpu")
    utils.assert_close(res_a.sum(), res_ab.sum(), rtol=1e-3, atol=1e-5)

  def test_nested_compile_region_simple(self):
    @torch.compiler.nested_compile_region
    def gn(x, y):
      return torch.mul(x, y)

    def fn(x, y):
      return gn(x, y)

    x_cpu = torch.randn(8, requires_grad=True)
    y_cpu = torch.randn(8, requires_grad=True)
    ref = fn(x_cpu, y_cpu)
    ref.sum().backward()

    x_tpu = x_cpu.detach().clone().to("tpu").requires_grad_(True)
    y_tpu = y_cpu.detach().clone().to("tpu").requires_grad_(True)
    compiled = torch.compile(fn, backend="tpu")
    with _patch_inline_subgraph():
      res = compiled(x_tpu, y_tpu)
      res.sum().backward()

    utils.assert_close(res.to("cpu"), ref)
    utils.assert_close(x_tpu.grad.to("cpu"), x_cpu.grad)
    utils.assert_close(y_tpu.grad.to("cpu"), y_cpu.grad)

  def test_nested_compile_region_multiple_functions(self):
    @torch.compiler.nested_compile_region
    def cos_fn(x):
      return torch.cos(x)

    @torch.compiler.nested_compile_region
    def sin_fn(x):
      return torch.sin(x)

    def fn(x):
      a = cos_fn(x)
      b = sin_fn(a)
      return cos_fn(b)

    x_cpu = torch.randn(8, requires_grad=True)
    ref = fn(x_cpu)
    ref.sum().backward()

    x_tpu = x_cpu.detach().clone().to("tpu").requires_grad_(True)
    compiled = torch.compile(fn, backend="tpu")
    with _patch_inline_subgraph():
      res = compiled(x_tpu)
      res.sum().backward()

    utils.assert_close(res.to("cpu"), ref)
    utils.assert_close(x_tpu.grad.to("cpu"), x_cpu.grad)

  def test_nested_compile_region_module_forward(self):
    class Mod(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.c = 5.0

      @torch.compiler.nested_compile_region
      def forward(self, x, y):
        return torch.mul(x, y).sin() + self.c

    mod_cpu = Mod()

    def fn_cpu(x, y):
      return mod_cpu(x, y) + mod_cpu(x, y)

    mod_tpu = Mod().to("tpu")

    def fn_tpu(x, y):
      return mod_tpu(x, y) + mod_tpu(x, y)

    x_cpu = torch.randn(8, requires_grad=True)
    y_cpu = torch.randn(8, requires_grad=True)
    ref = fn_cpu(x_cpu, y_cpu)
    ref.sum().backward()

    x_tpu = x_cpu.detach().clone().to("tpu").requires_grad_(True)
    y_tpu = y_cpu.detach().clone().to("tpu").requires_grad_(True)
    compiled = torch.compile(fn_tpu, backend="tpu")
    with _patch_inline_subgraph():
      res = compiled(x_tpu, y_tpu)
      res.sum().backward()

    utils.assert_close(res.to("cpu"), ref)
    utils.assert_close(x_tpu.grad.to("cpu"), x_cpu.grad)
    utils.assert_close(y_tpu.grad.to("cpu"), y_cpu.grad)

  def test_nested_compile_region_with_constants(self):
    @torch.compiler.nested_compile_region
    def nested(x):
      c = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0], device=x.device)
      return x * c + 1.0

    def outer(x):
      return nested(x) + nested(x)

    x = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
    with _patch_inline_subgraph():
      self._run_and_compare(outer, [x])

  def test_nested_compile_region_cross_model_reuse(self):
    @torch.compiler.nested_compile_region
    def shared_kernel(x, y):
      return torch.sin(x * y) + 1.0

    class ModelA(torch.nn.Module):

      def forward(self, x, y):
        return shared_kernel(x + 1.0, y)

    class ModelB(torch.nn.Module):

      def forward(self, x, y):
        return shared_kernel(x * 3.0, y)

    x = torch.tensor([0.5, 1.0, 1.5], device="tpu")
    y = torch.tensor([2.0, 2.5, 3.0], device="tpu")

    nested_compile_region.clear_cache()
    b1 = _backend.TpuBackend(debug=True)
    b2 = _backend.TpuBackend(debug=True)
    c1 = torch.compile(ModelA().to("tpu"), backend=b1)
    c2 = torch.compile(ModelB().to("tpu"), backend=b2)

    with _patch_inline_subgraph():
      res1 = c1(x, y).to("cpu")
      self.assertLen(nested_compile_region._NESTED_REGION_COMPILE_CACHE, 1)
      res2 = c2(x, y).to("cpu")
      self.assertLen(nested_compile_region._NESTED_REGION_COMPILE_CACHE, 1)

    expected1 = (
        torch.sin(
            (torch.tensor([0.5, 1.0, 1.5]) + 1.0)
            * torch.tensor([2.0, 2.5, 3.0])
        )
        + 1.0
    )
    expected2 = (
        torch.sin(
            (torch.tensor([0.5, 1.0, 1.5]) * 3.0)
            * torch.tensor([2.0, 2.5, 3.0])
        )
        + 1.0
    )
    utils.assert_close(res1, expected1)
    utils.assert_close(res2, expected2)

  def test_nested_compile_region_with_bfloat16_constants(self):
    class ModelWithBfloat16Constant(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(
            torch.tensor([1.5, 2.5, 3.5], dtype=torch.bfloat16)
        )

      @torch.compiler.nested_compile_region
      def forward(self, x):
        return x * self.scale

    x = torch.tensor([1.0, 2.0, 3.0], dtype=torch.bfloat16, device="tpu")
    model = ModelWithBfloat16Constant().to("tpu")
    compiled = torch.compile(model, backend="tpu")
    with _patch_inline_subgraph():
      res = compiled(x).to("cpu")
    expected = torch.tensor([1.5, 5.0, 10.5], dtype=torch.bfloat16)
    utils.assert_close(res, expected)

  def test_nested_compile_region_positional_vs_keyword_cache_reuse(self):
    @torch.compiler.nested_compile_region
    def my_region(a, b):
      return a * 2.0 + b

    def fn_pos(x, y):
      return my_region(x, y)

    def fn_kw(x, y):
      return my_region(x, b=y)

    x = torch.tensor([1.0, 2.0], device="tpu")
    y = torch.tensor([3.0, 4.0], device="tpu")

    nested_compile_region.clear_cache()
    c_pos = torch.compile(fn_pos, backend="tpu")
    c_kw = torch.compile(fn_kw, backend="tpu")

    with _patch_inline_subgraph():
      res_pos = c_pos(x, y).to("cpu")
      self.assertLen(nested_compile_region._NESTED_REGION_COMPILE_CACHE, 1)
      res_kw = c_kw(x, y).to("cpu")
      self.assertLen(nested_compile_region._NESTED_REGION_COMPILE_CACHE, 1)

    expected = torch.tensor([5.0, 8.0])
    utils.assert_close(res_pos, expected)
    utils.assert_close(res_kw, expected)

  def test_nested_compile_region_missing_argument_error(self):
    class DummyModule(torch.nn.Module):

      def forward(self, a, b):
        return a + b

    gm = torch.fx.symbolic_trace(DummyModule())
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Unit test for nested compile region argument validation.
        TypeError, "Missing required argument"
    ):
      nested_compile_region.handle_invoke_subgraph(
          gm, "subgraph", torch.tensor([1.0])
      )

  def test_nested_compile_region_training_backward_reuse(self):
    @torch.compiler.nested_compile_region
    def block(x, weight):
      return (x * weight).sin()

    def fn(x, w1, w2):
      return block(x, w1).sum() + block(x, w2).sum()

    x_cpu = torch.randn(4, 8, requires_grad=True)
    w1_cpu = torch.randn(4, 8, requires_grad=True)
    w2_cpu = torch.randn(4, 8, requires_grad=True)
    ref = fn(x_cpu, w1_cpu, w2_cpu)
    ref.backward()

    x_tpu = x_cpu.detach().clone().to("tpu").requires_grad_(True)
    w1_tpu = w1_cpu.detach().clone().to("tpu").requires_grad_(True)
    w2_tpu = w2_cpu.detach().clone().to("tpu").requires_grad_(True)
    compiled = torch.compile(fn, backend="tpu")
    with _patch_inline_subgraph():
      res = compiled(x_tpu, w1_tpu, w2_tpu)
      res.backward()

    utils.assert_close(res.to("cpu"), ref)
    utils.assert_close(x_tpu.grad.to("cpu"), x_cpu.grad)
    utils.assert_close(w1_tpu.grad.to("cpu"), w1_cpu.grad)
    utils.assert_close(w2_tpu.grad.to("cpu"), w2_cpu.grad)

  def test_nested_compile_region_multi_tensor_outputs(self):
    @torch.compiler.nested_compile_region
    def multi_out(x, y):
      return x + y, x * y, torch.sin(x)

    def fn(x, y):
      a, b, c = multi_out(x, y)
      return a * b + c

    inputs_val = [
        torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5]),
        torch.tensor([0.4, 0.5, 0.6, 0.7, 0.6]),
    ]
    with _patch_inline_subgraph():
      self._run_and_compare(fn, inputs_val)

  def test_nested_compile_region_hierarchical(self):
    @torch.compiler.nested_compile_region
    def inner_kernel(x):
      return torch.sin(x) * 2.0

    @torch.compiler.nested_compile_region
    def outer_kernel(x, y):
      return inner_kernel(x) + inner_kernel(y)

    def fn(x, y):
      return outer_kernel(x, y) + outer_kernel(y, x)

    inputs_val = [
        torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5]),
        torch.tensor([0.4, 0.5, 0.6, 0.7, 0.6]),
    ]
    with _patch_inline_subgraph():
      self._run_and_compare(fn, inputs_val)

  def test_nested_compile_region_positional_and_kwargs(self):
    @torch.compiler.nested_compile_region
    def my_region(a, b, *, scale=1.0, offset=0.0):
      return (a + b) * scale + offset

    def outer_fn(x, y, z):
      out1 = my_region(x, b=y, scale=2.0, offset=1.5)
      out2 = my_region(y, z, scale=0.5)
      return out1 + out2

    x = torch.tensor([1.0, 2.0, 3.0], device="tpu")
    y = torch.tensor([4.0, 5.0, 6.0], device="tpu")
    z = torch.tensor([7.0, 8.0, 9.0], device="tpu")

    tpu_backend = _backend.TpuBackend(debug=True)
    compiled = torch.compile(outer_fn, backend=tpu_backend)

    with _patch_inline_subgraph():
      res = compiled(x, y, z).to("cpu")

    x_cpu = torch.tensor([1.0, 2.0, 3.0])
    y_cpu = torch.tensor([4.0, 5.0, 6.0])
    z_cpu = torch.tensor([7.0, 8.0, 9.0])
    expected = ((x_cpu + y_cpu) * 2.0 + 1.5) + ((y_cpu + z_cpu) * 0.5 + 0.0)
    utils.assert_close(res, expected)

  def test_nested_compile_region_different_shapes(self):
    @torch.compiler.nested_compile_region
    def gn(x):
      return x.sin() * 2.0

    def fn(x, y):
      a = gn(x)
      b = gn(y)
      return a.sum() + b.sum()

    x = torch.tensor([1.0, 2.0, 3.0, 4.0], device="tpu")
    y = torch.tensor([5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0], device="tpu")

    tpu_backend = _backend.TpuBackend(debug=True)
    compiled = torch.compile(fn, backend=tpu_backend)

    with _patch_inline_subgraph():
      res = compiled(x, y).to("cpu")

    x_cpu = torch.tensor([1.0, 2.0, 3.0, 4.0])
    y_cpu = torch.tensor([5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0])
    expected = (x_cpu.sin() * 2.0).sum() + (y_cpu.sin() * 2.0).sum()
    utils.assert_close(res, expected)

  def test_nested_compile_region_transposed_view_backward(self):
    class AttentionBlock(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(8, 8)
        self.proj = torch.nn.Linear(8, 8)

      @torch.compiler.nested_compile_region
      def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, dim = x.shape
        q = self.lin(x).view(batch_size, seq_len, 2, dim // 2).transpose(1, 2)
        y = torch.nn.functional.scaled_dot_product_attention(
            q, q, q, is_causal=True
        )
        return x + self.proj(
            y.transpose(1, 2).contiguous().view(batch_size, seq_len, dim)
        )

    eager_model = torch.nn.Sequential(
        torch.nn.Linear(8, 8),
        AttentionBlock(),
        AttentionBlock(),
        torch.nn.Linear(8, 1),
    ).to("tpu")
    comp_model = copy.deepcopy(eager_model)
    x_eager = torch.randn(4, 3, 8, device="tpu", requires_grad=True)
    x_comp = x_eager.detach().clone().requires_grad_(True)
    target = torch.randn(4, 3, 1, device="tpu")

    out_eager = eager_model(x_eager)
    torch.nn.functional.mse_loss(out_eager, target).backward()

    compiled = torch.compile(comp_model, backend="tpu", fullgraph=True)
    out_comp = compiled(x_comp)
    torch.nn.functional.mse_loss(out_comp, target).backward()

    utils.assert_close(out_comp.detach().cpu(), out_eager.detach().cpu())
    utils.assert_close(x_comp.grad.cpu(), x_eager.grad.cpu())
    for (name, p_eager), p_comp in zip(
        eager_model.named_parameters(), comp_model.parameters(), strict=True
    ):
      self.assertIsNotNone(p_comp.grad, f"Missing gradient for {name}")
      utils.assert_close(p_comp.grad.cpu(), p_eager.grad.cpu())

  def test_nested_compile_region_nonzero_offset_sliced_input(self):
    @torch.compiler.nested_compile_region
    def region_view(x: torch.Tensor) -> torch.Tensor:
      return x.transpose(0, 1).view(-1) * 2.0 + 1.0

    def fn(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
      # Inputs are transposed views of slices at distinct non-zero offsets.
      return region_view(a[2:6].transpose(0, 1)) + region_view(
          b[5:9].transpose(0, 1)
      )

    a = torch.randn(10, 8, device="tpu")
    b = torch.randn(10, 8, device="tpu")
    expected = fn(a, b)
    compiled = torch.compile(fn, backend="tpu", fullgraph=True)
    actual = compiled(a, b)
    utils.assert_close(actual.cpu(), expected.cpu())

  def test_nested_compile_region_broadcast_and_strided_slice_inputs(self):
    @torch.compiler.nested_compile_region
    def region(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
      return (x * 2.0 + y).transpose(0, 1).contiguous().view(-1)

    def fn(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
      # Exercise stride-0 broadcast (expand) and strided slice ([::2]) operands.
      return region(a.expand(4, 8), b[::2]) + region(
          (a + 1.0).expand(4, 8), b[1::2]
      )

    a = torch.randn(1, 8, device="tpu")
    b = torch.randn(8, 8, device="tpu")
    expected = fn(a, b)
    compiled = torch.compile(fn, backend="tpu", fullgraph=True)
    actual = compiled(a, b)
    utils.assert_close(actual.cpu(), expected.cpu())

  def test_nested_compile_region_sparse_and_overlapping_no_mlir_expansion(self):
    @torch.compiler.nested_compile_region
    def region(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
      return (x.sum(dim=1) + y.sum(dim=1)) * 2.0

    def fn(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
      # Sparse slice (stride 8192) and overlapping view (stride (1, 1)).
      sparse = a[::1024]
      overlap = b.as_strided((4, 4), (1, 1))
      return region(sparse, overlap) + region(a[1::1024], overlap)

    a = torch.randn(4096, 8, device="tpu")
    b = torch.randn(16, device="tpu")
    expected = fn(a, b)

    nested_compile_region.clear_cache()
    debugs: list[compile_lib.TpuCompileDebug] = []
    compiled = torch.compile(
        fn,
        backend="tpu",
        fullgraph=True,
        options={"serializable": False, "debug_callback": debugs.append},
    )
    actual = compiled(a, b)
    utils.assert_close(actual.cpu(), expected.cpu())

    self.assertNotEmpty(nested_compile_region._NESTED_REGION_COMPILE_CACHE)
    self.assertLen(
        {
            tpu_torch_compile.serialize_mlir_text(entry.module)
            for entry in (
                nested_compile_region._NESTED_REGION_COMPILE_CACHE.values()
            )
        },
        1,
    )
    self.assertLen(debugs, 1)
    mlir_text = debugs[0].stablehlo_forward_text[0]
    # `a[::1024]` has shape (4, 8) and stride (8192, 1); an unguarded
    # ContiguousToView span allocates 3 * 8192 + 8 = 24584 (= 3073 * 8)
    # elements, and `a` itself has 4096 * 8 = 32768 elements.
    self.assertNotIn("24584", mlir_text)
    self.assertNotIn("3073", mlir_text)
    self.assertNotIn("32768", mlir_text)
    self.assertNotIn("stablehlo.scatter", mlir_text)
    self.assertNotIn("stablehlo.dynamic_update_slice", mlir_text)
    self.assertNotIn("stablehlo.pad", mlir_text)

  def test_nested_compile_region_transposed_fp4_no_crash(self):
    graph = torch.fx.Graph()
    arg = graph.placeholder("x")
    out = graph.call_method("clone", (arg,))
    graph.output(out)
    gm = torch.fx.GraphModule({}, graph)

    # Non-contiguous FP4 keeping packed dim stride 1 executes cleanly without
    # hitting ContiguousToView.
    raw_3d = torch.arange(24, dtype=torch.uint8).reshape(2, 3, 4)
    x_3d = raw_3d.view(torch.float4_e2m1fn_x2).to("tpu").transpose(0, 1)
    nested_compile_region.clear_cache()
    res_3d = nested_compile_region.handle_invoke_subgraph(
        gm, "transposed_fp4_3d", x_3d
    )
    torch.accelerator.synchronize()
    self.assertEqual(res_3d.shape, x_3d.shape)
    self.assertEqual(res_3d.dtype, torch.float4_e2m1fn_x2)
    self.assertTrue(
        torch.equal(
            res_3d.view(torch.uint8).cpu(), raw_3d.transpose(0, 1).contiguous()
        )
    )

    # 2D transposed FP4 skips force_strides (avoiding AssignBufferToAtTensor
    # abort) and fails cleanly with a shape validation error instead of
    # crashing.
    x_2d = torch.empty((2, 4), dtype=torch.float4_e2m1fn_x2, device="tpu").t()
    nested_compile_region.clear_cache()
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=no FP4 abort
        RuntimeError,
        r"create_invoke_subgraph_op\(\): failed to validate input 0: "
        r"expected shape to be \[4, 4\], got \[8, 2\]",
    ):
      nested_compile_region.handle_invoke_subgraph(
          gm, "transposed_fp4_2d", x_2d
      )
      torch.accelerator.synchronize()

  def test_nested_compile_region_grad_enabled_inplace_dense_strided(self):
    observed: list[tuple[tuple[int, ...], bool, bool]] = []

    def mutate_and_view(t: torch.Tensor) -> torch.Tensor:
      observed.append((t.stride(), t.is_leaf, t.requires_grad))
      t.add_(1.0)
      return t.transpose(0, 1).view(-1)

    graph = torch.fx.Graph()
    arg = graph.placeholder("x")
    out = graph.call_function(mutate_and_view, (arg,))
    graph.output(out)
    gm = torch.fx.GraphModule({}, graph)

    base = torch.randn(8, 4, device="tpu", requires_grad=True)
    x = base.t()
    nested_compile_region.clear_cache()
    with torch.enable_grad():
      res = nested_compile_region.handle_invoke_subgraph(
          gm, "grad_inplace_dense_strided", x
      )

    self.assertEqual(observed, [((1, 4), False, True)])
    expected = (x.detach() + 1.0).transpose(0, 1).view(-1)
    utils.assert_close(res.detach().cpu(), expected.cpu())

  def test_nested_compile_region_stride_cache_key_consistency(self):
    def region_fn(x: torch.Tensor) -> torch.Tensor:
      return x * 2.0 + 1.0

    gm = torch.fx.symbolic_trace(region_fn)
    sparse_step2_base = torch.randn(8, 8, device="tpu")
    sparse_step4_base = torch.randn(16, 8, device="tpu")
    transposed_base = torch.randn(8, 4, device="tpu")
    contiguous_input = torch.randn(4, 8, device="tpu")

    nested_compile_region.clear_cache()
    # Distinct sparse slices and contiguous input all share one cache entry.
    out_step2 = nested_compile_region.handle_invoke_subgraph(
        gm, "stride_cache_region", sparse_step2_base[::2]
    )
    self.assertLen(nested_compile_region._NESTED_REGION_COMPILE_CACHE, 1)
    out_step4 = nested_compile_region.handle_invoke_subgraph(
        gm, "stride_cache_region", sparse_step4_base[::4]
    )
    self.assertLen(nested_compile_region._NESTED_REGION_COMPILE_CACHE, 1)
    out_contiguous = nested_compile_region.handle_invoke_subgraph(
        gm, "stride_cache_region", contiguous_input
    )
    self.assertLen(nested_compile_region._NESTED_REGION_COMPILE_CACHE, 1)
    # Dense transposed input stays isolated in its own cache entry.
    out_transposed = nested_compile_region.handle_invoke_subgraph(
        gm, "stride_cache_region", transposed_base.t()
    )
    self.assertLen(nested_compile_region._NESTED_REGION_COMPILE_CACHE, 2)

    utils.assert_close(out_step2.cpu(), region_fn(sparse_step2_base[::2]).cpu())
    utils.assert_close(out_step4.cpu(), region_fn(sparse_step4_base[::4]).cpu())
    utils.assert_close(out_contiguous.cpu(), region_fn(contiguous_input).cpu())
    utils.assert_close(
        out_transposed.cpu(), region_fn(transposed_base.t()).cpu()
    )

  def test_nested_compile_region_cache_key_layout_edge_cases(self):
    gm = torch.fx.symbolic_trace(lambda x: x)

    def key_for(tensor: torch.Tensor) -> str:
      flat_bound, spec = pytree.tree_flatten([tensor])
      return nested_compile_region._compute_cache_key(
          gm, "layout_edge_region", flat_bound, spec
      )

    # Dense non-overlapping permutations get distinct keys from contiguous.
    self.assertNotEqual(
        key_for(torch.empty((8, 4), device="meta").t()),
        key_for(torch.empty((4, 8), device="meta")),
    )
    self.assertNotEqual(
        key_for(
            torch.empty((2, 3, 4, 5), device="meta").to(
                memory_format=torch.channels_last
            )
        ),
        key_for(torch.empty((2, 3, 4, 5), device="meta")),
    )
    self.assertNotEqual(
        key_for(
            torch.empty((2, 4), device="meta").as_strided(
                (4, 1, 2), (1, 1000, 4)
            )
        ),
        key_for(torch.empty((4, 1, 2), device="meta")),
    )

    # Non-dense, empty, contiguous size-1, and FP4 views normalize to
    # contiguous keys.
    self.assertEqual(
        key_for(torch.empty((4, 1000), device="meta")[0:1, :4]),
        key_for(torch.empty((1, 4), device="meta")),
    )
    self.assertEqual(
        key_for(torch.empty((0, 4), device="meta").t()),
        key_for(torch.empty((4, 0), device="meta")),
    )
    self.assertEqual(
        key_for(torch.empty((1, 8), device="meta").expand(4, 8)),
        key_for(torch.empty((4, 8), device="meta")),
    )
    self.assertEqual(
        key_for(torch.empty((16,), device="meta").as_strided((4, 4), (1, 1))),
        key_for(torch.empty((4, 4), device="meta")),
    )
    self.assertEqual(
        key_for(
            torch.empty((2, 4), dtype=torch.float4_e2m1fn_x2, device="meta").t()
        ),
        key_for(
            torch.empty((4, 2), dtype=torch.float4_e2m1fn_x2, device="meta")
        ),
    )

  def test_nested_compile_region_autocast_cache_key_isolation(self):
    def matmul_region(x: torch.Tensor) -> torch.Tensor:
      return x @ x.t()

    gm = torch.fx.symbolic_trace(matmul_region)
    x = torch.randn(4, 8, device="tpu", dtype=torch.float32)

    nested_compile_region.clear_cache()
    with torch.autocast("tpu", dtype=torch.bfloat16):
      out_bf16 = nested_compile_region.handle_invoke_subgraph(
          gm, "autocast_cache_region", x
      )
      expected_bf16 = matmul_region(x)
    self.assertLen(nested_compile_region._NESTED_REGION_COMPILE_CACHE, 1)

    out_fp32 = nested_compile_region.handle_invoke_subgraph(
        gm, "autocast_cache_region", x
    )
    expected_fp32 = matmul_region(x)
    self.assertLen(nested_compile_region._NESTED_REGION_COMPILE_CACHE, 2)

    self.assertEqual(out_bf16.dtype, torch.bfloat16)
    self.assertEqual(out_fp32.dtype, torch.float32)
    utils.assert_close(
        out_bf16.cpu(), expected_bf16.cpu(), rtol=2e-2, atol=2e-2
    )
    utils.assert_close(out_fp32.cpu(), expected_fp32.cpu())

  # TODO(b/594847825): Remove once nested_compile_region runs per-partition FX
  # passes such as activation checkpointing barriers.
  @absltest.expectedFailure
  def test_nested_compile_region_activation_checkpointing(self):
    class CheckpointedBlock(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.fc1 = torch.nn.Linear(8, 16)
        self.fc2 = torch.nn.Linear(16, 8)

      def _body(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.nn.functional.gelu(self.fc1(x)))

      @torch.compiler.nested_compile_region
      def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + checkpoint.checkpoint(self._body, x, use_reentrant=False)

    eager_model = torch.nn.Sequential(
        CheckpointedBlock(), CheckpointedBlock()
    ).to("tpu")
    comp_model = copy.deepcopy(eager_model)
    x_eager = torch.randn(4, 8, device="tpu", requires_grad=True)
    x_comp = x_eager.detach().clone().requires_grad_(True)

    out_eager = eager_model(x_eager)
    out_eager.sum().backward()

    debugs: list[compile_lib.TpuCompileDebug] = []
    compiled = torch.compile(
        comp_model,
        backend="tpu",
        fullgraph=True,
        options={"serializable": False, "debug_callback": debugs.append},
    )
    out_comp = compiled(x_comp)
    out_comp.sum().backward()

    utils.assert_close(out_comp.detach().cpu(), out_eager.detach().cpu())
    utils.assert_close(x_comp.grad.cpu(), x_eager.grad.cpu())
    for p_eager, p_comp in zip(
        eager_model.parameters(), comp_model.parameters(), strict=True
    ):
      utils.assert_close(p_comp.grad.cpu(), p_eager.grad.cpu())
    self.assertLen(debugs, 1)
    self.assertNotEmpty(debugs[0].stablehlo_backward_text)
    self.assertIn(
        "stablehlo.optimization_barrier", debugs[0].stablehlo_backward_text[0]
    )

  def test_nested_compile_region_rng_state_advancement(self):
    @torch.compiler.nested_compile_region
    def rng_kernel(x):
      return x + torch.rand_like(x)

    def fn(x):
      return rng_kernel(x), rng_kernel(x)

    x = torch.ones(4, 8, device="tpu")
    torch.manual_seed(1234)
    eager1, eager2 = fn(x)
    eager3, eager4 = fn(x)
    eager_next = torch.rand_like(x)

    nested_compile_region.clear_cache()
    compiled = torch.compile(fn, backend="tpu")
    torch.manual_seed(1234)
    with _patch_inline_subgraph():
      comp1, comp2 = compiled(x)
      self.assertLen(nested_compile_region._NESTED_REGION_COMPILE_CACHE, 1)
      comp3, comp4 = compiled(x)
    comp_next = torch.rand_like(x)

    self.assertFalse(torch.equal(comp1.to("cpu"), comp2.to("cpu")))
    self.assertFalse(torch.equal(comp1.to("cpu"), comp3.to("cpu")))
    self.assertFalse(torch.equal(comp3.to("cpu"), comp4.to("cpu")))
    utils.assert_close(comp1.to("cpu"), eager1.to("cpu"))
    utils.assert_close(comp2.to("cpu"), eager2.to("cpu"))
    utils.assert_close(comp3.to("cpu"), eager3.to("cpu"))
    utils.assert_close(comp4.to("cpu"), eager4.to("cpu"))
    utils.assert_close(comp_next.to("cpu"), eager_next.to("cpu"))

  def test_nested_compile_region_hierarchical_rng(self):
    @torch.compiler.nested_compile_region
    def inner_rng(x):
      return x * 0.5 + torch.rand_like(x)

    @torch.compiler.nested_compile_region
    def outer_rng(x):
      a = inner_rng(x)
      b = torch.rand_like(x)
      c = inner_rng(x)
      return a, b, c

    def fn(x):
      return outer_rng(x), outer_rng(x)

    x = torch.ones(4, 8, device="tpu")
    torch.manual_seed(4321)
    eager_first, eager_second = fn(x)
    eager_after = torch.rand_like(x)

    nested_compile_region.clear_cache()
    compiled = torch.compile(fn, backend="tpu")
    torch.manual_seed(4321)
    with _patch_inline_subgraph():
      comp_first, comp_second = compiled(x)
      self.assertLen(nested_compile_region._NESTED_REGION_COMPILE_CACHE, 2)
    comp_after = torch.rand_like(x)

    e_first_0, e_first_1, e_first_2 = eager_first
    c_first_0, c_first_1, c_first_2 = comp_first
    utils.assert_close(c_first_0.to("cpu"), e_first_0.to("cpu"))
    utils.assert_close(c_first_1.to("cpu"), e_first_1.to("cpu"))
    utils.assert_close(c_first_2.to("cpu"), e_first_2.to("cpu"))

    e_second_0, e_second_1, e_second_2 = eager_second
    c_second_0, c_second_1, c_second_2 = comp_second
    utils.assert_close(c_second_0.to("cpu"), e_second_0.to("cpu"))
    utils.assert_close(c_second_1.to("cpu"), e_second_1.to("cpu"))
    utils.assert_close(c_second_2.to("cpu"), e_second_2.to("cpu"))
    utils.assert_close(comp_after.to("cpu"), eager_after.to("cpu"))

    self.assertFalse(
        torch.equal(comp_first[0].to("cpu"), comp_first[2].to("cpu"))
    )
    self.assertFalse(
        torch.equal(comp_first[1].to("cpu"), comp_second[1].to("cpu"))
    )

  def test_nested_compile_region_explicit_generator(self):
    graph = torch.fx.Graph()
    x_node = graph.placeholder("x")
    gen_node = graph.placeholder("gen")
    rand_node = graph.call_function(
        torch.randn,
        args=((4, 8),),
        kwargs={"generator": gen_node, "device": "tpu", "dtype": torch.float32},
    )
    add_node = graph.call_function(torch.add, args=(x_node, rand_node))
    graph.output((add_node,))
    sub_gm = torch.fx.GraphModule(torch.nn.Module(), graph)

    x = torch.ones(4, 8, device="tpu")
    eager_gen = torch.Generator(device="tpu").manual_seed(9876)
    eager_out1 = x + torch.randn(
        (4, 8), generator=eager_gen, device="tpu", dtype=torch.float32
    )
    eager_out2 = x + torch.randn(
        (4, 8), generator=eager_gen, device="tpu", dtype=torch.float32
    )

    nested_compile_region.clear_cache()
    sub_gen = torch.Generator(device="tpu").manual_seed(9876)
    (out1,) = nested_compile_region.handle_invoke_subgraph(
        sub_gm, "explicit_gen", x, sub_gen
    )
    (out2,) = nested_compile_region.handle_invoke_subgraph(
        sub_gm, "explicit_gen", x, sub_gen
    )
    self.assertLen(nested_compile_region._NESTED_REGION_COMPILE_CACHE, 1)
    utils.assert_close(out1.to("cpu"), eager_out1.to("cpu"))
    utils.assert_close(out2.to("cpu"), eager_out2.to("cpu"))
    self.assertFalse(torch.equal(out1.to("cpu"), out2.to("cpu")))

  def test_nested_compile_region_embedded_constant_cache_reuse(self):
    def make_region(vals):
      @torch.compiler.nested_compile_region
      def add_const(x):
        return x + torch.tensor(vals, device=x.device)

      return add_const

    region_a = make_region((2.0, 3.0))
    region_same = make_region((2.0, 3.0))
    region_diff = make_region((10.0, 20.0))

    def fn1(x):
      return region_a(x * 1.0)

    def fn2(x):
      return region_same(x + 1.0)

    def fn3(x):
      return region_diff(x * 1.0)

    x = torch.tensor([1.0, 4.0], device="tpu")
    nested_compile_region.clear_cache()

    c1 = torch.compile(fn1, backend="tpu", options={"serializable": False})
    c2 = torch.compile(fn2, backend="tpu", options={"serializable": False})
    c3 = torch.compile(fn3, backend="tpu", options={"serializable": False})

    with _patch_inline_subgraph():
      out1 = c1(x).to("cpu")
      self.assertLen(nested_compile_region._NESTED_REGION_COMPILE_CACHE, 1)
      out2 = c2(x).to("cpu")
      self.assertLen(nested_compile_region._NESTED_REGION_COMPILE_CACHE, 1)
      out3 = c3(x).to("cpu")
      self.assertLen(nested_compile_region._NESTED_REGION_COMPILE_CACHE, 2)

    utils.assert_close(out1, torch.tensor([3.0, 7.0]))
    utils.assert_close(out2, torch.tensor([4.0, 8.0]))
    utils.assert_close(out3, torch.tensor([11.0, 24.0]))

  def test_nested_compile_region_empty_outputs(self):
    class EmptySubmod(torch.nn.Module):

      def forward(self, x):
        return ()

    sub_gm = torch.fx.symbolic_trace(EmptySubmod())
    x = torch.tensor([1.0, 2.0, 3.0], device="tpu")

    nested_compile_region.clear_cache()
    self.assertEqual(
        nested_compile_region.handle_invoke_subgraph(sub_gm, "empty_out", x),
        (),
    )
    self.assertLen(nested_compile_region._NESTED_REGION_COMPILE_CACHE, 1)
    entry = next(
        iter(nested_compile_region._NESTED_REGION_COMPILE_CACHE.values())
    )
    self.assertIsNone(entry.module)

    self.assertEqual(
        nested_compile_region.handle_invoke_subgraph(sub_gm, "empty_out", x),
        (),
    )
    self.assertLen(nested_compile_region._NESTED_REGION_COMPILE_CACHE, 1)

  def test_nested_compile_region_cache_key_length_prefix_boundary(self):
    graph_a = torch.fx.Graph()
    x_a = graph_a.placeholder("x")
    graph_a.output((x_a,))
    gm_a = torch.fx.GraphModule(torch.nn.Module(), graph_a)
    gm_a._code = "c"

    graph_b = torch.fx.Graph()
    x_b = graph_b.placeholder("x")
    graph_b.output((x_b,))
    gm_b = torch.fx.GraphModule(torch.nn.Module(), graph_b)
    gm_b._code = "bc"

    flat_bound, spec = pytree.tree_flatten(
        [torch.ones(2, device="tpu", dtype=torch.float32)]
    )
    key_a = nested_compile_region._compute_cache_key(
        gm_a, "ab", flat_bound, spec
    )
    key_b = nested_compile_region._compute_cache_key(
        gm_b, "a", flat_bound, spec
    )
    self.assertNotEqual(key_a, key_b)

  def test_nested_compile_region_get_default_generator_device_index(self):
    gen0 = torch.Generator(device="cpu")
    gen1 = torch.Generator(device="cpu")
    with (
        mock.patch.object(
            torch.accelerator,
            "current_accelerator",
            return_value=torch.device("tpu", 1),
        ),
        mock.patch.object(
            torch.tpu,
            "default_generators",
            (gen0, gen1),
        ),
    ):
      gen, idx = nested_compile_region._get_default_generator()
    self.assertIs(gen, gen1)
    self.assertEqual(idx, 1)

  def test_nested_compile_region_hierarchical_inner_region_cache_key(self):
    def make_outer(scale: float):
      @torch.compiler.nested_compile_region
      def inner_region(x):
        return x * scale

      @torch.compiler.nested_compile_region
      def outer_region(x):
        return inner_region(x) + 1.0

      def model_fn(x):
        return outer_region(x)

      return model_fn

    x = torch.tensor([1.0, 2.0, 3.0], device="tpu")
    nested_compile_region.clear_cache()

    c1 = torch.compile(
        make_outer(2.0), backend="tpu", options={"serializable": False}
    )
    c2 = torch.compile(
        make_outer(5.0), backend="tpu", options={"serializable": False}
    )

    with _patch_inline_subgraph():
      out1 = c1(x).to("cpu")
      self.assertLen(nested_compile_region._NESTED_REGION_COMPILE_CACHE, 2)
      out2 = c2(x).to("cpu")
      self.assertLen(nested_compile_region._NESTED_REGION_COMPILE_CACHE, 4)

    utils.assert_close(out1, torch.tensor([3.0, 5.0, 7.0]))
    utils.assert_close(out2, torch.tensor([6.0, 11.0, 16.0]))

  def test_nested_compile_region_pinned_host_placeholder_cache_key(self):
    def identity(x):
      return x

    sub_gm = torch.fx.symbolic_trace(identity)
    device_ph = tpu_torch_compile.placeholder(
        [4], torch.float32, False, is_pinned_host=False
    )
    pinned_ph = tpu_torch_compile.placeholder(
        [4], torch.float32, False, is_pinned_host=True
    )

    nested_compile_region.clear_cache()
    try:
      with execution_mode.set_eager_mode(
          execution_mode.EagerMode._INTERNAL_COMPILE_FX_GRAPH
      ):
        _ = nested_compile_region.handle_invoke_subgraph(
            sub_gm, "pinned_test", device_ph
        )
        self.assertLen(nested_compile_region._NESTED_REGION_COMPILE_CACHE, 1)
        _ = nested_compile_region.handle_invoke_subgraph(
            sub_gm, "pinned_test", pinned_ph
        )
        self.assertLen(nested_compile_region._NESTED_REGION_COMPILE_CACHE, 2)
    finally:
      tpu_torch_compile.clear_export_mode_default_device_generators()

  def test_nested_compile_region_explicit_and_implicit_generators(self):
    graph = torch.fx.Graph()
    x_node = graph.placeholder("x")
    gen_node = graph.placeholder("gen")
    explicit_rand = graph.call_function(
        torch.randn,
        args=((4, 8),),
        kwargs={"generator": gen_node, "device": "tpu", "dtype": torch.float32},
    )
    implicit_rand = graph.call_function(
        torch.randn,
        args=((4, 8),),
        kwargs={"device": "tpu", "dtype": torch.float32},
    )
    sum_rand = graph.call_function(
        torch.add, args=(explicit_rand, implicit_rand)
    )
    out_node = graph.call_function(torch.add, args=(x_node, sum_rand))
    graph.output((out_node,))
    sub_gm = torch.fx.GraphModule(torch.nn.Module(), graph)

    x = torch.ones(4, 8, device="tpu")
    torch.manual_seed(5555)
    eager_gen = torch.Generator(device="tpu").manual_seed(7777)
    eager_out = (
        x
        + torch.randn(
            (4, 8), generator=eager_gen, device="tpu", dtype=torch.float32
        )
        + torch.randn((4, 8), device="tpu", dtype=torch.float32)
    )
    eager_next_explicit = torch.randn(
        (4, 8), generator=eager_gen, device="tpu", dtype=torch.float32
    )
    eager_next_default = torch.randn((4, 8), device="tpu", dtype=torch.float32)

    nested_compile_region.clear_cache()
    torch.manual_seed(5555)
    sub_gen = torch.Generator(device="tpu").manual_seed(7777)
    (out,) = nested_compile_region.handle_invoke_subgraph(
        sub_gm, "mixed_gen", x, sub_gen
    )
    comp_next_explicit = torch.randn(
        (4, 8), generator=sub_gen, device="tpu", dtype=torch.float32
    )
    comp_next_default = torch.randn((4, 8), device="tpu", dtype=torch.float32)
    utils.assert_close(out.to("cpu"), eager_out.to("cpu"))
    utils.assert_close(
        comp_next_explicit.to("cpu"), eager_next_explicit.to("cpu")
    )
    utils.assert_close(
        comp_next_default.to("cpu"), eager_next_default.to("cpu")
    )

    # Also verify passing the default generator explicitly while the region uses
    # implicit RNG succeeds both on cache miss and cache hit.
    nested_compile_region.clear_cache()
    default_gen = torch.tpu.default_generators[0]
    (out_def1,) = nested_compile_region.handle_invoke_subgraph(
        sub_gm, "mixed_default_gen", x, default_gen
    )
    (out_def2,) = nested_compile_region.handle_invoke_subgraph(
        sub_gm, "mixed_default_gen", x, default_gen
    )
    self.assertEqual(out_def1.shape, (4, 8))
    self.assertEqual(out_def2.shape, (4, 8))

  def _make_gen_submod(
      self, num_gens: int, *, with_implicit: bool
  ) -> torch.fx.GraphModule:
    graph = torch.fx.Graph()
    kw = {"device": "tpu", "dtype": torch.float32}
    outs = [
        graph.call_function(
            torch.randn,
            args=((4, 8),),
            kwargs={"generator": graph.placeholder(f"gen_{i}"), **kw},
        )
        for i in range(num_gens)
    ]
    if with_implicit:
      outs.append(graph.call_function(torch.randn, args=((4, 8),), kwargs=kw))
    graph.output(tuple(outs))
    return torch.fx.GraphModule(torch.nn.Module(), graph)

  def _assert_gen_region_parity(
      self,
      call_specs: Sequence[Sequence[int | None]],
      with_implicit: bool,
      expected_cache_len: int,
  ) -> None:
    sub_gm = self._make_gen_submod(
        len(call_specs[0]), with_implicit=with_implicit
    )
    default_gen = torch.tpu.default_generators[0]

    def draw(gen=None):
      return torch.randn(
          (4, 8), generator=gen, device="tpu", dtype=torch.float32
      )

    def run_sequence(use_subgraph: bool):
      torch.manual_seed(1111)
      gens = [
          torch.Generator(device="tpu").manual_seed(s) for s in (2222, 3333)
      ]
      outputs = []
      for spec in call_specs:
        call_gens = [default_gen if i is None else gens[i] for i in spec]
        if use_subgraph:
          res = nested_compile_region.handle_invoke_subgraph(
              sub_gm, "gen_test", *call_gens
          )
        else:
          res = [draw(g) for g in call_gens]
          if with_implicit:
            res.append(draw())
        outputs.extend(t.to("cpu") for t in res)
      outputs.extend(draw(g).to("cpu") for g in gens)
      outputs.append(draw().to("cpu"))
      return outputs

    expected = run_sequence(use_subgraph=False)
    nested_compile_region.clear_cache()
    actual = run_sequence(use_subgraph=True)
    self.assertLen(
        nested_compile_region._NESTED_REGION_COMPILE_CACHE, expected_cache_len
    )
    for got, exp in zip(actual, expected, strict=True):
      utils.assert_close(got, exp)

  def test_nested_compile_region_generator_cache_key(self):
    cases = (
        ("explicit_then_default", ((0,), (None,)), True, 2),
        ("default_then_explicit", ((None,), (0,)), True, 2),
        ("distinct_explicit_reuse", ((0,), (1,)), True, 1),
        ("distinct_then_aliased", ((0, 1), (0, 0)), False, 2),
        ("aliased_then_distinct", ((0, 0), (0, 1)), False, 2),
        ("aliased_explicit_and_default", ((0, 0), (None, None)), True, 2),
    )
    for name, call_specs, with_implicit, expected_cache_len in cases:
      with self.subTest(name):
        self._assert_gen_region_parity(
            call_specs, with_implicit, expected_cache_len
        )

    # Inside an outer export context, default vs. non-default export generators
    # produce distinct cache entries with matching implicit-default flags.
    sub_gm = self._make_gen_submod(1, with_implicit=True)
    non_default = torch.Generator(device="tpu").manual_seed(2222)
    nested_compile_region.clear_cache()
    try:
      with execution_mode.set_eager_mode(
          execution_mode.EagerMode._INTERNAL_COMPILE_FX_GRAPH
      ):
        exp_def = torch.tpu.default_generators[0]
        exp_g = tpu_torch_compile.make_export_mode_device_generator(non_default)
        for gen in (exp_def, exp_g):
          _ = nested_compile_region.handle_invoke_subgraph(
              sub_gm, "outer_export", gen
          )
    finally:
      tpu_torch_compile.clear_export_mode_default_device_generators()
    entries = nested_compile_region._NESTED_REGION_COMPILE_CACHE.values()
    self.assertEqual(
        [e.updates_default_generator_state for e in entries], [False, True]
    )

    # Distinguish which earlier generator an alias refers to (not just bool).
    g1, g2 = torch.Generator(device="tpu"), torch.Generator(device="tpu")
    empty_gm = torch.fx.GraphModule(torch.nn.Module(), torch.fx.Graph())
    self.assertNotEqual(
        nested_compile_region._compute_cache_key(
            empty_gm, "three_gen", *pytree.tree_flatten([g1, g2, g1])
        ),
        nested_compile_region._compute_cache_key(
            empty_gm, "three_gen", *pytree.tree_flatten([g1, g2, g2])
        ),
    )

  def test_fx_graph_generates_more_than_one_graph_to_compile(self):
    # The if case trigger a graph break, so tpu_backend will generate two graphs
    # to compile.
    def func(a, b):
      x = a / (torch.abs(a) + 1)
      if b.sum() < 0:
        b = b * -1
      return x * b

    inputs_val = [
        torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5]),
        torch.tensor([0.4, 0.5, 0.6, 0.7, 0.6]),
    ]

    v = self._run_and_compare(func, inputs_val)

    # This test has a graph break, so we are expecting two graphs in the cache.
    self.assertLen(v, 2)

    # debug mode enabled so expect graphs to be set and in plaintext
    self.assertIn("torch.ops.aten.abs", v[0].post_autograd_fx_forward_code[0])
    self.assertIn("stablehlo.abs", v[0].stablehlo_forward_text[0])
    self.assertNotEqual(
        v[0].post_autograd_fx_forward_code[0],
        v[1].post_autograd_fx_forward_code[0],
    )
    self.assertNotEqual(
        v[0].stablehlo_forward_text[0], v[1].stablehlo_forward_text[0]
    )

  @_requires_compile_name_support
  def test_hlo_naming_with_custom_name(self):
    def func(a, b):
      return (a * b).sum()

    a = torch.tensor([1.0, 2.0, 3.0], device="tpu", requires_grad=True)
    b = torch.tensor([4.0, 5.0, 6.0], device="tpu", requires_grad=True)
    debugs: list[compile_lib.TpuCompileDebug] = []
    compiled = torch.compile(
        func,
        backend="tpu",
        name="custom_name",
        options={"serializable": False, "debug_callback": debugs.append},
    )
    out = compiled(a, b)
    out.backward()
    self.assertLen(debugs, 1)
    self.assertNotEmpty(debugs[0].stablehlo_forward_text)
    self.assertNotEmpty(debugs[0].stablehlo_backward_text)
    self.assertRegex(
        debugs[0].stablehlo_forward_text[0],
        r"module\s+@custom_name_split\d+_fwd",
    )
    self.assertRegex(
        debugs[0].stablehlo_backward_text[0],
        r"module\s+@custom_name_split\d+_bwd",
    )

  def test_hlo_naming_ignores_name_in_options(self):
    """`name` is only accepted via torch.compile(name=...), not options."""

    def func(a, b):
      return (a * b).sum()

    a = torch.tensor([1.0, 2.0, 3.0], device="tpu")
    b = torch.tensor([4.0, 5.0, 6.0], device="tpu")
    debugs: list[compile_lib.TpuCompileDebug] = []
    compiled = torch.compile(
        func,
        backend="tpu",
        options={
            "name": "should_be_ignored",
            "serializable": False,
            "debug_callback": debugs.append,
        },
    )
    out = compiled(a, b)
    self.assertEqual(out.item(), 32.0)
    self.assertLen(debugs, 1)
    self.assertNotRegex(
        debugs[0].stablehlo_forward_text[0], r"should_be_ignored"
    )
    self.assertRegex(
        debugs[0].stablehlo_forward_text[0],
        r"module\s+@small_graph_test_L\d+_split\d+_fwd",
    )

  def test_compiled_backward_uses_boxed_calling_convention(self):
    # AOT Autograd wraps the compiled backward in `torch._dynamo.disable` and
    # warns when it has to fall back to calling it with unboxed arguments.
    def func(a, b):
      return (a * b).sum()

    a = torch.tensor([1.0, 2.0, 3.0], device="tpu", requires_grad=True)
    b = torch.tensor([4.0, 5.0, 6.0], device="tpu", requires_grad=True)
    compiled = torch.compile(
        func, backend="tpu", options={"serializable": False}
    )
    with warnings.catch_warnings(record=True) as caught:
      warnings.simplefilter("always")
      compiled(a, b).backward()

    self.assertEmpty([w for w in caught if "boxed arguments" in str(w.message)])
    utils.assert_close(a.grad.cpu(), b.detach().cpu())
    utils.assert_close(b.grad.cpu(), a.detach().cpu())

  @_requires_compile_name_support
  def test_hlo_naming_with_graph_break_custom_name(self):
    def func(a, b):
      x = a / (torch.abs(a) + 1)
      if b.sum() < 0:
        b = b * -1
      return x * b

    inputs_val = [
        torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5], device="tpu"),
        torch.tensor([0.4, 0.5, 0.6, 0.7, 0.6], device="tpu"),
    ]

    debugs: list[compile_lib.TpuCompileDebug] = []
    compiled = torch.compile(
        func,
        backend="tpu",
        name="gb_test",
        options={"serializable": False, "debug_callback": debugs.append},
    )
    _ = compiled(*inputs_val)
    self.assertLen(debugs, 2)
    self.assertRegex(
        debugs[0].stablehlo_forward_text[0], r"module\s+@gb_test_split\d+_fwd"
    )
    self.assertRegex(
        debugs[1].stablehlo_forward_text[0], r"module\s+@gb_test_split\d+_fwd"
    )

  def test_default_behavior_without_name(self):
    def func(a, b):
      return (a * b).sum()

    inputs_val = [
        torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5], device="tpu"),
        torch.tensor([0.4, 0.5, 0.6, 0.7, 0.6], device="tpu"),
    ]
    # Without name in options, standard compilation runs normally
    v = self._run_and_compare(func, inputs_val)
    self.assertLen(v, 1)

  # (raw_name, expected sanitized MLIR symbol) pairs shared by the sanitization
  # tests below.
  _SANITIZATION_CASES = [
      # Special symbols, punctuation, brackets, operators, spaces
      (
          "my-model.name/layer:0[linear] (v1) + #tag",
          "my_model_name_layer_0_linear___v1_____tag",
      ),
      # Quotes and slashes
      (
          r"model\"name'with\slashes",
          "model__name_with_slashes",
      ),
      # Only invalid/special characters
      ("!@#$%^&*()-+=~`{}[]|:;'<>,.?/ ", "_" * 30),
      # Unicode, non-ASCII and emojis
      ("модель_🚀_test_123", "_________test_123"),
      # Whitespace including tabs and newlines
      ("  model\twith\nspaces  ", "__model_with_spaces__"),
      # Purely numeric with symbols (MLIR quotes identifiers starting with digits)
      ("123.456-789", "123_456_789"),
  ]

  def test_sanitize_module_name(self):
    """Tests that invalid characters are replaced with underscores."""
    for raw_name, expected_clean in self._SANITIZATION_CASES:
      with self.subTest(raw_name=raw_name):
        self.assertEqual(
            _backend._sanitize_module_name(raw_name), expected_clean
        )

  @_requires_compile_name_support
  def test_hlo_naming_sanitization_pressure_test(self):
    """Tests that invalid characters in custom names do not cause crashes."""

    def func(a, b):
      return (a * b).sum()

    for raw_name, expected_clean in self._SANITIZATION_CASES:
      with self.subTest(raw_name=raw_name):
        a = torch.tensor([1.0, 2.0, 3.0], device="tpu", requires_grad=True)
        b = torch.tensor([4.0, 5.0, 6.0], device="tpu", requires_grad=True)
        debugs: list[compile_lib.TpuCompileDebug] = []
        compiled = torch.compile(
            func,
            backend="tpu",
            name=raw_name,
            options={"serializable": False, "debug_callback": debugs.append},
        )
        out = compiled(a, b)
        out.backward()
        self.assertEqual(out.item(), 32.0)
        self.assertLen(debugs, 1)
        self.assertNotEmpty(debugs[0].stablehlo_forward_text)
        self.assertNotEmpty(debugs[0].stablehlo_backward_text)
        self.assertRegex(
            debugs[0].stablehlo_forward_text[0],
            rf'module\s+@"?{re.escape(expected_clean)}_split\d+_fwd',
        )
        self.assertRegex(
            debugs[0].stablehlo_backward_text[0],
            rf'module\s+@"?{re.escape(expected_clean)}_split\d+_bwd',
        )

  @_requires_compile_name_support
  def test_hlo_naming_with_empty_name(self):
    """Tests that an empty name falls back to default module naming."""

    def func(a, b):
      return (a * b).sum()

    a = torch.tensor([1.0, 2.0, 3.0], device="tpu")
    b = torch.tensor([4.0, 5.0, 6.0], device="tpu")
    debugs: list[compile_lib.TpuCompileDebug] = []
    compiled = torch.compile(
        func,
        backend="tpu",
        name="",
        options={"serializable": False, "debug_callback": debugs.append},
    )
    out = compiled(a, b)
    self.assertEqual(out.item(), 32.0)
    self.assertLen(debugs, 1)
    self.assertNotEmpty(debugs[0].stablehlo_forward_text)
    self.assertRegex(
        debugs[0].stablehlo_forward_text[0],
        r"module\s+@small_graph_test_L\d+_split\d+_fwd",
    )

  def test_hlo_naming_default_without_options(self):
    """Tests default module naming when no custom name or options are provided."""

    def func(a, b):
      return (a * b).sum()

    a = torch.tensor([1.0, 2.0, 3.0], device="tpu", requires_grad=True)
    b = torch.tensor([4.0, 5.0, 6.0], device="tpu", requires_grad=True)
    debugs: list[compile_lib.TpuCompileDebug] = []
    compiled = torch.compile(
        func,
        backend="tpu",
        options={"serializable": False, "debug_callback": debugs.append},
    )
    out = compiled(a, b)
    out.backward()
    self.assertLen(debugs, 1)
    self.assertNotEmpty(debugs[0].stablehlo_forward_text)
    self.assertNotEmpty(debugs[0].stablehlo_backward_text)
    self.assertRegex(
        debugs[0].stablehlo_forward_text[0],
        r"module\s+@small_graph_test_L\d+_split\d+_fwd",
    )
    self.assertRegex(
        debugs[0].stablehlo_backward_text[0],
        r"module\s+@small_graph_test_L\d+_split\d+_bwd",
    )

  def test_hlo_naming_default_with_graph_break(self):
    """Tests default module naming when a graph break occurs."""

    def func(a, b):
      x = a / (torch.abs(a) + 1)
      if b.sum() < 0:
        b = b * -1
      return x * b

    inputs_val = [
        torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5], device="tpu"),
        torch.tensor([0.4, 0.5, 0.6, 0.7, 0.6], device="tpu"),
    ]

    debugs: list[compile_lib.TpuCompileDebug] = []
    compiled = torch.compile(
        func,
        backend="tpu",
        options={"serializable": False, "debug_callback": debugs.append},
    )
    _ = compiled(*inputs_val)
    self.assertLen(debugs, 2)
    self.assertRegex(
        debugs[0].stablehlo_forward_text[0],
        r"module\s+@small_graph_test_L\d+_split\d+_fwd",
    )
    self.assertRegex(
        debugs[1].stablehlo_forward_text[0],
        r"module\s+@small_graph_test_L\d+_split\d+_fwd",
    )

  def test_hlo_naming_default_fallback_on_exception(self):
    """Tests that an exception during stack trace inspection safely falls back to 'module'."""

    class BrokenGraph:

      @property
      def nodes(self):
        raise RuntimeError("Simulated node traversal failure")

    bad_gm = types.SimpleNamespace(graph=BrokenGraph())
    self.assertEqual(_backend._infer_default_base_name(bad_gm), "module")

  def test_data_dependent_dynamic_op(self):
    """Test that a dynamo will break on data dependent ops.

    TorchTPU does not support data dependent ops, so we rely on dynamo falling
    back to eager executaion for these ops. This test to use torch_tpu once we
    have support for bincount.
    """

    def func(a, b):
      x = a + b
      y = torch.bincount(x)
      z = y.sum()
      return z

    inputs_val = [
        torch.tensor([1, 2, 3, 4, 5]),
        torch.tensor([6, 7, 8, 9, 10]),
    ]

    # Check if dynamo breaks on data dependent ops:
    compiled = torch.compile(func, backend="aot_eager")
    exp = torch._dynamo.explain(compiled)(*inputs_val)
    self.assertEqual(exp.graph_count, 2)
    self.assertNotIn("bincount", str(exp.graphs[0]))
    self.assertNotIn("bincount", str(exp.graphs[1]))

    # Execute a function with data dep op
    self._run_and_compare(func, inputs_val)

  def test_multi_output_aten_op(self):
    func = torch.ops.aten.native_batch_norm

    x = torch.ones(5, 5, 5)
    weight = torch.ones(5)
    bias = torch.ones(5)
    running_mean = torch.ones(5)
    running_var = torch.ones(5)
    training = True
    momentum = 0.5
    eps = 0.6
    inputs_val = [
        x,
        weight,
        bias,
        running_mean,
        running_var,
        training,
        momentum,
        eps,
    ]

    self._run_and_compare(func, inputs_val)

  def test_input_has_view(self):
    """Tests that we can handle input tensors that are view ops."""

    def simple(x):
      a = 0.3 * x
      return a

    device = torch.device("tpu")
    input_1 = torch.arange(2, device=device).view(1, 2)

    compiled = torch.compile(
        simple,
        dynamic=False,
        backend="tpu",
        options={"serializable": False},
    )
    actual = compiled(input_1).cpu()
    expected = torch.tensor([[0.0, 0.3]], device="cpu")
    utils.assert_close(actual, expected)

  def test_zero_sized_tensor_in_body(self):
    def func(a):
      zero_sized = a[..., 2:]
      b = a + a
      return (zero_sized, b)

    inputs = [torch.ones(1, 1, 2)]

    self._run_and_compare(func, inputs)

  def test_zero_sized_slice_input(self):
    def func(a, b):
      c = b.view((2, 0))
      d = a + a
      return (c, d)

    a = torch.ones(1, 1, 2)
    zero_sized = a[..., 2:]
    inputs = [a, zero_sized]

    self._run_and_compare(func, inputs)

  def test_zero_sized_inputs(self):
    def func(x, y):
      return x.mm(y)

    inputs = [
        torch.ones(5, 0),
        torch.ones(0, 10),
    ]
    self._run_and_compare(func, inputs)

  def test_empty_size_zero_tensor(self):
    """Test that we can handle empty size zero tensor."""

    def func(x):
      return torch.acos(x)

    inputs = [
        torch.empty(0).reshape(0, 1, 3),
    ]
    self._run_and_compare(func, inputs)

  @absltest.skip("Need to fix TPU pass error.")
  def test_addcdiv_c64(self):
    # TPU error: Unsupported CVT X64 expansion from c64[] to c128[]
    def func(arg0_1, arg1_1, arg2_1):
      div = torch.ops.aten.div.Tensor(arg1_1, arg2_1)
      mul = torch.ops.aten.mul.Tensor(div, 3.14)
      add = torch.ops.aten.add.Tensor(arg0_1, mul)
      return (add,)

    inputs = [
        torch.tensor(
            1.0,
            dtype=torch.complex64,
            device=torch.device("tpu"),
        ),
        torch.tensor(
            1.0,
            dtype=torch.complex64,
            device=torch.device("tpu"),
        ),
        torch.tensor(
            1.0,
            dtype=torch.complex64,
            device=torch.device("tpu"),
        ),
    ]
    self._run_and_compare(func, inputs)

  def test_mixed_eager_compiled_mode(self):
    def func(x, y):
      a = 0.3 * x
      b = a + 0.5 * y
      c = torch.ones_like(x) + b
      return c

    # inputs on CPU
    x_cpu = (
        torch.arange(start=1, end=6, dtype=torch.float32, device="cpu") * 0.1
    )
    y_cpu = (
        torch.arange(start=6, end=11, dtype=torch.float32, device="cpu") * 0.1
    )
    cpu_eager_result = func(x_cpu, y_cpu)

    # inputs have deferred ops
    x_tpu = (
        torch.arange(
            start=1,
            end=6,
            dtype=torch.float32,
            device=torch.device("tpu"),
        )
        * 0.1
    )
    y_tpu = (
        torch.arange(
            start=6,
            end=11,
            dtype=torch.float32,
            device=torch.device("tpu"),
        )
        * 0.1
    )
    # Eager mode runs as normal
    tpu_eager_result = func(x_tpu, y_tpu)
    utils.assert_close(tpu_eager_result.to("cpu"), cpu_eager_result)

    # Compiled mode will compile only the part after the inputs_val
    debugs = []
    compiled = torch.compile(
        func,
        backend="tpu",
        options={"serializable": False, "debug_callback": debugs.append},
    )
    compiled_result = compiled(x_tpu, y_tpu)
    utils.assert_close(compiled_result.to("cpu"), cpu_eager_result)

    # Rerunning with a non-deferred input will not trigger a recompile
    input_nondeferred = [
        torch.tensor(
            [0.1, 0.2, 0.3, 0.4, 0.5],
            dtype=torch.float32,
            device=torch.device("tpu"),
        ),
        torch.tensor(
            [0.6, 0.7, 0.8, 0.9, 1.0],
            dtype=torch.float32,
            device=torch.device("tpu"),
        ),
    ]
    reexecuted_result = compiled(*input_nondeferred)
    utils.assert_close(reexecuted_result.to("cpu"), cpu_eager_result)
    self.assertLen(debugs, 1)
    self.assertIn(
        "torch.ops.aten.ones_like",
        debugs[0].post_autograd_fx_forward_code[0],
    )
    self.assertIn("stablehlo.multiply", debugs[0].stablehlo_forward_text[0])

  def test_embedded_non_scalar_tensor(self):
    def simple(x):
      return torch.tensor([1, 2, 3, 4, 5], device=x.device) + x

    x = torch.tensor([1, 2, 3, 4, 5], device=torch.device("tpu"))
    self._run_and_compare(simple, [x], serializable=False)

  def test_embedded_scalar_tensor_constants(self):
    # Need to explicitly specify device to get eager eval result
    def where_const(x):
      return torch.where(
          x,
          torch.tensor(1.0, device=x.device),
          torch.tensor(2, device=x.device),
      )

    args = [torch.tensor([False, True], dtype=torch.bool)]
    self._run_and_compare(where_const, args)

  def test_inplace_updates(self):
    # Inplace updates generates a graph with no result tensors.
    # Before we add support to that case, this will fail.
    def inplace_add(x, y):
      x.add_(y)
      z = y + 1.0
      return z

    args = [torch.tensor([4.0, 5.0]), torch.tensor([10.0, 11.0])]
    args_tpu = _backend.to_device(args, torch.device("tpu"))
    compiled = torch.compile(
        inplace_add,
        backend="tpu",
        options={"serializable": False},
    )
    result_tpu = compiled(*args_tpu).to("cpu")
    utils.assert_close(result_tpu, torch.tensor([11.0, 12.0]))
    x_tpu_cpu = args_tpu[0].to("cpu")
    utils.assert_close(x_tpu_cpu, torch.tensor([14.0, 16.0]))

  def test_embedded_empty_constants(self):
    """Test that we can handle embedded zero-sized tensor constants."""

    def where_const(x):
      return torch.where(
          x,
          torch.tensor([], device=x.device),
          torch.tensor([], device=x.device),
      )

    args = [torch.tensor([], dtype=torch.bool).reshape(0, 1)]
    self._run_and_compare(where_const, args)

  def test_module_with_integer_input(self):
    """Test that TpuBackend handles integer inputs."""

    class ScaleModule(torch.nn.Module):

      def forward(self, x: torch.Tensor, scale: int) -> torch.Tensor:
        return x * scale

    model = ScaleModule()
    x = torch.randn(4, 8)
    scale = 3

    x_tpu = x.to(torch.device("tpu"))
    compiled = torch.compile(
        model,
        backend="tpu",
        options={"serializable": False},
    )
    result_tpu = compiled(x_tpu, scale).cpu()

    utils.assert_close(result_tpu, x * scale)

  def test_input_baked_into_graph(self):
    """Test that input are baked into the graph.

    In this example, both `i` and `device` are baked in the graph module,
    effectively generating a graph with no inputs.
    """

    def func_with_int_put(i: int, device):
      value_range = torch.arange(0, 9, device=device)
      return value_range[i]

    compiled = torch.compile(
        func_with_int_put,
        backend="tpu",
        options={"serializable": False},
    )
    result_tpu = compiled(3, torch.device("tpu")).to("cpu")
    self.assertEqual(result_tpu, 3)

  def test_compiled_executable_is_picklable(self):
    """Test that TpuBackend's compiled output can be pickled and unpickled.

    This is required for vLLM's compilation caching which serialize compiled
    functions to disk.
    """

    class SimpleModel(torch.nn.Module):

      def forward(self, x):
        return (x * 3 + 1,)

    model = SimpleModel().to(torch.device("tpu"))
    x = torch.randn(4, 8).to(torch.device("tpu"))

    compiler_instance = compiler.StaticCompiler()
    gm = torch.fx.symbolic_trace(model)
    # Get the raw executable
    compiled_fn = compiler_instance(gm, [x])

    # Run before pickle
    result_before = compiled_fn([x])
    utils.assert_close(result_before[0].cpu(), x * 3 + 1)

    # Pickle roundtrip
    data = pickle.dumps(compiled_fn)
    restored = pickle.loads(data)

    result = restored([x])
    utils.assert_close(result[0].cpu(), x * 3 + 1)

  def test_executable_boxed_calling_convention(self):
    """Test that _TorchTpuCompiledExecutable uses boxed calling convention."""

    def add_mul(x, y):
      return x + y, x * y

    x = torch.randn(4, 4).to(torch.device("tpu"))
    y = torch.randn(4, 4).to(torch.device("tpu"))

    gm = torch.fx.symbolic_trace(add_mul)
    executable = compiler.StaticCompiler()(gm, [x, y])

    expected_sum = (x + y).cpu()
    expected_prod = (x * y).cpu()

    result = executable([x, y])
    utils.assert_close(result[0].cpu(), expected_sum)
    utils.assert_close(result[1].cpu(), expected_prod)

  def test_executable_boxed_single_input(self):
    """Test boxed calling convention with a single tensor input."""

    class ScaleModel(torch.nn.Module):

      def forward(self, x):
        return (x * 3 + 1,)

    model = ScaleModel().to(torch.device("tpu"))
    x = torch.randn(4, 8).to(torch.device("tpu"))
    expected = (x * 3 + 1).cpu()

    gm = torch.fx.symbolic_trace(model)
    executable = compiler.StaticCompiler()(gm, [x])

    result = executable([x])
    utils.assert_close(result[0].cpu(), expected)

  def test_input_is_view(self):
    """Test that compile works even when an argument is a view."""

    def expects_transposed_input(x):
      # If x is in a transposed state, this will be valid; it will transpose
      # back to a contiguous layout, and the flattening view() will be valid.
      # But if x is in a contiguous layout, then the transpose will cause it to
      # be non-contiguous, and the flattening view() will fail.
      return x.t().view(-1)

    compiled = torch.compile(
        expects_transposed_input,
        backend="tpu",
        options={"serializable": False},
    )

    x = torch.arange(6).reshape(2, 3).to(torch.device("tpu"))
    x_t = x.t()

    result = compiled(x_t)
    expected = torch.arange(6, device="cpu")
    utils.assert_close(actual=result.cpu(), expected=expected)

  def test_output_is_non_overlapping_view(self):
    """Test that compile works even when an output is a non-overlapping view."""

    def returns_non_overlapping_output(x):
      # Returns every odd-offset element of the input.
      return x.view(-1, 2).t()[1]

    compiled = torch.compile(
        returns_non_overlapping_output,
        backend="tpu",
        options={"serializable": False},
    )

    x = torch.arange(6).to(torch.device("tpu"))

    result = compiled(x)
    # Logical values: torch.tensor([1, 3, 5])
    # Physical values: [0, 1, 2, 3, 4, 5]
    expected = torch.arange(6, device="cpu").view(-1, 2).t()[1]

    # The layout on-device should be the same as the expected layout on CPU.
    self.assertEqual(result.dtype, expected.dtype)
    self.assertEqual(result.shape, expected.shape)
    self.assertEqual(result.stride(), expected.stride())
    self.assertEqual(result.storage_offset(), expected.storage_offset())

    # The values should be the same as well.
    utils.assert_close(actual=result.cpu(), expected=expected)

  def test_output_is_broadcast_view(self):
    """Test that compile works even when an output is a broadcast view."""

    def returns_broadcast_output(x):
      return x.expand(2, *x.shape)

    compiled = torch.compile(
        returns_broadcast_output,
        backend="tpu",
        options={"serializable": False},
    )

    x = torch.arange(6).to(torch.device("tpu"))

    result = compiled(x)
    # Logical values: torch.tensor([[0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5]])
    # Physical values: [0, 1, 2, 3, 4, 5]
    expected = torch.arange(6, device="cpu").expand(2, *x.shape)

    # The layout on-device should be the same as the expected layout on CPU.
    self.assertEqual(result.dtype, expected.dtype)
    self.assertEqual(result.shape, expected.shape)
    self.assertEqual(result.stride(), expected.stride())
    self.assertEqual(result.storage_offset(), expected.storage_offset())

    # The values should be the same as well.
    utils.assert_close(actual=result.cpu(), expected=expected)

  def test_output_is_overlapping_view(self):
    """Test that compile works even when an output is an overlapping view."""

    def returns_overlapping_output(x):
      return x.as_strided(size=(2, 4), stride=(1, 1), storage_offset=1)

    compiled = torch.compile(
        returns_overlapping_output,
        backend="tpu",
        options={"serializable": False},
    )

    x = torch.arange(6).to(torch.device("tpu"))

    result = compiled(x)
    # Logical values: torch.tensor([[1, 2, 3, 4], [2, 3, 4, 5]])
    # Physical values: [0, 1, 2, 3, 4, 5]
    expected = torch.arange(6, device="cpu").as_strided(
        size=(2, 4), stride=(1, 1), storage_offset=1
    )

    # The layout on-device should be the same as the expected layout on CPU.
    self.assertEqual(result.dtype, expected.dtype)
    self.assertEqual(result.shape, expected.shape)
    self.assertEqual(result.stride(), expected.stride())
    self.assertEqual(result.storage_offset(), expected.storage_offset())

    # The values should be the same as well.
    utils.assert_close(actual=result.cpu(), expected=expected)

  def test_shared_storage_transpose_inputs(self):
    def fn(a, b):
      return a.matmul(b)

    old_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
      x = torch.randn(32, 32)
      y = x.t()  # Shares storage with x
      self._run_and_compare(fn, [x, y])
    finally:
      torch.set_float32_matmul_precision(old_precision)

  def test_shared_storage_slice_inputs(self):
    def fn(a, b):
      return a + b

    w = torch.randn(100, 32)
    s1 = w[0:50]
    s2 = w[50:100]  # Shares storage with s1
    self._run_and_compare(fn, [s1, s2])

  def test_shared_storage_overlapping_views(self):
    def fn(a, b):
      return a * b

    w = torch.randn(64, 64)
    v1 = w[0:32, 0:32]
    v2 = w[16:48, 16:48]
    self._run_and_compare(fn, [v1, v2])

  def test_different_storage_offsets(self):
    # Reproduction for https://github.com/google-pytorch/torch_tpu/issues/3370
    def scalar_view(offset: int):
      base = torch.arange(129, dtype=torch.int32, device="tpu")
      return base, base[offset]

    def add_self(x):
      return x + x

    compiled_add_self = torch.compile(
        add_self,
        fullgraph=True,
        dynamic=False,
    )

    # Compile and warm up using storage offset 128.
    _, compile_scalar = scalar_view(128)
    self.assertEqual(compile_scalar.storage_offset(), 128)
    warm_output = compiled_add_self(compile_scalar)
    self.assertEqual(warm_output.cpu().item(), 256)

    # Same shape/dtype, but a different storage offset.
    _, runtime_scalar = scalar_view(125)
    self.assertEqual(runtime_scalar.storage_offset(), 125)
    output = compiled_add_self(runtime_scalar)
    self.assertEqual(output.cpu().item(), 250)


class ModuleTest(seed_test_utils.RepeatableTest):

  def setUp(self):
    super().setUp()
    tt_testing.reset_eager_state()

    os.environ["TORCHDYNAMO_VERBOSE"] = "1"
    os.environ["TORCH_LOGS"] = "+dynamo"

  def _run_and_compare(
      self,
      module_class,
      inputs: Sequence[torch.Tensor],
      serializable: bool = False,
  ) -> Sequence[compile_lib.TpuCompileDebug]:
    """Runs module on CPU, TPU eager mode, and TPU compiled mode.

    Args:
      module_class: The module to test.
      inputs: A list of tensor inputs for the function.
      serializable: Controls caching behavior. Use False to force the compiler
        to generate fresh code.

    Returns:
      The list of debug objects captured during compilation.
    """

    m_cpu = module_class()
    cpu_results = m_cpu(*inputs)

    inputs_tpu = _backend.to_device(inputs, torch.device("tpu"))
    # We create a new instance of the module inside a context manager with the
    # tpu device in order for any constants created inside the module's
    # `__init__` method to get allocated on TPU. Without this Dynamo throws a
    # fit.
    with torch.device("tpu"):
      m_tpu = module_class()
    # Load parameters from CPU so that any weights with random values are
    # exactly the same. Also make sure they're placed on the TPU device.
    m_tpu.load_state_dict(m_cpu.state_dict())
    m_tpu.to("tpu")

    debugs: list[compile_lib.TpuCompileDebug] = []
    compiled = torch.compile(
        m_tpu,
        backend="tpu",
        options={
            "serializable": serializable,
            "debug_callback": debugs.append,
        },
    )
    tpu_results = _backend.to_device(compiled(*inputs_tpu), "cpu")

    utils.assert_close(tpu_results, cpu_results, rtol=1e-3, atol=1e-5)
    return debugs

  def test_simple_module_compile(self):
    # The if case trigger a graph break, so tpu_backend will generate two graphs
    # to compile.
    class SimpleModule(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.a = torch.nn.Parameter(torch.zeros(5))
        self.b = torch.nn.Parameter(torch.zeros(5))
        self.c = torch.nn.Parameter(torch.zeros(5))

      def forward(self, x, y):
        out = self.a + 0.8 * self.b + x
        out = out + 0.7 * self.c + y
        return out

    inputs = (
        torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5]),
        torch.tensor([0.4, 0.5, 0.6, 0.7, 0.6]),
    )
    v = self._run_and_compare(SimpleModule, inputs)
    self.assertLen(v, 1)
    self.assertIn("stablehlo.multiply", v[0].stablehlo_forward_text[0])
    self.assertIn("def forward(self,", v[0].post_autograd_fx_forward_code[0])

  def test_module_with_constants(self):
    class ModuleWithConstants(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.const1 = torch.ones(5, 5)
        self.const2 = torch.full([5, 5], 2)

      def forward(self, x):
        return (x + self.const1) * self.const2

    inputs = [torch.arange(25).reshape(5, 5)]
    self._run_and_compare(ModuleWithConstants, inputs)

  def test_module_with_non_tensor_consts(self):
    class ModuleWithNonTensorConsts(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.const1 = torch.ones(5, 5)
        self.some_int = 123

      def forward(self, x):
        return x + self.const1 + self.some_int

    inputs = [torch.arange(25).reshape(5, 5)]
    self._run_and_compare(ModuleWithNonTensorConsts, inputs)

  def test_nested_module_with_constants(self):
    class InnerModuleWithConst(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.inner_const = torch.arange(5).float()

      def forward(self, x):
        return x + self.inner_const

    class OuterModuleWithConst(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.inner = InnerModuleWithConst()
        self.outer_const = torch.ones(5) * 2

      def forward(self, x):
        x = self.inner(x)
        return x * self.outer_const

    inputs = [torch.arange(25).reshape(5, 5)]
    self._run_and_compare(OuterModuleWithConst, inputs)

  def test_module_no_tensor_consts(self):
    class ModuleNoTensorConsts(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.val = 10

      def forward(self, x):
        return x * self.val

    inputs = [torch.arange(25).reshape(5, 5)]
    self._run_and_compare(ModuleNoTensorConsts, inputs)

  def test_module_const_control_flow(self):
    class ModuleConstControlFlow(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.threshold = torch.tensor(0.5)

      def forward(self, x):
        # This causes a graph break, but the constant should still be lifted
        # correctly in the subgraph.
        y = x.mean()
        if y > self.threshold:
          return y * 2
        return y

    inputs = [torch.arange(4, dtype=torch.float32).reshape(2, 2)]
    self._run_and_compare(ModuleConstControlFlow, inputs)

  def test_module_with_buffer(self):
    class ModuleWithBuffer(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.register_buffer("my_buffer", torch.ones(5, 1))

      def forward(self, x):
        return x + self.my_buffer

    inputs = [torch.arange(25).reshape(5, 5)]
    self._run_and_compare(ModuleWithBuffer, inputs)

  def test_adam_optimizer(self):
    class SimpleModel(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(5, 2)

      def forward(self, x):
        return self.linear(x)

    device = torch.device("tpu")
    model = SimpleModel().to(device)
    model.train()

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-1, capturable=True)
    criterion = torch.nn.MSELoss()

    compiled = torch.compile(
        model,
        backend="tpu",
        options={"serializable": False},
    )

    input_tensor = torch.arange(50, dtype=torch.float32, device=device).reshape(
        10, 5
    )
    target = torch.ones(10, 2, device=device)

    optimizer.zero_grad()
    outputs = compiled(input_tensor)
    loss = criterion(outputs, target)
    loss.backward()

    for i, p in enumerate(model.parameters()):
      with self.subTest(name=f"GradientCheck_Param_{i}"):
        self.assertIsNotNone(p.grad, "Gradients should have been computed.")
        self.assertFalse(
            torch.all(p.grad == 0), "Gradients should not be all zeros."
        )

    params_before = [p.detach().clone() for p in model.parameters()]

    optimizer.step()

    for i, (p_before, p_after) in enumerate(
        zip(params_before, model.parameters())
    ):
      with self.subTest(name=f"ParameterUpdateCheck_Param_{i}"):
        # We expect the parameters to be different after the step.
        # allclose returns True if they are within tolerance; we want False.
        self.assertFalse(
            torch.allclose(p_before, p_after, rtol=1e-4, atol=1e-4),
            "Parameters did not change after optimizer.step()",
        )

  def test_geqrf_empty(self):
    # geqrf under torch.compile with empty inputs is not tested in the standard
    # ops_test_compiled target because the GPU golden files lack
    # geqrf samples. This test provides explicit compile-mode coverage for
    # geqrf with empty inputs.
    class GeqrfModule(torch.nn.Module):

      def forward(self, x):
        return torch.geqrf(x)

    for shape in [(4, 0), (0, 4), (0, 0)]:
      with self.subTest(shape=shape):
        inputs = [torch.randn(shape)]
        self._run_and_compare(GeqrfModule, inputs)

  def test_masked_fill_inplace_overflow_tensor_value(self):
    # Tests that masked_fill_ with an overflowing tensor value succeeds in TPU
    # compiled mode.
    #
    # Makes sure TPU implementation for `masked_fill` has similar behavior to
    # GPU when the conversion of `value` into the `self` dtype overflows.

    def fn(self_tensor, mask, val_tensor):
      return self_tensor.masked_fill_(mask, val_tensor)

    compiled_fn = torch.compile(fn, backend="tpu")
    self_tpu = torch.ones(2, 2, dtype=torch.uint8, device=torch.device("tpu"))
    mask_tpu = torch.ones(2, 2, dtype=torch.bool, device=torch.device("tpu"))
    val_tpu = torch.tensor(2**31, dtype=torch.int64, device=torch.device("tpu"))

    # Compiled mode should succeed, even though eager mode errors due to
    # overflow.
    actual = compiled_fn(self_tpu, mask_tpu, val_tpu)
    expected = torch.zeros(2, 2, dtype=torch.uint8)  # (uint8)(2**31) == 0

    utils.assert_close(actual.cpu(), expected)


def _reconstruct_none_tuple(inputs, outputs):
  """Module-level (picklable) reconstruct fn returning the (None,) structure."""
  del inputs, outputs
  return (None,)


class NoOutputGraphTest(seed_test_utils.RepeatableTest):
  """A torch.compile graph with no output tensors runs as a no-op, not an abort.

  ``def f(x): x.sum(); return None`` traces to a graph with a real input but no
  computed output tensors (FX output ``()``). traverse_and_compile requires >=1
  result tensor and used to abort the process ("no result tensors provided");
  the backend now returns a NoOpCompiledArtifact that runs nothing and
  reconstructs the (all-None) output. The same all-None segments arise from
  torch.compile(fullgraph=False) partitioning on TP>1 models, where collectives
  force graph breaks.
  """

  def setUp(self):
    super().setUp()
    tt_testing.reset_eager_state()

  def test_no_output_graph_runs_as_noop(self):
    def f(x):
      x.sum()  # computed but discarded: graph has an input, no output tensor
      return None

    compiled = torch.compile(
        f,
        backend="tpu",
        options={"serializable": False},
        fullgraph=True,
        dynamic=False,
    )
    x = torch.randn(4).to("tpu")
    # Before the fix this aborted the process inside traverse_and_compile.
    self.assertIsNone(compiled(x))


class NoOpCompiledArtifactTest(seed_test_utils.RepeatableTest):
  """The do-nothing callable the backend returns for a no-output graph."""

  def test_call_reconstructs_output(self):
    artifact = NoOpCompiledArtifact(_reconstruct_none_tuple)
    self.assertEqual(artifact([torch.randn(4)]), (None,))

  def test_picklable_for_dynamo_cache(self):
    # CompiledArtifact must pickle for the Dynamo/AOT caching layers; the
    # torch.compile path above cannot observe this directly.
    artifact = NoOpCompiledArtifact(_reconstruct_none_tuple)
    restored = pickle.loads(pickle.dumps(artifact))
    self.assertIsInstance(restored, NoOpCompiledArtifact)
    self.assertEqual(restored([]), (None,))

  def test_boxed_call_survives_dynamo_disable(self):
    # AOT Autograd wraps compiled backward callables in `torch._dynamo.disable`,
    # which only copies instance attributes onto its wrapper function.
    wrapped = torch._dynamo.disable(
        NoOpCompiledArtifact(_reconstruct_none_tuple)
    )
    self.assertTrue(getattr(wrapped, "_boxed_call", False))
    self.assertEqual(wrapped([torch.randn(4)]), (None,))


if __name__ == "__main__":
  absltest.main()
