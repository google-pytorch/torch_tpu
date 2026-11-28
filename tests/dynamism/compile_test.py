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

"""Test demonstrating dynamic execution through torch.compile()."""

from collections.abc import Callable, Sequence
import functools
import itertools
import math
from unittest import mock
from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch._dynamo import testing as dynamo_testing
from torch_tpu._internal import testing as tt_testing
from torch_tpu._internal.compile import _backend
from torch_tpu._internal.utils import test_utils as utils
from tests import seed_test_utils


class CompileTest(seed_test_utils.RepeatableTest):

  def setUp(self):
    super().setUp()
    if not torch.accelerator.is_available():
      self.skipTest("TPU accelerator not available in this test environment.")
    tt_testing.reset_eager_state()
    self.device = torch.accelerator.current_accelerator()

  def call_and_compare(
      self, func, test_inputs, mark_dynamic_tests_info=None
  ) -> list[int]:
    """Runs `func` compiled and eagerly on each input, comparing the results.

    Args:
      func: The function to compile.
      test_inputs: The positional inputs for each call.
      mark_dynamic_tests_info: Per call, per input `(mark_dynamic, dim_infos)`
        with `dim_infos` a list of `(dim, min, max)`.

    Returns:
      The number of graphs compiled by the TPU backend for each call of the
      compiled function.
    """
    if mark_dynamic_tests_info is None:
      mark_dynamic_tests_info = [() for _ in test_inputs]

    compile_counter = dynamo_testing.CompileCounterWithBackend("tpu")
    compiled = torch.compile(func, backend=compile_counter, dynamic=None)
    compilations_per_call = []
    for inputs, per_case_mark_info in zip(test_inputs, mark_dynamic_tests_info):
      inputs = [
          input.to(torch.int32)
          if isinstance(input, torch.Tensor) and input.dtype == torch.int64
          else input
          for input in inputs
      ]
      expected = func(*inputs)
      device_inputs = [input.to(self.device) for input in inputs]
      for input_tensor, input_mark_info in zip(
          device_inputs, per_case_mark_info
      ):
        mark_dynamic, dim_infos = input_mark_info
        if mark_dynamic:
          for dim_info in dim_infos:
            dim, min_val, max_val = dim_info
            torch._dynamo.mark_dynamic(
                input_tensor, dim, min=min_val, max=max_val
            )
      compilations_before = compile_counter.frame_count
      actual = compiled(*device_inputs).to("cpu")
      compilations_per_call.append(
          compile_counter.frame_count - compilations_before
      )
      utils.assert_close(actual, expected)
    return compilations_per_call

  def test_add_simple(self):
    def simple(x):
      return x + 3.0

    test_inputs = [
        (torch.arange(3).reshape(1, 3),),  # static, [1, 3]
        (torch.arange(4).reshape(1, 4),),  # bounded compile, [1, 4(4<=b<=8)]
        (torch.arange(6).reshape(1, 6),),  # no compile, [1, 6]
    ]
    compilations_per_call = self.call_and_compare(simple, test_inputs, None)
    self.assertEqual(compilations_per_call, [1, 1, 0])

  def test_boxed_call_does_not_mutate_caller_list(self):
    def simple(x):
      return x + 3.0

    executables = []
    orig_call = _backend.dynamic_compiler.DynamicCompiler.__call__

    def capture_executable(dc_self, *args, **kwargs):
      exe = orig_call(dc_self, *args, **kwargs)
      executables.append(exe)
      return exe

    with mock.patch.object(
        _backend.dynamic_compiler.DynamicCompiler,
        "__call__",
        autospec=True,
        side_effect=capture_executable,
    ):
      compiled = torch.compile(simple, backend="tpu")
      x = torch.arange(4, dtype=torch.float32, device=self.device).reshape(1, 4)
      torch._dynamo.mark_dynamic(x, 1, min=2, max=8)
      utils.assert_close(compiled(x).to("cpu"), simple(x).to("cpu"))

    self.assertLen(executables, 1)
    dyn_exec = executables[0]
    self.assertTrue(dyn_exec._boxed_call)
    boxed_inputs = [4, x]
    (out,) = dyn_exec(boxed_inputs)
    self.assertLen(boxed_inputs, 2)
    self.assertEqual(boxed_inputs[0], 4)
    self.assertIs(boxed_inputs[1], x)
    utils.assert_close(out.to("cpu"), simple(x).to("cpu"))

  @parameterized.named_parameters(
      ("scan_dim", 0),
      ("non_scan_dim", 1),
  )
  def test_cumsum_dynamic(self, dim: int):
    def scan_fn(x):
      return torch.cumsum(x, dim=dim)

    test_inputs = [
        (torch.randn(8, 17),),
        (torch.randn(4, 17),),
    ]
    mark_dynamic_tests_info = [
        ((True, [(0, 2, 16)]),),
        ((True, [(0, 2, 16)]),),
    ]
    compilations_per_call = self.call_and_compare(
        scan_fn, test_inputs, mark_dynamic_tests_info
    )
    self.assertEqual(compilations_per_call, [1, 0])

  def test_add_multiple_dynamic_inputs(self):
    def simple_add(x, y):
      return x + y

    test_inputs = [
        (
            torch.arange(2).reshape(2, 1),
            torch.arange(2).reshape(2, 1),
        ),  # static, [2, 1]
        (
            torch.arange(4).reshape(4, 1),
            torch.arange(4).reshape(4, 1),
        ),  # bounded compile, [4(4<=b<=8), 1] + [4(4<=b<=8), 1]
        (
            torch.arange(6).reshape(6, 1),
            torch.arange(6).reshape(6, 1),
        ),  # no compile, [6, 1]
    ]
    compilations_per_call = self.call_and_compare(simple_add, test_inputs, None)
    self.assertEqual(compilations_per_call, [1, 1, 0])

  def test_mul(self):
    def simple_mul(x):
      a = 0.3 * x
      return a

    test_inputs = [
        (torch.arange(2).reshape(1, 2),),  # static, [1, 2]
        (torch.arange(4).reshape(1, 4),),  # bounded compile, [1, 4(4<=b<=8)]
        (torch.arange(6).reshape(1, 6),),  # no compile, [1, 6]
    ]
    compilations_per_call = self.call_and_compare(simple_mul, test_inputs, None)
    self.assertEqual(compilations_per_call, [1, 1, 0])

  def test_cat_dim0(self):
    def simple_cat(x):
      return torch.cat([x, x], dim=0)

    test_inputs = [
        (torch.arange(8).reshape(8, 1),),
        (torch.arange(16).reshape(16, 1),),
        (torch.arange(4).reshape(4, 1),),
    ]
    mark_dynamic_tests_info = [
        (
            (True, [(0, 2, 32)]),
        ),  # bounded compile, [8(2<=b<=32), 1] + [8(2<=b<=32), 1] -> [16, 1]
        ((False, []),),  # no compile, [16, 1] + [16, 1] -> [32, 1]
        ((False, []),),  # no compile, [4, 1] + [4, 1] -> [8, 1]
    ]
    compilations_per_call = self.call_and_compare(
        simple_cat, test_inputs, mark_dynamic_tests_info
    )
    self.assertEqual(compilations_per_call, [1, 0, 0])

  def test_cat_dim1(self):
    def simple_cat(x, y):
      a = torch.cat([x, y], dim=1)
      return a

    input_0 = torch.arange(1).reshape(1, 1)
    input_1 = torch.arange(2).reshape(1, 2)
    input_2 = torch.arange(6).reshape(1, 6)
    input_3 = torch.arange(4).reshape(1, 4)

    test_inputs = [
        [input_1, input_0],  # static, [1, 2] + [1, 1] -> [1, 3]
        [
            input_2,
            input_0,
        ],  # bounded compile, [1, 6(2<=b<=127)] + [1, 1] -> [1, 7]
        [
            input_3,
            input_0,
        ],  # no compile, [1, 4] + [1, 1] -> [1, 5]
    ]
    compilations_per_call = self.call_and_compare(simple_cat, test_inputs, None)
    self.assertEqual(compilations_per_call, [1, 1, 0])

  def test_squeeze(self):
    def simple_squeeze(x):
      return x.squeeze(0)

    test_inputs = [
        (torch.arange(2).reshape(1, 2),),  # static, [1, 2]
        (torch.arange(4).reshape(1, 4),),  # bounded compile, [1, 4 (4<=b<=8)]
        (torch.arange(6).reshape(1, 6),),  # no compile, [1, 6]
    ]
    compilations_per_call = self.call_and_compare(
        simple_squeeze, test_inputs, None
    )
    self.assertEqual(compilations_per_call, [1, 1, 0])

  def test_unsqueeze(self):
    def simple_unsqueeze(x):
      return x.unsqueeze(0)

    test_inputs = [
        (torch.arange(2),),  # static, [2]
        (torch.arange(4),),  # bounded compile, [4 (4<=b<=8)]
        (torch.arange(6),),  # no compile, [6]
    ]
    compilations_per_call = self.call_and_compare(
        simple_unsqueeze, test_inputs, None
    )
    self.assertEqual(compilations_per_call, [1, 1, 0])

  def test_reshape(self):
    def simple_reshape(x):
      return x.reshape(x.shape[0] * x.shape[1])

    test_inputs = [
        (torch.arange(2 * 4).reshape(2, 4),),  # static, [2, 4]
        (
            torch.arange(4 * 4).reshape(4, 4),
        ),  # bounded compile, [4(4<=b<=8), 4]
        (torch.arange(6 * 4).reshape(6, 4),),  # no compile, [6, 4]
    ]
    compilations_per_call = self.call_and_compare(
        simple_reshape, test_inputs, None
    )
    self.assertEqual(compilations_per_call, [1, 1, 0])

  def test_arange(self):
    def arange(x):
      a = torch.arange(0, x.shape[0], device=x.device)
      return a

    test_inputs = [
        [torch.arange(2)],  # static, [2]
        [torch.arange(4)],  # bounded compile, [4 (4<=b<=8)]
        [torch.arange(8)],  # no compile, [8]
    ]
    compilations_per_call = self.call_and_compare(arange, test_inputs, None)
    self.assertEqual(compilations_per_call, [1, 1, 0])

  def test_ones_multiple_dynamic_dims(self):
    def ones_func(x, y):
      return torch.ones(x.shape[0], y.shape[0], device=x.device)

    test_inputs = [
        [torch.arange(2), torch.arange(3)],  # static
        [torch.arange(4), torch.arange(5)],  # bounded compile
        [torch.arange(8), torch.arange(6)],  # no compile
    ]
    compilations_per_call = self.call_and_compare(ones_func, test_inputs, None)
    self.assertEqual(compilations_per_call, [1, 1, 0])

  def test_dynamic_reduction(self):
    def reduction_func(x):
      return x.mean(-1, keepdim=True)

    test_inputs = [
        (torch.ones(1, 2, 4),),  # static
        (torch.ones(1, 8, 4),),  # bounded compile (1, 2<=b<=128, 4)
        (torch.ones(1, 4, 4),),  # no compile
        (torch.ones(1, 6, 4),),  # no compile
        (torch.ones(1, 12, 4),),  # no compile
    ]
    compilations_per_call = self.call_and_compare(
        reduction_func, test_inputs, None
    )
    self.assertEqual(compilations_per_call, [1, 1, 0, 0, 0])

  def test_var_std_dynamic_reduction_dim(self):
    def var_std_func(x):
      var, mean = torch.var_mean(x, dim=0, correction=0)
      return torch.stack([torch.var(x, dim=0), torch.std(x, dim=0), var, mean])

    test_inputs = [
        (torch.randn(8, 17),),
        (torch.randn(5, 17),),
        (torch.randn(16, 17),),
    ]
    mark_dynamic_tests_info = [
        ((True, [(0, 2, 16)]),),
        ((True, [(0, 2, 16)]),),
        ((True, [(0, 2, 16)]),),
    ]
    compilations_per_call = self.call_and_compare(
        var_std_func, test_inputs, mark_dynamic_tests_info
    )
    self.assertEqual(compilations_per_call, [1, 0, 0])

  def test_var_std_two_dynamic_reduction_dims(self):
    def var_std_func(x):
      var, mean = torch.var_mean(x, dim=(0, 1))
      return torch.stack([
          torch.var(x, dim=(0, 1), correction=0),
          torch.std(x, dim=(0, 1), correction=20),
          var,
          mean,
      ])

    # Dims 0 and 1 change independently. At (2, 3), correction=20 clamps the
    # std denominator to 0.
    test_inputs = [
        (torch.randn(8, 6, 17),),
        (torch.randn(5, 12, 17),),
        (torch.randn(2, 3, 17),),
    ]
    mark_dynamic_tests_info = [
        ((True, [(0, 2, 16), (1, 2, 16)]),),
        ((True, [(0, 2, 16), (1, 2, 16)]),),
        ((True, [(0, 2, 16), (1, 2, 16)]),),
    ]
    compilations_per_call = self.call_and_compare(
        var_std_func, test_inputs, mark_dynamic_tests_info
    )
    self.assertEqual(compilations_per_call, [1, 0, 0])

  def test_matmul(self):
    def simple_matmul(x, y):
      return torch.matmul(x, y)

    test_inputs = [
        (
            torch.arange(24).reshape(8, 3).to(torch.float32),
            torch.arange(3).reshape(3, 1).to(torch.float32),
        ),
        (
            torch.arange(48).reshape(16, 3).to(torch.float32),
            torch.arange(3).reshape(3, 1).to(torch.float32),
        ),
        (
            torch.arange(48).reshape(16, 3).to(torch.float32),
            torch.arange(3).reshape(3, 1).to(torch.float32),
        ),
    ]
    mark_dynamic_tests_info = [
        (
            (True, [(0, 2, 32)]),
            (False, []),
        ),  # bounded compile, [8 (2<=b<=32), 3] x [3, 1] -> [8, 1]
        (
            (True, [(0, 2, 32)]),
            (False, []),
        ),  # no compile, [16, 3] x [3, 1] -> [16, 1]
        (
            (True, [(0, 2, 32)]),
            (False, []),
        ),  # no compile, [16, 3] x [3, 1] -> [16, 1]
    ]
    compilations_per_call = self.call_and_compare(
        simple_matmul, test_inputs, mark_dynamic_tests_info
    )
    self.assertEqual(compilations_per_call, [1, 0, 0])

  def test_arange_with_expression(self):
    def arange_expr(x):
      a = torch.arange(0, x.shape[0] + 1, device=x.device)
      return a

    test_inputs = [
        [torch.arange(2)],  # static, [2]
        [torch.arange(4)],  # bounded compile, [4 (4<=b<=8)]
        [torch.arange(8)],  # no compile, [8]
    ]
    compilations_per_call = self.call_and_compare(
        arange_expr, test_inputs, None
    )
    self.assertEqual(compilations_per_call, [1, 1, 0])

  def test_arange_with_chained_expression(self):
    def arange_expr(x):
      n = (x.shape[0] * 3 + 5) // 2
      a = torch.arange(0, n, device=x.device)
      return a

    test_inputs = [
        [torch.arange(2)],  # static, [2]
        [torch.arange(4)],  # bounded compile, [4 (4<=b<=8)]
        [torch.arange(8)],  # no compile, [8]
    ]
    compilations_per_call = self.call_and_compare(
        arange_expr, test_inputs, None
    )
    self.assertEqual(compilations_per_call, [1, 1, 0])

  def test_arange_with_sym_sum(self):
    def arange_expr(x):
      n = torch.sym_sum([x.shape[0], 1])
      a = torch.arange(0, n, device=x.device)
      return a

    test_inputs = [
        [torch.arange(2)],  # static, [2]
        [torch.arange(4)],  # bounded compile, [4 (4<=b<=8)]
        [torch.arange(8)],  # no compile, [8]
    ]
    compilations_per_call = self.call_and_compare(
        arange_expr, test_inputs, None
    )
    self.assertEqual(compilations_per_call, [1, 1, 0])

  def test_arange_constant_length(self):
    def arange_func(x):
      # start is dynamic (x.shape[0]), end is dynamic (x.shape[0] + 5)
      # length is constant (5)
      a = torch.arange(x.shape[0], x.shape[0] + 5, device=x.device)
      return a

    test_inputs = [
        [torch.arange(2)],  # static, [2]
        [torch.arange(4)],  # bounded compile, [4 (4<=b<=8)]
        [torch.arange(8)],  # no compile, [8]
    ]
    compilations_per_call = self.call_and_compare(
        arange_func, test_inputs, None
    )
    self.assertEqual(compilations_per_call, [1, 1, 0])

  def test_arange_dynamic_length(self):
    def arange_func(x, y):
      a = torch.arange(x.shape[0], x.shape[0] + y.shape[0] * 2, device=x.device)
      return a

    test_inputs = [
        [torch.arange(2), torch.arange(3)],  # static, [2]
        [torch.arange(4), torch.arange(5)],  # bounded compile, [4 (4<=b<=8)]
        [torch.arange(8), torch.arange(6)],  # no compile, [8]
    ]
    compilations_per_call = self.call_and_compare(
        arange_func, test_inputs, None
    )
    self.assertEqual(compilations_per_call, [1, 1, 0])

  def test_arange_dynamic_step(self):
    def arange_func(x):
      a = torch.arange(
          x.shape[0],
          x.shape[0] + 100,
          step=x.shape[0] // 2,
          device=x.device,
      )
      return a

    test_inputs = [
        [torch.arange(2)],  # static, [2]
        [torch.arange(4)],  # bounded compile, [4 (4<=b<=8)]
        [torch.arange(8)],  # no compile, [8]
    ]
    compilations_per_call = self.call_and_compare(
        arange_func, test_inputs, None
    )
    self.assertEqual(compilations_per_call, [1, 1, 0])

  def test_duplicate_symint_in_placeholder(self):
    def f(x):
      torch._check(x.shape[0] == x.shape[1])
      return x * 2

    compiled_f = torch.compile(f, backend="tpu")

    x = torch.ones((2, 2), device="tpu")
    torch._dynamo.mark_dynamic(x, 0, min=2, max=8)
    torch._dynamo.mark_dynamic(x, 1, min=2, max=8)

    res = compiled_f(x)

    expected = torch.full((2, 2), 2.0, device="cpu")
    utils.assert_close(res.cpu(), expected)

  def test_derived_dimension_placeholder(self):
    class Model(torch.nn.Module):

      # FX graph:
      # (arg0_1: "Sym(s77)", arg1_1: "f32[s77, 3]", arg2_1: "f32[2*s77, 5]")
      def forward(self, x, y):
        if x.size(0) * 2 == y.size(0):
          return x.sum() + y.sum()
        return x.sum() - y.sum()

    compiled = torch.compile(Model(), backend="tpu")

    x1 = torch.ones(4, 3, device="tpu")
    y1 = torch.ones(8, 5, device="tpu")
    torch._dynamo.mark_dynamic(x1, 0, min=2, max=16)
    torch._dynamo.mark_dynamic(y1, 0, min=4, max=32)

    out1 = compiled(x1, y1)
    expected = x1.to("cpu").sum() + y1.to("cpu").sum()
    utils.assert_close(out1.to("cpu"), expected)

  def test_static_tensor_with_has_symbolic_sizes_strides_set(self):
    class Model(torch.nn.Module):

      def forward(self, x, y):
        torch._check(y.shape[0] == 4)
        scale = y.shape[0]
        return x * scale

    compiled = torch.compile(Model(), backend="tpu")

    x = torch.ones((2, 2), dtype=torch.float32, device="tpu")
    y = torch.ones((4, 2), dtype=torch.float32, device="tpu")
    torch._dynamo.mark_dynamic(x, 0)
    torch._dynamo.maybe_mark_dynamic(y, 0)

    out = compiled(x, y)
    expected = x.to("cpu") * 4
    utils.assert_close(out, expected)

  def test_concat_attention(self):
    def decode_step(full_attention_cache, new_token_key):
      new_full = torch.cat([full_attention_cache, new_token_key], dim=-2)
      return new_full

    compiled = torch.compile(decode_step, backend="tpu")

    prefill_cache = torch.randn(
        2, 1, 8, 16, device=self.device, dtype=torch.bfloat16
    )
    # Marking the prefill sequence dimension dynamic (s0)
    torch._dynamo.mark_dynamic(prefill_cache, 2, min=4, max=16)
    new_token_key = torch.randn(
        2, 1, 1, 16, device=self.device, dtype=torch.bfloat16
    )

    expected_full = decode_step(prefill_cache, new_token_key)
    actual_full = compiled(prefill_cache, new_token_key)
    utils.assert_close(actual_full, expected_full)

  @parameterized.named_parameters(
      ("no_mask", False),
      ("padding_mask", True),
  )
  def test_sdpa_enable_gqa_decode_dynamic_kv_len(self, use_mask):
    # GQA decode step: the KV cache length is bounded-dynamic and SDPA is
    # called with enable_gqa=True, so the grouped (5D) lowering sees a dynamic
    # key sequence dimension.
    def decode_step(q, cache_k, cache_v, new_k, new_v):
      k = torch.cat([cache_k, new_k], dim=-2)
      v = torch.cat([cache_v, new_v], dim=-2)
      mask = None
      if use_mask:
        # Mask out the first key position; the mask has the dynamic length.
        mask = (torch.arange(k.shape[-2], device=k.device) >= 1).view(
            1, 1, 1, -1
        )
      return torch.nn.functional.scaled_dot_product_attention(
          q, k, v, attn_mask=mask, is_causal=False, enable_gqa=True
      )

    with mock.patch.object(
        _backend.dynamic_compiler,
        "DynamicCompiler",
        wraps=_backend.dynamic_compiler.DynamicCompiler,
    ) as mock_dc:
      compiled = torch.compile(decode_step, backend="tpu")
      for cache_len in (8, 13):
        q = torch.randn(1, 8, 1, 32)
        cache_k = torch.randn(1, 2, cache_len, 32)
        cache_v = torch.randn(1, 2, cache_len, 32)
        new_k = torch.randn(1, 2, 1, 32)
        new_v = torch.randn(1, 2, 1, 32)
        expected = decode_step(q, cache_k, cache_v, new_k, new_v)

        inputs = [
            t.to(self.device) for t in (q, cache_k, cache_v, new_k, new_v)
        ]
        torch._dynamo.mark_dynamic(inputs[1], 2, min=4, max=64)
        torch._dynamo.mark_dynamic(inputs[2], 2, min=4, max=64)
        actual = compiled(*inputs)
        utils.assert_close(actual.to("cpu"), expected, rtol=2e-2, atol=2e-2)
    self.assertGreaterEqual(mock_dc.call_count, 1)

  def test_sdpa_enable_gqa_causal_dynamic_seq_len(self):
    # GQA prefill with is_causal=True: the causal mask must be built for a
    # bounded-dynamic query/key sequence length.
    def prefill(q, k, v):
      return torch.nn.functional.scaled_dot_product_attention(
          q, k, v, is_causal=True, enable_gqa=True
      )

    with mock.patch.object(
        _backend.dynamic_compiler,
        "DynamicCompiler",
        wraps=_backend.dynamic_compiler.DynamicCompiler,
    ) as mock_dc:
      compiled = torch.compile(prefill, backend="tpu")
      for seq_len in (9, 14):
        q = torch.randn(1, 8, seq_len, 32)
        k = torch.randn(1, 2, seq_len, 32)
        v = torch.randn(1, 2, seq_len, 32)
        expected = prefill(q, k, v)

        inputs = [t.to(self.device) for t in (q, k, v)]
        for t in inputs:
          torch._dynamo.mark_dynamic(t, 2, min=4, max=64)
        actual = compiled(*inputs)
        utils.assert_close(actual.to("cpu"), expected, rtol=2e-2, atol=2e-2)
    self.assertGreaterEqual(mock_dc.call_count, 1)

  def test_sliced_view_and_dynamic_input(self):
    def fn(dynamic_x, sliced_y):
      return dynamic_x + 1, sliced_y + 1

    compiled_fn = torch.compile(fn, backend="tpu")

    x = torch.randn(4, 8, device=self.device)
    torch._dynamo.mark_dynamic(x, 0, min=2, max=10)

    y_base = torch.randn(2, 1, 8, 16, device=self.device)
    y_sliced = y_base[:, :, -3:, :]

    actual_dynamic, actual_view = compiled_fn(x, y_sliced)
    expected_dynamic, expected_view = fn(x.to("cpu"), y_sliced.to("cpu"))

    utils.assert_close(actual_dynamic, expected_dynamic)
    utils.assert_close(actual_view, expected_view)

  def test_constant_symint_argument(self):
    class Model(torch.nn.Module):

      def forward(self, x, scale: int):
        torch._check(scale == 4)
        return x * scale, scale * 2

    compiled = torch.compile(Model(), backend="tpu")

    x = torch.ones(2, 2, dtype=torch.float32, device="tpu")
    torch._dynamo.mark_dynamic(x, 0, min=2, max=8)

    # Instruct Dynamo to treat int value 4 as dynamic:
    with torch.compiler.config.patch({"dynamic_sources": ".*scale.*"}):
      out, scale_out = compiled(x, 4)
    expected = x.to("cpu") * 4
    utils.assert_close(out, expected)
    self.assertEqual(scale_out, 8)

  def test_add_simple_64bit(self):
    def simple(x):
      return x + 3.0

    compiled = torch.compile(simple, backend="tpu")

    x = torch.ones(2, 3, device="tpu", dtype=torch.int64)
    torch._dynamo.mark_dynamic(x, 0, min=1, max=4)

    out = compiled(x)
    expected = torch.full((2, 3), 4.0, device="cpu")
    utils.assert_close(out.cpu(), expected)

  def _quantize_mxfp8(
      self,
      tensor: torch.Tensor,
      *,
      swizzled: bool,
      square: bool = False,
      dual: bool = False,
  ):
    nn_functional = torch.nn.functional
    op = (
        nn_functional.quantize_tensor_dual
        if dual
        else nn_functional.quantize_tensor
    )
    return op(
        tensor,
        dim=(-2, -1),
        scaling_type=nn_functional.ScalingType.BlockWise1x32,
        qdata_dtype=torch.float8_e4m3fn,
        scaling_algorithm=nn_functional.ScalingAlgorithm.MXFP_E8M0_RU,
        swizzle_type=(
            nn_functional.SwizzleType.SWIZZLE_32_4_4
            if swizzled
            else nn_functional.SwizzleType.NO_SWIZZLE
        ),
        scaling_type_use_square_block_size=square,
    )

  def _assert_quantize_outputs_equal(
      self,
      actual: Sequence[torch.Tensor],
      expected: Sequence[torch.Tensor],
      *,
      check_strides: bool,
  ) -> None:
    for act, exp in zip(actual, expected, strict=True):
      self.assertEqual(act.shape, exp.shape)
      self.assertEqual(act.dtype, exp.dtype)
      if check_strides:
        self.assertEqual(act.stride(), exp.stride())
      utils.assert_close(
          actual=act.cpu().contiguous().view(torch.uint8),
          expected=exp.cpu().contiguous().view(torch.uint8),
          rtol=0,
          atol=0,
      )

  @parameterized.named_parameters(
      dict(
          testcase_name="no_swizzle", swizzled=False, square=False, dual=False
      ),
      dict(
          testcase_name="swizzle_row", swizzled=True, square=False, dual=False
      ),
      dict(
          testcase_name="swizzle_square", swizzled=True, square=True, dual=False
      ),
      dict(testcase_name="dual", swizzled=True, square=False, dual=True),
  )
  @utils.skip_if_torch_lt((2, 16), require_attr="nn.functional.quantize_tensor")
  def test_quantize_tensor_dynamic_batch(
      self, *, swizzled: bool, square: bool, dual: bool
  ) -> None:
    """Tests bounded dynamic batch dim across compact, swizzled, square, and dual."""

    def fn(t):
      return self._quantize_mxfp8(
          t, swizzled=swizzled, square=square, dual=dual
      )

    compile_counter = dynamo_testing.CompileCounterWithBackend("tpu")
    compiled = torch.compile(fn, backend=compile_counter, dynamic=None)
    for batch in (2, 3, 4):
      torch.manual_seed(batch)
      x = torch.randn((batch, 64, 96), dtype=torch.bfloat16, device=self.device)
      expected = fn(x)
      torch._dynamo.mark_dynamic(x, 0, min=2, max=4)
      # DynamicExecutable materializes bounded-dynamic outputs contiguously;
      # exact transposed dual strides under static compile are verified in
      # ops_unit_test.py.
      self._assert_quantize_outputs_equal(
          compiled(x), expected, check_strides=not dual
      )
    self.assertEqual(compile_counter.frame_count, 1)

  @utils.skip_if_torch_lt((2, 16), require_attr="nn.functional.quantize_tensor")
  def test_quantize_tensor_dynamic_m_no_swizzle_and_scaled_mm(self) -> None:
    """Tests dynamic M crossing 128-multiples without SymInt+SymBool guards."""
    nn_functional = torch.nn.functional
    rhs = torch.randn((128, 128), dtype=torch.bfloat16, device=self.device)
    qb, sb = self._quantize_mxfp8(rhs.t(), swizzled=False)

    def fn(x: torch.Tensor):
      qa, sa = self._quantize_mxfp8(x, swizzled=False)
      mm = nn_functional.scaled_mm(
          qa,
          qb.t(),
          sa,
          nn_functional.ScalingType.BlockWise1x32,
          sb.t(),
          nn_functional.ScalingType.BlockWise1x32,
          swizzle_a=nn_functional.SwizzleType.NO_SWIZZLE,
          swizzle_b=nn_functional.SwizzleType.NO_SWIZZLE,
          output_dtype=torch.float32,
      )
      return qa, sa, mm

    compile_counter = dynamo_testing.CompileCounterWithBackend("tpu")
    compiled = torch.compile(fn, backend=compile_counter, dynamic=None)
    # Cross 128-multiple and non-multiple M values; must compile exactly once.
    for num_rows in (64, 128, 192, 256):
      torch.manual_seed(num_rows)
      x = torch.randn((num_rows, 128), dtype=torch.bfloat16, device=self.device)
      exp_qa, exp_sa, exp_mm = fn(x)
      torch._dynamo.mark_dynamic(x, 0, min=32, max=256)
      act_qa, act_sa, act_mm = compiled(x)
      self._assert_quantize_outputs_equal(
          (act_qa, act_sa), (exp_qa, exp_sa), check_strides=True
      )
      utils.assert_close(
          actual=act_mm.cpu(), expected=exp_mm.cpu(), rtol=1e-3, atol=1e-3
      )
    self.assertEqual(compile_counter.frame_count, 1)

  @parameterized.product(invert=[False, True])
  def test_isin_multi_dynamic_dims(self, invert: bool):
    # Cast bool output to int32 to avoid XLA TPU tile layout verification
    # issues on multi-dim bounded 1-byte outputs while exercising multi-dim
    # bounded `isin` lowering and reduction.
    def fn(elements, test_elements):
      return torch.isin(elements, test_elements, invert=invert).to(torch.int32)

    compile_counter = dynamo_testing.CompileCounterWithBackend("tpu")
    compiled = torch.compile(fn, backend=compile_counter)
    for rows, cols, t_rows in ((3, 4, 2), (5, 3, 4)):
      elements_cpu = torch.arange(rows * cols, dtype=torch.int32).reshape(
          rows, cols
      )
      test_elements_cpu = torch.arange(
          1, 1 + t_rows * 2, dtype=torch.int32
      ).reshape(t_rows, 2)
      expected = fn(elements_cpu, test_elements_cpu)

      elements_tpu = elements_cpu.to(self.device)
      test_elements_tpu = test_elements_cpu.to(self.device)
      torch._dynamo.mark_dynamic(elements_tpu, 0, min=2, max=16)
      torch._dynamo.mark_dynamic(elements_tpu, 1, min=2, max=16)
      torch._dynamo.mark_dynamic(test_elements_tpu, 0, min=2, max=16)
      utils.assert_close(
          compiled(elements_tpu, test_elements_tpu).to("cpu"), expected
      )
    self.assertEqual(compile_counter.frame_count, 1)

  @parameterized.product(
      dim=[0, 1],
      k=[1, 2],
      largest=[True, False],
  )
  def test_topk_multi_dynamic_dims(self, dim: int, k: int, largest: bool):
    def fn(x):
      return torch.topk(x, k=k, dim=dim, largest=largest, sorted=True)

    compile_counter = dynamo_testing.CompileCounterWithBackend("tpu")
    compiled = torch.compile(fn, backend=compile_counter)
    for rows, cols in ((3, 4), (5, 3)):
      x_cpu = torch.linspace(
          -5.0, 5.0, rows * cols, dtype=torch.float32
      ).reshape(rows, cols)
      expected_vals, expected_idxs = fn(x_cpu)

      x_tpu = x_cpu.to(self.device)
      torch._dynamo.mark_dynamic(x_tpu, 0, min=2, max=16)
      torch._dynamo.mark_dynamic(x_tpu, 1, min=2, max=16)
      actual_vals, actual_idxs = compiled(x_tpu)
      utils.assert_close(actual_vals.to("cpu"), expected_vals)
      utils.assert_close(actual_idxs.to("cpu"), expected_idxs)
    self.assertEqual(compile_counter.frame_count, 1)


class SymIntArithmeticTest(seed_test_utils.RepeatableTest):

  def setUp(self):
    super().setUp()
    tt_testing.reset_eager_state()

  def test_arange_plus_symint(self):
    class Model(torch.nn.Module):

      def forward(self, x):
        s0 = x.shape[1]
        return torch.arange(1, device=x.device) + s0

    compiled = torch.compile(Model(), backend="tpu")

    x1 = torch.zeros(1, 1024, device="tpu")
    torch._dynamo.mark_dynamic(x1, 1, min=1, max=2048)

    out1 = compiled(x1)
    utils.assert_close(out1, torch.tensor([1024], device="tpu"))

  def test_arange_bounds(self):
    class Model(torch.nn.Module):

      def forward(self, x):
        s0 = x.shape[1]
        return torch.arange(s0, s0 + 1, device=x.device)

    compiled = torch.compile(Model(), backend="tpu")

    x1 = torch.zeros(1, 1024, device="tpu")
    torch._dynamo.mark_dynamic(x1, 1, min=1, max=2048)

    out1 = compiled(x1)
    utils.assert_close(out1, torch.tensor([1024], device="tpu"))

  def test_symint_in_output(self):
    class Model(torch.nn.Module):

      def forward(self, x):
        return x.shape[1] * 2 + 1

    compiled = torch.compile(Model(), backend="tpu")

    x1 = torch.zeros(1, 4, device="tpu")
    torch._dynamo.mark_dynamic(x1, 1, min=1, max=16)

    out1 = compiled(x1)
    self.assertEqual(out1, 9)


class DynamicReshapeTest(seed_test_utils.RepeatableTest):

  def setUp(self):
    super().setUp()
    tt_testing.reset_eager_state()

  def test_squeeze(self):
    class Model(torch.nn.Module):

      def forward(self, x):
        return x.squeeze(0)

    compiled = torch.compile(Model(), backend="tpu")

    x1 = torch.arange(20, dtype=torch.float32, device="tpu").reshape(1, 10, 2)
    torch._dynamo.mark_dynamic(x1, 1, min=2, max=20)

    out1 = compiled(x1)
    expected = (
        torch.arange(20, dtype=torch.float32, device="tpu")
        .reshape(1, 10, 2)
        .squeeze(0)
    )
    utils.assert_close(out1, expected)

  def test_unsqueeze(self):
    class Model(torch.nn.Module):

      def forward(self, x):
        return x.unsqueeze(0).unsqueeze(-1)

    compiled = torch.compile(Model(), backend="tpu")

    x1 = torch.arange(20, dtype=torch.float32, device="tpu").reshape(5, 4)
    torch._dynamo.mark_dynamic(x1, 1, min=2, max=20)

    out1 = compiled(x1)
    expected = (
        torch.arange(20, dtype=torch.float32, device="tpu")
        .reshape(5, 4)
        .unsqueeze(0)
        .unsqueeze(-1)
    )
    utils.assert_close(out1, expected)

  def test_transpose(self):
    class Model(torch.nn.Module):

      def forward(self, x):
        return x.transpose(0, 1)

    compiled = torch.compile(Model(), backend="tpu")

    x1 = torch.arange(30, dtype=torch.float32, device="tpu").reshape(2, 5, 3)
    torch._dynamo.mark_dynamic(x1, 1, min=2, max=20)

    out1 = compiled(x1)
    expected = (
        torch.arange(30, dtype=torch.float32, device="tpu")
        .reshape(2, 5, 3)
        .transpose(0, 1)
    )
    utils.assert_close(out1, expected)

  def test_permute(self):
    class Model(torch.nn.Module):

      def forward(self, x):
        return x.permute(2, 0, 1)

    compiled = torch.compile(Model(), backend="tpu")

    x1 = torch.arange(30, dtype=torch.float32, device="tpu").reshape(2, 5, 3)
    torch._dynamo.mark_dynamic(x1, 1, min=2, max=20)

    out1 = compiled(x1)
    expected = (
        torch.arange(30, dtype=torch.float32, device="tpu")
        .reshape(2, 5, 3)
        .permute(2, 0, 1)
    )
    utils.assert_close(out1, expected)

  def test_flatten(self):
    class Model(torch.nn.Module):

      def forward(self, x):
        return x.flatten()

    compiled = torch.compile(Model(), backend="tpu")

    x1 = torch.arange(30, dtype=torch.float32, device="tpu").reshape(2, 5, 3)
    torch._dynamo.mark_dynamic(x1, 1, min=2, max=20)

    out1 = compiled(x1)
    expected = (
        torch.arange(30, dtype=torch.float32, device="tpu")
        .reshape(2, 5, 3)
        .flatten()
    )
    utils.assert_close(out1, expected)

  def test_collapse_reshape(self):
    class Model(torch.nn.Module):

      def forward(self, x):
        return x.reshape(-1, 3)

    compiled = torch.compile(Model(), backend="tpu")

    x1 = torch.arange(30, dtype=torch.float32, device="tpu").reshape(2, 5, 3)
    torch._dynamo.mark_dynamic(x1, 1, min=2, max=20)

    out1 = compiled(x1)
    expected = (
        torch.arange(30, dtype=torch.float32, device="tpu")
        .reshape(2, 5, 3)
        .reshape(-1, 3)
    )
    utils.assert_close(out1, expected)

  def test_expand_reshape_unambiguous(self):
    class Model(torch.nn.Module):

      def forward(self, x):
        return x.reshape(2, 3, -1, 1)

    compiled = torch.compile(Model(), backend="tpu")

    x1 = torch.arange(30, dtype=torch.float32, device="tpu").reshape(6, 5)
    torch._dynamo.mark_dynamic(x1, 1, min=2, max=20)

    out1 = compiled(x1)
    expected = (
        torch.arange(30, dtype=torch.float32, device="tpu")
        .reshape(6, 5)
        .reshape(2, 3, -1, 1)
    )
    utils.assert_close(out1, expected)

  def test_transpose_like_view(self):
    class Model(torch.nn.Module):

      def forward(self, x):
        return x.view(-1, 6, 1, 1, 5)

    compiled = torch.compile(Model(), backend="tpu")

    x1 = torch.arange(300, dtype=torch.float32, device="tpu").reshape(
        1, 10, 1, 6, 5
    )
    torch._dynamo.mark_dynamic(x1, 1, min=2, max=20)

    out1 = compiled(x1)
    expected = (
        torch.arange(300, dtype=torch.float32, device="tpu")
        .reshape(1, 10, 1, 6, 5)
        .view(-1, 6, 1, 1, 5)
    )
    utils.assert_close(out1, expected)

  def test_expand_reshape_ambiguous(self):
    class Model(torch.nn.Module):

      def forward(self, x):
        return x.reshape(2, -1, 3)

    compiled = torch.compile(Model(), backend="tpu")

    # Dynamic dim 0 (size 10) expands into two non-one dims (2, -1=5)
    x1 = torch.arange(30, dtype=torch.float32, device="tpu").reshape(10, 3)
    torch._dynamo.mark_dynamic(x1, 0)

    out1 = compiled(x1)
    expected = (
        torch.arange(30, dtype=torch.float32, device="tpu")
        .reshape(10, 3)
        .reshape(2, -1, 3)
    )
    utils.assert_close(out1, expected)

  def test_same_size_reshape_ambiguous(self):
    class Model(torch.nn.Module):

      def forward(self, x):
        return x.reshape(3, -1)

    compiled = torch.compile(Model(), backend="tpu")

    # Same rank reshape [2, 6] -> [3, 4] with dynamic dim 1
    x1 = torch.arange(12, dtype=torch.float32, device="tpu").reshape(2, 6)
    torch._dynamo.mark_dynamic(x1, 1)

    out1 = compiled(x1)
    expected = (
        torch.arange(12, dtype=torch.float32, device="tpu")
        .reshape(2, 6)
        .reshape(3, -1)
    )
    utils.assert_close(out1, expected)

  def test_unflatten_dynamic_input_trailing_static_dim(self):
    class Model(torch.nn.Module):

      def forward(self, x):
        return x.view(x.shape[0], 4, 2)

    compiled = torch.compile(Model(), backend="tpu")

    # Dynamic dim 0 with trailing dims [8] unflattened to [4, 2]
    x1 = torch.arange(32, dtype=torch.float32, device="tpu").reshape(4, 8)
    torch._dynamo.mark_dynamic(x1, 0, min=2, max=16)

    out1 = compiled(x1)
    expected1 = (
        torch.arange(32, dtype=torch.float32, device="tpu")
        .reshape(4, 8)
        .view(4, 4, 2)
    )
    utils.assert_close(out1, expected1)

    # Verify dynamism with a different size at runtime
    x2 = torch.arange(48, dtype=torch.float32, device="tpu").reshape(6, 8)
    out2 = compiled(x2)
    expected2 = (
        torch.arange(48, dtype=torch.float32, device="tpu")
        .reshape(6, 8)
        .view(6, 4, 2)
    )
    utils.assert_close(out2, expected2)

  def test_view_copy_dynamic_input(self):
    class Model(torch.nn.Module):

      def forward(self, x):
        return torch.ops.aten.view_copy.default(x, [x.shape[0], 5, 2])

    compiled = torch.compile(Model(), backend="tpu")

    x1 = torch.arange(20, dtype=torch.float32, device="tpu").reshape(2, 10)
    torch._dynamo.mark_dynamic(x1, 0, min=2, max=10)

    out1 = compiled(x1)
    expected = (
        torch.arange(20, dtype=torch.float32, device="tpu")
        .reshape(2, 10)
        .view(2, 5, 2)
    )
    utils.assert_close(out1, expected)

  def test_multi_dynamic_reshape_unambiguous(self):
    class Model(torch.nn.Module):

      def forward(self, x):
        return x.reshape(x.shape[0], 5, x.shape[1], 1)

    compiled = torch.compile(Model(), backend="tpu")

    x1 = torch.arange(60, dtype=torch.float32, device="tpu").reshape(4, 3, 5)
    torch._dynamo.mark_dynamic(x1, 0)
    torch._dynamo.mark_dynamic(x1, 1)

    out1 = compiled(x1)
    expected = (
        torch.arange(60, dtype=torch.float32, device="tpu")
        .reshape(4, 3, 5)
        .reshape(4, 5, 3, 1)
    )
    utils.assert_close(out1, expected)

  def test_multi_dynamic_collapse_reshape(self):
    class Model(torch.nn.Module):

      def forward(self, x):
        return x.reshape(-1, 5)

    compiled = torch.compile(Model(), backend="tpu")

    x1 = torch.arange(60, dtype=torch.float32, device="tpu").reshape(4, 3, 5)
    torch._dynamo.mark_dynamic(x1, 0)
    torch._dynamo.mark_dynamic(x1, 1)

    out1 = compiled(x1)
    expected = (
        torch.arange(60, dtype=torch.float32, device="tpu")
        .reshape(4, 3, 5)
        .reshape(-1, 5)
    )
    utils.assert_close(out1, expected)


class DynamicBroadcastTest(seed_test_utils.RepeatableTest):

  def test_expand_dynamic_input_unambiguous(self):
    class Model(torch.nn.Module):

      def forward(self, x):
        return x.expand(-1, 3, 5)

    compiled = torch.compile(Model(), backend="tpu")

    x1 = torch.arange(20, dtype=torch.float32, device="tpu").reshape(4, 1, 5)
    torch._dynamo.mark_dynamic(x1, 0)

    out1 = compiled(x1)
    expected = (
        torch.arange(20, dtype=torch.float32, device="cpu")
        .reshape(4, 1, 5)
        .expand(4, 3, 5)
    )
    utils.assert_close(out1, expected)

  def test_expand_dynamic_output_dim(self):
    class Model(torch.nn.Module):

      def forward(self, x, y):
        return x.expand(y.shape[0], 5)

    compiled = torch.compile(Model(), backend="tpu")

    x1 = torch.arange(5, dtype=torch.float32, device="tpu").reshape(1, 5)
    y1 = torch.arange(20, dtype=torch.float32, device="tpu").reshape(4, 5)
    torch._dynamo.mark_dynamic(y1, 0, min=2, max=10)

    out1 = compiled(x1, y1)
    expected = x1.to("cpu").expand(4, 5)
    utils.assert_close(out1, expected)

  def test_expand_multi_dynamic(self):
    class Model(torch.nn.Module):

      def forward(self, x, y):
        return x.expand(x.shape[0], y.shape[1])

    compiled = torch.compile(Model(), backend="tpu")

    x1 = torch.arange(4, dtype=torch.float32, device="tpu").reshape(4, 1)
    y1 = torch.arange(12, dtype=torch.float32, device="tpu").reshape(4, 3)
    torch._dynamo.mark_dynamic(x1, 0, min=2, max=10)
    torch._dynamo.mark_dynamic(y1, 0, min=2, max=10)
    torch._dynamo.mark_dynamic(y1, 1, min=2, max=10)

    out1 = compiled(x1, y1)
    expected = x1.to("cpu").expand(4, 3)
    utils.assert_close(out1, expected)

  def test_broadcast_to_dynamic_output_dim(self):
    class Model(torch.nn.Module):

      def forward(self, x, y):
        z = torch.broadcast_to(x, (y.shape[0], 5))
        return z * 2

    compiled = torch.compile(Model(), backend="tpu")

    x1 = torch.arange(5, dtype=torch.float32, device="tpu").reshape(1, 5)
    y1 = torch.arange(20, dtype=torch.float32, device="tpu").reshape(4, 5)
    torch._dynamo.mark_dynamic(y1, 0, min=2, max=10)

    out1 = compiled(x1, y1)
    expected = torch.broadcast_to(x1.to("cpu"), (4, 5)) * 2
    utils.assert_close(out1, expected)

  def test_broadcast_to_dynamic_output_returned(self):
    class Model(torch.nn.Module):

      def forward(self, x, y):
        return torch.broadcast_to(x, (y.shape[0], 5))

    compiled = torch.compile(Model(), backend="tpu")

    x1 = torch.arange(5, dtype=torch.float32, device="tpu").reshape(1, 5)
    y1 = torch.arange(20, dtype=torch.float32, device="tpu").reshape(4, 5)
    torch._dynamo.mark_dynamic(y1, 0, min=2, max=10)

    out1 = compiled(x1, y1)
    expected = torch.broadcast_to(x1.to("cpu"), (4, 5))
    utils.assert_close(out1, expected)

  def test_expand_method_sequence_arg(self):
    class Model(torch.nn.Module):

      def forward(self, x, y):
        return x.expand([y.shape[0], 5])

    compiled = torch.compile(Model(), backend="tpu")

    x1 = torch.arange(5, dtype=torch.float32, device="tpu").reshape(1, 5)
    y1 = torch.arange(20, dtype=torch.float32, device="tpu").reshape(4, 5)
    torch._dynamo.mark_dynamic(y1, 0, min=2, max=10)

    out1 = compiled(x1, y1)
    expected = x1.to("cpu").expand([4, 5])
    utils.assert_close(out1, expected)

  def test_expand_before_reshape_shared_symexpr(self):
    """Tests graph topo order when expand appears before reshape with shared symexpr."""

    class Model(torch.nn.Module):

      def forward(self, x, y):
        expanded = x.expand([y.shape[1] * y.shape[0], 5])
        reshaped = y.reshape([1, y.shape[0] * y.shape[1]])
        return expanded.sum() + reshaped.sum()

    compiled = torch.compile(Model(), backend="tpu")

    x = torch.ones((1, 5), dtype=torch.float32, device="tpu")
    y = torch.ones((2, 3), dtype=torch.float32, device="tpu")
    torch._dynamo.mark_dynamic(y, 1, min=2, max=10)

    out = compiled(x, y)
    expected = (
        x.to("cpu").expand([6, 5]).sum() + y.to("cpu").reshape([1, 6]).sum()
    )
    utils.assert_close(out, expected)


class DynamicSliceTest(seed_test_utils.RepeatableTest):

  def setUp(self):
    super().setUp()
    tt_testing.reset_eager_state()
    self.device = torch.accelerator.current_accelerator()

  def test_slice_static_dim_on_dynamic_tensor(self):
    class Model(torch.nn.Module):

      def forward(self, grid):
        return grid[:, 1] * grid[:, 2]

    compiled = torch.compile(Model(), backend="tpu")

    grid = torch.tensor(
        [[1, 24, 48], [1, 24, 48]], dtype=torch.int32, device=self.device
    )
    torch._dynamo.mark_dynamic(grid, 0, min=1, max=32)

    out = compiled(grid)
    expected = grid[:, 1] * grid[:, 2]
    utils.assert_close(out, expected)

  def test_slice_dynamic_tensor_with_symbolic_expression_shape(self):
    class Model(torch.nn.Module):

      def forward(self, x):
        return x[: x.shape[0] - 1, :] * 2.0

    compiled = torch.compile(Model(), backend="tpu")

    x = torch.randn(6, 4, dtype=torch.float32, device=self.device)
    torch._dynamo.mark_dynamic(x, 0)

    out = compiled(x)
    expected = x[: x.shape[0] - 1, :] * 2.0
    utils.assert_close(out, expected)

  def test_slice_dynamic_dim_to_static_size(self):
    class Model(torch.nn.Module):

      def forward(self, x):
        return x[:2, :]

    compiled = torch.compile(Model(), backend="tpu")

    x = torch.randn(5, 4, dtype=torch.float32, device=self.device)
    torch._dynamo.mark_dynamic(x, 0, min=3, max=32)

    out = compiled(x)
    expected = x[:2, :]
    utils.assert_close(out, expected)

  def test_select_negative_dim(self):
    class Model(torch.nn.Module):

      def forward(self, grid):
        return grid.select(-1, 1) * grid.select(-1, 2)

    compiled = torch.compile(Model(), backend="tpu")

    grid = torch.tensor(
        [[1, 24, 48], [1, 24, 48]], dtype=torch.int32, device=self.device
    )
    torch._dynamo.mark_dynamic(grid, 0, min=1, max=32)

    out = compiled(grid)
    expected = grid.select(-1, 1) * grid.select(-1, 2)
    utils.assert_close(out, expected)

  def test_select_dynamic_dim(self):
    class Model(torch.nn.Module):

      def forward(self, x):
        return x.select(0, 2)

    compiled = torch.compile(Model(), backend="tpu")

    x = torch.randn(6, 8, dtype=torch.float32, device=self.device)
    torch._dynamo.mark_dynamic(x, 0, min=4, max=16)

    out = compiled(x)
    expected = x.select(0, 2)
    utils.assert_close(out, expected)

  def test_select_negative_index(self):
    class Model(torch.nn.Module):

      def forward(self, x):
        return x.select(0, -1)

    compiled = torch.compile(Model(), backend="tpu")

    for dim_size in [6, 10]:
      x = torch.randn(dim_size, 8, dtype=torch.float32, device=self.device)
      torch._dynamo.mark_dynamic(x, 0, min=4, max=16)

      out = compiled(x)
      expected = x.select(0, -1)
      utils.assert_close(out, expected)

  def test_dynamic_slice_negative_start(self):
    class Model(torch.nn.Module):

      def forward(self, x):
        return x[:, -4:]

    compiled = torch.compile(Model(), backend="tpu")

    x = torch.randn(2, 8, dtype=torch.float32, device=self.device)
    torch._dynamo.mark_dynamic(x, 1, min=6, max=16)

    out = compiled(x)
    expected = x[:, -4:]
    utils.assert_close(out, expected)

  def test_dynamic_slice_kv_cache_sliding_window(self):
    sliding_window = 16

    class Model(torch.nn.Module):

      def forward(self, cache, new_k):
        full_k = torch.cat([cache, new_k], dim=-2)
        return full_k[:, :, -sliding_window + 1 :, :]

    compiled = torch.compile(Model(), backend="tpu")

    cache = torch.randn(1, 1, 4, 16, dtype=torch.float32, device=self.device)
    new_k = torch.randn(1, 1, 1, 16, dtype=torch.float32, device=self.device)
    torch._dynamo.mark_dynamic(cache, 2, min=2, max=13)

    out = compiled(cache, new_k)
    expected = torch.cat([cache, new_k], dim=-2)[:, :, -sliding_window + 1 :, :]
    utils.assert_close(out, expected)

  def test_dynamic_slice_static_buffer(self):
    max_len = 64

    class Model(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.register_buffer("static_table", torch.randn(4, 1, max_len))

      def forward(self, x):
        seq_len = x.shape[-1]
        sliced_table = self.static_table[:, :, :seq_len]
        return x + sliced_table

    model = Model().to(self.device)
    compiled = torch.compile(model, backend="tpu")

    for seq_len in [8, 16]:
      x = torch.randn(1, 4, 1, seq_len, dtype=torch.float32, device=self.device)
      torch._dynamo.mark_dynamic(x, 3, min=4, max=32)

      out = compiled(x)
      expected = model(x)
      utils.assert_close(out, expected)

  def test_dynamic_slice_static_buffer_bound_from_slice_clamp(self):
    # Under automatic dynamic shapes the slice clamp refines the range of
    # seq_len to [2, max_len] while the stride-contiguity check guards
    # Ne(seq_len, max_len); the upper bound max_len must still be accepted.
    max_len = 16

    class Model(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.register_buffer("static_table", torch.randn(4, 1, max_len))

      def forward(self, x):
        return x + self.static_table[:, :, : x.shape[-1]]

    model = Model().to(self.device)
    compiled = torch.compile(model, backend="tpu", dynamic=None)

    # The second call recompiles with seq_len dynamic (bounded compile).
    for seq_len in [4, 8, 12]:
      x = torch.randn(1, 4, 1, seq_len, dtype=torch.float32, device=self.device)

      out = compiled(x)
      expected = model(x)
      utils.assert_close(out, expected)


class DynamicConvolutionTest(seed_test_utils.RepeatableTest):

  def setUp(self):
    super().setUp()
    # The parameterized cases compile the same nested functions, whose code
    # objects would otherwise hit Dynamo's recompile limit.
    torch._dynamo.reset()
    tt_testing.reset_eager_state()
    self.device = torch.accelerator.current_accelerator()

  # `x + 1` leaves nonzero values past the runtime size of the bounded input,
  # which the convolution must ignore.
  @parameterized.named_parameters(
      dict(
          # Causal depthwise convolution of LFM2 and Mamba models.
          testcase_name="conv1d_causal_depthwise",
          conv_fn=lambda x, w: torch.nn.functional.conv1d(
              x + 1, w, padding=2, groups=4
          )[..., : x.shape[-1]],
          input_shape=(2, 4, 10),
          other_shapes=[(4, 1, 3)],
          dim=2,
      ),
      dict(
          # Cached decode of LFM2 and Mamba models, which convolves the
          # concatenation of the cached convolution state and the new tokens.
          testcase_name="conv1d_causal_depthwise_with_state",
          conv_fn=lambda x, state, w: torch.nn.functional.conv1d(
              torch.cat([state, x], dim=-1), w, padding=2, groups=4
          ),
          input_shape=(2, 4, 10),
          other_shapes=[(2, 4, 3), (4, 1, 3)],
          dim=2,
      ),
      dict(
          testcase_name="conv1d_batch_with_bias",
          conv_fn=lambda x, w, b: torch.nn.functional.conv1d(
              x + 1, w, b, padding=1
          ),
          input_shape=(5, 4, 10),
          other_shapes=[(6, 4, 3), (6,)],
          dim=0,
      ),
      dict(
          testcase_name="conv2d_strided_with_bias",
          conv_fn=lambda x, w, b: torch.nn.functional.conv2d(
              x + 1, w, b, stride=2, padding=1
          ),
          input_shape=(1, 3, 9, 8),
          other_shapes=[(5, 3, 3, 3), (5,)],
          dim=2,
      ),
      dict(
          testcase_name="conv_transpose1d_strided_with_bias",
          conv_fn=lambda x, w, b: torch.nn.functional.conv_transpose1d(
              x + 1, w, b, stride=2, padding=1, output_padding=1
          ),
          input_shape=(2, 3, 6),
          other_shapes=[(3, 4, 3), (4,)],
          dim=2,
      ),
  )
  def test_convolution_dynamic_input(
      self,
      conv_fn: Callable[..., torch.Tensor],
      input_shape: tuple[int, ...],
      other_shapes: Sequence[tuple[int, ...]],
      dim: int,
  ):
    compiled = torch.compile(conv_fn, backend="tpu")
    # Integer values keep the convolution exact on TPU.
    others = [
        torch.randint(-3, 4, shape, dtype=torch.float32)
        for shape in other_shapes
    ]
    for size in (input_shape[dim], input_shape[dim] - 2):
      shape = list(input_shape)
      shape[dim] = size
      x = torch.randint(-3, 4, shape, dtype=torch.float32)
      device_args = [arg.to(self.device) for arg in (x, *others)]
      # min=3 keeps the strided output sizes above 1, which PyTorch
      # specializes on.
      torch._dynamo.mark_dynamic(device_args[0], dim, min=3, max=32)

      out = compiled(*device_args)
      utils.assert_close(out.cpu(), conv_fn(x, *others))

  # Gradients of convolutions whose input has a bounded spatial or batch
  # dimension. The strided cases have windows that overhang the input, so the
  # input size can't be derived from the output size.
  @parameterized.named_parameters(
      dict(
          testcase_name="conv1d_strided_dilated",
          input_shape=(2, 3, 17),
          weight_shape=(4, 3, 3),
          stride=[2],
          padding=[1],
          dilation=[2],
          dim=2,
      ),
      dict(
          # Causal depthwise convolution of LFM2 and Mamba models.
          testcase_name="conv1d_causal_depthwise",
          input_shape=(2, 4, 10),
          weight_shape=(4, 1, 3),
          padding=[2],
          groups=4,
          dim=2,
      ),
      dict(
          testcase_name="conv1d_grouped_bounded_batch",
          input_shape=(5, 4, 10),
          weight_shape=(6, 2, 3),
          stride=[2],
          groups=2,
          dim=0,
      ),
      dict(
          testcase_name="conv1d_grad_input_only",
          input_shape=(2, 3, 11),
          weight_shape=(4, 3, 4),
          stride=[3],
          padding=[2],
          output_mask=(True, False, False),
          dim=2,
      ),
      dict(
          testcase_name="conv1d_grad_weight_and_bias_only",
          input_shape=(2, 3, 11),
          weight_shape=(4, 3, 4),
          stride=[3],
          padding=[2],
          output_mask=(False, True, True),
          dim=2,
      ),
      dict(
          testcase_name="conv1d_bfloat16",
          input_shape=(2, 3, 12),
          weight_shape=(4, 3, 3),
          stride=[2],
          padding=[1],
          dtype=torch.bfloat16,
          dim=2,
      ),
      dict(
          testcase_name="conv2d_strided",
          input_shape=(1, 3, 9, 8),
          weight_shape=(5, 3, 3, 3),
          stride=[2, 2],
          padding=[1, 1],
          dim=2,
      ),
      dict(
          testcase_name="conv_transpose1d_strided",
          input_shape=(2, 3, 6),
          weight_shape=(3, 4, 3),
          stride=[2],
          padding=[1],
          output_padding=[1],
          transposed=True,
          dim=2,
      ),
  )
  def test_convolution_backward_dynamic_input(
      self,
      input_shape: tuple[int, ...],
      weight_shape: tuple[int, ...],
      dim: int,
      stride: Sequence[int] | None = None,
      padding: Sequence[int] | None = None,
      dilation: Sequence[int] | None = None,
      output_padding: Sequence[int] | None = None,
      transposed: bool = False,
      groups: int = 1,
      output_mask: tuple[bool, bool, bool] = (True, True, True),
      dtype: torch.dtype = torch.float32,
  ):
    num_spatial_dims = len(input_shape) - 2
    stride = stride or [1] * num_spatial_dims
    padding = padding or [0] * num_spatial_dims
    dilation = dilation or [1] * num_spatial_dims
    output_padding = output_padding or [0] * num_spatial_dims
    bias_size = weight_shape[1] * groups if transposed else weight_shape[0]

    def conv_fn(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
      return torch.ops.aten.convolution(
          x,
          w,
          None,
          stride,
          padding,
          dilation,
          transposed,
          output_padding,
          groups,
      )

    def conv_backward_fn(
        grad_output: torch.Tensor, x: torch.Tensor, w: torch.Tensor
    ) -> tuple[torch.Tensor | None, ...]:
      return torch.ops.aten.convolution_backward(
          grad_output,
          x,
          w,
          [bias_size],
          stride,
          padding,
          dilation,
          transposed,
          output_padding,
          groups,
          list(output_mask),
      )

    with mock.patch.object(
        _backend.dynamic_compiler,
        "DynamicCompiler",
        wraps=_backend.dynamic_compiler.DynamicCompiler,
    ) as mock_dc:
      compiled = torch.compile(conv_backward_fn, backend="tpu")
      # Integer values keep the convolution exact on TPU.
      w = torch.randint(-3, 4, weight_shape).to(dtype)
      for size in (
          input_shape[dim],
          input_shape[dim] - 2,
          input_shape[dim] + 3,
      ):
        shape = list(input_shape)
        shape[dim] = size
        x = torch.randint(-3, 4, shape).to(dtype)
        grad_output = torch.randint(-3, 4, conv_fn(x, w).shape).to(dtype)
        expected = conv_backward_fn(grad_output.float(), x.float(), w.float())

        device_args = [arg.to(self.device) for arg in (grad_output, x, w)]
        # min=3 keeps the strided output sizes above 1, which PyTorch
        # specializes on.
        torch._dynamo.mark_dynamic(device_args[0], dim, min=3, max=32)
        torch._dynamo.mark_dynamic(device_args[1], dim, min=3, max=32)
        actual = compiled(*device_args)

        self.assertLen(actual, 3)
        for act, exp in zip(actual, expected):
          if exp is None:
            self.assertIsNone(act)
            continue
          self.assertEqual(act.dtype, dtype)
          utils.assert_close(
              act.cpu().float(),
              exp,
              rtol=1e-2 if dtype == torch.bfloat16 else 0,
          )
      # All sizes run the same bounded compilation.
      self.assertEqual(mock_dc.call_count, 1)

  @parameterized.named_parameters(
      dict(
          testcase_name="conv1d_strided_dilated_with_bias",
          conv_fn=lambda x, w, b: torch.nn.functional.conv1d(
              x, w, b, stride=2, padding=1, dilation=2
          ),
          input_shape=(2, 3, 17),
          other_shapes=[(4, 3, 3), (4,)],
          dim=2,
      ),
      dict(
          # Causal depthwise convolution of LFM2 and Mamba models.
          testcase_name="conv1d_causal_depthwise",
          conv_fn=lambda x, w: torch.nn.functional.conv1d(
              x, w, padding=2, groups=4
          )[..., : x.shape[-1]],
          input_shape=(2, 4, 10),
          other_shapes=[(4, 1, 3)],
          dim=2,
      ),
      dict(
          testcase_name="conv2d_strided_with_bias_bounded_batch",
          conv_fn=lambda x, w, b: torch.nn.functional.conv2d(
              x, w, b, stride=2, padding=1
          ),
          input_shape=(7, 3, 9, 8),
          other_shapes=[(5, 3, 3, 3), (5,)],
          dim=0,
      ),
      dict(
          testcase_name="conv_transpose1d_strided_with_bias",
          conv_fn=lambda x, w, b: torch.nn.functional.conv_transpose1d(
              x, w, b, stride=2, padding=1, output_padding=1
          ),
          input_shape=(2, 3, 8),
          other_shapes=[(3, 4, 3), (4,)],
          dim=2,
      ),
  )
  def test_convolution_autograd_dynamic_input(
      self,
      conv_fn: Callable[..., torch.Tensor],
      input_shape: tuple[int, ...],
      other_shapes: Sequence[tuple[int, ...]],
      dim: int,
  ):
    with mock.patch.object(
        _backend.dynamic_compiler,
        "DynamicCompiler",
        wraps=_backend.dynamic_compiler.DynamicCompiler,
    ) as mock_dc:
      compiled = torch.compile(conv_fn, backend="tpu")
      # Integer values keep the convolution exact on TPU.
      others = [
          torch.randint(-3, 4, shape, dtype=torch.float32)
          for shape in other_shapes
      ]
      for size in (
          input_shape[dim],
          input_shape[dim] - 2,
          input_shape[dim] + 3,
      ):
        shape = list(input_shape)
        shape[dim] = size
        x = torch.randint(-3, 4, shape, dtype=torch.float32)
        cpu_args = [arg.clone().requires_grad_() for arg in (x, *others)]
        expected = conv_fn(*cpu_args)
        grad_output = torch.randint(-3, 4, expected.shape, dtype=torch.float32)
        expected.backward(grad_output)

        device_args = [
            arg.to(self.device).requires_grad_() for arg in (x, *others)
        ]
        # min=5 keeps the strided dilated output sizes above 1, which PyTorch
        # specializes on.
        torch._dynamo.mark_dynamic(device_args[0], dim, min=5, max=32)
        out = compiled(*device_args)
        out.backward(grad_output.to(self.device))

        utils.assert_close(out.detach().cpu(), expected.detach())
        for device_arg, cpu_arg in zip(device_args, cpu_args):
          utils.assert_close(device_arg.grad.cpu(), cpu_arg.grad)
      # All sizes run the same bounded compilation, whose compiler also
      # compiles the backward graph.
      self.assertEqual(mock_dc.call_count, 1)


class DynamicRmsNormTest(seed_test_utils.RepeatableTest):

  def setUp(self):
    super().setUp()
    if not torch.accelerator.is_available():
      self.skipTest("TPU accelerator not available in this test environment.")
    tt_testing.reset_eager_state()
    self.device = torch.accelerator.current_accelerator()

  @parameterized.named_parameters(
      dict(
          testcase_name="batch",
          shape=(6, 8),
          normalized_shape=(8,),
          dynamic_dim=0,
          has_weight=True,
          dtype=torch.float32,
      ),
      dict(
          testcase_name="sequence",
          shape=(2, 6, 8),
          normalized_shape=(8,),
          dynamic_dim=1,
          has_weight=True,
          dtype=torch.float32,
      ),
      dict(
          testcase_name="sequence_two_normalized_dims",
          shape=(2, 6, 4, 8),
          normalized_shape=(4, 8),
          dynamic_dim=1,
          has_weight=True,
          dtype=torch.float32,
      ),
      dict(
          testcase_name="sequence_no_weight",
          shape=(2, 6, 8),
          normalized_shape=(8,),
          dynamic_dim=1,
          has_weight=False,
          dtype=torch.float32,
      ),
      # bf16 computes in f32, which takes a separate code path.
      dict(
          testcase_name="sequence_bf16",
          shape=(2, 6, 8),
          normalized_shape=(8,),
          dynamic_dim=1,
          has_weight=True,
          dtype=torch.bfloat16,
      ),
  )
  def test_rms_norm_autograd_dynamic_input(
      self,
      shape: tuple[int, ...],
      normalized_shape: tuple[int, ...],
      dynamic_dim: int,
      has_weight: bool,
      dtype: torch.dtype,
  ):
    def rms_norm_fn(
        x: torch.Tensor, weight: torch.Tensor | None = None
    ) -> torch.Tensor:
      return torch.nn.functional.rms_norm(x, list(normalized_shape), weight)

    compiled = torch.compile(rms_norm_fn, backend="tpu", fullgraph=True)
    weight = [torch.randn(normalized_shape, dtype=dtype)] if has_weight else []
    tol = 5e-2 if dtype == torch.bfloat16 else 1e-4

    def check(x_shape: Sequence[int], mark_dynamic: bool) -> None:
      x = torch.randn(x_shape, dtype=dtype)
      cpu_args = [arg.clone().requires_grad_() for arg in (x, *weight)]
      expected = rms_norm_fn(*cpu_args)
      grad_output = torch.randn_like(expected)
      expected.backward(grad_output)

      device_args = [
          arg.to(self.device).requires_grad_() for arg in (x, *weight)
      ]
      if mark_dynamic:
        torch._dynamo.mark_dynamic(device_args[0], dynamic_dim, min=2, max=16)
      out = compiled(*device_args)
      out.backward(grad_output.to(self.device))

      utils.assert_close(out.detach(), expected.detach(), rtol=tol, atol=tol)
      for device_arg, cpu_arg in zip(device_args, cpu_args):
        utils.assert_close(device_arg.grad, cpu_arg.grad, rtol=tol, atol=tol)

    check(shape, mark_dynamic=True)
    # A smaller dynamic dimension runs the same bounded compilation.
    smaller_shape = list(shape)
    smaller_shape[dynamic_dim] -= 2
    with torch._dynamo.config.patch(error_on_recompile=True):
      check(smaller_shape, mark_dynamic=False)


class DynamicDropoutTest(seed_test_utils.RepeatableTest):

  def setUp(self):
    super().setUp()
    if not torch.accelerator.is_available():
      self.skipTest("TPU accelerator not available in this test environment.")
    tt_testing.reset_eager_state()
    self.device = torch.accelerator.current_accelerator()

  def test_dropout_dynamic_shape(self):
    class Model(torch.nn.Module):

      def forward(self, x):
        return torch.nn.functional.dropout(x, p=0.4, training=True)

    model = Model().to(self.device)
    compiled = torch.compile(model, backend="tpu")

    for dim_size in [4, 8, 12]:
      x = torch.randn(dim_size, 16, dtype=torch.float32, device=self.device)
      torch._dynamo.mark_dynamic(x, 0, min=2, max=32)

      out = compiled(x)
      self.assertEqual(out.shape, (dim_size, 16))
      scale = 1.0 / (1.0 - 0.4)
      out_cpu = out.cpu()
      x_cpu = x.cpu()
      mask = out_cpu != 0
      utils.assert_close(out_cpu[mask], (x_cpu * scale)[mask])

  def test_native_dropout_dynamic_shape(self):
    class Model(torch.nn.Module):

      def forward(self, x):
        return torch.ops.aten.native_dropout(x, 0.5, True)

    model = Model().to(self.device)
    compiled = torch.compile(model, backend="tpu")

    for dim_size in [6, 10]:
      x = torch.randn(dim_size, 8, dtype=torch.float32, device=self.device)
      torch._dynamo.mark_dynamic(x, 0, min=2, max=32)

      out, mask = compiled(x)
      self.assertEqual(out.shape, (dim_size, 8))
      self.assertEqual(mask.shape, (dim_size, 8))
      self.assertEqual(mask.dtype, torch.bool)

  def test_native_dropout_backward_dynamic_shape(self):
    class Model(torch.nn.Module):

      def forward(self, grad_output, mask):
        return torch.ops.aten.native_dropout_backward(grad_output, mask, 2.0)

    model = Model().to(self.device)
    compiled = torch.compile(model, backend="tpu")

    for dim_size in [4, 12]:
      grad = torch.randn(dim_size, 16, dtype=torch.float32, device=self.device)
      mask = torch.randint(
          0, 2, (dim_size, 16), dtype=torch.bool, device=self.device
      )
      torch._dynamo.mark_dynamic(grad, 0, min=2, max=32)
      torch._dynamo.mark_dynamic(mask, 0, min=2, max=32)

      out = compiled(grad, mask)
      expected = model(grad, mask)
      utils.assert_close(out, expected)

  def test_dropout_train_backward_dynamic_shape(self):
    class Model(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.dropout = torch.nn.Dropout(p=0.3)

      def forward(self, x):
        return self.dropout(x)

    model = Model().to(self.device).train()
    compiled = torch.compile(model, backend="tpu")

    for dim_size in [4, 8, 12]:
      x = torch.randn(
          dim_size,
          16,
          dtype=torch.float32,
          device=self.device,
          requires_grad=True,
      )
      torch._dynamo.mark_dynamic(x, 0, min=2, max=32)

      out = compiled(x)
      self.assertEqual(out.shape, (dim_size, 16))
      loss = out.sum()
      loss.backward()
      self.assertIsNotNone(x.grad)
      self.assertEqual(x.grad.shape, (dim_size, 16))

  def test_dropout_dynamic_shape_dtypes(self):
    class Model(torch.nn.Module):

      def forward(self, x):
        return torch.nn.functional.dropout(x, p=0.25, training=True)

    model = Model().to(self.device)
    compiled = torch.compile(model, backend="tpu")

    for dtype in [torch.bfloat16, torch.float16, torch.float64]:
      x = torch.randn(6, 12, dtype=dtype, device=self.device)
      torch._dynamo.mark_dynamic(x, 0, min=2, max=32)

      out = compiled(x)
      self.assertEqual(out.shape, (6, 12))
      self.assertEqual(out.dtype, dtype)

  def test_dropout_dynamic_shape_eval_and_zero_p(self):
    class Model(torch.nn.Module):

      def forward(self, x, p, train):
        return torch.ops.aten.native_dropout(x, p, train)

    model = Model().to(self.device)
    compiled = torch.compile(model, backend="tpu")

    x = torch.randn(4, 16, dtype=torch.float32, device=self.device)
    torch._dynamo.mark_dynamic(x, 0, min=2, max=32)

    # eval mode
    out, mask = compiled(x, 0.5, False)
    self.assertEqual(out.shape, (4, 16))
    utils.assert_close(out, x)
    self.assertTrue(mask.all().item())

    # p = 0.0
    out, mask = compiled(x, 0.0, True)
    self.assertEqual(out.shape, (4, 16))
    utils.assert_close(out, x)
    self.assertTrue(mask.all().item())

    # p = 1.0
    out, mask = compiled(x, 1.0, True)
    self.assertEqual(out.shape, (4, 16))
    utils.assert_close(out, torch.zeros_like(x))
    self.assertFalse(mask.any().item())

  def test_dropout_multiple_dynamic_dims(self):
    class Model(torch.nn.Module):

      def forward(self, x):
        return torch.nn.functional.dropout(x, p=0.3, training=True)

    model = Model().to(self.device)
    compiled = torch.compile(model, backend="tpu")

    for b, s in [(2, 8), (4, 16), (3, 12)]:
      x = torch.randn(b, s, 32, dtype=torch.float32, device=self.device)
      torch._dynamo.mark_dynamic(x, 0, min=1, max=8)
      torch._dynamo.mark_dynamic(x, 1, min=2, max=32)

      out = compiled(x)
      self.assertEqual(out.shape, (b, s, 32))
      scale = 1.0 / (1.0 - 0.3)
      out_cpu = out.cpu()
      x_cpu = x.cpu()
      mask = out_cpu != 0
      utils.assert_close(out_cpu[mask], (x_cpu * scale)[mask])


class DynamicErrorHandlingTest(seed_test_utils.RepeatableTest):

  def test_mlir_lowering_failure_raises_not_implemented_error(self):
    def simple(x):
      return x + 1.0

    with mock.patch.object(
        _backend.compiler.StaticCompiler,
        "__call__",
        side_effect=RuntimeError("MLIR lowering failed"),
    ):
      compiled = torch.compile(simple, backend="tpu")
      device = torch.accelerator.current_accelerator()
      t = torch.ones(4, device=device)
      torch._dynamo.mark_dynamic(t, 0, min=2, max=8)
      with self.assertRaises(
          (NotImplementedError, torch._dynamo.exc.BackendCompilerFailed)
      ) as ctx:
        compiled(t)
      self.assertIn(
          "torch.compile(..., dynamic=False, ...)", str(ctx.exception)
      )
      self.assertIn("MLIR lowering failed", str(ctx.exception))

  @parameterized.named_parameters(
      ("int64", torch.int64),
      ("float32", torch.float32),
  )
  def test_zero_element_dynamic_input_is_rejected(self, dtype: torch.dtype):
    def fn(x):
      return x * 2 + 1

    device = torch.accelerator.current_accelerator()
    x0 = torch.zeros((0, 6), device=device, dtype=dtype)
    compiled_static = torch.compile(
        fn, backend="tpu", dynamic=False, fullgraph=True
    )
    utils.assert_close(compiled_static(x0).cpu(), fn(x0.cpu()))

    torch._dynamo.mark_dynamic(x0, 1, min=2, max=8)
    compiled = torch.compile(fn, backend="tpu", fullgraph=True)
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Python backend error.
        (NotImplementedError, torch._dynamo.exc.BackendCompilerFailed),
        r"Zero-element dynamic input tensor at position.*\(shape \[0,"
        r" s.*torch\.compile\(\.\.\., dynamic=False, \.\.\.\)",
    ):
      compiled(x0)

  @parameterized.named_parameters(
      ("int64", torch.int64),
      ("float32", torch.float32),
  )
  def test_runtime_zero_derived_dynamic_input_is_rejected(
      self, dtype: torch.dtype
  ):
    def fn(x, w):
      y = x[3:]
      return (y.to(w.dtype) @ w).sum()

    device = torch.accelerator.current_accelerator()
    with torch.fx.experimental._config.patch(backed_size_oblivious=True):  # pylint: disable=protected-access
      w = torch.ones(
          (4, 2), device=device, dtype=torch.float32, requires_grad=True
      )
      x5 = torch.ones((5, 4), device=device, dtype=dtype)
      torch._dynamo.mark_dynamic(x5, 0, min=3, max=8)
      compiled = torch.compile(fn, backend="tpu", fullgraph=True)

      # Compile forward and backward at s0=5 where saved activation y is (2, 4).
      compiled(x5, w).backward()

      # At s0=3 (within [3, 8]), saved y enters backward with a zero dimension.
      w.grad = None
      x3 = torch.ones((3, 4), device=device, dtype=dtype)
      loss3 = compiled(x3, w)
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Python backend error.
          NotImplementedError,
          r"Zero-element dynamic input tensor.*shape \[(?:0, 4|4,"
          r" 0)\].*dynamic=False",
      ):
        loss3.backward()

  def test_dynamic_compiler_options(self):
    def simple(x):
      return x + 1.0

    with mock.patch.object(
        _backend.dynamic_compiler,
        "DynamicCompiler",
        wraps=_backend.dynamic_compiler.DynamicCompiler,
    ) as mock_dyn_compiler:
      compiled = torch.compile(
          simple,
          backend="tpu",
          options={
              "num_dynamic_buckets": 2,
              "bucket_size": 64,
          },
      )
      device = torch.accelerator.current_accelerator()
      t = torch.ones(4, device=device)
      torch._dynamo.mark_dynamic(t, 0, min=2, max=128)
      out = compiled(t)
      utils.assert_close(out, simple(t))
      mock_dyn_compiler.assert_called_once()
      self.assertEqual(mock_dyn_compiler.call_args.kwargs["num_buckets"], 2)
      self.assertEqual(mock_dyn_compiler.call_args.kwargs["bucket_size"], 64)


class SymMaxMinTest(seed_test_utils.RepeatableTest):

  def setUp(self):
    super().setUp()
    tt_testing.reset_eager_state()
    self.device = torch.accelerator.current_accelerator()

  def test_sym_max_and_min(self):
    def fn(x):
      max_val = max(x.shape[0] - 5, 0)
      min_val = min(10, x.shape[0] + 2)
      return torch.arange(8, device=x.device) + max_val + min_val

    compiled = torch.compile(fn, backend="tpu")

    t = torch.ones(8, device=self.device)
    torch._dynamo.mark_dynamic(t, 0, min=2, max=16)

    out = compiled(t)
    expected = fn(t)
    utils.assert_close(out, expected)


class IndexPutDynamicBooleanMaskTest(seed_test_utils.RepeatableTest):

  def setUp(self):
    super().setUp()
    if not torch.accelerator.is_available():
      self.skipTest("TPU accelerator not available in this test environment.")
    tt_testing.reset_eager_state()
    self.device = torch.accelerator.current_accelerator()

  def test_index_put_boolean_mask_dynamic(self):
    # Regression test for t5gemma-2 pattern: index_put_ with a 2D boolean mask
    # on a 3D tensor with dynamic sequence length under bounded dynamism.
    def fn(embeddings, mask, eoi_embedding):
      embeddings = embeddings.clone()
      embeddings[mask] = eoi_embedding
      return embeddings

    compiled = torch.compile(fn, backend="tpu")

    batch_size = 2
    seq_len = 6
    hidden_dim = 8
    embeddings = torch.randn(
        batch_size, seq_len, hidden_dim, device=self.device
    )
    mask = torch.tensor(
        [
            [True, False, True, False, False, True],
            [False, True, False, True, False, False],
        ],
        dtype=torch.bool,
        device=self.device,
    )
    eoi_embedding = torch.randn(hidden_dim, device=self.device)

    torch._dynamo.mark_dynamic(embeddings, 1, min=2, max=16)
    torch._dynamo.mark_dynamic(mask, 1, min=2, max=16)

    out = compiled(embeddings, mask, eoi_embedding)
    expected = fn(embeddings, mask, eoi_embedding)
    utils.assert_close(out, expected)


# TODO: b/581040310 - Remove once `atanh` leaves the `COMPILE_GRAD` deny list in
# dynamism_test_utils.py, so `ops_test_dynamic_compiled_grad` covers this path.
class DynamicAtanhBackwardTest(seed_test_utils.RepeatableTest):

  def setUp(self):
    super().setUp()
    if not torch.accelerator.is_available():
      self.skipTest("TPU accelerator not available in this test environment.")
    tt_testing.reset_eager_state()
    self.device = torch.accelerator.current_accelerator()

  @parameterized.named_parameters(
      ("float32", torch.float32, 1e-4),
      ("bfloat16", torch.bfloat16, 2e-2),
  )
  def test_atanh_dynamic_compiled_backward(self, dtype, tol):
    def fn(x):
      return torch.atanh(x).sum()

    compiled = torch.compile(fn, backend="tpu")
    x_cpu = torch.linspace(-0.7, 0.7, 24, dtype=dtype).reshape(4, 6)
    x_tpu = x_cpu.to(self.device).detach().requires_grad_(True)
    x_ref = x_cpu.detach().clone().requires_grad_(True)
    torch._dynamo.mark_dynamic(x_tpu, 0, min=2, max=10)
    torch._dynamo.mark_dynamic(x_tpu, 1, min=2, max=12)

    loss = compiled(x_tpu)
    loss.backward()
    loss_ref = fn(x_ref)
    loss_ref.backward()
    utils.assert_close(loss, loss_ref, rtol=tol, atol=tol)
    utils.assert_close(x_tpu.grad, x_ref.grad, rtol=tol, atol=tol)


class DynamicAdaptiveMaxPool2dTest(seed_test_utils.RepeatableTest):

  def setUp(self):
    super().setUp()
    if not torch.accelerator.is_available():
      self.skipTest("TPU accelerator not available in this test environment.")
    tt_testing.reset_eager_state()
    self.device = torch.accelerator.current_accelerator()

  @parameterized.named_parameters(
      dict(
          testcase_name="non_divisible_f32",
          spatial_shape=(5, 7),
          output_size=(2, 3),
          dtype=torch.float32,
      ),
      dict(
          testcase_name="divisible_f32",
          spatial_shape=(4, 4),
          output_size=(2, 2),
          dtype=torch.float32,
      ),
      dict(
          testcase_name="non_divisible_f64",
          spatial_shape=(5, 5),
          output_size=(2, 2),
          dtype=torch.float64,
      ),
  )
  def test_adaptive_max_pool2d_multi_dynamic_dims(
      self,
      spatial_shape: tuple[int, int],
      output_size: tuple[int, int],
      dtype: torch.dtype,
  ):
    def fn(x):
      return torch.nn.functional.adaptive_max_pool2d(
          x, output_size, return_indices=True
      )

    compiled = torch.compile(fn, backend="tpu")

    x0_cpu = torch.randn(4, 3, *spatial_shape, dtype=dtype)
    exp0_val, exp0_idx = fn(x0_cpu)
    x0_tpu = x0_cpu.to(self.device)
    torch._dynamo.mark_dynamic(x0_tpu, 0, min=2, max=8)
    torch._dynamo.mark_dynamic(x0_tpu, 1, min=2, max=8)
    act0_val, act0_idx = compiled(x0_tpu)
    utils.assert_close(act0_val.to("cpu"), exp0_val)
    utils.assert_close(act0_idx.to("cpu"), exp0_idx)

    # Different batch and channel sizes within bounds reuse the compiled graph.
    x1_cpu = torch.randn(2, 5, *spatial_shape, dtype=dtype)
    exp1_val, exp1_idx = fn(x1_cpu)
    with torch._dynamo.config.patch(error_on_recompile=True):
      act1_val, act1_idx = compiled(x1_cpu.to(self.device))
    utils.assert_close(act1_val.to("cpu"), exp1_val)
    utils.assert_close(act1_idx.to("cpu"), exp1_idx)

  def test_adaptive_max_pool2d_3d_dynamic_channel(self):
    def fn(x):
      return torch.nn.functional.adaptive_max_pool2d(
          x, (2, 3), return_indices=True
      )

    compiled = torch.compile(fn, backend="tpu")

    x0_cpu = torch.randn(3, 5, 7, dtype=torch.float32)
    exp0_val, exp0_idx = fn(x0_cpu)
    x0_tpu = x0_cpu.to(self.device)
    torch._dynamo.mark_dynamic(x0_tpu, 0, min=2, max=8)
    act0_val, act0_idx = compiled(x0_tpu)
    utils.assert_close(act0_val.to("cpu"), exp0_val)
    utils.assert_close(act0_idx.to("cpu"), exp0_idx)

    x1_cpu = torch.randn(6, 5, 7, dtype=torch.float32)
    exp1_val, exp1_idx = fn(x1_cpu)
    with torch._dynamo.config.patch(error_on_recompile=True):
      act1_val, act1_idx = compiled(x1_cpu.to(self.device))
    utils.assert_close(act1_val.to("cpu"), exp1_val)
    utils.assert_close(act1_idx.to("cpu"), exp1_idx)


class DynamicFusedMovingAvgObsFqTest(seed_test_utils.RepeatableTest):

  def setUp(self):
    super().setUp()
    if not torch.accelerator.is_available():
      self.skipTest("TPU accelerator not available in this test environment.")
    tt_testing.reset_eager_state()
    self.device = torch.accelerator.current_accelerator()

  def test_fused_moving_avg_obs_fq_helper_per_channel_dynamic_dim(self):
    def fn(x, obs_on, fq_on, rmin, rmax, scale, zp):
      rmin_c = rmin.clone()
      rmax_c = rmax.clone()
      scale_c = scale.clone()
      zp_c = zp.clone()
      out, mask = torch._fused_moving_avg_obs_fq_helper(
          x,
          obs_on,
          fq_on,
          rmin_c,
          rmax_c,
          scale_c,
          zp_c,
          0.01,
          0,
          255,
          0,
          True,
          False,
      )
      return out, mask, rmin_c, rmax_c, scale_c, zp_c

    compiled = torch.compile(fn, backend="tpu")
    obs_cpu = torch.tensor([1], dtype=torch.int64)

    for num_channels, fq_val in itertools.product((3, 5), (1, 0)):
      with self.subTest(num_channels=num_channels, fake_quant_on=fq_val):
        x_cpu = torch.linspace(
            -2.0, 2.0, num_channels * 4, dtype=torch.float32
        ).reshape(num_channels, 4)
        fq_cpu = torch.tensor([fq_val], dtype=torch.int64)
        rmin_cpu = torch.linspace(-2.0, -0.5, num_channels, dtype=torch.float32)
        # The ranges are not symmetric around zero, so that no zero point lands
        # on a rounding tie (x.5). libtpu 0.0.50 rounds float64 ties to the
        # wrong integer.
        rmax_cpu = torch.linspace(1.0, 2.0, num_channels, dtype=torch.float32)
        scale_cpu = torch.full((num_channels,), 0.1, dtype=torch.float32)
        zp_cpu = torch.zeros(num_channels, dtype=torch.int32)
        expected = fn(
            x_cpu, obs_cpu, fq_cpu, rmin_cpu, rmax_cpu, scale_cpu, zp_cpu
        )

        x_tpu = x_cpu.to(self.device)
        rmin_tpu = rmin_cpu.to(self.device)
        rmax_tpu = rmax_cpu.to(self.device)
        scale_tpu = scale_cpu.to(self.device)
        zp_tpu = zp_cpu.to(self.device)
        for t in (x_tpu, rmin_tpu, rmax_tpu, scale_tpu, zp_tpu):
          torch._dynamo.mark_dynamic(t, 0, min=2, max=16)

        actual = compiled(
            x_tpu,
            obs_cpu.to(self.device),
            fq_cpu.to(self.device),
            rmin_tpu,
            rmax_tpu,
            scale_tpu,
            zp_tpu,
        )
        for act, exp in zip(actual, expected, strict=True):
          utils.assert_close(act, exp)

  # Calls `fused_moving_avg_obs_fake_quant` rather than the helper because it
  # drops the bool `mask` output, which fails XLA TPU tile layout verification
  # with more than one bounded dimension (see `DYNAMISM_DENY_LISTS`).
  @parameterized.named_parameters(
      dict(testcase_name="per_channel", per_row_fq=True),
      dict(testcase_name="per_tensor", per_row_fq=False),
  )
  def test_fused_moving_avg_obs_fake_quant_multi_dynamic_dims(
      self, per_row_fq: bool
  ):
    def fn(x, obs_on, fq_on, rmin, rmax, scale, zp):
      rmin_c = rmin.clone()
      rmax_c = rmax.clone()
      scale_c = scale.clone()
      zp_c = zp.clone()
      out = torch.fused_moving_avg_obs_fake_quant(
          x,
          obs_on,
          fq_on,
          rmin_c,
          rmax_c,
          scale_c,
          zp_c,
          0.01,
          0,
          255,
          0,
          per_row_fq,
          False,
      )
      return out, rmin_c, rmax_c, scale_c, zp_c

    compiled = torch.compile(fn, backend="tpu")
    num_qparams = 3 if per_row_fq else 1
    obs_cpu = torch.tensor([1], dtype=torch.int64)
    rmin_cpu = torch.linspace(-2.0, -0.5, num_qparams, dtype=torch.float32)
    rmax_cpu = torch.linspace(1.0, 2.0, num_qparams, dtype=torch.float32)
    scale_cpu = torch.full((num_qparams,), 0.1, dtype=torch.float32)
    zp_cpu = torch.zeros(num_qparams, dtype=torch.int32)

    # Each shape runs the compiled function at other sizes of the bounded dims.
    for (rows, cols), fq_val in itertools.product(((4, 5), (6, 3)), (1, 0)):
      with self.subTest(shape=(3, rows, cols), fake_quant_on=fq_val):
        x_cpu = torch.linspace(
            -2.0, 2.0, 3 * rows * cols, dtype=torch.float32
        ).reshape(3, rows, cols)
        fq_cpu = torch.tensor([fq_val], dtype=torch.int64)
        expected = fn(
            x_cpu, obs_cpu, fq_cpu, rmin_cpu, rmax_cpu, scale_cpu, zp_cpu
        )
        x_tpu = x_cpu.to(self.device)
        torch._dynamo.mark_dynamic(x_tpu, 1, min=2, max=16)
        torch._dynamo.mark_dynamic(x_tpu, 2, min=2, max=16)
        actual = compiled(
            x_tpu,
            obs_cpu.to(self.device),
            fq_cpu.to(self.device),
            rmin_cpu.to(self.device),
            rmax_cpu.to(self.device),
            scale_cpu.to(self.device),
            zp_cpu.to(self.device),
        )
        for act, exp in zip(actual, expected, strict=True):
          utils.assert_close(act, exp)


class DynamicLinalgTest(seed_test_utils.RepeatableTest):

  def setUp(self):
    super().setUp()
    if not torch.accelerator.is_available():
      self.skipTest("TPU accelerator not available in this test environment.")
    tt_testing.reset_eager_state()
    self.device = torch.accelerator.current_accelerator()

  @parameterized.named_parameters(
      ("default", False),
      # `left=True, adjoint=True` triggers `lu_unpack(..., unpack_pivots=True)`
      # in backward with multiple bounded dimensions.
      ("adjoint", True),
  )
  def test_linalg_lu_solve_batched_dynamic_forward_and_backward(
      self, adjoint: bool
  ):
    def fn(lu, pivots, b):
      return torch.linalg.lu_solve(lu, pivots, b, adjoint=adjoint).sum()

    with mock.patch.object(
        _backend.dynamic_compiler,
        "DynamicCompiler",
        wraps=_backend.dynamic_compiler.DynamicCompiler,
    ) as mock_dc:
      compiled = torch.compile(fn, backend="tpu")

      for batch, n, nrhs in ((3, 4, 5), (5, 6, 7)):
        # Avoid CPU torch.linalg.lu_factor because its LAPACK call fails MSAN.
        lu_cpu = 3.0 * torch.eye(n) + 0.2 * torch.randn(batch, n, n)
        pivots_cpu = torch.randint(1, n + 1, (batch, n), dtype=torch.int32)
        b_cpu = torch.randn(batch, n, nrhs, dtype=torch.float32)

        lu = lu_cpu.to(self.device).detach().requires_grad_(True)
        pivots = pivots_cpu.to(self.device)
        b = b_cpu.to(self.device).detach().requires_grad_(True)
        lu_ref = lu_cpu.detach().clone().requires_grad_(True)
        b_ref = b_cpu.detach().clone().requires_grad_(True)

        torch._dynamo.mark_dynamic(lu, 0, min=2, max=8)
        torch._dynamo.mark_dynamic(lu, 1, min=2, max=8)
        torch._dynamo.mark_dynamic(lu, 2, min=2, max=8)
        torch._dynamo.mark_dynamic(pivots, 0, min=2, max=8)
        torch._dynamo.mark_dynamic(pivots, 1, min=2, max=8)
        torch._dynamo.mark_dynamic(b, 0, min=2, max=8)
        torch._dynamo.mark_dynamic(b, 1, min=2, max=8)
        torch._dynamo.mark_dynamic(b, 2, min=2, max=10)

        loss = compiled(lu, pivots, b)
        loss.backward()
        loss_ref = fn(lu_ref, pivots_cpu, b_ref)
        loss_ref.backward()

        utils.assert_close(loss, loss_ref, rtol=1e-4, atol=1e-4)
        utils.assert_close(lu.grad, lu_ref.grad, rtol=1e-2, atol=1e-2)
        utils.assert_close(b.grad, b_ref.grad, rtol=1e-4, atol=1e-4)

      # Both shapes run the same bounded compilation without recompiling.
      mock_dc.assert_called_once()

  @parameterized.named_parameters(
      ("complete", "complete"),
      ("reduced", "reduced"),
      ("r", "r"),
  )
  def test_linalg_qr_batched_dynamic(self, mode: str):
    def fn(a):
      return torch.linalg.qr(a, mode=mode)

    with mock.patch.object(
        _backend.dynamic_compiler,
        "DynamicCompiler",
        wraps=_backend.dynamic_compiler.DynamicCompiler,
    ) as mock_dc:
      compiled = torch.compile(fn, backend="tpu")

      for shape in ((3, 5, 3), (5, 3, 5)):
        a_cpu = torch.randn(*shape, dtype=torch.float32)
        a_tpu = a_cpu.to(self.device)
        torch._dynamo.mark_dynamic(a_tpu, 0, min=2, max=8)
        torch._dynamo.mark_dynamic(a_tpu, 1, min=2, max=10)
        torch._dynamo.mark_dynamic(a_tpu, 2, min=2, max=10)

        q_tpu, r_tpu = compiled(a_tpu)
        # Avoid CPU torch.linalg.qr because its LAPACK call fails MSAN.
        batch, m, n = shape
        k = min(m, n)
        q_shape = {
            "complete": (batch, m, m),
            "reduced": (batch, m, k),
            "r": (0,),
        }[mode]
        r_shape = (batch, m, n) if mode == "complete" else (batch, k, n)
        self.assertEqual(tuple(q_tpu.shape), q_shape)
        self.assertEqual(tuple(r_tpu.shape), r_shape)

        r_out = r_tpu.cpu()
        utils.assert_close(
            torch.tril(r_out, diagonal=-1),
            torch.zeros_like(r_out),
            rtol=1e-4,
            atol=1e-4,
        )
        if mode == "r":
          # R is unique up to row signs, so compare R^T R against A^T A.
          utils.assert_close(
              r_out.mT @ r_out, a_cpu.mT @ a_cpu, rtol=1e-4, atol=1e-4
          )
        else:
          q_out = q_tpu.cpu()
          k = q_out.shape[-1]
          eye = torch.eye(k, dtype=q_out.dtype).expand(*q_out.shape[:-2], k, k)
          utils.assert_close(q_out.mT @ q_out, eye, rtol=1e-4, atol=1e-4)
          utils.assert_close(q_out @ r_out, a_cpu, rtol=1e-4, atol=1e-4)

      # Both tall and wide shapes reuse a single bounded compilation.
      mock_dc.assert_called_once()


class DynamicCdistTest(seed_test_utils.RepeatableTest):

  def setUp(self):
    super().setUp()
    if not torch.accelerator.is_available():
      self.skipTest("TPU accelerator not available in this test environment.")
    tt_testing.reset_eager_state()
    self.device = torch.accelerator.current_accelerator()

  @parameterized.named_parameters(
      dict(
          testcase_name="x1_rows_p2",
          p=2.0,
          x1_shapes=((4, 5), (7, 5)),
          x2_shapes=((3, 5), (3, 5)),
          x1_dynamic_dims=(0,),
          x2_dynamic_dims=(),
      ),
      dict(
          testcase_name="x2_rows_p2",
          p=2.0,
          x1_shapes=((4, 5), (4, 5)),
          x2_shapes=((3, 5), (6, 5)),
          x1_dynamic_dims=(),
          x2_dynamic_dims=(0,),
      ),
      dict(
          testcase_name="both_rows_p0",
          p=0.0,
          x1_shapes=((2, 4, 3), (2, 7, 3)),
          x2_shapes=((2, 6, 3), (2, 3, 3)),
          x1_dynamic_dims=(1,),
          x2_dynamic_dims=(1,),
      ),
      dict(
          testcase_name="both_rows_p1",
          p=1.0,
          x1_shapes=((2, 4, 3), (2, 7, 3)),
          x2_shapes=((2, 6, 3), (2, 3, 3)),
          x1_dynamic_dims=(1,),
          x2_dynamic_dims=(1,),
      ),
      dict(
          testcase_name="both_rows_pinf",
          p=float("inf"),
          x1_shapes=((2, 4, 3), (2, 7, 3)),
          x2_shapes=((2, 6, 3), (2, 3, 3)),
          x1_dynamic_dims=(1,),
          x2_dynamic_dims=(1,),
      ),
      dict(
          testcase_name="both_rows_p05",
          p=0.5,
          x1_shapes=((2, 4, 3), (2, 7, 3)),
          x2_shapes=((2, 6, 3), (2, 3, 3)),
          x1_dynamic_dims=(1,),
          x2_dynamic_dims=(1,),
      ),
      dict(
          testcase_name="both_rows_p3",
          p=3.0,
          x1_shapes=((2, 4, 3), (2, 7, 3)),
          x2_shapes=((2, 6, 3), (2, 3, 3)),
          x1_dynamic_dims=(1,),
          x2_dynamic_dims=(1,),
      ),
      dict(
          testcase_name="feature_dim_p0",
          p=0.0,
          x1_shapes=((4, 5), (4, 8)),
          x2_shapes=((3, 5), (3, 8)),
          x1_dynamic_dims=(1,),
          x2_dynamic_dims=(1,),
      ),
      dict(
          testcase_name="feature_dim_p2",
          p=2.0,
          x1_shapes=((4, 5), (4, 8)),
          x2_shapes=((3, 5), (3, 8)),
          x1_dynamic_dims=(1,),
          x2_dynamic_dims=(1,),
      ),
      dict(
          testcase_name="broadcast_batch_p2",
          p=2.0,
          x1_shapes=((4, 3), (4, 3)),
          x2_shapes=((5, 6, 3), (8, 6, 3)),
          x1_dynamic_dims=(),
          x2_dynamic_dims=(0,),
      ),
      dict(
          testcase_name="singleton_batch_x2_dynamic_p2",
          p=2.0,
          x1_shapes=((1, 4, 3), (1, 4, 3)),
          x2_shapes=((5, 6, 3), (8, 6, 3)),
          x1_dynamic_dims=(),
          x2_dynamic_dims=(0,),
      ),
      dict(
          testcase_name="singleton_batch_x1_dynamic_p2",
          p=2.0,
          x1_shapes=((5, 4, 3), (8, 4, 3)),
          x2_shapes=((1, 6, 3), (1, 6, 3)),
          x1_dynamic_dims=(0,),
          x2_dynamic_dims=(),
      ),
  )
  def test_cdist_backward_dynamic_input(
      self,
      p: float,
      x1_shapes: tuple[tuple[int, ...], ...],
      x2_shapes: tuple[tuple[int, ...], ...],
      x1_dynamic_dims: tuple[int, ...],
      x2_dynamic_dims: tuple[int, ...],
  ) -> None:
    upper_bound = 10
    tol = 1e-4

    def fn(x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
      cdist = torch.cdist(
          x1, x2, p=p, compute_mode="donot_use_mm_for_euclid_dist"
      )
      return (torch.sin(cdist) + 0.5 * cdist).sum()

    with mock.patch.object(
        _backend.dynamic_compiler,
        "DynamicCompiler",
        wraps=_backend.dynamic_compiler.DynamicCompiler,
    ) as mock_dc:
      compiled = torch.compile(fn, backend="tpu")
      for x1_shape, x2_shape in zip(x1_shapes, x2_shapes, strict=True):
        x1_cpu = torch.randn(x1_shape, dtype=torch.float32)
        x2_cpu = torch.randn(x2_shape, dtype=torch.float32)
        x1_tpu = x1_cpu.to(self.device).detach().requires_grad_(True)
        x2_tpu = x2_cpu.to(self.device).detach().requires_grad_(True)
        x1_ref = x1_cpu.detach().clone().requires_grad_(True)
        x2_ref = x2_cpu.detach().clone().requires_grad_(True)

        for dim in x1_dynamic_dims:
          torch._dynamo.mark_dynamic(x1_tpu, dim, min=2, max=upper_bound)
        for dim in x2_dynamic_dims:
          torch._dynamo.mark_dynamic(x2_tpu, dim, min=2, max=upper_bound)

        loss = compiled(x1_tpu, x2_tpu)
        loss.backward()
        loss_ref = fn(x1_ref, x2_ref)
        loss_ref.backward()

        utils.assert_close(loss, loss_ref, rtol=tol, atol=tol)
        utils.assert_close(x1_tpu.grad, x1_ref.grad, rtol=tol, atol=tol)
        utils.assert_close(x2_tpu.grad, x2_ref.grad, rtol=tol, atol=tol)

      # Both shapes run the same bounded compilation without recompiling.
      mock_dc.assert_called_once()

  def test_cdist_multi_dynamic_dims_single_input(self) -> None:
    """Tests compiled cdist forward and backward when x1 has 2 dynamic dims."""
    upper_bound = 10
    tol = 1e-4

    def fn(x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
      cdist = torch.cdist(
          x1, x2, p=2.0, compute_mode="donot_use_mm_for_euclid_dist"
      )
      return (torch.sin(cdist) + 0.5 * cdist).sum()

    with mock.patch.object(
        _backend.dynamic_compiler,
        "DynamicCompiler",
        wraps=_backend.dynamic_compiler.DynamicCompiler,
    ) as mock_dc:
      compiled = torch.compile(fn, backend="tpu")
      for batch, r1, r2 in ((3, 4, 6), (5, 7, 4)):
        x1_cpu = torch.randn((batch, r1, 5), dtype=torch.float32)
        x2_cpu = torch.randn((batch, r2, 5), dtype=torch.float32)
        x1_tpu = x1_cpu.to(self.device).detach().requires_grad_(True)
        x2_tpu = x2_cpu.to(self.device).detach().requires_grad_(True)
        x1_ref = x1_cpu.detach().clone().requires_grad_(True)
        x2_ref = x2_cpu.detach().clone().requires_grad_(True)

        torch._dynamo.mark_dynamic(x1_tpu, 0, min=2, max=upper_bound)
        torch._dynamo.mark_dynamic(x1_tpu, 1, min=2, max=upper_bound)
        torch._dynamo.mark_dynamic(x2_tpu, 0, min=2, max=upper_bound)
        torch._dynamo.mark_dynamic(x2_tpu, 1, min=2, max=upper_bound)

        loss = compiled(x1_tpu, x2_tpu)
        loss.backward()
        loss_ref = fn(x1_ref, x2_ref)
        loss_ref.backward()

        utils.assert_close(loss, loss_ref, rtol=tol, atol=tol)
        utils.assert_close(x1_tpu.grad, x1_ref.grad, rtol=tol, atol=tol)
        utils.assert_close(x2_tpu.grad, x2_ref.grad, rtol=tol, atol=tol)

      # Both shapes run the same bounded compilation without recompiling.
      mock_dc.assert_called_once()


class DynamicEmbeddingBagBackwardTest(seed_test_utils.RepeatableTest):

  def setUp(self):
    super().setUp()
    if not torch.accelerator.is_available():
      self.skipTest("TPU accelerator not available in this test environment.")
    tt_testing.reset_eager_state()
    self.device = torch.accelerator.current_accelerator()

  @parameterized.named_parameters(
      dict(testcase_name="sum_psw", mode=0, scale_freq=False, use_psw=True),
      dict(
          testcase_name="sum_scale_freq", mode=0, scale_freq=True, use_psw=False
      ),
      dict(testcase_name="mean", mode=1, scale_freq=False, use_psw=False),
  )
  def test_embedding_bag_dense_backward_dynamic(
      self, mode: int, scale_freq: bool, use_psw: bool
  ):
    num_weights = 6

    def fn(grad, indices, offset2bag, bag_size, max_indices, psw):
      return torch.ops.aten._embedding_bag_dense_backward(
          grad,
          indices,
          offset2bag,
          bag_size,
          max_indices,
          num_weights,
          scale_freq,
          mode,
          psw if use_psw else None,
          2,
      )

    compile_counter = dynamo_testing.CompileCounterWithBackend("tpu")
    compiled = torch.compile(fn, backend=compile_counter)
    for n_idx, emb_dim in ((4, 3), (6, 5)):
      with self.subTest(num_indices=n_idx, emb_dim=emb_dim):
        grad_cpu = torch.randn(2, emb_dim, dtype=torch.float32)
        indices_cpu = torch.tensor([1, 2, 0, 3, 2, 4][:n_idx], dtype=torch.long)
        o2b_cpu = torch.tensor([0, 0, 1, 1, 1, 1][:n_idx], dtype=torch.long)
        bs_cpu = torch.tensor([2, n_idx - 2], dtype=torch.long)
        maxi_cpu = torch.zeros(2, dtype=torch.long)
        psw_cpu = torch.linspace(0.5, 2.0, n_idx, dtype=torch.float32)
        if scale_freq:
          # Work around upstream PyTorch CPU bug
          # (https://github.com/pytorch/pytorch/issues/190063) where
          # _embedding_bag_dense_backward_cpu divides by the wrong frequency
          # count for mixed-count indices on PyTorch < 2.14.
          unscaled = torch.ops.aten._embedding_bag_dense_backward(
              grad_cpu,
              indices_cpu,
              o2b_cpu,
              bs_cpu,
              maxi_cpu,
              num_weights,
              False,
              mode,
              psw_cpu if use_psw else None,
              2,
          )
          counts = (
              torch.bincount(indices_cpu, minlength=num_weights)
              .clamp(min=1)
              .to(torch.float32)
              .unsqueeze(1)
          )
          expected = unscaled / counts
        else:
          expected = fn(
              grad_cpu, indices_cpu, o2b_cpu, bs_cpu, maxi_cpu, psw_cpu
          )

        grad_tpu = grad_cpu.to(self.device)
        indices_tpu = indices_cpu.to(self.device)
        o2b_tpu = o2b_cpu.to(self.device)
        psw_tpu = psw_cpu.to(self.device)
        torch._dynamo.mark_dynamic(grad_tpu, 1, min=2, max=8)
        torch._dynamo.mark_dynamic(indices_tpu, 0, min=2, max=8)
        torch._dynamo.mark_dynamic(o2b_tpu, 0, min=2, max=8)
        torch._dynamo.mark_dynamic(psw_tpu, 0, min=2, max=8)
        actual = compiled(
            grad_tpu,
            indices_tpu,
            o2b_tpu,
            bs_cpu.to(self.device),
            maxi_cpu.to(self.device),
            psw_tpu,
        )
        utils.assert_close(actual.to("cpu"), expected)
    self.assertEqual(compile_counter.frame_count, 1)

  def test_embedding_bag_dense_backward_max_dynamic_batch(self):
    num_weights = 6
    emb_dim = 4

    def fn(grad, indices, offset2bag, bag_size, max_indices):
      return torch.ops.aten._embedding_bag_dense_backward(
          grad,
          indices,
          offset2bag,
          bag_size,
          max_indices,
          num_weights,
          False,
          2,
          None,
          -1,
      )

    compile_counter = dynamo_testing.CompileCounterWithBackend("tpu")
    compiled = torch.compile(fn, backend=compile_counter)
    # Use indices = [0, 1, 2, 3] so sample position == weight index for CPU
    # parity.
    indices_cpu = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    o2b_cpu = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    for num_bags in (2, 3):
      with self.subTest(num_bags=num_bags):
        grad_cpu = torch.randn(num_bags, emb_dim, dtype=torch.float32)
        bs_cpu = torch.tensor([2, 2, 0][:num_bags], dtype=torch.long)
        maxi_cpu = torch.tensor(
            [[0, 1, 0, 1], [2, 3, 2, 3], [0, 0, 0, 0]][:num_bags],
            dtype=torch.long,
        )
        expected = fn(grad_cpu, indices_cpu, o2b_cpu, bs_cpu, maxi_cpu)

        grad_tpu = grad_cpu.to(self.device)
        bs_tpu = bs_cpu.to(self.device)
        maxi_tpu = maxi_cpu.to(self.device)
        torch._dynamo.mark_dynamic(grad_tpu, 0, min=2, max=6)
        torch._dynamo.mark_dynamic(bs_tpu, 0, min=2, max=6)
        torch._dynamo.mark_dynamic(maxi_tpu, 0, min=2, max=6)
        actual = compiled(
            grad_tpu,
            indices_cpu.to(self.device),
            o2b_cpu.to(self.device),
            bs_tpu,
            maxi_tpu,
        )
        utils.assert_close(actual.to("cpu"), expected)
    self.assertEqual(compile_counter.frame_count, 1)

  @parameterized.named_parameters(
      dict(testcase_name="populated_o2b", empty_o2b=False),
      dict(testcase_name="empty_o2b", empty_o2b=True),
  )
  def test_embedding_bag_per_sample_weights_backward_dynamic(
      self, empty_o2b: bool
  ):
    def fn(grad, weight, indices, offsets, offset2bag):
      return torch.ops.aten._embedding_bag_per_sample_weights_backward(
          grad, weight, indices, offsets, offset2bag, 0, 2
      )

    compile_counter = dynamo_testing.CompileCounterWithBackend("tpu")
    compiled = torch.compile(fn, backend=compile_counter)
    for n_idx, emb_dim in ((4, 3), (6, 5)):
      with self.subTest(num_indices=n_idx, emb_dim=emb_dim):
        grad_cpu = torch.randn(2, emb_dim, dtype=torch.float32)
        weight_cpu = torch.randn(6, emb_dim, dtype=torch.float32)
        indices_cpu = torch.tensor([1, 2, 0, 3, 2, 4][:n_idx], dtype=torch.long)
        offsets_cpu = torch.tensor([0, 2], dtype=torch.long)
        o2b_cpu = (
            torch.empty(0, dtype=torch.long)
            if empty_o2b
            else torch.tensor([0, 0, 1, 1, 1, 1][:n_idx], dtype=torch.long)
        )
        expected = fn(grad_cpu, weight_cpu, indices_cpu, offsets_cpu, o2b_cpu)

        grad_tpu = grad_cpu.to(self.device)
        weight_tpu = weight_cpu.to(self.device)
        indices_tpu = indices_cpu.to(self.device)
        offsets_tpu = offsets_cpu.to(self.device)
        o2b_tpu = o2b_cpu.to(self.device)
        torch._dynamo.mark_dynamic(grad_tpu, 1, min=2, max=8)
        torch._dynamo.mark_dynamic(weight_tpu, 1, min=2, max=8)
        torch._dynamo.mark_dynamic(indices_tpu, 0, min=2, max=8)
        if empty_o2b:
          torch._dynamo.mark_dynamic(offsets_tpu, 0, min=2, max=4)
        else:
          torch._dynamo.mark_dynamic(o2b_tpu, 0, min=2, max=8)
        actual = compiled(
            grad_tpu,
            weight_tpu,
            indices_tpu,
            offsets_tpu,
            o2b_tpu,
        )
        utils.assert_close(actual.to("cpu"), expected)
    self.assertEqual(compile_counter.frame_count, 1)


class DynamicAvgPoolTest(seed_test_utils.RepeatableTest):

  def setUp(self):
    super().setUp()
    if not torch.accelerator.is_available():
      self.skipTest("TPU accelerator not available in this test environment.")
    tt_testing.reset_eager_state()
    self.device = torch.accelerator.current_accelerator()

  @parameterized.named_parameters(
      dict(
          testcase_name="adaptive_avg_pool2d_non_divisible",
          pool_fn=torch.nn.functional.adaptive_avg_pool2d,
          spatial_shape=(5, 7),
          output_size=(2, 3),
      ),
      dict(
          testcase_name="adaptive_avg_pool2d_divisible",
          pool_fn=torch.nn.functional.adaptive_avg_pool2d,
          spatial_shape=(6, 8),
          output_size=(2, 4),
      ),
      dict(
          testcase_name="adaptive_avg_pool3d_non_divisible",
          pool_fn=torch.nn.functional.adaptive_avg_pool3d,
          spatial_shape=(4, 5, 4),
          output_size=(3, 2, 3),
      ),
      dict(
          testcase_name="adaptive_avg_pool3d_divisible",
          pool_fn=torch.nn.functional.adaptive_avg_pool3d,
          spatial_shape=(4, 6, 4),
          output_size=(2, 3, 2),
      ),
  )
  def test_adaptive_avg_pool_multi_dynamic_dims_and_grad(
      self,
      pool_fn,
      spatial_shape: tuple[int, ...],
      output_size: tuple[int, ...],
  ) -> None:
    def fn(x: torch.Tensor) -> torch.Tensor:
      return pool_fn(x, output_size)

    compiled = torch.compile(fn, backend="tpu")

    def check(batch: int, channels: int, mark: bool) -> None:
      x_cpu = torch.randn(batch, channels, *spatial_shape, requires_grad=True)
      expected = fn(x_cpu)
      grad_out = torch.randn_like(expected)
      expected.backward(grad_out)

      x_tpu = x_cpu.detach().to(self.device).requires_grad_(True)
      if mark:
        torch._dynamo.mark_dynamic(x_tpu, 0, min=2, max=8)
        torch._dynamo.mark_dynamic(x_tpu, 1, min=2, max=8)
      actual = compiled(x_tpu)
      utils.assert_close(actual.to("cpu"), expected)
      actual.backward(grad_out.to(self.device))
      utils.assert_close(x_tpu.grad.to("cpu"), x_cpu.grad)

    check(4, 3, mark=True)
    with torch._dynamo.config.patch(error_on_recompile=True):
      check(2, 5, mark=False)

  def test_avg_pool2d_3d_unbatched_multi_dynamic_dims_and_grad(self) -> None:
    def fn(x: torch.Tensor) -> torch.Tensor:
      # Use stride=1 so PyTorch < 2.12's div_rtn meta formula does not emit a
      # parity guard on height that rejects the [4, 12] mark_dynamic range.
      return torch.nn.functional.avg_pool2d(
          x, kernel_size=3, stride=1, padding=1, count_include_pad=False
      )

    compiled = torch.compile(fn, backend="tpu")

    def check(channels: int, height: int, mark: bool) -> None:
      x_cpu = torch.randn(channels, height, 8, requires_grad=True)
      expected = fn(x_cpu)
      grad_out = torch.randn_like(expected)
      expected.backward(grad_out)

      x_tpu = x_cpu.detach().to(self.device).requires_grad_(True)
      if mark:
        torch._dynamo.mark_dynamic(x_tpu, 0, min=2, max=8)
        torch._dynamo.mark_dynamic(x_tpu, 1, min=4, max=12)
      actual = compiled(x_tpu)
      utils.assert_close(actual.to("cpu"), expected)
      actual.backward(grad_out.to(self.device))
      utils.assert_close(x_tpu.grad.to("cpu"), x_cpu.grad)

    check(3, 6, mark=True)
    with torch._dynamo.config.patch(error_on_recompile=True):
      check(5, 9, mark=False)


@utils.skip_if_torch_lt((2, 16), require_attr="nn.functional.scaled_addmm")
class DynamicScaledAddmmTest(seed_test_utils.RepeatableTest):

  def setUp(self):
    super().setUp()
    if not torch.accelerator.is_available():
      self.skipTest("TPU accelerator not available in this test environment.")
    tt_testing.reset_eager_state()
    torch._dynamo.reset()
    self.device = torch.accelerator.current_accelerator()

  @parameterized.named_parameters(
      ("tensorwise_functional", "tensorwise", False),
      ("tensorwise_inplace", "tensorwise", True),
      ("rowwise_2d_functional", "rowwise_2d", False),
      ("blockwise_1x32_inplace", "blockwise_1x32", True),
      ("zero_alpha_beta_nan_inplace", "zero_nan", True),
  )
  def test_scaled_addmm_dynamic(self, mode: str, inplace: bool):
    scaling_type = torch.nn.functional.ScalingType
    swizzle_type = torch.nn.functional.SwizzleType
    is_zero = mode == "zero_nan"
    is_bw = mode == "blockwise_1x32"
    alpha, beta = (0.0, 0.0) if is_zero else (1.25, -0.5)
    recipe = {
        "tensorwise": scaling_type.TensorWise,
        "zero_nan": scaling_type.TensorWise,
        "rowwise_2d": scaling_type.RowWise,
        "blockwise_1x32": scaling_type.BlockWise1x32,
    }[mode]

    def fn(inp, mat1, mat2, scale_a, scale_b):
      op = (
          torch.nn.functional.scaled_addmm_
          if inplace
          else torch.nn.functional.scaled_addmm
      )
      extra = (
          dict(
              swizzle_a=swizzle_type.NO_SWIZZLE,
              swizzle_b=swizzle_type.NO_SWIZZLE,
          )
          if is_bw
          else {}
      )
      return op(
          inp,
          mat1,
          mat2,
          scale_a,
          recipe,
          scale_b,
          recipe,
          beta=beta,
          alpha=alpha,
          **extra,
      )

    compile_counter = dynamo_testing.CompileCounterWithBackend("tpu")
    compiled = torch.compile(fn, backend=compile_counter, fullgraph=True)

    shapes = (
        ((8, 64, 12), (16, 64, 24))
        if is_bw
        else (
            ((6, 16, 16), (14, 16, 16))
            if is_zero
            else ((8, 12, 16), (16, 20, 8))
        )
    )
    for m, k, n in shapes:
      with self.subTest(m=m, k=k, n=n):
        if is_zero:
          inp = torch.full(
              (m, n), float("nan"), dtype=torch.bfloat16, device=self.device
          )
          mat1 = torch.full(
              (m, k),
              float("nan"),
              dtype=torch.float8_e4m3fn,
              device=self.device,
          )
          mat2 = torch.full(
              (k, n),
              float("nan"),
              dtype=torch.float8_e4m3fn,
              device=self.device,
          )
          sa = torch.full(
              (1,), float("nan"), dtype=torch.float32, device=self.device
          )
          sb = torch.full(
              (1,), float("nan"), dtype=torch.float32, device=self.device
          )
          expected = torch.zeros((m, n), dtype=torch.bfloat16)
          torch._dynamo.mark_dynamic(inp, 0, min=2, max=32)
          torch._dynamo.mark_dynamic(mat1, 0, min=2, max=32)
        else:
          inp_cpu = torch.randn(m, n, dtype=torch.bfloat16)
          mat1_cpu = torch.randn(m, k, dtype=torch.float32).to(
              torch.float8_e4m3fn
          )
          mat2_cpu = torch.randn(k, n, dtype=torch.float32).to(
              torch.float8_e4m3fn
          )
          if mode == "tensorwise":
            sa_cpu = torch.tensor([1.5], dtype=torch.float32)
            sb_cpu = torch.tensor([0.5], dtype=torch.float32)
            mm_ref = (mat1_cpu.float() * sa_cpu) @ (mat2_cpu.float() * sb_cpu)
          elif mode == "rowwise_2d":
            sa_cpu = torch.rand(m, 1, dtype=torch.float32) + 0.5
            sb_cpu = torch.rand(1, n, dtype=torch.float32) + 0.5
            mm_ref = (mat1_cpu.float() * sa_cpu) @ (mat2_cpu.float() * sb_cpu)
          else:
            k_blk = k // 32
            sa_cpu = (
                2.0 ** torch.randint(-1, 2, (m, k_blk), dtype=torch.float32)
            ).to(torch.float8_e8m0fnu)
            sb_cpu = (
                2.0 ** torch.randint(-1, 2, (k_blk, n), dtype=torch.float32)
            ).to(torch.float8_e8m0fnu)
            mm_ref = (
                mat1_cpu.float() * sa_cpu.float().repeat_interleave(32, dim=1)
            ) @ (mat2_cpu.float() * sb_cpu.float().repeat_interleave(32, dim=0))
          expected = (beta * inp_cpu.float() + alpha * mm_ref).to(
              torch.bfloat16
          )
          inp, mat1, mat2, sa, sb = (
              t.to(self.device)
              for t in (inp_cpu, mat1_cpu, mat2_cpu, sa_cpu, sb_cpu)
          )
          for t, dim in ((inp, 0), (inp, 1), (mat1, 0), (mat2, 1)):
            torch._dynamo.mark_dynamic(t, dim, min=4, max=32)
          if not is_bw:
            torch._dynamo.mark_dynamic(mat1, 1, min=4, max=32)
            torch._dynamo.mark_dynamic(mat2, 0, min=4, max=32)
          if mode in ("rowwise_2d", "blockwise_1x32"):
            torch._dynamo.mark_dynamic(sa, 0, min=4, max=32)
            torch._dynamo.mark_dynamic(sb, 1, min=4, max=32)

        actual = compiled(inp, mat1, mat2, sa, sb)
        if inplace:
          self.assertIs(actual, inp)
        utils.assert_close(
            actual.cpu().float(),
            expected.float(),
            atol=0 if is_zero else 5e-2,
            rtol=0 if is_zero else 2e-2,
        )

    self.assertEqual(compile_counter.frame_count, 1)

  def test_scaled_mm_v2_empty_k_dynamic_m_n_bias(self):
    def fn(mat1_full, mat2_full, scale_a, scale_b, bias):
      return torch._scaled_mm_v2(
          mat1_full[:, :0],
          mat2_full[:0, :],
          [scale_a],
          [0],
          [0],
          [scale_b],
          [0],
          [0],
          bias,
          torch.bfloat16,
      )

    compile_counter = dynamo_testing.CompileCounterWithBackend("tpu")
    compiled = torch.compile(fn, backend=compile_counter, fullgraph=True)

    for m, n in ((6, 8), (14, 20)):
      with self.subTest(m=m, n=n):
        mat1_full = torch.empty(
            (m, 4), dtype=torch.float8_e4m3fn, device=self.device
        )
        mat2_full = torch.empty(
            (4, n), dtype=torch.float8_e4m3fn, device=self.device
        )
        sa = torch.ones((1,), dtype=torch.float32, device=self.device)
        sb = torch.ones((1,), dtype=torch.float32, device=self.device)
        bias_cpu = torch.randn(n, dtype=torch.bfloat16)
        bias = bias_cpu.to(self.device)
        torch._dynamo.mark_dynamic(mat1_full, 0, min=2, max=32)
        torch._dynamo.mark_dynamic(mat2_full, 1, min=2, max=32)
        torch._dynamo.mark_dynamic(bias, 0, min=2, max=32)

        actual = compiled(mat1_full, mat2_full, sa, sb, bias)
        self.assertEqual(actual.shape, torch.Size([m, n]))
        utils.assert_close(
            actual.cpu(),
            bias_cpu.unsqueeze(0).expand(m, n).contiguous(),
            rtol=0,
            atol=0,
        )

    self.assertEqual(compile_counter.frame_count, 1)


class DynamicMedianTest(seed_test_utils.RepeatableTest):

  def setUp(self):
    super().setUp()
    if not torch.accelerator.is_available():
      self.skipTest("TPU accelerator not available in this test environment.")
    tt_testing.reset_eager_state()
    self.device = torch.accelerator.current_accelerator()

  @parameterized.named_parameters(
      ("unary_two_bounded", ((3, 3), (5, 6)), (0, 1), None, False),
      ("middle_dim_drop", ((3, 5, 3), (5, 5, 6)), (0, 2), 1, False),
      ("all_three_bounded_drop", ((3, 3, 3), (5, 6, 7)), (0, 1, 2), 2, False),
      ("all_three_bounded_keep", ((3, 3, 3), (5, 6, 7)), (0, 1, 2), 2, True),
  )
  def test_median_multi_bounded_dynamic_dims(
      self, shapes, dynamic_dims, reduce_dim, keepdim
  ):
    if reduce_dim is None:
      fn = torch.median
    else:
      fn = functools.partial(torch.median, dim=reduce_dim, keepdim=keepdim)
    compile_counter = dynamo_testing.CompileCounterWithBackend("tpu")
    compiled_fn = torch.compile(fn, backend=compile_counter, fullgraph=True)

    for shape in shapes:
      x_cpu = (
          torch.randperm(math.prod(shape), dtype=torch.int64)
          .to(torch.float32)
          .reshape(shape)
      )
      x_tpu = x_cpu.to(self.device)
      for dim in dynamic_dims:
        torch._dynamo.mark_dynamic(x_tpu, dim, min=2, max=8)
      if reduce_dim is None:
        utils.assert_close(compiled_fn(x_tpu).cpu(), fn(x_cpu))
      else:
        expected_vals, expected_inds = fn(x_cpu)
        vals_tpu, inds_tpu = compiled_fn(x_tpu)
        utils.assert_close(vals_tpu.cpu(), expected_vals)
        utils.assert_close(inds_tpu.cpu(), expected_inds)
    self.assertEqual(compile_counter.frame_count, 1)

  def test_median_bounded_dynamic_ninf_and_nan(self):
    nan = float("nan")
    inf = float("inf")
    ninf = float("-inf")
    compile_counter = dynamo_testing.CompileCounterWithBackend("tpu")
    compiled_fn = torch.compile(
        functools.partial(torch.median, dim=1),
        backend=compile_counter,
        fullgraph=True,
    )
    cases = (
        (
            [
                [ninf, ninf, 1.0, 2.0],
                [1.0, nan, 3.0, 4.0],
                [ninf, 1.0, inf, 2.0],
            ],
            [0, 1, 1],
        ),
        (
            [
                [ninf, ninf, ninf, 1.0, 2.0],
                [1.0, 3.0, nan, 4.0, 5.0],
                [ninf, 0.0, 1.0, inf, 2.0],
            ],
            [0, 2, 2],
        ),
    )
    for rows, expected_inds in cases:
      x_tpu = torch.tensor(rows, dtype=torch.float32, device=self.device)
      torch._dynamo.mark_dynamic(x_tpu, 1, min=2, max=8)
      vals_tpu, inds_tpu = compiled_fn(x_tpu)
      vals_cpu = vals_tpu.cpu()
      self.assertEqual(vals_cpu[0].item(), ninf)
      self.assertTrue(torch.isnan(vals_cpu[1]).item())
      self.assertEqual(vals_cpu[2].item(), 1.0)
      utils.assert_close(
          inds_tpu.cpu(), torch.tensor(expected_inds, dtype=torch.int64)
      )
    self.assertEqual(compile_counter.frame_count, 1)


if __name__ == "__main__":
  absltest.main()
