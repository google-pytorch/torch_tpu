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

from collections.abc import Sequence
import ctypes
import math
import sys
import types
from typing import Any
import unittest

from absl.testing import absltest
import torch
from torch_tpu._internal import dynamism
from torch_tpu._internal.utils import test_fixtures
from torch_tpu._internal.utils import test_utils
from torch_tpu._internal.utils import utils
from tests import seed_test_utils


def fwd(
    idx: int,
    depth: int,
    module: torch.nn.Module,
    args: tuple[torch.Tensor, ...],
    output: torch.Tensor | tuple[torch.Tensor, ...] | Any | None = None,
    /,
) -> utils.Event:
  """Helper to compactly create an ActivationTracer forward log event.

  Args:
    idx: The index of the event.
    depth: The depth of the event.
    module: The module of the event.
    args: The arguments of the event.
    output: The output of the event.

  Returns:
    An ActivationTracer forward log event.
  """
  if output is None:
    return dict(idx=idx, depth=depth, module=module, args=args)
  return dict(idx=idx, depth=depth, module=module, args=args, output=output)


def bwd(
    idx: int,
    depth: int,
    module: torch.nn.Module,
    grad_output: tuple[torch.Tensor, ...],
    grad_input: tuple[torch.Tensor, ...] | None = None,
    /,
) -> utils.Event:
  """Helper to compactly create an ActivationTracer backward log event.

  Args:
    idx: The index of the event.
    depth: The depth of the event.
    module: The module of the event.
    grad_output: The gradient output of the event.
    grad_input: The gradient inputs of the event.

  Returns:
    An ActivationTracer backward log event.
  """
  if grad_input is None:
    return dict(idx=idx, depth=depth, module=module, grad_output=grad_output)
  return dict(
      idx=idx,
      depth=depth,
      module=module,
      grad_output=grad_output,
      grad_input=grad_input,
  )


class AllTest(seed_test_utils.RepeatableTest):
  """Tests various functions in utils.py."""

  def setUp(self):
    super().setUp()
    self.device = torch.device("tpu")

  def test_compare_strict_mode(self):
    t_tpu = torch.arange(8).reshape((4, 2)).to(torch.float32)
    t_cpu = torch.arange(8).reshape((4, 2)).to(torch.float32)
    test_utils.assert_close(
        t_tpu, t_cpu, check_value=test_utils.CheckValueMode.STRICT
    )

    t_cpu[0, 1] += 0.1
    with self.assertRaises(AssertionError) as cm:
      test_utils.assert_close(
          t_tpu,
          t_cpu,
          rtol=1e-6,
          atol=1e-6,
          check_value=test_utils.CheckValueMode.STRICT,
      )
    self.assertIn("Tolerance Suggestions:", str(cm.exception))
    self.assertIn("Optimal tight tolerances", str(cm.exception))
    self.assertIn("atol >= 0.0 (0.0e+00)", str(cm.exception))

  def test_compare_loose_mode(self):
    t_tpu = torch.arange(8).reshape((4, 2)).to(torch.float32)
    t_cpu = torch.arange(8).reshape((4, 2)).to(torch.float32)
    test_utils.assert_close(t_tpu, t_cpu)

    t_cpu[0, 1] += 0.1
    with self.assertRaises(AssertionError) as cm:
      test_utils.assert_close(
          t_tpu,
          t_cpu,
          rtol=1e-6,
          atol=1e-6,
      )
    self.assertIn("Tolerance Suggestions:", str(cm.exception))
    self.assertIn("Optimal tight tolerances", str(cm.exception))
    self.assertIn("atol >= 0.0 (0.0e+00)", str(cm.exception))

  def test_check_value_loose_mode_raises_value_error(self):
    t_tpu = torch.arange(8).reshape((4, 2)).to(torch.float32)
    t_cpu = torch.arange(8).reshape((4, 2)).to(torch.float32)
    with self.assertRaises(ValueError) as cm:  # pylint: disable=g-error-prone-assert-raises
      test_utils.assert_close(
          t_tpu, t_cpu, check_value=test_utils.CheckValueMode.LOOSE
      )
    self.assertIn("LOOSE mode is the default", str(cm.exception))

  def test_compute_optimal_tolerances_case1_expected_le_1(self):
    # |e| <= 1: atol = |a - e| * 1.2, rtol = 0.0
    actual = torch.tensor([0.52, 0.8])
    expected = torch.tensor([0.50, 0.8])
    atol, rtol = test_utils.compute_optimal_tolerances(actual, expected)
    self.assertAlmostEqual(atol, 0.02 * 1.2, places=5)
    self.assertEqual(rtol, 0.0)

  def test_compute_optimal_tolerances_case2_expected_gt_1(self):
    # |e| > 1: atol = 0.0, rtol = (|a - e| / |e|) * 1.2
    actual = torch.tensor([11.0, 10.0])
    expected = torch.tensor([10.0, 10.0])
    atol, rtol = test_utils.compute_optimal_tolerances(actual, expected)
    self.assertEqual(atol, 0.0)
    self.assertAlmostEqual(rtol, (1.0 / 10.0) * 1.2, places=5)

  def test_compute_optimal_tolerances_mixed_and_zero(self):
    # Element 1 (e=0 <= 1): diff=0.1 -> atol_1=0.1, rtol_1=0
    # Element 2 (e=10 > 1): diff=0.5 -> atol_2=0, rtol_2=0.05
    actual = torch.tensor([0.1, 10.5])
    expected = torch.tensor([0.0, 10.0])
    atol, rtol = test_utils.compute_optimal_tolerances(actual, expected)
    self.assertAlmostEqual(atol, 0.1 * 1.2, places=5)
    self.assertAlmostEqual(rtol, 0.05 * 1.2, places=5)

  def test_compute_optimal_tolerances_boundary_exact_one(self):
    # |e| = 1.0 falls under Case 1 (|e| <= 1): atol = |a - e| * 1.2, rtol = 0.0
    actual = torch.tensor([1.05])
    expected = torch.tensor([1.00])
    atol, rtol = test_utils.compute_optimal_tolerances(actual, expected)
    self.assertAlmostEqual(atol, 0.05 * 1.2, places=5)
    self.assertEqual(rtol, 0.0)

  def test_compute_optimal_tolerances_bfloat16_precision(self):
    # Verifies float64 promotion calculates exact difference of bfloat16 values
    actual = torch.tensor([0.52], dtype=torch.bfloat16)
    expected = torch.tensor([0.50], dtype=torch.bfloat16)
    atol, rtol = test_utils.compute_optimal_tolerances(actual, expected)
    diff_exact = float(actual.to(torch.float64) - expected.to(torch.float64))
    self.assertAlmostEqual(atol, diff_exact * 1.2, places=5)
    self.assertEqual(rtol, 0.0)

  def test_compute_optimal_tolerances_unmatched_nan_handling(self):
    actual = torch.tensor([float("nan"), 1.0])
    expected = torch.tensor([0.5, 1.0])
    atol, rtol = test_utils.compute_optimal_tolerances(actual, expected)
    self.assertTrue(math.isnan(atol))
    self.assertTrue(math.isnan(rtol))

  def test_compute_optimal_tolerances_matching_nan_handling(self):
    # Matching NaNs should be ignored, and tolerances computed on valid numbers
    actual = torch.tensor([float("nan"), 0.52])
    expected = torch.tensor([float("nan"), 0.50])
    atol, rtol = test_utils.compute_optimal_tolerances(actual, expected)
    self.assertAlmostEqual(atol, 0.02 * 1.2, places=5)
    self.assertEqual(rtol, 0.0)

  def test_compute_optimal_tolerances_upward_rounding(self):
    # Verifies upward rounding guarantees atol >= safety_factor * diff without
    # truncation loss.
    actual = torch.tensor([0.52], dtype=torch.float64)
    expected = torch.tensor([0.50], dtype=torch.float64)
    atol, rtol = test_utils.compute_optimal_tolerances(actual, expected)
    diff = float((actual - expected).item())
    self.assertGreaterEqual(atol, diff * 1.2)
    self.assertEqual(rtol, 0.0)

  def test_compute_optimal_tolerances_inf_handling(self):
    actual = torch.tensor([100.0])
    expected = torch.tensor([float("inf")])
    atol, rtol = test_utils.compute_optimal_tolerances(actual, expected)
    self.assertTrue(math.isinf(atol))
    self.assertTrue(math.isinf(rtol))

  def test_compute_optimal_tolerances_multi_run(self):
    actual_seq = [
        torch.tensor([0.52], dtype=torch.float64),
        torch.tensor([11.0], dtype=torch.float64),
    ]  # atol=0.02, rtol=0
    expected_seq = [
        torch.tensor([0.50], dtype=torch.float64),
        torch.tensor([10.0], dtype=torch.float64),
    ]  # atol=0, rtol=0.1
    atol, rtol = test_utils.compute_optimal_tolerances(actual_seq, expected_seq)
    self.assertGreaterEqual(atol, 0.02 * 1.2)
    self.assertGreaterEqual(rtol, 0.1 * 1.2)

  def test_compute_optimal_tolerances_sequence_nan_propagation(self):
    actual = [torch.tensor([0.52]), torch.tensor([float("nan")])]
    expected = [torch.tensor([0.50]), torch.tensor([1.0])]
    atol, rtol = test_utils.compute_optimal_tolerances(actual, expected)
    self.assertTrue(math.isnan(atol))
    self.assertTrue(math.isnan(rtol))

  def test_compute_optimal_tolerances_multi_run_nan_propagation(self):
    actual_seq = [
        torch.tensor([0.52], dtype=torch.float64),
        torch.tensor([float("nan")], dtype=torch.float64),
    ]
    expected_seq = [
        torch.tensor([0.50], dtype=torch.float64),
        torch.tensor([1.0], dtype=torch.float64),
    ]
    atol, rtol = test_utils.compute_optimal_tolerances(actual_seq, expected_seq)
    self.assertTrue(math.isnan(atol))
    self.assertTrue(math.isnan(rtol))

  def test_compute_optimal_tolerances_sequence_mismatch(self):
    actual = [torch.tensor([1.0]), torch.tensor([2.0])]
    expected = [torch.tensor([1.0])]
    with self.assertRaises(AssertionError):
      test_utils.compute_optimal_tolerances(actual, expected)

  def test_model_shlo_dyn(self):

    class AddModule(torch.nn.Module):

      def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch.add(x, y)

    model = AddModule().to(self.device)
    arg1 = torch.ones((128, 128))
    arg2 = torch.ones((128, 128))
    arg1 = arg1.to(self.device)
    arg2 = arg2.to(self.device)
    dynamism.mark_dynamic(arg1, 0, 2, 256)
    dynamism.mark_dynamic(arg2, 0, 2, 256)
    model_str = utils.format_model(model, arg1, arg2, shlo=True)
    self.assertIn("tensor<?x128xf32, #stablehlo.bounds<256, ?>>", model_str)

  def test_assert_close_with_callable_atol_success(self):
    t1 = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], device=self.device)
    t2 = torch.tensor([[1.1, 2.0, 3.0], [4.2, 5.0, 6.0]])
    test_utils.assert_close(
        actual=t1, expected=t2, atol=lambda x: 0.25 if x > 3 else 0.15
    )

  def test_assert_close_with_callable_atol_failure(self):
    t1 = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    t2 = torch.tensor([[1.1, 2.0, 3.0], [4.2, 5.0, 6.0]], device=self.device)
    with self.assertRaises(AssertionError):
      test_utils.assert_close(
          actual=t1, expected=t2, atol=lambda x: 0.05 if x > 3 else 0.2
      )

  def test_model_shlo(self):
    class RoundModule(torch.nn.Module):

      def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.round(x, decimals=1)

    model = RoundModule().to(self.device)
    args = torch.tensor(123.456, device=self.device)
    model_str = utils.format_model(
        model, args, params=True, pt=True, aten=True, shlo=True
    )
    self.assertIn("Parameters: 0", model_str)  # params=True
    self.assertIn("Estimated Memory", model_str)  # params=True
    self.assertIn("RoundModule()", model_str)  # pt=True
    self.assertIn("  aten.round.decimals: 1", model_str)  # aten=True
    self.assertIn("func.func @main", model_str)  # shlo=True
    self.assertIn("stablehlo.round_nearest", model_str)  # shlo=True

  def test_function_shlo(self):
    def foo(x):
      return x + 1

    args = torch.tensor(123.456)
    model_str = utils.format_model(
        foo, args, params=True, pt=True, aten=True, shlo=True
    )
    self.assertIn("Parameters: 0", model_str)  # params=True
    self.assertIn("Estimated Memory", model_str)  # params=True
    self.assertIn("class foo(torch.nn.Module)", model_str)  # pt=True
    self.assertIn("  aten.add.Tensor: 1", model_str)  # aten=True
    self.assertIn("func.func @main", model_str)  # shlo=True
    self.assertIn("stablehlo.add", model_str)  # shlo=True

  def test_function_list_inputs(self):
    def foo(x):
      return torch._foreach_sqrt(x)

    args = [torch.tensor(123.456), torch.tensor(456.789)]
    model_str = utils.format_model(
        foo, args, params=True, pt=True, aten=True, shlo=True
    )
    self.assertIn("torch.ops.aten._foreach_sqrt", model_str)  # aten=True
    self.assertIn("func.func @main", model_str)  # shlo=True
    self.assertIn("stablehlo.sqrt", model_str)  # shlo=True

  def test_input_metadata(self):
    inputs = [
        torch.tensor(1.0),
        torch.arange(10),
        torch.zeros(10, 10),
        None,
        "string_val",
        10,
    ]
    metadata = utils.InputMetadata(inputs)
    metadata_str = str(metadata)
    self.assertIn(
        "torch.tensor(...(), dtype=torch.float32, device='cpu')", metadata_str
    )
    self.assertIn(
        "torch.tensor(...(10,), dtype=torch.int64, device='cpu')", metadata_str
    )
    self.assertIn(
        "torch.tensor(...(10, 10), dtype=torch.float32, device='cpu')",
        metadata_str,
    )
    self.assertIn("None", metadata_str)
    self.assertIn("string_val", metadata_str)
    self.assertIn("10", metadata_str)

  def test_format_tensor(self):
    x = torch.Tensor([[0, 1], [2, 3]])
    tensor_str = utils.format_tensor(x)
    self.assertIn("Shape (Size):     torch.Size([2, 2])", tensor_str)
    self.assertIn("Number of Dims:   2", tensor_str)
    self.assertIn("Data Type (dtype):torch.float32", tensor_str)
    self.assertIn("Device:           cpu", tensor_str)
    self.assertIn("Requires Grad:    False", tensor_str)
    self.assertIn("Memory Layout:    torch.strided", tensor_str)
    self.assertIn("Is a Leaf:        True", tensor_str)
    self.assertIn("Memory Usage (B): 16", tensor_str)
    self.assertIn("Strides:          (2, 1)", tensor_str)
    self.assertIn("Gradient Function: None (or is a leaf tensor)", tensor_str)

    tensor_str = utils.format_tensor(x, data=True)
    self.assertIn("[0., 1.]", tensor_str)
    self.assertIn("[2., 3.]", tensor_str)

  def test_print_multiple_tensor_inputs(self):
    class MultiModule(torch.nn.Module):

      def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch.add(x, y)

    model = MultiModule()
    x = torch.Tensor([[0, 1], [2, 3]])
    y = torch.Tensor([[0, 1], [2, 3]])
    model_str = utils.format_model(model, x, y, params=True)
    self.assertIn("Parameters: 0, Trainable: 0", model_str)

  def test_op_tracer_as_decorator(self):
    """Tests the decorator example code in the docstring of OpTracer."""
    tracer = utils.OpTracer()

    @tracer
    def f(x):
      return x**0.5

    _ = f(torch.tensor(2.0))

    self.assertLen(tracer.ops_log, 1)
    self.assertIn("aten", tracer.ops_log)
    self.assertIn("pow", "".join(tracer.ops_log["aten"].keys()))

  def test_op_tracer_as_wrapper(self):
    """Tests the wrapper example code in the docstring of OpTracer."""

    def f(x):
      return x**0.5

    tracer = utils.OpTracer()
    wrapper = tracer(f)
    _ = wrapper(torch.tensor(2.0))

    self.assertLen(tracer.ops_log, 1)
    self.assertIn("aten", tracer.ops_log)
    self.assertIn("pow", "".join(tracer.ops_log["aten"].keys()))

  def test_op_tracer_as_context_manager(self):
    """Tests the context manager example code in the docstring of OpTracer."""
    x = torch.tensor(2.0)
    with utils.OpTracer() as tracer:
      _ = x**0.5

    self.assertLen(tracer.ops_log, 1)
    self.assertIn("aten", tracer.ops_log)
    self.assertIn("pow", "".join(tracer.ops_log["aten"].keys()))

  def test_aten_count(self):
    """Tests that the number of aten ops is counted correctly."""

    class MultiModule(torch.nn.Module):

      def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        for _ in range(1000):
          x = torch.add(x, y)
        return x

    with utils.OpTracer() as tracer:
      model = MultiModule()
      model(torch.Tensor(1), torch.Tensor(1))

    # 2 empty tensor inits and 1000 adds:
    self.assertEqual(tracer.num_atens(), 1002)

  def test_print_tensor_summary(self):
    """Tests the get_tensor_summary method."""
    tensor = torch.tensor(1.0, dtype=torch.bfloat16, requires_grad=True)
    summary = utils.get_tensor_summary(tensor)
    self.assertIn("()", summary)  # Empty parens is shape of a scalar.
    self.assertIn(
        "Min: 1.00  Max: 1.00  Mean: 1.00  Var: 0.00  Grad:Y", summary
    )

  def test_print_tensor_summary_on_empty_tensor(self):
    """Tests the get_tensor_summary method."""
    tensor = torch.tensor(())
    summary = utils.get_tensor_summary(tensor)
    self.assertIn("Min:n/a", summary)

  def test_print_tensor_summary_no_data(self):
    """Tests the get_tensor_summary method."""
    tensor = torch.tensor(1.0, dtype=torch.bfloat16, requires_grad=True)
    summary = utils.get_tensor_summary(tensor, data=False)
    self.assertEqual(
        "torch.tensor(...(), dtype=torch.bfloat16, device='cpu',"
        " requires_grad=True)",
        summary,
    )

  def assert_logs_equal(
      self,
      actual: Sequence[utils.Event],
      expected: Sequence[utils.Event],
  ) -> None:
    """Helper to check equality of ActivationTracer logs.

    Args:
      actual: The actual logs.
      expected: The expected logs.

    Raises:
      absl.testing.absltest.TestCase.failureException: If the logs differ.
      # ABSLTEST_OK=Reference to absltest.TestCase
    """
    self.assertEqual(len(actual), len(expected))
    for actual_event, expected_event in zip(actual, expected):
      self.assert_events_equal(actual_event, expected_event)

  def assert_events_equal(
      self, actual: utils.Event, expected: utils.Event
  ) -> None:
    """Helper to check equality of ActivationTracer log events.

    Ignores the 'time' key, and for compactness, allows a missing 'kwargs' key
    to be equivalent to {'kwargs': {}}.

    Args:
      actual: The actual event to check.
      expected: The expected event to check against.

    Raises:
      absl.testing.absltest.TestCase.failureException: If the events differ.
      # ABSLTEST_OK=Reference to absltest.TestCase
    """
    # Ignore "time" and handle "kwargs" specially.
    self.assertEqual(
        actual.keys() - {"time", "kwargs"}, expected.keys() - {"kwargs"}
    )
    self.assertIs(actual["module"], expected["module"])
    self.assertEqual(actual["depth"], expected["depth"])
    self.assertEqual(actual["idx"], expected["idx"])
    for key in ("args", "kwargs", "output", "grad_input", "grad_output"):
      if key not in actual:
        continue
      if key == "kwargs" and "kwargs" not in expected:
        self.assertEqual(actual["kwargs"], {})
      else:
        try:
          test_utils.assert_close(actual[key], expected[key])
        except Exception as e:
          raise self.failureException(
              f"{key=}\n{actual['idx']=}\n{actual[key]=}\n{expected[key]=}\n"
          ) from e

  def test_activation_tracer_on_zero_child_module_creates_log(self):
    """Tests the ActivationTracer context manager on zero-child module."""
    # Arrange
    model = torch.nn.Linear(10, 1)
    arg = torch.randn(1, 10)

    # Act
    with utils.ActivationTracer(model) as tracer:
      output = model(arg)

    # Assert
    expected = [fwd(0, 0, model, (arg,))]
    self.assert_logs_equal(tracer.forward_pre_log, expected)

    expected = [fwd(1, 0, model, (arg,), output)]
    self.assert_logs_equal(tracer.forward_log, expected)

  def test_activation_tracer_on_one_child_module_creates_log(self):
    """Tests the ActivationTracer context manager with one-child module."""
    # Arrange
    model = test_fixtures.NestedAddModule()
    arg1 = torch.randn(1, 10)
    arg2 = torch.randn(1, 10)

    # Act
    with utils.ActivationTracer(model) as tracer:
      output = model(arg1, arg2)

    # Assert
    expected = [
        fwd(0, 0, model, (arg1, arg2)),
        fwd(1, 1, model.add1, (arg1, arg2)),
    ]
    self.assert_logs_equal(tracer.forward_pre_log, expected)

    expected = [
        fwd(2, 1, model.add1, (arg1, arg2), output),
        fwd(3, 0, model, (arg1, arg2), output),
    ]
    self.assert_logs_equal(tracer.forward_log, expected)

  def test_activation_tracer_on_complex_module_creates_log(self):
    """Tests the ActivationTracer context manager with a complex model."""
    # Arrange
    model = test_fixtures.ContainerModule()
    arg = torch.randn(1, 10)

    # Act
    with utils.ActivationTracer(model) as tracer:
      output = model(arg)

    # Assert
    # The following would fail if the same module is called multiple times.
    fwd_map = {item["module"]: item for item in tracer.forward_log}
    # Chain the outputs of each layer to the inputs of the next.
    linear1_out = fwd_map[model.simple.relu]["args"][0]
    relu_arg = (fwd_map[model.simple.linear1]["output"],)
    relu_out = fwd_map[model.simple.adder]["args"][0]
    adder_arg = (
        fwd_map[model.simple.relu]["output"],
        torch.ones_like(fwd_map[model.simple.relu]["output"]),
    )
    adder_out = fwd_map[model.simple.linear2]["args"][0]
    linear2_arg = (fwd_map[model.simple.adder]["output"],)
    # Simple's first output comes from linear2.
    linear2_out = fwd_map[model.simple]["output"][0]
    # Simple layer returns two outputs: linear2's, linear2's * 2.
    simple_out = (
        fwd_map[model.linear3]["args"][0],
        fwd_map[model.linear3]["args"][0] * 2,
    )
    linear3_arg = fwd_map[model.simple]["output"][0:1]

    expected = [
        fwd(0, 0, model, (arg,)),
        fwd(1, 1, model.simple, (arg,)),
        fwd(2, 2, model.simple.linear1, (arg,)),
        fwd(4, 2, model.simple.relu, relu_arg),
        fwd(6, 2, model.simple.adder, adder_arg),
        fwd(8, 2, model.simple.linear2, linear2_arg),
        fwd(11, 1, model.linear3, linear3_arg),
    ]
    self.assert_logs_equal(tracer.forward_pre_log, expected)

    expected = [
        fwd(3, 2, model.simple.linear1, (arg,), linear1_out),
        fwd(5, 2, model.simple.relu, relu_arg, relu_out),
        fwd(7, 2, model.simple.adder, adder_arg, adder_out),
        fwd(9, 2, model.simple.linear2, linear2_arg, linear2_out),
        fwd(10, 1, model.simple, (arg,), simple_out),
        fwd(12, 1, model.linear3, linear3_arg, output),
        fwd(13, 0, model, (arg,), output),
    ]
    self.assert_logs_equal(tracer.forward_log, expected)

  def test_activation_tracer_on_zero_child_module_backward_call_creates_log(
      self,
  ):
    """Tests the ActivationTracer on backward on module with zero children."""
    # Arrange
    model = torch.nn.Linear(10, 1)
    arg = torch.randn(1, 10, requires_grad=True)

    # Act
    with utils.ActivationTracer(model) as tracer:
      output = model(arg)
      output.retain_grad()
      loss = output.sum()
      loss.backward(retain_graph=True)  # Gradient of sum is 1.0.

    # Assert
    expected = [bwd(2, 0, model, (output.grad,))]
    self.assert_logs_equal(tracer.backward_pre_log, expected)

    expected = [bwd(3, 0, model, (output.grad,), (arg.grad,))]
    self.assert_logs_equal(tracer.backward_log, expected)

  def test_activation_tracer_on_one_child_module_backward_call_creates_log(
      self,
  ):
    """Tests the ActivationTracer on backward on one-child module."""
    # Arrange
    model = test_fixtures.NestedAddModule()
    arg_left = torch.randn(1, 10, requires_grad=True)
    arg_right = torch.randn(1, 10, requires_grad=True)

    # Act
    with utils.ActivationTracer(model) as tracer:
      output = model(arg_left, arg_right)
      output.retain_grad()
      loss = output.sum()
      loss.backward(retain_graph=True)

    # Assert on all attributes of all items in the logs.
    grad_input = (arg_left.grad, arg_right.grad)
    expected = [
        bwd(4, 0, model, (output.grad,)),
        bwd(5, 1, model.add1, (output.grad,)),
    ]
    self.assert_logs_equal(tracer.backward_pre_log, expected)
    expected = [
        bwd(
            6,
            1,
            model.add1,
            (output.grad,),
            grad_input,
        ),
        bwd(7, 0, model, (output.grad,), grad_input),
    ]

    self.assert_logs_equal(tracer.backward_log, expected)

  def test_activation_tracer_on_complex_module_backward_call_creates_log(self):
    """Tests the ActivationTracer on backward on complex."""
    # Arrange
    model = test_fixtures.ContainerModule()
    arg = torch.randn(1, 10, requires_grad=True)

    # Act
    with utils.ActivationTracer(model) as tracer:
      output = model(arg)
      output.retain_grad()
      loss = output.sum()
      loss.backward(retain_graph=True)

    # Assert.
    # The following would fail if the same module is called multiple times.
    bwd_map = {item["module"]: item for item in tracer.backward_log}
    # Chain the grad_outputs of each layer to the grad_inputs of the next.
    # Linear3's input is the first output of Simple.
    grad_in_linear3 = bwd_map[model.simple]["grad_output"][0:1]
    # The second output of simple is ignored, so no grads.
    grad_out_simple = bwd_map[model.linear3]["grad_input"] + (None,)
    grad_out_linear2 = grad_out_simple[0:1]  # Simple's second input is ignored.
    grad_in_linear2 = bwd_map[model.simple.adder]["grad_output"]
    grad_out_adder = bwd_map[model.simple.linear2]["grad_input"]
    # The second input to the adder is a constant, so its grad is zero.
    grad_in_adder = (
        bwd_map[model.simple.relu]["grad_output"][0],
        torch.zeros(1, 5),
    )
    grad_out_relu = bwd_map[model.simple.adder]["grad_input"][0:1]
    grad_in_relu = bwd_map[model.simple.linear1]["grad_output"]
    grad_out_linear1 = bwd_map[model.simple.relu]["grad_input"]

    expected = [
        bwd(14, 0, model, (output.grad,)),
        bwd(15, 1, model.linear3, (output.grad,)),
        bwd(17, 1, model.simple, grad_out_simple),
        bwd(18, 2, model.simple.linear2, grad_out_linear2),
        bwd(20, 2, model.simple.adder, grad_out_adder),
        bwd(22, 2, model.simple.relu, grad_out_relu),
        bwd(24, 2, model.simple.linear1, grad_out_linear1),
    ]
    self.assert_logs_equal(tracer.backward_pre_log, expected)

    expected = [
        bwd(16, 1, model.linear3, (output.grad,), grad_in_linear3),
        bwd(19, 2, model.simple.linear2, grad_out_linear2, grad_in_linear2),
        bwd(21, 2, model.simple.adder, grad_out_adder, grad_in_adder),
        bwd(23, 2, model.simple.relu, grad_out_relu, grad_in_relu),
        bwd(25, 2, model.simple.linear1, grad_out_linear1, (arg.grad,)),
        bwd(26, 1, model.simple, grad_out_simple, (arg.grad,)),
        bwd(27, 0, model, (output.grad,), (arg.grad,)),
    ]
    self.assert_logs_equal(tracer.backward_log, expected)

  def test_get_primary_tensor_output(self):
    t = torch.tensor([1.0, 2.0, 3.0])
    self.assertIs(utils.get_primary_tensor_output(t), t)
    self.assertIs(utils.get_primary_tensor_output([t]), t)
    self.assertIs(utils.get_primary_tensor_output((t, "extra")), t)

    class DummyWithLogits:

      def __init__(self, logits):
        self.logits = logits

    self.assertIs(utils.get_primary_tensor_output(DummyWithLogits(t)), t)

    class DummyWithLastHiddenState:

      def __init__(self, last_hidden_state):
        self.last_hidden_state = last_hidden_state

    self.assertIs(
        utils.get_primary_tensor_output(DummyWithLastHiddenState(t)), t
    )

    class DummyWithSample:

      def __init__(self, sample):
        self.sample = sample

    self.assertIs(utils.get_primary_tensor_output(DummyWithSample(t)), t)

    class DummyWithWaveform:

      def __init__(self, waveform):
        self.waveform = waveform

    self.assertIs(utils.get_primary_tensor_output(DummyWithWaveform(t)), t)

    class DummyWithAudio:

      def __init__(self, audio):
        self.audio = audio

    self.assertIs(utils.get_primary_tensor_output(DummyWithAudio(t)), t)

    class DummyWithSequences:

      def __init__(self, sequences):
        self.sequences = sequences

    self.assertIs(utils.get_primary_tensor_output(DummyWithSequences(t)), t)

    class DummyWithLossAndLogits:

      def __init__(self, loss, logits):
        self.loss = loss
        self.logits = logits

    loss_t = torch.tensor(0.5)
    self.assertIs(
        utils.get_primary_tensor_output(DummyWithLossAndLogits(loss_t, t)), t
    )
    self.assertIs(
        utils.get_primary_tensor_output({"loss": loss_t, "logits": t}), t
    )
    self.assertIs(
        utils.get_primary_tensor_output({"loss": loss_t, "waveform": t}), t
    )
    self.assertIs(
        utils.get_primary_tensor_output({"loss": loss_t, "audio": t}), t
    )
    self.assertIs(
        utils.get_primary_tensor_output({"loss": loss_t, "sequences": t}), t
    )
    self.assertIs(
        utils.get_primary_tensor_output({"aux_loss": loss_t, "output": t}), t
    )
    self.assertIs(utils.get_primary_tensor_output({"logits": t}), t)
    self.assertIs(utils.get_primary_tensor_output({"prediction_scores": t}), t)
    self.assertIs(utils.get_primary_tensor_output({"scores": t}), t)
    self.assertIs(utils.get_primary_tensor_output({"token_logits": t}), t)
    self.assertIs(utils.get_primary_tensor_output({"waveform": t}), t)
    self.assertIs(utils.get_primary_tensor_output({"audio": t}), t)
    self.assertIs(utils.get_primary_tensor_output({"sequences": t}), t)
    self.assertIs(utils.get_primary_tensor_output({"custom": {"nested": t}}), t)
    self.assertIsNone(utils.get_primary_tensor_output("non_tensor_string"))
    self.assertIsNone(utils.get_primary_tensor_output([]))

  def test_get_torch_version(self):
    self.assertIs(test_utils.get_torch_version, utils.get_torch_version)
    with absltest.mock.patch.object(torch, "__version__", "2.11.0+cpu"):
      self.assertEqual(utils.get_torch_version(), (2, 11, 0))
      self.assertLess(utils.get_torch_version(), (2, 12))
    with absltest.mock.patch.object(torch, "__version__", "2.12.0.dev20260301"):
      self.assertEqual(utils.get_torch_version(), (2, 12, 0))
      self.assertGreaterEqual(utils.get_torch_version(), (2, 12))

  def test_is_asan(self):
    fake_cdll_with_asan = type("FakeCdll", (), {"__asan_init": object()})()
    with absltest.mock.patch.object(
        ctypes, "CDLL", return_value=fake_cdll_with_asan
    ):
      self.assertTrue(test_utils.is_asan())

    fake_cdll_without_asan = object()
    with absltest.mock.patch.object(
        ctypes, "CDLL", return_value=fake_cdll_without_asan
    ):
      self.assertFalse(test_utils.is_asan())

    for exc in (OSError("load error"), TypeError("bad arg"), AttributeError()):
      with absltest.mock.patch.object(ctypes, "CDLL", side_effect=exc):
        self.assertFalse(test_utils.is_asan())

  def test_skip_if_asan(self):
    with absltest.mock.patch.object(test_utils, "is_asan", return_value=True):

      @test_utils.skip_if_asan("slow in asan")
      def skipped_fn():
        return "ran"

      with self.assertRaisesRegex(unittest.SkipTest, "slow in asan"):
        skipped_fn()

    with absltest.mock.patch.object(test_utils, "is_asan", return_value=False):

      @test_utils.skip_if_asan("slow in asan")
      def unskipped_fn():
        return "ran"

      self.assertEqual(unskipped_fn(), "ran")

  def test_is_msan(self):
    fake_cdll_with_msan = type("FakeCdll", (), {"__msan_init": object()})()
    with absltest.mock.patch.object(
        ctypes, "CDLL", return_value=fake_cdll_with_msan
    ):
      self.assertTrue(test_utils.is_msan())

    fake_cdll_without_msan = object()
    with absltest.mock.patch.object(
        ctypes, "CDLL", return_value=fake_cdll_without_msan
    ):
      self.assertFalse(test_utils.is_msan())

    for exc in (OSError("load error"), TypeError("bad arg"), AttributeError()):
      with absltest.mock.patch.object(ctypes, "CDLL", side_effect=exc):
        self.assertFalse(test_utils.is_msan())

  def test_skip_if_msan(self):
    with absltest.mock.patch.object(test_utils, "is_msan", return_value=True):

      @test_utils.skip_if_msan("slow in msan")
      def skipped_fn():
        return "ran"

      with self.assertRaisesRegex(unittest.SkipTest, "slow in msan"):
        skipped_fn()

    with absltest.mock.patch.object(test_utils, "is_msan", return_value=False):

      @test_utils.skip_if_msan("slow in msan")
      def unskipped_fn():
        return "ran"

      self.assertEqual(unskipped_fn(), "ran")

  def test_is_tsan(self):
    fake_cdll_with_tsan = type("FakeCdll", (), {"__tsan_init": object()})()
    with absltest.mock.patch.object(
        ctypes, "CDLL", return_value=fake_cdll_with_tsan
    ):
      self.assertTrue(test_utils.is_tsan())

    fake_cdll_without_tsan = object()
    with absltest.mock.patch.object(
        ctypes, "CDLL", return_value=fake_cdll_without_tsan
    ):
      self.assertFalse(test_utils.is_tsan())

    for exc in (OSError("load error"), TypeError("bad arg"), AttributeError()):
      with absltest.mock.patch.object(ctypes, "CDLL", side_effect=exc):
        self.assertFalse(test_utils.is_tsan())

  def test_skip_if_tsan(self):
    with absltest.mock.patch.object(test_utils, "is_tsan", return_value=True):

      @test_utils.skip_if_tsan("flaky in tsan")
      def skipped_fn():
        return "ran"

      with self.assertRaisesRegex(unittest.SkipTest, "flaky in tsan"):
        skipped_fn()

    with absltest.mock.patch.object(test_utils, "is_tsan", return_value=False):

      @test_utils.skip_if_tsan("flaky in tsan")
      def unskipped_fn():
        return "ran"

      self.assertEqual(unskipped_fn(), "ran")

  def test_has_torch_attr(self):
    self.assertTrue(test_utils.has_torch_attr("nn.functional.relu"))
    self.assertTrue(test_utils.has_torch_attr("ops.aten.add"))
    self.assertTrue(test_utils.has_torch_attr("ops.aten.add.Tensor"))
    self.assertTrue(test_utils.has_torch_attr("ops.aten.abs.default"))
    self.assertTrue(test_utils.has_torch_attr("ops.higher_order.cond"))
    self.assertFalse(test_utils.has_torch_attr("ops.higher_order"))
    self.assertFalse(test_utils.has_torch_attr("ops.higher_order.cond.default"))
    self.assertFalse(
        test_utils.has_torch_attr("ops.higher_order._nonexistent_torch_tpu_hop")
    )
    self.assertNotIn("_nonexistent_torch_tpu_hop", vars(torch.ops.higher_order))
    # Lazily-loaded / unexported submodule under a package (`torch`).
    lazy_submod = types.ModuleType("torch._torch_tpu_lazy_submod")
    lazy_submod.sentinel = object()
    self.assertNotIn("_torch_tpu_lazy_submod", vars(torch))
    with absltest.mock.patch.dict(
        sys.modules, {"torch._torch_tpu_lazy_submod": lazy_submod}
    ):
      self.assertTrue(
          test_utils.has_torch_attr("_torch_tpu_lazy_submod.sentinel")
      )
      self.assertFalse(
          test_utils.has_torch_attr("_torch_tpu_lazy_submod.missing")
      )
    self.assertFalse(test_utils.has_torch_attr(""))
    self.assertFalse(test_utils.has_torch_attr("nn..relu"))
    self.assertFalse(test_utils.has_torch_attr("ops.aten"))
    self.assertFalse(test_utils.has_torch_attr("ops._nonexistent_torch_tpu_ns"))
    self.assertNotIn("_nonexistent_torch_tpu_ns", vars(torch.ops))
    self.assertFalse(test_utils.has_torch_attr("ops.aten.add.no_such_overload"))
    self.assertFalse(test_utils.has_torch_attr("ops.aten.add.Tensor.extra"))
    self.assertFalse(
        test_utils.has_torch_attr("nn.functional._nonexistent_torch_tpu_op")
    )
    self.assertFalse(
        test_utils.has_torch_attr("ops.aten._nonexistent_torch_tpu_op.default")
    )

  def test_skip_if_torch_lt(self):
    with self.assertRaisesRegex(ValueError, "min_version must not be empty"):
      test_utils.skip_if_torch_lt(())

    with absltest.mock.patch.object(
        test_utils, "get_torch_version", return_value=(2, 14), autospec=True
    ):

      @test_utils.skip_if_torch_lt((2, 16))
      def skipped_version():
        return "ran"

      with self.assertRaisesRegex(
          unittest.SkipTest, r"Requires PyTorch >= 2\.16"
      ):
        skipped_version()

      @test_utils.skip_if_torch_lt((2, 16), reason="custom reason")
      def skipped_custom():
        return "ran"

      with self.assertRaisesRegex(unittest.SkipTest, "custom reason"):
        skipped_custom()

      @test_utils.skip_if_torch_lt((2, 14))
      def unskipped_equal():
        return "ran"

      self.assertEqual(unskipped_equal(), "ran")

    with absltest.mock.patch.object(
        test_utils, "get_torch_version", return_value=(2, 16), autospec=True
    ):

      @test_utils.skip_if_torch_lt(
          (2, 16),
          require_attr=["nn.functional.relu", "ops.aten._missing_nightly_op"],
      )
      def skipped_nightly_skew():
        return "ran"

      with self.assertRaisesRegex(
          unittest.SkipTest, r"torch\.ops\.aten\._missing_nightly_op"
      ):
        skipped_nightly_skew()

      @test_utils.skip_if_torch_lt((2, 16), require_attr="nn.functional.relu")
      def unskipped_with_attr():
        return "ran"

      self.assertEqual(unskipped_with_attr(), "ran")


if __name__ == "__main__":
  absltest.main()
