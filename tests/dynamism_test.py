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

from collections.abc import Callable, Sequence
from typing import TypeAlias
from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch_tpu._internal import dynamism
from torch_tpu._internal import execution_mode
from torch_tpu._internal import testing as tt_testing
from torch_tpu._internal.utils import test_utils as utils
from tests import op_testing
from tests import seed_test_utils

EagerMode: TypeAlias = execution_mode.EagerMode


# TODO: this is not concurrency safe, causes flaky test failures if there is
# more than one test case in this file that uses this.
# This is because the context windows for parallel-executing tests may overlap,
# causing tests to count cache events from other tests.
class CompilationCounter:
  """A context manager to count cache requests and hits."""

  def __init__(self, device):
    self.device = device
    self.closed = False
    self.compilations = 0
    self.cache_hits = 0

  def __enter__(self):
    start_cache_stats = getattr(torch, str(self.device))._get_cache_stats()
    self.start_reqs = start_cache_stats.num_cache_reqs
    self.start_hits = start_cache_stats.num_cache_hits
    return self

  def __exit__(self, exc_type, exc_val, exc_tb):
    end_cache_stats = getattr(torch, str(self.device))._get_cache_stats()
    self.closed = True
    end_reqs = end_cache_stats.num_cache_reqs
    end_hits = end_cache_stats.num_cache_hits
    self.cache_hits = end_hits - self.start_hits
    self.compilation_events = end_reqs - self.start_reqs - self.cache_hits

  def num_compile_events(self):
    assert self.closed, "can only query compilations once context is closed"
    return self.compilation_events

  def num_cache_hits(self):
    assert self.closed, "can only query compilations once context is closed"
    return self.cache_hits


class DynamismApiTest(seed_test_utils.RepeatableTest):
  """Tests for dynamism module APIs `get_dynamism_info` and `mark_dynamic`."""

  def setUp(self):
    super().setUp()
    tt_testing.reset_eager_state()
    self.device = torch.device("tpu")
    # Dynamism in eager mode works only when EagerMode.DEFER_AND_FUSE is
    # selected.
    self.old_eager_mode = execution_mode.eager_mode
    execution_mode.eager_mode = EagerMode.DEFER_AND_FUSE

  def tearDown(self):
    execution_mode.eager_mode = self.old_eager_mode
    super().tearDown()

  def test_mark_get_dynamism_info(self):
    x = torch.ones(10, device=self.device)
    y = torch.ones(10, device=self.device)
    z = x + y

    # Nothing has been marked dynamic.
    for tensor in [x, y, z]:
      self.assertEmpty(dynamism.get_dynamism_info(tensor))

    dynamism.mark_dynamic(x, 0, 2, 10)

    # x has been marked dynamic, but y and z have not.
    x_dynamism_info = dynamism.get_dynamism_info(x)
    self.assertLen(x_dynamism_info, 1)
    self.assertEqual(x_dynamism_info[0].dimension, 0)
    self.assertEqual(x_dynamism_info[0].lower_bound, 2)
    self.assertEqual(x_dynamism_info[0].upper_bound, 10)
    self.assertEmpty(dynamism.get_dynamism_info(y))
    self.assertEmpty(dynamism.get_dynamism_info(z))

  def test_mark_dynamic_multiple_tensors(self):
    x = torch.ones(10, device=self.device)
    y = torch.ones(10, device=self.device)
    dynamism.mark_dynamic(x, 0, 2, 10)
    dynamism.mark_dynamic(y, 0, 5, 10)

    x_dynamism_info = dynamism.get_dynamism_info(x)
    self.assertLen(x_dynamism_info, 1)
    self.assertEqual(x_dynamism_info[0].dimension, 0)
    self.assertEqual(x_dynamism_info[0].lower_bound, 2)
    self.assertEqual(x_dynamism_info[0].upper_bound, 10)

    y_dynamism_info = dynamism.get_dynamism_info(y)
    self.assertLen(y_dynamism_info, 1)
    self.assertEqual(y_dynamism_info[0].dimension, 0)
    self.assertEqual(y_dynamism_info[0].lower_bound, 5)
    self.assertEqual(y_dynamism_info[0].upper_bound, 10)

  def test_mark_dynamic_overwrite(self):
    x = torch.ones(10, device=self.device)
    dynamism.mark_dynamic(x, 0, 2, 10)
    x_dynamism_info = dynamism.get_dynamism_info(x)
    self.assertLen(x_dynamism_info, 1)
    self.assertEqual(x_dynamism_info[0].lower_bound, 2)

    dynamism.mark_dynamic(x, 0, 5, 10)
    x_dynamism_info = dynamism.get_dynamism_info(x)
    self.assertLen(x_dynamism_info, 1)
    self.assertEqual(x_dynamism_info[0].lower_bound, 5)

  def test_mark_dynamic_view_tensor(self):
    x = torch.ones(10, device=self.device)
    y = x.view(5, 2)
    y = dynamism.mark_dynamic(y, 0, 2, 10)
    y_dynamism_info = dynamism.get_dynamism_info(y)
    self.assertLen(y_dynamism_info, 1)
    self.assertEqual(y_dynamism_info[0].lower_bound, 2)
    self.assertEqual(y_dynamism_info[0].upper_bound, 10)

  def test_mark_dynamic_view_tensor_using_reshape(self):
    x = torch.ones(1, 1024, device=self.device)
    y = x.reshape(1, 1, 1, 1024)
    y_dynamic = dynamism.mark_dynamic(y, 3, 2, 2048)
    y_dynamism_info = dynamism.get_dynamism_info(y_dynamic)
    self.assertLen(y_dynamism_info, 1)
    self.assertEqual(y_dynamism_info[0].lower_bound, 2)
    self.assertEqual(y_dynamism_info[0].upper_bound, 2048)


class DynamismTest(seed_test_utils.RepeatableTest):
  """Unit tests for bounded dynamism support."""

  def setUp(self):
    super().setUp()
    tt_testing.reset_eager_state()
    self.device = torch.device("tpu")
    torch.tpu._clear_cache()
    # Dynamism in eager mode works only when EagerMode.DEFER_AND_FUSE is
    # selected.
    self.old_eager_mode = execution_mode.eager_mode
    execution_mode.eager_mode = EagerMode.DEFER_AND_FUSE

  def tearDown(self):
    execution_mode.eager_mode = self.old_eager_mode
    super().tearDown()

  def _run_bounded_dynamism_test(
      self, fn, mark_dynamic_fn, *args, rtol=1e-5, atol=1e-5
  ):
    expected = fn(*args)

    # Move args to TPU and mark dynamic
    args_tpu = [arg.to(device=self.device) for arg in args]
    mark_dynamic_fn(*args_tpu)
    act = fn(*args_tpu)

    # Compare outputs
    if isinstance(act, torch.Tensor):
      utils.assert_close(act.to("cpu"), expected, rtol=rtol, atol=atol)
      return act

    # Allow multiple outputs
    for act_i, expected_i in zip(act, expected):
      utils.assert_close(act_i.to("cpu"), expected_i, rtol=rtol, atol=atol)
    return act

  @parameterized.product(dtype=op_testing.all_xla_supported_dtypes())
  def test_elementwise_unary_op_one_dimension_dynamic(self, dtype):
    mark_dynamic = lambda x: dynamism.mark_dynamic(x, 0, 2, 20)
    args = (torch.rand(5, 3, dtype=torch.float32).to(dtype),)
    aten_op = torch.abs if dtype != torch.bool else torch.logical_not
    self._run_bounded_dynamism_test(aten_op, mark_dynamic, *args)

  def test_elementwise_binary_op_one_dimension_dynamic(self):
    mark_dynamic = lambda x: dynamism.mark_dynamic(x, 0, 2, 20)
    args = (torch.rand(5, 3, dtype=torch.float32),)
    pow2_fn = lambda x: torch.pow(x, 2)
    self._run_bounded_dynamism_test(pow2_fn, mark_dynamic, *args)

  def test_elementwise_binary_op_simple(self):
    def mark_dynamic(x, y):
      dynamism.mark_dynamic(x, 0, 2, 10)
      dynamism.mark_dynamic(y, 0, 2, 10)

    args = (
        torch.rand(3, 1, dtype=torch.float32),
        torch.rand(3, 1, dtype=torch.float32),
    )
    self._run_bounded_dynamism_test(torch.mul, mark_dynamic, *args)

  def test_elementwise_binary_op_3d(self):
    def mark_dynamic(x, y):
      dynamism.mark_dynamic(x, 2, 2, 15)
      dynamism.mark_dynamic(y, 2, 2, 15)

    args = (
        torch.rand(5, 10, 5, dtype=torch.float32),
        torch.rand(5, 10, 5, dtype=torch.float32),
    )
    self._run_bounded_dynamism_test(torch.pow, mark_dynamic, *args)

  def test_elementwise_binary_op_with_broadcast(self):
    def mark_dynamic(x, y):
      dynamism.mark_dynamic(x, 0, 2, 10)
      dynamism.mark_dynamic(y, 1, 2, 15)

    args = (
        torch.rand(3, 1, dtype=torch.float32),
        torch.rand(1, 4, dtype=torch.float32),
    )
    self._run_bounded_dynamism_test(torch.add, mark_dynamic, *args)

  def test_concat_with_dynamic_concat_dim(self):
    def mark_dynamic(x, y):
      dynamism.mark_dynamic(x, 0, 2, 10)
      dynamism.mark_dynamic(y, 0, 2, 10)

    args = (
        torch.arange(4, dtype=torch.float32).reshape(2, 2),
        torch.arange(6, dtype=torch.float32).reshape(3, 2),
    )
    cat_fn = lambda x, y: torch.cat([x, y], dim=0)
    self._run_bounded_dynamism_test(cat_fn, mark_dynamic, *args)

  def test_concat_with_static_concat_dim(self):
    def mark_dynamic(x, y):
      dynamism.mark_dynamic(x, 1, 2, 10)
      dynamism.mark_dynamic(y, 1, 2, 10)

    args = (
        torch.arange(4, dtype=torch.float32).reshape(2, 2),
        torch.arange(6, dtype=torch.float32).reshape(3, 2),
    )
    cat_fn = lambda x, y: torch.cat([x, y], dim=0)
    self._run_bounded_dynamism_test(cat_fn, mark_dynamic, *args)

  def test_addmm_bias_1d(self):
    def mark_dynamic(biased_mat, mat1, mat2):
      del biased_mat, mat2  # Unused
      dynamism.mark_dynamic(mat1, 0, 2, 10)

    args = (
        torch.arange(4, dtype=torch.float32).reshape(4),  # self/bias
        torch.arange(15, dtype=torch.float32).reshape(3, 5),  # mat1
        torch.arange(20, dtype=torch.float32).reshape(5, 4),  # mat2
    )
    self._run_bounded_dynamism_test(torch.addmm, mark_dynamic, *args)

  def test_addmm_bias_2d(self):
    def mark_dynamic(biased_mat, mat1, mat2):
      del mat2  # Unused
      dynamism.mark_dynamic(biased_mat, 0, 2, 10)
      dynamism.mark_dynamic(mat1, 0, 2, 10)

    args = (
        torch.arange(12, dtype=torch.float32).reshape(3, 4),  # self/bias
        torch.arange(15, dtype=torch.float32).reshape(3, 5),  # mat1
        torch.arange(20, dtype=torch.float32).reshape(5, 4),  # mat2
    )
    self._run_bounded_dynamism_test(torch.addmm, mark_dynamic, *args)

  def test_sort_dynamic_sort_dim(self):
    def mark_dynamic(x):
      dynamism.mark_dynamic(x, 0, 2, 10)

    args = (torch.rand(5, 3, dtype=torch.float32),)
    self._run_bounded_dynamism_test(torch.sort, mark_dynamic, *args)

  def test_sort_static_sort_dim(self):
    def mark_dynamic(x):
      dynamism.mark_dynamic(x, 1, 2, 10)

    args = (torch.rand(5, 3, dtype=torch.float32),)
    self._run_bounded_dynamism_test(torch.sort, mark_dynamic, *args)

  @absltest.skip("CompilationCounter is flaky unless tests run sequentially.")
  def test_executable_is_reused(self):
    def dyn_pow(x):
      dynamism.mark_dynamic(x, 0, 2, 20)
      return x**2

    # Compile for x**2 where x.shape[0] < 20.
    # This should be a cache miss as we haven't compiled it yet.
    x = torch.rand(5, 3, dtype=torch.float32, device="cpu").to(self.device)
    x_res = dyn_pow(x)
    with CompilationCounter(self.device) as counter:
      print(x_res.cpu())
    self.assertEqual(counter.num_cache_hits(), 0)

    # Call the same function with compatible bounds but different static shape.
    # This should be a cache hit.
    y = torch.rand(18, 3, dtype=torch.float32, device="cpu").to(self.device)
    y_res = dyn_pow(y)
    with CompilationCounter(self.device) as counter:
      print(y_res.cpu())
    self.assertEqual(counter.num_cache_hits(), 1)

    # Call the same function with a compatible static shape, but not marked.
    # This should be a cache hit that uses the dynamic executable.
    z = torch.rand(11, 3, dtype=torch.float32, device="cpu").to(self.device)
    z_res = z**2
    with CompilationCounter(self.device) as counter:
      print(z_res.cpu())
    self.assertEqual(counter.num_cache_hits(), 1)

    # Call the same function with an incompatible static shape.
    # This should be a cache miss.
    w = torch.rand(21, 3, dtype=torch.float32, device="cpu").to(self.device)
    w_res = w**2
    with CompilationCounter(self.device) as counter:
      print(w_res.cpu())
    self.assertEqual(counter.num_cache_hits(), 0)

    # Call the same function with an already seen compatible static shape,
    # marked. This should be two cache hits, one for the padding module and one
    # for the actual computation.
    a = torch.rand(5, 3, dtype=torch.float32, device="cpu").to(self.device)
    a_res = dyn_pow(a)
    with CompilationCounter(self.device) as counter:
      print(a_res.cpu())
    self.assertEqual(counter.num_cache_hits(), 2)

    # Call the same function with an already seen compatible static shape,
    # not marked.
    # This should be two cache hits, one for the padding module and one for the
    # actual computation.
    b = torch.rand(5, 3, dtype=torch.float32, device="cpu").to(self.device)
    b_res = b**2
    with CompilationCounter(self.device) as counter:
      print(b_res.cpu())
    self.assertEqual(counter.num_cache_hits(), 2)

  def test_executable_is_reused_with_view_ops(self):

    def dyn_view_pow(x, do_mark=True):
      if do_mark:
        dynamism.mark_dynamic(x, 0, 2, 20)
      x = x.transpose(1, 0)
      x = x.reshape(x.shape[0] * x.shape[1])
      # Bug in bitcast lowering to fix separately:
      # x = x.view(torch.int32)  # ComplexToRealBitcast
      # x = x + 1
      # x = x.view(torch.float32)  # RealToRealBitcast
      return x**2

    # Compile for x**2 where x.shape[0] < 20.
    # This should be a cache miss as we haven't compiled it yet.
    x = torch.rand(6, 2, dtype=torch.float32, device="cpu").to(self.device)
    x_res = dyn_view_pow(x)
    with CompilationCounter(self.device) as counter:
      print(x_res.cpu())
    self.assertEqual(counter.num_cache_hits(), 0)

    # Call the same function with compatible bounds but different static shape.
    # This should be a cache hit.
    y = torch.rand(18, 2, dtype=torch.float32, device="cpu").to(self.device)
    y_res = dyn_view_pow(y)
    with CompilationCounter(self.device) as counter:
      print(y_res.cpu())
    self.assertEqual(counter.num_cache_hits(), 1)

    # Call the same function with a compatible static shape, but not marked.
    # This should be a cache hit that uses the dynamic executable.
    z = torch.rand(10, 2, dtype=torch.float32, device="cpu").to(self.device)
    z_res = dyn_view_pow(z, do_mark=False)
    with CompilationCounter(self.device) as counter:
      print(z_res.cpu())
    self.assertEqual(counter.num_cache_hits(), 1)

    # Call the same function with an incompatible static shape.
    # This should be a cache miss.
    w = torch.rand(21, 2, dtype=torch.float32, device="cpu").to(self.device)
    w_res = dyn_view_pow(w, do_mark=False)
    with CompilationCounter(self.device) as counter:
      print(w_res.cpu())
    self.assertEqual(counter.num_cache_hits(), 0)

  @parameterized.product(first_dim=[6, 8], last_dim=[6, 8])
  def test_mark_dynamic_on_materialized_tensor_not_sent_to_cpu(
      self, first_dim, last_dim
  ):
    """Test for bounded dynamic value flowing between materialization points.

    Bounded dynamic outputs should be static after the bounded dynamic
    computation. Currently buffers are forwarded to the next computation as
    bounded dynamic PJRT buffers, which causes issues.

    Args:
      first_dim: The size of the first dimension of the tensor.
      last_dim: The size of the last dimension of the tensor.
    """
    x = torch.ones(first_dim, 5, last_dim, device=self.device)
    dynamism.mark_dynamic(x, 1, 2, 20)
    x = x + 1
    print(x.cpu())  # < -- OK

    # to fix, make a fresh x
    # x = x.cpu().to(self.device)

    dynamism.mark_dynamic(x, 1, 2, 20)
    x = x + 1
    print(x.cpu())  # < -- sync(x) <-- fail, x is dynamic

  def test_mean_dynamic_shapes_reduce_all(self):
    """Tests mean op with dynamic shapes reducing all dims."""

    def dyn_mean(x):
      dynamism.mark_dynamic(x, 0, 2, 10)
      return torch.mean(x)

    x = torch.randn(7, 13, device="cpu").to(self.device)
    res_x = dyn_mean(x)
    with CompilationCounter(self.device) as counter:
      res_x.cpu()
    self.assertEqual(counter.num_cache_hits(), 0)

    y = torch.randn(3, 13, device="cpu").to(self.device)
    res_y = dyn_mean(y)
    with CompilationCounter(self.device) as counter:
      res_y.cpu()
    self.assertEqual(counter.num_cache_hits(), 1)

  def test_mean_dynamic_shapes_reduce_dynamic_dim(self):
    """Tests mean op with dynamic shapes reducing the dynamic dim."""

    def dyn_mean(x):
      dynamism.mark_dynamic(x, 0, 2, 10)
      return torch.mean(x, dim=0)

    x = torch.randn(8, 17, device="cpu").to(self.device)
    res_x = dyn_mean(x)
    with CompilationCounter(self.device) as counter:
      res_x.cpu()
    self.assertEqual(counter.num_cache_hits(), 0)

    y = torch.randn(4, 17, device="cpu").to(self.device)
    res_y = dyn_mean(y)
    with CompilationCounter(self.device) as counter:
      res_y.cpu()
    self.assertEqual(counter.num_cache_hits(), 1)

  def test_mean_dynamic_shapes_reduce_static_dim(self):
    """Tests mean op with dynamic shapes reducing a static dim."""

    def dyn_mean(x):
      dynamism.mark_dynamic(x, 0, 2, 10)
      return torch.mean(x, dim=1)

    x = torch.randn(9, 19, device="cpu").to(self.device)
    res_x = dyn_mean(x)
    with CompilationCounter(self.device) as counter:
      res_x.cpu()
    self.assertEqual(counter.num_cache_hits(), 0)

    y = torch.randn(5, 19, device="cpu").to(self.device)
    res_y = dyn_mean(y)
    with CompilationCounter(self.device) as counter:
      res_y.cpu()
    self.assertEqual(counter.num_cache_hits(), 1)

  @parameterized.named_parameters(
      ("scan_dim", 0),
      ("non_scan_dim", 1),
  )
  def test_cumsum_dynamic_shapes(self, dim: int):
    """Tests cumsum op with dynamic shapes."""

    def dyn_cumsum(x):
      dynamism.mark_dynamic(x, 0, 2, 10)
      return torch.cumsum(x, dim=dim)

    x = torch.randn(8, 17, device="cpu").to(self.device)
    res_x = dyn_cumsum(x)
    with CompilationCounter(self.device) as counter:
      res_x_cpu = res_x.cpu()
    self.assertEqual(counter.num_cache_hits(), 0)
    utils.assert_close(res_x_cpu, torch.cumsum(x.cpu(), dim=dim))

    y = torch.randn(4, 17, device="cpu").to(self.device)
    res_y = dyn_cumsum(y)
    with CompilationCounter(self.device) as counter:
      res_y_cpu = res_y.cpu()
    self.assertEqual(counter.num_cache_hits(), 1)
    utils.assert_close(res_y_cpu, torch.cumsum(y.cpu(), dim=dim))

  def test_same_rank_dynamic_reshape(self):
    # [1, 16, ?, 128] to [16, ?, 128, 1]
    def mark_dynamic(x: torch.Tensor) -> None:
      dynamism.mark_dynamic(x, 2, 2, 10)

    def reshape_fn(x: torch.Tensor) -> torch.Tensor:
      return x.reshape(16, x.shape[2], 128, 1)

    args = (torch.ones(1, 16, 5, 128),)
    self._run_bounded_dynamism_test(reshape_fn, mark_dynamic, *args)

  @parameterized.named_parameters(
      dict(
          # [1, 4, ?, ?] to [4, ?, ?, 1]
          testcase_name="move_unit_dim",
          shape=(1, 4, 10, 10),
          small_shape=(1, 4, 5, 6),
          dynamic_dims=(2, 3),
          reshape_fn=lambda x: x.reshape(4, x.shape[2], x.shape[3], 1),
      ),
      dict(
          # [?, ?, 4] to [?, ? * 4]
          testcase_name="merge_bounded_dim",
          shape=(10, 10, 4),
          small_shape=(5, 6, 4),
          dynamic_dims=(0, 1),
          reshape_fn=lambda x: x.reshape(x.shape[0], x.shape[1] * 4),
      ),
      dict(
          # [3, ?, ?, 4] to [3 * ?, ? * 4]
          testcase_name="merge_static_into_bounded_dims",
          shape=(3, 10, 10, 4),
          small_shape=(3, 5, 6, 4),
          dynamic_dims=(1, 2),
          reshape_fn=lambda x: x.reshape(3 * x.shape[1], x.shape[2] * 4),
      ),
      dict(
          # [?, ?, 8] to [?, ?, 2, 4]
          testcase_name="split_static_dim",
          shape=(10, 10, 8),
          small_shape=(5, 6, 8),
          dynamic_dims=(0, 1),
          reshape_fn=lambda x: x.reshape(x.shape[0], x.shape[1], 2, 4),
      ),
  )
  def test_reshape_multiple_bounded_dims_compiled(
      self, shape, small_shape, dynamic_dims, reshape_fn
  ):
    # Results with several bounded dims lower to stablehlo.dynamic_reshape.
    def fn(x):
      return reshape_fn(x * 2)

    x = torch.randn(*shape)
    x_tpu = x.to(self.device)
    for dim in dynamic_dims:
      torch._dynamo.mark_dynamic(x_tpu, dim, min=2, max=shape[dim])
    compiled = torch.compile(fn, backend="tpu", dynamic=None)
    utils.assert_close(compiled(x_tpu).to("cpu"), fn(x))
    # Smaller sizes reuse the graph compiled for the bounded dims.
    small = torch.randn(*small_shape)
    with torch._dynamo.config.patch(error_on_recompile=True):
      act = compiled(small.to(self.device))
    utils.assert_close(act.to("cpu"), fn(small))

  def test_reshape_merge_bounded_dims_eager(self):
    # Broadcasting gives a tensor two bounded dims; merging a static dim into
    # one of them ([?, ?, 4] to [?, ? * 4]) keeps both bounded, which lowers to
    # stablehlo.dynamic_reshape with the merged runtime size. Compiled reshapes
    # go through `_dynamic_reshape` instead, so this covers the eager path.
    def mark_dynamic(x, y):
      dynamism.mark_dynamic(x, 0, 2, 10)
      dynamism.mark_dynamic(y, 1, 2, 10)

    def fn(x, y):
      # The multiply materializes the reshaped view on TPU.
      z = x + y
      return z.reshape(z.shape[0], z.shape[1] * 4) * 2

    args = (torch.randn(5, 1, 4), torch.randn(1, 6, 4))
    act = self._run_bounded_dynamism_test(fn, mark_dynamic, *args)
    self.assertLen(dynamism.get_dynamism_info(act), 2)

  @parameterized.named_parameters(
      ("indexed_dynamic_dim", lambda x, idx: x[idx], []),
      (
          "unindexed_dynamic_dim",
          lambda x, idx: x[:, idx],
          [(0, 2, 10)],
      ),
  )
  def test_index_dynamic_operand(self, index_fn, expected_dynamism_info):
    def mark_dynamic(x, idx):
      del idx  # Unused
      dynamism.mark_dynamic(x, 0, 2, 10)  # dim 0 of x (batch dim) is dynamic

    args = (
        torch.arange(50, dtype=torch.float32).reshape(10, 5),
        torch.tensor([0, 2, 4], dtype=torch.int64),
    )
    act = self._run_bounded_dynamism_test(index_fn, mark_dynamic, *args)
    act_dynamism_info = dynamism.get_dynamism_info(act)
    self.assertLen(act_dynamism_info, len(expected_dynamism_info))
    for actual, (expected_dim, expected_lb, expected_ub) in zip(
        act_dynamism_info, expected_dynamism_info
    ):
      self.assertEqual(actual.dimension, expected_dim)
      self.assertEqual(actual.lower_bound, expected_lb)
      self.assertEqual(actual.upper_bound, expected_ub)

  def test_index_dynamic_indices(self):
    def mark_dynamic(x, idx):
      del x  # Unused
      dynamism.mark_dynamic(idx, 0, 2, 10)  # dim 0 of idx is dynamic

    def index_fn(x, idx):
      return x[idx]

    args = (
        torch.arange(50, dtype=torch.float32).reshape(10, 5),
        torch.tensor([0, 2, 4], dtype=torch.int64),
    )
    act = self._run_bounded_dynamism_test(index_fn, mark_dynamic, *args)
    act_dynamism_info = dynamism.get_dynamism_info(act)
    self.assertLen(act_dynamism_info, 1)
    self.assertEqual(act_dynamism_info[0].dimension, 0)
    self.assertEqual(act_dynamism_info[0].lower_bound, 2)
    self.assertEqual(act_dynamism_info[0].upper_bound, 10)

  def test_index_multiple_broadcast_dynamic_indices(self):
    def mark_dynamic(x, idx1, idx2):
      del x, idx2  # Unused
      dynamism.mark_dynamic(idx1, 0, 2, 10)

    def index_fn(x, idx1, idx2):
      return x[idx1, :, idx2]

    args = (
        torch.arange(60, dtype=torch.float32).reshape(3, 4, 5),
        torch.tensor([[0], [1], [2]], dtype=torch.int64),  # [3, 1]
        torch.tensor([1, 2], dtype=torch.int64),  # [1, 2]
    )
    act = self._run_bounded_dynamism_test(index_fn, mark_dynamic, *args)
    act_dynamism_info = dynamism.get_dynamism_info(act)
    self.assertLen(act_dynamism_info, 1)
    self.assertEqual(act_dynamism_info[0].dimension, 0)
    self.assertEqual(act_dynamism_info[0].lower_bound, 2)
    self.assertEqual(act_dynamism_info[0].upper_bound, 10)

  def test_index_both_dynamic_indices_broadcast(self):
    def mark_dynamic(x, idx1, idx2):
      del x
      dynamism.mark_dynamic(idx1, 0, 2, 10)  # Dynamic rows
      dynamism.mark_dynamic(idx2, 0, 2, 10)  # Dynamic rows

    def index_fn(x, idx1, idx2):
      return x[idx1, :, idx2]

    args = (
        torch.arange(60, dtype=torch.float32).reshape(3, 4, 5),
        torch.tensor([[0], [1], [2]], dtype=torch.int64),  # [3, 1]
        torch.tensor([[0, 1], [1, 2], [2, 0]], dtype=torch.int64),  # [3, 2]
    )
    act = self._run_bounded_dynamism_test(index_fn, mark_dynamic, *args)
    act_dynamism_info = dynamism.get_dynamism_info(act)
    self.assertLen(act_dynamism_info, 1)
    self.assertEqual(act_dynamism_info[0].dimension, 0)
    self.assertEqual(act_dynamism_info[0].lower_bound, 2)
    self.assertEqual(act_dynamism_info[0].upper_bound, 10)

  def test_index_dynamic_operand_and_indices(self):
    def mark_dynamic(x, idx):
      dynamism.mark_dynamic(x, 0, 2, 5)  # x has dynamic batch dim
      dynamism.mark_dynamic(idx, 0, 2, 10)  # idx has dynamic length

    def index_fn(x, idx):
      return x[:, idx]

    args = (
        torch.arange(50, dtype=torch.float32).reshape(5, 10),
        torch.tensor([0, 2, 4], dtype=torch.int64),
    )
    act = self._run_bounded_dynamism_test(index_fn, mark_dynamic, *args)
    act_dynamism_info = dynamism.get_dynamism_info(act)
    self.assertLen(act_dynamism_info, 2)
    self.assertEqual(act_dynamism_info[0].dimension, 0)
    self.assertEqual(act_dynamism_info[0].lower_bound, 2)
    self.assertEqual(act_dynamism_info[0].upper_bound, 5)
    self.assertEqual(act_dynamism_info[1].dimension, 1)
    self.assertEqual(act_dynamism_info[1].lower_bound, 2)
    self.assertEqual(act_dynamism_info[1].upper_bound, 10)

  def test_index_negative_dynamic_indices(self):
    def mark_dynamic(x, idx):
      del x
      dynamism.mark_dynamic(idx, 0, 2, 10)

    def index_fn(x, idx):
      return x[idx]

    args = (
        torch.arange(50, dtype=torch.float32).reshape(10, 5),
        torch.tensor([-1, -3, 0], dtype=torch.int64),
    )
    act = self._run_bounded_dynamism_test(index_fn, mark_dynamic, *args)
    act_dynamism_info = dynamism.get_dynamism_info(act)
    self.assertLen(act_dynamism_info, 1)
    self.assertEqual(act_dynamism_info[0].dimension, 0)
    self.assertEqual(act_dynamism_info[0].lower_bound, 2)
    self.assertEqual(act_dynamism_info[0].upper_bound, 10)

  # `x + 1` leaves nonzero values past the runtime size of the bounded input,
  # which the convolution must ignore.
  @parameterized.named_parameters(
      dict(
          # Causal depthwise convolution of LFM2 and Mamba models.
          testcase_name="conv1d_causal_depthwise",
          conv_fn=lambda x, w: torch.nn.functional.conv1d(
              x + 1, w, padding=2, groups=4
          ),
          shapes=[(2, 4, 10), (4, 1, 3)],
          dim=2,
          upper_bound=20,
          expected_upper_bound=22,
      ),
      dict(
          testcase_name="conv1d_batch_with_bias",
          conv_fn=lambda x, w, b: torch.nn.functional.conv1d(
              x + 1, w, b, padding=1
          ),
          shapes=[(3, 4, 10), (6, 4, 3), (6,)],
          dim=0,
          upper_bound=8,
          expected_upper_bound=8,
      ),
      dict(
          testcase_name="conv1d_strided_dilated",
          conv_fn=lambda x, w: torch.nn.functional.conv1d(
              x + 1, w, stride=3, padding=1, dilation=2
          ),
          shapes=[(2, 3, 17), (4, 3, 3)],
          dim=2,
          upper_bound=25,
          expected_upper_bound=8,
      ),
      dict(
          testcase_name="conv2d_strided_with_bias",
          conv_fn=lambda x, w, b: torch.nn.functional.conv2d(
              x + 1, w, b, stride=2, padding=1
          ),
          shapes=[(1, 3, 9, 8), (5, 3, 3, 3), (5,)],
          dim=2,
          upper_bound=16,
          expected_upper_bound=8,
      ),
      dict(
          testcase_name="conv_transpose1d_strided_with_bias",
          conv_fn=lambda x, w, b: torch.nn.functional.conv_transpose1d(
              x + 1, w, b, stride=2, padding=1, output_padding=1
          ),
          shapes=[(2, 3, 6), (3, 4, 3), (4,)],
          dim=2,
          upper_bound=12,
          expected_upper_bound=24,
      ),
  )
  def test_convolution_dynamic_input(
      self,
      conv_fn: Callable[..., torch.Tensor],
      shapes: Sequence[tuple[int, ...]],
      dim: int,
      upper_bound: int,
      expected_upper_bound: int,
  ):
    def mark_dynamic(x: torch.Tensor, *unused_args: torch.Tensor) -> None:
      dynamism.mark_dynamic(x, dim, 2, upper_bound)

    # Integer values keep the convolution exact on TPU.
    args = [
        torch.randint(-3, 4, shape, dtype=torch.float32) for shape in shapes
    ]
    act = self._run_bounded_dynamism_test(conv_fn, mark_dynamic, *args)
    act_dynamism_info = dynamism.get_dynamism_info(act)
    self.assertLen(act_dynamism_info, 1)
    self.assertEqual(act_dynamism_info[0].dimension, dim)
    self.assertEqual(act_dynamism_info[0].lower_bound, 2)
    self.assertEqual(act_dynamism_info[0].upper_bound, expected_upper_bound)

  # `+ 1` leaves nonzero values past the runtime sizes of the bounded inputs,
  # which the convolution backward must ignore.
  @parameterized.named_parameters(
      dict(
          testcase_name="conv1d_strided_dilated",
          input_shape=(2, 3, 17),
          weight_shape=(4, 3, 3),
          stride=[2],
          padding=[1],
          dilation=[2],
          dim=2,
          upper_bound=25,
      ),
      dict(
          # Causal depthwise convolution of LFM2 and Mamba models.
          testcase_name="conv1d_causal_depthwise",
          input_shape=(2, 4, 10),
          weight_shape=(4, 1, 3),
          padding=[2],
          groups=4,
          dim=2,
          upper_bound=20,
      ),
      dict(
          testcase_name="conv1d_grouped_bounded_batch",
          input_shape=(3, 4, 10),
          weight_shape=(6, 2, 3),
          stride=[2],
          groups=2,
          dim=0,
          upper_bound=8,
      ),
      dict(
          testcase_name="conv2d_strided",
          input_shape=(1, 3, 9, 8),
          weight_shape=(5, 3, 3, 3),
          stride=[2, 2],
          padding=[1, 1],
          dim=2,
          upper_bound=16,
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
          upper_bound=12,
      ),
  )
  def test_convolution_backward_dynamic_input(
      self,
      input_shape: tuple[int, ...],
      weight_shape: tuple[int, ...],
      dim: int,
      upper_bound: int,
      stride: Sequence[int] | None = None,
      padding: Sequence[int] | None = None,
      dilation: Sequence[int] | None = None,
      output_padding: Sequence[int] | None = None,
      transposed: bool = False,
      groups: int = 1,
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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
      return torch.ops.aten.convolution_backward(
          grad_output + 1,
          x + 1,
          w,
          [bias_size],
          stride,
          padding,
          dilation,
          transposed,
          output_padding,
          groups,
          [True, True, True],
      )

    # Integer values keep the convolution exact on TPU.
    w = torch.randint(-3, 4, weight_shape, dtype=torch.float32)
    x = torch.randint(-3, 4, input_shape, dtype=torch.float32)
    grad_output = torch.randint(-3, 4, conv_fn(x, w).shape, dtype=torch.float32)
    bounded_shape = list(input_shape)
    bounded_shape[dim] = upper_bound
    grad_output_upper_bound = conv_fn(torch.zeros(bounded_shape), w).shape[dim]

    def mark_dynamic(
        grad_output: torch.Tensor, x: torch.Tensor, unused_w: torch.Tensor
    ) -> None:
      dynamism.mark_dynamic(grad_output, dim, 2, grad_output_upper_bound)
      dynamism.mark_dynamic(x, dim, 2, upper_bound)

    grads = self._run_bounded_dynamism_test(
        conv_backward_fn, mark_dynamic, grad_output, x, w
    )
    grad_input_dynamism_info = dynamism.get_dynamism_info(grads[0])
    self.assertLen(grad_input_dynamism_info, 1)
    self.assertEqual(grad_input_dynamism_info[0].dimension, dim)
    self.assertEqual(grad_input_dynamism_info[0].lower_bound, 2)
    self.assertEqual(grad_input_dynamism_info[0].upper_bound, upper_bound)
    self.assertEmpty(dynamism.get_dynamism_info(grads[1]))
    self.assertEmpty(dynamism.get_dynamism_info(grads[2]))

  @parameterized.named_parameters(
      dict(
          testcase_name="linear_2d_no_bias",
          linear_fn=lambda x, w: torch.nn.functional.linear(x, w),
          shapes=[(3, 4), (5, 4)],
          dim=0,
          upper_bound=8,
      ),
      dict(
          testcase_name="linear_2d_with_bias",
          linear_fn=lambda x, w, b: torch.nn.functional.linear(x, w, b),
          shapes=[(3, 4), (5, 4), (5,)],
          dim=0,
          upper_bound=8,
      ),
      dict(
          testcase_name="linear_3d_no_bias",
          linear_fn=lambda x, w: torch.nn.functional.linear(x, w),
          shapes=[(2, 5, 4), (6, 4)],
          dim=1,
          upper_bound=10,
      ),
      dict(
          testcase_name="linear_3d_with_bias",
          linear_fn=lambda x, w, b: torch.nn.functional.linear(x, w, b),
          shapes=[(2, 5, 4), (6, 4), (6,)],
          dim=1,
          upper_bound=10,
      ),
  )
  def test_linear_dynamic_input(
      self,
      linear_fn: Callable[..., torch.Tensor],
      shapes: Sequence[tuple[int, ...]],
      dim: int,
      upper_bound: int,
  ):
    def mark_dynamic(x: torch.Tensor, *unused_args: torch.Tensor) -> None:
      dynamism.mark_dynamic(x, dim, 2, upper_bound)

    args = [
        torch.randint(-3, 4, shape, dtype=torch.float32) for shape in shapes
    ]
    act = self._run_bounded_dynamism_test(linear_fn, mark_dynamic, *args)
    act_dynamism_info = dynamism.get_dynamism_info(act)
    self.assertLen(act_dynamism_info, 1)
    self.assertEqual(act_dynamism_info[0].dimension, dim)
    self.assertEqual(act_dynamism_info[0].lower_bound, 2)
    self.assertEqual(act_dynamism_info[0].upper_bound, upper_bound)

  @parameterized.named_parameters(
      dict(
          testcase_name="linear_backward_2d",
          x_shape=(3, 4),
          grad_out_shape=(3, 5),
          w_shape=(5, 4),
          dim=0,
          upper_bound=8,
      ),
      dict(
          testcase_name="linear_backward_3d",
          x_shape=(2, 5, 4),
          grad_out_shape=(2, 5, 6),
          w_shape=(6, 4),
          dim=1,
          upper_bound=10,
      ),
  )
  def test_linear_backward_dynamic_input(
      self,
      x_shape: tuple[int, ...],
      grad_out_shape: tuple[int, ...],
      w_shape: tuple[int, ...],
      dim: int,
      upper_bound: int,
  ):
    def mark_dynamic(
        x: torch.Tensor, grad_out: torch.Tensor, w: torch.Tensor
    ) -> None:
      del w
      dynamism.mark_dynamic(x, dim, 2, upper_bound)
      dynamism.mark_dynamic(grad_out, dim, 2, upper_bound)

    def linear_backward_fn(
        x: torch.Tensor, grad_out: torch.Tensor, w: torch.Tensor
    ):
      if x.device.type == "cpu":
        x_req = x.detach().clone().requires_grad_(True)
        w_req = w.detach().clone().requires_grad_(True)
        b_req = torch.zeros(
            w.shape[0], dtype=x.dtype, device=x.device, requires_grad=True
        )
        out = torch.nn.functional.linear(x_req, w_req, b_req)
        out.backward(grad_out)
        return (x_req.grad, w_req.grad, b_req.grad)
      return torch.ops.aten.linear_backward(x, grad_out, w, [True, True, True])

    args = [
        torch.randint(-3, 4, shape, dtype=torch.float32)
        for shape in (x_shape, grad_out_shape, w_shape)
    ]
    act = self._run_bounded_dynamism_test(
        linear_backward_fn, mark_dynamic, *args
    )
    grad_x_dynamism_info = dynamism.get_dynamism_info(act[0])
    self.assertLen(grad_x_dynamism_info, 1)
    self.assertEqual(grad_x_dynamism_info[0].dimension, dim)
    self.assertEqual(grad_x_dynamism_info[0].lower_bound, 2)
    self.assertEqual(grad_x_dynamism_info[0].upper_bound, upper_bound)
    self.assertEmpty(dynamism.get_dynamism_info(act[1]))
    self.assertEmpty(dynamism.get_dynamism_info(act[2]))

  @parameterized.named_parameters(
      dict(
          testcase_name="matmul_2d",
          equation="ij,jk->ik",
          shapes=[(3, 4), (4, 5)],
          dynamic_indices=[0],
          dim=0,
          upper_bound=8,
      ),
      dict(
          testcase_name="bmm_3d",
          equation="bij,bjk->bik",
          shapes=[(2, 5, 4), (2, 4, 6)],
          dynamic_indices=[0],
          dim=1,
          upper_bound=10,
      ),
      dict(
          testcase_name="bmm_batch_dynamic",
          equation="bij,bjk->bik",
          shapes=[(3, 4, 5), (3, 5, 6)],
          dynamic_indices=[0, 1],
          dim=0,
          upper_bound=8,
      ),
  )
  def test_einsum_dynamic_input(
      self,
      equation: str,
      shapes: Sequence[tuple[int, ...]],
      dynamic_indices: Sequence[int],
      dim: int,
      upper_bound: int,
  ):
    def mark_dynamic(*tensors: torch.Tensor) -> None:
      for idx in dynamic_indices:
        dynamism.mark_dynamic(tensors[idx], dim, 2, upper_bound)

    einsum_fn = lambda *tensors: torch.einsum(equation, *tensors)
    args = [
        torch.randint(-3, 4, shape, dtype=torch.float32) for shape in shapes
    ]
    act = self._run_bounded_dynamism_test(einsum_fn, mark_dynamic, *args)
    act_dynamism_info = dynamism.get_dynamism_info(act)
    self.assertLen(act_dynamism_info, 1)
    self.assertEqual(act_dynamism_info[0].dimension, dim)
    self.assertEqual(act_dynamism_info[0].lower_bound, 2)
    self.assertEqual(act_dynamism_info[0].upper_bound, upper_bound)

  @parameterized.named_parameters(
      dict(
          testcase_name="einsum_backward_2d",
          equation="ij,jk->ik",
          x_shape=(3, 4),
          w_shape=(4, 5),
          grad_out_shape=(3, 5),
          dim=0,
          upper_bound=8,
      ),
      dict(
          testcase_name="einsum_backward_3d",
          equation="bij,bjk->bik",
          x_shape=(2, 5, 4),
          w_shape=(2, 4, 6),
          grad_out_shape=(2, 5, 6),
          dim=1,
          upper_bound=10,
      ),
  )
  def test_einsum_backward_dynamic_input(
      self,
      equation: str,
      x_shape: tuple[int, ...],
      w_shape: tuple[int, ...],
      grad_out_shape: tuple[int, ...],
      dim: int,
      upper_bound: int,
  ):
    def mark_dynamic(
        x: torch.Tensor, grad_out: torch.Tensor, w: torch.Tensor
    ) -> None:
      del w
      dynamism.mark_dynamic(x, dim, 2, upper_bound)
      dynamism.mark_dynamic(grad_out, dim, 2, upper_bound)

    def einsum_backward_fn(
        x: torch.Tensor, grad_out: torch.Tensor, w: torch.Tensor
    ):
      x_req = x.detach().clone().requires_grad_(True)
      w_req = w.detach().clone().requires_grad_(True)
      out = torch.einsum(equation, x_req, w_req)
      out.backward(grad_out)
      return (x_req.grad, w_req.grad)

    args = [
        torch.randint(-3, 4, shape, dtype=torch.float32)
        for shape in (x_shape, grad_out_shape, w_shape)
    ]
    act = self._run_bounded_dynamism_test(
        einsum_backward_fn, mark_dynamic, *args
    )
    grad_x_dynamism_info = dynamism.get_dynamism_info(act[0])
    self.assertLen(grad_x_dynamism_info, 1)
    self.assertEqual(grad_x_dynamism_info[0].dimension, dim)
    self.assertEqual(grad_x_dynamism_info[0].lower_bound, 2)
    self.assertEqual(grad_x_dynamism_info[0].upper_bound, upper_bound)
    self.assertEmpty(dynamism.get_dynamism_info(act[1]))

  def test_channels_last_permute_compiled_two_dynamic_spatial_dims(self):
    # Channels-last blocks (e.g. timm `LayerNorm2d` in ConvNeXt) permute NCHW
    # images to NHWC and back around a per-channel op. With both H and W
    # bounded, the permutes lower to reshapes with two bounded dimensions.
    def fn(x, w):
      y = torch.relu(x.permute(0, 2, 3, 1)) * w
      return y.permute(0, 3, 1, 2)

    args = [torch.randn(1, 4, 16, 16), torch.randn(4)]
    expected = fn(*args)
    x, w = [a.to(self.device) for a in args]
    torch._dynamo.mark_dynamic(x, 2, min=8, max=16)
    torch._dynamo.mark_dynamic(x, 3, min=8, max=16)
    compiled = torch.compile(fn, backend="tpu", dynamic=None)
    utils.assert_close(compiled(x, w).to("cpu"), expected)
    # A smaller image reuses the graph compiled for the bounded dims.
    small = torch.randn(1, 4, 8, 12)
    with torch._dynamo.config.patch(error_on_recompile=True):
      act = compiled(small.to(self.device), w)
    utils.assert_close(act.to("cpu"), fn(small, args[1]))

  @parameterized.named_parameters(
      dict(
          testcase_name="2d_dynamic_batch",
          shape=(3, 8),
          dim=0,
          upper_bound=10,
          affine=True,
          dtype=torch.float32,
      ),
      dict(
          testcase_name="3d_dynamic_sequence",
          shape=(2, 5, 8),
          dim=1,
          upper_bound=16,
          affine=True,
          dtype=torch.float32,
      ),
      dict(
          testcase_name="3d_dynamic_sequence_no_affine",
          shape=(2, 5, 8),
          dim=1,
          upper_bound=16,
          affine=False,
          dtype=torch.float32,
      ),
      # bf16 computes the statistics in f32, which takes a separate code path.
      dict(
          testcase_name="3d_dynamic_sequence_bf16",
          shape=(2, 5, 8),
          dim=1,
          upper_bound=16,
          affine=True,
          dtype=torch.bfloat16,
      ),
  )
  def test_layer_norm_dynamic_unnormalized_dim(
      self,
      shape: tuple[int, ...],
      dim: int,
      upper_bound: int,
      affine: bool,
      dtype: torch.dtype,
  ):
    normalized_shape = shape[-1:]

    def mark_dynamic(x: torch.Tensor, *unused_args: torch.Tensor) -> None:
      dynamism.mark_dynamic(x, dim, 2, upper_bound)

    def layer_norm_fn(x: torch.Tensor, *affine_args: torch.Tensor):
      return torch.nn.functional.layer_norm(x, normalized_shape, *affine_args)

    args = [torch.randn(shape, dtype=dtype)]
    if affine:
      args += [
          torch.randn(normalized_shape, dtype=dtype),
          torch.randn(normalized_shape, dtype=dtype),
      ]
    tol = 1e-2 if dtype == torch.bfloat16 else 1e-5
    act = self._run_bounded_dynamism_test(
        layer_norm_fn, mark_dynamic, *args, rtol=tol, atol=tol
    )
    act_dynamism_info = dynamism.get_dynamism_info(act)
    self.assertLen(act_dynamism_info, 1)
    self.assertEqual(act_dynamism_info[0].dimension, dim)
    self.assertEqual(act_dynamism_info[0].lower_bound, 2)
    self.assertEqual(act_dynamism_info[0].upper_bound, upper_bound)

  @parameterized.named_parameters(
      dict(
          testcase_name="3d_dynamic_sequence",
          affine=True,
          dtype=torch.float32,
      ),
      dict(
          testcase_name="3d_dynamic_sequence_no_affine",
          affine=False,
          dtype=torch.float32,
      ),
      # bf16 computes the gradients in f32, which takes a separate code path.
      dict(
          testcase_name="3d_dynamic_sequence_bf16",
          affine=True,
          dtype=torch.bfloat16,
      ),
  )
  def test_layer_norm_backward_dynamic_unnormalized_dim(
      self, affine: bool, dtype: torch.dtype
  ):
    shape, dim, upper_bound = (2, 5, 8), 1, 16
    normalized_shape = shape[-1:]

    def mark_dynamic(
        x: torch.Tensor, grad_out: torch.Tensor, *unused_args: torch.Tensor
    ) -> None:
      dynamism.mark_dynamic(x, dim, 2, upper_bound)
      dynamism.mark_dynamic(grad_out, dim, 2, upper_bound)

    def layer_norm_backward_fn(
        x: torch.Tensor, grad_out: torch.Tensor, *affine_args: torch.Tensor
    ):
      x_req = x.detach().clone().requires_grad_(True)
      affine_req = [
          a.detach().clone().requires_grad_(True) for a in affine_args
      ]
      out = torch.nn.functional.layer_norm(x_req, normalized_shape, *affine_req)
      out.backward(grad_out)
      return (x_req.grad, *(a.grad for a in affine_req))

    args = [torch.randn(shape, dtype=dtype), torch.randn(shape, dtype=dtype)]
    if affine:
      args += [
          torch.randn(normalized_shape, dtype=dtype),
          torch.randn(normalized_shape, dtype=dtype),
      ]
    tol = 5e-2 if dtype == torch.bfloat16 else 1e-4
    act = self._run_bounded_dynamism_test(
        layer_norm_backward_fn, mark_dynamic, *args, rtol=tol, atol=tol
    )
    grad_x_dynamism_info = dynamism.get_dynamism_info(act[0])
    self.assertLen(grad_x_dynamism_info, 1)
    self.assertEqual(grad_x_dynamism_info[0].dimension, dim)
    self.assertEqual(grad_x_dynamism_info[0].lower_bound, 2)
    self.assertEqual(grad_x_dynamism_info[0].upper_bound, upper_bound)
    # Weight and bias gradients reduce over the dynamic dimension.
    for grad_affine in act[1:]:
      self.assertEmpty(dynamism.get_dynamism_info(grad_affine))

  def test_rotary_embedding_compiled_dynamic_seq_len(self):
    # Rotary position embeddings as in HF Llama: `cos` and `sin` are computed
    # from `torch.arange(seq_len)` and multiplied with the bounded query.
    def fn(hidden, w, inv_freq):
      batch, seq_len, _ = hidden.shape
      q = (hidden @ w).view(batch, seq_len, -1, 8).transpose(1, 2)
      position_ids = torch.arange(seq_len, device=hidden.device).unsqueeze(0)
      inv_freq_expanded = inv_freq[None, :, None].expand(batch, -1, 1)
      freqs = (inv_freq_expanded @ position_ids[:, None, :].float()).transpose(
          1, 2
      )
      emb = torch.cat((freqs, freqs), dim=-1)
      cos, sin = emb.cos().unsqueeze(1), emb.sin().unsqueeze(1)
      half = q.shape[-1] // 2
      rotated = torch.cat((-q[..., half:], q[..., :half]), dim=-1)
      return q * cos + rotated * sin

    # Small integers and powers of two keep the matmuls exact on TPU.
    args = [
        torch.randint(-3, 4, (1, 16, 16), dtype=torch.float32),
        torch.randint(-3, 4, (16, 16), dtype=torch.float32),
        torch.tensor([1.0, 0.5, 0.25, 0.125]),
    ]
    expected = fn(*args)
    hidden, w, inv_freq = [a.to(self.device) for a in args]
    torch._dynamo.mark_dynamic(hidden, 1, min=2, max=16)
    compiled = torch.compile(fn, backend="tpu", dynamic=None)
    utils.assert_close(compiled(hidden, w, inv_freq).to("cpu"), expected)
    # A shorter sequence reuses the graph compiled for the bounded dim.
    short = torch.randint(-3, 4, (1, 5, 16), dtype=torch.float32)
    with torch._dynamo.config.patch(error_on_recompile=True):
      act = compiled(short.to(self.device), w, inv_freq)
    utils.assert_close(act.to("cpu"), fn(short, *args[1:]))

  def test_channels_last_residual_add_compiled_dynamic_spatial_dim(self):
    # ConvNeXt-style block: a channels-last op whose result is permuted back to
    # NCHW and added to the bounded input.
    def fn(x, w):
      y = x.permute(0, 2, 3, 1) * w
      return x + y.permute(0, 3, 1, 2)

    args = [torch.randn(1, 4, 16, 16), torch.randn(4)]
    expected = fn(*args)
    x, w = [a.to(self.device) for a in args]
    torch._dynamo.mark_dynamic(x, 2, min=8, max=16)
    compiled = torch.compile(fn, backend="tpu", dynamic=None)
    utils.assert_close(compiled(x, w).to("cpu"), expected)
    # A smaller image reuses the graph compiled for the bounded dim.
    small = torch.randn(1, 4, 9, 16)
    with torch._dynamo.config.patch(error_on_recompile=True):
      act = compiled(small.to(self.device), w)
    utils.assert_close(act.to("cpu"), fn(small, args[1]))

  def test_linalg_cross_dynamic_batch_dim(self):
    shape = (4, 3, 5)
    dyn_dim = 0
    upper_bound = 12
    a = torch.randn(shape, dtype=torch.float32)
    b = torch.randn(shape, dtype=torch.float32)

    def mark_dynamic(x: torch.Tensor, y: torch.Tensor) -> None:
      dynamism.mark_dynamic(x, dyn_dim, 2, upper_bound)
      dynamism.mark_dynamic(y, dyn_dim, 2, upper_bound)

    def cross_fn(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
      return torch.linalg.cross(x, y, dim=1)

    act = self._run_bounded_dynamism_test(cross_fn, mark_dynamic, a, b)
    act_dynamism_info = dynamism.get_dynamism_info(act)
    self.assertLen(act_dynamism_info, 1)
    self.assertEqual(act_dynamism_info[0].dimension, dyn_dim)
    self.assertEqual(act_dynamism_info[0].lower_bound, 2)
    self.assertEqual(act_dynamism_info[0].upper_bound, upper_bound)

  def test_avg_pool_ceil_mode_stride_one_dynamic_spatial(self) -> None:
    def pool_fn(tensor: torch.Tensor) -> torch.Tensor:
      return torch.nn.functional.avg_pool2d(
          tensor - 1.0,
          3,
          stride=1,
          padding=1,
          ceil_mode=True,
          count_include_pad=False,
      )

    def mark_dynamic(tensor: torch.Tensor) -> None:
      dynamism.mark_dynamic(tensor, 2, 2, 12)

    for height in (9, 6):
      input_tensor = torch.randn(1, 3, height, 9, dtype=torch.float64)
      act = self._run_bounded_dynamism_test(pool_fn, mark_dynamic, input_tensor)
      act_dynamism_info = dynamism.get_dynamism_info(act)
      self.assertLen(act_dynamism_info, 1)
      self.assertEqual(act_dynamism_info[0].dimension, 2)
      self.assertEqual(act_dynamism_info[0].lower_bound, 2)
      self.assertEqual(act_dynamism_info[0].upper_bound, 12)

  def test_avg_pool_ceil_mode_dynamic_batch(self) -> None:
    def pool_fn(tensor: torch.Tensor) -> torch.Tensor:
      return torch.nn.functional.avg_pool2d(
          tensor - 1.0,
          3,
          stride=2,
          padding=1,
          ceil_mode=True,
          count_include_pad=True,
      )

    def mark_dynamic(tensor: torch.Tensor) -> None:
      dynamism.mark_dynamic(tensor, 0, 2, 8)

    for batch_size in (3, 5):
      input_tensor = torch.randn(batch_size, 2, 6, 6, dtype=torch.float32)
      act = self._run_bounded_dynamism_test(pool_fn, mark_dynamic, input_tensor)
      act_dynamism_info = dynamism.get_dynamism_info(act)
      self.assertLen(act_dynamism_info, 1)
      self.assertEqual(act_dynamism_info[0].dimension, 0)
      self.assertEqual(act_dynamism_info[0].lower_bound, 2)
      self.assertEqual(act_dynamism_info[0].upper_bound, 8)

  @parameterized.named_parameters(
      dict(
          testcase_name="avg_pool1d_count_include_pad_true",
          spatial_dim_count=1,
          count_include_pad=True,
          divisor_override=None,
      ),
      dict(
          testcase_name="avg_pool1d_count_include_pad_false",
          spatial_dim_count=1,
          count_include_pad=False,
          divisor_override=None,
      ),
      dict(
          testcase_name="avg_pool2d_count_include_pad_true",
          spatial_dim_count=2,
          count_include_pad=True,
          divisor_override=None,
      ),
      dict(
          testcase_name="avg_pool2d_count_include_pad_false",
          spatial_dim_count=2,
          count_include_pad=False,
          divisor_override=None,
      ),
      dict(
          testcase_name="avg_pool2d_divisor_override",
          spatial_dim_count=2,
          count_include_pad=True,
          divisor_override=4,
      ),
  )
  def test_avg_pool_ceil_mode_stride_gt_one_dynamic_spatial(
      self,
      spatial_dim_count: int,
      count_include_pad: bool,
      divisor_override: int | None,
  ) -> None:
    def pool_fn(tensor: torch.Tensor) -> torch.Tensor:
      shifted_tensor = tensor - 1.0
      if spatial_dim_count == 1:
        return torch.nn.functional.avg_pool1d(
            shifted_tensor,
            3,
            stride=2,
            padding=1,
            ceil_mode=True,
            count_include_pad=count_include_pad,
        )
      return torch.nn.functional.avg_pool2d(
          shifted_tensor,
          3,
          stride=2,
          padding=1,
          ceil_mode=True,
          count_include_pad=count_include_pad,
          divisor_override=divisor_override,
      )

    expected_upper_bounds = {7: 4, 12: 7}
    for max_spatial_size in (7, 12):

      def mark_dynamic(
          tensor: torch.Tensor, upper_bound: int = max_spatial_size
      ) -> None:
        dynamism.mark_dynamic(tensor, 2, 4, upper_bound)

      for spatial_size in (6, 7):
        if spatial_dim_count == 1:
          input_tensor = -torch.rand(1, 2, spatial_size, dtype=torch.float32)
        else:
          input_tensor = -torch.rand(1, 2, spatial_size, 6, dtype=torch.float32)

        act = self._run_bounded_dynamism_test(
            pool_fn, mark_dynamic, input_tensor
        )
        act_dynamism_info = dynamism.get_dynamism_info(act)
        self.assertLen(act_dynamism_info, 1)
        self.assertEqual(act_dynamism_info[0].dimension, 2)
        self.assertEqual(act_dynamism_info[0].lower_bound, 2)
        self.assertEqual(
            act_dynamism_info[0].upper_bound,
            expected_upper_bounds[max_spatial_size],
        )

  def test_avg_pool_ceil_mode_trailing_window_guard(self) -> None:
    def pool_fn(tensor: torch.Tensor) -> torch.Tensor:
      return torch.nn.functional.avg_pool2d(
          tensor - 1.0,
          4,
          stride=4,
          padding=2,
          ceil_mode=True,
          count_include_pad=True,
      )

    def mark_dynamic(tensor: torch.Tensor) -> None:
      dynamism.mark_dynamic(tensor, 2, 4, 9)

    for height in (5, 6, 7):
      input_tensor = -torch.rand(1, 2, height, 6, dtype=torch.float32)
      act = self._run_bounded_dynamism_test(pool_fn, mark_dynamic, input_tensor)
      act_dynamism_info = dynamism.get_dynamism_info(act)
      self.assertLen(act_dynamism_info, 1)
      self.assertEqual(act_dynamism_info[0].dimension, 2)
      self.assertEqual(act_dynamism_info[0].lower_bound, 2)
      self.assertEqual(act_dynamism_info[0].upper_bound, 3)

  def test_avg_pool_ceil_mode_compiled_multi_dynamic_spatial(self) -> None:
    def pool_fn(tensor: torch.Tensor) -> torch.Tensor:
      return torch.nn.functional.avg_pool2d(
          tensor - 1.0,
          3,
          stride=2,
          padding=1,
          ceil_mode=True,
          count_include_pad=False,
      )

    compiled_fn = torch.compile(pool_fn, backend="tpu", dynamic=None)
    first_input = -torch.rand(1, 2, 7, 5, dtype=torch.float32)
    first_input_tpu = first_input.to(self.device)
    torch._dynamo.mark_dynamic(first_input_tpu, 2)
    torch._dynamo.mark_dynamic(first_input_tpu, 3)
    utils.assert_close(
        compiled_fn(first_input_tpu).to("cpu"), pool_fn(first_input)
    )

    # Keep spatial sizes odd across the no-recompile check because PyTorch <
    # 2.12's meta `div_rtn` guards on `(size % stride) != 0`.
    second_input = -torch.rand(1, 2, 5, 9, dtype=torch.float32)
    with torch._dynamo.config.patch(error_on_recompile=True):
      act_second = compiled_fn(second_input.to(self.device))
    utils.assert_close(act_second.to("cpu"), pool_fn(second_input))

    even_input = -torch.rand(1, 2, 6, 8, dtype=torch.float32)
    act_even = compiled_fn(even_input.to(self.device))
    utils.assert_close(act_even.to("cpu"), pool_fn(even_input))

  @parameterized.named_parameters(
      dict(
          testcase_name="avg_pool1d",
          pool_fn=torch.nn.functional.avg_pool1d,
          input_shape=(2, 3, 16),
      ),
      dict(
          testcase_name="avg_pool2d",
          pool_fn=torch.nn.functional.avg_pool2d,
          input_shape=(2, 3, 4, 16),
      ),
      dict(
          testcase_name="avg_pool3d",
          pool_fn=torch.nn.functional.avg_pool3d,
          input_shape=(2, 2, 3, 4, 10),
      ),
  )
  def test_avg_pool_backward_compiled_dynamic_spatial(
      self, pool_fn: Callable[..., torch.Tensor], input_shape: tuple[int, ...]
  ) -> None:
    def pool(tensor: torch.Tensor) -> torch.Tensor:
      return pool_fn(tensor, kernel_size=3, stride=2, padding=1)

    compiled_pool = torch.compile(pool, backend="tpu", fullgraph=True)

    def check(size: int, mark_dynamic: bool) -> None:
      x = torch.randn(*input_shape[:-1], size, requires_grad=True)
      x_tpu = x.detach().to(self.device).requires_grad_(True)
      if mark_dynamic:
        torch._dynamo.mark_dynamic(x_tpu, x_tpu.dim() - 1)
      expected = pool(x)
      act = compiled_pool(x_tpu)
      utils.assert_close(act.to("cpu"), expected)
      grad_output = torch.randn_like(expected)
      expected.backward(grad_output)
      act.backward(grad_output.to(self.device))
      utils.assert_close(x_tpu.grad.to("cpu"), x.grad)

    check(input_shape[-1], mark_dynamic=True)
    # Keep the last dimension even because PyTorch < 2.12 guards on its parity
    # with stride 2.
    with torch._dynamo.config.patch(error_on_recompile=True):
      check(input_shape[-1] + 8, mark_dynamic=False)

  def test_avg_pool_backward_compiled_ceil_mode_multi_dynamic_spatial(
      self,
  ) -> None:
    def pool_fn(tensor: torch.Tensor) -> torch.Tensor:
      return torch.nn.functional.avg_pool2d(
          tensor,
          3,
          stride=2,
          padding=1,
          ceil_mode=True,
          count_include_pad=False,
      )

    compiled_fn = torch.compile(pool_fn, backend="tpu", dynamic=None)

    def check(shape: tuple[int, ...], mark_dynamic: bool) -> None:
      x = (-torch.rand(*shape)).requires_grad_(True)
      x_tpu = x.detach().to(self.device).requires_grad_(True)
      if mark_dynamic:
        torch._dynamo.mark_dynamic(x_tpu, 2)
        torch._dynamo.mark_dynamic(x_tpu, 3)
      expected = pool_fn(x)
      act = compiled_fn(x_tpu)
      utils.assert_close(act.to("cpu"), expected)
      grad_output = torch.randn_like(expected)
      expected.backward(grad_output)
      act.backward(grad_output.to(self.device))
      utils.assert_close(x_tpu.grad.to("cpu"), x.grad)

    check((1, 2, 7, 5), mark_dynamic=True)
    # Keep spatial sizes odd because PyTorch < 2.12's meta `div_rtn` guards on
    # `(size % stride) != 0`.
    with torch._dynamo.config.patch(error_on_recompile=True):
      check((1, 2, 5, 9), mark_dynamic=False)

  @parameterized.named_parameters(
      dict(testcase_name="max_pool1d", spatial_dim_count=1),
      dict(testcase_name="max_pool2d", spatial_dim_count=2),
      dict(testcase_name="max_pool3d", spatial_dim_count=3),
  )
  def test_max_pool_ceil_mode_stride_gt_one_dynamic_spatial(
      self, spatial_dim_count: int
  ) -> None:
    def pool_fn(tensor: torch.Tensor) -> torch.Tensor:
      shifted_tensor = tensor - 1.0
      if spatial_dim_count == 1:
        return torch.nn.functional.max_pool1d(
            shifted_tensor, 3, stride=2, padding=1, ceil_mode=True
        )
      if spatial_dim_count == 2:
        return torch.nn.functional.max_pool2d(
            shifted_tensor, 3, stride=2, padding=1, ceil_mode=True
        )
      return torch.nn.functional.max_pool3d(
          shifted_tensor, 3, stride=2, padding=1, ceil_mode=True
      )

    expected_upper_bounds = {7: 4, 12: 7}
    for max_spatial_size in (7, 12):

      def mark_dynamic(
          tensor: torch.Tensor, upper_bound: int = max_spatial_size
      ) -> None:
        dynamism.mark_dynamic(tensor, 2, 4, upper_bound)

      for spatial_size in (6, 7):
        if spatial_dim_count == 1:
          input_tensor = -torch.rand(1, 2, spatial_size, dtype=torch.float32)
        elif spatial_dim_count == 2:
          input_tensor = -torch.rand(1, 2, spatial_size, 6, dtype=torch.float32)
        else:
          input_tensor = -torch.rand(
              1, 2, spatial_size, 4, 4, dtype=torch.float32
          )

        act = self._run_bounded_dynamism_test(
            pool_fn, mark_dynamic, input_tensor
        )
        act_dynamism_info = dynamism.get_dynamism_info(act)
        self.assertLen(act_dynamism_info, 1)
        self.assertEqual(act_dynamism_info[0].dimension, 2)
        self.assertEqual(act_dynamism_info[0].lower_bound, 2)
        self.assertEqual(
            act_dynamism_info[0].upper_bound,
            expected_upper_bounds[max_spatial_size],
        )

  def test_max_pool_ceil_mode_trailing_window_guard(self) -> None:
    def pool_fn(tensor: torch.Tensor) -> torch.Tensor:
      return torch.nn.functional.max_pool2d(
          tensor - 1.0, 4, stride=4, padding=2, ceil_mode=True
      )

    def mark_dynamic(tensor: torch.Tensor) -> None:
      dynamism.mark_dynamic(tensor, 2, 4, 9)

    for height in (5, 6, 7):
      input_tensor = -torch.rand(1, 2, height, 6, dtype=torch.float32)
      act = self._run_bounded_dynamism_test(pool_fn, mark_dynamic, input_tensor)
      act_dynamism_info = dynamism.get_dynamism_info(act)
      self.assertLen(act_dynamism_info, 1)
      self.assertEqual(act_dynamism_info[0].dimension, 2)
      self.assertEqual(act_dynamism_info[0].lower_bound, 2)
      self.assertEqual(act_dynamism_info[0].upper_bound, 3)

  def test_attention_mask_compiled_dynamic_seq_len(self):
    # Like HF transformers, broadcasts a [batch, 1, seq, seq] mask to the
    # [batch, heads, seq, seq] scores, i.e. to two bounded dims.
    def fn(q, k, mask):
      scores = q @ k.transpose(-1, -2)
      keep = (mask[:, None, :, None] * mask[:, None, None, :]).bool()
      return torch.where(keep, scores, torch.finfo(scores.dtype).min)

    # Small integers keep the matmul exact on TPU.
    def make_args(seq_len):
      return [
          torch.randint(-3, 4, (1, 2, seq_len, 4), dtype=torch.float32),
          torch.randint(-3, 4, (1, 2, seq_len, 4), dtype=torch.float32),
          torch.randint(0, 2, (1, seq_len), dtype=torch.int32),
      ]

    args = make_args(16)
    expected = fn(*args)
    q, k, mask = [a.to(self.device) for a in args]
    torch._dynamo.mark_dynamic(q, 2, min=2, max=16)
    torch._dynamo.mark_dynamic(k, 2, min=2, max=16)
    torch._dynamo.mark_dynamic(mask, 1, min=2, max=16)
    compiled = torch.compile(fn, backend="tpu", dynamic=None)
    utils.assert_close(compiled(q, k, mask).to("cpu"), expected)
    # A shorter sequence reuses the graph compiled for the bounded dims.
    short = make_args(5)
    with torch._dynamo.config.patch(error_on_recompile=True):
      act = compiled(*[a.to(self.device) for a in short])
    utils.assert_close(act.to("cpu"), fn(*short))

  def test_channel_broadcast_compiled_two_dynamic_spatial_dims(self):
    # Broadcasts [1, 1, H, W] to [1, C, H, W] with both H and W dynamic, like
    # the mean in timm `LayerNorm2d`.
    def fn(x):
      return x - x[:, :1]

    args = [torch.randn(1, 4, 16, 16)]
    expected = fn(*args)
    x = args[0].to(self.device)
    torch._dynamo.mark_dynamic(x, 2, min=8, max=16)
    torch._dynamo.mark_dynamic(x, 3, min=8, max=16)
    compiled = torch.compile(fn, backend="tpu", dynamic=None)
    utils.assert_close(compiled(x).to("cpu"), expected)
    # A smaller image reuses the graph compiled for the bounded dims.
    small = torch.randn(1, 4, 8, 12)
    with torch._dynamo.config.patch(error_on_recompile=True):
      act = compiled(small.to(self.device))
    utils.assert_close(act.to("cpu"), fn(small))

  @parameterized.named_parameters(
      dict(testcase_name="ord_0", ord_val=0.0),
      dict(testcase_name="ord_1", ord_val=1.0),
      dict(testcase_name="ord_2", ord_val=2.0),
      dict(testcase_name="ord_neg_1", ord_val=-1.0),
      dict(testcase_name="ord_neg_2", ord_val=-2.0),
      dict(testcase_name="ord_inf", ord_val=float("inf")),
      dict(testcase_name="ord_neg_inf", ord_val=float("-inf")),
  )
  def test_foreach_norm_eager_dynamic(self, ord_val: float) -> None:
    def norm_fn(x: torch.Tensor, y: torch.Tensor):
      return torch._foreach_norm([x, y], ord=ord_val)

    def mark_dynamic(x: torch.Tensor, y: torch.Tensor) -> None:
      dynamism.mark_dynamic(x, 0, 2, 10)
      dynamism.mark_dynamic(y, 1, 2, 12)

    x = torch.tensor(
        [[1.0, -2.0, 3.0], [4.0, -5.0, 6.0], [-1.5, 2.5, -3.5]],
        dtype=torch.float32,
    )
    y = torch.tensor(
        [[1.0, 0.0, -2.0, 4.0], [-3.0, 2.0, 1.0, -0.5]],
        dtype=torch.float32,
    )
    self._run_bounded_dynamism_test(norm_fn, mark_dynamic, x, y)

  def test_foreach_norm_compiled_ord_zero_multi_dynamic(self) -> None:
    def norm_fn(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
      norms = torch._foreach_norm([x, y], ord=0.0)
      return norms[0] + norms[1]

    compiled_fn = torch.compile(norm_fn, backend="tpu", dynamic=None)
    x1 = torch.tensor(
        [[1.0, 0.0, -2.0, 3.0], [0.0, 4.0, -5.0, 0.0], [1.5, 0.0, 2.5, -3.5]],
        dtype=torch.float32,
    )
    y1 = torch.tensor([[0.0, 1.0, -2.0], [3.0, 0.0, 4.0]], dtype=torch.float32)
    x1_tpu = x1.to(self.device)
    y1_tpu = y1.to(self.device)
    torch._dynamo.mark_dynamic(x1_tpu, 0, min=2, max=16)
    torch._dynamo.mark_dynamic(x1_tpu, 1, min=2, max=16)
    torch._dynamo.mark_dynamic(y1_tpu, 0, min=2, max=16)
    torch._dynamo.mark_dynamic(y1_tpu, 1, min=2, max=16)
    utils.assert_close(compiled_fn(x1_tpu, y1_tpu).to("cpu"), norm_fn(x1, y1))

    x2 = torch.tensor([[1.0, 0.0], [0.0, -2.0], [3.0, 4.0], [0.0, 5.0]])
    y2 = torch.tensor(
        [[1.0, 2.0, 0.0, -1.0], [0.0, 0.0, 3.0, 4.0], [-5.0, 6.0, 0.0, 7.0]]
    )
    with torch._dynamo.config.patch(error_on_recompile=True):
      act = compiled_fn(x2.to(self.device), y2.to(self.device))
    utils.assert_close(act.to("cpu"), norm_fn(x2, y2))

  @parameterized.named_parameters(
      dict(testcase_name="ord_1", ord_val=1.0),
      dict(testcase_name="ord_2", ord_val=2.0),
      dict(testcase_name="ord_inf", ord_val=float("inf")),
  )
  def test_foreach_norm_compiled_grad_multi_dynamic(
      self, ord_val: float
  ) -> None:
    def loss_fn(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
      norms = torch._foreach_norm([x, y], ord=ord_val)
      return norms[0] + norms[1]

    compiled_fn = torch.compile(loss_fn, backend="tpu", dynamic=None)

    def run_step(
        shapes: tuple[tuple[int, int], tuple[int, int]],
        mark_dims: bool,
    ) -> None:
      (h1, w1), (h2, w2) = shapes
      x_cpu = (
          torch.arange(1, h1 * w1 + 1, dtype=torch.float32)
          .reshape(h1, w1)
          .requires_grad_(True)
      )
      y_cpu = (
          (-torch.arange(1, h2 * w2 + 1, dtype=torch.float32))
          .reshape(h2, w2)
          .requires_grad_(True)
      )
      expected_out = loss_fn(x_cpu, y_cpu)
      expected_out.backward()

      x_tpu = x_cpu.detach().to(self.device).requires_grad_(True)
      y_tpu = y_cpu.detach().to(self.device).requires_grad_(True)
      if mark_dims:
        torch._dynamo.mark_dynamic(x_tpu, 0, min=2, max=16)
        torch._dynamo.mark_dynamic(x_tpu, 1, min=2, max=16)
        torch._dynamo.mark_dynamic(y_tpu, 0, min=2, max=16)
        torch._dynamo.mark_dynamic(y_tpu, 1, min=2, max=16)

      act_out = compiled_fn(x_tpu, y_tpu)
      act_out.backward()
      utils.assert_close(act_out.to("cpu"), expected_out)
      utils.assert_close(x_tpu.grad.to("cpu"), x_cpu.grad)
      utils.assert_close(y_tpu.grad.to("cpu"), y_cpu.grad)

    run_step(((4, 6), (3, 5)), mark_dims=True)
    with torch._dynamo.config.patch(error_on_recompile=True):
      run_step(((6, 4), (5, 3)), mark_dims=False)

  @parameterized.named_parameters(
      ("zeros_like_direct", lambda x: torch.zeros_like(x)),
      ("ones_like_direct", lambda x: torch.ones_like(x)),
      ("zeros_like_device_str", lambda x: torch.zeros_like(x, device="tpu")),
      ("ones_like_dtype", lambda x: torch.ones_like(x, dtype=torch.int32)),
      (
          "ones_like_deferred_chain",
          lambda x: torch.ones_like(x.sum(-1, keepdim=True)),
      ),
  )
  def test_zeros_and_ones_like_preserve_bounded_dynamism(
      self, like_fn: Callable[[torch.Tensor], torch.Tensor]
  ) -> None:
    def mark_dynamic(tensor: torch.Tensor) -> None:
      dynamism.mark_dynamic(tensor, 0, 2, 10)

    for rows in (4, 7):
      input_tensor = torch.randn(rows, 5, dtype=torch.float32)
      act = self._run_bounded_dynamism_test(like_fn, mark_dynamic, input_tensor)
      act_dynamism_info = dynamism.get_dynamism_info(act)
      self.assertLen(act_dynamism_info, 1)
      self.assertEqual(act_dynamism_info[0].dimension, 0)
      self.assertEqual(act_dynamism_info[0].lower_bound, 2)
      self.assertEqual(act_dynamism_info[0].upper_bound, 10)

  @parameterized.named_parameters(
      dict(
          testcase_name="static_slice_view",
          like_fn=lambda x: torch.zeros_like(x[0]),
          cols=5,
      ),
      dict(
          testcase_name="empty",
          like_fn=lambda x: torch.ones_like(x),
          cols=0,
      ),
  )
  def test_zeros_and_ones_like_static_fallback(
      self, like_fn: Callable[[torch.Tensor], torch.Tensor], cols: int
  ) -> None:
    def mark_dynamic(tensor: torch.Tensor) -> None:
      dynamism.mark_dynamic(tensor, 0, 2, 10)

    input_tensor = torch.randn(4, cols, dtype=torch.float32)
    act = self._run_bounded_dynamism_test(like_fn, mark_dynamic, input_tensor)
    self.assertEmpty(dynamism.get_dynamism_info(act))

  @parameterized.named_parameters(
      dict(
          testcase_name="x1_rows_p1",
          p=1.0,
          x1_shape=(2, 4, 3),
          x2_shape=(2, 6, 3),
          x1_dynamic_dim=1,
          x2_dynamic_dim=None,
          expected_dynamic_dims=(1,),
      ),
      dict(
          testcase_name="x2_rows_p1",
          p=1.0,
          x1_shape=(2, 4, 3),
          x2_shape=(2, 6, 3),
          x1_dynamic_dim=None,
          x2_dynamic_dim=1,
          expected_dynamic_dims=(2,),
      ),
      dict(
          testcase_name="both_rows_p2",
          p=2.0,
          x1_shape=(2, 4, 3),
          x2_shape=(2, 6, 3),
          x1_dynamic_dim=1,
          x2_dynamic_dim=1,
          expected_dynamic_dims=(1, 2),
      ),
      dict(
          testcase_name="both_rows_p2_mm",
          p=2.0,
          x1_shape=(2, 4, 3),
          x2_shape=(2, 6, 3),
          x1_dynamic_dim=1,
          x2_dynamic_dim=1,
          expected_dynamic_dims=(1, 2),
          compute_mode="use_mm_for_euclid_dist",
          # The matmul-based path runs at default TPU matmul precision.
          tol=2e-2,
      ),
      dict(
          testcase_name="both_rows_p0",
          p=0.0,
          x1_shape=(2, 4, 3),
          x2_shape=(2, 6, 3),
          x1_dynamic_dim=1,
          x2_dynamic_dim=1,
          expected_dynamic_dims=(1, 2),
      ),
      dict(
          testcase_name="both_rows_single_feature_p2",
          p=2.0,
          x1_shape=(2, 4, 1),
          x2_shape=(2, 6, 1),
          x1_dynamic_dim=1,
          x2_dynamic_dim=1,
          expected_dynamic_dims=(1, 2),
          compute_mode="donot_use_mm_for_euclid_dist",
      ),
      dict(
          testcase_name="broadcast_batch_p1",
          p=1.0,
          x1_shape=(4, 3),
          x2_shape=(5, 6, 3),
          x1_dynamic_dim=None,
          x2_dynamic_dim=0,
          expected_dynamic_dims=(0,),
      ),
  )
  def test_cdist_dynamic_input(
      self,
      p: float,
      x1_shape: tuple[int, ...],
      x2_shape: tuple[int, ...],
      x1_dynamic_dim: int | None,
      x2_dynamic_dim: int | None,
      expected_dynamic_dims: tuple[int, ...],
      compute_mode: str = "use_mm_for_euclid_dist_if_necessary",
      tol: float = 1e-4,
  ) -> None:
    upper_bound = 10

    def mark_dynamic(x1: torch.Tensor, x2: torch.Tensor) -> None:
      if x1_dynamic_dim is not None:
        dynamism.mark_dynamic(x1, x1_dynamic_dim, 2, upper_bound)
      if x2_dynamic_dim is not None:
        dynamism.mark_dynamic(x2, x2_dynamic_dim, 2, upper_bound)

    def cdist_fn(x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
      return torch.cdist(x1, x2, p=p, compute_mode=compute_mode)

    x1 = torch.randn(x1_shape, dtype=torch.float32)
    x2 = torch.randn(x2_shape, dtype=torch.float32)
    act = self._run_bounded_dynamism_test(
        cdist_fn, mark_dynamic, x1, x2, rtol=tol, atol=tol
    )
    act_dynamism_info = dynamism.get_dynamism_info(act)
    self.assertEqual(
        [info.dimension for info in act_dynamism_info],
        list(expected_dynamic_dims),
    )
    for info in act_dynamism_info:
      self.assertEqual(info.upper_bound, upper_bound)

  # Each entry of `dynamic_dims` is `(tensor_index, dim, upper_bound)`, where
  # tensor 0 is `data` and tensor 1 is `lengths` or `offsets`. Zero lengths
  # cover empty segments.
  @parameterized.named_parameters(
      dict(
          testcase_name="lengths_bounded_data_dim",
          data_shape=(6, 3),
          segments=[2, 0, 3, 1],
          use_offsets=False,
          axis=0,
          dynamic_dims=[(0, 0, 10)],
      ),
      dict(
          testcase_name="lengths_bounded_segment_dim",
          data_shape=(6, 3),
          segments=[2, 0, 3, 1],
          use_offsets=False,
          axis=0,
          dynamic_dims=[(1, 0, 10)],
      ),
      dict(
          testcase_name="lengths_bounded_data_and_segment_dims",
          data_shape=(6, 3),
          segments=[2, 0, 3, 1],
          use_offsets=False,
          axis=0,
          dynamic_dims=[(0, 0, 10), (1, 0, 10)],
      ),
      dict(
          testcase_name="lengths_bounded_window_dim",
          data_shape=(6, 3),
          segments=[2, 0, 3, 1],
          use_offsets=False,
          axis=0,
          dynamic_dims=[(0, 1, 8)],
      ),
      dict(
          testcase_name="offsets_bounded_data_dim",
          data_shape=(6, 3),
          segments=[0, 2, 2, 5, 6],
          use_offsets=True,
          axis=0,
          dynamic_dims=[(0, 0, 10)],
      ),
      dict(
          testcase_name="offsets_bounded_segment_dim",
          data_shape=(6, 3),
          segments=[0, 2, 2, 5, 6],
          use_offsets=True,
          axis=0,
          dynamic_dims=[(1, 0, 10)],
      ),
      dict(
          testcase_name="lengths_axis_1_bounded_outer_dim",
          data_shape=(3, 6, 2),
          segments=[[1, 2, 3], [0, 6, 0], [3, 3, 0]],
          use_offsets=False,
          axis=1,
          dynamic_dims=[(0, 0, 8), (1, 0, 8)],
      ),
      dict(
          testcase_name="lengths_axis_1_bounded_window_and_segment_dims",
          data_shape=(3, 6, 2),
          segments=[[1, 2, 3], [0, 6, 0], [3, 3, 0]],
          use_offsets=False,
          axis=1,
          dynamic_dims=[(0, 2, 6), (1, 1, 10)],
      ),
      dict(
          testcase_name="offsets_axis_1_bounded_outer_dim",
          data_shape=(3, 6, 2),
          segments=[[0, 1, 3, 6], [0, 0, 6, 6], [0, 3, 6, 6]],
          use_offsets=True,
          axis=1,
          dynamic_dims=[(0, 0, 8), (1, 0, 8)],
      ),
      dict(
          testcase_name="offsets_axis_1_bounded_data_and_segment_dims",
          data_shape=(3, 6, 2),
          segments=[[0, 1, 3, 6], [0, 0, 6, 6], [0, 3, 6, 6]],
          use_offsets=True,
          axis=1,
          dynamic_dims=[(0, 1, 10), (1, 1, 10)],
      ),
  )
  def test_segment_reduce_dynamic_input(
      self,
      data_shape: tuple[int, ...],
      segments: Sequence[int] | Sequence[Sequence[int]],
      use_offsets: bool,
      axis: int,
      dynamic_dims: Sequence[tuple[int, int, int]],
  ) -> None:
    def mark_dynamic(*tensors: torch.Tensor) -> None:
      for tensor_index, dim, upper_bound in dynamic_dims:
        dynamism.mark_dynamic(tensors[tensor_index], dim, 2, upper_bound)

    data = torch.randint(-3, 4, data_shape, dtype=torch.float32)
    segment_info = torch.tensor(segments, dtype=torch.int64)
    # Mean of an empty segment without an initial value is NaN.
    for reduce, initial in (
        ("sum", None),
        ("prod", None),
        ("max", None),
        ("min", None),
        ("mean", 2.0),
    ):
      with self.subTest(reduce=reduce):
        tt_testing.reset_eager_state()

        def segment_reduce_fn(
            data: torch.Tensor,
            segment_info: torch.Tensor,
            reduce: str = reduce,
            initial: float | None = initial,
        ) -> torch.Tensor:
          segment_kwarg = "offsets" if use_offsets else "lengths"
          return torch.segment_reduce(
              data,
              reduce,
              axis=axis,
              initial=initial,
              **{segment_kwarg: segment_info},
          )

        self._run_bounded_dynamism_test(
            segment_reduce_fn, mark_dynamic, data, segment_info
        )

  @parameterized.named_parameters(
      dict(testcase_name="lengths", use_offsets=False),
      dict(testcase_name="offsets", use_offsets=True),
  )
  def test_segment_reduce_compiled_multi_dynamic(self, use_offsets: bool):
    def segment_reduce_fn(
        data: torch.Tensor, segment_info: torch.Tensor
    ) -> torch.Tensor:
      segment_kwarg = "offsets" if use_offsets else "lengths"
      return torch.segment_reduce(
          data, "sum", axis=1, **{segment_kwarg: segment_info}
      )

    def make_inputs(
        lengths: Sequence[Sequence[int]], window: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
      lengths = torch.tensor(lengths, dtype=torch.int64)
      data_shape = (lengths.shape[0], int(lengths[0].sum()), window)
      data = torch.randint(-3, 4, data_shape, dtype=torch.float32)
      if not use_offsets:
        return data, lengths
      offsets = torch.nn.functional.pad(torch.cumsum(lengths, dim=1), (1, 0))
      return data, offsets

    compiled_fn = torch.compile(segment_reduce_fn, backend="tpu", dynamic=None)
    data, segment_info = make_inputs(
        [[1, 2, 3], [0, 6, 0], [3, 3, 0]], window=4
    )
    data_tpu = data.to(self.device)
    segment_info_tpu = segment_info.to(self.device)
    for dim in range(data_tpu.dim()):
      torch._dynamo.mark_dynamic(data_tpu, dim, min=2, max=16)
    for dim in range(segment_info_tpu.dim()):
      # PyTorch guards against a single segment, i.e. offsets of size 2.
      min_size = 3 if use_offsets and dim == segment_info_tpu.dim() - 1 else 2
      torch._dynamo.mark_dynamic(segment_info_tpu, dim, min=min_size, max=16)
    utils.assert_close(
        compiled_fn(data_tpu, segment_info_tpu).to("cpu"),
        segment_reduce_fn(data, segment_info),
    )

    # Other sizes of every bounded dim reuse the compiled graph.
    data, segment_info = make_inputs(
        [[2, 0, 1, 2], [1, 1, 1, 2], [5, 0, 0, 0], [0, 0, 0, 5]], window=3
    )
    with torch._dynamo.config.patch(error_on_recompile=True):
      act = compiled_fn(data.to(self.device), segment_info.to(self.device))
    utils.assert_close(act.to("cpu"), segment_reduce_fn(data, segment_info))

  @parameterized.named_parameters(
      dict(testcase_name="fake_quant_on", fake_quant_on=1),
      dict(testcase_name="fake_quant_off", fake_quant_on=0),
  )
  def test_fused_moving_avg_obs_fq_helper_uninitialized_dynamic_channels(
      self, fake_quant_on: int
  ) -> None:
    # Empty observer buffers are uninitialized, so the op initializes them with
    # the bounded channel dimension of `x`.
    def fq_fn(x, obs_on, fq_on, rmin, rmax, scale, zp):
      rmin_c, rmax_c = rmin.clone(), rmax.clone()
      scale_c, zp_c = scale.clone(), zp.clone()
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
      outputs = (out, mask, rmin_c, rmax_c, scale_c, zp_c)
      # With fake_quant_on 0, the CPU kernel leaves the resized scale and
      # zero_point uninitialized.
      return outputs if fake_quant_on else outputs[:4]

    def mark_dynamic(x: torch.Tensor, *unused_args: torch.Tensor) -> None:
      dynamism.mark_dynamic(x, 0, 2, 10)

    args = (
        torch.randn(5, 3, dtype=torch.float32),
        torch.tensor([1]),
        torch.tensor([fake_quant_on]),
        torch.empty(0, dtype=torch.float32),
        torch.empty(0, dtype=torch.float32),
        torch.empty(0, dtype=torch.float32),
        torch.empty(0, dtype=torch.int32),
    )
    # Fake quantization can round an element to an adjacent quantization level.
    self._run_bounded_dynamism_test(
        fq_fn, mark_dynamic, *args, rtol=2e-2, atol=2e-2
    )

  @parameterized.named_parameters(
      dict(testcase_name="clamp", is_clamp_min=False),
      dict(testcase_name="clamp_min", is_clamp_min=True),
  )
  def test_clamp_compiled_multi_dim_broadcast_and_grad(
      self, is_clamp_min: bool
  ):
    # Exercises multi-bounded-dimension tensor broadcasting (both rank-expanding
    # `(s1, s2)` and size-1 `(s0, 1, s2)` into `(s0, s1, s2)`) in forward and
    # backward graphs without recompilation across shape changes.
    def run_ref(x, lo, hi, grad_out):
      x_ref = x.detach().clone().requires_grad_(True)
      lo_ref = lo.detach().clone().requires_grad_(True)
      hi_ref = hi.detach().clone().requires_grad_(True)
      if is_clamp_min:
        y = torch.clamp_min(torch.clamp_min(x_ref, lo_ref), hi_ref)
      else:
        y = torch.clamp(x_ref, lo_ref, hi_ref)
      y.backward(grad_out)
      return y.detach(), x_ref.grad, lo_ref.grad, hi_ref.grad

    def step(x, lo, hi, grad_out):
      if is_clamp_min:
        y = torch.clamp_min(torch.clamp_min(x, lo), hi)
      else:
        y = torch.clamp(x, lo, hi)
      gx, glo, ghi = torch.autograd.grad(y, (x, lo, hi), grad_out)
      return y, gx, glo, ghi

    compiled = torch.compile(step, backend="tpu", dynamic=None)

    def make_inputs(s0: int, s1: int, s2: int):
      # Distinct magnitudes and overlapping lo/hi ranges avoid boundary ties and
      # ensure both lo and hi receive non-zero gradients in clamp and clamp_min.
      n = s0 * s1 * s2
      x = torch.linspace(-3.1, 3.1, n, dtype=torch.float32).reshape(s0, s1, s2)
      lo = torch.linspace(-1.7, 1.4, s1 * s2, dtype=torch.float32).reshape(
          s1, s2
      )
      hi = torch.linspace(1.3, -1.1, s0 * s2, dtype=torch.float32).reshape(
          s0, 1, s2
      )
      grad_out = torch.randn(s0, s1, s2, dtype=torch.float32)
      return x, lo, hi, grad_out

    x1, lo1, hi1, go1 = make_inputs(5, 10, 6)
    exp1 = run_ref(x1, lo1, hi1, go1)
    self.assertGreater(exp1[2].abs().sum().item(), 0.0)
    self.assertGreater(exp1[3].abs().sum().item(), 0.0)

    x1_tpu = x1.to(self.device).requires_grad_(True)
    lo1_tpu = lo1.to(self.device).requires_grad_(True)
    hi1_tpu = hi1.to(self.device).requires_grad_(True)
    go1_tpu = go1.to(self.device)
    for dim, ub in ((0, 15), (1, 20), (2, 15)):
      torch._dynamo.mark_dynamic(x1_tpu, dim, min=2, max=ub)
      torch._dynamo.mark_dynamic(go1_tpu, dim, min=2, max=ub)
    torch._dynamo.mark_dynamic(lo1_tpu, 0, min=2, max=20)
    torch._dynamo.mark_dynamic(lo1_tpu, 1, min=2, max=15)
    torch._dynamo.mark_dynamic(hi1_tpu, 0, min=2, max=15)
    torch._dynamo.mark_dynamic(hi1_tpu, 2, min=2, max=15)

    act1 = compiled(x1_tpu, lo1_tpu, hi1_tpu, go1_tpu)
    for a, e in zip(act1, exp1):
      utils.assert_close(a.to("cpu"), e, rtol=1e-5, atol=1e-5)

    # Smaller runtime sizes on all three bounded dimensions reuse the same XLA
    # graph without recompiling.
    x2, lo2, hi2, go2 = make_inputs(3, 7, 4)
    exp2 = run_ref(x2, lo2, hi2, go2)
    x2_tpu = x2.to(self.device).requires_grad_(True)
    lo2_tpu = lo2.to(self.device).requires_grad_(True)
    hi2_tpu = hi2.to(self.device).requires_grad_(True)
    go2_tpu = go2.to(self.device)
    with torch._dynamo.config.patch(error_on_recompile=True):
      act2 = compiled(x2_tpu, lo2_tpu, hi2_tpu, go2_tpu)
    for a, e in zip(act2, exp2):
      utils.assert_close(a.to("cpu"), e, rtol=1e-5, atol=1e-5)

  @parameterized.named_parameters(
      dict(testcase_name="tall_m_bounded", batch=3, m=6, n=4, lu_dim=1),
      dict(testcase_name="wide_m_bounded", batch=4, m=3, n=5, lu_dim=1),
      dict(testcase_name="tall_n_bounded", batch=3, m=6, n=4, lu_dim=2),
      dict(testcase_name="wide_n_bounded", batch=4, m=3, n=5, lu_dim=2),
  )
  def test_lu_unpack_rectangular_batched_dynamic(
      self, batch: int, m: int, n: int, lu_dim: int
  ) -> None:
    # Exercises `BuildLuUnpackDataShlo`'s `k_runtime = Min(m_op, n_op)` path
    # on both tall (`m > n`) and wide (`m < n`) rectangular inputs with either
    # `m` or `n` bounded dynamic.
    def fn(lu: torch.Tensor, pivots: torch.Tensor):
      _, l, u = torch.lu_unpack(lu, pivots, unpack_pivots=False)
      return l, u

    def mark_dynamic(lu: torch.Tensor, unused_pivots: torch.Tensor) -> None:
      dynamism.mark_dynamic(lu, lu_dim, 2, 8)

    # Avoid CPU torch.linalg.lu_factor because its LAPACK call fails MSAN.
    lu_cpu = torch.randn(batch, m, n, dtype=torch.float32)
    # unpack_pivots=False ignores pivot values.
    pivots_cpu = torch.ones(batch, min(m, n), dtype=torch.int32)
    self._run_bounded_dynamism_test(fn, mark_dynamic, lu_cpu, pivots_cpu)

  @parameterized.named_parameters(
      dict(
          testcase_name="float32_keepdim",
          reduce_dim=1,
          keepdim=True,
          dtype=torch.float32,
      ),
      dict(
          testcase_name="float32_reduce_dynamic_dim",
          reduce_dim=0,
          keepdim=False,
          dtype=torch.float32,
      ),
      dict(
          testcase_name="complex64_keepdim",
          reduce_dim=1,
          keepdim=True,
          dtype=torch.complex64,
      ),
  )
  def test_norm_zero_ord_compiled_multi_dynamic(
      self,
      reduce_dim: int,
      keepdim: bool,
      dtype: torch.dtype,
  ) -> None:
    def norm_fn(input_tensor: torch.Tensor) -> torch.Tensor:
      # Call Tensor.norm so AtenNormOut (BuildZeroNormShlo) is exercised
      # directly; torch.norm delegates to linalg.vector_norm.
      return input_tensor.norm(0.0, dim=reduce_dim, keepdim=keepdim)

    compiled_fn = torch.compile(norm_fn, backend="tpu", dynamic=None)

    def run_step(shape: tuple[int, int, int], mark_dims: bool) -> None:
      numel = shape[0] * shape[1] * shape[2]
      if dtype.is_complex:
        real = torch.arange(1, numel + 1, dtype=torch.float32).reshape(shape)
        imag = torch.arange(numel, 0, -1, dtype=torch.float32).reshape(shape)
        x_cpu = torch.complex(real, imag)
      else:
        x_cpu = torch.arange(1, numel + 1, dtype=dtype).reshape(shape)
      x_cpu[0, 0, 0] = 0.0
      expected_out = norm_fn(x_cpu)

      x_tpu = x_cpu.to(self.device)
      if mark_dims:
        torch._dynamo.mark_dynamic(x_tpu, 0, min=2, max=16)
        torch._dynamo.mark_dynamic(x_tpu, 2, min=2, max=16)

      act_out = compiled_fn(x_tpu)
      utils.assert_close(act_out.to("cpu"), expected_out, rtol=1e-5, atol=1e-5)

    run_step((4, 3, 6), mark_dims=True)
    with torch._dynamo.config.patch(error_on_recompile=True):
      run_step((6, 3, 5), mark_dims=False)

  def test_select_scatter_bounded_dynamic(self) -> None:
    # Non-selected dimension bounded dynamic on both self and src.
    def select_dim1(x, src):
      return torch.select_scatter(x, src, dim=1, index=2)

    x_cpu = torch.randn(4, 5)
    src_cpu = torch.randn(4) + 10.0
    self._run_bounded_dynamism_test(
        select_dim1,
        lambda x, src: (
            dynamism.mark_dynamic(x, 0, 2, 8),
            dynamism.mark_dynamic(src, 0, 2, 8),
        ),
        x_cpu,
        src_cpu,
    )

    # Target dimension has size 1 while another dimension is bounded dynamic.
    x_len1 = torch.randn(4, 1, 3)
    src_len1 = torch.randn(4, 3) + 5.0
    self._run_bounded_dynamism_test(
        lambda x, src: torch.select_scatter(x, src, dim=1, index=0),
        lambda x, src: (
            dynamism.mark_dynamic(x, 0, 2, 8),
            dynamism.mark_dynamic(src, 0, 2, 8),
        ),
        x_len1,
        src_len1,
    )

    # Selected dimension itself is bounded dynamic (src has static shape).
    self._run_bounded_dynamism_test(
        lambda x, src: torch.select_scatter(x, src, dim=0, index=1),
        lambda x, src: dynamism.mark_dynamic(x, 0, 2, 8),
        torch.randn(4, 5),
        torch.randn(5) + 3.0,
    )

    # Multi-dim bounded dynamism under torch.compile.
    compiled_fn = torch.compile(
        lambda x, src: torch.select_scatter(x, src, dim=1, index=2),
        backend="tpu",
    )
    x_3d = torch.randn(3, 5, 4)
    src_2d = torch.randn(3, 4) + 7.0
    x_3d_tpu = x_3d.to(self.device)
    src_2d_tpu = src_2d.to(self.device)
    torch._dynamo.mark_dynamic(x_3d_tpu, 0, min=2, max=8)
    torch._dynamo.mark_dynamic(x_3d_tpu, 2, min=2, max=8)
    torch._dynamo.mark_dynamic(src_2d_tpu, 0, min=2, max=8)
    torch._dynamo.mark_dynamic(src_2d_tpu, 1, min=2, max=8)
    utils.assert_close(
        compiled_fn(x_3d_tpu, src_2d_tpu).cpu(),
        torch.select_scatter(x_3d, src_2d, dim=1, index=2),
    )

    # Negative index along a bounded dynamic dimension resolves against the
    # runtime size across invocations without recompiling.
    compiled_neg = torch.compile(
        lambda x, src: torch.select_scatter(x, src, dim=0, index=-1),
        backend="tpu",
    )
    x_neg_1 = torch.randn(4, 5)
    src_neg_1 = torch.randn(5) + 11.0
    x_neg_1_tpu = x_neg_1.to(self.device)
    torch._dynamo.mark_dynamic(x_neg_1_tpu, 0, min=2, max=8)
    utils.assert_close(
        compiled_neg(x_neg_1_tpu, src_neg_1.to(self.device)).cpu(),
        torch.select_scatter(x_neg_1, src_neg_1, dim=0, index=-1),
    )
    x_neg_2 = torch.randn(6, 5)
    src_neg_2 = torch.randn(5) + 13.0
    with torch._dynamo.config.patch(error_on_recompile=True):
      utils.assert_close(
          compiled_neg(
              x_neg_2.to(self.device), src_neg_2.to(self.device)
          ).cpu(),
          torch.select_scatter(x_neg_2, src_neg_2, dim=0, index=-1),
      )

    # Static self with bounded dynamic src on a non-selected dimension.
    self._run_bounded_dynamism_test(
        select_dim1,
        lambda x, src: dynamism.mark_dynamic(src, 0, 2, 8),
        torch.randn(4, 5),
        torch.randn(4) + 9.0,
    )

  def test_slice_scatter_bounded_dynamic(self) -> None:
    # Interior, boundary-anchored, full-replacement, and strided (divisible and
    # non-divisible) slices with a bounded dynamic non-sliced dimension.
    cases = [
        ("interior", (4, 10, 3), (4, 3, 3), 1, 2, 5, 1),
        ("boundary_start", (4, 10, 3), (4, 7, 3), 1, 0, 7, 1),
        ("boundary_end", (4, 10, 3), (4, 6, 3), 1, 4, 10, 1),
        ("full", (4, 6, 3), (4, 6, 3), 1, 0, 6, 1),
        ("strided_div", (4, 10, 3), (4, 5, 3), 1, 0, 10, 2),
        ("strided_nondiv", (4, 11, 3), (4, 2, 3), 1, 4, 10, 3),
    ]
    for name, self_shape, src_shape, dim, start, end, step in cases:
      with self.subTest(name):
        x_cpu = torch.randn(self_shape)
        src_cpu = torch.randn(src_shape) + 5.0
        self._run_bounded_dynamism_test(
            lambda x, src, d=dim, s=start, e=end, st=step: torch.slice_scatter(
                x, src, dim=d, start=s, end=e, step=st
            ),
            lambda x, src: (
                dynamism.mark_dynamic(x, 0, 2, 8),
                dynamism.mark_dynamic(src, 0, 2, 8),
            ),
            x_cpu,
            src_cpu,
        )

    # Sliced dimension itself is bounded dynamic (unit stride and strided).
    self._run_bounded_dynamism_test(
        lambda x, src: torch.slice_scatter(
            x, src, dim=0, start=1, end=3, step=1
        ),
        lambda x, src: dynamism.mark_dynamic(x, 0, 4, 10),
        torch.randn(6, 4),
        torch.randn(2, 4) + 2.0,
    )
    self._run_bounded_dynamism_test(
        lambda x, src: torch.slice_scatter(
            x, src, dim=0, start=1, end=5, step=2
        ),
        lambda x, src: dynamism.mark_dynamic(x, 0, 6, 11),
        torch.randn(6, 4),
        torch.randn(2, 4) + 2.0,
    )

    # Multi-dim bounded dynamism under torch.compile for strided slice_scatter.
    compiled_fn = torch.compile(
        lambda x, src: torch.slice_scatter(
            x, src, dim=1, start=1, end=9, step=2
        ),
        backend="tpu",
    )
    x_3d = torch.randn(3, 11, 4)
    src_3d = torch.randn(3, 4, 4) + 7.0
    x_3d_tpu = x_3d.to(self.device)
    src_3d_tpu = src_3d.to(self.device)
    torch._dynamo.mark_dynamic(x_3d_tpu, 0, min=2, max=8)
    torch._dynamo.mark_dynamic(x_3d_tpu, 2, min=2, max=8)
    torch._dynamo.mark_dynamic(src_3d_tpu, 0, min=2, max=8)
    torch._dynamo.mark_dynamic(src_3d_tpu, 2, min=2, max=8)
    utils.assert_close(
        compiled_fn(x_3d_tpu, src_3d_tpu).cpu(),
        torch.slice_scatter(x_3d, src_3d, dim=1, start=1, end=9, step=2),
    )

    # Negative start along a bounded dynamic dimension resolves against the
    # runtime size across invocations without recompiling.
    compiled_neg = torch.compile(
        lambda x, src: torch.slice_scatter(
            x, src, dim=0, start=-2, end=None, step=1
        ),
        backend="tpu",
    )
    x_neg_1 = torch.randn(4, 3)
    src_neg_1 = torch.randn(2, 3) + 11.0
    x_neg_1_tpu = x_neg_1.to(self.device)
    torch._dynamo.mark_dynamic(x_neg_1_tpu, 0, min=3, max=8)
    utils.assert_close(
        compiled_neg(x_neg_1_tpu, src_neg_1.to(self.device)).cpu(),
        torch.slice_scatter(x_neg_1, src_neg_1, dim=0, start=-2, end=None),
    )
    x_neg_2 = torch.randn(6, 3)
    src_neg_2 = torch.randn(2, 3) + 13.0
    with torch._dynamo.config.patch(error_on_recompile=True):
      utils.assert_close(
          compiled_neg(
              x_neg_2.to(self.device), src_neg_2.to(self.device)
          ).cpu(),
          torch.slice_scatter(x_neg_2, src_neg_2, dim=0, start=-2, end=None),
      )

    # Static self with bounded dynamic src on a non-sliced dimension.
    self._run_bounded_dynamism_test(
        lambda x, src: torch.slice_scatter(
            x, src, dim=1, start=1, end=3, step=1
        ),
        lambda x, src: dynamism.mark_dynamic(src, 0, 2, 8),
        torch.randn(4, 6),
        torch.randn(4, 2) + 9.0,
    )
    self._run_bounded_dynamism_test(
        lambda x, src: torch.slice_scatter(
            x, src, dim=1, start=0, end=6, step=2
        ),
        lambda x, src: dynamism.mark_dynamic(src, 0, 2, 8),
        torch.randn(4, 6),
        torch.randn(4, 3) + 9.0,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="4d_non_divisible_batch_f32",
          shape=(4, 2, 5, 5),
          output_size=(2, 2),
          dynamic_dim=0,
          dtype=torch.float32,
      ),
      dict(
          testcase_name="4d_non_divisible_channel_f32",
          shape=(2, 3, 5, 7),
          output_size=(3, 2),
          dynamic_dim=1,
          dtype=torch.float32,
      ),
      dict(
          testcase_name="4d_divisible_batch_f32",
          shape=(4, 2, 4, 4),
          output_size=(2, 2),
          dynamic_dim=0,
          dtype=torch.float32,
      ),
      dict(
          testcase_name="4d_divisible_batch_f64",
          shape=(4, 2, 4, 4),
          output_size=(2, 2),
          dynamic_dim=0,
          dtype=torch.float64,
      ),
      dict(
          testcase_name="3d_non_divisible_channel_f32",
          shape=(3, 5, 7),
          output_size=(2, 3),
          dynamic_dim=0,
          dtype=torch.float32,
      ),
  )
  def test_adaptive_max_pool2d_bounded_dynamism(
      self,
      shape: tuple[int, ...],
      output_size: tuple[int, int],
      dynamic_dim: int,
      dtype: torch.dtype,
  ) -> None:
    def pool_fn(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
      return torch.nn.functional.adaptive_max_pool2d(
          x, output_size, return_indices=True
      )

    def mark_dynamic(x: torch.Tensor) -> None:
      dynamism.mark_dynamic(x, dynamic_dim, 2, 8)

    self._run_bounded_dynamism_test(
        pool_fn, mark_dynamic, torch.randn(shape, dtype=dtype)
    )

  @parameterized.named_parameters(
      ("dynamic_batch", (3, 5, 4), 0, 2, 6),
      ("tall_dynamic_rows", (3, 5, 4), 1, 2, 8),
      ("wide_dynamic_rows", (2, 3, 5), 1, 2, 8),
      ("dynamic_cols", (2, 5, 3), 2, 2, 8),
  )
  def test_geqrf_batched_dynamic(
      self,
      shape: tuple[int, ...],
      dynamic_dim: int,
      lower: int,
      upper: int,
  ) -> None:
    x_cpu = torch.randn(shape, dtype=torch.float32)

    # Compare against static TPU torch.geqrf on the runtime-sized input because
    # XLA and LAPACK can choose different Householder sign conventions.
    a_ref, tau_ref = torch.geqrf(x_cpu.to(self.device) + 1.0)
    a_ref_cpu = a_ref.cpu()
    tau_ref_cpu = tau_ref.cpu()

    # Adding a non-zero constant populates out-of-bounds buffer slots so
    # zero-padding before the static QR custom call is exercised.
    x_dyn = x_cpu.to(self.device)
    dynamism.mark_dynamic(x_dyn, dynamic_dim, lower, upper)
    a_dyn, tau_dyn = torch.geqrf(x_dyn + 1.0)

    self.assertEqual(a_dyn.shape, a_ref_cpu.shape)
    self.assertEqual(tau_dyn.shape, tau_ref_cpu.shape)
    utils.assert_close(a_dyn.cpu(), a_ref_cpu, rtol=1e-4, atol=1e-4)
    utils.assert_close(tau_dyn.cpu(), tau_ref_cpu, rtol=1e-4, atol=1e-4)

  @parameterized.named_parameters(
      dict(testcase_name="int8_max", dtype=torch.int8, max_val=127),
      dict(testcase_name="uint8_max", dtype=torch.uint8, max_val=255),
  )
  def test_bincount_bounded_narrow_max_value(
      self, dtype: torch.dtype, max_val: int
  ) -> None:
    self._run_bounded_dynamism_test(
        torch.bincount,
        lambda x: dynamism.mark_dynamic(x, 0, 2, 8),
        torch.tensor([0, max_val, 1], dtype=dtype),
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="input_bounded_weights_static",
          input_bound=8,
          weights_bound=None,
      ),
      dict(
          testcase_name="input_static_weights_bounded",
          input_bound=None,
          weights_bound=8,
      ),
      dict(
          testcase_name="different_bounds",
          input_bound=8,
          weights_bound=6,
      ),
  )
  def test_bincount_bounded_weights_mismatched_bounds(
      self, input_bound: int | None, weights_bound: int | None
  ) -> None:
    def mark_dynamic(x: torch.Tensor, weights: torch.Tensor) -> None:
      if input_bound is not None:
        dynamism.mark_dynamic(x, 0, 2, input_bound)
      if weights_bound is not None:
        dynamism.mark_dynamic(weights, 0, 2, weights_bound)

    self._run_bounded_dynamism_test(
        torch.bincount,
        mark_dynamic,
        torch.tensor([0, 2, 1, 2], dtype=torch.int64),
        torch.tensor([0.5, 1.5, 2.0, 0.25], dtype=torch.float32),
    )

  # `+ 1` leaves `True` and nonzero values in `[runtime_dim..upper_bound)`,
  # which nonzero and masked_select must ignore.
  @parameterized.named_parameters(
      dict(testcase_name="dim0", shape=(4, 6), dynamic_dim=0, all_false=False),
      dict(testcase_name="dim1", shape=(4, 6), dynamic_dim=1, all_false=False),
      dict(
          testcase_name="all_false_in_bounds",
          shape=(4, 6),
          dynamic_dim=0,
          all_false=True,
      ),
  )
  def test_masked_select_bounded_nonzero_padding(
      self, shape: tuple[int, ...], dynamic_dim: int, all_false: bool
  ) -> None:
    numel = torch.Size(shape).numel()
    x = torch.arange(numel, dtype=torch.float32).reshape(shape)
    if all_false:
      y = torch.full(shape, -2.0, dtype=torch.float32)
    else:
      start = -(numel // 2)
      y = torch.arange(start, start + numel, dtype=torch.float32).reshape(shape)
      self.assertTrue(((y + 1) > 0).any())

    def mark_dynamic(a: torch.Tensor, b: torch.Tensor) -> None:
      dynamism.mark_dynamic(a, dynamic_dim, 2, 10)
      dynamism.mark_dynamic(b, dynamic_dim, 2, 10)

    self._run_bounded_dynamism_test(
        lambda a, b: torch.masked_select(a + 1, (b + 1) > 0),
        mark_dynamic,
        x,
        y,
    )

  # `+ 1` leaves `True` in `[runtime_dim..upper_bound)`, which nonzero must
  # ignore while unravelling multi-dim indices against runtime strides.
  @parameterized.named_parameters(
      dict(
          testcase_name="1d",
          shape=(5,),
          dynamic_dim=0,
          all_false=False,
          as_bool=True,
      ),
      dict(
          testcase_name="2d_dim0",
          shape=(3, 4),
          dynamic_dim=0,
          all_false=False,
          as_bool=True,
      ),
      dict(
          testcase_name="2d_dim1",
          shape=(3, 4),
          dynamic_dim=1,
          all_false=False,
          as_bool=True,
      ),
      dict(
          testcase_name="3d_dim1",
          shape=(2, 3, 4),
          dynamic_dim=1,
          all_false=False,
          as_bool=True,
      ),
      dict(
          testcase_name="3d_float",
          shape=(2, 3, 4),
          dynamic_dim=1,
          all_false=False,
          as_bool=False,
      ),
      dict(
          testcase_name="2d_all_false",
          shape=(3, 4),
          dynamic_dim=1,
          all_false=True,
          as_bool=True,
      ),
  )
  def test_nonzero_bounded_nonzero_padding(
      self,
      shape: tuple[int, ...],
      dynamic_dim: int,
      all_false: bool,
      as_bool: bool,
  ) -> None:
    if all_false:
      y = torch.full(shape, -2.0, dtype=torch.float32)
    else:
      numel = torch.Size(shape).numel()
      start = -(numel // 2)
      y = torch.arange(start, start + numel, dtype=torch.float32).reshape(shape)
      self.assertTrue(((y + 1) > 0 if as_bool else (y + 1) != 0).any())

    self._run_bounded_dynamism_test(
        lambda b: torch.nonzero((b + 1) > 0 if as_bool else b + 1),
        lambda b: dynamism.mark_dynamic(b, dynamic_dim, 2, 10),
        y,
    )

  def test_nonzero_two_bounded_dims_eager(self) -> None:
    def mark_dynamic(a: torch.Tensor, b: torch.Tensor) -> None:
      dynamism.mark_dynamic(a, 0, 2, 10)
      dynamism.mark_dynamic(b, 1, 2, 10)

    a = torch.tensor([[-2.0], [0.0], [1.0]], dtype=torch.float32)
    b = torch.tensor([[-1.0, 0.0, 1.0, 2.0]], dtype=torch.float32)
    self._run_bounded_dynamism_test(
        lambda x, y: torch.nonzero((x + y + 1) > 0),
        mark_dynamic,
        a,
        b,
    )

  @parameterized.parameters(
      torch.float32, torch.bfloat16, torch.float16, torch.float64
  )
  def test_mish_dynamic_input(self, dtype):
    mark_dynamic = lambda x: dynamism.mark_dynamic(x, 0, 2, 12)
    x = torch.randn(5, 4, dtype=dtype)
    tol = 1e-2 if dtype in (torch.bfloat16, torch.float16) else 2e-4
    act = self._run_bounded_dynamism_test(
        torch.nn.functional.mish, mark_dynamic, x, rtol=tol, atol=tol
    )
    # Verify output preserves the bounded dynamic dimension.
    act_dynamism_info = dynamism.get_dynamism_info(act)
    self.assertLen(act_dynamism_info, 1)
    self.assertEqual(act_dynamism_info[0].dimension, 0)
    self.assertEqual(act_dynamism_info[0].lower_bound, 2)
    self.assertEqual(act_dynamism_info[0].upper_bound, 12)

  def test_mish_backward_dynamic_input(self):
    def mark_dynamic_same(grad_out, x):
      dynamism.mark_dynamic(grad_out, 0, 2, 12)
      dynamism.mark_dynamic(x, 0, 2, 12)

    grad_out = torch.randn(5, 4, dtype=torch.float32)
    x = torch.randn(5, 4, dtype=torch.float32)
    act = self._run_bounded_dynamism_test(
        torch.ops.aten.mish_backward,
        mark_dynamic_same,
        grad_out,
        x,
        rtol=2e-4,
        atol=2e-4,
    )
    act_dynamism_info = dynamism.get_dynamism_info(act)
    self.assertLen(act_dynamism_info, 1)
    self.assertEqual(act_dynamism_info[0].dimension, 0)
    self.assertEqual(act_dynamism_info[0].lower_bound, 2)
    self.assertEqual(act_dynamism_info[0].upper_bound, 12)

    def mark_dynamic_bcast(grad_out_b, x_b):
      dynamism.mark_dynamic(grad_out_b, 0, 2, 10)
      dynamism.mark_dynamic(x_b, 1, 2, 15)

    grad_out_b = torch.randn(3, 1, dtype=torch.float32)
    x_b = torch.randn(1, 4, dtype=torch.float32)
    act = self._run_bounded_dynamism_test(
        torch.ops.aten.mish_backward,
        mark_dynamic_bcast,
        grad_out_b,
        x_b,
        rtol=2e-4,
        atol=2e-4,
    )
    act_dynamism_info = dynamism.get_dynamism_info(act)
    self.assertLen(act_dynamism_info, 2)
    self.assertEqual(act_dynamism_info[0].dimension, 0)
    self.assertEqual(act_dynamism_info[0].lower_bound, 2)
    self.assertEqual(act_dynamism_info[0].upper_bound, 10)
    self.assertEqual(act_dynamism_info[1].dimension, 1)
    self.assertEqual(act_dynamism_info[1].lower_bound, 2)
    self.assertEqual(act_dynamism_info[1].upper_bound, 15)

  def test_grouped_mm_2d_3d_eager_and_compiled_multi_dynamic(self) -> None:
    def mm_fn(
        x: torch.Tensor, w: torch.Tensor, offs: torch.Tensor
    ) -> torch.Tensor:
      return torch._grouped_mm(x, w, offs=offs)

    # Eager mode supports at most one dynamic dimension per tensor.
    def mark_eager_mn(
        x: torch.Tensor, w: torch.Tensor, offs: torch.Tensor
    ) -> None:
      del offs
      dynamism.mark_dynamic(x, 0, 2, 16)
      dynamism.mark_dynamic(w, 2, 2, 12)

    def mark_eager_kg(
        x: torch.Tensor, w: torch.Tensor, offs: torch.Tensor
    ) -> None:
      del x
      dynamism.mark_dynamic(w, 0, 2, 6)
      dynamism.mark_dynamic(offs, 0, 2, 6)

    x1 = (torch.arange(64, dtype=torch.float32) * 0.25).reshape(8, 8)
    w1 = (torch.arange(64, dtype=torch.float32) * 0.25).reshape(2, 8, 4)
    offs1 = torch.tensor([3, 8], dtype=torch.int32)
    act_eager = self._run_bounded_dynamism_test(
        mm_fn, mark_eager_mn, x1, w1, offs1
    )
    self.assertEqual(
        [
            (info.dimension, info.upper_bound)
            for info in dynamism.get_dynamism_info(act_eager)
        ],
        [(0, 16), (1, 12)],
    )
    act_eager_kg = self._run_bounded_dynamism_test(
        mm_fn, mark_eager_kg, x1, w1, offs1
    )
    self.assertEmpty(dynamism.get_dynamism_info(act_eager_kg))

    compiled_fn = torch.compile(mm_fn, backend="tpu", dynamic=None)
    x1_tpu = x1.to(self.device)
    w1_tpu = w1.to(self.device)
    offs1_tpu = offs1.to(self.device)
    torch._dynamo.mark_dynamic(x1_tpu, 0, min=2, max=16)
    torch._dynamo.mark_dynamic(x1_tpu, 1, min=2, max=16)
    torch._dynamo.mark_dynamic(w1_tpu, 0, min=2, max=6)
    torch._dynamo.mark_dynamic(w1_tpu, 1, min=2, max=16)
    torch._dynamo.mark_dynamic(w1_tpu, 2, min=2, max=12)
    torch._dynamo.mark_dynamic(offs1_tpu, 0, min=2, max=6)
    utils.assert_close(
        compiled_fn(x1_tpu, w1_tpu, offs1_tpu).to("cpu"),
        mm_fn(x1, w1, offs1),
    )

    x2 = (torch.arange(48, dtype=torch.float32) * 0.25).reshape(12, 4)
    w2 = (torch.arange(96, dtype=torch.float32) * 0.25).reshape(3, 4, 8)
    offs2 = torch.tensor([4, 9, 12], dtype=torch.int32)
    with torch._dynamo.config.patch(error_on_recompile=True):
      act = compiled_fn(
          x2.to(self.device), w2.to(self.device), offs2.to(self.device)
      )
    utils.assert_close(act.to("cpu"), mm_fn(x2, w2, offs2))

  def test_grouped_mm_3d_2d_compiled_multi_dynamic(self) -> None:
    def mm_fn(
        x: torch.Tensor, w: torch.Tensor, offs: torch.Tensor
    ) -> torch.Tensor:
      return torch._grouped_mm(x, w, offs=offs)

    compiled_fn = torch.compile(mm_fn, backend="tpu", dynamic=None)
    x1 = (torch.arange(64, dtype=torch.float32) * 0.25).reshape(2, 4, 8)
    w1 = (torch.arange(64, dtype=torch.float32) * 0.25).reshape(8, 8)
    offs1 = torch.tensor([3, 8], dtype=torch.int32)
    x1_tpu = x1.to(self.device)
    w1_tpu = w1.to(self.device)
    offs1_tpu = offs1.to(self.device)
    torch._dynamo.mark_dynamic(x1_tpu, 0, min=2, max=6)
    torch._dynamo.mark_dynamic(x1_tpu, 1, min=2, max=12)
    torch._dynamo.mark_dynamic(x1_tpu, 2, min=2, max=16)
    torch._dynamo.mark_dynamic(w1_tpu, 0, min=2, max=16)
    torch._dynamo.mark_dynamic(w1_tpu, 1, min=2, max=16)
    torch._dynamo.mark_dynamic(offs1_tpu, 0, min=2, max=6)
    utils.assert_close(
        compiled_fn(x1_tpu, w1_tpu, offs1_tpu).to("cpu"),
        mm_fn(x1, w1, offs1),
    )

    x2 = (torch.arange(96, dtype=torch.float32) * 0.25).reshape(3, 8, 4)
    w2 = (torch.arange(48, dtype=torch.float32) * 0.25).reshape(4, 12)
    offs2 = torch.tensor([4, 9, 12], dtype=torch.int32)
    with torch._dynamo.config.patch(error_on_recompile=True):
      act = compiled_fn(
          x2.to(self.device), w2.to(self.device), offs2.to(self.device)
      )
    utils.assert_close(act.to("cpu"), mm_fn(x2, w2, offs2))

  def test_grouped_mm_3d_3d_compiled_multi_dynamic(self) -> None:
    def mm_fn(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
      return torch._grouped_mm(x, w)

    compiled_fn = torch.compile(mm_fn, backend="tpu", dynamic=None)
    x1 = (torch.arange(64, dtype=torch.float32) * 0.25).reshape(2, 4, 8)
    w1 = (torch.arange(64, dtype=torch.float32) * 0.25).reshape(2, 8, 4)
    x1_tpu = x1.to(self.device)
    w1_tpu = w1.to(self.device)
    torch._dynamo.mark_dynamic(x1_tpu, 0, min=2, max=6)
    torch._dynamo.mark_dynamic(x1_tpu, 1, min=2, max=12)
    torch._dynamo.mark_dynamic(x1_tpu, 2, min=2, max=16)
    torch._dynamo.mark_dynamic(w1_tpu, 0, min=2, max=6)
    torch._dynamo.mark_dynamic(w1_tpu, 1, min=2, max=16)
    torch._dynamo.mark_dynamic(w1_tpu, 2, min=2, max=12)
    utils.assert_close(compiled_fn(x1_tpu, w1_tpu).to("cpu"), mm_fn(x1, w1))

    x2 = (torch.arange(96, dtype=torch.float32) * 0.25).reshape(3, 8, 4)
    w2 = (torch.arange(96, dtype=torch.float32) * 0.25).reshape(3, 4, 8)
    with torch._dynamo.config.patch(error_on_recompile=True):
      act = compiled_fn(x2.to(self.device), w2.to(self.device))
    utils.assert_close(act.to("cpu"), mm_fn(x2, w2))


if __name__ == "__main__":
  absltest.main()
