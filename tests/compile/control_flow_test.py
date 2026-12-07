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

"""Tests for data-dependent control flow under torch.compile on TPU."""

from absl.testing import absltest
import torch
from torch._higher_order_ops import while_loop
from torch_tpu._internal import testing as tt_testing
from torch_tpu._internal.utils import test_utils as utils
from tests import seed_test_utils


class ControlFlowTest(seed_test_utils.RepeatableTest):

  def setUp(self):
    super().setUp()
    tt_testing.reset_eager_state()
    self.device = torch.device("tpu")

  # torch.cond has no TPU lowering handler yet; fixed by lowering cond to
  # stablehlo.if.
  @absltest.expectedFailure
  def test_torch_cond_forward_and_backward(self):
    def fn(pred: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
      return torch.cond(
          pred,
          lambda t: t * 2.0 + 1.0,
          lambda t: t * 0.5 - 1.0,
          (x,),
      )

    compiled = torch.compile(fn, backend="tpu", fullgraph=True, dynamic=False)
    for pred_val in (True, False):
      with self.subTest(pred=pred_val):
        x_ref = torch.randn(4, 8, requires_grad=True)
        out_ref = x_ref * 2.0 + 1.0 if pred_val else x_ref * 0.5 - 1.0
        out_ref.sum().backward()

        pred = torch.tensor(pred_val, device=self.device)
        x_comp = x_ref.detach().clone().to(self.device).requires_grad_(True)
        out_comp = compiled(pred, x_comp)
        out_comp.sum().backward()

        utils.assert_close(out_comp.detach().cpu(), out_ref.detach())
        utils.assert_close(x_comp.grad.cpu(), x_ref.grad)

  # while_loop has no TPU lowering handler yet; fixed by lowering while_loop
  # to stablehlo.while.
  @absltest.expectedFailure
  def test_while_loop_forward(self):
    def fn(
        i: torch.Tensor, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
      return while_loop(
          lambda idx, val: idx.sum() < 4,
          lambda idx, val: (idx + 1, val * 2.0 + 1.0),
          (i, x),
      )

    i_cpu = torch.zeros(1, dtype=torch.int32)
    x_cpu = torch.randn(4, 8)
    expected_i = i_cpu.clone()
    expected_x = x_cpu.clone()
    while expected_i.sum() < 4:
      expected_i = expected_i + 1
      expected_x = expected_x * 2.0 + 1.0

    compiled = torch.compile(fn, backend="tpu", fullgraph=True, dynamic=False)
    actual_i, actual_x = compiled(i_cpu.to(self.device), x_cpu.to(self.device))

    utils.assert_close(actual_i.cpu(), expected_i)
    utils.assert_close(actual_x.cpu(), expected_x)


if __name__ == "__main__":
  absltest.main()
