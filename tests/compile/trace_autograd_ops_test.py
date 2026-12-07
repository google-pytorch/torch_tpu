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

"""Integration tests for TPU Autograd tracing and numerical parity.

This suite validates that compiled models on TPU produce loss and gradients
consistent with a CPU reference. It specifically tests the interaction between
`torch.compile`, the `TpuBackend`, and Dynamo's `trace_autograd_ops`
configuration
to ensure backward passes are correctly handled whether they are internal or
external to the compiled graph.
"""

import contextlib
import copy
import dataclasses
import importlib
import importlib.util
from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch_tpu._internal import compile as torch_tpu_compile
from torch_tpu._internal.utils import test_utils as utils
from tests import seed_test_utils


def _has_stamp_out_subgraph() -> bool:
  if (
      importlib.util.find_spec('torch._dynamo.variables.invoke_subgraph')
      is None
  ):
    return False
  module = importlib.import_module('torch._dynamo.variables.invoke_subgraph')
  return hasattr(module, 'stamp_out_subgraph')


class _NestedBlock(torch.nn.Module):

  def __init__(self):
    super().__init__()
    self.lin = torch.nn.Linear(8, 8)

  @torch.compiler.nested_compile_region
  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return x + torch.tanh(self.lin(x))


class _SinNestedBlock(torch.nn.Module):

  def __init__(self):
    super().__init__()
    self.lin = torch.nn.Linear(8, 8)

  @torch.compiler.nested_compile_region
  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return x + torch.sin(self.lin(x))


@contextlib.contextmanager
def _preserve_single_use_invoke_subgraph():
  if hasattr(torch._dynamo.config, 'inline_single_use_invoke_subgraph'):
    with torch._dynamo.config.patch(inline_single_use_invoke_subgraph=False):
      yield
  else:
    yield


@dataclasses.dataclass
class RunConfig:
  model: torch.nn.Module
  inputs: torch.Tensor
  device: str
  include_bwd: bool
  should_compile: bool


def create_model_and_input(
    seed: int = 1234,
) -> tuple[torch.nn.Module, torch.Tensor]:
  torch.manual_seed(seed)
  batch_size = 1
  seq_len = 128
  features = 128
  dtype = torch.bfloat16

  model = torch.nn.Sequential(
      torch.nn.Linear(features, features, dtype=dtype),
      torch.nn.LayerNorm(features, dtype=dtype),
      torch.nn.ReLU(),
  )

  inputs = torch.randn(
      (batch_size, seq_len, features),
      dtype=dtype,
  )

  return (model, inputs)


def sync_device(device: str | torch.device) -> None:
  if device == 'cpu':
    torch.cpu.synchronize()
  else:
    torch.accelerator.synchronize()


def all_tensors_are_close_to_reference(
    tensor: torch.Tensor, reference_tensor: torch.Tensor
) -> None:
  utils.assert_close(
      tensor,
      reference_tensor,
      rtol=3e-2,
      atol=3.8e-4,
  )


def execute_training_step(config: RunConfig) -> torch.Tensor:
  model = config.model
  inputs = config.inputs
  device = config.device
  include_bwd = config.include_bwd
  should_compile = config.should_compile

  inputs_on_device = inputs.to(device)
  model_on_device = model.to(device)
  model_on_device.train()
  model_on_device.zero_grad(set_to_none=True)

  # Definitions allow toggling whether .backward() is part of the graph or
  # handled by standard Autograd outside the backend.
  def train_step(x: torch.Tensor) -> torch.Tensor:
    y_pred = model_on_device(x)
    loss = torch.mean(y_pred)
    loss.backward()
    return loss.detach()

  def train_step_no_bwd(x: torch.Tensor) -> torch.Tensor:
    y_pred = model_on_device(x)
    loss = torch.mean(y_pred)
    return loss

  selected_fn = train_step if include_bwd else train_step_no_bwd

  if should_compile:
    runnable_model = torch.compile(
        selected_fn,
        dynamic=False,
        backend=torch_tpu_compile.TpuBackend(),
    )
  else:
    runnable_model = selected_fn

  loss_val = runnable_model(inputs_on_device)

  # If backward wasn't in the compiled graph, run it now
  if not include_bwd:
    loss_val.backward()

  sync_device(device)

  return loss_val


class TraceAutogradOpsTest(seed_test_utils.RepeatableTest):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.tpu_device = torch.device('tpu')
    # Turn on excess precision to match users' optimal setting for performance.
    torch.tpu.allow_excess_precision = True
    cls.base_model, cls.inputs = create_model_and_input()
    # Establish a 'Ground Truth' on CPU to compare TPU results against
    cls.cpu_config = RunConfig(
        cls.base_model,
        cls.inputs,
        'cpu',
        include_bwd=False,
        should_compile=False,
    )
    cls.cpu_config.loss = execute_training_step(cls.cpu_config)  # pyrefly: ignore[missing-attribute]

  @parameterized.named_parameters(
      dict(
          testcase_name='test_trace_autograd_ops_true_include_bwd',
          trace_autograd_ops=True,
          include_bwd=True,
      ),
      dict(
          testcase_name='test_trace_autograd_ops_true_exclude_bwd',
          trace_autograd_ops=True,
          include_bwd=False,
      ),
      dict(
          testcase_name='test_trace_autograd_ops_false_include_bwd',
          trace_autograd_ops=False,
          include_bwd=True,
      ),
      dict(
          testcase_name='test_trace_autograd_ops_false_exclude_bwd',
          trace_autograd_ops=False,
          include_bwd=False,
      ),
  )
  @absltest.skipIf(
      not hasattr(torch._dynamo.config, 'trace_autograd_ops'),
      'Test requires the trace_autograd_ops flag in Dynamo.',
  )
  def test_trace_autograd_ops(
      self, trace_autograd_ops: bool, include_bwd: bool
  ):
    tpu_config = RunConfig(
        copy.deepcopy(self.base_model),
        self.inputs.clone(),
        self.tpu_device,
        include_bwd=include_bwd,
        should_compile=True,
    )

    with torch._dynamo.config.patch(trace_autograd_ops=trace_autograd_ops):
      tpu_config.loss = execute_training_step(tpu_config)  # pyrefly: ignore[missing-attribute]

    all_tensors_are_close_to_reference(
        tpu_config.loss,  # pyrefly: ignore[missing-attribute]
        self.cpu_config.loss,  # pyrefly: ignore[missing-attribute]
    )

    for name, cpu_param in self.cpu_config.model.named_parameters():
      cpu_grad = cpu_param.grad
      self.assertIsNotNone(cpu_grad)

      all_tensors_are_close_to_reference(
          tpu_config.model.get_parameter(name).grad,
          cpu_grad,
      )

  @absltest.skipIf(
      not hasattr(torch._dynamo.config, 'trace_autograd_ops'),
      'Test requires the trace_autograd_ops flag in Dynamo.',
  )
  def test_reused_nested_compile_region_with_traced_backward(self):
    ref_model = torch.nn.Sequential(
        torch.nn.Linear(8, 8),
        _NestedBlock(),
        _NestedBlock(),
        torch.nn.Linear(8, 1),
    ).to(self.tpu_device)
    model = copy.deepcopy(ref_model)
    x = torch.randn(4, 3, 8, device=self.tpu_device)
    target = torch.randn(4, 3, 1, device=self.tpu_device)

    ref_loss = torch.nn.functional.mse_loss(ref_model(x), target)
    ref_loss.backward()

    def train_step(inp: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
      loss = torch.nn.functional.mse_loss(model(inp), tgt)
      loss.backward()
      return loss.detach()

    compiled_step = torch.compile(train_step, backend='tpu', fullgraph=True)
    with torch._dynamo.config.patch(trace_autograd_ops=True):
      if _has_stamp_out_subgraph():
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=silent-grad guard
            RuntimeError,
            r'Reused.*nested_compile_region.*traced backward',
        ):
          compiled_step(x, target)
        return
      compiled_loss = compiled_step(x, target)

    utils.assert_close(compiled_loss.cpu(), ref_loss.detach().cpu())
    for name, ref_param in ref_model.named_parameters():
      grad = model.get_parameter(name).grad
      self.assertIsNotNone(grad, f'Missing gradient for {name}')
      utils.assert_close(grad.cpu(), ref_param.grad.cpu())

  @absltest.skipIf(
      not hasattr(torch._dynamo.config, 'trace_autograd_ops'),
      'Test requires the trace_autograd_ops flag in Dynamo.',
  )
  def test_reused_nested_compile_region_with_traced_autograd_grad(self):
    model = torch.nn.Sequential(
        torch.nn.Linear(8, 8),
        _NestedBlock(),
        _NestedBlock(),
        torch.nn.Linear(8, 1),
    ).to(self.tpu_device)
    params = tuple(model.parameters())
    x = torch.randn(4, 3, 8, device=self.tpu_device)

    def grad_step(inp: torch.Tensor):
      loss = model(inp).sum()
      return torch.autograd.grad(loss, params, allow_unused=True)

    ref_grads = grad_step(x)
    compiled_step = torch.compile(grad_step, backend='tpu', fullgraph=True)
    with torch._dynamo.config.patch(trace_autograd_ops=True):
      if _has_stamp_out_subgraph():
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=silent-grad guard
            RuntimeError,
            r'Reused.*nested_compile_region.*traced backward',
        ):
          compiled_step(x)
        return
      compiled_grads = compiled_step(x)

    for grad, ref_grad in zip(compiled_grads, ref_grads, strict=True):
      self.assertIsNotNone(grad)
      utils.assert_close(grad.cpu(), ref_grad.cpu())

  @parameterized.named_parameters(
      dict(
          testcase_name='single_use_traced_backward',
          block_types=(_NestedBlock,),
          traced_backward=True,
      ),
      dict(
          testcase_name='distinct_regions_traced_backward',
          block_types=(_NestedBlock, _SinNestedBlock),
          traced_backward=True,
      ),
      dict(
          testcase_name='reused_external_backward',
          block_types=(_NestedBlock, _NestedBlock),
          traced_backward=False,
      ),
  )
  @absltest.skipIf(
      not hasattr(torch._dynamo.config, 'trace_autograd_ops'),
      'Test requires the trace_autograd_ops flag in Dynamo.',
  )
  def test_nested_compile_region_allowed_cases(
      self,
      block_types: tuple[type[torch.nn.Module], ...],
      traced_backward: bool,
  ):
    ref_model = torch.nn.Sequential(
        torch.nn.Linear(8, 8),
        *(block_cls() for block_cls in block_types),
        torch.nn.Linear(8, 1),
    ).to(self.tpu_device)
    model = copy.deepcopy(ref_model)
    x = torch.randn(4, 3, 8, device=self.tpu_device)
    target = torch.randn(4, 3, 1, device=self.tpu_device)

    ref_loss = torch.nn.functional.mse_loss(ref_model(x), target)
    ref_loss.backward()

    if traced_backward:

      def train_step(inp: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        loss = torch.nn.functional.mse_loss(model(inp), tgt)
        loss.backward()
        return loss.detach()

      compiled_step = torch.compile(train_step, backend='tpu', fullgraph=True)
      with (
          torch._dynamo.config.patch(trace_autograd_ops=True),
          _preserve_single_use_invoke_subgraph(),
      ):
        compiled_loss = compiled_step(x, target)
    else:
      compiled_model = torch.compile(model, backend='tpu', fullgraph=True)
      with torch._dynamo.config.patch(trace_autograd_ops=True):
        compiled_loss = torch.nn.functional.mse_loss(compiled_model(x), target)
        compiled_loss.backward()
        compiled_loss = compiled_loss.detach()

    utils.assert_close(compiled_loss.cpu(), ref_loss.detach().cpu())
    for name, ref_param in ref_model.named_parameters():
      grad = model.get_parameter(name).grad
      self.assertIsNotNone(grad, f'Missing gradient for {name}')
      utils.assert_close(grad.cpu(), ref_param.grad.cpu())


if __name__ == '__main__':
  absltest.main()
