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
from typing import Any
from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch_tpu._internal import compile as torch_tpu_compile
from torch_tpu._internal.utils import test_utils as utils
from tests import seed_test_utils


def _has_stamp_out_subgraph() -> bool:
  """Returns whether Dynamo's `stamp_out_subgraph` reuse path is present."""
  return bool(
      importlib.util.find_spec('torch._dynamo.variables.invoke_subgraph')
      and hasattr(
          importlib.import_module('torch._dynamo.variables.invoke_subgraph'),
          'stamp_out_subgraph',
      )
  )


def _patch_trace_autograd_ops(
    *, disable_single_use_inline: bool = False
) -> contextlib.AbstractContextManager[Any]:
  """Returns a Dynamo config patch context for traced-autograd tests."""
  changes: dict[str, bool] = {'trace_autograd_ops': True}
  if disable_single_use_inline and hasattr(
      torch._dynamo.config, 'inline_single_use_invoke_subgraph'
  ):
    changes['inline_single_use_invoke_subgraph'] = False
  return torch._dynamo.config.patch(changes)


class _SplitPairFn(torch.autograd.Function):
  """Multi-output autograd function whose outputs share one `grad_fn`."""

  @staticmethod
  def forward(ctx: Any, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    del ctx
    return x * 2.0, x * 3.0

  @staticmethod
  def backward(ctx: Any, *grad_outputs: Any) -> torch.Tensor | None:
    del ctx
    grad_o0, grad_o1 = grad_outputs
    grad_x = None
    if grad_o0 is not None:
      grad_x = grad_o0 * 2.0
    if grad_o1 is not None:
      contrib = grad_o1 * 3.0
      grad_x = contrib if grad_x is None else grad_x + contrib
    return grad_x


class _NestedBlock(torch.nn.Module):

  def __init__(self):
    super().__init__()
    self.lin = torch.nn.Linear(8, 8)

  @torch.compiler.nested_compile_region
  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return x + torch.tanh(self.lin(x))


class _SinNestedBlock(_NestedBlock):

  @torch.compiler.nested_compile_region
  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return x + torch.sin(self.lin(x))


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

  @parameterized.named_parameters(
      dict(testcase_name='backward', use_autograd_grad=False),
      dict(testcase_name='autograd_grad', use_autograd_grad=True),
  )
  @absltest.skipIf(
      not hasattr(torch._dynamo.config, 'trace_autograd_ops'),
      'Test requires the trace_autograd_ops flag in Dynamo.',
  )
  def test_reused_nested_compile_region_with_traced_backward(
      self, use_autograd_grad: bool
  ):
    model = torch.nn.Sequential(
        torch.nn.Linear(8, 8),
        _NestedBlock(),
        _NestedBlock(),
        torch.nn.Linear(8, 1),
    ).to(self.tpu_device)
    x = torch.randn(4, 3, 8, device=self.tpu_device)
    params = tuple(model.parameters())

    def step(inp: torch.Tensor):
      loss = model(inp).sum()
      if use_autograd_grad:
        return torch.autograd.grad(loss, params, allow_unused=True)
      loss.backward()
      return loss.detach()

    compiled_step = torch.compile(step, backend='tpu', fullgraph=True)
    if _has_stamp_out_subgraph():
      with _patch_trace_autograd_ops():
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=silent-grad guard
            torch._dynamo.exc.BackendCompilerFailed,
            r'reused.*nested_compile_region.*traced backward',
        ):
          compiled_step(x)
      return

    ref_model = copy.deepcopy(model)
    ref_loss = ref_model(x).sum()
    ref_loss.backward()
    ref_grads = tuple(p.grad for p in ref_model.parameters())

    with _patch_trace_autograd_ops():
      comp_out = compiled_step(x)

    comp_grads = (
        comp_out if use_autograd_grad else tuple(p.grad for p in params)
    )
    if not use_autograd_grad:
      utils.assert_close(comp_out.cpu(), ref_loss.detach().cpu())
    for grad, ref_grad in zip(comp_grads, ref_grads, strict=True):
      self.assertIsNotNone(grad)
      self.assertIsNotNone(ref_grad)
      utils.assert_close(grad.cpu(), ref_grad.cpu())

  @absltest.skipIf(
      not hasattr(torch._dynamo.config, 'trace_autograd_ops'),
      'Test requires the trace_autograd_ops flag in Dynamo.',
  )
  def test_reused_nested_compile_region_parallel_distinct_weights(self):
    model = torch.nn.ModuleList([_NestedBlock(), _NestedBlock()]).to(
        self.tpu_device
    )
    x = torch.randn(4, 3, 8, device=self.tpu_device)

    def step(inp: torch.Tensor) -> torch.Tensor:
      loss = (model[0](inp) + model[1](inp)).sum()
      loss.backward()
      return loss.detach()

    compiled_step = torch.compile(step, backend='tpu', fullgraph=True)
    if _has_stamp_out_subgraph():
      with _patch_trace_autograd_ops():
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=silent-grad guard
            torch._dynamo.exc.BackendCompilerFailed,
            r'reused.*nested_compile_region.*traced backward',
        ):
          compiled_step(x)
      return

    ref_model = copy.deepcopy(model)
    ref_loss = (ref_model[0](x) + ref_model[1](x)).sum()
    ref_loss.backward()
    with _patch_trace_autograd_ops():
      comp_loss = compiled_step(x)
    utils.assert_close(comp_loss.cpu(), ref_loss.detach().cpu())
    for name, ref_param in ref_model.named_parameters():
      grad = model.get_parameter(name).grad
      self.assertIsNotNone(grad)
      utils.assert_close(grad.cpu(), ref_param.grad.cpu())

  @absltest.skipIf(
      not hasattr(torch._dynamo.config, 'trace_autograd_ops'),
      'Test requires the trace_autograd_ops flag in Dynamo.',
  )
  def test_reused_nested_compile_region_sequential_checkpoint(self):
    model = torch.nn.ModuleList([_NestedBlock(), _NestedBlock()]).to(
        self.tpu_device
    )
    x_ref = torch.randn(4, 3, 8, device=self.tpu_device, requires_grad=True)
    x_comp = x_ref.detach().clone().requires_grad_(True)

    @torch.compiler.nested_compile_region
    def ckpt_region(
        t: torch.Tensor, w: torch.Tensor, b: torch.Tensor
    ) -> torch.Tensor:
      return t + torch.tanh(torch.nn.functional.linear(t, w, b))

    def ckpt_body(
        t: torch.Tensor,
        w0: torch.Tensor,
        b0: torch.Tensor,
        w1: torch.Tensor,
        b1: torch.Tensor,
    ) -> torch.Tensor:
      return ckpt_region(ckpt_region(t, w0, b0), w1, b1)

    def run_loss(m: torch.nn.Module, inp: torch.Tensor) -> torch.Tensor:
      return torch.utils.checkpoint.checkpoint(
          ckpt_body,
          inp,
          m[0].lin.weight,
          m[0].lin.bias,
          m[1].lin.weight,
          m[1].lin.bias,
          use_reentrant=False,
      ).sum()

    def step(inp: torch.Tensor) -> torch.Tensor:
      loss = run_loss(model, inp)
      loss.backward()
      return loss.detach()

    compiled_step = torch.compile(step, backend='tpu', fullgraph=True)
    if _has_stamp_out_subgraph():
      with _patch_trace_autograd_ops(disable_single_use_inline=True):
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=silent-grad guard
            torch._dynamo.exc.BackendCompilerFailed,
            r'reused.*nested_compile_region.*traced backward',
        ):
          compiled_step(x_comp)
      return

    ref_model = copy.deepcopy(model)
    ref_loss = run_loss(ref_model, x_ref)
    ref_loss.backward()
    with _patch_trace_autograd_ops(disable_single_use_inline=True):
      comp_loss = compiled_step(x_comp)
    utils.assert_close(comp_loss.cpu(), ref_loss.detach().cpu())
    for name, ref_param in ref_model.named_parameters():
      grad = model.get_parameter(name).grad
      self.assertIsNotNone(grad)
      utils.assert_close(grad.cpu(), ref_param.grad.cpu())

  @parameterized.named_parameters(
      dict(testcase_name='stamped_and_root', variant='stamped_and_root'),
      dict(testcase_name='mid_and_root', variant='mid_and_root'),
      dict(testcase_name='three_chained_mid', variant='three_chained_mid'),
      dict(testcase_name='indexed_single_tensor', variant='indexed_single'),
  )
  @absltest.skipIf(
      not hasattr(torch._dynamo.config, 'trace_autograd_ops'),
      'Test requires the trace_autograd_ops flag in Dynamo.',
  )
  def test_reused_nested_compile_region_intermediate_and_indexed_drops(
      self, variant: str
  ):
    @torch.compiler.nested_compile_region
    def region(t: torch.Tensor) -> torch.Tensor:
      return t * 2.0 + torch.tanh(t)

    def step(inp: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
      if variant == 'three_chained_mid':
        y0 = region(inp)
        y1 = region(y0)
        y2 = region(y1)
        loss = (y1 * 2.0 + y2 * 3.0).sum()
        return torch.autograd.grad(loss, (y1, inp), allow_unused=True)
      y1 = region(inp)
      y2 = region(y1)
      if variant == 'indexed_single':
        return torch.autograd.grad(y2[0].sum(), (inp,), allow_unused=True)
      if variant == 'mid_and_root':
        mid = y2 * 3.0
        return torch.autograd.grad(
            (mid * 5.0).sum(), (mid, inp), allow_unused=True
        )
      return torch.autograd.grad((y2 * 5.0).sum(), (y2, inp), allow_unused=True)

    x = torch.randn(4, 4, device=self.tpu_device, requires_grad=True)
    compiled_step = torch.compile(step, backend='tpu', fullgraph=True)
    if _has_stamp_out_subgraph():
      with _patch_trace_autograd_ops():
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=silent-grad guard
            torch._dynamo.exc.BackendCompilerFailed,
            r'reused.*nested_compile_region.*traced backward',
        ):
          compiled_step(x)
      return

    ref_grads = step(x)
    with _patch_trace_autograd_ops():
      comp_grads = compiled_step(x)
    for grad, ref_grad in zip(comp_grads, ref_grads, strict=True):
      self.assertIsNotNone(grad)
      self.assertIsNotNone(ref_grad)
      utils.assert_close(grad.cpu(), ref_grad.cpu())

  @parameterized.named_parameters(
      dict(testcase_name='inplace_add', use_setitem=False),
      dict(testcase_name='inplace_setitem', use_setitem=True),
  )
  @absltest.skipIf(
      not hasattr(torch._dynamo.config, 'trace_autograd_ops'),
      'Test requires the trace_autograd_ops flag in Dynamo.',
  )
  def test_reused_nested_compile_region_inplace_mutation_drops(
      self, use_setitem: bool
  ):
    @torch.compiler.nested_compile_region
    def region(t: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
      return t + torch.tanh(torch.matmul(t, w))

    def step(
        inp: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        base: torch.Tensor,
    ) -> tuple[torch.Tensor | None, ...]:
      y1 = region(inp, w1)
      y2 = region(y1, w2)
      if use_setitem:
        buf = torch.stack([base * 0.0, base * 0.0])
        buf[0] = y1
        buf[1] = y2
        loss = buf.sum()
      else:
        acc = base * 2.0
        acc.add_(y2)
        loss = acc.sum()
      return torch.autograd.grad(loss, (w1, w2, base), allow_unused=True)

    x = torch.randn(4, 4, device=self.tpu_device, requires_grad=True)
    w1 = torch.randn(4, 4, device=self.tpu_device, requires_grad=True)
    w2 = torch.randn(4, 4, device=self.tpu_device, requires_grad=True)
    base = torch.randn(4, 4, device=self.tpu_device, requires_grad=True)
    compiled_step = torch.compile(step, backend='tpu', fullgraph=True)
    if _has_stamp_out_subgraph():
      with _patch_trace_autograd_ops():
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=silent-grad guard
            torch._dynamo.exc.BackendCompilerFailed,
            r'reused.*nested_compile_region.*traced backward',
        ):
          compiled_step(x, w1, w2, base)
      return

    ref_grads = step(x, w1, w2, base)
    with _patch_trace_autograd_ops():
      comp_grads = compiled_step(x, w1, w2, base)
    for grad, ref_grad in zip(comp_grads, ref_grads, strict=True):
      self.assertIsNotNone(grad)
      self.assertIsNotNone(ref_grad)
      utils.assert_close(grad.cpu(), ref_grad.cpu())

  def test_reused_nested_compile_region_synthetic_fx_guard(self):
    x_fake = torch.zeros(2, requires_grad=True)
    graph = torch.fx.Graph()
    inp = graph.placeholder('x')
    inp.meta['example_value'] = x_fake
    sub = torch.fx.GraphModule(torch.nn.Module(), torch.fx.Graph())
    sub_attr = graph.get_attr('sub')
    first = graph.call_function(
        torch.ops.higher_order.invoke_subgraph, (sub_attr, None, inp)
    )
    first.meta['example_value'] = x_fake + 1.0
    second = graph.call_function(
        torch.ops.higher_order.invoke_subgraph, (sub_attr, None, first)
    )
    second.meta['example_value'] = torch.zeros(2, requires_grad=True)
    grad = graph.call_function(torch.autograd.grad, (second, (inp,)))
    grad.meta['example_value'] = (None,)
    graph.output(grad)
    root = torch.nn.Module()
    root.sub = sub
    gm = torch.fx.GraphModule(root, graph)
    sample_x = torch.zeros(2, device=self.tpu_device, requires_grad=True)
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=silent-grad guard
        RuntimeError, r'reused.*nested_compile_region.*traced backward'
    ):
      torch_tpu_compile.TpuBackend()(gm, [sample_x])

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
      with _patch_trace_autograd_ops(disable_single_use_inline=True):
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

  @absltest.skipIf(
      not hasattr(torch._dynamo.config, 'trace_autograd_ops'),
      'Test requires the trace_autograd_ops flag in Dynamo.',
  )
  def test_shared_input_reused_nested_compile_region_with_traced_backward(self):
    @torch.compiler.nested_compile_region
    def region(inp: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
      return torch.matmul(inp, weight)

    def step(
        inp: torch.Tensor, weight: torch.Tensor, unused: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
      out1 = region(inp, weight)
      out2 = region(inp, weight)
      loss = (out1 + out2).sum()
      grad_w, grad_unused = torch.autograd.grad(
          loss, (weight, unused), allow_unused=True
      )
      return loss.detach(), grad_w, grad_unused

    x = torch.randn(4, 4, device=self.tpu_device)
    w = torch.randn(4, 4, device=self.tpu_device, requires_grad=True)
    unused = torch.randn(4, 4, device=self.tpu_device, requires_grad=True)

    ref_loss, ref_grad_w, ref_grad_unused = step(x, w, unused)
    compiled_step = torch.compile(step, backend='tpu', fullgraph=True)
    with torch._dynamo.config.patch(trace_autograd_ops=True):
      comp_loss, comp_grad_w, comp_grad_unused = compiled_step(x, w, unused)

    self.assertIsNone(ref_grad_unused)
    self.assertIsNone(comp_grad_unused)
    utils.assert_close(comp_loss.cpu(), ref_loss.cpu())
    utils.assert_close(comp_grad_w.cpu(), ref_grad_w.cpu())

  @absltest.skipIf(
      not hasattr(torch._dynamo.config, 'trace_autograd_ops'),
      'Test requires the trace_autograd_ops flag in Dynamo.',
  )
  def test_reused_nested_compile_region_with_activation_checkpointing(self):
    @torch.compiler.nested_compile_region
    def region(inp: torch.Tensor) -> torch.Tensor:
      return torch.matmul(inp, inp)

    def body(inp: torch.Tensor) -> torch.Tensor:
      return torch.relu(region(torch.sin(inp)))

    def step(inp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
      out1 = torch.utils.checkpoint.checkpoint(body, inp, use_reentrant=False)
      out2 = torch.utils.checkpoint.checkpoint(body, inp, use_reentrant=False)
      loss = (out1 + out2).sum()
      (grad_x,) = torch.autograd.grad(loss, inp)
      return loss.detach(), grad_x

    x = torch.randn(4, 4, device=self.tpu_device, requires_grad=True)
    ref_loss, ref_grad = step(x)
    compiled_step = torch.compile(step, backend='tpu', fullgraph=True)
    with _patch_trace_autograd_ops(disable_single_use_inline=True):
      comp_loss, comp_grad = compiled_step(x)

    utils.assert_close(comp_loss.cpu(), ref_loss.cpu())
    utils.assert_close(comp_grad.cpu(), ref_grad.cpu())

  @absltest.skipIf(
      not hasattr(torch._dynamo.config, 'trace_autograd_ops'),
      'Test requires the trace_autograd_ops flag in Dynamo.',
  )
  def test_reused_nested_compile_region_after_traced_backward(self):
    ref_block = _NestedBlock().to(self.tpu_device)
    block = copy.deepcopy(ref_block)
    x = torch.randn(4, 3, 8, device=self.tpu_device)
    unused = torch.randn(4, 3, 8, device=self.tpu_device, requires_grad=True)

    ref_loss = ref_block(x).sum()
    ref_loss.backward()
    ref_after = ref_block(x.detach()).detach()

    def step(
        inp: torch.Tensor, unused_param: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
      loss = block(inp).sum()
      loss.backward()
      after = block(inp.detach()).detach()
      return loss.detach(), after, unused_param.grad

    compiled_step = torch.compile(step, backend='tpu', fullgraph=True)
    with torch._dynamo.config.patch(trace_autograd_ops=True):
      comp_loss, comp_after, comp_unused_grad = compiled_step(x, unused)

    self.assertIsNone(comp_unused_grad)
    utils.assert_close(comp_loss.cpu(), ref_loss.detach().cpu())
    utils.assert_close(comp_after.cpu(), ref_after.cpu())
    for name, ref_param in ref_block.named_parameters():
      grad = block.get_parameter(name).grad
      self.assertIsNotNone(grad, f'Missing gradient for {name}')
      utils.assert_close(grad.cpu(), ref_param.grad.cpu())

  @parameterized.named_parameters(
      dict(testcase_name='autograd_grad', variant='autograd_grad'),
      dict(testcase_name='backward', variant='backward'),
      dict(testcase_name='chained', variant='chained'),
  )
  @absltest.skipIf(
      not hasattr(torch._dynamo.config, 'trace_autograd_ops'),
      'Test requires the trace_autograd_ops flag in Dynamo.',
  )
  def test_multi_output_reused_nested_compile_region_unused_sibling(
      self, variant: str
  ):
    @torch.compiler.nested_compile_region
    def region(
        a: torch.Tensor, b: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
      return a * 2.0 + torch.tanh(a), b * 3.0 + torch.sin(b)

    def step(
        x: torch.Tensor, z: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
      out1, sib1 = region(x, z)
      out2, _ = region(out1, sib1) if variant == 'chained' else region(x, z)
      loss = (out1 + out2).sum()
      if variant == 'backward':
        loss.backward()
        return loss.detach(), x.grad, z.grad
      grad_x, grad_z = torch.autograd.grad(loss, (x, z), allow_unused=True)
      return loss.detach(), grad_x, grad_z

    x_ref = torch.randn(4, 4, device=self.tpu_device, requires_grad=True)
    z_ref = torch.randn(4, 4, device=self.tpu_device, requires_grad=True)
    x_comp = x_ref.detach().clone().requires_grad_(True)
    z_comp = z_ref.detach().clone().requires_grad_(True)

    ref_loss, ref_grad_x, ref_grad_z = step(x_ref, z_ref)
    compiled_step = torch.compile(step, backend='tpu', fullgraph=True)
    with _patch_trace_autograd_ops():
      comp_loss, comp_grad_x, comp_grad_z = compiled_step(x_comp, z_comp)

    self.assertIsNone(ref_grad_z)
    self.assertIsNone(comp_grad_z)
    self.assertIsNotNone(ref_grad_x)
    self.assertIsNotNone(comp_grad_x)
    utils.assert_close(comp_loss.cpu(), ref_loss.cpu())
    utils.assert_close(comp_grad_x.cpu(), ref_grad_x.cpu())

  @absltest.skipIf(
      not hasattr(torch._dynamo.config, 'trace_autograd_ops'),
      'Test requires the trace_autograd_ops flag in Dynamo.',
  )
  def test_multi_output_reused_nested_compile_region_used_output_drops(self):
    @torch.compiler.nested_compile_region
    def region(
        a: torch.Tensor, b: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
      return a * 2.0 + torch.tanh(a), b * 3.0 + torch.sin(b)

    def step(
        x1: torch.Tensor,
        x2: torch.Tensor,
        z1: torch.Tensor,
        z2: torch.Tensor,
    ) -> tuple[torch.Tensor | None, ...]:
      out1, _ = region(x1, z1)
      out2, _ = region(x2, z2)
      loss = (out1 + out2).sum()
      return torch.autograd.grad(loss, (x1, x2, z1, z2), allow_unused=True)

    x1 = torch.randn(4, 4, device=self.tpu_device, requires_grad=True)
    x2 = torch.randn(4, 4, device=self.tpu_device, requires_grad=True)
    z1 = torch.randn(4, 4, device=self.tpu_device, requires_grad=True)
    z2 = torch.randn(4, 4, device=self.tpu_device, requires_grad=True)

    compiled_step = torch.compile(step, backend='tpu', fullgraph=True)
    if _has_stamp_out_subgraph():
      with _patch_trace_autograd_ops():
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=silent-grad guard
            torch._dynamo.exc.BackendCompilerFailed,
            r'reused.*nested_compile_region.*traced backward',
        ):
          compiled_step(x1, x2, z1, z2)
      return

    ref_grads = step(x1, x2, z1, z2)
    with _patch_trace_autograd_ops():
      comp_grads = compiled_step(x1, x2, z1, z2)
    for grad, ref_grad in zip(comp_grads, ref_grads, strict=True):
      if ref_grad is None:
        self.assertIsNone(grad)
      else:
        self.assertIsNotNone(grad)
        utils.assert_close(grad.cpu(), ref_grad.cpu())

  @parameterized.named_parameters(
      dict(testcase_name='detach_requires_grad', boundary='detach'),
      dict(testcase_name='no_grad_requires_grad', boundary='no_grad'),
      dict(testcase_name='ones_like_requires_grad', boundary='ones_like'),
      dict(testcase_name='expand_as_metadata', boundary='expand_as'),
      dict(testcase_name='detach_inside_region', boundary='detach_inside'),
  )
  @absltest.skipIf(
      not hasattr(torch._dynamo.config, 'trace_autograd_ops'),
      'Test requires the trace_autograd_ops flag in Dynamo.',
  )
  def test_reused_nested_compile_region_stop_gradient_and_metadata_boundaries(
      self, boundary: str
  ):
    if boundary != 'expand_as' and not _has_stamp_out_subgraph():
      self.skipTest('Dynamo requires_grad_() tracing requires PyTorch >= 2.12.')

    @torch.compiler.nested_compile_region
    def region(t: torch.Tensor) -> torch.Tensor:
      return t * 2.0 + torch.tanh(t)

    @torch.compiler.nested_compile_region
    def detached_arg_region(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
      return a.detach().requires_grad_(True) * b

    def step(
        x: torch.Tensor, w: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
      if boundary == 'detach_inside':
        loss = (detached_arg_region(x, w) + detached_arg_region(x, w)).sum()
      else:
        y1 = region(x)
        y2 = region(y1)
        if boundary == 'detach':
          z = y2.detach().requires_grad_(True)
          loss = (z * w).sum()
        elif boundary == 'no_grad':
          with torch.no_grad():
            mid = y2 + 1.0
          mid.requires_grad_(True)
          loss = (mid * w).sum()
        elif boundary == 'ones_like':
          z = torch.ones_like(y2).requires_grad_(True)
          loss = (z * w).sum()
        else:
          loss = w.expand_as(y2).sum()
      grad_w, grad_x = torch.autograd.grad(loss, (w, x), allow_unused=True)
      return loss.detach(), grad_w, grad_x

    x = torch.randn(4, 4, device=self.tpu_device, requires_grad=True)
    w = torch.randn(
        (1, 4) if boundary == 'expand_as' else (4, 4),
        device=self.tpu_device,
        requires_grad=True,
    )
    ref_loss, ref_grad_w, ref_grad_x = step(x, w)
    compiled_step = torch.compile(step, backend='tpu', fullgraph=True)
    with _patch_trace_autograd_ops():
      comp_loss, comp_grad_w, comp_grad_x = compiled_step(x, w)

    self.assertIsNone(ref_grad_x)
    self.assertIsNone(comp_grad_x)
    self.assertIsNotNone(ref_grad_w)
    self.assertIsNotNone(comp_grad_w)
    utils.assert_close(comp_loss.cpu(), ref_loss.cpu())
    utils.assert_close(comp_grad_w.cpu(), ref_grad_w.cpu())

  @absltest.skipIf(
      not hasattr(torch._dynamo.config, 'trace_autograd_ops'),
      'Test requires the trace_autograd_ops flag in Dynamo.',
  )
  def test_multi_output_checkpoint_reused_nested_compile_region_unused_sibling(
      self,
  ):
    @torch.compiler.nested_compile_region
    def region(a: torch.Tensor) -> torch.Tensor:
      return a * 2.0 + torch.tanh(a)

    def body(
        a: torch.Tensor, b: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
      return region(a) + region(a), b * 3.0 + torch.sin(b)

    def step(
        x: torch.Tensor, z: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
      out, _ = torch.utils.checkpoint.checkpoint(
          body, x, z, use_reentrant=False
      )
      loss = out.sum()
      grad_x, grad_z = torch.autograd.grad(loss, (x, z), allow_unused=True)
      return loss.detach(), grad_x, grad_z

    x = torch.randn(4, 4, device=self.tpu_device, requires_grad=True)
    z = torch.randn(4, 4, device=self.tpu_device, requires_grad=True)

    ref_loss, ref_grad_x, ref_grad_z = step(x, z)
    compiled_step = torch.compile(step, backend='tpu', fullgraph=True)
    with _patch_trace_autograd_ops(disable_single_use_inline=True):
      comp_loss, comp_grad_x, comp_grad_z = compiled_step(x, z)

    self.assertIsNone(ref_grad_z)
    self.assertIsNone(comp_grad_z)
    self.assertIsNotNone(ref_grad_x)
    self.assertIsNotNone(comp_grad_x)
    utils.assert_close(comp_loss.cpu(), ref_loss.cpu())
    utils.assert_close(comp_grad_x.cpu(), ref_grad_x.cpu())

  @parameterized.named_parameters(
      dict(testcase_name='unbind', use_custom_fn=False),
      dict(testcase_name='multi_output_autograd_fn', use_custom_fn=True),
  )
  @absltest.skipIf(
      not hasattr(torch._dynamo.config, 'trace_autograd_ops'),
      'Test requires the trace_autograd_ops flag in Dynamo.',
  )
  def test_multi_output_op_shared_grad_fn_unused_sibling(
      self, use_custom_fn: bool
  ):
    @torch.compiler.nested_compile_region
    def single_region(a: torch.Tensor) -> torch.Tensor:
      return a * 2.0 + torch.tanh(a)

    @torch.compiler.nested_compile_region
    def pair_region(
        a: torch.Tensor, b: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
      return a * 2.0 + torch.tanh(a), b * 3.0 + torch.sin(b)

    def step(
        x: torch.Tensor, z: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[torch.Tensor | None, ...]]:
      if use_custom_fn:
        o0, o1 = _SplitPairFn.apply(x)
        out1, _ = pair_region(o0, o1)
        out2, _ = pair_region(o0, z)
        loss = (out1 + out2).sum()
        grads = torch.autograd.grad(loss, (o0, o1, z), allow_unused=True)
        return loss.detach(), grads
      c0, c1 = x.unbind(0)
      out1 = single_region(c0)
      out2 = single_region(c0)
      loss = (out1 + out2).sum()
      grads = torch.autograd.grad(loss, (c0, c1), allow_unused=True)
      return loss.detach(), grads

    shape = (4, 4) if use_custom_fn else (2, 4)
    x = torch.randn(shape, device=self.tpu_device, requires_grad=True)
    z = torch.randn(4, 4, device=self.tpu_device, requires_grad=True)
    ref_loss, ref_grads = step(x, z)
    compiled_step = torch.compile(step, backend='tpu', fullgraph=True)
    with _patch_trace_autograd_ops():
      comp_loss, comp_grads = compiled_step(x, z)

    utils.assert_close(comp_loss.cpu(), ref_loss.cpu())
    for grad, ref_grad in zip(comp_grads, ref_grads, strict=True):
      if ref_grad is None:
        self.assertIsNone(grad)
      else:
        self.assertIsNotNone(grad)
        utils.assert_close(grad.cpu(), ref_grad.cpu())

  @parameterized.named_parameters(
      dict(testcase_name='partial_drop', prewarm_inner=False),
      dict(testcase_name='prewarmed_total_drop', prewarm_inner=True),
  )
  @absltest.skipIf(
      not hasattr(torch._dynamo.config, 'trace_autograd_ops'),
      'Test requires the trace_autograd_ops flag in Dynamo.',
  )
  def test_nested_reused_compile_regions_with_traced_backward(
      self, prewarm_inner: bool
  ):
    @torch.compiler.nested_compile_region
    def inner(t: torch.Tensor) -> torch.Tensor:
      return t * 2.0 + torch.tanh(t)

    @torch.compiler.nested_compile_region
    def outer(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
      return inner(a) + inner(b)

    def step(
        x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor
    ) -> tuple[torch.Tensor | None, ...]:
      if prewarm_inner:
        _ = inner(x)
      _ = outer(x, w1)
      y2 = outer(x, w2)
      loss = y2.sum()
      if prewarm_inner:
        loss.backward()
        return (x.grad, w2.grad)
      return torch.autograd.grad(loss, (w2,), allow_unused=True)

    x_ref = torch.randn(4, 4, device=self.tpu_device, requires_grad=True)
    w1_ref = torch.randn(4, 4, device=self.tpu_device, requires_grad=True)
    w2_ref = torch.randn(4, 4, device=self.tpu_device, requires_grad=True)
    x_comp = x_ref.detach().clone().requires_grad_(True)
    w1_comp = w1_ref.detach().clone().requires_grad_(True)
    w2_comp = w2_ref.detach().clone().requires_grad_(True)

    compiled_step = torch.compile(step, backend='tpu', fullgraph=True)
    if _has_stamp_out_subgraph():
      with _patch_trace_autograd_ops():
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=silent-grad guard
            torch._dynamo.exc.BackendCompilerFailed,
            r'reused.*nested_compile_region.*traced backward',
        ):
          compiled_step(x_comp, w1_comp, w2_comp)
      return

    ref_grads = step(x_ref, w1_ref, w2_ref)
    with _patch_trace_autograd_ops():
      comp_grads = compiled_step(x_comp, w1_comp, w2_comp)
    for grad, ref_grad in zip(comp_grads, ref_grads, strict=True):
      self.assertIsNotNone(grad)
      self.assertIsNotNone(ref_grad)
      utils.assert_close(grad.cpu(), ref_grad.cpu())


if __name__ == '__main__':
  absltest.main()
