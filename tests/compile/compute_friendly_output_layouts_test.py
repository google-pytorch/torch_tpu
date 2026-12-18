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

"""Tests compiled graph outputs laid out in compute-friendly layouts.

Compiled inference graphs return each output that no op gave a layout in a
layout of XLA's choosing, i.e. the layout that they compute it in, instead of
the device's default layout (see `OutputLayoutPolicy` in
csrc/eager/traversal.h). Outputs with the dimensions of an input, and the
outputs of training graphs, keep the default layout. These tests check that
such outputs are correct, and that eager ops, other compiled graphs and host
copies consume them correctly.
"""

import os
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch_tpu._internal.compile import _backend
from torch_tpu._internal.compile import compiler
from torch_tpu._internal.device_utils import annotations
from torch_tpu._internal.distributed import collective_ops
from torch_tpu._internal.utils import test_utils as utils
from tests import seed_test_utils

# The compute_friendly_output_layouts_disabled_test target runs these tests with
# the kill switch set.
_KILL_SWITCH_SET = os.environ.get(
    "TORCH_TPU_INTERNAL_DISABLE_COMPUTE_FRIENDLY_OUTPUT_LAYOUTS", ""
).lower() in ("1", "true")


def _logits_and_cache(
    hidden: torch.Tensor, lm_head: torch.Tensor, k_proj: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
  """Returns logits [B, S, V] and an attention cache [B, H, S, 64]."""
  batch, seq, _ = hidden.shape
  logits = hidden @ lm_head.t()
  cache = (hidden @ k_proj.t()).view(batch, seq, -1, 64).transpose(1, 2)
  return logits, cache


class ComputeFriendlyOutputLayoutsTest(seed_test_utils.RepeatableTest):

  def setUp(self):
    super().setUp()
    torch._dynamo.reset()
    self.device = torch.device("tpu")
    # A vocabulary that is not a multiple of 128 lanes and a head dimension of
    # 64, whose device default layouts differ from the row-major layout.
    self.hidden = torch.randn(8, 128, 256, dtype=torch.bfloat16)
    self.lm_head = torch.randn(1000, 256, dtype=torch.bfloat16) / 16
    self.k_proj = torch.randn(256, 256, dtype=torch.bfloat16) / 16

  def _compiled_outputs(
      self, debugs: list[object] | None = None
  ) -> tuple[torch.Tensor, torch.Tensor]:
    options = (
        {"serializable": False, "debug_callback": debugs.append}
        if debugs is not None
        else None
    )
    compiled = torch.compile(
        _logits_and_cache, backend="tpu", fullgraph=True, options=options
    )
    return compiled(
        self.hidden.to(self.device),
        self.lm_head.to(self.device),
        self.k_proj.to(self.device),
    )

  def test_outputs_match_cpu(self):
    debugs = []
    logits, cache = self._compiled_outputs(debugs=debugs)
    self.assertLen(debugs, 1)
    self.assertLen(debugs[0].stablehlo_forward_text, 1)
    mlir_text = debugs[0].stablehlo_forward_text[0]
    if _KILL_SWITCH_SET:
      self.assertNotIn("mhlo.layout_mode", mlir_text)
    else:
      self.assertEqual(mlir_text.count('mhlo.layout_mode = "auto"'), 2)
    expected_logits, expected_cache = _logits_and_cache(
        self.hidden.float(), self.lm_head.float(), self.k_proj.float()
    )
    utils.assert_close(
        logits.cpu().float(), expected_logits, atol=5e-2, rtol=5e-2
    )
    utils.assert_close(
        cache.cpu().float(), expected_cache, atol=5e-2, rtol=5e-2
    )

  def test_eager_ops_consume_outputs(self):
    logits, cache = self._compiled_outputs()
    expected_logits = logits.cpu()
    expected_cache = cache.cpu()
    utils.assert_close(logits.argmax(-1).cpu(), expected_logits.argmax(-1))
    utils.assert_close(
        (logits.float() * 2).sum(-1).cpu(),
        (expected_logits.float() * 2).sum(-1),
        atol=1e-1,
        rtol=1e-2,
    )
    utils.assert_close(cache.contiguous().cpu(), expected_cache)
    utils.assert_close((cache + 1).cpu(), expected_cache + 1)

  def test_compiled_graphs_consume_outputs(self):
    logits, cache = self._compiled_outputs()

    def consume(logits: torch.Tensor, cache: torch.Tensor) -> torch.Tensor:
      return logits.float().softmax(-1).sum(-1) + cache.float().mean((1, 3))

    compiled_consume = torch.compile(consume, backend="tpu", fullgraph=True)
    utils.assert_close(
        compiled_consume(logits, cache).cpu(),
        consume(logits.cpu(), cache.cpu()),
        atol=1e-2,
        rtol=1e-2,
    )

  def test_outputs_reused_across_calls(self):
    first_logits, first_cache = self._compiled_outputs()
    second_logits, second_cache = self._compiled_outputs()
    utils.assert_close(first_logits.cpu(), second_logits.cpu())
    utils.assert_close(first_cache.cpu(), second_cache.cpu())

  def test_outputs_passed_back_in_place_of_inputs(self):
    # Like updated caches: the second call takes the first call's output in
    # place of the input that the program was compiled for, so the output must
    # keep the input's default layout, which is column major for [256, 1000]
    # f32.
    def step(
        state: torch.Tensor, update: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
      new_state = state * 0.5 + update
      return new_state, new_state.sum(-1)

    debugs = []
    compiled_step = torch.compile(
        step,
        backend="tpu",
        fullgraph=True,
        options={"serializable": False, "debug_callback": debugs.append},
    )
    update = torch.randn(1000)
    state = torch.randn(256, 1000)
    tpu_state = state.to(self.device)
    tpu_update = update.to(self.device)
    for _ in range(3):
      state, total = step(state, update)
      tpu_state, tpu_total = compiled_step(tpu_state, tpu_update)
      utils.assert_close(tpu_total.cpu(), total, atol=1e-3, rtol=1e-4)
    utils.assert_close(tpu_state.cpu(), state)
    self.assertLen(debugs, 1)
    self.assertLen(debugs[0].stablehlo_forward_text, 1)
    mlir_text = debugs[0].stablehlo_forward_text[0]
    self.assertNotIn("tensor<256x1000xf32> {mhlo.layout_mode", mlir_text)
    self.assertEqual(
        mlir_text.count('mhlo.layout_mode = "auto"'),
        0 if _KILL_SWITCH_SET else 1,
    )

  def test_training_graphs_keep_default_layouts(self):
    # Training graphs pass outputs such as saved activations and gradients
    # back to programs compiled for other layouts, so they keep the default
    # layouts.
    torch.manual_seed(0)
    cpu_model = torch.nn.Linear(64, 1000)
    tpu_model = torch.nn.Linear(64, 1000).to(self.device)
    tpu_model.load_state_dict(cpu_model.state_dict())
    cpu_optimizer = torch.optim.SGD(cpu_model.parameters(), lr=0.1)
    tpu_optimizer = torch.optim.SGD(tpu_model.parameters(), lr=0.1)
    debugs = []
    compiled_model = torch.compile(
        tpu_model,
        backend="tpu",
        options={"serializable": False, "debug_callback": debugs.append},
    )
    inputs = torch.randn(256, 64)
    tpu_inputs = inputs.to(self.device)
    for _ in range(3):
      cpu_optimizer.zero_grad()
      tpu_optimizer.zero_grad()
      cpu_loss = cpu_model(inputs).square().mean()
      tpu_loss = compiled_model(tpu_inputs).square().mean()
      cpu_loss.backward()
      tpu_loss.backward()
      cpu_optimizer.step()
      tpu_optimizer.step()
      utils.assert_close(tpu_loss.cpu(), cpu_loss, atol=5e-2, rtol=5e-2)
    utils.assert_close(
        tpu_model.weight.cpu(), cpu_model.weight, atol=5e-2, rtol=5e-2
    )
    self.assertNotEmpty(debugs)
    fwd_texts = [t for d in debugs for t in d.stablehlo_forward_text]
    bwd_texts = [t for d in debugs for t in d.stablehlo_backward_text]
    self.assertNotEmpty(fwd_texts)
    self.assertNotEmpty(bwd_texts)
    for mlir_text in fwd_texts + bwd_texts:
      self.assertNotIn('mhlo.layout_mode = "auto"', mlir_text)

  def test_multi_partition_graph_keeps_default_layouts(self):
    # Multi-partition SplitCompiler graphs pass intermediate tensors between
    # submodules compiled from FakeTensors expecting default device layouts,
    # so they keep default output layouts.
    def split_fn(
        hidden: torch.Tensor, lm_head: torch.Tensor, k_proj: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
      logits, cache = _logits_and_cache(hidden, lm_head, k_proj)
      return logits * 2.0 + 1.0, cache * 2.0 + 1.0

    debugs = []
    new_ops = collective_ops.COLLECTIVE_OPS + (torch.ops.aten.mul,)
    with mock.patch.object(collective_ops, "COLLECTIVE_OPS", new_ops):
      compiled = torch.compile(
          split_fn,
          backend="tpu",
          fullgraph=True,
          options={"serializable": False, "debug_callback": debugs.append},
      )
      logits, cache = compiled(
          self.hidden.to(self.device),
          self.lm_head.to(self.device),
          self.k_proj.to(self.device),
      )

    self.assertLen(debugs, 1)
    self.assertGreater(len(debugs[0].stablehlo_forward_text), 1)
    for mlir_text in debugs[0].stablehlo_forward_text:
      self.assertNotIn('mhlo.layout_mode = "auto"', mlir_text)
    expected_logits, expected_cache = split_fn(
        self.hidden.float(), self.lm_head.float(), self.k_proj.float()
    )
    utils.assert_close(
        logits.cpu().float(), expected_logits, atol=5e-2, rtol=5e-2
    )
    utils.assert_close(
        cache.cpu().float(), expected_cache, atol=5e-2, rtol=5e-2
    )

  def test_dynamic_graph_forwards_non_default_static_input_layouts(self):
    # Dynamic-shape graphs disable compute-friendly output layouts and forward
    # non-default device layouts on static inputs into
    # DynamicTpuCompiledExecutable.
    logits, _ = self._compiled_outputs()
    static_cpu = torch.randn(16, 128, dtype=torch.float32)
    with annotations.LayoutContext(
        annotations.TpuLayout(minor_to_major=[0, 1])
    ):
      custom_static = static_cpu.to(self.device)
    self.assertIsNotNone(compiler.get_non_default_device_layout(custom_static))
    default_static = static_cpu.to(self.device)
    self.assertIsNone(compiler.get_non_default_device_layout(default_static))

    def consume_dynamic(
        tokens: torch.Tensor,
        static_weights: torch.Tensor,
        static_logits: torch.Tensor,
    ) -> torch.Tensor:
      return (
          tokens.float() + static_weights.mean(0) + static_logits.float().mean()
      )

    debugs = []
    compiled_consume = torch.compile(
        consume_dynamic,
        backend="tpu",
        dynamic=None,
        fullgraph=True,
        options={"serializable": False, "debug_callback": debugs.append},
    )
    logits_cpu = logits.cpu()
    default_logits = logits_cpu.to(self.device)

    for seq_len, static_w, static_l in (
        (4, custom_static, logits),
        (6, custom_static, logits),
        (6, default_static, default_logits),
    ):
      tokens_cpu = torch.randn(seq_len, 128, dtype=torch.float32)
      tokens_tpu = tokens_cpu.to(self.device)
      torch._dynamo.mark_dynamic(tokens_tpu, 0, min=2, max=16)
      actual = compiled_consume(tokens_tpu, static_w, static_l)
      expected = consume_dynamic(tokens_cpu, static_cpu, logits_cpu)
      utils.assert_close(actual.cpu(), expected, atol=5e-2, rtol=5e-2)

    self.assertNotEmpty(debugs)
    fwd_texts = [t for d in debugs for t in d.stablehlo_forward_text]
    self.assertNotEmpty(fwd_texts)
    for mlir_text in fwd_texts:
      self.assertNotIn('mhlo.layout_mode = "auto"', mlir_text)

  def test_enabled_unless_kill_switch_is_set(self):
    self.assertEqual(
        compiler.compute_friendly_output_layouts_enabled(), not _KILL_SWITCH_SET
    )

  @parameterized.named_parameters(("enabled", True), ("disabled", False))
  def test_kill_switch_is_part_of_aot_autograd_cache_key(self, enabled):
    _backend._tpu_runtime_cache_key_tag.cache_clear()  # pylint: disable=protected-access
    self.addCleanup(_backend._tpu_runtime_cache_key_tag.cache_clear)  # pylint: disable=protected-access
    with mock.patch.object(
        compiler,
        "compute_friendly_output_layouts_enabled",
        return_value=enabled,
    ):
      tag = _backend._tpu_runtime_cache_key_tag()  # pylint: disable=protected-access

    self.assertEqual(
        "compute_friendly_output_layouts=disabled" in tag, not enabled
    )


if __name__ == "__main__":
  absltest.main()
