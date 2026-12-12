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

"""Tests for step."""

import functools
import types
from unittest import mock

from absl.testing import absltest
import torch
import torch.nn as nn
from torch_tpu._internal.utils import test_utils
from perflab.core import compile as compile_lib
from perflab.core import config as config_lib
from perflab.core import descriptors
from perflab.core import device_ops as device_ops_lib
from perflab.core import step_lib
from perflab.core import target as target_lib
from perflab.frameworks.torch import torch_compile
from perflab.frameworks.torch import torch_device_ops
from perflab.frameworks.torch.steps import decode
from perflab.frameworks.torch.steps import resolve as step_resolve
from perflab.frameworks.torch.steps import single_trace_trainer_adapter
from perflab.frameworks.torch.steps import train as train_step
from perflab.measure import measure as measure_lib
from tests import seed_test_utils
import transformers


def _compile(stepper, compile_config, target):
  stepper.compile(
      compile_config,
      target,
      functools.partial(torch_compile.apply, compile_config, target=target),
  )


def mock_grad_probe(model, args, kwargs):
  return model(*args, **kwargs).sum()


def _mlp(in_dim=4, hidden=8, out_dim=3, seed=0):
  torch.manual_seed(seed)
  return nn.Sequential(
      nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, out_dim)
  )


def _state_tensors(states):
  """Normalizes a linear-attention state container to a dict of tensors.

  transformers exposes `conv_states`/`recurrent_states` as a single tensor in
  older releases and as a mapping of state index to tensor in newer ones.

  Args:
    states: The container read off a cache layer or a snapshot entry.

  Returns:
    A dict of state index to tensor.
  """
  if isinstance(states, torch.Tensor):
    return {0: states}
  return {k: v for k, v in states.items() if isinstance(v, torch.Tensor)}


class _TinyLM(nn.Module):
  """A real module that exposes only the projection heads a test sets.

  Unlike `MagicMock(spec=nn.Module)`, attributes that are not set (e.g.
  `config` or `embed_tokens`) are genuinely absent, so `DecodeStepper` cannot
  take a branch because of an auto-created mock attribute.
  """

  def __init__(
      self,
      output_embeddings: nn.Module | None = None,
      lm_head: nn.Module | None = None,
      input_embeddings: nn.Module | None = None,
      config: types.SimpleNamespace | None = None,
  ):
    super().__init__()
    self._output_embeddings = output_embeddings
    self.lm_head = lm_head
    self._input_embeddings = input_embeddings
    if config is not None:
      self.config = config

  def get_output_embeddings(self) -> nn.Module | None:
    return self._output_embeddings

  def get_input_embeddings(self) -> nn.Module | None:
    return self._input_embeddings


def _tied_logits(hidden: torch.Tensor, embed: nn.Embedding) -> torch.Tensor:
  return torch.nn.functional.linear(hidden, embed.weight)


class StepperResolveTest(seed_test_utils.RepeatableTest):

  def test_resolve_stepper_dispatches_all_step_kinds_and_rejects_unknown(self):
    self.assertFalse(hasattr(step_lib, "STEPPERS"))
    self.assertFalse(hasattr(step_lib, "StepperType"))
    for step in (
        descriptors.Forward(),
        descriptors.Training(),
        descriptors.Training(single_trace=False),
        descriptors.Decode(output_tokens=4, dynamism=True),
    ):
      with self.subTest(step=step):
        self.assertIsInstance(step_resolve.resolve_stepper(step), step_lib.Step)
    with self.assertRaisesRegex(TypeError, "Unsupported step descriptor"):
      step_resolve.resolve_stepper(object())  # type: ignore[arg-type]

  def test_training_bad_accum_steps_rejected(self):
    with self.assertRaises(ValueError):  # ASSERT_RAISES_OK=benchmark
      descriptors.Training(accum_steps=0)

  def test_forward_runs_under_no_grad(self):
    model = _mlp()
    stepper = step_resolve.resolve_stepper(descriptors.Forward())
    stepper.init_with_benchmark_args(
        descriptors.ModelInputs(model=model, args=(torch.randn(2, 4),))
    )
    out = stepper.run()
    self.assertFalse(
        out.requires_grad, "Expected forward to run under inference_mode"
    )

  def test_forward_splats_args_and_kwargs(self):
    model = mock.MagicMock()
    model.return_value = torch.tensor(1.0)
    stepper = step_resolve.resolve_stepper(descriptors.Forward())
    x, y = torch.randn(2, 4), torch.tensor([0, 1])
    stepper.init_with_benchmark_args(
        descriptors.ModelInputs(model=model, args=(x,), kwargs={"labels": y})
    )
    out = stepper.run()
    self.assertEqual(out, torch.tensor(1.0))
    model.assert_called_once_with(x, labels=y)

  def test_forward_leaves_params_unchanged(self):
    model = _mlp()
    stepper = step_resolve.resolve_stepper(descriptors.Forward())
    before = [p.clone() for p in model.parameters()]
    stepper.init_with_benchmark_args(
        descriptors.ModelInputs(model=model, args=(torch.randn(2, 4),))
    )
    stepper.run()
    for b, p in zip(before, model.parameters()):
      self.assertTrue(torch.equal(b, p))

  def _grads_after_training_step(self, accum_steps, batches, lr=0.0):
    """Run one training step and return the grads that were computed."""
    model = _mlp(seed=1234)

    def compute_loss(m, args, kwargs):  # pylint: disable=unused-argument
      # Deterministic per-call: pull the next micro-batch off the closure list.
      inputs, labels = kwargs["batches"].pop(0)
      return nn.functional.cross_entropy(m(inputs), labels)

    stepper = step_resolve.resolve_stepper(
        descriptors.Training(
            optimizer=descriptors.AdamW(lr=lr),
            accum_steps=accum_steps,
            loss=compute_loss,
        )
    )
    stepper.init_with_benchmark_args(
        descriptors.ModelInputs(model=model, kwargs={"batches": list(batches)})
    )
    stepper.run()
    return [p.grad.clone() for p in model.parameters()]

  def test_accum_b_matches_accum_1_on_full_batch(self):
    """accum_steps=B over B micro-batches of size 1 must equal accum_steps=1 over the full batch of size B."""
    torch.manual_seed(7)
    B = 4
    inputs = torch.randn(B, 4)
    labels = torch.randint(0, 3, (B,))

    # accum=1 over the whole batch: mean CE over B samples.
    full = self._grads_after_training_step(1, [(inputs, labels)])

    # accum=B over B micro-batches of 1: each is a mean over 1 sample, divided by B.
    micro = self._grads_after_training_step(
        B, [(inputs[i : i + 1], labels[i : i + 1]) for i in range(B)]
    )

    for grad_full, grad_micro in zip(full, micro):
      test_utils.assert_close(grad_full, grad_micro, rtol=1e-5, atol=1e-6)
      self.assertGreater(torch.norm(grad_full).item(), 0.0)
      self.assertGreater(torch.norm(grad_micro).item(), 0.0)

  def test_training_updates_params(self):
    """Catches when the optimizer is bound to stale tensors."""
    model = _mlp(seed=99)
    stepper = step_resolve.resolve_stepper(
        descriptors.Training(
            optimizer=descriptors.AdamW(lr=0.1), loss=mock_grad_probe
        )
    )
    before = [p.clone() for p in model.parameters()]
    stepper.init_with_benchmark_args(
        descriptors.ModelInputs(model=model, args=(torch.randn(4, 4),))
    )
    stepper.run()
    changed = [
        not torch.equal(b, p) for b, p in zip(before, model.parameters())
    ]
    self.assertTrue(
        all(changed), "Expected training params to change after training."
    )

  def test_training_one_step_is_one_optimizer_update(self):
    model = _mlp()
    stepper = step_resolve.resolve_stepper(
        descriptors.Training(
            optimizer=descriptors.AdamW(lr=0.01),
            accum_steps=3,
            loss=mock_grad_probe,
        )
    )
    steps_taken = 0
    orig_step = torch.optim.AdamW.step

    def counting_step(opt_self, *a, **kw):
      nonlocal steps_taken
      steps_taken += 1
      return orig_step(opt_self, *a, **kw)

    with mock.patch.object(torch.optim.AdamW, "step", new=counting_step):
      stepper.init_with_benchmark_args(
          descriptors.ModelInputs(model=model, args=(torch.randn(2, 4),))
      )
      stepper.run()
    self.assertEqual(
        steps_taken,
        1,
        f"Expected one optimizer step per training step, got {steps_taken}",
    )

  def test_training_grads_zeroed_each_step(self):
    """Without zero_grad, gradients accumulate across timed steps."""
    model = _mlp()
    # Learning rate is set to 0.0 to prevent the model parameters from updating.
    stepper = step_resolve.resolve_stepper(
        descriptors.Training(
            optimizer=descriptors.AdamW(lr=0.0), loss=mock_grad_probe
        )
    )
    x = torch.randn(4, 4)
    stepper.init_with_benchmark_args(
        descriptors.ModelInputs(model=model, args=(x,))
    )
    stepper.run()
    first = [p.grad.clone() for p in model.parameters()]
    stepper.run()
    second = [p.grad.clone() for p in model.parameters()]
    for a, b in zip(first, second):
      test_utils.assert_close(a, b, rtol=1e-5, atol=1e-6)

  def test_training_rejects_unsupported_optimizer_descriptor(self):
    stepper = step_resolve.resolve_stepper(
        descriptors.Training(optimizer=object())  # pytype: disable=wrong-arg-types
    )
    with self.assertRaisesRegex(TypeError, "Unsupported optimizer descriptor"):
      stepper.init_with_benchmark_args(
          descriptors.ModelInputs(model=_mlp(), args=(torch.randn(2, 4),))
      )

  def test_training_get_params_strips_torch_compile_prefix(self):
    model = _mlp()
    stepper = step_resolve.resolve_stepper(
        descriptors.Training(
            optimizer=descriptors.AdamW(lr=0.0), single_trace=False
        )
    )
    stepper.init_with_benchmark_args(
        descriptors.ModelInputs(
            model=torch.compile(model, backend="eager"),
            args=(torch.randn(2, 4),),
        )
    )
    params = stepper.get_params()
    self.assertEqual(list(params), [n for n, _ in model.named_parameters()])
    for name, param in model.named_parameters():
      self.assertIs(params[name], param)

  def test_compute_loss_override_is_used(self):
    my_loss = mock.MagicMock(return_value=torch.tensor(1.0, requires_grad=True))

    model = _mlp()
    stepper = step_resolve.resolve_stepper(
        descriptors.Training(optimizer=descriptors.AdamW(lr=0.0), loss=my_loss)
    )
    args = (torch.randn(2, 4),)
    kwargs = {}
    stepper.init_with_benchmark_args(
        descriptors.ModelInputs(model=model, args=args, kwargs=kwargs)
    )
    stepper.run()
    my_loss.assert_called_once_with(model, args, kwargs)

  def test_standard_training_returns_last_micro_batch_loss(self):
    # measure() checks the step output, so the step must return its loss.
    losses = iter([torch.tensor(float(i), requires_grad=True) for i in (2, 6)])

    def compute_loss(model, args, kwargs):
      del model, args, kwargs  # Unused.
      return next(losses)

    model = _mlp()
    stepper = step_resolve.resolve_stepper(
        descriptors.Training(
            optimizer=descriptors.AdamW(lr=0.0),
            accum_steps=2,
            loss=compute_loss,
        )
    )
    stepper.init_with_benchmark_args(
        descriptors.ModelInputs(model=model, args=(torch.randn(2, 4),))
    )

    loss = stepper.run()

    test_utils.assert_close(loss, torch.tensor(3.0))  # 6 / accum_steps

  def _ops(self):
    return torch_device_ops.TorchDeviceOps(
        target_lib.make_target(target_lib.Platform.V5E_1X1)
    )

  def test_inference_through_measure(self):
    ops = self._ops()
    model, x = _mlp().to(ops.device), torch.randn(4, 4, device=ops.device)
    stepper = step_resolve.resolve_stepper(descriptors.Forward())
    stepper.init_with_benchmark_args(
        descriptors.ModelInputs(model=model, args=(x,))
    )
    m = measure_lib.measure(
        stepper,
        ops.to_backend(device_ops_lib.SingleProcessCoordinator()),
        config_lib.MeasureConfig(
            min_warmup_steps=1,
            max_warmup_steps=5,
            post_warmup_steps=3,
            device_time_steps=0,
        ),
        name="mlp_inference",
    )
    self.assertGreaterEqual(m.post_warmup_step_time_seconds, 0.0)

  def test_training_through_measure(self):
    ops = self._ops()
    model = _mlp().to(ops.device)
    x = torch.randn(4, 4, device=ops.device)
    stepper = step_resolve.resolve_stepper(
        descriptors.Training(
            optimizer=descriptors.AdamW(lr=1e-3),
            accum_steps=2,
            loss=mock_grad_probe,
        )
    )
    stepper.init_with_benchmark_args(
        descriptors.ModelInputs(model=model, args=(x,))
    )
    m = measure_lib.measure(
        stepper,
        ops.to_backend(device_ops_lib.SingleProcessCoordinator()),
        config_lib.MeasureConfig(
            min_warmup_steps=1,
            max_warmup_steps=5,
            post_warmup_steps=3,
            device_time_steps=0,
        ),
        name="mlp_training",
    )
    self.assertGreaterEqual(m.post_warmup_step_time_seconds, 0.0)
    self.assertGreater(m.e2e_wall_time_seconds, 0.0)

  def test_decode_stepper_eager(self):
    ops = self._ops()

    config = transformers.LlamaConfig(
        vocab_size=16,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    if not hasattr(config, "head_dim"):
      config.head_dim = config.hidden_size // config.num_attention_heads
    model = transformers.LlamaForCausalLM(config).to(ops.device)
    model.eval()

    prompt_len = 4
    x = torch.randint(0, 16, (1, prompt_len), device=ops.device)

    stepper = decode.decode()
    stepper.init_with_benchmark_args(
        descriptors.ModelInputs(model=model, kwargs={"input_ids": x})
    )

    cache = stepper.get_cache()

    self.assertTrue(cache.layers[0].is_initialized)

    self.assertEqual(cache.get_seq_length(), 0)
    cache_state_pre = cache.layers[0].keys.clone()

    stepper.prepare()
    torch.accelerator.synchronize()
    self.assertEqual(cache.get_seq_length(), prompt_len)
    self.assertIsNotNone(stepper.next_token)

    cache_state_post_prefill = cache.layers[0].keys.clone()
    self.assertFalse(torch.equal(cache_state_pre, cache_state_post_prefill))

    stepper.materialize()
    _ = stepper.run()
    torch.accelerator.synchronize()
    self.assertEqual(cache.get_seq_length(), prompt_len + stepper.output_tokens)

    cache_state_post_step1 = cache.layers[0].keys.clone()
    self.assertFalse(
        torch.equal(cache_state_post_prefill, cache_state_post_step1)
    )

    stepper.reset()
    _ = stepper.run()
    torch.accelerator.synchronize()
    self.assertEqual(cache.get_seq_length(), prompt_len + stepper.output_tokens)

  def test_decode_stepper_dynamic_eager(self):
    ops = self._ops()

    config = transformers.LlamaConfig(
        vocab_size=16,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    if not hasattr(config, "head_dim"):
      config.head_dim = config.hidden_size // config.num_attention_heads
    model = transformers.LlamaForCausalLM(config).to(ops.device)
    model.eval()

    prompt_len = 4
    x = torch.randint(0, 16, (1, prompt_len), device=ops.device)

    stepper = decode.decode(output_tokens=8, dynamism=True)
    stepper.init_with_benchmark_args(
        descriptors.ModelInputs(model=model, kwargs={"input_ids": x})
    )

    cache = stepper.get_cache()
    self.assertIsInstance(cache, transformers.cache_utils.DynamicCache)
    self.assertEqual(cache.get_seq_length(), 0)

    stepper.prepare()
    torch.accelerator.synchronize()
    cache = stepper.get_cache()
    self.assertEqual(cache.get_seq_length(), prompt_len)
    self.assertIsNotNone(stepper.next_token)

    stepper.materialize()
    _ = stepper.run()
    torch.accelerator.synchronize()
    cache = stepper.get_cache()
    self.assertEqual(cache.get_seq_length(), prompt_len + stepper.output_tokens)

    stepper.reset()
    cache = stepper.get_cache()
    self.assertEqual(cache.get_seq_length(), prompt_len)

    _ = stepper.run()
    torch.accelerator.synchronize()
    cache = stepper.get_cache()
    self.assertEqual(cache.get_seq_length(), prompt_len + stepper.output_tokens)

  def test_dynamic_cache_crop_hybrid_layer_recording(self):
    if not hasattr(
        transformers.cache_utils.DynamicCache, "activate_past_recording"
    ) or not hasattr(
        transformers.cache_utils.DynamicSlidingWindowLayer,
        "activate_past_recording",
    ):
      self.skipTest(
          "DynamicCache does not support activate_past_recording in this"
          " transformers version"
      )

    sliding_layer = transformers.cache_utils.DynamicSlidingWindowLayer(
        sliding_window=4
    )
    cache = transformers.cache_utils.DynamicCache()
    cache.layers = [sliding_layer]

    # Without activate_past_recording, crop after exceeding sliding window raises RuntimeError.
    sliding_layer.update(
        torch.randn(1, 1, 6, 8),
        torch.randn(1, 1, 6, 8),
    )
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Testing rollback error when past recording is disabled.
        RuntimeError, "does not track past states"
    ):
      cache.crop(-2)

    # With activate_past_recording, crop succeeds and rolls back state.
    sliding_layer_rec = transformers.cache_utils.DynamicSlidingWindowLayer(
        sliding_window=4
    )
    cache_rec = transformers.cache_utils.DynamicCache()
    cache_rec.layers = [sliding_layer_rec]
    cache_rec.activate_past_recording()
    sliding_layer_rec.update(
        torch.randn(1, 1, 6, 8),
        torch.randn(1, 1, 6, 8),
    )
    cache_rec.crop(-2)
    self.assertEqual(cache_rec.get_seq_length(), 4)

  def test_decode_stepper_dynamic_hybrid_model(self):
    if not hasattr(
        transformers.cache_utils.DynamicCache, "activate_past_recording"
    ):
      self.skipTest(
          "DynamicCache does not support activate_past_recording in this"
          " transformers version"
      )

    ops = self._ops()

    config = transformers.JambaConfig(
        vocab_size=16,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_experts=1,
        num_experts_per_tok=1,
        mamba_d_state=8,
        mamba_d_conv=4,
        mamba_expand=2,
        attn_layer_offset=1,
        attn_layer_period=2,
        use_mamba_kernels=False,
    )
    model = transformers.JambaForCausalLM(config).to(ops.device)
    model.eval()

    prompt_len = 4
    x = torch.randint(0, 16, (1, prompt_len), device=ops.device)

    stepper = decode.decode(output_tokens=4, dynamism=True)
    stepper.init_with_benchmark_args(
        descriptors.ModelInputs(model=model, kwargs={"input_ids": x})
    )

    cache = stepper.get_cache()
    self.assertIsInstance(cache, transformers.cache_utils.DynamicCache)

    stepper.prepare()
    torch.accelerator.synchronize()
    self.assertIsNotNone(stepper.next_token)

    stepper.materialize()
    _ = stepper.run()
    torch.accelerator.synchronize()
    self.assertEqual(stepper.current_pos, prompt_len + stepper.output_tokens)

    # post_warmup_hook on hybrid dynamic cache should succeed w/o crop error
    stepper.reset()
    torch.accelerator.synchronize()
    self.assertEqual(stepper.current_pos, prompt_len)
    self.assertTrue(torch.equal(stepper.next_token, stepper.prefill_next_token))

    _ = stepper.run()
    torch.accelerator.synchronize()
    self.assertEqual(stepper.current_pos, prompt_len + stepper.output_tokens)

  def test_decode_stepper_compiled(self):
    with torch.no_grad():
      ops = self._ops()

      config = transformers.LlamaConfig(
          vocab_size=16,
          hidden_size=8,
          intermediate_size=16,
          num_hidden_layers=2,
          num_attention_heads=2,
          num_key_value_heads=2,
          max_position_embeddings=128,
      )
      if not hasattr(config, "head_dim"):
        config.head_dim = config.hidden_size // config.num_attention_heads
      model = transformers.LlamaForCausalLM(config).to(ops.device)
      model.eval()

      prompt_len = 4
      x = torch.randint(0, 16, (1, prompt_len), device=ops.device)

      stepper = decode.decode(output_tokens=8)
      stepper.init_with_benchmark_args(
          descriptors.ModelInputs(model=model, kwargs={"input_ids": x})
      )
      target = target_lib.make_target(platform=target_lib.Platform.V5E_1X1)
      compile_config = compile_lib.CompileConfig(
          scope=compile_lib.Scope.MODEL, dynamic=False
      )
      _compile(stepper, compile_config, target)

      cache = stepper.get_cache()
      cache_state_pre = cache.layers[0].keys.clone()
      prompt_len = stepper.prompt_len

      stepper.prepare()
      torch.accelerator.synchronize()

      self.assertEqual(cache.get_seq_length(), prompt_len)
      self.assertIsNotNone(stepper.next_token)

      cache_state_post_prefill = cache.layers[0].keys.clone()
      self.assertFalse(torch.equal(cache_state_pre, cache_state_post_prefill))

      stepper.materialize()
      torch.accelerator.synchronize()

      for _ in range(3):
        _ = stepper.run()
        torch.accelerator.synchronize()
        self.assertEqual(cache.get_seq_length(), prompt_len + 8)

        stepper.reset()
        torch.accelerator.synchronize()
        self.assertEqual(cache.get_seq_length(), prompt_len)

      post_warmup_comp_cache_miss = getattr(torch, "tpu")._get_cache_misses()

      _ = stepper.run()

      torch.accelerator.synchronize()
      self.assertEqual(
          getattr(torch, "tpu")._get_cache_misses(),
          post_warmup_comp_cache_miss,
          "missed cache in iter",
      )

  def test_decode_through_measure(self):
    ops = self._ops()

    config = transformers.LlamaConfig(
        vocab_size=16,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        max_position_embeddings=128,
    )
    if not hasattr(config, "head_dim"):
      config.head_dim = config.hidden_size // config.num_attention_heads
    model = transformers.LlamaForCausalLM(config).to(ops.device)
    model.eval()
    x = torch.randint(0, 16, (1, 4), device=ops.device)

    stepper = decode.decode(output_tokens=8)
    stepper.init_with_benchmark_args(
        descriptors.ModelInputs(model=model, kwargs={"input_ids": x})
    )
    m = measure_lib.measure(
        stepper,
        ops.to_backend(device_ops_lib.SingleProcessCoordinator()),
        config_lib.MeasureConfig(
            min_warmup_steps=1,
            max_warmup_steps=5,
            post_warmup_steps=3,
            device_time_steps=0,
        ),
        name="llama_decode",
    )
    self.assertLessEqual(m.num_warmup_steps, 5)
    self.assertGreaterEqual(m.post_warmup_step_time_seconds, 0.0)
    self.assertGreater(m.e2e_wall_time_seconds, 0.0)

  def test_single_trace_training_updates_params(self):
    ops = self._ops()
    model = _mlp(seed=99).to(ops.device)
    stepper = train_step.SingleTraceTrainingStepper(
        optimizer=descriptors.AdamW(lr=0.1)
    )
    before = {
        name: p.detach().cpu().clone() for name, p in model.named_parameters()
    }
    x = torch.randn(4, 4, device=ops.device)
    stepper.init_with_benchmark_args(
        descriptors.ModelInputs(model=model, args=(x,))
    )
    stepper.run()
    after = stepper.get_params()
    changed = [
        not torch.equal(before[name], after[name].cpu()) for name in before
    ]
    self.assertTrue(
        all(changed),
        "Expected training params to change after single trace training step.",
    )

  def test_single_trace_infers_bfloat16_moments_from_adamw_descriptor(self):
    desc = descriptors.AdamW(
        lr=3e-4, weight_decay=0.05, betas=(0.85, 0.95), eps=1e-6
    )
    bf16_model = nn.Linear(4, 3, dtype=torch.bfloat16)
    fp32_model = nn.Linear(4, 3, dtype=torch.float32)
    mixed_model = nn.Sequential(
        nn.Linear(4, 3, dtype=torch.bfloat16),
        nn.Linear(3, 2, dtype=torch.float32),
    )
    for label, model, expected_bf16 in (
        ("all_bf16", bf16_model, True),
        ("all_fp32", fp32_model, False),
        ("mixed", mixed_model, False),
    ):
      with self.subTest(label):
        stepper = train_step.SingleTraceTrainingStepper(optimizer=desc)
        stepper.init_with_benchmark_args(
            descriptors.ModelInputs(
                model=model, args=(torch.randn(2, 4, dtype=torch.bfloat16),)
            )
        )
        trainer = stepper._trainer  # pylint: disable=protected-access
        self.assertIsNotNone(trainer)
        built_opt = trainer._optimizer  # pylint: disable=protected-access
        self.assertIsInstance(
            built_opt, single_trace_trainer_adapter.ReferenceAdamW
        )
        self.assertIs(built_opt._use_bfloat16_moments, expected_bf16)  # pylint: disable=protected-access
        self.assertEqual(built_opt._beta1, 0.85)  # pylint: disable=protected-access
        self.assertEqual(built_opt._beta2, 0.95)  # pylint: disable=protected-access
        self.assertEqual(built_opt._eps, 1e-6)  # pylint: disable=protected-access
        param_group = trainer._param_group  # pylint: disable=protected-access
        for name, param in model.named_parameters():
          key = name.replace(".", "_")
          expected_dtype = torch.bfloat16 if expected_bf16 else param.dtype
          self.assertEqual(param_group.opt_state_m[key].dtype, expected_dtype)
          self.assertEqual(param_group.opt_state_v[key].dtype, expected_dtype)

  def _assert_gradient_only_step(self, stepper, model):
    """Steps twice and checks that grads are set and params are unchanged."""
    before = {
        name: p.detach().cpu().clone() for name, p in model.named_parameters()
    }
    stepper.run()
    first = {
        name: p.grad.detach().cpu().clone()
        for name, p in model.named_parameters()
    }
    stepper.run()
    after = stepper.get_params()
    for name, p in model.named_parameters():
      self.assertTrue(torch.equal(before[name], after[name].cpu()), name)
      self.assertGreater(torch.norm(first[name]).item(), 0.0, name)
      # Grads are recomputed, not accumulated, on every step.
      test_utils.assert_close(p.grad.cpu(), first[name])

  def test_single_trace_training_without_optimizer_is_gradient_only(self):
    ops = self._ops()
    model = _mlp(seed=99).to(ops.device)
    stepper = train_step.SingleTraceTrainingStepper(optimizer=None)
    x = torch.randn(4, 4, device=ops.device)
    stepper.init_with_benchmark_args(
        descriptors.ModelInputs(model=model, args=(x,))
    )
    self.assertIsNone(stepper._trainer._optimizer)
    self._assert_gradient_only_step(stepper, model)

  def test_training_stepper_without_optimizer_dispatch_eager(self):
    ops = self._ops()
    model = _mlp(seed=42).to(ops.device)
    stepper = step_resolve.resolve_stepper(
        descriptors.Training(optimizer=None, loss=mock_grad_probe)
    )
    x = torch.randn(4, 4, device=ops.device)
    stepper.init_with_benchmark_args(
        descriptors.ModelInputs(model=model, args=(x,))
    )
    self._assert_gradient_only_step(stepper, model)
    self.assertIsNone(stepper._trainer)

  def test_training_stepper_without_optimizer_dispatch_compiled(self):
    ops = self._ops()
    model = _mlp(seed=42).to(ops.device)
    stepper = step_resolve.resolve_stepper(descriptors.Training(optimizer=None))
    x = torch.randn(4, 4, device=ops.device)
    stepper.init_with_benchmark_args(
        descriptors.ModelInputs(model=model, args=(x,))
    )
    target = target_lib.make_target(platform=target_lib.Platform.V5E_1X1)
    compile_config = compile_lib.CompileConfig(
        scope=compile_lib.Scope.STEP, dynamic=False
    )
    _compile(stepper, compile_config, target)
    # The single-trace path is kept (no fallback) and runs without an
    # optimizer.
    self.assertIsNotNone(stepper._trainer)
    self.assertIsNone(stepper._trainer._optimizer)
    self._assert_gradient_only_step(stepper, model)
    self.assertIsNotNone(stepper._trainer)  # No fallback while stepping.

  def test_training_stepper_composite_dispatch_eager(self):
    ops = self._ops()
    model = _mlp(seed=42).to(ops.device)
    stepper = step_resolve.resolve_stepper(
        descriptors.Training(
            optimizer=descriptors.AdamW(lr=0.1), loss=mock_grad_probe
        )
    )
    x = torch.randn(4, 4, device=ops.device)
    stepper.init_with_benchmark_args(
        descriptors.ModelInputs(model=model, args=(x,))
    )
    self.assertIsNone(stepper._trainer)
    before = [p.clone() for p in model.parameters()]
    loss = stepper.run()
    self.assertIsNone(stepper._trainer)
    changed = [
        not torch.equal(b, p) for b, p in zip(before, model.parameters())
    ]
    self.assertTrue(all(changed))
    # The eager step returns a TPU loss, so check_result has a tensor to check.
    self.assertEqual(loss.device.type, "tpu")
    ops.check_result(loss)

  def test_training_stepper_composite_dispatch_compiled(self):
    ops = self._ops()
    model = _mlp(seed=42).to(ops.device)
    stepper = step_resolve.resolve_stepper(
        descriptors.Training(
            optimizer=descriptors.AdamW(lr=1e-3), loss=mock_grad_probe
        )
    )
    x = torch.randn(4, 4, device=ops.device)
    with torch.no_grad():
      expected_loss = mock_grad_probe(model, (x,), {})
    stepper.init_with_benchmark_args(
        descriptors.ModelInputs(model=model, args=(x,))
    )
    target = target_lib.make_target(platform=target_lib.Platform.V5E_1X1)
    compile_config = compile_lib.CompileConfig(
        scope=compile_lib.Scope.STEP, dynamic=False
    )
    _compile(stepper, compile_config, target)
    self.assertIsNotNone(stepper._trainer)
    before = {
        name: p.detach().cpu().clone() for name, p in model.named_parameters()
    }
    loss = stepper.run()
    # The loss must come from `compute_loss` (a sum) rather than the built-in
    # loss (a mean).
    test_utils.assert_close(loss, expected_loss)
    after = stepper.get_params()
    changed = [
        not torch.equal(before[name], after[name].cpu()) for name in before
    ]
    self.assertTrue(all(changed))

  def test_training_stepper_composite_dispatch_compiled_disabled(self):
    ops = self._ops()
    model = _mlp(seed=42).to(ops.device)
    stepper = step_resolve.resolve_stepper(
        descriptors.Training(
            optimizer=descriptors.AdamW(lr=0.1),
            loss=mock_grad_probe,
            single_trace=False,
        )
    )
    x = torch.randn(4, 4, device=ops.device)
    stepper.init_with_benchmark_args(
        descriptors.ModelInputs(model=model, args=(x,))
    )
    target = target_lib.make_target(platform=target_lib.Platform.V5E_1X1)
    compile_config = compile_lib.CompileConfig(
        scope=compile_lib.Scope.STEP, dynamic=False
    )
    _compile(stepper, compile_config, target)
    self.assertIsNone(stepper._trainer)

  def test_training_stepper_uses_standard_stepper_on_gpu(self):
    ops = self._ops()
    model = _mlp(seed=42).to(ops.device)
    stepper = step_resolve.resolve_stepper(
        descriptors.Training(
            optimizer=descriptors.AdamW(lr=0.1), loss=mock_grad_probe
        )
    )
    x = torch.randn(4, 4, device=ops.device)
    stepper.init_with_benchmark_args(
        descriptors.ModelInputs(model=model, args=(x,))
    )
    target = target_lib.make_target(platform=target_lib.Platform.B200_1)
    compile_config = compile_lib.CompileConfig(
        scope=compile_lib.Scope.STEP, dynamic=False
    )
    _compile(stepper, compile_config, target)
    self.assertIsNone(stepper._trainer)

  def test_training_stepper_composite_dispatch_accum_steps(self):
    ops = self._ops()
    model = _mlp(seed=42).to(ops.device)
    stepper = step_resolve.resolve_stepper(
        descriptors.Training(
            optimizer=descriptors.AdamW(lr=0.1),
            accum_steps=2,
            loss=mock_grad_probe,
        )
    )
    x = torch.randn(4, 4, device=ops.device)
    stepper.init_with_benchmark_args(
        descriptors.ModelInputs(model=model, args=(x,))
    )
    target = target_lib.make_target(platform=target_lib.Platform.V5E_1X1)
    compile_config = compile_lib.CompileConfig(
        scope=compile_lib.Scope.STEP, dynamic=False
    )
    _compile(stepper, compile_config, target)
    self.assertIsNone(stepper._trainer)

  def test_training_stepper_falls_back_on_single_trace_init_error(self):
    ops = self._ops()
    model = _mlp(seed=42).to(ops.device)
    stepper = step_resolve.resolve_stepper(
        descriptors.Training(
            optimizer=descriptors.AdamW(lr=1e-3), loss=mock_grad_probe
        )
    )
    x = torch.randn(4, 4, device=ops.device)
    stepper.init_with_benchmark_args(
        descriptors.ModelInputs(model=model, args=(x,))
    )
    target = target_lib.make_target(platform=target_lib.Platform.V5E_1X1)
    compile_config = compile_lib.CompileConfig(
        scope=compile_lib.Scope.STEP, dynamic=False
    )
    with mock.patch.object(
        single_trace_trainer_adapter,
        "SingleTraceTrainerAdapter",
        side_effect=RuntimeError("unsupported"),
        autospec=True,
    ):
      _compile(stepper, compile_config, target)
    self.assertIsNone(stepper._trainer)
    loss = stepper.run()
    self.assertIsNotNone(loss)

  def test_single_trace_training_handles_none_dict_loss_with_sample(self):
    ops = self._ops()
    base_mlp = _mlp(seed=42).to(ops.device)

    class SampleDictModel(nn.Module):

      def __init__(self, inner):
        super().__init__()
        self.inner = inner

      def forward(self, x):
        return {"loss": None, "sample": self.inner(x)}

    model = SampleDictModel(base_mlp)
    x = torch.randn(4, 4, device=ops.device)
    with torch.no_grad():
      expected_loss = base_mlp(x).mean()

    stepper = step_resolve.resolve_stepper(
        descriptors.Training(optimizer=descriptors.AdamW(lr=1e-3))
    )
    stepper.init_with_benchmark_args(
        descriptors.ModelInputs(model=model, args=(x,))
    )
    target = target_lib.make_target(platform=target_lib.Platform.V5E_1X1)
    compile_config = compile_lib.CompileConfig(
        scope=compile_lib.Scope.STEP, dynamic=False
    )
    _compile(stepper, compile_config, target)
    self.assertIsNotNone(stepper._trainer)
    loss = stepper.run()
    test_utils.assert_close(loss, expected_loss)

  def test_single_trace_training_supports_positional_and_keyword_inputs(self):
    ops = self._ops()
    model = _mlp(seed=42).to(ops.device)
    x = torch.randn(4, 4, device=ops.device)
    scale = torch.tensor(2.0, device=ops.device)

    def compute_loss(m, args, kwargs):
      return (m(*args) * kwargs["scale"]).sum()

    stepper = step_resolve.resolve_stepper(
        descriptors.Training(
            optimizer=descriptors.AdamW(lr=1e-3, weight_decay=0.0),
            loss=compute_loss,
        )
    )
    with torch.no_grad():
      expected_loss = compute_loss(model, (x,), {"scale": scale})
    stepper.init_with_benchmark_args(
        descriptors.ModelInputs(model=model, args=(x,), kwargs={"scale": scale})
    )
    target = target_lib.make_target(platform=target_lib.Platform.V5E_1X1)
    compile_config = compile_lib.CompileConfig(
        scope=compile_lib.Scope.STEP, dynamic=False
    )
    _compile(stepper, compile_config, target)
    self.assertIsNotNone(stepper._trainer)
    loss = stepper.run()
    test_utils.assert_close(loss, expected_loss)

  def test_decode_safe_get_helper(self):
    # Object with first attribute present
    class ConfigA:
      num_attention_heads = 8
      n_head = 4

    self.assertEqual(
        decode._safe_get(ConfigA(), "num_attention_heads", "n_head"), 8
    )

    # Object with only second attribute present
    class ConfigB:
      n_head = 4

    self.assertEqual(
        decode._safe_get(ConfigB(), "num_attention_heads", "n_head"), 4
    )

    # Dict object
    dict_cfg = {"num_heads": 6}
    self.assertEqual(
        decode._safe_get(dict_cfg, "num_attention_heads", "num_heads"), 6
    )

    # Missing attributes or None object
    self.assertIsNone(decode._safe_get(ConfigB(), "nonexistent"))
    self.assertIsNone(decode._safe_get(None, "foo", "bar"))

    # Config with per_layer_config as list
    class LayerConfig:
      head_dim = 64
      num_heads = 4

    class RootWithList:
      per_layer_config = [LayerConfig()]

    self.assertEqual(decode._safe_get(RootWithList(), "head_dim"), 64)
    self.assertEqual(decode._safe_get(RootWithList(), "num_heads"), 4)

    # Config with per_layer_config as dict
    class RootWithDict:
      per_layer_config = {0: {"head_dim": 128, "num_heads": 8}}

    self.assertEqual(decode._safe_get(RootWithDict(), "head_dim"), 128)
    self.assertEqual(decode._safe_get(RootWithDict(), "num_heads"), 8)

    # Config where accessing global attribute raises an exception
    class RaisingConfig:

      @property
      def head_dim(self):
        raise RuntimeError(
            "'head_dim' is a per-layer attribute and may vary across layers."
        )

      per_layer_config = [{"head_dim": 256}]

    self.assertEqual(decode._safe_get(RaisingConfig(), "head_dim"), 256)

  def test_decode_stepper_config_aliases(self):
    ops = self._ops()

    # 1. Config with n_head / n_embd (GPT-2 style)
    cfg_gpt2 = transformers.GPT2Config(
        vocab_size=16,
        n_head=4,
        n_embd=64,
        n_layer=2,
    )
    # TODO(wan): revisit DECISION (b/568593385): the MagicMock models in this
    # test and in test_decode_stepper_heterogeneous_config were left out of
    # scope; only the unpack-output tests were moved to real modules.
    model_gpt2 = mock.MagicMock(config=cfg_gpt2, dtype=torch.bfloat16)
    x = torch.randint(0, 16, (2, 8), device=ops.device)

    stepper_gpt2 = decode.DecodeStepper(output_tokens=4, dynamism=True)
    stepper_gpt2.init_with_benchmark_args(
        descriptors.ModelInputs(model=model_gpt2, kwargs={"input_ids": x})
    )
    self.assertEqual(stepper_gpt2.num_heads, 4)
    self.assertEqual(stepper_gpt2.head_dim, 16)  # 64 // 4

    # 2. Config with num_heads / d_model / d_kv (T5 / other style)
    cfg_t5 = transformers.T5Config(
        vocab_size=16,
        num_heads=8,
        d_model=128,
        d_kv=32,
        num_layers=2,
    )
    model_t5 = mock.MagicMock(config=cfg_t5, dtype=torch.float32)
    stepper_t5 = decode.DecodeStepper(output_tokens=4, dynamism=True)
    stepper_t5.init_with_benchmark_args(
        descriptors.ModelInputs(model=model_t5, kwargs={"input_ids": x})
    )
    self.assertEqual(stepper_t5.num_heads, 8)
    self.assertEqual(stepper_t5.head_dim, 32)

    # 3. Multimodal / nested text_config (object and dict)
    nested_text_cfg = transformers.LlamaConfig(
        vocab_size=16,
        num_attention_heads=16,
        num_key_value_heads=4,
        hidden_size=1024,
        num_hidden_layers=2,
    )
    nested_text_cfg.head_dim = 64
    root_cfg = mock.MagicMock(text_config=nested_text_cfg)
    root_cfg.get_text_config = mock.MagicMock(return_value=nested_text_cfg)
    model_multimodal = mock.MagicMock(config=root_cfg, dtype=torch.bfloat16)
    stepper_mm = decode.DecodeStepper(output_tokens=4, dynamism=True)
    stepper_mm.init_with_benchmark_args(
        descriptors.ModelInputs(model=model_multimodal, kwargs={"input_ids": x})
    )
    self.assertEqual(stepper_mm.num_heads, 4)
    self.assertEqual(stepper_mm.head_dim, 64)

    # 4. Multimodal with dictionary text_config
    dict_text_cfg = {
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "hidden_size": 512,
    }
    root_dict_cfg = transformers.PretrainedConfig(num_hidden_layers=2)
    root_dict_cfg.text_config = dict_text_cfg
    root_dict_cfg.get_text_config = mock.MagicMock(
        return_value=transformers.PretrainedConfig(num_hidden_layers=2)
    )
    model_dict = mock.MagicMock(config=root_dict_cfg, dtype=torch.bfloat16)
    stepper_dict = decode.DecodeStepper(output_tokens=4, dynamism=True)
    stepper_dict.init_with_benchmark_args(
        descriptors.ModelInputs(model=model_dict, kwargs={"input_ids": x})
    )
    self.assertEqual(stepper_dict.num_heads, 2)
    self.assertEqual(stepper_dict.head_dim, 32)

    # 5. Fallback defaults when all config attributes are absent
    empty_cfg = transformers.PretrainedConfig(num_hidden_layers=1)
    model_empty = mock.MagicMock(config=empty_cfg, dtype=torch.bfloat16)
    stepper_empty = decode.DecodeStepper(output_tokens=4, dynamism=True)
    stepper_empty.init_with_benchmark_args(
        descriptors.ModelInputs(model=model_empty, kwargs={"input_ids": x})
    )
    self.assertEqual(stepper_empty.num_heads, 1)
    self.assertEqual(stepper_empty.head_dim, 1)

  def test_decode_stepper_base_model_output_with_past_eager(self):
    ops = self._ops()

    config = transformers.LlamaConfig(
        vocab_size=16,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    if not hasattr(config, "head_dim"):
      config.head_dim = config.hidden_size // config.num_attention_heads
    # LlamaModel outputs BaseModelOutputWithPast (no logits field)
    model = transformers.LlamaModel(config).to(ops.device)
    model.eval()

    prompt_len = 4
    x = torch.randint(0, 16, (1, prompt_len), device=ops.device)

    stepper = decode.decode(output_tokens=4, dynamism=True)
    stepper.init_with_benchmark_args(
        descriptors.ModelInputs(model=model, kwargs={"input_ids": x})
    )

    cache = stepper.get_cache()
    self.assertIsInstance(cache, transformers.cache_utils.DynamicCache)
    self.assertEqual(cache.get_seq_length(), 0)

    stepper.prepare()
    torch.accelerator.synchronize()
    cache = stepper.get_cache()
    self.assertEqual(cache.get_seq_length(), prompt_len)
    self.assertIsNotNone(stepper.next_token)

    stepper.materialize()
    _ = stepper.run()
    torch.accelerator.synchronize()
    cache = stepper.get_cache()
    self.assertEqual(cache.get_seq_length(), prompt_len + stepper.output_tokens)

  def test_decode_unpack_output_base_model_output_variations(self):
    batch_size, seq_len, hidden_dim, vocab_size = 2, 4, 8, 16
    hidden = torch.randn(batch_size, seq_len, hidden_dim)
    base_output = transformers.modeling_outputs.BaseModelOutputWithPast(
        last_hidden_state=hidden
    )

    def unpack(model, output):
      stepper = decode.DecodeStepper()
      stepper._model = model
      stepper._decode_model = model
      return stepper, stepper._unpack_output_and_update_cache(output)

    # 1. Output with get_output_embeddings
    linear_head = nn.Linear(hidden_dim, vocab_size, bias=False)
    _, logits = unpack(_TinyLM(output_embeddings=linear_head), base_output)
    test_utils.assert_close(logits, linear_head(hidden))

    # 2. Output with lm_head
    lm_head = nn.Linear(hidden_dim, vocab_size, bias=True)
    _, logits = unpack(_TinyLM(lm_head=lm_head), base_output)
    test_utils.assert_close(logits, lm_head(hidden))

    # 3. Output with get_input_embeddings
    in_embed = nn.Embedding(vocab_size, hidden_dim)
    _, logits = unpack(_TinyLM(input_embeddings=in_embed), base_output)
    test_utils.assert_close(logits, _tied_logits(hidden, in_embed))

    # 4. Fallback to hidden_state when the model has no projection head
    _, logits = unpack(nn.Module(), base_output)
    self.assertIs(logits, hidden)

    # 5. Output with tied nn.Embedding from get_output_embeddings
    out_embed = nn.Embedding(vocab_size, hidden_dim)
    _, logits = unpack(_TinyLM(output_embeddings=out_embed), base_output)
    test_utils.assert_close(logits, _tied_logits(hidden, out_embed))

    # 6. Dictionary output with past_key_values and last_hidden_state
    dummy_cache = transformers.cache_utils.DynamicCache()
    dict_output = {
        "last_hidden_state": hidden,
        "past_key_values": dummy_cache,
    }
    stepper, logits = unpack(_TinyLM(input_embeddings=in_embed), dict_output)
    test_utils.assert_close(logits, _tied_logits(hidden, in_embed))
    self.assertIs(stepper.cache, dummy_cache)

    # 7. Tuple output (return_dict=False) with base model hidden state. The
    # projection only happens because config.vocab_size != hidden_dim.
    tuple_output = (hidden, dummy_cache)
    stepper, logits = unpack(
        _TinyLM(
            input_embeddings=in_embed,
            config=types.SimpleNamespace(vocab_size=vocab_size),
        ),
        tuple_output,
    )
    test_utils.assert_close(logits, _tied_logits(hidden, in_embed))
    self.assertIs(stepper.cache, dummy_cache)

    # 7b. Same tuple output without a config: vocab_size is unknown, so the
    # hidden state is returned unprojected.
    _, logits = unpack(_TinyLM(input_embeddings=in_embed), tuple_output)
    self.assertIs(logits, hidden)

    # 8. Output with lm_head as nn.Embedding (tied weights)
    lm_head_embed = nn.Embedding(vocab_size, hidden_dim)
    _, logits = unpack(_TinyLM(lm_head=lm_head_embed), base_output)
    test_utils.assert_close(logits, _tied_logits(hidden, lm_head_embed))

    # 9. Raw torch.Tensor output already representing logits
    stepper = decode.DecodeStepper()
    model = _TinyLM(input_embeddings=in_embed)
    stepper._model = model
    stepper._decode_model = model
    stepper.vocab_size = vocab_size
    raw_logits_tensor = torch.randn(batch_size, seq_len, vocab_size)
    logits = stepper._unpack_output_and_update_cache(raw_logits_tensor)
    self.assertIs(logits, raw_logits_tensor)

    # 10. Nested text_config with vocab_size (multimodal configs)
    nested_config = types.SimpleNamespace(
        text_config=types.SimpleNamespace(vocab_size=vocab_size)
    )
    _, logits = unpack(
        _TinyLM(input_embeddings=in_embed, config=nested_config), tuple_output
    )
    test_utils.assert_close(logits, _tied_logits(hidden, in_embed))

    # 11. Head precedence: output embeddings > lm_head > input embeddings.
    _, logits = unpack(
        _TinyLM(
            output_embeddings=linear_head,
            lm_head=lm_head,
            input_embeddings=in_embed,
        ),
        base_output,
    )
    test_utils.assert_close(logits, linear_head(hidden))
    _, logits = unpack(
        _TinyLM(lm_head=lm_head, input_embeddings=in_embed), base_output
    )
    test_utils.assert_close(logits, lm_head(hidden))

  def test_decode_stepper_unpack_output_with_cross_attentions(self):
    last_hidden_state = torch.randn(2, 4, 16)
    dummy_cache = transformers.cache_utils.DynamicCache()

    # 1. BaseModelOutputWithPastAndCrossAttentions without model projection
    stepper = decode.DecodeStepper(output_tokens=4, dynamism=True)
    output_cross_attn = (
        transformers.modeling_outputs.BaseModelOutputWithPastAndCrossAttentions(
            last_hidden_state=last_hidden_state,
            past_key_values=dummy_cache,
        )
    )
    logits = stepper._unpack_output_and_update_cache(output_cross_attn)
    self.assertTrue(torch.equal(logits, last_hidden_state))
    self.assertIs(stepper.cache, dummy_cache)

    # 2. BaseModelOutputWithPastAndCrossAttentions with model projection
    stepper = decode.DecodeStepper(output_tokens=4, dynamism=True)
    vocab_size = 32
    head = nn.Linear(16, vocab_size, bias=False)
    model = _TinyLM(output_embeddings=head)
    stepper._model = model
    stepper._decode_model = model
    logits = stepper._unpack_output_and_update_cache(output_cross_attn)
    test_utils.assert_close(logits, head(last_hidden_state))

    # 3. BaseModelOutputWithPast
    stepper = decode.DecodeStepper(output_tokens=4, dynamism=True)
    output_past = transformers.modeling_outputs.BaseModelOutputWithPast(
        last_hidden_state=last_hidden_state,
        past_key_values=dummy_cache,
    )
    logits = stepper._unpack_output_and_update_cache(output_past)
    self.assertTrue(torch.equal(logits, last_hidden_state))

    # 4. CausalLMOutputWithCrossAttentions
    stepper = decode.DecodeStepper(output_tokens=4, dynamism=True)
    expected_logits = torch.randn(2, 4, 32)
    output_causal = (
        transformers.modeling_outputs.CausalLMOutputWithCrossAttentions(
            logits=expected_logits,
            past_key_values=dummy_cache,
        )
    )
    logits = stepper._unpack_output_and_update_cache(output_causal)
    self.assertTrue(torch.equal(logits, expected_logits))

    # 5. Indexable custom sequence object fallback (unprojected)
    stepper = decode.DecodeStepper(output_tokens=4, dynamism=True)

    class CustomIndexableOutput:

      def __init__(self, tensor):
        self._tensor = tensor

      def __getitem__(self, idx):
        if idx == 0:
          return self._tensor
        raise IndexError

    custom_output = CustomIndexableOutput(last_hidden_state)
    logits = stepper._unpack_output_and_update_cache(custom_output)
    self.assertTrue(torch.equal(logits, last_hidden_state))

    # 6. Indexable custom sequence object with tensor already sized to vocab_size
    stepper = decode.DecodeStepper(output_tokens=4, dynamism=True)
    stepper.vocab_size = vocab_size
    # `model` (from case 2) projects 16 -> 32; applying it to an already
    # vocab-sized tensor would raise, so this also checks it is skipped.
    stepper._model = model
    stepper._decode_model = model
    already_sized_tensor = torch.randn(2, 4, vocab_size)
    custom_output_sized = CustomIndexableOutput(already_sized_tensor)
    logits = stepper._unpack_output_and_update_cache(custom_output_sized)
    self.assertIs(logits, already_sized_tensor)

  def test_prepare_forward_kwargs(self):
    cache = mock.MagicMock()
    base_kwargs = {
        "use_cache": True,
        "cache_position": torch.tensor([4]),
    }

    # Model taking (input_ids, past_key_values, cache_position)
    class ModelWithPastKV(torch.nn.Module):

      def forward(self, input_ids, past_key_values=None, cache_position=None):
        pass

    m1 = ModelWithPastKV()
    res1 = decode.DecodeStepper._prepare_forward_kwargs(m1, cache, base_kwargs)
    self.assertIn("past_key_values", res1)
    self.assertEqual(res1["past_key_values"], cache)
    self.assertIn("cache_position", res1)

    # Model taking (input_ids, cache_params) without cache_position
    class ModelWithCacheParams(torch.nn.Module):

      def forward(self, input_ids, cache_params=None):
        pass

    m2 = ModelWithCacheParams()
    res2 = decode.DecodeStepper._prepare_forward_kwargs(m2, cache, base_kwargs)
    self.assertIn("cache_params", res2)
    self.assertEqual(res2["cache_params"], cache)
    self.assertNotIn("cache_position", res2)

    # Model with **kwargs
    class ModelWithVarKwargs(torch.nn.Module):

      def forward(self, input_ids, **kwargs):
        pass

    m3 = ModelWithVarKwargs()
    res3 = decode.DecodeStepper._prepare_forward_kwargs(m3, cache, base_kwargs)
    self.assertIn("past_key_values", res3)
    self.assertIn("cache_position", res3)

  def test_decode_stepper_cache_selection_static_vs_dynamic(self):
    ops = self._ops()

    # Model supporting static cache with dynamism=False -> StaticCache
    config_static = transformers.GPT2Config(
        vocab_size=16,
        n_positions=32,
        n_embd=16,
        n_layer=2,
        n_head=2,
    )
    model_static = transformers.GPT2LMHeadModel(config_static).to(ops.device)
    stepper_static = decode.decode(output_tokens=4, dynamism=False)
    stepper_static.init_with_benchmark_args(
        descriptors.ModelInputs(
            model=model_static,
            kwargs={
                "input_ids": torch.randint(0, 16, (1, 4), device=ops.device)
            },
        )
    )
    self.assertIsInstance(
        stepper_static.get_cache(), transformers.cache_utils.StaticCache
    )

    # Model with dynamism=True -> DynamicCache
    stepper_dynamic = decode.decode(output_tokens=4, dynamism=True)
    stepper_dynamic.init_with_benchmark_args(
        descriptors.ModelInputs(
            model=model_static,
            kwargs={
                "input_ids": torch.randint(0, 16, (1, 4), device=ops.device)
            },
        )
    )
    self.assertIsInstance(
        stepper_dynamic.get_cache(), transformers.cache_utils.DynamicCache
    )

    # Recurrent/SSM model -> DynamicCache even with dynamism=False.
    config_mamba = transformers.MambaConfig(
        vocab_size=16,
        hidden_size=16,
        state_size=8,
        num_hidden_layers=2,
    )
    model_mamba = transformers.MambaForCausalLM(config_mamba).to(ops.device)
    stepper_mamba = decode.decode(output_tokens=4, dynamism=False)
    stepper_mamba.init_with_benchmark_args(
        descriptors.ModelInputs(
            model=model_mamba,
            kwargs={
                "input_ids": torch.randint(0, 16, (1, 4), device=ops.device)
            },
        )
    )
    self.assertIsInstance(
        stepper_mamba.get_cache(), transformers.cache_utils.DynamicCache
    )

  def _mistral_static_stepper(self, ops, sliding_window, output_tokens):
    config = transformers.MistralConfig(
        vocab_size=16,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        sliding_window=sliding_window,
    )
    torch.manual_seed(0)
    model = transformers.MistralForCausalLM(config).to(ops.device).eval()
    stepper = decode.decode(output_tokens=output_tokens, dynamism=False)
    torch.manual_seed(1)
    input_ids = torch.randint(0, 16, (1, 4)).to(ops.device)
    stepper.init_with_benchmark_args(
        descriptors.ModelInputs(model=model, kwargs={"input_ids": input_ids})
    )
    return stepper

  def test_decode_stepper_static_cache_drops_unreachable_sliding_window(self):
    cache_utils = transformers.cache_utils
    ops = self._ops()
    # prompt 4 + 4 new tokens = 8 <= window 4096: the window never rolls.
    stepper = self._mistral_static_stepper(
        ops, sliding_window=4096, output_tokens=4
    )
    layers = stepper.get_cache().layers
    self.assertNotEmpty(layers)
    for layer in layers:
      self.assertIs(type(layer), cache_utils.StaticLayer)
      self.assertEqual(layer.max_cache_len, 8)
      self.assertTrue(layer.is_sliding)
    # Callers such as masking_utils look up `is_sliding.index(True)`.
    self.assertEqual(stepper.get_cache().is_sliding.index(True), 0)

    # A window shorter than the sequence rolls, so the layer must be kept.
    stepper = self._mistral_static_stepper(
        ops, sliding_window=4, output_tokens=4
    )
    for layer in stepper.get_cache().layers:
      self.assertIs(type(layer), cache_utils.StaticSlidingWindowLayer)

  def _opt_static_stepper(self, ops, output_tokens, explicit_inputs=True):
    """Builds a static-cache OPT stepper.

    Args:
      ops: Test ops/device helper.
      output_tokens: Number of decode tokens.
      explicit_inputs: When False, the config is marked as using multimodal RoPE
        so the stepper does not pass explicit `attention_mask` and
        `position_ids`. OPT uses learned positional embeddings and never reads
        `rope_scaling`, so the model's numerics are unaffected.
    """
    config = transformers.OPTConfig(
        vocab_size=16,
        hidden_size=16,
        ffn_dim=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        max_position_embeddings=64,
        word_embed_proj_dim=16,
    )
    if not explicit_inputs:
      config.rope_scaling = {"rope_type": "default", "mrope_section": [1]}
    torch.manual_seed(0)
    model = transformers.OPTForCausalLM(config).to(ops.device).eval()
    stepper = decode.decode(output_tokens=output_tokens, dynamism=False)
    torch.manual_seed(1)
    input_ids = torch.randint(0, 16, (1, 4)).to(ops.device)
    stepper.init_with_benchmark_args(
        descriptors.ModelInputs(model=model, kwargs={"input_ids": input_ids})
    )
    return stepper

  def _run_static_decode(self, num_steps, compile_model, make_stepper=None):
    """Runs a static-cache decode and returns per-step outputs.

    Args:
      num_steps: Number of single-token decode steps to run.
      compile_model: Whether to compile the model with the target's backend.
      make_stepper: `(ops, output_tokens) -> stepper`. Defaults to a Mistral
        model whose sliding window covers the whole cache.
    """
    ops = self._ops()
    if make_stepper is None:
      make_stepper = functools.partial(
          self._mistral_static_stepper, sliding_window=4096
      )
    stepper = make_stepper(ops, output_tokens=num_steps)
    stepper.prepare()
    stepper.output_tokens = 1
    if compile_model:
      _compile(
          stepper,
          compile_lib.CompileConfig(
              scope=compile_lib.Scope.MODEL, dynamic=False
          ),
          ops.target,
      )
    stepper.materialize()
    graphs_after_step = []
    logits = []
    with torch.inference_mode():
      for _ in range(num_steps):
        logits.append(stepper.run().logits.detach().clone())
        graphs_after_step.append(
            torch._dynamo.utils.counters["stats"]["unique_graphs"]
        )
    return logits, graphs_after_step

  def test_decode_stepper_static_sliding_window_model_does_not_recompile(self):
    # Step 0 consumes the prefill token, which was created outside
    # inference_mode, so step 1 recompiles once on its dispatch keys. That is
    # absorbed by warmup in practice; the steady state starts at step 1.
    torch._dynamo.reset()
    _, graphs = self._run_static_decode(num_steps=5, compile_model=True)
    self.assertGreater(graphs[1], 0)
    self.assertEqual(graphs[-1], graphs[1])

    # Without the fix the sliding layer's Python int changes every step and
    # dynamo recompiles, which is what this test guards against.
    torch._dynamo.reset()
    with mock.patch.object(decode, "_drop_unreachable_sliding_windows"):
      _, graphs = self._run_static_decode(num_steps=5, compile_model=True)
    self.assertGreater(graphs[-1], graphs[1])
    torch._dynamo.reset()

  def test_decode_stepper_dropping_sliding_window_keeps_logits(self):
    fixed, _ = self._run_static_decode(num_steps=4, compile_model=False)
    with mock.patch.object(decode, "_drop_unreachable_sliding_windows"):
      original, _ = self._run_static_decode(num_steps=4, compile_model=False)
    for got, want in zip(fixed, original):
      test_utils.assert_close(got, want, rtol=0, atol=0)

  def test_decode_stepper_static_opt_does_not_recompile(self):
    # Step 1 recompiles once on dispatch keys; see the sliding-window test.
    torch._dynamo.reset()
    _, graphs = self._run_static_decode(
        num_steps=5, compile_model=True, make_stepper=self._opt_static_stepper
    )
    self.assertGreater(graphs[1], 0)
    self.assertEqual(graphs[-1], graphs[1])

    # Without explicit inputs OPT sizes its mask from the cache length, which
    # graph-breaks and grows every step, so the resumed frames recompile.
    torch._dynamo.reset()
    _, graphs = self._run_static_decode(
        num_steps=5,
        compile_model=True,
        make_stepper=functools.partial(
            self._opt_static_stepper, explicit_inputs=False
        ),
    )
    self.assertGreater(graphs[-1], graphs[1])
    torch._dynamo.reset()

  def test_decode_stepper_static_opt_explicit_inputs_keep_logits(self):
    fixed, _ = self._run_static_decode(
        num_steps=4, compile_model=False, make_stepper=self._opt_static_stepper
    )
    original, _ = self._run_static_decode(
        num_steps=4,
        compile_model=False,
        make_stepper=functools.partial(
            self._opt_static_stepper, explicit_inputs=False
        ),
    )
    for got, want in zip(fixed, original):
      test_utils.assert_close(got, want, rtol=0, atol=0)

  def test_decode_stepper_static_inputs_skip_multimodal_rope(self):
    text_cfg = transformers.MistralConfig()
    self.assertTrue(decode._static_decode_inputs_supported(text_cfg))
    mrope_cfg = transformers.MistralConfig()
    mrope_cfg.rope_scaling = {"rope_type": "default", "mrope_section": [1]}
    self.assertFalse(decode._static_decode_inputs_supported(mrope_cfg))

  def test_decode_stepper_falcon_multi_query_heads(self):
    ops = self._ops()
    config_falcon_mq = transformers.FalconConfig(
        vocab_size=16,
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        multi_query=True,
        new_decoder_architecture=False,
    )
    model_falcon_mq = transformers.FalconForCausalLM(config_falcon_mq).to(
        ops.device
    )
    stepper_mq = decode.decode(output_tokens=4, dynamism=False)
    stepper_mq.init_with_benchmark_args(
        descriptors.ModelInputs(
            model=model_falcon_mq,
            kwargs={
                "input_ids": torch.randint(0, 16, (1, 4), device=ops.device)
            },
        )
    )
    self.assertEqual(stepper_mq.num_heads, 1)

  def test_decode_stepper_custom_cache_snapshot_and_rollback(self):
    class CustomSSMCache:

      def __init__(self, state_val: int = 1):
        self.state_val = state_val

    class DummySSMModel(torch.nn.Module):

      def __init__(self, vocab_size: int = 16, hidden_size: int = 16):
        super().__init__()
        self.config = mock.MagicMock(
            model_type="custom_ssm",
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_attention_heads=2,
            _supports_static_cache=False,
        )
        self.embed = torch.nn.Embedding(vocab_size, hidden_size)
        self.lm_head = torch.nn.Linear(hidden_size, vocab_size, bias=False)

      def forward(self, input_ids, past_key_values=None, **kwargs):
        h = self.embed(input_ids)
        logits = self.lm_head(h)
        if past_key_values is not None and isinstance(
            past_key_values, CustomSSMCache
        ):
          past_key_values.state_val += 1
          return logits, past_key_values
        return logits

    ops = self._ops()
    model = DummySSMModel().to(ops.device)
    stepper = decode.decode(output_tokens=4, dynamism=False)
    stepper.init_with_benchmark_args(
        descriptors.ModelInputs(
            model=model,
            kwargs={
                "input_ids": torch.randint(0, 16, (1, 4), device=ops.device)
            },
        )
    )
    custom_cache = CustomSSMCache(state_val=10)
    stepper.cache = custom_cache

    stepper.prepare()
    self.assertEqual(stepper.cache.state_val, 11)
    self.assertIsNotNone(stepper._prefill_cache_snapshot)
    self.assertEqual(stepper._prefill_cache_snapshot.state_val, 11)

    stepper.materialize()
    _ = stepper.run()
    self.assertEqual(stepper.cache.state_val, 15)

    stepper.reset()
    self.assertEqual(stepper.cache.state_val, 11)

  def test_decode_stepper_mamba_warmup_lifecycle(self):
    ops = self._ops()
    config = transformers.MambaConfig(
        vocab_size=16,
        hidden_size=16,
        state_size=8,
        num_hidden_layers=2,
    )
    # The harness relies on transformers deriving linear-attention cache layers
    # from the config; older releases have no `layer_types` on `MambaConfig`.
    probe = transformers.cache_utils.DynamicCache(config=config)
    if not isinstance(
        probe.layers[0], transformers.cache_utils.LinearAttentionCacheLayerMixin
    ):
      self.skipTest(
          "this transformers version does not build linear-attention cache"
          " layers for Mamba"
      )

    model = transformers.MambaForCausalLM(config).to(ops.device)
    model.eval()

    prompt_len = 4
    x = torch.randint(0, 16, (1, prompt_len), device=ops.device)

    stepper = decode.decode(output_tokens=4, dynamism=False)
    stepper.init_with_benchmark_args(
        descriptors.ModelInputs(model=model, kwargs={"input_ids": x})
    )
    # Mamba has no attention KV cache, so it must never get a StaticCache.
    self.assertIsInstance(
        stepper.get_cache(), transformers.cache_utils.DynamicCache
    )

    stepper.prepare()
    torch.accelerator.synchronize()
    self.assertIsNotNone(stepper.next_token)
    # `crop()` cannot roll back recurrent state, so it must be snapshotted.
    self.assertIsNotNone(stepper._prefill_linear_states)
    prefill_states = {
        layer_idx: {
            state_idx: tensor.clone()
            for state_idx, tensor in _state_tensors(
                entry["recurrent_states"]
            ).items()
        }
        for layer_idx, entry in stepper._prefill_linear_states.items()
        if "recurrent_states" in entry
    }

    stepper.materialize()
    _ = stepper.run()
    torch.accelerator.synchronize()
    self.assertEqual(stepper.current_pos, prompt_len + stepper.output_tokens)
    # Guard against a vacuous restore assertion below: warmup decode steps must
    # actually have advanced the recurrent state.
    layers = stepper.get_cache().layers
    self.assertTrue(
        any(
            not torch.equal(
                _state_tensors(layers[layer_idx].recurrent_states)[state_idx],
                want,
            )
            for layer_idx, states in prefill_states.items()
            for state_idx, want in states.items()
        ),
        "warmup decode did not mutate any recurrent state",
    )

    stepper.reset()
    torch.accelerator.synchronize()
    self.assertEqual(stepper.current_pos, prompt_len)
    self.assertTrue(torch.equal(stepper.next_token, stepper.prefill_next_token))
    for layer_idx, states in prefill_states.items():
      actual = _state_tensors(layers[layer_idx].recurrent_states)
      for state_idx, want in states.items():
        self.assertTrue(
            torch.equal(actual[state_idx], want),
            f"recurrent state (layer {layer_idx}, state {state_idx}) was not"
            " restored to its post-prefill value",
        )

    # Decoding must still work after the rollback.
    _ = stepper.run()
    torch.accelerator.synchronize()
    self.assertEqual(stepper.current_pos, prompt_len + stepper.output_tokens)

  def test_linear_attention_states_legacy_tensor_layout(self):
    # transformers releases before the multi-state rework expose
    # `conv_states`/`recurrent_states` as a single tensor rather than a dict.
    class LegacyLinearLayer:

      def __init__(self):
        self.conv_states = torch.zeros(1, 4, 3)
        self.recurrent_states = torch.ones(1, 4, 2)

    class FakeCache:

      def __init__(self, layers):
        self.layers = layers

    layer = LegacyLinearLayer()
    cache = FakeCache([layer])

    snapshot = decode._snapshot_linear_attention_states(
        cache, include_conv=True
    )
    self.assertIsNotNone(snapshot)
    self.assertCountEqual(
        snapshot[0].keys(), ["conv_states", "recurrent_states"]
    )

    recurrent_buffer = layer.recurrent_states
    layer.conv_states.fill_(7.0)
    layer.recurrent_states.fill_(7.0)
    decode._restore_linear_attention_states(cache, snapshot)

    self.assertTrue(torch.equal(layer.conv_states, torch.zeros(1, 4, 3)))
    self.assertTrue(torch.equal(layer.recurrent_states, torch.ones(1, 4, 2)))
    # Restoring must write through the existing buffer so that the static
    # address the compiled decode step captured stays valid.
    self.assertIs(layer.recurrent_states, recurrent_buffer)

  def test_supports_early_initialization(self):
    class ModernLayer:
      supports_early_init = True

    class LegacyAttentionLayer:
      pass

    # A linear-attention layer on a release that predates `supports_early_init`
    # would be handed an attention-shaped tensor by `early_initialization`.
    class LegacyLinearLayer:
      pass

    transformers.cache_utils.LinearAttentionCacheLayerMixin.register(
        LegacyLinearLayer
    )

    class FakeCache:

      def __init__(self, layers):
        self.layers = layers

    self.assertTrue(
        decode._supports_early_initialization(FakeCache([ModernLayer()]))
    )
    self.assertTrue(
        decode._supports_early_initialization(
            FakeCache([LegacyAttentionLayer()])
        )
    )
    self.assertFalse(
        decode._supports_early_initialization(
            FakeCache([LegacyAttentionLayer(), LegacyLinearLayer()])
        )
    )

  def test_forward_param_spec_is_memoized(self):
    class ModelWithPastKV(torch.nn.Module):

      def forward(self, input_ids, past_key_values=None, cache_position=None):
        pass

    # The decode loop calls this once per generated token, so the underlying
    # `inspect.signature` call must only happen once per forward signature.
    decode._inspect_params.cache_clear()
    first = decode._forward_param_spec(ModelWithPastKV().forward)
    misses_after_first = decode._inspect_params.cache_info().misses
    for _ in range(5):
      self.assertEqual(
          decode._forward_param_spec(ModelWithPastKV().forward), first
      )
    self.assertEqual(
        decode._inspect_params.cache_info().misses, misses_after_first
    )
    self.assertIn("past_key_values", first[0])

  def test_decode_stepper_hybrid_static_cache_warmup_lifecycle(self):
    if "linear_attention" not in getattr(
        transformers.cache_utils, "STATIC_LAYER_TYPE_MAPPING", {}
    ):
      self.skipTest(
          "this transformers version predates STATIC_LAYER_TYPE_MAPPING, so"
          " the static cache layout for hybrid models is not guaranteed"
      )

    ops = self._ops()
    config = transformers.JambaConfig(
        vocab_size=16,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_experts=1,
        num_experts_per_tok=1,
        mamba_d_state=8,
        mamba_d_conv=4,
        mamba_expand=2,
        attn_layer_offset=1,
        attn_layer_period=2,
        use_mamba_kernels=False,
    )
    # Jamba reports layer_types = ["linear_attention", "full_attention", ...].
    # transformers maps both through STATIC_LAYER_TYPE_MAPPING, so a hybrid
    # model must keep its statically shaped cache when dynamism is off.
    model = transformers.JambaForCausalLM(config).to(ops.device)
    model.eval()

    prompt_len = 4
    x = torch.randint(0, 16, (1, prompt_len), device=ops.device)

    stepper = decode.decode(output_tokens=4, dynamism=False)
    stepper.init_with_benchmark_args(
        descriptors.ModelInputs(model=model, kwargs={"input_ids": x})
    )
    self.assertIsInstance(
        stepper.get_cache(), transformers.cache_utils.StaticCache
    )

    stepper.prepare()
    torch.accelerator.synchronize()
    # The linear-attention layers mutate conv/recurrent buffers in place, so
    # they must be snapshotted for a static cache.
    self.assertIsNotNone(stepper._prefill_linear_states)
    prefill_states = {
        layer_idx: {
            name: {
                state_idx: tensor.clone()
                for state_idx, tensor in _state_tensors(states).items()
            }
            for name, states in entry.items()
        }
        for layer_idx, entry in stepper._prefill_linear_states.items()
    }

    stepper.materialize()
    _ = stepper.run()
    torch.accelerator.synchronize()
    self.assertEqual(stepper.current_pos, prompt_len + stepper.output_tokens)

    stepper.reset()
    torch.accelerator.synchronize()
    self.assertEqual(stepper.current_pos, prompt_len)
    layers = stepper.get_cache().layers
    for layer_idx, entry in prefill_states.items():
      for name, states in entry.items():
        actual = _state_tensors(getattr(layers[layer_idx], name))
        for state_idx, want in states.items():
          self.assertTrue(
              torch.equal(actual[state_idx], want),
              f"{name}[{state_idx}] on layer {layer_idx} was not restored",
          )

    # Attention layers must also be rewound, including the python-int counter
    # that StaticSlidingWindowLayer keeps alongside the tensor one.
    for layer in layers:
      if hasattr(layer, "cumulative_length_int"):
        self.assertEqual(layer.cumulative_length_int, prompt_len)

    _ = stepper.run()
    torch.accelerator.synchronize()
    self.assertEqual(stepper.current_pos, prompt_len + stepper.output_tokens)

  def test_unpack_output_ignores_scalar_second_element(self):
    stepper = decode.DecodeStepper(output_tokens=4, dynamism=True)
    stepper.vocab_size = 32
    logits = torch.randn(2, 4, 32)

    # A scalar (e.g. a loss) in slot 1 must never be mistaken for a cache; if it
    # were, the next step would pass it as `past_key_values`.
    result = stepper._unpack_output_and_update_cache((logits, 0.5))
    self.assertTrue(torch.equal(result, logits))
    self.assertIsNone(stepper.cache)

    # A genuine custom (non-Cache, non-scalar) object is still picked up.
    class CustomCache:
      pass

    custom = CustomCache()
    result = stepper._unpack_output_and_update_cache((logits, custom))
    self.assertTrue(torch.equal(result, logits))
    self.assertIs(stepper.cache, custom)

  def test_state_param_and_module_recurrent_state_rollback(self):
    # Exercises both RWKV-style `state` list kwargs/outputs and
    # RecurrentGemma-style submodule tensor attributes (`conv1d_state`,
    # `recurrent_states`).
    class StateListOutput:

      def __init__(self, logits, state):
        self.logits = logits
        self.state = state

    class ToyRecurrentModel(nn.Module):

      def __init__(self):
        super().__init__()
        self.config = type(
            "Cfg",
            (),
            {
                "vocab_size": 16,
                "num_attention_heads": 2,
                "hidden_size": 8,
                "model_type": "rwkv",
            },
        )()
        self.embed = nn.Embedding(16, 8)
        self.head = nn.Linear(8, 16)
        self.conv1d_state = None
        self.recurrent_states = None

      def forward(self, input_ids, state=None, use_cache=True, **kwargs):
        del use_cache, kwargs
        # A `Cache` instance would fail subscripting; prefill must pass `None`.
        assert not isinstance(state, transformers.cache_utils.Cache)
        if state is None:
          state = [torch.zeros(1, 8, device=input_ids.device)]
        state = [state[0] + float(input_ids.shape[1])]
        if self.conv1d_state is None:
          self.conv1d_state = torch.zeros(1, 8, 3, device=input_ids.device)
          self.recurrent_states = torch.zeros(1, 8, device=input_ids.device)
        self.conv1d_state = self.conv1d_state + 1.0
        self.recurrent_states = self.recurrent_states + 2.0
        logits = self.head(self.embed(input_ids))
        return StateListOutput(logits=logits, state=state)

    ops = self._ops()
    model = ToyRecurrentModel().to(ops.device).eval()
    x = torch.randint(0, 16, (1, 4), device=ops.device)

    stepper = decode.decode(output_tokens=3, dynamism=False)
    stepper.init_with_benchmark_args(
        descriptors.ModelInputs(model=model, kwargs={"input_ids": x})
    )
    stepper.prepare()
    torch.accelerator.synchronize()

    self.assertIsInstance(stepper.get_cache(), list)
    self.assertTrue(
        torch.equal(
            stepper.get_cache()[0], torch.full((1, 8), 4.0, device=ops.device)
        )
    )
    prefill_conv = model.conv1d_state.clone()
    prefill_rec = model.recurrent_states.clone()

    stepper.materialize()
    _ = stepper.run()
    torch.accelerator.synchronize()
    conv_buf = model.conv1d_state
    rec_buf = model.recurrent_states
    self.assertTrue(
        torch.equal(
            stepper.get_cache()[0], torch.full((1, 8), 7.0, device=ops.device)
        )
    )
    self.assertFalse(torch.equal(model.conv1d_state, prefill_conv))
    self.assertFalse(torch.equal(model.recurrent_states, prefill_rec))

    stepper.reset()
    torch.accelerator.synchronize()
    self.assertTrue(
        torch.equal(
            stepper.get_cache()[0], torch.full((1, 8), 4.0, device=ops.device)
        )
    )
    self.assertIs(model.conv1d_state, conv_buf)
    self.assertIs(model.recurrent_states, rec_buf)
    self.assertTrue(torch.equal(model.conv1d_state, prefill_conv))
    self.assertTrue(torch.equal(model.recurrent_states, prefill_rec))

  def test_decode_stepper_heterogeneous_config(self):
    ops = self._ops()

    config = transformers.LlamaConfig(
        vocab_size=16,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=128,
        head_dim=16,
        per_layer_config={1: {"head_dim": 32, "num_key_value_heads": 2}},
    )
    if hasattr(config, "allow_global_per_layer_attribute_access"):
      self.assertFalse(config.allow_global_per_layer_attribute_access)
      with self.assertRaises(  # ASSERT_RAISES_OK=Verifying config raises before stepper init.
          Exception
      ):
        _ = config.head_dim

    model = mock.MagicMock(config=config, dtype=torch.bfloat16)
    x = torch.randint(0, 16, (1, 4), device=ops.device)

    # Static decode mode
    stepper_static = decode.DecodeStepper(output_tokens=4, dynamism=False)
    stepper_static.init_with_benchmark_args(
        descriptors.ModelInputs(model=model, kwargs={"input_ids": x})
    )
    self.assertEqual(stepper_static.head_dim, 16)
    self.assertEqual(stepper_static.num_heads, 4)
    if hasattr(config, "allow_global_per_layer_attribute_access"):
      self.assertTrue(config.allow_global_per_layer_attribute_access)

    # Dynamic decode mode
    if hasattr(config, "allow_global_per_layer_attribute_access"):
      config.allow_global_per_layer_attribute_access = False
    stepper_dynamic = decode.DecodeStepper(output_tokens=4, dynamism=True)
    stepper_dynamic.init_with_benchmark_args(
        descriptors.ModelInputs(model=model, kwargs={"input_ids": x})
    )
    self.assertEqual(stepper_dynamic.head_dim, 16)
    self.assertEqual(stepper_dynamic.num_heads, 4)
    if hasattr(config, "allow_global_per_layer_attribute_access"):
      self.assertTrue(config.allow_global_per_layer_attribute_access)

  def test_decode_stepper_pre_warmup_and_post_warmup_synchronize_device(self):
    ops = self._ops()
    config = transformers.LlamaConfig(
        vocab_size=16,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        max_position_embeddings=128,
    )
    if not hasattr(config, "head_dim"):
      config.head_dim = config.hidden_size // config.num_attention_heads
    model = transformers.LlamaForCausalLM(config).to(ops.device).eval()
    x = torch.randint(0, 16, (1, 4), device=ops.device)

    stepper = decode.decode(output_tokens=4, dynamism=False)
    stepper.init_with_benchmark_args(
        descriptors.ModelInputs(model=model, kwargs={"input_ids": x})
    )

    with mock.patch.object(
        torch.accelerator,
        "synchronize",
        wraps=torch.accelerator.synchronize,
    ) as mock_sync:
      stepper.prepare()
      mock_sync.assert_called_once()

      stepper.materialize()
      _ = stepper.run()
      mock_sync.reset_mock()

      stepper.reset()
      mock_sync.assert_called_once()

  def test_decode_stepper_reuses_preallocated_position_tensors(self):
    ops = self._ops()
    config = transformers.LlamaConfig(
        vocab_size=16,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        max_position_embeddings=128,
    )
    if not hasattr(config, "head_dim"):
      config.head_dim = config.hidden_size // config.num_attention_heads
    model = transformers.LlamaForCausalLM(config).to(ops.device).eval()
    prompt_len = 4
    output_tokens = 4
    x = torch.randint(0, 16, (2, prompt_len), device=ops.device)

    stepper = decode.decode(output_tokens=output_tokens, dynamism=False)
    stepper.init_with_benchmark_args(
        descriptors.ModelInputs(model=model, kwargs={"input_ids": x})
    )
    stepper.prepare()

    expected_positions = list(range(prompt_len, prompt_len + output_tokens))
    self.assertCountEqual(
        stepper._decode_cache_positions.keys(), expected_positions
    )
    self.assertCountEqual(
        stepper._decode_position_ids.keys(), expected_positions
    )

    seen_cache_positions = []
    seen_position_ids = []
    orig_inner_stepper = stepper._inner_stepper

    def recording_inner_stepper(m, next_token, step_kwargs, cache):
      seen_cache_positions.append(step_kwargs["cache_position"])
      seen_position_ids.append(step_kwargs["position_ids"])
      return orig_inner_stepper(m, next_token, step_kwargs, cache)

    stepper._inner_stepper = recording_inner_stepper
    stepper.materialize()
    _ = stepper.run()

    self.assertLen(seen_cache_positions, output_tokens)
    self.assertLen(seen_position_ids, output_tokens)
    for pos, got_cache_pos, got_pos_ids in zip(
        expected_positions, seen_cache_positions, seen_position_ids
    ):
      self.assertIs(got_cache_pos, stepper._decode_cache_positions[pos])
      self.assertIs(got_pos_ids, stepper._decode_position_ids[pos])

    # Re-run after post_warmup_hook to verify position tensors continue to be
    # reused across step resets.
    seen_cache_positions.clear()
    seen_position_ids.clear()
    stepper.reset()
    _ = stepper.run()

    self.assertLen(seen_cache_positions, output_tokens)
    self.assertLen(seen_position_ids, output_tokens)
    for pos, got_cache_pos, got_pos_ids in zip(
        expected_positions, seen_cache_positions, seen_position_ids
    ):
      self.assertIs(got_cache_pos, stepper._decode_cache_positions[pos])
      self.assertIs(got_pos_ids, stepper._decode_position_ids[pos])

  def test_early_init_head_shapes_heterogeneous(self):
    class LayerCfg:

      def __init__(self, num_key_value_heads, head_dim):
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim

    class HetCfg:
      is_heterogeneous = True
      per_layer_config = [LayerCfg(16, 256), LayerCfg(4, 512)]

    class HomCfg:
      is_heterogeneous = False

    self.assertEqual(
        decode._early_init_head_shapes(HomCfg(), 2, 16, 256),
        (16, 256),
    )
    self.assertEqual(
        decode._early_init_head_shapes(HetCfg(), 2, 16, 256),
        ([16, 4], [256, 512]),
    )


if __name__ == "__main__":
  absltest.main()
