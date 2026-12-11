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

"""Tests for the vanilla Muse Glimmer 30B model of perflab."""

import dataclasses

from absl.testing import absltest
import torch
from torch_tpu._internal.utils import test_utils
from perflab.model_utils import muse_glimmer
from tests import seed_test_utils

# A small configuration with every feature of the full one: 4 layers, so one
# full attention layer, and a window smaller than the sequence.
_CONFIG = dataclasses.replace(
    muse_glimmer.Config(),
    vocab_size=64,
    num_layers=4,
    dmodel=32,
    dff=64,
    dhead=8,
    num_q_heads=4,
    num_kv_heads=2,
    swa_size=4,
    seq_len=12,
)


class MuseGlimmerTest(seed_test_utils.RepeatableTest):

  def test_every_fourth_layer_is_full_attention(self):
    self.assertEqual(
        [muse_glimmer.is_swa_layer(i) for i in range(8)],
        [True, True, True, False, True, True, True, False],
    )

  def test_swa_mask_keeps_the_window_before_each_query(self):
    mask = muse_glimmer.swa_mask(seq_len=6, swa_size=3)
    self.assertEqual(mask.shape, (1, 1, 6, 6))
    for q in range(6):
      for k in range(6):
        with self.subTest(q=q, k=k):
          in_window = q - 3 < k <= q
          self.assertEqual(
              mask[0, 0, q, k].item(), 0.0 if in_window else float("-inf")
          )

  def test_decoder_returns_the_hidden_states(self):
    model = muse_glimmer.build(_CONFIG, "cpu", torch.float32)
    tokens = torch.randint(0, _CONFIG.vocab_size, (2, _CONFIG.seq_len))
    hidden = model(tokens)
    self.assertEqual(hidden.shape, (2, _CONFIG.seq_len, _CONFIG.dmodel))
    self.assertTrue(torch.isfinite(hidden).all())
    self.assertLen(
        [layer for layer in model.layers if not layer.self_attn.is_swa], 1
    )

  def test_decoder_is_causal(self):
    model = muse_glimmer.build(_CONFIG, "cpu", torch.float32)
    tokens = torch.randint(0, _CONFIG.vocab_size, (1, _CONFIG.seq_len))
    changed = tokens.clone()
    changed[0, -1] = (tokens[0, -1] + 1) % _CONFIG.vocab_size
    # Changing the last token changes no earlier hidden state.
    test_utils.assert_close(
        model(tokens)[:, :-1], model(changed)[:, :-1], rtol=0, atol=1e-6
    )

  def test_logits_are_softcapped(self):
    model = muse_glimmer.build(_CONFIG, "cpu", torch.float32, with_lm_head=True)
    tokens = torch.randint(0, _CONFIG.vocab_size, (2, _CONFIG.seq_len))
    logits = model(tokens)
    self.assertEqual(logits.shape, (2, _CONFIG.seq_len, _CONFIG.vocab_size))
    self.assertLessEqual(
        logits.abs().max().item(), _CONFIG.final_logit_softcapping
    )

  def test_training_loss_backpropagates_to_every_parameter(self):
    model = muse_glimmer.build(_CONFIG, "cpu", torch.float32, with_lm_head=True)
    tokens = torch.randint(0, _CONFIG.vocab_size, (2, _CONFIG.seq_len))
    labels = torch.randint(0, _CONFIG.vocab_size, (2, _CONFIG.seq_len))
    out = model(tokens, labels=labels)
    loss = out["loss"]
    self.assertEqual(loss.shape, ())
    self.assertTrue(torch.isfinite(loss))
    loss.backward()
    for name, param in model.named_parameters():
      with self.subTest(name=name):
        self.assertIsNotNone(param.grad)

  def test_build_uses_the_dtype_except_for_the_layer_norms(self):
    model = muse_glimmer.build(_CONFIG, "cpu", torch.bfloat16)
    self.assertEqual(model.embed_tokens.weight.dtype, torch.bfloat16)
    self.assertEqual(model.layers[0].self_attn.attn_mask.dtype, torch.bfloat16)
    self.assertEqual(
        model.layers[0].input_layernorm.weight.dtype, torch.float32
    )
    # The default dtype is restored.
    self.assertEqual(torch.get_default_dtype(), torch.float32)


if __name__ == "__main__":
  absltest.main()
