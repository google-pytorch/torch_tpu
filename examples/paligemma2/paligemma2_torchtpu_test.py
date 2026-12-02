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

import copy
import json
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch import nn
from torch.distributed import tensor as dt
from torch.nn import functional as F
import simple_fsdp  # from fsdp
import chunked_ce_loss  # from paligemma2
import train_paligemma2_fsdp_torchtpu as pg2_fsdp  # from paligemma2
import transformers


class Paligemma2TorchTpuTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(testcase_name="without_softcap", softcap=None),
      dict(testcase_name="with_gemma2_softcap", softcap=30.0),
  )
  def test_chunked_ce_matches_dense_logits_and_grads(
      self, softcap: float | None
  ):
    torch.manual_seed(7)
    batch_size, seq_len, hidden_dim, vocab_size = 2, 24, 32, 128
    hidden_dense = torch.randn(
        batch_size, seq_len, hidden_dim, requires_grad=True
    )
    weight_dense = torch.randn(vocab_size, hidden_dim, requires_grad=True)
    hidden_chunked = hidden_dense.detach().clone().requires_grad_(True)
    weight_chunked = weight_dense.detach().clone().requires_grad_(True)

    # First 8 tokens are masked (-100), so chunk_size=8 makes chunk 0 all -100!
    labels = torch.randint(0, vocab_size, (batch_size, seq_len))
    labels[:, :8] = -100

    logits = F.linear(hidden_dense, weight_dense)
    if softcap is not None:
      logits = torch.tanh(logits / softcap) * softcap
    padded_labels = F.pad(labels, (0, 1), value=-100)
    shift_labels = padded_labels[..., 1:].contiguous().view(-1)
    expected_loss = F.cross_entropy(
        logits.float().view(-1, vocab_size),
        shift_labels,
        ignore_index=-100,
    )
    expected_loss.backward()

    actual_loss = chunked_ce_loss.chunked_lm_head_cross_entropy(
        hidden_chunked,
        weight_chunked,
        labels,
        chunk_size=8,
        final_logit_softcapping=softcap,
        use_checkpoint=True,
    )
    actual_loss.backward()

    self.assertFalse(torch.isnan(actual_loss).item())
    torch.testing.assert_close(actual_loss, expected_loss, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(
        hidden_chunked.grad, hidden_dense.grad, rtol=1e-5, atol=1e-5
    )
    torch.testing.assert_close(
        weight_chunked.grad, weight_dense.grad, rtol=1e-5, atol=1e-5
    )

  def test_static_prefix_forward_matches_hf_paligemma2(self):
    torch.manual_seed(11)
    cfg = pg2_fsdp.create_paligemma2_config(
        "tiny_test", attn_implementation="eager"
    )
    ref_model = transformers.PaliGemmaForConditionalGeneration(cfg).eval()
    opt_model = copy.deepcopy(ref_model).eval()

    vis_cfg: Any = cfg.vision_config
    text_cfg: Any = cfg.text_config
    self.assertIsNotNone(vis_cfg)
    self.assertIsNotNone(text_cfg)
    assert vis_cfg is not None and text_cfg is not None
    num_img_tokens = int((vis_cfg.image_size // vis_cfg.patch_size) ** 2)
    seq_len = 32
    batch = pg2_fsdp.SyntheticPaliGemma2Dataset(
        2,
        image_size=vis_cfg.image_size,
        num_image_tokens=num_img_tokens,
        max_seq_len=seq_len,
        prompt_text_len=4,
        vocab_size=text_cfg.vocab_size,
        image_token_index=cfg.image_token_index,
        pixel_dtype=torch.float32,
    )
    s0, s1 = batch[0], batch[1]
    pixel_values = torch.stack([s0["pixel_values"], s1["pixel_values"]])
    input_ids = torch.stack([s0["input_ids"], s1["input_ids"]])
    attention_mask = torch.stack([s0["attention_mask"], s1["attention_mask"]])
    token_type_ids = torch.stack([s0["token_type_ids"], s1["token_type_ids"]])
    labels = torch.stack([s0["labels"], s1["labels"]])

    ref_out = ref_model(
        input_ids=input_ids,
        pixel_values=pixel_values,
        attention_mask=attention_mask,
        token_type_ids=token_type_ids,
        labels=labels,
    )
    ref_out.loss.backward()

    # Upstream HF PaliGemmaForConditionalGeneration omits final_logit_softcapping
    # in forward(), so disable it here to verify exact backbone + CE parity.
    opt_loss = pg2_fsdp.forward_paligemma2_chunked_loss(
        opt_model,
        pixel_values=pixel_values,
        input_ids=input_ids,
        attention_mask=attention_mask,
        token_type_ids=token_type_ids,
        labels=labels,
        num_image_tokens=num_img_tokens,
        loss_chunk_size=12,
        apply_final_logit_softcap=False,
    )
    opt_loss.backward()

    torch.testing.assert_close(opt_loss, ref_out.loss, rtol=1e-4, atol=1e-4)
    for (name, ref_p), (_, opt_p) in zip(
        ref_model.named_parameters(),
        opt_model.named_parameters(),
        strict=True,
    ):
      with self.subTest(param_name=name):
        torch.testing.assert_close(opt_p.grad, ref_p.grad, rtol=1e-4, atol=1e-4)

  def test_simple_fsdp_preserves_tied_weights_and_step_parity(self):

    class TiedTinyLM(nn.Module):

      def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(32, 16)
        self.proj = nn.Linear(16, 16, bias=False)
        self.lm_head = nn.Linear(16, 32, bias=False)
        self.lm_head.weight = self.embed.weight

      def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.lm_head(torch.tanh(self.proj(self.embed(ids))))

    if not torch.distributed.is_initialized():
      store = torch.distributed.HashStore()
      torch.distributed.init_process_group(
          backend="gloo", store=store, rank=0, world_size=1
      )
    try:
      torch.manual_seed(19)
      ref = TiedTinyLM()
      sharded = copy.deepcopy(ref)
      mesh = dt.DeviceMesh("cpu", torch.tensor([0]), mesh_dim_names=("fsdp",))
      sharded = simple_fsdp.data_parallel(
          sharded, device_mesh=mesh, mode="fully_shard"
      )

      # Tied weight deduplication: embed and lm_head share one DTensor instance.
      self.assertIs(
          sharded.embed._parameters["weight"],
          sharded.lm_head._parameters["weight"],
      )
      self.assertLen(list(sharded.parameters()), 2)

      ids = torch.randint(0, 32, (4, 8))
      targets = torch.randint(0, 32, (4, 8))

      ref_opt = torch.optim.AdamW(ref.parameters(), lr=1e-2)
      fsdp_opt = torch.optim.AdamW(sharded.parameters(), lr=1e-2)

      ref_loss = F.cross_entropy(ref(ids).view(-1, 32), targets.view(-1))
      ref_loss.backward()
      ref_opt.step()

      fsdp_loss = F.cross_entropy(sharded(ids).view(-1, 32), targets.view(-1))
      fsdp_loss.backward()
      fsdp_opt.step()

      torch.testing.assert_close(fsdp_loss, ref_loss, rtol=1e-5, atol=1e-5)
      torch.testing.assert_close(
          sharded.embed.weight, ref.embed.weight, rtol=1e-5, atol=1e-5
      )
    finally:
      if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()

  @parameterized.named_parameters(
      dict(testcase_name="full_finetune", use_lora=False, freeze_vis=False),
      dict(testcase_name="lora_frozen_vision", use_lora=True, freeze_vis=True),
  )
  def test_paligemma2_post_training_smoke_run(
      self, use_lora: bool, freeze_vis: bool
  ):
    jsonl_file = self.create_tempfile(
        "train.jsonl",
        content=(
            json.dumps({"prompt_ids": [5, 6, 7], "answer_ids": [8, 9, 10]})
            + "\n"
            + json.dumps({"prompt_ids": [11, 12], "answer_ids": [13, 14, 15]})
            + "\n"
        ),
    )
    cfg = pg2_fsdp.PostTrainConfig(
        model_preset="tiny_test",
        synthetic_init=True,
        device="cpu",
        fsdp_mode="fully_shard",
        attn_implementation="eager",
        micro_batch_size=2,
        grad_accum_steps=1,
        max_seq_len=32,
        prompt_text_len=4,
        warmup_steps=1,
        benchmark_steps=1,
        activation_checkpointing=True,
        use_compile=False,
        loss_chunk_size=16,
        use_lora=use_lora,
        lora_rank=4,
        lora_alpha=8.0,
        freeze_vision_tower=freeze_vis,
        dataset_jsonl=jsonl_file.full_path,
    )
    metrics = pg2_fsdp.run_post_training(cfg)
    self.assertGreater(metrics.total_params, 0)
    self.assertGreater(metrics.trainable_params, 0)
    if use_lora:
      self.assertLess(metrics.trainable_params, metrics.total_params)
    self.assertGreater(metrics.final_loss, 0.0)


if __name__ == "__main__":
  absltest.main()
