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

"""Tests for transformers_inputs."""

from typing import Any

from absl.testing import absltest
import torch
from tests import seed_test_utils
from tests import transformers_inputs

# The convolutional feature encoder of wav2vec2, HuBERT and WavLM. Each frame
# that it outputs sees 400 waveform samples.
_FEATURE_ENCODER = {
    "conv_kernel": [10, 3, 3, 3, 3, 2, 2],
    "conv_stride": [5, 2, 2, 2, 2, 2, 2],
}


def _speech_config(**kwargs: Any) -> dict[str, Any]:
  """Returns a minimal config of a wav2vec2 speech recognition model."""
  return {
      "model_type": "wav2vec2",
      "architectures": ["Wav2Vec2ForCTC"],
      **kwargs,
  }


class AudioInputsTest(seed_test_utils.RepeatableTest):

  def test_short_waveform_covers_feature_encoder_receptive_field(self):
    inputs = transformers_inputs.generate_transformers_inputs(
        _speech_config(**_FEATURE_ENCODER), "audio", shape=(2, 128)
    )

    self.assertEqual(inputs["input_values"].shape, (2, 400))

  def test_long_waveform_kept(self):
    inputs = transformers_inputs.generate_transformers_inputs(
        _speech_config(**_FEATURE_ENCODER), "audio", shape=(1, 2048)
    )

    self.assertEqual(inputs["input_values"].shape, (1, 2048))

  def test_waveform_kept_without_feature_encoder(self):
    inputs = transformers_inputs.generate_transformers_inputs(
        _speech_config(), "audio", shape=(1, 128)
    )

    self.assertEqual(inputs["input_values"].shape, (1, 128))


class MultimodalInputsTest(seed_test_utils.RepeatableTest):

  def test_vilt_pixel_mask_is_an_integer_mask_of_the_whole_image(self):
    config = {
        "model_type": "vilt",
        "architectures": ["ViltForQuestionAnswering"],
        "image_size": 384,
    }
    inputs = transformers_inputs.generate_transformers_inputs(
        config, "multimodal", shape=(2, 40)
    )

    self.assertEqual(inputs["pixel_values"].shape, (2, 3, 384, 384))
    self.assertEqual(inputs["pixel_mask"].shape, (2, 384, 384))
    self.assertEqual(inputs["pixel_mask"].dtype, torch.long)
    self.assertTrue(bool(inputs["pixel_mask"].all()))

  def test_fuyu_pixel_values_are_patches_matching_image_tokens(self):
    config = {
        "model_type": "fuyu",
        "architectures": ["FuyuForCausalLM"],
        "image_size": 300,
        "patch_size": 30,
        "num_channels": 3,
        "image_token_id": 71011,
        "vocab_size": 262144,
    }
    inputs = transformers_inputs.generate_transformers_inputs(
        config, "multimodal", shape=(2, 128)
    )

    self.assertEqual(inputs["pixel_values"].shape, (2, 100, 2700))
    self.assertEqual(int((inputs["input_ids"] == 71011).sum()), 2 * 100)

  def test_hunyuan_vl_pixel_values_are_patches_matching_image_tokens(self):
    config = {
        "model_type": "hunyuan_vl",
        "architectures": ["HunYuanVLForConditionalGeneration"],
        "image_token_id": 120120,
        "vision_config": {
            "patch_size": 16,
            "spatial_merge_size": 2,
            "num_channels": 3,
        },
        "text_config": {"vocab_size": 120818},
    }
    inputs = transformers_inputs.generate_transformers_inputs(
        config, "multimodal", shape=(2, 128)
    )

    self.assertEqual(inputs["pixel_values"].shape, (2 * 14 * 14, 768))
    self.assertEqual(inputs["image_grid_thw"].tolist(), [[1, 14, 14]] * 2)
    self.assertEqual(int((inputs["input_ids"] == 120120).sum()), 2 * 58)
    self.assertEqual(int(inputs["mm_token_type_ids"].sum()), 2 * 58)

  def test_patchified_vision_encoders(self):
    glm_inputs = transformers_inputs.generate_transformers_inputs(
        {
            "model_type": "glm4v_vision",
            "image_size": 224,
            "patch_size": 14,
            "temporal_patch_size": 2,
            "in_channels": 3,
        },
        "vision",
    )
    self.assertIn("hidden_states", glm_inputs)
    self.assertNotIn("pixel_values", glm_inputs)
    self.assertEqual(glm_inputs["hidden_states"].shape, (256, 3 * 2 * 14 * 14))
    self.assertEqual(glm_inputs["grid_thw"].tolist(), [[1, 16, 16]])

    muse_inputs = transformers_inputs.generate_transformers_inputs(
        {
            "model_type": "muse_glimmer_vision",
            "image_size": 224,
            "patch_size": 14,
            "patch_temporal": 1,
        },
        "vision",
    )
    self.assertEqual(muse_inputs["pixel_values"].shape, (256, 3 * 14 * 14))
    self.assertEqual(muse_inputs["grid_thw"].tolist(), [[1, 16, 16]])

    lfm3_inputs = transformers_inputs.generate_transformers_inputs(
        {"model_type": "lfm3_vl_vision", "image_size": 224, "patch_size": 14},
        "vision",
    )
    self.assertEqual(lfm3_inputs["pixel_values"].shape, (256, 3 * 2 * 14 * 14))

    kimi_inputs = transformers_inputs.generate_transformers_inputs(
        {"model_type": "kimi_k25_vision", "image_size": 224, "patch_size": 14},
        "vision",
    )
    self.assertEqual(kimi_inputs["pixel_values"].shape, (256, 3, 14, 14))
    self.assertEqual(kimi_inputs["grid_thw"].tolist(), [[1, 16, 16]])

    vllama_inputs = transformers_inputs.generate_transformers_inputs(
        {
            "model_type": "video_llama_3_vision",
            "image_size": 224,
            "patch_size": 14,
            "merge_size": 2,
        },
        "vision",
    )
    self.assertEqual(vllama_inputs["pixel_values"].shape, (256, 3 * 14 * 14))
    self.assertEqual(vllama_inputs["merge_sizes"].tolist(), [2])

  def test_standalone_audio_encoders(self):
    fun_inputs = transformers_inputs.generate_transformers_inputs(
        {
            "model_type": "fun_asr_nano_encoder",
            "input_size": 120,
            "hidden_size": 32,
        },
        "audio",
    )
    self.assertEqual(fun_inputs["input_features"].shape, (1, 16, 120))
    self.assertEqual(fun_inputs["input_features_mask"].shape, (1, 16))

    fun_raw_inputs = transformers_inputs.generate_transformers_inputs(
        {
            "model_type": "fun_asr_nano_encoder",
            "num_mel_bins": 40,
            "num_stacked_frames": 5,
            "hidden_size": 32,
        },
        "audio",
    )
    self.assertEqual(fun_raw_inputs["input_features"].shape, (1, 16, 200))
    self.assertEqual(fun_raw_inputs["input_features_mask"].shape, (1, 16))

    qwen_inputs = transformers_inputs.generate_transformers_inputs(
        {"model_type": "qwen3_asr_encoder", "num_mel_bins": 128, "n_window": 4},
        "audio",
    )
    self.assertEqual(qwen_inputs["input_features"].shape, (1, 128, 8))
    self.assertEqual(qwen_inputs["input_features_mask"].shape, (1, 8))

    vox_inputs = transformers_inputs.generate_transformers_inputs(
        {
            "model_type": "voxtral_encoder",
            "num_mel_bins": 128,
            "max_source_positions": 16,
        },
        "audio",
    )
    self.assertEqual(vox_inputs["input_features"].shape, (1, 128, 32))

    af3_inputs = transformers_inputs.generate_transformers_inputs(
        {
            "model_type": "audioflamingo3_encoder",
            "num_mel_bins": 128,
            "max_source_positions": 16,
        },
        "audio",
    )
    self.assertEqual(af3_inputs["input_features"].shape, (1, 128, 32))
    self.assertEqual(af3_inputs["input_features_mask"].shape, (1, 32))

    glm_inputs = transformers_inputs.generate_transformers_inputs(
        {
            "model_type": "glmasr_encoder",
            "num_mel_bins": 128,
            "max_source_positions": 16,
        },
        "audio",
    )
    self.assertEqual(glm_inputs["input_features"].shape, (1, 128, 32))
    self.assertNotIn("input_ids", glm_inputs)

    lasr_inputs = transformers_inputs.generate_transformers_inputs(
        {"model_type": "lasr_encoder", "num_mel_bins": 80},
        "audio",
    )
    self.assertEqual(lasr_inputs["input_features"].shape[-1], 80)

  def test_multimodal_asr_and_video_inputs(self):
    asr_cases = (
        ("fun_asr_nano", {"model_type": "fun_asr_nano", "vocab_size": 1000}),
        (
            "nemo_speechlm",
            {
                "model_type": "nemo_speechlm",
                "architectures": [
                    "Nemotron3_5TranscribeForConditionalGeneration"
                ],
                "vocab_size": 1000,
            },
        ),
        ("omniasr", {"model_type": "omniasr", "vocab_size": 1000}),
        ("vibevoice", {"model_type": "vibevoice", "vocab_size": 1000}),
    )
    for model_type, cfg in asr_cases:
      with self.subTest(model_type=model_type):
        inputs = transformers_inputs.generate_transformers_inputs(cfg, "audio")
        self.assertIn("input_ids", inputs)
        self.assertIn("attention_mask", inputs)

    canary_inputs = transformers_inputs.generate_transformers_inputs(
        {"model_type": "canary", "num_mel_bins": 128}, "audio"
    )
    self.assertIn("input_features", canary_inputs)
    self.assertIn("decoder_input_ids", canary_inputs)

    pe_enc_inputs = transformers_inputs.generate_transformers_inputs(
        {
            "model_type": "pe_video_encoder",
            "vision_config": {"model_args": {"img_size": [32, 32]}},
            "num_frames": 4,
        },
        "vision",
    )
    self.assertEqual(
        pe_enc_inputs["pixel_values_videos"].shape, (1, 4, 3, 32, 32)
    )
    self.assertNotIn("pixel_values", pe_enc_inputs)

    pe_video_inputs = transformers_inputs.generate_transformers_inputs(
        {
            "model_type": "pe_video",
            "video_config": {
                "vision_config": {"model_args": {"img_size": [32, 32]}}
            },
            "text_config": {"vocab_size": 1000},
            "num_frames": 4,
        },
        "vision",
    )
    self.assertEqual(
        pe_video_inputs["pixel_values_videos"].shape, (1, 4, 3, 32, 32)
    )
    self.assertNotIn("pixel_values", pe_video_inputs)
    self.assertIn("input_ids", pe_video_inputs)
    self.assertIn("attention_mask", pe_video_inputs)

    blip_video_inputs = transformers_inputs.generate_transformers_inputs(
        {
            "model_type": "instructblipvideo",
            "vision_config": {"image_size": 32},
            "text_config": {"vocab_size": 1000},
        },
        "multimodal",
    )
    self.assertEqual(blip_video_inputs["pixel_values"].shape, (1, 4, 3, 32, 32))

  def test_pe_video_spatial_size_resolution(self):
    cases = (
        (
            "pe_video_encoder_timm_arch_default",
            {
                "model_type": "pe_video_encoder",
                "vision_config": {
                    "architecture": "vit_pe_core_large_patch14_336",
                    "model_args": None,
                },
                "num_frames": 4,
            },
            (1, 4, 3, 336, 336),
        ),
        (
            "pe_video_timm_arch_default",
            {
                "model_type": "pe_video",
                "video_config": {
                    "vision_config": {
                        "architecture": "vit_pe_core_large_patch14_336",
                        "model_args": None,
                    }
                },
                "text_config": {"vocab_size": 1000},
                "num_frames": 4,
            },
            (1, 4, 3, 336, 336),
        ),
        (
            "pe_video_timm_unregistered_tag",
            {
                "model_type": "pe_video_encoder",
                "vision_config": {
                    "architecture": "vit_pe_core_large_patch14_336.custom_tag",
                },
                "num_frames": 4,
            },
            (1, 4, 3, 336, 336),
        ),
        (
            "pe_video_rectangular_model_args_overrides_arch",
            {
                "model_type": "pe_video_encoder",
                "vision_config": {
                    "architecture": "vit_pe_core_large_patch14_336",
                    "model_args": {"img_size": [224, 336]},
                },
                "num_frames": 4,
            },
            (1, 4, 3, 224, 336),
        ),
        (
            "pe_video_nested_image_size",
            {
                "model_type": "pe_video",
                "video_config": {
                    "vision_config": {"image_size": [192, 256]},
                },
                "text_config": {"vocab_size": 1000},
                "num_frames": 4,
            },
            (1, 4, 3, 192, 256),
        ),
        (
            "pe_video_nested_pretrained_cfg_input_size",
            {
                "model_type": "pe_video",
                "video_config": {
                    "vision_config": {
                        "pretrained_cfg": {"input_size": [3, 288, 384]},
                    }
                },
                "text_config": {"vocab_size": 1000},
                "num_frames": 4,
            },
            (1, 4, 3, 288, 384),
        ),
    )
    for name, cfg, expected_shape in cases:
      with self.subTest(name=name):
        inputs = transformers_inputs.generate_transformers_inputs(cfg, "vision")
        self.assertEqual(inputs["pixel_values_videos"].shape, expected_shape)
        self.assertNotIn("pixel_values", inputs)

  def test_audio_codec_and_bigvgan_inputs(self):
    bigvgan_inputs = transformers_inputs.generate_transformers_inputs(
        {"model_type": "qwen2_5_omni_bigvgan", "mel_dim": 80}, "audio"
    )
    self.assertEqual(bigvgan_inputs["mel_spectrogram"].shape, (1, 80, 32))

    neucodec_inputs = transformers_inputs.generate_transformers_inputs(
        {
            "model_type": "neucodec",
            "semantic_model_config": {"feature_projection_input_dim": 80},
        },
        "audio",
    )
    self.assertEqual(neucodec_inputs["input_values"].shape, (1, 1, 16000))
    self.assertEqual(neucodec_inputs["input_features"].shape, (1, 100, 80))

    omniasr_inputs = transformers_inputs.generate_transformers_inputs(
        {
            "model_type": "omniasr_ctc",
            "audio_config": {
                "conv_kernel": [10, 3, 3, 3, 3, 2, 2],
                "conv_stride": [5, 2, 2, 2, 2, 2, 2],
            },
        },
        "audio",
        shape=(1, 64),
    )
    self.assertEqual(omniasr_inputs["input_values"].shape, (1, 1, 400))

    granite_inputs = transformers_inputs.generate_transformers_inputs(
        {"model_type": "granite_speech5_encoder", "frame_stacking": 2}, "audio"
    )
    self.assertEqual(granite_inputs["input_features"].shape, (1, 15, 320))
    self.assertNotIn("input_ids", granite_inputs)

    granite_ctc_inputs = transformers_inputs.generate_transformers_inputs(
        {
            "model_type": "granite_speech5_ctc",
            "encoder_config": {"num_mel_bins": 40},
        },
        "audio",
    )
    self.assertEqual(granite_ctc_inputs["input_features"].shape, (1, 15, 160))
    self.assertNotIn("input_ids", granite_ctc_inputs)

    pe_audio_inputs = transformers_inputs.generate_transformers_inputs(
        {"model_type": "pe_audio_encoder", "dac_config": {"hop_length": 16}},
        "audio",
    )
    self.assertNotIn("input_ids", pe_audio_inputs)
    self.assertEqual(pe_audio_inputs["input_values"].shape, (1, 1, 256))

    pe_av_inputs = transformers_inputs.generate_transformers_inputs(
        {
            "model_type": "pe_audio_video_encoder",
            "audio_config": {"dac_config": {"hop_length": 16}},
            "video_config": {"vision_config": {"model_args": {"img_size": 64}}},
        },
        "audio",
    )
    self.assertNotIn("input_ids", pe_av_inputs)
    self.assertEqual(pe_av_inputs["input_values"].shape, (1, 1, 64))
    self.assertEqual(
        pe_av_inputs["pixel_values_videos"].shape, (1, 4, 3, 64, 64)
    )

    pe_av_default_inputs = transformers_inputs.generate_transformers_inputs(
        {
            "model_type": "pe_audio_video_encoder",
            "audio_config": {"dac_config": {"hop_length": 16}},
        },
        "audio",
    )
    self.assertEqual(pe_av_default_inputs["input_values"].shape, (1, 1, 64))
    self.assertEqual(
        pe_av_default_inputs["pixel_values_videos"].shape, (1, 4, 3, 336, 336)
    )

    nemotron_inputs = transformers_inputs.generate_transformers_inputs(
        {
            "model_type": "nemotron3_diarization",
            "audio_config": {"num_mel_bins": 64},
        },
        "audio",
    )
    self.assertEqual(nemotron_inputs["input_features"].shape[-1], 64)
    self.assertIn("decoder_input_ids", nemotron_inputs)

  def test_rf_detr_minicpmv_and_aimv2_inputs(self):
    self.assertEqual(
        transformers_inputs.parse_image_size(
            {"model_type": "rf_detr_dinov2", "patch_size": 16, "num_windows": 2}
        ),
        544,
    )
    minicpmv_inputs = transformers_inputs.generate_transformers_inputs(
        {"model_type": "minicpmv4_7_vision", "patch_size": 16}, "vision"
    )
    self.assertEqual(minicpmv_inputs["pixel_values"].shape, (1, 3, 64, 64))
    self.assertEqual(minicpmv_inputs["target_sizes"].tolist(), [[4, 4]])

    minicpmv_batched = transformers_inputs.generate_transformers_inputs(
        {"model_type": "minicpmv4_7_vision", "patch_size": 16},
        "vision",
        shape=(2, 3, 64, 64),
    )
    self.assertEqual(minicpmv_batched["pixel_values"].shape, (1, 3, 64, 128))
    self.assertEqual(
        minicpmv_batched["target_sizes"].tolist(), [[4, 4], [4, 4]]
    )

    aimv2_inputs = transformers_inputs.generate_transformers_inputs(
        {
            "model_type": "aimv2",
            "vision_config": {"image_size": 32},
            "text_config": {"vocab_size": 1000},
        },
        "multimodal",
    )
    self.assertIn("pixel_values", aimv2_inputs)
    self.assertIn("input_ids", aimv2_inputs)


if __name__ == "__main__":
  absltest.main()
