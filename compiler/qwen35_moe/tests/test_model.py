"""Qwen3.5 MoE checkpoint policy and streaming FP8 model loading."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save_file
from transformers import Qwen3_5MoeForCausalLM
from transformers.integrations.finegrained_fp8 import FP8Experts, FP8Linear

from compiler.common.tests.tensors import bits_equal
from compiler.qwen35_moe import model


def quantization(*, omit_fmt=True):
    result = dict(
        quant_method="fp8",
        activation_scheme="dynamic",
        weight_per_tensor=False,
        act_per_tensor=False,
        weight_block_size=[128, 128],
        modules_to_not_convert=[
            "lm_head",
            "model.language_model.embed_tokens",
            "model.language_model.layers.0.linear_attn.conv1d",
            "model.language_model.layers.0.linear_attn.in_proj_a",
            "model.language_model.layers.0.linear_attn.in_proj_b",
            "model.language_model.layers.0.mlp.gate",
            "model.language_model.layers.0.mlp.shared_expert_gate",
            "model.language_model.layers.1.mlp.gate",
            "model.language_model.layers.1.mlp.shared_expert_gate",
        ],
    )
    if not omit_fmt:
        result["fmt"] = "e4m3"
    return result


def tiny_text_config(*, layers=2):
    layer_types = ["linear_attention"] * (layers - 1) + ["full_attention"]
    return dict(
        model_type="qwen3_5_moe_text",
        vocab_size=256,
        hidden_size=256,
        num_hidden_layers=layers,
        layer_types=layer_types,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        attn_output_gate=True,
        attention_bias=False,
        hidden_act="silu",
        linear_conv_kernel_dim=4,
        linear_key_head_dim=128,
        linear_num_key_heads=16,
        linear_num_value_heads=16,
        linear_value_head_dim=128,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        mlp_only_layers=[],
        max_position_embeddings=512,
        tie_word_embeddings=False,
        eos_token_id=2,
        rope_parameters=dict(
            rope_type="default",
            rope_theta=10000000,
            partial_rotary_factor=0.25,
            mrope_interleaved=True,
            mrope_section=[4, 4, 0],
        ),
    )


def write_config(directory, *, quant=None, text=None, model_type="qwen3_5_moe", tied=False):
    path = Path(directory) / "config.json"
    path.write_text(
        json.dumps(
            dict(
                model_type=model_type,
                tie_word_embeddings=tied,
                text_config=tiny_text_config() if text is None else text,
                quantization_config=quantization() if quant is None else quant,
            )
        )
    )
    return path


def save_tiny_checkpoint(root, *, layers=2):
    write_config(root, text=tiny_text_config(layers=layers))
    config = model._text_config(root / "config.json")
    reference = Qwen3_5MoeForCausalLM(config).to(torch.bfloat16)
    base_tensors = {}
    layer_tensors = {layer: {} for layer in range(layers)}
    for name, value in reference.state_dict().items():
        if name.startswith("model.layers."):
            layer_idx = int(name.split(".")[2])
            bucket = layer_tensors[layer_idx]
        else:
            bucket = base_tensors
        if name.endswith(".mlp.experts.gate_up_proj"):
            prefix = name.removesuffix(".gate_up_proj")
            half = value.shape[1] // 2
            for expert in range(value.shape[0]):
                gate = value[expert, :half].to(torch.float8_e4m3fn).contiguous()
                up = value[expert, half:].to(torch.float8_e4m3fn).contiguous()
                scale_shape = (half // 128, value.shape[2] // 128)
                bucket[f"{prefix}.{expert}.gate_proj.weight"] = gate
                bucket[f"{prefix}.{expert}.gate_proj.weight_scale_inv"] = torch.full(
                    scale_shape, 0.02, dtype=torch.bfloat16
                )
                bucket[f"{prefix}.{expert}.up_proj.weight"] = up
                bucket[f"{prefix}.{expert}.up_proj.weight_scale_inv"] = torch.full(
                    scale_shape, 0.03, dtype=torch.bfloat16
                )
        elif name.endswith(".mlp.experts.down_proj"):
            prefix = name.removesuffix(".down_proj")
            for expert in range(value.shape[0]):
                down = value[expert].to(torch.float8_e4m3fn).contiguous()
                scale_shape = (value.shape[1] // 128, value.shape[2] // 128)
                bucket[f"{prefix}.{expert}.down_proj.weight"] = down
                bucket[f"{prefix}.{expert}.down_proj.weight_scale_inv"] = torch.full(
                    scale_shape, 0.04, dtype=torch.bfloat16
                )
        elif name.endswith(".linear_attn.A_log") or name.endswith(".linear_attn.norm.weight"):
            bucket[name] = value.to(torch.float32).contiguous()
        elif (
            name.endswith(".weight")
            and value.ndim == 2
            and value.shape[0] % 128 == 0
            and value.shape[1] % 128 == 0
            and name.removesuffix(".weight")
            not in model._prepared_exclusions(config.quantization_config)
        ):
            bucket[name] = value.to(torch.float8_e4m3fn).contiguous()
            bucket[name.removesuffix(".weight") + ".weight_scale_inv"] = torch.full(
                (value.shape[0] // 128, value.shape[1] // 128), 0.01, dtype=torch.bfloat16
            )
        else:
            bucket[name] = value.contiguous()

    combined = dict(base_tensors)
    for group in layer_tensors.values():
        combined.update(group)
    save_file(combined, root / "text.safetensors")

    model.GenerationConfig(eos_token_id=[1, 2]).save_pretrained(root)
    return base_tensors, layer_tensors


class ModelLoading(unittest.TestCase):
    def test_config_accepts_omitted_or_e4m3_fmt_and_preserves_quantization(self):
        for omit_fmt in (True, False):
            with self.subTest(omit_fmt=omit_fmt), TemporaryDirectory() as directory:
                quant = quantization(omit_fmt=omit_fmt)
                config = model._text_config(write_config(directory, quant=quant))
                self.assertFalse(config.tie_word_embeddings)
                self.assertEqual(config.quantization_config, quant)
                self.assertEqual(config._attn_implementation, "sdpa")

    def test_invalid_quantization_and_model_type_are_rejected_before_construction(self):
        bad_quants = (
            False,
            {},
            dict(quantization(), fmt="e5m2"),
            dict(quantization(), weight_block_size=[64, 128]),
            dict(quantization(), weight_per_tensor=True),
            dict(quantization(), act_per_tensor=True),
            dict(quantization(), dequantize=True),
        )
        for quant in bad_quants:
            with self.subTest(quant=quant), TemporaryDirectory() as directory:
                write_config(directory, quant=quant)
                with (
                    patch.object(model, "Qwen3_5MoeForCausalLM") as create,
                    self.assertRaises(ValueError),
                ):
                    model.load_model(directory, device="cpu")
                create.assert_not_called()

        with TemporaryDirectory() as directory:
            path = write_config(directory, model_type="qwen3_5")
            with self.assertRaisesRegex(ValueError, "qwen3_5_moe"):
                model._text_config(path)

    def test_non_bf16_activations_fail_before_reading_config(self):
        for dtype in (torch.float32, torch.float16):
            with (
                self.subTest(dtype=dtype),
                patch.object(model, "_text_config") as cfg,
                self.assertRaisesRegex(ValueError, "BF16 activations"),
            ):
                model.load_model("unused", dtype=dtype, device="cpu")
            cfg.assert_not_called()

    def test_cpu_loader_packs_experts_and_preserves_fp32_fp8_bf16_dtypes(self):
        torch.manual_seed(35)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _, layer_tensors = save_tiny_checkpoint(root, layers=2)
            loaded = model.load_model(root, device="cpu")
            self.assertIs(type(loaded.model.layers[0].mlp.experts), FP8Experts)
            self.assertIs(type(loaded.model.layers[1].mlp.experts), FP8Experts)
            self.assertIs(type(loaded.model.layers[0].mlp.shared_expert.gate_proj), FP8Linear)
            self.assertEqual(type(loaded.model.layers[0].mlp.gate).__name__, "Qwen3_5MoeTopKRouter")
            self.assertEqual(loaded.model.layers[0].mlp.gate.weight.dtype, torch.bfloat16)
            self.assertEqual(loaded.model.layers[0].linear_attn.A_log.dtype, torch.float32)
            self.assertEqual(loaded.model.layers[0].linear_attn.norm.weight.dtype, torch.float32)
            self.assertEqual(
                loaded.model.layers[0].mlp.experts.gate_up_proj.dtype, torch.float8_e4m3fn
            )
            self.assertEqual(
                loaded.model.layers[0].mlp.experts.gate_up_proj_scale_inv.dtype, torch.bfloat16
            )
            self.assertTrue(
                bits_equal(
                    loaded.model.layers[0].mlp.experts.gate_up_proj[1, :128],
                    layer_tensors[0]["model.layers.0.mlp.experts.1.gate_proj.weight"],
                )
            )
            self.assertTrue(
                bits_equal(
                    loaded.model.layers[0].mlp.experts.gate_up_proj[1, 128:],
                    layer_tensors[0]["model.layers.0.mlp.experts.1.up_proj.weight"],
                )
            )
            self.assertTrue(
                bits_equal(
                    loaded.model.layers[0].mlp.experts.down_proj[2],
                    layer_tensors[0]["model.layers.0.mlp.experts.2.down_proj.weight"],
                )
            )
            self.assertEqual(loaded.model.rotary_emb.inv_freq.dtype, torch.float32)
            self.assertEqual(loaded.generation_config.eos_token_id, [1, 2])


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class QuantizedCheckpoint(unittest.TestCase):
    @torch.inference_mode()
    def test_cuda_loader_runs_hf_fp8_linear_and_experts_and_matches_adapter_bitwise(self):
        from compiler.common.adapters.finegrained_fp8 import (
            FP8Experts as AdaptedExperts,
            FP8Linear as AdaptedLinear,
            install_fp8,
        )

        torch.manual_seed(35)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            save_tiny_checkpoint(root, layers=2)
            loaded = model.load_model(root, device="cuda")
            ids = torch.tensor([[3, 4, 5]], device="cuda")
            expected = loaded(ids, use_cache=False).logits.cpu()
            self.assertEqual(expected.shape, (1, 3, 256))
            self.assertTrue(torch.isfinite(expected).all())

            counts = install_fp8(loaded)
            self.assertEqual(counts["experts"], 2)
            self.assertGreater(counts["linear"], 0)
            self.assertIs(type(loaded.model.layers[0].mlp.experts), AdaptedExperts)
            self.assertIs(type(loaded.model.layers[0].mlp.shared_expert.gate_proj), AdaptedLinear)
            actual = loaded(ids, use_cache=False).logits.cpu()
            self.assertTrue(bits_equal(actual, expected))


if __name__ == "__main__":
    unittest.main()
