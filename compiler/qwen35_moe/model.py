"""Qwen3.5 MoE FP8 checkpoint rules and mixed-dtype loading."""

from collections import defaultdict
import json
from pathlib import Path
import re

import torch
from safetensors import safe_open
from transformers import FineGrainedFP8Config, GenerationConfig, Qwen3_5MoeForCausalLM
from transformers.integrations.finegrained_fp8 import FP8Experts, replace_with_fp8_linear
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
    Qwen3_5MoeTextConfig,
    Qwen3_5MoeTextRotaryEmbedding,
)

from compiler.common.adapters.finegrained_fp8 import (
    configure_hf_fp8_kernel,
    validate_quantization,
)
from compiler.common.artifacts import require
from compiler.qwen35_moe.config import TEXT_DIR


_EXPERT_TENSOR = re.compile(r"^(model\.layers\.\d+\.mlp\.experts)\.\d+\.(gate|up|down)_proj\.")
_TEXT_PREFIX = "model.language_model."


def _prepared_exclusions(quantization):
    raw = quantization.get("modules_to_not_convert", ())
    require(
        isinstance(raw, (list, tuple)) and all(isinstance(name, str) and name for name in raw),
        "Invalid FP8 module exclusions",
    )
    return [
        "model." + name.removeprefix(_TEXT_PREFIX) if name.startswith(_TEXT_PREFIX) else name
        for name in raw
    ]


def _text_config(path):
    document = json.loads(Path(path).read_text())
    quantization = document.get("quantization_config")
    require(isinstance(quantization, dict), "Qwen3.5 MoE text export requires an FP8 checkpoint")
    validate_quantization(quantization)
    text = document.get("text_config")
    require(
        document.get("model_type") == "qwen3_5_moe"
        and isinstance(text, dict)
        and text.get("model_type") == "qwen3_5_moe_text",
        "Qwen3.5 MoE text export requires a qwen3_5_moe checkpoint",
    )
    config = Qwen3_5MoeTextConfig(**text)
    require(
        not config.tie_word_embeddings and config.rope_parameters["rope_type"] == "default",
        "Qwen3.5 MoE FP8 text export requires untied embeddings and default RoPE",
    )
    config.quantization_config = quantization
    config._attn_implementation = "sdpa"
    return config


def _assign_parameter(model, name, value, device, assigned):
    require(name not in assigned, f"Model parameter was assigned twice: {name}")
    destination = model.get_parameter(name)
    require(
        value.shape == destination.shape
        and value.dtype in (torch.bfloat16, torch.float32, torch.float8_e4m3fn)
        and (value.dtype == torch.float8_e4m3fn) == (destination.dtype == torch.float8_e4m3fn),
        f"FP8 checkpoint shape/dtype mismatch: {name}",
    )
    parent, _, field = name.rpartition(".")
    model.get_submodule(parent).register_parameter(
        field, torch.nn.Parameter(value.to(device=device), requires_grad=False)
    )
    assigned.add(name)


def _pack_experts(model, prefix, reader, names, device, assigned):
    experts = model.get_submodule(prefix)
    require(
        isinstance(experts, FP8Experts) and experts.has_gate and not experts.has_bias,
        f"Expected official gated FP8 experts: {prefix}",
    )
    expected = {
        f"{prefix}.{expert}.{projection}.{suffix}"
        for expert in range(experts.num_experts)
        for projection in ("gate_proj", "up_proj", "down_proj")
        for suffix in ("weight", "weight_scale_inv")
    }
    require(names == expected, f"Incomplete or split expert shard: {prefix}")
    for target, projections, suffix, allowed_dtypes in (
        ("gate_up_proj", ("gate_proj", "up_proj"), "weight", (torch.float8_e4m3fn,)),
        (
            "gate_up_proj_scale_inv",
            ("gate_proj", "up_proj"),
            "weight_scale_inv",
            (torch.bfloat16, torch.float32),
        ),
        ("down_proj", ("down_proj",), "weight", (torch.float8_e4m3fn,)),
        (
            "down_proj_scale_inv",
            ("down_proj",),
            "weight_scale_inv",
            (torch.bfloat16, torch.float32),
        ),
    ):
        shape = getattr(experts, target).shape
        rows = shape[1] // len(projections)
        packed = None
        for expert in range(experts.num_experts):
            for slot, projection in enumerate(projections):
                tensor_name = f"{prefix}.{expert}.{projection}.{suffix}"
                value = reader.get_tensor(tensor_name)
                if packed is None:
                    require(
                        value.dtype in allowed_dtypes,
                        f"Unsupported FP8 expert dtype: {tensor_name}",
                    )
                    packed = torch.empty(shape, dtype=value.dtype, device="cpu")
                destination = packed[expert, slot * rows : (slot + 1) * rows]
                require(
                    value.shape == destination.shape and value.dtype == packed.dtype,
                    f"Expert packing mismatch: {tensor_name}",
                )
                destination.copy_(value)
        _assign_parameter(model, f"{prefix}.{target}", packed, device, assigned)
        del packed


def load_model(directory=TEXT_DIR, dtype=None, *, device="cuda"):
    """Load prepared FP8 text weights into Qwen3_5MoeForCausalLM, preserving native dtypes."""
    require(dtype in (None, torch.bfloat16), "FP8 models require BF16 activations")
    directory = Path(directory)
    target_device = torch.device(device)
    require(target_device.type in ("cpu", "cuda"), "Qwen3.5 MoE loading requires CPU or CUDA")
    config = _text_config(directory / "config.json")
    skiplist = _prepared_exclusions(config.quantization_config)
    with torch.device("meta"):
        model = Qwen3_5MoeForCausalLM(config)
        replace_with_fp8_linear(
            model,
            modules_to_not_convert=skiplist,
            quantization_config=FineGrainedFP8Config(
                activation_scheme="dynamic", weight_block_size=(128, 128), dequantize=False
            ),
            pre_quantized=True,
        )
    require(config._experts_implementation == "grouped_mm", "HF default expert backend changed")

    weights_path = directory / "text.safetensors"
    require(weights_path.is_file(), f"Missing prepared text weights in {directory}")
    assigned = set()
    with safe_open(weights_path, framework="pt", device="cpu") as reader:
        expert_groups = defaultdict(set)
        ordinary = []
        for name in sorted(reader.keys()):
            match = _EXPERT_TENSOR.match(name)
            if match:
                expert_groups[match.group(1)].add(name)
            else:
                ordinary.append(name)
        for prefix, sources in sorted(expert_groups.items()):
            _pack_experts(model, prefix, reader, sources, target_device, assigned)
        for name in ordinary:
            _assign_parameter(model, name, reader.get_tensor(name), target_device, assigned)

    expected = set(dict(model.named_parameters()))
    require(assigned == expected, "FP8 checkpoint/model keys differ")

    model.generation_config = GenerationConfig.from_pretrained(directory, local_files_only=True)
    # Recreate nonpersistent meta buffers in FP32, including the RoPE frequencies.
    model.model.rotary_emb = Qwen3_5MoeTextRotaryEmbedding(model.config).to(device=target_device)
    require(
        model.lm_head.weight.data_ptr() != model.model.embed_tokens.weight.data_ptr(),
        "Qwen3.5 MoE LM head must remain untied",
    )
    require(
        all(not value.is_meta for value in (*model.parameters(), *model.buffers())),
        "Unmaterialized meta tensors remain",
    )
    if target_device.type == "cuda":
        configure_hf_fp8_kernel(grouped=True)
    return model.eval().requires_grad_(False)
