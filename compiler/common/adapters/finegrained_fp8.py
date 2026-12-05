"""Fine-grained FP8 checkpoint loading and export adapters for HF linear and MoE modules."""

import os

import torch
from safetensors import safe_open
from transformers.integrations import finegrained_fp8 as hf_fp8

from compiler.common.artifacts import require
from compiler.common.kernels.gemm.finegrained_fp8 import (
    _weight,
    experts,
    linear,
    load_fp8_kernels,
)


def validate_quantization(config):
    require(
        config.get("quant_method") == "fp8"
        and config.get("fmt") in (None, "e4m3")
        and config.get("activation_scheme") == "dynamic"
        and config.get("weight_block_size") == [128, 128]
        and config.get("weight_per_tensor") in (None, False)
        and config.get("act_per_tensor") in (None, False)
        and config.get("dequantize") in (None, False),
        "Expected dynamic E4M3 FP8 with 128x128 weight blocks",
    )


def configure_hf_fp8_kernel(*, grouped=False):
    """Pin HF eager to kernels-community/finegrained-fp8 v4 without DeepGEMM."""
    os.environ["TRANSFORMERS_DISABLE_DEEPGEMM_LINEAR"] = "1"
    kernel = load_fp8_kernels(grouped=grouped)
    resolver = hf_fp8.lazy_load_kernel
    hf_fp8.lazy_load_kernel = lambda name: kernel if name == "finegrained-fp8" else resolver(name)
    try:
        loaded = hf_fp8.load_finegrained_fp8_kernel()
        require(loaded.matmul is kernel.matmul_2d, "HF already loaded a different FP8 kernel build")
        if grouped:
            require(
                loaded.grouped_matmul is kernel.matmul_grouped,
                "HF already loaded a different FP8 grouped kernel build",
            )
    finally:
        hf_fp8.lazy_load_kernel = resolver
    return loaded


def load_weights(model, path):
    """Assign prepared tensors directly to CUDA, preserving FP8, BF16 and FP32 dtypes."""
    with safe_open(path, framework="pt", device="cpu") as reader:
        names = set(reader.keys())
        for name in sorted(names):
            if not name.endswith(".weight_scale_inv"):
                continue
            module_name = name.removesuffix(".weight_scale_inv")
            original = model.get_submodule(module_name)
            require(
                type(original) is torch.nn.Linear and original.bias is None,
                f"Expected a bias-free FP8 projection: {module_name}",
            )
            with torch.device("meta"):
                replacement = hf_fp8.FP8Linear(
                    original.in_features,
                    original.out_features,
                    block_size=(128, 128),
                    activation_scheme="dynamic",
                    has_bias=False,
                )
            model.set_submodule(module_name, replacement)
        expected = model.state_dict()
        require(names == set(expected), "FP8 checkpoint/model keys differ")
        for name in sorted(names):
            value = reader.get_tensor(name)
            require(
                value.shape == expected[name].shape
                and value.dtype in (torch.bfloat16, torch.float32, torch.float8_e4m3fn)
                and (value.dtype == torch.float8_e4m3fn)
                == (expected[name].dtype == torch.float8_e4m3fn),
                f"FP8 checkpoint shape/dtype mismatch: {name}",
            )
            parent, _, field = name.rpartition(".")
            model.get_submodule(parent).register_parameter(
                field, torch.nn.Parameter(value.to("cuda"), requires_grad=False)
            )

    configure_hf_fp8_kernel()


class FP8Linear(torch.nn.Module):
    def __init__(self, original):
        super().__init__()
        self.weight = original.weight
        self.weight_scale_inv = original.weight_scale_inv

    def forward(self, x):
        return linear(x.contiguous(), self.weight, self.weight_scale_inv)


class FP8Experts(torch.nn.Module):
    def __init__(self, original):
        super().__init__()
        require(type(original) is hf_fp8.FP8Experts, "Expected official HF FP8Experts module")
        require(
            tuple(original.block_size or ()) == (128, 128)
            and original.activation_scheme == "dynamic"
            and not original.has_bias,
            "FP8 expert adapters require bias-free dynamic 128x128 block quantization",
        )
        require(
            original.has_gate
            and original.config.hidden_act == "silu"
            and original.swiglu_alpha is None
            and original.limit is None
            and not getattr(original, "is_transposed", False)
            and getattr(original, "is_concatenated", True)
            and not getattr(original, "_is_expert_parallel", False),
            "FP8 experts require local concatenated SiLU gate/up weights without clipping",
        )
        _weight(original.gate_up_proj, original.gate_up_proj_scale_inv, 3)
        _weight(original.down_proj, original.down_proj_scale_inv, 3)
        require(
            original.gate_up_proj.shape
            == (original.num_experts, 2 * original.intermediate_dim, original.hidden_dim)
            and original.down_proj.shape
            == (original.num_experts, original.hidden_dim, original.intermediate_dim),
            "HF expert geometry differs from its quantized weights",
        )
        self.gate_up_proj = original.gate_up_proj
        self.gate_up_proj_scale_inv = original.gate_up_proj_scale_inv
        self.down_proj = original.down_proj
        self.down_proj_scale_inv = original.down_proj_scale_inv

    def forward(self, hidden_states, top_k_index, top_k_weights):
        return experts(
            hidden_states.contiguous(),
            top_k_index,
            top_k_weights,
            self.gate_up_proj,
            self.gate_up_proj_scale_inv,
            self.down_proj,
            self.down_proj_scale_inv,
        )


def install_fp8(model):
    """Reuse HF parameters with symbolic-shape Triton FP8 linear and expert projections."""
    counts = dict(linear=0, experts=0)
    for name, module in list(model.named_modules()):
        if type(module) is hf_fp8.FP8Linear:
            model.set_submodule(name, FP8Linear(module))
            counts["linear"] += 1
        elif type(module) is hf_fp8.FP8Experts:
            model.set_submodule(name, FP8Experts(module))
            counts["experts"] += 1
    return counts
