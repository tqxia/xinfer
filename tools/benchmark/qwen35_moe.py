"""Qwen3.5 MoE checkpoint defaults and original FP8 HF benchmark loading."""

from tools.benchmark.common import hf_eager_loader
from tools.benchmark.qwen35 import prepare_tokens as prepare_tokens
from tools.prepare.qwen35_moe import default_model_dir as prepared_model_dir


def default_model_dir(metadata):
    return prepared_model_dir(metadata["checkpoint"]["model"])


def eager_loader():
    from compiler.qwen35.config import configure
    from compiler.qwen35_moe.model import load_model

    configure()
    return hf_eager_loader(load_model)
