"""Qwen3.5 MoE FP8 preparation through the shared extraction and verification pipeline."""

from tools.prepare import qwen35_moe
from tools.prepare.tests import test_qwen35


class PreparedCheckpoint(test_qwen35.PreparedCheckpoint):
    frontend = qwen35_moe
    model_id = "Qwen/Qwen3.5-35B-A3B-FP8"
