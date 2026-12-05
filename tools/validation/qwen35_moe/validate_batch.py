"""Validate Qwen3.5 MoE batches through FP8 HF, packed eager, AOTI and native."""

from tools.validation.qwen35 import validate_batch as shared


def main(argv=None):
    shared.main(argv, description=__doc__, expected_model_type="qwen35_moe")


if __name__ == "__main__":
    main()
