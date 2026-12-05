"""Qwen3.5 MoE benchmark defaults and FP8 worker routing by package model type."""

import unittest
from unittest.mock import patch, sentinel

from compiler.common.artifacts import default_build_dir
from compiler.common.tests.test_metadata import bundle_metadata
from compiler.qwen35_moe.config import TEXT_DIR
from tools.benchmark import cli, qwen35_moe

MODEL_ID = "Qwen/Qwen3.5-35B-A3B-FP8"


class Frontend(unittest.TestCase):
    def test_worker_selects_qwen35_moe_original_hf_loader_by_model_type(self):
        with (
            patch("compiler.qwen35_moe.model.load_model") as load,
            patch("compiler.qwen35.config.configure"),
            patch.object(qwen35_moe, "hf_eager_loader", return_value=sentinel.loader) as wrapper,
            patch.object(cli, "eager_worker") as worker,
        ):
            cli.main(
                [
                    "worker",
                    "--model-type",
                    "qwen35_moe",
                    "--model-dir",
                    "checkpoint",
                    "--workload",
                    "workload.json",
                    "--output",
                    "result.json",
                ]
            )
        wrapper.assert_called_once_with(load)
        load.assert_not_called()
        self.assertIs(worker.call_args.args[1], sentinel.loader)
        self.assertEqual(worker.call_args.args[0].model_type, "qwen35_moe")

    def test_controller_uses_qwen35_moe_defaults(self):
        metadata = bundle_metadata("qwen35_moe")
        metadata["checkpoint"]["model"] = MODEL_ID
        args = cli.build_parser().parse_args(["run", "--packages", "bundle", "--output", "output"])
        with (
            patch.object(cli, "read_package_metadata", return_value=metadata),
            patch.object(cli, "run_benchmark", return_value=sentinel.report) as run,
            patch.object(qwen35_moe, "prepare_tokens", return_value=sentinel.tokens) as tokens,
        ):
            self.assertIs(cli.run(args), sentinel.report)
            self.assertIs(run.call_args.kwargs["prepare_tokens"](), sentinel.tokens)
        self.assertIs(cli.model_hooks("qwen35_moe"), qwen35_moe)
        tokens.assert_called_once_with(TEXT_DIR)
        self.assertEqual(args.model_dir, TEXT_DIR)
        self.assertEqual(args.native, default_build_dir() / "xinfer_benchmark")
        self.assertEqual(run.call_args.kwargs["model_type"], "qwen35_moe")


if __name__ == "__main__":
    unittest.main()
