"""Qwen3.5 MoE frontend hooks, FP8 references and shared-ABI validation routing."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch, sentinel

import torch

from compiler.common.artifacts import MODEL_MANIFEST_NAME, default_build_dir
from compiler.common.tests.test_metadata import bundle_metadata
from compiler.qwen35_moe.config import ARTIFACT_DIR, TEXT_DIR
from tools.validation import validate
from tools.validation.qwen35 import model as shared, validate_batch as shared_batch
from tools.validation.qwen35 import validate_runtime as shared_runtime
from tools.validation.qwen35_moe import model, validate_batch, validate_runtime

MODEL_ID = "Qwen/Qwen3.5-35B-A3B-FP8"


class Frontend(unittest.TestCase):
    def test_suite_uses_fp8_moe_loader_exporter_and_reference_protocol(self):
        meta = bundle_metadata("qwen35_moe")
        manifest = dict(model=MODEL_ID, revision="fixture")
        meta["torch_version"] = torch.__version__
        meta["checkpoint"] = manifest
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / MODEL_MANIFEST_NAME).write_text(json.dumps(manifest))
            with (
                patch.object(shared, "configure"),
                patch.object(shared.AutoTokenizer, "from_pretrained"),
            ):
                suite = model.Suite(root, meta)
        self.assertEqual(suite.model_type, "qwen35_moe")
        self.assertIs(suite.model_loader, model.load_model)
        self.assertIs(suite.step_exporter, model.export_step)
        self.assertEqual(suite.reference_protocol["weight_dtype"], "float8_e4m3fn")
        self.assertEqual(suite.reference_protocol["kernel_version"], 4)
        self.assertEqual(model.default_model_dir(meta), TEXT_DIR)

    def test_numerical_entry_point_selects_qwen35_moe_from_package_type(self):
        meta = bundle_metadata("qwen35_moe")
        meta["checkpoint"]["model"] = MODEL_ID
        with TemporaryDirectory() as temporary:
            build = Path(temporary)
            binary = build / "xinfer_validate"
            binary.touch()
            with (
                patch.object(validate, "read_package_metadata", return_value=meta),
                patch.object(validate, "default_build_dir", return_value=build),
                patch("tools.packages.validate_shared_weights"),
                patch("tools.validation.common.operators.load_packaged_attention_ops"),
                patch("tools.validation.common.operators.load_packaged_deltanet_ops") as delta_ops,
                patch.object(model, "Suite", return_value=sentinel.suite) as suite,
            ):
                actual, metadata, native = validate.prepare_validation(Path("bundle"), None, None)
            self.assertIs(actual, sentinel.suite)
            self.assertIs(metadata, meta)
            self.assertEqual(native, binary)
            delta_ops.assert_called_once_with(Path("bundle"))
            suite.assert_called_once_with(TEXT_DIR, meta)

    def test_suite_and_runtime_wrappers_enforce_qwen35_moe_model_type(self):
        for package_type in ("qwen3", "qwen35", "qwen38"):
            with (
                self.subTest(package_type=package_type),
                patch.object(shared, "configure") as configure,
                self.assertRaisesRegex(ValueError, "Unsupported model type"),
            ):
                model.Suite(Path("unused"), bundle_metadata(package_type))
            configure.assert_not_called()

        with patch.object(shared_runtime, "validate_runtime") as run:
            validate_runtime.main([])
            args = run.call_args.args[0]
            self.assertEqual(run.call_args.kwargs, dict(expected_model_type="qwen35_moe"))
            self.assertEqual(args.model_dir, TEXT_DIR)
            self.assertEqual(args.packages, ARTIFACT_DIR / "text")
            self.assertEqual(args.binary, default_build_dir() / "xinfer_validate")
            self.assertEqual(args.cli, default_build_dir() / "xinfer_aoti")

        with patch.object(shared_batch, "main") as run_batch:
            validate_batch.main(["--packages", "p", "--model-dir", "m", "--output", "o"])
            self.assertEqual(run_batch.call_args.kwargs["expected_model_type"], "qwen35_moe")


if __name__ == "__main__":
    unittest.main()
