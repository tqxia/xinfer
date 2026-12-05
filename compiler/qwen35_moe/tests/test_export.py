"""Qwen3.5 MoE export frontend defaults, hooks and synthetic GPU export checks."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, call, patch

import torch
from transformers.integrations.finegrained_fp8 import (
    FP8Linear as HFFP8Linear,
)

from compiler.common.adapters.finegrained_fp8 import FP8Linear
from compiler.patches.torch_2_13.triton_access import memoize_triton_reads
from compiler.qwen35 import export as shared
from compiler.qwen35_moe import export
from compiler.qwen35_moe.tests.test_model import save_tiny_checkpoint

MODEL_ID = "Qwen/Qwen3.5-35B-A3B-FP8"


class ExportFrontend(unittest.TestCase):
    def test_defaults_select_qwen35_moe_checkpoint_output_and_triton_patch(self):
        with patch.object(shared, "export_model") as compile_model:
            export.main([])
        compile_model.assert_called_once_with(
            model_dir=Path("work/qwen35_moe/35b-a3b-fp8/text"),
            output=Path("artifacts/qwen35_moe/35b-a3b-fp8/text"),
            max_context_length=None,
            enable_inductor_optimization=False,
            model_type="qwen35_moe",
            model_loader=export.load_model,
            step_exporter=export.export_step,
            compile_context=memoize_triton_reads,
        )

    def test_overrides_reach_shared_compiler_with_qwen35_moe_identity(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = dict(model=MODEL_ID, revision="fixture")
            (root / "config.json").write_text(
                json.dumps(dict(text_config=dict(max_position_embeddings=262144)))
            )
            (root / "model_manifest.json").write_text(json.dumps(checkpoint))
            original = HFFP8Linear(128, 256, block_size=(128, 128), has_bias=False)
            model = torch.nn.Sequential(original)
            exported = Mock()

            def export_graph(adapted, kind, capacity):
                self.assertIs(adapted, model)
                self.assertIs(type(adapted[0]), FP8Linear)
                return exported

            def compile_entries(output, prepare_entry, **options):
                for kind in ("prefill", "decode"):
                    self.assertIs(prepare_entry(kind), exported)
                self.assertIs(options["metadata"](), metadata.return_value)

            entered = []

            class FakeContext:
                def __enter__(self):
                    entered.append("enter")

                def __exit__(self, *args):
                    entered.append("exit")

            with (
                patch.object(shared, "configure"),
                patch.object(export, "load_model", return_value=model) as load,
                patch.object(export, "shared_export_step", side_effect=export_graph) as step,
                patch.object(export, "memoize_triton_reads", return_value=FakeContext()),
                patch.object(shared, "install_delta"),
                patch.object(shared, "bundle_metadata", return_value={}) as metadata,
                patch.object(shared, "load_attention_ops") as attention,
                patch.object(shared, "load_deltanet_ops") as deltanet,
                patch.object(shared, "attention_library", return_value=root / "attention.so"),
                patch.object(shared, "deltanet_library", return_value=root / "deltanet.so"),
                patch.object(shared, "attention_c_shims", return_value={}),
                patch.object(shared, "deltanet_c_shims", return_value={}),
                patch.object(shared, "compile_shared", side_effect=compile_entries) as compile_pair,
                redirect_stdout(io.StringIO()),
            ):
                export.main(
                    [
                        "--model-dir",
                        str(root),
                        "--output",
                        str(root / "bundle"),
                        "--max-context-length",
                        "1024",
                    ]
                )
            load.assert_called_once_with(root)
            self.assertEqual(entered, ["enter", "exit"])
            self.assertEqual(
                step.call_args_list,
                [call(model, "prefill", 1024), call(model, "decode", 1024)],
            )
            metadata.assert_called_once_with(model, checkpoint, 1024, "qwen35_moe")
            attention.assert_called_once_with()
            deltanet.assert_called_once_with()
            options = compile_pair.call_args.kwargs
            self.assertEqual(options["identity"], dict(model="qwen3.5-moe", checkpoint=checkpoint))

    def test_invalid_capacity_is_rejected_before_loading(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "config.json").write_text(json.dumps(dict(max_position_embeddings=262144)))
            with (
                patch.object(export, "load_model") as load,
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as error,
            ):
                export.main(
                    [
                        "--model-dir",
                        str(root),
                        "--output",
                        str(root / "bundle"),
                        "--max-context-length",
                        "511",
                    ]
                )
            self.assertEqual(error.exception.code, 2)
            load.assert_not_called()


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class SyntheticExport(unittest.TestCase):
    @torch.inference_mode()
    def test_synthetic_moe_exports_and_compiles_shared_bundle_with_dynamic_batches(self):
        from compiler.common.artifacts import MODEL_MANIFEST_NAME
        from compiler.common.metadata import read_package_metadata
        from compiler.common.weights import SharedWeights
        from compiler.qwen35.model import zero_state

        torch.manual_seed(35)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            ckpt = root / "text"
            ckpt.mkdir()
            save_tiny_checkpoint(ckpt, layers=2)
            (ckpt / "tokenizer.json").write_text("{}")
            (ckpt / "tokenizer_config.json").write_text("{}")
            (ckpt / MODEL_MANIFEST_NAME).write_text(
                json.dumps(dict(model=MODEL_ID, revision="synthetic-fixture"))
            )
            bundle = root / "bundle"
            export.main(
                [
                    "--model-dir",
                    str(ckpt),
                    "--output",
                    str(bundle),
                    "--max-context-length",
                    "512",
                ]
            )
            meta = read_package_metadata(bundle, model_type="qwen35_moe")
            pool = SharedWeights(bundle, meta["shared_weights"])
            dtypes = {s["dtype"] for s in pool.manifest["storages"].values()}
            self.assertTrue({"float8_e4m3fn", "bfloat16", "float32"} <= dtypes)
            prefill = pool.load("prefill")
            decode = pool.load("decode")
            loaded = export.load_model(ckpt, device="cuda")
            for batch in (1, 2, 4):
                state = zero_state(loaded.config, 512, batch_size=batch)
                ids = torch.randint(0, 256, (batch, 4), device="cuda")
                pos = torch.arange(4, device="cuda").expand(batch, -1).contiguous()
                kv_lens = torch.full((batch,), 4, dtype=torch.int32)
                q_lens = torch.full((batch,), 4, dtype=torch.int32)
                out_p = prefill(ids, pos, *state, kv_lens, q_lens)
                self.assertEqual(out_p.shape, (batch, 256))
                self.assertTrue(torch.isfinite(out_p).all())
                next_ids = torch.randint(0, 256, (batch, 1), device="cuda")
                next_pos = torch.full((batch, 1), 4, device="cuda")
                out_d = decode(
                    next_ids,
                    next_pos,
                    *state,
                    torch.full((batch,), 5, dtype=torch.int32),
                    torch.full((batch,), 1, dtype=torch.int32),
                )
                self.assertEqual(out_d.shape, (batch, 256))
                self.assertTrue(torch.isfinite(out_d).all())


if __name__ == "__main__":
    unittest.main()
