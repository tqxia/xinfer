"""Validate the native text runtime against Python AOTI; HF numerical acceptance is separate."""

import argparse
import copy
import gc
import json
from pathlib import Path
import subprocess

from safetensors.torch import save_file
import torch
from transformers import AutoTokenizer

from compiler.qwen35.config import ARTIFACT_DIR, TEXT_DIR, configure
from compiler.common.artifacts import MODEL_MANIFEST_NAME, default_build_dir, require, sha256
from compiler.common.metadata import METADATA_FILE, read_package_metadata
from tools.packages import validate_qwen35_metadata as validate_model_metadata
from tools.packages import validate_shared_weights
from tools.common import native_environment, prompt_chunks, run
from tools.prepare.common import encode_prompt
from tools.validation.qwen35.common import fixtures
from tools.validation.common.prompts import chat_prompts
from tools.validation.common.runner import greedy, load_aoti_runtime, run_stage
from tools.validation.common.native import run_native
from tools.validation.common.chain import Policy, compare_traces, new_report
from tools.validation.common.context import capture_long_state, long_context_cases
from tools.validation.common.validation import compare_file


def reject_inputs(args, env, metadata, directory):
    capacity = metadata["cache_length"]
    cases = [
        ("empty", "", "1", f"Expected 1..{capacity}"),
        ("oversized", "42 " * (capacity + 1), "1", f"Expected 1..{capacity}"),
        ("negative_id", "-1", "1", "Token ID out of range"),
        ("large_id", str(metadata["vocab_size"]), "1", "Token ID out of range"),
        ("not_integer", "42junk", "1", "Invalid integer"),
        ("zero_budget", "42", "0", "Generation budget"),
        ("negative_budget", "42", "-1", "Generation budget"),
        ("overflow_budget", "42", str(capacity), "Generation budget"),
        ("malformed_budget", "42", "2junk", "Invalid integer"),
    ]
    passed = []
    for name, text, limit, error in cases:
        prompt, output = directory / f"{name}.ids", directory / f"{name}.out"
        prompt.write_text(text)
        run(
            [args.cli, args.packages, prompt, output, "--max-output-tokens", limit],
            env,
            directory / f"{name}.log",
            success=False,
            error=error,
        )
        assert not output.exists()
        passed.append(name)
    for name, flag in (
        ("retired_prompt_limit", "--max-prompt-length"),
        ("retired_output_limit", "--max-new-tokens"),
    ):
        prompt, output = directory / f"{name}.ids", directory / f"{name}.out"
        prompt.write_text("42\n")
        run(
            [args.cli, args.packages, prompt, output, flag, "1"],
            env,
            directory / f"{name}.log",
            success=False,
            error="Unknown option",
        )
        assert not output.exists()
        passed.append(name)
    prompt = directory / "valid.ids"
    prompt.write_text("42\n")
    run(
        [args.cli, args.packages, prompt, prompt],
        env,
        directory / "overwrite.log",
        success=False,
        error="Output already exists",
    )
    assert prompt.read_text() == "42\n"
    passed.append("overwrite")
    return passed, prompt


def metadata_mutations():
    mutations = [
        (
            "missing_model_type",
            lambda m: m.pop("model_type"),
            "Unsupported model type",
        ),
        (
            "unknown_model_type",
            lambda m: m.update(model_type="unknown"),
            "Unsupported model type",
        ),
        (
            "invalid_checkpoint",
            lambda m: m["checkpoint"].pop("model"),
            "Unsupported package metadata: checkpoint",
        ),
        (
            "legacy_eager_numerics",
            lambda m: m.update(eager_numerics=True),
            "Unsupported package metadata: eager_numerics",
        ),
        (
            "torch_version",
            lambda m: m.update(torch_version="0.0.0"),
            "Torch version mismatch",
        ),
        (
            "state_dtype",
            lambda m: m["state"][0].update(dtype="float32"),
            "Unsupported package metadata: state",
        ),
        (
            "state_legacy_update",
            lambda m: m["state"][0].update(update="inplace"),
            "Unsupported package metadata: state",
        ),
        (
            "state_order",
            lambda m: m["state"].reverse(),
            "Invalid state order or dtype",
        ),
        (
            "gpu_arch",
            lambda m: m.update(cuda_compute_capability=[99, 0]),
            "GPU architecture mismatch",
        ),
        (
            "max_prefill_tokens",
            lambda m: m.update(max_prefill_tokens=513),
            "Unsupported package metadata: max_prefill_tokens",
        ),
        (
            "missing_shared_weights",
            lambda m: m.pop("shared_weights"),
            "Unsupported package metadata: shared_weights",
        ),
        (
            "wrong_archive_checksum",
            lambda m: m["shared_weights"].update(sha256="0" * 64),
            "Shared weights archive checksum mismatch",
        ),
        (
            "wrong_prefill_checksum",
            lambda m: m["entries"]["prefill"].update(sha256="0" * 64),
            "Package checksum mismatch: prefill",
        ),
        (
            "wrong_decode_size",
            lambda m: m["entries"]["decode"].update(bytes=1),
            "Package file size mismatch",
        ),
        (
            "missing_tokenizer_metadata",
            lambda m: m.pop("tokenizer"),
            "Unsupported package metadata: tokenizer",
        ),
        (
            "wrong_tokenizer_checksum",
            lambda m: m["tokenizer"]["tokenizer.json"].update(sha256="0" * 64),
            "Tokenizer checksum mismatch: tokenizer.json",
        ),
    ]
    for field in (
        "entry_point",
        "token_range",
        "export_options",
        "tf32",
        "triton_enable_fp_fusion",
        "inductor_configs",
        "package_bytes",
        "package_sha256",
        "model_specific",
        "batch_size",
        "dtype",
        "input_mutation",
        "attention_backend",
        "custom_attention",
        "cache_input",
        "kv_extent",
    ):
        mutations.append(
            (
                "legacy_" + field,
                lambda m, field=field: m.update({field: False}),
                "Unsupported package metadata: " + field,
            )
        )
    return mutations


def reject_metadata(args, env, metadata, directory, prompt):
    passed = []
    for name, mutate, error in metadata_mutations():
        packages = directory / name
        packages.mkdir()
        modified = copy.deepcopy(metadata)
        mutate(modified)
        (packages / METADATA_FILE).write_text(json.dumps(modified))
        for kind in ("prefill", "decode"):
            (packages / f"{kind}.pt2").symlink_to((args.packages / f"{kind}.pt2").resolve())
        for tok_name in metadata.get("tokenizer", {}):
            source = args.packages / tok_name
            if source.is_file():
                (packages / tok_name).symlink_to(source.resolve())
        (packages / "weights.safetensors").symlink_to(
            (args.packages / "weights.safetensors").resolve()
        )
        output = packages / "generated.ids"
        run(
            [args.cli, packages, prompt, output],
            env,
            directory / f"{name}.log",
            success=False,
            error=error,
        )
        assert not output.exists()
        passed.append(name)
    return passed


def reject_archives(args, env, metadata, directory, prompt):
    passed = []
    for name, error in (
        ("missing_weights_archive", "Shared weights archive is missing"),
        ("corrupt_weights_archive", "Shared weights archive checksum mismatch"),
        ("missing_embedded_weights_metadata", "Shared weights archive metadata is invalid"),
    ):
        packages = directory / name
        packages.mkdir()
        modified = copy.deepcopy(metadata)
        if name == "corrupt_weights_archive":
            (packages / "weights.safetensors").write_bytes(b"corrupt shared weights\n")
        elif name == "missing_embedded_weights_metadata":
            archive = packages / "weights.safetensors"
            save_file({}, str(archive))
            modified["shared_weights"].update(bytes=archive.stat().st_size, sha256=sha256(archive))
        (packages / METADATA_FILE).write_text(json.dumps(modified))
        for kind in ("prefill", "decode"):
            (packages / f"{kind}.pt2").symlink_to((args.packages / f"{kind}.pt2").resolve())
        for tok_name in metadata.get("tokenizer", {}):
            source = args.packages / tok_name
            if source.is_file():
                (packages / tok_name).symlink_to(source.resolve())
        output = packages / "generated.ids"
        run(
            [args.cli, packages, prompt, output],
            env,
            directory / f"{name}.log",
            success=False,
            error=error,
        )
        assert not output.exists()
        passed.append(name)
    return passed


def reject_invalid(args, env, metadata):
    metadata = copy.deepcopy(metadata)
    directory = args.output / "rejections"
    directory.mkdir()
    passed, prompt = reject_inputs(args, env, metadata, directory)
    passed.extend(reject_metadata(args, env, metadata, directory, prompt))
    passed.extend(reject_archives(args, env, metadata, directory, prompt))
    return passed


def build_parser(*, model_dir=TEXT_DIR, artifact_dir=ARTIFACT_DIR, description=__doc__):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--model-dir", type=Path, default=model_dir)
    parser.add_argument("--packages", type=Path, default=artifact_dir / "text")
    parser.add_argument("--binary", type=Path, default=default_build_dir() / "xinfer_validate")
    parser.add_argument("--cli", type=Path, default=default_build_dir() / "xinfer_aoti")
    parser.add_argument("--output", type=Path, default=artifact_dir / "runtime-validation")
    return parser


def preflight(args, *, expected_model_type=None):
    metadata = read_package_metadata(args.packages)
    allowed = (expected_model_type,) if expected_model_type else ("qwen35", "qwen35_moe", "qwen38")
    require(metadata["model_type"] in allowed, "Unsupported model type")
    validate_model_metadata(metadata)
    validate_shared_weights(args.packages, metadata)
    configure()
    for kind, entry in metadata["entries"].items():
        assert entry["sha256"] == sha256(args.packages / f"{kind}.pt2")
    assert metadata["checkpoint"] == json.loads((args.model_dir / MODEL_MANIFEST_NAME).read_text())
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    return metadata, tokenizer


def runtime_cases(tokenizer, metadata):
    capacity = metadata["cache_length"]
    cases = [case for case in fixtures(tokenizer) if sum(map(len, case["steps"])) <= capacity]
    seed = cases[1]["steps"][0]
    for length in (2, 63, 65, 96, 97, 98, 129, 511):
        prompt = (seed * (length // len(seed) + 1))[:length]
        if length + 1 <= capacity:
            cases.append(dict(name=f"dispatch_{length}", steps=[prompt, [42]]))
    maximum = metadata["max_prefill_tokens"]
    stream = (seed * (capacity // len(seed) + 1))[:capacity]
    cases.append(
        dict(
            name="context_end",
            steps=(
                [stream[:512], stream[512:960], stream[960:1023], stream[1023:]]
                if capacity == 1024
                else prompt_chunks(stream[:-1], maximum) + [stream[-1:]]
            ),
            check_overflow=True,
            long_context=capacity > 1024,
        )
    )
    cases.extend(long_context_cases(seed, capacity, maximum))
    if capacity >= 8196:
        cases.append(dict(name="long_prompt_8193_generate", prompt=stream[:8193], limit=3))
    for prompt in chat_prompts():
        cases.append(
            dict(
                name=prompt["name"],
                prompt=encode_prompt(tokenizer, prompt["text"]),
                text=prompt["text"],
                limit=24,
            )
        )
    capital = next(c for c in cases if c["name"] == "capital")
    cases += [dict(capital, name="capital_repeat"), dict(capital, name="limit_one", limit=1)]
    eos = metadata["eos_token_ids"]
    for case in list(cases):
        if case["name"] in ("long_prompt_513", "long_prompt_8191", "long_prompt_8192"):
            prompt = [token for chunk in case["steps"][:-2] for token in chunk]
            cases.append(dict(name=case["name"] + "_generate", prompt=prompt, limit=3))
        if case["name"] == "capital_repeat":
            case["same_as"] = "capital"
        if case["name"] == "repeat":
            case["same_as"] = "prefill_decode"
        if case["name"] == "mixed_dispatch_repeat":
            case["same_as"] = "mixed_dispatch"
    teacher = [case for case in cases if "steps" in case]
    chats = [case for case in cases if "prompt" in case]
    return teacher, chats, capital, eos


def capture_runtime_state(case, step):
    return capture_long_state(case, step) if case.get("long_context") else True


def run_python_reference(args, metadata, teacher, chats, capital, eos):
    runtime = load_aoti_runtime(
        args.packages,
        model_type=metadata["model_type"],
        specs=metadata["state"],
    )
    print("Python AOTI reference", flush=True)
    try:
        expected = run_stage(
            runtime,
            teacher,
            chats,
            metadata["state"],
            capture_runtime_state,
            eos,
            state_directory=args.output / "python_aoti",
        )
        capital_result = expected.greedy["capital"]
        forced = dict(capital, name="forced_eos", eos=[capital_result["ids"][0]])
        chats.append(forced)
        expected.greedy["forced_eos"] = greedy(
            runtime, forced["prompt"], forced["limit"], forced["eos"]
        )
    finally:
        runtime.close()
        del runtime
        gc.collect()
        torch.cuda.empty_cache()
    return expected, capital_result


def check_native_parity(args, metadata, teacher, chats, keys, capital, expected):
    print("Fresh native process", flush=True)
    actual, execution = run_native(
        args.binary, args.packages, args.output, teacher, chats, metadata, state_keys=keys
    )
    report = new_report(metadata["model_type"], metadata)
    compare_traces(
        report,
        "cpp_aoti",
        "python_aoti",
        actual,
        expected,
        metadata["state"],
        Policy(),
        exact=True,
        state_keys=keys,
        greedy_state_names={case["name"] for case in chats},
    )
    # Forced-EOS must stop without feeding the generated token back.
    forced_actual = actual.greedy["forced_eos"]
    assert forced_actual["position"] == len(capital["prompt"])
    report.update(
        comparison="C++ vs Python AOTI",
        hf_numerical_acceptance="evaluated separately by tools.validation.validate",
        cases=execution["cases"],
        native_execution=execution,
        teacher_tensors=len(expected.logits)
        + sum(len(state) for state in expected.states.values()),
        greedy_logit_rows=sum(len(value["rows"]) for value in expected.greedy.values()),
        greedy_state_tensors=sum(len(value["state"]) for value in expected.greedy.values()),
        binary_sha256={p.name: sha256(p) for p in (args.binary, args.cli)},
        state_snapshot_policy=(
            "complete non-KV state and populated KV prefix; future fill checked separately"
        ),
    )
    assert not report["failures"], report["failures"]
    return report


def check_cli(args, env, capital, capital_result):
    prompt_path, ids_path, trace_path = [
        args.output / name for name in ("prompt.ids", "generated.ids", "cli.f32")
    ]
    prompt_path.write_text(" ".join(map(str, capital["prompt"])) + "\n")
    run(
        [
            args.cli.resolve(),
            args.packages.resolve(),
            prompt_path.resolve(),
            ids_path.resolve(),
            "--max-output-tokens",
            capital["limit"],
            "--trace",
            trace_path.resolve(),
        ],
        env,
        args.output / "cli.log",
    )
    assert [int(value) for value in ids_path.read_text().split()] == capital_result["ids"]
    compare_file(trace_path, capital_result["rows"])
    for binary in (args.binary, args.cli):
        linked = subprocess.check_output(["ldd", str(binary.resolve())], env=env, text=True)
        (args.output / f"{binary.name}.ldd").write_text(linked)
        assert "libpython" not in linked and "libtorch_python" not in linked


def write_report(output, report):
    report.update(
        passed=True,
        native_bitwise=True,
        native_runtime_passed=True,
        no_python_library=True,
        repeated_requests_bitwise=True,
        cli_bitwise=True,
        dispatch_counts_checked=True,
    )
    (output / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "native_runtime_passed",
                    "teacher_tensors",
                    "greedy_logit_rows",
                    "greedy_state_tensors",
                    "hf_numerical_acceptance",
                )
            },
            indent=2,
        )
    )


@torch.inference_mode()
def validate_runtime(args, *, expected_model_type=None):
    """Check native parity, CLI deployment and rejection contracts in order."""
    require(
        not args.output.exists() and not args.output.is_symlink(),
        "Use a fresh validation output directory",
    )
    metadata, tokenizer = preflight(args, expected_model_type=expected_model_type)
    args.output.mkdir(parents=True, exist_ok=False)
    teacher, chats, capital, eos = runtime_cases(tokenizer, metadata)
    keys = {
        (case["name"], step)
        for case in teacher
        for step in range(len(case["steps"]))
        if capture_runtime_state(case, step)
    }
    expected, capital_result = run_python_reference(args, metadata, teacher, chats, capital, eos)
    env = native_environment()
    report = check_native_parity(args, metadata, teacher, chats, keys, capital, expected)
    check_cli(args, env, capital, capital_result)
    print("Input/package rejection checks", flush=True)
    report["rejections"] = reject_invalid(args, env, metadata)
    write_report(args.output, report)
    return report


def main(argv=None, *, expected_model_type=None, **defaults):
    args = build_parser(**defaults).parse_args(argv)
    validate_runtime(args, expected_model_type=expected_model_type)


if __name__ == "__main__":
    main()
