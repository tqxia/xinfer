"""Validate dynamic Qwen3.5 batches through BF16 HF, packed eager, AOTI and C++."""

import argparse
from importlib import import_module
from pathlib import Path

import torch

from compiler.common.adapters.gated_delta_net import install_delta
from compiler.common.artifacts import default_build_dir, read_json, require
from compiler.common.metadata import is_kv_state, read_package_metadata
from compiler.qwen35.config import configure
from tools.packages import validate_model_metadata, validate_shared_weights
from tools.prepare.common import load_tokenizer
from tools.validation.common.batch import (
    case_groups,
    run_batch_waves,
    validate_native,
    validate_python_stages,
)
from tools.validation.common.operators import (
    load_packaged_attention_ops,
    load_packaged_deltanet_ops,
)
from tools.validation.common.runner import ExplicitRuntime, load_aoti_runtime
from tools.validation.qwen35.model import HFStage


def delta_cases(prompts):
    """Exercise varied GDN lengths, carried state and the step-2 numerical fixture."""
    cases = [
        dict(
            name="prompt_prefix_teacher",
            batch_steps=[prompts] + [[[row[index]] for row in prompts] for index in range(3)],
        )
    ]
    for length in (97, 98):
        rows = [(row * (length // len(row) + 1))[: length - i % 2] for i, row in enumerate(prompts)]
        cases.append(
            dict(name=f"delta_{length}", batch_steps=[rows, [[row[0]] for row in prompts], rows])
        )
    for case in cases:
        case["state_steps"] = [len(case["batch_steps"]) - 1]
    return cases


def collect_hf(factory, steps):
    runtimes = [factory() for _ in range(max(map(len, steps)))]
    try:
        for runtime in runtimes:
            runtime.reset()
        logits = []
        for rows in steps:
            scores = [
                runtime.step(tokens).cpu()
                if tokens
                else torch.zeros((1, runtime.vocab_size), dtype=torch.bfloat16)
                for runtime, tokens in zip(runtimes, rows)
            ]
            require(all(torch.isfinite(score).all() for score in scores), "Nonfinite HF logits")
            logits.append(torch.cat(scores))
        states = [runtime.state for runtime in runtimes]
        state = [
            (values[index][:, :, : runtime.position] if is_kv_state(spec) else values[index]).cpu()
            for index, spec in enumerate(runtimes[0].specs)
            for runtime, values in zip(runtimes, states)
        ]
        return logits, state
    finally:
        for runtime in runtimes:
            if hasattr(runtime, "close"):
                runtime.close()


@torch.inference_mode()
def validate_python(args, meta, *, selected_groups=None):
    configure()
    load_packaged_attention_ops(args.packages)
    load_packaged_deltanet_ops(args.packages)
    groups = case_groups(load_tokenizer(args.model_dir), meta["cache_length"])
    if selected_groups is not None:
        groups = {name: groups[name] for name in selected_groups if name in groups}
    for name, (_, cases) in groups.items():
        if name != "transitions":
            cases.extend(delta_cases(cases[0]["batch_steps"][0]))
    model_type = meta["model_type"]
    load_model = import_module(f"compiler.{model_type}.model").load_model
    export_step = import_module(f"compiler.{model_type}.export").export_step

    def load_reference():
        hf = load_model(args.model_dir)
        specs = [dict(spec, shape=[1, *spec["shape"][1:]]) for spec in meta["state"]]

        def factory():
            return HFStage(hf, specs, meta["cache_length"])

        return factory

    def load_eager():
        adapted = load_model(args.model_dir)
        install_delta(adapted)
        functions = {
            kind: export_step(adapted, kind, meta["cache_length"]).module()
            for kind in ("prefill", "decode")
        }
        return ExplicitRuntime(
            functions,
            meta["state"],
            meta["vocab_size"],
            meta["cache_length"],
            logits_only=True,
            owner=adapted,
            require_write=True,
        )

    def load_aoti():
        return load_aoti_runtime(args.packages, model_type=model_type, specs=meta["state"])

    return validate_python_stages(
        args,
        groups,
        meta,
        load_reference=load_reference,
        collect_reference=collect_hf,
        load_eager=load_eager,
        load_aoti=load_aoti,
    )


def validate(args, *, expected_model_type=None):
    require(__debug__, "Validation requires assertions enabled")
    require(
        not args.output.exists() and not args.output.is_symlink(),
        "Use a fresh validation output directory",
    )
    meta = read_package_metadata(args.packages)
    allowed = (expected_model_type,) if expected_model_type else ("qwen35", "qwen35_moe", "qwen38")
    require(meta["model_type"] in allowed, "Unsupported model type")
    validate_model_metadata(meta)
    validate_shared_weights(args.packages, meta)
    args.native = args.native or default_build_dir() / "xinfer_validate"
    require(
        meta["checkpoint"] == read_json(args.model_dir / "model_manifest.json"),
        "Checkpoint manifest differs",
    )
    (args.output / "expected").mkdir(parents=True)
    torch.set_num_threads(1)
    return run_batch_waves(args, meta, validate_python, validate_native)


def main(argv=None, *, description=__doc__, expected_model_type=None):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--packages", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--native", type=Path)
    args = parser.parse_args(argv)
    results = validate(args, expected_model_type=expected_model_type)
    raise SystemExit(any(item["required_failures"] for item in results.values()))


if __name__ == "__main__":
    main()
