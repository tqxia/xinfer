"""AOT-compile Qwen3.5-35B-A3B-FP8 with the shared Qwen3.5 text pipeline."""

from compiler.common.adapters.finegrained_fp8 import install_fp8
from compiler.patches.torch_2_13.triton_access import memoize_triton_reads
from compiler.qwen35.export import export_step as shared_export_step
from compiler.qwen35.export import main as export_main
from compiler.qwen35_moe.config import ARTIFACT_DIR, TEXT_DIR
from compiler.qwen35_moe.model import load_model


def export_step(model, kind, capacity=None):
    """Adapt FP8 linear and expert projections before shared export and packing."""
    install_fp8(model)
    return shared_export_step(model, kind, capacity)


def main(argv=None):
    export_main(
        argv,
        description=__doc__,
        model_dir=TEXT_DIR,
        output=ARTIFACT_DIR / "text",
        model_type="qwen35_moe",
        model_loader=load_model,
        step_exporter=export_step,
        compile_context=memoize_triton_reads,
    )


if __name__ == "__main__":
    main()
