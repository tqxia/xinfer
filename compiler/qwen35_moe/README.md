# Qwen3.5-35B-A3B-FP8 AOTI / Native Runtime

Owns Qwen3.5 MoE defaults, FP8 checkpoint loading and export entry
point, reusing the [Qwen3.5 architecture and pipeline](../qwen35/README.md#model-interface-and-state).
Bundles use `model_type="qwen35_moe"` and archive identity `model="qwen3.5-moe"`.
Shared FP8 adapters and self-contained Triton kernels (`xinfer::fp8_linear`,
`xinfer::fp8_grouped`) live in `compiler/common/adapters/finegrained_fp8.py` and
`compiler/common/kernels/gemm/finegrained_fp8.py`; DeltaNet lives in
`compiler/common/adapters/gated_delta_net.py`.

`model.py` validates dynamic E4M3 FP8 (`128x128` blocks, with optional `"fmt"`),
untied BF16 embeddings and output head, and default RoPE, loading
`text.safetensors` into `Qwen3_5MoeForCausalLM` while packing per-expert tensors into 3D
`FP8Experts` banks and preserving checkpoint-native FP32 parameters
(`linear_attn.A_log`, `linear_attn.norm.weight`) and FP32 rotary buffers.
Tool frontends live in `tools/prepare/qwen35_moe.py`,
`tools/validation/qwen35_moe/` and `tools/benchmark/qwen35_moe.py`.

## Prepare and export

Build `build/` via [environments](../../environments/README.md), then prepare
the text-only checkpoint (`text.safetensors`, pinned revision
`9d1823d2dee688a6b25e77009dc727688c44936e`; set `HF_ENDPOINT` if using a mirror):

```bash
"$PY" -m tools.prepare download --model Qwen/Qwen3.5-35B-A3B-FP8
"$PY" -m tools.prepare verify --model-dir work/qwen35_moe/35b-a3b-fp8/text
"$PY" -m compiler.qwen35_moe.export --max-context-length 1024
```

Defaults: checkpoint `work/qwen35_moe/35b-a3b-fp8/text`, bundle
`artifacts/qwen35_moe/35b-a3b-fp8/text` (override with `--model-dir` and
`--output`). Always pass `--max-context-length` explicitly (the config's
262,144 ceiling allocates ~40.5 GiB of state for 8 rows).

## Architecture and FP8 execution

The text checkpoint contains 62,303 source tensors (~33.26 GiB: 30,970 E4M3 FP8
tensors, 31,273 BF16 tensors and 60 native FP32 `A_log` / `linear_attn.norm`
tensors; vision and MTP are excluded). On load, the 61,440 individual expert
tensors pack into 40 `FP8Experts` modules (`1,023` parameters total, same byte
budget).

Geometry: 40 layers (30 DeltaNet with `Hk=16, Hv=32, K=V=128`; 10 full attention
with 16 query / 2 KV heads, `head_dim=256`; 256 routed experts with `top_k=8`
and shared expert on every layer), 80 state tensors (package ceiling 8 rows;
scalar CLIs allocate 1 row; ~0.64 GiB state for 8 rows at `C=1024`).

HF eager reference execution uses Transformers' `FP8Linear` and `FP8Experts` with
`kernels-community/finegrained-fp8` pinned to
`03ae31933313f38fae2b050dbe2731024386c369` (v4). Export uses xinfer's own
`xinfer::fp8_linear` and `xinfer::fp8_grouped` Triton kernels packaged into
`.pt2`, with `compiler.patches.torch_2_13.triton_access.memoize_triton_reads`
guarding compilation.

## Validation and tests

```bash
# CPU frontend checks
CUDA_VISIBLE_DEVICES='' "$PY" -m unittest \
  compiler.qwen35_moe.tests.test_model compiler.qwen35_moe.tests.test_export \
  compiler.patches.torch_2_13.tests.test_triton_access \
  tools.prepare.tests.test_qwen35_moe tools.validation.tests.test_qwen35_moe \
  tools.benchmark.tests.test_qwen35_moe

# GPU FP8 linear/grouped and synthetic MoE export checks
"$PY" -m unittest \
  compiler.common.tests.test_finegrained_fp8_adapter \
  compiler.qwen35_moe.tests.test_model.QuantizedCheckpoint \
  compiler.qwen35_moe.tests.test_export.SyntheticExport
```
