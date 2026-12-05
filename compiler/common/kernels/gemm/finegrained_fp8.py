"""Block-scaled FP8 projections and pinned HF reference kernel loading.

Exported graphs execute xinfer's own ``xinfer::fp8_linear`` and
``xinfer::fp8_grouped`` Triton kernels with fixed M-tiles so dynamic batch and
token dimensions stay symbolic. AOTI packages the compiled kernels directly, so
deployed bundles need neither Python nor a Hub connection. ``load_fp8_kernels``
pins the immutable upstream Hub commit used by unmodified HF ``FP8Linear`` and
``FP8Experts`` reference execution.
"""

from pathlib import Path

import torch
from torch.nn import functional as F
import triton
import triton.language as tl

from compiler.common.artifacts import require

KERNEL_REPO = "kernels-community/finegrained-fp8"
KERNEL_VERSION = 4
KERNEL_REVISION = "03ae31933313f38fae2b050dbe2731024386c369"
_KERNEL = None


def _verify_snapshot_revision(kernel):
    path = getattr(kernel, "__file__", None)
    if not path:
        return
    parts = Path(path).resolve().parts
    if "snapshots" in parts:
        index = parts.index("snapshots")
        revision = parts[index + 1] if index + 1 < len(parts) else None
        require(
            revision == KERNEL_REVISION,
            f"Expected FP8 kernel revision {KERNEL_REVISION}, got {revision}",
        )


def load_fp8_kernels(*, grouped=False):
    """Preload the pinned CUDA build for HF reference execution, honoring offline cache."""
    global _KERNEL
    if _KERNEL is None:
        from kernels import get_kernel

        kernel = get_kernel(KERNEL_REPO, revision=KERNEL_REVISION, backend="cuda")
        require(
            callable(getattr(kernel, "matmul_2d", None)),
            "The FP8 kernel build is missing its projection operators",
        )
        _verify_snapshot_revision(kernel)
        _KERNEL = kernel
    if grouped:
        require(
            callable(getattr(_KERNEL, "matmul_grouped", None)),
            "The FP8 kernel build is missing its grouped projection operators",
        )
    return _KERNEL


def _weight(weight, scale, ndim):
    require(
        weight.ndim == ndim and weight.dtype == torch.float8_e4m3fn and weight.is_contiguous(),
        "FP8 weights must be contiguous E4M3 tensors",
    )
    rows, columns = weight.shape[-2:]
    require(
        rows > 0 and columns > 0 and rows % 128 == 0 and columns % 128 == 0,
        "FP8 projection dimensions must be positive multiples of 128",
    )
    require(
        scale.shape == (*weight.shape[:-2], rows // 128, columns // 128)
        and scale.dtype in (torch.bfloat16, torch.float32)
        and scale.device == weight.device
        and scale.is_contiguous(),
        "FP8 weight scales must be contiguous BF16/FP32 tensors with 128x128 blocks",
    )


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=warps, num_stages=stages)
        for warps in (2, 4, 8, 16)
        for stages in (2, 3, 4)
    ],
    key=["N", "K", "BLOCK_SIZE_M"],
)
@triton.jit
def _fp8_linear_kernel(
    A,
    B,
    C,
    Bs,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_bs_k,
    stride_bs_n,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    pid_m, pid_n = tl.swizzle2d(pid_m, pid_n, num_pid_m, num_pid_n, GROUP_SIZE_M)
    offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    a_ptrs = A + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = B + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)
    bs_ptrs = Bs + (offs_bn // BLOCK_SIZE_N) * stride_bs_n

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        k_remaining = K - k * BLOCK_SIZE_K
        a_raw = tl.load(a_ptrs, mask=offs_k[None, :] < k_remaining, other=0.0).to(tl.float32)
        a_scale = tl.max(tl.abs(a_raw), axis=1) / 448.0
        a = (a_raw / tl.maximum(a_scale[:, None], 1e-12)).to(tl.float8e4nv)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < k_remaining, other=0.0)
        b_scale = tl.load(bs_ptrs)
        accumulator += tl.dot(a, b) * a_scale[:, None] * b_scale[None, :]
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk
        bs_ptrs += stride_bs_k

    c = accumulator.to(C.dtype.element_ty)
    offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = C + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    tl.store(c_ptrs, c, mask=c_mask)


@triton.jit
def _grouped_tile_setup(
    pid_m,
    pid_n,
    Offsets,
    TileOffsets,
    stride_offs,
    stride_tile,
    num_experts,
    NUM_EXPERTS_BIT_LENGTH: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    lo = 0
    hi = num_experts
    for _ in tl.static_range(NUM_EXPERTS_BIT_LENGTH):
        mid = (lo + hi) >> 1
        mid_val = tl.load(TileOffsets + mid * stride_tile)
        is_left = mid_val <= pid_m
        lo = tl.where(is_left, mid + 1, lo)
        hi = tl.where(is_left, hi, mid)
    expert_id = lo.to(tl.int64)

    prev_eid = tl.maximum(expert_id - 1, 0)
    expert_start = tl.where(expert_id == 0, 0, tl.load(Offsets + prev_eid * stride_offs))
    expert_end = tl.load(Offsets + expert_id * stride_offs)
    m_expert = expert_end - expert_start

    expert_tile_start = tl.where(expert_id == 0, 0, tl.load(TileOffsets + prev_eid * stride_tile))
    local_tile = pid_m - expert_tile_start
    m_off = local_tile * BLOCK_SIZE_M

    offs_am = m_off + tl.arange(0, BLOCK_SIZE_M)
    row_mask = offs_am < m_expert
    offs_global_m = expert_start + offs_am
    offs_bn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    return expert_id, offs_global_m, row_mask, offs_bn, offs_k


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=warps, num_stages=stages)
        for warps in (2, 4, 8, 16)
        for stages in (2, 3, 4)
    ],
    key=["N", "K", "BLOCK_SIZE_M"],
)
@triton.jit
def _fp8_grouped_kernel(
    A,
    B,
    C,
    Bs,
    Offsets,
    TileOffsets,
    S,
    N,
    K,
    stride_am,
    stride_ak,
    stride_be,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_bs_e,
    stride_bs_k,
    stride_bs_n,
    stride_offs,
    stride_tile,
    num_experts,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    NUM_EXPERTS_BIT_LENGTH: tl.constexpr,
):
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)

    total_tiles = tl.load(TileOffsets + (num_experts - 1) * stride_tile)
    if pid_m >= total_tiles:
        return

    expert_id, offs_global_m, row_mask, offs_bn, offs_k = _grouped_tile_setup(
        pid_m,
        pid_n,
        Offsets,
        TileOffsets,
        stride_offs,
        stride_tile,
        num_experts,
        NUM_EXPERTS_BIT_LENGTH,
        BLOCK_SIZE_M,
        BLOCK_SIZE_N,
        BLOCK_SIZE_K,
    )

    a_ptrs = A + offs_global_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = B + expert_id * stride_be + offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn
    bs_ptrs = Bs + expert_id * stride_bs_e + pid_n * stride_bs_n

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        a_raw = tl.load(a_ptrs, mask=row_mask[:, None], other=0.0).to(tl.float32)
        a_scale = tl.max(tl.abs(a_raw), axis=1) / 448.0
        a = (a_raw / tl.maximum(a_scale[:, None], 1e-12)).to(tl.float8e4nv)
        b = tl.load(b_ptrs)
        b_scale = tl.load(bs_ptrs)
        accumulator += tl.dot(a, b) * a_scale[:, None] * b_scale
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk
        bs_ptrs += stride_bs_k

    c = accumulator.to(C.dtype.element_ty)
    c_ptrs = C + stride_cm * offs_global_m[:, None] + stride_cn * offs_bn[None, :]
    tl.store(c_ptrs, c, mask=row_mask[:, None])


@torch.library.triton_op("xinfer::fp8_linear", mutates_args={})
def _linear(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    # Keep a fixed 32-row tile so dynamic batch and token dimensions stay symbolic.
    rows = x.numel() // x.shape[-1]
    width, columns = weight.shape
    output = x.new_empty((*x.shape[:-1], width))
    grid = ((rows + 31) // 32, width // 128)
    with torch.cuda.device(x.device):
        torch.library.wrap_triton(_fp8_linear_kernel)[grid](
            x,
            weight,
            output,
            scale,
            rows,
            width,
            columns,
            x.stride(-2),
            x.stride(-1),
            weight.stride(1),
            weight.stride(0),
            output.stride(-2),
            output.stride(-1),
            scale.stride(1),
            scale.stride(0),
            BLOCK_SIZE_M=32,
            BLOCK_SIZE_N=128,
            BLOCK_SIZE_K=128,
            GROUP_SIZE_M=8,
        )
    return output


@torch.library.triton_op("xinfer::fp8_grouped", mutates_args={})
def _grouped(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    offsets: torch.Tensor,
    counts: torch.Tensor,
) -> torch.Tensor:
    rows, columns = x.shape
    num_experts, width, _ = weight.shape
    output = x.new_empty((rows, width))
    # Keep the upstream GPU tile layout and data-independent upper-bound grid
    # with a fixed M=16 tile so dynamic batch and token counts stay symbolic.
    tile_offsets = torch.cumsum((counts + 15) // 16, dim=0).to(torch.int32)
    grid = ((rows + 15) // 16 + num_experts, width // 128)
    with torch.cuda.device(x.device):
        torch.library.wrap_triton(_fp8_grouped_kernel)[grid](
            x,
            weight,
            output,
            scale,
            offsets,
            tile_offsets,
            rows,
            width,
            columns,
            x.stride(0),
            x.stride(1),
            weight.stride(0),
            weight.stride(2),
            weight.stride(1),
            output.stride(0),
            output.stride(1),
            scale.stride(0),
            scale.stride(2),
            scale.stride(1),
            offsets.stride(0),
            tile_offsets.stride(0),
            num_experts=num_experts,
            BLOCK_SIZE_M=16,
            BLOCK_SIZE_N=128,
            BLOCK_SIZE_K=128,
            NUM_EXPERTS_BIT_LENGTH=num_experts.bit_length(),
        )
    return output


def linear(x, weight, weight_scale_inv):
    """BF16 x[..., K] times E4M3 weight[N, K], with dynamic activation quantization."""
    _weight(weight, weight_scale_inv, 2)
    require(
        x.ndim >= 2
        and x.dtype == torch.bfloat16
        and x.is_cuda
        and x.device == weight.device
        and x.shape[-1] == weight.shape[-1]
        and x.is_contiguous(),
        "FP8 linear requires contiguous CUDA BF16 inputs matching the weight",
    )
    return _linear(x, weight, weight_scale_inv)


def experts(x, expert_ids, routing_weights, gate_up, gate_up_scale_inv, down, down_scale_inv):
    """Apply routed SwiGLU experts using block-scaled E4M3 weights.

    Inputs are BF16 x[T,H], int64 IDs[T,K], BF16 routing weights[T,K], E4M3
    gate_up[E,2I,H] and down[E,H,I], with their BF16/FP32 block scales. Routing
    and shared experts stay outside this function. No expert weights are
    gathered into per-token copies and no routing values are read on the host.
    """
    _weight(gate_up, gate_up_scale_inv, 3)
    _weight(down, down_scale_inv, 3)
    num_experts, twice_intermediate, hidden = gate_up.shape
    require(
        num_experts > 0
        and twice_intermediate % 2 == 0
        and down.shape == (num_experts, hidden, twice_intermediate // 2)
        and down.device == gate_up.device,
        "FP8 expert projections must have matching gate/up/down geometry",
    )
    require(
        x.ndim == 2
        and x.dtype == torch.bfloat16
        and x.is_cuda
        and x.device == gate_up.device
        and x.shape[1] == hidden
        and x.is_contiguous()
        and expert_ids.ndim == 2
        and expert_ids.shape[0] == x.shape[0]
        and 1 <= expert_ids.shape[1] <= num_experts
        and expert_ids.dtype == torch.int64
        and routing_weights.shape == expert_ids.shape
        and routing_weights.dtype == torch.bfloat16
        and expert_ids.device == x.device
        and routing_weights.device == x.device,
        "FP8 experts require CUDA BF16 tokens/weights and matching int64 top-k routing",
    )
    top_k = expert_ids.shape[1]
    sorted_ids, permutation = torch.sort(expert_ids.reshape(-1))
    selected = x[permutation // top_k]
    counts = torch.histc(sorted_ids.int(), bins=num_experts, min=0, max=num_experts - 1)
    offsets = torch.cumsum(counts, dim=0, dtype=torch.int32)
    projected = _grouped(selected, gate_up, gate_up_scale_inv, offsets, counts)
    gate, up = projected.chunk(2, dim=-1)
    activated = (F.silu(gate) * up).contiguous()
    projected = _grouped(activated, down, down_scale_inv, offsets, counts)
    weighted = projected * routing_weights.reshape(-1)[permutation, None]
    inverse = torch.empty_like(permutation)
    inverse[permutation] = torch.arange(permutation.numel(), device=x.device)
    return weighted[inverse].view(x.shape[0], top_k, hidden).sum(dim=1)
