"""
corr_path_gen - SRAM-tiled lower-triangular matmul R = Z @ L^T.

Computes R[s, :] = L @ z[s, :] for each scenario s, where L is the
lower-triangular Cholesky factor of the return covariance matrix.

Precision boundary:
  L arrives as float64 from CholeskyPinned; it is cast to float32 here,
  at the C++/Python → kernel boundary, before any GPU computation.
  Z and R are float32 throughout.

SRAM tiling (Ampere / A10 GPU, 48 KB default per SM):
  The kernel tiles the matmul as (BLOCK_S, BLOCK_N) output blocks.  For
  each output block (pid_s, pid_n) the inner k loop runs only pid_n+1
  iterations - k from 0 to (pid_n+1)·BLOCK_N - instead of N/BLOCK_N,
  giving ~2× FLOPs vs dense GEMM.  The per-CTA SRAM cost is two tiles:
  Z[BLOCK_S × BLOCK_N] + L[BLOCK_N × BLOCK_N] ≈ 2·BLOCK_N²·4 B.  At
  BLOCK_N=32: 2·1024·4 = 8 KB, well within the 48 KB budget for all
  occupancy levels.

  For the theoretical case of loading the entire L lower triangle at once
  (1D grid, 0D k loop), SRAM cost = N(N+1)/2 · 4 B ≈ 32 KB at N=128
  (fits in default 48 KB) vs 64 KB for a dense N² tile.  The 2D-tiled
  approach above achieves the same FLOPs reduction with far less SRAM.

  btw:
  RISK_ENGINE_DEBUG_NUMPY=1 is checked at dispatch time (not module load).
  When set, all Triton execution is bypassed and the NumPy path is used.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    pass

# Optional Triton JIT kernel - compiled only when Triton + CUDA are present.
_HAS_TRITON = False
try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True

    @triton.jit
    def _corr_path_gen_kernel(
        L_ptr,
        Z_ptr,
        R_ptr,
        N: tl.constexpr,  # number of assets (passed as constexpr at launch for optimal unrolling)
        S,  # number of scenarios (dynamic)
        stride_Lrow,
        stride_Lcol,
        stride_Zrow,
        stride_Zcol,
        stride_Rrow,
        stride_Rcol,
        BLOCK_S: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """
        2D grid: (ceil(S/BLOCK_S), ceil(N/BLOCK_N)).
        Program (pid_s, pid_n) writes R[pid_s·BLOCK_S : +BLOCK_S,
                                         pid_n·BLOCK_N : +BLOCK_N].

        Inner k loop runs 0 … (pid_n+1)·BLOCK_N − 1 (triangular FLOPs).
        Upper-triangle reads zeroed via tl.where - no control-flow divergence.
        """
        pid_s = tl.program_id(0)
        pid_n = tl.program_id(1)

        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)  # [BLOCK_S]
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)  # [BLOCK_N]

        acc = tl.zeros((BLOCK_S, BLOCK_N), dtype=tl.float32)

        # Triangular bound: R[s,n] needs only k ≤ n.  For output block pid_n,
        # max needed k is (pid_n+1)*BLOCK_N − 1.  Loop executes pid_n+1 times
        # instead of N//BLOCK_N times → ~2× FLOPs reduction on average.
        n_max = (pid_n + 1) * BLOCK_N

        for k_start in range(0, n_max, BLOCK_N):
            offs_k = k_start + tl.arange(0, BLOCK_N)  # [BLOCK_N]

            # Load Z[offs_s, offs_k] from DRAM (scenario-major, float32)
            z_mask = (offs_s[:, None] < S) & (offs_k[None, :] < N)
            Z_tile = tl.load(
                Z_ptr + offs_s[:, None] * stride_Zrow + offs_k[None, :] * stride_Zcol,
                mask=z_mask,
                other=0.0,
            )  # [BLOCK_S, BLOCK_N]

            # Load L[offs_n, offs_k] and mask upper triangle
            l_bounds = (offs_n[:, None] < N) & (offs_k[None, :] < N)
            L_raw = tl.load(
                L_ptr + offs_n[:, None] * stride_Lrow + offs_k[None, :] * stride_Lcol,
                mask=l_bounds,
                other=0.0,
            )  # [BLOCK_N, BLOCK_N]
            # tl.where: zero entries where col > row (upper triangle of L is zero).
            # Condition row >= col corresponds to k ≤ n (lower-triangular predicate).
            # No if/branch - SIMT divergence-free.
            L_tile = tl.where(offs_k[None, :] <= offs_n[:, None], L_raw, 0.0)

            # acc[s,n] += Σ_k Z[s,k] · L[n,k]  =  Z_tile @ L_tile^T
            acc += tl.dot(Z_tile, tl.trans(L_tile))

        r_mask = (offs_s[:, None] < S) & (offs_n[None, :] < N)
        tl.store(
            R_ptr + offs_s[:, None] * stride_Rrow + offs_n[None, :] * stride_Rcol,
            acc,
            mask=r_mask,
        )

except (ModuleNotFoundError, Exception):  # noqa: BLE001
    _HAS_TRITON = False


# Public dispatch function


def corr_path_gen(
    L: np.ndarray,
    Z: np.ndarray,
    BLOCK_S: int = 32,
    BLOCK_N: int = 16,
) -> np.ndarray:
    """
    Compute R = Z @ L^T  (R[s,:] = L @ Z[s,:] for each scenario s).

    Args:
        L:       [N, N] float64 lower-triangular Cholesky factor.
                 Cast to float32 at this function boundary.
        Z:       [S, N] float32 standard-normal samples.
        BLOCK_S: Scenario tile size (Triton constexpr).
        BLOCK_N: Asset tile size (Triton constexpr).

    Returns:
        R: [S, N] float32 correlated log-return scenarios.
    """
    # RISK_ENGINE_DEBUG_NUMPY=1 checked at dispatch time (not module load).
    if os.environ.get("RISK_ENGINE_DEBUG_NUMPY", "0") == "1":
        return _corr_path_gen_numpy(L, Z)

    if not _HAS_TRITON:
        raise RuntimeError(
            "Triton is not installed or no CUDA GPU available.  "
            "Set RISK_ENGINE_DEBUG_NUMPY=1 to use the NumPy fallback."
        )
    return _corr_path_gen_triton(L, Z, BLOCK_S, BLOCK_N)


# Backends


def _corr_path_gen_numpy(L: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """NumPy reference: R = Z @ L^T. L cast to float32 at entry."""
    L_f32: np.ndarray = L.astype(np.float32)
    return (Z @ L_f32.T).astype(np.float32)


def _corr_path_gen_triton(
    L: np.ndarray,
    Z: np.ndarray,
    BLOCK_S: int,
    BLOCK_N: int,
) -> np.ndarray:
    """Triton GPU kernel dispatch. L cast to float32 at the kernel boundary."""
    import torch

    N = L.shape[0]
    S = Z.shape[0]

    # Explicit float64 -> float32 cast at the kernel boundary.
    L_f32 = torch.from_numpy(L.astype(np.float32)).cuda().contiguous()
    Z_gpu = torch.from_numpy(np.ascontiguousarray(Z.astype(np.float32))).cuda()
    R_gpu = torch.empty((S, N), dtype=torch.float32, device="cuda")

    grid = (triton.cdiv(S, BLOCK_S), triton.cdiv(N, BLOCK_N))

    _corr_path_gen_kernel[grid](
        L_f32,
        Z_gpu,
        R_gpu,
        N,
        S,
        L_f32.stride(0),
        L_f32.stride(1),
        Z_gpu.stride(0),
        Z_gpu.stride(1),
        R_gpu.stride(0),
        R_gpu.stride(1),
        BLOCK_S=BLOCK_S,
        BLOCK_N=BLOCK_N,
    )
    return R_gpu.cpu().numpy()
