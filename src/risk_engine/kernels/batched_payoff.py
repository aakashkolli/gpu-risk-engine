"""
batched_payoff: terminal scenario payoffs and at-expiry deltas.


Computes terminal P&L and delta sensitivities at a fixed risk horizon T for
four instrument types: EQUITY (0), CALL (1), PUT (2), FUTURE (3).

Precision:
  - Inputs R, positions, params: float32
  - Outputs pnl, terminal_deltas: float32
  - Internal Triton computation: float32 (throughput-optimised)
  - RISK_ENGINE_DEBUG_NUMPY=1: falls back to NumPy reference (same float32 path)

Warp divergence elimination:
  All four payoff branches are computed for every lane via arithmetic;
  tl.where selects the correct branch without control-flow divergence.
  This trades 4x arithmetic (including one extra tl.exp) for uniform warp
  execution. For homogeneous-type portfolios a divergent kernel may be faster.

Instrument type encoding:
  0 = EQUITY, 1 = CALL, 2 = PUT, 3 = FUTURE

params layout [N × 4]:
  col 0 = strike K, col 1 = expiry T, col 2 = risk-free rate r, col 3 = spot S0

Terminal delta convention:
  These are at-expiry binary step functions, NOT Black-Scholes delta (N(d₁))
  from a mid-life Black-Scholes evaluation.  At expiry, gamma, vega, and theta
  are undefined/degenerate and are NOT computed here.
    EQUITY  delta = position             (linear sensitivity, no optionality)
    CALL    delta = position × I(S_T > K)  (indicator: 1 if ITM, 0 otherwise)
    PUT     delta = -position × I(S_T < K) (indicator: -1 if ITM, 0 otherwise)
    FUTURE  delta = position             (linear sensitivity, no optionality)
"""

from __future__ import annotations

import os

import numpy as np

_HAS_TRITON = False
try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ModuleNotFoundError:
    pass


# Triton kernel

if _HAS_TRITON:

    @triton.jit
    def _batched_payoff_kernel(
        R_ptr,
        positions_ptr,
        instrument_types_ptr,
        params_ptr,
        pnl_ptr,
        deltas_ptr,
        S,
        N: tl.constexpr,
        stride_Rs,
        stride_Rn,
        stride_pnl_s,
        stride_pnl_n,
        stride_delta_s,
        stride_delta_n,
        stride_params_n,
        BLOCK_S: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """2D tiled kernel: pid_s iterates over scenarios, pid_n over instruments."""
        pid_s = tl.program_id(0)
        pid_n = tl.program_id(1)

        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

        s_mask = offs_s < S
        n_mask = offs_n < N

        # Per-scenario log-returns [BLOCK_S, BLOCK_N]
        r_scen = tl.load(
            R_ptr + offs_s[:, None] * stride_Rs + offs_n[None, :] * stride_Rn,
            mask=s_mask[:, None] & n_mask[None, :],
            other=0.0,
        )

        # Per-instrument params [BLOCK_N]: stride_params_n = 4 (row-major [N×4])
        strike = tl.load(params_ptr + offs_n * stride_params_n + 0, mask=n_mask, other=0.0)
        expiry = tl.load(params_ptr + offs_n * stride_params_n + 1, mask=n_mask, other=1.0)
        rate = tl.load(params_ptr + offs_n * stride_params_n + 2, mask=n_mask, other=0.0)
        s0 = tl.load(params_ptr + offs_n * stride_params_n + 3, mask=n_mask, other=1.0)
        position = tl.load(positions_ptr + offs_n, mask=n_mask, other=0.0)
        itype = tl.load(instrument_types_ptr + offs_n, mask=n_mask, other=0)

        # Broadcast per-instrument scalars to [BLOCK_S, BLOCK_N]
        s0_b = s0[None, :]
        pos_b = position[None, :]
        strike_b = strike[None, :]
        expiry_b = expiry[None, :]
        rate_b = rate[None, :]

        # Terminal spot price: S_T = S0 × exp(r_scenario)
        S_T = s0_b * tl.exp(r_scen)

        # Payoffs (all four computed per lane; tl.where selects)

        equity_pnl = pos_b * (S_T - s0_b)
        call_pnl = pos_b * tl.maximum(S_T - strike_b, 0.0)
        put_pnl = pos_b * tl.maximum(strike_b - S_T, 0.0)

        # FUTURE: exact forward price F_0 = S0 * exp(r * T)
        # Using S0 × (1 + r×T) would introduce O(r²) error: do not use.
        F_0 = s0_b * tl.exp(rate_b * expiry_b)
        future_pnl = pos_b * (S_T - F_0)

        is_equity = (itype == 0)[None, :]
        is_call = (itype == 1)[None, :]
        is_put = (itype == 2)[None, :]

        pnl = tl.where(
            is_equity,
            equity_pnl,
            tl.where(is_call, call_pnl, tl.where(is_put, put_pnl, future_pnl)),
        )

        # Terminal deltas (at-expiry binary step functions, NOT N(d1))
        # EQUITY / FUTURE: linear instrument, delta equals position
        # CALL: I(S_T > K) × position
        # PUT:  -I(S_T < K) × position
        equity_delta = pos_b
        call_delta = pos_b * (S_T > strike_b).to(tl.float32)
        put_delta = -pos_b * (S_T < strike_b).to(tl.float32)
        future_delta = pos_b

        delta = tl.where(
            is_equity,
            equity_delta,
            tl.where(is_call, call_delta, tl.where(is_put, put_delta, future_delta)),
        )

        tl.store(
            pnl_ptr + offs_s[:, None] * stride_pnl_s + offs_n[None, :] * stride_pnl_n,
            pnl,
            mask=s_mask[:, None] & n_mask[None, :],
        )
        tl.store(
            deltas_ptr + offs_s[:, None] * stride_delta_s + offs_n[None, :] * stride_delta_n,
            delta,
            mask=s_mask[:, None] & n_mask[None, :],
        )


# NumPy reference (RISK_ENGINE_DEBUG_NUMPY=1 and CPU testing)


def _batched_payoff_numpy(
    R: np.ndarray,
    positions: np.ndarray,
    instrument_types: np.ndarray,
    params: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """NumPy reference: vectorised over all four instrument types.

    All computation in float32 (matching Triton kernel precision).
    """
    R = R.astype(np.float32)
    positions = positions.astype(np.float32)
    params = params.astype(np.float32)

    strike = params[:, 0]  # [N]
    expiry = params[:, 1]
    rate = params[:, 2]
    s0 = params[:, 3]

    # Terminal spot: S_T[s, n] = S0[n] × exp(R[s, n])
    S_T = s0[None, :] * np.exp(R)  # [S, N], float32

    pos = positions[None, :]  # [1, N]

    # Payoffs
    equity_pnl = pos * (S_T - s0[None, :])
    call_pnl = pos * np.maximum(S_T - strike[None, :], 0.0)
    put_pnl = pos * np.maximum(strike[None, :] - S_T, 0.0)
    # FUTURE: exact forward price F_0 = S0 × exp(r × T); not linear approx
    F_0 = s0 * np.exp(rate * expiry)  # [N]
    future_pnl = pos * (S_T - F_0[None, :])

    is_equity = (instrument_types == 0)[None, :]
    is_call = (instrument_types == 1)[None, :]
    is_put = (instrument_types == 2)[None, :]

    pnl = np.where(
        is_equity,
        equity_pnl,
        np.where(is_call, call_pnl, np.where(is_put, put_pnl, future_pnl)),
    ).astype(np.float32)

    # Terminal deltas: at-expiry binary step functions (NOT Black-Scholes N(d₁))
    S_sc, N = R.shape
    equity_delta = np.broadcast_to(pos, (S_sc, N)).astype(np.float32)
    call_delta = (pos * (S_T > strike[None, :]).astype(np.float32)).astype(np.float32)
    put_delta = (-pos * (S_T < strike[None, :]).astype(np.float32)).astype(np.float32)
    future_delta = np.broadcast_to(pos, (S_sc, N)).astype(np.float32)

    deltas = np.where(
        is_equity,
        equity_delta,
        np.where(is_call, call_delta, np.where(is_put, put_delta, future_delta)),
    ).astype(np.float32)

    return pnl, deltas


# Triton dispatch wrapper


def _batched_payoff_triton(
    R: np.ndarray,
    positions: np.ndarray,
    instrument_types: np.ndarray,
    params: np.ndarray,
    BLOCK_S: int = 32,
    BLOCK_N: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    import torch

    # Cast inputs to float32 at the kernel boundary
    L_R = torch.from_numpy(R.astype(np.float32)).cuda().contiguous()
    L_pos = torch.from_numpy(positions.astype(np.float32)).cuda().contiguous()
    L_itype = torch.from_numpy(instrument_types.astype(np.int32)).cuda().contiguous()
    L_params = torch.from_numpy(params.astype(np.float32)).cuda().contiguous()

    S_s, N = R.shape
    pnl_gpu = torch.empty((S_s, N), dtype=torch.float32, device="cuda")
    deltas_gpu = torch.empty((S_s, N), dtype=torch.float32, device="cuda")

    grid = (triton.cdiv(S_s, BLOCK_S), triton.cdiv(N, BLOCK_N))

    _batched_payoff_kernel[grid](
        L_R,
        L_pos,
        L_itype,
        L_params,
        pnl_gpu,
        deltas_gpu,
        S_s,
        N,
        L_R.stride(0),
        L_R.stride(1),
        pnl_gpu.stride(0),
        pnl_gpu.stride(1),
        deltas_gpu.stride(0),
        deltas_gpu.stride(1),
        L_params.stride(0),  # stride_params_n = 4 (row-major [N×4])
        BLOCK_S=BLOCK_S,
        BLOCK_N=BLOCK_N,
    )

    return pnl_gpu.cpu().numpy(), deltas_gpu.cpu().numpy()


# Public dispatch function


def batched_payoff(
    R: np.ndarray,
    positions: np.ndarray,
    instrument_types: np.ndarray,
    params: np.ndarray,
    BLOCK_S: int = 32,
    BLOCK_N: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute terminal P&L and at-expiry deltas for all scenarios.

    Args:
        R:                correlated log-return scenarios [S × N], float32
        positions:        position sizes [N], float32
        instrument_types: instrument type codes [N] (0=EQUITY,1=CALL,2=PUT,3=FUTURE)
        params:           [N × 4] = [strike K, expiry T, rate r, spot S0], float32
        BLOCK_S:          scenario tile size (tuning parameter)
        BLOCK_N:          instrument tile size (tuning parameter)

    Returns:
        pnl:            terminal P&L [S × N], float32
        terminal_deltas at-expiry deltas [S × N], float32
    """
    # Debug bypass
    if os.environ.get("RISK_ENGINE_DEBUG_NUMPY", "0") == "1":
        return _batched_payoff_numpy(R, positions, instrument_types, params)
    if not _HAS_TRITON:
        raise RuntimeError(
            "Triton not available. Set RISK_ENGINE_DEBUG_NUMPY=1 to use NumPy fallback."
        )
    return _batched_payoff_triton(R, positions, instrument_types, params, BLOCK_S, BLOCK_N)
