"""
tail_risk_reduce: two-pass histogram VaR/CVaR kernel.


Computes Value-at-Risk (VaR_α) and Conditional Value-at-Risk (CVaR_α) for a
vector of per-scenario portfolio P&L values using a two-pass histogram algorithm.

Sign convention:
  pnl[s] is NEGATIVE for a loss.
  VaR_α  = q_α(pnl): α-th percentile (most negative 1-α tail)

  CVaR_α = E[pnl | pnl ≤ VaR_α]: mean of the tail (more negative than VaR)

  Assert: CVaR_α ≤ VaR_α < 0

Algorithm (two-pass histogram):

  Pass 1: range and histogram:

    a. Filter +inf padding sentinels from pnl.
       +inf values arise from S-to-BLOCK_S padding in the GPU wrapper.
       If not filtered, pnl_max = +inf → bin_width = +inf → all values map to bin 0
       → histogram collapses → VaR/CVaR undefined.
    b. Compute pnl_min_finite and pnl_max_finite.
    c. Assign each finite value to one of B=1024 bins; build count histogram
       via atomic increments (GPU) / np.bincount (NumPy reference).

  Pass 2: quantile and tail mean:

    a. Prefix-sum histogram (left → right, worst losses first) to locate the
       bin containing the floor((1−α)·S_finite)-th order statistic (VaR bin).
    b. VaR ≈ right edge of VaR bin.  Quantization error: O(range/B) ≈ 0.01
       for σ≈1 and a 10σ range with B=1024: documented approximation.

    c. Accumulate CVaR tail mean in FLOAT64.
       The tail is the (1−α) worst fraction of scenarios.  Summing O(1% × S)
       float32 values of magnitude ~2–3 and averaging can introduce
       catastrophic cancellation when the true mean is computed as
       (large_positive_sum − large_positive_sum) / K.  float64 eliminates this.

Precision summary:
  Input pnl:        float32
  Histogram bins:   int32
  VaR boundary:     float64 (computed from float64 bin edges)
  CVaR accumulation: float64 (explicitly upcast before summation)
  Return values:    Python float (float64)

RISK_ENGINE_DEBUG_NUMPY=1: checked at call time; bypasses Triton and uses
the NumPy two-pass reference implementation.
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

_N_BINS = 1024  # histogram resolution; quantization error ≈ range/B ≈ 0.01 for σ≈1


# Triton kernel stub (populated on CUDA hardware)

if _HAS_TRITON:

    @triton.jit
    def _tail_risk_pass1_kernel(
        pnl_ptr,
        hist_ptr,
        pnl_min_ptr,
        pnl_max_ptr,
        S,
        pnl_min_finite,
        bin_width,
        N_BINS: tl.constexpr,
        BLOCK_S: tl.constexpr,
    ):
        """Pass 1: build histogram (atomics). +inf sentinels skip via predicate."""
        pid = tl.program_id(0)
        offs = pid * BLOCK_S + tl.arange(0, BLOCK_S)
        mask = offs < S
        pnl = tl.load(pnl_ptr + offs, mask=mask, other=float("inf"))

        # Skip +inf padding sentinels
        finite = pnl < float("inf")
        valid_mask = mask & finite

        bin_idx = tl.floor((pnl - pnl_min_finite) / bin_width).to(tl.int32)
        bin_idx = tl.where(bin_idx < 0, 0, bin_idx)
        bin_idx = tl.where(bin_idx >= N_BINS, N_BINS - 1, bin_idx)

        tl.atomic_add(hist_ptr + bin_idx, 1, mask=valid_mask)

    # Pass 2 (prefix-sum + tail accumulation) is implemented CPU-side after
    # histogram reduction, matching the two-pass design: GPU atomics for the
    # histogram, then a host-side prefix-sum to locate the quantile bin.


# NumPy two-pass reference  (RISK_ENGINE_DEBUG_NUMPY=1 and CPU testing)


def _tail_risk_reduce_numpy(
    pnl: np.ndarray,
    alpha: float = 0.99,
    n_bins: int = _N_BINS,
) -> tuple[float, float]:
    """Two-pass histogram VaR/CVaR: NumPy reference implementation.


    Enforces:
      - +inf sentinels filtered before pnl_min/pnl_max (Pass 1).
      - Tail accumulation in float64 (Pass 2, CVaR computation).

    """
    pnl = np.asarray(pnl, dtype=np.float32)

    # Pass 1: finite range + histogram

    # Filter +inf (and -inf, NaN) padding sentinels
    finite_mask = np.isfinite(pnl)
    pnl_finite = pnl[finite_mask]

    if pnl_finite.size == 0:
        raise ValueError(
            "No finite pnl values after filtering sentinels.  "
            "Check that the pnl array contains real scenario P&L values."
        )

    # Compute range on finite values only
    pnl_min = float(pnl_finite.min())
    pnl_max = float(pnl_finite.max())

    if pnl_max == pnl_min:
        # Degenerate: all scenarios have identical P&L
        return pnl_min, pnl_min

    bin_width = (pnl_max - pnl_min) / n_bins

    # Assign finite values to bins (float64 for bin-edge arithmetic)
    pnl_f64 = pnl_finite.astype(np.float64)
    bin_idx = np.floor((pnl_f64 - pnl_min) / bin_width).astype(np.int32)
    # Clip: the maximum value maps exactly to n_bins, clamp to n_bins-1
    bin_idx = np.clip(bin_idx, 0, n_bins - 1)

    histogram = np.bincount(bin_idx, minlength=n_bins)  # shape [n_bins]

    # Pass 2: prefix-sum quantile -> VaR, float64 tail mean -> CVaR

    S_finite = int(pnl_finite.size)
    # Number of scenarios in the worst (1−α) tail
    tail_count = max(1, int(np.floor((1.0 - alpha) * S_finite)))

    prefix = np.cumsum(histogram)  # prefix[k] = count of values ≤ right edge of bin k

    # Leftmost bin whose cumulative count reaches tail_count
    var_bin = int(np.searchsorted(prefix, tail_count, side="left"))
    var_bin = min(var_bin, n_bins - 1)

    # VaR ≈ right edge of var_bin (upper boundary of the worst-loss bin)
    # Quantization error: at most bin_width = range/1024 (see README).
    var_99 = float(pnl_min + (var_bin + 1) * bin_width)

    # CVaR: mean of all finite values <= var_99, accumulated in float64.
    # Using float32 here could cause catastrophic cancellation when summing
    # ~1 000 values near -2.5 and dividing: float64 eliminates this risk.
    tail_pnl = pnl_f64[pnl_f64 <= var_99]
    if tail_pnl.size == 0:
        # Safeguard: use the most extreme finite value if quantile search overshot
        tail_pnl = pnl_f64[:1]

    cvar_99 = float(np.mean(tail_pnl))  # float64 mean, then cast to Python float

    return var_99, cvar_99


# Sort-based exact reference (analog of thrust::sort on GPU)


def _tail_risk_reduce_sort(
    pnl: np.ndarray,
    alpha: float = 0.99,
) -> tuple[float, float]:
    """Exact VaR/CVaR via sort: O(S log S) reference (thrust::sort analog).


    Provides the ground truth against which the O(S) histogram approximation
    is benchmarked.

    Filters +inf sentinels and accumulates in float64.
    """
    pnl = np.asarray(pnl, dtype=np.float32)
    pnl_f64 = pnl[np.isfinite(pnl)].astype(np.float64)
    if pnl_f64.size == 0:
        raise ValueError("No finite pnl values.")

    pnl_sorted = np.sort(pnl_f64)  # ascending: most negative (worst loss) first

    S_finite = int(pnl_f64.size)
    tail_count = max(1, int(np.floor((1.0 - alpha) * S_finite)))

    var_99 = float(pnl_sorted[tail_count - 1])  # exact quantile
    cvar_99 = float(np.mean(pnl_sorted[:tail_count]))  # float64 tail mean

    return var_99, cvar_99


# Triton GPU dispatch


def _tail_risk_reduce_triton(
    pnl: np.ndarray,
    alpha: float = 0.99,
    n_bins: int = _N_BINS,
    BLOCK_S: int = 128,
) -> tuple[float, float]:
    """GPU two-pass histogram via Triton atomics + host prefix-sum.

    Pass 1 (GPU): warp-level parallel histogram build with atomic adds;
    +inf sentinels skipped by predicate mask.

    Pass 2 (host): prefix-sum on the n_bins-element histogram to locate VaR
    bin; float64 CVaR accumulation over the tail elements.
    """
    import torch

    pnl_t = torch.from_numpy(np.ascontiguousarray(pnl.astype(np.float32))).cuda()
    S = len(pnl_t)

    # Compute range on finite values only (host-side pre-scan)
    pnl_np = pnl.astype(np.float32)
    finite_vals = pnl_np[np.isfinite(pnl_np)]
    if finite_vals.size == 0:
        raise ValueError("No finite pnl values.")
    pnl_min = float(finite_vals.min())
    pnl_max = float(finite_vals.max())
    if pnl_max == pnl_min:
        return pnl_min, pnl_min
    bin_width = (pnl_max - pnl_min) / n_bins

    hist_gpu = torch.zeros(n_bins, dtype=torch.int32, device="cuda")

    grid = (triton.cdiv(S, 128),)
    _tail_risk_pass1_kernel[grid](
        pnl_t,
        hist_gpu,
        None,
        None,
        S,
        pnl_min,
        bin_width,
        N_BINS=n_bins,
        BLOCK_S=128,
    )
    torch.cuda.synchronize()

    histogram = hist_gpu.cpu().numpy()

    # Pass 2: host prefix-sum + float64 CVaR (same as NumPy reference)
    S_finite = int(finite_vals.size)
    tail_count = max(1, int(np.floor((1.0 - alpha) * S_finite)))
    prefix = np.cumsum(histogram)
    var_bin = int(np.searchsorted(prefix, tail_count, side="left"))
    var_bin = min(var_bin, n_bins - 1)
    var_99 = float(pnl_min + (var_bin + 1) * bin_width)

    pnl_f64 = finite_vals.astype(np.float64)
    tail_pnl = pnl_f64[pnl_f64 <= var_99]
    if tail_pnl.size == 0:
        tail_pnl = pnl_f64[:1]
    cvar_99 = float(np.mean(tail_pnl))

    return var_99, cvar_99


# Public dispatch


def tail_risk_reduce(
    pnl: np.ndarray,
    alpha: float = 0.99,
    n_bins: int = _N_BINS,
) -> tuple[float, float]:
    """Compute (VaR_α, CVaR_α) from a portfolio P&L scenario vector.

    Args:
        pnl:    [S] float32 per-scenario portfolio P&L. May contain +inf
                padding sentinels (filtered before processing).

        alpha:  Confidence level (default 0.99 for 99% VaR/CVaR).
        n_bins: Histogram resolution (default 1024).

    Returns:
        var_alpha:  float, the alpha-th percentile of pnl (negative for losses).
        cvar_alpha: float, mean of pnl <= var_alpha (more negative than VaR).

    Sign convention:
        pnl < 0 is a loss. VaR and CVaR are both negative for loss portfolios.
        CVaR_alpha <= VaR_alpha < 0.
    """

    # Debug bypass
    if os.environ.get("RISK_ENGINE_DEBUG_NUMPY", "0") == "1":
        return _tail_risk_reduce_numpy(pnl, alpha=alpha, n_bins=n_bins)
    if not _HAS_TRITON:
        raise RuntimeError(
            "Triton not available. Set RISK_ENGINE_DEBUG_NUMPY=1 to use "
            "the NumPy two-pass reference backend."
        )
    return _tail_risk_reduce_triton(pnl, alpha=alpha, n_bins=n_bins)
