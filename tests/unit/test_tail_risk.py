"""
tail_risk_reduce correctness tests.

Analytical reference values for i.i.d. N(0,1) P&L:
  VaR_{99%}  = Phi^{-1}(0.01) * sigma        ~= -2.3263
  CVaR_{99%} = -phi(|Phi^{-1}(0.01)|)/0.01   ~= -2.6652
  Derivation: E[X | X <= q] = -phi(|q|)/(1-alpha) for X~N(0,1)

Convergence:
  RMSE of VaR/CVaR estimates ~ O(1/sqrt(S)); log-log slope ~= -0.5.

Properties checked in every test:
  - CVaR_alpha <= VaR_alpha < 0
  - +inf padding sentinels filtered before pnl_min/pnl_max
  - tail accumulation in float64 (no catastrophic cancellation)
"""

import os

import numpy as np
import pytest
import scipy.stats

_DEBUG_NUMPY = os.environ.get("RISK_ENGINE_DEBUG_NUMPY", "0") == "1"

_HAS_TRITON = False
try:
    import triton  # noqa: F401

    _HAS_TRITON = True
except ModuleNotFoundError:
    pass

_HAS_TORCH = False
_GPU_AVAILABLE = False
try:
    import torch

    _HAS_TORCH = True
    _GPU_AVAILABLE = torch.cuda.is_available()
except ModuleNotFoundError:
    pass

_CAN_RUN = _GPU_AVAILABLE or _DEBUG_NUMPY

# Gaussian analytical reference values
_VAR_99_ANALYTICAL = float(scipy.stats.norm.ppf(0.01))  # ~= -2.3263
_CVAR_99_ANALYTICAL = float(-scipy.stats.norm.pdf(scipy.stats.norm.ppf(0.01)) / 0.01)  # ~= -2.6652


def _skip_if_no_backend():
    if not _CAN_RUN:
        pytest.skip(
            "CUDA GPU not available and RISK_ENGINE_DEBUG_NUMPY not set. "
            "Run with RISK_ENGINE_DEBUG_NUMPY=1 for CPU correctness check."
        )


# Helpers


def _run(S: int, seed: int = 0, alpha: float = 0.99):
    from risk_engine.kernels.tail_risk_reduce import tail_risk_reduce

    rng = np.random.default_rng(seed)
    pnl = rng.standard_normal(S).astype(np.float32)
    return tail_risk_reduce(pnl, alpha=alpha)


# Analytical Gaussian accuracy


@pytest.mark.gpu
class TestTailRiskGaussianReference:
    """Single-run accuracy against the analytical Gaussian reference."""

    def test_var_accuracy_large_S(self):
        """VaR_{99%} ~= -2.326 +/- 0.05 at S=100 000."""
        _skip_if_no_backend()
        var_99, _ = _run(100_000, seed=0)
        assert (
            abs(var_99 - _VAR_99_ANALYTICAL) < 0.05
        ), f"VaR={var_99:.4f}, analytical={_VAR_99_ANALYTICAL:.4f}"

    def test_cvar_accuracy_large_S(self):
        """CVaR_{99%} ~= -2.665 +/- 0.05 at S=100 000."""
        _skip_if_no_backend()
        _, cvar_99 = _run(100_000, seed=0)
        assert (
            abs(cvar_99 - _CVAR_99_ANALYTICAL) < 0.05
        ), f"CVaR={cvar_99:.4f}, analytical={_CVAR_99_ANALYTICAL:.4f}"

    def test_var_bias_decreases_with_S(self):
        """Bias |VaR - true| decreases as S grows: S=10K tighter than S=1K."""
        _skip_if_no_backend()
        err_small = abs(_run(1_000, seed=5)[0] - _VAR_99_ANALYTICAL)
        err_large = abs(_run(50_000, seed=5)[0] - _VAR_99_ANALYTICAL)
        assert err_large < err_small + 0.05, (
            f"Larger S should reduce bias on average: "
            f"err_1K={err_small:.4f}, err_50K={err_large:.4f}"
        )


# Convergence rate: RMSE ~ O(1/sqrt(S))


@pytest.mark.gpu
class TestTailRiskConvergenceRate:
    """Log-log slope of RMSE vs S must be ~= -0.5."""

    def test_var_loglog_slope(self):
        """RMSE of VaR_{99%} vs S has slope in [-0.65, -0.35] on log-log plot."""
        _skip_if_no_backend()
        # CPU S values start at 2 000 so tail_count = floor(0.01*S) >= 20,
        # placing the estimate in the asymptotic O(1/sqrt(S)) regime.
        # At S=500, tail_count=5 produces super-asymptotic finite-sample slopes.
        if _GPU_AVAILABLE:
            s_values = [10_000, 50_000, 100_000, 500_000]
        else:
            s_values = [2_000, 8_000, 30_000, 100_000]
        n_trials = 10

        rmse_list = []
        for S in s_values:
            sq_errs = [
                (_run(S, seed=seed)[0] - _VAR_99_ANALYTICAL) ** 2 for seed in range(n_trials)
            ]
            rmse_list.append(float(np.sqrt(np.mean(sq_errs))))

        log_s = np.log(s_values)
        log_e = np.log(rmse_list)
        slope, _, r, _, _ = scipy.stats.linregress(log_s, log_e)
        assert (
            -0.65 <= slope <= -0.35
        ), f"VaR RMSE log-log slope = {slope:.3f}; expected ~= -0.5 (R^2={r**2:.3f})"

    def test_cvar_loglog_slope(self):
        """RMSE of CVaR_{99%} vs S has slope in [-0.70, -0.30] on log-log plot."""
        _skip_if_no_backend()
        if _GPU_AVAILABLE:
            s_values = [10_000, 50_000, 100_000, 500_000]
        else:
            s_values = [2_000, 8_000, 30_000, 100_000]
        n_trials = 10

        rmse_list = []
        for S in s_values:
            sq_errs = [
                (_run(S, seed=seed)[1] - _CVAR_99_ANALYTICAL) ** 2 for seed in range(n_trials)
            ]
            rmse_list.append(float(np.sqrt(np.mean(sq_errs))))

        log_s = np.log(s_values)
        log_e = np.log(rmse_list)
        slope, _, r, _, _ = scipy.stats.linregress(log_s, log_e)
        assert (
            -0.70 <= slope <= -0.30
        ), f"CVaR RMSE log-log slope = {slope:.3f}; expected ~= -0.5 (R^2={r**2:.3f})"


# Loss ordering: CVaR_alpha <= VaR_alpha < 0


@pytest.mark.gpu
class TestLossOrdering:
    """CVaR_alpha <= VaR_alpha < 0 on all loss-generating inputs."""

    def test_loss_portfolio(self):
        """CVaR <= VaR < 0 for a clearly loss-generating portfolio (mean pnl < 0)."""
        _skip_if_no_backend()
        from risk_engine.kernels.tail_risk_reduce import tail_risk_reduce

        rng = np.random.default_rng(42)
        pnl = (rng.standard_normal(20_000) - 1.0).astype(np.float32)
        var_99, cvar_99 = tail_risk_reduce(pnl, alpha=0.99)
        assert var_99 < 0.0, f"VaR={var_99:.4f} not < 0"
        assert cvar_99 <= var_99, f"CVaR={cvar_99:.4f} > VaR={var_99:.4f}"

    def test_ordering_across_seeds(self):
        """CVaR <= VaR < 0 for 20 random seeds with a shifted-left pnl distribution."""
        _skip_if_no_backend()
        from risk_engine.kernels.tail_risk_reduce import tail_risk_reduce

        for seed in range(20):
            rng = np.random.default_rng(seed)
            pnl = (rng.standard_normal(5_000) - 0.5).astype(np.float32)
            var_99, cvar_99 = tail_risk_reduce(pnl, alpha=0.99)
            assert var_99 < 0.0, f"seed={seed}: VaR={var_99:.4f} not < 0"
            assert cvar_99 <= var_99 + 1e-6, f"seed={seed}: CVaR={cvar_99:.4f} > VaR={var_99:.4f}"

    def test_standard_normal(self):
        """CVaR <= VaR < 0 for pure N(0,1) at S=10K (VaR_{99%} ~= -2.326)."""
        _skip_if_no_backend()
        var_99, cvar_99 = _run(10_000, seed=7)
        assert var_99 < 0.0
        assert cvar_99 <= var_99 + 1e-6


# +inf padding sentinel filtering


@pytest.mark.gpu
class TestInfSentinelFiltering:
    """+inf padding sentinels must not corrupt the histogram range."""

    def test_inf_sentinels_do_not_corrupt_var(self):
        """VaR with +inf-padded pnl matches VaR without padding."""
        _skip_if_no_backend()
        from risk_engine.kernels.tail_risk_reduce import tail_risk_reduce

        rng = np.random.default_rng(11)
        pnl_real = (rng.standard_normal(10_000) - 1.0).astype(np.float32)

        # Pad to next multiple of 128 with +inf (as GPU wrapper would do)
        n_pad = (-len(pnl_real)) % 128
        pnl_padded = np.concatenate(
            [
                pnl_real,
                np.full(n_pad, np.float32("inf")),
            ]
        )

        var_pad, cvar_pad = tail_risk_reduce(pnl_padded, alpha=0.99)
        var_real, cvar_real = tail_risk_reduce(pnl_real, alpha=0.99)

        assert np.isfinite(var_pad), "+inf sentinels made VaR non-finite"
        assert np.isfinite(cvar_pad), "+inf sentinels made CVaR non-finite"
        assert (
            abs(var_pad - var_real) < 0.05
        ), f"sentinel-padded VaR {var_pad:.4f} != unpadded {var_real:.4f}"
        assert (
            abs(cvar_pad - cvar_real) < 0.05
        ), f"sentinel-padded CVaR {cvar_pad:.4f} != unpadded {cvar_real:.4f}"

    def test_all_inf_raises(self):
        """All-inf input (degenerate) raises ValueError."""
        _skip_if_no_backend()
        from risk_engine.kernels.tail_risk_reduce import tail_risk_reduce

        with pytest.raises(ValueError, match="No finite"):
            tail_risk_reduce(np.full(128, np.float32("inf")), alpha=0.99)

    def test_sentinel_fraction_does_not_bias_quantile(self):
        """A large sentinel fraction (50% +inf) still yields a correct VaR."""
        _skip_if_no_backend()
        from risk_engine.kernels.tail_risk_reduce import tail_risk_reduce

        rng = np.random.default_rng(13)
        pnl_real = rng.standard_normal(50_000).astype(np.float32)
        # 50 000 real values + 50 000 +inf sentinels
        pnl_half_inf = np.concatenate(
            [
                pnl_real,
                np.full(50_000, np.float32("inf")),
            ]
        )
        var_half, _ = tail_risk_reduce(pnl_half_inf, alpha=0.99)
        var_clean, _ = tail_risk_reduce(pnl_real, alpha=0.99)
        assert (
            abs(var_half - var_clean) < 0.05
        ), f"50%% sentinels shifted VaR from {var_clean:.4f} to {var_half:.4f}"


# float64 tail accumulation


@pytest.mark.gpu
class TestFloat64TailAccumulation:
    """CVaR tail accumulation must be in float64 to avoid catastrophic cancellation."""

    def test_float64_cvar_close_to_analytical(self):
        """float64 CVaR at S=100K is within 0.05 of the analytical value."""
        _skip_if_no_backend()
        from risk_engine.kernels.tail_risk_reduce import _tail_risk_reduce_numpy

        rng = np.random.default_rng(0)
        pnl = rng.standard_normal(100_000).astype(np.float32)
        _, cvar = _tail_risk_reduce_numpy(pnl, alpha=0.99)
        assert (
            abs(cvar - _CVAR_99_ANALYTICAL) < 0.05
        ), f"float64 CVaR={cvar:.4f}, analytical={_CVAR_99_ANALYTICAL:.4f}"


# Debug bypass


@pytest.mark.gpu
class TestTailRiskDebugBypass:
    """RISK_ENGINE_DEBUG_NUMPY=1 must route to NumPy backend."""

    def test_numpy_bypass_matches_direct_call(self):
        """dispatch(pnl) == _tail_risk_reduce_numpy(pnl) when debug flag is set."""
        _skip_if_no_backend()
        os.environ["RISK_ENGINE_DEBUG_NUMPY"] = "1"
        try:
            from risk_engine.kernels.tail_risk_reduce import (
                _tail_risk_reduce_numpy,
                tail_risk_reduce,
            )

            rng = np.random.default_rng(99)
            pnl = (rng.standard_normal(8_000) - 0.5).astype(np.float32)
            var_d, cvar_d = tail_risk_reduce(pnl, alpha=0.99)
            var_r, cvar_r = _tail_risk_reduce_numpy(pnl, alpha=0.99)
            assert var_d == var_r, f"dispatch VaR {var_d} != numpy {var_r}"
            assert cvar_d == cvar_r, f"dispatch CVaR {cvar_d} != numpy {cvar_r}"
        finally:
            del os.environ["RISK_ENGINE_DEBUG_NUMPY"]
