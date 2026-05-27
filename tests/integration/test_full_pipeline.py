"""
End-to-end integration tests for the GPU risk pipeline.

Gate: RISK_ENGINE_DEBUG_NUMPY=1 python -m pytest tests/integration/test_full_pipeline.py -v

Tests verify correctness of the full chain:
  returns → Cholesky (load_returns)
         → corr_path_gen (scenario generation)
         → batched_payoff (terminal P&L)
         → tail_risk_reduce (VaR / CVaR)
         → RiskReport (sensitivity, terminal deltas)
         → CVaROptimizer (augmented Lagrangian)
         → efficient frontier

All tests run on CPU via RISK_ENGINE_DEBUG_NUMPY=1 (macOS debug path).
"""

from __future__ import annotations

import os

import numpy as np
import pytest

_DEBUG = os.environ.get("RISK_ENGINE_DEBUG_NUMPY", "0") == "1"

_HAS_GPU = False
try:
    import torch

    _HAS_GPU = torch.cuda.is_available()
except ModuleNotFoundError:
    pass

_CAN_RUN = _DEBUG or _HAS_GPU


def _skip():
    if not _CAN_RUN:
        pytest.skip(
            "CUDA GPU not available and RISK_ENGINE_DEBUG_NUMPY not set. "
            "Run: RISK_ENGINE_DEBUG_NUMPY=1 pytest tests/integration/"
        )


# Shared synthetic dataset  (N=5, T=120, S=1000)


def _make_dataset(N: int = 5, T: int = 120, S: int = 1_000, seed: int = 7):
    rng = np.random.default_rng(seed)

    # Daily log-returns: N(0, σ) with σ ≈ 1% per day
    returns = rng.standard_normal((T, N)) * 0.01

    # Positions: mix of long and short
    positions = np.array([1.0, -0.5, 0.8, -0.3, 0.6], dtype=np.float32)[:N]

    # All EQUITY for simplicity (type 0)
    instrument_types = np.zeros(N, dtype=np.int32)

    # params [N, 4]: strike K, expiry T, rate r, spot S0
    params = np.column_stack(
        [
            np.ones(N) * 100.0,  # strike (unused for EQUITY)
            np.ones(N) * 1.0,  # expiry
            np.ones(N) * 0.05,  # rate
            np.ones(N) * 100.0,  # S0
        ]
    ).astype(np.float32)

    # Expected returns (annualised daily mean × 252)
    mu = (returns.mean(axis=0) * 252).astype(np.float64)

    return dict(
        returns=returns,
        positions=positions,
        instrument_types=instrument_types,
        params=params,
        mu=mu,
        N=N,
        S=S,
    )


# RiskEngine integration tests


@pytest.mark.gpu
class TestRiskEnginePipeline:
    """Full pipeline correctness tests via RiskEngine."""

    def test_loss_ordering(self):
        """CVaR_alpha <= VaR_alpha < 0 holds on synthetic returns."""
        _skip()
        from risk_engine.engine import RiskEngine

        d = _make_dataset()
        engine = RiskEngine(n_scenarios=d["S"], confidence=0.99, seed=42)
        engine.load_positions(d["positions"], d["instrument_types"], d["params"])
        engine.load_returns(d["returns"])

        report = engine.compute_risk_report()

        assert (
            report.cvar_99 <= report.var_99
        ), f"CVaR={report.cvar_99:.4f} > VaR={report.var_99:.4f}"
        assert (
            report.var_99 < 0.0
        ), f"VaR={report.var_99:.4f} is non-negative (should be negative for loss portfolio)"

    def test_buffers_preallocated(self):
        """Working buffers are allocated by load_positions, before compute_risk_report."""
        _skip()
        from risk_engine.engine import RiskEngine

        d = _make_dataset()
        engine = RiskEngine(n_scenarios=d["S"], confidence=0.99, seed=42)
        engine.load_positions(d["positions"], d["instrument_types"], d["params"])

        # Buffers must be pre-allocated at this point
        assert engine._Z is not None and engine._Z.shape == (d["S"], d["N"])
        assert engine._R is not None and engine._R.shape == (d["S"], d["N"])
        assert engine._pnl_matrix is not None and engine._pnl_matrix.shape == (
            d["S"],
            d["N"],
        )
        assert engine._deltas is not None and engine._deltas.shape == (d["S"], d["N"])
        assert engine._pnl is not None and engine._pnl.shape == (d["S"],)

    def test_report_fields_complete(self):
        """RiskReport contains all documented fields with correct shapes."""
        _skip()
        from risk_engine.engine import RiskEngine

        d = _make_dataset()
        engine = RiskEngine(n_scenarios=d["S"], confidence=0.99, seed=42)
        engine.load_positions(d["positions"], d["instrument_types"], d["params"])
        engine.load_returns(d["returns"])

        report = engine.compute_risk_report()

        assert isinstance(report.var_99, float)
        assert isinstance(report.cvar_99, float)
        assert report.pnl.shape == (d["S"],)
        assert len(report.sensitivity_df) == d["N"]
        assert len(report.terminal_deltas_df) == d["N"]
        assert "sensitivity" in report.sensitivity_df.columns
        assert "avg_terminal_delta" in report.terminal_deltas_df.columns

    def test_sensitivity_finite(self):
        """Marginal CVaR sensitivities are finite for non-zero positions."""
        _skip()
        from risk_engine.engine import RiskEngine

        d = _make_dataset()
        engine = RiskEngine(n_scenarios=d["S"], confidence=0.99, seed=42)
        engine.load_positions(d["positions"], d["instrument_types"], d["params"])
        engine.load_returns(d["returns"])

        report = engine.compute_risk_report()
        sens = report.sensitivity_df["sensitivity"].values

        assert np.all(np.isfinite(sens)), f"Non-finite sensitivities: {sens}"

    def test_pnl_histogram_figure_produced(self):
        """plot_pnl_histogram returns a Plotly figure without error."""
        _skip()
        import plotly.graph_objects as go

        from risk_engine.engine import RiskEngine

        d = _make_dataset()
        engine = RiskEngine(n_scenarios=d["S"], confidence=0.99, seed=42)
        engine.load_positions(d["positions"], d["instrument_types"], d["params"])
        engine.load_returns(d["returns"])
        report = engine.compute_risk_report()

        fig = engine.plot_pnl_histogram(report)
        assert isinstance(fig, go.Figure)

    def test_risk_attribution_figure_produced(self):
        """plot_risk_attribution returns a Plotly figure without error."""
        _skip()
        import plotly.graph_objects as go

        from risk_engine.engine import RiskEngine

        d = _make_dataset()
        engine = RiskEngine(n_scenarios=d["S"], confidence=0.99, seed=42)
        engine.load_positions(d["positions"], d["instrument_types"], d["params"])
        engine.load_returns(d["returns"])
        report = engine.compute_risk_report()

        fig = engine.plot_risk_attribution(report)
        assert isinstance(fig, go.Figure)


# CVaROptimizer integration tests


@pytest.mark.gpu
class TestOptimizerPipeline:
    """CVaROptimizer correctness tests."""

    def _make_optimizer(self, d: dict):
        """Build a CVaROptimizer from dataset fixtures."""
        from risk_engine.engine import RiskEngine
        from risk_engine.optimizer import CVaROptimizer

        engine = RiskEngine(n_scenarios=d["S"], confidence=0.99, seed=99)
        engine.load_positions(d["positions"], d["instrument_types"], d["params"])
        engine.load_returns(d["returns"])

        # Draw a fixed Z for the optimizer (different rng from engine)
        rng_opt = np.random.default_rng(2024)
        Z = rng_opt.standard_normal((d["S"], d["N"])).astype(np.float32)

        optimizer = CVaROptimizer(
            L=engine._L,
            Z=Z,
            instrument_types=d["instrument_types"],
            params=d["params"],
            alpha=0.99,
        )
        return optimizer

    def test_optimizer_returns_result(self):
        """optimize() completes and returns an OptimizationResult."""
        _skip()
        from risk_engine.optimizer import OptimizationResult

        d = _make_dataset(S=1_000)
        opt = self._make_optimizer(d)

        w_init = np.zeros(d["N"], dtype=np.float64)
        mu = d["mu"]
        # Set budget to unconstrained (very loose): CVaR should be below budget
        B = -0.5  # loose CVaR budget

        result = opt.optimize(
            w_init,
            mu,
            B=B,
            C=1.0,
            n_outer=5,
            n_inner=5,
            lr=1e-3,
            rho_init=1.0,
            rho_scale=1.5,
        )

        assert isinstance(result, OptimizationResult)
        assert result.w.shape == (d["N"],)
        assert np.isfinite(result.cvar)
        assert np.isfinite(result.expected_return)

    def test_l1_constraint_satisfied(self):
        """‖w‖₁ ≤ C + ε after optimisation (L1 projection active)."""
        _skip()
        d = _make_dataset(S=1_000)
        opt = self._make_optimizer(d)

        C = 1.0
        w_init = np.ones(d["N"], dtype=np.float64) * 0.1
        mu = d["mu"]
        B = -0.5

        result = opt.optimize(
            w_init,
            mu,
            B=B,
            C=C,
            n_outer=5,
            n_inner=5,
            lr=5e-4,
        )

        l1_norm = float(np.sum(np.abs(result.w)))
        assert l1_norm <= C + 1e-4, f"‖w‖₁ = {l1_norm:.4f} exceeds C={C}"

    def test_efficient_frontier_monotone(self):
        """Expected return weakly increases as CVaR budget loosens."""
        _skip()
        d = _make_dataset(S=1_000)
        opt = self._make_optimizer(d)

        w_init = np.zeros(d["N"], dtype=np.float64)
        mu = np.abs(d["mu"]) + 0.01  # ensure positive expected returns
        # Budget range from tight to loose (more negative = tighter constraint)
        budgets = np.linspace(-3.0, -0.5, 5).tolist()

        points = opt.efficient_frontier(
            w_init,
            mu,
            budgets,
            C=1.0,
            n_outer=3,
            n_inner=3,
            lr=5e-4,
        )

        assert len(points) == 5
        exp_rets = [p[1] for p in points]
        # Each loosening of the budget should not decrease expected return
        for i in range(len(exp_rets) - 1):
            assert exp_rets[i] <= exp_rets[i + 1] + 0.2, (
                f"Frontier non-monotone at step {i}: "
                f"{exp_rets[i]:.4f} > {exp_rets[i + 1]:.4f} + tolerance"
            )

    def test_efficient_frontier_figure(self):
        """plot_efficient_frontier produces a Plotly figure from optimizer output."""
        _skip()
        import plotly.graph_objects as go

        from risk_engine.engine import RiskEngine

        d = _make_dataset(S=1_000)
        opt = self._make_optimizer(d)

        w_init = np.zeros(d["N"], dtype=np.float64)
        mu = np.abs(d["mu"]) + 0.01
        budgets = [-2.5, -1.5, -0.8]

        points = opt.efficient_frontier(
            w_init,
            mu,
            budgets,
            C=1.0,
            n_outer=3,
            n_inner=3,
            lr=5e-4,
        )

        engine = RiskEngine(n_scenarios=d["S"], confidence=0.99, seed=42)
        engine.load_positions(d["positions"], d["instrument_types"], d["params"])
        engine.load_returns(d["returns"])

        fig = engine.plot_efficient_frontier(points)
        assert isinstance(fig, go.Figure)
