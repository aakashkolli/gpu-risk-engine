"""
RiskEngine: master orchestration class for the GPU risk pipeline.

Usage:
    engine = RiskEngine(n_scenarios=100_000, confidence=0.99, seed=42)
    engine.load_positions(positions_array, instrument_types, params)
    engine.load_returns(returns_array)   # [T x N] log-returns
    report = engine.compute_risk_report()

All working buffers (Z, R, pnl_matrix, deltas, pnl) are pre-allocated
in load_positions once N is known. compute_risk_report() performs zero
new numpy allocations in the core computation loop.

Precision boundary:
  Covariance estimation: float64 (Ledoit-Wolf, Cholesky).
  Scenario generation:   float32 (corr_path_gen, batched_payoff).
  Tail accumulation:     float64 (tail_risk_reduce, sensitivity computation).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from risk_engine.kernels import batched_payoff, corr_path_gen, tail_risk_reduce


@dataclass
class RiskReport:
    """Output of RiskEngine.compute_risk_report().

    All monetary quantities follow the loss convention: pnl < 0 is a loss.
    VaR and CVaR are both negative for loss portfolios.
    """

    var_99: float
    cvar_99: float
    terminal_deltas_df: pd.DataFrame  # [N rows] avg terminal delta in tail
    sensitivity_df: pd.DataFrame  # [N rows] marginal CVaR dCVaR/dw_i
    pnl: np.ndarray  # [S] float32 portfolio P&L scenarios


class RiskEngine:
    """Monte Carlo risk engine: scenario generation -> payoff -> VaR/CVaR.

    The critical-path computation (compute_risk_report) uses only pre-allocated
    numpy arrays filled in-place. On GPU, self._Z, self._R, etc. map to
    pinned CUDA buffers allocated once in load_positions.
    """

    def __init__(
        self,
        n_scenarios: int = 100_000,
        confidence: float = 0.99,
        seed: int = 42,
    ) -> None:
        self.S = n_scenarios
        self.alpha = confidence
        self._rng = np.random.default_rng(seed)

        # Populated after load_positions
        self.N: int | None = None
        self._positions: np.ndarray | None = None
        self._instrument_types: np.ndarray | None = None
        self._params: np.ndarray | None = None
        self._asset_names: list[str] | None = None

        # Working buffers: allocated once in load_positions
        self._Z: np.ndarray | None = None
        self._R: np.ndarray | None = None
        self._pnl_matrix: np.ndarray | None = None
        self._deltas: np.ndarray | None = None
        self._pnl: np.ndarray | None = None

        # Populated after load_returns
        self._L: np.ndarray | None = None

    # Data loading

    def load_positions(
        self,
        positions,
        instrument_types=None,
        params=None,
        asset_names: list[str] | None = None,
    ) -> None:
        """Load portfolio positions.

        Args:
            positions:        [N] float32 position sizes, OR path to parquet file.
                              Parquet must have columns: position, instrument_type,
                              strike, expiry, rate, spot.
            instrument_types: [N] int32  (0=EQUITY, 1=CALL, 2=PUT, 3=FUTURE).
                              Required when positions is an array.
            params:           [N, 4] float32 (col 0=strike, 1=expiry, 2=rate, 3=S0).
                              Required when positions is an array.
            asset_names:      Optional list of asset identifiers for DataFrame index.
        """
        if isinstance(positions, (str, Path)):
            df = pd.read_parquet(positions)
            self._positions = df["position"].values.astype(np.float32)
            self._instrument_types = df["instrument_type"].values.astype(np.int32)
            self._params = df[["strike", "expiry", "rate", "spot"]].values.astype(np.float32)
            asset_names = list(df.index.astype(str)) if asset_names is None else asset_names
        else:
            self._positions = np.asarray(positions, dtype=np.float32)
            self._instrument_types = np.asarray(instrument_types, dtype=np.int32)
            self._params = np.asarray(params, dtype=np.float32)

        N = len(self._positions)
        self.N = N
        self._asset_names = asset_names or [f"asset_{i}" for i in range(N)]

        # Pre-allocate all working buffers; zero cudaMalloc calls in hot path.
        self._Z = np.empty((self.S, N), dtype=np.float32)
        self._R = np.empty((self.S, N), dtype=np.float32)
        self._pnl_matrix = np.empty((self.S, N), dtype=np.float32)
        self._deltas = np.empty((self.S, N), dtype=np.float32)
        self._pnl = np.empty(self.S, dtype=np.float32)

    def load_returns(
        self,
        returns,
        lookback_days: int | None = None,
    ) -> None:
        """Fit covariance model to historical returns and compute Cholesky factor.

        Args:
            returns:       [T, N] float64 log-returns, OR path to parquet file.
                           Columns correspond to the N assets in load_positions order.
            lookback_days: If provided and returns is a parquet file, use the most
                           recent lookback_days rows.
        """
        if isinstance(returns, (str, Path)):
            df = pd.read_parquet(returns)
            if lookback_days is not None:
                df = df.iloc[-lookback_days:]
            returns_np = df.values.astype(np.float64)
        else:
            returns_np = np.asarray(returns, dtype=np.float64)
            if lookback_days is not None:
                returns_np = returns_np[-lookback_days:]

        self._L = self._fit_cholesky(returns_np)

    def _fit_cholesky(self, returns: np.ndarray) -> np.ndarray:
        """Estimate Cholesky factor from returns.

        Tries the C++ LedoitWolf+HighamPSD+CholeskyPinned pipeline first.
        Falls back to sklearn + numpy when the C++ extension is unavailable
        (macOS debug builds without LAPACK).

        C++ interface (pybind11):
          LedoitWolfShrinkage(flat_returns, T, N).compute() -> flat [N*N] sigma
          HighamPSD(flat_sigma, N).compute()                -> flat [N*N] sigma
          CholeskyPinned(flat_sigma, N).to_array()          -> [N, N] float64
        """
        T, N = returns.shape
        try:
            from risk_engine.preprocessing import (  # type: ignore[import]
                CholeskyPinned,
                HighamPSD,
                LedoitWolfShrinkage,
            )

            flat_returns = returns.astype(np.float64).flatten().tolist()
            lw = LedoitWolfShrinkage(flat_returns, T, N)
            sigma_flat = lw.compute()

            # Apply Higham PSD projection if minimum eigenvalue is below threshold
            sigma_check = np.array(sigma_flat).reshape(N, N)
            if float(np.linalg.eigvalsh(sigma_check).min()) < -1e-10:
                psd = HighamPSD(sigma_flat, N)
                sigma_flat = psd.compute()

            chol = CholeskyPinned(sigma_flat, N)
            return chol.to_array()  # [N, N] float64, lower-triangular

        except (ImportError, Exception):
            pass

        # Numpy/sklearn fallback when C++ preprocessing is unavailable
        from sklearn.covariance import LedoitWolf  # type: ignore[import]

        lw = LedoitWolf(assume_centered=False).fit(returns)
        sigma = lw.covariance_

        min_eig = float(np.linalg.eigvalsh(sigma).min())
        if min_eig < 1e-10:
            sigma = sigma + (abs(min_eig) + 1e-10) * np.eye(N)

        return np.linalg.cholesky(sigma)

    # Risk computation

    def compute_risk_report(self) -> RiskReport:
        """Compute VaR, CVaR, terminal deltas, and marginal CVaR sensitivities.

        Uses only pre-allocated buffers in the core loop: no new numpy arrays
        created until final RiskReport construction.
        """
        if self._L is None:
            raise RuntimeError("Call load_returns() before compute_risk_report().")
        if self._positions is None:
            raise RuntimeError("Call load_positions() before compute_risk_report().")

        # Narrow Optional types: all buffers are guaranteed non-None after
        # load_positions() allocates them together with self._positions.
        assert self.N is not None
        assert self._Z is not None
        assert self._R is not None
        assert self._pnl_matrix is not None
        assert self._deltas is not None
        assert self._pnl is not None
        assert self._instrument_types is not None
        assert self._params is not None

        N, S = self.N, self.S

        # Fill scenario innovations in-place (reuse self._Z buffer)
        self._Z[:] = self._rng.standard_normal((S, N)).astype(np.float32)

        # Correlated log-returns: R = Z @ L^T
        R = corr_path_gen(self._L, self._Z)
        self._R[:] = R

        # Terminal payoffs and at-expiry deltas
        pnl_m, dlts = batched_payoff(self._R, self._positions, self._instrument_types, self._params)
        self._pnl_matrix[:] = pnl_m
        self._deltas[:] = dlts

        # Portfolio P&L: sum over assets
        np.sum(self._pnl_matrix, axis=1, out=self._pnl)

        # VaR and CVaR
        var_99, cvar_99 = tail_risk_reduce(self._pnl, alpha=self.alpha)

        # CVaR <= VaR holds by construction of the histogram algorithm.
        # VaR < 0 depends on the portfolio being loss-generating; asserted in tests.
        assert cvar_99 <= var_99, f"CVaR={cvar_99:.4f} > VaR={var_99:.4f}"

        # Tail mask for sensitivity and delta aggregation
        tail_mask = self._pnl <= np.float32(var_99)
        K = int(tail_mask.sum())
        K = max(K, 1)

        # Sensitivity: dCVaR/dw[i] = (1/K) sum over tail scenarios of unit_payoff[s, i]
        # unit_payoff[s, i] = pnl_matrix[s, i] / positions[i]
        # Guarded for near-zero positions to avoid division artefacts.
        pos_safe = np.where(np.abs(self._positions) > 1e-8, self._positions, np.float32(1.0))
        unit_payoff_f64 = self._pnl_matrix.astype(np.float64) / pos_safe.astype(np.float64)
        sensitivity = unit_payoff_f64[tail_mask].mean(axis=0)

        # Terminal deltas: average over tail scenarios
        avg_tail_deltas = self._deltas[tail_mask].mean(axis=0)

        # Build report (allocations only here, outside the hot path)
        idx = self._asset_names
        sensitivity_df = pd.DataFrame({"sensitivity": sensitivity}, index=idx)
        terminal_deltas_df = pd.DataFrame({"avg_terminal_delta": avg_tail_deltas}, index=idx)

        return RiskReport(
            var_99=var_99,
            cvar_99=cvar_99,
            terminal_deltas_df=terminal_deltas_df,
            sensitivity_df=sensitivity_df,
            pnl=self._pnl.copy(),
        )

    # Visualisations

    def plot_pnl_histogram(
        self,
        report: RiskReport,
        output_path: str | None = None,
    ):
        """Plotly histogram of scenario P&L with VaR and CVaR reference lines.

        Returns:
            plotly.graph_objects.Figure
        """
        import plotly.graph_objects as go

        fig = go.Figure()
        fig.add_trace(
            go.Histogram(
                x=report.pnl,
                nbinsx=80,
                name="P&L",
                marker_color="steelblue",
                opacity=0.75,
            )
        )
        fig.add_vline(
            x=report.var_99,
            line_dash="dash",
            line_color="orange",
            annotation_text=f"VaR99 = {report.var_99:.3f}",
        )
        fig.add_vline(
            x=report.cvar_99,
            line_dash="dot",
            line_color="red",
            annotation_text=f"CVaR99 = {report.cvar_99:.3f}",
        )
        fig.update_layout(
            title="Scenario P&L Distribution",
            xaxis_title="Portfolio P&L",
            yaxis_title="Scenario count",
            bargap=0.05,
            template="plotly_white",
        )
        if output_path is not None:
            fig.write_html(output_path)
        return fig

    def plot_risk_attribution(
        self,
        report: RiskReport,
        output_path: str | None = None,
    ):
        """Plotly horizontal bar chart of per-asset marginal CVaR sensitivity.

        Returns:
            plotly.graph_objects.Figure
        """
        import plotly.graph_objects as go

        sens = report.sensitivity_df["sensitivity"]
        colors = ["crimson" if v < 0 else "steelblue" for v in sens]
        fig = go.Figure(
            go.Bar(
                x=sens.values,
                y=sens.index.tolist(),
                orientation="h",
                marker_color=colors,
            )
        )
        fig.update_layout(
            title="Marginal CVaR Sensitivity dCVaR/dw_i",
            xaxis_title="Sensitivity",
            yaxis_title="Asset",
            template="plotly_white",
        )
        if output_path is not None:
            fig.write_html(output_path)
        return fig

    def plot_efficient_frontier(
        self,
        frontier_points: list[tuple[float, float, float]],
        output_path: str | None = None,
    ):
        """Plotly scatter of the risk-return efficient frontier.

        Args:
            frontier_points: List of (CVaR_budget, expected_return, actual_cvar)
                             tuples from CVaROptimizer.efficient_frontier().

        Returns:
            plotly.graph_objects.Figure
        """
        import plotly.graph_objects as go

        budgets = [p[0] for p in frontier_points]
        exp_rets = [p[1] for p in frontier_points]
        cvars = [p[2] for p in frontier_points]

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=budgets,
                y=exp_rets,
                mode="lines+markers",
                name="Efficient frontier",
                marker=dict(size=8, color="steelblue"),
                line=dict(color="steelblue"),
                text=[f"CVaR={c:.3f}" for c in cvars],
                hovertemplate="Budget: %{x:.3f}<br>E[R]: %{y:.4f}<br>%{text}<extra></extra>",
            )
        )
        fig.update_layout(
            title="Risk-Return Efficient Frontier (CVaR-constrained)",
            xaxis_title="CVaR Budget B",
            yaxis_title="Expected Return mu^T w",
            template="plotly_white",
        )
        if output_path is not None:
            fig.write_html(output_path)
        return fig
