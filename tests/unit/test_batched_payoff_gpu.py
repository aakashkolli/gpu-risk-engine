"""
batched_payoff GPU kernel tests.

Validates that the Triton kernel output matches the NumPy reference implementation
for all instrument types, and that the RISK_ENGINE_DEBUG_NUMPY=1 bypass routes to
the NumPy backend.

All tests are marked gpu; they skip when no CUDA GPU is available and
RISK_ENGINE_DEBUG_NUMPY is not set.
"""

import os

import numpy as np
import pytest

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


def _skip_if_no_backend():
    if not _CAN_RUN:
        pytest.skip("CUDA GPU not available and RISK_ENGINE_DEBUG_NUMPY not set.")


# Helpers


def _make_mixed_portfolio(N: int, S: int, seed: int = 42):
    """Return (R, positions, instrument_types, params) for an N-asset portfolio."""
    rng = np.random.default_rng(seed)
    R = rng.standard_normal((S, N)).astype(np.float32)
    positions = rng.uniform(0.5, 2.0, N).astype(np.float32)
    instrument_types = (np.arange(N) % 4).astype(np.int32)
    # params: [strike K, expiry T, rate r, spot S0]
    strikes = rng.uniform(90.0, 110.0, N).astype(np.float32)
    T_vals = np.full(N, 1.0, dtype=np.float32)
    r_vals = np.full(N, 0.05, dtype=np.float32)
    s0_vals = np.full(N, 100.0, dtype=np.float32)
    params = np.column_stack([strikes, T_vals, r_vals, s0_vals]).astype(np.float32)
    return R, positions, instrument_types, params


# Tests


@pytest.mark.gpu
class TestBatchedPayoffShape:
    def test_output_shapes(self):
        _skip_if_no_backend()
        from risk_engine.kernels.batched_payoff import batched_payoff

        N, S = 8, 200
        R, pos, it, params = _make_mixed_portfolio(N, S)
        pnl, deltas = batched_payoff(R, pos, it, params)
        assert pnl.shape == (S, N), f"pnl: expected ({S},{N}), got {pnl.shape}"
        assert deltas.shape == (S, N), f"deltas: expected ({S},{N}), got {deltas.shape}"

    def test_output_dtype_float32(self):
        _skip_if_no_backend()
        from risk_engine.kernels.batched_payoff import batched_payoff

        N, S = 8, 200
        R, pos, it, params = _make_mixed_portfolio(N, S)
        pnl, deltas = batched_payoff(R, pos, it, params)
        assert pnl.dtype == np.float32, f"pnl dtype: expected float32, got {pnl.dtype}"
        assert deltas.dtype == np.float32, f"deltas dtype: expected float32, got {deltas.dtype}"


@pytest.mark.gpu
class TestBatchedPayoffCorrectness:
    """Triton kernel must match NumPy reference within float32 precision."""

    def _check_against_numpy(self, N: int, S: int, seed: int = 0):
        from risk_engine.kernels.batched_payoff import (
            _batched_payoff_numpy,
            batched_payoff,
        )

        R, pos, it, params = _make_mixed_portfolio(N, S, seed)
        pnl_ref, deltas_ref = _batched_payoff_numpy(R, pos, it, params)
        pnl_gpu, deltas_gpu = batched_payoff(R, pos, it, params)
        max_pnl_err = float(np.max(np.abs(pnl_gpu - pnl_ref)))
        max_delta_err = float(np.max(np.abs(deltas_gpu - deltas_ref)))
        return max_pnl_err, max_delta_err

    def test_pnl_matches_numpy(self):
        _skip_if_no_backend()
        max_err, _ = self._check_against_numpy(N=16, S=500)
        assert max_err < 1e-4, f"PnL max error vs NumPy: {max_err:.2e}"

    def test_deltas_match_numpy(self):
        _skip_if_no_backend()
        _, max_err = self._check_against_numpy(N=16, S=500)
        assert max_err < 1e-5, f"Deltas max error vs NumPy: {max_err:.2e}"

    @pytest.mark.parametrize("N", [4, 32, 64, 128])
    def test_various_portfolio_sizes(self, N):
        _skip_if_no_backend()
        max_pnl, max_delta = self._check_against_numpy(N=N, S=1000, seed=N)
        assert max_pnl < 1e-4, f"N={N}: PnL max error = {max_pnl:.2e}"
        assert max_delta < 1e-5, f"N={N}: deltas max error = {max_delta:.2e}"

    def test_all_equity(self):
        """All-equity portfolio: delta must equal positions for all scenarios."""
        _skip_if_no_backend()
        from risk_engine.kernels.batched_payoff import batched_payoff

        N, S = 10, 200
        rng = np.random.default_rng(1)
        R = rng.standard_normal((S, N)).astype(np.float32)
        pos = rng.uniform(1.0, 3.0, N).astype(np.float32)
        it = np.zeros(N, dtype=np.int32)
        params = np.column_stack(
            [
                np.zeros(N, dtype=np.float32),
                np.ones(N, dtype=np.float32),
                np.zeros(N, dtype=np.float32),
                np.full(N, 100.0, dtype=np.float32),
            ]
        )
        _, deltas = batched_payoff(R, pos, it, params)
        expected = np.broadcast_to(pos[None, :], (S, N))
        np.testing.assert_allclose(deltas, expected, rtol=1e-5)

    def test_all_otm_calls_zero_pnl(self):
        """OTM calls (S_T well below K) must have zero P&L."""
        _skip_if_no_backend()
        from risk_engine.kernels.batched_payoff import batched_payoff

        N, S = 4, 100
        rng = np.random.default_rng(2)
        # Keep log-returns small and negative so S_T < S0 * 0.9 < K=200
        R = rng.uniform(-0.3, -0.1, (S, N)).astype(np.float32)
        pos = np.ones(N, dtype=np.float32)
        it = np.ones(N, dtype=np.int32)  # all CALL
        params = np.column_stack(
            [
                np.full(N, 200.0, dtype=np.float32),  # K=200, S0=100 → deep OTM
                np.ones(N, dtype=np.float32),
                np.zeros(N, dtype=np.float32),
                np.full(N, 100.0, dtype=np.float32),
            ]
        )
        pnl, deltas = batched_payoff(R, pos, it, params)
        np.testing.assert_allclose(pnl, 0.0, atol=1e-6)
        np.testing.assert_allclose(deltas, 0.0, atol=1e-6)


@pytest.mark.gpu
class TestBatchedPayoffDebugBypass:
    """RISK_ENGINE_DEBUG_NUMPY=1 must route to the NumPy backend."""

    def test_numpy_bypass_matches_reference(self):
        _skip_if_no_backend()
        os.environ["RISK_ENGINE_DEBUG_NUMPY"] = "1"
        try:
            from risk_engine.kernels.batched_payoff import (
                _batched_payoff_numpy,
                batched_payoff,
            )

            N, S = 8, 100
            R, pos, it, params = _make_mixed_portfolio(N, S, seed=5)
            pnl_disp, delta_disp = batched_payoff(R, pos, it, params)
            pnl_ref, delta_ref = _batched_payoff_numpy(R, pos, it, params)
            np.testing.assert_array_equal(pnl_disp, pnl_ref)
            np.testing.assert_array_equal(delta_disp, delta_ref)
        finally:
            del os.environ["RISK_ENGINE_DEBUG_NUMPY"]
