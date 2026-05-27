"""
batched_payoff CPU reference tests (no GPU required).

Validates terminal payoff formulas and at-expiry delta step functions
against closed-form analytical values.

Instrument payoff formulas:
  - EQUITY:  pnl = position * (S_T - S0),  delta = position
  - CALL:    pnl = position * max(S_T - K, 0),  delta = position * I(S_T > K)
  - PUT:     pnl = position * max(K - S_T, 0),  delta = -position * I(S_T < K)
  - FUTURE:  pnl = position * (S_T - F_0),  delta = position
             where F_0 = S0 * exp(r * T)  (exact; not S0 * r * T linear approx)

params layout: [N x 4] = [strike K, expiry T, rate r, spot S0]
"""

import numpy as np

PAYOFF_TOL = 1e-5  # CI gate is 1e-6; we use 1e-5 for float32 reference


def _make_inputs(instrument_types, strikes, positions, s0_vals, r_vals, T_vals, log_returns):
    """Build (R, positions, instrument_types, params) arrays from scalar lists."""
    N = len(instrument_types)
    S_s = log_returns.shape[0]
    R = np.zeros((S_s, N), dtype=np.float32)
    for n in range(N):
        R[:, n] = log_returns[:, n] if log_returns.ndim == 2 else log_returns
    params = np.column_stack(
        [
            np.asarray(strikes, dtype=np.float32),
            np.asarray(T_vals, dtype=np.float32),
            np.asarray(r_vals, dtype=np.float32),
            np.asarray(s0_vals, dtype=np.float32),
        ]
    )
    pos_arr = np.asarray(positions, dtype=np.float32)
    it_arr = np.asarray(instrument_types, dtype=np.int32)
    return R, pos_arr, it_arr, params


# Import helper: runs on CPU via NumPy reference


def _numpy_payoff(R, positions, instrument_types, params):
    from risk_engine.kernels.batched_payoff import _batched_payoff_numpy

    return _batched_payoff_numpy(R, positions, instrument_types, params)


# EQUITY


class TestEquityPayoff:
    def test_positive_return(self):
        """Positive log-return → positive P&L."""
        log_r = np.array([[0.1]], dtype=np.float32)
        R, pos, it, params = _make_inputs(
            instrument_types=[0],
            strikes=[0.0],
            positions=[1.0],
            s0_vals=[100.0],
            r_vals=[0.05],
            T_vals=[1.0],
            log_returns=log_r,
        )
        pnl, _ = _numpy_payoff(R, pos, it, params)
        s_t = 100.0 * np.exp(0.1)
        expected = 1.0 * (s_t - 100.0)
        assert abs(float(pnl[0, 0]) - expected) < PAYOFF_TOL

    def test_negative_return(self):
        log_r = np.array([[-0.2]], dtype=np.float32)
        R, pos, it, params = _make_inputs(
            instrument_types=[0],
            strikes=[0.0],
            positions=[2.0],
            s0_vals=[50.0],
            r_vals=[0.0],
            T_vals=[1.0],
            log_returns=log_r,
        )
        pnl, _ = _numpy_payoff(R, pos, it, params)
        s_t = 50.0 * np.exp(-0.2)
        expected = 2.0 * (s_t - 50.0)
        assert abs(float(pnl[0, 0]) - expected) < PAYOFF_TOL

    def test_delta_is_position(self):
        """Equity delta = position regardless of scenario."""
        rng = np.random.default_rng(0)
        log_r = rng.standard_normal((10, 1)).astype(np.float32)
        R, pos, it, params = _make_inputs(
            instrument_types=[0],
            strikes=[0.0],
            positions=[3.5],
            s0_vals=[100.0],
            r_vals=[0.0],
            T_vals=[1.0],
            log_returns=log_r,
        )
        _, deltas = _numpy_payoff(R, pos, it, params)
        np.testing.assert_allclose(deltas[:, 0], 3.5, rtol=1e-6)

    def test_zero_return_zero_pnl(self):
        log_r = np.array([[0.0]], dtype=np.float32)
        R, pos, it, params = _make_inputs(
            instrument_types=[0],
            strikes=[0.0],
            positions=[1.0],
            s0_vals=[100.0],
            r_vals=[0.0],
            T_vals=[1.0],
            log_returns=log_r,
        )
        pnl, _ = _numpy_payoff(R, pos, it, params)
        assert abs(float(pnl[0, 0])) < PAYOFF_TOL


# CALL


class TestCallPayoff:
    def test_itm_pnl(self):
        """S_T > K: pnl = position × (S_T - K)."""
        s0, K, r_sc = 100.0, 90.0, 0.15
        log_r = np.array([[r_sc]], dtype=np.float32)
        R, pos, it, params = _make_inputs(
            instrument_types=[1],
            strikes=[K],
            positions=[2.0],
            s0_vals=[s0],
            r_vals=[0.0],
            T_vals=[1.0],
            log_returns=log_r,
        )
        pnl, _ = _numpy_payoff(R, pos, it, params)
        s_t = s0 * np.exp(r_sc)
        expected = 2.0 * max(s_t - K, 0.0)
        assert abs(float(pnl[0, 0]) - expected) < PAYOFF_TOL

    def test_otm_pnl_zero(self):
        """S_T < K: pnl = 0."""
        s0, K, r_sc = 100.0, 120.0, 0.1
        log_r = np.array([[r_sc]], dtype=np.float32)
        R, pos, it, params = _make_inputs(
            instrument_types=[1],
            strikes=[K],
            positions=[1.0],
            s0_vals=[s0],
            r_vals=[0.0],
            T_vals=[1.0],
            log_returns=log_r,
        )
        pnl, _ = _numpy_payoff(R, pos, it, params)
        assert abs(float(pnl[0, 0])) < PAYOFF_TOL

    def test_itm_delta_one(self):
        """S_T > K: delta = position (step function = 1)."""
        s0, K, r_sc = 100.0, 90.0, 0.5
        log_r = np.array([[r_sc]], dtype=np.float32)
        R, pos, it, params = _make_inputs(
            instrument_types=[1],
            strikes=[K],
            positions=[1.5],
            s0_vals=[s0],
            r_vals=[0.0],
            T_vals=[1.0],
            log_returns=log_r,
        )
        _, deltas = _numpy_payoff(R, pos, it, params)
        assert abs(float(deltas[0, 0]) - 1.5) < PAYOFF_TOL

    def test_otm_delta_zero(self):
        """S_T < K: delta = 0 (step function = 0)."""
        s0, K, r_sc = 100.0, 120.0, 0.1
        log_r = np.array([[r_sc]], dtype=np.float32)
        R, pos, it, params = _make_inputs(
            instrument_types=[1],
            strikes=[K],
            positions=[1.5],
            s0_vals=[s0],
            r_vals=[0.0],
            T_vals=[1.0],
            log_returns=log_r,
        )
        _, deltas = _numpy_payoff(R, pos, it, params)
        assert abs(float(deltas[0, 0])) < PAYOFF_TOL

    def test_delta_is_step_not_nd1(self):
        """Verify step-function behavior across a spread of scenarios."""
        s0, K = 100.0, 105.0
        rng = np.random.default_rng(42)
        log_returns = rng.uniform(-0.5, 0.5, (100, 1)).astype(np.float32)
        R, pos, it, params = _make_inputs(
            instrument_types=[1],
            strikes=[K],
            positions=[1.0],
            s0_vals=[s0],
            r_vals=[0.0],
            T_vals=[1.0],
            log_returns=log_returns,
        )
        _, deltas = _numpy_payoff(R, pos, it, params)
        S_T = s0 * np.exp(log_returns[:, 0])
        expected_delta = (S_T > K).astype(np.float32)
        np.testing.assert_allclose(deltas[:, 0], expected_delta, atol=PAYOFF_TOL)


# PUT


class TestPutPayoff:
    def test_itm_pnl(self):
        """S_T < K: pnl = position × (K - S_T)."""
        s0, K, r_sc = 100.0, 110.0, -0.05
        log_r = np.array([[r_sc]], dtype=np.float32)
        R, pos, it, params = _make_inputs(
            instrument_types=[2],
            strikes=[K],
            positions=[1.0],
            s0_vals=[s0],
            r_vals=[0.0],
            T_vals=[1.0],
            log_returns=log_r,
        )
        pnl, _ = _numpy_payoff(R, pos, it, params)
        s_t = s0 * np.exp(r_sc)
        expected = max(K - s_t, 0.0)
        assert abs(float(pnl[0, 0]) - expected) < PAYOFF_TOL

    def test_otm_pnl_zero(self):
        """S_T > K: pnl = 0."""
        s0, K, r_sc = 100.0, 90.0, 0.2
        log_r = np.array([[r_sc]], dtype=np.float32)
        R, pos, it, params = _make_inputs(
            instrument_types=[2],
            strikes=[K],
            positions=[1.0],
            s0_vals=[s0],
            r_vals=[0.0],
            T_vals=[1.0],
            log_returns=log_r,
        )
        pnl, _ = _numpy_payoff(R, pos, it, params)
        assert abs(float(pnl[0, 0])) < PAYOFF_TOL

    def test_itm_delta_negative_position(self):
        """S_T < K: put delta = -position (short delta)."""
        s0, K, r_sc = 100.0, 110.0, -0.2
        log_r = np.array([[r_sc]], dtype=np.float32)
        R, pos, it, params = _make_inputs(
            instrument_types=[2],
            strikes=[K],
            positions=[2.0],
            s0_vals=[s0],
            r_vals=[0.0],
            T_vals=[1.0],
            log_returns=log_r,
        )
        _, deltas = _numpy_payoff(R, pos, it, params)
        assert abs(float(deltas[0, 0]) - (-2.0)) < PAYOFF_TOL

    def test_otm_delta_zero(self):
        s0, K, r_sc = 100.0, 90.0, 0.2
        log_r = np.array([[r_sc]], dtype=np.float32)
        R, pos, it, params = _make_inputs(
            instrument_types=[2],
            strikes=[K],
            positions=[1.0],
            s0_vals=[s0],
            r_vals=[0.0],
            T_vals=[1.0],
            log_returns=log_r,
        )
        _, deltas = _numpy_payoff(R, pos, it, params)
        assert abs(float(deltas[0, 0])) < PAYOFF_TOL

    def test_delta_step_function_across_scenarios(self):
        s0, K = 100.0, 95.0
        rng = np.random.default_rng(7)
        log_returns = rng.uniform(-0.5, 0.5, (100, 1)).astype(np.float32)
        R, pos, it, params = _make_inputs(
            instrument_types=[2],
            strikes=[K],
            positions=[1.0],
            s0_vals=[s0],
            r_vals=[0.0],
            T_vals=[1.0],
            log_returns=log_returns,
        )
        _, deltas = _numpy_payoff(R, pos, it, params)
        S_T = s0 * np.exp(log_returns[:, 0])
        expected_delta = -(S_T < K).astype(np.float32)
        np.testing.assert_allclose(deltas[:, 0], expected_delta, atol=PAYOFF_TOL)


# FUTURE


class TestFuturePayoff:
    def test_exact_forward_price(self):
        """pnl = position × (S_T - F_0) where F_0 = S0 × exp(r × T), not S0 × r × T."""
        s0, r, T_exp, r_sc = 100.0, 0.05, 1.0, 0.1
        log_r = np.array([[r_sc]], dtype=np.float32)
        R, pos, it, params = _make_inputs(
            instrument_types=[3],
            strikes=[0.0],
            positions=[1.0],
            s0_vals=[s0],
            r_vals=[r],
            T_vals=[T_exp],
            log_returns=log_r,
        )
        pnl, _ = _numpy_payoff(R, pos, it, params)
        s_t = s0 * np.exp(r_sc)
        F_0_exact = s0 * np.exp(r * T_exp)
        F_0_linear = s0 * (1.0 + r * T_exp)  # the linear approximation we must NOT use
        expected_exact = s_t - F_0_exact
        expected_linear = s_t - F_0_linear
        # Our answer must match the exact formula
        assert abs(float(pnl[0, 0]) - expected_exact) < PAYOFF_TOL
        # And must be distinguishable from the linear approximation (r²/2 term)
        assert abs(float(pnl[0, 0]) - expected_linear) > 1e-4

    def test_at_forward_price_zero_pnl(self):
        """S_T = F_0 → pnl = 0."""
        s0, r, T_exp = 100.0, 0.05, 1.0
        F_0 = s0 * np.exp(r * T_exp)
        r_sc = float(np.log(F_0 / s0))
        log_r = np.array([[r_sc]], dtype=np.float32)
        R, pos, it, params = _make_inputs(
            instrument_types=[3],
            strikes=[0.0],
            positions=[1.0],
            s0_vals=[s0],
            r_vals=[r],
            T_vals=[T_exp],
            log_returns=log_r,
        )
        pnl, _ = _numpy_payoff(R, pos, it, params)
        assert abs(float(pnl[0, 0])) < 1e-3  # float32 precision at this scale

    def test_future_delta_is_position(self):
        """Future delta = position for all scenarios."""
        rng = np.random.default_rng(3)
        log_returns = rng.standard_normal((20, 1)).astype(np.float32)
        R, pos, it, params = _make_inputs(
            instrument_types=[3],
            strikes=[0.0],
            positions=[5.0],
            s0_vals=[100.0],
            r_vals=[0.05],
            T_vals=[0.5],
            log_returns=log_returns,
        )
        _, deltas = _numpy_payoff(R, pos, it, params)
        np.testing.assert_allclose(deltas[:, 0], 5.0, rtol=1e-6)


# Mixed portfolio


class TestMixedPortfolio:
    def test_mixed_portfolio_shapes(self):
        """Mixed portfolio: output shapes and dtypes are correct."""
        N, S = 4, 100
        rng = np.random.default_rng(99)
        log_returns = rng.standard_normal((S, N)).astype(np.float32)
        R, pos, it, params = _make_inputs(
            instrument_types=[0, 1, 2, 3],
            strikes=[0.0, 105.0, 95.0, 0.0],
            positions=[1.0, 1.5, -1.0, 2.0],
            s0_vals=[100.0, 100.0, 100.0, 100.0],
            r_vals=[0.0, 0.0, 0.0, 0.05],
            T_vals=[1.0, 1.0, 1.0, 1.0],
            log_returns=log_returns,
        )
        pnl, deltas = _numpy_payoff(R, pos, it, params)
        assert pnl.shape == (S, N)
        assert deltas.shape == (S, N)
        assert pnl.dtype == np.float32
        assert deltas.dtype == np.float32

    def test_output_dtype_float32(self):
        """Output must be float32 regardless of params precision."""
        log_r = np.zeros((5, 2), dtype=np.float32)
        R, pos, it, params = _make_inputs(
            instrument_types=[0, 1],
            strikes=[0.0, 100.0],
            positions=[1.0, 1.0],
            s0_vals=[100.0, 100.0],
            r_vals=[0.0, 0.0],
            T_vals=[1.0, 1.0],
            log_returns=log_r,
        )
        pnl, deltas = _numpy_payoff(R, pos, it, params)
        assert pnl.dtype == np.float32
        assert deltas.dtype == np.float32
