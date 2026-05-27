"""
Ledoit-Wolf 2004 analytical shrinkage tests.

Validates:
- alpha* matches sklearn to 1e-10
- alpha* in [0, 1]
- Sigma_lw matches sklearn output to 1e-10
"""

import numpy as np
import pytest
from risk_engine.preprocessing import LedoitWolfShrinkage
from sklearn.covariance import ledoit_wolf as sklearn_ledoit_wolf


def _make_lw(returns: np.ndarray):
    T, N = returns.shape
    lw = LedoitWolfShrinkage(returns.ravel().tolist(), T, N)
    sigma = np.array(lw.compute()).reshape(N, N)
    return lw, sigma


class TestAlphaMatchesSklearn:
    """max|alpha_cpp - alpha_sklearn| <= 1e-10 on 20 random matrices."""

    @pytest.mark.parametrize("seed", range(20))
    def test_alpha_star_matches(self, seed):
        rng = np.random.default_rng(seed)
        T = int(rng.integers(50, 200))
        N = int(rng.integers(5, 30))
        returns = rng.standard_normal((T, N))

        lw, _ = _make_lw(returns)
        alpha_cpp = lw.alpha_star()

        _, alpha_ref = sklearn_ledoit_wolf(returns, assume_centered=False)

        assert abs(alpha_cpp - alpha_ref) <= 1e-10, (
            f"seed={seed} T={T} N={N}: "
            f"alpha_cpp={alpha_cpp:.15g} alpha_ref={alpha_ref:.15g} "
            f"diff={abs(alpha_cpp - alpha_ref):.2e}"
        )


class TestShrinkageBounds:
    """alpha* must lie in [0, 1] on every input."""

    @pytest.mark.parametrize("seed", range(20))
    def test_alpha_in_unit_interval(self, seed):
        rng = np.random.default_rng(seed + 100)
        T = int(rng.integers(30, 150))
        N = int(rng.integers(3, 25))
        returns = rng.standard_normal((T, N))

        lw, _ = _make_lw(returns)
        a = lw.alpha_star()
        assert 0.0 <= a <= 1.0, f"alpha*={a} out of [0, 1] (seed={seed})"


class TestCovarianceOutput:
    """Sigma_lw matches sklearn output matrix to 1e-10."""

    @pytest.mark.parametrize("seed", range(10))
    def test_cov_matches_sklearn(self, seed):
        rng = np.random.default_rng(seed + 200)
        T, N = 120, 15
        returns = rng.standard_normal((T, N))

        _, sigma_cpp = _make_lw(returns)
        sigma_ref, _ = sklearn_ledoit_wolf(returns, assume_centered=False)

        max_err = np.max(np.abs(sigma_cpp - sigma_ref))
        assert max_err <= 1e-10, f"seed={seed}: max|sigma_cpp - sigma_sklearn| = {max_err:.2e}"

    def test_output_is_symmetric(self):
        rng = np.random.default_rng(999)
        returns = rng.standard_normal((100, 12))
        _, sigma = _make_lw(returns)
        assert np.max(np.abs(sigma - sigma.T)) < 1e-14

    def test_output_shape(self):
        rng = np.random.default_rng(42)
        T, N = 80, 10
        returns = rng.standard_normal((T, N))
        _, sigma = _make_lw(returns)
        assert sigma.shape == (N, N)
