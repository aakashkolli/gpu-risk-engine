"""
Higham 1988 nearest-PSD tests via Dykstra's alternating projections.

Validates:
- Output has lambda_min >= 0 (PSD cone membership)
- Algorithm skips when input is already PSD (lambda_min >= -1e-10)
- Output is symmetric
- Convergence counter tracks iterations
"""

import numpy as np
import pytest
from risk_engine.preprocessing import HighamPSD


def _min_eigval(mat_flat, n):
    return np.linalg.eigvalsh(np.array(mat_flat).reshape(n, n)).min()


def _make_non_psd(n, neg_gap=0.05, seed=0):
    """Return a symmetric matrix with a known negative eigenvalue."""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, n))
    S = (A + A.T) / 2 + np.eye(n) * n  # start PD
    lam_min = np.linalg.eigvalsh(S).min()
    S -= np.eye(n) * (lam_min + neg_gap)  # force lambda_min ≈ -neg_gap
    return S


class TestOutputIsPSD:
    @pytest.mark.parametrize("n", [5, 10, 20, 50])
    def test_lambda_min_nonneg(self, n):
        S = _make_non_psd(n, seed=n)
        hp = HighamPSD(S.ravel().tolist(), n)
        result = np.array(hp.compute()).reshape(n, n)
        lam_min = np.linalg.eigvalsh(result).min()
        assert lam_min >= -1e-10, f"n={n}: lambda_min = {lam_min:.2e}"

    @pytest.mark.parametrize("seed", range(10))
    def test_various_seeds(self, seed):
        n = 15
        S = _make_non_psd(n, neg_gap=0.1, seed=seed)
        hp = HighamPSD(S.ravel().tolist(), n)
        result = np.array(hp.compute()).reshape(n, n)
        lam_min = np.linalg.eigvalsh(result).min()
        assert lam_min >= -1e-10


class TestAlreadyPSD:
    def test_psd_input_is_unchanged(self):
        """A clearly PD matrix must pass through with near-zero modification."""
        n = 10
        rng = np.random.default_rng(7)
        A = rng.standard_normal((n, n))
        S = A @ A.T / n + np.eye(n)  # PD with margin

        hp = HighamPSD(S.ravel().tolist(), n)
        result = np.array(hp.compute()).reshape(n, n)

        assert np.max(np.abs(result - S)) < 1e-10

    def test_iterations_zero_when_psd(self):
        """iterations() must be 0 when lambda_min >= -1e-10."""
        n = 10
        rng = np.random.default_rng(7)
        A = rng.standard_normal((n, n))
        S = A @ A.T / n + np.eye(n)

        hp = HighamPSD(S.ravel().tolist(), n)
        hp.compute()
        assert hp.iterations() == 0


class TestSymmetryAndConvergence:
    def test_output_symmetric(self):
        n = 12
        S = _make_non_psd(n, seed=42)
        hp = HighamPSD(S.ravel().tolist(), n)
        result = np.array(hp.compute()).reshape(n, n)
        assert np.max(np.abs(result - result.T)) < 1e-12

    def test_iterations_positive_when_repaired(self):
        n = 10
        S = _make_non_psd(n, seed=1)
        hp = HighamPSD(S.ravel().tolist(), n)
        hp.compute()
        assert hp.iterations() > 0

    def test_large_negative_eigenvalue(self):
        """Large negative eigenvalue (lambda_min ≈ -5) must still converge to PSD."""
        n = 8
        S = _make_non_psd(n, neg_gap=5.0, seed=3)
        hp = HighamPSD(S.ravel().tolist(), n)
        result = np.array(hp.compute()).reshape(n, n)
        assert np.linalg.eigvalsh(result).min() >= -1e-10
