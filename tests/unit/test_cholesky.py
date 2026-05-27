"""
CholeskyPinned LAPACK dpotrf tests.

Validates:
- max|L @ L^T - Sigma|_inf < 1e-10
- upper triangle of L is zero
- Diagonal of L is positive
- Fallback to HighamPSD on non-PSD input succeeds
- dim() and size() return correct values
"""

import numpy as np
import pytest
from risk_engine.preprocessing import CholeskyPinned


def _make_pd_cov(n, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n * 3, n))
    return A.T @ A / (n * 3) + np.eye(n) * 0.1


def _get_L(chol: CholeskyPinned) -> np.ndarray:
    return np.array(chol.to_array())


class TestCholeskyResidual:
    """max|L @ L^T - Sigma|_inf < 1e-10."""

    @pytest.mark.parametrize("n", [5, 20, 50])
    def test_residual_below_tol(self, n):
        sigma = _make_pd_cov(n, seed=n)
        chol = CholeskyPinned(sigma.ravel().tolist(), n)
        L = _get_L(chol)

        residual = np.max(np.abs(L @ L.T - sigma))
        assert residual < 1e-10, f"n={n}: residual = {residual:.2e}"

    @pytest.mark.parametrize("seed", range(10))
    def test_various_seeds(self, seed):
        n = 15
        sigma = _make_pd_cov(n, seed=seed)
        chol = CholeskyPinned(sigma.ravel().tolist(), n)
        L = _get_L(chol)
        residual = np.max(np.abs(L @ L.T - sigma))
        assert residual < 1e-10, f"seed={seed}: residual = {residual:.2e}"


class TestUpperTriangleMasked:
    """Upper triangle of L must be identically zero."""

    @pytest.mark.parametrize("n", [5, 10, 20])
    def test_upper_triangle_zero(self, n):
        sigma = _make_pd_cov(n, seed=n + 10)
        chol = CholeskyPinned(sigma.ravel().tolist(), n)
        L = _get_L(chol)

        upper_max = np.max(np.abs(np.triu(L, k=1)))
        assert upper_max == 0.0, f"n={n}: upper_max={upper_max} (should be 0)"


class TestCholeskyProperties:
    def test_diagonal_positive(self):
        n = 12
        sigma = _make_pd_cov(n)
        chol = CholeskyPinned(sigma.ravel().tolist(), n)
        L = _get_L(chol)
        assert np.all(np.diag(L) > 0)

    def test_dim_and_size(self):
        n = 8
        sigma = _make_pd_cov(n)
        chol = CholeskyPinned(sigma.ravel().tolist(), n)
        assert chol.dim() == n
        assert chol.size() == n * n

    def test_to_array_shape(self):
        n = 6
        sigma = _make_pd_cov(n)
        chol = CholeskyPinned(sigma.ravel().tolist(), n)
        arr = chol.to_array()
        assert arr.shape == (n, n)


class TestHighamFallback:
    """On a non-PSD input, CholeskyPinned must repair via HighamPSD and succeed."""

    def test_repair_non_psd(self):
        n = 10
        rng = np.random.default_rng(77)
        A = rng.standard_normal((n, n))
        S = (A + A.T) / 2 + np.eye(n) * n
        lam_min = np.linalg.eigvalsh(S).min()
        S -= np.eye(n) * (lam_min + 0.1)  # force lambda_min ≈ -0.1

        chol = CholeskyPinned(S.ravel().tolist(), n)
        L = _get_L(chol)

        # After repair, L must be a valid lower-triangular Cholesky factor
        assert np.all(np.diag(L) > 0)
        assert np.max(np.abs(np.triu(L, k=1))) == 0.0
