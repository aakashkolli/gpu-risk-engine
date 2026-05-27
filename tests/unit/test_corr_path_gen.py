"""
corr_path_gen correctness tests.

Primary validation:
  S_hat = R^T R / S  converges to  Sigma = L L^T  at O(1/sqrt(S)).
  Log-log slope of ||S_hat - Sigma||_F vs S must be ~= -0.5.

All tests are marked gpu; they skip gracefully when neither CUDA nor
RISK_ENGINE_DEBUG_NUMPY=1 is present (macOS dev build).
"""

import os

import numpy as np
import pytest
import scipy.stats

# Runtime availability flags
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
        pytest.skip(
            "CUDA GPU not available and RISK_ENGINE_DEBUG_NUMPY not set. "
            "Run with RISK_ENGINE_DEBUG_NUMPY=1 for CPU correctness check."
        )


# Helpers


def _make_pd_sigma(N: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((N * 3, N))
    return (A.T @ A / (N * 3) + np.eye(N) * 0.1).astype(np.float64)


def _cholesky_lower(sigma: np.ndarray) -> np.ndarray:
    """Return lower-triangular L (float64) such that sigma = L @ L.T."""
    L = np.linalg.cholesky(sigma)  # numpy guarantees lower-triangular
    return L


# Tests


@pytest.mark.gpu
class TestCorrPathGenShape:
    def test_output_shape(self):
        _skip_if_no_backend()
        from risk_engine.kernels.corr_path_gen import corr_path_gen

        N, S = 10, 500
        sigma = _make_pd_sigma(N)
        L = _cholesky_lower(sigma)
        rng = np.random.default_rng(0)
        Z = rng.standard_normal((S, N)).astype(np.float32)

        R = corr_path_gen(L, Z)
        assert R.shape == (S, N), f"expected ({S},{N}), got {R.shape}"
        assert R.dtype == np.float32, f"expected float32, got {R.dtype}"

    def test_dtype_float32(self):
        """Output must be float32 regardless of L's float64 input."""
        _skip_if_no_backend()
        from risk_engine.kernels.corr_path_gen import corr_path_gen

        N, S = 8, 200
        sigma = _make_pd_sigma(N)
        L = _cholesky_lower(sigma)
        Z = np.random.default_rng(1).standard_normal((S, N)).astype(np.float32)

        R = corr_path_gen(L, Z)
        assert R.dtype == np.float32


@pytest.mark.gpu
class TestCorrPathGenCorrectness:
    """Sample covariance Ŝ = R^T R / S converges to Σ = L L^T at O(1/√S)."""

    def _run_one(self, N: int, S: int, seed: int = 42) -> tuple:
        """Return (Ŝ, Σ) for one (N, S) run."""
        from risk_engine.kernels.corr_path_gen import corr_path_gen

        sigma = _make_pd_sigma(N, seed)
        L = _cholesky_lower(sigma)
        rng = np.random.default_rng(seed)
        Z = rng.standard_normal((S, N)).astype(np.float32)

        R = corr_path_gen(L, Z)
        # Cast to float64 before forming Ŝ to avoid float32 accumulation error
        R64 = R.astype(np.float64)
        S_hat = (R64.T @ R64) / S
        return S_hat, sigma

    def test_single_run_frob_error(self):
        """Single run: ‖Ŝ − Σ‖_F / N < 0.1 at S=10 000."""
        _skip_if_no_backend()
        N, S = 20, 10_000
        S_hat, sigma = self._run_one(N, S)
        err = np.linalg.norm(S_hat - sigma, "fro") / N
        assert err < 0.1, f"Frobenius error per dim = {err:.4f}"

    def test_convergence_rate_loglog_slope(self):
        """Log-log slope of ‖Ŝ − Σ‖_F vs S must be in [−0.65, −0.35] (≈ −0.5)."""
        _skip_if_no_backend()
        N = 15
        # Use small S values for fast CPU runs; GPU runs use full range.
        if _GPU_AVAILABLE:
            s_values = [10_000, 50_000, 100_000, 500_000]
        else:
            s_values = [500, 1_000, 3_000, 10_000]

        errors = []
        for S in s_values:
            S_hat, sigma = self._run_one(N, S)
            frob = np.linalg.norm(S_hat - sigma, "fro")
            errors.append(frob)

        log_s = np.log(s_values)
        log_e = np.log(errors)
        slope, _, r, _, _ = scipy.stats.linregress(log_s, log_e)

        assert (
            -0.65 <= slope <= -0.35
        ), f"Log-log slope = {slope:.3f}; expected ≈ −0.5 (R²={r**2:.3f})"

    @pytest.mark.parametrize("N", [10, 50, 128, 200])
    def test_various_N(self, N):
        """‖Ŝ − Σ‖_F / N < 0.15 for various portfolio sizes at S=5 000."""
        _skip_if_no_backend()
        S = 5_000
        S_hat, sigma = self._run_one(N, S, seed=N)
        err = np.linalg.norm(S_hat - sigma, "fro") / N
        assert err < 0.15, f"N={N}: Frobenius error per dim = {err:.4f}"


@pytest.mark.gpu
class TestCorrPathGenDebugBypass:
    """RISK_ENGINE_DEBUG_NUMPY=1 must route to NumPy backend."""

    def test_numpy_path_matches_manual(self):
        """NumPy path R = Z @ L^T must match direct numpy matmul."""
        _skip_if_no_backend()
        os.environ["RISK_ENGINE_DEBUG_NUMPY"] = "1"
        try:
            # Use fromlist= import to get the actual module (not the attribute
            # shadow created by __init__.py's "from .corr_path_gen import corr_path_gen").
            from risk_engine.kernels.corr_path_gen import corr_path_gen as dispatch

            N, S = 10, 200
            sigma = _make_pd_sigma(N)
            L = _cholesky_lower(sigma)
            rng = np.random.default_rng(7)
            Z = rng.standard_normal((S, N)).astype(np.float32)

            R = dispatch(L, Z)
            R_ref = Z @ L.astype(np.float32).T

            max_err = np.max(np.abs(R - R_ref))
            assert max_err < 1e-5, f"NumPy path vs reference: max_err={max_err:.2e}"
        finally:
            del os.environ["RISK_ENGINE_DEBUG_NUMPY"]
