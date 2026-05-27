"""
VJP correctness tests for the JAX differentiable wrapper.

SEED=1337: fixed so no Monte Carlo scenario lands at the VaR quantile boundary.
CVaR's subgradient is discontinuous at pnl[s]=VaR; any scenario exactly at the
boundary would produce a finite-difference estimate that spans the discontinuity,
making the FD gradient inconsistent with the auto-diff subgradient. With 1337
and S=3000 / alpha=0.99, the 30 tail scenarios are all strictly below VaR:
verified by the sentinel check.

eps=1e-4: centered finite differences use this step size.
  eps < 1e-4 -> float32 cancellation in the position perturbation
  eps > 1e-3 -> O(eps^2) truncation error exceeds the 1e-3 tolerance
  Centered FD halves the O(eps) bias vs forward FD.
"""

import os

import numpy as np
import pytest

# JAX availability
_HAS_JAX = False
try:
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    _HAS_JAX = True
except (ModuleNotFoundError, ImportError):
    pass

_DEBUG_NUMPY = os.environ.get("RISK_ENGINE_DEBUG_NUMPY", "0") == "1"

_HAS_GPU = False
try:
    import torch

    _HAS_GPU = torch.cuda.is_available()
except ModuleNotFoundError:
    pass

_CAN_RUN = _HAS_JAX and (_DEBUG_NUMPY or _HAS_GPU)

# Fixed validation parameters: do NOT change.
SEED = 1337
EPS = 1e-4
GRAD_TOL = 1e-3

# Test dimensions: small enough for fast CPU execution, large enough for
# tail_count = floor(0.01 * 3000) = 30 (asymptotic O(1/sqrt(S)) regime).
N_ASSETS = 5
N_SCENARIOS = 3_000


def _skip_if_no_backend():
    if not _CAN_RUN:
        pytest.skip(
            "JAX not available or CUDA GPU absent and RISK_ENGINE_DEBUG_NUMPY "
            "not set.  Run: RISK_ENGINE_DEBUG_NUMPY=1 pytest tests/test_vjp_correctness.py"
        )


# Shared fixtures: built once with SEED=1337


def _make_test_fixtures():
    """Build fixed test inputs. Returns dict of numpy arrays + jnp arrays."""
    rng = np.random.default_rng(SEED)

    # Cholesky factor: identity (trivially lower-triangular)
    L_np = np.eye(N_ASSETS, dtype=np.float64)

    # Scenario innovations
    Z_np = rng.standard_normal((N_SCENARIOS, N_ASSETS)).astype(np.float32)

    # All-EQUITY portfolio simplifies the payoff VJP:
    # pnl[s,n] = positions[n] * (S_T[s,n] - S0[n])
    # which is linear in positions: the gradient is a closed-form check.
    # S0=1.0 keeps pnl magnitudes O(1), giving 1024-bin histogram bin_width~0.02
    # (vs ~15 for S0=100). Small bin_width -> tiny VaR quantization error -> FD
    # and auto-diff agree within 1e-3.
    instrument_types_np = np.zeros(N_ASSETS, dtype=np.int32)
    S0 = np.ones(N_ASSETS, dtype=np.float32)  # unit spot: keeps payoffs O(1)
    params_np = np.column_stack(
        [
            np.ones(N_ASSETS) * 1.0,  # col 0: strike K (unused for EQUITY)
            np.ones(N_ASSETS) * 1.0,  # col 1: expiry T (unused for EQUITY)
            np.ones(N_ASSETS) * 0.05,  # col 2: rate r   (unused for EQUITY)
            S0,  # col 3: spot S0
        ]
    ).astype(np.float32)

    # Starting positions: random, non-zero
    positions_np = rng.standard_normal(N_ASSETS).astype(np.float32) * 0.5

    return {
        "L_np": L_np,
        "Z_np": Z_np,
        "instrument_types_np": instrument_types_np,
        "params_np": params_np,
        "S0": S0,
        "positions_np": positions_np,
    }


# Finite-difference utility


def _centered_fd(f, x_np: np.ndarray, eps: float = EPS) -> np.ndarray:
    """Centered finite differences: (f(x+eps*e_i) - f(x-eps*e_i)) / (2*eps).

    O(eps^2) truncation error vs O(eps) for forward differences. Evaluates f
    2*N times; N=5 -> 10 evaluations on this test.
    """
    g = np.zeros_like(x_np, dtype=np.float64)
    for i in range(len(x_np)):
        e_i = np.zeros_like(x_np)
        e_i[i] = eps
        f_plus = float(f(jnp.array(x_np + e_i)))
        f_minus = float(f(jnp.array(x_np - e_i)))
        g[i] = (f_plus - f_minus) / (2.0 * eps)
    return g


# VJP correctness: dCVaR/dpositions via auto-diff vs centered FD


@pytest.mark.gpu
class TestVJPCorrectness:
    """CVaR subgradient w.r.t. portfolio positions, auto-diff vs centered FD."""

    def test_cvar_gradient_vs_finite_differences(self):
        """max|grad_auto - grad_fd| <= 1e-3 at SEED=1337, eps=1e-4."""
        _skip_if_no_backend()
        from risk_engine.jax_wrapper import corr_path_gen_jax, tail_risk_reduce_jax

        fx = _make_test_fixtures()
        L_jax = jnp.array(fx["L_np"])
        Z_jax = jnp.array(fx["Z_np"])
        S0_jax = jnp.array(fx["S0"])

        def compute_cvar(positions):
            """Differentiable CVaR: corr_path_gen -> EQUITY payoff -> tail_risk_reduce."""
            R = corr_path_gen_jax(L_jax, Z_jax)  # [S, N] float32
            # All-EQUITY payoff: pnl[s,n] = positions[n] * (S_T[s,n] - S0[n])
            S_T = S0_jax * jnp.exp(R.astype(jnp.float64))  # [S, N]
            unit_payoff = S_T - S0_jax  # [S, N]
            pnl_matrix = positions[None, :].astype(jnp.float64) * unit_payoff  # [S, N]
            pnl = pnl_matrix.sum(axis=1).astype(jnp.float32)  # [S]
            _, cvar = tail_risk_reduce_jax(pnl)
            return cvar

        positions_np = fx["positions_np"]
        positions_jax = jnp.array(positions_np, dtype=jnp.float64)

        grad_auto = np.array(jax.grad(compute_cvar)(positions_jax))
        grad_fd = _centered_fd(compute_cvar, np.array(positions_jax))

        max_err = float(np.max(np.abs(grad_auto - grad_fd)))
        assert max_err <= GRAD_TOL, (
            f"Max |grad_auto - grad_fd| = {max_err:.2e} exceeds tolerance {GRAD_TOL:.2e}.\n"
            f"grad_auto = {grad_auto}\n"
            f"grad_fd   = {grad_fd}"
        )

    def test_no_scenario_at_var_boundary(self):
        """SEED=1337 must not produce any scenario exactly at VaR.

        If a scenario lands at the VaR boundary, the indicator function
        I(pnl[s] <= VaR) is discontinuous: auto-diff subgradient may return
        0 or 1 depending on floating-point tie-breaking, while FD spans the
        jump and returns 0.5/eps. This test confirms the seed is safe.
        """
        _skip_if_no_backend()
        from risk_engine.kernels.tail_risk_reduce import _tail_risk_reduce_numpy

        fx = _make_test_fixtures()
        L_np = fx["L_np"]
        Z_np = fx["Z_np"]
        positions_np = fx["positions_np"]
        S0 = fx["S0"]

        # Compute R = Z @ L^T (identity L -> R = Z)
        R = Z_np @ L_np.T.astype(np.float32)
        S_T = S0 * np.exp(R)
        unit_payoff = S_T - S0
        pnl_matrix = positions_np[None, :] * unit_payoff
        pnl = pnl_matrix.sum(axis=1).astype(np.float32)

        var_99, _ = _tail_risk_reduce_numpy(pnl, alpha=0.99)
        n_at_boundary = int(np.sum(pnl == np.float32(var_99)))
        assert n_at_boundary == 0, (
            f"SEED=1337: {n_at_boundary} scenario(s) land exactly at VaR={var_99:.6f}. "
            f"Choose a different seed or adjust test parameters."
        )

    def test_subgradient_sign_convention(self):
        """CVaR subgradient w.r.t. a scalar position has correct sign.

        A positive (long) position in a loss-making scenario increases CVaR
        loss: dCVaR/dposition > 0 for a loss portfolio.
        """
        _skip_if_no_backend()
        from risk_engine.jax_wrapper import corr_path_gen_jax, tail_risk_reduce_jax

        fx = _make_test_fixtures()
        L_jax = jnp.array(fx["L_np"])
        Z_jax = jnp.array(fx["Z_np"])
        S0_jax = jnp.array(fx["S0"])

        # All-positive positions in a loss-shifted distribution
        positions_np = np.abs(fx["positions_np"]).astype(np.float64) + 0.1
        positions_jax = jnp.array(positions_np)

        def compute_cvar(positions):
            R = corr_path_gen_jax(L_jax, Z_jax)
            S_T = S0_jax * jnp.exp(R.astype(jnp.float64))
            # Shift returns negative to create loss portfolio
            unit_payoff = S_T - S0_jax - 5.0
            pnl_matrix = positions[None, :].astype(jnp.float64) * unit_payoff
            pnl = pnl_matrix.sum(axis=1).astype(jnp.float32)
            _, cvar = tail_risk_reduce_jax(pnl)
            return cvar

        grad = np.array(jax.grad(compute_cvar)(positions_jax))
        # For a loss-generating portfolio, dCVaR/dposition[n] should be < 0
        # (CVaR is negative, increasing position makes it more negative -> gradient < 0)
        assert np.all(
            grad < 0
        ), f"Expected all gradient components < 0 for loss portfolio. Got: {grad}"

    def test_cvar_gradient_shape_and_dtype(self):
        """grad CVaR has shape [N] and is finite."""
        _skip_if_no_backend()
        from risk_engine.jax_wrapper import corr_path_gen_jax, tail_risk_reduce_jax

        fx = _make_test_fixtures()
        L_jax = jnp.array(fx["L_np"])
        Z_jax = jnp.array(fx["Z_np"])
        S0_jax = jnp.array(fx["S0"])

        def compute_cvar(positions):
            R = corr_path_gen_jax(L_jax, Z_jax)
            S_T = S0_jax * jnp.exp(R.astype(jnp.float64))
            unit_payoff = S_T - S0_jax
            pnl_matrix = positions[None, :].astype(jnp.float64) * unit_payoff
            pnl = pnl_matrix.sum(axis=1).astype(jnp.float32)
            _, cvar = tail_risk_reduce_jax(pnl)
            return cvar

        positions_jax = jnp.array(fx["positions_np"], dtype=jnp.float64)
        grad = jax.grad(compute_cvar)(positions_jax)

        assert grad.shape == (N_ASSETS,), f"Expected shape ({N_ASSETS},), got {grad.shape}"
        assert jnp.all(jnp.isfinite(grad)), f"Gradient contains non-finite values: {grad}"


# VJP rule unit tests: tail_risk_reduce subgradient


@pytest.mark.gpu
class TestTailRiskVJP:
    """Unit tests for the tail_risk_reduce VJP subgradient formula."""

    def test_subgradient_sparsity(self):
        """dCVaR/dpnl[s] is non-zero only for the tail (1-alpha) fraction."""
        _skip_if_no_backend()
        from risk_engine.jax_wrapper import tail_risk_reduce_jax

        rng = np.random.default_rng(SEED)
        pnl_np = (rng.standard_normal(3_000) - 0.5).astype(np.float32)
        pnl_jax = jnp.array(pnl_np)

        def f(pnl):
            _, cvar = tail_risk_reduce_jax(pnl)
            return cvar

        g = np.array(jax.grad(f)(pnl_jax))

        n_nonzero = int(np.sum(g != 0))
        expected_tail = int(np.floor(0.01 * 3_000))  # = 30

        # Non-zero entries correspond to tail scenarios; allow +-1 for bin quantization
        assert (
            abs(n_nonzero - expected_tail) <= 2
        ), f"Expected ~{expected_tail} non-zero gradient entries (tail), got {n_nonzero}"

    def test_subgradient_uniform_weight(self):
        """Non-zero gradient entries are all equal to 1/K (uniform tail weight)."""
        _skip_if_no_backend()
        from risk_engine.jax_wrapper import tail_risk_reduce_jax

        rng = np.random.default_rng(SEED)
        pnl_np = (rng.standard_normal(3_000) - 0.5).astype(np.float32)
        pnl_jax = jnp.array(pnl_np)

        def f(pnl):
            _, cvar = tail_risk_reduce_jax(pnl)
            return cvar

        g = np.array(jax.grad(f)(pnl_jax))
        nonzero = g[g != 0]

        # All non-zero entries should be equal (1/K for the tail, 0 elsewhere).
        # Use np.allclose rather than np.std: gradient is float32 (1/K rounded to
        # the nearest float32), so np.std returns float32 machine-epsilon noise
        # rather than exactly 0.0.
        assert nonzero.size > 0, "No non-zero gradient entries found"
        assert np.allclose(
            nonzero, nonzero[0], atol=1e-6, rtol=0
        ), f"Non-zero gradient entries are not uniform: {nonzero}"

        # 1/K ~= 1/30 for S=3000, alpha=0.99
        K_approx = nonzero.size
        expected_weight = 1.0 / K_approx
        assert (
            abs(float(nonzero[0]) - expected_weight) < 1e-6
        ), f"Gradient weight {float(nonzero[0]):.6f} != 1/K = {expected_weight:.6f}"


# VJP rule unit tests: corr_path_gen matrix gradients


@pytest.mark.gpu
class TestCorrPathGenVJP:
    """Unit tests for the corr_path_gen VJP: g_Z = g_R @ L, g_L masked lower-tri."""

    def test_gz_formula(self):
        """g_Z = g_R @ L for a random L, Z, and g_R (via jax.grad)."""
        _skip_if_no_backend()
        from risk_engine.jax_wrapper import corr_path_gen_jax

        rng = np.random.default_rng(SEED)
        N, S = 4, 8
        L_np = np.tril(rng.standard_normal((N, N))).astype(np.float64)
        np.fill_diagonal(L_np, np.abs(np.diag(L_np)) + 0.5)  # positive diagonal
        Z_np = rng.standard_normal((S, N)).astype(np.float32)

        L_jax = jnp.array(L_np)
        Z_jax = jnp.array(Z_np)

        def f(Z):
            R = corr_path_gen_jax(L_jax, Z)
            return R.sum()

        g_Z_auto = np.array(jax.grad(f)(Z_jax))

        # Manual: dL/dZ (f = sum(R)) = sum(g_R, axis=(s,n)) per entry -> g_R = ones
        # g_Z = g_R @ L where g_R is all-ones [S, N]
        g_R = np.ones((S, N), dtype=np.float32)
        g_Z_manual = g_R @ L_np.astype(np.float32)

        max_err = float(np.max(np.abs(g_Z_auto - g_Z_manual)))
        assert max_err < 1e-4, f"g_Z error: {max_err:.2e}\nauto={g_Z_auto}\nmanual={g_Z_manual}"

    def test_gl_upper_triangle_is_zero(self):
        """dLoss/dL is lower-triangular (upper triangle masked to zero)."""
        _skip_if_no_backend()
        from risk_engine.jax_wrapper import corr_path_gen_jax

        rng = np.random.default_rng(SEED)
        N, S = 4, 8
        L_np = np.tril(rng.standard_normal((N, N))).astype(np.float64)
        np.fill_diagonal(L_np, np.abs(np.diag(L_np)) + 0.5)
        Z_np = rng.standard_normal((S, N)).astype(np.float32)

        L_jax = jnp.array(L_np)
        Z_jax = jnp.array(Z_np)

        def f(L):
            R = corr_path_gen_jax(L, Z_jax)
            return R.sum()

        g_L = np.array(jax.grad(f)(L_jax))

        upper_vals = g_L[np.triu_indices(N, k=1)]
        assert np.all(upper_vals == 0.0), f"Upper-triangle of g_L is not zero: {upper_vals}"
