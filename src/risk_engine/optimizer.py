"""
CVaR-constrained portfolio optimizer via augmented Lagrangian.

Solves:
    minimize    -μᵀw
    subject to  CVaR_α(w) ≤ B
                ‖w‖₁ ≤ C

Augmented Lagrangian (not linearized gradient projection: projection linearises

the CVaR constraint and may diverge at the quantile discontinuity):

    L(w, λ, ρ) = -μᵀw + λ · max(CVaR(w) − B, 0) + (ρ/2) · max(CVaR(w) − B, 0)²

Inner loop: gradient descent on L(w, λ, ρ) with L1-ball projection.
Dual update: λ ← max(λ + ρ · (CVaR(w) − B), 0)
Penalty scaling: ρ ← ρ · rho_scale (drives constraint satisfaction over outer steps).

References:
    Nocedal & Wright, "Numerical Optimization", Ch. 17 (augmented Lagrangian).
    Duchi et al. 2008, "Efficient Projections onto the L1-Ball" (projection step).
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)


# L1-ball projection  (Duchi et al. 2008)


def project_l1(z: jax.Array, C: float) -> jax.Array:
    """Project z onto {w : ‖w‖₁ ≤ C}.

    Algorithm:
      1. Sort |z| descending: u.
      2. Find ρ = last index where u[i] > (cumsum(u)[:ρ] − C) / ρ.
      3. θ = (cumsum(u)[ρ−1] − C) / ρ.
      4. w = sign(z) · max(|z| − θ, 0).

    JAX-compatible: avoids dynamic indexing via
        cumsum(u)[ρ−1] = dot(cond, u)  where cond[i] = (u[i] > threshold_i).
    """
    abs_z = jnp.abs(z)
    n = z.shape[0]
    u = jnp.sort(abs_z)[::-1]  # descending
    cssv = jnp.cumsum(u)
    ind = jnp.arange(1, n + 1, dtype=abs_z.dtype)
    cond = (u - (cssv - C) / ind) > 0  # True for i < ρ (1-indexed)
    rho = jnp.sum(cond)  # = ρ  (count of True entries)
    # cssv[ρ−1] = Σ_{i: cond[i]} u[i]  (Duchi et al. identity)
    theta = (jnp.dot(cond.astype(abs_z.dtype), u) - C) / rho
    w_proj = jnp.sign(z) * jnp.maximum(abs_z - theta, 0.0)
    return jnp.where(jnp.sum(abs_z) <= C, z, w_proj)


# Result type


@dataclass
class OptimizationResult:
    w: np.ndarray  # [N] final weights
    cvar: float  # CVaR_α at final w
    expected_return: float  # μᵀw at final w
    lambda_dual: float  # final dual variable
    rho_final: float  # final penalty parameter
    converged: bool  # True if CVaR(w) ≤ B + 1e-4


# Optimizer


class CVaROptimizer:
    """Augmented Lagrangian solver for CVaR-constrained mean-return maximisation.

    Uses a fixed scenario matrix Z drawn once at construction; L is the
    lower-triangular Cholesky factor from the preprocessing layer.  The
    compute_cvar function wraps the JAX differentiable kernels so jax.grad
    provides the exact CVaR subgradient via the registered VJP rules.

    All-EQUITY payoff model: pnl[s,n] = positions[n] · (S_T[s,n] − S0[n])
    where S_T[s,n] = S0[n] · exp(R[s,n]).  This is linear in positions, so the
    CVaR gradient is the mean of (S_T − S0) over tail scenarios (no optionality).
    """

    def __init__(
        self,
        L: np.ndarray,
        Z: np.ndarray,
        instrument_types: np.ndarray,
        params: np.ndarray,
        alpha: float = 0.99,
    ) -> None:
        """
        Args:
            L:                [N, N] float64 lower-triangular Cholesky factor.
            Z:                [S, N] float32 scenario innovations (fixed).
            instrument_types: [N] int32: currently only EQUITY (0) used.

            params:           [N, 4] float32: col 3 = S0 (spot) used for payoff.

            alpha:            Confidence level for CVaR.
        """
        from risk_engine.jax_wrapper import corr_path_gen_jax, tail_risk_reduce_jax

        self._alpha = alpha
        self._L_jax = jnp.array(L)
        self._Z_jax = jnp.array(Z)
        self._s0_jax = jnp.array(params[:, 3].astype(np.float64))  # S0 column

        self._corr_path_gen_jax = corr_path_gen_jax
        self._tail_risk_reduce_jax = tail_risk_reduce_jax

        # Cache compute_cvar as an instance method for reuse
        self._compute_cvar = self._make_compute_cvar()

    def _make_compute_cvar(self):
        """Build the differentiable CVaR function (closure over L, Z, S0, alpha)."""
        L_jax = self._L_jax
        Z_jax = self._Z_jax
        s0_jax = self._s0_jax
        alpha = self._alpha
        cpg = self._corr_path_gen_jax
        trr = self._tail_risk_reduce_jax

        def compute_cvar(positions: jax.Array) -> jax.Array:
            R = cpg(L_jax, Z_jax)  # [S, N] float32
            S_T = s0_jax * jnp.exp(R.astype(jnp.float64))  # [S, N] float64
            unit_payoff = S_T - s0_jax  # [S, N]
            pnl_matrix = positions[None, :].astype(jnp.float64) * unit_payoff
            pnl = pnl_matrix.sum(axis=1).astype(jnp.float32)  # [S]
            _, cvar = trr(pnl, alpha)
            return cvar

        return compute_cvar

    def optimize(
        self,
        w_init: np.ndarray,
        mu: np.ndarray,
        B: float,
        C: float = 1.0,
        n_outer: int = 20,
        n_inner: int = 10,
        lr: float = 1e-3,
        rho_init: float = 1.0,
        rho_scale: float = 1.5,
    ) -> OptimizationResult:
        """Run augmented Lagrangian optimisation.

        Args:
            w_init: [N] initial portfolio weights.
            mu:     [N] expected returns (annualised or same units as CVaR).
            B:      CVaR budget (constraint: CVaR_α(w) ≤ B; B < 0 for losses).
            C:      Gross leverage limit ‖w‖₁ ≤ C.
            n_outer: Number of outer dual-update iterations.
            n_inner: Number of inner gradient-descent steps per outer iteration.
            lr:     Inner learning rate.
            rho_init: Initial penalty parameter.
            rho_scale: Multiplicative penalty scaling per outer step.

        Returns:
            OptimizationResult with final w, CVaR, expected return, dual vars.
        """
        mu_jax = jnp.array(mu, dtype=jnp.float64)
        w = jnp.array(w_init, dtype=jnp.float64)
        lam = jnp.float64(0.0)
        rho = jnp.float64(rho_init)
        compute_cvar = self._compute_cvar

        def aug_lagrangian(w: jax.Array, lam: jax.Array, rho: jax.Array) -> jax.Array:
            cvar = compute_cvar(w)
            violation = jnp.maximum(cvar - B, 0.0)
            return -mu_jax @ w + lam * violation + (rho / 2.0) * violation**2

        grad_fn = jax.grad(aug_lagrangian)

        for _outer in range(n_outer):
            for _inner in range(n_inner):
                g = grad_fn(w, lam, rho)
                w = project_l1(w - lr * g, C)

            cvar_val = float(compute_cvar(w))
            lam = jnp.maximum(lam + rho * (cvar_val - B), 0.0)
            rho = rho * rho_scale

        w_np = np.array(w, dtype=np.float64)
        cvar_final = float(compute_cvar(w))
        er = float(np.dot(mu, w_np))

        return OptimizationResult(
            w=w_np,
            cvar=cvar_final,
            expected_return=er,
            lambda_dual=float(lam),
            rho_final=float(rho),
            converged=cvar_final <= B + 1e-4,
        )

    def efficient_frontier(
        self,
        w_init: np.ndarray,
        mu: np.ndarray,
        budget_values,
        C: float = 1.0,
        **optimize_kwargs,
    ) -> list[tuple[float, float, float]]:
        """Sweep CVaR budget B over budget_values and return frontier points.

        Returns:
            List of (B, expected_return, cvar) tuples: one per budget value.

        """
        points = []
        for B in budget_values:
            result = self.optimize(w_init, mu, float(B), C, **optimize_kwargs)
            points.append((float(B), result.expected_return, result.cvar))
        return points
