"""
JAX differentiable wrapper for corr_path_gen and tail_risk_reduce.

pure_callback vs automatic differentiation
-------------------------------------------
jax.pure_callback wraps a non-JAX Python function (e.g., a Triton kernel call or
NumPy fallback) as an *opaque* call-out in the XLA computation graph.  The key
distinction:

  jax.jit: works across pure_callback.  XLA compiles the surrounding graph into

              a single kernel; the callback is inserted as a host call-out.  The
              compiled graph can be cached and re-used across invocations.

  jax.grad: does NOT work automatically across pure_callback.  JAX's tracing

              machinery cannot inspect the internals of an opaque callback to derive
              a vector-Jacobian product (VJP).  Without explicit VJP registration,
              jax.grad will raise a "differentiation rule not found" error at the
              callback site.

This is why jax.custom_vjp is required alongside pure_callback: not to enable JIT
(pure_callback handles that), but to enable jax.grad by providing the VJP rules
manually.

VJP rules implemented here
---------------------------
tail_risk_reduce:
  Forward:  (VaR_alpha, CVaR_alpha) = f(pnl). Cache tail_mask and K for backward.
  Backward: dCVaR/dpnl[s] = (1/K) * I(pnl[s] <= VaR_alpha)
            The subgradient is discontinuous at pnl[s] = VaR_alpha (indicator jump).
            Validation uses SEED=1337 so no scenario lands at the boundary.
            dVaR/dpnl is not computed: VaR is a quantile and non-differentiable.


corr_path_gen:
  R = Z @ L^T  (L lower-triangular Cholesky factor; cast to float32 at entry)
  Forward:  cache Z and L for backward.
  Backward:
    dLoss/dZ[s, :] = L^T @ (dLoss/dR[s, :])  ->  g_Z = g_R @ L   [S x N]
    dLoss/dL       = (dLoss/dR)^T @ Z                              [N x N]
  Upper triangle of dLoss/dL masked to zero (L is lower-triangular).
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np

# Enable float64 at module import time; jax_enable_x64 must be set before
# any JAX computation.  Downstream callers may also set this.
jax.config.update("jax_enable_x64", True)


# tail_risk_reduce JAX primitive


def _tail_risk_callback(pnl: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Inner callback: calls the NumPy two-pass histogram implementation."""
    from risk_engine.kernels.tail_risk_reduce import _tail_risk_reduce_numpy

    var, cvar = _tail_risk_reduce_numpy(np.asarray(pnl, dtype=np.float32), alpha=alpha)
    return np.asarray(var, dtype=np.float64), np.asarray(cvar, dtype=np.float64)


@functools.partial(jax.custom_vjp, nondiff_argnums=(1,))
def tail_risk_reduce_jax(pnl: jax.Array, alpha: float = 0.99) -> tuple[jax.Array, jax.Array]:
    """JAX-traceable VaR/CVaR via two-pass histogram.

    Wraps tail_risk_reduce as an opaque pure_callback so it compiles into
    JIT-compiled graphs.  Differentiation requires the custom VJP below.

    Args:
        pnl:   [S] float32 per-scenario portfolio P&L.
        alpha: Confidence level (non-differentiable static arg).

    Returns:
        (var_alpha, cvar_alpha) as float64 scalars.
    """
    result_shape = (
        jax.ShapeDtypeStruct((), jnp.float64),
        jax.ShapeDtypeStruct((), jnp.float64),
    )
    return jax.pure_callback(
        lambda p: _tail_risk_callback(p, alpha),
        result_shape,
        pnl,
    )


def _tail_risk_fwd(pnl: jax.Array, alpha: float):
    """Forward pass: call the callback and cache residuals for backward.

    Residuals: tail_mask [S] float64, K float64 (tail count).
    """
    result_shape = (
        jax.ShapeDtypeStruct((), jnp.float64),
        jax.ShapeDtypeStruct((), jnp.float64),
    )
    # Call pure_callback directly, not through the custom_vjp wrapper,
    # to avoid infinite recursion in the VJP trace.
    result = jax.pure_callback(
        lambda p: _tail_risk_callback(p, alpha),
        result_shape,
        pnl,
    )
    var, cvar = result

    # ∂CVaR/∂pnl[s] = I(pnl[s] ≤ VaR) / K  (subgradient; discontinuous at boundary)
    # Cache in float64 to match the scalar output dtype and avoid precision loss
    # when K is small (~1% of S).
    pnl_f64 = pnl.astype(jnp.float64)
    tail_mask = (pnl_f64 <= var).astype(jnp.float64)  # 1.0 for tail, 0.0 otherwise
    K = jnp.maximum(tail_mask.sum(), 1.0)  # guard against empty tail

    return result, (tail_mask, K)


def _tail_risk_bwd(alpha: float, res: tuple, g: tuple):
    """Backward pass: CVaR subgradient ∂CVaR/∂pnl[s] = tail_mask[s] / K.

    The subgradient is undefined at the VaR boundary (indicator discontinuity).
    SEED=1337 guarantees no evaluation point lands there.

    g = (g_var, g_cvar): we only propagate the CVaR component since VaR is
    a non-differentiable quantile and g_var is 0 in the CVaR loss.
    """
    tail_mask, K = res
    _g_var, g_cvar = g
    # g_pnl[s] = g_cvar · (1/K) · I(pnl[s] ≤ VaR)
    g_pnl = (g_cvar * tail_mask / K).astype(jnp.float32)
    return (g_pnl,)  # one gradient per differentiable arg (pnl); alpha is nondiff


tail_risk_reduce_jax.defvjp(_tail_risk_fwd, _tail_risk_bwd)


# corr_path_gen JAX primitive


def _corr_path_gen_callback(L: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """Inner callback: calls the NumPy corr_path_gen reference."""
    from risk_engine.kernels.corr_path_gen import _corr_path_gen_numpy

    return _corr_path_gen_numpy(np.asarray(L, dtype=np.float64), np.asarray(Z, dtype=np.float32))


@jax.custom_vjp
def corr_path_gen_jax(L: jax.Array, Z: jax.Array) -> jax.Array:
    """JAX-traceable correlated scenario generation R = Z @ L^T.

    Wraps corr_path_gen as an opaque pure_callback.  VJP registered below.

    Args:
        L: [N, N] float64 lower-triangular Cholesky factor (cast to float32
           inside the kernel).
        Z: [S, N] float32 standard-normal innovations.

    Returns:
        R: [S, N] float32 correlated log-return scenarios.
    """
    S, N = Z.shape[0], L.shape[0]
    result_shape = jax.ShapeDtypeStruct((S, N), jnp.float32)
    return jax.pure_callback(_corr_path_gen_callback, result_shape, L, Z)


def _corr_path_gen_fwd(L: jax.Array, Z: jax.Array):
    """Forward pass: compute R and cache L, Z for the backward."""
    S, N = Z.shape[0], L.shape[0]
    result_shape = jax.ShapeDtypeStruct((S, N), jnp.float32)
    # Call pure_callback directly to avoid recursive custom_vjp invocation.
    R = jax.pure_callback(_corr_path_gen_callback, result_shape, L, Z)
    return R, (L, Z)


def _corr_path_gen_bwd(res: tuple, g_R: jax.Array):
    """Backward pass: propagate g_R through R = Z @ L^T.

    Derivation (R[s,n] = Σ_k Z[s,k] L[n,k]):
      ∂Loss/∂Z[s, :] = Lᵀ · (∂Loss/∂R[s, :])  →  g_Z = g_R @ L   [S, N]
      ∂Loss/∂L[n, k] = Σ_s (∂Loss/∂R[s,n]) Z[s,k]  →  g_L = g_R^T @ Z  [N, N]

    Upper triangle of g_L masked to zero. L is lower-triangular; its upper
    entries are undefined (dpotrf leaves them untouched). Allowing gradients
    to flow into the upper triangle would corrupt the Cholesky structure.
    """
    L, Z = res

    # g_Z = g_R @ L  (float32: Z and R are float32)
    L_f32 = L.astype(jnp.float32)
    g_Z = g_R @ L_f32  # [S, N]

    # g_L = g_R^T @ Z  (float64: L is float64, upcast for gradient dtype match)
    g_R_f64 = g_R.astype(jnp.float64)
    Z_f64 = Z.astype(jnp.float64)
    g_L = g_R_f64.T @ Z_f64  # [N, N]

    # Mask upper triangle to zero: L is lower-triangular by construction.
    # Gradients into upper entries are structurally meaningless and must be zero.
    g_L = jnp.tril(g_L)  # zero out entries where col > row

    return g_L, g_Z


corr_path_gen_jax.defvjp(_corr_path_gen_fwd, _corr_path_gen_bwd)
