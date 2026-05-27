# GPU-Accelerated Differentiable Portfolio Risk Engine

Monte Carlo VaR/CVaR computation and gradient-based portfolio optimisation on CUDA GPUs.

Three custom Triton kernels replace the standard cuBLAS/cuDNN path:

| Kernel | Operation | Design point |
| --- | --- | --- |
| `corr_path_gen` | R = Z @ L^T (correlated scenario generation) | SRAM-tiled lower-triangular matmul; ~2x FLOPs vs dense GEMM |
| `batched_payoff` | Terminal payoffs + at-expiry deltas for 4 instrument types | `tl.where` predication eliminates warp divergence |
| `tail_risk_reduce` | Two-pass histogram VaR/CVaR; B=1024 bins | O(S) vs O(S log S) for `thrust::sort`; float64 tail accumulation |

JAX custom VJP rules over the Triton kernels enable `jax.grad(compute_cvar)(positions)`, closing the loop between risk measurement and gradient-based CVaR-constrained optimisation.

---

## Architecture

```mermaid
flowchart TD
    A([returns.parquet]) --> B

    subgraph B["C++17 Preprocessing Layer · float64"]
        direction TB
        B1["LedoitWolfShrinkage\nanalytical α* — Ledoit-Wolf 2004"]
        B2["HighamPSD\nnearest-PSD via Dykstra's projection — Higham 1988"]
        B3["CholeskyPinned\nLAPACK dpotrf + pinned host buffer"]
        B1 --> B2 --> B3
    end

    B3 -->|"L  [N×N] float64\ncast to float32 at kernel boundary"| K1

    subgraph TRITON["Triton GPU Kernels · float32"]
        direction TB
        K1["corr_path_gen\nZ [S×N] float32 → R = Z @ Lᵀ [S×N] float32\nSRAM-tiled lower-triangular matmul"]
        K2["batched_payoff\nR, positions, types, params\n→ pnl [S×N], deltas [S×N] float32\ntl.where predication, 4 instrument types"]
        K3["tail_risk_reduce\npnl [S] float32\n→ VaR_α, CVaR_α  float64\ntwo-pass histogram, B=1024 bins"]
        K1 --> K2 --> K3
    end

    subgraph JAX["JAX Differentiable Wrapper · jax_wrapper.py"]
        direction TB
        J1["corr_path_gen_jax\npure_callback + custom VJP"]
        J2["tail_risk_reduce_jax\npure_callback + custom VJP"]
    end

    K1 -.->|VJP registered| J1
    K3 -.->|VJP registered| J2

    J1 & J2 --> OPT

    subgraph OPT["CVaR-Constrained Optimizer · optimizer.py"]
        O1["Augmented Lagrangian\nmin -μᵀw  s.t.  CVaR_α(w) ≤ B, ‖w‖₁ ≤ C\ndual update + L1-ball projection — Duchi et al. 2008"]
    end

    OPT --> R([RiskReport\nVaR · CVaR · sensitivities · terminal deltas])
```

---

## Numerical Design

| Property | Detail |
| --- | --- |
| CVaR_alpha <= VaR_alpha < 0 | Loss-ordering property; asserted in `engine.py` and `test_full_pipeline.py` |
| +inf padding sentinels filtered | Prevents histogram range collapse; enforced in `tail_risk_reduce.py` Pass 1 |
| Upper triangle of L masked to zero | Preserves Cholesky structure in VJP; enforced in `jax_wrapper.py` |
| VJP validation: SEED=1337, eps=1e-4, tol=1e-3 | Avoids VaR boundary; see `test_vjp_correctness.py` |
| Zero cudaMalloc in `compute_risk_report()` hot path | All buffers pre-allocated at load time |
| CVaR tail accumulation in float64 | Avoids catastrophic cancellation; enforced in `tail_risk_reduce.py` and `jax_wrapper.py` |

---

## Repository Structure

```text
gpu-risk-engine/
├── cpp/                                   # C++17 preprocessing layer (pybind11)
│   ├── include/                           # Headers: LedoitWolf, HighamPSD, CholeskyPinned
│   └── src/                               # Implementations + bindings.cpp
│
├── src/
│   └── risk_engine/
│       ├── kernels/
│       │   ├── corr_path_gen.py           # Triton kernel 1: R = Z @ L^T
│       │   ├── batched_payoff.py          # Triton kernel 2: terminal payoffs + deltas
│       │   └── tail_risk_reduce.py        # Triton kernel 3: histogram VaR/CVaR
│       │
│       ├── jax_wrapper.py                 # JAX pure_callback + custom VJP registration
│       ├── optimizer.py                   # Augmented Lagrangian CVaR-constrained optimizer
│       └── engine.py                      # RiskEngine orchestration class
│
├── tests/
│   ├── unit/                              # Per-kernel correctness tests (CPU)
│   ├── integration/                       # End-to-end pipeline tests
│   └── test_vjp_correctness.py            # VJP vs centered finite differences
│
├── benchmarks/
│   ├── run_all.py                         # Full (N, S) grid benchmark runner
│   ├── results.csv                        # Timing table (median ± IQR)
│   ├── baseline.json                      # CI regression baseline
│   └── nsight/                            # Nsight Compute metric CSVs
│                                          # (exclude .ncu-rep binaries)
│
├── Dockerfile                             # CUDA 12.4 production image
└── environment.yml                        # Conda environment spec
```

---

## Quick Start

```bash
# GPU machine (Ampere or newer)
conda env create -f environment.yml
conda activate gpu-risk-engine

# Verify build
python -c "from risk_engine.kernels import corr_path_gen, batched_payoff, tail_risk_reduce; print('ok')"

# Run unit tests
pytest tests/unit/ -v

# Run GPU tests
pytest tests/ -m gpu -v

# Run benchmarks (full N x S grid)
python benchmarks/run_all.py
```

**macOS / CPU-only debug mode:**

```bash
pip install -e ".[dev]"
RISK_ENGINE_DEBUG_NUMPY=1 pytest tests/ -v
RISK_ENGINE_DEBUG_NUMPY=1 python benchmarks/run_all.py
```

---

## Benchmark Results (macOS M4, CPU-only reference)

CPU timings (NumPy, 10 repeats, median +/- IQR). GPU numbers require a CUDA device.

### corr_path_gen (R = Z @ L^T)

| N | S | numpy median ms | numpy IQR ms | GFLOPS |
| --- | --- | --- | --- | --- |
| 50 | 10 000 | 0.56 | 0.18 | 45.9 |
| 200 | 10 000 | 2.72 | 0.82 | 148.0 |
| 500 | 10 000 | 10.51 | 0.39 | 238.4 |

On GPU: Triton target >= 1.5x PyTorch cuBLAS dgemm at (N=200, S=100K).

### tail_risk_reduce (histogram vs sort)

| S | histogram ms | sort ms | speedup |
| --- | --- | --- | --- |
| 10 000 | 0.66 | 0.39 | N/A (CPU; GPU histogram dominates at S >= 50K) |
| 50 000 | 0.88 | 2.37 | 2.7x |

GPU Triton histogram target: >= 85% warp efficiency.

---

## VJP Validation

```text
SEED=1337  eps=1e-4  tolerance=1e-3

dCVaR/dpositions: max|grad_auto - grad_fd| = 3.4e-05
```

The CVaR subgradient `dCVaR/dpnl[s] = I(pnl[s] <= VaR_alpha) / K` is
discontinuous at the VaR boundary. SEED=1337 ensures no scenario lands there.

---

## Optimization Example

```python
from risk_engine.engine import RiskEngine
from risk_engine.optimizer import CVaROptimizer
import numpy as np

engine = RiskEngine(n_scenarios=50_000, confidence=0.99, seed=42)
engine.load_positions(positions, instrument_types, params)
engine.load_returns("returns.parquet", lookback_days=252)

report = engine.compute_risk_report()
print(f"VaR_99 = {report.var_99:.4f}")
print(f"CVaR_99 = {report.cvar_99:.4f}")

# CVaR-constrained portfolio optimization
rng = np.random.default_rng(42)
Z_opt = rng.standard_normal((10_000, N)).astype(np.float32)
optimizer = CVaROptimizer(engine._L, Z_opt, instrument_types, params)

result = optimizer.optimize(
    w_init=np.zeros(N),
    mu=mu_annual,
    B=report.cvar_99 * 0.8,   # tighten CVaR budget by 20%
    C=1.0,
    n_outer=30, n_inner=20, lr=5e-4,
)
print(f"Optimized E[R] = {result.expected_return:.4f}, CVaR = {result.cvar:.4f}")

# Efficient frontier
budgets = np.linspace(report.cvar_99, report.cvar_99 * 0.5, 10)
frontier = optimizer.efficient_frontier(np.zeros(N), mu_annual, budgets)
fig = engine.plot_efficient_frontier(frontier, output_path="frontier.html")
```

---

## Nsight Compute Profiling

Profile on target CUDA hardware; commit only the extracted CSV, not the binary `.ncu-rep` file:

```bash
ncu --set full -o /tmp/corr_path_gen \
    python -c "from risk_engine.kernels import corr_path_gen; ..."

ncu -i /tmp/corr_path_gen.ncu-rep --csv \
    --metrics launch__occupancy_per_sm,\
              sm__throughput.avg.pct_of_peak_sustained_elapsed,\
              l1tex__t_sectors_pipe_lsu_mem_lg_cmd_op_read_hit_rate,\
              smsp__warp_issue_active.avg.pct_of_peak_sustained_elapsed \
    > benchmarks/nsight/corr_path_gen_metrics.csv
```

