#!/usr/bin/env python3
"""
Benchmark runner for GPU risk-engine kernels.

Usage:
    python benchmarks/run_all.py --kernel corr_path_gen

Outputs (same directory as this script):
    results.csv: full timing table (all backends, all (N,S) cells)

    baseline.json: headline metrics for CI regression gate


On GPU machines all four backends run: Triton, cuBLAS dtrmm, cuBLAS dgemm, NumPy.
On CPU-only machines only NumPy runs; GPU cells are filled with NaN.

Timing: 10 repeats, median +/- IQR (right-skewed distribution, not +/-1 sigma).

"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np

BENCH_DIR = Path(__file__).parent
RESULTS_CSV = BENCH_DIR / "results.csv"
BASELINE_JSON = BENCH_DIR / "baseline.json"
N_REPEATS = 10

# Full benchmark grid; reduced on CPU to keep wall-time reasonable.
N_VALUES_GPU = [50, 200, 500]
S_VALUES_GPU = [10_000, 50_000, 100_000, 500_000]
N_VALUES_CPU = [50, 200, 500]
S_VALUES_CPU = [1_000, 5_000, 10_000]


# Hardware detection
_HAS_TORCH = False
_GPU_AVAILABLE = False
_HAS_TRITON = False

try:
    import torch

    _HAS_TORCH = True
    _GPU_AVAILABLE = torch.cuda.is_available()
except ModuleNotFoundError:
    pass

try:
    import triton  # noqa: F401

    _HAS_TRITON = True
except ModuleNotFoundError:
    pass


# Timing helpers


def _time_fn_cpu(fn, *args, n_repeats: int = N_REPEATS) -> tuple[float, float]:
    """Return (median_ms, iqr_ms) using wall-clock time."""
    times = []
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        fn(*args)
        times.append((time.perf_counter() - t0) * 1e3)
    times.sort()
    q1 = times[len(times) // 4]
    q3 = times[3 * len(times) // 4]
    return float(np.median(times)), float(q3 - q1)


def _time_fn_gpu(fn, *args, n_repeats: int = N_REPEATS) -> tuple[float, float]:
    """Return (median_ms, iqr_ms) using CUDA events."""
    import torch

    start_ev = [torch.cuda.Event(enable_timing=True) for _ in range(n_repeats)]
    end_ev = [torch.cuda.Event(enable_timing=True) for _ in range(n_repeats)]
    for i in range(n_repeats):
        start_ev[i].record()
        fn(*args)
        end_ev[i].record()
    torch.cuda.synchronize()
    times = [s.elapsed_time(e) for s, e in zip(start_ev, end_ev)]
    times.sort()
    q1 = times[len(times) // 4]
    q3 = times[3 * len(times) // 4]
    return float(np.median(times)), float(q3 - q1)


def _gflops(N: int, S: int, ms: float) -> float:
    """Triangular matmul FLOPs ≈ S × N(N+1)/2 × 2 MAC."""
    flops = 2.0 * S * N * (N + 1) / 2
    return flops / (ms * 1e-3) / 1e9


# corr_path_gen benchmark


def _make_inputs(N: int, S: int, seed: int = 42):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((N * 3, N))
    sigma = A.T @ A / (N * 3) + np.eye(N) * 0.1
    L = np.linalg.cholesky(sigma)  # float64 lower-triangular
    Z = rng.standard_normal((S, N)).astype(np.float32)
    return L, Z, sigma


def bench_corr_path_gen():
    from risk_engine.kernels.corr_path_gen import (
        _corr_path_gen_numpy,
        _corr_path_gen_triton,
    )

    n_vals = N_VALUES_GPU if _GPU_AVAILABLE else N_VALUES_CPU
    s_vals = S_VALUES_GPU if _GPU_AVAILABLE else S_VALUES_CPU

    rows = []
    print(f"\n{'':=<72}")
    print(f"  corr_path_gen benchmark  |  GPU={'yes' if _GPU_AVAILABLE else 'no (NumPy only)'}")
    print(f"  Platform: {platform.platform()}")
    print(f"{'':=<72}")
    print(f"{'backend':<16} {'N':>5} {'S':>8} {'median_ms':>12} {'iqr_ms':>10} {'GFLOPS':>8}")
    print(f"{'-' * 16} {'-' * 5} {'-' * 8} {'-' * 12} {'-' * 10} {'-' * 8}")

    for N in n_vals:
        for S in s_vals:
            L, Z, _ = _make_inputs(N, S)

            # --- NumPy ---
            med, iqr = _time_fn_cpu(_corr_path_gen_numpy, L, Z)
            gf = _gflops(N, S, med)
            print(f"{'numpy':<16} {N:>5} {S:>8} {med:>12.2f} {iqr:>10.2f} {gf:>8.2f}")
            rows.append(
                dict(
                    kernel="corr_path_gen",
                    backend="numpy",
                    N=N,
                    S=S,
                    median_ms=med,
                    iqr_ms=iqr,
                    GFLOPS=gf,
                )
            )

            if not _GPU_AVAILABLE:
                for be in ("triton", "cublas_dtrmm", "cublas_dgemm"):
                    rows.append(
                        dict(
                            kernel="corr_path_gen",
                            backend=be,
                            N=N,
                            S=S,
                            median_ms=float("nan"),
                            iqr_ms=float("nan"),
                            GFLOPS=float("nan"),
                        )
                    )
                continue

            # --- Triton ---
            if _HAS_TRITON:
                import torch

                med, iqr = _time_fn_gpu(
                    lambda: _corr_path_gen_triton(L, Z, 32, 16), n_repeats=N_REPEATS
                )
                gf = _gflops(N, S, med)
                print(f"{'triton':<16} {N:>5} {S:>8} {med:>12.2f} {iqr:>10.2f} {gf:>8.2f}")
                rows.append(
                    dict(
                        kernel="corr_path_gen",
                        backend="triton",
                        N=N,
                        S=S,
                        median_ms=med,
                        iqr_ms=iqr,
                        GFLOPS=gf,
                    )
                )
            else:
                rows.append(
                    dict(
                        kernel="corr_path_gen",
                        backend="triton",
                        N=N,
                        S=S,
                        median_ms=float("nan"),
                        iqr_ms=float("nan"),
                        GFLOPS=float("nan"),
                    )
                )

            # --- cuBLAS dtrmm (triangular matmul, exploits triangular structure) ---
            import torch

            L_f32 = torch.from_numpy(L.astype(np.float32)).cuda().contiguous()
            Z_t = torch.from_numpy(Z).cuda().contiguous()  # [S, N]

            def _dtrmm():
                # torch.triangular_solve dispatches cuBLAS dtrmm
                # B = L @ B where B = Z^T [N, S] → result [N, S]
                torch.linalg.solve_triangular(L_f32, Z_t.T, upper=False)

            try:
                med, iqr = _time_fn_gpu(_dtrmm)
                gf = _gflops(N, S, med)
                print(f"{'cublas_dtrmm':<16} {N:>5} {S:>8} {med:>12.2f} {iqr:>10.2f} {gf:>8.2f}")
                rows.append(
                    dict(
                        kernel="corr_path_gen",
                        backend="cublas_dtrmm",
                        N=N,
                        S=S,
                        median_ms=med,
                        iqr_ms=iqr,
                        GFLOPS=gf,
                    )
                )
            except Exception as e:
                print(f"{'cublas_dtrmm':<16} {N:>5} {S:>8}  (error: {e})")
                rows.append(
                    dict(
                        kernel="corr_path_gen",
                        backend="cublas_dtrmm",
                        N=N,
                        S=S,
                        median_ms=float("nan"),
                        iqr_ms=float("nan"),
                        GFLOPS=float("nan"),
                    )
                )

            # --- cuBLAS dgemm (dense matmul, FLOPs baseline) ---
            def _dgemm():
                # Full dense matmul: R = Z @ L^T  [S, N] @ [N, N] → [S, N]
                torch.mm(Z_t, L_f32.T)

            med, iqr = _time_fn_gpu(_dgemm)
            gf_dense = 2.0 * S * N * N / (med * 1e-3) / 1e9
            print(f"{'cublas_dgemm':<16} {N:>5} {S:>8} {med:>12.2f} {iqr:>10.2f} {gf_dense:>8.2f}")
            rows.append(
                dict(
                    kernel="corr_path_gen",
                    backend="cublas_dgemm",
                    N=N,
                    S=S,
                    median_ms=med,
                    iqr_ms=iqr,
                    GFLOPS=gf_dense,
                )
            )

    print()
    return rows


# batched_payoff benchmark


def bench_batched_payoff():
    from risk_engine.kernels.batched_payoff import (
        _batched_payoff_numpy,
        _batched_payoff_triton,
    )

    n_vals = N_VALUES_GPU if _GPU_AVAILABLE else N_VALUES_CPU
    s_vals = S_VALUES_GPU if _GPU_AVAILABLE else S_VALUES_CPU

    rows = []
    print(f"\n{'':=<72}")
    print(f"  batched_payoff benchmark  |  GPU={'yes' if _GPU_AVAILABLE else 'no (NumPy only)'}")
    print(f"  Platform: {platform.platform()}")
    print(f"{'':=<72}")
    print(f"{'backend':<16} {'N':>5} {'S':>8} {'median_ms':>12} {'iqr_ms':>10} {'GFLOPS':>8}")
    print(f"{'-' * 16} {'-' * 5} {'-' * 8} {'-' * 12} {'-' * 10} {'-' * 8}")

    for N in n_vals:
        for S in s_vals:
            rng = np.random.default_rng(42)
            R = rng.standard_normal((S, N)).astype(np.float32)
            pos = rng.uniform(0.5, 2.0, N).astype(np.float32)
            it = (np.arange(N) % 4).astype(np.int32)
            params = np.column_stack(
                [
                    rng.uniform(90, 110, N).astype(np.float32),
                    np.ones(N, dtype=np.float32),
                    np.full(N, 0.05, dtype=np.float32),
                    np.full(N, 100.0, dtype=np.float32),
                ]
            )

            # Throughput metric: scenario × instrument evaluations per second
            def _gflops_payoff(N: int, S: int, ms: float) -> float:
                # ~5 FLOPs per (s, n) cell (exp + select + multiply): use S×N as proxy
                return (S * N * 5) / (ms * 1e-3) / 1e9

            # --- NumPy ---
            med, iqr = _time_fn_cpu(_batched_payoff_numpy, R, pos, it, params)
            gf = _gflops_payoff(N, S, med)
            print(f"{'numpy':<16} {N:>5} {S:>8} {med:>12.2f} {iqr:>10.2f} {gf:>8.2f}")
            rows.append(
                dict(
                    kernel="batched_payoff",
                    backend="numpy",
                    N=N,
                    S=S,
                    median_ms=med,
                    iqr_ms=iqr,
                    GFLOPS=gf,
                )
            )

            if not _GPU_AVAILABLE:
                for be in ("triton",):
                    rows.append(
                        dict(
                            kernel="batched_payoff",
                            backend=be,
                            N=N,
                            S=S,
                            median_ms=float("nan"),
                            iqr_ms=float("nan"),
                            GFLOPS=float("nan"),
                        )
                    )
                continue

            # --- Triton ---
            if _HAS_TRITON:
                med, iqr = _time_fn_gpu(
                    lambda: _batched_payoff_triton(R, pos, it, params, 32, 16),
                    n_repeats=N_REPEATS,
                )
                gf = _gflops_payoff(N, S, med)
                print(f"{'triton':<16} {N:>5} {S:>8} {med:>12.2f} {iqr:>10.2f} {gf:>8.2f}")
                rows.append(
                    dict(
                        kernel="batched_payoff",
                        backend="triton",
                        N=N,
                        S=S,
                        median_ms=med,
                        iqr_ms=iqr,
                        GFLOPS=gf,
                    )
                )
            else:
                rows.append(
                    dict(
                        kernel="batched_payoff",
                        backend="triton",
                        N=N,
                        S=S,
                        median_ms=float("nan"),
                        iqr_ms=float("nan"),
                        GFLOPS=float("nan"),
                    )
                )

    print()
    return rows


# Write outputs


def _write_csv(rows: list[dict]):
    import csv

    fieldnames = ["kernel", "backend", "N", "S", "median_ms", "iqr_ms", "GFLOPS"]
    with open(RESULTS_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"Results written to {RESULTS_CSV}")


def _write_baseline(rows: list[dict]):
    baseline = {}
    if Path(BASELINE_JSON).exists():
        with open(BASELINE_JSON) as f:
            baseline = json.load(f)

    target_N = 200
    target_S = 100_000 if _GPU_AVAILABLE else 10_000

    def _find(kernel, backend):
        for r in rows:
            if (
                r["kernel"] == kernel
                and r["backend"] == backend
                and r["N"] == target_N
                and r["S"] == target_S
            ):
                return r["median_ms"]
        return None

    # corr_path_gen headline
    cpg_entry = {
        "version": "1.0",
        "platform": platform.platform(),
        "gpu_available": _GPU_AVAILABLE,
        "headline_N": target_N,
        "headline_S": target_S,
    }
    for be in ["numpy", "triton", "cublas_dtrmm", "cublas_dgemm"]:
        v = _find("corr_path_gen", be)
        if v is not None and not (isinstance(v, float) and np.isnan(v)):
            cpg_entry[f"{be}_ms"] = round(v, 3)
    if any(k.startswith("numpy") or k.startswith("triton") for k in cpg_entry):
        baseline["corr_path_gen"] = cpg_entry

    # batched_payoff headline
    bp_entry = {
        "version": "1.0",
        "platform": platform.platform(),
        "gpu_available": _GPU_AVAILABLE,
        "headline_N": target_N,
        "headline_S": target_S,
    }
    for be in ["numpy", "triton"]:
        v = _find("batched_payoff", be)
        if v is not None and not (isinstance(v, float) and np.isnan(v)):
            bp_entry[f"{be}_ms"] = round(v, 3)
    if any(k in bp_entry for k in ("numpy_ms", "triton_ms")):
        baseline["batched_payoff"] = bp_entry

    # tail_risk_reduce headline: keyed by S only (no N dimension)
    trl_s = 100_000 if _GPU_AVAILABLE else 10_000
    trl_entry = {
        "version": "1.0",
        "platform": platform.platform(),
        "gpu_available": _GPU_AVAILABLE,
        "headline_S": trl_s,
    }
    for be in ["histogram", "sort"]:
        for r in rows:
            if r["kernel"] == "tail_risk_reduce" and r["backend"] == be and r["S"] == trl_s:
                v = r["median_ms"]
                if v is not None and not (isinstance(v, float) and np.isnan(v)):
                    trl_entry[f"{be}_ms"] = round(v, 3)
    if any(k in trl_entry for k in ("histogram_ms", "sort_ms")):
        baseline["tail_risk_reduce"] = trl_entry

    with open(BASELINE_JSON, "w") as f:
        json.dump(baseline, f, indent=2)
    print(f"Baseline written to {BASELINE_JSON}")


# tail_risk_reduce benchmark (histogram vs sort)


def bench_tail_risk_reduce():
    from risk_engine.kernels.tail_risk_reduce import (
        _tail_risk_reduce_numpy,
        _tail_risk_reduce_sort,
    )

    # tail_risk_reduce has no N dimension; vary S only
    s_vals_gpu = [10_000, 50_000, 100_000, 500_000]
    s_vals_cpu = [1_000, 5_000, 10_000, 50_000]
    s_vals = s_vals_gpu if _GPU_AVAILABLE else s_vals_cpu

    rows = []
    print(f"\n{'':=<72}")
    print(f"  tail_risk_reduce benchmark  |  GPU={'yes' if _GPU_AVAILABLE else 'no (NumPy only)'}")
    print(f"  Platform: {platform.platform()}")
    print("  Comparing: O(S) histogram vs O(S log S) sort (thrust::sort analog)")
    print(f"{'':=<72}")
    print(f"{'backend':<16} {'S':>8} {'median_ms':>12} {'iqr_ms':>10}")
    print(f"{'-' * 16} {'-' * 8} {'-' * 12} {'-' * 10}")

    for S in s_vals:
        rng = np.random.default_rng(42)
        pnl = (rng.standard_normal(S) - 0.5).astype(np.float32)

        # --- histogram (two-pass, O(S)) ---
        med, iqr = _time_fn_cpu(_tail_risk_reduce_numpy, pnl)
        print(f"{'histogram':<16} {S:>8} {med:>12.3f} {iqr:>10.3f}")
        rows.append(
            dict(
                kernel="tail_risk_reduce",
                backend="histogram",
                N=0,
                S=S,
                median_ms=med,
                iqr_ms=iqr,
                GFLOPS=float("nan"),
            )
        )

        # --- sort (O(S log S), thrust::sort analog) ---
        med, iqr = _time_fn_cpu(_tail_risk_reduce_sort, pnl)
        print(f"{'sort':<16} {S:>8} {med:>12.3f} {iqr:>10.3f}")
        rows.append(
            dict(
                kernel="tail_risk_reduce",
                backend="sort",
                N=0,
                S=S,
                median_ms=med,
                iqr_ms=iqr,
                GFLOPS=float("nan"),
            )
        )

        if _GPU_AVAILABLE and _HAS_TRITON:
            from risk_engine.kernels.tail_risk_reduce import _tail_risk_reduce_triton

            med, iqr = _time_fn_gpu(lambda: _tail_risk_reduce_triton(pnl))
            print(f"{'triton_hist':<16} {S:>8} {med:>12.3f} {iqr:>10.3f}")
            rows.append(
                dict(
                    kernel="tail_risk_reduce",
                    backend="triton_hist",
                    N=0,
                    S=S,
                    median_ms=med,
                    iqr_ms=iqr,
                    GFLOPS=float("nan"),
                )
            )

    print()
    return rows


# CLI

_KERNEL_REGISTRY = {
    "corr_path_gen": bench_corr_path_gen,
    "batched_payoff": bench_batched_payoff,
    "tail_risk_reduce": bench_tail_risk_reduce,
}


def main():
    parser = argparse.ArgumentParser(description="GPU risk engine benchmark runner")
    parser.add_argument(
        "--kernel",
        choices=list(_KERNEL_REGISTRY),
        default=None,
        help="Kernel to benchmark.  Omit to run all kernels in sequence.",
    )
    args = parser.parse_args()

    kernels = [args.kernel] if args.kernel else list(_KERNEL_REGISTRY)
    all_rows: list[dict] = []
    for k in kernels:
        rows = _KERNEL_REGISTRY[k]()
        all_rows.extend(rows)

    _write_csv(all_rows)
    _write_baseline(all_rows)


if __name__ == "__main__":
    main()
