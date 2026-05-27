// All arithmetic in float64 throughout this C++17 preprocessing layer.
// Upper triangle is masked to zero before returning: dpotrf leaves it undefined.
// All allocation at construction time; zero cudaMalloc calls on the critical
// path.
//
// Memory: cudaMallocHost (pinned) on CUDA-enabled builds; falls back to aligned
// new[] on CPU-only / macOS dev builds.  RAII: no allocation on the critical
// path.
//
// dpotrf calling convention (C row-major vs Fortran column-major):
//   dpotrf_("U", N, a, N, info) reads A^T in Fortran column-major (= A since A
//   is symmetric) and writes the Cholesky factor into what LAPACK calls its
//   upper triangle = the C row-major LOWER triangle.  The result satisfies A =
//   L * L^T in C indexing.
#include "cholesky_pinned.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "higham_psd.h"

#ifdef __has_include
#if __has_include(<cuda_runtime.h>)
#include <cuda_runtime.h>
#define RISK_ENGINE_HAVE_CUDA 1
#endif
#endif

extern "C" {
void dpotrf_(char* uplo, int* n, double* a, int* lda, int* info);
}

namespace risk_engine {

namespace {

double* alloc_pinned(std::size_t n_elem) {
#ifdef RISK_ENGINE_HAVE_CUDA
  double* ptr = nullptr;
  cudaError_t err = cudaMallocHost(reinterpret_cast<void**>(&ptr), n_elem * sizeof(double));
  if (err != cudaSuccess || !ptr) throw std::runtime_error("cudaMallocHost failed");
  return ptr;
#else
  // CPU-only / macOS dev build: plain heap allocation.
  return new double[n_elem];
#endif
}

void free_pinned(double* ptr) {
#ifdef RISK_ENGINE_HAVE_CUDA
  if (ptr) cudaFreeHost(ptr);
#else
  delete[] ptr;
#endif
}

// Run dpotrf on `data` in-place. Returns LAPACK info code (0 = success).
int run_dpotrf(double* data, int N) {
  char uplo = 'U';  // see file-level comment for row/col-major convention
  int lda = N, info = 0;
  dpotrf_(&uplo, &N, data, &lda, &info);
  return info;
}

// Zero the upper triangle (i > j excluded; zero positions where col > row).
void mask_upper_triangle(double* data, int N) {
  for (int i = 0; i < N; ++i)
    for (int j = i + 1; j < N; ++j) data[i * N + j] = 0.0;
}

}  // namespace

CholeskyPinned::CholeskyPinned(const std::vector<double>& cov, int n) : N_(n) {
  const std::size_t sz = static_cast<std::size_t>(n) * n;
  pinned_ = alloc_pinned(sz);
  std::copy(cov.begin(), cov.end(), pinned_);

  int info = run_dpotrf(pinned_, n);

  if (info != 0) {
    // Repair via HighamPSD (Dykstra's alternating projections) and retry.
    HighamPSD hp(cov, n);
    auto repaired = hp.compute();
    // HighamPSD converges to lambda_min = 0 (the PSD cone boundary), which is
    // numerically insufficient for Cholesky.  A minimal diagonal jitter pushes
    // all eigenvalues strictly above zero without materially changing the
    // matrix.
    double trace_rep = 0.0;
    for (int i = 0; i < n; ++i) trace_rep += repaired[static_cast<std::size_t>(i) * n + i];
    const double jitter = (trace_rep / n) * 1e-8;
    for (int i = 0; i < n; ++i) repaired[static_cast<std::size_t>(i) * n + i] += jitter;
    std::copy(repaired.begin(), repaired.end(), pinned_);
    info = run_dpotrf(pinned_, n);
    if (info != 0) {
      free_pinned(pinned_);
      pinned_ = nullptr;
      throw std::runtime_error(
          "dpotrf failed after HighamPSD repair (info=" + std::to_string(info) + ")");
    }
  }

  mask_upper_triangle(pinned_, n);
}

CholeskyPinned::~CholeskyPinned() {
  free_pinned(pinned_);
  pinned_ = nullptr;
}

CholeskyPinned::CholeskyPinned(CholeskyPinned&& other) noexcept
    : pinned_(other.pinned_), N_(other.N_) {
  other.pinned_ = nullptr;
  other.N_ = 0;
}

CholeskyPinned& CholeskyPinned::operator=(CholeskyPinned&& other) noexcept {
  if (this != &other) {
    free_pinned(pinned_);
    pinned_ = other.pinned_;
    N_ = other.N_;
    other.pinned_ = nullptr;
    other.N_ = 0;
  }
  return *this;
}

const double* CholeskyPinned::data() const noexcept { return pinned_; }
std::size_t CholeskyPinned::size() const noexcept { return static_cast<std::size_t>(N_) * N_; }
int CholeskyPinned::dim() const noexcept { return N_; }

}  // namespace risk_engine
