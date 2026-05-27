#pragma once
#include <cstddef>
#include <memory>
#include <vector>

namespace risk_engine {

// RAII wrapper around a LAPACK dpotrf Cholesky factorization with
// cudaMallocHost pinned host memory for zero-copy DMA to GPU.
//
// dpotrf(uplo='L') fills only the lower triangle. The upper triangle output is
// undefined: masked to zero before any kernel reads.
//
// On dpotrf failure (info != 0): applies HighamPSD once and retries.
// If still failing: throws std::runtime_error.
//
// Residual tolerance: max|L @ Lᵀ - Σ|_∞ < 1e-10
//
// Zero cudaMalloc calls on the critical path.
// All pinned buffers are allocated at construction time.
class CholeskyPinned {
 public:
  // cov: N×N row-major PSD covariance matrix
  // n: dimension N
  explicit CholeskyPinned(const std::vector<double>& cov, int n);
  ~CholeskyPinned();

  CholeskyPinned(const CholeskyPinned&) = delete;
  CholeskyPinned& operator=(const CholeskyPinned&) = delete;
  CholeskyPinned(CholeskyPinned&&) noexcept;
  CholeskyPinned& operator=(CholeskyPinned&&) noexcept;

  // Returns N×N row-major lower-triangular Cholesky factor L.
  // Upper triangle is zeroed. Backed by pinned host memory.
  const double* data() const noexcept;
  std::size_t size() const noexcept;
  int dim() const noexcept;

 private:
  double* pinned_{nullptr};
  int N_{0};
};

}  // namespace risk_engine
