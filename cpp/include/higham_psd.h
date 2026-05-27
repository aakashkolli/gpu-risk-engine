#pragma once
#include <vector>

namespace risk_engine {

// Nearest symmetric PSD matrix via Dykstra's alternating projections (Higham
// 1988, IMA J. Numer. Anal.).
//
// P_S: projection onto symmetric matrices: (A + Aᵀ) / 2
// P_PSD: projection onto PSD cone: zero-threshold negative eigenvalues via
// dsyev
//
// Applied only when λ_min(Σ) < -1e-10 (checked via dsyev smallest eigenvalue).
// Iterates until ‖Σ_{k+1} - Σ_k‖_F / ‖Σ_k‖_F < 1e-12.
//
// Note: Newton-Schulz is a matrix sign/square-root iteration: unrelated to
// this convex projection algorithm.
class HighamPSD {
 public:
  // matrix: N×N row-major symmetric matrix
  // n: dimension N
  explicit HighamPSD(const std::vector<double>& matrix, int n);

  // Returns N×N row-major nearest PSD matrix.
  // Returns the input unchanged if λ_min >= -1e-10 (no repair needed).
  std::vector<double> compute();

  int iterations() const noexcept;

 private:
  std::vector<double> matrix_;
  int N_;
  int iters_{0};
};

}  // namespace risk_engine
