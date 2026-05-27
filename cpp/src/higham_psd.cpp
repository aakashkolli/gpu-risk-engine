// All arithmetic in float64 throughout this C++17 preprocessing layer.
//
// Nearest PSD matrix via Dykstra's alternating projections (Higham 1988,
// IMA J. Numer. Anal. 8:329-346). Only runs when lambda_min < -1e-10.
//
// P_S  : projection onto symmetric matrices → (A + A^T) / 2
// P_PSD: projection onto PSD cone → V * max(Λ, 0) * V^T via LAPACK dsyev
//
// Note: Newton-Schulz is a matrix sign/square-root iteration used for matrix
// inverse approximation: it is unrelated to this convex projection algorithm.
#include "higham_psd.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <stdexcept>
#include <vector>

// LAPACK symmetric eigendecomposition (dsyev).
// jobz='V' computes eigenvalues and eigenvectors.
// uplo='U' reads the (Fortran) upper triangle.
// For a symmetric C row-major matrix, specifying 'U' causes LAPACK to read what
// it perceives as the upper triangle of the Fortran column-major view; because
// the matrix is symmetric both halves are identical so the choice is
// irrelevant. After the call, `a` holds eigenvectors as Fortran columns = C
// rows.
extern "C" {
void dsyev_(char* jobz, char* uplo, int* n, double* a, int* lda, double* w, double* work,
            int* lwork, int* info);
}

namespace risk_engine {

namespace {

// Returns eigenvectors (as rows of the returned matrix, in C row-major) and
// eigenvalues in ascending order.  The returned vector layout:
//   evec[k * N + i] = i-th component of the k-th eigenvector (k = eigenvalue
//   index)
void eigen_sym(int N,
               std::vector<double> A,  // copy: dsyev overwrites in-place
               std::vector<double>& evec, std::vector<double>& evals) {
  evec.resize(N * N);
  evals.resize(N);

  // workspace query
  char jobz = 'V', uplo = 'U';
  int lwork = -1, info;
  double work_query;
  dsyev_(&jobz, &uplo, &N, A.data(), &N, evals.data(), &work_query, &lwork, &info);
  if (info != 0) throw std::runtime_error("dsyev workspace query failed");

  lwork = static_cast<int>(work_query);
  std::vector<double> work(lwork);
  dsyev_(&jobz, &uplo, &N, A.data(), &N, evals.data(), work.data(), &lwork, &info);
  if (info != 0) throw std::runtime_error("dsyev failed in HighamPSD");

  // After dsyev, A contains eigenvectors as Fortran columns.
  // In C row-major: evec[k*N + i] = i-th component of k-th eigenvector.
  evec = std::move(A);
}

// P_PSD: project M onto the PSD cone by zeroing negative eigenvalues.
// result[a*N+b] = sum_k max(lambda_k, 0) * V_ak * V_bk
std::vector<double> project_psd(int N, const std::vector<double>& M) {
  std::vector<double> evec, evals;
  eigen_sym(N, M, evec, evals);

  std::vector<double> result(N * N, 0.0);
  for (int k = 0; k < N; ++k) {
    if (evals[k] <= 0.0) continue;
    for (int a = 0; a < N; ++a)
      for (int b = 0; b < N; ++b) result[a * N + b] += evals[k] * evec[k * N + a] * evec[k * N + b];
  }
  return result;
}

// P_S: project M onto symmetric matrices → (M + M^T) / 2
std::vector<double> project_sym(int N, const std::vector<double>& M) {
  std::vector<double> result(N * N);
  for (int i = 0; i < N; ++i)
    for (int j = 0; j < N; ++j) result[i * N + j] = 0.5 * (M[i * N + j] + M[j * N + i]);
  return result;
}

double frobenius_norm(int N, const std::vector<double>& A) {
  double s = 0.0;
  for (auto v : A) s += v * v;
  return std::sqrt(s);
}

}  // namespace

HighamPSD::HighamPSD(const std::vector<double>& matrix, int n) : matrix_(matrix), N_(n) {}

std::vector<double> HighamPSD::compute() {
  const int N = N_;

  // Check lambda_min; skip if already PSD.
  std::vector<double> evec, evals;
  eigen_sym(N, matrix_, evec, evals);
  if (evals.front() >= -1e-10) {
    iters_ = 0;
    return matrix_;
  }

  // Dykstra's alternating projections onto sym ∩ PSD.
  // C1 = symmetric matrices, C2 = PSD cone.
  // P_k and Q_k are Dykstra correction terms.
  std::vector<double> X(matrix_);
  std::vector<double> P(N * N, 0.0);  // correction for C1
  std::vector<double> Q(N * N, 0.0);  // correction for C2

  static constexpr int kMaxIter = 1000;
  static constexpr double kTol = 1e-12;

  for (int iter = 0; iter < kMaxIter; ++iter) {
    // Y = P_C1(X + P)
    std::vector<double> XpP(N * N);
    for (int k = 0; k < N * N; ++k) XpP[k] = X[k] + P[k];
    auto Y = project_sym(N, XpP);
    std::vector<double> P_new(N * N);
    for (int k = 0; k < N * N; ++k) P_new[k] = XpP[k] - Y[k];

    // X_new = P_C2(Y + Q)
    std::vector<double> YpQ(N * N);
    for (int k = 0; k < N * N; ++k) YpQ[k] = Y[k] + Q[k];
    auto X_new = project_psd(N, YpQ);
    std::vector<double> Q_new(N * N);
    for (int k = 0; k < N * N; ++k) Q_new[k] = YpQ[k] - X_new[k];

    // Convergence: ||X_new - X||_F / ||X||_F < tol
    std::vector<double> diff(N * N);
    for (int k = 0; k < N * N; ++k) diff[k] = X_new[k] - X[k];
    const double fn_diff = frobenius_norm(N, diff);
    const double fn_X = frobenius_norm(N, X);

    X = std::move(X_new);
    P = std::move(P_new);
    Q = std::move(Q_new);
    iters_ = iter + 1;

    if (fn_X > 0.0 && fn_diff / fn_X < kTol) break;
    if (fn_X == 0.0 && fn_diff == 0.0) break;
  }

  return X;
}

int HighamPSD::iterations() const noexcept { return iters_; }

}  // namespace risk_engine
