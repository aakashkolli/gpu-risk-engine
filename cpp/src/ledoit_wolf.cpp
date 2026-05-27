// All arithmetic in float64 throughout this C++17 preprocessing layer.
//
// Formula derived from sklearn.covariance.ledoit_wolf_shrinkage (MIT license).
// Implements Ledoit & Wolf 2004 Theorem 1 closed-form alpha* toward scaled identity
// muI. This is NOT the OAS estimator (Chen et al. 2010).
#include "ledoit_wolf.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace risk_engine {

LedoitWolfShrinkage::LedoitWolfShrinkage(const std::vector<double>& returns, int n_obs,
                                         int n_assets)
    : returns_(returns), T_(n_obs), N_(n_assets) {}

std::vector<double> LedoitWolfShrinkage::compute() {
  const int T = T_, N = N_;
  if (static_cast<int>(returns_.size()) != T * N)
    throw std::invalid_argument("returns size mismatch");

  // Step 1: center the data (match sklearn's default assume_centered=False)
  std::vector<double> X(returns_);
  std::vector<double> col_mean(N, 0.0);
  for (int t = 0; t < T; ++t)
    for (int j = 0; j < N; ++j) col_mean[j] += X[t * N + j];
  for (int j = 0; j < N; ++j) col_mean[j] /= T;
  for (int t = 0; t < T; ++t)
    for (int j = 0; j < N; ++j) X[t * N + j] -= col_mean[j];

  // Step 2: sample covariance S = X^T X / T (N x N row-major)
  std::vector<double> S(N * N, 0.0);
  for (int t = 0; t < T; ++t)
    for (int i = 0; i < N; ++i)
      for (int j = 0; j < N; ++j) S[i * N + j] += X[t * N + i] * X[t * N + j];
  for (auto& v : S) v /= T;

  // Step 3: mu = trace(S) / N
  double trace_S = 0.0;
  for (int i = 0; i < N; ++i) trace_S += S[i * N + i];
  const double mu = trace_S / N;

  // Step 4: delta = ||S - mu*I||_F^2 / N
  double delta = 0.0;
  for (int i = 0; i < N; ++i) {
    for (int j = 0; j < N; ++j) {
      double d = S[i * N + j] - (i == j ? mu : 0.0);
      delta += d * d;
    }
  }
  delta /= N;

  // Step 5: M = X2^T @ X2 / T where X2 = X elementwise squared
  std::vector<double> X2(T * N);
  for (int k = 0; k < T * N; ++k) X2[k] = X[k] * X[k];

  std::vector<double> M(N * N, 0.0);
  for (int t = 0; t < T; ++t)
    for (int i = 0; i < N; ++i)
      for (int j = 0; j < N; ++j) M[i * N + j] += X2[t * N + i] * X2[t * N + j];
  for (auto& v : M) v /= T;

  // Step 6: beta = sum(M - S^2) / (N * T)
  double beta = 0.0;
  for (int i = 0; i < N; ++i)
    for (int j = 0; j < N; ++j) beta += M[i * N + j] - S[i * N + j] * S[i * N + j];
  beta /= static_cast<double>(N) * T;
  beta = std::max(0.0,
                  beta);  // guard against small negative values from floating-point noise

  // Step 7: alpha* = clamp(beta / delta, 0, 1)
  if (delta <= 0.0) {
    // S is already proportional to identity; no shrinkage needed
    alpha_star_ = 0.0;
  } else {
    alpha_star_ = std::min(beta / delta, 1.0);
  }
  assert(alpha_star_ >= 0.0 && alpha_star_ <= 1.0);  // shrinkage coefficient in [0,1]

  // Step 8: Sigma_lw = (1 - alpha*) * S + alpha* * mu * I
  std::vector<double> sigma_lw(N * N);
  for (int i = 0; i < N; ++i) {
    for (int j = 0; j < N; ++j) {
      sigma_lw[i * N + j] = (1.0 - alpha_star_) * S[i * N + j];
      if (i == j) sigma_lw[i * N + j] += alpha_star_ * mu;
    }
  }
  return sigma_lw;
}

double LedoitWolfShrinkage::alpha_star() const noexcept { return alpha_star_; }

}  // namespace risk_engine
