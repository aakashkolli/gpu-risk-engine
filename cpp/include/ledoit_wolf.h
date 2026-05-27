#pragma once
#include <vector>

namespace risk_engine {

// Ledoit-Wolf 2004 analytical shrinkage estimator (Ledoit & Wolf, JMVA 2004).
// Shrinks the sample covariance toward the scaled identity target μI where μ =
// tr(S)/N. Closed-form α* is derived from Theorem 1 under the Gaussian
// assumption. This is NOT the OAS estimator (Chen et al. 2010).
//
// alpha* is clamped to [0, 1] then asserted; out-of-range indicates a formula
// bug.
class LedoitWolfShrinkage {
 public:
  // returns: T×N row-major matrix of log-returns (input)
  // n_obs: T (number of observations)
  // n_assets: N (number of assets)
  explicit LedoitWolfShrinkage(const std::vector<double>& returns, int n_obs, int n_assets);

  // Computes Σ_lw = (1 - α*) · S + α* · μ · I
  // Returns N×N row-major shrunk covariance matrix.
  std::vector<double> compute();

  double alpha_star() const noexcept;

 private:
  std::vector<double> returns_;
  int T_;
  int N_;
  double alpha_star_{-1.0};
};

}  // namespace risk_engine
