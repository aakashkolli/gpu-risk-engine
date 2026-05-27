#pragma once
#include <string>
#include <vector>

namespace risk_engine {

// Parses CSV and Parquet price history into a [T x N] row-major log-return
// matrix (float64). CSV token conversion uses fast_float; Parquet uses the
// Arrow C Data Interface.
class ReturnParser {
 public:
  explicit ReturnParser(const std::string& path);

  // Returns row-major [T x N] log-returns: r_{t,i} = ln(P_{t,i} / P_{t-1,i}).
  // Applies split-adjustment and drops NaN rows via inner join on business day
  // index.
  std::vector<double> parse();

  int rows() const noexcept;
  int cols() const noexcept;

 private:
  std::string path_;
  int rows_{0};
  int cols_{0};
};

}  // namespace risk_engine
