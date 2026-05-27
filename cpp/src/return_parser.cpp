#include "return_parser.h"

#include <stdexcept>

namespace risk_engine {

ReturnParser::ReturnParser(const std::string& path) : path_(path) {}

std::vector<double> ReturnParser::parse() {
  throw std::runtime_error("ReturnParser::parse not implemented");
}

int ReturnParser::rows() const noexcept { return rows_; }
int ReturnParser::cols() const noexcept { return cols_; }

}  // namespace risk_engine
