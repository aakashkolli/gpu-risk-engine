#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "cholesky_pinned.h"
#include "higham_psd.h"
#include "ledoit_wolf.h"
#include "return_parser.h"

namespace py = pybind11;

PYBIND11_MODULE(preprocessing, m) {
  m.doc() =
      "C++17 preprocessing layer: ReturnParser, LedoitWolfShrinkage, "
      "HighamPSD, CholeskyPinned";

  py::class_<risk_engine::ReturnParser>(m, "ReturnParser")
      .def(py::init<const std::string&>(), py::arg("path"))
      .def("parse", &risk_engine::ReturnParser::parse)
      .def("rows", &risk_engine::ReturnParser::rows)
      .def("cols", &risk_engine::ReturnParser::cols);

  py::class_<risk_engine::LedoitWolfShrinkage>(m, "LedoitWolfShrinkage")
      .def(py::init<const std::vector<double>&, int, int>(), py::arg("returns"), py::arg("n_obs"),
           py::arg("n_assets"))
      .def("compute", &risk_engine::LedoitWolfShrinkage::compute)
      .def("alpha_star", &risk_engine::LedoitWolfShrinkage::alpha_star);

  py::class_<risk_engine::HighamPSD>(m, "HighamPSD")
      .def(py::init<const std::vector<double>&, int>(), py::arg("matrix"), py::arg("n"))
      .def("compute", &risk_engine::HighamPSD::compute)
      .def("iterations", &risk_engine::HighamPSD::iterations);

  py::class_<risk_engine::CholeskyPinned>(m, "CholeskyPinned")
      .def(py::init<const std::vector<double>&, int>(), py::arg("cov"), py::arg("n"))
      .def("dim", &risk_engine::CholeskyPinned::dim)
      .def("size", &risk_engine::CholeskyPinned::size)
      // to_array() copies the N×N lower-triangular Cholesky factor into a numpy
      // array.
      .def("to_array", [](const risk_engine::CholeskyPinned& c) {
        int n = c.dim();
        auto result = py::array_t<double>({n, n});
        std::copy(c.data(), c.data() + c.size(), result.mutable_data());
        return result;
      });
}
