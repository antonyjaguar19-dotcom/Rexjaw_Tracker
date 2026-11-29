#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>

#include "rexjaw/camera.hpp"

namespace py = pybind11;

using CArray = py::array_t<double, py::array::c_style | py::array::forcecast>;

static void require_shape(const CArray& a, std::initializer_list<py::ssize_t> shape,
                          const char* name) {
    if (a.ndim() != static_cast<py::ssize_t>(shape.size())) {
        throw std::invalid_argument(std::string(name) + ": wrong number of dimensions");
    }
    py::ssize_t i = 0;
    for (py::ssize_t s : shape) {
        if (s >= 0 && a.shape(i) != s) {
            throw std::invalid_argument(std::string(name) + ": wrong shape");
        }
        ++i;
    }
}

static CArray project_points(const CArray& K, const CArray& R, const CArray& t,
                             const CArray& X) {
    require_shape(K, {3, 3}, "K");
    require_shape(R, {3, 3}, "R");
    require_shape(t, {3}, "t");
    require_shape(X, {-1, 3}, "X");
    const auto n = static_cast<std::size_t>(X.shape(0));
    CArray out({static_cast<py::ssize_t>(n), static_cast<py::ssize_t>(2)});
    {
        py::gil_scoped_release release;
        rexjaw::project_points(K.data(), R.data(), t.data(), X.data(), n,
                               out.mutable_data());
    }
    return out;
}

PYBIND11_MODULE(_core, m) {
    m.doc() = "RexJaw Tracker C++ maths core";
    m.def("version", [] { return std::string(rexjaw::kCoreVersion); },
          "Version of the compiled core.");
    m.def("project_points", &project_points, py::arg("K"), py::arg("R"), py::arg("t"),
          py::arg("X"),
          "Pinhole-project world points X (n,3) with intrinsics K and world->camera "
          "R, t. Returns (n,2) pixels; points behind the camera are NaN.");
}
