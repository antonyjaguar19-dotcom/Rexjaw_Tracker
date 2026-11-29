#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "rexjaw/camera.hpp"
#include "rexjaw/image.hpp"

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

using HArray = py::array_t<std::uint16_t, py::array::c_style | py::array::forcecast>;

static HArray assemble_rgba(const HArray& src, const std::vector<int>& idx, int factor) {
    if (src.ndim() != 3) throw std::invalid_argument("src must be (h, w, channels)");
    if (idx.size() != 4) throw std::invalid_argument("idx must have 4 entries");
    if (factor < 1) throw std::invalid_argument("factor must be >= 1");
    const auto h = static_cast<std::size_t>(src.shape(0));
    const auto w = static_cast<std::size_t>(src.shape(1));
    const auto nch = static_cast<std::size_t>(src.shape(2));
    int ix[4];
    for (int c = 0; c < 4; ++c) {
        if (idx[c] >= static_cast<int>(nch)) throw std::invalid_argument("channel index out of range");
        ix[c] = idx[c];
    }
    const std::size_t f = static_cast<std::size_t>(factor);
    HArray out({static_cast<py::ssize_t>(h / f), static_cast<py::ssize_t>(w / f), py::ssize_t(4)});
    {
        py::gil_scoped_release release;
        rexjaw::assemble_rgba(src.data(), h, w, nch, ix, factor, out.mutable_data());
    }
    return out;
}

PYBIND11_MODULE(_core, m) {
    m.def("assemble_rgba", &assemble_rgba, py::arg("src"), py::arg("idx"), py::arg("factor") = 1,
          "Pick R, G, B, A channels (index or -1) from a half image given as uint16 "
          "(h, w, n) and box-shrink it by an integer factor. Returns uint16 (h/f, w/f, 4) "
          "holding halves. Runs without the GIL.");
    m.doc() = "RexJaw Tracker C++ maths core";
    m.def("version", [] { return std::string(rexjaw::kCoreVersion); },
          "Version of the compiled core.");
    m.def("project_points", &project_points, py::arg("K"), py::arg("R"), py::arg("t"),
          py::arg("X"),
          "Pinhole-project world points X (n,3) with intrinsics K and world->camera "
          "R, t. Returns (n,2) pixels; points behind the camera are NaN.");
}
