// rexjaw._solve: hot loops of the bundle adjuster.
//
// project:      pinhole projection of one point per observation with its own
//               camera-to-world rotation, centre and intrinsics (camera looks
//               down -Z, pixel y down). Returns u, v, depth.
// point_blocks: per-point sums of J^T J (3x3) from per-observation 2x3
//               point Jacobians (the blocks the Schur complement eliminates).
// Both run without the GIL; NumPy fallbacks live in rexjaw/core/solve/native.py.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace py = pybind11;
using Arr = py::array_t<double, py::array::c_style | py::array::forcecast>;
using IArr = py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>;

static void check(const Arr& a, int ndim, py::ssize_t n, std::initializer_list<py::ssize_t> tail,
                  const char* name) {
    if (a.ndim() != ndim) throw std::invalid_argument(std::string(name) + ": wrong number of dimensions");
    if (n >= 0 && a.shape(0) != n) throw std::invalid_argument(std::string(name) + ": wrong length");
    int i = 1;
    for (auto t : tail) {
        if (a.shape(i) != t) throw std::invalid_argument(std::string(name) + ": wrong shape");
        ++i;
    }
}

static Arr project(const Arr& R, const Arr& C, const Arr& intr, const Arr& X) {
    check(X, 2, -1, {3}, "X");
    const py::ssize_t n = X.shape(0);
    check(R, 3, n, {3, 3}, "R");
    check(C, 2, n, {3}, "C");
    check(intr, 2, n, {4}, "intr");
    Arr out({n, py::ssize_t(3)});
    const double* r = R.data();
    const double* c = C.data();
    const double* k = intr.data();
    const double* x = X.data();
    double* o = out.mutable_data();
    {
        py::gil_scoped_release release;
#pragma omp parallel for if (n > 20000)
        for (py::ssize_t i = 0; i < n; ++i) {
            const double* Ri = r + 9 * i;
            const double d0 = x[3 * i] - c[3 * i];
            const double d1 = x[3 * i + 1] - c[3 * i + 1];
            const double d2 = x[3 * i + 2] - c[3 * i + 2];
            // R^T (X - C)
            const double xc = Ri[0] * d0 + Ri[3] * d1 + Ri[6] * d2;
            const double yc = Ri[1] * d0 + Ri[4] * d1 + Ri[7] * d2;
            const double zc = Ri[2] * d0 + Ri[5] * d1 + Ri[8] * d2;
            const double depth = -zc;
            const double safe = std::fabs(depth) < 1e-300 ? 1e-300 : depth;
            const double* K = k + 4 * i;
            o[3 * i] = K[2] + K[0] * xc / safe;
            o[3 * i + 1] = K[3] - K[1] * yc / safe;
            o[3 * i + 2] = depth;
        }
    }
    return out;
}

static Arr point_blocks(const Arr& J, const IArr& pt, py::ssize_t n_pts) {
    check(J, 3, -1, {2, 3}, "J");
    const py::ssize_t m = J.shape(0);
    if (pt.ndim() != 1 || pt.shape(0) != m) throw std::invalid_argument("pt: wrong shape");
    Arr out({n_pts, py::ssize_t(3), py::ssize_t(3)});
    double* o = out.mutable_data();
    const double* j = J.data();
    const std::int64_t* p = pt.data();
    {
        py::gil_scoped_release release;
        for (py::ssize_t i = 0; i < n_pts * 9; ++i) o[i] = 0.0;
        for (py::ssize_t i = 0; i < m; ++i) {
            const std::int64_t q = p[i];
            if (q < 0 || q >= n_pts) continue;
            const double* a = j + 6 * i;
            double* b = o + 9 * q;
            for (int r = 0; r < 3; ++r)
                for (int s = 0; s < 3; ++s) b[3 * r + s] += a[r] * a[s] + a[3 + r] * a[3 + s];
        }
    }
    return out;
}

PYBIND11_MODULE(_solve, m) {
    m.doc() = "RexJaw Tracker solver hot loops";
    m.def("project", &project, py::arg("R"), py::arg("C"), py::arg("intr"), py::arg("X"),
          "Per-observation pinhole projection. R (n,3,3) camera-to-world, C (n,3), intr (n,4) "
          "fx fy cx cy, X (n,3). Returns (n,3): u, v, depth. Runs without the GIL.");
    m.def("point_blocks", &point_blocks, py::arg("J"), py::arg("pt"), py::arg("n_pts"),
          "Per-point sums of J^T J from (m,2,3) Jacobians. Runs without the GIL.");
}
