// rexjaw._lens: lens distortion models (native implementation).
//
// Same formulas and conventions as rexjaw/core/lens/models.py (the NumPy
// reference): diagonally normalised coordinates, y up, the model maps
// distorted -> undistorted, distort() inverts it by damped Newton.
//
// ctx = [width_px, height_px, filmback_w_mm, pixel_aspect, lco_x_mm, lco_y_mm, focal_mm]
// model ids: 0 classic, 1 radial_standard_deg4, 2 radial_fisheye_deg8,
//            3 anamorphic_standard_deg4, 4 anamorphic_deg6, 5 anamorphic_rescaled_deg4

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace py = pybind11;

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kTol = 1e-13;
constexpr int kIters = 60;
constexpr int kSteps = 32;
const double kNaN = std::numeric_limits<double>::quiet_NaN();

struct Frame {
    double cx, cy, sx, sy, r, fn, pa;
};

Frame make_frame(const double* c) {
    Frame f;
    const double w = c[0], h = c[1];
    const double fbw = c[2] > 0 ? c[2] : 36.0;
    const double pa = c[3] > 0 ? c[3] : 1.0;
    f.sx = fbw / w;
    f.sy = f.sx / pa;
    f.r = 0.5 * std::hypot(fbw, h * f.sy);
    f.cx = w / 2 + c[4] / f.sx;
    f.cy = h / 2 - c[5] / f.sy;
    f.fn = c[6] / f.r;
    f.pa = pa;
    return f;
}

struct Model {
    int id;
    std::vector<double> p;
    double fn;
    // derived constants
    double cs = 1, sn = 0;               // rotation (anamorphic) / cylindric direction
    double m11 = 1, m12 = 0, m22 = 1;    // cylindric matrix
    bool cyl = false;
    double kx[9] = {0}, ky[9] = {0};
    double sqx = 1, sqy = 1;
    double aspect = 1;                   // pixel aspect times Rescale (anamorphic)

    Model(int id_, const double* v, size_t n, double fn_, double pa) : id(id_), p(v, v + n), fn(fn_), aspect(pa) {
        static const size_t counts[] = {5, 8, 4, 13, 21, 14};
        if (id < 0 || id > 5) throw std::invalid_argument("unknown lens model id");
        if (n != counts[id]) throw std::invalid_argument("wrong number of lens parameters");
        if (id == 1 && p[7] != 0.0) {
            cyl = true;
            const double q = std::sqrt(std::max(1e-12, 1 + p[7]));
            const double c = std::cos(p[6] * kPi / 180), s = std::sin(p[6] * kPi / 180);
            m11 = c * c * q + s * s / q;
            m12 = (q - 1 / q) * c * s;
            m22 = c * c / q + s * s * q;
        }
        if (id >= 3) {
            const int ro = id == 4 ? 18 : 10;
            cs = std::cos(p[ro] * kPi / 180);
            sn = std::sin(p[ro] * kPi / 180);
            sqx = p[ro + 1];
            sqy = p[ro + 2];
            if (id == 5) aspect *= p[13];
            // order: c02, c22, c04, c24, c44, c06, c26, c46, c66
            const int nk = id == 4 ? 9 : 5;
            for (int k = 0; k < nk; ++k) {
                kx[k] = p[2 * k];
                ky[k] = p[2 * k + 1];
            }
        }
    }

    // distorted -> undistorted in normalised coordinates
    inline void f(double x, double y, double& ox, double& oy) const {
        switch (id) {
        case 0: {
            const double ld = p[0], sq = p[1], kxc = p[2], kyc = p[3], qu = p[4];
            const double x2 = x * x, y2 = y * y;
            ox = x * (1 + ld / sq * x2 + (ld + kxc) / sq * y2 + qu / sq * x2 * x2 + 2 * qu / sq * x2 * y2 +
                      qu / sq * y2 * y2);
            oy = y * (1 + (ld + kyc) * x2 + ld * y2 + qu * x2 * x2 + 2 * qu * x2 * y2 + qu * y2 * y2);
            return;
        }
        case 1: {
            const double r2 = x * x + y * y;
            const double rad = 1 + p[0] * r2 + p[3] * r2 * r2;
            const double uu = p[1] + p[4] * r2, vv = p[2] + p[5] * r2;
            const double xd = x * rad + (r2 + 2 * x * x) * uu + 2 * x * y * vv;
            const double yd = y * rad + (r2 + 2 * y * y) * vv + 2 * x * y * uu;
            if (cyl) {
                ox = m11 * xd + m12 * yd;
                oy = m12 * xd + m22 * yd;
            } else {
                ox = xd;
                oy = yd;
            }
            return;
        }
        case 2: {
            const double rd = std::sqrt(x * x + y * y);
            const double arg = rd / (2 * fn);
            if (!(arg <= 1)) {
                ox = oy = kNaN;
                return;
            }
            const double theta = 2 * std::asin(arg);
            if (!(theta < kPi / 2 - 1e-9)) {
                ox = oy = kNaN;
                return;
            }
            const double rp = fn * std::tan(theta), r2 = rp * rp;
            const double poly = 1 + r2 * (p[0] + r2 * (p[1] + r2 * (p[2] + r2 * p[3])));
            const double scale = rd > 1e-12 ? poly * rp / rd : 1.0;
            ox = x * scale;
            oy = y * scale;
            return;
        }
        default: {
            // squeezed as on the film, in the axes of the lens (see _anamorphic in models.py)
            const double xs = x / aspect;
            const double xr = cs * xs + sn * y, yr = -sn * xs + cs * y;
            const double x2 = xr * xr, y2 = yr * yr;
            const double r2 = x2 + y2, r4 = r2 * r2;
            const double h2 = x2 - y2;
            const double h4 = x2 * x2 - 6 * x2 * y2 + y2 * y2;
            const double h6 = x2 * x2 * x2 - 15 * x2 * x2 * y2 + 15 * x2 * y2 * y2 - y2 * y2 * y2;
            const double t[9] = {r2, h2, r4, r2 * h2, h4, r4 * r2, r4 * h2, r2 * h4, h6};
            double px = 1, py = 1;
            for (int k = 0; k < 9; ++k) {
                px += kx[k] * t[k];
                py += ky[k] * t[k];
            }
            const double X = xr * px * sqx * aspect, Y = yr * py * sqy;
            ox = cs * X - sn * Y;
            oy = sn * X + cs * Y;
            return;
        }
        }
    }

    // does the lens still open up at (x, y)? (Jacobian determinant > 0)
    inline bool opens(double x, double y) const {
        const double h = 1e-6;
        double a, b, c, d, g, k, l, m;
        f(x + h, y, a, b);
        f(x - h, y, c, d);
        f(x, y + h, g, k);
        f(x, y - h, l, m);
        return (a - c) * (k - m) - (g - l) * (b - d) > 0;
    }

    // undistorted -> distorted (NaN when there is no inverse). A strongly bent lens
    // folds over further out and has more than one solution: the one that counts is
    // connected to the lens centre. Where the direct solution is not, it is followed
    // from the centre outwards.
    inline void inv(double ux, double uy, double& dx, double& dy) const {
        newton(ux, uy, ux, uy, dx, dy);
        if (std::isfinite(dx) && opens(dx, dy) && opens(0.75 * dx, 0.75 * dy) && opens(0.5 * dx, 0.5 * dy)) return;
        double x = 0, y = 0;
        for (int k = 1; k <= kSteps; ++k) {
            const double s = static_cast<double>(k) / kSteps;
            double nx, ny;
            newton(s * ux, s * uy, x, y, nx, ny);
            if (!std::isfinite(nx) || !opens(nx, ny)) {
                dx = dy = kNaN;
                return;
            }
            x = nx;
            y = ny;
        }
        dx = x;
        dy = y;
    }

    // damped Newton from (x, y)
    inline void newton(double ux, double uy, double x, double y, double& dx, double& dy) const {
        const double h = 1e-6;
        double fx, fy;
        f(x, y, fx, fy);
        // start inside the model's domain (a fisheye is undefined far out)
        for (int k = 0; k < 40 && !(std::isfinite(fx) && std::isfinite(fy)); ++k) {
            x *= 0.7;
            y *= 0.7;
            f(x, y, fx, fy);
        }
        double rx = fx - ux, ry = fy - uy, e = rx * rx + ry * ry;
        for (int it = 0; it < kIters && std::isfinite(e) && e >= kTol * kTol; ++it) {
            double a, b, c, d, g, k, l, m;
            f(x + h, y, a, b);
            f(x - h, y, c, d);
            f(x, y + h, g, k);
            f(x, y - h, l, m);
            const double j11 = (a - c) / (2 * h), j21 = (b - d) / (2 * h);
            const double j12 = (g - l) / (2 * h), j22 = (k - m) / (2 * h);
            const double det = j11 * j22 - j12 * j21;
            if (!(std::fabs(det) > 0)) break;
            const double sx = (j22 * rx - j12 * ry) / det, sy = (-j21 * rx + j11 * ry) / det;
            double lam = 1, nx = x - sx, ny = y - sy, gx, gy;
            f(nx, ny, gx, gy);
            double e1 = (gx - ux) * (gx - ux) + (gy - uy) * (gy - uy);
            for (int bt = 0; bt < 10 && !(e1 < e); ++bt) {
                lam *= 0.5;
                nx = x - lam * sx;
                ny = y - lam * sy;
                f(nx, ny, gx, gy);
                e1 = (gx - ux) * (gx - ux) + (gy - uy) * (gy - uy);
            }
            if (!(e1 < e)) break;
            x = nx;
            y = ny;
            rx = gx - ux;
            ry = gy - uy;
            e = e1;
        }
        if (!(e < (1e3 * kTol) * (1e3 * kTol))) {
            dx = dy = kNaN;
        } else {
            dx = x;
            dy = y;
        }
    }
};

inline void px_eval(const Model& m, const Frame& fr, bool forward, double px, double py, double& ox, double& oy) {
    const double x = (px - fr.cx) * (fr.sx / fr.r);
    const double y = -(py - fr.cy) * (fr.sy / fr.r);
    double a, b;
    if (forward)
        m.inv(x, y, a, b);  // distort: ideal -> plate
    else
        m.f(x, y, a, b);    // undistort: plate -> ideal
    ox = fr.cx + a * (fr.r / fr.sx);
    oy = fr.cy - b * (fr.r / fr.sy);
}

using DArr = py::array_t<double, py::array::c_style | py::array::forcecast>;

py::array_t<double> eval_points(int id, DArr params, DArr ctx, DArr xy, bool forward) {
    if (ctx.size() != 7) throw std::invalid_argument("ctx must have 7 values");
    if (xy.ndim() != 2 || xy.shape(1) != 2) throw std::invalid_argument("xy must be (N, 2)");
    const Frame fr = make_frame(ctx.data());
    const Model m(id, params.data(), static_cast<size_t>(params.size()), fr.fn, fr.pa);
    const py::ssize_t n = xy.shape(0);
    py::array_t<double> out({n, static_cast<py::ssize_t>(2)});
    const double* src = xy.data();
    double* dst = out.mutable_data();
    {
        py::gil_scoped_release release;
        const int ni = static_cast<int>(n);
#pragma omp parallel for schedule(static)
        for (int i = 0; i < ni; ++i) px_eval(m, fr, forward, src[2 * i], src[2 * i + 1], dst[2 * i], dst[2 * i + 1]);
    }
    return out;
}

py::array_t<double> undistort(int id, DArr params, DArr ctx, DArr xy, bool use_ldpk) {
    if (use_ldpk) throw std::runtime_error("LDPK backend is not built into this module");
    return eval_points(id, params, ctx, xy, false);
}

py::array_t<double> distort(int id, DArr params, DArr ctx, DArr xy, bool use_ldpk) {
    if (use_ldpk) throw std::runtime_error("LDPK backend is not built into this module");
    return eval_points(id, params, ctx, xy, true);
}

py::array_t<float> grid(int id, DArr params, DArr ctx, int forward, double x0, double y0, double dx, double dy,
                        int nx, int ny, bool use_ldpk) {
    if (use_ldpk) throw std::runtime_error("LDPK backend is not built into this module");
    if (ctx.size() != 7) throw std::invalid_argument("ctx must have 7 values");
    if (nx <= 0 || ny <= 0) throw std::invalid_argument("grid size must be positive");
    const Frame fr = make_frame(ctx.data());
    const Model m(id, params.data(), static_cast<size_t>(params.size()), fr.fn, fr.pa);
    py::array_t<float> out({static_cast<py::ssize_t>(ny), static_cast<py::ssize_t>(nx), static_cast<py::ssize_t>(2)});
    float* dst = out.mutable_data();
    {
        py::gil_scoped_release release;
#pragma omp parallel for schedule(dynamic, 4)
        for (int j = 0; j < ny; ++j) {
            const double py_ = y0 + j * dy;
            float* row = dst + static_cast<size_t>(j) * nx * 2;
            for (int i = 0; i < nx; ++i) {
                double ox, oy;
                px_eval(m, fr, forward != 0, x0 + i * dx, py_, ox, oy);
                row[2 * i] = static_cast<float>(ox);
                row[2 * i + 1] = static_cast<float>(oy);
            }
        }
    }
    return out;
}

}  // namespace

PYBIND11_MODULE(_lens, m) {
    m.doc() = "RexJaw lens distortion models (native implementation)";
    m.attr("HAS_LDPK") = false;
    m.def("undistort", &undistort, py::arg("model"), py::arg("params"), py::arg("ctx"), py::arg("xy"),
          py::arg("use_ldpk") = false, "plate px -> ideal px, (N, 2) float64");
    m.def("distort", &distort, py::arg("model"), py::arg("params"), py::arg("ctx"), py::arg("xy"),
          py::arg("use_ldpk") = false, "ideal px -> plate px, (N, 2) float64 (NaN where no inverse)");
    m.def("grid", &grid, py::arg("model"), py::arg("params"), py::arg("ctx"), py::arg("forward"), py::arg("x0"),
          py::arg("y0"), py::arg("dx"), py::arg("dy"), py::arg("nx"), py::arg("ny"), py::arg("use_ldpk") = false,
          "evaluate distort (forward=1) or undistort (0) on a pixel grid, (ny, nx, 2) float32");
}
