// rexjaw._track: inner loops of the 2D pattern tracker.
//
// Coordinates here are array coordinates: the centre of pixel (row i, col j)
// is (x = j, y = i). kernel 1 images hold cubic B-spline coefficients. The Python side converts from plate pixels (first pixel
// centre at 0.5). Images are single-channel float32, row-major.
//
// A pattern is a w x h grid of samples. Grid sample (row r, col q) sits at
// template offset u = (q - (w-1)/2, r - (h-1)/2), and maps to the image at
// X = c + A u, where c is the pattern centre and A a 2x2 matrix (box rotation,
// scale and shear). Sampling is bicubic (Keys, a = -0.5) with clamped edges.
//
// Every loop releases the GIL, so several points can be matched at once from
// Python threads.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace py = pybind11;

using FArr = py::array_t<float, py::array::c_style | py::array::forcecast>;
using DArr = py::array_t<double, py::array::c_style | py::array::forcecast>;

namespace {

struct Img {
    const float* d;
    int h, w;
    int kernel = 0;
    inline float at(int y, int x) const {
        x = x < 0 ? 0 : (x >= w ? w - 1 : x);
        y = y < 0 ? 0 : (y >= h ? h - 1 : y);
        return d[static_cast<size_t>(y) * w + x];
    }
};

// Interpolation kernels for samples at offsets -1, 0, 1, 2 from floor(x).
// kernel 0: Keys cubic convolution (a = -0.5) on raw pixels.
// kernel 1: cubic B-spline on prefiltered coefficients (the caller prefilters
//           with scipy.ndimage.spline_filter, order 3); far more accurate on
//           smooth, band-limited plates.
inline void cubic_weights(double t, double w[4], double dw[4], int kernel) {
    if (kernel == 1) {
        double t2 = t * t, t3 = t2 * t, s = 1.0 - t;
        w[0] = s * s * s / 6.0;
        w[1] = (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0;
        w[2] = (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0;
        w[3] = t3 / 6.0;
        dw[0] = -0.5 * s * s;
        dw[1] = 1.5 * t2 - 2.0 * t;
        dw[2] = -1.5 * t2 + t + 0.5;
        dw[3] = 0.5 * t2;
        return;
    }
    const double a = -0.5;
    double x[4] = {t + 1.0, t, 1.0 - t, 2.0 - t};
    for (int k = 0; k < 4; ++k) {
        double s = x[k];
        double v, dv;
        if (s <= 1.0) {
            v = ((a + 2.0) * s - (a + 3.0)) * s * s + 1.0;
            dv = (3.0 * (a + 2.0) * s - 2.0 * (a + 3.0)) * s;
        } else {
            v = ((a * s - 5.0 * a) * s + 8.0 * a) * s - 4.0 * a;
            dv = (3.0 * a * s - 10.0 * a) * s + 8.0 * a;
        }
        w[k] = v;
        // the distance grows with t for the two left taps and shrinks for the right ones
        dw[k] = (k < 2 ? 1.0 : -1.0) * dv;
    }
}

// Value and gradient at (x, y).
inline double sample(const Img& im, double x, double y, double* gx, double* gy) {
    double fx = std::floor(x), fy = std::floor(y);
    int ix = static_cast<int>(fx), iy = static_cast<int>(fy);
    double wx[4], dwx[4], wy[4], dwy[4];
    cubic_weights(x - fx, wx, dwx, im.kernel);
    cubic_weights(y - fy, wy, dwy, im.kernel);
    double v = 0.0, vx = 0.0, vy = 0.0;
    for (int r = 0; r < 4; ++r) {
        double row = 0.0, rowd = 0.0;
        int yy = iy - 1 + r;
        for (int q = 0; q < 4; ++q) {
            double p = im.at(yy, ix - 1 + q);
            row += wx[q] * p;
            rowd += dwx[q] * p;
        }
        v += wy[r] * row;
        vx += wy[r] * rowd;
        vy += dwy[r] * row;
    }
    if (gx) *gx = vx;
    if (gy) *gy = vy;
    return v;
}

Img as_img(const FArr& a, const char* name, int kernel = 0) {
    if (a.ndim() != 2) throw std::invalid_argument(std::string(name) + " must be 2D");
    if (kernel < 0 || kernel > 1) throw std::invalid_argument("kernel must be 0 or 1");
    return Img{a.data(), static_cast<int>(a.shape(0)), static_cast<int>(a.shape(1)), kernel};
}

void read_affine(const DArr& c, const DArr& A, double cc[2], double AA[4]) {
    if (c.size() != 2) throw std::invalid_argument("centre must have 2 values");
    if (A.size() != 4) throw std::invalid_argument("matrix must have 4 values");
    cc[0] = c.data()[0];
    cc[1] = c.data()[1];
    for (int k = 0; k < 4; ++k) AA[k] = A.data()[k];
}

// ------------------------------------------------------------------ sampling

FArr sample_patch(const FArr& image, const DArr& c, const DArr& A, int w, int h, int kernel) {
    Img im = as_img(image, "image", kernel);
    if (w < 1 || h < 1) throw std::invalid_argument("patch size must be positive");
    double cc[2], AA[4];
    read_affine(c, A, cc, AA);
    FArr out({h, w});
    float* o = out.mutable_data();
    {
        py::gil_scoped_release release;
        double hu = 0.5 * (w - 1), hv = 0.5 * (h - 1);
        for (int r = 0; r < h; ++r) {
            double v = r - hv;
            for (int q = 0; q < w; ++q) {
                double u = q - hu;
                double x = cc[0] + AA[0] * u + AA[1] * v;
                double y = cc[1] + AA[2] * u + AA[3] * v;
                o[static_cast<size_t>(r) * w + q] = static_cast<float>(sample(im, x, y, nullptr, nullptr));
            }
        }
    }
    return out;
}

// -------------------------------------------------------------------- NCC map

FArr ncc_map(const FArr& search, const FArr& templ) {
    Img S = as_img(search, "search");
    Img T = as_img(templ, "template");
    const int H = S.h - T.h + 1, W = S.w - T.w + 1;
    if (H < 1 || W < 1) throw std::invalid_argument("template is larger than the search area");
    FArr out({H, W});
    float* o = out.mutable_data();
    {
        py::gil_scoped_release release;
        const int th = T.h, tw = T.w;
        const double n = static_cast<double>(th) * tw;
        std::vector<double> tz(static_cast<size_t>(th) * tw);
        double tm = 0.0;
        for (int i = 0; i < th * tw; ++i) tm += T.d[i];
        tm /= n;
        double tn = 0.0;
        for (int i = 0; i < th * tw; ++i) {
            tz[i] = T.d[i] - tm;
            tn += tz[i] * tz[i];
        }
        // integral images of S and S^2
        const int sh = S.h, sw = S.w;
        std::vector<double> I1(static_cast<size_t>(sh + 1) * (sw + 1), 0.0), I2(I1.size(), 0.0);
        for (int y = 0; y < sh; ++y) {
            double r1 = 0.0, r2 = 0.0;
            for (int x = 0; x < sw; ++x) {
                double v = S.d[static_cast<size_t>(y) * sw + x];
                r1 += v;
                r2 += v * v;
                size_t k = static_cast<size_t>(y + 1) * (sw + 1) + (x + 1);
                I1[k] = I1[k - (sw + 1)] + r1;
                I2[k] = I2[k - (sw + 1)] + r2;
            }
        }
        auto box = [&](const std::vector<double>& I, int y, int x) {
            size_t a = static_cast<size_t>(y) * (sw + 1) + x;
            size_t b = static_cast<size_t>(y + th) * (sw + 1) + x;
            return I[b + tw] - I[b] - I[a + tw] + I[a];
        };
#pragma omp parallel for if (H * W * th * tw > 4000000)
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                double s = 0.0;
                for (int r = 0; r < th; ++r) {
                    const float* srow = S.d + static_cast<size_t>(y + r) * sw + x;
                    const double* trow = tz.data() + static_cast<size_t>(r) * tw;
                    for (int q = 0; q < tw; ++q) s += srow[q] * trow[q];
                }
                double s1 = box(I1, y, x), s2 = box(I2, y, x);
                double var = s2 - s1 * s1 / n;
                double den = std::sqrt(std::max(var, 0.0) * tn);
                o[static_cast<size_t>(y) * W + x] = den > 1e-12 ? static_cast<float>(s / den) : 0.0f;
            }
        }
    }
    return out;
}

// ------------------------------------------------------------- LK refinement

// Solve the n x n system M x = b (n <= 8) by Gaussian elimination with
// partial pivoting. Returns false when singular.
bool solve(int n, double* M, double* b, double* x) {
    for (int k = 0; k < n; ++k) {
        int p = k;
        for (int i = k + 1; i < n; ++i)
            if (std::fabs(M[i * n + k]) > std::fabs(M[p * n + k])) p = i;
        if (std::fabs(M[p * n + k]) < 1e-14) return false;
        if (p != k) {
            for (int j = 0; j < n; ++j) std::swap(M[k * n + j], M[p * n + j]);
            std::swap(b[k], b[p]);
        }
        for (int i = k + 1; i < n; ++i) {
            double f = M[i * n + k] / M[k * n + k];
            for (int j = k; j < n; ++j) M[i * n + j] -= f * M[k * n + j];
            b[i] -= f * b[k];
        }
    }
    for (int i = n - 1; i >= 0; --i) {
        double s = b[i];
        for (int j = i + 1; j < n; ++j) s -= M[i * n + j] * x[j];
        x[i] = s / M[i * n + i];
    }
    return true;
}

struct LKState {
    double c[2];
    double A[4];
    double gain, bias;
};

// Weighted cost sum w (g I(X) + b - T)^2 / sum w.
double lk_cost(const Img& im, const Img& T, const float* wts, const LKState& s) {
    double hu = 0.5 * (T.w - 1), hv = 0.5 * (T.h - 1);
    double cost = 0.0, ws = 0.0;
    for (int r = 0; r < T.h; ++r) {
        double v = r - hv;
        for (int q = 0; q < T.w; ++q) {
            size_t k = static_cast<size_t>(r) * T.w + q;
            double wt = wts ? wts[k] : 1.0;
            if (wt <= 0.0) continue;
            double u = q - hu;
            double x = s.c[0] + s.A[0] * u + s.A[1] * v;
            double y = s.c[1] + s.A[2] * u + s.A[3] * v;
            double e = s.gain * sample(im, x, y, nullptr, nullptr) + s.bias - T.d[k];
            cost += wt * e * e;
            ws += wt;
        }
    }
    return ws > 0 ? cost / ws : 0.0;
}

double lk_ncc(const Img& im, const Img& T, const float* wts, const LKState& s) {
    double hu = 0.5 * (T.w - 1), hv = 0.5 * (T.h - 1);
    double sw = 0, sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0;
    for (int r = 0; r < T.h; ++r) {
        double v = r - hv;
        for (int q = 0; q < T.w; ++q) {
            size_t k = static_cast<size_t>(r) * T.w + q;
            double wt = wts ? wts[k] : 1.0;
            if (wt <= 0.0) continue;
            double u = q - hu;
            double x = s.c[0] + s.A[0] * u + s.A[1] * v;
            double y = s.c[1] + s.A[2] * u + s.A[3] * v;
            double a = sample(im, x, y, nullptr, nullptr), b = T.d[k];
            sw += wt;
            sa += wt * a;
            sb += wt * b;
            saa += wt * a * a;
            sbb += wt * b * b;
            sab += wt * a * b;
        }
    }
    if (sw <= 0) return 0.0;
    double va = saa - sa * sa / sw, vb = sbb - sb * sb / sw, cab = sab - sa * sb / sw;
    double den = std::sqrt(std::max(va, 0.0) * std::max(vb, 0.0));
    return den > 1e-15 ? cab / den : 0.0;
}

// model: 0 translation, 1 similarity (rotation + uniform scale), 2 affine.
py::dict lk_refine(const FArr& image, const FArr& templ, py::object weights, const DArr& c0,
                   const DArr& A0, int model, int max_iter, double eps, double max_shift, int kernel) {
    Img im = as_img(image, "image", kernel);
    Img T = as_img(templ, "template");
    FArr wts_arr;
    const float* wts = nullptr;
    if (!weights.is_none()) {
        wts_arr = weights.cast<FArr>();
        if (wts_arr.ndim() != 2 || wts_arr.shape(0) != T.h || wts_arr.shape(1) != T.w)
            throw std::invalid_argument("weights must match the template shape");
        wts = wts_arr.data();
    }
    if (model < 0 || model > 2) throw std::invalid_argument("model must be 0, 1 or 2");
    LKState s;
    read_affine(c0, A0, s.c, s.A);
    s.gain = 1.0;
    s.bias = 0.0;
    const double start[2] = {s.c[0], s.c[1]};
    const int ng = model == 0 ? 2 : (model == 1 ? 4 : 6);
    const int n = ng + 2;
    int iters = 0;
    bool converged = false, diverged = false;
    double cost = 0.0;
    {
        py::gil_scoped_release release;
        // Initial photometric fit (gain/bias by least squares) helps convergence.
        {
            double hu = 0.5 * (T.w - 1), hv = 0.5 * (T.h - 1);
            double sw = 0, sa = 0, sb = 0, saa = 0, sab = 0;
            for (int r = 0; r < T.h; ++r)
                for (int q = 0; q < T.w; ++q) {
                    size_t k = static_cast<size_t>(r) * T.w + q;
                    double wt = wts ? wts[k] : 1.0;
                    if (wt <= 0) continue;
                    double u = q - hu, v = r - hv;
                    double a = sample(im, s.c[0] + s.A[0] * u + s.A[1] * v,
                                      s.c[1] + s.A[2] * u + s.A[3] * v, nullptr, nullptr);
                    double b = T.d[k];
                    sw += wt; sa += wt * a; sb += wt * b; saa += wt * a * a; sab += wt * a * b;
                }
            double va = saa - sa * sa / std::max(sw, 1e-12);
            if (sw > 0 && va > 1e-12) {
                double g = (sab - sa * sb / sw) / va;
                if (g > 0.05 && g < 20.0) {
                    s.gain = g;
                    s.bias = (sb - g * sa) / sw;
                }
            }
        }
        cost = lk_cost(im, T, wts, s);
        double lambda = 1e-4;
        const double hu = 0.5 * (T.w - 1), hv = 0.5 * (T.h - 1);
        std::vector<double> H(n * n), g(n), d(n), J(n);
        for (iters = 0; iters < max_iter; ++iters) {
            std::fill(H.begin(), H.end(), 0.0);
            std::fill(g.begin(), g.end(), 0.0);
            for (int r = 0; r < T.h; ++r) {
                double v = r - hv;
                for (int q = 0; q < T.w; ++q) {
                    size_t k = static_cast<size_t>(r) * T.w + q;
                    double wt = wts ? wts[k] : 1.0;
                    if (wt <= 0.0) continue;
                    double u = q - hu;
                    double x = s.c[0] + s.A[0] * u + s.A[1] * v;
                    double y = s.c[1] + s.A[2] * u + s.A[3] * v;
                    double gx, gy;
                    double I = sample(im, x, y, &gx, &gy);
                    double e = s.gain * I + s.bias - T.d[k];
                    gx *= s.gain;
                    gy *= s.gain;
                    J[0] = gx;
                    J[1] = gy;
                    if (model == 1) {
                        J[2] = gx * u + gy * v;     // d/da of [[a,-b],[b,a]]
                        J[3] = -gx * v + gy * u;    // d/db
                    } else if (model == 2) {
                        J[2] = gx * u;
                        J[3] = gx * v;
                        J[4] = gy * u;
                        J[5] = gy * v;
                    }
                    J[ng] = I;
                    J[ng + 1] = 1.0;
                    for (int a = 0; a < n; ++a) {
                        g[a] += wt * J[a] * e;
                        for (int b = a; b < n; ++b) H[a * n + b] += wt * J[a] * J[b];
                    }
                }
            }
            for (int a = 0; a < n; ++a)
                for (int b = 0; b < a; ++b) H[a * n + b] = H[b * n + a];
            bool accepted = false;
            for (int tries = 0; tries < 8; ++tries) {
                std::vector<double> M(H);
                std::vector<double> rhs(n);
                for (int a = 0; a < n; ++a) {
                    M[a * n + a] *= (1.0 + lambda);
                    M[a * n + a] += 1e-12;
                    rhs[a] = -g[a];
                }
                if (!solve(n, M.data(), rhs.data(), d.data())) {
                    lambda *= 10.0;
                    continue;
                }
                LKState t = s;
                t.c[0] += d[0];
                t.c[1] += d[1];
                if (model == 1) {
                    t.A[0] += d[2]; t.A[1] -= d[3];
                    t.A[2] += d[3]; t.A[3] += d[2];
                } else if (model == 2) {
                    t.A[0] += d[2]; t.A[1] += d[3];
                    t.A[2] += d[4]; t.A[3] += d[5];
                }
                t.gain += d[ng];
                t.bias += d[ng + 1];
                double nc = lk_cost(im, T, wts, t);
                if (nc <= cost * (1.0 + 1e-12)) {
                    s = t;
                    cost = nc;
                    lambda = std::max(lambda * 0.1, 1e-9);
                    accepted = true;
                    break;
                }
                lambda *= 10.0;
            }
            double step = std::sqrt(d[0] * d[0] + d[1] * d[1]);
            double astep = 0.0;
            for (int a = 2; a < ng; ++a) astep = std::max(astep, std::fabs(d[a]));
            double sx = s.c[0] - start[0], sy = s.c[1] - start[1];
            if (max_shift > 0 && std::sqrt(sx * sx + sy * sy) > max_shift) {
                diverged = true;
                break;
            }
            double det = s.A[0] * s.A[3] - s.A[1] * s.A[2];
            double det0 = A0.data()[0] * A0.data()[3] - A0.data()[1] * A0.data()[2];
            if (det0 != 0 && (det / det0 < 0.25 || det / det0 > 4.0)) {
                diverged = true;
                break;
            }
            if (!accepted || (step < eps && astep < eps * 0.1)) {
                converged = true;
                ++iters;
                break;
            }
        }
    }
    double ncc;
    {
        py::gil_scoped_release release;
        ncc = lk_ncc(im, T, wts, s);
    }
    py::dict out;
    out["c"] = py::make_tuple(s.c[0], s.c[1]);
    out["A"] = py::make_tuple(s.A[0], s.A[1], s.A[2], s.A[3]);
    out["gain"] = s.gain;
    out["bias"] = s.bias;
    out["ncc"] = ncc;
    out["rms"] = std::sqrt(std::max(cost, 0.0));
    out["iterations"] = iters;
    out["converged"] = converged && !diverged;
    out["diverged"] = diverged;
    return out;
}

// ------------------------------------------------------------- display LUT

// Trilinear lookup of a (n, n, n, 3) LUT indexed [b, g, r] after a log2 or
// linear shaper, matching rexjaw.core.color.DisplayLUT.apply.
FArr lut_apply(const FArr& rgb, const FArr& lut, bool log_shaper, double lo, double hi) {
    if (rgb.ndim() < 1 || rgb.shape(rgb.ndim() - 1) != 3) throw std::invalid_argument("rgb must be (..., 3)");
    if (lut.ndim() != 4 || lut.shape(3) != 3 || lut.shape(0) != lut.shape(1) || lut.shape(1) != lut.shape(2))
        throw std::invalid_argument("lut must be (n, n, n, 3)");
    const int n = static_cast<int>(lut.shape(0));
    const size_t count = static_cast<size_t>(rgb.size() / 3);
    std::vector<py::ssize_t> shape(rgb.shape(), rgb.shape() + rgb.ndim());
    FArr out(shape);
    const float* src = rgb.data();
    const float* L = lut.data();
    float* o = out.mutable_data();
    {
        py::gil_scoped_release release;
        const double span = hi - lo, floor_v = std::exp2(lo);
        auto at = [&](int b, int g, int r, int c) {
            return static_cast<double>(L[((static_cast<size_t>(b) * n + g) * n + r) * 3 + c]);
        };
        for (size_t k = 0; k < count; ++k) {
            double sv[3];
            int i0[3];
            double f[3];
            for (int c = 0; c < 3; ++c) {
                double v = src[k * 3 + c];
                v = log_shaper ? (std::log2(std::max(v, floor_v)) - lo) / span : (v - lo) / span;
                v = std::min(std::max(v, 0.0), 1.0) * (n - 1);
                sv[c] = v;
                i0[c] = std::min(std::max(static_cast<int>(std::floor(v)), 0), n - 2);
                f[c] = sv[c] - i0[c];
            }
            const int r0 = i0[0], g0 = i0[1], b0 = i0[2];
            const double fr = f[0], fg = f[1], fb = f[2];
            for (int c = 0; c < 3; ++c) {
                double c00 = at(b0, g0, r0, c) * (1 - fr) + at(b0, g0, r0 + 1, c) * fr;
                double c01 = at(b0, g0 + 1, r0, c) * (1 - fr) + at(b0, g0 + 1, r0 + 1, c) * fr;
                double c10 = at(b0 + 1, g0, r0, c) * (1 - fr) + at(b0 + 1, g0, r0 + 1, c) * fr;
                double c11 = at(b0 + 1, g0 + 1, r0, c) * (1 - fr) + at(b0 + 1, g0 + 1, r0 + 1, c) * fr;
                double c0 = c00 * (1 - fg) + c01 * fg;
                double c1 = c10 * (1 - fg) + c11 * fg;
                o[k * 3 + c] = static_cast<float>(c0 * (1 - fb) + c1 * fb);
            }
        }
    }
    return out;
}

}  // namespace

PYBIND11_MODULE(_track, m) {
    m.doc() = "RexJaw 2D tracking kernels (bicubic sampling, NCC search, LK refinement)";
    m.def("sample_patch", &sample_patch, py::arg("image"), py::arg("c"), py::arg("A"), py::arg("w"),
          py::arg("h"), py::arg("kernel") = 0, "Bicubic w x h patch at centre c with 2x2 matrix A (array coords).");
    m.def("ncc_map", &ncc_map, py::arg("search"), py::arg("templ"),
          "Zero-mean normalised cross-correlation of templ at every position inside search.");
    m.def("lk_refine", &lk_refine, py::arg("image"), py::arg("templ"), py::arg("weights"), py::arg("c0"),
          py::arg("A0"), py::arg("model") = 0, py::arg("max_iter") = 40, py::arg("eps") = 1e-4,
          py::arg("max_shift") = 0.0, py::arg("kernel") = 0,
          "Gauss-Newton alignment of templ to image with gain/bias; returns a dict.");
    m.def("lut_apply", &lut_apply, py::arg("rgb"), py::arg("lut"), py::arg("log_shaper"), py::arg("lo"),
          py::arg("hi"), "Trilinear 3D LUT lookup after a shaper (display transform).");
}
