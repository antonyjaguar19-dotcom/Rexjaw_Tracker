#include "rexjaw/camera.hpp"

#include <limits>

namespace rexjaw {

void project_points(const double* K, const double* R, const double* t,
                    const double* X, std::size_t n, double* out) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (std::size_t i = 0; i < n; ++i) {
        const double* p = X + 3 * i;
        const double xc = R[0] * p[0] + R[1] * p[1] + R[2] * p[2] + t[0];
        const double yc = R[3] * p[0] + R[4] * p[1] + R[5] * p[2] + t[1];
        const double zc = R[6] * p[0] + R[7] * p[1] + R[8] * p[2] + t[2];
        if (zc <= 0.0) {
            out[2 * i] = nan;
            out[2 * i + 1] = nan;
            continue;
        }
        const double u = K[0] * xc + K[1] * yc + K[2] * zc;
        const double v = K[3] * xc + K[4] * yc + K[5] * zc;
        const double w = K[6] * xc + K[7] * yc + K[8] * zc;
        out[2 * i] = u / w;
        out[2 * i + 1] = v / w;
    }
}

}  // namespace rexjaw
