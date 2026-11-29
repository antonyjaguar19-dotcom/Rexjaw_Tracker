#pragma once

#include <cstddef>

namespace rexjaw {

constexpr const char* kCoreVersion = "0.1.0";

// Pinhole projection of n world points.
//   K: 3x3 intrinsics, row-major.  R: 3x3 world->camera rotation, row-major.
//   t: 3 world->camera translation.  X: n*3 world points.  out: n*2 pixels.
// Points at or behind the camera get NaN pixels.
void project_points(const double* K, const double* R, const double* t,
                    const double* X, std::size_t n, double* out);

}  // namespace rexjaw
