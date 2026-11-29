#include "rexjaw/image.hpp"

#include <vector>

namespace rexjaw {

void assemble_rgba(const std::uint16_t* src, std::size_t h, std::size_t w, std::size_t nch,
                   const int idx[4], int factor, std::uint16_t* dst) {
    const std::size_t f = factor < 1 ? 1 : static_cast<std::size_t>(factor);
    const std::size_t oh = h / f, ow = w / f;
    const std::uint16_t one = float_to_half(1.0f);

    if (f == 1) {
        for (std::size_t i = 0, n = h * w; i < n; ++i) {
            const std::uint16_t* p = src + i * nch;
            std::uint16_t* q = dst + i * 4;
            for (int c = 0; c < 4; ++c) {
                q[c] = idx[c] >= 0 ? p[idx[c]] : (c == 3 ? one : std::uint16_t(0));
            }
        }
        return;
    }

    const float inv = 1.0f / static_cast<float>(f * f);
    std::vector<float> acc(ow * 4);
    for (std::size_t oy = 0; oy < oh; ++oy) {
        std::fill(acc.begin(), acc.end(), 0.0f);
        for (std::size_t dy = 0; dy < f; ++dy) {
            const std::uint16_t* row = src + (oy * f + dy) * w * nch;
            for (std::size_t ox = 0; ox < ow; ++ox) {
                float* a = &acc[ox * 4];
                const std::uint16_t* p = row + ox * f * nch;
                for (std::size_t dx = 0; dx < f; ++dx, p += nch) {
                    for (int c = 0; c < 4; ++c) {
                        if (idx[c] >= 0) a[c] += half_to_float(p[idx[c]]);
                    }
                }
            }
        }
        std::uint16_t* out = dst + oy * ow * 4;
        for (std::size_t ox = 0; ox < ow; ++ox) {
            for (int c = 0; c < 4; ++c) {
                out[ox * 4 + c] = idx[c] >= 0 ? float_to_half(acc[ox * 4 + c] * inv)
                                              : (c == 3 ? one : std::uint16_t(0));
            }
        }
    }
}

}  // namespace rexjaw
