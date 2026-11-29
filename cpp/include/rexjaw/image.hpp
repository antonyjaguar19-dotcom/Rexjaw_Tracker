#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace rexjaw {

// IEEE 754 half <-> float, round to nearest even.
inline float half_to_float(std::uint16_t h) {
    std::uint32_t s = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    std::uint32_t e = (h >> 10) & 0x1fu;
    std::uint32_t m = h & 0x3ffu;
    std::uint32_t f;
    if (e == 0) {
        if (m == 0) {
            f = s;
        } else {  // subnormal: normalise the mantissa
            e = 113;
            while (!(m & 0x400u)) {
                m <<= 1;
                --e;
            }
            m &= 0x3ffu;
            f = s | (e << 23) | (m << 13);
        }
    } else if (e == 31) {
        f = s | 0x7f800000u | (m << 13);
    } else {
        f = s | ((e + 112) << 23) | (m << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

inline std::uint16_t float_to_half(float x) {
    std::uint32_t f;
    std::memcpy(&f, &x, 4);
    const std::uint32_t s = (f >> 16) & 0x8000u;
    const std::uint32_t fe = (f >> 23) & 0xffu;
    std::uint32_t m = f & 0x7fffffu;
    if (fe == 0xffu) return static_cast<std::uint16_t>(s | 0x7c00u | (m ? 0x200u : 0u));
    const int e = static_cast<int>(fe) - 127 + 15;
    if (e >= 31) return static_cast<std::uint16_t>(s | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return static_cast<std::uint16_t>(s);
        m |= 0x800000u;
        const std::uint32_t shift = static_cast<std::uint32_t>(14 - e);
        std::uint32_t hm = m >> shift;
        const std::uint32_t rem = m & ((1u << shift) - 1u);
        const std::uint32_t halfway = 1u << (shift - 1u);
        if (rem > halfway || (rem == halfway && (hm & 1u))) ++hm;
        return static_cast<std::uint16_t>(s | hm);
    }
    const std::uint32_t hm = m >> 13;
    const std::uint32_t rem = m & 0x1fffu;
    std::uint32_t r = s | (static_cast<std::uint32_t>(e) << 10) | hm;
    if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u))) ++r;
    return static_cast<std::uint16_t>(r);
}

// Build an RGBA half image from an n-channel half image and shrink it.
//   src: h x w x nch halves.  idx[4]: source channel for R, G, B, A, or -1
//   (alpha -1 -> 1.0, colour -1 -> 0).  factor >= 1: box-filter shrink.
//   dst: (h / factor) x (w / factor) x 4 halves.
void assemble_rgba(const std::uint16_t* src, std::size_t h, std::size_t w, std::size_t nch,
                   const int idx[4], int factor, std::uint16_t* dst);

}  // namespace rexjaw
