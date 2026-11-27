// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include "orbis/common/types.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

namespace Gpu::CameraVp {

struct FrameData {
    std::array<float, 16> view_proj{};  // column-major clip = view_proj * world_pos
    std::array<float, 4> viewport{};    // {xs, ys, xo, yo}: pixel = viewport.zw + viewport.xy * ndc
    std::array<float, 2> depth_range{}; // {zs, zo}: depth = zo + zs * z_ndc
    std::array<float, 2> jitter{};      // pixel shift applied to viewport (x right, y down)
    u32 width = 0;
    u32 height = 0;
    float proj_m11 = 0.0f;
    bool gl_clip = false;
    bool valid = false;
};

inline float Dot3(const float a[3], const float b[3]) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

inline std::array<float, 16> Identity() {
    return {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
}

inline std::array<float, 16> Transpose(const float m[16]) {
    return {
        m[0], m[4], m[8],  m[12],
        m[1], m[5], m[9],  m[13],
        m[2], m[6], m[10], m[14],
        m[3], m[7], m[11], m[15],
    };
}

inline bool CheckColumnMajorVp(const float m[16], float* out_m11) {
    for (int i = 0; i < 16; ++i)
        if (!std::isfinite(m[i])) return false;

    const float row0[3]{m[0], m[4], m[8]};
    const float row1[3]{m[1], m[5], m[9]};
    const float row3[3]{m[3], m[7], m[11]};

    const float r3_len2 = Dot3(row3, row3);
    if (std::fabs(r3_len2 - 1.0f) > 0.08f) return false;

    const float r0_len2 = Dot3(row0, row0);
    const float r1_len2 = Dot3(row1, row1);
    if (r0_len2 < 0.01f || r1_len2 < 0.06f) return false;

    const float r0_len = std::sqrt(r0_len2);
    const float r1_len = std::sqrt(r1_len2);
    if (r1_len < 0.25f || r1_len > 10.0f || r0_len > 10.0f) return false;

    // Aspect ratio in [0.4, 2.5] typically implies r0_len / r1_len in [0.35, 1.05]
    const float ratio = r0_len / r1_len;
    if (ratio < 0.30f || ratio > 1.15f) return false;

    if (std::fabs(Dot3(row0, row1)) > 0.05f * r0_len * r1_len) return false;
    if (std::fabs(Dot3(row0, row3)) > 0.05f * r0_len) return false;
    if (std::fabs(Dot3(row1, row3)) > 0.05f * r1_len) return false;
    if (std::fabs(m[15]) > 100000.0f) return false;

    if (out_m11) *out_m11 = r1_len;
    return true;
}

inline bool LooksLikeViewProjection(const float m[16], std::array<float, 16>& out_col_major, float& out_m11) {
    if (CheckColumnMajorVp(m, &out_m11)) {
        std::memcpy(out_col_major.data(), m, sizeof(float) * 16);
        return true;
    }
    const auto t = Transpose(m);
    if (CheckColumnMajorVp(t.data(), &out_m11)) {
        out_col_major = t;
        return true;
    }
    return false;
}

inline bool InvertMat4(const std::array<float, 16>& m, std::array<float, 16>& out) {
    double inv[16]{};
    const double a0 = m[0],  a1 = m[1],  a2 = m[2],  a3 = m[3];
    const double a4 = m[4],  a5 = m[5],  a6 = m[6],  a7 = m[7];
    const double a8 = m[8],  a9 = m[9],  a10 = m[10], a11 = m[11];
    const double a12 = m[12], a13 = m[13], a14 = m[14], a15 = m[15];

    inv[0]  =  a5*a10*a15 - a5*a11*a14 - a9*a6*a15 + a9*a7*a14 + a13*a6*a11 - a13*a7*a10;
    inv[4]  = -a4*a10*a15 + a4*a11*a14 + a8*a6*a15 - a8*a7*a14 - a12*a6*a11 + a12*a7*a10;
    inv[8]  =  a4*a9*a15  - a4*a11*a13 - a8*a5*a15 + a8*a7*a13 + a12*a5*a11 - a12*a7*a9;
    inv[12] = -a4*a9*a14  + a4*a10*a13 + a8*a5*a14 - a8*a6*a13 - a12*a5*a10 + a12*a6*a9;

    inv[1]  = -a1*a10*a15 + a1*a11*a14 + a9*a2*a15 - a9*a3*a14 - a13*a2*a11 + a13*a3*a10;
    inv[5]  =  a0*a10*a15 - a0*a11*a14 - a8*a2*a15 + a8*a3*a14 + a12*a2*a11 - a12*a3*a10;
    inv[9]  = -a0*a9*a15  + a0*a11*a13 + a8*a1*a15 - a8*a3*a13 - a12*a1*a11 + a12*a3*a9;
    inv[13] =  a0*a9*a14  - a0*a10*a13 - a8*a1*a14 + a8*a2*a13 + a12*a1*a10 - a12*a2*a9;

    inv[2]  =  a1*a6*a15  - a1*a7*a14  - a5*a2*a15 + a5*a3*a14 + a13*a2*a7  - a13*a3*a6;
    inv[6]  = -a0*a6*a15  + a0*a7*a14  + a4*a2*a15 - a4*a3*a14 - a12*a2*a7  + a12*a3*a6;
    inv[10] =  a0*a5*a15  - a0*a7*a13  - a4*a1*a15 + a4*a3*a13 + a12*a1*a7  - a12*a3*a5;
    inv[14] = -a0*a5*a14  + a0*a6*a13  + a4*a1*a14 - a4*a2*a13 - a12*a1*a6  + a12*a2*a5;

    inv[3]  = -a1*a6*a11  + a1*a7*a10  + a5*a2*a11 - a5*a3*a10 - a9*a2*a7   + a9*a3*a6;
    inv[7]  =  a0*a6*a11  - a0*a7*a10  - a4*a2*a11 + a4*a3*a10 + a8*a2*a7   - a8*a3*a6;
    inv[11] = -a0*a5*a11  + a0*a7*a9   + a4*a1*a11 - a4*a3*a9  - a8*a1*a7   + a8*a3*a5;
    inv[15] =  a0*a5*a10  - a0*a6*a9   - a4*a1*a10 + a4*a2*a9  + a8*a1*a6   - a8*a2*a5;

    const double det = a0 * inv[0] + a1 * inv[4] + a2 * inv[8] + a3 * inv[12];
    if (std::fabs(det) < 1e-12 || !std::isfinite(det)) return false;
    const double inv_det = 1.0 / det;
    for (int i = 0; i < 16; ++i) {
        if (!std::isfinite(inv[i])) return false;
        out[i] = float(inv[i] * inv_det);
    }
    return true;
}

inline std::array<float, 16> MulMat4(const std::array<float, 16>& a, const std::array<float, 16>& b) {
    std::array<float, 16> r{};
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            r[col * 4 + row] = a[0 * 4 + row] * b[col * 4 + 0] +
                               a[1 * 4 + row] * b[col * 4 + 1] +
                               a[2 * 4 + row] * b[col * 4 + 2] +
                               a[3 * 4 + row] * b[col * 4 + 3];
        }
    }
    return r;
}

inline std::array<float, 16> Reprojection(const FrameData& prev, const FrameData& curr, bool& reset_history) {
    if (!prev.valid || !curr.valid || prev.width != curr.width || prev.height != curr.height) {
        reset_history = true;
        return Identity();
    }
    if (std::fabs(curr.proj_m11 - prev.proj_m11) > std::max(0.25f, 0.35f * prev.proj_m11)) {
        reset_history = true;
        return Identity();
    }
    std::array<float, 16> inv_curr{};
    if (!InvertMat4(curr.view_proj, inv_curr)) {
        reset_history = true;
        return Identity();
    }
    reset_history = false;
    return MulMat4(prev.view_proj, inv_curr);
}

inline float Halton(u32 index, u32 base) {
    float f = 1.0f;
    float r = 0.0f;
    while (index > 0) {
        f /= float(base);
        r += f * float(index % base);
        index /= base;
    }
    return r;
}

inline std::array<float, 2> HaltonJitter(u32 phase) {
    // 16-phase Halton(2, 3) centered at 0 in [-0.5, +0.5)
    const u32 idx = (phase % 16u) + 1u;
    return {Halton(idx, 2u) - 0.5f, Halton(idx, 3u) - 0.5f};
}

} // namespace Gpu::CameraVp
