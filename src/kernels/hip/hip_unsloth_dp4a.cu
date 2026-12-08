// Copyright (c) 2026 Strata contributors
// SPDX-License-Identifier: MIT
//
// src/kernels/hip/hip_unsloth_dp4a.cu - Clean-room AMD Wave32 DP4A decode GEMV, strata-poly
// batched slots/ids, fused EXP_MODE=8 gate+up+SwiGLU+q8_1, and LDS-staged down kernels for
// RDNA2 (gfx1030..1036 incl. Steam Deck gfx1033), RDNA3/3.5 (gfx11*), and RDNA4 (gfx12*).
#include "strata/kernels/hip_unsloth_dp4a.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

#include <algorithm>
#include <cstdlib>
#include <type_traits>

namespace strata::kernels::hip_unsloth {
namespace {

constexpr int kLdsNt = 4;     // entries staged simultaneously in LDS
constexpr int kLdsRb = 64;    // down rows per block
constexpr int kMaxGridY = 65535;

__device__ __forceinline__ void hip_k_scale_min(const uint8_t* scales8, int bq8_offset, uint16_t aux[2]) {
    const auto* scales = reinterpret_cast<const uint16_t*>(scales8);
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm + 0];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = static_cast<uint32_t>(-static_cast<int32_t>(j >= 2));
    aux[0] = static_cast<uint16_t>(((s0 & 0x3f3fu) & ~hi) |
                                   ((((s4 >> 0) & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) & hi));
    aux[1] = static_cast<uint16_t>(((s2 & 0x3f3fu) & ~hi) |
                                   ((((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) & hi));
}

template <int TY>
struct HipSplit;

// Q4_0 (2): QK=32, 2 items per block (step=2)
template <>
struct HipSplit<2> {
    static constexpr int qk = 32, ipb = 2, step = 2, grid_words = 0;
    static constexpr bool has_grid = false;
    struct W {
        int vi0[2], vi1[2];
        float d;
    };
    __device__ static __forceinline__ W load(const uint8_t* row, int kbx, int iqs, const uint32_t*) {
        const auto* b = reinterpret_cast<const block_q4_0*>(row) + kbx;
        W r;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int v = hip_ld_b2(b->qs, iqs + i);
            r.vi0[i] = (v >> 0) & 0x0F0F0F0F;
            r.vi1[i] = (v >> 4) & 0x0F0F0F0F;
        }
        r.d = __half2float(b->d);
        return r;
    }
    __device__ static __forceinline__ float apply(const W& r, const block_q8_1* bq8, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            sumi = hip_dp4a(r.vi0[i], hip_ld_b4(bq8->qs, iqs + i), sumi);
            sumi = hip_dp4a(r.vi1[i], hip_ld_b4(bq8->qs, iqs + i + 4), sumi);
        }
        const float2 ds = __half22float2(bq8->ds);
        return r.d * (static_cast<float>(sumi) * ds.x - 4.0f * ds.y);
    }
};

// IQ4_NL (20): QK=32, 2 items per block (step=2). 6-op v_perm_b32 LUT16!
template <>
struct HipSplit<20> {
    static constexpr int qk = 32, ipb = 2, step = 2, grid_words = 0;
    static constexpr bool has_grid = false;
    struct W {
        int2 v[2];
        float d;
    };
    __device__ static __forceinline__ W load(const uint8_t* row, int kbx, int iqs, const uint32_t*) {
        const auto* b = reinterpret_cast<const block_iq4_nl*>(row) + kbx;
        W r;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            r.v[i] = hip_iq4_lut16(static_cast<uint32_t>(hip_ld_b2(b->qs, iqs + i)));
        }
        r.d = __half2float(b->d);
        return r;
    }
    __device__ static __forceinline__ float apply(const W& r, const block_q8_1* bq8, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            sumi = hip_dp4a(r.v[i].x, hip_ld_b4(bq8->qs, iqs + i), sumi);
            sumi = hip_dp4a(r.v[i].y, hip_ld_b4(bq8->qs, iqs + i + 4), sumi);
        }
        return r.d * __low2float(bq8->ds) * static_cast<float>(sumi);
    }
};

// Q2_K (10): QK=256, 16 items per block (step=1)
template <>
struct HipSplit<10> {
    static constexpr int qk = 256, ipb = 16, step = 1, grid_words = 0;
    static constexpr bool has_grid = false;
    struct W {
        int vi[4], sc[4], m[4];
        float2 dm;
    };
    __device__ static __forceinline__ W load(const uint8_t* row, int kbx, int iqs, const uint32_t*) {
        const auto* b = reinterpret_cast<const block_q2_K*>(row) + kbx;
        const uint8_t* scales = b->scales + (iqs - (iqs & 7) + ((iqs & 7) >> 2));
        const int v = hip_ld_b4(b->qs, iqs);
        W r;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int s = scales[2 * i];
            r.vi[i] = (v >> (2 * i)) & 0x03030303;
            r.sc[i] = s & 0xF;
            const int mv = s >> 4;
            r.m[i] = mv * 0x01010101;
        }
        r.dm = __half22float2(b->dm);
        return r;
    }
    __device__ static __forceinline__ float apply(const W& r, const block_q8_1* bq8, int iqs) {
        const int bq8_off = 4 * (iqs >> 3);
        const int q8_idx = iqs & 7;
        float sumf_d = 0.0f, sumf_m = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const block_q8_1* bi = bq8 + bq8_off + i;
            const int u = hip_ld_b4(bi->qs, q8_idx);
            const float d8 = __low2float(bi->ds);
            sumf_d += d8 * static_cast<float>(hip_dp4a(r.vi[i], u, 0) * r.sc[i]);
            sumf_m += d8 * static_cast<float>(hip_dp4a(r.m[i], u, 0));
        }
        return r.dm.x * sumf_d - r.dm.y * sumf_m;
    }
};

// Q3_K (11): QK=256, 16 items per block (step=1)
template <>
struct HipSplit<11> {
    static constexpr int qk = 256, ipb = 16, step = 1, grid_words = 0;
    static constexpr bool has_grid = false;
    struct W {
        int vi[4], sc[4];
        float d;
    };
    __device__ static __forceinline__ W load(const uint8_t* row, int kbx, int iqs, const uint32_t*) {
        const auto* b = reinterpret_cast<const block_q3_K*>(row) + kbx;
        const int bq8_off = 4 * (iqs >> 3);
        const int sc_off = iqs - (iqs & 7) + ((iqs & 7) >> 2);
        const int vl = hip_ld_b2(b->qs, iqs);
        const int vh = ~hip_ld_b2(b->hmask, iqs & 7) >> bq8_off;
        W r;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int isc = sc_off + 2 * i;
            const int sc_low = (b->scales[isc & 7] >> (4 * (isc >> 3))) & 0xF;
            const int sc_high = ((b->scales[8 + (isc & 3)] >> (2 * (isc >> 2))) & 3) << 4;
            r.sc[i] = (sc_low | sc_high) - 32;
            r.vi[i] = ((vl >> (2 * i)) & 0x03030303) | (((vh >> i) & 0x01010101) * 252);
        }
        r.d = __half2float(b->d);
        return r;
    }
    __device__ static __forceinline__ float apply(const W& r, const block_q8_1* bq8, int iqs) {
        const int bq8_off = 4 * (iqs >> 3);
        const int q8_idx = iqs & 7;
        float sumf = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const block_q8_1* bi = bq8 + bq8_off + i;
            const int u = hip_ld_b4(bi->qs, q8_idx);
            sumf += __low2float(bi->ds) * static_cast<float>(hip_dp4a(r.vi[i], u, 0) * r.sc[i]);
        }
        return r.d * sumf;
    }
};

// IQ3_S (21): QK=256, 8 items per block (step=2). 512-word LDS grid + 3-op sign negate!
template <>
struct HipSplit<21> {
    static constexpr int qk = 256, ipb = 8, step = 2, grid_words = 512;
    static constexpr bool has_grid = true;
    struct W {
        int g[8];
        int ls;
        float d;
    };
    __device__ static __forceinline__ W load(const uint8_t* row, int kbx, int iqs, const uint32_t* sgrid) {
        const auto* b = reinterpret_cast<const block_iq3_s*>(row) + kbx;
        const int2 q3p = make_int2(hip_ld_b2(b->qs, iqs), hip_ld_b2(b->qs, iqs + 1));
        const auto* q3 = reinterpret_cast<const uint8_t*>(&q3p);
        const int qh = b->qh[iqs >> 1];
        const uint32_t sg32 = static_cast<uint32_t>(hip_ld_b2(b->signs, iqs >> 1));
        const uint32_t* gl = sgrid ? sgrid : iq3s_grid;
        W r;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t g0 = gl[q3[l0 + 0] | ((qh << (8 - l0)) & 0x100)];
            const uint32_t g1 = gl[q3[l0 + 1] | ((qh << (7 - l0)) & 0x100)];
            const uint32_t sb = (sg32 >> (4 * l0)) & 0xFFu;
            r.g[l0 + 0] = hip_iq_sign_negate(g0, sb & 0xFu);
            r.g[l0 + 1] = hip_iq_sign_negate(g1, sb >> 4);
        }
        r.ls = 1 + 2 * ((b->scales[iqs >> 2] >> ((iqs << 1) & 4)) & 0xF);
        r.d = __half2float(b->d);
        return r;
    }
    __device__ static __forceinline__ float apply(const W& r, const block_q8_1* bq8, int iqs) {
        const block_q8_1* bi = bq8 + (iqs >> 1);
        int sumi = 0;
#pragma unroll
        for (int l0 = 0; l0 < 8; ++l0) {
            sumi = hip_dp4a(r.g[l0], hip_ld_b4(bi->qs, l0), sumi);
        }
        return r.d * __low2float(bi->ds) * static_cast<float>(sumi * r.ls);
    }
};

template <int TY>
__device__ __forceinline__ void hip_stage_grid(uint32_t* sgrid, int tid) {
    if constexpr (TY == 18) {
        sgrid[tid] = iq3xxs_grid[tid];
    } else if constexpr (TY == 21) {
        sgrid[tid] = iq3s_grid[tid];
        sgrid[tid + 256] = iq3s_grid[tid + 256];
    }
}

// Q5_1 (7): QK=32, 2 items per block (step=2). Exact integer min-term matching iq_kernels.cu!
template <>
struct HipSplit<7> {
    static constexpr int qk = 32, ipb = 2, step = 2, grid_words = 0;
    static constexpr bool has_grid = false;
    struct W {
        int vi0[2], vi1[2];
        float2 dm;
    };
    __device__ static __forceinline__ W load(const uint8_t* row, int kbx, int iqs, const uint32_t*) {
        const auto* b = reinterpret_cast<const block_q5_1*>(row) + kbx;
        const uint32_t qh = static_cast<uint32_t>(hip_ld_b4(b->qh, 0));
        W r;
        r.dm = __half22float2(b->dm);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t vl = static_cast<uint32_t>(hip_ld_b4(b->qs, iqs + i));
            const uint32_t vh = qh >> (4 * (iqs + i));
            uint32_t v0 = (vl >> 0) & 0x0F0F0F0Fu;
            v0 |= (vh << 4) & 0x00000010u;
            v0 |= (vh << 11) & 0x00001000u;
            v0 |= (vh << 18) & 0x00100000u;
            v0 |= (vh << 25) & 0x10000000u;
            r.vi0[i] = static_cast<int>(v0);
            uint32_t v1 = (vl >> 4) & 0x0F0F0F0Fu;
            v1 |= (vh >> 12) & 0x00000010u;
            v1 |= (vh >> 5) & 0x00001000u;
            v1 |= (vh << 2) & 0x00100000u;
            v1 |= (vh << 9) & 0x10000000u;
            r.vi1[i] = static_cast<int>(v1);
        }
        return r;
    }
    __device__ static __forceinline__ float apply(const W& r, const block_q8_1* bq8, int iqs) {
        int sumi = 0, sumu = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int u0 = hip_ld_b4(bq8->qs, iqs + i);
            const int u1 = hip_ld_b4(bq8->qs, iqs + i + 4);
            sumi = hip_dp4a(r.vi0[i], u0, sumi);
            sumi = hip_dp4a(r.vi1[i], u1, sumi);
            sumu = hip_dp4a(0x01010101, u1, hip_dp4a(0x01010101, u0, sumu));
        }
        const float d8 = __low2float(bq8->ds);
        return static_cast<float>(sumi) * (r.dm.x * d8) + static_cast<float>(sumu) * (r.dm.y * d8);
    }
};

// IQ2_S (22): QK=256, 8 items per block (step=2). Read iq2s_grid directly from L1/L2 RO cache
// (avoids 8 KB LDS overflow that dropped gfx1033 occupancy from 2 -> 1 workgroup/CU).
template <>
struct HipSplit<22> {
    static constexpr int qk = 256, ipb = 8, step = 2, grid_words = 0;
    static constexpr bool has_grid = false;
    struct W {
        int g[8];
        int ls0, ls1;
        float d;
    };
    __device__ static __forceinline__ W load(const uint8_t* row, int kbx, int iqs, const uint32_t* sgrid) {
        const auto* b = reinterpret_cast<const block_iq2_s*>(row) + kbx;
        const int qs_packed = hip_ld_b2(b->qs, iqs >> 1);
        const auto* qs = reinterpret_cast<const uint8_t*>(&qs_packed);
        const int qh = b->qh[iqs >> 1];
        const int sg32 = hip_ld_b2(b->qs, 8 + (iqs >> 1));
        const auto* sg8 = reinterpret_cast<const uint8_t*>(&sg32);
        const uint64_t* gl = sgrid ? reinterpret_cast<const uint64_t*>(sgrid) : iq2s_grid;
        W r;
        r.ls0 = b->scales[iqs >> 1] & 0x0F;
        r.ls1 = b->scales[iqs >> 1] >> 4;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint64_t gp = gl[qs[l0 >> 1] | ((qh << (8 - l0)) & 0x300)];
            const uint32_t g0 = static_cast<uint32_t>(gp);
            const uint32_t g1 = static_cast<uint32_t>(gp >> 32);
            const uint32_t sb = sg8[l0 >> 1];
            // Bits 0..3 negate bytes 0..3 of g0; bits 4..7 negate bytes 0..3 of g1 (matches Split<22>).
            r.g[l0 + 0] = hip_iq_sign_negate(g0, sb & 0xFu);
            r.g[l0 + 1] = hip_iq_sign_negate(g1, sb >> 4);
        }
        r.d = __half2float(b->d);
        return r;
    }
    __device__ static __forceinline__ float apply(const W& r, const block_q8_1* bq8, int iqs) {
        const block_q8_1* bi = bq8 + (iqs >> 1);
        int sumi0 = 0, sumi1 = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) sumi0 = hip_dp4a(r.g[j], hip_ld_b4(bi->qs, j), sumi0);
#pragma unroll
        for (int j = 4; j < 8; ++j) sumi1 = hip_dp4a(r.g[j], hip_ld_b4(bi->qs, j), sumi1);
        const int sumi = (sumi0 * r.ls0 + sumi1 * r.ls1 + (sumi0 + sumi1) / 2) / 4;
        return r.d * __low2float(bi->ds) * static_cast<float>(sumi);
    }
};

// Q2_0 (42): QK=64, 2 items per block (step=1). (QFN 80B UD-IQ3_XXS down_proj!)
template <>
struct HipSplit<42> {
    static constexpr int qk = 64, ipb = 2, step = 1, grid_words = 0;
    static constexpr bool has_grid = false;
    struct W {
        int qx[4], qy[4];
        float d2;
    };
    __device__ static __forceinline__ W load(const uint8_t* row, int kbx, int iqs, const uint32_t*) {
        const auto* b = reinterpret_cast<const block_q2_0*>(row) + kbx;
        W r;
        r.d2 = __half2float(b->d);
        const auto* qs = reinterpret_cast<const uint16_t*>(b->qs) + iqs * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t q = qs[j];
            // 2-bit codes 0,1,2,3 -> signed {-1, 0, 1, 2} (0xFF, 0x00, 0x01, 0x02)
            // Byte permute table 0x020100FF: index (q >> shift) & 3 picks byte
            const uint32_t sel_e = ((q & 0x3u)) | (((q >> 4) & 0x3u) << 8) |
                                   (((q >> 8) & 0x3u) << 16) | (((q >> 12) & 0x3u) << 24);
            const uint32_t sel_o = (((q >> 2) & 0x3u)) | (((q >> 6) & 0x3u) << 8) |
                                   (((q >> 10) & 0x3u) << 16) | (((q >> 14) & 0x3u) << 24);
            const uint32_t qe = __builtin_amdgcn_perm(0x020100FFu, 0x020100FFu, sel_e);
            const uint32_t qo = __builtin_amdgcn_perm(0x020100FFu, 0x020100FFu, sel_o);
            r.qx[j] = static_cast<int>(__builtin_amdgcn_perm(qo, qe, 0x05010400u));
            r.qy[j] = static_cast<int>(__builtin_amdgcn_perm(qo, qe, 0x07030602u));
        }
        return r;
    }
    __device__ static __forceinline__ float apply(const W& r, const block_q8_1* bq8, int iqs) {
        const block_q8_1* bi = bq8 + iqs;
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sumi = hip_dp4a(hip_ld_b4(bi->qs, j * 2 + 0), r.qx[j], sumi);
            sumi = hip_dp4a(hip_ld_b4(bi->qs, j * 2 + 1), r.qy[j], sumi);
        }
        return r.d2 * __low2float(bi->ds) * static_cast<float>(sumi);
    }
};

// Q4_K (12): QK=256, 16 items per block (step=2)
template <>
struct HipSplit<12> {
    static constexpr int qk = 256, ipb = 16, step = 2, grid_words = 0;
    static constexpr bool has_grid = false;
    struct W {
        int v0[2], v1[2];
        float2 dm;
        uint8_t sc[2], m[2];
    };
    __device__ static __forceinline__ W load(const uint8_t* row, int kbx, int iqs, const uint32_t*) {
        const auto* b = reinterpret_cast<const block_q4_K*>(row) + kbx;
        const int bq8_off = 2 * ((iqs / 2) / 4);
        const int* q4 = reinterpret_cast<const int*>(b->qs + 16 * bq8_off + 4 * ((iqs / 2) % 4));
        const int raw0 = q4[0], raw1 = q4[4];
        uint16_t aux[2];
        hip_k_scale_min(b->scales, bq8_off, aux);
        W r;
        r.v0[0] = (raw0 >> 0) & 0x0F0F0F0F;
        r.v1[0] = (raw1 >> 0) & 0x0F0F0F0F;
        r.v0[1] = (raw0 >> 4) & 0x0F0F0F0F;
        r.v1[1] = (raw1 >> 4) & 0x0F0F0F0F;
        r.dm = __half22float2(b->dm);
        r.sc[0] = static_cast<uint8_t>(aux[0] & 0xFFu);
        r.sc[1] = static_cast<uint8_t>(aux[0] >> 8);
        r.m[0]  = static_cast<uint8_t>(aux[1] & 0xFFu);
        r.m[1]  = static_cast<uint8_t>(aux[1] >> 8);
        return r;
    }
    __device__ static __forceinline__ float apply(const W& r, const block_q8_1* bq8, int iqs) {
        const int bq8_off = 2 * ((iqs / 2) / 4);
        const int q8_sub = (iqs / 2) % 4;
        float sumf_d = 0.0f, sumf_m = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const block_q8_1* bi = bq8 + bq8_off + i;
            const float d8 = __low2float(bi->ds);
            const int* q8 = reinterpret_cast<const int*>(bi->qs) + q8_sub;
            const int u0 = q8[0], u1 = q8[4];
            const int dot1 = hip_dp4a(r.v1[i], u1, hip_dp4a(r.v0[i], u0, 0));
            const int dot2 = hip_dp4a(0x01010101, u1, hip_dp4a(0x01010101, u0, 0));
            sumf_d += d8 * static_cast<float>(dot1 * static_cast<int>(r.sc[i]));
            sumf_m += d8 * static_cast<float>(dot2 * static_cast<int>(r.m[i]));
        }
        return r.dm.x * sumf_d - r.dm.y * sumf_m;
    }
};

// Q5_K (13): QK=256, 16 items per block (step=2)
template <>
struct HipSplit<13> {
    static constexpr int qk = 256, ipb = 16, step = 2, grid_words = 0;
    static constexpr bool has_grid = false;
    struct W {
        int v0[2], v1[2];
        float2 dm;
        uint8_t sc[2], m[2];
    };
    __device__ static __forceinline__ W load(const uint8_t* row, int kbx, int iqs, const uint32_t*) {
        const auto* b = reinterpret_cast<const block_q5_K*>(row) + kbx;
        const int bq8_off = 2 * ((iqs / 2) / 4);
        const int qsub = (iqs / 2) % 4;
        const int* ql = reinterpret_cast<const int*>(b->qs + 16 * bq8_off + 4 * qsub);
        const int* qh = reinterpret_cast<const int*>(b->qh + 4 * qsub);
        const int vl0 = ql[0], vl1 = ql[4];
        const int vh0 = qh[0] >> bq8_off, vh1 = qh[4] >> bq8_off;
        uint16_t aux[2];
        hip_k_scale_min(b->scales, bq8_off, aux);
        W r;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            r.v0[i] = ((vl0 >> (4 * i)) & 0x0F0F0F0F) | (((vh0 >> i) << 4) & 0x10101010);
            r.v1[i] = ((vl1 >> (4 * i)) & 0x0F0F0F0F) | (((vh1 >> i) << 4) & 0x10101010);
        }
        r.dm = __half22float2(b->dm);
        r.sc[0] = static_cast<uint8_t>(aux[0] & 0xFFu);
        r.sc[1] = static_cast<uint8_t>(aux[0] >> 8);
        r.m[0]  = static_cast<uint8_t>(aux[1] & 0xFFu);
        r.m[1]  = static_cast<uint8_t>(aux[1] >> 8);
        return r;
    }
    __device__ static __forceinline__ float apply(const W& r, const block_q8_1* bq8, int iqs) {
        const int bq8_off = 2 * ((iqs / 2) / 4);
        const int q8_sub = (iqs / 2) % 4;
        float sumf_d = 0.0f, sumf_m = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const block_q8_1* bi = bq8 + bq8_off + i;
            const float d8 = __low2float(bi->ds);
            const int* q8 = reinterpret_cast<const int*>(bi->qs) + q8_sub;
            const int u0 = q8[0], u1 = q8[4];
            const int dot1 = hip_dp4a(r.v0[i], u0, hip_dp4a(r.v1[i], u1, 0));
            const int dot2 = hip_dp4a(0x01010101, u0, hip_dp4a(0x01010101, u1, 0));
            sumf_d += d8 * static_cast<float>(dot1 * static_cast<int>(r.sc[i]));
            sumf_m += d8 * static_cast<float>(dot2 * static_cast<int>(r.m[i]));
        }
        return r.dm.x * sumf_d - r.dm.y * sumf_m;
    }
};

// Q6_K (14): QK=256, 32 items per block (step=1)
template <>
struct HipSplit<14> {
    static constexpr int qk = 256, ipb = 32, step = 1, grid_words = 0;
    static constexpr bool has_grid = false;
    struct W {
        int vi[2];
        int sc[2];
        float d;
    };
    __device__ static __forceinline__ W load(const uint8_t* row, int kbx, int iqs, const uint32_t*) {
        const auto* b = reinterpret_cast<const block_q6_K*>(row) + kbx;
        const int scale_off = 8 * (iqs / 16) + (iqs % 16) / 4;
        const int vh_shift = 2 * ((iqs % 16) / 8);
        const uint32_t vl = static_cast<uint32_t>(hip_ld_b2(b->ql, iqs));
        const uint32_t vh = static_cast<uint32_t>(hip_ld_b2(b->qh, 8 * (iqs / 16) + (iqs % 8))) >> vh_shift;
        W r;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t vil = (vl >> (4 * i)) & 0x0F0F0F0Fu;
            const uint32_t vih = ((vh >> (4 * i)) << 4) & 0x30303030u;
            r.vi[i] = hip_sub32_bytes(vil | vih);
            r.sc[i] = static_cast<int>(b->scales[scale_off + 4 * i]);
        }
        r.d = __half2float(b->d);
        return r;
    }
    __device__ static __forceinline__ float apply(const W& r, const block_q8_1* bq8, int iqs) {
        const int bq8_off = 4 * (iqs / 16) + (iqs % 16) / 8;
        const int q8_idx = iqs & 7;
        float sumf = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const block_q8_1* bi = bq8 + bq8_off + 2 * i;
            const int u = hip_ld_b4(bi->qs, q8_idx);
            sumf += __low2float(bi->ds) * static_cast<float>(hip_dp4a(r.vi[i], u, 0) * r.sc[i]);
        }
        return r.d * sumf;
    }
};

// Q8_0 (8): QK=32, 4 items per block (step=2)
template <>
struct HipSplit<8> {
    static constexpr int qk = 32, ipb = 4, step = 2, grid_words = 0;
    static constexpr bool has_grid = false;
    struct W {
        int q[2];
        float d;
    };
    __device__ static __forceinline__ W load(const uint8_t* row, int kbx, int iqs, const uint32_t*) {
        const auto* b = reinterpret_cast<const block_q8_0*>(row) + kbx;
        W r;
        r.q[0] = hip_ld_b2(b->qs, iqs + 0);
        r.q[1] = hip_ld_b2(b->qs, iqs + 1);
        r.d = __half2float(b->d);
        return r;
    }
    __device__ static __forceinline__ float apply(const W& r, const block_q8_1* bq8, int iqs) {
        int sumi = hip_dp4a(r.q[0], hip_ld_b4(bq8->qs, iqs + 0), 0);
        sumi = hip_dp4a(r.q[1], hip_ld_b4(bq8->qs, iqs + 1), sumi);
        return r.d * __low2float(bq8->ds) * static_cast<float>(sumi);
    }
};

// IQ4_XS (23): QK=256, 8 items per block (step=4). 6-op v_perm_b32 LUT16!
template <>
struct HipSplit<23> {
    static constexpr int qk = 256, ipb = 8, step = 4, grid_words = 0;
    static constexpr bool has_grid = false;
    struct W {
        int2 v[4];
        float dl;
    };
    __device__ static __forceinline__ W load(const uint8_t* row, int kbx, int iqs, const uint32_t*) {
        const auto* b = reinterpret_cast<const block_iq4_xs*>(row) + kbx;
        W r;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            r.v[j] = hip_iq4_lut16(static_cast<uint32_t>(hip_ld_b4(b->qs, iqs + j)));
        }
        const int ls = ((b->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0F) |
                       (((b->scales_h >> (iqs / 2)) & 0x03) << 4);
        r.dl = __half2float(b->d) * static_cast<float>(ls - 32);
        return r;
    }
    __device__ static __forceinline__ float apply(const W& r, const block_q8_1* bq8, int iqs) {
        const block_q8_1* bi = bq8 + (iqs / 4);
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sumi = hip_dp4a(r.v[j].x, hip_ld_b4(bi->qs, j + 0), sumi);
            sumi = hip_dp4a(r.v[j].y, hip_ld_b4(bi->qs, j + 4), sumi);
        }
        return r.dl * __low2float(bi->ds) * static_cast<float>(sumi);
    }
};

// IQ3_XXS (18): QK=256, 8 items per block (step=2). LDS grid + 3-op sign negate!
template <>
struct HipSplit<18> {
    static constexpr int qk = 256, ipb = 8, step = 2, grid_words = 256;
    static constexpr bool has_grid = true;
    struct W {
        int g[8];
        int ls;
        float d;
    };
    __device__ static __forceinline__ W load(const uint8_t* row, int kbx, int iqs, const uint32_t* sgrid) {
        const auto* b = reinterpret_cast<const block_iq3_xxs*>(row) + kbx;
        const int2 q3p = make_int2(hip_ld_b2(b->qs, iqs), hip_ld_b2(b->qs, iqs + 1));
        const auto* q3 = reinterpret_cast<const uint8_t*>(&q3p);
        const uint32_t aux32 = static_cast<uint32_t>(hip_ld_b2(b->qs, 16 + iqs / 2));
        W r;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t g0 = sgrid ? sgrid[q3[l0 + 0]] : iq3xxs_grid[q3[l0 + 0]];
            const uint32_t g1 = sgrid ? sgrid[q3[l0 + 1]] : iq3xxs_grid[q3[l0 + 1]];
            const uint32_t v7 = (aux32 >> (7 * (l0 >> 1))) & 0x7Fu;
            const uint32_t s8 = v7 | ((__popc(v7) & 1u) << 7);
            r.g[l0 + 0] = hip_iq_sign_negate(g0, s8 & 0xFu);
            r.g[l0 + 1] = hip_iq_sign_negate(g1, s8 >> 4);
        }
        r.ls = static_cast<int>(aux32 >> 28);
        r.d = __half2float(b->d);
        return r;
    }
    __device__ static __forceinline__ float apply(const W& r, const block_q8_1* bq8, int iqs) {
        const block_q8_1* bi = bq8 + (iqs / 2);
        int sumi = 0;
#pragma unroll
        for (int l0 = 0; l0 < 8; ++l0) {
            sumi = hip_dp4a(r.g[l0], hip_ld_b4(bi->qs, l0), sumi);
        }
        sumi = (r.ls * sumi + sumi / 2) / 2;
        return r.d * __low2float(bi->ds) * static_cast<float>(sumi);
    }
};

// NVFP4 (40): QK=64, 2 items per block (step=4). 6-op v_perm_b32 LUT16!
template <>
struct HipSplit<40> {
    static constexpr int qk = 64, ipb = 2, step = 4, grid_words = 0;
    static constexpr bool has_grid = false;
    struct W {
        int2 v0[2], v1[2];
        float sc[2];
    };
    __device__ static __forceinline__ W load(const uint8_t* row, int kbx, int iqs, const uint32_t*) {
        const auto* b = reinterpret_cast<const block_nvfp4*>(row) + kbx;
        W r;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int iqs0 = iqs + 2 * i;
            const int iqs1 = iqs0 + 1;
            const int is = iqs0 >> 1;
            r.v0[i] = hip_fp4_lut16(static_cast<uint32_t>(hip_ld_b4(b->qs, iqs0)));
            r.v1[i] = hip_fp4_lut16(static_cast<uint32_t>(hip_ld_b4(b->qs, iqs1)));
            r.sc[i] = hip_ue4m3_to_f32_half(b->d[is]);
        }
        return r;
    }
    __device__ static __forceinline__ float apply(const W& r, const block_q8_1* bq8, int iqs) {
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int is = (iqs + 2 * i) >> 1;
            const block_q8_1* bi = bq8 + (is >> 1);
            const int i8 = (is & 1) << 2;
            int sumi = hip_dp4a(r.v0[i].x, hip_ld_b4(bi->qs, i8 + 0), 0);
            sumi = hip_dp4a(r.v0[i].y, hip_ld_b4(bi->qs, i8 + 2), sumi);
            sumi = hip_dp4a(r.v1[i].x, hip_ld_b4(bi->qs, i8 + 1), sumi);
            sumi = hip_dp4a(r.v1[i].y, hip_ld_b4(bi->qs, i8 + 3), sumi);
            sum += r.sc[i] * __low2float(bi->ds) * static_cast<float>(sumi);
        }
        return sum;
    }
};

// 1. Wave32 DP4A Multi-Column Decode GEMV (8 waves/block = 8 rows/block)
template <int TY, int NC>
__global__ void __launch_bounds__(256) hip_dp4a_mmvq_kernel(
    const uint8_t* __restrict__ W, std::size_t row_bytes,
    const block_q8_1* __restrict__ X, float* __restrict__ Y,
    int n_in, int n_out, float global_scale) {
    using S = HipSplit<TY>;
    __shared__ uint32_t sgrid[S::grid_words > 0 ? S::grid_words : 1];
    if constexpr (S::has_grid) {
        hip_stage_grid<TY>(sgrid, threadIdx.x);
        hip_lds_barrier();
    }
    const int tid = threadIdx.x;
    const int nb = n_in / S::qk;
    const int n_items = nb * S::ipb;
    const int xb = n_in / 32;
    if (n_items <= 16) {
        const int sub = tid >> 4;
        const int slane = tid & 15;
        const int row = static_cast<int>(blockIdx.x) * 16 + sub;
        if (row >= n_out) return;
        const uint8_t* wr = W + static_cast<std::size_t>(row) * row_bytes;
        float acc[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
        for (int k = slane; k < n_items; k += 16) {
            const int kbx = k / S::ipb;
            const int iqs = S::step * (k % S::ipb);
            const typename S::W rw = S::load(wr, kbx, iqs, S::has_grid ? sgrid : nullptr);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                acc[c] += S::apply(rw, X + static_cast<std::size_t>(c) * xb + kbx * (S::qk / 32), iqs);
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float v = hip_wsum16(acc[c]) * global_scale;
            if (slane == 0) Y[static_cast<std::size_t>(c) * n_out + row] = v;
        }
        return;
    }
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + wave;
    if (row >= n_out) return;

    const uint8_t* wr = W + static_cast<std::size_t>(row) * row_bytes;

    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

    for (int k = lane; k < n_items; k += 32) {
        const int kbx = k / S::ipb;
        const int iqs = S::step * (k % S::ipb);
        const typename S::W rw = S::load(wr, kbx, iqs, S::has_grid ? sgrid : nullptr);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            acc[c] += S::apply(rw, X + static_cast<std::size_t>(c) * xb + kbx * (S::qk / 32), iqs);
        }
    }

#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = hip_wsum32(acc[c]) * global_scale;
        if (lane == 0) Y[static_cast<std::size_t>(c) * n_out + row] = v;
    }
}

template <int TY>
void launch_dp4a_mmvq_ty(const uint8_t* W, std::size_t rb, const block_q8_1* X, float* Y,
                         int n_in, int n_out, int ncols, float gscale, hipStream_t s) {
    using S = HipSplit<TY>;
    const int n_items = (n_in / S::qk) * S::ipb;
    const int rpb = (n_items <= 16) ? 16 : 8;
    const unsigned blocks = static_cast<unsigned>((n_out + rpb - 1) / rpb);
    const int xs = n_in / 32;
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int nc = (ncols - c0) < 8 ? (ncols - c0) : 8;
        const block_q8_1* xc = X + static_cast<std::size_t>(c0) * xs;
        float* yc = Y + static_cast<std::size_t>(c0) * n_out;
        switch (nc) {
            case 1: hip_dp4a_mmvq_kernel<TY, 1><<<blocks, 256, 0, s>>>(W, rb, xc, yc, n_in, n_out, gscale); break;
            case 2: hip_dp4a_mmvq_kernel<TY, 2><<<blocks, 256, 0, s>>>(W, rb, xc, yc, n_in, n_out, gscale); break;
            case 3: hip_dp4a_mmvq_kernel<TY, 3><<<blocks, 256, 0, s>>>(W, rb, xc, yc, n_in, n_out, gscale); break;
            case 4: hip_dp4a_mmvq_kernel<TY, 4><<<blocks, 256, 0, s>>>(W, rb, xc, yc, n_in, n_out, gscale); break;
            case 5: hip_dp4a_mmvq_kernel<TY, 5><<<blocks, 256, 0, s>>>(W, rb, xc, yc, n_in, n_out, gscale); break;
            case 6: hip_dp4a_mmvq_kernel<TY, 6><<<blocks, 256, 0, s>>>(W, rb, xc, yc, n_in, n_out, gscale); break;
            case 7: hip_dp4a_mmvq_kernel<TY, 7><<<blocks, 256, 0, s>>>(W, rb, xc, yc, n_in, n_out, gscale); break;
            default: hip_dp4a_mmvq_kernel<TY, 8><<<blocks, 256, 0, s>>>(W, rb, xc, yc, n_in, n_out, gscale); break;
        }
    }
}

// 1b. Batched slots / indirect-ids kernel for strata-poly cached experts on Wave32 RDNA2/3/4
struct HipSlotPtr {
    const uint8_t* w;
    const block_q8_1* x;
    float* y;
};
__device__ __forceinline__ HipSlotPtr hip_slot_ptr(const MmvqSlots& s, int j) {
    return {static_cast<const uint8_t*>(s.w[j]), static_cast<const block_q8_1*>(s.x[j]), s.y[j]};
}
__device__ __forceinline__ HipSlotPtr hip_slot_ptr(const MmvqIds& s, int j) {
    const auto* w = static_cast<const uint8_t*>(s.table[s.ids[j]]) + s.offset;
    const auto* x = reinterpret_cast<const block_q8_1*>(static_cast<const uint8_t*>(s.x) +
                                                        static_cast<std::size_t>(j / s.x_every) * s.x_stride);
    return {w, x, s.y + static_cast<std::size_t>(j) * s.y_stride};
}

template <int TY, typename SlotT>
__global__ void __launch_bounds__(256) hip_dp4a_slots_kernel(
    SlotT slots, std::size_t row_bytes, int n_in, int n_out) {
    using S = HipSplit<TY>;
    __shared__ uint32_t sgrid[S::grid_words > 0 ? S::grid_words : 1];
    if constexpr (S::has_grid) {
        hip_stage_grid<TY>(sgrid, threadIdx.x);
        hip_lds_barrier();
    }
    const HipSlotPtr at = hip_slot_ptr(slots, static_cast<int>(blockIdx.y));
    const int tid = threadIdx.x;
    const int nb = n_in / S::qk;
    const int n_items = nb * S::ipb;
    // Sub-warp 16-lane path when n_items <= 16 (zero idle lanes on n_ff=512 down projections!)
    if (n_items <= 16) {
        const int sub = tid >> 4;   // 0..15 rows per block
        const int slane = tid & 15;
        const int row = static_cast<int>(blockIdx.x) * 16 + sub;
        if (row >= n_out) return;
        const uint8_t* wr = at.w + static_cast<std::size_t>(row) * row_bytes;
        float acc = 0.0f;
        for (int k = slane; k < n_items; k += 16) {
            const int kbx = k / S::ipb;
            const int iqs = S::step * (k % S::ipb);
            const typename S::W rw = S::load(wr, kbx, iqs, S::has_grid ? sgrid : nullptr);
            acc += S::apply(rw, at.x + kbx * (S::qk / 32), iqs);
        }
        const float v = hip_wsum16(acc);
        if (slane == 0) at.y[row] = v;
        return;
    }
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + wave;
    if (row >= n_out) return;
    const uint8_t* wr = at.w + static_cast<std::size_t>(row) * row_bytes;
    float acc = 0.0f;
    for (int k = lane; k < n_items; k += 32) {
        const int kbx = k / S::ipb;
        const int iqs = S::step * (k % S::ipb);
        const typename S::W rw = S::load(wr, kbx, iqs, S::has_grid ? sgrid : nullptr);
        acc += S::apply(rw, at.x + kbx * (S::qk / 32), iqs);
    }
    const float v = hip_wsum32(acc);
    if (lane == 0) at.y[row] = v;
}

template <int TY, typename SlotT>
void launch_dp4a_slots_ty(const SlotT& slots, int count, std::size_t rb, int n_in, int n_out, hipStream_t s) {
    using S = HipSplit<TY>;
    const int n_items = (n_in / S::qk) * S::ipb;
    const int rpb = (n_items <= 16) ? 16 : 8;
    const dim3 grid(static_cast<unsigned>((n_out + rpb - 1) / rpb), static_cast<unsigned>(count));
    hip_dp4a_slots_kernel<TY, SlotT><<<grid, 256, 0, s>>>(slots, rb, n_in, n_out);
}

// 1c. Wave32 DP4A grouped slots / indirect-ids kernel (capped at MC<=4 with 32-bit x_off to avoid RDNA2 VGPR spills)
template <int TY, int MC, bool SUB16, typename IdxT>
__device__ __forceinline__ void hip_dp4a_grp_chunk(
    const uint8_t* __restrict__ wr, const uint8_t* __restrict__ x_base, std::size_t x_stride,
    float* __restrict__ y_base, std::size_t y_stride, const IdxT* __restrict__ x_idx,
    const IdxT* __restrict__ y_idx, int m, int row, int n_items, int lane, const uint32_t* sgrid) {
    using S = HipSplit<TY>;
    const uint32_t x_stride32 = static_cast<uint32_t>(x_stride);
    uint32_t x_off[MC];
    int yr[MC];
#pragma unroll
    for (int c = 0; c < MC; ++c) {
        const int ci = c < m ? c : 0;
        x_off[c] = static_cast<uint32_t>(x_idx[ci]) * x_stride32;
        yr[c] = static_cast<int>(y_idx[ci]);
    }
    float acc[MC];
#pragma unroll
    for (int c = 0; c < MC; ++c) acc[c] = 0.0f;
    constexpr int kStep = SUB16 ? 16 : 32;
    for (int k = lane; k < n_items; k += kStep) {
        const int kbx = k / S::ipb;
        const int iqs = S::step * (k % S::ipb);
        const typename S::W rw = S::load(wr, kbx, iqs, S::has_grid ? sgrid : nullptr);
        const int blk_off = kbx * (S::qk / 32);
#pragma unroll
        for (int c = 0; c < MC; ++c) {
            if (c < m) {
                const auto* xp = reinterpret_cast<const block_q8_1*>(x_base + x_off[c]);
                acc[c] += S::apply(rw, xp + blk_off, iqs);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < MC; ++c) {
        if (c < m) {
            const float v = SUB16 ? hip_wsum16(acc[c]) : hip_wsum32(acc[c]);
            if (lane == 0) y_base[static_cast<std::size_t>(yr[c]) * y_stride + row] = v;
        }
    }
}

template <int TY, bool SUB16, typename IdxT>
__device__ __forceinline__ void hip_dp4a_grp_body(
    const uint8_t* w, const uint8_t* x_base, std::size_t x_stride, float* y_base, std::size_t y_stride,
    const IdxT* x_idx, const IdxT* y_idx, int cnt, std::size_t row_bytes, int n_in, int n_out, const uint32_t* sgrid) {
    using S = HipSplit<TY>;
    const int tid = threadIdx.x;
    const int row = SUB16 ? (static_cast<int>(blockIdx.x) * 16 + (tid >> 4))
                          : (static_cast<int>(blockIdx.x) * 8 + (tid >> 5));
    if (row >= n_out) return;
    const int lane = SUB16 ? (tid & 15) : (tid & 31);
    const int n_items = (n_in / S::qk) * S::ipb;
    const uint8_t* wr = w + static_cast<std::size_t>(row) * row_bytes;
    for (int b0 = 0; b0 < cnt; b0 += 4) {
        const int m = (cnt - b0) < 4 ? (cnt - b0) : 4;
        const IdxT* xi = x_idx + b0;
        const IdxT* yi = y_idx + b0;
        if (m == 1)
            hip_dp4a_grp_chunk<TY, 1, SUB16>(wr, x_base, x_stride, y_base, y_stride, xi, yi, 1, row, n_items, lane, sgrid);
        else if (m == 2)
            hip_dp4a_grp_chunk<TY, 2, SUB16>(wr, x_base, x_stride, y_base, y_stride, xi, yi, 2, row, n_items, lane, sgrid);
        else
            hip_dp4a_grp_chunk<TY, 4, SUB16>(wr, x_base, x_stride, y_base, y_stride, xi, yi, m, row, n_items, lane, sgrid);
    }
}

template <int TY, bool SUB16>
__global__ void __launch_bounds__(256) hip_dp4a_slots_grouped_kernel(
    MmvqSlotsGrouped grp, std::size_t row_bytes, int n_in, int n_out) {
    using S = HipSplit<TY>;
    __shared__ uint32_t sgrid[S::grid_words > 0 ? S::grid_words : 1];
    if constexpr (S::has_grid) {
        hip_stage_grid<TY>(sgrid, threadIdx.x);
        hip_lds_barrier();
    }
    const int u = static_cast<int>(blockIdx.y);
    if (u >= grp.n_groups) return;
    const int off0 = static_cast<int>(grp.off[u]);
    const int cnt = static_cast<int>(grp.off[u + 1]) - off0;
    if (cnt <= 0) return;
    hip_dp4a_grp_body<TY, SUB16>(static_cast<const uint8_t*>(grp.w[u]), static_cast<const uint8_t*>(grp.x_base),
                                 grp.x_stride, grp.y_base, grp.y_stride, grp.x_idx + off0, grp.y_idx + off0, cnt,
                                 row_bytes, n_in, n_out, S::has_grid ? sgrid : nullptr);
}

template <int TY, bool SUB16>
__global__ void __launch_bounds__(256) hip_dp4a_ids_grouped_kernel(
    MmvqIdsGrouped grp, std::size_t row_bytes, int n_in, int n_out) {
    using S = HipSplit<TY>;
    const int u = static_cast<int>(blockIdx.y);
    if (u >= *grp.g_n_uniq) return;
    __shared__ uint32_t sgrid[S::grid_words > 0 ? S::grid_words : 1];
    if constexpr (S::has_grid) {
        hip_stage_grid<TY>(sgrid, threadIdx.x);
        hip_lds_barrier();
    }
    const int off0 = grp.g_off[u];
    const int cnt = grp.g_off[u + 1] - off0;
    if (cnt <= 0) return;
    const uint8_t* w = static_cast<const uint8_t*>(grp.table[grp.g_exp[u]]) + grp.w_offset;
    hip_dp4a_grp_body<TY, SUB16>(w, static_cast<const uint8_t*>(grp.x), grp.x_stride, grp.y, grp.y_stride,
                                 grp.g_x_idx + off0, grp.g_y_idx + off0, cnt, row_bytes, n_in, n_out,
                                 S::has_grid ? sgrid : nullptr);
}

template <int TY>
void launch_dp4a_slots_grouped_ty(const MmvqSlotsGrouped& grp, std::size_t rb, int n_in, int n_out, hipStream_t s) {
    using S = HipSplit<TY>;
    const int n_items = (n_in / S::qk) * S::ipb;
    if (n_items <= 16) {
        const dim3 grid(static_cast<unsigned>((n_out + 15) / 16), static_cast<unsigned>(grp.n_groups));
        hip_dp4a_slots_grouped_kernel<TY, true><<<grid, 256, 0, s>>>(grp, rb, n_in, n_out);
    } else {
        const dim3 grid(static_cast<unsigned>((n_out + 7) / 8), static_cast<unsigned>(grp.n_groups));
        hip_dp4a_slots_grouped_kernel<TY, false><<<grid, 256, 0, s>>>(grp, rb, n_in, n_out);
    }
}

template <int TY>
void launch_dp4a_ids_grouped_ty(const MmvqIdsGrouped& grp, int max_groups, std::size_t rb, int n_in, int n_out, hipStream_t s) {
    using S = HipSplit<TY>;
    const int n_items = (n_in / S::qk) * S::ipb;
    if (n_items <= 16) {
        const dim3 grid(static_cast<unsigned>((n_out + 15) / 16), static_cast<unsigned>(max_groups));
        hip_dp4a_ids_grouped_kernel<TY, true><<<grid, 256, 0, s>>>(grp, rb, n_in, n_out);
    } else {
        const dim3 grid(static_cast<unsigned>((n_out + 7) / 8), static_cast<unsigned>(max_groups));
        hip_dp4a_ids_grouped_kernel<TY, false><<<grid, 256, 0, s>>>(grp, rb, n_in, n_out);
    }
}

// 2. Fused EXP_MODE=8 gate + up + SwiGLU + q8_1
template <int TG>
__global__ void __launch_bounds__(256) hip_exp8_gu_fused_kernel(
    const unsigned long long* __restrict__ grp_ptr,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups,
    const int32_t* __restrict__ ent_tok,
    const block_q8_1* __restrict__ xq,
    HipExpertLayout L,
    block_q8_1* __restrict__ hq) {
    using S = HipSplit<TG>;
    __shared__ uint32_t sgrid[S::grid_words > 0 ? S::grid_words : 1];
    __shared__ float res[kLdsNt][64];
    extern __shared__ int sx_raw[];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int ng = *n_groups;
    if (static_cast<int>(blockIdx.y) >= ng) return;
    if constexpr (S::has_grid) {
        hip_stage_grid<TG>(sgrid, tid);
    }
    const int nb = static_cast<int>(L.n_embd / S::qk);
    const int n_items = nb * S::ipb;
    const int xb = static_cast<int>(L.n_embd / 32);
    const int hb = static_cast<int>(L.n_ff / 32);
    const int r0 = static_cast<int>(blockIdx.x) * 32;
    const auto* sx = reinterpret_cast<const block_q8_1*>(sx_raw);

    for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
        const int e0 = grp_start[g];
        const int e1 = grp_start[g + 1];
        if (e0 >= e1) continue;

        const auto* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
        const float s_gate = (TG == 40 && L.tail_off != 0u) ? reinterpret_cast<const float*>(blob + L.tail_off)[0] : 1.0f;
        const float s_up   = (TG == 40 && L.tail_off != 0u) ? reinterpret_cast<const float*>(blob + L.tail_off)[1] : 1.0f;

        auto wrow = [&](int i) -> const uint8_t* {
            return blob + (i < 32 ? std::size_t(0) : L.up_off) + static_cast<std::size_t>(r0 + (i & 31)) * L.gu_row;
        };

        for (int c0 = e0; c0 < e1; c0 += kLdsNt) {
            const int cn = min(kLdsNt, e1 - c0);
            hip_lds_barrier();
            for (int j = 0; j < cn; ++j) {
                const int* src = reinterpret_cast<const int*>(xq + static_cast<std::size_t>(ent_tok[c0 + j]) * xb);
                for (int i = tid; i < xb * 9; i += 256) sx_raw[j * xb * 9 + i] = src[i];
            }
            hip_lds_barrier();

            for (int p = 0; p < 4; ++p) {
                const int i0 = p * 16 + warp;
                const int i1 = i0 + 8;
                const uint8_t* w0 = wrow(i0);
                const uint8_t* w1 = wrow(i1);

                auto pass = [&](auto ntc_tag) {
                    constexpr int NTC = decltype(ntc_tag)::value;
                    float s0[NTC], s1[NTC];
#pragma unroll
                    for (int j = 0; j < NTC; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; }
                    for (int k = lane; k < n_items; k += 32) {
                        const int kbx = k / S::ipb;
                        const int iqs = S::step * (k % S::ipb);
                        const typename S::W rw0 = S::load(w0, kbx, iqs, S::has_grid ? sgrid : nullptr);
                        const typename S::W rw1 = S::load(w1, kbx, iqs, S::has_grid ? sgrid : nullptr);
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const block_q8_1* xk = sx + static_cast<std::size_t>(j) * xb + kbx * (S::qk / 32);
                            s0[j] += S::apply(rw0, xk, iqs);
                            s1[j] += S::apply(rw1, xk, iqs);
                        }
                    }
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        const float a = hip_wsum32(s0[j]);
                        const float b = hip_wsum32(s1[j]);
                        if (lane == 0) { res[j][i0] = a; res[j][i1] = b; }
                    }
                };
                switch (cn) {
                    case 1: pass(std::integral_constant<int, 1>{}); break;
                    case 2: pass(std::integral_constant<int, 2>{}); break;
                    case 3: pass(std::integral_constant<int, 3>{}); break;
                    default: pass(std::integral_constant<int, 4>{}); break;
                }
            }

            hip_lds_barrier();
            if (warp < cn) {
                const float gg = res[warp][lane] * s_gate;
                const float uu = res[warp][32 + lane] * s_up;
                const float xi = (gg / (1.0f + __expf(-gg))) * uu;
                const float amax = hip_wmax32(fabsf(xi));
                const float sum = hip_wsum32(xi);
                const float d = hip_q8_1_finite(amax / 127.0f);
                const int8_t q = hip_q8_1_quant(xi, d, amax);
                block_q8_1* y = hq + static_cast<std::size_t>(c0 + warp) * hb + blockIdx.x;
                y->qs[lane] = q;
                if (lane == 0) y->ds = hip_q8_1_ds(d, sum);
            }
        }
    }
}

// 3. LDS-Staged Down Projection
template <int TD>
__global__ void __launch_bounds__(256) hip_down_lds_kernel(
    const unsigned long long* __restrict__ grp_ptr,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups,
    const int32_t* __restrict__ ent_dst,
    const block_q8_1* __restrict__ hq,
    HipExpertLayout L,
    float* __restrict__ out) {
    using S = HipSplit<TD>;
    __shared__ uint32_t sgrid[S::grid_words > 0 ? S::grid_words : 1];
    extern __shared__ int sh_raw[];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int ng = *n_groups;
    if (static_cast<int>(blockIdx.y) >= ng) return;
    if constexpr (S::has_grid) {
        hip_stage_grid<TD>(sgrid, tid);
    }
    const int nb = static_cast<int>(L.n_ff / S::qk);
    const int hb = static_cast<int>(L.n_ff / 32);
    const int n_items = nb * S::ipb;
    const int nrow = static_cast<int>(L.n_embd);
    const auto* sh = reinterpret_cast<const block_q8_1*>(sh_raw);
    const bool use_sub8 = (n_items == 16 || n_items == 20 || n_items == 40);

    for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
        const int e0 = grp_start[g];
        const int e1 = grp_start[g + 1];
        if (e0 >= e1) continue;

        const auto* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
        const float sd = (TD == 40 && L.tail_off != 0u) ? reinterpret_cast<const float*>(blob + L.tail_off)[2] : 1.0f;

        for (int c0 = e0; c0 < e1; c0 += kLdsNt) {
            const int cn = min(kLdsNt, e1 - c0);
            hip_lds_barrier();
            {
                const int* src = reinterpret_cast<const int*>(hq + static_cast<std::size_t>(c0) * hb);
                for (int i = tid; i < cn * hb * 9; i += 256) sh_raw[i] = src[i];
            }
            hip_lds_barrier();

            if (use_sub8) {
                const int sub_row = tid >> 3;
                const int slane = tid & 7;
                for (int p = 0; p < 2; ++p) {
                    const int r = static_cast<int>(blockIdx.x) * kLdsRb + p * 32 + sub_row;
                    if (r >= nrow) break;
                    const uint8_t* w = blob + L.down_off + static_cast<std::size_t>(r) * L.d_row;
                    auto pass8 = [&](auto ntc_tag) {
                        constexpr int NTC = decltype(ntc_tag)::value;
                        float s[NTC];
#pragma unroll
                        for (int j = 0; j < NTC; ++j) s[j] = 0.0f;
                        for (int k = slane; k < n_items; k += 8) {
                            const int kbx = k / S::ipb;
                            const int iqs = S::step * (k % S::ipb);
                            const typename S::W rw = S::load(w, kbx, iqs, S::has_grid ? sgrid : nullptr);
#pragma unroll
                            for (int j = 0; j < NTC; ++j) {
                                const block_q8_1* xk = sh + static_cast<std::size_t>(j) * hb + kbx * (S::qk / 32);
                                s[j] += S::apply(rw, xk, iqs);
                            }
                        }
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            float v = s[j];
#pragma unroll
                            for (int o = 4; o > 0; o >>= 1) v += __shfl_xor(v, o, 8);
                            if (slane == 0) {
                                out[static_cast<std::size_t>(ent_dst[c0 + j]) * L.n_embd + r] = v * sd;
                            }
                        }
                    };
                    switch (cn) {
                        case 1: pass8(std::integral_constant<int, 1>{}); break;
                        case 2: pass8(std::integral_constant<int, 2>{}); break;
                        case 3: pass8(std::integral_constant<int, 3>{}); break;
                        default: pass8(std::integral_constant<int, 4>{}); break;
                    }
                }
            } else {
                for (int p = 0; p < kLdsRb / 16; ++p) {
                    const int r0 = static_cast<int>(blockIdx.x) * kLdsRb + p * 16 + warp;
                    const int r1 = r0 + 8;
                    if (r0 >= nrow) break;
                    const bool two = r1 < nrow;
                    const uint8_t* w0 = blob + L.down_off + static_cast<std::size_t>(r0) * L.d_row;
                    const uint8_t* w1 = blob + L.down_off + static_cast<std::size_t>(two ? r1 : r0) * L.d_row;
                    auto pass = [&](auto ntc_tag) {
                        constexpr int NTC = decltype(ntc_tag)::value;
                        float s0[NTC], s1[NTC];
#pragma unroll
                        for (int j = 0; j < NTC; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; }
                        for (int k = lane; k < n_items; k += 32) {
                            const int kbx = k / S::ipb;
                            const int iqs = S::step * (k % S::ipb);
                            const typename S::W rw0 = S::load(w0, kbx, iqs, S::has_grid ? sgrid : nullptr);
                            const typename S::W rw1 = S::load(w1, kbx, iqs, S::has_grid ? sgrid : nullptr);
#pragma unroll
                            for (int j = 0; j < NTC; ++j) {
                                const block_q8_1* xk = sh + static_cast<std::size_t>(j) * hb + kbx * (S::qk / 32);
                                s0[j] += S::apply(rw0, xk, iqs);
                                s1[j] += S::apply(rw1, xk, iqs);
                            }
                        }
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const float a = hip_wsum32(s0[j]) * sd;
                            const float b = hip_wsum32(s1[j]) * sd;
                            if (lane == 0) {
                                out[static_cast<std::size_t>(ent_dst[c0 + j]) * L.n_embd + r0] = a;
                                if (two) out[static_cast<std::size_t>(ent_dst[c0 + j]) * L.n_embd + r1] = b;
                            }
                        }
                    };
                    switch (cn) {
                        case 1: pass(std::integral_constant<int, 1>{}); break;
                        case 2: pass(std::integral_constant<int, 2>{}); break;
                        case 3: pass(std::integral_constant<int, 3>{}); break;
                        default: pass(std::integral_constant<int, 4>{}); break;
                    }
                }
            }
        }
    }
}

}  // namespace

bool hip_dp4a_enabled() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_HIP_DP4A");
        if (v && *v) return v[0] != '0' ? 1 : 0;
        return -1;
    }();
    if (env == 0) return false;
    static int per_dev[64] = {};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) return false;
    if (per_dev[dev] == 0) {
        hipDeviceProp_t p{};
        const bool ok = hipGetDeviceProperties(&p, dev) == hipSuccess && p.warpSize == 32 &&
                        gcn_is_rdna2_plus(p.gcnArchName);
        per_dev[dev] = ok ? 2 : 1;
    }
    return per_dev[dev] == 2;
}

bool hip_unsloth_dp4a_mmvq(int ggml_type, const void* W_quant, const void* X_q8_1, float* Y,
                           int n_in, int n_out, int ncols, float global_scale, void* stream) {
    if (!hip_dp4a_enabled() || !W_quant || !X_q8_1 || !Y || n_in <= 0 || n_out <= 0 || ncols < 1) return false;
    const std::size_t rb = hip_quant_row_bytes(ggml_type, n_in);
    if (rb == 0u) return false;

    const auto* wb = static_cast<const uint8_t*>(W_quant);
    const auto* xq = static_cast<const block_q8_1*>(X_q8_1);
    hipStream_t s = static_cast<hipStream_t>(stream);

    switch (ggml_type) {
        case 2:  launch_dp4a_mmvq_ty<2>(wb, rb, xq, Y, n_in, n_out, ncols, global_scale, s); break;
        case 7:  launch_dp4a_mmvq_ty<7>(wb, rb, xq, Y, n_in, n_out, ncols, global_scale, s); break;
        case 8:  launch_dp4a_mmvq_ty<8>(wb, rb, xq, Y, n_in, n_out, ncols, global_scale, s); break;
        case 10: launch_dp4a_mmvq_ty<10>(wb, rb, xq, Y, n_in, n_out, ncols, global_scale, s); break;
        case 11: launch_dp4a_mmvq_ty<11>(wb, rb, xq, Y, n_in, n_out, ncols, global_scale, s); break;
        case 12: launch_dp4a_mmvq_ty<12>(wb, rb, xq, Y, n_in, n_out, ncols, global_scale, s); break;
        case 13: launch_dp4a_mmvq_ty<13>(wb, rb, xq, Y, n_in, n_out, ncols, global_scale, s); break;
        case 14: launch_dp4a_mmvq_ty<14>(wb, rb, xq, Y, n_in, n_out, ncols, global_scale, s); break;
        case 18: launch_dp4a_mmvq_ty<18>(wb, rb, xq, Y, n_in, n_out, ncols, global_scale, s); break;
        case 20: launch_dp4a_mmvq_ty<20>(wb, rb, xq, Y, n_in, n_out, ncols, global_scale, s); break;
        case 21: launch_dp4a_mmvq_ty<21>(wb, rb, xq, Y, n_in, n_out, ncols, global_scale, s); break;
        case 22: launch_dp4a_mmvq_ty<22>(wb, rb, xq, Y, n_in, n_out, ncols, global_scale, s); break;
        case 23: launch_dp4a_mmvq_ty<23>(wb, rb, xq, Y, n_in, n_out, ncols, global_scale, s); break;
        case 40: launch_dp4a_mmvq_ty<40>(wb, rb, xq, Y, n_in, n_out, ncols, global_scale, s); break;
        case 42: launch_dp4a_mmvq_ty<42>(wb, rb, xq, Y, n_in, n_out, ncols, global_scale, s); break;
        default: return false;
    }
    return hipGetLastError() == hipSuccess;
}

template <typename SlotT>
static bool hip_unsloth_dp4a_slots_impl(int ggml_type, const SlotT& slots, int count, int n_in, int n_out,
                                        void* stream) {
    if (!hip_dp4a_enabled() || count <= 0 || n_in <= 0 || n_out <= 0) return false;
    const std::size_t rb = hip_quant_row_bytes(ggml_type, n_in);
    if (rb == 0u) return false;
    hipStream_t s = static_cast<hipStream_t>(stream);
    switch (ggml_type) {
        case 2:  launch_dp4a_slots_ty<2>(slots, count, rb, n_in, n_out, s); break;
        case 7:  launch_dp4a_slots_ty<7>(slots, count, rb, n_in, n_out, s); break;
        case 8:  launch_dp4a_slots_ty<8>(slots, count, rb, n_in, n_out, s); break;
        case 10: launch_dp4a_slots_ty<10>(slots, count, rb, n_in, n_out, s); break;
        case 11: launch_dp4a_slots_ty<11>(slots, count, rb, n_in, n_out, s); break;
        case 12: launch_dp4a_slots_ty<12>(slots, count, rb, n_in, n_out, s); break;
        case 13: launch_dp4a_slots_ty<13>(slots, count, rb, n_in, n_out, s); break;
        case 14: launch_dp4a_slots_ty<14>(slots, count, rb, n_in, n_out, s); break;
        case 18: launch_dp4a_slots_ty<18>(slots, count, rb, n_in, n_out, s); break;
        case 20: launch_dp4a_slots_ty<20>(slots, count, rb, n_in, n_out, s); break;
        case 21: launch_dp4a_slots_ty<21>(slots, count, rb, n_in, n_out, s); break;
        case 22: launch_dp4a_slots_ty<22>(slots, count, rb, n_in, n_out, s); break;
        case 23: launch_dp4a_slots_ty<23>(slots, count, rb, n_in, n_out, s); break;
        case 40: launch_dp4a_slots_ty<40>(slots, count, rb, n_in, n_out, s); break;
        case 42: launch_dp4a_slots_ty<42>(slots, count, rb, n_in, n_out, s); break;
        default: return false;
    }
    return hipGetLastError() == hipSuccess;
}

bool hip_unsloth_dp4a_slots(int ggml_type, const MmvqSlots& slots, int count, int n_in, int n_out, void* stream) {
    return hip_unsloth_dp4a_slots_impl(ggml_type, slots, count, n_in, n_out, stream);
}

bool hip_unsloth_dp4a_ids(int ggml_type, const MmvqIds& ids, int count, int n_in, int n_out, void* stream) {
    return hip_unsloth_dp4a_slots_impl(ggml_type, ids, count, n_in, n_out, stream);
}

bool hip_unsloth_dp4a_slots_grouped(int ggml_type, const MmvqSlotsGrouped& grp, int n_in, int n_out, void* stream) {
    if (!hip_dp4a_enabled() || grp.n_groups < 1 || grp.n_groups > MmvqSlotsGrouped::kMaxGroups || n_out <= 0) return false;
    const std::size_t rb = hip_quant_row_bytes(ggml_type, n_in);
    if (rb == 0u) return false;
    hipStream_t s = static_cast<hipStream_t>(stream);
    switch (ggml_type) {
        case 2:  launch_dp4a_slots_grouped_ty<2>(grp, rb, n_in, n_out, s); break;
        case 7:  launch_dp4a_slots_grouped_ty<7>(grp, rb, n_in, n_out, s); break;
        case 8:  launch_dp4a_slots_grouped_ty<8>(grp, rb, n_in, n_out, s); break;
        case 10: launch_dp4a_slots_grouped_ty<10>(grp, rb, n_in, n_out, s); break;
        case 11: launch_dp4a_slots_grouped_ty<11>(grp, rb, n_in, n_out, s); break;
        case 12: launch_dp4a_slots_grouped_ty<12>(grp, rb, n_in, n_out, s); break;
        case 13: launch_dp4a_slots_grouped_ty<13>(grp, rb, n_in, n_out, s); break;
        case 14: launch_dp4a_slots_grouped_ty<14>(grp, rb, n_in, n_out, s); break;
        case 18: launch_dp4a_slots_grouped_ty<18>(grp, rb, n_in, n_out, s); break;
        case 20: launch_dp4a_slots_grouped_ty<20>(grp, rb, n_in, n_out, s); break;
        case 21: launch_dp4a_slots_grouped_ty<21>(grp, rb, n_in, n_out, s); break;
        case 22: launch_dp4a_slots_grouped_ty<22>(grp, rb, n_in, n_out, s); break;
        case 23: launch_dp4a_slots_grouped_ty<23>(grp, rb, n_in, n_out, s); break;
        case 40: launch_dp4a_slots_grouped_ty<40>(grp, rb, n_in, n_out, s); break;
        case 42: launch_dp4a_slots_grouped_ty<42>(grp, rb, n_in, n_out, s); break;
        default: return false;
    }
    return hipGetLastError() == hipSuccess;
}

bool hip_unsloth_dp4a_ids_grouped(int ggml_type, const MmvqIdsGrouped& grp, int max_groups, int n_in, int n_out, void* stream) {
    if (!hip_dp4a_enabled() || max_groups < 1 || max_groups > 65535 || n_out <= 0) return false;
    const std::size_t rb = hip_quant_row_bytes(ggml_type, n_in);
    if (rb == 0u) return false;
    hipStream_t s = static_cast<hipStream_t>(stream);
    switch (ggml_type) {
        case 2:  launch_dp4a_ids_grouped_ty<2>(grp, max_groups, rb, n_in, n_out, s); break;
        case 7:  launch_dp4a_ids_grouped_ty<7>(grp, max_groups, rb, n_in, n_out, s); break;
        case 8:  launch_dp4a_ids_grouped_ty<8>(grp, max_groups, rb, n_in, n_out, s); break;
        case 10: launch_dp4a_ids_grouped_ty<10>(grp, max_groups, rb, n_in, n_out, s); break;
        case 11: launch_dp4a_ids_grouped_ty<11>(grp, max_groups, rb, n_in, n_out, s); break;
        case 12: launch_dp4a_ids_grouped_ty<12>(grp, max_groups, rb, n_in, n_out, s); break;
        case 13: launch_dp4a_ids_grouped_ty<13>(grp, max_groups, rb, n_in, n_out, s); break;
        case 14: launch_dp4a_ids_grouped_ty<14>(grp, max_groups, rb, n_in, n_out, s); break;
        case 18: launch_dp4a_ids_grouped_ty<18>(grp, max_groups, rb, n_in, n_out, s); break;
        case 20: launch_dp4a_ids_grouped_ty<20>(grp, max_groups, rb, n_in, n_out, s); break;
        case 21: launch_dp4a_ids_grouped_ty<21>(grp, max_groups, rb, n_in, n_out, s); break;
        case 22: launch_dp4a_ids_grouped_ty<22>(grp, max_groups, rb, n_in, n_out, s); break;
        case 23: launch_dp4a_ids_grouped_ty<23>(grp, max_groups, rb, n_in, n_out, s); break;
        case 40: launch_dp4a_ids_grouped_ty<40>(grp, max_groups, rb, n_in, n_out, s); break;
        case 42: launch_dp4a_ids_grouped_ty<42>(grp, max_groups, rb, n_in, n_out, s); break;
        default: return false;
    }
    return hipGetLastError() == hipSuccess;
}

bool hip_unsloth_exp8_gu_fused(const HipExpertLayout& L, const unsigned long long* grp_ptr,
                               const int32_t* grp_start, const int32_t* n_groups,
                               const int32_t* ent_tok, int64_t cap_groups,
                               const void* x_q8_1, void* h_q8_1, void* stream) {
    if (!hip_dp4a_enabled() || L.had_block != 0) return false;
    if (cap_groups <= 0 || L.n_ff <= 0 || (L.n_ff % 32) != 0) return false;
    if (hip_quant_row_bytes(L.gu_type, L.n_embd) == 0u) return false;
    if (!grp_ptr || !grp_start || !n_groups || !ent_tok || !x_q8_1 || !h_q8_1) return false;

    const unsigned gy = static_cast<unsigned>(std::min<int64_t>(cap_groups, kMaxGridY));
    const dim3 grid(static_cast<unsigned>(L.n_ff / 32), gy, 1);
    const std::size_t sh = static_cast<std::size_t>(kLdsNt) * static_cast<std::size_t>(L.n_embd / 32) * sizeof(block_q8_1);
    const std::size_t grid_b = (L.gu_type == 21) ? 2048u : (L.gu_type == 18 ? 1024u : 0u);
    if (sh + kLdsNt * 64u * sizeof(float) + grid_b + 1024u > 65536u) return false;

    hipStream_t s = static_cast<hipStream_t>(stream);
    const auto* xq = static_cast<const block_q8_1*>(x_q8_1);
    auto* hq = static_cast<block_q8_1*>(h_q8_1);

    switch (L.gu_type) {
        case 2:  hip_exp8_gu_fused_kernel<2><<<grid, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, xq, L, hq); break;
        case 7:  hip_exp8_gu_fused_kernel<7><<<grid, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, xq, L, hq); break;
        case 8:  hip_exp8_gu_fused_kernel<8><<<grid, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, xq, L, hq); break;
        case 10: hip_exp8_gu_fused_kernel<10><<<grid, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, xq, L, hq); break;
        case 11: hip_exp8_gu_fused_kernel<11><<<grid, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, xq, L, hq); break;
        case 12: hip_exp8_gu_fused_kernel<12><<<grid, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, xq, L, hq); break;
        case 13: hip_exp8_gu_fused_kernel<13><<<grid, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, xq, L, hq); break;
        case 14: hip_exp8_gu_fused_kernel<14><<<grid, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, xq, L, hq); break;
        case 18: hip_exp8_gu_fused_kernel<18><<<grid, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, xq, L, hq); break;
        case 20: hip_exp8_gu_fused_kernel<20><<<grid, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, xq, L, hq); break;
        case 21: hip_exp8_gu_fused_kernel<21><<<grid, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, xq, L, hq); break;
        case 22: hip_exp8_gu_fused_kernel<22><<<grid, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, xq, L, hq); break;
        case 23: hip_exp8_gu_fused_kernel<23><<<grid, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, xq, L, hq); break;
        case 40: hip_exp8_gu_fused_kernel<40><<<grid, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, xq, L, hq); break;
        case 42: hip_exp8_gu_fused_kernel<42><<<grid, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, xq, L, hq); break;
        default: return false;
    }
    return hipGetLastError() == hipSuccess;
}

bool hip_unsloth_down_lds(const HipExpertLayout& L, const unsigned long long* grp_ptr,
                          const int32_t* grp_start, const int32_t* n_groups,
                          const int32_t* ent_dst, int64_t cap_groups,
                          const void* h_q8_1, float* out, void* stream) {
    if (!hip_dp4a_enabled() || cap_groups <= 0 || L.n_embd <= 0 || L.n_ff <= 0) return false;
    if (hip_quant_row_bytes(L.d_type, L.n_ff) == 0u) return false;
    if (!grp_ptr || !grp_start || !n_groups || !ent_dst || !h_q8_1 || !out) return false;

    const unsigned gy = static_cast<unsigned>(std::min<int64_t>(cap_groups, kMaxGridY));
    const dim3 grid(static_cast<unsigned>((L.n_embd + kLdsRb - 1) / kLdsRb), gy, 1);
    const std::size_t sh = static_cast<std::size_t>(kLdsNt) * static_cast<std::size_t>(L.n_ff / 32) * sizeof(block_q8_1);
    const std::size_t grid_b = (L.d_type == 21) ? 2048u : (L.d_type == 18 ? 1024u : 0u);
    if (sh + grid_b + 1024u > 65536u) return false;

    hipStream_t s = static_cast<hipStream_t>(stream);
    const auto* hq = static_cast<const block_q8_1*>(h_q8_1);

    switch (L.d_type) {
        case 2:  hip_down_lds_kernel<2><<<grid, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 7:  hip_down_lds_kernel<7><<<grid, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 8:  hip_down_lds_kernel<8><<<grid, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 10: hip_down_lds_kernel<10><<<grid, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 11: hip_down_lds_kernel<11><<<grid, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 12: hip_down_lds_kernel<12><<<grid, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 13: hip_down_lds_kernel<13><<<grid, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 14: hip_down_lds_kernel<14><<<grid, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 18: hip_down_lds_kernel<18><<<grid, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 20: hip_down_lds_kernel<20><<<grid, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 21: hip_down_lds_kernel<21><<<grid, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 22: hip_down_lds_kernel<22><<<grid, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 23: hip_down_lds_kernel<23><<<grid, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 40: hip_down_lds_kernel<40><<<grid, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 42: hip_down_lds_kernel<42><<<grid, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        default: return false;
    }
    return hipGetLastError() == hipSuccess;
}

}  // namespace strata::kernels::hip_unsloth
